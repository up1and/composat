use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crossbeam_channel::bounded;
use rayon::prelude::*;

use crate::band::{BandKey, CalibMode};
use crate::compositor::{
    evaluate_composite_tile_with_context, BandTileMap, CompositeContext, CompositeScratch,
    NightBackground,
};
use crate::enhancer::PixelFormat;
use crate::error::{Result, ComposatError};
use crate::geo::{
    fill_tile_angles, solar_position_from_mjd, AreaDefinition, CrsDescriptor, SatellitePosition,
    TileAngles, DEFAULT_ANGLE_COARSE_STEP,
};
use crate::modifier::{RayleighBandSet, RayleighMode};
use crate::reader::BandAccessPattern;
use crate::recipe::CompositeRecipe;
use crate::resample::{
    BandResampler, ResampleMethod, ResampleScratch, ResampleStrategy, TileCoordMap, TileRect,
};
use crate::store::{BandStore, BandStoreMode};
use crate::writer::{ImageWriter, TiffLayout};

/// Resolve effective worker thread count (`0` = auto, clamped to `1..=8`).
pub(crate) fn resolve_thread_count(threads: usize) -> usize {
    if threads == 0 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .clamp(1, 8)
    } else {
        threads.max(1)
    }
}

/// Execution configuration for `TileScheduler`.
#[derive(Clone, Debug)]
pub struct ScheduleOptions {
    pub layout: TiffLayout,
    pub resample_method: ResampleMethod,
    pub format: PixelFormat,
    /// Number of worker threads (`0` = auto).
    pub threads: usize,
    pub calib_mode: CalibMode,
    pub rayleigh_mode: RayleighMode,
    pub lut_dir: Option<PathBuf>,
    /// Optional pre-loaded Rayleigh LUT set; skips disk reload when `Some`.
    pub rayleigh_set: Option<Arc<RayleighBandSet>>,
    /// Optional shared Rayon thread pool; skips creating/destroying a pool when `Some`.
    pub thread_pool: Option<Arc<rayon::ThreadPool>>,
    pub allow_sharpen: bool,
    pub angle_coarse_step: usize,
    pub night_background: Option<Arc<NightBackground>>,
}

impl Default for ScheduleOptions {
    fn default() -> Self {
        Self {
            layout: TiffLayout::default(),
            resample_method: ResampleMethod::Bilinear,
            format: PixelFormat::Rgba8,
            threads: 0,
            calib_mode: CalibMode::Nominal,
            rayleigh_mode: RayleighMode::LutRequired,
            lut_dir: None,
            rayleigh_set: None,
            thread_pool: None,
            allow_sharpen: true,
            angle_coarse_step: DEFAULT_ANGLE_COARSE_STEP,
            night_background: None,
        }
    }
}

/// Summary statistics from rendering a single composite.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct RenderStats {
    pub tiles_written: usize,
    pub width: usize,
    pub height: usize,
    pub used_native_streaming: bool,
    pub used_analytic_rayleigh: bool,
    pub sharpened: bool,
    pub prepare_elapsed: Duration,
    pub render_elapsed: Duration,
    pub finalize_elapsed: Duration,
}

/// Approximate ground pixel size (meters) of `area` for deciding 500 m sharpening eligibility.
pub fn target_pixel_size_m(area: &AreaDefinition) -> f64 {
    match area.projection().crs_descriptor() {
        CrsDescriptor::GeographicWgs84
        | CrsDescriptor::Proj4 {
            is_geographic: true,
            ..
        } => area.pixel_size_y() * 111_320.0,
        _ => area.pixel_size_x().min(area.pixel_size_y()),
    }
}

struct TileJob {
    tx: usize,
    ty: usize,
    rect: TileRect,
}

struct RenderedTile {
    tx: usize,
    ty: usize,
    w: usize,
    h: usize,
    bytes: Vec<u8>,
}

/// Pull-based fused tile/strip execution engine with bounded backpressure.
pub struct TileScheduler;

impl TileScheduler {
    pub fn render_composite(
        store: &BandStore,
        recipe: &CompositeRecipe,
        target_area: &AreaDefinition,
        mut writer: Box<dyn ImageWriter>,
        options: ScheduleOptions,
    ) -> Result<RenderStats> {
        let t_prep = Instant::now();
        let required_bands = recipe.required_bands();
        if required_bands.is_empty() {
            return Err(ComposatError::Recipe(format!(
                "composite '{}' requires no bands",
                recipe.name
            )));
        }

        // Check whether all required bands are available.
        let calib_target = recipe.calibration_target();
        let dataset = store.dataset();
        let mut band_resamplers = Vec::with_capacity(required_bands.len());
        let mut wavelengths_um = Vec::with_capacity(required_bands.len());
        for band in &required_bands {
            let meta = dataset.band_meta(band)?;
            wavelengths_um.push((band.clone(), meta.central_wavelength_um));
            band_resamplers.push(BandResampler::new_with_target(
                store,
                band,
                options.calib_mode,
                calib_target,
            )?);
        }
        let nir_wavelength_um = recipe
            .nir_reflectance_band()
            .and_then(|nir| dataset.band_meta(nir).ok().map(|m| m.central_wavelength_um))
            .unwrap_or(3.885);

        // Resolve solar/satellite geometry once if needed by modifiers.
        let sun_sat = if recipe.requires_angles() {
            let mjd = dataset.obs_time_midpoint_mjd();
            Some((solar_position_from_mjd(mjd), dataset.satellite_position()))
        } else {
            None
        };

        // Load Rayleigh LUTs (or analytic fallback) once before spawning workers.
        let rayleigh_bands = recipe.rayleigh_bands();
        let rayleigh_set: Option<Arc<RayleighBandSet>> = if !rayleigh_bands.is_empty() {
            match options.rayleigh_set.as_ref() {
                Some(preloaded) => Some(Arc::clone(preloaded)),
                None => Some(Arc::new(RayleighBandSet::load_for_bands(
                    dataset.sensor(),
                    &rayleigh_bands,
                    recipe.atmosphere(),
                    options.rayleigh_mode,
                    options.lut_dir.as_deref(),
                    &wavelengths_um,
                )?)),
            }
        } else {
            None
        };
        let used_analytic_rayleigh = rayleigh_set
            .as_deref()
            .is_some_and(RayleighBandSet::used_analytic_fallback);

        let enable_sharpen = options.allow_sharpen
            && recipe.sharpen_enabled()
            && target_pixel_size_m(target_area) <= 750.0;

        // Zero-temp-file fast path for stripped native GEOS same-resolution streaming.
        let all_native_direct = band_resamplers
            .iter()
            .all(|r| r.strategy_for(target_area) == ResampleStrategy::NativeDirect);
        if let TiffLayout::Stripped { rows_per_strip } = options.layout {
            if all_native_direct
                && matches!(store.mode(), BandStoreMode::NativeStreaming)
                && dataset.access_pattern() == BandAccessPattern::SequentialSegments
            {
                let prepare_elapsed = t_prep.elapsed();
                let t_render = Instant::now();
                let mut stats = Self::render_native_streaming(
                    store,
                    recipe,
                    &required_bands,
                    target_area,
                    rows_per_strip,
                    &options,
                    sun_sat,
                    rayleigh_set.as_deref(),
                    used_analytic_rayleigh,
                    enable_sharpen,
                    nir_wavelength_um,
                    writer.as_mut(),
                )?;
                let t_fin = Instant::now();
                let render_elapsed = t_fin.saturating_duration_since(t_render);
                writer.finish()?;
                let finalize_elapsed = t_fin.elapsed();
                stats.prepare_elapsed = prepare_elapsed;
                stats.render_elapsed = render_elapsed;
                stats.finalize_elapsed = finalize_elapsed;
                return Ok(stats);
            }
        }

        let width = target_area.width();
        let height = target_area.height();
        let n_threads = match options.thread_pool.as_ref() {
            Some(pool) => pool.current_num_threads().max(1),
            None => resolve_thread_count(options.threads),
        };

        // Group jobs by tile-row so all workers stay inside the same horizontal band,
        // maximizing BandStore LRU locality and keeping 500 m full-disk RSS < 512 MB.
        let jobs_by_row = build_job_rows(width, height, options.layout, n_threads);
        let total_jobs: usize = jobs_by_row.iter().map(Vec::len).sum();
        let max_tile_pixels = jobs_by_row
            .iter()
            .flat_map(|r| r.iter())
            .map(|j| j.rect.pixel_count())
            .max()
            .unwrap_or(1);

        // Assign each band an inverse-projection grid group by full grid equality
        // so bands on the same source grid share a single `TileCoordMap` per tile.
        let mut inv_group_areas: Vec<AreaDefinition> = Vec::new();
        let mut band_inv_group: Vec<Option<usize>> = Vec::with_capacity(band_resamplers.len());
        for r in &band_resamplers {
            if r.strategy_for(target_area) == ResampleStrategy::InverseProjection {
                let area = r.src_area();
                let gid = if let Some(idx) = inv_group_areas.iter().position(|g| g.is_same_grid(area))
                {
                    idx
                } else {
                    let idx = inv_group_areas.len();
                    inv_group_areas.push(area.clone());
                    idx
                };
                band_inv_group.push(Some(gid));
            } else {
                band_inv_group.push(None);
            }
        }
        let num_inv_groups = inv_group_areas.len();

        let bpp = options.format.bytes_per_pixel();
        let max_tile_bytes = max_tile_pixels.saturating_mul(bpp).max(1);
        let channel_cap = ((32 * 1024 * 1024) / max_tile_bytes).clamp(2, (n_threads * 2).max(2));
        let (tx, rx) = bounded::<RenderedTile>(channel_cap);
        let rayleigh_ref = rayleigh_set.as_deref();
        let night_bg_ref = options.night_background.as_deref();
        let angle_step = options.angle_coarse_step;
        let resample_method = options.resample_method;
        let format = options.format;

        let owned_pool;
        let pool: &rayon::ThreadPool = match options.thread_pool.as_ref() {
            Some(p) => p.as_ref(),
            None => {
                owned_pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(n_threads)
                    .build()
                    .map_err(|e| {
                        ComposatError::Resample(format!("failed to create rayon pool: {e}"))
                    })?;
                &owned_pool
            }
        };

        let prepare_elapsed = t_prep.elapsed();
        let t_render = Instant::now();
        let (write_res, prod_res): (Result<(usize, Duration, Duration)>, Result<()>) =
            std::thread::scope(|s| {
                let writer_handle = s.spawn(move || -> Result<(usize, Duration, Duration)> {
                    let mut written = 0usize;
                    for tile in rx.iter() {
                        writer.write_tile(tile.tx, tile.ty, tile.w, tile.h, &tile.bytes)?;
                        written += 1;
                    }
                    let t_fin = Instant::now();
                    let render_elapsed = t_fin.saturating_duration_since(t_render);
                    writer.finish()?;
                    let finalize_elapsed = t_fin.elapsed();
                    Ok((written, render_elapsed, finalize_elapsed))
                });

            let prod_res = pool.install(|| {
                let band_count = band_resamplers.len();
                for row_jobs in &jobs_by_row {
                    row_jobs.par_iter().try_for_each_init(
                        || {
                            (
                                ResampleScratch::new(),
                                CompositeScratch::new(),
                                TileAngles::new(),
                                vec![Vec::<f32>::new(); band_count],
                                vec![None::<TileCoordMap>; num_inv_groups],
                            )
                        },
                        |(res_scratch, comp_scratch, angles_buf, band_planes, coord_maps),
                         job|
                         -> Result<()> {
                            let px_count = job.rect.pixel_count();

                            // Compute shared inverse-projection maps once per unique source grid.
                            for slot in coord_maps.iter_mut() {
                                *slot = None;
                            }
                            for (bi, r) in band_resamplers.iter().enumerate() {
                                if let Some(gid) = band_inv_group[bi] {
                                    if coord_maps[gid].is_none() {
                                        coord_maps[gid] = Some(TileCoordMap::compute(
                                            r.src_area(),
                                            target_area,
                                            job.rect,
                                            resample_method,
                                        )?);
                                    }
                                }
                            }

                            // Resample each required band into reusable per-worker `f32` planes.
                            for (bi, r) in band_resamplers.iter().enumerate() {
                                let plane = &mut band_planes[bi];
                                plane.resize(px_count, 0.0);
                                if let Some(gid) = band_inv_group[bi] {
                                    let map = coord_maps[gid].as_ref().expect("computed above");
                                    r.resample_tile_with_map(
                                        map,
                                        resample_method,
                                        res_scratch,
                                        &mut plane[..px_count],
                                    )?;
                                } else {
                                    r.resample_tile(
                                        target_area,
                                        job.rect,
                                        resample_method,
                                        res_scratch,
                                        &mut plane[..px_count],
                                    )?;
                                }
                            }

                            let angles_opt = if let Some((sun, sat)) = sun_sat {
                                fill_tile_angles(
                                    target_area,
                                    job.rect,
                                    sun,
                                    sat,
                                    angle_step,
                                    angles_buf,
                                );
                                Some(&*angles_buf)
                            } else {
                                None
                            };

                            let mut tile_map = BandTileMap::new();
                            for (bi, band) in required_bands.iter().enumerate() {
                                tile_map.insert(band.clone(), &band_planes[bi][..px_count]);
                            }

                            let ctx = CompositeContext {
                                tile_width: job.rect.width,
                                tile_height: job.rect.height,
                                angles: angles_opt,
                                rayleigh: rayleigh_ref,
                                enable_sharpen,
                                target_area: Some(target_area),
                                tile_origin: (job.rect.x, job.rect.y),
                                night_background: night_bg_ref,
                                nir_wavelength_um,
                            };

                            let mut out_bytes = vec![0u8; px_count * bpp];
                            evaluate_composite_tile_with_context(
                                recipe,
                                &tile_map,
                                ctx,
                                format,
                                comp_scratch,
                                &mut out_bytes,
                            )?;

                            tx.send(RenderedTile {
                                tx: job.tx,
                                ty: job.ty,
                                w: job.rect.width,
                                h: job.rect.height,
                                bytes: out_bytes,
                            })
                            .map_err(|_| {
                                ComposatError::Writer(
                                    "writer channel closed unexpectedly during render".to_string(),
                                )
                            })?;
                            Ok(())
                        },
                    )?;
                }
                Ok(())
            });

            drop(tx);
            let write_res = writer_handle
                .join()
                .unwrap_or_else(|_| Err(ComposatError::Writer("writer thread panicked".to_string())));
            (write_res, prod_res)
        });

        prod_res?;
        let (written, render_elapsed, finalize_elapsed) = write_res?;
        debug_assert_eq!(written, total_jobs);

        Ok(RenderStats {
            tiles_written: written,
            width,
            height,
            used_native_streaming: false,
            used_analytic_rayleigh,
            sharpened: enable_sharpen,
            prepare_elapsed,
            render_elapsed,
            finalize_elapsed,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn render_native_streaming(
        store: &BandStore,
        recipe: &CompositeRecipe,
        required_bands: &[BandKey],
        target_area: &AreaDefinition,
        rows_per_strip: usize,
        options: &ScheduleOptions,
        sun_sat: Option<(crate::geo::SolarPosition, SatellitePosition)>,
        rayleigh_set: Option<&RayleighBandSet>,
        used_analytic_rayleigh: bool,
        enable_sharpen: bool,
        nir_wavelength_um: f64,
        writer: &mut dyn ImageWriter,
    ) -> Result<RenderStats> {
        let width = target_area.width();
        let height = target_area.height();
        let bpp = options.format.bytes_per_pixel();
        let calib_target = recipe.calibration_target();

        let mut streams = Vec::with_capacity(required_bands.len());
        let mut luts = Vec::with_capacity(required_bands.len());
        for band in required_bands {
            let source = store.open_band(band)?;
            luts.push(source.build_calibrator(options.calib_mode, calib_target)?);
            streams.push(store.stream_rows(band, rows_per_strip)?);
        }

        let mut band_planes = vec![Vec::<f32>::new(); required_bands.len()];
        let mut comp_scratch = CompositeScratch::new();
        let mut angles_buf = TileAngles::new();
        let mut out_bytes = Vec::new();
        let mut strip_idx = 0usize;
        let mut cur_y = 0usize;

        loop {
            let mut active_rows = None;
            for (bi, stream) in streams.iter_mut().enumerate() {
                match stream.next_strip()? {
                    Some(strip) => {
                        let px_count = strip.counts.len();
                        band_planes[bi].resize(px_count, 0.0);
                        luts[bi].calibrate_slice(strip.counts, &mut band_planes[bi][..px_count]);
                        if let Some(prev) = active_rows {
                            if prev != strip.rows {
                                return Err(ComposatError::Store(format!(
                                    "stream strip height mismatch: {prev} vs {}",
                                    strip.rows
                                )));
                            }
                        } else {
                            active_rows = Some(strip.rows);
                        }
                    }
                    None => {
                        if active_rows.is_some() {
                            return Err(ComposatError::Store(format!(
                                "band {} ended early at strip {strip_idx}",
                                required_bands[bi]
                            )));
                        }
                    }
                }
            }

            let Some(rows) = active_rows else {
                break;
            };

            let px_count = width * rows;
            let angles_opt = if let Some((sun, sat)) = sun_sat {
                let rect = TileRect::new(0, cur_y, width, rows);
                fill_tile_angles(
                    target_area,
                    rect,
                    sun,
                    sat,
                    options.angle_coarse_step,
                    &mut angles_buf,
                );
                Some(&angles_buf)
            } else {
                None
            };

            let mut tile_map = BandTileMap::new();
            for (bi, band) in required_bands.iter().enumerate() {
                tile_map.insert(band.clone(), &band_planes[bi][..px_count]);
            }

            let ctx = CompositeContext {
                tile_width: width,
                tile_height: rows,
                angles: angles_opt,
                rayleigh: rayleigh_set,
                enable_sharpen,
                target_area: Some(target_area),
                tile_origin: (0, cur_y),
                night_background: options.night_background.as_deref(),
                nir_wavelength_um,
            };

            out_bytes.resize(px_count * bpp, 0);
            evaluate_composite_tile_with_context(
                recipe,
                &tile_map,
                ctx,
                options.format,
                &mut comp_scratch,
                &mut out_bytes,
            )?;
            writer.write_tile(0, strip_idx, width, rows, &out_bytes)?;
            strip_idx += 1;
            cur_y += rows;
        }

        Ok(RenderStats {
            tiles_written: strip_idx,
            width,
            height,
            used_native_streaming: true,
            used_analytic_rayleigh,
            sharpened: enable_sharpen,
            prepare_elapsed: Duration::ZERO,
            render_elapsed: Duration::ZERO,
            finalize_elapsed: Duration::ZERO,
        })
    }
}

fn build_job_rows(
    width: usize,
    height: usize,
    layout: TiffLayout,
    strip_batch: usize,
) -> Vec<Vec<TileJob>> {
    let mut rows = Vec::new();
    match layout {
        TiffLayout::Tiled {
            tile_width,
            tile_height,
        } => {
            let mut ty = 0usize;
            let mut y = 0usize;
            while y < height {
                let h = (height - y).min(tile_height);
                let mut row_jobs = Vec::with_capacity(width.div_ceil(tile_width));
                let mut tx = 0usize;
                let mut x = 0usize;
                while x < width {
                    let w = (width - x).min(tile_width);
                    row_jobs.push(TileJob {
                        tx,
                        ty,
                        rect: TileRect::new(x, y, w, h),
                    });
                    x += w;
                    tx += 1;
                }
                rows.push(row_jobs);
                y += h;
                ty += 1;
            }
        }
        TiffLayout::Stripped { rows_per_strip } => {
            let mut flat = Vec::with_capacity(height.div_ceil(rows_per_strip));
            let mut ty = 0usize;
            let mut y = 0usize;
            while y < height {
                let h = (height - y).min(rows_per_strip);
                flat.push(TileJob {
                    tx: 0,
                    ty,
                    rect: TileRect::new(0, y, width, h),
                });
                y += h;
                ty += 1;
            }
            let chunk_size = strip_batch.max(1);
            let mut iter = flat.into_iter();
            loop {
                let chunk: Vec<TileJob> = iter.by_ref().take(chunk_size).collect();
                if chunk.is_empty() {
                    break;
                }
                rows.push(chunk);
            }
        }
    }
    rows
}
