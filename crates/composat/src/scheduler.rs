use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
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
    fill_tile_angles, solar_position_from_mjd, sun_earth_distance_au, AreaDefinition,
    CrsDescriptor, SatellitePosition, SolarPosition, TileAngles, DEFAULT_ANGLE_COARSE_STEP,
};
use crate::modifier::{RayleighBandSet, RayleighMode};
use crate::recipe::CompositeRecipe;
use crate::resample::{
    BandResampler, ResampleMethod, ResampleScratch, ResampleStrategy, TileCoordMap, TileRect,
};
use crate::store::BandStore;
use crate::writer::cog::downsample_tile_2x2;
use crate::writer::geotiff_encoder::{compress_block_for_layout, is_all_zero};
use crate::writer::{ImageWriter, PreparedTile, TiffLayout};

/// Resolve effective worker thread count (`0` = all available cores, minimum `1`).
pub(crate) fn resolve_thread_count(threads: usize) -> usize {
    if threads == 0 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .max(1)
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
    tile: PreparedTile,
}

/// Shared immutable inputs for evaluating one tile/strip.
#[derive(Copy, Clone)]
struct TileEvalEnv<'a> {
    recipe: &'a CompositeRecipe,
    required_bands: &'a [BandKey],
    target_area: &'a AreaDefinition,
    sun_sat: Option<(SolarPosition, SatellitePosition)>,
    angle_coarse_step: usize,
    rayleigh: Option<&'a RayleighBandSet>,
    enable_sharpen: bool,
    night_background: Option<&'a NightBackground>,
    nir_wavelength_um: f64,
    sun_earth_distance_au: f64,
    guide_wavelength_um: Option<f64>,
    format: PixelFormat,
}

impl TileEvalEnv<'_> {
    fn eval_rect(
        &self,
        rect: TileRect,
        band_planes: &[Vec<f32>],
        angles_buf: &mut TileAngles,
        comp_scratch: &mut CompositeScratch,
        out_bytes: &mut [u8],
    ) -> Result<()> {
        let px_count = rect.pixel_count();
        let angles_opt = if let Some((sun, sat)) = self.sun_sat {
            fill_tile_angles(
                self.target_area,
                rect,
                sun,
                sat,
                self.angle_coarse_step,
                angles_buf,
            );
            Some(&*angles_buf)
        } else {
            None
        };

        let mut tile_map = BandTileMap::new();
        for (bi, band) in self.required_bands.iter().enumerate() {
            tile_map.insert(band.clone(), &band_planes[bi][..px_count]);
        }

        let ctx = CompositeContext {
            tile_width: rect.width,
            tile_height: rect.height,
            angles: angles_opt,
            rayleigh: self.rayleigh,
            enable_sharpen: self.enable_sharpen,
            target_area: Some(self.target_area),
            tile_origin: (rect.x, rect.y),
            night_background: self.night_background,
            nir_wavelength_um: self.nir_wavelength_um,
            sun_earth_distance_au: self.sun_earth_distance_au,
            guide_wavelength_um: self.guide_wavelength_um,
        };

        evaluate_composite_tile_with_context(
            self.recipe,
            &tile_map,
            ctx,
            self.format,
            comp_scratch,
            out_bytes,
        )
    }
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
        let guide_wavelength_um = recipe
            .sharpen_high_res_band()
            .and_then(|b| dataset.band_meta(b).ok().map(|m| m.central_wavelength_um));

        // Resolve solar/satellite geometry once if needed by modifiers.
        let obs_mjd = dataset.obs_time_midpoint_mjd();
        let sun_sat = if recipe.requires_angles() {
            Some((solar_position_from_mjd(obs_mjd), dataset.satellite_position()))
        } else {
            None
        };
        let sun_earth_distance_au = sun_earth_distance_au(obs_mjd);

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

        let eval_env = TileEvalEnv {
            recipe,
            required_bands: &required_bands,
            target_area,
            sun_sat,
            angle_coarse_step: options.angle_coarse_step,
            rayleigh: rayleigh_set.as_deref(),
            enable_sharpen,
            night_background: options.night_background.as_deref(),
            nir_wavelength_um,
            sun_earth_distance_au,
            guide_wavelength_um,
            format: options.format,
        };

        let width = target_area.width();
        let height = target_area.height();
        let n_threads = match options.thread_pool.as_ref() {
            Some(pool) => pool.current_num_threads().max(1),
            None => resolve_thread_count(options.threads),
        };

        let jobs = build_jobs(width, height, options.layout);
        let total_jobs = jobs.len();
        let max_tile_pixels = jobs
            .iter()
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

        let encode_spec = writer.tile_encode_spec();
        let bpp = options.format.bytes_per_pixel();
        let max_tile_bytes = max_tile_pixels.saturating_mul(bpp).max(1);
        let channel_cap = if encode_spec.is_some() {
            ((32 * 1024 * 1024) / max_tile_bytes).clamp(4, (n_threads * 4).max(4))
        } else {
            ((32 * 1024 * 1024) / max_tile_bytes).clamp(2, (n_threads * 2).max(2))
        };
        let (tx, rx) = bounded::<RenderedTile>(channel_cap);
        let (recycle_tx, recycle_rx) = bounded::<Vec<u8>>(channel_cap);
        let resample_method = options.resample_method;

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
        let (write_res, prod_res): (Result<Option<(usize, Duration, Duration)>>, Result<()>) =
            std::thread::scope(|s| {
                let writer_handle = s.spawn(move || -> Result<Option<(usize, Duration, Duration)>> {
                    let mut written = 0usize;
                    for tile in rx.iter() {
                        writer.write_prepared_tile(
                            tile.tx,
                            tile.ty,
                            tile.w,
                            tile.h,
                            &tile.tile,
                        )?;
                        match tile.tile {
                            PreparedTile::Raw(bytes) => {
                                let _ = recycle_tx.try_send(bytes);
                            }
                            PreparedTile::Compressed {
                                downsampled: Some((_, _, ds_buf)),
                                ..
                            } => {
                                let _ = recycle_tx.try_send(ds_buf);
                            }
                            PreparedTile::Sparse | PreparedTile::Compressed { .. } => {}
                        }
                        written += 1;
                    }
                    if written != total_jobs {
                        return Ok(None);
                    }
                    let t_fin = Instant::now();
                    let render_elapsed = t_fin.saturating_duration_since(t_render);
                    writer.finish()?;
                    let finalize_elapsed = t_fin.elapsed();
                    Ok(Some((written, render_elapsed, finalize_elapsed)))
                });

                let worker_count = n_threads.min(total_jobs.max(1));
                let next_job = AtomicUsize::new(0);
                let abort = AtomicBool::new(false);
                let prod_res = pool.install(|| {
                    let band_count = band_resamplers.len();
                    (0..worker_count)
                        .into_par_iter()
                        .with_max_len(1)
                        .try_for_each(|_| -> Result<()> {
                            let mut res_scratch = ResampleScratch::new();
                            let mut comp_scratch = CompositeScratch::new();
                            let mut angles_buf = TileAngles::new();
                            let mut band_planes = vec![Vec::<f32>::new(); band_count];
                            let mut coord_maps = vec![TileCoordMap::empty(); num_inv_groups];
                            let mut coord_map_ready = vec![false; num_inv_groups];
                            let mut local_raw = Vec::<u8>::new();
                            let mut pad_buf = Vec::<u8>::new();
                            let mut f32_buf = Vec::<f32>::new();

                            loop {
                                if abort.load(Ordering::Relaxed) {
                                    break;
                                }
                                let idx = next_job.fetch_add(1, Ordering::Relaxed);
                                if idx >= total_jobs {
                                    break;
                                }
                                let job = &jobs[idx];
                                let px_count = job.rect.pixel_count();

                                // Compute shared inverse-projection maps once per unique source grid,
                                // reusing each `TileCoordMap`'s allocations across tiles.
                                coord_map_ready.fill(false);
                                for (bi, r) in band_resamplers.iter().enumerate() {
                                    if let Some(gid) = band_inv_group[bi] {
                                        if !coord_map_ready[gid] {
                                            if let Err(e) = coord_maps[gid].compute_into_with_scratch(
                                                r.src_area(),
                                                target_area,
                                                job.rect,
                                                resample_method,
                                                &mut res_scratch,
                                            ) {
                                                abort.store(true, Ordering::Relaxed);
                                                return Err(e);
                                            }
                                            coord_map_ready[gid] = true;
                                        }
                                    }
                                }

                                // Resample each required band into reusable per-worker `f32` planes.
                                for (bi, r) in band_resamplers.iter().enumerate() {
                                    let plane = &mut band_planes[bi];
                                    plane.resize(px_count, 0.0);
                                    let res = if let Some(gid) = band_inv_group[bi] {
                                        let map = &coord_maps[gid];
                                        r.resample_tile_with_map(
                                            map,
                                            resample_method,
                                            &mut res_scratch,
                                            &mut plane[..px_count],
                                        )
                                    } else {
                                        r.resample_tile(
                                            target_area,
                                            job.rect,
                                            resample_method,
                                            &mut res_scratch,
                                            &mut plane[..px_count],
                                        )
                                    };
                                    if let Err(e) = res {
                                        abort.store(true, Ordering::Relaxed);
                                        return Err(e);
                                    }
                                }

                                let prepared = if let Some(spec) = encode_spec {
                                    local_raw.resize(px_count * bpp, 0);
                                    if let Err(e) = eval_env.eval_rect(
                                        job.rect,
                                        &band_planes,
                                        &mut angles_buf,
                                        &mut comp_scratch,
                                        &mut local_raw,
                                    ) {
                                        abort.store(true, Ordering::Relaxed);
                                        return Err(e);
                                    }
                                    if spec.sparse_zero_tiles && is_all_zero(&local_raw) {
                                        PreparedTile::Sparse
                                    } else {
                                        let payload = match compress_block_for_layout(
                                            &local_raw,
                                            job.rect.width,
                                            job.rect.height,
                                            spec.layout,
                                            spec.compression,
                                            spec.format,
                                            idx,
                                            &mut pad_buf,
                                            &mut f32_buf,
                                        ) {
                                            Ok(p) => p,
                                            Err(e) => {
                                                abort.store(true, Ordering::Relaxed);
                                                return Err(e);
                                            }
                                        };
                                        let downsampled = if spec.downsample_2x2 {
                                            let mut ds_buf = recycle_rx.try_recv().unwrap_or_default();
                                            let (dw, dh) = downsample_tile_2x2(
                                                &local_raw,
                                                job.rect.width,
                                                job.rect.height,
                                                spec.format,
                                                &mut ds_buf,
                                            );
                                            Some((dw, dh, ds_buf))
                                        } else {
                                            None
                                        };
                                        PreparedTile::Compressed {
                                            payload,
                                            downsampled,
                                        }
                                    }
                                } else {
                                    let mut out_bytes = recycle_rx.try_recv().unwrap_or_default();
                                    out_bytes.resize(px_count * bpp, 0);
                                    if let Err(e) = eval_env.eval_rect(
                                        job.rect,
                                        &band_planes,
                                        &mut angles_buf,
                                        &mut comp_scratch,
                                        &mut out_bytes,
                                    ) {
                                        abort.store(true, Ordering::Relaxed);
                                        return Err(e);
                                    }
                                    PreparedTile::Raw(out_bytes)
                                };

                                if tx
                                    .send(RenderedTile {
                                        tx: job.tx,
                                        ty: job.ty,
                                        w: job.rect.width,
                                        h: job.rect.height,
                                        tile: prepared,
                                    })
                                    .is_err()
                                {
                                    abort.store(true, Ordering::Relaxed);
                                    return Err(ComposatError::Writer(
                                        "writer channel closed unexpectedly during render"
                                            .to_string(),
                                    ));
                                }
                            }
                            Ok(())
                        })
                });

                drop(tx);
                let write_res = writer_handle.join().unwrap_or_else(|_| {
                    Err(ComposatError::Writer("writer thread panicked".to_string()))
                });
                (write_res, prod_res)
            });

        let finalized = write_res?;
        prod_res?;
        let (written, render_elapsed, finalize_elapsed) = finalized.ok_or_else(|| {
            ComposatError::Writer(format!(
                "render ended before all {total_jobs} tiles were written"
            ))
        })?;
        debug_assert_eq!(written, total_jobs);

        Ok(RenderStats {
            tiles_written: written,
            width,
            height,
            used_analytic_rayleigh,
            sharpened: enable_sharpen,
            prepare_elapsed,
            render_elapsed,
            finalize_elapsed,
        })
    }
}

fn build_jobs(width: usize, height: usize, layout: TiffLayout) -> Vec<TileJob> {
    let mut jobs = Vec::new();
    match layout {
        TiffLayout::Tiled {
            tile_width,
            tile_height,
        } => {
            jobs.reserve(width.div_ceil(tile_width) * height.div_ceil(tile_height));
            let mut ty = 0usize;
            let mut y = 0usize;
            while y < height {
                let h = (height - y).min(tile_height);
                let mut tx = 0usize;
                let mut x = 0usize;
                while x < width {
                    let w = (width - x).min(tile_width);
                    jobs.push(TileJob {
                        tx,
                        ty,
                        rect: TileRect::new(x, y, w, h),
                    });
                    x += w;
                    tx += 1;
                }
                y += h;
                ty += 1;
            }
        }
        TiffLayout::Stripped { rows_per_strip } => {
            jobs.reserve(height.div_ceil(rows_per_strip));
            let mut ty = 0usize;
            let mut y = 0usize;
            while y < height {
                let h = (height - y).min(rows_per_strip);
                jobs.push(TileJob {
                    tx: 0,
                    ty,
                    rect: TileRect::new(0, y, width, h),
                });
                y += h;
                ty += 1;
            }
        }
    }
    jobs
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

    use super::*;
    use crate::band::{BandMeta, CalibrationLut, CalibrationTarget, PhysicalQuantity, SensorKind};
    use crate::enhancer::{ChannelStretch, ScalarEnhancement};
    use crate::reader::{BandSource, SatelliteDataset};
    use crate::recipe::{ChannelExpr, ChannelSpec, CompositeKind};
    use crate::store::BandStoreContext;

    struct MockBandSource {
        meta: BandMeta,
        fail_after_y0: bool,
    }

    impl BandSource for MockBandSource {
        fn meta(&self) -> &BandMeta {
            &self.meta
        }

        fn read_rect_raw(
            &self,
            _x: usize,
            y: usize,
            w: usize,
            h: usize,
            dst: &mut [u16],
        ) -> Result<()> {
            if self.fail_after_y0 && y > 0 {
                return Err(ComposatError::Store(
                    "simulated band read failure".to_string(),
                ));
            }
            dst[..w * h].fill(100);
            Ok(())
        }

        fn build_calibrator(
            &self,
            _mode: CalibMode,
            _target: CalibrationTarget,
        ) -> Result<CalibrationLut> {
            Ok(CalibrationLut::from_fn(
                self.meta.key.clone(),
                self.meta.quantity,
                |c| c as f32,
            ))
        }
    }

    struct MockDataset {
        meta: BandMeta,
        source: Arc<MockBandSource>,
    }

    impl SatelliteDataset for MockDataset {
        fn sensor(&self) -> SensorKind {
            SensorKind::Ahi
        }

        fn platform(&self) -> &str {
            "mock"
        }

        fn obs_time_midpoint_mjd(&self) -> f64 {
            60000.0
        }

        fn satellite_position(&self) -> SatellitePosition {
            SatellitePosition {
                lon_deg: 140.7,
                lat_deg: 0.0,
                r_s_km: 42164.0,
                r_eq_km: 6378.137,
                r_pol_km: 6356.7523,
            }
        }

        fn available_bands(&self) -> Vec<BandKey> {
            vec![self.meta.key.clone()]
        }

        fn band_meta(&self, band: &BandKey) -> Result<&BandMeta> {
            if band == &self.meta.key {
                Ok(&self.meta)
            } else {
                Err(ComposatError::Store(format!("unknown band {band}")))
            }
        }

        fn open_band(
            &self,
            _band: &BandKey,
            _store_ctx: &BandStoreContext,
        ) -> Result<Arc<dyn BandSource>> {
            Ok(Arc::clone(&self.source) as Arc<dyn BandSource>)
        }
    }

    enum WriteBehavior {
        Ok,
        ErrFirstTile,
        PanicFirstTile,
    }

    struct MockWriter {
        write_behavior: WriteBehavior,
        finish_called: Arc<AtomicBool>,
        finish_err: Option<&'static str>,
    }

    impl ImageWriter for MockWriter {
        fn write_tile(
            &mut self,
            _tx: usize,
            _ty: usize,
            _w: usize,
            _h: usize,
            _data: &[u8],
        ) -> Result<()> {
            match self.write_behavior {
                WriteBehavior::Ok => Ok(()),
                WriteBehavior::ErrFirstTile => {
                    Err(ComposatError::Writer("simulated disk full".to_string()))
                }
                WriteBehavior::PanicFirstTile => panic!("simulated writer panic"),
            }
        }

        fn finish(self: Box<Self>) -> Result<()> {
            self.finish_called.store(true, Ordering::SeqCst);
            if let Some(msg) = self.finish_err {
                Err(ComposatError::Writer(msg.to_string()))
            } else {
                Ok(())
            }
        }
    }

    fn make_fixture(fail_after_y0: bool) -> (BandStore, CompositeRecipe, AreaDefinition, ScheduleOptions) {
        let area = AreaDefinition::from_lonlat_bbox(
            "mock_area",
            "EPSG:4326",
            [100.0, 0.0, 110.0, 10.0],
            128,
            128,
        )
        .unwrap();
        let band_key = BandKey::new("B13");
        let meta = BandMeta {
            key: band_key.clone(),
            area: area.clone(),
            central_wavelength_um: 10.4,
            nominal_resolution_m: 2000,
            quantity: PhysicalQuantity::BrightnessTemperatureK,
        };
        let source = Arc::new(MockBandSource {
            meta: meta.clone(),
            fail_after_y0,
        });
        let dataset = Arc::new(MockDataset { meta, source });
        let store = BandStore::new(dataset, crate::store::BandStoreMode::auto());
        let recipe = CompositeRecipe {
            name: "mock_b13".to_string(),
            description: "mock single band".to_string(),
            native_resolution_m: None,
            calibration: CalibrationTarget::Physical,
            kind: CompositeKind::SingleBand {
                channel: ChannelSpec {
                    expr: ChannelExpr::Band(band_key),
                    modifiers: Vec::new(),
                },
                enhancement: ScalarEnhancement::Linear(ChannelStretch::new(0.0, 300.0, 1.0)),
            },
        };
        let opts = ScheduleOptions {
            layout: TiffLayout::Tiled {
                tile_width: 16,
                tile_height: 16,
            },
            threads: 2,
            format: PixelFormat::Gray8 { nodata: 0 },
            ..Default::default()
        };
        (store, recipe, area, opts)
    }

    #[test]
    fn writer_tile_error_not_masked_by_channel_close() {
        let (store, recipe, area, opts) = make_fixture(false);
        let finish_called = Arc::new(AtomicBool::new(false));
        let writer = Box::new(MockWriter {
            write_behavior: WriteBehavior::ErrFirstTile,
            finish_called: Arc::clone(&finish_called),
            finish_err: None,
        });

        let err = TileScheduler::render_composite(&store, &recipe, &area, writer, opts)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("simulated disk full"),
            "expected writer error, got: {err}"
        );
        assert!(
            !err.contains("channel closed"),
            "writer error must not be masked by channel close: {err}"
        );
        assert!(!finish_called.load(Ordering::SeqCst));
    }

    #[test]
    fn writer_panic_not_masked_by_channel_close() {
        let (store, recipe, area, opts) = make_fixture(false);
        let finish_called = Arc::new(AtomicBool::new(false));
        let writer = Box::new(MockWriter {
            write_behavior: WriteBehavior::PanicFirstTile,
            finish_called: Arc::clone(&finish_called),
            finish_err: None,
        });

        let err = TileScheduler::render_composite(&store, &recipe, &area, writer, opts)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("writer thread panicked"),
            "expected panic error, got: {err}"
        );
        assert!(
            !err.contains("channel closed"),
            "writer panic must not be masked by channel close: {err}"
        );
        assert!(!finish_called.load(Ordering::SeqCst));
    }

    #[test]
    fn producer_error_skips_writer_finish_and_preserves_root_error() {
        let (store, recipe, area, opts) = make_fixture(true);
        let finish_called = Arc::new(AtomicBool::new(false));
        let writer = Box::new(MockWriter {
            write_behavior: WriteBehavior::Ok,
            finish_called: Arc::clone(&finish_called),
            finish_err: Some("incomplete output"),
        });

        let err = TileScheduler::render_composite(&store, &recipe, &area, writer, opts)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("simulated band read failure"),
            "expected producer error, got: {err}"
        );
        assert!(
            !err.contains("incomplete output"),
            "producer error must not be masked by writer finish error: {err}"
        );
        assert!(
            !finish_called.load(Ordering::SeqCst),
            "writer.finish() must not be called when render aborted early"
        );
    }

    #[test]
    fn buffer_recycling_handles_mixed_full_and_partial_edge_tiles() {
        let (store, recipe, _full_area, opts) = make_fixture(false);
        let target_area = AreaDefinition::from_lonlat_bbox(
            "partial_target",
            "EPSG:4326",
            [101.0, 1.0, 109.0, 9.0],
            50,
            36,
        )
        .unwrap();

        type RecordedTiles = Arc<std::sync::Mutex<Vec<(usize, usize, usize, usize, Vec<u8>)>>>;
        let recorded: RecordedTiles = Arc::new(std::sync::Mutex::new(Vec::new()));
        struct RecordingWriter {
            tiles: RecordedTiles,
        }
        impl ImageWriter for RecordingWriter {
            fn write_tile(
                &mut self,
                tx: usize,
                ty: usize,
                w: usize,
                h: usize,
                data: &[u8],
            ) -> Result<()> {
                self.tiles
                    .lock()
                    .unwrap()
                    .push((tx, ty, w, h, data.to_vec()));
                Ok(())
            }
            fn finish(self: Box<Self>) -> Result<()> {
                Ok(())
            }
        }

        let writer = Box::new(RecordingWriter {
            tiles: Arc::clone(&recorded),
        });
        let stats = TileScheduler::render_composite(&store, &recipe, &target_area, writer, opts)
            .unwrap();
        // 50 / 16 = 4 cols (16,16,16,2), 36 / 16 = 3 rows (16,16,4) -> 12 tiles
        assert_eq!(stats.tiles_written, 12);
        let tiles = recorded.lock().unwrap();
        assert_eq!(tiles.len(), 12);
        let expected_px = ((100.0f32 / 300.0) * 255.0 + 0.5) as u8;
        for &(tx, ty, w, h, ref bytes) in tiles.iter() {
            let exp_w = if tx == 3 { 2 } else { 16 };
            let exp_h = if ty == 2 { 4 } else { 16 };
            assert_eq!((w, h), (exp_w, exp_h), "tile ({tx},{ty}) size mismatch");
            assert_eq!(bytes.len(), exp_w * exp_h);
            assert!(
                bytes.iter().all(|&b| b == expected_px),
                "tile ({tx},{ty}) pixel value mismatch"
            );
        }
    }
}
