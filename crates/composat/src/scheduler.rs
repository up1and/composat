use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crossbeam_channel::bounded;
use rayon::prelude::*;

use crate::band::{BandKey, CalibMode, CalibrationTarget};
use crate::compositor::{
    evaluate_composite_tile_with_context, BandTileMap, CompositeContext, CompositeScratch,
    NightBackground,
};
use crate::enhancer::PixelFormat;
use crate::error::{ComposatError, Result};
use crate::geo::{
    fill_tile_angles, solar_position_from_mjd, sun_earth_distance_au, AreaDefinition,
    CrsDescriptor, TileAngles, DEFAULT_ANGLE_COARSE_STEP,
};
use crate::modifier::{RayleighBandSet, RayleighMode};
use crate::recipe::CompositeRecipe;
use crate::resample::{
    area_fingerprint, BandResampler, ResampleMethod, ResampleScratch, ResampleStrategy,
    TileCoordMap, TileCoordMapCache, TileRect,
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
    /// Optional shared inverse-projection `TileCoordMap` cache reused across renders.
    pub coord_map_cache: Option<Arc<TileCoordMapCache>>,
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
            coord_map_cache: None,
            allow_sharpen: true,
            angle_coarse_step: DEFAULT_ANGLE_COARSE_STEP,
            night_background: None,
        }
    }
}

/// Per-composite specification for [`TileScheduler::render_batch`].
pub struct BatchCompositeTarget<'a> {
    pub recipe: &'a CompositeRecipe,
    pub writer: Box<dyn ImageWriter>,
    pub format: PixelFormat,
    pub calib_mode: CalibMode,
    pub rayleigh_mode: RayleighMode,
    pub lut_dir: Option<PathBuf>,
    pub rayleigh_set: Option<Arc<RayleighBandSet>>,
    pub allow_sharpen: bool,
}

/// Shared execution configuration for [`TileScheduler::render_batch`].
#[derive(Clone, Debug)]
pub struct BatchScheduleOptions {
    pub layout: TiffLayout,
    pub resample_method: ResampleMethod,
    /// Number of worker threads (`0` = auto).
    pub threads: usize,
    /// Optional shared Rayon thread pool; skips creating/destroying a pool when `Some`.
    pub thread_pool: Option<Arc<rayon::ThreadPool>>,
    pub angle_coarse_step: usize,
    pub night_background: Option<Arc<NightBackground>>,
    /// Optional shared inverse-projection `TileCoordMap` cache reused across renders/batches.
    pub coord_map_cache: Option<Arc<TileCoordMapCache>>,
}

impl Default for BatchScheduleOptions {
    fn default() -> Self {
        Self {
            layout: TiffLayout::default(),
            resample_method: ResampleMethod::Bilinear,
            threads: 0,
            thread_pool: None,
            angle_coarse_step: DEFAULT_ANGLE_COARSE_STEP,
            night_background: None,
            coord_map_cache: None,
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

/// Target ground resolution in whole meters for selecting native multi-resolution band variants.
pub(crate) fn target_resolution_m(area: &AreaDefinition) -> u32 {
    let px_m = target_pixel_size_m(area);
    if px_m.is_finite() && px_m > 0.0 {
        px_m.round().clamp(1.0, u32::MAX as f64) as u32
    } else {
        0
    }
}

struct TileJob {
    tx: usize,
    ty: usize,
    rect: TileRect,
}

struct RenderedBatchTile {
    tx: usize,
    ty: usize,
    w: usize,
    h: usize,
    tile: PreparedTile,
}

/// Shared immutable inputs for evaluating one composite target inside a tile/strip.
struct TileEvalEnv<'a> {
    recipe: &'a CompositeRecipe,
    band_slots: Vec<(BandKey, usize)>,
    requires_angles: bool,
    target_area: &'a AreaDefinition,
    rayleigh: Option<Arc<RayleighBandSet>>,
    enable_sharpen: bool,
    sharpen_ratio: usize,
    night_background: Option<&'a NightBackground>,
    nir_wavelength_um: f64,
    sun_earth_distance_au: f64,
    guide_wavelength_um: Option<f64>,
    format: PixelFormat,
}

impl<'a> TileEvalEnv<'a> {
    fn eval_rect(
        &'a self,
        rect: TileRect,
        band_planes: &'a [Vec<f32>],
        angles_opt: Option<&'a TileAngles>,
        comp_scratch: &mut CompositeScratch,
        out_bytes: &mut [u8],
    ) -> Result<()> {
        let px_count = rect.pixel_count();
        let mut tile_map = BandTileMap::new();
        for (band, slot) in &self.band_slots {
            tile_map.insert_ref(band, &band_planes[*slot][..px_count]);
        }

        let ctx = CompositeContext {
            tile_width: rect.width,
            tile_height: rect.height,
            angles: if self.requires_angles { angles_opt } else { None },
            rayleigh: self.rayleigh.as_deref(),
            enable_sharpen: self.enable_sharpen,
            sharpen_ratio: self.sharpen_ratio,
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
        writer: Box<dyn ImageWriter>,
        options: ScheduleOptions,
    ) -> Result<RenderStats> {
        let target = BatchCompositeTarget {
            recipe,
            writer,
            format: options.format,
            calib_mode: options.calib_mode,
            rayleigh_mode: options.rayleigh_mode,
            lut_dir: options.lut_dir,
            rayleigh_set: options.rayleigh_set,
            allow_sharpen: options.allow_sharpen,
        };
        let batch_opts = BatchScheduleOptions {
            layout: options.layout,
            resample_method: options.resample_method,
            threads: options.threads,
            thread_pool: options.thread_pool,
            angle_coarse_step: options.angle_coarse_step,
            night_background: options.night_background,
            coord_map_cache: options.coord_map_cache,
        };
        let mut results = Self::render_batch(store, target_area, vec![target], batch_opts)?;
        Ok(results.pop().expect("single-target batch returns one RenderStats"))
    }

    /// Render one or more composites sharing the same `target_area`, `layout`, and `resample_method`
    /// in a single fused pass: each inverse-projection `TileCoordMap`, unique calibrated band plane,
    /// and tile angle buffer is computed once per tile and reused across all dependent composites.
    pub fn render_batch(
        store: &BandStore,
        target_area: &AreaDefinition,
        targets: Vec<BatchCompositeTarget<'_>>,
        options: BatchScheduleOptions,
    ) -> Result<Vec<RenderStats>> {
        if targets.is_empty() {
            return Ok(Vec::new());
        }

        let t_prep = Instant::now();
        let num_targets = targets.len();
        let dataset = store.dataset();
        let obs_mjd = dataset.obs_time_midpoint_mjd();
        let sun_earth_distance_au = sun_earth_distance_au(obs_mjd);
        let target_px_m = target_pixel_size_m(target_area);
        let target_res_m = target_resolution_m(target_area);

        // Deduplicate required bands by `(BandKey, CalibMode, CalibrationTarget)` so recipes
        // with different calibration modes or targets never alias each other's planes.
        let mut unique_band_specs: Vec<(BandKey, CalibMode, CalibrationTarget)> = Vec::new();
        let mut envs: Vec<TileEvalEnv<'_>> = Vec::with_capacity(num_targets);
        let mut writers: Vec<Box<dyn ImageWriter>> = Vec::with_capacity(num_targets);
        let mut used_analytic = Vec::with_capacity(num_targets);
        let mut sharpened = Vec::with_capacity(num_targets);
        let mut any_requires_angles = false;

        for target in targets {
            let required_bands = target.recipe.required_bands();
            if required_bands.is_empty() {
                return Err(ComposatError::Recipe(format!(
                    "composite '{}' requires no bands",
                    target.recipe.name
                )));
            }
            let calib_target = target.recipe.calibration_target();
            let mut band_slots = Vec::with_capacity(required_bands.len());
            let mut wavelengths_um = Vec::with_capacity(required_bands.len());
            for band in &required_bands {
                let meta = dataset.band_meta_for_resolution(band, target_res_m)?;
                wavelengths_um.push((band.clone(), meta.central_wavelength_um));
                let spec = (band.clone(), target.calib_mode, calib_target);
                let slot = if let Some(idx) = unique_band_specs.iter().position(|s| s == &spec) {
                    idx
                } else {
                    let idx = unique_band_specs.len();
                    unique_band_specs.push(spec);
                    idx
                };
                band_slots.push((band.clone(), slot));
            }
            let nir_wavelength_um = target
                .recipe
                .nir_reflectance_band()
                .and_then(|nir| dataset.band_meta_for_resolution(nir, target_res_m).ok().map(|m| m.central_wavelength_um))
                .unwrap_or(3.885);
            let guide_wavelength_um = target
                .recipe
                .sharpen_high_res_band()
                .and_then(|b| dataset.band_meta_for_resolution(b, target_res_m).ok().map(|m| m.central_wavelength_um));

            let requires_angles = target.recipe.requires_angles();
            any_requires_angles |= requires_angles;

            let rayleigh_bands = target.recipe.rayleigh_bands();
            let rayleigh_set: Option<Arc<RayleighBandSet>> = if !rayleigh_bands.is_empty() {
                match target.rayleigh_set {
                    Some(preloaded) => Some(preloaded),
                    None => Some(Arc::new(RayleighBandSet::load_for_bands(
                        dataset.sensor(),
                        &rayleigh_bands,
                        target.recipe.atmosphere(),
                        target.rayleigh_mode,
                        target.lut_dir.as_deref(),
                        &wavelengths_um,
                    )?)),
                }
            } else {
                None
            };
            let is_analytic = rayleigh_set
                .as_deref()
                .is_some_and(RayleighBandSet::used_analytic_fallback);
            let (enable_sharpen, sharpen_ratio) = if target.allow_sharpen && target.recipe.sharpen_enabled() {
                let guide_res = target
                    .recipe
                    .sharpen_high_res_band()
                    .and_then(|b| dataset.band_meta_for_resolution(b, target_res_m).ok())
                    .map(|m| m.nominal_resolution_m);
                let max_rgb_res = target
                    .recipe
                    .sharpen_rgb_bands()
                    .iter()
                    .filter_map(|b| dataset.band_meta_for_resolution(b, target_res_m).ok())
                    .map(|m| m.nominal_resolution_m)
                    .max();
                match (guide_res, max_rgb_res) {
                    (Some(g), Some(m)) if g > 0 && g < m && target_px_m <= (g as f64) * 1.5 => {
                        let ratio = ((m as f64) / (g as f64)).round().max(2.0) as usize;
                        (true, ratio)
                    }
                    _ => (false, 1),
                }
            } else {
                (false, 1)
            };

            used_analytic.push(is_analytic);
            sharpened.push(enable_sharpen);
            writers.push(target.writer);
            envs.push(TileEvalEnv {
                recipe: target.recipe,
                band_slots,
                requires_angles,
                target_area,
                rayleigh: rayleigh_set,
                enable_sharpen,
                sharpen_ratio,
                night_background: options.night_background.as_deref(),
                nir_wavelength_um,
                sun_earth_distance_au,
                guide_wavelength_um,
                format: target.format,
            });
        }

        let sun_sat = any_requires_angles
            .then(|| (solar_position_from_mjd(obs_mjd), dataset.satellite_position()));

        let width = target_area.width();
        let height = target_area.height();
        let n_threads = match options.thread_pool.as_ref() {
            Some(pool) => pool.current_num_threads().max(1),
            None => resolve_thread_count(options.threads),
        };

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

        // Open unique band resamplers in parallel when multiple unique bands are needed.
        let band_resamplers: Vec<BandResampler> = if unique_band_specs.len() > 1 {
            pool.install(|| {
                unique_band_specs
                    .par_iter()
                    .map(|(band, calib_mode, calib_target)| {
                        BandResampler::new_for_resolution(store, band, *calib_mode, *calib_target, target_res_m)
                    })
                    .collect::<Result<Vec<_>>>()
            })?
        } else {
            let (band, calib_mode, calib_target) = &unique_band_specs[0];
            vec![BandResampler::new_for_resolution(
                store,
                band,
                *calib_mode,
                *calib_target,
                target_res_m,
            )?]
        };

        let jobs = build_jobs(width, height, options.layout);
        let total_jobs = jobs.len();
        let max_tile_pixels = jobs
            .iter()
            .map(|j| j.rect.pixel_count())
            .max()
            .unwrap_or(1);

        // Assign each unique band an inverse-projection grid group by full grid equality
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

        let coord_cache = options
            .coord_map_cache
            .as_deref()
            .filter(|c| c.is_enabled());
        let (dst_grid_id, src_grid_ids) = if coord_cache.is_some() {
            let dst_id = area_fingerprint(target_area);
            let src_ids = inv_group_areas
                .iter()
                .map(area_fingerprint)
                .collect::<Vec<_>>();
            (dst_id, src_ids)
        } else {
            (0u128, Vec::new())
        };

        let encode_specs: Vec<_> = writers.iter().map(|w| w.tile_encode_spec()).collect();
        let bpps: Vec<usize> = envs.iter().map(|e| e.format.bytes_per_pixel()).collect();
        let any_encoded = encode_specs.iter().any(Option::is_some);
        let max_bpp = bpps.iter().copied().max().unwrap_or(1);
        let max_tile_bytes = max_tile_pixels.saturating_mul(max_bpp).max(1);
        let per_writer_cap = if any_encoded {
            ((32 * 1024 * 1024) / (max_tile_bytes.saturating_mul(num_targets))).clamp(4, (n_threads * 4).max(4))
        } else {
            ((32 * 1024 * 1024) / (max_tile_bytes.saturating_mul(num_targets))).clamp(2, (n_threads * 2).max(2))
        };
        let mut txs = Vec::with_capacity(num_targets);
        let mut rxs = Vec::with_capacity(num_targets);
        for _ in 0..num_targets {
            let (tx, rx) = bounded::<RenderedBatchTile>(per_writer_cap);
            txs.push(tx);
            rxs.push(rx);
        }
        let (recycle_tx, recycle_rx) = bounded::<Vec<u8>>(per_writer_cap.saturating_mul(num_targets).max(2));
        let resample_method = options.resample_method;
        let angle_coarse_step = options.angle_coarse_step;

        let prepare_elapsed = t_prep.elapsed();
        let t_render = Instant::now();
        let (write_results, prod_res): (
            Vec<Result<Option<(Box<dyn ImageWriter>, usize, Duration)>>>,
            Result<()>,
        ) = std::thread::scope(|s| {
            let mut writer_handles = Vec::with_capacity(num_targets);
            for (writer, rx) in writers.into_iter().zip(rxs.into_iter()) {
                let recycle_tx = recycle_tx.clone();
                writer_handles.push(s.spawn(move || -> Result<Option<(Box<dyn ImageWriter>, usize, Duration)>> {
                    let mut writer = writer;
                    let mut written = 0usize;
                    for msg in rx.iter() {
                        if let Err(e) = writer.write_prepared_tile(msg.tx, msg.ty, msg.w, msg.h, &msg.tile) {
                            writer.abort();
                            return Err(e);
                        }
                        match msg.tile {
                            PreparedTile::Raw(bytes) => { let _ = recycle_tx.try_send(bytes); }
                            PreparedTile::Compressed { downsampled: Some((_, _, ds_buf)), .. } => {
                                let _ = recycle_tx.try_send(ds_buf);
                            }
                            PreparedTile::Sparse | PreparedTile::Compressed { .. } => {}
                        }
                        written += 1;
                    }
                    if written != total_jobs {
                        writer.abort();
                        return Ok(None);
                    }
                    Ok(Some((writer, written, t_render.elapsed())))
                }));
            }
            drop(recycle_tx);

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
                        let mut local_coord_maps = if coord_cache.is_none() {
                            vec![TileCoordMap::empty(); num_inv_groups]
                        } else {
                            Vec::new()
                        };
                        let mut cached_coord_maps: Vec<Option<Arc<TileCoordMap>>> =
                            if coord_cache.is_some() {
                                vec![None; num_inv_groups]
                            } else {
                                Vec::new()
                            };
                        let mut coord_map_ready = vec![false; num_inv_groups];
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

                            // Compute or fetch shared inverse-projection maps once per unique source grid.
                            coord_map_ready.fill(false);
                            for (bi, r) in band_resamplers.iter().enumerate() {
                                if let Some(gid) = band_inv_group[bi] {
                                    if !coord_map_ready[gid] {
                                        let map_res = if let Some(cache) = coord_cache {
                                            cache
                                                .get_or_compute_with_ids(
                                                    src_grid_ids[gid],
                                                    dst_grid_id,
                                                    r.src_area(),
                                                    target_area,
                                                    job.rect,
                                                    resample_method,
                                                    &mut res_scratch,
                                                )
                                                .map(|m| { cached_coord_maps[gid] = Some(m); })
                                        } else {
                                            local_coord_maps[gid].compute_into_with_scratch(
                                                r.src_area(),
                                                target_area,
                                                job.rect,
                                                resample_method,
                                                &mut res_scratch,
                                            )
                                        };
                                        if let Err(e) = map_res {
                                            abort.store(true, Ordering::Relaxed);
                                            return Err(e);
                                        }
                                        coord_map_ready[gid] = true;
                                    }
                                }
                            }

                            // Resample each unique required band once into reusable per-worker `f32` planes.
                            for (bi, r) in band_resamplers.iter().enumerate() {
                                let plane = &mut band_planes[bi];
                                plane.resize(px_count, 0.0);
                                let res = if let Some(gid) = band_inv_group[bi] {
                                    let map: &TileCoordMap = if coord_cache.is_some() {
                                        cached_coord_maps[gid].as_deref().expect("coord map populated")
                                    } else {
                                        &local_coord_maps[gid]
                                    };
                                    r.resample_tile_with_map(map, resample_method, &mut res_scratch, &mut plane[..px_count])
                                } else {
                                    r.resample_tile(target_area, job.rect, resample_method, &mut res_scratch, &mut plane[..px_count])
                                };
                                if let Err(e) = res {
                                    abort.store(true, Ordering::Relaxed);
                                    return Err(e);
                                }
                            }

                            let angles_opt = sun_sat.map(|(sun, sat)| {
                                fill_tile_angles(target_area, job.rect, sun, sat, angle_coarse_step, &mut angles_buf);
                                &angles_buf
                            });

                            for ci in 0..num_targets {
                                if abort.load(Ordering::Relaxed) {
                                    return Ok(());
                                }
                                let mut buf = recycle_rx.try_recv().unwrap_or_default();
                                buf.resize(px_count * bpps[ci], 0);
                                if let Err(e) = envs[ci].eval_rect(job.rect, &band_planes, angles_opt, &mut comp_scratch, &mut buf) {
                                    abort.store(true, Ordering::Relaxed);
                                    return Err(e);
                                }
                                let prepared = if let Some(spec) = encode_specs[ci] {
                                    if spec.sparse_zero_tiles && is_all_zero(&buf) {
                                        PreparedTile::Sparse
                                    } else {
                                        let payload = match compress_block_for_layout(
                                            &buf, job.rect.width, job.rect.height,
                                            spec.layout, spec.compression, spec.format, idx,
                                            &mut pad_buf, &mut f32_buf,
                                        ) {
                                            Ok(p) => p,
                                            Err(e) => { abort.store(true, Ordering::Relaxed); return Err(e); }
                                        };
                                        let downsampled = spec.downsample_2x2.then(|| {
                                            let mut ds_buf = recycle_rx.try_recv().unwrap_or_default();
                                            let (dw, dh) = downsample_tile_2x2(&buf, job.rect.width, job.rect.height, spec.format, &mut ds_buf);
                                            (dw, dh, ds_buf)
                                        });
                                        PreparedTile::Compressed { payload, downsampled }
                                    }
                                } else {
                                    PreparedTile::Raw(buf)
                                };

                                if txs[ci]
                                    .send(RenderedBatchTile {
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
                                        "writer channel closed unexpectedly during render".to_string(),
                                    ));
                                }
                            }
                        }
                        Ok(())
                    })
            });

            drop(txs);
            let write_results = writer_handles
                .into_iter()
                .map(|h| {
                    h.join().unwrap_or_else(|_| {
                        Err(ComposatError::Writer("writer thread panicked".to_string()))
                    })
                })
                .collect();
            (write_results, prod_res)
        });

        let mut writers_ready = Vec::with_capacity(num_targets);
        let mut first_write_err: Option<ComposatError> = None;
        for res in write_results {
            match res {
                Ok(Some(item)) => writers_ready.push(item),
                Ok(None) => {}
                Err(e) => {
                    if first_write_err.is_none() {
                        first_write_err = Some(e);
                    }
                }
            }
        }
        if let Some(err) = first_write_err {
            for (w, _, _) in writers_ready { w.abort(); }
            return Err(err);
        }
        if let Err(err) = prod_res {
            for (w, _, _) in writers_ready { w.abort(); }
            return Err(err);
        }
        if writers_ready.len() != num_targets {
            for (w, _, _) in writers_ready { w.abort(); }
            return Err(ComposatError::Writer(format!(
                "render ended before all {} tiles were written",
                total_jobs * num_targets
            )));
        }

        let finalize_durations: Vec<Duration> = pool.install(|| {
            writers_ready
                .into_par_iter()
                .map(|(w, written, render_elapsed)| {
                    let t_fin = Instant::now();
                    w.finish()?;
                    Ok((written, render_elapsed, t_fin.elapsed()))
                })
                .collect::<Result<Vec<(usize, Duration, Duration)>>>()
        })?
        .into_iter()
        .enumerate()
        .map(|(ci, (written, render_elapsed, fin))| {
            debug_assert_eq!(written, total_jobs);
            let _ = render_elapsed;
            let _ = ci;
            fin
        })
        .collect();
        let render_elapsed = t_render.elapsed();

        Ok((0..num_targets)
            .map(|ci| RenderStats {
                tiles_written: total_jobs,
                width,
                height,
                used_analytic_rayleigh: used_analytic[ci],
                sharpened: sharpened[ci],
                prepare_elapsed,
                render_elapsed,
                finalize_elapsed: finalize_durations[ci],
            })
            .collect())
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
    use crate::geo::SatellitePosition;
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
    fn scheduler_error_propagation_never_masked_and_skips_finish() {
        for (fail_prod, behavior, finish_err, expect_msg, forbid_msg) in [
            (false, WriteBehavior::ErrFirstTile, None, "simulated disk full", "channel closed"),
            (false, WriteBehavior::PanicFirstTile, None, "writer thread panicked", "channel closed"),
            (true, WriteBehavior::Ok, Some("incomplete output"), "simulated band read failure", "incomplete output"),
        ] {
            let (store, recipe, area, opts) = make_fixture(fail_prod);
            let finish_called = Arc::new(AtomicBool::new(false));
            let writer = Box::new(MockWriter { write_behavior: behavior, finish_called: Arc::clone(&finish_called), finish_err });
            let err = TileScheduler::render_composite(&store, &recipe, &area, writer, opts).unwrap_err().to_string();
            assert!(err.contains(expect_msg) && !err.contains(forbid_msg), "err={err}");
            assert!(!finish_called.load(Ordering::SeqCst));
        }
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

    #[test]
    fn render_batch_shares_band_reads_and_matches_single_renders() {
        struct CountingSource {
            meta: BandMeta,
            reads: Arc<AtomicUsize>,
            fail_after_y0: bool,
        }
        impl BandSource for CountingSource {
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
                self.reads.fetch_add(1, Ordering::SeqCst);
                if self.fail_after_y0 && y > 0 {
                    return Err(ComposatError::Store("batch band read failed".to_string()));
                }
                dst[..w * h].fill(100);
                Ok(())
            }
            fn build_calibrator(
                &self,
                _mode: CalibMode,
                target: CalibrationTarget,
            ) -> Result<CalibrationLut> {
                let scale = match target {
                    CalibrationTarget::Physical => 1.0f32,
                    CalibrationTarget::Radiance => 2.0f32,
                };
                Ok(CalibrationLut::from_fn(
                    self.meta.key.clone(),
                    self.meta.quantity,
                    move |c| c as f32 * scale,
                ))
            }
        }
        struct CountingDataset {
            meta: BandMeta,
            source: Arc<CountingSource>,
        }
        impl SatelliteDataset for CountingDataset {
            fn sensor(&self) -> SensorKind { SensorKind::Ahi }
            fn platform(&self) -> &str { "mock" }
            fn obs_time_midpoint_mjd(&self) -> f64 { 60000.0 }
            fn satellite_position(&self) -> SatellitePosition {
                SatellitePosition {
                    lon_deg: 140.7,
                    lat_deg: 0.0,
                    r_s_km: 42164.0,
                    r_eq_km: 6378.137,
                    r_pol_km: 6356.7523,
                }
            }
            fn available_bands(&self) -> Vec<BandKey> { vec![self.meta.key.clone()] }
            fn band_meta(&self, band: &BandKey) -> Result<&BandMeta> {
                if band == &self.meta.key { Ok(&self.meta) }
                else { Err(ComposatError::Store(format!("unknown band {band}"))) }
            }
            fn open_band(&self, _band: &BandKey, _ctx: &BandStoreContext) -> Result<Arc<dyn BandSource>> {
                Ok(Arc::clone(&self.source) as Arc<dyn BandSource>)
            }
        }

        type RecordedMap = Arc<std::sync::Mutex<std::collections::BTreeMap<(usize, usize), Vec<u8>>>>;
        struct MapWriter(RecordedMap);
        impl ImageWriter for MapWriter {
            fn write_tile(&mut self, tx: usize, ty: usize, _w: usize, _h: usize, data: &[u8]) -> Result<()> {
                self.0.lock().unwrap().insert((tx, ty), data.to_vec());
                Ok(())
            }
            fn finish(self: Box<Self>) -> Result<()> { Ok(()) }
        }

        let area = AreaDefinition::from_lonlat_bbox("batch_area", "EPSG:4326", [100.0, 0.0, 110.0, 10.0], 64, 64).unwrap();
        let band_key = BandKey::new("B13");
        let meta = BandMeta {
            key: band_key.clone(),
            area: area.clone(),
            central_wavelength_um: 10.4,
            nominal_resolution_m: 2000,
            quantity: PhysicalQuantity::BrightnessTemperatureK,
        };
        let make_recipe = |name: &str, target: CalibrationTarget| CompositeRecipe {
            name: name.to_string(),
            description: name.to_string(),
            native_resolution_m: None,
            calibration: target,
            kind: CompositeKind::SingleBand {
                channel: ChannelSpec {
                    expr: ChannelExpr::Band(band_key.clone()),
                    modifiers: Vec::new(),
                },
                enhancement: ScalarEnhancement::Linear(ChannelStretch::new(0.0, 300.0, 1.0)),
            },
        };
        let r_phys1 = make_recipe("phys1", CalibrationTarget::Physical);
        let r_phys2 = make_recipe("phys2", CalibrationTarget::Physical);
        let r_rad = make_recipe("rad", CalibrationTarget::Radiance);

        let reads_single = Arc::new(AtomicUsize::new(0));
        let store_single = BandStore::new(
            Arc::new(CountingDataset {
                meta: meta.clone(),
                source: Arc::new(CountingSource { meta: meta.clone(), reads: Arc::clone(&reads_single), fail_after_y0: false }),
            }),
            crate::store::BandStoreMode::Auto { spill_dir: None, lru_budget_bytes: 0 },
        );
        let layout = TiffLayout::Tiled { tile_width: 32, tile_height: 32 }; // 2x2 = 4 tiles
        let single_maps: Vec<RecordedMap> = [&r_phys1, &r_phys2, &r_rad]
            .into_iter()
            .map(|r| {
                let m = Arc::new(std::sync::Mutex::new(std::collections::BTreeMap::new()));
                TileScheduler::render_composite(
                    &store_single,
                    r,
                    &area,
                    Box::new(MapWriter(Arc::clone(&m))),
                    ScheduleOptions {
                        layout,
                        format: PixelFormat::Gray8 { nodata: 0 },
                        threads: 2,
                        ..Default::default()
                    },
                )
                .unwrap();
                m
            })
            .collect();
        // 3 composites x 4 tiles = 12 raw reads when uncached and un-fused.
        assert_eq!(reads_single.load(Ordering::SeqCst), 12);

        let reads_batch = Arc::new(AtomicUsize::new(0));
        let store_batch = BandStore::new(
            Arc::new(CountingDataset {
                meta: meta.clone(),
                source: Arc::new(CountingSource { meta, reads: Arc::clone(&reads_batch), fail_after_y0: false }),
            }),
            crate::store::BandStoreMode::Auto { spill_dir: None, lru_budget_bytes: 0 },
        );
        let batch_maps: Vec<RecordedMap> = (0..3).map(|_| Arc::new(std::sync::Mutex::new(std::collections::BTreeMap::new()))).collect();
        let targets = [&r_phys1, &r_phys2, &r_rad]
            .into_iter()
            .zip(batch_maps.iter())
            .map(|(recipe, m)| BatchCompositeTarget {
                recipe,
                writer: Box::new(MapWriter(Arc::clone(m))),
                format: PixelFormat::Gray8 { nodata: 0 },
                calib_mode: CalibMode::Nominal,
                rayleigh_mode: RayleighMode::LutRequired,
                lut_dir: None,
                rayleigh_set: None,
                allow_sharpen: false,
            })
            .collect();
        let stats = TileScheduler::render_batch(
            &store_batch,
            &area,
            targets,
            BatchScheduleOptions {
                layout,
                threads: 2,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(stats.len(), 3);
        assert!(stats.iter().all(|s| s.tiles_written == 4));
        // Physical is read once (4 tiles), Radiance is read once (4 tiles) => 8 reads instead of 12.
        assert_eq!(reads_batch.load(Ordering::SeqCst), 8);

        for i in 0..3 {
            assert_eq!(*batch_maps[i].lock().unwrap(), *single_maps[i].lock().unwrap());
        }
        // Physical (100/300*255 = 85) must differ from Radiance (200/300*255 = 170).
        let p_val = batch_maps[0].lock().unwrap()[&(0, 0)][0];
        let r_val = batch_maps[2].lock().unwrap()[&(0, 0)][0];
        assert_ne!(p_val, r_val);
        assert_eq!(p_val, ((100.0f32 / 300.0) * 255.0 + 0.5) as u8);
        assert_eq!(r_val, ((200.0f32 / 300.0) * 255.0 + 0.5) as u8);
    }

    #[test]
    fn render_batch_error_propagation_skips_all_finish() {
        fn make_targets<'a>(
            recipe: &'a CompositeRecipe,
            fail_idx: Option<(usize, WriteBehavior)>,
        ) -> (Vec<BatchCompositeTarget<'a>>, Vec<Arc<AtomicBool>>) {
            let mut flags = Vec::new();
            let mut targets = Vec::new();
            for ci in 0..3 {
                let flag = Arc::new(AtomicBool::new(false));
                let behavior = match &fail_idx {
                    Some((fi, WriteBehavior::ErrFirstTile)) if *fi == ci => WriteBehavior::ErrFirstTile,
                    Some((fi, WriteBehavior::PanicFirstTile)) if *fi == ci => WriteBehavior::PanicFirstTile,
                    _ => WriteBehavior::Ok,
                };
                targets.push(BatchCompositeTarget {
                    recipe,
                    writer: Box::new(MockWriter {
                        write_behavior: behavior,
                        finish_called: Arc::clone(&flag),
                        finish_err: Some("finish should not run"),
                    }),
                    format: PixelFormat::Gray8 { nodata: 0 },
                    calib_mode: CalibMode::Nominal,
                    rayleigh_mode: RayleighMode::LutRequired,
                    lut_dir: None,
                    rayleigh_set: None,
                    allow_sharpen: false,
                });
                flags.push(flag);
            }
            (targets, flags)
        }

        let (store, recipe, area, opts) = make_fixture(false);
        let batch_opts = BatchScheduleOptions {
            layout: opts.layout,
            threads: 2,
            ..Default::default()
        };

        let (targets, flags) = make_targets(&recipe, Some((1, WriteBehavior::ErrFirstTile)));
        let err = TileScheduler::render_batch(&store, &area, targets, batch_opts.clone())
            .unwrap_err()
            .to_string();
        assert!(err.contains("simulated disk full"), "unexpected error: {err}");
        assert!(!err.contains("channel closed"), "error was masked: {err}");
        assert!(flags.iter().all(|f| !f.load(Ordering::SeqCst)));

        let (targets, flags) = make_targets(&recipe, Some((2, WriteBehavior::PanicFirstTile)));
        let err = TileScheduler::render_batch(&store, &area, targets, batch_opts.clone())
            .unwrap_err()
            .to_string();
        assert!(err.contains("writer thread panicked"), "unexpected error: {err}");
        assert!(!err.contains("channel closed"), "panic was masked: {err}");
        assert!(flags.iter().all(|f| !f.load(Ordering::SeqCst)));

        let (store_fail, recipe_fail, area_fail, _) = make_fixture(true);
        let (targets, flags) = make_targets(&recipe_fail, None);
        let err = TileScheduler::render_batch(&store_fail, &area_fail, targets, batch_opts)
            .unwrap_err()
            .to_string();
        assert!(err.contains("simulated band read failure"), "unexpected error: {err}");
        assert!(!err.contains("finish should not run"), "producer error masked: {err}");
        assert!(flags.iter().all(|f| !f.load(Ordering::SeqCst)));
    }

    #[test]
    fn scheduler_selects_coarse_variant_for_coarse_target_area() {
        use std::sync::Mutex;
        use crate::geo::{GeosProjection, SweepAxis};

        let make_geos_area = |name: &str, dim: usize, dx_rad: f64| {
            let half = (dim as f64 - 1.0) * 0.5;
            let geos = GeosProjection::from_fixed_grid(
                105.0,
                42_164.0,
                6_378.137,
                6_356.752_3,
                -half * dx_rad,
                half * dx_rad,
                dx_rad,
                dx_rad,
                SweepAxis::Y,
            )
            .unwrap();
            AreaDefinition::from_geos_grid(name, geos, dim, dim, 0).unwrap()
        };

        let c02 = BandKey::new("C02");
        let area_500 = make_geos_area("c02_500m", 16, 14e-6);
        let area_2000 = make_geos_area("c02_2000m", 4, 56e-6);

        struct ConstSource {
            meta: BandMeta,
            dn: u16,
        }
        impl BandSource for ConstSource {
            fn meta(&self) -> &BandMeta { &self.meta }
            fn read_rect_raw(&self, _x: usize, _y: usize, w: usize, h: usize, dst: &mut [u16]) -> Result<()> {
                dst[..w * h].fill(self.dn);
                Ok(())
            }
            fn build_calibrator(&self, _mode: CalibMode, _target: CalibrationTarget) -> Result<CalibrationLut> {
                Ok(CalibrationLut::from_fn(self.meta.key.clone(), self.meta.quantity, |c| c as f32))
            }
        }

        struct MultiResDs {
            fine: BandMeta,
            coarse: BandMeta,
            opened_res: Mutex<Vec<u32>>,
        }
        impl MultiResDs {
            fn pick(&self, target_res_m: u32) -> &BandMeta {
                if self.coarse.nominal_resolution_m <= target_res_m { &self.coarse } else { &self.fine }
            }
        }
        impl SatelliteDataset for MultiResDs {
            fn sensor(&self) -> SensorKind { SensorKind::Agri }
            fn platform(&self) -> &str { "FY-4B" }
            fn obs_time_midpoint_mjd(&self) -> f64 { 60_000.0 }
            fn satellite_position(&self) -> SatellitePosition {
                SatellitePosition { lon_deg: 105.0, lat_deg: 0.0, r_s_km: 42_164.0, r_eq_km: 6_378.137, r_pol_km: 6_356.752_3 }
            }
            fn available_bands(&self) -> Vec<BandKey> { vec![self.fine.key.clone()] }
            fn band_meta(&self, _band: &BandKey) -> Result<&BandMeta> { Ok(&self.fine) }
            fn band_meta_for_resolution(&self, _band: &BandKey, target_res_m: u32) -> Result<&BandMeta> {
                Ok(self.pick(target_res_m))
            }
            fn open_band(&self, _band: &BandKey, _ctx: &BandStoreContext) -> Result<Arc<dyn BandSource>> {
                self.opened_res.lock().unwrap().push(self.fine.nominal_resolution_m);
                Ok(Arc::new(ConstSource { meta: self.fine.clone(), dn: 100 }))
            }
            fn open_band_for_resolution(&self, _band: &BandKey, target_res_m: u32, _ctx: &BandStoreContext) -> Result<Arc<dyn BandSource>> {
                let meta = self.pick(target_res_m).clone();
                let dn = if meta.nominal_resolution_m == 2000 { 200 } else { 100 };
                self.opened_res.lock().unwrap().push(meta.nominal_resolution_m);
                Ok(Arc::new(ConstSource { meta, dn }))
            }
        }

        struct CaptureWriter(Arc<Mutex<Vec<f32>>>);
        impl ImageWriter for CaptureWriter {
            fn write_tile(&mut self, _tx: usize, _ty: usize, _w: usize, _h: usize, data: &[u8]) -> Result<()> {
                let mut out = self.0.lock().unwrap();
                for chunk in data.chunks_exact(4) {
                    out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
                Ok(())
            }
            fn finish(self: Box<Self>) -> Result<()> { Ok(()) }
        }

        let ds = Arc::new(MultiResDs {
            fine: BandMeta { key: c02.clone(), area: area_500.clone(), central_wavelength_um: 0.65, nominal_resolution_m: 500, quantity: PhysicalQuantity::ReflectancePercent },
            coarse: BandMeta { key: c02.clone(), area: area_2000.clone(), central_wavelength_um: 0.65, nominal_resolution_m: 2000, quantity: PhysicalQuantity::ReflectancePercent },
            opened_res: Mutex::new(Vec::new()),
        });
        let store = BandStore::new(Arc::clone(&ds) as Arc<dyn SatelliteDataset>, crate::store::BandStoreMode::auto());
        let recipe = CompositeRecipe {
            name: "mock_c02".to_string(),
            description: "mock c02".to_string(),
            native_resolution_m: None,
            calibration: CalibrationTarget::Physical,
            kind: CompositeKind::SingleBand {
                channel: ChannelSpec { expr: ChannelExpr::Band(c02), modifiers: Vec::new() },
                enhancement: ScalarEnhancement::Linear(ChannelStretch::new(0.0, 100.0, 1.0)),
            },
        };
        let opts = ScheduleOptions { format: PixelFormat::Float32, threads: 1, ..Default::default() };

        let coarse_px = Arc::new(Mutex::new(Vec::new()));
        TileScheduler::render_composite(&store, &recipe, &area_2000, Box::new(CaptureWriter(Arc::clone(&coarse_px))), opts.clone()).unwrap();
        assert_eq!(*ds.opened_res.lock().unwrap(), vec![2000]);
        let coarse_vals = coarse_px.lock().unwrap();
        assert_eq!(coarse_vals.len(), 16);
        assert!(coarse_vals.iter().all(|&v| v == 200.0));

        let fine_px = Arc::new(Mutex::new(Vec::new()));
        TileScheduler::render_composite(&store, &recipe, &area_500, Box::new(CaptureWriter(Arc::clone(&fine_px))), opts).unwrap();
        assert_eq!(*ds.opened_res.lock().unwrap(), vec![2000, 500]);
        let fine_vals = fine_px.lock().unwrap();
        assert_eq!(fine_vals.len(), 256);
        assert!(fine_vals.iter().all(|&v| v == 100.0));
    }

    #[test]
    fn scheduler_gates_sharpening_by_resolution_and_computes_dynamic_ratio() {
        use std::sync::Mutex;
        use crate::enhancer::RgbEnhancement;
        use crate::geo::{GeosProjection, SweepAxis};
        use crate::modifier::{RayleighConfig, SunZenithConfig, SunZenithReducerConfig};
        use crate::recipe::{SharpenSpec, TrueColorBandSpec, TrueColorGreenSpec, TrueColorSpec};

        let make_geos_area = |name: &str, dim: usize, dx_rad: f64| {
            let half = (dim as f64 - 1.0) * 0.5;
            let geos = GeosProjection::from_fixed_grid(
                105.0,
                42_164.0,
                6_378.137,
                6_356.752_3,
                -half * dx_rad,
                half * dx_rad,
                dx_rad,
                dx_rad,
                SweepAxis::Y,
            )
            .unwrap();
            AreaDefinition::from_geos_grid(name, geos, dim, dim, 0).unwrap()
        };

        struct GridSource {
            meta: BandMeta,
            pixels: Vec<u16>,
        }
        impl BandSource for GridSource {
            fn meta(&self) -> &BandMeta { &self.meta }
            fn read_rect_raw(&self, x: usize, y: usize, w: usize, h: usize, dst: &mut [u16]) -> Result<()> {
                let sw = self.meta.area.width();
                for r in 0..h {
                    let s = (y + r) * sw + x;
                    dst[r * w..(r + 1) * w].copy_from_slice(&self.pixels[s..s + w]);
                }
                Ok(())
            }
            fn build_calibrator(&self, _mode: CalibMode, _target: CalibrationTarget) -> Result<CalibrationLut> {
                Ok(CalibrationLut::from_fn(self.meta.key.clone(), self.meta.quantity, |c| c as f32))
            }
        }

        struct MapDs {
            bands: Vec<(BandMeta, Vec<u16>)>,
        }
        impl SatelliteDataset for MapDs {
            fn sensor(&self) -> SensorKind { SensorKind::Agri }
            fn platform(&self) -> &str { "FY-4B" }
            fn obs_time_midpoint_mjd(&self) -> f64 { 60_000.0 }
            fn satellite_position(&self) -> SatellitePosition {
                SatellitePosition { lon_deg: 105.0, lat_deg: 0.0, r_s_km: 42_164.0, r_eq_km: 6_378.137, r_pol_km: 6_356.752_3 }
            }
            fn available_bands(&self) -> Vec<BandKey> { self.bands.iter().map(|(m, _)| m.key.clone()).collect() }
            fn band_meta(&self, band: &BandKey) -> Result<&BandMeta> {
                self.bands.iter().find(|(m, _)| &m.key == band).map(|(m, _)| m).ok_or_else(|| ComposatError::BandNotFound(band.clone()))
            }
            fn open_band(&self, band: &BandKey, _ctx: &BandStoreContext) -> Result<Arc<dyn BandSource>> {
                let (m, p) = self.bands.iter().find(|(m, _)| &m.key == band).ok_or_else(|| ComposatError::BandNotFound(band.clone()))?;
                Ok(Arc::new(GridSource { meta: m.clone(), pixels: p.clone() }))
            }
        }

        struct CaptureRgb(Arc<Mutex<Vec<u8>>>);
        impl ImageWriter for CaptureRgb {
            fn write_tile(&mut self, _tx: usize, _ty: usize, _w: usize, _h: usize, data: &[u8]) -> Result<()> {
                self.0.lock().unwrap().extend_from_slice(data);
                Ok(())
            }
            fn finish(self: Box<Self>) -> Result<()> { Ok(()) }
        }

        let area_500 = make_geos_area("a500", 4, 14e-6);
        let area_1000 = make_geos_area("a1000", 2, 28e-6);
        let area_2000 = make_geos_area("a2000", 1, 56e-6);
        let make_meta = |k: &str, res_m: u32, area: &AreaDefinition| BandMeta {
            key: BandKey::new(k),
            area: area.clone(),
            central_wavelength_um: 0.65,
            nominal_resolution_m: res_m,
            quantity: PhysicalQuantity::ReflectancePercent,
        };

        let mut c02_px = vec![10u16; 16];
        c02_px[0] = 50; // spike at (0,0)
        let recipe = CompositeRecipe {
            name: "tc_mock".to_string(),
            description: "tc mock".to_string(),
            native_resolution_m: None,
            calibration: CalibrationTarget::Physical,
            kind: CompositeKind::TrueColor(TrueColorSpec {
                red: TrueColorBandSpec { band: BandKey::new("C02"), modifiers: Vec::new() },
                green: TrueColorGreenSpec::Single(TrueColorBandSpec { band: BandKey::new("C01"), modifiers: Vec::new() }),
                blue: TrueColorBandSpec { band: BandKey::new("C01"), modifiers: Vec::new() },
                atmosphere: "us-standard".to_string(),
                sunz: SunZenithConfig::default(),
                sunz_reducer: SunZenithReducerConfig::default(),
                rayleigh: RayleighConfig::default(),
                sharpen: SharpenSpec { enabled: true, high_res_band: BandKey::new("C02"), min_ratio: 0.0, max_ratio: 4.0, min_low_res_refl: 1e-3 },
                enhancement: RgbEnhancement::PerChannel {
                    red: ChannelStretch::new(0.0, 100.0, 1.0),
                    green: ChannelStretch::new(0.0, 100.0, 1.0),
                    blue: ChannelStretch::new(0.0, 100.0, 1.0),
                },
            }),
        };
        let opts = ScheduleOptions { format: PixelFormat::Rgb8 { nodata: 0 }, threads: 1, ..Default::default() };

        // 1. Equal resolution (1000m guide, 1000m RGB) on 500m target -> skipped.
        let ds_eq = Arc::new(MapDs {
            bands: vec![
                (make_meta("C02", 1000, &area_1000), vec![20; 4]),
                (make_meta("C01", 1000, &area_1000), vec![20; 4]),
            ],
        });
        let st_eq = BandStore::new(ds_eq, crate::store::BandStoreMode::auto());
        let rep_eq = TileScheduler::render_composite(&st_eq, &recipe, &area_500, Box::new(CaptureRgb(Arc::new(Mutex::new(Vec::new())))), opts.clone()).unwrap();
        assert!(!rep_eq.sharpened);

        // 2. 500m guide + 1000m RGB on 500m target -> sharpened with ratio 2 (px (2,0) unaffected by (0,0) spike).
        let ds_r2 = Arc::new(MapDs {
            bands: vec![
                (make_meta("C02", 500, &area_500), c02_px.clone()),
                (make_meta("C01", 1000, &area_1000), vec![20; 4]),
            ],
        });
        let st_r2 = BandStore::new(ds_r2, crate::store::BandStoreMode::auto());
        let buf_r2 = Arc::new(Mutex::new(Vec::new()));
        let rep_r2 = TileScheduler::render_composite(&st_r2, &recipe, &area_500, Box::new(CaptureRgb(Arc::clone(&buf_r2))), opts.clone()).unwrap();
        assert!(rep_r2.sharpened);
        let px_r2 = buf_r2.lock().unwrap();
        assert_eq!(px_r2[2 * 3 + 2], px_r2[3 * 3 + 2]); // flat 2x2 block at (2,0) and (3,0)

        // 3. 500m guide + 2000m RGB on 500m target -> sharpened with ratio 4 (px (2,0) dimmed by (0,0) spike).
        let ds_r4 = Arc::new(MapDs {
            bands: vec![
                (make_meta("C02", 500, &area_500), c02_px),
                (make_meta("C01", 2000, &area_2000), vec![20; 1]),
            ],
        });
        let st_r4 = BandStore::new(ds_r4, crate::store::BandStoreMode::auto());
        let buf_r4 = Arc::new(Mutex::new(Vec::new()));
        let rep_r4 = TileScheduler::render_composite(&st_r4, &recipe, &area_500, Box::new(CaptureRgb(Arc::clone(&buf_r4))), opts.clone()).unwrap();
        assert!(rep_r4.sharpened);
        let px_r4 = buf_r4.lock().unwrap();
        assert!(px_r4[2 * 3 + 2] < px_r2[2 * 3 + 2], "ratio=4 should dim (2,0) via shared 4x4 spike: r4={} vs r2={}", px_r4[2 * 3 + 2], px_r2[2 * 3 + 2]);

        // 4. 500m guide + 1000m RGB on 1000m target -> skipped by target_px_m <= guide_res * 1.5.
        let rep_coarse = TileScheduler::render_composite(&st_r2, &recipe, &area_1000, Box::new(CaptureRgb(Arc::new(Mutex::new(Vec::new())))), opts).unwrap();
        assert!(!rep_coarse.sharpened);
    }
}
