use std::collections::BTreeMap;

use crossbeam_channel::bounded;
use rayon::prelude::*;

use crate::band::BandId;
use crate::compositor::{evaluate_composite_tile, BandTileMap, CompositeScratch};
use crate::enhancer::PixelFormat;
use crate::error::{Result, SatrsError};
use crate::geo::AreaDefinition;
use crate::reader::hsd::{CalibMode, Calibrator};
use crate::recipe::CompositeRecipe;
use crate::resample::{
    BandResampler, ResampleMethod, ResampleScratch, ResampleStrategy, TileCoordMap, TileRect,
};
use crate::store::{BandStore, BandStoreMode};
use crate::writer::{ImageWriter, TiffLayout};

/// Execution configuration for `TileScheduler`.
#[derive(Copy, Clone, Debug)]
pub struct ScheduleOptions {
    pub layout: TiffLayout,
    pub resample_method: ResampleMethod,
    pub format: PixelFormat,
    /// Number of worker threads (`0` = auto).
    pub threads: usize,
    pub calib_mode: CalibMode,
}

impl Default for ScheduleOptions {
    fn default() -> Self {
        Self {
            layout: TiffLayout::default(),
            resample_method: ResampleMethod::Bilinear,
            format: PixelFormat::Rgba8,
            threads: 0,
            calib_mode: CalibMode::Nominal,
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
        let required_bands = recipe.required_bands();
        if required_bands.is_empty() {
            return Err(SatrsError::Recipe(format!(
                "composite '{}' requires no bands",
                recipe.name
            )));
        }

        // Check whether all required bands are available and complete.
        let mut band_resamplers = Vec::with_capacity(required_bands.len());
        for &band in &required_bands {
            band_resamplers.push(BandResampler::new(store, band, options.calib_mode)?);
        }

        // Zero-temp-file fast path for stripped native GEOS same-resolution streaming.
        let all_native_direct = band_resamplers
            .iter()
            .all(|r| r.strategy_for(target_area) == ResampleStrategy::NativeDirect);
        if let TiffLayout::Stripped { rows_per_strip } = options.layout {
            if all_native_direct && matches!(store.mode(), BandStoreMode::NativeStreaming) {
                let stats = Self::render_native_streaming(
                    store,
                    recipe,
                    &required_bands,
                    target_area,
                    rows_per_strip,
                    options,
                    writer.as_mut(),
                )?;
                writer.finish()?;
                return Ok(stats);
            }
        }

        // Parallel tiled / stripped pipeline with bounded reorder backpressure.
        let width = target_area.width();
        let height = target_area.height();
        let jobs = build_jobs(width, height, options.layout);
        let total_jobs = jobs.len();

        // Assign each band an inverse-projection grid group keyed by `(src_w, src_h)` so
        // bands on the same source grid share a single `TileCoordMap` per tile.
        let mut inv_group_ids: BTreeMap<(usize, usize), usize> = BTreeMap::new();
        let mut band_inv_group: Vec<Option<usize>> = Vec::with_capacity(band_resamplers.len());
        for r in &band_resamplers {
            if r.strategy_for(target_area) == ResampleStrategy::InverseProjection {
                let key = (r.src_area().width(), r.src_area().height());
                let next_id = inv_group_ids.len();
                let gid = *inv_group_ids.entry(key).or_insert(next_id);
                band_inv_group.push(Some(gid));
            } else {
                band_inv_group.push(None);
            }
        }
        let num_inv_groups = inv_group_ids.len();

        let n_threads = if options.threads == 0 {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .clamp(1, 8)
        } else {
            options.threads.max(1)
        };
        let channel_cap = (n_threads * 2).max(2);
        let (tx, rx) = bounded::<RenderedTile>(channel_cap);
        let spp = options.format.samples_per_pixel();

        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(n_threads)
            .build()
            .map_err(|e| SatrsError::Resample(format!("failed to create rayon pool: {e}")))?;

        let (write_res, prod_res): (Result<usize>, Result<()>) = std::thread::scope(|s| {
            let writer_handle = s.spawn(move || -> Result<usize> {
                let mut written = 0usize;
                for tile in rx.iter() {
                    writer.write_tile(tile.tx, tile.ty, tile.w, tile.h, &tile.bytes)?;
                    written += 1;
                }
                writer.finish()?;
                Ok(written)
            });

            let prod_res = pool.install(|| {
                let band_count = band_resamplers.len();
                jobs.par_iter().try_for_each_init(
                    || {
                        (
                            ResampleScratch::new(),
                            CompositeScratch::new(),
                            vec![Vec::<f32>::new(); band_count],
                            vec![None::<TileCoordMap>; num_inv_groups],
                        )
                    },
                    |(res_scratch, comp_scratch, band_planes, coord_maps), job| -> Result<()> {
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
                                        options.resample_method,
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
                                    options.resample_method,
                                    res_scratch,
                                    &mut plane[..px_count],
                                )?;
                            } else {
                                r.resample_tile(
                                    target_area,
                                    job.rect,
                                    options.resample_method,
                                    res_scratch,
                                    &mut plane[..px_count],
                                )?;
                            }
                        }

                        let mut tile_map = BandTileMap::new();
                        for (bi, &band) in required_bands.iter().enumerate() {
                            tile_map.insert(band, &band_planes[bi][..px_count]);
                        }

                        let mut out_bytes = vec![0u8; px_count * spp];
                        evaluate_composite_tile(
                            recipe,
                            &tile_map,
                            options.format,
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
                            SatrsError::Writer(
                                "writer channel closed unexpectedly during render".to_string(),
                            )
                        })?;
                        Ok(())
                    },
                )
            });

            drop(tx);
            let write_res = writer_handle
                .join()
                .unwrap_or_else(|_| Err(SatrsError::Writer("writer thread panicked".to_string())));
            (write_res, prod_res)
        });

        prod_res?;
        let written = write_res?;
        debug_assert_eq!(written, total_jobs);

        Ok(RenderStats {
            tiles_written: written,
            width,
            height,
            used_native_streaming: false,
        })
    }

    fn render_native_streaming(
        store: &BandStore,
        recipe: &CompositeRecipe,
        required_bands: &[BandId],
        target_area: &AreaDefinition,
        rows_per_strip: usize,
        options: ScheduleOptions,
        writer: &mut dyn ImageWriter,
    ) -> Result<RenderStats> {
        let width = target_area.width();
        let height = target_area.height();
        let spp = options.format.samples_per_pixel();

        let mut streams = Vec::with_capacity(required_bands.len());
        let mut luts = Vec::with_capacity(required_bands.len());
        for &band in required_bands {
            let segs = store.dataset().band(band)?;
            let cal = Calibrator::from_header(segs.first_header(), options.calib_mode)?;
            luts.push(cal.build_lut());
            streams.push(store.stream_rows(band, rows_per_strip)?);
        }

        let mut band_planes = vec![Vec::<f32>::new(); required_bands.len()];
        let mut comp_scratch = CompositeScratch::new();
        let mut out_bytes = Vec::new();
        let mut strip_idx = 0usize;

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
                                return Err(SatrsError::Store(format!(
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
                            return Err(SatrsError::Store(format!(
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
            let mut tile_map = BandTileMap::new();
            for (bi, &band) in required_bands.iter().enumerate() {
                tile_map.insert(band, &band_planes[bi][..px_count]);
            }

            out_bytes.resize(px_count * spp, 0);
            evaluate_composite_tile(
                recipe,
                &tile_map,
                options.format,
                &mut comp_scratch,
                &mut out_bytes,
            )?;
            writer.write_tile(0, strip_idx, width, rows, &out_bytes)?;
            strip_idx += 1;
        }

        Ok(RenderStats {
            tiles_written: strip_idx,
            width,
            height,
            used_native_streaming: true,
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
