use std::path::Path;
use std::sync::Arc;

use crate::band::{BandMeta, CalibMode, CalibrationLut, CalibrationTarget};
use crate::error::Result;
use crate::reader::fci::discovery::{FciBandEntry, FciFilePool};
use crate::reader::hdf5_util::{
    chunk_fits_cache, h5_err, read_chunked_u16_cached, read_h5_u16_region, read_h5_u16_region_arc,
    ChunkedCacheParams,
};
use crate::reader::{validate_read_rect, BandAccessPattern, BandSource};
use crate::store::{AtomicStoreStats, BandStoreContext, BandStoreMode, SharedBlockCache};

/// Streaming Meteosat-12 FCI `BandSource` backed by `hdf5-reader`, a bounded shared file-handle pool,
/// and `composat`'s global `SharedBlockCache`. Performs South-to-North row flipping transparently so
/// callers always observe standard North-up grids.
pub struct FciBandSource {
    entry: FciBandEntry,
    file_pool: Arc<FciFilePool>,
    mode: BandStoreMode,
    band_slot: u32,
    cache: Arc<SharedBlockCache>,
    stats: Arc<AtomicStoreStats>,
}

impl FciBandSource {
    pub(crate) fn new(
        entry: FciBandEntry,
        file_pool: Arc<FciFilePool>,
        ctx: &BandStoreContext,
    ) -> Self {
        Self {
            entry,
            file_pool,
            mode: ctx.mode().clone(),
            band_slot: ctx.band_slot(),
            cache: Arc::clone(ctx.cache()),
            stats: Arc::clone(ctx.stats()),
        }
    }

    fn read_region_decoded(
        &self,
        path: &Path,
        local_y: usize,
        x: usize,
        h: usize,
        w: usize,
        dst: &mut [u16],
    ) -> Result<()> {
        let file = self.file_pool.get_or_open(path)?;
        let ds = file
            .dataset(&self.entry.dataset_path)
            .map_err(|e| h5_err(path, e))?;
        read_h5_u16_region(
            &ds,
            path,
            &self.entry.dataset_path,
            local_y,
            x,
            h,
            w,
            dst,
        )
    }

    fn read_region_arc(
        &self,
        path: &Path,
        local_y: usize,
        x: usize,
        h: usize,
        w: usize,
    ) -> Result<Arc<[u16]>> {
        let file = self.file_pool.get_or_open(path)?;
        let ds = file
            .dataset(&self.entry.dataset_path)
            .map_err(|e| h5_err(path, e))?;
        read_h5_u16_region_arc(&ds, path, &self.entry.dataset_path, local_y, x, h, w)
    }
}

impl BandSource for FciBandSource {
    #[inline]
    fn meta(&self) -> &BandMeta {
        &self.entry.meta
    }

    #[inline]
    fn access_pattern(&self) -> BandAccessPattern {
        BandAccessPattern::RandomChunks
    }

    fn read_rect_raw(&self, x: usize, y: usize, w: usize, h: usize, dst: &mut [u16]) -> Result<()> {
        let width = self.width();
        let height = self.height();
        if !validate_read_rect(
            &self.mode,
            &self.entry.meta.key,
            width,
            height,
            x,
            y,
            w,
            h,
            dst.len(),
        )? {
            return Ok(());
        }

        if !self.entry.is_complete_coverage {
            dst.fill(self.entry.fill_value_u16);
        }

        let flip_y = self.entry.flip_y;
        let (yf_start, yf_end) = if flip_y {
            (height - (y + h), height - y)
        } else {
            (y, y + h)
        };

        // First chunk whose row_end_0 > yf_start.
        let first_idx = self
            .entry
            .chunks
            .partition_point(|c| c.row_end_0 <= yf_start);
        let mut scratch: Vec<u16> = Vec::new();

        for (offset, chunk) in self.entry.chunks[first_idx..].iter().enumerate() {
            if chunk.row_start_0 >= yf_end {
                break;
            }
            let chunk_idx = first_idx + offset;
            let ov_yf0 = yf_start.max(chunk.row_start_0);
            let ov_yf1 = yf_end.min(chunk.row_end_0);
            if ov_yf0 >= ov_yf1 {
                continue;
            }

            let local_y0 = ov_yf0 - chunk.row_start_0;
            let local_y1 = ov_yf1 - chunk.row_start_0;

            if let Some(chunk_shape) =
                chunk_fits_cache(&self.cache, chunk.height, chunk.width, chunk.chunk_shape)
            {
                let params = ChunkedCacheParams {
                    band_slot: self.band_slot,
                    part_idx: chunk_idx as u32,
                    dataset_height: chunk.height,
                    dataset_width: chunk.width,
                    chunk_shape,
                    cache: &self.cache,
                    stats: &self.stats,
                };
                read_chunked_u16_cached(
                    &params,
                    local_y0,
                    local_y1,
                    x,
                    w,
                    dst,
                    |local_row| {
                        let yf = chunk.row_start_0 + local_row;
                        if flip_y {
                            (height - 1 - yf) - y
                        } else {
                            yf - y
                        }
                    },
                    |ry, rx, rh, rw| self.read_region_arc(&chunk.path, ry, rx, rh, rw),
                )?;
            } else {
                let read_h = local_y1 - local_y0;
                scratch.resize(read_h * w, 0);
                self.read_region_decoded(&chunk.path, local_y0, x, read_h, w, &mut scratch)?;
                for i in 0..read_h {
                    let yf = ov_yf0 + i;
                    let dst_row = if flip_y {
                        (height - 1 - yf) - y
                    } else {
                        yf - y
                    };
                    let src_off = i * w;
                    let dst_off = dst_row * w;
                    dst[dst_off..dst_off + w].copy_from_slice(&scratch[src_off..src_off + w]);
                }
            }
        }

        Ok(())
    }

    fn build_calibrator(
        &self,
        mode: CalibMode,
        target: CalibrationTarget,
    ) -> Result<CalibrationLut> {
        self.entry.calib.build_lut(mode, target)
    }
}
