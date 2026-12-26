use std::path::Path;
use std::sync::Arc;

use crate::band::{BandMeta, CalibMode, CalibrationLut, CalibrationTarget};
use crate::error::{Result, ComposatError};
use crate::reader::fci::discovery::{FciBandEntry, FciFilePool};
use crate::reader::hdf5_util::h5_err;
use crate::reader::{BandAccessPattern, BandSource};
use crate::store::{
    AtomicStoreStats, BandStoreContext, BandStoreMode, BlockCacheKey, SharedBlockCache,
};

/// Streaming Meteosat-12 FCI `BandSource` backed by `hdf5-pure`, a bounded shared file-handle pool,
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
        let expected_bytes = h * w * 2;
        let raw = ds
            .read_raw_region(&[local_y as u64, x as u64], &[h as u64, w as u64])
            .map_err(|e| h5_err(path, e))?;
        if raw.len() != expected_bytes {
            return Err(h5_err(
                path,
                format!(
                    "{} read_raw_region({local_y},{x},{h},{w}) returned {} bytes, expected {expected_bytes}",
                    self.entry.dataset_path,
                    raw.len()
                ),
            ));
        }
        self.entry.byte_order.decode_u16_slice(&raw, dst);
        Ok(())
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

    fn ensure_complete(&self) -> Result<()> {
        if self.entry.chunks.is_empty() {
            return Err(ComposatError::Store(format!(
                "FCI band {} has no chunks loaded",
                self.entry.meta.key
            )));
        }
        Ok(())
    }

    fn read_rect_raw(&self, x: usize, y: usize, w: usize, h: usize, dst: &mut [u16]) -> Result<()> {
        if matches!(self.mode, BandStoreMode::NativeStreaming) {
            return Err(ComposatError::Store(
                "random access read_rect_raw is disabled in NativeStreaming mode".to_string(),
            ));
        }

        let width = self.width();
        let height = self.height();
        if x.checked_add(w).is_none_or(|end| end > width)
            || y.checked_add(h).is_none_or(|end| end > height)
        {
            return Err(ComposatError::InvalidRect {
                band: self.entry.meta.key.clone(),
                x,
                y,
                w,
                h,
                width,
                height,
            });
        }
        let expected_len = w * h;
        if dst.len() != expected_len {
            return Err(ComposatError::Store(format!(
                "destination buffer length {} does not match {}x{} ({expected_len})",
                dst.len(),
                w,
                h
            )));
        }
        if expected_len == 0 {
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
        let end_x = x + w;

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

            let use_cache = self.cache.is_enabled()
                && chunk.chunk_shape.is_some_and(|(ch, cw)| {
                    let max_h = ch.min(chunk.height);
                    let max_w = cw.min(chunk.width);
                    max_h.saturating_mul(max_w).saturating_mul(2) <= self.cache.budget_bytes()
                });

            if use_cache {
                let (ch, cw) = chunk.chunk_shape.expect("checked above");
                let num_cx = chunk.width.div_ceil(cw);
                let cy0 = local_y0 / ch;
                let cy1 = (local_y1 - 1) / ch;
                let cx0 = x / cw;
                let cx1 = (end_x - 1) / cw;

                for cy in cy0..=cy1 {
                    let chunk_y0 = cy * ch;
                    let cur_h = (chunk.height - chunk_y0).min(ch);
                    let ov_ly0 = local_y0.max(chunk_y0);
                    let ov_ly1 = local_y1.min(chunk_y0 + cur_h);

                    for cx in cx0..=cx1 {
                        let chunk_x0 = cx * cw;
                        let cur_w = (chunk.width - chunk_x0).min(cw);
                        let ov_x0 = x.max(chunk_x0);
                        let ov_x1 = end_x.min(chunk_x0 + cur_w);

                        let key = BlockCacheKey {
                            band_slot: self.band_slot,
                            part_idx: chunk_idx as u32,
                            block_idx: (cy * num_cx + cx) as u32,
                        };

                        let (chunk_data, hit) = self.cache.get_or_load(key, || {
                            let mut decoded = vec![0u16; cur_h * cur_w];
                            self.read_region_decoded(
                                &chunk.path,
                                chunk_y0,
                                chunk_x0,
                                cur_h,
                                cur_w,
                                &mut decoded,
                            )?;
                            self.stats.record_segment_decompressed();
                            Ok(decoded.into())
                        })?;
                        if hit {
                            self.stats.record_lru_hit();
                        } else {
                            self.stats.record_lru_miss();
                        }

                        let copy_w = ov_x1 - ov_x0;
                        let src_col = ov_x0 - chunk_x0;
                        let dst_col = ov_x0 - x;
                        for local_row in ov_ly0..ov_ly1 {
                            let yf = chunk.row_start_0 + local_row;
                            let dst_row = if flip_y {
                                (height - 1 - yf) - y
                            } else {
                                yf - y
                            };
                            let src_off = (local_row - chunk_y0) * cur_w + src_col;
                            let dst_off = dst_row * w + dst_col;
                            dst[dst_off..dst_off + copy_w]
                                .copy_from_slice(&chunk_data[src_off..src_off + copy_w]);
                        }
                    }
                }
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
