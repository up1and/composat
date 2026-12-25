use std::path::PathBuf;
use std::sync::Arc;

use hdf5_pure::Dataset as H5Dataset;

use crate::band::{BandMeta, ByteOrder, CalibMode, CalibrationLut, CalibrationTarget};
use crate::error::{Result, SatrsError};
use crate::reader::abi::calibration::AbiCalibParams;
use crate::reader::abi::discovery::{h5_err, open_hdf5_streaming, AbiBandFile};
use crate::reader::{BandAccessPattern, BandSource};
use crate::store::{
    AtomicStoreStats, BandStoreContext, BandStoreMode, BlockCacheKey, SharedBlockCache,
};

/// Streaming GOES-R ABI `BandSource` backed by `hdf5-pure` and `satrs`'s global `SharedBlockCache`.
pub struct AbiBandSource {
    meta: BandMeta,
    calib: AbiCalibParams,
    byte_order: ByteOrder,
    chunk_shape: Option<(usize, usize)>,
    rad_dataset: H5Dataset,
    path: PathBuf,
    mode: BandStoreMode,
    band_slot: u32,
    cache: Arc<SharedBlockCache>,
    stats: Arc<AtomicStoreStats>,
}

impl AbiBandSource {
    pub fn open(entry: &AbiBandFile, ctx: &BandStoreContext) -> Result<Self> {
        let file = open_hdf5_streaming(&entry.path)?;
        let rad_dataset = file.dataset("Rad").map_err(|e| h5_err(&entry.path, e))?;
        Ok(Self {
            meta: entry.meta.clone(),
            calib: entry.calib.clone(),
            byte_order: entry.byte_order,
            chunk_shape: entry.chunk_shape,
            rad_dataset,
            path: entry.path.clone(),
            mode: ctx.mode().clone(),
            band_slot: ctx.band_slot(),
            cache: Arc::clone(ctx.cache()),
            stats: Arc::clone(ctx.stats()),
        })
    }

    fn read_region_decoded(
        &self,
        y: usize,
        x: usize,
        h: usize,
        w: usize,
        dst: &mut [u16],
    ) -> Result<()> {
        let expected_bytes = h * w * 2;
        let raw = self
            .rad_dataset
            .read_raw_region(&[y as u64, x as u64], &[h as u64, w as u64])
            .map_err(|e| h5_err(&self.path, e))?;
        if raw.len() != expected_bytes {
            return Err(h5_err(
                &self.path,
                format!(
                    "Rad read_raw_region({y},{x},{h},{w}) returned {} bytes, expected {expected_bytes}",
                    raw.len()
                ),
            ));
        }
        self.byte_order.decode_u16_slice(&raw, dst);
        Ok(())
    }
}

impl BandSource for AbiBandSource {
    #[inline]
    fn meta(&self) -> &BandMeta {
        &self.meta
    }

    #[inline]
    fn access_pattern(&self) -> BandAccessPattern {
        BandAccessPattern::RandomChunks
    }

    fn read_rect_raw(&self, x: usize, y: usize, w: usize, h: usize, dst: &mut [u16]) -> Result<()> {
        if matches!(self.mode, BandStoreMode::NativeStreaming) {
            return Err(SatrsError::Store(
                "random access read_rect_raw is disabled in NativeStreaming mode".to_string(),
            ));
        }

        let width = self.width();
        let height = self.height();
        if x.checked_add(w).is_none_or(|end| end > width)
            || y.checked_add(h).is_none_or(|end| end > height)
        {
            return Err(SatrsError::InvalidRect {
                band: self.meta.key.clone(),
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
            return Err(SatrsError::Store(format!(
                "destination buffer length {} does not match {}x{} ({expected_len})",
                dst.len(),
                w,
                h
            )));
        }
        if expected_len == 0 {
            return Ok(());
        }

        let Some((ch, cw)) = self.chunk_shape else {
            return self.read_region_decoded(y, x, h, w, dst);
        };
        if !self.cache.is_enabled() {
            return self.read_region_decoded(y, x, h, w, dst);
        }

        let cy0 = y / ch;
        let cy1 = (y + h - 1) / ch;
        let cx0 = x / cw;
        let cx1 = (x + w - 1) / cw;
        let end_y = y + h;
        let end_x = x + w;

        for cy in cy0..=cy1 {
            let chunk_y0 = cy * ch;
            let cur_h = (height - chunk_y0).min(ch);
            let ov_y0 = y.max(chunk_y0);
            let ov_y1 = end_y.min(chunk_y0 + cur_h);

            for cx in cx0..=cx1 {
                let chunk_x0 = cx * cw;
                let cur_w = (width - chunk_x0).min(cw);
                let ov_x0 = x.max(chunk_x0);
                let ov_x1 = end_x.min(chunk_x0 + cur_w);

                let key = BlockCacheKey {
                    band_slot: self.band_slot,
                    part_idx: cy as u32,
                    block_idx: cx as u32,
                };

                let chunk_data = if let Some(hit) = self.cache.get(key)? {
                    self.stats.record_lru_hit();
                    hit
                } else {
                    self.stats.record_lru_miss();
                    let mut decoded = vec![0u16; cur_h * cur_w];
                    self.read_region_decoded(chunk_y0, chunk_x0, cur_h, cur_w, &mut decoded)?;
                    self.stats.record_segment_decompressed();
                    let arc: Arc<[u16]> = decoded.into();
                    self.cache.insert(key, Arc::clone(&arc));
                    arc
                };

                let copy_w = ov_x1 - ov_x0;
                for row in ov_y0..ov_y1 {
                    let src_off = (row - chunk_y0) * cur_w + (ov_x0 - chunk_x0);
                    let dst_off = (row - y) * w + (ov_x0 - x);
                    dst[dst_off..dst_off + copy_w]
                        .copy_from_slice(&chunk_data[src_off..src_off + copy_w]);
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
        self.calib.build_lut(mode, target)
    }
}
