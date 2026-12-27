use std::path::PathBuf;
use std::sync::Arc;

use hdf5_pure::Dataset as H5Dataset;

use crate::band::{BandMeta, ByteOrder, CalibMode, CalibrationLut, CalibrationTarget};
use crate::error::Result;
use crate::reader::abi::calibration::AbiCalibParams;
use crate::reader::abi::discovery::AbiBandFile;
use crate::reader::hdf5_util::{
    chunk_fits_cache, h5_err, open_hdf5_streaming, read_chunked_u16_cached, read_h5_u16_region,
    ChunkedCacheParams,
};
use crate::reader::{validate_read_rect, BandAccessPattern, BandSource};
use crate::store::{AtomicStoreStats, BandStoreContext, BandStoreMode, SharedBlockCache};

/// Streaming GOES-R ABI `BandSource` backed by `hdf5-pure` and `composat`'s global `SharedBlockCache`.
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
        read_h5_u16_region(
            &self.rad_dataset,
            &self.path,
            "Rad",
            self.byte_order,
            y,
            x,
            h,
            w,
            dst,
        )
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
        let width = self.width();
        let height = self.height();
        if !validate_read_rect(&self.mode, &self.meta.key, width, height, x, y, w, h, dst.len())? {
            return Ok(());
        }

        let Some(chunk_shape) = chunk_fits_cache(&self.cache, height, width, self.chunk_shape)
        else {
            return self.read_region_decoded(y, x, h, w, dst);
        };

        let params = ChunkedCacheParams {
            band_slot: self.band_slot,
            part_idx: 0,
            dataset_height: height,
            dataset_width: width,
            chunk_shape,
            cache: &self.cache,
            stats: &self.stats,
        };
        read_chunked_u16_cached(
            &params,
            y,
            y + h,
            x,
            w,
            dst,
            |row| row - y,
            |ry, rx, rh, rw, buf| self.read_region_decoded(ry, rx, rh, rw, buf),
        )
    }

    fn build_calibrator(
        &self,
        mode: CalibMode,
        target: CalibrationTarget,
    ) -> Result<CalibrationLut> {
        self.calib.build_lut(mode, target)
    }
}
