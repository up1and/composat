use std::sync::Arc;

use crate::band::{BandMeta, CalibMode, CalibrationLut, CalibrationTarget};
use crate::error::Result;
use crate::reader::fci::calibration::FciCalibParams;
use crate::reader::fci::discovery::FciBandEntry;
use crate::reader::hdf5_util::{Hdf5Calibrator, Hdf5ChunkedBandSource, Hdf5FilePool, Hdf5Part};
use crate::reader::{BandAccessPattern, BandSource};
use crate::store::BandStoreContext;

impl Hdf5Calibrator for FciCalibParams {
    fn build_lut(&self, mode: CalibMode, target: CalibrationTarget) -> Result<CalibrationLut> {
        FciCalibParams::build_lut(self, mode, target)
    }
}

/// Streaming Meteosat-12 FCI `BandSource` backed by [`Hdf5ChunkedBandSource`] with transparent row flipping.
pub struct FciBandSource(Hdf5ChunkedBandSource<FciCalibParams>);

impl FciBandSource {
    pub(crate) fn new(entry: FciBandEntry, file_pool: Arc<Hdf5FilePool>, ctx: &BandStoreContext) -> Self {
        let parts = entry
            .chunks
            .into_iter()
            .map(|c| Hdf5Part {
                path: c.path,
                row_start_0: c.row_start_0,
                row_end_0: c.row_end_0,
                height: c.height,
                width: c.width,
                chunk_shape: c.chunk_shape,
            })
            .collect();
        Self(Hdf5ChunkedBandSource::multi_part(
            entry.meta,
            entry.calib,
            file_pool,
            entry.dataset_path,
            parts,
            entry.flip_y,
            entry.is_complete_coverage,
            entry.fill_value_u16,
            ctx,
        ))
    }
}

impl BandSource for FciBandSource {
    #[inline]
    fn meta(&self) -> &BandMeta { self.0.meta() }

    #[inline]
    fn access_pattern(&self) -> BandAccessPattern { self.0.access_pattern() }

    fn read_rect_raw(&self, x: usize, y: usize, w: usize, h: usize, dst: &mut [u16]) -> Result<()> {
        self.0.read_rect_raw(x, y, w, h, dst)
    }

    fn build_calibrator(&self, mode: CalibMode, target: CalibrationTarget) -> Result<CalibrationLut> {
        self.0.build_calibrator(mode, target)
    }
}
