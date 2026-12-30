use crate::band::{BandMeta, CalibMode, CalibrationLut, CalibrationTarget};
use crate::error::Result;
use crate::reader::abi::calibration::AbiCalibParams;
use crate::reader::abi::discovery::AbiBandFile;
use crate::reader::hdf5_util::{h5_err, open_hdf5_streaming, Hdf5Calibrator, Hdf5ChunkedBandSource};
use crate::reader::{BandAccessPattern, BandSource};
use crate::store::BandStoreContext;

impl Hdf5Calibrator for AbiCalibParams {
    fn build_lut(&self, mode: CalibMode, target: CalibrationTarget) -> Result<CalibrationLut> {
        AbiCalibParams::build_lut(self, mode, target)
    }
}

/// Streaming GOES-R ABI `BandSource` backed by [`Hdf5ChunkedBandSource`].
pub struct AbiBandSource(Hdf5ChunkedBandSource<AbiCalibParams>);

impl AbiBandSource {
    pub fn open(entry: &AbiBandFile, ctx: &BandStoreContext) -> Result<Self> {
        let file = open_hdf5_streaming(&entry.path)?;
        let dataset = file.dataset("Rad").map_err(|e| h5_err(&entry.path, e))?;
        Ok(Self(Hdf5ChunkedBandSource::single(
            entry.meta.clone(),
            entry.calib.clone(),
            entry.path.clone(),
            dataset,
            "Rad",
            entry.chunk_shape,
            ctx,
        )))
    }
}

impl BandSource for AbiBandSource {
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
