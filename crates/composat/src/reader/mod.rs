pub mod abi;
pub mod fci;
pub(crate) mod hdf5_util;
pub mod hsd;

use std::sync::Arc;

use crate::band::{BandKey, BandMeta, CalibMode, CalibrationLut, CalibrationTarget, SensorKind};
use crate::error::Result;
use crate::geo::SatellitePosition;
use crate::store::BandStoreContext;

/// A borrowed horizontal strip yielded by `RowStripStream::next_strip`.
pub struct StripRef<'a> {
    pub start_row: usize,
    pub rows: usize,
    pub width: usize,
    pub counts: &'a [u16],
}

/// Sequential north-to-south strip reader for formats that support zero-temp-file streaming.
pub trait RowStripStream {
    fn width(&self) -> usize;
    fn height(&self) -> usize;
    fn next_strip(&mut self) -> Result<Option<StripRef<'_>>>;
}

/// Underlying physical access pattern of a dataset or band source.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum BandAccessPattern {
    /// Sequential compressed segments (e.g. Himawari HSD `.DAT.bz2`).
    SequentialSegments,
    /// Randomly addressable compressed chunks (e.g. HDF5 / NetCDF-4).
    RandomChunks,
}

/// Sensor-agnostic reader for a single discovered band's raw North-up `u16` DN raster.
pub trait BandSource: Send + Sync {
    /// Metadata describing this band's grid, wavelength, resolution, and physical unit.
    fn meta(&self) -> &BandMeta;

    #[inline]
    fn width(&self) -> usize {
        self.meta().area.width()
    }

    #[inline]
    fn height(&self) -> usize {
        self.meta().area.height()
    }

    /// Physical I/O access pattern hint used by `BandStore` and `TileScheduler`.
    fn access_pattern(&self) -> BandAccessPattern {
        BandAccessPattern::RandomChunks
    }

    /// Read a North-up rectangular window `[x..x+w, y..y+h]` of raw `u16` DN values into `dst`.
    fn read_rect_raw(&self, x: usize, y: usize, w: usize, h: usize, dst: &mut [u16]) -> Result<()>;

    /// Optional sequential streaming fast path (e.g. HSD `.DAT.bz2`).
    fn stream_rows(&self, _strip_rows: usize) -> Option<Result<Box<dyn RowStripStream>>> {
        None
    }

    /// Build a 65536-entry DN-to-physical-unit calibration lookup table for this band.
    fn build_calibrator(&self, mode: CalibMode, target: CalibrationTarget)
        -> Result<CalibrationLut>;

    /// Validate that all required files/segments/chunks for this band are present.
    fn ensure_complete(&self) -> Result<()> {
        Ok(())
    }
}

/// Sensor-agnostic satellite dataset exposing metadata and per-band `BandSource` handles.
pub trait SatelliteDataset: Send + Sync {
    fn sensor(&self) -> SensorKind;
    fn platform(&self) -> &str;
    fn obs_time_midpoint_mjd(&self) -> f64;
    fn satellite_position(&self) -> SatellitePosition;
    fn available_bands(&self) -> Vec<BandKey>;
    fn band_meta(&self, band: &BandKey) -> Result<&BandMeta>;
    fn ensure_band_complete(&self, band: &BandKey) -> Result<()>;

    fn band_supports_streaming(&self, _band: &BandKey) -> bool {
        false
    }

    fn access_pattern(&self) -> BandAccessPattern {
        BandAccessPattern::RandomChunks
    }

    fn open_band(
        &self,
        band: &BandKey,
        store_ctx: &BandStoreContext,
    ) -> Result<Arc<dyn BandSource>>;
}
