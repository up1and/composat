pub mod abi;
pub mod fci;
pub(crate) mod hdf5_util;
pub mod hsd;
pub(crate) mod time;

pub use time::mjd_to_utc_string;

use std::sync::Arc;

use crate::band::{BandKey, BandMeta, CalibMode, CalibrationLut, CalibrationTarget, SensorKind};
use crate::error::{ComposatError, Result};
use crate::geo::SatellitePosition;
use crate::store::{BandStoreContext, BandStoreMode};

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
}

/// Sensor-agnostic satellite dataset exposing metadata and per-band `BandSource` handles.
pub trait SatelliteDataset: Send + Sync {
    fn sensor(&self) -> SensorKind;
    fn platform(&self) -> &str;
    fn obs_time_midpoint_mjd(&self) -> f64;
    fn satellite_position(&self) -> SatellitePosition;
    fn available_bands(&self) -> Vec<BandKey>;
    fn band_meta(&self, band: &BandKey) -> Result<&BandMeta>;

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

/// Validate mode, rectangle bounds, and destination buffer length for random-access reads.
/// Returns `Ok(false)` when the rectangle is empty (`w * h == 0`), or `Ok(true)` when ready to read.
#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_read_rect(
    mode: &BandStoreMode,
    band: &BandKey,
    width: usize,
    height: usize,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    dst_len: usize,
) -> Result<bool> {
    if matches!(mode, BandStoreMode::NativeStreaming) {
        return Err(ComposatError::Store(
            "random access read_rect_raw is disabled in NativeStreaming mode".to_string(),
        ));
    }
    if x.checked_add(w).is_none_or(|end| end > width)
        || y.checked_add(h).is_none_or(|end| end > height)
    {
        return Err(ComposatError::InvalidRect {
            band: band.clone(),
            x,
            y,
            w,
            h,
            width,
            height,
        });
    }
    let expected_len = w.checked_mul(h).ok_or_else(|| {
        ComposatError::Store(format!("read_rect_raw dimensions overflow: {w}x{h}"))
    })?;
    if dst_len != expected_len {
        return Err(ComposatError::Store(format!(
            "destination buffer length {dst_len} does not match {w}x{h} ({expected_len})"
        )));
    }
    Ok(expected_len > 0)
}

fn validate_geographic_bbox(bbox_deg: [f64; 4]) -> Result<()> {
    let [lon_min, lat_min, lon_max, lat_max] = bbox_deg;
    if !bbox_deg.iter().all(|v| v.is_finite()) {
        return Err(ComposatError::InvalidArea(format!(
            "geographic bbox must be finite, got {bbox_deg:?}"
        )));
    }
    if lat_min < -90.0 || lat_max > 90.0 || lat_max <= lat_min {
        return Err(ComposatError::InvalidArea(format!(
            "invalid geographic bbox latitudes [{lat_min}, {lat_max}] (expected -90 <= lat_min < lat_max <= 90)"
        )));
    }
    if lon_min < -180.0 || lon_max > 360.0 || lon_max <= lon_min || (lon_max - lon_min) > 360.0 {
        return Err(ComposatError::InvalidArea(format!(
            "invalid geographic bbox longitudes [{lon_min}, {lon_max}] (expected -180 <= lon_min < lon_max <= 360 and span <= 360)"
        )));
    }
    Ok(())
}

/// Compute 1-based full-disk segment/chunk numbers for `sensor` overlapping
/// a geographic bounding box `[lon_min, lat_min, lon_max, lat_max]` (WGS84 degrees).
///
/// Points outside the Earth disk are skipped; an empty `Vec` is returned if no sampled
/// point lies on the disk. Currently supports [`SensorKind::Ahi`] (`1..=10`).
pub fn segments_for_bbox(sensor: SensorKind, bbox_deg: [f64; 4]) -> Result<Vec<u8>> {
    validate_geographic_bbox(bbox_deg)?;
    match sensor {
        SensorKind::Ahi => hsd::discovery::ahi_segments_for_bbox(bbox_deg),
        SensorKind::Abi => Err(ComposatError::InvalidArea(
            "segments_for_bbox is not applicable to ABI (each band is a single full-disk file)"
                .to_string(),
        )),
        SensorKind::Fci | SensorKind::Agri => Err(ComposatError::InvalidArea(format!(
            "segments_for_bbox is not yet implemented for sensor {sensor} (currently supported: AHI)"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_read_rect_rejects_dimension_overflow() {
        let err = validate_read_rect(
            &BandStoreMode::ChunkCached {
                lru_budget_bytes: 0,
            },
            &BandKey::new("B13"),
            usize::MAX,
            usize::MAX,
            0,
            0,
            usize::MAX,
            2,
            0,
        )
        .unwrap_err();
        assert!(matches!(err, ComposatError::Store(_)), "unexpected err: {err:?}");
        assert!(err.to_string().contains("overflow"), "{err}");
    }
}
