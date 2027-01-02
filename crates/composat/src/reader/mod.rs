pub mod abi;
pub mod agri;
pub mod fci;
pub(crate) mod hdf5_util;
pub mod hsd;
pub(crate) mod spill;
pub(crate) mod time;

pub use time::mjd_to_utc_string;

use std::sync::Arc;

use crate::band::{BandKey, BandMeta, CalibMode, CalibrationLut, CalibrationTarget, SensorKind};
use crate::error::{ComposatError, Result};
use crate::geo::SatellitePosition;
use crate::store::BandStoreContext;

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

    /// Return sorted unique nominal resolutions (meters) available for `band`.
    fn band_resolutions(&self, band: &BandKey) -> Result<Vec<u32>> {
        Ok(vec![self.band_meta(band)?.nominal_resolution_m])
    }

    fn access_pattern(&self) -> BandAccessPattern {
        BandAccessPattern::RandomChunks
    }

    fn open_band(
        &self,
        band: &BandKey,
        store_ctx: &BandStoreContext,
    ) -> Result<Arc<dyn BandSource>>;

    /// Return metadata for the native variant of `band` best matching `target_res_m`.
    ///
    /// Multi-resolution datasets select the coarsest available native variant with
    /// `nominal_resolution_m <= target_res_m`, falling back to the finest available
    /// variant when all variants are coarser than `target_res_m`.
    fn band_meta_for_resolution(&self, band: &BandKey, _target_res_m: u32) -> Result<&BandMeta> {
        self.band_meta(band)
    }

    /// Open the native variant of `band` best matching `target_res_m`.
    ///
    /// Implementations must open the same variant whose metadata is returned by
    /// [`Self::band_meta_for_resolution`].
    fn open_band_for_resolution(
        &self,
        band: &BandKey,
        _target_res_m: u32,
        store_ctx: &BandStoreContext,
    ) -> Result<Arc<dyn BandSource>> {
        self.open_band(band, store_ctx)
    }
}

/// Validate rectangle bounds and destination buffer length for random-access reads.
/// Returns `Ok(false)` when the rectangle is empty (`w * h == 0`), or `Ok(true)` when ready to read.
#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_read_rect(
    band: &BandKey,
    width: usize,
    height: usize,
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    dst_len: usize,
) -> Result<bool> {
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

/// Evaluate a brightness temperature in Kelvin from radiance using a Planck ratio,
/// guarding against non-finite/non-positive radiance, ratio, or logarithm inputs.
#[inline]
pub(crate) fn planck_bt_from_radiance(
    radiance: f64,
    numerator: f64,
    add_one_offset: bool,
    map_temp: impl FnOnce(f64) -> f64,
) -> f32 {
    if !radiance.is_finite() || radiance <= 0.0 {
        return f32::NAN;
    }
    let ratio = if add_one_offset {
        1.0 + numerator / radiance
    } else {
        numerator / radiance + 1.0
    };
    if !ratio.is_finite() || ratio <= 1.0 {
        return f32::NAN;
    }
    let denom = ratio.ln();
    if !denom.is_finite() || denom <= 0.0 {
        return f32::NAN;
    }
    let bt = map_temp(denom) as f32;
    if bt.is_finite() && bt > 0.0 { bt } else { f32::NAN }
}

/// Compute 1-based full-disk segment/chunk numbers for `sensor` overlapping
/// a geographic bounding box `[lon_min, lat_min, lon_max, lat_max]` (WGS84 degrees).
///
/// Antimeridian-crossing bboxes are supported either as `lon_min > lon_max`
/// (e.g. `[160.0, -10.0, -160.0, 10.0]`) or using extended longitudes in `[0, 360]`
/// (e.g. `[160.0, -10.0, 200.0, 10.0]`). Points outside the Earth disk are skipped;
/// an empty `Vec` is returned if no sampled point lies on the disk. Currently supports
/// [`SensorKind::Ahi`] (`1..=10`).
pub fn segments_for_bbox(sensor: SensorKind, bbox_deg: [f64; 4]) -> Result<Vec<u8>> {
    let bbox_deg = crate::geo::normalize_geographic_bbox(bbox_deg)?;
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
