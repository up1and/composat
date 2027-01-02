use std::f64::consts::PI;
use std::sync::Arc;

use crate::band::{BandKey, CalibMode, CalibrationLut, CalibrationTarget, PhysicalQuantity};
use crate::error::{ComposatError, Result};
use crate::reader::hdf5_util::Hdf5Calibrator;

/// Radiometric calibration parameters extracted from a FY-4B AGRI L1 HDF5 file.
#[derive(Clone, Debug)]
pub struct AgriCalibParams {
    pub band: BandKey,
    pub channel_num: u8,
    pub is_vnir: bool,
    pub central_wavelength_um: f64,
    /// Per-DN calibration lookup table (`Calibration/CALChannelXX`).
    pub cal_table: Arc<[f32]>,
    pub cal_fill_value: f32,
    pub dn_fill_value: Option<u16>,
    pub valid_range: Option<(i64, i64)>,
    /// Linear radiance coefficients `(scale, offset)` indexed by the file's local channel row.
    pub scale_offset: Option<(f64, f64)>,
    /// Bandpass-weighted solar irradiance `W / (m^2 * um)` for VNIR channels (`Calibration/ESUN`).
    pub esun: Option<f64>,
    pub earth_sun_distance_au: f64,
}

#[inline]
fn is_invalid_cal_value(val: f32, cal_fill: f32) -> bool {
    !val.is_finite()
        || val <= -65_000.0
        || (cal_fill.is_finite() && (val - cal_fill).abs() <= 1e-3 * cal_fill.abs().max(1.0))
}

impl AgriCalibParams {
    /// Physical quantity produced under `CalibrationTarget::Physical`.
    #[inline]
    pub fn physical_quantity(&self) -> PhysicalQuantity {
        if self.is_vnir {
            PhysicalQuantity::ReflectancePercent
        } else {
            PhysicalQuantity::BrightnessTemperatureK
        }
    }

    /// Precompute a 65536-entry lookup table mapping raw `u16` DN values to calibrated `f32`.
    pub fn build_lut(&self, _mode: CalibMode, target: CalibrationTarget) -> Result<CalibrationLut> {
        let quantity = match target {
            CalibrationTarget::Physical => self.physical_quantity(),
            CalibrationTarget::Radiance => PhysicalQuantity::Radiance,
        };

        let inv_pi_d2 = if matches!(target, CalibrationTarget::Radiance) && self.is_vnir {
            let esun = self.esun.ok_or_else(|| ComposatError::Calibration {
                band: self.band.clone(),
                message: "missing ESUN for AGRI VNIR radiance calibration".to_string(),
            })?;
            let d = self.earth_sun_distance_au;
            if !esun.is_finite() || esun <= 0.0 || !d.is_finite() || d <= 0.0 {
                return Err(ComposatError::Calibration {
                    band: self.band.clone(),
                    message: format!("invalid ESUN ({esun}) or earth_sun_distance_au ({d})"),
                });
            }
            esun / (PI * d * d)
        } else {
            0.0
        };

        let (scale, offset) = if matches!(target, CalibrationTarget::Radiance) && !self.is_vnir {
            let (s, o) = self.scale_offset.ok_or_else(|| ComposatError::Calibration {
                band: self.band.clone(),
                message: "missing CALIBRATION_COEF(SCALE+OFFSET) for AGRI IR radiance calibration"
                    .to_string(),
            })?;
            if !s.is_finite() || !o.is_finite() {
                return Err(ComposatError::Calibration {
                    band: self.band.clone(),
                    message: format!("non-finite CALIBRATION_COEF (scale={s}, offset={o})"),
                });
            }
            (s, o)
        } else {
            (0.0, 0.0)
        };

        let cal_table = Arc::clone(&self.cal_table);
        let cal_fill = self.cal_fill_value;
        let dn_fill = self.dn_fill_value;
        let valid_range = self.valid_range;
        let is_vnir = self.is_vnir;

        Ok(CalibrationLut::from_fn(self.band.clone(), quantity, move |dn| {
            if dn_fill == Some(dn) {
                return f32::NAN;
            }
            let dn_i = dn as i64;
            if let Some((vmin, vmax)) = valid_range {
                if dn_i < vmin || dn_i > vmax {
                    return f32::NAN;
                }
            }
            let Some(&cal_val) = cal_table.get(dn as usize) else {
                return f32::NAN;
            };
            if is_invalid_cal_value(cal_val, cal_fill) {
                return f32::NAN;
            }

            match (target, is_vnir) {
                (CalibrationTarget::Physical, true) => {
                    let v = cal_val * 100.0;
                    if v.is_finite() { v } else { f32::NAN }
                }
                (CalibrationTarget::Physical, false) => {
                    if cal_val.is_finite() && cal_val > 0.0 { cal_val } else { f32::NAN }
                }
                (CalibrationTarget::Radiance, true) => {
                    let v = (cal_val as f64 * inv_pi_d2) as f32;
                    if v.is_finite() { v } else { f32::NAN }
                }
                (CalibrationTarget::Radiance, false) => {
                    let v = (scale * dn as f64 + offset) as f32;
                    if v.is_finite() { v } else { f32::NAN }
                }
            }
        }))
    }
}

impl Hdf5Calibrator for AgriCalibParams {
    fn build_lut(&self, mode: CalibMode, target: CalibrationTarget) -> Result<CalibrationLut> {
        self.build_lut(mode, target)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vnir_params(esun: Option<f64>) -> AgriCalibParams {
        let mut table = vec![0.0_f32; 4096];
        table[100] = 0.25;
        table[200] = -65_535.0;
        AgriCalibParams {
            band: BandKey::new("C02"),
            channel_num: 2,
            is_vnir: true,
            central_wavelength_um: 0.65,
            cal_table: Arc::from(table),
            cal_fill_value: -65_535.0,
            dn_fill_value: Some(65_535),
            valid_range: Some((0, 4095)),
            scale_offset: Some((0.0002844, -0.0215)),
            esun,
            earth_sun_distance_au: 0.9833547124,
        }
    }

    fn ir_params(ch: u8, max_k: f32, scale_offset: Option<(f64, f64)>) -> AgriCalibParams {
        let mut table = vec![250.0_f32; 4096];
        table[0] = max_k;
        table[10] = 300.5;
        table[20] = -65_535.0;
        table[30] = -10.0;
        AgriCalibParams {
            band: BandKey::new(format!("C{ch:02}")),
            channel_num: ch,
            is_vnir: false,
            central_wavelength_um: if ch <= 8 { 3.75 } else { 10.8 },
            cal_table: Arc::from(table),
            cal_fill_value: -65_535.0,
            dn_fill_value: Some(65_535),
            valid_range: Some((0, 4095)),
            scale_offset,
            esun: None,
            earth_sun_distance_au: 0.9833547124,
        }
    }

    #[test]
    fn vnir_physical_radiance_and_invalid_masks() {
        let p = vnir_params(Some(1607.5295));
        let phys = p.build_lut(CalibMode::Nominal, CalibrationTarget::Physical).unwrap();
        assert_eq!(phys.quantity(), PhysicalQuantity::ReflectancePercent);
        assert!((phys.calibrate_pixel(100) - 25.0).abs() < 1e-5);
        assert!(phys.calibrate_pixel(200).is_nan());
        assert!(phys.calibrate_pixel(4096).is_nan());
        assert!(phys.calibrate_pixel(65_535).is_nan());

        let rad = p.build_lut(CalibMode::Nominal, CalibrationTarget::Radiance).unwrap();
        let d = 0.9833547124_f64;
        let expected = (0.25_f64 * 1607.5295 / (PI * d * d)) as f32;
        assert!((rad.calibrate_pixel(100) - expected).abs() < 1e-3);
        assert!(rad.calibrate_pixel(200).is_nan());

        let missing = vnir_params(None);
        assert!(missing.build_lut(CalibMode::Nominal, CalibrationTarget::Radiance).is_err());
    }

    #[test]
    fn ir_dual_375_ranges_radiance_and_guards() {
        let c07 = ir_params(7, 404.99, Some((-0.0029591168, 12.118389)));
        let c08 = ir_params(8, 341.0, Some((-0.0005024068, 2.057655)));
        let lut7 = c07.build_lut(CalibMode::Nominal, CalibrationTarget::Physical).unwrap();
        let lut8 = c08.build_lut(CalibMode::Nominal, CalibrationTarget::Physical).unwrap();
        assert_eq!(lut7.quantity(), PhysicalQuantity::BrightnessTemperatureK);
        assert!((lut7.calibrate_pixel(0) - 404.99).abs() < 1e-4);
        assert!((lut8.calibrate_pixel(0) - 341.0).abs() < 1e-4);
        assert!((lut7.calibrate_pixel(10) - 300.5).abs() < 1e-4);
        assert!(lut7.calibrate_pixel(20).is_nan());
        assert!(lut7.calibrate_pixel(30).is_nan()); // non-positive Kelvin masked
        assert!(lut7.calibrate_pixel(4096).is_nan());
        assert!(lut7.calibrate_pixel(65_535).is_nan());

        let rad8 = c08.build_lut(CalibMode::Nominal, CalibrationTarget::Radiance).unwrap();
        let expected = (-0.0005024068 * 10.0 + 2.057655) as f32;
        assert!((rad8.calibrate_pixel(10) - expected).abs() < 1e-5);
        assert!(rad8.calibrate_pixel(20).is_nan());

        let missing = ir_params(13, 339.69, None);
        assert!(missing.build_lut(CalibMode::Nominal, CalibrationTarget::Radiance).is_err());
    }
}
