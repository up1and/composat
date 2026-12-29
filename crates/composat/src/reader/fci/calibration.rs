use std::f64::consts::PI;

use crate::band::{BandKey, CalibMode, CalibrationLut, CalibrationTarget, PhysicalQuantity};
use crate::error::{Result, ComposatError};

/// Radiometric calibration parameters extracted from a Meteosat-12 (MTG-I1) FCI L1c NetCDF-4 file.
#[derive(Clone, Debug)]
pub struct FciCalibParams {
    pub band: BandKey,
    pub is_vnir: bool,
    pub central_wavelength_um: f64,
    pub scale_factor: f64,
    pub add_offset: f64,
    /// Optional dual-gain warm-range calibration (e.g. `ir_38` high-temperature pixels).
    pub warm_scale_factor: Option<f64>,
    pub warm_add_offset: Option<f64>,
    pub fill_value: Option<i64>,
    pub valid_range: Option<(i64, i64)>,
    pub valid_cold_range: Option<(i64, i64)>,
    /// True only when the HDF5 `effective_radiance` datatype is signed 16-bit AND `_Unsigned` is not `"true"`.
    pub signed_raw: bool,
    /// `radiance_unit_conversion_coefficient`: converts `mW m^-2 sr^-1 (cm^-1)^-1` to `W m^-2 sr^-1 um^-1`.
    pub radiance_unit_conversion: Option<f64>,
    /// `channel_effective_solar_irradiance` at 1 AU in `mW m^-2 (cm^-1)^-1`.
    pub solar_irradiance: Option<f64>,
    /// Earth-Sun distance in AU (defaults to `1.0` when unavailable).
    pub earth_sun_distance_au: f64,
    /// IR Planck conversion constants (`T_b = ((c2 * vc) / ln(1 + c1 * vc^3 / L) - b) / a`).
    pub vc: Option<f64>,
    pub a: Option<f64>,
    pub b: Option<f64>,
    pub c1: Option<f64>,
    pub c2: Option<f64>,
}

impl FciCalibParams {
    /// Physical quantity produced under `CalibrationTarget::Physical`.
    #[inline]
    pub fn physical_quantity(&self) -> PhysicalQuantity {
        if self.is_vnir {
            PhysicalQuantity::ReflectancePercent
        } else {
            PhysicalQuantity::BrightnessTemperatureK
        }
    }

    /// Precompute a 65536-entry lookup table mapping raw 16-bit bit-patterns to calibrated `f32`.
    pub fn build_lut(&self, _mode: CalibMode, target: CalibrationTarget) -> Result<CalibrationLut> {
        if !self.scale_factor.is_finite() || !self.add_offset.is_finite() {
            return Err(ComposatError::Calibration {
                band: self.band.clone(),
                message: format!(
                    "non-finite scale_factor/add_offset ({}, {})",
                    self.scale_factor, self.add_offset
                ),
            });
        }

        let quantity = match target {
            CalibrationTarget::Physical => self.physical_quantity(),
            CalibrationTarget::Radiance => PhysicalQuantity::Radiance,
        };

        let wl_um = self.central_wavelength_um;
        let rad_uconv = match self.radiance_unit_conversion {
            Some(u) if u.is_finite() && u > 0.0 => u,
            _ if matches!(target, CalibrationTarget::Radiance) => {
                if !wl_um.is_finite() || wl_um <= 0.0 {
                    return Err(ComposatError::Calibration {
                        band: self.band.clone(),
                        message: format!(
                            "invalid central wavelength {wl_um} um for FCI radiance unit conversion"
                        ),
                    });
                }
                10.0 / (wl_um * wl_um)
            }
            _ => 1.0,
        };

        let (solar_irrad, d_au) = if matches!(target, CalibrationTarget::Physical) && self.is_vnir {
            let irr = self.solar_irradiance.ok_or_else(|| ComposatError::Calibration {
                band: self.band.clone(),
                message: "missing channel_effective_solar_irradiance for FCI VNIR band".to_string(),
            })?;
            if !irr.is_finite() || irr <= 0.0 {
                return Err(ComposatError::Calibration {
                    band: self.band.clone(),
                    message: format!("invalid channel_effective_solar_irradiance value {irr}"),
                });
            }
            let d = if self.earth_sun_distance_au.is_finite() && self.earth_sun_distance_au > 0.0 {
                self.earth_sun_distance_au
            } else {
                1.0
            };
            (irr, d)
        } else {
            (1.0, 1.0)
        };

        let (c1_vc3, c2_vc, a, b) = if matches!(target, CalibrationTarget::Physical) && !self.is_vnir {
            let vc = self.vc.ok_or_else(|| ComposatError::Calibration {
                band: self.band.clone(),
                message: "missing radiance_to_bt_conversion_coefficient_wavenumber for FCI IR band"
                    .to_string(),
            })?;
            let a = self.a.ok_or_else(|| ComposatError::Calibration {
                band: self.band.clone(),
                message: "missing radiance_to_bt_conversion_coefficient_a for FCI IR band"
                    .to_string(),
            })?;
            let b = self.b.ok_or_else(|| ComposatError::Calibration {
                band: self.band.clone(),
                message: "missing radiance_to_bt_conversion_coefficient_b for FCI IR band"
                    .to_string(),
            })?;
            let c1 = self.c1.ok_or_else(|| ComposatError::Calibration {
                band: self.band.clone(),
                message: "missing radiance_to_bt_conversion_constant_c1 for FCI IR band"
                    .to_string(),
            })?;
            let c2 = self.c2.ok_or_else(|| ComposatError::Calibration {
                band: self.band.clone(),
                message: "missing radiance_to_bt_conversion_constant_c2 for FCI IR band"
                    .to_string(),
            })?;
            if !vc.is_finite()
                || vc <= 0.0
                || !a.is_finite()
                || a == 0.0
                || !b.is_finite()
                || !c1.is_finite()
                || c1 <= 0.0
                || !c2.is_finite()
                || c2 <= 0.0
            {
                return Err(ComposatError::Calibration {
                    band: self.band.clone(),
                    message: format!(
                        "invalid FCI Planck constants (vc={vc}, a={a}, b={b}, c1={c1}, c2={c2})"
                    ),
                });
            }
            (c1 * vc * vc * vc, c2 * vc, a, b)
        } else {
            (0.0, 0.0, 1.0, 0.0)
        };

        let signed_raw = self.signed_raw;
        let fill_value = self.fill_value;
        let valid_range = self.valid_range;
        let valid_cold_range = self.valid_cold_range;
        let scale_factor = self.scale_factor;
        let add_offset = self.add_offset;
        let warm_scale = self.warm_scale_factor;
        let warm_offset = self.warm_add_offset;
        let is_vnir = self.is_vnir;
        let vnir_factor = 100.0 * PI * d_au * d_au / solar_irrad;

        Ok(CalibrationLut::from_fn(
            self.band.clone(),
            quantity,
            move |raw_bits| {
                let dn: i64 = if signed_raw {
                    (raw_bits as i16) as i64
                } else {
                    raw_bits as i64
                };
                if fill_value == Some(dn) {
                    return f32::NAN;
                }
                if let Some((vmin, vmax)) = valid_range {
                    if dn < vmin || dn > vmax {
                        return f32::NAN;
                    }
                }

                let rad_wn = if let Some((_, cmax)) = valid_cold_range {
                    if dn > cmax {
                        match (warm_scale, warm_offset) {
                            (Some(ws), Some(wa))
                                if ws.is_finite() && ws != 0.0 && wa.is_finite() =>
                            {
                                ws * (dn as f64) + wa
                            }
                            _ => return f32::NAN,
                        }
                    } else {
                        scale_factor * (dn as f64) + add_offset
                    }
                } else {
                    scale_factor * (dn as f64) + add_offset
                };

                if matches!(target, CalibrationTarget::Radiance) {
                    if !rad_wn.is_finite() {
                        return f32::NAN;
                    }
                    let rad_um = rad_wn * rad_uconv;
                    return if rad_um.is_finite() {
                        rad_um as f32
                    } else {
                        f32::NAN
                    };
                }

                if is_vnir {
                    let refl_pct = rad_wn * vnir_factor;
                    if refl_pct.is_finite() {
                        refl_pct as f32
                    } else {
                        f32::NAN
                    }
                } else {
                    if !rad_wn.is_finite() || rad_wn <= 0.0 {
                        return f32::NAN;
                    }
                    let ratio = 1.0 + c1_vc3 / rad_wn;
                    if !ratio.is_finite() || ratio <= 0.0 {
                        return f32::NAN;
                    }
                    let bt = (c2_vc / ratio.ln() - b) / a;
                    if bt.is_finite() && bt > 0.0 {
                        bt as f32
                    } else {
                        f32::NAN
                    }
                }
            },
        ))
    }
}
