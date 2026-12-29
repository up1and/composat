use crate::band::{BandKey, CalibMode, CalibrationLut, CalibrationTarget, PhysicalQuantity};
use crate::error::{Result, ComposatError};

/// Return `true` when all four GOES-R ABI Planck constants are present, finite, and valid.
pub(crate) fn has_valid_planck_constants(
    fk1: Option<f64>,
    fk2: Option<f64>,
    bc1: Option<f64>,
    bc2: Option<f64>,
) -> bool {
    matches!(
        (fk1, fk2, bc1, bc2),
        (Some(fk1), Some(fk2), Some(bc1), Some(bc2))
            if fk1.is_finite()
                && fk1 > 0.0
                && fk2.is_finite()
                && fk2 > 0.0
                && bc1.is_finite()
                && bc2.is_finite()
                && bc2 != 0.0
    )
}

fn validate_planck_constants(
    band: &BandKey,
    fk1: Option<f64>,
    fk2: Option<f64>,
    bc1: Option<f64>,
    bc2: Option<f64>,
) -> Result<(f64, f64, f64, f64)> {
    let fk1 = fk1.ok_or_else(|| ComposatError::Calibration {
        band: band.clone(),
        message: "missing planck_fk1 for IR band".to_string(),
    })?;
    let fk2 = fk2.ok_or_else(|| ComposatError::Calibration {
        band: band.clone(),
        message: "missing planck_fk2 for IR band".to_string(),
    })?;
    let bc1 = bc1.ok_or_else(|| ComposatError::Calibration {
        band: band.clone(),
        message: "missing planck_bc1 for IR band".to_string(),
    })?;
    let bc2 = bc2.ok_or_else(|| ComposatError::Calibration {
        band: band.clone(),
        message: "missing planck_bc2 for IR band".to_string(),
    })?;
    if !has_valid_planck_constants(Some(fk1), Some(fk2), Some(bc1), Some(bc2)) {
        return Err(ComposatError::Calibration {
            band: band.clone(),
            message: format!(
                "invalid Planck constants (fk1={fk1}, fk2={fk2}, bc1={bc1}, bc2={bc2})"
            ),
        });
    }
    Ok((fk1, fk2, bc1, bc2))
}

/// Radiometric calibration parameters extracted from a GOES-R ABI L1b NetCDF-4 file.
#[derive(Clone, Debug)]
pub struct AbiCalibParams {
    pub band: BandKey,
    pub is_vnir: bool,
    pub central_wavelength_um: f64,
    pub scale_factor: f64,
    pub add_offset: f64,
    pub fill_value: Option<i64>,
    pub valid_range: Option<(i64, i64)>,
    /// True only when the HDF5 `Rad` datatype is signed 16-bit integer AND `_Unsigned` is not `"true"`.
    pub signed_raw: bool,
    /// True when `Rad`'s `units` attribute specifies wavenumber radiance (`mW m-2 sr-1 (cm-1)-1`).
    pub rad_is_wavenumber: bool,
    /// VNIR radiance-to-reflectance factor (`kappa0` or fallback `PI * d^2 / esun`).
    pub kappa0: Option<f64>,
    /// IR Planck conversion constants (`T_b = (fk2 / ln(fk1 / L + 1) - bc1) / bc2`).
    pub planck_fk1: Option<f64>,
    pub planck_fk2: Option<f64>,
    pub planck_bc1: Option<f64>,
    pub planck_bc2: Option<f64>,
}

impl AbiCalibParams {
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
        if matches!(target, CalibrationTarget::Radiance)
            && self.rad_is_wavenumber
            && (!wl_um.is_finite() || wl_um <= 0.0)
        {
            return Err(ComposatError::Calibration {
                band: self.band.clone(),
                message: format!(
                    "invalid central wavelength {wl_um} um for wavenumber->wavelength radiance conversion"
                ),
            });
        }

        let kappa0 = if matches!(target, CalibrationTarget::Physical) && self.is_vnir {
            let k = self.kappa0.ok_or_else(|| ComposatError::Calibration {
                band: self.band.clone(),
                message: "missing kappa0 (and esun/earth_sun_distance_anomaly_in_AU) for VNIR band"
                    .to_string(),
            })?;
            if !k.is_finite() || k <= 0.0 {
                return Err(ComposatError::Calibration {
                    band: self.band.clone(),
                    message: format!("invalid kappa0 value {k}"),
                });
            }
            k
        } else {
            0.0
        };

        let (fk1, fk2, bc1, bc2) = if matches!(target, CalibrationTarget::Physical) && !self.is_vnir {
            validate_planck_constants(
                &self.band,
                self.planck_fk1,
                self.planck_fk2,
                self.planck_bc1,
                self.planck_bc2,
            )?
        } else {
            (0.0, 0.0, 0.0, 1.0)
        };

        let wn_to_wl = if self.rad_is_wavenumber {
            10.0 / (wl_um * wl_um)
        } else {
            1.0
        };

        let signed_raw = self.signed_raw;
        let fill_value = self.fill_value;
        let valid_range = self.valid_range;
        let scale_factor = self.scale_factor;
        let add_offset = self.add_offset;
        let is_vnir = self.is_vnir;
        let rad_is_wavenumber = self.rad_is_wavenumber;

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

                let rad = scale_factor * (dn as f64) + add_offset;
                if matches!(target, CalibrationTarget::Radiance) {
                    if !rad.is_finite() {
                        return f32::NAN;
                    }
                    let rad_um = if rad_is_wavenumber {
                        rad * wn_to_wl
                    } else {
                        rad
                    };
                    return if rad_um.is_finite() {
                        rad_um as f32
                    } else {
                        f32::NAN
                    };
                }

                if is_vnir {
                    let refl_pct = rad * kappa0 * 100.0;
                    if refl_pct.is_finite() {
                        refl_pct as f32
                    } else {
                        f32::NAN
                    }
                } else {
                    if !rad.is_finite() || rad <= 0.0 {
                        return f32::NAN;
                    }
                    let ratio = fk1 / rad + 1.0;
                    if !ratio.is_finite() || ratio <= 0.0 {
                        return f32::NAN;
                    }
                    let bt = (fk2 / ratio.ln() - bc1) / bc2;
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
