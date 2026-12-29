use crate::band::{BandKey, PhysicalQuantity};
pub use crate::band::{CalibMode, CalibrationLut, CalibrationTarget};
use crate::error::{Result, ComposatError};
use crate::reader::hsd::header::{BandCalibrationHeader, CalibrationInfo, HsdHeader};

/// Radiometric calibrator converting raw `u16` counts into physical units.
#[derive(Clone, Debug)]
pub struct Calibrator {
    band: BandKey,
    quantity: PhysicalQuantity,
    target: CalibrationTarget,
    error_pixel_count: u16,
    outside_scan_count: u16,
    gain: f64,
    offset: f64,
    kind: CalibratorKind,
}

#[derive(Clone, Debug)]
enum CalibratorKind {
    Vnir {
        rad_to_albedo: f64,
    },
    Ir {
        c0: f64,
        c1: f64,
        c2: f64,
        c1_over_wl5_um: f64,
        c2_over_wl: f64,
    },
}

impl Calibrator {
    pub fn from_header(header: &HsdHeader, mode: CalibMode) -> Result<Self> {
        Self::from_header_with_target(header, mode, CalibrationTarget::Physical)
    }

    pub fn from_header_with_target(
        header: &HsdHeader,
        mode: CalibMode,
        target: CalibrationTarget,
    ) -> Result<Self> {
        let band = header
            .band_key()
            .ok_or_else(|| ComposatError::Calibration {
                band: BandKey::from(format!("band_{}", header.calib.band_number)),
                message: format!("invalid band number {}", header.calib.band_number),
            })?;
        Self::from_calib_info_with_target(band, &header.calib, mode, target)
    }

    pub fn from_calib_info(
        band: BandKey,
        calib: &CalibrationInfo,
        mode: CalibMode,
    ) -> Result<Self> {
        Self::from_calib_info_with_target(band, calib, mode, CalibrationTarget::Physical)
    }

    pub fn from_calib_info_with_target(
        band: BandKey,
        calib: &CalibrationInfo,
        mode: CalibMode,
        target: CalibrationTarget,
    ) -> Result<Self> {
        let is_physical = matches!(target, CalibrationTarget::Physical);
        let (gain, offset, kind) = match &calib.band_specific {
            BandCalibrationHeader::Vnir(v) => {
                let use_update = matches!(mode, CalibMode::Update)
                    && v.coeff_update_time_mjd.is_finite()
                    && v.coeff_update_time_mjd > 0.0
                    && v.cali_gain.is_finite()
                    && v.cali_offset.is_finite();
                let (g, o) = if use_update {
                    (v.cali_gain, v.cali_offset)
                } else {
                    (calib.gain, calib.offset)
                };
                if !g.is_finite() || !o.is_finite() {
                    return Err(ComposatError::Calibration {
                        band,
                        message: format!("non-finite gain/offset ({g}, {o})"),
                    });
                }
                if is_physical && (!v.rad_to_albedo.is_finite() || v.rad_to_albedo <= 0.0) {
                    return Err(ComposatError::Calibration {
                        band,
                        message: format!("invalid rad_to_albedo {}", v.rad_to_albedo),
                    });
                }
                (
                    g,
                    o,
                    CalibratorKind::Vnir {
                        rad_to_albedo: v.rad_to_albedo,
                    },
                )
            }
            BandCalibrationHeader::Ir(ir) => {
                if !calib.gain.is_finite() || !calib.offset.is_finite() {
                    return Err(ComposatError::Calibration {
                        band,
                        message: format!(
                            "non-finite gain/offset ({}, {})",
                            calib.gain, calib.offset
                        ),
                    });
                }
                let wavelength_m = calib.central_wavelength_um * 1e-6;
                if !wavelength_m.is_finite() || wavelength_m <= 0.0 {
                    return Err(ComposatError::Calibration {
                        band,
                        message: format!(
                            "invalid central wavelength {} um",
                            calib.central_wavelength_um
                        ),
                    });
                }
                let (c1_over_wl5_um, c2_over_wl) = if is_physical {
                    if !ir.c0_rad2tb.is_finite()
                        || !ir.c1_rad2tb.is_finite()
                        || !ir.c2_rad2tb.is_finite()
                    {
                        return Err(ComposatError::Calibration {
                            band,
                            message: format!(
                                "non-finite IR rad2tb coefficients (c0={}, c1={}, c2={})",
                                ir.c0_rad2tb, ir.c1_rad2tb, ir.c2_rad2tb
                            ),
                        });
                    }
                    if !ir.speed_of_light.is_finite()
                        || ir.speed_of_light <= 0.0
                        || !ir.planck_constant.is_finite()
                        || ir.planck_constant <= 0.0
                        || !ir.boltzmann_constant.is_finite()
                        || ir.boltzmann_constant <= 0.0
                    {
                        return Err(ComposatError::Calibration {
                            band,
                            message: format!(
                                "invalid Planck constants (c={}, h={}, k={})",
                                ir.speed_of_light, ir.planck_constant, ir.boltzmann_constant
                            ),
                        });
                    }
                    // Precompute loop-invariant Planck terms; rad_si = rad * 1e6.
                    let c1_planck =
                        2.0 * ir.planck_constant * ir.speed_of_light * ir.speed_of_light;
                    let c2_planck = ir.planck_constant * ir.speed_of_light / ir.boltzmann_constant;
                    let wl5 = wavelength_m.powi(5);
                    let c1_over_wl5_um = c1_planck / (wl5 * 1e6);
                    let c2_over_wl = c2_planck / wavelength_m;
                    if !c1_over_wl5_um.is_finite()
                        || c1_over_wl5_um <= 0.0
                        || !c2_over_wl.is_finite()
                        || c2_over_wl <= 0.0
                    {
                        return Err(ComposatError::Calibration {
                            band,
                            message: format!(
                                "invalid derived Planck terms (c1_over_wl5_um={c1_over_wl5_um}, c2_over_wl={c2_over_wl})"
                            ),
                        });
                    }
                    (c1_over_wl5_um, c2_over_wl)
                } else {
                    (0.0, 0.0)
                };
                (
                    calib.gain,
                    calib.offset,
                    CalibratorKind::Ir {
                        c0: ir.c0_rad2tb,
                        c1: ir.c1_rad2tb,
                        c2: ir.c2_rad2tb,
                        c1_over_wl5_um,
                        c2_over_wl,
                    },
                )
            }
        };

        let quantity = match target {
            CalibrationTarget::Physical => match calib.band_specific {
                BandCalibrationHeader::Vnir(_) => PhysicalQuantity::ReflectancePercent,
                BandCalibrationHeader::Ir(_) => PhysicalQuantity::BrightnessTemperatureK,
            },
            CalibrationTarget::Radiance => PhysicalQuantity::Radiance,
        };

        Ok(Self {
            band,
            quantity,
            target,
            error_pixel_count: calib.error_pixel_count,
            outside_scan_count: calib.outside_scan_count,
            gain,
            offset,
            kind,
        })
    }

    #[inline]
    pub fn target(&self) -> CalibrationTarget {
        self.target
    }

    #[inline]
    pub fn band(&self) -> &BandKey {
        &self.band
    }

    #[inline]
    pub fn quantity(&self) -> PhysicalQuantity {
        self.quantity
    }

    #[inline]
    pub fn gain(&self) -> f64 {
        self.gain
    }

    #[inline]
    pub fn offset(&self) -> f64 {
        self.offset
    }

    /// Exact double-precision calibration of a single raw `u16` pixel count.
    #[inline]
    pub fn calibrate_pixel_exact(&self, count: u16) -> f32 {
        if count == self.error_pixel_count || count == self.outside_scan_count {
            return f32::NAN;
        }
        let rad = self.gain * (count as f64) + self.offset;
        if matches!(self.target, CalibrationTarget::Radiance) {
            let v = rad as f32;
            return if v.is_finite() { v } else { f32::NAN };
        }
        match self.kind {
            CalibratorKind::Vnir { rad_to_albedo } => {
                let refl = (rad_to_albedo * rad * 100.0) as f32;
                if refl.is_finite() {
                    refl
                } else {
                    f32::NAN
                }
            }
            CalibratorKind::Ir {
                c0,
                c1,
                c2,
                c1_over_wl5_um,
                c2_over_wl,
            } => {
                if !rad.is_finite() || rad <= 0.0 {
                    return f32::NAN;
                }
                let ratio = 1.0 + c1_over_wl5_um / rad;
                if !ratio.is_finite() || ratio <= 1.0 {
                    return f32::NAN;
                }
                let denom = ratio.ln();
                if !denom.is_finite() || denom <= 0.0 {
                    return f32::NAN;
                }
                let te = c2_over_wl / denom;
                let bt = (c0 + c1 * te + c2 * te * te) as f32;
                if bt.is_finite() && bt > 0.0 {
                    bt
                } else {
                    f32::NAN
                }
            }
        }
    }

    /// Precompute a 256 KB exact lookup table covering all `0..=65535` counts.
    pub fn build_lut(&self) -> CalibrationLut {
        CalibrationLut::from_fn(self.band.clone(), self.quantity, |c| {
            self.calibrate_pixel_exact(c)
        })
    }
}
