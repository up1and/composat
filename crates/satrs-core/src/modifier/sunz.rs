/// Configuration for `SunZenithCorrector`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SunZenithConfig {
    /// Maximum solar zenith angle (degrees) up to which full `1 / cos(sunz)` is applied.
    pub correction_limit_deg: f32,
    /// Optional upper solar zenith limit (degrees).
    /// Between `correction_limit_deg` and `max_sza_deg`, reflectance tapers logarithmically
    /// (`1 - log2(1 + t)`) to `0.0`.
    /// When `None`, a constant `1 / cos(correction_limit_deg)` factor is applied past the limit.
    pub max_sza_deg: Option<f32>,
}

impl Default for SunZenithConfig {
    fn default() -> Self {
        Self {
            correction_limit_deg: 88.0,
            max_sza_deg: Some(95.0),
        }
    }
}

/// Apply solar zenith angle correction to a single reflectance sample (%).
///
/// Preserves `NaN` from either input.
#[inline]
pub fn sunz_correct_pixel(refl_pct: f32, sun_zenith_deg: f32, cfg: SunZenithConfig) -> f32 {
    if refl_pct.is_nan() || sun_zenith_deg.is_nan() {
        return f32::NAN;
    }
    if sun_zenith_deg <= cfg.correction_limit_deg {
        return refl_pct / sun_zenith_deg.max(0.0).to_radians().cos();
    }
    let cos_limit = cfg.correction_limit_deg.max(0.0).to_radians().cos();
    match cfg.max_sza_deg {
        None => refl_pct / cos_limit,
        Some(max_sza) => {
            if sun_zenith_deg >= max_sza || max_sza <= cfg.correction_limit_deg {
                0.0
            } else {
                let grad_factor = (sun_zenith_deg - cfg.correction_limit_deg)
                    / (max_sza - cfg.correction_limit_deg);
                let factor = (1.0 - (grad_factor + 1.0).log2()).max(0.0);
                (refl_pct / cos_limit) * factor
            }
        }
    }
}

/// Vector-friendly slice application of `sunz_correct_pixel`.
pub fn sunz_correct_slice(
    src: &[f32],
    sun_zenith: &[f32],
    cfg: SunZenithConfig,
    dst: &mut [f32],
) {
    let n = src.len();
    debug_assert_eq!(sun_zenith.len(), n);
    debug_assert_eq!(dst.len(), n);
    for i in 0..n {
        dst[i] = sunz_correct_pixel(src[i], sun_zenith[i], cfg);
    }
}
