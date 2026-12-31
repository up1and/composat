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
    if !refl_pct.is_finite()
        || !sun_zenith_deg.is_finite()
        || !cfg.correction_limit_deg.is_finite()
        || cfg.correction_limit_deg >= 90.0
    {
        return f32::NAN;
    }
    let out = if sun_zenith_deg <= cfg.correction_limit_deg {
        let cos_s = sun_zenith_deg.max(0.0).to_radians().cos();
        if cos_s > 0.0 {
            refl_pct / cos_s
        } else {
            f32::NAN
        }
    } else {
        let cos_limit = cfg.correction_limit_deg.max(0.0).to_radians().cos();
        if cos_limit <= 0.0 {
            f32::NAN
        } else {
            match cfg.max_sza_deg {
                None => refl_pct / cos_limit,
                Some(max_sza) => {
                    if !max_sza.is_finite() {
                        f32::NAN
                    } else if sun_zenith_deg >= max_sza || max_sza <= cfg.correction_limit_deg {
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
    };
    if out.is_finite() { out } else { f32::NAN }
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

/// Configuration for `sunz_reduce_pixel` (smooth twilight signal reduction).
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct SunZenithReducerConfig {
    /// Solar zenith angle (degrees) where signal reduction begins.
    pub correction_limit_deg: f32,
    /// Solar zenith angle (degrees) at and beyond which the signal becomes `0.0`.
    pub max_sza_deg: f32,
    /// Non-linearity exponent applied to the logarithmic twilight taper.
    pub strength: f32,
}

impl Default for SunZenithReducerConfig {
    fn default() -> Self {
        Self {
            correction_limit_deg: 80.0,
            max_sza_deg: 90.0,
            strength: 1.3,
        }
    }
}

/// Reduce signal strength smoothly across `[correction_limit_deg, max_sza_deg]`.
///
/// Preserves `NaN` from either input.
#[inline]
pub fn sunz_reduce_pixel(val: f32, sun_zenith_deg: f32, cfg: SunZenithReducerConfig) -> f32 {
    if !val.is_finite()
        || !sun_zenith_deg.is_finite()
        || !cfg.correction_limit_deg.is_finite()
        || !cfg.max_sza_deg.is_finite()
        || !cfg.strength.is_finite()
        || cfg.strength <= 0.0
    {
        return f32::NAN;
    }
    if sun_zenith_deg < cfg.correction_limit_deg {
        return val;
    }
    let span = cfg.max_sza_deg - cfg.correction_limit_deg;
    if sun_zenith_deg >= cfg.max_sza_deg || !span.is_finite() || span <= 0.0 {
        return 0.0;
    }
    let t = ((sun_zenith_deg - cfg.correction_limit_deg) / span).clamp(0.0, 1.0);
    let r = (1.0 - (t + 1.0).log2()).clamp(0.0, 1.0);
    let rs = r.powf(cfg.strength);
    let omrs = (1.0 - r).powf(cfg.strength);
    let denom = rs + omrs;
    let factor = if denom > 0.0 && denom.is_finite() {
        rs / denom
    } else {
        0.0
    };
    val * factor
}

/// Vector-friendly slice application of `sunz_reduce_pixel`.
pub fn sunz_reduce_slice(
    src: &[f32],
    sun_zenith: &[f32],
    cfg: SunZenithReducerConfig,
    dst: &mut [f32],
) {
    let n = src.len();
    debug_assert_eq!(sun_zenith.len(), n);
    debug_assert_eq!(dst.len(), n);
    for i in 0..n {
        dst[i] = sunz_reduce_pixel(src[i], sun_zenith[i], cfg);
    }
}

/// In-place application of `sunz_reduce_pixel`.
pub fn sunz_reduce_in_place(buf: &mut [f32], sun_zenith: &[f32], cfg: SunZenithReducerConfig) {
    let n = buf.len();
    debug_assert_eq!(sun_zenith.len(), n);
    for i in 0..n {
        buf[i] = sunz_reduce_pixel(buf[i], sun_zenith[i], cfg);
    }
}
