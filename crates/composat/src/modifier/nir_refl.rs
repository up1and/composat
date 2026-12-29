/// Configuration for deriving the solar reflective component of 3.7–3.9 um NIR bands.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct NirReflectanceConfig {
    /// Solar zenith angle (degrees) above which `cos(sunz)` is clamped when computing solar radiance.
    pub sunz_threshold_deg: f32,
    /// Optional solar zenith angle limit (degrees) beyond which reflectance is masked to `NaN`.
    pub masking_limit_deg: Option<f32>,
}

impl Default for NirReflectanceConfig {
    fn default() -> Self {
        Self {
            sunz_threshold_deg: 85.0,
            masking_limit_deg: Some(88.0),
        }
    }
}

const H_PLANCK: f64 = 6.626_070_15e-34;
const C_LIGHT: f64 = 2.997_924_58e8;
const K_BOLTZMANN: f64 = 1.380_649e-23;

/// ASTM E-490 extraterrestrial solar spectral irradiance knots (`W m^-2 um^-1`) over 3.5–4.1 um.
const ASTM_E490_NIR_KNOTS: [(f64, f64); 17] = [
    (3.50, 13.730),
    (3.60, 12.680),
    (3.70, 11.620),
    (3.74, 11.080),
    (3.78, 10.780),
    (3.80, 10.570),
    (3.82, 10.380),
    (3.84, 10.190),
    (3.86, 9.983),
    (3.88, 9.782),
    (3.90, 9.599),
    (3.92, 9.427),
    (3.94, 9.233),
    (3.96, 9.032),
    (3.98, 8.857),
    (4.00, 8.680),
    (4.10, 7.900),
];

/// Compute Planck blackbody spectral radiance in `W m^-2 sr^-1 um^-1`.
#[inline]
pub fn planck_radiance_um(wavelength_um: f64, temp_k: f64) -> f64 {
    if !wavelength_um.is_finite() || !temp_k.is_finite() || wavelength_um <= 0.0 || temp_k <= 0.0 {
        return f64::NAN;
    }
    let wl_m = wavelength_um * 1e-6;
    let c1 = 2.0 * H_PLANCK * C_LIGHT * C_LIGHT;
    let c2 = H_PLANCK * C_LIGHT / K_BOLTZMANN;
    let exp_arg = c2 / (wl_m * temp_k);
    if exp_arg > 700.0 {
        return 0.0;
    }
    let rad_si = (c1 / wl_m.powi(5)) / (exp_arg.exp() - 1.0);
    rad_si * 1e-6
}

/// Interpolate ASTM E-490 TOA solar spectral irradiance (`W m^-2 um^-1`) for `3.50..=4.10 um`.
#[inline]
pub fn solar_irradiance_um(wavelength_um: f64) -> f64 {
    if wavelength_um <= ASTM_E490_NIR_KNOTS[0].0 {
        return ASTM_E490_NIR_KNOTS[0].1;
    }
    let last = ASTM_E490_NIR_KNOTS.len() - 1;
    if wavelength_um >= ASTM_E490_NIR_KNOTS[last].0 {
        return ASTM_E490_NIR_KNOTS[last].1;
    }
    for w in ASTM_E490_NIR_KNOTS.windows(2) {
        let (x0, y0) = w[0];
        let (x1, y1) = w[1];
        if wavelength_um <= x1 {
            let t = (wavelength_um - x0) / (x1 - x0);
            return y0 + t * (y1 - y0);
        }
    }
    ASTM_E490_NIR_KNOTS[last].1
}

/// Derive the daytime solar reflective component (%) of a 3.7–3.9 um NIR channel
/// by subtracting thermal emission estimated from an 11 um window band (with optional
/// Rosenfeld CO2 absorption correction from a 13.3/13.4 um band).
#[inline]
pub fn nir_reflectance_pixel(
    tb_nir: f32,
    tb_therm: f32,
    tb_co2: Option<f32>,
    sun_zenith_deg: f32,
    wavelength_um: f64,
    sun_earth_distance_au: f64,
    cfg: NirReflectanceConfig,
) -> f32 {
    if !tb_nir.is_finite()
        || !tb_therm.is_finite()
        || !sun_zenith_deg.is_finite()
        || tb_nir <= 1.0
        || tb_therm <= 1.0
    {
        return f32::NAN;
    }
    if let Some(lim) = cfg.masking_limit_deg {
        if sun_zenith_deg < 0.0 || sun_zenith_deg > lim {
            return f32::NAN;
        }
    }

    let l_nir = planck_radiance_um(wavelength_um, tb_nir as f64);
    let l_th_raw = planck_radiance_um(wavelength_um, tb_therm as f64);
    let co2_corr = match tb_co2 {
        Some(t13) if t13.is_finite() && t13 > 1.0 => {
            let t11 = tb_therm as f64;
            let t_co2 = t13 as f64;
            ((t11 - 0.25 * (t11 - t_co2)) / t11).powi(4).clamp(0.1, 2.0)
        }
        _ => 1.0,
    };
    let l_th = l_th_raw * co2_corr;

    let mu0 = (sun_zenith_deg.clamp(0.0, cfg.sunz_threshold_deg) as f64)
        .to_radians()
        .cos();
    let d_au = if sun_earth_distance_au.is_finite() && sun_earth_distance_au > 0.0 {
        sun_earth_distance_au
    } else {
        1.0
    };
    let l_sun = solar_irradiance_um(wavelength_um) * mu0 / (std::f64::consts::PI * d_au * d_au);
    let denom = l_sun - l_th;
    if !denom.is_finite() || denom < 0.01 {
        return f32::NAN;
    }
    let refl = (l_nir - l_th) / denom;
    if refl.is_finite() {
        (refl * 100.0) as f32
    } else {
        f32::NAN
    }
}

/// Slice application of `nir_reflectance_pixel`.
pub fn nir_reflectance_slice(
    tb_nir: &[f32],
    tb_therm: &[f32],
    tb_co2: Option<&[f32]>,
    sun_zenith: &[f32],
    wavelength_um: f64,
    sun_earth_distance_au: f64,
    cfg: NirReflectanceConfig,
    dst: &mut [f32],
) {
    let n = dst.len();
    debug_assert_eq!(tb_nir.len(), n);
    debug_assert_eq!(tb_therm.len(), n);
    debug_assert_eq!(sun_zenith.len(), n);
    if let Some(co2) = tb_co2 {
        debug_assert_eq!(co2.len(), n);
        for i in 0..n {
            dst[i] = nir_reflectance_pixel(
                tb_nir[i],
                tb_therm[i],
                Some(co2[i]),
                sun_zenith[i],
                wavelength_um,
                sun_earth_distance_au,
                cfg,
            );
        }
    } else {
        for i in 0..n {
            dst[i] = nir_reflectance_pixel(
                tb_nir[i],
                tb_therm[i],
                None,
                sun_zenith[i],
                wavelength_um,
                sun_earth_distance_au,
                cfg,
            );
        }
    }
}
