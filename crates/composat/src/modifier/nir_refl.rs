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
const C1_PLANCK: f64 = 2.0 * H_PLANCK * C_LIGHT * C_LIGHT;
const C2_PLANCK: f64 = H_PLANCK * C_LIGHT / K_BOLTZMANN;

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
    let exp_arg = C2_PLANCK / (wl_m * temp_k);
    if exp_arg > 700.0 {
        return 0.0;
    }
    let rad_si = (C1_PLANCK / wl_m.powi(5)) / (exp_arg.exp() - 1.0);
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

/// Precomputed per-band loop invariants for NIR solar reflectance derivation.
#[derive(Copy, Clone, Debug)]
struct NirReflectancePrecomp {
    planck_num: f64,
    c2_over_wl: f64,
    solar_scale: f64,
}

impl NirReflectancePrecomp {
    #[inline]
    fn new(wavelength_um: f64, sun_earth_distance_au: f64) -> Option<Self> {
        if !wavelength_um.is_finite() || wavelength_um <= 0.0 {
            return None;
        }
        let wl_m = wavelength_um * 1e-6;
        let d_au = if sun_earth_distance_au.is_finite() && sun_earth_distance_au > 0.0 {
            sun_earth_distance_au
        } else {
            1.0
        };
        Some(Self {
            planck_num: (C1_PLANCK / wl_m.powi(5)) * 1e-6,
            c2_over_wl: C2_PLANCK / wl_m,
            solar_scale: solar_irradiance_um(wavelength_um) / (std::f64::consts::PI * d_au * d_au),
        })
    }

    #[inline]
    fn planck_radiance(&self, temp_k: f64) -> f64 {
        if !temp_k.is_finite() || temp_k <= 0.0 {
            return f64::NAN;
        }
        let exp_arg = self.c2_over_wl / temp_k;
        if exp_arg > 700.0 {
            return 0.0;
        }
        self.planck_num / (exp_arg.exp() - 1.0)
    }

    #[inline]
    fn eval_pixel(
        &self,
        tb_nir: f32,
        tb_therm: f32,
        tb_co2: Option<f32>,
        sun_zenith_deg: f32,
        cfg: NirReflectanceConfig,
    ) -> f32 {
        if !tb_nir.is_finite()
            || !tb_therm.is_finite()
            || !sun_zenith_deg.is_finite()
            || !cfg.sunz_threshold_deg.is_finite()
            || cfg.sunz_threshold_deg < 0.0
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

        let l_nir = self.planck_radiance(tb_nir as f64);
        let l_th_raw = self.planck_radiance(tb_therm as f64);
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
        let l_sun = self.solar_scale * mu0;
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
    let Some(pre) = NirReflectancePrecomp::new(wavelength_um, sun_earth_distance_au) else {
        return f32::NAN;
    };
    pre.eval_pixel(tb_nir, tb_therm, tb_co2, sun_zenith_deg, cfg)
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
    let Some(pre) = NirReflectancePrecomp::new(wavelength_um, sun_earth_distance_au) else {
        dst.fill(f32::NAN);
        return;
    };
    if !cfg.sunz_threshold_deg.is_finite() || cfg.sunz_threshold_deg < 0.0 {
        dst.fill(f32::NAN);
        return;
    }
    if let Some(co2) = tb_co2 {
        debug_assert_eq!(co2.len(), n);
        for i in 0..n {
            dst[i] = pre.eval_pixel(tb_nir[i], tb_therm[i], Some(co2[i]), sun_zenith[i], cfg);
        }
    } else {
        for i in 0..n {
            dst[i] = pre.eval_pixel(tb_nir[i], tb_therm[i], None, sun_zenith[i], cfg);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn precomp_planck_matches_reference() {
        for wl in [3.5, 3.74, 3.88, 3.9, 4.1] {
            let pre = NirReflectancePrecomp::new(wl, 1.0).unwrap();
            for temp in [180.0, 220.0, 260.0, 300.0, 350.0] {
                let expected = planck_radiance_um(wl, temp);
                let got = pre.planck_radiance(temp);
                let rel_err = (got - expected).abs() / expected.max(1e-30);
                assert!(
                    rel_err <= 1e-12,
                    "wl={wl} temp={temp}: got={got} expected={expected} rel_err={rel_err}"
                );
            }
            assert!(pre.planck_radiance(0.0).is_nan());
            assert!(pre.planck_radiance(-10.0).is_nan());
            assert!(pre.planck_radiance(f64::NAN).is_nan());
            assert_eq!(pre.planck_radiance(1e-6), 0.0);
        }
    }

    #[test]
    fn nir_reflectance_slice_matches_pixel_bit_exact() {
        let tb_nir = [305.0f32, 290.0, 275.0, 250.0, f32::NAN, 1.0, 310.0, 295.0];
        let tb_therm = [285.0f32, 285.0, 270.0, 260.0, 280.0, 280.0, 290.0, f32::NAN];
        let tb_co2 = [265.0f32, 270.0, 255.0, f32::NAN, 260.0, 260.0, 0.5, 260.0];
        let sunz = [20.0f32, 45.0, 86.0, 90.0, 30.0, 30.0, -5.0, 30.0];

        let configs = [
            NirReflectanceConfig::default(),
            NirReflectanceConfig {
                sunz_threshold_deg: f32::NAN,
                masking_limit_deg: Some(88.0),
            },
            NirReflectanceConfig {
                sunz_threshold_deg: -1.0,
                masking_limit_deg: Some(88.0),
            },
        ];

        for (wl, dist, cfg) in [
            (3.88, 1.01, configs[0]),
            (3.90, f64::NAN, configs[0]),
            (3.90, -2.0, configs[0]),
            (f64::NAN, 1.0, configs[0]),
            (-3.9, 1.0, configs[0]),
            (3.88, 1.0, configs[1]),
            (3.88, 1.0, configs[2]),
        ] {
            for co2_opt in [None, Some(&tb_co2[..])] {
                let mut dst = vec![0.0f32; tb_nir.len()];
                nir_reflectance_slice(&tb_nir, &tb_therm, co2_opt, &sunz, wl, dist, cfg, &mut dst);
                for i in 0..tb_nir.len() {
                    let expected = nir_reflectance_pixel(
                        tb_nir[i],
                        tb_therm[i],
                        co2_opt.map(|c| c[i]),
                        sunz[i],
                        wl,
                        dist,
                        cfg,
                    );
                    let got = dst[i];
                    assert!(
                        (got.is_nan() && expected.is_nan()) || got.to_bits() == expected.to_bits(),
                        "wl={wl} dist={dist} cfg={cfg:?} co2={} idx={i}: got={got} expected={expected}",
                        co2_opt.is_some()
                    );
                }
            }
        }
    }
}
