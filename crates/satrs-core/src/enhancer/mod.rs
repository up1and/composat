use crate::error::{Result, SatrsError};

/// Lower reflectance floor used by `cira_stretch` (dimensionless reflectance, 2.23%).
pub const CIRA_MIN_REFLECTANCE: f32 = 0.0223;

/// Linear contrast stretch with optional EUMETSAT-style gamma correction.
///
/// Supports inverted ranges (`min > max`), as used in the `airmass` blue channel `[243, 208]`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ChannelStretch {
    pub min: f32,
    pub max: f32,
    pub gamma: f32,
}

impl ChannelStretch {
    #[inline]
    pub const fn new(min: f32, max: f32, gamma: f32) -> Self {
        Self { min, max, gamma }
    }

    /// Normalize `v` into `[0, 1]` and apply `t.powf(1.0 / gamma)`.
    /// Preserves `NaN`.
    #[inline]
    pub fn apply_pixel(self, v: f32) -> f32 {
        if v.is_nan() {
            return f32::NAN;
        }
        let t = ((v - self.min) / (self.max - self.min)).clamp(0.0, 1.0);
        if (self.gamma - 1.0).abs() <= 1e-6 {
            t
        } else {
            t.powf(1.0 / self.gamma)
        }
    }
}

/// Output pixel packing and invalid-pixel masking mode.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum PixelFormat {
    /// 4-channel interleaved RGBA8; invalid pixels are `[0, 0, 0, 0]`, valid have `Alpha = 255`.
    Rgba8,
    /// 3-channel interleaved RGB8 with `GDAL_NODATA`; invalid pixels are `[nodata, nodata, nodata]`.
    Rgb8 { nodata: u8 },
}

impl Default for PixelFormat {
    fn default() -> Self {
        Self::Rgba8
    }
}

impl PixelFormat {
    #[inline]
    pub const fn samples_per_pixel(self) -> usize {
        match self {
            Self::Rgba8 => 4,
            Self::Rgb8 { .. } => 3,
        }
    }
}

/// Quantize a normalized `[0, 1]` float to `u8` with round-half-up.
#[inline]
pub fn quantize_unit_to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

/// Fused stretch, gamma, NaN-masking, and RGBA8/RGB8 interleaving pass over one tile.
#[allow(clippy::too_many_arguments)]
pub fn encode_rgb_tile(
    r: &[f32],
    g: &[f32],
    b: &[f32],
    stretch_r: ChannelStretch,
    stretch_g: ChannelStretch,
    stretch_b: ChannelStretch,
    format: PixelFormat,
    out: &mut [u8],
) {
    let n = r.len();
    debug_assert_eq!(g.len(), n);
    debug_assert_eq!(b.len(), n);
    let spp = format.samples_per_pixel();
    debug_assert_eq!(out.len(), n * spp);

    let inv_span_r = 1.0 / (stretch_r.max - stretch_r.min);
    let inv_span_g = 1.0 / (stretch_g.max - stretch_g.min);
    let inv_span_b = 1.0 / (stretch_b.max - stretch_b.min);
    let use_gamma_r = (stretch_r.gamma - 1.0).abs() > 1e-6;
    let use_gamma_g = (stretch_g.gamma - 1.0).abs() > 1e-6;
    let use_gamma_b = (stretch_b.gamma - 1.0).abs() > 1e-6;
    let inv_gamma_r = 1.0 / stretch_r.gamma;
    let inv_gamma_g = 1.0 / stretch_g.gamma;
    let inv_gamma_b = 1.0 / stretch_b.gamma;

    match format {
        PixelFormat::Rgba8 => {
            for (i, dst) in out.chunks_exact_mut(4).enumerate() {
                let rv = r[i];
                let gv = g[i];
                let bv = b[i];
                if rv.is_nan() || gv.is_nan() || bv.is_nan() {
                    dst[0] = 0;
                    dst[1] = 0;
                    dst[2] = 0;
                    dst[3] = 0;
                } else {
                    let mut tr = ((rv - stretch_r.min) * inv_span_r).clamp(0.0, 1.0);
                    let mut tg = ((gv - stretch_g.min) * inv_span_g).clamp(0.0, 1.0);
                    let mut tb = ((bv - stretch_b.min) * inv_span_b).clamp(0.0, 1.0);
                    if use_gamma_r {
                        tr = tr.powf(inv_gamma_r);
                    }
                    if use_gamma_g {
                        tg = tg.powf(inv_gamma_g);
                    }
                    if use_gamma_b {
                        tb = tb.powf(inv_gamma_b);
                    }
                    dst[0] = quantize_unit_to_u8(tr);
                    dst[1] = quantize_unit_to_u8(tg);
                    dst[2] = quantize_unit_to_u8(tb);
                    dst[3] = 255;
                }
            }
        }
        PixelFormat::Rgb8 { nodata } => {
            for (i, dst) in out.chunks_exact_mut(3).enumerate() {
                let rv = r[i];
                let gv = g[i];
                let bv = b[i];
                if rv.is_nan() || gv.is_nan() || bv.is_nan() {
                    dst[0] = nodata;
                    dst[1] = nodata;
                    dst[2] = nodata;
                } else {
                    let mut tr = ((rv - stretch_r.min) * inv_span_r).clamp(0.0, 1.0);
                    let mut tg = ((gv - stretch_g.min) * inv_span_g).clamp(0.0, 1.0);
                    let mut tb = ((bv - stretch_b.min) * inv_span_b).clamp(0.0, 1.0);
                    if use_gamma_r {
                        tr = tr.powf(inv_gamma_r);
                    }
                    if use_gamma_g {
                        tg = tg.powf(inv_gamma_g);
                    }
                    if use_gamma_b {
                        tb = tb.powf(inv_gamma_b);
                    }
                    dst[0] = quantize_unit_to_u8(tr);
                    dst[1] = quantize_unit_to_u8(tg);
                    dst[2] = quantize_unit_to_u8(tb);
                }
            }
        }
    }
}

/// CIRA logarithmic true-color stretch over percentage reflectance (`[0, 100]+`).
///
/// Computes:
/// `log_root = log10(0.0223)`, `denom = (1.0 - log_root) * 0.75`,
/// `out = clamp((log10(x) - log_root) / denom, 0.0, 1.0)` where `x = refl_pct / 100.0`.
/// Preserves `NaN`.
#[inline]
pub fn cira_stretch_pixel(refl_pct: f32) -> f32 {
    if refl_pct.is_nan() {
        return f32::NAN;
    }
    let x = refl_pct * 0.01;
    if x <= CIRA_MIN_REFLECTANCE {
        return 0.0;
    }
    let log_root = CIRA_MIN_REFLECTANCE.log10();
    let denom = (1.0 - log_root) * 0.75;
    ((x.log10() - log_root) / denom).clamp(0.0, 1.0)
}

/// Piecewise linear contrast stretch preceded by a crude linear range normalization
/// `[min_stretch, max_stretch] -> [0, 1]`.
#[derive(Clone, Debug, PartialEq)]
pub struct PiecewiseLinearStretch {
    pub xp: Vec<f32>,
    pub fp: Vec<f32>,
    pub min_stretch: f32,
    pub max_stretch: f32,
    pub reference_scale_factor: f32,
}

impl PiecewiseLinearStretch {
    pub fn new(
        xp: Vec<f32>,
        fp: Vec<f32>,
        min_stretch: f32,
        max_stretch: f32,
        reference_scale_factor: f32,
    ) -> Result<Self> {
        if xp.len() < 2 || xp.len() != fp.len() {
            return Err(SatrsError::Recipe(format!(
                "piecewise_linear stretch requires >= 2 matching xp/fp knots (got {} and {})",
                xp.len(),
                fp.len()
            )));
        }
        for (&x, &f) in xp.iter().zip(fp.iter()) {
            if !x.is_finite() || !f.is_finite() {
                return Err(SatrsError::Recipe(
                    "piecewise_linear stretch knots xp/fp must be finite".to_string(),
                ));
            }
        }
        for w in xp.windows(2) {
            if w[1] <= w[0] {
                return Err(SatrsError::Recipe(format!(
                    "piecewise_linear stretch xp must be strictly increasing ({} >= {})",
                    w[0], w[1]
                )));
            }
        }
        if !min_stretch.is_finite()
            || !max_stretch.is_finite()
            || (max_stretch - min_stretch).abs() == 0.0
        {
            return Err(SatrsError::Recipe(format!(
                "piecewise_linear stretch min/max must be finite and distinct (got {min_stretch}, {max_stretch})"
            )));
        }
        if !reference_scale_factor.is_finite() || reference_scale_factor <= 0.0 {
            return Err(SatrsError::Recipe(format!(
                "piecewise_linear stretch reference_scale_factor must be > 0 (got {reference_scale_factor})"
            )));
        }
        Ok(Self {
            xp,
            fp,
            min_stretch,
            max_stretch,
            reference_scale_factor,
        })
    }

    /// Standard MODIS / CREFL true-color piecewise linear control curve.
    pub fn crefl_true_color() -> Self {
        Self {
            xp: vec![0.0, 25.0, 55.0, 100.0, 255.0],
            fp: vec![0.0, 90.0, 140.0, 175.0, 255.0],
            min_stretch: 0.0,
            max_stretch: 100.0,
            reference_scale_factor: 255.0,
        }
    }

    /// Apply crude normalization followed by piecewise linear interpolation. Preserves `NaN`.
    #[inline]
    pub fn apply_pixel(&self, v: f32) -> f32 {
        if v.is_nan() {
            return f32::NAN;
        }
        let norm = ((v - self.min_stretch) / (self.max_stretch - self.min_stretch)).clamp(0.0, 1.0);
        let scaled = norm * self.reference_scale_factor;
        let last = self.xp.len() - 1;
        let interp = if scaled <= self.xp[0] {
            self.fp[0]
        } else if scaled >= self.xp[last] {
            self.fp[last]
        } else {
            let upper = self.xp.partition_point(|&k| k < scaled);
            let i0 = upper.saturating_sub(1);
            let i1 = upper.min(last);
            let t = (scaled - self.xp[i0]) / (self.xp[i1] - self.xp[i0]);
            self.fp[i0] + (self.fp[i1] - self.fp[i0]) * t
        };
        (interp / self.reference_scale_factor).clamp(0.0, 1.0)
    }
}

/// RGB visual enhancement strategy applied before 8-bit quantization.
#[derive(Clone, Debug, PartialEq)]
pub enum RgbEnhancement {
    PerChannel {
        red: ChannelStretch,
        green: ChannelStretch,
        blue: ChannelStretch,
    },
    CiraStretch,
    PiecewiseLinear(PiecewiseLinearStretch),
}

/// Apply an `RgbEnhancement`, mask `NaN`s, and pack into RGBA8 or RGB8 output bytes.
pub fn encode_rgb_tile_enhanced(
    r: &[f32],
    g: &[f32],
    b: &[f32],
    enhancement: &RgbEnhancement,
    format: PixelFormat,
    out: &mut [u8],
) {
    match enhancement {
        RgbEnhancement::PerChannel { red, green, blue } => {
            encode_rgb_tile(r, g, b, *red, *green, *blue, format, out);
        }
        RgbEnhancement::CiraStretch => {
            let n = r.len();
            debug_assert_eq!(g.len(), n);
            debug_assert_eq!(b.len(), n);
            debug_assert_eq!(out.len(), n * format.samples_per_pixel());
            match format {
                PixelFormat::Rgba8 => {
                    for (i, dst) in out.chunks_exact_mut(4).enumerate() {
                        let rv = r[i];
                        let gv = g[i];
                        let bv = b[i];
                        if rv.is_nan() || gv.is_nan() || bv.is_nan() {
                            dst[0] = 0;
                            dst[1] = 0;
                            dst[2] = 0;
                            dst[3] = 0;
                        } else {
                            dst[0] = quantize_unit_to_u8(cira_stretch_pixel(rv));
                            dst[1] = quantize_unit_to_u8(cira_stretch_pixel(gv));
                            dst[2] = quantize_unit_to_u8(cira_stretch_pixel(bv));
                            dst[3] = 255;
                        }
                    }
                }
                PixelFormat::Rgb8 { nodata } => {
                    for (i, dst) in out.chunks_exact_mut(3).enumerate() {
                        let rv = r[i];
                        let gv = g[i];
                        let bv = b[i];
                        if rv.is_nan() || gv.is_nan() || bv.is_nan() {
                            dst[0] = nodata;
                            dst[1] = nodata;
                            dst[2] = nodata;
                        } else {
                            dst[0] = quantize_unit_to_u8(cira_stretch_pixel(rv));
                            dst[1] = quantize_unit_to_u8(cira_stretch_pixel(gv));
                            dst[2] = quantize_unit_to_u8(cira_stretch_pixel(bv));
                        }
                    }
                }
            }
        }
        RgbEnhancement::PiecewiseLinear(pw) => {
            let n = r.len();
            debug_assert_eq!(g.len(), n);
            debug_assert_eq!(b.len(), n);
            debug_assert_eq!(out.len(), n * format.samples_per_pixel());
            match format {
                PixelFormat::Rgba8 => {
                    for (i, dst) in out.chunks_exact_mut(4).enumerate() {
                        let rv = r[i];
                        let gv = g[i];
                        let bv = b[i];
                        if rv.is_nan() || gv.is_nan() || bv.is_nan() {
                            dst[0] = 0;
                            dst[1] = 0;
                            dst[2] = 0;
                            dst[3] = 0;
                        } else {
                            dst[0] = quantize_unit_to_u8(pw.apply_pixel(rv));
                            dst[1] = quantize_unit_to_u8(pw.apply_pixel(gv));
                            dst[2] = quantize_unit_to_u8(pw.apply_pixel(bv));
                            dst[3] = 255;
                        }
                    }
                }
                PixelFormat::Rgb8 { nodata } => {
                    for (i, dst) in out.chunks_exact_mut(3).enumerate() {
                        let rv = r[i];
                        let gv = g[i];
                        let bv = b[i];
                        if rv.is_nan() || gv.is_nan() || bv.is_nan() {
                            dst[0] = nodata;
                            dst[1] = nodata;
                            dst[2] = nodata;
                        } else {
                            dst[0] = quantize_unit_to_u8(pw.apply_pixel(rv));
                            dst[1] = quantize_unit_to_u8(pw.apply_pixel(gv));
                            dst[2] = quantize_unit_to_u8(pw.apply_pixel(bv));
                        }
                    }
                }
            }
        }
    }
}
