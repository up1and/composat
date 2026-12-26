use crate::error::{Result, ComposatError};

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
    /// 1-channel 8-bit grayscale (`PhotometricInterpretation = 1`) with `GDAL_NODATA`.
    Gray8 { nodata: u8 },
    /// 1-channel 32-bit IEEE-754 floating-point preserving raw physical values with `NaN` nodata.
    Float32,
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
            Self::Gray8 { .. } | Self::Float32 => 1,
        }
    }

    #[inline]
    pub const fn bits_per_sample(self) -> u16 {
        match self {
            Self::Float32 => 32,
            Self::Rgba8 | Self::Rgb8 { .. } | Self::Gray8 { .. } => 8,
        }
    }

    #[inline]
    pub const fn bytes_per_sample(self) -> usize {
        match self {
            Self::Float32 => 4,
            Self::Rgba8 | Self::Rgb8 { .. } | Self::Gray8 { .. } => 1,
        }
    }

    #[inline]
    pub const fn bytes_per_pixel(self) -> usize {
        self.samples_per_pixel() * self.bytes_per_sample()
    }

    #[inline]
    pub const fn is_single_band(self) -> bool {
        matches!(self, Self::Gray8 { .. } | Self::Float32)
    }
}

/// Quantize a normalized `[0, 1]` float to `u8` with round-half-up.
#[inline]
pub fn quantize_unit_to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

/// Fused stretch, gamma, NaN-masking, and RGBA8/RGB8 interleaving pass over one tile.
#[allow(clippy::too_many_arguments)]
fn encode_per_channel_rgb_tile(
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
        PixelFormat::Gray8 { .. } | PixelFormat::Float32 => {
            unreachable!(
                "RGB tile encoder called with single-band PixelFormat; check CompositeRecipe::validate_format first"
            )
        }
    }
}

/// Visual enhancement applied to a single scalar physical channel.
#[derive(Clone, Debug, PartialEq)]
pub enum ScalarEnhancement {
    Linear(ChannelStretch),
    PiecewiseLinear(PiecewiseLinearStretch),
    Colormap(Colormap),
}

impl ScalarEnhancement {
    #[inline]
    pub const fn is_colormap(&self) -> bool {
        matches!(self, Self::Colormap(_))
    }
}

/// Encode a single-band physical tile using a `ScalarEnhancement`.
/// `PixelFormat::Float32` always writes raw physical values (canonical `NaN`) regardless of enhancement.
pub fn encode_scalar_tile(
    values: &[f32],
    enhancement: &ScalarEnhancement,
    format: PixelFormat,
    out: &mut [u8],
) {
    let n = values.len();
    debug_assert_eq!(out.len(), n * format.bytes_per_pixel());
    if format == PixelFormat::Float32 {
        for (i, dst) in out.chunks_exact_mut(4).enumerate() {
            let v = values[i];
            let bytes = if v.is_nan() {
                f32::NAN.to_le_bytes()
            } else {
                v.to_le_bytes()
            };
            dst.copy_from_slice(&bytes);
        }
        return;
    }

    match enhancement {
        ScalarEnhancement::Linear(stretch) => match format {
            PixelFormat::Gray8 { nodata } => {
                let inv_span = 1.0 / (stretch.max - stretch.min);
                let use_gamma = (stretch.gamma - 1.0).abs() > 1e-6;
                let inv_gamma = 1.0 / stretch.gamma;
                for (i, dst) in out.iter_mut().enumerate() {
                    let v = values[i];
                    if v.is_nan() {
                        *dst = nodata;
                    } else {
                        let mut t = ((v - stretch.min) * inv_span).clamp(0.0, 1.0);
                        if use_gamma {
                            t = t.powf(inv_gamma);
                        }
                        *dst = quantize_unit_to_u8(t);
                    }
                }
            }
            PixelFormat::Rgba8 | PixelFormat::Rgb8 { .. } => {
                encode_per_channel_rgb_tile(
                    values, values, values, *stretch, *stretch, *stretch, format, out,
                );
            }
            PixelFormat::Float32 => unreachable!(),
        },
        ScalarEnhancement::PiecewiseLinear(pw) => match format {
            PixelFormat::Gray8 { nodata } => {
                for (i, dst) in out.iter_mut().enumerate() {
                    let v = values[i];
                    if v.is_nan() {
                        *dst = nodata;
                    } else {
                        *dst = quantize_unit_to_u8(pw.apply_pixel(v));
                    }
                }
            }
            PixelFormat::Rgba8 => {
                for (i, dst) in out.chunks_exact_mut(4).enumerate() {
                    let v = values[i];
                    if v.is_nan() {
                        dst[0] = 0;
                        dst[1] = 0;
                        dst[2] = 0;
                        dst[3] = 0;
                    } else {
                        let q = quantize_unit_to_u8(pw.apply_pixel(v));
                        dst[0] = q;
                        dst[1] = q;
                        dst[2] = q;
                        dst[3] = 255;
                    }
                }
            }
            PixelFormat::Rgb8 { nodata } => {
                for (i, dst) in out.chunks_exact_mut(3).enumerate() {
                    let v = values[i];
                    if v.is_nan() {
                        dst[0] = nodata;
                        dst[1] = nodata;
                        dst[2] = nodata;
                    } else {
                        let q = quantize_unit_to_u8(pw.apply_pixel(v));
                        dst[0] = q;
                        dst[1] = q;
                        dst[2] = q;
                    }
                }
            }
            PixelFormat::Float32 => unreachable!(),
        },
        ScalarEnhancement::Colormap(colormap) => match format {
            PixelFormat::Rgba8 => {
                for (i, dst) in out.chunks_exact_mut(4).enumerate() {
                    match colormap.map_pixel(values[i]) {
                        Some(rgb) => {
                            dst[0] = quantize_unit_to_u8(rgb[0]);
                            dst[1] = quantize_unit_to_u8(rgb[1]);
                            dst[2] = quantize_unit_to_u8(rgb[2]);
                            dst[3] = 255;
                        }
                        None => {
                            dst[0] = 0;
                            dst[1] = 0;
                            dst[2] = 0;
                            dst[3] = 0;
                        }
                    }
                }
            }
            PixelFormat::Rgb8 { nodata } => {
                for (i, dst) in out.chunks_exact_mut(3).enumerate() {
                    match colormap.map_pixel(values[i]) {
                        Some(rgb) => {
                            dst[0] = quantize_unit_to_u8(rgb[0]);
                            dst[1] = quantize_unit_to_u8(rgb[1]);
                            dst[2] = quantize_unit_to_u8(rgb[2]);
                        }
                        None => {
                            dst[0] = nodata;
                            dst[1] = nodata;
                            dst[2] = nodata;
                        }
                    }
                }
            }
            PixelFormat::Gray8 { .. } => {
                unreachable!(
                    "colormap enhancement cannot be encoded as Gray8; check CompositeRecipe::validate_format first"
                )
            }
            PixelFormat::Float32 => unreachable!(),
        },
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
            return Err(ComposatError::Recipe(format!(
                "piecewise_linear stretch requires >= 2 matching xp/fp knots (got {} and {})",
                xp.len(),
                fp.len()
            )));
        }
        for (&x, &f) in xp.iter().zip(fp.iter()) {
            if !x.is_finite() || !f.is_finite() {
                return Err(ComposatError::Recipe(
                    "piecewise_linear stretch knots xp/fp must be finite".to_string(),
                ));
            }
        }
        for w in xp.windows(2) {
            if w[1] <= w[0] {
                return Err(ComposatError::Recipe(format!(
                    "piecewise_linear stretch xp must be strictly increasing ({} >= {})",
                    w[0], w[1]
                )));
            }
        }
        if !min_stretch.is_finite()
            || !max_stretch.is_finite()
            || (max_stretch - min_stretch).abs() == 0.0
        {
            return Err(ComposatError::Recipe(format!(
                "piecewise_linear stretch min/max must be finite and distinct (got {min_stretch}, {max_stretch})"
            )));
        }
        if !reference_scale_factor.is_finite() || reference_scale_factor <= 0.0 {
            return Err(ComposatError::Recipe(format!(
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

/// Unified named enhancement preset stored in `RecipeRegistry` and applied via `RenderOptions::enhancement` or recipe defaults.
#[derive(Clone, Debug, PartialEq)]
pub enum EnhancementPreset {
    Linear(ChannelStretch),
    CiraStretch,
    PiecewiseLinear(PiecewiseLinearStretch),
    Colormap(Colormap),
    PerChannel {
        red: ChannelStretch,
        green: ChannelStretch,
        blue: ChannelStretch,
    },
}

impl EnhancementPreset {
    #[inline]
    pub const fn kind_name(&self) -> &'static str {
        match self {
            Self::Linear(_) => "linear",
            Self::CiraStretch => "cira_stretch",
            Self::PiecewiseLinear(_) => "piecewise_linear",
            Self::Colormap(_) => "colormap",
            Self::PerChannel { .. } => "per_channel",
        }
    }

    #[inline]
    pub const fn target_label(&self) -> &'static str {
        match self {
            Self::Linear(_) | Self::PiecewiseLinear(_) => "any",
            Self::CiraStretch | Self::PerChannel { .. } => "rgb",
            Self::Colormap(_) => "scalar",
        }
    }

    pub fn to_scalar(&self, name: &str) -> Result<ScalarEnhancement> {
        match self {
            Self::Linear(s) => Ok(ScalarEnhancement::Linear(*s)),
            Self::PiecewiseLinear(pw) => Ok(ScalarEnhancement::PiecewiseLinear(pw.clone())),
            Self::Colormap(cm) => Ok(ScalarEnhancement::Colormap(cm.clone())),
            Self::CiraStretch => Err(ComposatError::Recipe(format!(
                "enhancement '{name}' (cira_stretch) only applies to RGB composites"
            ))),
            Self::PerChannel { .. } => Err(ComposatError::Recipe(format!(
                "enhancement '{name}' (per_channel) only applies to RGB composites"
            ))),
        }
    }

    pub fn to_rgb(&self, name: &str) -> Result<RgbEnhancement> {
        match self {
            Self::Linear(s) => Ok(RgbEnhancement::PerChannel {
                red: *s,
                green: *s,
                blue: *s,
            }),
            Self::CiraStretch => Ok(RgbEnhancement::CiraStretch),
            Self::PiecewiseLinear(pw) => Ok(RgbEnhancement::PiecewiseLinear(pw.clone())),
            Self::PerChannel { red, green, blue } => Ok(RgbEnhancement::PerChannel {
                red: *red,
                green: *green,
                blue: *blue,
            }),
            Self::Colormap(_) => Err(ComposatError::Recipe(format!(
                "enhancement '{name}' (colormap) only applies to single-band composites"
            ))),
        }
    }
}

/// Apply an `RgbEnhancement` in place, normalizing physical channel values into `[0.0, 1.0]`.
/// Preserves `NaN`.
pub fn apply_enhancement_in_place(
    r: &mut [f32],
    g: &mut [f32],
    b: &mut [f32],
    enhancement: &RgbEnhancement,
) {
    let n = r.len();
    debug_assert_eq!(g.len(), n);
    debug_assert_eq!(b.len(), n);
    match enhancement {
        RgbEnhancement::PerChannel { red, green, blue } => {
            for i in 0..n {
                r[i] = red.apply_pixel(r[i]);
                g[i] = green.apply_pixel(g[i]);
                b[i] = blue.apply_pixel(b[i]);
            }
        }
        RgbEnhancement::CiraStretch => {
            for i in 0..n {
                r[i] = cira_stretch_pixel(r[i]);
                g[i] = cira_stretch_pixel(g[i]);
                b[i] = cira_stretch_pixel(b[i]);
            }
        }
        RgbEnhancement::PiecewiseLinear(pw) => {
            for i in 0..n {
                r[i] = pw.apply_pixel(r[i]);
                g[i] = pw.apply_pixel(g[i]);
                b[i] = pw.apply_pixel(b[i]);
            }
        }
    }
}

/// Pack already-normalized `[0.0, 1.0]` RGB planes into RGBA8 or RGB8 bytes, masking `NaN`s.
pub fn encode_unit_rgb_tile(
    r: &[f32],
    g: &[f32],
    b: &[f32],
    format: PixelFormat,
    out: &mut [u8],
) {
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
                    dst[0] = quantize_unit_to_u8(rv);
                    dst[1] = quantize_unit_to_u8(gv);
                    dst[2] = quantize_unit_to_u8(bv);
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
                    dst[0] = quantize_unit_to_u8(rv);
                    dst[1] = quantize_unit_to_u8(gv);
                    dst[2] = quantize_unit_to_u8(bv);
                }
            }
        }
        PixelFormat::Gray8 { .. } | PixelFormat::Float32 => {
            unreachable!(
                "RGB tile encoder called with single-band PixelFormat; check CompositeRecipe::validate_format first"
            )
        }
    }
}

/// Single RGB control point along a piecewise-linear colormap.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ColorStop {
    pub value: f32,
    pub rgb: [f32; 3],
}

/// Multi-segment named colormap specification (`palette_name` mapped to `[min_value, max_value]`).
#[derive(Clone, Debug, PartialEq)]
pub struct ColormapSegmentSpec {
    pub palette: String,
    pub min_value: f32,
    pub max_value: f32,
}

const PALETTE_SPECTRAL: [[u8; 3]; 11] = [
    [158, 1, 66],
    [213, 62, 79],
    [244, 109, 67],
    [253, 174, 97],
    [254, 224, 139],
    [255, 255, 191],
    [230, 245, 152],
    [171, 221, 164],
    [102, 194, 165],
    [50, 136, 189],
    [94, 79, 162],
];

const PALETTE_GREYS: [[u8; 3]; 9] = [
    [255, 255, 255],
    [240, 240, 240],
    [217, 217, 217],
    [189, 189, 189],
    [150, 150, 150],
    [115, 115, 115],
    [82, 82, 82],
    [37, 37, 37],
    [0, 0, 0],
];

fn lookup_named_palette(name: &str) -> Result<Vec<[f32; 3]>> {
    let inv_255 = 1.0f32 / 255.0f32;
    let convert = |slice: &[[u8; 3]], rev: bool| -> Vec<[f32; 3]> {
        let mut out: Vec<[f32; 3]> = slice
            .iter()
            .map(|c| [c[0] as f32 * inv_255, c[1] as f32 * inv_255, c[2] as f32 * inv_255])
            .collect();
        if rev {
            out.reverse();
        }
        out
    };
    match name.trim().to_ascii_lowercase().as_str() {
        "spectral" => Ok(convert(&PALETTE_SPECTRAL, false)),
        "spectral_r" => Ok(convert(&PALETTE_SPECTRAL, true)),
        "greys" => Ok(convert(&PALETTE_GREYS, false)),
        "greys_r" => Ok(convert(&PALETTE_GREYS, true)),
        other => Err(ComposatError::Recipe(format!(
            "unknown colormap palette '{other}' (expected 'spectral', 'spectral_r', 'greys', or 'greys_r')"
        ))),
    }
}

/// Piecewise-linear RGB colormap for single-band colorized composites (e.g. `colorized_ir_clouds`).
#[derive(Clone, Debug, PartialEq)]
pub struct Colormap {
    stops: Vec<ColorStop>,
}

impl Colormap {
    pub fn from_stops(stops: Vec<ColorStop>) -> Result<Self> {
        if stops.len() < 2 {
            return Err(ComposatError::Recipe(
                "colormap requires at least 2 color stops".to_string(),
            ));
        }
        for s in &stops {
            if !s.value.is_finite() || !s.rgb.iter().all(|c| c.is_finite()) {
                return Err(ComposatError::Recipe(
                    "colormap stop values and RGB entries must be finite".to_string(),
                ));
            }
        }
        for w in stops.windows(2) {
            if w[1].value < w[0].value {
                return Err(ComposatError::Recipe(format!(
                    "colormap stop values must be non-decreasing ({} > {})",
                    w[0].value, w[1].value
                )));
            }
        }
        Ok(Self { stops })
    }

    pub fn from_segments(segments: &[ColormapSegmentSpec]) -> Result<Self> {
        if segments.is_empty() {
            return Err(ComposatError::Recipe(
                "colormap requires at least one palette segment".to_string(),
            ));
        }
        let mut stops = Vec::new();
        for seg in segments {
            if !seg.min_value.is_finite()
                || !seg.max_value.is_finite()
                || seg.max_value <= seg.min_value
            {
                return Err(ComposatError::Recipe(format!(
                    "palette '{}' requires finite max_value > min_value (got {}, {})",
                    seg.palette, seg.min_value, seg.max_value
                )));
            }
            let colors = lookup_named_palette(&seg.palette)?;
            let denom = (colors.len() - 1) as f32;
            let span = seg.max_value - seg.min_value;
            for (i, rgb) in colors.into_iter().enumerate() {
                let value = seg.min_value + (i as f32 / denom) * span;
                stops.push(ColorStop { value, rgb });
            }
        }
        Self::from_stops(stops)
    }

    #[inline]
    pub fn stops(&self) -> &[ColorStop] {
        &self.stops
    }

    /// Map a scalar physical value to normalized `[0.0, 1.0]` RGB. Returns `None` for `NaN`.
    #[inline]
    pub fn map_pixel(&self, v: f32) -> Option<[f32; 3]> {
        if v.is_nan() {
            return None;
        }
        let first = &self.stops[0];
        if v <= first.value {
            return Some(first.rgb);
        }
        let last = &self.stops[self.stops.len() - 1];
        if v >= last.value {
            return Some(last.rgb);
        }
        let upper = self.stops.partition_point(|s| s.value <= v);
        let i0 = upper.saturating_sub(1);
        let i1 = upper.min(self.stops.len() - 1);
        let s0 = &self.stops[i0];
        let s1 = &self.stops[i1];
        if v <= s0.value {
            return Some(s0.rgb);
        }
        let dx = s1.value - s0.value;
        if dx <= 0.0 {
            return Some(s1.rgb);
        }
        let t = ((v - s0.value) / dx).clamp(0.0, 1.0);
        Some([
            s0.rgb[0] + (s1.rgb[0] - s0.rgb[0]) * t,
            s0.rgb[1] + (s1.rgb[1] - s0.rgb[1]) * t,
            s0.rgb[2] + (s1.rgb[2] - s0.rgb[2]) * t,
        ])
    }
}

/// Apply an `RgbEnhancement`, mask `NaN`s, and pack into RGBA8 or RGB8 output bytes.
pub fn encode_rgb_tile(
    r: &[f32],
    g: &[f32],
    b: &[f32],
    enhancement: &RgbEnhancement,
    format: PixelFormat,
    out: &mut [u8],
) {
    match enhancement {
        RgbEnhancement::PerChannel { red, green, blue } => {
            encode_per_channel_rgb_tile(r, g, b, *red, *green, *blue, format, out);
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
                PixelFormat::Gray8 { .. } | PixelFormat::Float32 => {
                    unreachable!(
                        "RGB tile encoder called with single-band PixelFormat; check CompositeRecipe::validate_format first"
                    )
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
                PixelFormat::Gray8 { .. } | PixelFormat::Float32 => {
                    unreachable!(
                        "RGB tile encoder called with single-band PixelFormat; check CompositeRecipe::validate_format first"
                    )
                }
            }
        }
    }
}
