use std::str::FromStr;

use crate::error::{Result, ComposatError};

/// Lower reflectance floor used by `cira_stretch` (dimensionless reflectance, 2.23%).
pub const CIRA_MIN_REFLECTANCE: f32 = 0.0223;
/// Precomputed `CIRA_MIN_REFLECTANCE.log10()`.
const CIRA_LOG_ROOT: f32 = -1.651_695_1;
/// Precomputed `(1.0 - CIRA_LOG_ROOT) * 0.75`.
const CIRA_DENOM: f32 = (1.0 - CIRA_LOG_ROOT) * 0.75;
/// Precomputed reciprocal of `CIRA_DENOM`.
const CIRA_INV_DENOM: f32 = 1.0 / CIRA_DENOM;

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

    #[inline]
    fn validated_params(self) -> Option<(f32, bool, f32)> {
        if !self.min.is_finite()
            || !self.max.is_finite()
            || !self.gamma.is_finite()
            || self.gamma <= 0.0
        {
            return None;
        }
        let span = self.max - self.min;
        let inv_span = 1.0 / span;
        let inv_gamma = 1.0 / self.gamma;
        if !span.is_finite() || !inv_span.is_finite() || !inv_gamma.is_finite() {
            return None;
        }
        Some((inv_span, (self.gamma - 1.0).abs() > 1e-6, inv_gamma))
    }

    /// Normalize `v` into `[0, 1]` and apply `t.powf(1.0 / gamma)`.
    /// Returns `NaN` for non-finite inputs or invalid stretch parameters.
    #[inline]
    pub fn apply_pixel(self, v: f32) -> f32 {
        if !v.is_finite() {
            return f32::NAN;
        }
        let Some((inv_span, use_gamma, inv_gamma)) = self.validated_params() else {
            return f32::NAN;
        };
        let t = ((v - self.min) * inv_span).clamp(0.0, 1.0);
        if use_gamma {
            t.powf(inv_gamma)
        } else {
            t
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

    /// Return the canonical lowercase name for this pixel format.
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Rgba8 => "rgba8",
            Self::Rgb8 { .. } => "rgb8",
            Self::Gray8 { .. } => "gray8",
            Self::Float32 => "float32",
        }
    }

    /// Return a copy of this format with `nodata` applied to `Rgb8`/`Gray8` variants.
    #[inline]
    pub const fn with_nodata(self, nodata: u8) -> Self {
        match self {
            Self::Rgb8 { .. } => Self::Rgb8 { nodata },
            Self::Gray8 { .. } => Self::Gray8 { nodata },
            other => other,
        }
    }

    /// Parse a pixel format name and apply `nodata` to `Rgb8`/`Gray8` variants.
    pub fn parse_with_nodata(s: &str, nodata: u8) -> std::result::Result<Self, String> {
        s.parse::<Self>().map(|fmt| fmt.with_nodata(nodata))
    }
}

impl std::fmt::Display for PixelFormat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl FromStr for PixelFormat {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "rgba8" => Ok(Self::Rgba8),
            "rgb8" => Ok(Self::Rgb8 { nodata: 0 }),
            "gray8" => Ok(Self::Gray8 { nodata: 0 }),
            "float32" => Ok(Self::Float32),
            other => Err(format!(
                "unsupported pixel format '{other}' (expected rgba8, rgb8, gray8, or float32)"
            )),
        }
    }
}

/// Pixel format preference on `RenderOptions`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum PixelFormatMode {
    /// Choose automatically: `Gray8 { nodata }` for uncolored single-band recipes
    /// (falling back to `Rgba8` for containers like WebP that disallow grayscale),
    /// `Rgba8` for RGB or colormapped recipes.
    Auto { nodata: u8 },
    /// Force an explicit pixel format.
    Explicit(PixelFormat),
}

impl Default for PixelFormatMode {
    fn default() -> Self {
        Self::Auto { nodata: 0 }
    }
}

impl From<PixelFormat> for PixelFormatMode {
    fn from(fmt: PixelFormat) -> Self {
        Self::Explicit(fmt)
    }
}

impl PixelFormatMode {
    /// Return a copy of this mode with `nodata` applied to `Auto`, `Rgb8`, and `Gray8`.
    #[inline]
    pub const fn with_nodata(self, nodata: u8) -> Self {
        match self {
            Self::Auto { .. } => Self::Auto { nodata },
            Self::Explicit(fmt) => Self::Explicit(fmt.with_nodata(nodata)),
        }
    }

    /// Parse a pixel format mode name and apply `nodata` to `Auto`, `Rgb8`, and `Gray8`.
    pub fn parse_with_nodata(s: &str, nodata: u8) -> std::result::Result<Self, String> {
        s.parse::<Self>().map(|m| m.with_nodata(nodata))
    }
}

impl std::fmt::Display for PixelFormatMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Auto { .. } => f.write_str("auto"),
            Self::Explicit(fmt) => f.write_str(fmt.name()),
        }
    }
}

impl FromStr for PixelFormatMode {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        let normalized = s.trim().to_ascii_lowercase().replace('-', "_");
        if normalized == "auto" {
            return Ok(Self::Auto { nodata: 0 });
        }
        PixelFormat::from_str(&normalized).map(Self::Explicit).map_err(|_| {
            format!(
                "unsupported pixel format '{normalized}' (expected auto, rgba8, rgb8, gray8, or float32)"
            )
        })
    }
}

/// Quantize a normalized `[0, 1]` float to `u8` with round-half-up.
#[inline]
pub fn quantize_unit_to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

/// Pack per-pixel normalized `[0.0, 1.0]` RGB values (or `None` for invalid/NaN pixels)
/// into interleaved `Rgba8` or `Rgb8 { nodata }` bytes.
#[inline]
fn pack_rgb_tile<F: Fn(usize) -> Option<[f32; 3]>>(
    n: usize,
    format: PixelFormat,
    out: &mut [u8],
    pixel_rgb: F,
) {
    debug_assert_eq!(out.len(), n * format.samples_per_pixel());
    match format {
        PixelFormat::Rgba8 => {
            for (i, dst) in out.chunks_exact_mut(4).enumerate() {
                match pixel_rgb(i) {
                    Some([r, g, b]) => {
                        dst[0] = quantize_unit_to_u8(r);
                        dst[1] = quantize_unit_to_u8(g);
                        dst[2] = quantize_unit_to_u8(b);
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
                match pixel_rgb(i) {
                    Some([r, g, b]) => {
                        dst[0] = quantize_unit_to_u8(r);
                        dst[1] = quantize_unit_to_u8(g);
                        dst[2] = quantize_unit_to_u8(b);
                    }
                    None => {
                        dst[0] = nodata;
                        dst[1] = nodata;
                        dst[2] = nodata;
                    }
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

#[inline]
fn apply_channel_slice_in_place(vals: &mut [f32], stretch: ChannelStretch) {
    let Some((inv_span, use_gamma, inv_gamma)) = stretch.validated_params() else {
        vals.fill(f32::NAN);
        return;
    };
    let min = stretch.min;
    if use_gamma {
        for v in vals {
            *v = if !v.is_finite() {
                f32::NAN
            } else {
                ((*v - min) * inv_span).clamp(0.0, 1.0).powf(inv_gamma)
            };
        }
    } else {
        for v in vals {
            *v = if !v.is_finite() {
                f32::NAN
            } else {
                ((*v - min) * inv_span).clamp(0.0, 1.0)
            };
        }
    }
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

    let (Some((inv_span_r, use_gamma_r, inv_gamma_r)),
         Some((inv_span_g, use_gamma_g, inv_gamma_g)),
         Some((inv_span_b, use_gamma_b, inv_gamma_b))) = (
        stretch_r.validated_params(),
        stretch_g.validated_params(),
        stretch_b.validated_params(),
    ) else {
        pack_rgb_tile(n, format, out, |_| None);
        return;
    };

    pack_rgb_tile(n, format, out, |i| {
        let rv = r[i];
        let gv = g[i];
        let bv = b[i];
        if !rv.is_finite() || !gv.is_finite() || !bv.is_finite() {
            return None;
        }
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
        Some([tr, tg, tb])
    });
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
        ScalarEnhancement::Linear(stretch) => {
            let Some((inv_span, use_gamma, inv_gamma)) = stretch.validated_params() else {
                match format {
                    PixelFormat::Gray8 { nodata } => out.fill(nodata),
                    PixelFormat::Rgba8 | PixelFormat::Rgb8 { .. } => {
                        pack_rgb_tile(n, format, out, |_| None);
                    }
                    PixelFormat::Float32 => unreachable!(),
                }
                return;
            };
            let eval = |v: f32| {
                let mut t = ((v - stretch.min) * inv_span).clamp(0.0, 1.0);
                if use_gamma {
                    t = t.powf(inv_gamma);
                }
                t
            };
            match format {
                PixelFormat::Gray8 { nodata } => {
                    for (i, dst) in out.iter_mut().enumerate() {
                        let v = values[i];
                        *dst = if !v.is_finite() {
                            nodata
                        } else {
                            quantize_unit_to_u8(eval(v))
                        };
                    }
                }
                PixelFormat::Rgba8 | PixelFormat::Rgb8 { .. } => {
                    pack_rgb_tile(n, format, out, |i| {
                        let v = values[i];
                        if !v.is_finite() {
                            None
                        } else {
                            let t = eval(v);
                            Some([t, t, t])
                        }
                    });
                }
                PixelFormat::Float32 => unreachable!(),
            }
        }
        ScalarEnhancement::PiecewiseLinear(pw) => {
            let Some((inv_span, inv_scale)) = pw.validated_params() else {
                match format {
                    PixelFormat::Gray8 { nodata } => out.fill(nodata),
                    PixelFormat::Rgba8 | PixelFormat::Rgb8 { .. } => {
                        pack_rgb_tile(n, format, out, |_| None);
                    }
                    PixelFormat::Float32 => unreachable!(),
                }
                return;
            };
            match format {
                PixelFormat::Gray8 { nodata } => {
                    for (i, dst) in out.iter_mut().enumerate() {
                        let t = pw.apply_pixel_with_params(values[i], inv_span, inv_scale);
                        *dst = if !t.is_finite() {
                            nodata
                        } else {
                            quantize_unit_to_u8(t)
                        };
                    }
                }
                PixelFormat::Rgba8 | PixelFormat::Rgb8 { .. } => {
                    pack_rgb_tile(n, format, out, |i| {
                        let t = pw.apply_pixel_with_params(values[i], inv_span, inv_scale);
                        if !t.is_finite() {
                            None
                        } else {
                            Some([t, t, t])
                        }
                    });
                }
                PixelFormat::Float32 => unreachable!(),
            }
        }
        ScalarEnhancement::Colormap(colormap) => match format {
            PixelFormat::Rgba8 | PixelFormat::Rgb8 { .. } => {
                pack_rgb_tile(n, format, out, |i| colormap.map_pixel(values[i]));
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
    if !refl_pct.is_finite() {
        return f32::NAN;
    }
    let x = refl_pct * 0.01;
    if x <= CIRA_MIN_REFLECTANCE {
        return 0.0;
    }
    ((x.log10() - CIRA_LOG_ROOT) * CIRA_INV_DENOM).clamp(0.0, 1.0)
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

    #[inline]
    fn validated_params(&self) -> Option<(f32, f32)> {
        if self.xp.len() < 2
            || self.xp.len() != self.fp.len()
            || !self.min_stretch.is_finite()
            || !self.max_stretch.is_finite()
            || !self.reference_scale_factor.is_finite()
            || self.reference_scale_factor <= 0.0
        {
            return None;
        }
        let span = self.max_stretch - self.min_stretch;
        let inv_span = 1.0 / span;
        let inv_scale = 1.0 / self.reference_scale_factor;
        if !span.is_finite() || !inv_span.is_finite() || !inv_scale.is_finite() {
            return None;
        }
        Some((inv_span, inv_scale))
    }

    #[inline]
    fn apply_pixel_with_params(&self, v: f32, inv_span: f32, inv_scale: f32) -> f32 {
        if !v.is_finite() {
            return f32::NAN;
        }
        let norm = ((v - self.min_stretch) * inv_span).clamp(0.0, 1.0);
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
            let dx = self.xp[i1] - self.xp[i0];
            if !dx.is_finite() || dx <= 0.0 {
                return f32::NAN;
            }
            let t = (scaled - self.xp[i0]) / dx;
            self.fp[i0] + (self.fp[i1] - self.fp[i0]) * t
        };
        if !interp.is_finite() {
            return f32::NAN;
        }
        (interp * inv_scale).clamp(0.0, 1.0)
    }

    /// Apply crude normalization followed by piecewise linear interpolation.
    /// Returns `NaN` for non-finite inputs or invalid stretch configuration.
    #[inline]
    pub fn apply_pixel(&self, v: f32) -> f32 {
        let Some((inv_span, inv_scale)) = self.validated_params() else {
            return f32::NAN;
        };
        self.apply_pixel_with_params(v, inv_span, inv_scale)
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
            apply_channel_slice_in_place(r, *red);
            apply_channel_slice_in_place(g, *green);
            apply_channel_slice_in_place(b, *blue);
        }
        RgbEnhancement::CiraStretch => {
            for i in 0..n {
                r[i] = cira_stretch_pixel(r[i]);
                g[i] = cira_stretch_pixel(g[i]);
                b[i] = cira_stretch_pixel(b[i]);
            }
        }
        RgbEnhancement::PiecewiseLinear(pw) => {
            let Some((inv_span, inv_scale)) = pw.validated_params() else {
                r.fill(f32::NAN);
                g.fill(f32::NAN);
                b.fill(f32::NAN);
                return;
            };
            for i in 0..n {
                r[i] = pw.apply_pixel_with_params(r[i], inv_span, inv_scale);
                g[i] = pw.apply_pixel_with_params(g[i], inv_span, inv_scale);
                b[i] = pw.apply_pixel_with_params(b[i], inv_span, inv_scale);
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
    pack_rgb_tile(n, format, out, |i| {
        let (rv, gv, bv) = (r[i], g[i], b[i]);
        if !rv.is_finite() || !gv.is_finite() || !bv.is_finite() {
            None
        } else {
            Some([rv, gv, bv])
        }
    });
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

    /// Map a scalar physical value to normalized `[0.0, 1.0]` RGB. Returns `None` for non-finite values.
    #[inline]
    pub fn map_pixel(&self, v: f32) -> Option<[f32; 3]> {
        if !v.is_finite() {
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
    let n = r.len();
    debug_assert_eq!(g.len(), n);
    debug_assert_eq!(b.len(), n);
    match enhancement {
        RgbEnhancement::PerChannel { red, green, blue } => {
            encode_per_channel_rgb_tile(r, g, b, *red, *green, *blue, format, out);
        }
        RgbEnhancement::CiraStretch => {
            pack_rgb_tile(n, format, out, |i| {
                let (rv, gv, bv) = (r[i], g[i], b[i]);
                if !rv.is_finite() || !gv.is_finite() || !bv.is_finite() {
                    None
                } else {
                    Some([
                        cira_stretch_pixel(rv),
                        cira_stretch_pixel(gv),
                        cira_stretch_pixel(bv),
                    ])
                }
            });
        }
        RgbEnhancement::PiecewiseLinear(pw) => {
            let Some((inv_span, inv_scale)) = pw.validated_params() else {
                pack_rgb_tile(n, format, out, |_| None);
                return;
            };
            pack_rgb_tile(n, format, out, |i| {
                let (tr, tg, tb) = (
                    pw.apply_pixel_with_params(r[i], inv_span, inv_scale),
                    pw.apply_pixel_with_params(g[i], inv_span, inv_scale),
                    pw.apply_pixel_with_params(b[i], inv_span, inv_scale),
                );
                if !tr.is_finite() || !tg.is_finite() || !tb.is_finite() {
                    None
                } else {
                    Some([tr, tg, tb])
                }
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cira_constants_match_runtime_formula() {
        let log_root = CIRA_MIN_REFLECTANCE.log10();
        let denom = (1.0 - log_root) * 0.75;
        assert!(
            (CIRA_LOG_ROOT - log_root).abs() <= 2.0 * f32::EPSILON,
            "CIRA_LOG_ROOT={CIRA_LOG_ROOT} vs log_root={log_root}"
        );
        assert!(
            (CIRA_DENOM - denom).abs() <= 2.0 * f32::EPSILON,
            "CIRA_DENOM={CIRA_DENOM} vs denom={denom}"
        );

        let ref_cira = |refl_pct: f32| -> f32 {
            if !refl_pct.is_finite() {
                return f32::NAN;
            }
            let x = refl_pct * 0.01;
            if x <= CIRA_MIN_REFLECTANCE {
                return 0.0;
            }
            ((x.log10() - log_root) / denom).clamp(0.0, 1.0)
        };

        for v in [0.0f32, 1.0, 2.23, 5.0, 10.0, 25.0, 50.0, 75.0, 100.0, 120.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let expected = ref_cira(v);
            let got = cira_stretch_pixel(v);
            if expected.is_nan() {
                assert!(got.is_nan(), "v={v}: got={got}");
            } else {
                assert!((got - expected).abs() < 1e-6, "v={v}: got={got} vs expected={expected}");
            }
        }
    }

    #[test]
    fn hoisted_enhancers_match_per_pixel_for_valid_and_degenerate_params() {
        let vals_r = [-5.0f32, 0.0, 25.0, 50.0, 100.0, f32::NAN];
        let vals_g = [10.0f32, 20.0, 40.0, 60.0, 120.0, f32::INFINITY];
        let vals_b = [243.0f32, 230.0, 225.5, 210.0, 208.0, 200.0];

        let valid_red = ChannelStretch::new(0.0, 100.0, 1.0);
        let valid_green = ChannelStretch::new(0.0, 100.0, 2.2);
        let valid_blue = ChannelStretch::new(243.0, 208.0, 1.0);
        let bad_stretch = ChannelStretch::new(10.0, 10.0, 1.0);

        let valid_pw = PiecewiseLinearStretch::crefl_true_color();
        let bad_pw = PiecewiseLinearStretch {
            xp: vec![0.0, 100.0],
            fp: vec![0.0, 100.0],
            min_stretch: 50.0,
            max_stretch: 50.0,
            reference_scale_factor: 255.0,
        };

        // apply_enhancement_in_place: PerChannel (valid + degenerate)
        for (sr, sg, sb) in [
            (valid_red, valid_green, valid_blue),
            (valid_red, bad_stretch, valid_blue),
        ] {
            let mut r = vals_r.to_vec();
            let mut g = vals_g.to_vec();
            let mut b = vals_b.to_vec();
            apply_enhancement_in_place(
                &mut r,
                &mut g,
                &mut b,
                &RgbEnhancement::PerChannel {
                    red: sr,
                    green: sg,
                    blue: sb,
                },
            );
            for i in 0..vals_r.len() {
                for (got, exp) in [
                    (r[i], sr.apply_pixel(vals_r[i])),
                    (g[i], sg.apply_pixel(vals_g[i])),
                    (b[i], sb.apply_pixel(vals_b[i])),
                ] {
                    assert!(
                        (got.is_nan() && exp.is_nan()) || got.to_bits() == exp.to_bits(),
                        "got={got} vs exp={exp}"
                    );
                }
            }
        }

        // apply_enhancement_in_place + encode_rgb_tile + encode_scalar_tile: PiecewiseLinear (valid + degenerate)
        for pw in [valid_pw, bad_pw] {
            let mut r = vals_r.to_vec();
            let mut g = vals_g.to_vec();
            let mut b = vals_b.to_vec();
            apply_enhancement_in_place(&mut r, &mut g, &mut b, &RgbEnhancement::PiecewiseLinear(pw.clone()));
            for i in 0..vals_r.len() {
                for (got, exp) in [
                    (r[i], pw.apply_pixel(vals_r[i])),
                    (g[i], pw.apply_pixel(vals_g[i])),
                    (b[i], pw.apply_pixel(vals_b[i])),
                ] {
                    assert!(
                        (got.is_nan() && exp.is_nan()) || got.to_bits() == exp.to_bits(),
                        "pw got={got} vs exp={exp}"
                    );
                }
            }

            let mut rgba_rgb = vec![0u8; vals_r.len() * 4];
            encode_rgb_tile(
                &vals_r,
                &vals_g,
                &vals_b,
                &RgbEnhancement::PiecewiseLinear(pw.clone()),
                PixelFormat::Rgba8,
                &mut rgba_rgb,
            );
            let mut ref_rgba = vec![0u8; vals_r.len() * 4];
            encode_unit_rgb_tile(&r, &g, &b, PixelFormat::Rgba8, &mut ref_rgba);
            assert_eq!(rgba_rgb, ref_rgba);

            let mut gray = vec![0u8; vals_r.len()];
            encode_scalar_tile(
                &vals_r,
                &ScalarEnhancement::PiecewiseLinear(pw.clone()),
                PixelFormat::Gray8 { nodata: 7 },
                &mut gray,
            );
            let expected_gray: Vec<u8> = vals_r
                .iter()
                .map(|&v| {
                    let t = pw.apply_pixel(v);
                    if !t.is_finite() { 7 } else { quantize_unit_to_u8(t) }
                })
                .collect();
            assert_eq!(gray, expected_gray);

            let mut scalar_rgba = vec![0u8; vals_r.len() * 4];
            encode_scalar_tile(
                &vals_r,
                &ScalarEnhancement::PiecewiseLinear(pw.clone()),
                PixelFormat::Rgba8,
                &mut scalar_rgba,
            );
            let mut expected_scalar_rgba = vec![0u8; vals_r.len() * 4];
            for (i, dst) in expected_scalar_rgba.chunks_exact_mut(4).enumerate() {
                let t = pw.apply_pixel(vals_r[i]);
                if t.is_finite() {
                    let q = quantize_unit_to_u8(t);
                    dst.copy_from_slice(&[q, q, q, 255]);
                }
            }
            assert_eq!(scalar_rgba, expected_scalar_rgba);
        }
    }
}
