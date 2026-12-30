use std::str::FromStr;

use crate::error::{ComposatError, Result};

/// Lower reflectance floor used by `cira_stretch` (dimensionless reflectance, 2.23%).
pub const CIRA_MIN_REFLECTANCE: f32 = 0.0223;
const CIRA_LOG_ROOT: f32 = -1.651_695_1;
const CIRA_DENOM: f32 = (1.0 - CIRA_LOG_ROOT) * 0.75;
const CIRA_INV_DENOM: f32 = 1.0 / CIRA_DENOM;

/// Linear contrast stretch with optional EUMETSAT-style gamma correction.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ChannelStretch {
    pub min: f32,
    pub max: f32,
    pub gamma: f32,
}

#[derive(Copy, Clone)]
struct PreparedStretch {
    min: f32,
    inv_span: f32,
    inv_gamma: Option<f32>,
}

impl PreparedStretch {
    #[inline]
    fn prepare(s: ChannelStretch) -> Option<Self> {
        if !s.min.is_finite() || !s.max.is_finite() || !s.gamma.is_finite() || s.gamma <= 0.0 {
            return None;
        }
        let span = s.max - s.min;
        let (inv_span, inv_gamma_val) = (1.0 / span, 1.0 / s.gamma);
        if !span.is_finite() || !inv_span.is_finite() || !inv_gamma_val.is_finite() {
            return None;
        }
        let inv_gamma = ((s.gamma - 1.0).abs() > 1e-6).then_some(inv_gamma_val);
        Some(Self { min: s.min, inv_span, inv_gamma })
    }

    #[inline]
    fn apply(self, v: f32) -> f32 {
        if !v.is_finite() { return f32::NAN; }
        let t = ((v - self.min) * self.inv_span).clamp(0.0, 1.0);
        match self.inv_gamma { Some(ig) => t.powf(ig), None => t }
    }
}

impl ChannelStretch {
    #[inline]
    pub const fn new(min: f32, max: f32, gamma: f32) -> Self { Self { min, max, gamma } }

    #[inline]
    pub fn apply_pixel(self, v: f32) -> f32 {
        PreparedStretch::prepare(self).map_or(f32::NAN, |p| p.apply(v))
    }
}

/// Output pixel packing and invalid-pixel masking mode.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum PixelFormat {
    Rgba8,
    Rgb8 { nodata: u8 },
    Gray8 { nodata: u8 },
    Float32,
}

impl Default for PixelFormat {
    fn default() -> Self { Self::Rgba8 }
}

impl PixelFormat {
    #[inline]
    pub const fn samples_per_pixel(self) -> usize {
        match self { Self::Rgba8 => 4, Self::Rgb8 { .. } => 3, Self::Gray8 { .. } | Self::Float32 => 1 }
    }

    #[inline]
    pub const fn bits_per_sample(self) -> u16 { if matches!(self, Self::Float32) { 32 } else { 8 } }

    #[inline]
    pub const fn bytes_per_sample(self) -> usize { if matches!(self, Self::Float32) { 4 } else { 1 } }

    #[inline]
    pub const fn bytes_per_pixel(self) -> usize { self.samples_per_pixel() * self.bytes_per_sample() }

    #[inline]
    pub const fn is_single_band(self) -> bool { matches!(self, Self::Gray8 { .. } | Self::Float32) }

    #[inline]
    pub const fn name(self) -> &'static str {
        match self { Self::Rgba8 => "rgba8", Self::Rgb8 { .. } => "rgb8", Self::Gray8 { .. } => "gray8", Self::Float32 => "float32" }
    }

    #[inline]
    pub const fn with_nodata(self, nodata: u8) -> Self {
        match self { Self::Rgb8 { .. } => Self::Rgb8 { nodata }, Self::Gray8 { .. } => Self::Gray8 { nodata }, other => other }
    }

    pub fn parse_with_nodata(s: &str, nodata: u8) -> std::result::Result<Self, String> {
        s.parse::<Self>().map(|fmt| fmt.with_nodata(nodata))
    }
}

impl std::fmt::Display for PixelFormat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str(self.name()) }
}

impl FromStr for PixelFormat {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "rgba8" => Ok(Self::Rgba8),
            "rgb8" => Ok(Self::Rgb8 { nodata: 0 }),
            "gray8" => Ok(Self::Gray8 { nodata: 0 }),
            "float32" => Ok(Self::Float32),
            other => Err(format!("unsupported pixel format '{other}' (expected rgba8, rgb8, gray8, or float32)")),
        }
    }
}

/// Pixel format preference on `RenderOptions`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum PixelFormatMode {
    Auto { nodata: u8 },
    Explicit(PixelFormat),
}

impl Default for PixelFormatMode {
    fn default() -> Self { Self::Auto { nodata: 0 } }
}

impl From<PixelFormat> for PixelFormatMode {
    fn from(fmt: PixelFormat) -> Self { Self::Explicit(fmt) }
}

impl PixelFormatMode {
    #[inline]
    pub const fn with_nodata(self, nodata: u8) -> Self {
        match self { Self::Auto { .. } => Self::Auto { nodata }, Self::Explicit(fmt) => Self::Explicit(fmt.with_nodata(nodata)) }
    }

    pub fn parse_with_nodata(s: &str, nodata: u8) -> std::result::Result<Self, String> {
        s.parse::<Self>().map(|m| m.with_nodata(nodata))
    }
}

impl std::fmt::Display for PixelFormatMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self { Self::Auto { .. } => "auto", Self::Explicit(fmt) => fmt.name() })
    }
}

impl FromStr for PixelFormatMode {
    type Err = String;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        let normalized = s.trim().to_ascii_lowercase().replace('-', "_");
        if normalized == "auto" { return Ok(Self::Auto { nodata: 0 }); }
        PixelFormat::from_str(&normalized).map(Self::Explicit)
            .map_err(|_| format!("unsupported pixel format '{normalized}' (expected auto, rgba8, rgb8, gray8, or float32)"))
    }
}

/// Quantize a normalized `[0, 1]` float to `u8` with round-half-up.
#[inline]
pub fn quantize_unit_to_u8(v: f32) -> u8 { (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8 }

#[inline]
fn pack_rgb_tile<F: Fn(usize) -> Option<[f32; 3]>>(n: usize, format: PixelFormat, out: &mut [u8], pixel_rgb: F) {
    debug_assert_eq!(out.len(), n * format.samples_per_pixel());
    match format {
        PixelFormat::Rgba8 => {
            for (i, dst) in out.chunks_exact_mut(4).enumerate() {
                match pixel_rgb(i) {
                    Some([r, g, b]) => dst.copy_from_slice(&[quantize_unit_to_u8(r), quantize_unit_to_u8(g), quantize_unit_to_u8(b), 255]),
                    None => dst.copy_from_slice(&[0, 0, 0, 0]),
                }
            }
        }
        PixelFormat::Rgb8 { nodata } => {
            for (i, dst) in out.chunks_exact_mut(3).enumerate() {
                match pixel_rgb(i) {
                    Some([r, g, b]) => dst.copy_from_slice(&[quantize_unit_to_u8(r), quantize_unit_to_u8(g), quantize_unit_to_u8(b)]),
                    None => dst.copy_from_slice(&[nodata, nodata, nodata]),
                }
            }
        }
        PixelFormat::Gray8 { .. } | PixelFormat::Float32 => unreachable!("RGB tile encoder called with single-band PixelFormat"),
    }
}

#[inline]
fn pack_scalar_tile<F: Fn(usize) -> f32>(n: usize, format: PixelFormat, out: &mut [u8], eval: F) {
    match format {
        PixelFormat::Gray8 { nodata } => {
            for (i, dst) in out.iter_mut().enumerate() {
                let t = eval(i);
                *dst = if t.is_finite() { quantize_unit_to_u8(t) } else { nodata };
            }
        }
        PixelFormat::Rgba8 | PixelFormat::Rgb8 { .. } => {
            pack_rgb_tile(n, format, out, |i| {
                let t = eval(i);
                t.is_finite().then_some([t, t, t])
            });
        }
        PixelFormat::Float32 => unreachable!("Float32 handled before pack_scalar_tile"),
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
    pub const fn is_colormap(&self) -> bool { matches!(self, Self::Colormap(_)) }
}

/// Encode a single-band physical tile using a `ScalarEnhancement`.
pub fn encode_scalar_tile(values: &[f32], enhancement: &ScalarEnhancement, format: PixelFormat, out: &mut [u8]) {
    let n = values.len();
    debug_assert_eq!(out.len(), n * format.bytes_per_pixel());
    if format == PixelFormat::Float32 {
        for (&v, dst) in values.iter().zip(out.chunks_exact_mut(4)) {
            dst.copy_from_slice(&(if v.is_nan() { f32::NAN } else { v }).to_le_bytes());
        }
        return;
    }
    match enhancement {
        ScalarEnhancement::Linear(stretch) => match PreparedStretch::prepare(*stretch) {
            Some(p) => pack_scalar_tile(n, format, out, |i| p.apply(values[i])),
            None => pack_scalar_tile(n, format, out, |_| f32::NAN),
        },
        ScalarEnhancement::PiecewiseLinear(pw) => match PreparedPiecewise::prepare(pw) {
            Some(p) => pack_scalar_tile(n, format, out, |i| p.apply(values[i])),
            None => pack_scalar_tile(n, format, out, |_| f32::NAN),
        },
        ScalarEnhancement::Colormap(colormap) => match format {
            PixelFormat::Rgba8 | PixelFormat::Rgb8 { .. } => pack_rgb_tile(n, format, out, |i| colormap.map_pixel(values[i])),
            PixelFormat::Gray8 { .. } => unreachable!("colormap enhancement cannot be encoded as Gray8"),
            PixelFormat::Float32 => unreachable!(),
        },
    }
}

/// CIRA logarithmic true-color stretch over percentage reflectance (`[0, 100]+`).
#[inline]
pub fn cira_stretch_pixel(refl_pct: f32) -> f32 {
    if !refl_pct.is_finite() { return f32::NAN; }
    let x = refl_pct * 0.01;
    if x <= CIRA_MIN_REFLECTANCE { return 0.0; }
    ((x.log10() - CIRA_LOG_ROOT) * CIRA_INV_DENOM).clamp(0.0, 1.0)
}

/// Piecewise linear contrast stretch preceded by linear normalization `[min_stretch, max_stretch] -> [0, 1]`.
#[derive(Clone, Debug, PartialEq)]
pub struct PiecewiseLinearStretch {
    pub xp: Vec<f32>,
    pub fp: Vec<f32>,
    pub min_stretch: f32,
    pub max_stretch: f32,
    pub reference_scale_factor: f32,
}

struct PreparedPiecewise<'a> {
    pw: &'a PiecewiseLinearStretch,
    inv_span: f32,
    inv_scale: f32,
}

impl<'a> PreparedPiecewise<'a> {
    #[inline]
    fn prepare(pw: &'a PiecewiseLinearStretch) -> Option<Self> {
        if pw.xp.len() < 2 || pw.xp.len() != pw.fp.len()
            || !pw.min_stretch.is_finite() || !pw.max_stretch.is_finite()
            || !pw.reference_scale_factor.is_finite() || pw.reference_scale_factor <= 0.0
        {
            return None;
        }
        let span = pw.max_stretch - pw.min_stretch;
        let (inv_span, inv_scale) = (1.0 / span, 1.0 / pw.reference_scale_factor);
        (span.is_finite() && inv_span.is_finite() && inv_scale.is_finite()).then_some(Self { pw, inv_span, inv_scale })
    }

    #[inline]
    fn apply(&self, v: f32) -> f32 {
        if !v.is_finite() { return f32::NAN; }
        let pw = self.pw;
        let scaled = ((v - pw.min_stretch) * self.inv_span).clamp(0.0, 1.0) * pw.reference_scale_factor;
        let last = pw.xp.len() - 1;
        let interp = if scaled <= pw.xp[0] {
            pw.fp[0]
        } else if scaled >= pw.xp[last] {
            pw.fp[last]
        } else {
            let upper = pw.xp.partition_point(|&k| k < scaled);
            let (i0, i1) = (upper.saturating_sub(1), upper.min(last));
            let dx = pw.xp[i1] - pw.xp[i0];
            if !dx.is_finite() || dx <= 0.0 { return f32::NAN; }
            pw.fp[i0] + (pw.fp[i1] - pw.fp[i0]) * ((scaled - pw.xp[i0]) / dx)
        };
        if interp.is_finite() { (interp * self.inv_scale).clamp(0.0, 1.0) } else { f32::NAN }
    }
}

impl PiecewiseLinearStretch {
    pub fn new(xp: Vec<f32>, fp: Vec<f32>, min_stretch: f32, max_stretch: f32, reference_scale_factor: f32) -> Result<Self> {
        if xp.len() < 2 || xp.len() != fp.len() {
            return Err(ComposatError::Recipe(format!("piecewise_linear stretch requires >= 2 matching xp/fp knots (got {} and {})", xp.len(), fp.len())));
        }
        if !xp.iter().chain(fp.iter()).all(|v| v.is_finite()) {
            return Err(ComposatError::Recipe("piecewise_linear stretch knots xp/fp must be finite".to_string()));
        }
        if let Some(w) = xp.windows(2).find(|w| w[1] <= w[0]) {
            return Err(ComposatError::Recipe(format!("piecewise_linear stretch xp must be strictly increasing ({} >= {})", w[0], w[1])));
        }
        if !min_stretch.is_finite() || !max_stretch.is_finite() || (max_stretch - min_stretch).abs() == 0.0 {
            return Err(ComposatError::Recipe(format!("piecewise_linear stretch min/max must be finite and distinct (got {min_stretch}, {max_stretch})")));
        }
        if !reference_scale_factor.is_finite() || reference_scale_factor <= 0.0 {
            return Err(ComposatError::Recipe(format!("piecewise_linear stretch reference_scale_factor must be > 0 (got {reference_scale_factor})")));
        }
        Ok(Self { xp, fp, min_stretch, max_stretch, reference_scale_factor })
    }

    pub fn crefl_true_color() -> Self {
        Self { xp: vec![0.0, 25.0, 55.0, 100.0, 255.0], fp: vec![0.0, 90.0, 140.0, 175.0, 255.0], min_stretch: 0.0, max_stretch: 100.0, reference_scale_factor: 255.0 }
    }

    #[inline]
    pub fn apply_pixel(&self, v: f32) -> f32 {
        PreparedPiecewise::prepare(self).map_or(f32::NAN, |p| p.apply(v))
    }
}

/// RGB visual enhancement strategy applied before 8-bit quantization.
#[derive(Clone, Debug, PartialEq)]
pub enum RgbEnhancement {
    PerChannel { red: ChannelStretch, green: ChannelStretch, blue: ChannelStretch },
    CiraStretch,
    PiecewiseLinear(PiecewiseLinearStretch),
}

/// Unified named enhancement preset stored in `RecipeRegistry`.
#[derive(Clone, Debug, PartialEq)]
pub enum EnhancementPreset {
    Linear(ChannelStretch),
    CiraStretch,
    PiecewiseLinear(PiecewiseLinearStretch),
    Colormap(Colormap),
    PerChannel { red: ChannelStretch, green: ChannelStretch, blue: ChannelStretch },
}

impl EnhancementPreset {
    #[inline]
    pub const fn kind_name(&self) -> &'static str {
        match self {
            Self::Linear(_) => "linear", Self::CiraStretch => "cira_stretch",
            Self::PiecewiseLinear(_) => "piecewise_linear", Self::Colormap(_) => "colormap",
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
            other => Err(ComposatError::Recipe(format!("enhancement '{name}' ({}) only applies to RGB composites", other.kind_name()))),
        }
    }

    pub fn to_rgb(&self, name: &str) -> Result<RgbEnhancement> {
        match self {
            Self::Linear(s) => Ok(RgbEnhancement::PerChannel { red: *s, green: *s, blue: *s }),
            Self::CiraStretch => Ok(RgbEnhancement::CiraStretch),
            Self::PiecewiseLinear(pw) => Ok(RgbEnhancement::PiecewiseLinear(pw.clone())),
            Self::PerChannel { red, green, blue } => Ok(RgbEnhancement::PerChannel { red: *red, green: *green, blue: *blue }),
            Self::Colormap(_) => Err(ComposatError::Recipe(format!("enhancement '{name}' (colormap) only applies to single-band composites"))),
        }
    }
}

/// Apply an `RgbEnhancement` in place, normalizing physical channel values into `[0.0, 1.0]`.
pub fn apply_enhancement_in_place(r: &mut [f32], g: &mut [f32], b: &mut [f32], enhancement: &RgbEnhancement) {
    let n = r.len();
    debug_assert_eq!(g.len(), n);
    debug_assert_eq!(b.len(), n);
    match enhancement {
        RgbEnhancement::PerChannel { red, green, blue } => {
            for (vals, stretch) in [(r, *red), (g, *green), (b, *blue)] {
                match PreparedStretch::prepare(stretch) {
                    Some(p) => for v in vals { *v = p.apply(*v); },
                    None => vals.fill(f32::NAN),
                }
            }
        }
        RgbEnhancement::CiraStretch => {
            for i in 0..n { r[i] = cira_stretch_pixel(r[i]); g[i] = cira_stretch_pixel(g[i]); b[i] = cira_stretch_pixel(b[i]); }
        }
        RgbEnhancement::PiecewiseLinear(pw) => match PreparedPiecewise::prepare(pw) {
            Some(p) => for i in 0..n { r[i] = p.apply(r[i]); g[i] = p.apply(g[i]); b[i] = p.apply(b[i]); },
            None => { r.fill(f32::NAN); g.fill(f32::NAN); b.fill(f32::NAN); }
        },
    }
}

/// Pack already-normalized `[0.0, 1.0]` RGB planes into RGBA8 or RGB8 bytes, masking `NaN`s.
pub fn encode_unit_rgb_tile(r: &[f32], g: &[f32], b: &[f32], format: PixelFormat, out: &mut [u8]) {
    let n = r.len();
    debug_assert_eq!(g.len(), n);
    debug_assert_eq!(b.len(), n);
    pack_rgb_tile(n, format, out, |i| {
        let (rv, gv, bv) = (r[i], g[i], b[i]);
        (rv.is_finite() && gv.is_finite() && bv.is_finite()).then_some([rv, gv, bv])
    });
}

/// Apply an `RgbEnhancement`, mask `NaN`s, and pack into RGBA8 or RGB8 output bytes.
pub fn encode_rgb_tile(r: &[f32], g: &[f32], b: &[f32], enhancement: &RgbEnhancement, format: PixelFormat, out: &mut [u8]) {
    let n = r.len();
    debug_assert_eq!(g.len(), n);
    debug_assert_eq!(b.len(), n);
    let mut pack_finite = |f: &dyn Fn(usize) -> [f32; 3]| {
        pack_rgb_tile(n, format, out, |i| {
            let [tr, tg, tb] = f(i);
            (tr.is_finite() && tg.is_finite() && tb.is_finite()).then_some([tr, tg, tb])
        });
    };
    match enhancement {
        RgbEnhancement::PerChannel { red, green, blue } => {
            if let (Some(pr), Some(pg), Some(pb)) = (PreparedStretch::prepare(*red), PreparedStretch::prepare(*green), PreparedStretch::prepare(*blue)) {
                pack_finite(&|i| [pr.apply(r[i]), pg.apply(g[i]), pb.apply(b[i])]);
            } else {
                pack_rgb_tile(n, format, out, |_| None);
            }
        }
        RgbEnhancement::CiraStretch => pack_finite(&|i| [cira_stretch_pixel(r[i]), cira_stretch_pixel(g[i]), cira_stretch_pixel(b[i])]),
        RgbEnhancement::PiecewiseLinear(pw) => match PreparedPiecewise::prepare(pw) {
            Some(p) => pack_finite(&|i| [p.apply(r[i]), p.apply(g[i]), p.apply(b[i])]),
            None => pack_rgb_tile(n, format, out, |_| None),
        },
    }
}

/// Single RGB control point along a piecewise-linear colormap.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct ColorStop {
    pub value: f32,
    pub rgb: [f32; 3],
}

/// Multi-segment named colormap specification.
#[derive(Clone, Debug, PartialEq)]
pub struct ColormapSegmentSpec {
    pub palette: String,
    pub min_value: f32,
    pub max_value: f32,
}

const PALETTE_SPECTRAL: [[u8; 3]; 11] = [
    [158, 1, 66], [213, 62, 79], [244, 109, 67], [253, 174, 97], [254, 224, 139], [255, 255, 191],
    [230, 245, 152], [171, 221, 164], [102, 194, 165], [50, 136, 189], [94, 79, 162],
];
const PALETTE_GREYS: [[u8; 3]; 9] = [
    [255, 255, 255], [240, 240, 240], [217, 217, 217], [189, 189, 189], [150, 150, 150],
    [115, 115, 115], [82, 82, 82], [37, 37, 37], [0, 0, 0],
];

fn lookup_named_palette(name: &str) -> Result<Vec<[f32; 3]>> {
    let (slice, rev): (&[[u8; 3]], bool) = match name.trim().to_ascii_lowercase().as_str() {
        "spectral" => (&PALETTE_SPECTRAL, false),
        "spectral_r" => (&PALETTE_SPECTRAL, true),
        "greys" => (&PALETTE_GREYS, false),
        "greys_r" => (&PALETTE_GREYS, true),
        other => return Err(ComposatError::Recipe(format!("unknown colormap palette '{other}' (expected 'spectral', 'spectral_r', 'greys', or 'greys_r')"))),
    };
    let inv_255 = 1.0f32 / 255.0f32;
    let mut out: Vec<_> = slice.iter().map(|c| [c[0] as f32 * inv_255, c[1] as f32 * inv_255, c[2] as f32 * inv_255]).collect();
    if rev { out.reverse(); }
    Ok(out)
}

/// Piecewise-linear RGB colormap for single-band colorized composites.
#[derive(Clone, Debug, PartialEq)]
pub struct Colormap {
    stops: Vec<ColorStop>,
}

impl Colormap {
    pub fn from_stops(stops: Vec<ColorStop>) -> Result<Self> {
        if stops.len() < 2 { return Err(ComposatError::Recipe("colormap requires at least 2 color stops".to_string())); }
        if !stops.iter().all(|s| s.value.is_finite() && s.rgb.iter().all(|c| c.is_finite())) {
            return Err(ComposatError::Recipe("colormap stop values and RGB entries must be finite".to_string()));
        }
        if let Some(w) = stops.windows(2).find(|w| w[1].value < w[0].value) {
            return Err(ComposatError::Recipe(format!("colormap stop values must be non-decreasing ({} > {})", w[0].value, w[1].value)));
        }
        Ok(Self { stops })
    }

    pub fn from_segments(segments: &[ColormapSegmentSpec]) -> Result<Self> {
        if segments.is_empty() { return Err(ComposatError::Recipe("colormap requires at least one palette segment".to_string())); }
        let mut stops = Vec::new();
        for seg in segments {
            if !seg.min_value.is_finite() || !seg.max_value.is_finite() || seg.max_value <= seg.min_value {
                return Err(ComposatError::Recipe(format!("palette '{}' requires finite max_value > min_value (got {}, {})", seg.palette, seg.min_value, seg.max_value)));
            }
            let colors = lookup_named_palette(&seg.palette)?;
            let (denom, span) = ((colors.len() - 1) as f32, seg.max_value - seg.min_value);
            for (i, rgb) in colors.into_iter().enumerate() {
                stops.push(ColorStop { value: seg.min_value + (i as f32 / denom) * span, rgb });
            }
        }
        Self::from_stops(stops)
    }

    #[inline]
    pub fn stops(&self) -> &[ColorStop] { &self.stops }

    #[inline]
    pub fn map_pixel(&self, v: f32) -> Option<[f32; 3]> {
        if !v.is_finite() { return None; }
        let (first, last) = (&self.stops[0], &self.stops[self.stops.len() - 1]);
        if v <= first.value { return Some(first.rgb); }
        if v >= last.value { return Some(last.rgb); }
        let upper = self.stops.partition_point(|s| s.value <= v);
        let (s0, s1) = (&self.stops[upper.saturating_sub(1)], &self.stops[upper.min(self.stops.len() - 1)]);
        if v <= s0.value { return Some(s0.rgb); }
        let dx = s1.value - s0.value;
        if dx <= 0.0 { return Some(s1.rgb); }
        let t = ((v - s0.value) / dx).clamp(0.0, 1.0);
        Some([s0.rgb[0] + (s1.rgb[0] - s0.rgb[0]) * t, s0.rgb[1] + (s1.rgb[1] - s0.rgb[1]) * t, s0.rgb[2] + (s1.rgb[2] - s0.rgb[2]) * t])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_eq_f32_bits(got: f32, exp: f32) {
        assert!((got.is_nan() && exp.is_nan()) || got.to_bits() == exp.to_bits(), "got={got} vs exp={exp}");
    }

    #[test]
    fn cira_constants_match_runtime_formula() {
        let log_root = CIRA_MIN_REFLECTANCE.log10();
        let denom = (1.0 - log_root) * 0.75;
        assert!((CIRA_LOG_ROOT - log_root).abs() <= 2.0 * f32::EPSILON);
        assert!((CIRA_DENOM - denom).abs() <= 2.0 * f32::EPSILON);
        for v in [0.0f32, 1.0, 2.23, 5.0, 10.0, 25.0, 50.0, 75.0, 100.0, 120.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let exp = if !v.is_finite() { f32::NAN } else { let x = v * 0.01; if x <= CIRA_MIN_REFLECTANCE { 0.0 } else { ((x.log10() - log_root) / denom).clamp(0.0, 1.0) } };
            let got = cira_stretch_pixel(v);
            if exp.is_nan() { assert!(got.is_nan(), "v={v}: got={got}"); } else { assert!((got - exp).abs() < 1e-6, "v={v}: got={got} vs exp={exp}"); }
        }
    }

    #[test]
    fn hoisted_enhancers_match_per_pixel_for_valid_and_degenerate_params() {
        let vals_r = [-5.0f32, 0.0, 25.0, 50.0, 100.0, f32::NAN];
        let vals_g = [10.0f32, 20.0, 40.0, 60.0, 120.0, f32::INFINITY];
        let vals_b = [243.0f32, 230.0, 225.5, 210.0, 208.0, 200.0];
        let (vr, vg, vb, bad) = (ChannelStretch::new(0.0, 100.0, 1.0), ChannelStretch::new(0.0, 100.0, 2.2), ChannelStretch::new(243.0, 208.0, 1.0), ChannelStretch::new(10.0, 10.0, 1.0));
        for (sr, sg, sb) in [(vr, vg, vb), (vr, bad, vb)] {
            let (mut r, mut g, mut b) = (vals_r.to_vec(), vals_g.to_vec(), vals_b.to_vec());
            apply_enhancement_in_place(&mut r, &mut g, &mut b, &RgbEnhancement::PerChannel { red: sr, green: sg, blue: sb });
            for i in 0..vals_r.len() {
                assert_eq_f32_bits(r[i], sr.apply_pixel(vals_r[i]));
                assert_eq_f32_bits(g[i], sg.apply_pixel(vals_g[i]));
                assert_eq_f32_bits(b[i], sb.apply_pixel(vals_b[i]));
            }
        }
        let bad_pw = PiecewiseLinearStretch { xp: vec![0.0, 100.0], fp: vec![0.0, 100.0], min_stretch: 50.0, max_stretch: 50.0, reference_scale_factor: 255.0 };
        for pw in [PiecewiseLinearStretch::crefl_true_color(), bad_pw] {
            let (mut r, mut g, mut b) = (vals_r.to_vec(), vals_g.to_vec(), vals_b.to_vec());
            apply_enhancement_in_place(&mut r, &mut g, &mut b, &RgbEnhancement::PiecewiseLinear(pw.clone()));
            for i in 0..vals_r.len() {
                assert_eq_f32_bits(r[i], pw.apply_pixel(vals_r[i]));
                assert_eq_f32_bits(g[i], pw.apply_pixel(vals_g[i]));
                assert_eq_f32_bits(b[i], pw.apply_pixel(vals_b[i]));
            }
            let (mut rgba_rgb, mut ref_rgba) = (vec![0u8; vals_r.len() * 4], vec![0u8; vals_r.len() * 4]);
            encode_rgb_tile(&vals_r, &vals_g, &vals_b, &RgbEnhancement::PiecewiseLinear(pw.clone()), PixelFormat::Rgba8, &mut rgba_rgb);
            encode_unit_rgb_tile(&r, &g, &b, PixelFormat::Rgba8, &mut ref_rgba);
            assert_eq!(rgba_rgb, ref_rgba);
            let mut gray = vec![0u8; vals_r.len()];
            encode_scalar_tile(&vals_r, &ScalarEnhancement::PiecewiseLinear(pw.clone()), PixelFormat::Gray8 { nodata: 7 }, &mut gray);
            let exp_gray: Vec<u8> = vals_r.iter().map(|&v| { let t = pw.apply_pixel(v); if t.is_finite() { quantize_unit_to_u8(t) } else { 7 } }).collect();
            assert_eq!(gray, exp_gray);
            let (mut scalar_rgba, mut exp_rgba) = (vec![0u8; vals_r.len() * 4], vec![0u8; vals_r.len() * 4]);
            encode_scalar_tile(&vals_r, &ScalarEnhancement::PiecewiseLinear(pw.clone()), PixelFormat::Rgba8, &mut scalar_rgba);
            for (i, dst) in exp_rgba.chunks_exact_mut(4).enumerate() {
                let t = pw.apply_pixel(vals_r[i]);
                if t.is_finite() { let q = quantize_unit_to_u8(t); dst.copy_from_slice(&[q, q, q, 255]); }
            }
            assert_eq!(scalar_rgba, exp_rgba);
        }
    }
}
