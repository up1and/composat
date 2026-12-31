use std::str::FromStr;

use crate::error::{ComposatError, Result};

/// Lower reflectance floor used by `cira_stretch` (dimensionless reflectance, 2.23%).
pub const CIRA_MIN_REFLECTANCE: f32 = 0.0223;
const CIRA_LOG_ROOT: f32 = -1.651_695_1;
const CIRA_DENOM: f32 = (1.0 - CIRA_LOG_ROOT) * 0.75;
const CIRA_LOG2_ROOT: f32 = CIRA_LOG_ROOT / std::f32::consts::LOG10_2;
const CIRA_INV_LOG2_DENOM: f32 = std::f32::consts::LOG10_2 / CIRA_DENOM;
const CIRA_MAX_X: f32 = 2.2;

const LOG2_C1: f32 = (2.0_f64 / std::f64::consts::LN_2) as f32;
const LOG2_C3: f32 = (2.0_f64 / (3.0 * std::f64::consts::LN_2)) as f32;
const LOG2_C5: f32 = (2.0_f64 / (5.0 * std::f64::consts::LN_2)) as f32;
const LOG2_C7: f32 = (2.0_f64 / (7.0 * std::f64::consts::LN_2)) as f32;

const EXP2_E1: f32 = 6.931_472e-1;
const EXP2_E2: f32 = 2.402_210_7e-1;
const EXP2_E3: f32 = 5.550_357e-2;
const EXP2_E4: f32 = 9.676_032e-3;
const EXP2_E5: f32 = 1.339_086_3e-3;

/// Fast pure-Rust `log2(x)` for positive normal IEEE-754 `f32` values (max error ~5e-7).
#[inline(always)]
fn fast_log2_normal(x: f32) -> f32 {
    let bits = x.to_bits() as i32;
    let diff = bits.wrapping_sub(0x3f35_04f3_i32);
    let e = (diff >> 23) as f32;
    let m = f32::from_bits(((diff as u32) & 0x007f_ffff) + 0x3f35_04f3);
    let u = (m - 1.0) / (m + 1.0);
    let u2 = u * u;
    let p = ((LOG2_C7 * u2 + LOG2_C5) * u2 + LOG2_C3) * u2 + LOG2_C1;
    e + u * p
}

/// Fast pure-Rust `t.powf(ig)` for `t` in `[0, 1]` and finite `ig > 0` (handles subnormals, max error ~2.4e-6).
#[inline(always)]
fn fast_powf_unit_branchless(t: f32, ig: f32) -> f32 {
    let safe_t = t.clamp(f32::from_bits(1), 1.0);
    let log2_t = fast_log2_normal(safe_t * 16_777_216.0) - 24.0;
    let y = ig * log2_t;
    let y_clamped = y.clamp(-126.0, 0.0);
    let k = (y_clamped - 0.5) as i32;
    let f = y_clamped - (k as f32);
    let p = ((((EXP2_E5 * f + EXP2_E4) * f + EXP2_E3) * f + EXP2_E2) * f + EXP2_E1) * f + 1.0;
    let scale = f32::from_bits(((k + 127) as u32) << 23);
    let res = (p * scale).min(1.0);
    if t <= 0.0 || y <= -126.0 {
        0.0
    } else if t >= 1.0 {
        1.0
    } else {
        res
    }
}

/// Fast pure-Rust CIRA logarithmic stretch for finite `refl_pct` (max error ~1e-7).
#[inline(always)]
fn fast_cira_unit_branchless(refl_pct: f32) -> f32 {
    let x = refl_pct * 0.01;
    let safe_x = x.clamp(CIRA_MIN_REFLECTANCE, CIRA_MAX_X);
    let y = (fast_log2_normal(safe_x) - CIRA_LOG2_ROOT) * CIRA_INV_LOG2_DENOM;
    if x <= CIRA_MIN_REFLECTANCE {
        0.0
    } else {
        y.clamp(0.0, 1.0)
    }
}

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

    #[inline(always)]
    fn apply_linear_branchless(self, v: f32) -> f32 {
        ((v - self.min) * self.inv_span).clamp(0.0, 1.0)
    }

    #[inline(always)]
    fn apply_gamma_branchless(self, v: f32, ig: f32) -> f32 {
        fast_powf_unit_branchless(((v - self.min) * self.inv_span).clamp(0.0, 1.0), ig)
    }

    #[inline]
    fn apply(self, v: f32) -> f32 {
        if !v.is_finite() { return f32::NAN; }
        match self.inv_gamma {
            Some(ig) => self.apply_gamma_branchless(v, ig),
            None => self.apply_linear_branchless(v),
        }
    }
}

#[inline(always)]
fn stretch_chunk8(src: &[f32; 8], p: PreparedStretch) -> [f32; 8] {
    let mut out = [0.0f32; 8];
    match p.inv_gamma {
        Some(ig) => {
            for k in 0..8 {
                out[k] = p.apply_gamma_branchless(src[k], ig);
            }
        }
        None => {
            for k in 0..8 {
                out[k] = p.apply_linear_branchless(src[k]);
            }
        }
    }
    out
}

#[inline(always)]
fn cira_chunk8(src: &[f32; 8]) -> [f32; 8] {
    let mut out = [0.0f32; 8];
    for k in 0..8 {
        out[k] = fast_cira_unit_branchless(src[k]);
    }
    out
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

#[inline(always)]
fn pack_rgb_chunk8_rgba(
    tr: &[f32; 8],
    tg: &[f32; 8],
    tb: &[f32; 8],
    r_in: &[f32; 8],
    g_in: &[f32; 8],
    b_in: &[f32; 8],
    dst: &mut [u8; 32],
) {
    for k in 0..8 {
        let valid = r_in[k].is_finite() & g_in[k].is_finite() & b_in[k].is_finite();
        let o = k * 4;
        if valid {
            dst[o] = quantize_unit_to_u8(tr[k]);
            dst[o + 1] = quantize_unit_to_u8(tg[k]);
            dst[o + 2] = quantize_unit_to_u8(tb[k]);
            dst[o + 3] = 255;
        } else {
            dst[o] = 0;
            dst[o + 1] = 0;
            dst[o + 2] = 0;
            dst[o + 3] = 0;
        }
    }
}

#[inline(always)]
fn pack_rgb_chunk8_rgb(
    tr: &[f32; 8],
    tg: &[f32; 8],
    tb: &[f32; 8],
    r_in: &[f32; 8],
    g_in: &[f32; 8],
    b_in: &[f32; 8],
    nodata: u8,
    dst: &mut [u8; 24],
) {
    for k in 0..8 {
        let valid = r_in[k].is_finite() & g_in[k].is_finite() & b_in[k].is_finite();
        let o = k * 3;
        if valid {
            dst[o] = quantize_unit_to_u8(tr[k]);
            dst[o + 1] = quantize_unit_to_u8(tg[k]);
            dst[o + 2] = quantize_unit_to_u8(tb[k]);
        } else {
            dst[o] = nodata;
            dst[o + 1] = nodata;
            dst[o + 2] = nodata;
        }
    }
}

#[inline]
fn fill_rgb_invalid(format: PixelFormat, out: &mut [u8]) {
    match format {
        PixelFormat::Rgba8 => out.fill(0),
        PixelFormat::Rgb8 { nodata } => out.fill(nodata),
        PixelFormat::Gray8 { .. } | PixelFormat::Float32 => {
            unreachable!("RGB tile encoder called with single-band PixelFormat")
        }
    }
}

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

#[inline]
fn encode_scalar_chunked8(
    values: &[f32],
    format: PixelFormat,
    out: &mut [u8],
    f8: impl Fn(&[f32; 8]) -> [f32; 8],
    f1: impl Fn(f32) -> f32,
) {
    let n = values.len();
    let chunks = n / 8;
    let base = chunks * 8;
    match format {
        PixelFormat::Gray8 { nodata } => {
            for c in 0..chunks {
                let i = c * 8;
                let src: &[f32; 8] = values[i..i + 8].try_into().unwrap();
                let t = f8(src);
                for k in 0..8 {
                    out[i + k] = if src[k].is_finite() { quantize_unit_to_u8(t[k]) } else { nodata };
                }
            }
            for i in base..n {
                let v = values[i];
                out[i] = if v.is_finite() { quantize_unit_to_u8(f1(v)) } else { nodata };
            }
        }
        PixelFormat::Rgba8 => {
            for c in 0..chunks {
                let i = c * 8;
                let src: &[f32; 8] = values[i..i + 8].try_into().unwrap();
                let t = f8(src);
                let dst: &mut [u8; 32] = (&mut out[i * 4..(i + 8) * 4]).try_into().unwrap();
                for k in 0..8 {
                    let o = k * 4;
                    if src[k].is_finite() {
                        let q = quantize_unit_to_u8(t[k]);
                        dst[o..o + 4].copy_from_slice(&[q, q, q, 255]);
                    } else {
                        dst[o..o + 4].copy_from_slice(&[0, 0, 0, 0]);
                    }
                }
            }
            for i in base..n {
                let t = f1(values[i]);
                let o = i * 4;
                if t.is_finite() {
                    let q = quantize_unit_to_u8(t);
                    out[o..o + 4].copy_from_slice(&[q, q, q, 255]);
                } else {
                    out[o..o + 4].copy_from_slice(&[0, 0, 0, 0]);
                }
            }
        }
        PixelFormat::Rgb8 { nodata } => {
            for c in 0..chunks {
                let i = c * 8;
                let src: &[f32; 8] = values[i..i + 8].try_into().unwrap();
                let t = f8(src);
                let dst: &mut [u8; 24] = (&mut out[i * 3..(i + 8) * 3]).try_into().unwrap();
                for k in 0..8 {
                    let o = k * 3;
                    if src[k].is_finite() {
                        let q = quantize_unit_to_u8(t[k]);
                        dst[o..o + 3].copy_from_slice(&[q, q, q]);
                    } else {
                        dst[o..o + 3].copy_from_slice(&[nodata, nodata, nodata]);
                    }
                }
            }
            for i in base..n {
                let t = f1(values[i]);
                let o = i * 3;
                if t.is_finite() {
                    let q = quantize_unit_to_u8(t);
                    out[o..o + 3].copy_from_slice(&[q, q, q]);
                } else {
                    out[o..o + 3].copy_from_slice(&[nodata, nodata, nodata]);
                }
            }
        }
        PixelFormat::Float32 => unreachable!(),
    }
}

#[inline]
fn apply_chunked8_in_place(
    vals: &mut [f32],
    f8: impl Fn(&[f32; 8]) -> [f32; 8],
    f1: impl Fn(f32) -> f32,
) {
    let n = vals.len();
    let chunks = n / 8;
    let base = chunks * 8;
    for c in 0..chunks {
        let i = c * 8;
        let src: [f32; 8] = vals[i..i + 8].try_into().unwrap();
        let t = f8(&src);
        for k in 0..8 {
            vals[i + k] = if src[k].is_finite() { t[k] } else { f32::NAN };
        }
    }
    for v in &mut vals[base..n] {
        *v = f1(*v);
    }
}

#[inline]
fn encode_rgb_chunked8(
    r: &[f32],
    g: &[f32],
    b: &[f32],
    format: PixelFormat,
    out: &mut [u8],
    fr8: impl Fn(&[f32; 8]) -> [f32; 8],
    fg8: impl Fn(&[f32; 8]) -> [f32; 8],
    fb8: impl Fn(&[f32; 8]) -> [f32; 8],
    fr1: impl Fn(f32) -> f32,
    fg1: impl Fn(f32) -> f32,
    fb1: impl Fn(f32) -> f32,
) {
    let n = r.len();
    let chunks = n / 8;
    let base = chunks * 8;
    match format {
        PixelFormat::Rgba8 => {
            for c in 0..chunks {
                let i = c * 8;
                let rs: &[f32; 8] = r[i..i + 8].try_into().unwrap();
                let gs: &[f32; 8] = g[i..i + 8].try_into().unwrap();
                let bs: &[f32; 8] = b[i..i + 8].try_into().unwrap();
                let (tr, tg, tb) = (fr8(rs), fg8(gs), fb8(bs));
                let dst: &mut [u8; 32] = (&mut out[i * 4..(i + 8) * 4]).try_into().unwrap();
                pack_rgb_chunk8_rgba(&tr, &tg, &tb, rs, gs, bs, dst);
            }
            for i in base..n {
                let (rv, gv, bv) = (r[i], g[i], b[i]);
                let o = i * 4;
                if rv.is_finite() & gv.is_finite() & bv.is_finite() {
                    out[o..o + 4].copy_from_slice(&[
                        quantize_unit_to_u8(fr1(rv)),
                        quantize_unit_to_u8(fg1(gv)),
                        quantize_unit_to_u8(fb1(bv)),
                        255,
                    ]);
                } else {
                    out[o..o + 4].copy_from_slice(&[0, 0, 0, 0]);
                }
            }
        }
        PixelFormat::Rgb8 { nodata } => {
            for c in 0..chunks {
                let i = c * 8;
                let rs: &[f32; 8] = r[i..i + 8].try_into().unwrap();
                let gs: &[f32; 8] = g[i..i + 8].try_into().unwrap();
                let bs: &[f32; 8] = b[i..i + 8].try_into().unwrap();
                let (tr, tg, tb) = (fr8(rs), fg8(gs), fb8(bs));
                let dst: &mut [u8; 24] = (&mut out[i * 3..(i + 8) * 3]).try_into().unwrap();
                pack_rgb_chunk8_rgb(&tr, &tg, &tb, rs, gs, bs, nodata, dst);
            }
            for i in base..n {
                let (rv, gv, bv) = (r[i], g[i], b[i]);
                let o = i * 3;
                if rv.is_finite() & gv.is_finite() & bv.is_finite() {
                    out[o..o + 3].copy_from_slice(&[
                        quantize_unit_to_u8(fr1(rv)),
                        quantize_unit_to_u8(fg1(gv)),
                        quantize_unit_to_u8(fb1(bv)),
                    ]);
                } else {
                    out[o..o + 3].copy_from_slice(&[nodata, nodata, nodata]);
                }
            }
        }
        PixelFormat::Gray8 { .. } | PixelFormat::Float32 => {
            unreachable!("RGB tile encoder called with single-band PixelFormat")
        }
    }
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
            Some(p) => encode_scalar_chunked8(values, format, out, |s| stretch_chunk8(s, p), |v| p.apply(v)),
            None => match format {
                PixelFormat::Gray8 { nodata } | PixelFormat::Rgb8 { nodata } => out.fill(nodata),
                PixelFormat::Rgba8 => out.fill(0),
                PixelFormat::Float32 => unreachable!(),
            },
        },
        ScalarEnhancement::PiecewiseLinear(pw) => match PreparedPiecewise::prepare(pw) {
            Some(p) => pack_scalar_tile(n, format, out, |i| p.apply(values[i])),
            None => match format {
                PixelFormat::Gray8 { nodata } | PixelFormat::Rgb8 { nodata } => out.fill(nodata),
                PixelFormat::Rgba8 => out.fill(0),
                PixelFormat::Float32 => unreachable!(),
            },
        },
        ScalarEnhancement::Colormap(colormap) => {
            let prep = PreparedColormap::prepare(colormap);
            match format {
                PixelFormat::Rgba8 | PixelFormat::Rgb8 { .. } => {
                    pack_rgb_tile(n, format, out, |i| prep.map_pixel(values[i]))
                }
                PixelFormat::Gray8 { .. } => unreachable!("colormap enhancement cannot be encoded as Gray8"),
                PixelFormat::Float32 => unreachable!(),
            }
        }
    }
}

/// CIRA logarithmic true-color stretch over percentage reflectance (`[0, 100]+`).
#[inline]
pub fn cira_stretch_pixel(refl_pct: f32) -> f32 {
    if !refl_pct.is_finite() { return f32::NAN; }
    fast_cira_unit_branchless(refl_pct)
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

enum SmallF32Table<const N: usize> {
    Inline([f32; N]),
    Heap(Vec<f32>),
}

impl<const N: usize> SmallF32Table<N> {
    #[inline]
    fn from_fn(len: usize, default: f32, mut f: impl FnMut(usize) -> f32) -> Self {
        if len <= N {
            let mut arr = [default; N];
            for (i, slot) in arr.iter_mut().take(len).enumerate() {
                *slot = f(i);
            }
            Self::Inline(arr)
        } else {
            let mut vec = Vec::with_capacity(len);
            for i in 0..len { vec.push(f(i)); }
            Self::Heap(vec)
        }
    }

    #[inline(always)]
    fn get(&self, i: usize) -> f32 {
        match self {
            Self::Inline(arr) => arr[i],
            Self::Heap(vec) => vec[i],
        }
    }
}

const KNOT_BUCKET_COUNT: usize = 256;

/// O(1) bucket-to-knot-index accelerator preserving bit-exact piecewise lookups.
struct KnotBucketIndex {
    x_min: f32,
    inv_span: f32,
    buckets: [usize; KNOT_BUCKET_COUNT],
}

impl KnotBucketIndex {
    fn build(len: usize, x_at: impl Fn(usize) -> f32) -> Option<Self> {
        if len < 2 {
            return None;
        }
        let x_min = x_at(0);
        let x_max = x_at(len - 1);
        let span = x_max - x_min;
        let inv_span = (KNOT_BUCKET_COUNT as f32) / span;
        if !x_min.is_finite() || !x_max.is_finite() || !span.is_finite() || span <= 0.0 || !inv_span.is_finite() {
            return None;
        }
        let last = len - 1;
        let mut buckets = [0usize; KNOT_BUCKET_COUNT];
        let mut k = 0usize;
        for (bi, slot) in buckets.iter_mut().enumerate() {
            let target = x_min + (bi as f32) / inv_span;
            while k + 1 < last && x_at(k + 1) < target {
                k += 1;
            }
            *slot = k;
        }
        Some(Self { x_min, inv_span, buckets })
    }

    #[inline(always)]
    fn start_index(&self, x: f32) -> usize {
        let bi = (((x - self.x_min) * self.inv_span) as isize).clamp(0, (KNOT_BUCKET_COUNT - 1) as isize) as usize;
        self.buckets[bi]
    }
}

struct PreparedPiecewise<'a> {
    pw: &'a PiecewiseLinearStretch,
    inv_span: f32,
    inv_scale: f32,
    slopes: SmallF32Table<16>,
    buckets: Option<KnotBucketIndex>,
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
        if !span.is_finite() || !inv_span.is_finite() || !inv_scale.is_finite() {
            return None;
        }
        let n_seg = pw.xp.len() - 1;
        let slopes = SmallF32Table::from_fn(n_seg, f32::NAN, |i| {
            let dx = pw.xp[i + 1] - pw.xp[i];
            if dx.is_finite() && dx > 0.0 { (pw.fp[i + 1] - pw.fp[i]) / dx } else { f32::NAN }
        });
        let buckets = (pw.xp.len() > 8).then(|| KnotBucketIndex::build(pw.xp.len(), |i| pw.xp[i])).flatten();
        Some(Self { pw, inv_span, inv_scale, slopes, buckets })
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
            let mut idx = self.buckets.as_ref().map_or(0, |b| b.start_index(scaled));
            while idx > 0 && scaled <= pw.xp[idx] { idx -= 1; }
            while idx < last - 1 && scaled > pw.xp[idx + 1] { idx += 1; }
            let i0 = idx;
            let i1 = i0 + 1;
            let slope = self.slopes.get(i0);
            if slope.is_finite() {
                pw.fp[i0] + (scaled - pw.xp[i0]) * slope
            } else {
                let dx = pw.xp[i1] - pw.xp[i0];
                if !dx.is_finite() || dx <= 0.0 { return f32::NAN; }
                pw.fp[i0] + (pw.fp[i1] - pw.fp[i0]) * ((scaled - pw.xp[i0]) / dx)
            }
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
                    Some(p) => apply_chunked8_in_place(vals, |s| stretch_chunk8(s, p), |v| p.apply(v)),
                    None => vals.fill(f32::NAN),
                }
            }
        }
        RgbEnhancement::CiraStretch => {
            for vals in [r, g, b] {
                apply_chunked8_in_place(vals, cira_chunk8, cira_stretch_pixel);
            }
        }
        RgbEnhancement::PiecewiseLinear(pw) => match PreparedPiecewise::prepare(pw) {
            Some(p) => for i in 0..n { r[i] = p.apply(r[i]); g[i] = p.apply(g[i]); b[i] = p.apply(b[i]); },
            None => { r.fill(f32::NAN); g.fill(f32::NAN); b.fill(f32::NAN); }
        },
    }
}

/// Pack already-normalized `[0.0, 1.0]` RGB planes into RGBA8 or RGB8 bytes, masking `NaN`s.
pub fn encode_unit_rgb_tile(r: &[f32], g: &[f32], b: &[f32], format: PixelFormat, out: &mut [u8]) {
    debug_assert_eq!(g.len(), r.len());
    debug_assert_eq!(b.len(), r.len());
    encode_rgb_chunked8(r, g, b, format, out, |s| *s, |s| *s, |s| *s, |v| v, |v| v, |v| v);
}

/// Apply an `RgbEnhancement`, mask `NaN`s, and pack into RGBA8 or RGB8 output bytes.
pub fn encode_rgb_tile(r: &[f32], g: &[f32], b: &[f32], enhancement: &RgbEnhancement, format: PixelFormat, out: &mut [u8]) {
    let n = r.len();
    debug_assert_eq!(g.len(), n);
    debug_assert_eq!(b.len(), n);
    match enhancement {
        RgbEnhancement::PerChannel { red, green, blue } => {
            if let (Some(pr), Some(pg), Some(pb)) = (PreparedStretch::prepare(*red), PreparedStretch::prepare(*green), PreparedStretch::prepare(*blue)) {
                encode_rgb_chunked8(
                    r, g, b, format, out,
                    |s| stretch_chunk8(s, pr), |s| stretch_chunk8(s, pg), |s| stretch_chunk8(s, pb),
                    |v| pr.apply(v), |v| pg.apply(v), |v| pb.apply(v),
                );
            } else {
                fill_rgb_invalid(format, out);
            }
        }
        RgbEnhancement::CiraStretch => {
            encode_rgb_chunked8(
                r, g, b, format, out,
                cira_chunk8, cira_chunk8, cira_chunk8,
                fast_cira_unit_branchless, fast_cira_unit_branchless, fast_cira_unit_branchless,
            );
        }
        RgbEnhancement::PiecewiseLinear(pw) => match PreparedPiecewise::prepare(pw) {
            Some(p) => pack_rgb_tile(n, format, out, |i| {
                let (tr, tg, tb) = (p.apply(r[i]), p.apply(g[i]), p.apply(b[i]));
                (tr.is_finite() & tg.is_finite() & tb.is_finite()).then_some([tr, tg, tb])
            }),
            None => fill_rgb_invalid(format, out),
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

struct PreparedColormap<'a> {
    stops: &'a [ColorStop],
    inv_dx: SmallF32Table<32>,
    buckets: Option<KnotBucketIndex>,
}

impl<'a> PreparedColormap<'a> {
    #[inline]
    fn prepare(cm: &'a Colormap) -> Self {
        let stops = &cm.stops;
        let n_seg = stops.len().saturating_sub(1);
        let inv_dx = SmallF32Table::from_fn(n_seg, 0.0, |i| {
            let dx = stops[i + 1].value - stops[i].value;
            if dx > 0.0 {
                let inv = 1.0 / dx;
                if inv.is_finite() { inv } else { 0.0 }
            } else {
                0.0
            }
        });
        let buckets = KnotBucketIndex::build(stops.len(), |i| stops[i].value);
        Self { stops, inv_dx, buckets }
    }

    #[inline]
    fn map_pixel(&self, v: f32) -> Option<[f32; 3]> {
        if !v.is_finite() { return None; }
        let stops = self.stops;
        let (first, last) = (&stops[0], &stops[stops.len() - 1]);
        if v <= first.value { return Some(first.rgb); }
        if v >= last.value { return Some(last.rgb); }
        let last_idx = stops.len() - 1;
        let mut i0 = self.buckets.as_ref().map_or(0, |b| b.start_index(v));
        while i0 > 0 && stops[i0].value > v { i0 -= 1; }
        while i0 < last_idx - 1 && stops[i0 + 1].value <= v { i0 += 1; }
        let i1 = i0 + 1;
        let (s0, s1) = (&stops[i0], &stops[i1]);
        if v <= s0.value { return Some(s0.rgb); }
        let dx = s1.value - s0.value;
        if dx <= 0.0 { return Some(s1.rgb); }
        let inv_dx = self.inv_dx.get(i0);
        let t = if inv_dx > 0.0 {
            ((v - s0.value) * inv_dx).clamp(0.0, 1.0)
        } else {
            ((v - s0.value) / dx).clamp(0.0, 1.0)
        };
        Some([
            s0.rgb[0] + (s1.rgb[0] - s0.rgb[0]) * t,
            s0.rgb[1] + (s1.rgb[1] - s0.rgb[1]) * t,
            s0.rgb[2] + (s1.rgb[2] - s0.rgb[2]) * t,
        ])
    }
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
        PreparedColormap::prepare(self).map_pixel(v)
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

    fn ref_stretch_f64(min: f32, max: f32, gamma: f32, v: f32) -> f32 {
        if !v.is_finite() || !min.is_finite() || !max.is_finite() || !gamma.is_finite() || gamma <= 0.0 {
            return f32::NAN;
        }
        let span = max - min;
        if !span.is_finite() || !(1.0 / span).is_finite() || !(1.0 / gamma).is_finite() {
            return f32::NAN;
        }
        let t = (((v as f64) - (min as f64)) / (span as f64)).clamp(0.0, 1.0);
        if (gamma - 1.0).abs() > 1e-6 {
            t.powf(1.0 / (gamma as f64)).clamp(0.0, 1.0) as f32
        } else {
            t as f32
        }
    }

    fn ref_cira_f64(refl_pct: f32) -> f32 {
        if !refl_pct.is_finite() {
            return f32::NAN;
        }
        let x = (refl_pct as f64) * 0.01;
        let min_r = CIRA_MIN_REFLECTANCE as f64;
        if x <= min_r {
            return 0.0;
        }
        let lr = min_r.log10();
        let denom = (1.0 - lr) * 0.75;
        ((x.log10() - lr) / denom).clamp(0.0, 1.0) as f32
    }

    #[test]
    fn fast_math_and_batch_encoders_match_f64_reference() {
        let gammas = [0.2f32, 0.5, 1.0, 1.5, 2.2, 2.5, 4.0];
        let specials = [
            f32::from_bits(1),
            1e-30,
            1e-10,
            0.0,
            -5.0,
            2.23,
            10.0,
            25.0,
            50.0,
            99.999,
            100.0,
            150.0,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ];

        for &gamma in &gammas {
            for (min, max) in [(0.0f32, 100.0f32), (100.0f32, 0.0f32), (-10.0f32, 90.0f32)] {
                let s = ChannelStretch::new(min, max, gamma);
                for &v in &specials {
                    let got = s.apply_pixel(v);
                    let exp = ref_stretch_f64(min, max, gamma, v);
                    assert_eq!(got.is_nan(), exp.is_nan(), "g={gamma} min={min} max={max} v={v}");
                    if got.is_finite() {
                        assert!(
                            (got - exp).abs() < 1e-5,
                            "g={gamma} min={min} max={max} v={v}: got={got} exp={exp}"
                        );
                    }
                }
            }
        }

        for &len in &[0usize, 1, 7, 8, 9, 15, 16, 17, 63, 257] {
            let make_plane = |offset: usize| -> Vec<f32> {
                (0..len)
                    .map(|i| {
                        let k = i + offset;
                        if k % 29 == 13 {
                            f32::NAN
                        } else if k % 31 == 17 {
                            f32::INFINITY
                        } else if k % 37 == 5 {
                            f32::from_bits(1)
                        } else {
                            ((k * 17) % 130) as f32 - 10.0
                        }
                    })
                    .collect()
            };
            let rv = make_plane(0);
            let gv = make_plane(7);
            let bv = make_plane(19);

            let sr = ChannelStretch::new(0.0, 100.0, 2.5);
            let sg = ChannelStretch::new(100.0, 0.0, 0.5);
            let sb = ChannelStretch::new(0.0, 100.0, 1.0);
            let per_ch = RgbEnhancement::PerChannel { red: sr, green: sg, blue: sb };
            let cira = RgbEnhancement::CiraStretch;
            let pw = PiecewiseLinearStretch::crefl_true_color();
            let pw_rgb = RgbEnhancement::PiecewiseLinear(pw.clone());

            for enh in [&per_ch, &cira, &pw_rgb] {
                let (mut ri, mut gi, mut bi) = (rv.clone(), gv.clone(), bv.clone());
                apply_enhancement_in_place(&mut ri, &mut gi, &mut bi, enh);
                for i in 0..len {
                    let (er, eg, eb) = match enh {
                        RgbEnhancement::PerChannel { red, green, blue } => {
                            (red.apply_pixel(rv[i]), green.apply_pixel(gv[i]), blue.apply_pixel(bv[i]))
                        }
                        RgbEnhancement::CiraStretch => {
                            (cira_stretch_pixel(rv[i]), cira_stretch_pixel(gv[i]), cira_stretch_pixel(bv[i]))
                        }
                        RgbEnhancement::PiecewiseLinear(p) => {
                            (p.apply_pixel(rv[i]), p.apply_pixel(gv[i]), p.apply_pixel(bv[i]))
                        }
                    };
                    assert_eq_f32_bits(ri[i], er);
                    assert_eq_f32_bits(gi[i], eg);
                    assert_eq_f32_bits(bi[i], eb);

                    if matches!(enh, RgbEnhancement::CiraStretch) && ri[i].is_finite() {
                        assert!((ri[i] - ref_cira_f64(rv[i])).abs() < 1e-5);
                    }
                }

                for fmt in [PixelFormat::Rgba8, PixelFormat::Rgb8 { nodata: 7 }] {
                    let mut out = vec![0xA5u8; len * fmt.bytes_per_pixel()];
                    let mut ref_out = vec![0x5Au8; len * fmt.bytes_per_pixel()];
                    encode_rgb_tile(&rv, &gv, &bv, enh, fmt, &mut out);
                    encode_unit_rgb_tile(&ri, &gi, &bi, fmt, &mut ref_out);
                    assert_eq!(out, ref_out, "len={len} fmt={fmt}");

                    // Verify PerChannel and CiraStretch stay within 1 LSB of exact f64 reference.
                    if matches!(enh, RgbEnhancement::PerChannel { .. } | RgbEnhancement::CiraStretch) {
                        let spp = fmt.samples_per_pixel();
                        for i in 0..len {
                            let valid = rv[i].is_finite() && gv[i].is_finite() && bv[i].is_finite();
                            let px = &out[i * spp..(i + 1) * spp];
                            if valid {
                                let (fr, fg, fb) = match enh {
                                    RgbEnhancement::PerChannel { red, green, blue } => (
                                        ref_stretch_f64(red.min, red.max, red.gamma, rv[i]),
                                        ref_stretch_f64(green.min, green.max, green.gamma, gv[i]),
                                        ref_stretch_f64(blue.min, blue.max, blue.gamma, bv[i]),
                                    ),
                                    RgbEnhancement::CiraStretch => (
                                        ref_cira_f64(rv[i]),
                                        ref_cira_f64(gv[i]),
                                        ref_cira_f64(bv[i]),
                                    ),
                                    _ => unreachable!(),
                                };
                                for (c, fv) in [fr, fg, fb].into_iter().enumerate() {
                                    let exp_u8 = quantize_unit_to_u8(fv);
                                    assert!(
                                        (px[c] as i16 - exp_u8 as i16).abs() <= 1,
                                        "len={len} i={i} c={c}: got={} exp={exp_u8}",
                                        px[c]
                                    );
                                }
                                if fmt == PixelFormat::Rgba8 {
                                    assert_eq!(px[3], 255);
                                }
                            } else if fmt == PixelFormat::Rgba8 {
                                assert_eq!(px, &[0, 0, 0, 0]);
                            } else {
                                assert_eq!(px, &[7, 7, 7]);
                            }
                        }
                    }
                }
            }

            // Scalar Linear (Gray8 / Rgba8 / Rgb8 / Float32) & Colormap batch checks.
            let cm = Colormap::from_segments(&[
                ColormapSegmentSpec { palette: "spectral".to_string(), min_value: 0.0, max_value: 50.0 },
                ColormapSegmentSpec { palette: "greys".to_string(), min_value: 50.0, max_value: 100.0 },
            ])
            .unwrap();
            for fmt in [PixelFormat::Gray8 { nodata: 9 }, PixelFormat::Rgba8, PixelFormat::Rgb8 { nodata: 5 }, PixelFormat::Float32] {
                let mut out = vec![0u8; len * fmt.bytes_per_pixel()];
                encode_scalar_tile(&rv, &ScalarEnhancement::Linear(sr), fmt, &mut out);
                if fmt == (PixelFormat::Gray8 { nodata: 9 }) {
                    for i in 0..len {
                        let exp = if rv[i].is_finite() { quantize_unit_to_u8(sr.apply_pixel(rv[i])) } else { 9 };
                        assert_eq!(out[i], exp);
                    }
                }
                if matches!(fmt, PixelFormat::Rgba8 | PixelFormat::Rgb8 { .. }) {
                    let mut cm_out = vec![0u8; len * fmt.bytes_per_pixel()];
                    encode_scalar_tile(&rv, &ScalarEnhancement::Colormap(cm.clone()), fmt, &mut cm_out);
                    let mut cm_ref = vec![0u8; len * fmt.bytes_per_pixel()];
                    pack_rgb_tile(len, fmt, &mut cm_ref, |i| cm.map_pixel(rv[i]));
                    assert_eq!(cm_out, cm_ref);
                }
            }
        }
    }
}
