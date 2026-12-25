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
