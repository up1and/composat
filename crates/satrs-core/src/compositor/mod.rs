use crate::band::BandId;
use crate::enhancer::{encode_rgb_tile, encode_rgb_tile_enhanced, PixelFormat};
use crate::error::{Result, SatrsError};
use crate::geo::TileAngles;
use crate::modifier::{rayleigh_correct_slice, sunz_correct_slice, RayleighBandSet};
use crate::recipe::{
    ChannelExpr, CompositeKind, CompositeRecipe, ModifierKind, TrueColorGreenSpec, TrueColorSpec,
};

/// Lightweight borrowed lookup of calibrated `f32` tile planes indexed by `BandId`.
#[derive(Clone, Debug, Default)]
pub struct BandTileMap<'a> {
    slots: [Option<&'a [f32]>; 16],
}

impl<'a> BandTileMap<'a> {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn insert(&mut self, band: BandId, data: &'a [f32]) {
        self.slots[(band.number() as usize) - 1] = Some(data);
    }

    #[inline]
    pub fn get(&self, band: BandId) -> Result<&'a [f32]> {
        self.slots[(band.number() as usize) - 1].ok_or(SatrsError::BandNotFound(band))
    }
}

/// Optional per-tile runtime context required by angle-aware modifiers and spatial sharpening.
#[derive(Copy, Clone, Debug, Default)]
pub struct CompositeContext<'a> {
    pub tile_width: usize,
    pub tile_height: usize,
    pub angles: Option<&'a TileAngles>,
    pub rayleigh: Option<&'a RayleighBandSet>,
    pub enable_sharpen: bool,
}

/// Evaluate a parsed `ChannelExpr` across one tile into `out`.
/// `NaN` values propagate naturally through IEEE-754 arithmetic.
pub fn eval_channel_expr(
    expr: &ChannelExpr,
    bands: &BandTileMap<'_>,
    out: &mut [f32],
) -> Result<()> {
    let n = out.len();
    match expr {
        ChannelExpr::Band(b) => {
            let src = bands.get(*b)?;
            if src.len() != n {
                return Err(SatrsError::Resample(format!(
                    "band {b} tile length {} != output length {n}",
                    src.len()
                )));
            }
            out.copy_from_slice(src);
        }
        ChannelExpr::Difference(a, b) => {
            let sa = bands.get(*a)?;
            let sb = bands.get(*b)?;
            if sa.len() != n || sb.len() != n {
                return Err(SatrsError::Resample(format!(
                    "difference {a}-{b} tile length mismatch (expected {n})"
                )));
            }
            for i in 0..n {
                out[i] = sa[i] - sb[i];
            }
        }
        ChannelExpr::Linear(terms) => {
            out.fill(0.0);
            for &(w, b) in terms {
                let src = bands.get(b)?;
                if src.len() != n {
                    return Err(SatrsError::Resample(format!(
                        "band {b} tile length {} != output length {n}",
                        src.len()
                    )));
                }
                for i in 0..n {
                    out[i] += w * src[i];
                }
            }
        }
    }
    Ok(())
}

/// Reusable per-worker scratch buffers for composite evaluation.
#[derive(Clone, Debug, Default)]
pub struct CompositeScratch {
    pub r: Vec<f32>,
    pub g: Vec<f32>,
    pub b: Vec<f32>,
    pub aux_red_sunz: Vec<f32>,
    pub aux_nir: Vec<f32>,
    pub b03_low: Vec<f32>,
}

impl CompositeScratch {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn resize(&mut self, pixel_count: usize) {
        self.r.resize(pixel_count, 0.0);
        self.g.resize(pixel_count, 0.0);
        self.b.resize(pixel_count, 0.0);
    }

    fn resize_true_color(&mut self, pixel_count: usize) {
        self.resize(pixel_count);
        self.aux_red_sunz.resize(pixel_count, 0.0);
        self.aux_nir.resize(pixel_count, 0.0);
    }
}

/// Evaluate a validated `CompositeRecipe` over one tile without angle/Rayleigh context.
pub fn evaluate_composite_tile(
    recipe: &CompositeRecipe,
    bands: &BandTileMap<'_>,
    format: PixelFormat,
    scratch: &mut CompositeScratch,
    out_bytes: &mut [u8],
) -> Result<()> {
    evaluate_composite_tile_with_context(
        recipe,
        bands,
        CompositeContext::default(),
        format,
        scratch,
        out_bytes,
    )
}

/// Evaluate a validated `CompositeRecipe` over one tile with optional viewing angles,
/// Rayleigh scattering sources, and 500 m ratio-sharpening control.
pub fn evaluate_composite_tile_with_context(
    recipe: &CompositeRecipe,
    bands: &BandTileMap<'_>,
    ctx: CompositeContext<'_>,
    format: PixelFormat,
    scratch: &mut CompositeScratch,
    out_bytes: &mut [u8],
) -> Result<()> {
    let spp = format.samples_per_pixel();
    if out_bytes.len() % spp != 0 {
        return Err(SatrsError::Resample(format!(
            "output byte slice length {} not divisible by samples_per_pixel {spp}",
            out_bytes.len()
        )));
    }
    let pixel_count = out_bytes.len() / spp;

    match &recipe.kind {
        CompositeKind::RgbDiff { red, green, blue } => {
            scratch.resize(pixel_count);
            eval_channel_expr(&red.expr, bands, &mut scratch.r[..pixel_count])?;
            eval_channel_expr(&green.expr, bands, &mut scratch.g[..pixel_count])?;
            eval_channel_expr(&blue.expr, bands, &mut scratch.b[..pixel_count])?;
            encode_rgb_tile(
                &scratch.r[..pixel_count],
                &scratch.g[..pixel_count],
                &scratch.b[..pixel_count],
                red.stretch,
                green.stretch,
                blue.stretch,
                format,
                out_bytes,
            );
        }
        CompositeKind::SingleBand { channel } => {
            scratch.resize(pixel_count);
            eval_channel_expr(&channel.expr, bands, &mut scratch.r[..pixel_count])?;
            encode_rgb_tile(
                &scratch.r[..pixel_count],
                &scratch.r[..pixel_count],
                &scratch.r[..pixel_count],
                channel.stretch,
                channel.stretch,
                channel.stretch,
                format,
                out_bytes,
            );
        }
        CompositeKind::TrueColor(spec) => {
            eval_true_color_tile(spec, bands, ctx, pixel_count, format, scratch, out_bytes)?;
        }
    }
    Ok(())
}

#[inline]
fn has_mod(mods: &[ModifierKind], target: ModifierKind) -> bool {
    mods.iter().any(|&m| m == target)
}

fn require_angles<'a>(ctx: CompositeContext<'a>, pixel_count: usize) -> Result<&'a TileAngles> {
    let angles = ctx.angles.ok_or_else(|| {
        SatrsError::Modifier(
            "true_color modifiers require per-tile observation angles in CompositeContext"
                .to_string(),
        )
    })?;
    if angles.sun_zenith.len() != pixel_count
        || angles.sat_zenith.len() != pixel_count
        || angles.relative_azimuth.len() != pixel_count
    {
        return Err(SatrsError::Modifier(format!(
            "TileAngles length {} != tile pixel count {pixel_count}",
            angles.sun_zenith.len()
        )));
    }
    Ok(angles)
}

fn require_band_plane<'a>(bands: &BandTileMap<'a>, band: BandId, n: usize) -> Result<&'a [f32]> {
    let src = bands.get(band)?;
    if src.len() != n {
        return Err(SatrsError::Resample(format!(
            "band {band} tile length {} != output length {n}",
            src.len()
        )));
    }
    Ok(src)
}

fn eval_true_color_tile(
    spec: &TrueColorSpec,
    bands: &BandTileMap<'_>,
    ctx: CompositeContext<'_>,
    pixel_count: usize,
    format: PixelFormat,
    scratch: &mut CompositeScratch,
    out_bytes: &mut [u8],
) -> Result<()> {
    scratch.resize_true_color(pixel_count);

    let needs_angles = !spec.red.modifiers.is_empty()
        || !spec.blue.modifiers.is_empty()
        || match &spec.green {
            TrueColorGreenSpec::Single(ch) => !ch.modifiers.is_empty(),
            TrueColorGreenSpec::HybridGreen { modifiers, .. } => !modifiers.is_empty(),
        };
    let angles = if needs_angles {
        Some(require_angles(ctx, pixel_count)?)
    } else {
        ctx.angles
    };

    // 1. Red channel SunZ -> aux_red_sunz (used both as red base and for Rayleigh cloud attenuation).
    let raw_r = require_band_plane(bands, spec.red.band, pixel_count)?;
    if has_mod(&spec.red.modifiers, ModifierKind::SunzCorrected) {
        let ang = angles.expect("validated above");
        sunz_correct_slice(
            raw_r,
            &ang.sun_zenith[..pixel_count],
            spec.sunz,
            &mut scratch.aux_red_sunz[..pixel_count],
        );
    } else {
        scratch.aux_red_sunz[..pixel_count].copy_from_slice(raw_r);
    }

    // 2. Red channel Rayleigh subtraction -> scratch.r.
    if has_mod(&spec.red.modifiers, ModifierKind::RayleighCorrected) {
        let ang = angles.expect("validated above");
        let ray_set = ctx.rayleigh.ok_or_else(|| {
            SatrsError::Modifier(format!(
                "missing RayleighBandSet for red band {}",
                spec.red.band
            ))
        })?;
        let ray_src = ray_set.get(spec.red.band).ok_or_else(|| {
            SatrsError::Modifier(format!(
                "missing Rayleigh LUT/source for red band {}",
                spec.red.band
            ))
        })?;
        rayleigh_correct_slice(
            &scratch.aux_red_sunz[..pixel_count],
            Some(&scratch.aux_red_sunz[..pixel_count]),
            ang,
            ray_src,
            spec.rayleigh,
            &mut scratch.r[..pixel_count],
        );
    } else {
        scratch.r[..pixel_count].copy_from_slice(&scratch.aux_red_sunz[..pixel_count]);
    }

    // 3. Blue channel SunZ + Rayleigh -> scratch.b.
    let raw_b = require_band_plane(bands, spec.blue.band, pixel_count)?;
    if has_mod(&spec.blue.modifiers, ModifierKind::SunzCorrected) {
        let ang = angles.expect("validated above");
        sunz_correct_slice(
            raw_b,
            &ang.sun_zenith[..pixel_count],
            spec.sunz,
            &mut scratch.aux_nir[..pixel_count],
        );
    } else {
        scratch.aux_nir[..pixel_count].copy_from_slice(raw_b);
    }
    if has_mod(&spec.blue.modifiers, ModifierKind::RayleighCorrected) {
        let ang = angles.expect("validated above");
        let ray_set = ctx.rayleigh.ok_or_else(|| {
            SatrsError::Modifier(format!(
                "missing RayleighBandSet for blue band {}",
                spec.blue.band
            ))
        })?;
        let ray_src = ray_set.get(spec.blue.band).ok_or_else(|| {
            SatrsError::Modifier(format!(
                "missing Rayleigh LUT/source for blue band {}",
                spec.blue.band
            ))
        })?;
        rayleigh_correct_slice(
            &scratch.aux_nir[..pixel_count],
            Some(&scratch.aux_red_sunz[..pixel_count]),
            ang,
            ray_src,
            spec.rayleigh,
            &mut scratch.b[..pixel_count],
        );
    } else {
        scratch.b[..pixel_count].copy_from_slice(&scratch.aux_nir[..pixel_count]);
    }

    // 4. Green channel (single band or HybridGreen with SunZ-only NIR).
    match &spec.green {
        TrueColorGreenSpec::Single(ch) => {
            let raw_g = require_band_plane(bands, ch.band, pixel_count)?;
            if has_mod(&ch.modifiers, ModifierKind::SunzCorrected) {
                let ang = angles.expect("validated above");
                sunz_correct_slice(
                    raw_g,
                    &ang.sun_zenith[..pixel_count],
                    spec.sunz,
                    &mut scratch.aux_nir[..pixel_count],
                );
            } else {
                scratch.aux_nir[..pixel_count].copy_from_slice(raw_g);
            }
            if has_mod(&ch.modifiers, ModifierKind::RayleighCorrected) {
                let ang = angles.expect("validated above");
                let ray_set = ctx.rayleigh.ok_or_else(|| {
                    SatrsError::Modifier(format!(
                        "missing RayleighBandSet for green band {}",
                        ch.band
                    ))
                })?;
                let ray_src = ray_set.get(ch.band).ok_or_else(|| {
                    SatrsError::Modifier(format!(
                        "missing Rayleigh LUT/source for green band {}",
                        ch.band
                    ))
                })?;
                rayleigh_correct_slice(
                    &scratch.aux_nir[..pixel_count],
                    Some(&scratch.aux_red_sunz[..pixel_count]),
                    ang,
                    ray_src,
                    spec.rayleigh,
                    &mut scratch.g[..pixel_count],
                );
            } else {
                scratch.g[..pixel_count].copy_from_slice(&scratch.aux_nir[..pixel_count]);
            }
        }
        TrueColorGreenSpec::HybridGreen {
            base,
            nir,
            fraction,
            modifiers,
        } => {
            let raw_base = require_band_plane(bands, *base, pixel_count)?;
            if has_mod(modifiers, ModifierKind::SunzCorrected) {
                let ang = angles.expect("validated above");
                sunz_correct_slice(
                    raw_base,
                    &ang.sun_zenith[..pixel_count],
                    spec.sunz,
                    &mut scratch.aux_nir[..pixel_count],
                );
            } else {
                scratch.aux_nir[..pixel_count].copy_from_slice(raw_base);
            }
            if has_mod(modifiers, ModifierKind::RayleighCorrected) {
                let ang = angles.expect("validated above");
                let ray_set = ctx.rayleigh.ok_or_else(|| {
                    SatrsError::Modifier(format!(
                        "missing RayleighBandSet for green base band {base}"
                    ))
                })?;
                let ray_src = ray_set.get(*base).ok_or_else(|| {
                    SatrsError::Modifier(format!(
                        "missing Rayleigh LUT/source for green base band {base}"
                    ))
                })?;
                rayleigh_correct_slice(
                    &scratch.aux_nir[..pixel_count],
                    Some(&scratch.aux_red_sunz[..pixel_count]),
                    ang,
                    ray_src,
                    spec.rayleigh,
                    &mut scratch.g[..pixel_count],
                );
            } else {
                scratch.g[..pixel_count].copy_from_slice(&scratch.aux_nir[..pixel_count]);
            }

            // NIR receives SunZ correction only (no Rayleigh scattering at 0.86 um).
            let raw_nir = require_band_plane(bands, *nir, pixel_count)?;
            if has_mod(modifiers, ModifierKind::SunzCorrected) {
                let ang = angles.expect("validated above");
                sunz_correct_slice(
                    raw_nir,
                    &ang.sun_zenith[..pixel_count],
                    spec.sunz,
                    &mut scratch.aux_nir[..pixel_count],
                );
            } else {
                scratch.aux_nir[..pixel_count].copy_from_slice(raw_nir);
            }

            let one_minus_f = 1.0 - *fraction;
            let f = *fraction;
            for i in 0..pixel_count {
                scratch.g[i] = one_minus_f * scratch.g[i] + f * scratch.aux_nir[i];
            }
        }
    }

    // 5. Optional 500 m RatioSharpenedRGB using 2x2 box-mean of high-res band (default B03).
    if ctx.enable_sharpen && spec.sharpen.enabled {
        let tw = ctx.tile_width;
        let th = ctx.tile_height;
        if tw == 0 || th == 0 || tw * th != pixel_count {
            return Err(SatrsError::Resample(format!(
                "RatioSharpenedRGB tile dims {tw}x{th} do not match pixel count {pixel_count}"
            )));
        }
        let guide: &[f32] = if spec.sharpen.high_res_band == spec.red.band {
            &scratch.r[..pixel_count]
        } else {
            require_band_plane(bands, spec.sharpen.high_res_band, pixel_count)?
        };

        let lw = tw.div_ceil(2);
        let lh = th.div_ceil(2);
        scratch.b03_low.resize(lw * lh, f32::NAN);

        for ly_lo in 0..lh {
            let y0 = ly_lo * 2;
            let y1 = (y0 + 2).min(th);
            for lx_lo in 0..lw {
                let x0 = lx_lo * 2;
                let x1 = (x0 + 2).min(tw);
                let mut sum = 0.0f32;
                let mut count = 0u32;
                for y in y0..y1 {
                    let row = y * tw;
                    for x in x0..x1 {
                        let v = guide[row + x];
                        if v.is_finite() {
                            sum += v;
                            count += 1;
                        }
                    }
                }
                scratch.b03_low[ly_lo * lw + lx_lo] = if count > 0 {
                    sum / (count as f32)
                } else {
                    f32::NAN
                };
            }
        }

        let min_low = spec.sharpen.min_low_res_refl;
        let min_ratio = spec.sharpen.min_ratio;
        let max_ratio = spec.sharpen.max_ratio;
        for ly in 0..th {
            let row = ly * tw;
            let lo_row = (ly / 2) * lw;
            for lx in 0..tw {
                let idx = row + lx;
                let r_hi = guide[idx];
                let r_lo = scratch.b03_low[lo_row + (lx / 2)];
                if r_hi.is_finite() && r_lo.is_finite() && r_lo > min_low && r_hi > 0.0 {
                    let ratio = (r_hi / r_lo).clamp(min_ratio, max_ratio);
                    scratch.g[idx] *= ratio;
                    scratch.b[idx] *= ratio;
                }
            }
        }
    }

    encode_rgb_tile_enhanced(
        &scratch.r[..pixel_count],
        &scratch.g[..pixel_count],
        &scratch.b[..pixel_count],
        &spec.enhancement,
        format,
        out_bytes,
    );
    Ok(())
}
