pub mod background;

pub use background::NightBackground;

use crate::band::BandKey;
use crate::enhancer::{
    apply_enhancement_in_place, encode_colorized_tile, encode_rgb_tile, encode_rgb_tile_enhanced,
    encode_single_band_tile, encode_unit_rgb_tile, PixelFormat,
};
use crate::error::{Result, ComposatError};
use crate::geo::{AreaDefinition, TileAngles};
use crate::modifier::{
    nir_reflectance_slice, rayleigh_correct_slice, sunz_correct_pixel, sunz_correct_slice,
    sunz_reduce_in_place, RayleighBandSet, SunZenithConfig, SunZenithReducerConfig,
};
use crate::recipe::{
    ChannelExpr, ChannelSpec, CompositeKind, CompositeRecipe, DayNightSpec, GeoColorNightSpec,
    ModifierKind, NightIrAlphaSpec, NightLayerSpec, TrueColorGreenSpec, TrueColorSpec,
};

/// Lightweight borrowed lookup of calibrated `f32` tile planes keyed by `BandKey`.
/// Composite recipes typically reference 1–8 bands, so linear scan stays in L1 cache.
#[derive(Clone, Debug, Default)]
pub struct BandTileMap<'a> {
    entries: Vec<(BandKey, &'a [f32])>,
}

impl<'a> BandTileMap<'a> {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    pub fn insert(&mut self, band: BandKey, data: &'a [f32]) {
        if let Some((_, existing)) = self.entries.iter_mut().find(|(k, _)| k == &band) {
            *existing = data;
        } else {
            self.entries.push((band, data));
        }
    }

    #[inline]
    pub fn get(&self, band: &BandKey) -> Result<&'a [f32]> {
        self.entries
            .iter()
            .find(|(k, _)| k == band)
            .map(|(_, data)| *data)
            .ok_or_else(|| ComposatError::BandNotFound(band.clone()))
    }
}

/// Optional per-tile runtime context required by angle-aware modifiers, spatial sharpening,
/// and nighttime background compositing.
#[derive(Copy, Clone, Debug)]
pub struct CompositeContext<'a> {
    pub tile_width: usize,
    pub tile_height: usize,
    pub angles: Option<&'a TileAngles>,
    pub rayleigh: Option<&'a RayleighBandSet>,
    pub enable_sharpen: bool,
    pub target_area: Option<&'a AreaDefinition>,
    pub tile_origin: (usize, usize),
    pub night_background: Option<&'a NightBackground>,
    /// Central wavelength (microns) of the 3.9 um NIR band (typically B07 ~ 3.83–3.89 um).
    pub nir_wavelength_um: f64,
}

impl Default for CompositeContext<'_> {
    fn default() -> Self {
        Self {
            tile_width: 0,
            tile_height: 0,
            angles: None,
            rayleigh: None,
            enable_sharpen: false,
            target_area: None,
            tile_origin: (0, 0),
            night_background: None,
            nir_wavelength_um: 3.885,
        }
    }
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
            let src = bands.get(b)?;
            if src.len() != n {
                return Err(ComposatError::Resample(format!(
                    "band {b} tile length {} != output length {n}",
                    src.len()
                )));
            }
            out.copy_from_slice(src);
        }
        ChannelExpr::Difference(a, b) => {
            let sa = bands.get(a)?;
            let sb = bands.get(b)?;
            if sa.len() != n || sb.len() != n {
                return Err(ComposatError::Resample(format!(
                    "difference {a}-{b} tile length mismatch (expected {n})"
                )));
            }
            for i in 0..n {
                out[i] = sa[i] - sb[i];
            }
        }
        ChannelExpr::Linear(terms) => {
            out.fill(0.0);
            for (w, b) in terms {
                let src = bands.get(b)?;
                if src.len() != n {
                    return Err(ComposatError::Resample(format!(
                        "band {b} tile length {} != output length {n}",
                        src.len()
                    )));
                }
                for i in 0..n {
                    out[i] += *w * src[i];
                }
            }
        }
        ChannelExpr::NirReflectance { .. } => {
            return Err(ComposatError::Modifier(
                "nir_reflectance channel expression requires CompositeContext angles".to_string(),
            ));
        }
    }
    Ok(())
}

fn eval_channel_expr_with_context(
    expr: &ChannelExpr,
    bands: &BandTileMap<'_>,
    ctx: CompositeContext<'_>,
    out: &mut [f32],
) -> Result<()> {
    let n = out.len();
    match expr {
        ChannelExpr::NirReflectance {
            nir_band,
            thermal_band,
            co2_band,
            config,
        } => {
            let angles = require_angles(ctx, n)?;
            let tb_nir = require_band_plane(bands, nir_band, n)?;
            let tb_th = require_band_plane(bands, thermal_band, n)?;
            let tb_co2 = match co2_band {
                Some(b) => Some(require_band_plane(bands, b, n)?),
                None => None,
            };
            nir_reflectance_slice(
                tb_nir,
                tb_th,
                tb_co2,
                &angles.sun_zenith[..n],
                ctx.nir_wavelength_um,
                *config,
                out,
            );
            Ok(())
        }
        other => eval_channel_expr(other, bands, out),
    }
}

fn eval_channel_spec_with_context(
    ch: &ChannelSpec,
    bands: &BandTileMap<'_>,
    ctx: CompositeContext<'_>,
    out: &mut [f32],
) -> Result<()> {
    eval_channel_expr_with_context(&ch.expr, bands, ctx, out)?;
    if !ch.modifiers.is_empty() {
        let n = out.len();
        let angles = require_angles(ctx, n)?;
        let sunz_cfg = SunZenithConfig::default();
        let red_cfg = SunZenithReducerConfig::default();
        for &m in &ch.modifiers {
            match m {
                ModifierKind::SunzCorrected => {
                    for i in 0..n {
                        out[i] = sunz_correct_pixel(out[i], angles.sun_zenith[i], sunz_cfg);
                    }
                }
                ModifierKind::SunzReduced => {
                    sunz_reduce_in_place(out, &angles.sun_zenith[..n], red_cfg);
                }
                ModifierKind::RayleighCorrected => {
                    return Err(ComposatError::Modifier(
                        "rayleigh_corrected is only supported inside true_color / day_night recipes"
                            .to_string(),
                    ));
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
    pub aux_ndvi_red: Vec<f32>,
    pub guide_low: Vec<f32>,
    pub night_r: Vec<f32>,
    pub night_g: Vec<f32>,
    pub night_b: Vec<f32>,
    pub night_aux: Vec<f32>,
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

    fn resize_day_night(&mut self, pixel_count: usize) {
        self.resize_true_color(pixel_count);
        self.night_r.resize(pixel_count, 0.0);
        self.night_g.resize(pixel_count, 0.0);
        self.night_b.resize(pixel_count, 0.0);
        self.night_aux.resize(pixel_count, 0.0);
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
/// Rayleigh scattering sources, 500 m ratio-sharpening control, and nighttime background.
pub fn evaluate_composite_tile_with_context(
    recipe: &CompositeRecipe,
    bands: &BandTileMap<'_>,
    ctx: CompositeContext<'_>,
    format: PixelFormat,
    scratch: &mut CompositeScratch,
    out_bytes: &mut [u8],
) -> Result<()> {
    if format.is_single_band() && !recipe.is_single_band() {
        return Err(ComposatError::Recipe(format!(
            "composite '{}' is multi-band and cannot be encoded as single-band {:?}",
            recipe.name, format
        )));
    }
    let bpp = format.bytes_per_pixel();
    if out_bytes.len() % bpp != 0 {
        return Err(ComposatError::Resample(format!(
            "output byte slice length {} not divisible by bytes_per_pixel {bpp}",
            out_bytes.len()
        )));
    }
    let pixel_count = out_bytes.len() / bpp;

    match &recipe.kind {
        CompositeKind::RgbDiff { red, green, blue } => {
            scratch.resize(pixel_count);
            eval_channel_spec_with_context(red, bands, ctx, &mut scratch.r[..pixel_count])?;
            eval_channel_spec_with_context(green, bands, ctx, &mut scratch.g[..pixel_count])?;
            eval_channel_spec_with_context(blue, bands, ctx, &mut scratch.b[..pixel_count])?;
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
            eval_channel_spec_with_context(channel, bands, ctx, &mut scratch.r[..pixel_count])?;
            encode_single_band_tile(
                &scratch.r[..pixel_count],
                channel.stretch,
                format,
                out_bytes,
            );
        }
        CompositeKind::ColorizedBand { expr, colormap } => {
            scratch.resize(pixel_count);
            eval_channel_expr_with_context(expr, bands, ctx, &mut scratch.r[..pixel_count])?;
            encode_colorized_tile(&scratch.r[..pixel_count], colormap, format, out_bytes);
        }
        CompositeKind::TrueColor(spec) => {
            eval_true_color_planes(spec, bands, ctx, pixel_count, scratch)?;
            encode_rgb_tile_enhanced(
                &scratch.r[..pixel_count],
                &scratch.g[..pixel_count],
                &scratch.b[..pixel_count],
                &spec.enhancement,
                format,
                out_bytes,
            );
        }
        CompositeKind::DayNight(spec) => {
            eval_day_night_tile(spec, bands, ctx, pixel_count, format, scratch, out_bytes)?;
        }
    }
    Ok(())
}

#[inline]
fn has_mod(mods: &[ModifierKind], target: ModifierKind) -> bool {
    mods.iter().any(|&m| m == target)
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum GuideChannel {
    Red,
    Green,
    Blue,
    External,
}

fn require_angles<'a>(ctx: CompositeContext<'a>, pixel_count: usize) -> Result<&'a TileAngles> {
    let angles = ctx.angles.ok_or_else(|| {
        ComposatError::Modifier(
            "modifiers and day/night composites require per-tile observation angles in CompositeContext"
                .to_string(),
        )
    })?;
    if angles.sun_zenith.len() != pixel_count
        || angles.sat_zenith.len() != pixel_count
        || angles.relative_azimuth.len() != pixel_count
    {
        return Err(ComposatError::Modifier(format!(
            "TileAngles length {} != tile pixel count {pixel_count}",
            angles.sun_zenith.len()
        )));
    }
    Ok(angles)
}

fn require_band_plane<'a>(bands: &BandTileMap<'a>, band: &BandKey, n: usize) -> Result<&'a [f32]> {
    let src = bands.get(band)?;
    if src.len() != n {
        return Err(ComposatError::Resample(format!(
            "band {band} tile length {} != output length {n}",
            src.len()
        )));
    }
    Ok(src)
}

#[allow(clippy::too_many_arguments)]
fn apply_solar_modifiers(
    raw: &[f32],
    band: &BandKey,
    modifiers: &[ModifierKind],
    spec: &TrueColorSpec,
    angles: Option<&TileAngles>,
    rayleigh: Option<&RayleighBandSet>,
    red_sunz_ref: Option<&[f32]>,
    tmp: &mut [f32],
    out: &mut [f32],
) -> Result<()> {
    let n = out.len();
    if has_mod(modifiers, ModifierKind::SunzCorrected) {
        let ang = angles.expect("validated above");
        sunz_correct_slice(raw, &ang.sun_zenith[..n], spec.sunz, tmp);
    } else {
        tmp.copy_from_slice(raw);
    }

    if has_mod(modifiers, ModifierKind::RayleighCorrected) {
        let ang = angles.expect("validated above");
        let ray_set = rayleigh.ok_or_else(|| {
            ComposatError::Modifier(format!("missing RayleighBandSet for band {band}"))
        })?;
        let ray_src = ray_set.get(band).ok_or_else(|| {
            ComposatError::Modifier(format!("missing Rayleigh LUT/source for band {band}"))
        })?;
        rayleigh_correct_slice(tmp, red_sunz_ref, ang, ray_src, spec.rayleigh, out);
    } else {
        out.copy_from_slice(tmp);
    }

    if has_mod(modifiers, ModifierKind::SunzReduced) {
        let ang = angles.expect("validated above");
        sunz_reduce_in_place(out, &ang.sun_zenith[..n], spec.sunz_reducer);
    }
    Ok(())
}

fn eval_true_color_planes(
    spec: &TrueColorSpec,
    bands: &BandTileMap<'_>,
    ctx: CompositeContext<'_>,
    pixel_count: usize,
    scratch: &mut CompositeScratch,
) -> Result<()> {
    scratch.resize_true_color(pixel_count);

    let needs_angles = !spec.red.modifiers.is_empty()
        || !spec.blue.modifiers.is_empty()
        || match &spec.green {
            TrueColorGreenSpec::Single(ch) => !ch.modifiers.is_empty(),
            TrueColorGreenSpec::HybridGreen { modifiers, .. }
            | TrueColorGreenSpec::NdviHybridGreen { modifiers, .. }
            | TrueColorGreenSpec::SyntheticGreen { modifiers, .. } => !modifiers.is_empty(),
        };
    let angles = if needs_angles {
        Some(require_angles(ctx, pixel_count)?)
    } else {
        ctx.angles
    };

    // 1. Red channel: SunZ -> aux_red_sunz (kept un-reduced for Rayleigh cloud attenuation).
    let raw_r = require_band_plane(bands, &spec.red.band, pixel_count)?;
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
    if has_mod(&spec.red.modifiers, ModifierKind::RayleighCorrected) {
        let ang = angles.expect("validated above");
        let ray_set = ctx.rayleigh.ok_or_else(|| {
            ComposatError::Modifier(format!(
                "missing RayleighBandSet for red band {}",
                spec.red.band
            ))
        })?;
        let ray_src = ray_set.get(&spec.red.band).ok_or_else(|| {
            ComposatError::Modifier(format!(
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
    if has_mod(&spec.red.modifiers, ModifierKind::SunzReduced) {
        let ang = angles.expect("validated above");
        sunz_reduce_in_place(
            &mut scratch.r[..pixel_count],
            &ang.sun_zenith[..pixel_count],
            spec.sunz_reducer,
        );
    }

    // 2. Blue channel: SunZ -> Rayleigh (attenuated by aux_red_sunz) -> optional SunZ reduce.
    let raw_b = require_band_plane(bands, &spec.blue.band, pixel_count)?;
    apply_solar_modifiers(
        raw_b,
        &spec.blue.band,
        &spec.blue.modifiers,
        spec,
        angles,
        ctx.rayleigh,
        Some(&scratch.aux_red_sunz[..pixel_count]),
        &mut scratch.aux_nir[..pixel_count],
        &mut scratch.b[..pixel_count],
    )?;

    // 3. Green channel (Single, HybridGreen, NdviHybridGreen, or SyntheticGreen).
    match &spec.green {
        TrueColorGreenSpec::Single(ch) => {
            let raw_g = require_band_plane(bands, &ch.band, pixel_count)?;
            apply_solar_modifiers(
                raw_g,
                &ch.band,
                &ch.modifiers,
                spec,
                angles,
                ctx.rayleigh,
                Some(&scratch.aux_red_sunz[..pixel_count]),
                &mut scratch.aux_nir[..pixel_count],
                &mut scratch.g[..pixel_count],
            )?;
        }
        TrueColorGreenSpec::HybridGreen {
            base,
            nir,
            fraction,
            modifiers,
        } => {
            let raw_base = require_band_plane(bands, base, pixel_count)?;
            apply_solar_modifiers(
                raw_base,
                base,
                modifiers,
                spec,
                angles,
                ctx.rayleigh,
                Some(&scratch.aux_red_sunz[..pixel_count]),
                &mut scratch.aux_nir[..pixel_count],
                &mut scratch.g[..pixel_count],
            )?;

            // NIR receives SunZ correction (and optional SunZ reduction), no Rayleigh scattering.
            let raw_nir = require_band_plane(bands, nir, pixel_count)?;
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
            if has_mod(modifiers, ModifierKind::SunzReduced) {
                let ang = angles.expect("validated above");
                sunz_reduce_in_place(
                    &mut scratch.aux_nir[..pixel_count],
                    &ang.sun_zenith[..pixel_count],
                    spec.sunz_reducer,
                );
            }

            let one_minus_f = 1.0 - *fraction;
            let f = *fraction;
            for i in 0..pixel_count {
                scratch.g[i] = one_minus_f * scratch.g[i] + f * scratch.aux_nir[i];
            }
        }
        TrueColorGreenSpec::NdviHybridGreen {
            base,
            red,
            nir,
            ndvi_min,
            ndvi_max,
            limits,
            strength,
            modifiers,
        } => {
            let raw_base = require_band_plane(bands, base, pixel_count)?;
            apply_solar_modifiers(
                raw_base,
                base,
                modifiers,
                spec,
                angles,
                ctx.rayleigh,
                Some(&scratch.aux_red_sunz[..pixel_count]),
                &mut scratch.aux_nir[..pixel_count],
                &mut scratch.g[..pixel_count],
            )?;

            let raw_nir = require_band_plane(bands, nir, pixel_count)?;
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
            if has_mod(modifiers, ModifierKind::SunzReduced) {
                let ang = angles.expect("validated above");
                sunz_reduce_in_place(
                    &mut scratch.aux_nir[..pixel_count],
                    &ang.sun_zenith[..pixel_count],
                    spec.sunz_reducer,
                );
            }

            // Reuse corrected red plane when `red == spec.red.band`, otherwise compute separately.
            let red_plane: &[f32] = if red == &spec.red.band {
                &scratch.r[..pixel_count]
            } else {
                let raw_ndvi_red = require_band_plane(bands, red, pixel_count)?;
                scratch.aux_ndvi_red.resize(pixel_count, 0.0);
                // Reuse `guide_low` temporarily as staging buffer.
                scratch.guide_low.resize(pixel_count, 0.0);
                apply_solar_modifiers(
                    raw_ndvi_red,
                    red,
                    modifiers,
                    spec,
                    angles,
                    ctx.rayleigh,
                    Some(&scratch.aux_red_sunz[..pixel_count]),
                    &mut scratch.guide_low[..pixel_count],
                    &mut scratch.aux_ndvi_red[..pixel_count],
                )?;
                &scratch.aux_ndvi_red[..pixel_count]
            };

            let inv_ndvi_span = 1.0 / (*ndvi_max - *ndvi_min);
            let lim0 = limits[0];
            let lim_span = limits[1] - limits[0];
            let use_strength = (*strength - 1.0).abs() > 1e-6;
            let s = *strength;

            for i in 0..pixel_count {
                let gb = scratch.g[i];
                let rv = red_plane[i];
                let nv = scratch.aux_nir[i];
                if !gb.is_finite() || !rv.is_finite() || !nv.is_finite() {
                    scratch.g[i] = f32::NAN;
                    continue;
                }
                let denom = nv + rv;
                let ndvi = if denom.abs() <= 1e-7 {
                    *ndvi_min
                } else {
                    ((nv - rv) / denom).clamp(*ndvi_min, *ndvi_max)
                };
                let mut u = ((ndvi - *ndvi_min) * inv_ndvi_span).clamp(0.0, 1.0);
                if use_strength {
                    let us = u.powf(s);
                    let omus = (1.0 - u).powf(s);
                    let d = us + omus;
                    u = if d > 0.0 { us / d } else { 0.0 };
                }
                let f = lim0 + u * lim_span;
                scratch.g[i] = (1.0 - f) * gb + f * nv;
            }
        }
        TrueColorGreenSpec::SyntheticGreen {
            red,
            blue,
            nir,
            weights,
            modifiers,
        } => {
            // Reuse already-corrected red & blue planes when matching `spec.red`/`spec.blue`.
            let red_plane: &[f32] = if red == &spec.red.band {
                &scratch.r[..pixel_count]
            } else {
                let raw_syn_red = require_band_plane(bands, red, pixel_count)?;
                scratch.aux_ndvi_red.resize(pixel_count, 0.0);
                scratch.guide_low.resize(pixel_count, 0.0);
                apply_solar_modifiers(
                    raw_syn_red,
                    red,
                    modifiers,
                    spec,
                    angles,
                    ctx.rayleigh,
                    Some(&scratch.aux_red_sunz[..pixel_count]),
                    &mut scratch.guide_low[..pixel_count],
                    &mut scratch.aux_ndvi_red[..pixel_count],
                )?;
                &scratch.aux_ndvi_red[..pixel_count]
            };

            let blue_plane: &[f32] = if blue == &spec.blue.band {
                &scratch.b[..pixel_count]
            } else {
                let raw_syn_blue = require_band_plane(bands, blue, pixel_count)?;
                scratch.night_r.resize(pixel_count, 0.0);
                scratch.guide_low.resize(pixel_count, 0.0);
                apply_solar_modifiers(
                    raw_syn_blue,
                    blue,
                    modifiers,
                    spec,
                    angles,
                    ctx.rayleigh,
                    Some(&scratch.aux_red_sunz[..pixel_count]),
                    &mut scratch.guide_low[..pixel_count],
                    &mut scratch.night_r[..pixel_count],
                )?;
                &scratch.night_r[..pixel_count]
            };

            // NIR receives SunZ correction (and optional SunZ reduction), NO Rayleigh scattering.
            let raw_nir = require_band_plane(bands, nir, pixel_count)?;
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
            if has_mod(modifiers, ModifierKind::SunzReduced) {
                let ang = angles.expect("validated above");
                sunz_reduce_in_place(
                    &mut scratch.aux_nir[..pixel_count],
                    &ang.sun_zenith[..pixel_count],
                    spec.sunz_reducer,
                );
            }

            let [w_r, w_nir, w_b] = *weights;
            for i in 0..pixel_count {
                scratch.g[i] = w_r * red_plane[i] + w_nir * scratch.aux_nir[i] + w_b * blue_plane[i];
            }
        }
    }

    // 4. Optional high-res RatioSharpenedRGB using 2x2 box-mean of high-res guide band.
    if ctx.enable_sharpen && spec.sharpen.enabled {
        let tw = ctx.tile_width;
        let th = ctx.tile_height;
        if tw == 0 || th == 0 || tw * th != pixel_count {
            return Err(ComposatError::Resample(format!(
                "RatioSharpenedRGB tile dims {tw}x{th} do not match pixel count {pixel_count}"
            )));
        }
        let guide_band = &spec.sharpen.high_res_band;
        let guide_channel = if guide_band == &spec.red.band {
            GuideChannel::Red
        } else if guide_band == &spec.blue.band {
            GuideChannel::Blue
        } else if matches!(&spec.green, TrueColorGreenSpec::Single(ch) if &ch.band == guide_band) {
            GuideChannel::Green
        } else {
            GuideChannel::External
        };

        let lw = tw.div_ceil(2);
        let lh = th.div_ceil(2);
        scratch.guide_low.resize(lw * lh, f32::NAN);

        let min_low = spec.sharpen.min_low_res_refl;
        let min_ratio = spec.sharpen.min_ratio;
        let max_ratio = spec.sharpen.max_ratio;

        fn compute_box_mean(guide: &[f32], tw: usize, th: usize, lw: usize, lh: usize, out: &mut [f32]) {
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
                    out[ly_lo * lw + lx_lo] = if count > 0 {
                        sum / (count as f32)
                    } else {
                        f32::NAN
                    };
                }
            }
        }

        match guide_channel {
            GuideChannel::Red => {
                let guide = &scratch.r[..pixel_count];
                compute_box_mean(guide, tw, th, lw, lh, &mut scratch.guide_low[..lw * lh]);
                let g_buf = &mut scratch.g[..pixel_count];
                let b_buf = &mut scratch.b[..pixel_count];
                for ly in 0..th {
                    let row = ly * tw;
                    let lo_row = (ly / 2) * lw;
                    for lx in 0..tw {
                        let idx = row + lx;
                        let r_hi = guide[idx];
                        let r_lo = scratch.guide_low[lo_row + (lx / 2)];
                        if r_hi.is_finite() && r_lo.is_finite() && r_lo > min_low && r_hi > 0.0 {
                            let ratio = (r_hi / r_lo).clamp(min_ratio, max_ratio);
                            g_buf[idx] *= ratio;
                            b_buf[idx] *= ratio;
                        }
                    }
                }
            }
            GuideChannel::Green => {
                let guide = &scratch.g[..pixel_count];
                compute_box_mean(guide, tw, th, lw, lh, &mut scratch.guide_low[..lw * lh]);
                let r_buf = &mut scratch.r[..pixel_count];
                let b_buf = &mut scratch.b[..pixel_count];
                for ly in 0..th {
                    let row = ly * tw;
                    let lo_row = (ly / 2) * lw;
                    for lx in 0..tw {
                        let idx = row + lx;
                        let r_hi = guide[idx];
                        let r_lo = scratch.guide_low[lo_row + (lx / 2)];
                        if r_hi.is_finite() && r_lo.is_finite() && r_lo > min_low && r_hi > 0.0 {
                            let ratio = (r_hi / r_lo).clamp(min_ratio, max_ratio);
                            r_buf[idx] *= ratio;
                            b_buf[idx] *= ratio;
                        }
                    }
                }
            }
            GuideChannel::Blue => {
                let guide = &scratch.b[..pixel_count];
                compute_box_mean(guide, tw, th, lw, lh, &mut scratch.guide_low[..lw * lh]);
                let r_buf = &mut scratch.r[..pixel_count];
                let g_buf = &mut scratch.g[..pixel_count];
                for ly in 0..th {
                    let row = ly * tw;
                    let lo_row = (ly / 2) * lw;
                    for lx in 0..tw {
                        let idx = row + lx;
                        let r_hi = guide[idx];
                        let r_lo = scratch.guide_low[lo_row + (lx / 2)];
                        if r_hi.is_finite() && r_lo.is_finite() && r_lo > min_low && r_hi > 0.0 {
                            let ratio = (r_hi / r_lo).clamp(min_ratio, max_ratio);
                            r_buf[idx] *= ratio;
                            g_buf[idx] *= ratio;
                        }
                    }
                }
            }
            GuideChannel::External => {
                let guide = require_band_plane(bands, guide_band, pixel_count)?;
                compute_box_mean(guide, tw, th, lw, lh, &mut scratch.guide_low[..lw * lh]);
                for ly in 0..th {
                    let row = ly * tw;
                    let lo_row = (ly / 2) * lw;
                    for lx in 0..tw {
                        let idx = row + lx;
                        let r_hi = guide[idx];
                        let r_lo = scratch.guide_low[lo_row + (lx / 2)];
                        if r_hi.is_finite() && r_lo.is_finite() && r_lo > min_low && r_hi > 0.0 {
                            let ratio = (r_hi / r_lo).clamp(min_ratio, max_ratio);
                            scratch.r[idx] *= ratio;
                            scratch.g[idx] *= ratio;
                            scratch.b[idx] *= ratio;
                        }
                    }
                }
            }
        }
    }

    Ok(())
}

#[inline]
fn sample_background_rgb(
    ctx: CompositeContext<'_>,
    idx: usize,
    fallback: [f32; 3],
) -> [f32; 3] {
    if let (Some(bg), Some(area)) = (ctx.night_background, ctx.target_area) {
        if ctx.tile_width > 0 {
            let lx = idx % ctx.tile_width;
            let ly = idx / ctx.tile_width;
            let px = (ctx.tile_origin.0 + lx) as f64;
            let py = (ctx.tile_origin.1 + ly) as f64;
            if let Some((lon, lat)) = area.pixel_to_lonlat(px, py) {
                return bg.sample_lonlat(lon, lat);
            }
        }
    }
    fallback
}

fn eval_night_ir_alpha(
    spec: &NightIrAlphaSpec,
    bands: &BandTileMap<'_>,
    ctx: CompositeContext<'_>,
    pixel_count: usize,
    scratch: &mut CompositeScratch,
) -> Result<()> {
    eval_channel_expr(&spec.red.expr, bands, &mut scratch.night_r[..pixel_count])?;
    eval_channel_expr(&spec.green.expr, bands, &mut scratch.night_g[..pixel_count])?;
    eval_channel_expr(&spec.blue.expr, bands, &mut scratch.night_b[..pixel_count])?;
    eval_channel_expr(&spec.alpha.expr, bands, &mut scratch.night_aux[..pixel_count])?;

    for i in 0..pixel_count {
        let rv = spec.red.stretch.apply_pixel(scratch.night_r[i]);
        let gv = spec.green.stretch.apply_pixel(scratch.night_g[i]);
        let bv = spec.blue.stretch.apply_pixel(scratch.night_b[i]);
        let av = spec.alpha.stretch.apply_pixel(scratch.night_aux[i]);
        if !rv.is_finite() || !gv.is_finite() || !bv.is_finite() || !av.is_finite() {
            scratch.night_r[i] = f32::NAN;
            scratch.night_g[i] = f32::NAN;
            scratch.night_b[i] = f32::NAN;
            continue;
        }
        let bg = sample_background_rgb(ctx, i, spec.background_rgb);
        let one_minus_a = 1.0 - av;
        scratch.night_r[i] = rv * av + bg[0] * one_minus_a;
        scratch.night_g[i] = gv * av + bg[1] * one_minus_a;
        scratch.night_b[i] = bv * av + bg[2] * one_minus_a;
    }
    Ok(())
}

fn eval_geo_color_night(
    spec: &GeoColorNightSpec,
    bands: &BandTileMap<'_>,
    angles: &TileAngles,
    ctx: CompositeContext<'_>,
    pixel_count: usize,
    scratch: &mut CompositeScratch,
) -> Result<()> {
    if angles.latitude.len() != pixel_count {
        return Err(ComposatError::Modifier(format!(
            "TileAngles latitude length {} != tile pixel count {pixel_count}",
            angles.latitude.len()
        )));
    }
    eval_channel_expr(&spec.low_btd, bands, &mut scratch.night_aux[..pixel_count])?;
    let win = require_band_plane(bands, &spec.window_band, pixel_count)?;

    let low_inv_span = 1.0 / (spec.low_range[1] - spec.low_range[0]);
    let use_low_gamma = (spec.low_gamma - 1.0).abs() > 1e-6;
    let use_high_gamma = (spec.high_gamma - 1.0).abs() > 1e-6;
    let lat_lo = spec.high_lat_limits[0];
    let lat_inv_span = 1.0 / (spec.high_lat_limits[1] - lat_lo);
    let bt_min_lo = spec.high_bt_min_limits[0];
    let bt_min_span = spec.high_bt_min_limits[1] - bt_min_lo;
    let high_stretch_inv_span = 1.0 / (spec.high_stretch_max - spec.high_stretch_min);

    for i in 0..pixel_count {
        let btd = scratch.night_aux[i];
        let bt_win = win[i];
        let lat = angles.latitude[i];
        if !btd.is_finite() || !bt_win.is_finite() || !lat.is_finite() {
            scratch.night_r[i] = f32::NAN;
            scratch.night_g[i] = f32::NAN;
            scratch.night_b[i] = f32::NAN;
            continue;
        }

        let bg = sample_background_rgb(ctx, i, spec.background_rgb);

        // Low-level cloud layer (suppressed over very cold tops where 3.9 um is noisy).
        let mut a_low = if bt_win < spec.low_min_bt_k {
            0.0
        } else {
            ((btd - spec.low_range[0]) * low_inv_span).clamp(0.0, 1.0)
        };
        if use_low_gamma && a_low > 0.0 {
            a_low = a_low.powf(spec.low_gamma);
        }
        let om_low = 1.0 - a_low;
        let mid_r = spec.low_color_rgb[0] * a_low + bg[0] * om_low;
        let mid_g = spec.low_color_rgb[1] * a_low + bg[1] * om_low;
        let mid_b = spec.low_color_rgb[2] * a_low + bg[2] * om_low;

        // Latitude-dependent high-level cloud layer.
        let t_lat = ((lat.abs() - lat_lo) * lat_inv_span).clamp(0.0, 1.0);
        let t_min = bt_min_lo + t_lat * bt_min_span;
        let mut a_high = ((spec.high_bt_max - bt_win) / (spec.high_bt_max - t_min)).clamp(0.0, 1.0);
        if use_high_gamma && a_high > 0.0 {
            a_high = a_high.powf(spec.high_gamma);
        }
        let lum = ((bt_win - spec.high_stretch_min) * high_stretch_inv_span).clamp(0.0, 1.0);
        let om_high = 1.0 - a_high;

        scratch.night_r[i] = lum * a_high + mid_r * om_high;
        scratch.night_g[i] = lum * a_high + mid_g * om_high;
        scratch.night_b[i] = lum * a_high + mid_b * om_high;
    }
    Ok(())
}

fn eval_day_night_tile(
    spec: &DayNightSpec,
    bands: &BandTileMap<'_>,
    ctx: CompositeContext<'_>,
    pixel_count: usize,
    format: PixelFormat,
    scratch: &mut CompositeScratch,
    out_bytes: &mut [u8],
) -> Result<()> {
    let angles = require_angles(ctx, pixel_count)?;
    scratch.resize_day_night(pixel_count);

    // 1. Evaluate daytime true-color planes and enhance into normalized [0, 1].
    eval_true_color_planes(&spec.day, bands, ctx, pixel_count, scratch)?;
    apply_enhancement_in_place(
        &mut scratch.r[..pixel_count],
        &mut scratch.g[..pixel_count],
        &mut scratch.b[..pixel_count],
        &spec.day.enhancement,
    );

    // 2. Evaluate nighttime RGB layer into normalized [0, 1].
    match &spec.night {
        NightLayerSpec::NightIrAlpha(n) => {
            eval_night_ir_alpha(n, bands, ctx, pixel_count, scratch)?;
        }
        NightLayerSpec::GeoColorNight(n) => {
            eval_geo_color_night(n, bands, angles, ctx, pixel_count, scratch)?;
        }
    }

    // 3. Blend day and night layers via cosine solar zenith angle weight.
    let cos_low = spec.lim_low_deg.to_radians().cos();
    let cos_high = spec.lim_high_deg.to_radians().cos();
    let inv_span = 1.0 / (cos_low - cos_high);

    for i in 0..pixel_count {
        let sunz = angles.sun_zenith[i];
        if !sunz.is_finite() {
            scratch.r[i] = f32::NAN;
            scratch.g[i] = f32::NAN;
            scratch.b[i] = f32::NAN;
            continue;
        }
        let w = ((sunz.to_radians().cos() - cos_high) * inv_span).clamp(0.0, 1.0);
        let dr = scratch.r[i];
        let dg = scratch.g[i];
        let db = scratch.b[i];
        let nr = scratch.night_r[i];
        let ng = scratch.night_g[i];
        let nb = scratch.night_b[i];

        let day_ok = dr.is_finite() && dg.is_finite() && db.is_finite();
        let night_ok = nr.is_finite() && ng.is_finite() && nb.is_finite();

        if (!day_ok && !night_ok) || (w >= 1.0 && !day_ok) || (w <= 0.0 && !night_ok) {
            scratch.r[i] = f32::NAN;
            scratch.g[i] = f32::NAN;
            scratch.b[i] = f32::NAN;
            continue;
        }

        let (d0, d1, d2) = if day_ok { (dr, dg, db) } else { (0.0, 0.0, 0.0) };
        let (n0, n1, n2) = if night_ok { (nr, ng, nb) } else { (0.0, 0.0, 0.0) };
        let omw = 1.0 - w;
        scratch.r[i] = d0 * w + n0 * omw;
        scratch.g[i] = d1 * w + n1 * omw;
        scratch.b[i] = d2 * w + n2 * omw;
    }

    encode_unit_rgb_tile(
        &scratch.r[..pixel_count],
        &scratch.g[..pixel_count],
        &scratch.b[..pixel_count],
        format,
        out_bytes,
    );
    Ok(())
}
