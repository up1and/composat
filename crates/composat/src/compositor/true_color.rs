use super::sharpen::{apply_ratio_sharpen, GuideChannel};
use super::{
    has_mod, require_angles, require_band_plane, BandTileMap, CompositeContext, CompositeScratch,
};
use crate::band::BandKey;
use crate::error::{ComposatError, Result};
use crate::geo::TileAngles;
use crate::modifier::{
    rayleigh_correct_slice, sunz_correct_slice, sunz_reduce_in_place, RayleighBandSet,
};
use crate::recipe::{ModifierKind, TrueColorBandSpec, TrueColorGreenSpec, TrueColorSpec};

#[derive(Copy, Clone, Debug)]
enum RayleighAttenuationRef<'a> {
    SelfSunz,
    External(&'a [f32]),
}

#[inline]
fn solar_modifiers_match(a: &[ModifierKind], b: &[ModifierKind]) -> bool {
    has_mod(a, ModifierKind::SunzCorrected) == has_mod(b, ModifierKind::SunzCorrected)
        && has_mod(a, ModifierKind::RayleighCorrected)
            == has_mod(b, ModifierKind::RayleighCorrected)
        && has_mod(a, ModifierKind::SunzReduced) == has_mod(b, ModifierKind::SunzReduced)
}

#[inline]
fn any_channel_has_mod(spec: &TrueColorSpec, target: ModifierKind) -> bool {
    has_mod(&spec.red.modifiers, target)
        || has_mod(&spec.blue.modifiers, target)
        || match &spec.green {
            TrueColorGreenSpec::Single(ch) => has_mod(&ch.modifiers, target),
            TrueColorGreenSpec::HybridGreen { modifiers, .. }
            | TrueColorGreenSpec::NdviHybridGreen { modifiers, .. }
            | TrueColorGreenSpec::SyntheticGreen { modifiers, .. } => has_mod(modifiers, target),
        }
}

#[allow(clippy::too_many_arguments)]
fn apply_solar_modifiers(
    raw: &[f32],
    band: &BandKey,
    modifiers: &[ModifierKind],
    spec: &TrueColorSpec,
    angles: Option<&TileAngles>,
    rayleigh: Option<&RayleighBandSet>,
    red_sunz_ref: RayleighAttenuationRef<'_>,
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
        let att_ref = match red_sunz_ref {
            RayleighAttenuationRef::SelfSunz => Some(&*tmp),
            RayleighAttenuationRef::External(slice) => Some(slice),
        };
        rayleigh_correct_slice(tmp, att_ref, ang, ray_src, spec.rayleigh, out);
    } else {
        out.copy_from_slice(tmp);
    }

    if has_mod(modifiers, ModifierKind::SunzReduced) {
        let ang = angles.expect("validated above");
        sunz_reduce_in_place(out, &ang.sun_zenith[..n], spec.sunz_reducer);
    }
    Ok(())
}

fn apply_nir_modifiers(
    raw: &[f32],
    modifiers: &[ModifierKind],
    spec: &TrueColorSpec,
    angles: Option<&TileAngles>,
    out: &mut [f32],
) {
    let n = out.len();
    if has_mod(modifiers, ModifierKind::SunzCorrected) {
        let ang = angles.expect("validated above");
        sunz_correct_slice(raw, &ang.sun_zenith[..n], spec.sunz, out);
    } else {
        out.copy_from_slice(raw);
    }
    if has_mod(modifiers, ModifierKind::SunzReduced) {
        let ang = angles.expect("validated above");
        sunz_reduce_in_place(out, &ang.sun_zenith[..n], spec.sunz_reducer);
    }
}

pub(super) fn eval_true_color_planes(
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

    let any_rayleigh = any_channel_has_mod(spec, ModifierKind::RayleighCorrected);

    eval_red_plane(spec, bands, ctx, angles, any_rayleigh, pixel_count, scratch)?;
    eval_blue_plane(spec, bands, ctx, angles, pixel_count, scratch)?;
    eval_green_plane(spec, bands, ctx, angles, pixel_count, scratch)?;
    eval_true_color_sharpen(spec, bands, ctx, angles, pixel_count, scratch)?;

    Ok(())
}

fn eval_red_plane(
    spec: &TrueColorSpec,
    bands: &BandTileMap<'_>,
    ctx: CompositeContext<'_>,
    angles: Option<&TileAngles>,
    any_rayleigh: bool,
    pixel_count: usize,
    scratch: &mut CompositeScratch,
) -> Result<()> {
    // 1. Red channel: SunZ -> aux_red_sunz (kept un-reduced for Rayleigh cloud attenuation).
    let raw_r = require_band_plane(bands, &spec.red.band, pixel_count)?;
    if any_rayleigh && !has_mod(&spec.red.modifiers, ModifierKind::SunzCorrected) {
        let ang = angles.expect("validated above");
        sunz_correct_slice(
            raw_r,
            &ang.sun_zenith[..pixel_count],
            spec.sunz,
            &mut scratch.aux_red_sunz[..pixel_count],
        );
        apply_solar_modifiers(
            raw_r,
            &spec.red.band,
            &spec.red.modifiers,
            spec,
            angles,
            ctx.rayleigh,
            RayleighAttenuationRef::External(&scratch.aux_red_sunz[..pixel_count]),
            &mut scratch.tmp[..pixel_count],
            &mut scratch.r[..pixel_count],
        )?;
    } else {
        apply_solar_modifiers(
            raw_r,
            &spec.red.band,
            &spec.red.modifiers,
            spec,
            angles,
            ctx.rayleigh,
            RayleighAttenuationRef::SelfSunz,
            &mut scratch.aux_red_sunz[..pixel_count],
            &mut scratch.r[..pixel_count],
        )?;
    }
    Ok(())
}

fn eval_blue_plane(
    spec: &TrueColorSpec,
    bands: &BandTileMap<'_>,
    ctx: CompositeContext<'_>,
    angles: Option<&TileAngles>,
    pixel_count: usize,
    scratch: &mut CompositeScratch,
) -> Result<()> {
    // 2. Blue channel: SunZ -> Rayleigh (attenuated by aux_red_sunz) -> optional SunZ reduce.
    let raw_b = require_band_plane(bands, &spec.blue.band, pixel_count)?;
    apply_solar_modifiers(
        raw_b,
        &spec.blue.band,
        &spec.blue.modifiers,
        spec,
        angles,
        ctx.rayleigh,
        RayleighAttenuationRef::External(&scratch.aux_red_sunz[..pixel_count]),
        &mut scratch.tmp[..pixel_count],
        &mut scratch.b[..pixel_count],
    )?;
    Ok(())
}

fn eval_green_plane(
    spec: &TrueColorSpec,
    bands: &BandTileMap<'_>,
    ctx: CompositeContext<'_>,
    angles: Option<&TileAngles>,
    pixel_count: usize,
    scratch: &mut CompositeScratch,
) -> Result<()> {
    // 3. Green channel (Single, HybridGreen, NdviHybridGreen, or SyntheticGreen).
    match &spec.green {
        TrueColorGreenSpec::Single(ch) => {
            eval_green_single(ch, spec, bands, ctx, angles, pixel_count, scratch)?;
        }
        TrueColorGreenSpec::HybridGreen {
            base,
            nir,
            fraction,
            modifiers,
        } => {
            eval_hybrid_green(
                base,
                nir,
                *fraction,
                modifiers,
                spec,
                bands,
                ctx,
                angles,
                pixel_count,
                scratch,
            )?;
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
            eval_ndvi_hybrid_green(
                base,
                red,
                nir,
                *ndvi_min,
                *ndvi_max,
                *limits,
                *strength,
                modifiers,
                spec,
                bands,
                ctx,
                angles,
                pixel_count,
                scratch,
            )?;
        }
        TrueColorGreenSpec::SyntheticGreen {
            red,
            blue,
            nir,
            weights,
            modifiers,
        } => {
            eval_synthetic_green(
                red,
                blue,
                nir,
                *weights,
                modifiers,
                spec,
                bands,
                ctx,
                angles,
                pixel_count,
                scratch,
            )?;
        }
    }
    Ok(())
}

fn eval_green_single(
    ch: &TrueColorBandSpec,
    spec: &TrueColorSpec,
    bands: &BandTileMap<'_>,
    ctx: CompositeContext<'_>,
    angles: Option<&TileAngles>,
    pixel_count: usize,
    scratch: &mut CompositeScratch,
) -> Result<()> {
    let raw_g = require_band_plane(bands, &ch.band, pixel_count)?;
    apply_solar_modifiers(
        raw_g,
        &ch.band,
        &ch.modifiers,
        spec,
        angles,
        ctx.rayleigh,
        RayleighAttenuationRef::External(&scratch.aux_red_sunz[..pixel_count]),
        &mut scratch.tmp[..pixel_count],
        &mut scratch.g[..pixel_count],
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn eval_hybrid_green(
    base: &BandKey,
    nir: &BandKey,
    fraction: f32,
    modifiers: &[ModifierKind],
    spec: &TrueColorSpec,
    bands: &BandTileMap<'_>,
    ctx: CompositeContext<'_>,
    angles: Option<&TileAngles>,
    pixel_count: usize,
    scratch: &mut CompositeScratch,
) -> Result<()> {
    if !fraction.is_finite() {
        return Err(ComposatError::Recipe(format!(
            "hybrid_green fraction must be finite (got {fraction})"
        )));
    }
    let raw_base = require_band_plane(bands, base, pixel_count)?;
    apply_solar_modifiers(
        raw_base,
        base,
        modifiers,
        spec,
        angles,
        ctx.rayleigh,
        RayleighAttenuationRef::External(&scratch.aux_red_sunz[..pixel_count]),
        &mut scratch.tmp[..pixel_count],
        &mut scratch.g[..pixel_count],
    )?;

    // NIR receives SunZ correction (and optional SunZ reduction), no Rayleigh scattering.
    let raw_nir = require_band_plane(bands, nir, pixel_count)?;
    scratch.aux_nir.resize(pixel_count, 0.0);
    apply_nir_modifiers(
        raw_nir,
        modifiers,
        spec,
        angles,
        &mut scratch.aux_nir[..pixel_count],
    );

    let one_minus_f = 1.0 - fraction;
    let f = fraction;
    for i in 0..pixel_count {
        scratch.g[i] = one_minus_f * scratch.g[i] + f * scratch.aux_nir[i];
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn eval_ndvi_hybrid_green(
    base: &BandKey,
    red: &BandKey,
    nir: &BandKey,
    ndvi_min: f32,
    ndvi_max: f32,
    limits: [f32; 2],
    strength: f32,
    modifiers: &[ModifierKind],
    spec: &TrueColorSpec,
    bands: &BandTileMap<'_>,
    ctx: CompositeContext<'_>,
    angles: Option<&TileAngles>,
    pixel_count: usize,
    scratch: &mut CompositeScratch,
) -> Result<()> {
    let ndvi_span = ndvi_max - ndvi_min;
    let inv_ndvi_span = 1.0 / ndvi_span;
    if !ndvi_min.is_finite()
        || !ndvi_max.is_finite()
        || ndvi_max <= ndvi_min
        || !ndvi_span.is_finite()
        || !inv_ndvi_span.is_finite()
    {
        return Err(ComposatError::Recipe(format!(
            "ndvi_hybrid_green requires finite ndvi_max > ndvi_min (got {ndvi_min}, {ndvi_max})"
        )));
    }
    if !limits[0].is_finite() || !limits[1].is_finite() {
        return Err(ComposatError::Recipe(format!(
            "ndvi_hybrid_green limits must be finite (got {limits:?})"
        )));
    }
    if !strength.is_finite() || strength <= 0.0 {
        return Err(ComposatError::Recipe(format!(
            "ndvi_hybrid_green strength must be finite and > 0 (got {strength})"
        )));
    }

    let raw_base = require_band_plane(bands, base, pixel_count)?;
    apply_solar_modifiers(
        raw_base,
        base,
        modifiers,
        spec,
        angles,
        ctx.rayleigh,
        RayleighAttenuationRef::External(&scratch.aux_red_sunz[..pixel_count]),
        &mut scratch.tmp[..pixel_count],
        &mut scratch.g[..pixel_count],
    )?;

    let raw_nir = require_band_plane(bands, nir, pixel_count)?;
    scratch.aux_nir.resize(pixel_count, 0.0);
    apply_nir_modifiers(
        raw_nir,
        modifiers,
        spec,
        angles,
        &mut scratch.aux_nir[..pixel_count],
    );

    // Reuse corrected red plane when `red == spec.red.band` and effective modifiers match.
    let red_plane: &[f32] =
        if red == &spec.red.band && solar_modifiers_match(modifiers, &spec.red.modifiers) {
            &scratch.r[..pixel_count]
        } else {
        let raw_ndvi_red = require_band_plane(bands, red, pixel_count)?;
        scratch.aux_ndvi_red.resize(pixel_count, 0.0);
        apply_solar_modifiers(
            raw_ndvi_red,
            red,
            modifiers,
            spec,
            angles,
            ctx.rayleigh,
            RayleighAttenuationRef::External(&scratch.aux_red_sunz[..pixel_count]),
            &mut scratch.tmp[..pixel_count],
            &mut scratch.aux_ndvi_red[..pixel_count],
        )?;
        &scratch.aux_ndvi_red[..pixel_count]
    };

    let lim0 = limits[0];
    let lim_span = limits[1] - limits[0];
    let use_strength = (strength - 1.0).abs() > 1e-6;
    let s = strength;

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
            ndvi_min
        } else {
            ((nv - rv) / denom).clamp(ndvi_min, ndvi_max)
        };
        let mut u = ((ndvi - ndvi_min) * inv_ndvi_span).clamp(0.0, 1.0);
        if use_strength {
            let us = u.powf(s);
            let omus = (1.0 - u).powf(s);
            let d = us + omus;
            u = if d > 0.0 && d.is_finite() { us / d } else { 0.0 };
        }
        let f = lim0 + u * lim_span;
        scratch.g[i] = (1.0 - f) * gb + f * nv;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn eval_synthetic_green(
    red: &BandKey,
    blue: &BandKey,
    nir: &BandKey,
    weights: [f32; 3],
    modifiers: &[ModifierKind],
    spec: &TrueColorSpec,
    bands: &BandTileMap<'_>,
    ctx: CompositeContext<'_>,
    angles: Option<&TileAngles>,
    pixel_count: usize,
    scratch: &mut CompositeScratch,
) -> Result<()> {
    if !weights.iter().all(|w| w.is_finite()) {
        return Err(ComposatError::Recipe(format!(
            "synthetic_green weights must be finite (got {weights:?})"
        )));
    }
    // Reuse already-corrected red & blue planes when matching `spec.red`/`spec.blue` and modifiers.
    let red_plane: &[f32] =
        if red == &spec.red.band && solar_modifiers_match(modifiers, &spec.red.modifiers) {
            &scratch.r[..pixel_count]
        } else {
        let raw_syn_red = require_band_plane(bands, red, pixel_count)?;
        scratch.aux_ndvi_red.resize(pixel_count, 0.0);
        apply_solar_modifiers(
            raw_syn_red,
            red,
            modifiers,
            spec,
            angles,
            ctx.rayleigh,
            RayleighAttenuationRef::External(&scratch.aux_red_sunz[..pixel_count]),
            &mut scratch.tmp[..pixel_count],
            &mut scratch.aux_ndvi_red[..pixel_count],
        )?;
        &scratch.aux_ndvi_red[..pixel_count]
    };

    let blue_plane: &[f32] =
        if blue == &spec.blue.band && solar_modifiers_match(modifiers, &spec.blue.modifiers) {
            &scratch.b[..pixel_count]
        } else {
        let raw_syn_blue = require_band_plane(bands, blue, pixel_count)?;
        scratch.aux_syn_blue.resize(pixel_count, 0.0);
        apply_solar_modifiers(
            raw_syn_blue,
            blue,
            modifiers,
            spec,
            angles,
            ctx.rayleigh,
            RayleighAttenuationRef::External(&scratch.aux_red_sunz[..pixel_count]),
            &mut scratch.tmp[..pixel_count],
            &mut scratch.aux_syn_blue[..pixel_count],
        )?;
        &scratch.aux_syn_blue[..pixel_count]
    };

    // NIR receives SunZ correction (and optional SunZ reduction), NO Rayleigh scattering.
    let raw_nir = require_band_plane(bands, nir, pixel_count)?;
    scratch.aux_nir.resize(pixel_count, 0.0);
    apply_nir_modifiers(
        raw_nir,
        modifiers,
        spec,
        angles,
        &mut scratch.aux_nir[..pixel_count],
    );

    let [w_r, w_nir, w_b] = weights;
    for i in 0..pixel_count {
        scratch.g[i] = w_r * red_plane[i] + w_nir * scratch.aux_nir[i] + w_b * blue_plane[i];
    }
    Ok(())
}

fn eval_true_color_sharpen(
    spec: &TrueColorSpec,
    bands: &BandTileMap<'_>,
    ctx: CompositeContext<'_>,
    angles: Option<&TileAngles>,
    pixel_count: usize,
    scratch: &mut CompositeScratch,
) -> Result<()> {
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

        match guide_channel {
            GuideChannel::Red => apply_ratio_sharpen(
                &scratch.r[..pixel_count],
                &mut scratch.guide_low[..lw * lh],
                [&mut scratch.g[..pixel_count], &mut scratch.b[..pixel_count]],
                tw,
                th,
                &spec.sharpen,
            ),
            GuideChannel::Green => apply_ratio_sharpen(
                &scratch.g[..pixel_count],
                &mut scratch.guide_low[..lw * lh],
                [&mut scratch.r[..pixel_count], &mut scratch.b[..pixel_count]],
                tw,
                th,
                &spec.sharpen,
            ),
            GuideChannel::Blue => apply_ratio_sharpen(
                &scratch.b[..pixel_count],
                &mut scratch.guide_low[..lw * lh],
                [&mut scratch.r[..pixel_count], &mut scratch.g[..pixel_count]],
                tw,
                th,
                &spec.sharpen,
            ),
            GuideChannel::External => {
                let raw_guide = require_band_plane(bands, guide_band, pixel_count)?;
                let any_sunz = any_channel_has_mod(spec, ModifierKind::SunzCorrected);
                let any_rayleigh = any_channel_has_mod(spec, ModifierKind::RayleighCorrected);
                let any_sunz_reduced = any_channel_has_mod(spec, ModifierKind::SunzReduced);
                // Apply Rayleigh only when ctx.rayleigh provides a source for guide_band so
                // NIR/panchromatic external guide bands without Rayleigh LUTs still get SunZ.
                let guide_ray_src = if any_rayleigh {
                    ctx.rayleigh.and_then(|set| set.get(guide_band))
                } else {
                    None
                };
                let guide: &[f32] = if any_sunz || guide_ray_src.is_some() || any_sunz_reduced {
                    let ang = angles.expect("validated above");
                    if any_sunz {
                        sunz_correct_slice(
                            raw_guide,
                            &ang.sun_zenith[..pixel_count],
                            spec.sunz,
                            &mut scratch.tmp[..pixel_count],
                        );
                    } else {
                        scratch.tmp[..pixel_count].copy_from_slice(raw_guide);
                    }
                    if let Some(ray_src) = guide_ray_src {
                        scratch.aux_nir.resize(pixel_count, 0.0);
                        rayleigh_correct_slice(
                            &scratch.tmp[..pixel_count],
                            Some(&scratch.aux_red_sunz[..pixel_count]),
                            ang,
                            ray_src,
                            spec.rayleigh,
                            &mut scratch.aux_nir[..pixel_count],
                        );
                        if any_sunz_reduced {
                            sunz_reduce_in_place(
                                &mut scratch.aux_nir[..pixel_count],
                                &ang.sun_zenith[..pixel_count],
                                spec.sunz_reducer,
                            );
                        }
                        &scratch.aux_nir[..pixel_count]
                    } else {
                        if any_sunz_reduced {
                            sunz_reduce_in_place(
                                &mut scratch.tmp[..pixel_count],
                                &ang.sun_zenith[..pixel_count],
                                spec.sunz_reducer,
                            );
                        }
                        &scratch.tmp[..pixel_count]
                    }
                } else {
                    raw_guide
                };
                apply_ratio_sharpen(
                    guide,
                    &mut scratch.guide_low[..lw * lh],
                    [
                        &mut scratch.r[..pixel_count],
                        &mut scratch.g[..pixel_count],
                        &mut scratch.b[..pixel_count],
                    ],
                    tw,
                    th,
                    &spec.sharpen,
                );
            }
        }
    }

    Ok(())
}
