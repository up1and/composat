use super::sharpen::{apply_ratio_sharpen, GuideChannel};
use super::{has_mod, require_angles, require_band_plane, BandTileMap, CompositeContext, CompositeScratch};
use crate::band::BandKey;
use crate::error::{ComposatError, Result};
use crate::geo::TileAngles;
use crate::modifier::{rayleigh_correct_slice, sunz_correct_slice, sunz_reduce_in_place};
use crate::recipe::{ModifierKind, TrueColorGreenSpec, TrueColorSpec};

#[inline]
fn green_modifiers(g: &TrueColorGreenSpec) -> &[ModifierKind] {
    match g {
        TrueColorGreenSpec::Single(ch) => &ch.modifiers,
        TrueColorGreenSpec::HybridGreen { modifiers, .. }
        | TrueColorGreenSpec::NdviHybridGreen { modifiers, .. }
        | TrueColorGreenSpec::SyntheticGreen { modifiers, .. } => modifiers,
    }
}

#[inline]
fn solar_modifiers_match(a: &[ModifierKind], b: &[ModifierKind]) -> bool {
    [ModifierKind::SunzCorrected, ModifierKind::RayleighCorrected, ModifierKind::SunzReduced]
        .iter()
        .all(|&m| has_mod(a, m) == has_mod(b, m))
}

#[inline]
fn any_channel_has_mod(spec: &TrueColorSpec, target: ModifierKind) -> bool {
    has_mod(&spec.red.modifiers, target)
        || has_mod(&spec.blue.modifiers, target)
        || has_mod(green_modifiers(&spec.green), target)
}

struct TrueColorEval<'a> {
    spec: &'a TrueColorSpec,
    bands: &'a BandTileMap<'a>,
    ctx: CompositeContext<'a>,
    angles: Option<&'a TileAngles>,
    n: usize,
}

impl<'a> TrueColorEval<'a> {
    fn apply_solar(
        &self,
        raw: &[f32],
        band: &BandKey,
        mods: &[ModifierKind],
        att_ref: Option<&[f32]>,
        tmp: &mut [f32],
        out: &mut [f32],
    ) -> Result<()> {
        if has_mod(mods, ModifierKind::SunzCorrected) {
            sunz_correct_slice(raw, &self.angles.expect("validated").sun_zenith[..self.n], self.spec.sunz, tmp);
        } else {
            tmp.copy_from_slice(raw);
        }
        if has_mod(mods, ModifierKind::RayleighCorrected) {
            let ang = self.angles.expect("validated");
            let ray_set = self.ctx.rayleigh.ok_or_else(|| ComposatError::Modifier(format!("missing RayleighBandSet for band {band}")))?;
            let ray_src = ray_set.get(band).ok_or_else(|| ComposatError::Modifier(format!("missing Rayleigh LUT/source for band {band}")))?;
            rayleigh_correct_slice(tmp, Some(att_ref.unwrap_or(tmp)), ang, ray_src, self.spec.rayleigh, out);
        } else {
            out.copy_from_slice(tmp);
        }
        if has_mod(mods, ModifierKind::SunzReduced) {
            sunz_reduce_in_place(out, &self.angles.expect("validated").sun_zenith[..self.n], self.spec.sunz_reducer);
        }
        Ok(())
    }

    fn eval_band_solar(&self, band: &BandKey, mods: &[ModifierKind], att_ref: &[f32], tmp: &mut [f32], out: &mut [f32]) -> Result<()> {
        let raw = require_band_plane(self.bands, band, self.n)?;
        self.apply_solar(raw, band, mods, Some(att_ref), tmp, out)
    }

    fn eval_nir_band(&self, band: &BandKey, mods: &[ModifierKind], out_vec: &mut Vec<f32>) -> Result<()> {
        let raw = require_band_plane(self.bands, band, self.n)?;
        out_vec.resize(self.n, 0.0);
        let out = &mut out_vec[..self.n];
        if has_mod(mods, ModifierKind::SunzCorrected) {
            sunz_correct_slice(raw, &self.angles.expect("validated").sun_zenith[..self.n], self.spec.sunz, out);
        } else {
            out.copy_from_slice(raw);
        }
        if has_mod(mods, ModifierKind::SunzReduced) {
            sunz_reduce_in_place(out, &self.angles.expect("validated").sun_zenith[..self.n], self.spec.sunz_reducer);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn reuse_or_eval_solar<'s>(
        &self,
        band: &BandKey,
        mods: &[ModifierKind],
        existing_band: &BandKey,
        existing_mods: &[ModifierKind],
        existing: &'s [f32],
        att_ref: &[f32],
        tmp: &mut [f32],
        fallback: &'s mut Vec<f32>,
    ) -> Result<&'s [f32]> {
        if band == existing_band && solar_modifiers_match(mods, existing_mods) {
            return Ok(existing);
        }
        fallback.resize(self.n, 0.0);
        self.eval_band_solar(band, mods, att_ref, tmp, &mut fallback[..self.n])?;
        Ok(&fallback[..self.n])
    }

    fn eval_green(&self, scratch: &mut CompositeScratch) -> Result<()> {
        let n = self.n;
        match &self.spec.green {
            TrueColorGreenSpec::Single(ch) => {
                self.eval_band_solar(&ch.band, &ch.modifiers, &scratch.aux_red_sunz[..n], &mut scratch.tmp[..n], &mut scratch.g[..n])
            }
            TrueColorGreenSpec::HybridGreen { base, nir, fraction, modifiers } => {
                if !fraction.is_finite() {
                    return Err(ComposatError::Recipe(format!("hybrid_green fraction must be finite (got {fraction})")));
                }
                self.eval_band_solar(base, modifiers, &scratch.aux_red_sunz[..n], &mut scratch.tmp[..n], &mut scratch.g[..n])?;
                self.eval_nir_band(nir, modifiers, &mut scratch.aux_nir)?;
                let (omf, f) = (1.0 - *fraction, *fraction);
                for i in 0..n { scratch.g[i] = omf * scratch.g[i] + f * scratch.aux_nir[i]; }
                Ok(())
            }
            TrueColorGreenSpec::NdviHybridGreen { base, red, nir, ndvi_min, ndvi_max, limits, strength, modifiers } => {
                let (ndvi_min, ndvi_max, limits, strength) = (*ndvi_min, *ndvi_max, *limits, *strength);
                let inv_ndvi_span = 1.0 / (ndvi_max - ndvi_min);
                if !ndvi_min.is_finite() || !ndvi_max.is_finite() || ndvi_max <= ndvi_min || !inv_ndvi_span.is_finite() {
                    return Err(ComposatError::Recipe(format!("ndvi_hybrid_green requires finite ndvi_max > ndvi_min (got {ndvi_min}, {ndvi_max})")));
                }
                if !limits[0].is_finite() || !limits[1].is_finite() {
                    return Err(ComposatError::Recipe(format!("ndvi_hybrid_green limits must be finite (got {limits:?})")));
                }
                if !strength.is_finite() || strength <= 0.0 {
                    return Err(ComposatError::Recipe(format!("ndvi_hybrid_green strength must be finite and > 0 (got {strength})")));
                }
                self.eval_band_solar(base, modifiers, &scratch.aux_red_sunz[..n], &mut scratch.tmp[..n], &mut scratch.g[..n])?;
                self.eval_nir_band(nir, modifiers, &mut scratch.aux_nir)?;
                let red_plane = self.reuse_or_eval_solar(
                    red, modifiers, &self.spec.red.band, &self.spec.red.modifiers,
                    &scratch.r[..n], &scratch.aux_red_sunz[..n], &mut scratch.tmp[..n], &mut scratch.aux_ndvi_red,
                )?;
                let (lim0, lim_span, use_strength) = (limits[0], limits[1] - limits[0], (strength - 1.0).abs() > 1e-6);
                for i in 0..n {
                    let (gb, rv, nv) = (scratch.g[i], red_plane[i], scratch.aux_nir[i]);
                    if !gb.is_finite() || !rv.is_finite() || !nv.is_finite() { scratch.g[i] = f32::NAN; continue; }
                    let denom = nv + rv;
                    let ndvi = if denom.abs() <= 1e-7 { ndvi_min } else { ((nv - rv) / denom).clamp(ndvi_min, ndvi_max) };
                    let mut u = ((ndvi - ndvi_min) * inv_ndvi_span).clamp(0.0, 1.0);
                    if use_strength {
                        let (us, omus) = (u.powf(strength), (1.0 - u).powf(strength));
                        let d = us + omus;
                        u = if d > 0.0 && d.is_finite() { us / d } else { 0.0 };
                    }
                    let f = lim0 + u * lim_span;
                    scratch.g[i] = (1.0 - f) * gb + f * nv;
                }
                Ok(())
            }
            TrueColorGreenSpec::SyntheticGreen { red, blue, nir, weights, modifiers } => {
                if !weights.iter().all(|w| w.is_finite()) {
                    return Err(ComposatError::Recipe(format!("synthetic_green weights must be finite (got {weights:?})")));
                }
                let red_plane = self.reuse_or_eval_solar(
                    red, modifiers, &self.spec.red.band, &self.spec.red.modifiers,
                    &scratch.r[..n], &scratch.aux_red_sunz[..n], &mut scratch.tmp[..n], &mut scratch.aux_ndvi_red,
                )?;
                let blue_plane = self.reuse_or_eval_solar(
                    blue, modifiers, &self.spec.blue.band, &self.spec.blue.modifiers,
                    &scratch.b[..n], &scratch.aux_red_sunz[..n], &mut scratch.tmp[..n], &mut scratch.aux_syn_blue,
                )?;
                self.eval_nir_band(nir, modifiers, &mut scratch.aux_nir)?;
                let [w_r, w_nir, w_b] = *weights;
                for i in 0..n { scratch.g[i] = w_r * red_plane[i] + w_nir * scratch.aux_nir[i] + w_b * blue_plane[i]; }
                Ok(())
            }
        }
    }

    fn eval_sharpen(&self, scratch: &mut CompositeScratch) -> Result<()> {
        if !self.ctx.enable_sharpen || !self.spec.sharpen.enabled { return Ok(()); }
        let (tw, th, n) = (self.ctx.tile_width, self.ctx.tile_height, self.n);
        if tw == 0 || th == 0 || tw * th != n {
            return Err(ComposatError::Resample(format!("RatioSharpenedRGB tile dims {tw}x{th} do not match pixel count {n}")));
        }
        let guide_band = &self.spec.sharpen.high_res_band;
        let guide_ch = if guide_band == &self.spec.red.band { GuideChannel::Red }
            else if guide_band == &self.spec.blue.band { GuideChannel::Blue }
            else if matches!(&self.spec.green, TrueColorGreenSpec::Single(ch) if &ch.band == guide_band) { GuideChannel::Green }
            else { GuideChannel::External };
        let lo_len = tw.div_ceil(2) * th.div_ceil(2);
        scratch.guide_low.resize(lo_len, f32::NAN);
        let lo = &mut scratch.guide_low[..lo_len];
        match guide_ch {
            GuideChannel::Red => apply_ratio_sharpen(&scratch.r[..n], lo, [&mut scratch.g[..n], &mut scratch.b[..n]], tw, th, &self.spec.sharpen),
            GuideChannel::Green => apply_ratio_sharpen(&scratch.g[..n], lo, [&mut scratch.r[..n], &mut scratch.b[..n]], tw, th, &self.spec.sharpen),
            GuideChannel::Blue => apply_ratio_sharpen(&scratch.b[..n], lo, [&mut scratch.r[..n], &mut scratch.g[..n]], tw, th, &self.spec.sharpen),
            GuideChannel::External => {
                let raw_guide = require_band_plane(self.bands, guide_band, n)?;
                let any_sunz = any_channel_has_mod(self.spec, ModifierKind::SunzCorrected);
                let any_reduce = any_channel_has_mod(self.spec, ModifierKind::SunzReduced);
                // Apply Rayleigh only when ctx.rayleigh provides a source for guide_band.
                let guide_ray = if any_channel_has_mod(self.spec, ModifierKind::RayleighCorrected) {
                    self.ctx.rayleigh.and_then(|set| set.get(guide_band))
                } else { None };
                let guide: &[f32] = if any_sunz || guide_ray.is_some() || any_reduce {
                    let ang = self.angles.expect("validated");
                    if any_sunz {
                        sunz_correct_slice(raw_guide, &ang.sun_zenith[..n], self.spec.sunz, &mut scratch.tmp[..n]);
                    } else {
                        scratch.tmp[..n].copy_from_slice(raw_guide);
                    }
                    let buf = if let Some(ray_src) = guide_ray {
                        scratch.aux_nir.resize(n, 0.0);
                        rayleigh_correct_slice(&scratch.tmp[..n], Some(&scratch.aux_red_sunz[..n]), ang, ray_src, self.spec.rayleigh, &mut scratch.aux_nir[..n]);
                        &mut scratch.aux_nir[..n]
                    } else {
                        &mut scratch.tmp[..n]
                    };
                    if any_reduce { sunz_reduce_in_place(buf, &ang.sun_zenith[..n], self.spec.sunz_reducer); }
                    &*buf
                } else {
                    raw_guide
                };
                apply_ratio_sharpen(guide, lo, [&mut scratch.r[..n], &mut scratch.g[..n], &mut scratch.b[..n]], tw, th, &self.spec.sharpen);
            }
        }
        Ok(())
    }
}

pub(super) fn eval_true_color_planes(
    spec: &TrueColorSpec,
    bands: &BandTileMap<'_>,
    ctx: CompositeContext<'_>,
    n: usize,
    scratch: &mut CompositeScratch,
) -> Result<()> {
    scratch.resize_true_color(n);
    let needs_angles = !spec.red.modifiers.is_empty() || !spec.blue.modifiers.is_empty() || !green_modifiers(&spec.green).is_empty();
    let angles = if needs_angles { Some(require_angles(ctx, n)?) } else { ctx.angles };
    let ev = TrueColorEval { spec, bands, ctx, angles, n };

    // 1. Red channel: keep un-reduced SunZ red in `aux_red_sunz` for Rayleigh cloud attenuation.
    let raw_r = require_band_plane(bands, &spec.red.band, n)?;
    if any_channel_has_mod(spec, ModifierKind::RayleighCorrected) && !has_mod(&spec.red.modifiers, ModifierKind::SunzCorrected) {
        sunz_correct_slice(raw_r, &angles.expect("validated").sun_zenith[..n], spec.sunz, &mut scratch.aux_red_sunz[..n]);
        ev.apply_solar(raw_r, &spec.red.band, &spec.red.modifiers, Some(&scratch.aux_red_sunz[..n]), &mut scratch.tmp[..n], &mut scratch.r[..n])?;
    } else {
        ev.apply_solar(raw_r, &spec.red.band, &spec.red.modifiers, None, &mut scratch.aux_red_sunz[..n], &mut scratch.r[..n])?;
    }
    // 2. Blue, 3. Green, 4. Optional ratio sharpening.
    ev.eval_band_solar(&spec.blue.band, &spec.blue.modifiers, &scratch.aux_red_sunz[..n], &mut scratch.tmp[..n], &mut scratch.b[..n])?;
    ev.eval_green(scratch)?;
    ev.eval_sharpen(scratch)
}
