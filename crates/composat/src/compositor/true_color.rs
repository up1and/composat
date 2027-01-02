use super::sharpen::{apply_ratio_sharpen, GuideChannel};
use super::{has_mod, require_angles, require_band_plane, BandTileMap, CompositeContext, CompositeScratch};
use crate::band::BandKey;
use crate::error::{ComposatError, Result};
use crate::geo::TileAngles;
use crate::modifier::{
    analytic_rayleigh_optical_depth, rayleigh_correct_slice, sunz_correct_slice,
    sunz_reduce_in_place, RayleighSource,
};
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
        if !self.ctx.enable_sharpen || !self.spec.sharpen.enabled || self.ctx.sharpen_ratio <= 1 {
            return Ok(());
        }
        let s = &self.spec.sharpen;
        if !s.min_ratio.is_finite()
            || !s.max_ratio.is_finite()
            || s.min_ratio < 0.0
            || s.min_ratio > s.max_ratio
        {
            return Err(ComposatError::Recipe(format!(
                "invalid sharpen ratio bounds [{}, {}] (expected finite 0 <= min_ratio <= max_ratio)",
                s.min_ratio, s.max_ratio
            )));
        }
        let (tw, th, n) = (self.ctx.tile_width, self.ctx.tile_height, self.n);
        if tw == 0 || th == 0 || tw * th != n {
            return Err(ComposatError::Resample(format!("RatioSharpenedRGB tile dims {tw}x{th} do not match pixel count {n}")));
        }
        let guide_band = &self.spec.sharpen.high_res_band;
        let guide_ch = if guide_band == &self.spec.red.band { GuideChannel::Red }
            else if guide_band == &self.spec.blue.band { GuideChannel::Blue }
            else if matches!(&self.spec.green, TrueColorGreenSpec::Single(ch) if &ch.band == guide_band) { GuideChannel::Green }
            else { GuideChannel::External };
        let box_ratio = self.ctx.sharpen_ratio;
        let lo_len = tw.div_ceil(box_ratio) * th.div_ceil(box_ratio);
        scratch.guide_low.resize(lo_len, f32::NAN);
        let lo = &mut scratch.guide_low[..lo_len];
        match guide_ch {
            GuideChannel::Red => apply_ratio_sharpen(&scratch.r[..n], lo, [&mut scratch.g[..n], &mut scratch.b[..n]], tw, th, box_ratio, &self.spec.sharpen),
            GuideChannel::Green => apply_ratio_sharpen(&scratch.g[..n], lo, [&mut scratch.r[..n], &mut scratch.b[..n]], tw, th, box_ratio, &self.spec.sharpen),
            GuideChannel::Blue => apply_ratio_sharpen(&scratch.b[..n], lo, [&mut scratch.r[..n], &mut scratch.g[..n]], tw, th, box_ratio, &self.spec.sharpen),
            GuideChannel::External => {
                let raw_guide = require_band_plane(self.bands, guide_band, n)?;
                let any_sunz = any_channel_has_mod(self.spec, ModifierKind::SunzCorrected);
                let any_ray = any_channel_has_mod(self.spec, ModifierKind::RayleighCorrected);
                let any_reduce = any_channel_has_mod(self.spec, ModifierKind::SunzReduced);
                // Fall back to analytic Rayleigh when RGB is Rayleigh-corrected and the external
                // guide band has no dedicated LUT, preventing ratio bias at high SZA / over ocean.
                let fallback_ray;
                let guide_ray: Option<&RayleighSource> = if any_ray {
                    match self.ctx.rayleigh.and_then(|set| set.get(guide_band)) {
                        Some(src) => Some(src),
                        None => {
                            let wl = self.ctx.guide_wavelength_um.unwrap_or(0.64);
                            fallback_ray = RayleighSource::Analytic {
                                optical_depth: analytic_rayleigh_optical_depth(wl),
                            };
                            Some(&fallback_ray)
                        }
                    }
                } else {
                    None
                };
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
                apply_ratio_sharpen(guide, lo, [&mut scratch.r[..n], &mut scratch.g[..n], &mut scratch.b[..n]], tw, th, box_ratio, &self.spec.sharpen);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modifier::{RayleighBandSet, RayleighConfig, SunZenithConfig, SunZenithReducerConfig};
    use crate::recipe::{SharpenSpec, TrueColorBandSpec};
    use crate::enhancer::RgbEnhancement;

    fn make_tc_spec(sharpen: SharpenSpec, mods: Vec<ModifierKind>) -> TrueColorSpec {
        TrueColorSpec {
            red: TrueColorBandSpec { band: BandKey::new("B03"), modifiers: mods.clone() },
            green: TrueColorGreenSpec::Single(TrueColorBandSpec { band: BandKey::new("B02"), modifiers: mods.clone() }),
            blue: TrueColorBandSpec { band: BandKey::new("B01"), modifiers: mods },
            atmosphere: "us-standard".to_string(),
            sunz: SunZenithConfig::default(),
            sunz_reducer: SunZenithReducerConfig::default(),
            rayleigh: RayleighConfig::default(),
            sharpen,
            enhancement: RgbEnhancement::CiraStretch,
        }
    }

    #[test]
    fn sharpen_rejects_reversed_ratio_bounds_without_panic() {
        let spec = make_tc_spec(
            SharpenSpec { enabled: true, high_res_band: BandKey::new("B03"), min_ratio: 2.0, max_ratio: 1.0, min_low_res_refl: 1e-3 },
            vec![],
        );
        let plane = vec![10.0f32; 4];
        let mut bands = BandTileMap::new();
        for b in ["B01", "B02", "B03"] { bands.insert(BandKey::new(b), &plane); }
        let ctx = CompositeContext { tile_width: 2, tile_height: 2, enable_sharpen: true, ..Default::default() };
        let mut scratch = CompositeScratch::new();
        let err = eval_true_color_planes(&spec, &bands, ctx, 4, &mut scratch).unwrap_err();
        assert!(err.to_string().contains("sharpen ratio bounds"), "{err}");
    }

    #[test]
    fn external_guide_applies_analytic_rayleigh_fallback_when_lut_missing() {
        let spec = make_tc_spec(
            SharpenSpec { enabled: true, high_res_band: BandKey::new("B04"), min_ratio: 0.0, max_ratio: 2.0, min_low_res_refl: 1e-3 },
            vec![ModifierKind::RayleighCorrected],
        );
        let mut guide = vec![20.0f32, 30.0, 20.0, 30.0];
        let flat = vec![20.0f32; 4];
        let mut bands = BandTileMap::new();
        for b in ["B01", "B02", "B03"] { bands.insert(BandKey::new(b), &flat); }
        bands.insert(BandKey::new("B04"), &guide);
        let mut ray_set = RayleighBandSet::new();
        for (b, wl) in [("B01", 0.47), ("B02", 0.51), ("B03", 0.64)] {
            ray_set.insert(BandKey::new(b), RayleighSource::Analytic { optical_depth: analytic_rayleigh_optical_depth(wl) });
        }
        let angles = TileAngles {
            width: 2,
            height: 2,
            sun_zenith: vec![30.0; 4],
            sat_zenith: vec![20.0; 4],
            relative_azimuth: vec![90.0; 4],
            latitude: vec![0.0; 4],
        };
        let ctx = CompositeContext {
            tile_width: 2,
            tile_height: 2,
            angles: Some(&angles),
            rayleigh: Some(&ray_set),
            enable_sharpen: true,
            guide_wavelength_um: Some(0.47),
            ..Default::default()
        };
        let mut scratch = CompositeScratch::new();
        eval_true_color_planes(&spec, &bands, ctx, 4, &mut scratch).unwrap();
        let with_fallback_r0 = scratch.r[0];

        // Compare against providing B04's exact analytic Rayleigh source explicitly.
        ray_set.insert(BandKey::new("B04"), RayleighSource::Analytic { optical_depth: analytic_rayleigh_optical_depth(0.47) });
        let ctx_explicit = CompositeContext {
            tile_width: 2,
            tile_height: 2,
            angles: Some(&angles),
            rayleigh: Some(&ray_set),
            enable_sharpen: true,
            guide_wavelength_um: Some(0.47),
            ..Default::default()
        };
        eval_true_color_planes(&spec, &bands, ctx_explicit, 4, &mut scratch).unwrap();
        assert!((with_fallback_r0 - scratch.r[0]).abs() < 1e-6);

        // Also ensure apply_ratio_sharpen doesn't panic directly on reversed bounds.
        let mut target = vec![1.0f32; 4];
        let mut lo = vec![0.0f32; 1];
        super::super::sharpen::apply_ratio_sharpen(
            &guide,
            &mut lo,
            [&mut target],
            2,
            2,
            2,
            &SharpenSpec { enabled: true, high_res_band: BandKey::new("B04"), min_ratio: 2.0, max_ratio: 1.0, min_low_res_refl: 1e-3 },
        );
        guide[0] = 20.0;
        assert_eq!(target[0], 1.0);
    }
}
