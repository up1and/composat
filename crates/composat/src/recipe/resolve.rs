use std::collections::BTreeSet;

use super::expr::ChannelExpr;
use super::registry::RecipeRegistry;
use super::schema::{
    parse_enhancement_spec, parse_inline_stretch, RawChannelSpec, RawCompositeSpec,
    RawEnhancementRef,
};
use super::types::{
    ChannelSpec, CompositeKind, CompositeRecipe, DayNightSpec, GeoColorNightSpec, ModifierKind,
    NightChannelSpec, NightIrAlphaSpec, NightLayerSpec, SharpenSpec, TrueColorBandSpec,
    TrueColorGreenSpec, TrueColorSpec,
};
use crate::band::{BandKey, CalibrationTarget};
use crate::enhancer::{EnhancementPreset, RgbEnhancement, ScalarEnhancement};
use crate::error::{ComposatError, Result};
use crate::modifier::{
    NirReflectanceConfig, RayleighConfig, SunZenithConfig, SunZenithReducerConfig,
    DEFAULT_ATMOSPHERE,
};

pub(super) enum ResolveError {
    UnmappedAlias(String),
    Fatal(ComposatError),
}

impl From<ComposatError> for ResolveError {
    fn from(e: ComposatError) -> Self {
        Self::Fatal(e)
    }
}

fn parse_modifiers(
    label: &str,
    list: Option<&[String]>,
    allow_rayleigh: bool,
) -> Result<Vec<ModifierKind>> {
    let Some(items) = list else {
        return Ok(Vec::new());
    };
    let mut mods = Vec::with_capacity(items.len());
    for item in items {
        match item.trim() {
            "sunz_corrected" => mods.push(ModifierKind::SunzCorrected),
            "sunz_reduced" => mods.push(ModifierKind::SunzReduced),
            "rayleigh_corrected" if allow_rayleigh => mods.push(ModifierKind::RayleighCorrected),
            other => {
                let expected = if allow_rayleigh {
                    "'sunz_corrected', 'rayleigh_corrected', or 'sunz_reduced'"
                } else {
                    "'sunz_corrected' or 'sunz_reduced'"
                };
                return Err(ComposatError::Recipe(format!(
                    "{label}: unsupported modifier '{other}' (expected {expected})"
                )));
            }
        }
    }
    Ok(mods)
}

impl RecipeRegistry {
    fn resolve_band_ident(
        &self,
        label: &str,
        raw: &str,
    ) -> std::result::Result<BandKey, ResolveError> {
        let key = BandKey::parse_ident(raw.trim()).map_err(|e| {
            ResolveError::Fatal(ComposatError::Recipe(format!(
                "{label}: invalid band '{raw}': {e}"
            )))
        })?;
        if let Some(mapped) = self.band_aliases.get(key.as_str()) {
            return Ok(mapped.clone());
        }
        if self.known_aliases.contains(key.as_str()) {
            return Err(ResolveError::UnmappedAlias(key.as_str().to_string()));
        }
        Ok(key)
    }

    fn resolve_expr_str(
        &self,
        label: &str,
        input: &str,
    ) -> std::result::Result<ChannelExpr, ResolveError> {
        let expr = ChannelExpr::parse(input)
            .map_err(|e| ResolveError::Fatal(ComposatError::Recipe(format!("{label}: {e}"))))?;
        expr.map_bands(|b| self.resolve_band_ident(label, b.as_str()))
    }

    pub(super) fn build_composite(
        &self,
        name: &str,
        raw: &RawCompositeSpec,
        skipped: &BTreeSet<String>,
        skip_unsupported: bool,
    ) -> std::result::Result<CompositeRecipe, ResolveError> {
        if let Some(res) = raw.native_resolution_m {
            if res == 0 {
                return Err(ResolveError::Fatal(ComposatError::Recipe(format!(
                    "composite '{name}': native_resolution_m must be > 0"
                ))));
            }
        }
        let calibration = match raw.calibration.as_deref().map(str::trim) {
            None | Some("physical") => CalibrationTarget::Physical,
            Some("radiance") => CalibrationTarget::Radiance,
            Some(other) => {
                return Err(ResolveError::Fatal(ComposatError::Recipe(format!(
                    "composite '{name}': unsupported calibration '{other}' (expected 'physical' or 'radiance')"
                ))));
            }
        };
        let kind_str = raw.kind.as_deref().ok_or_else(|| {
            ResolveError::Fatal(ComposatError::Recipe(format!(
                "composite '{name}': missing required 'type' field"
            )))
        })?;
        let kind = match kind_str {
            "rgb_diff" => {
                let raw_r = raw.red.as_ref().ok_or_else(|| {
                    ComposatError::Recipe(format!("composite '{name}': missing required channel 'red'"))
                })?;
                let raw_g = raw.green.as_ref().ok_or_else(|| {
                    ComposatError::Recipe(format!("composite '{name}': missing required channel 'green'"))
                })?;
                let raw_b = raw.blue.as_ref().ok_or_else(|| {
                    ComposatError::Recipe(format!("composite '{name}': missing required channel 'blue'"))
                })?;
                let red = self.resolve_channel(name, "red", raw_r)?;
                let green = self.resolve_channel(name, "green", raw_g)?;
                let blue = self.resolve_channel(name, "blue", raw_b)?;
                let enhancement = if let Some(eref) = &raw.enhancement {
                    let (ename, preset) =
                        self.resolve_enhancement_ref(&format!("composite '{name}.enhancement'"), eref)?;
                    preset.to_rgb(&ename)?
                } else {
                    RgbEnhancement::PerChannel {
                        red: parse_inline_stretch(&format!("composite '{name}.red'"), raw_r)?,
                        green: parse_inline_stretch(&format!("composite '{name}.green'"), raw_g)?,
                        blue: parse_inline_stretch(&format!("composite '{name}.blue'"), raw_b)?,
                    }
                };
                CompositeKind::RgbDiff {
                    red,
                    green,
                    blue,
                    enhancement,
                }
            }
            "single_band" => {
                let raw_ch = raw.channel.as_ref().ok_or_else(|| {
                    ComposatError::Recipe(format!("composite '{name}': missing required channel 'channel'"))
                })?;
                let channel = self.resolve_channel(name, "channel", raw_ch)?;
                let enhancement = if let Some(eref) = &raw.enhancement {
                    let (ename, preset) =
                        self.resolve_enhancement_ref(&format!("composite '{name}.enhancement'"), eref)?;
                    preset.to_scalar(&ename)?
                } else {
                    ScalarEnhancement::Linear(parse_inline_stretch(
                        &format!("composite '{name}.channel'"),
                        raw_ch,
                    )?)
                };
                CompositeKind::SingleBand {
                    channel,
                    enhancement,
                }
            }
            "true_color" => {
                let spec = self.resolve_true_color(name, raw)?;
                CompositeKind::TrueColor(spec)
            }
            "day_night" => {
                let spec = self.resolve_day_night(name, raw, skipped, skip_unsupported)?;
                CompositeKind::DayNight(spec)
            }
            other => {
                return Err(ResolveError::Fatal(ComposatError::Recipe(format!(
                    "composite '{name}': unsupported type '{other}' (expected 'rgb_diff', 'single_band', 'true_color', or 'day_night')"
                ))));
            }
        };
        Ok(CompositeRecipe {
            name: name.to_string(),
            description: raw.description.clone().unwrap_or_default(),
            native_resolution_m: raw.native_resolution_m,
            calibration,
            kind,
        })
    }

    fn resolve_true_color(
        &self,
        comp_name: &str,
        raw: &RawCompositeSpec,
    ) -> std::result::Result<TrueColorSpec, ResolveError> {
        let default_mods = parse_modifiers(
            &format!("composite '{comp_name}'"),
            raw.modifiers.as_deref(),
            true,
        )?;
        let resolve_mods = |label: &str, list: Option<&[String]>| -> Result<Vec<ModifierKind>> {
            match list {
                Some(items) => parse_modifiers(label, Some(items), true),
                None => Ok(default_mods.clone()),
            }
        };
        let parse_single_tc = |ch_name: &str,
                               raw_ch: Option<&RawChannelSpec>|
         -> std::result::Result<TrueColorBandSpec, ResolveError> {
            let ch = raw_ch.ok_or_else(|| {
                ComposatError::Recipe(format!(
                    "composite '{comp_name}': missing required channel '{ch_name}'"
                ))
            })?;
            let label = format!("composite '{comp_name}.{ch_name}'");
            let band_str = ch.band.as_deref().or(ch.expr.as_deref()).ok_or_else(|| {
                ComposatError::Recipe(format!("{label}: missing 'band' field"))
            })?;
            let band = self.resolve_band_ident(&label, band_str)?;
            let modifiers = resolve_mods(&label, ch.modifiers.as_deref())?;
            Ok(TrueColorBandSpec { band, modifiers })
        };

        let red = parse_single_tc("red", raw.red.as_ref())?;
        let blue = parse_single_tc("blue", raw.blue.as_ref())?;

        let raw_g = raw.green.as_ref().ok_or_else(|| {
            ComposatError::Recipe(format!(
                "composite '{comp_name}': missing required channel 'green'"
            ))
        })?;
        let g_label = format!("composite '{comp_name}.green'");
        let green = match raw_g.kind.as_deref() {
            Some("hybrid_green") => {
                let base_str = raw_g.base.as_deref().ok_or_else(|| {
                    ComposatError::Recipe(format!("{g_label}: hybrid_green requires 'base' band"))
                })?;
                let nir_str = raw_g.nir.as_deref().ok_or_else(|| {
                    ComposatError::Recipe(format!("{g_label}: hybrid_green requires 'nir' band"))
                })?;
                let base = self.resolve_band_ident(&g_label, base_str)?;
                let nir = self.resolve_band_ident(&g_label, nir_str)?;
                let fraction = raw_g.fraction.unwrap_or(0.15);
                if !fraction.is_finite() || !(0.0..=1.0).contains(&fraction) {
                    return Err(ResolveError::Fatal(ComposatError::Recipe(format!(
                        "{g_label}: hybrid_green fraction must be in [0, 1] (got {fraction})"
                    ))));
                }
                let modifiers = resolve_mods(&g_label, raw_g.modifiers.as_deref())?;
                TrueColorGreenSpec::HybridGreen {
                    base,
                    nir,
                    fraction,
                    modifiers,
                }
            }
            Some("ndvi_hybrid_green") => {
                let base_str = raw_g.base.as_deref().ok_or_else(|| {
                    ComposatError::Recipe(format!("{g_label}: ndvi_hybrid_green requires 'base' band"))
                })?;
                let red_str = raw_g.red.as_deref().ok_or_else(|| {
                    ComposatError::Recipe(format!("{g_label}: ndvi_hybrid_green requires 'red' band"))
                })?;
                let nir_str = raw_g.nir.as_deref().ok_or_else(|| {
                    ComposatError::Recipe(format!("{g_label}: ndvi_hybrid_green requires 'nir' band"))
                })?;
                let base = self.resolve_band_ident(&g_label, base_str)?;
                let red_b = self.resolve_band_ident(&g_label, red_str)?;
                let nir = self.resolve_band_ident(&g_label, nir_str)?;
                let ndvi_min = raw_g.ndvi_min.unwrap_or(0.0);
                let ndvi_max = raw_g.ndvi_max.unwrap_or(1.0);
                let limits = raw_g.limits.unwrap_or([0.15, 0.05]);
                let strength = raw_g.strength.unwrap_or(3.0);
                if !ndvi_min.is_finite() || !ndvi_max.is_finite() || ndvi_max <= ndvi_min {
                    return Err(ResolveError::Fatal(ComposatError::Recipe(format!(
                        "{g_label}: ndvi_hybrid_green requires ndvi_max > ndvi_min (got {ndvi_min}, {ndvi_max})"
                    ))));
                }
                if !limits[0].is_finite()
                    || !limits[1].is_finite()
                    || !(0.0..=1.0).contains(&limits[0])
                    || !(0.0..=1.0).contains(&limits[1])
                {
                    return Err(ResolveError::Fatal(ComposatError::Recipe(format!(
                        "{g_label}: ndvi_hybrid_green limits must be in [0, 1] (got {limits:?})"
                    ))));
                }
                if !strength.is_finite() || strength <= 0.0 {
                    return Err(ResolveError::Fatal(ComposatError::Recipe(format!(
                        "{g_label}: ndvi_hybrid_green strength must be > 0 (got {strength})"
                    ))));
                }
                let modifiers = resolve_mods(&g_label, raw_g.modifiers.as_deref())?;
                TrueColorGreenSpec::NdviHybridGreen {
                    base,
                    red: red_b,
                    nir,
                    ndvi_min,
                    ndvi_max,
                    limits,
                    strength,
                    modifiers,
                }
            }
            Some("synthetic_green") => {
                let red_str = raw_g.red.as_deref().ok_or_else(|| {
                    ComposatError::Recipe(format!("{g_label}: synthetic_green requires 'red' band"))
                })?;
                let nir_str = raw_g.nir.as_deref().ok_or_else(|| {
                    ComposatError::Recipe(format!("{g_label}: synthetic_green requires 'nir' band"))
                })?;
                let blue_str = raw_g.blue.as_deref().ok_or_else(|| {
                    ComposatError::Recipe(format!("{g_label}: synthetic_green requires 'blue' band"))
                })?;
                let red_b = self.resolve_band_ident(&g_label, red_str)?;
                let nir = self.resolve_band_ident(&g_label, nir_str)?;
                let blue_b = self.resolve_band_ident(&g_label, blue_str)?;
                let weights = raw_g.weights.unwrap_or([0.45, 0.10, 0.45]);
                if !weights.iter().all(|w| w.is_finite()) {
                    return Err(ResolveError::Fatal(ComposatError::Recipe(format!(
                        "{g_label}: synthetic_green weights must be finite (got {weights:?})"
                    ))));
                }
                let modifiers = resolve_mods(&g_label, raw_g.modifiers.as_deref())?;
                TrueColorGreenSpec::SyntheticGreen {
                    red: red_b,
                    blue: blue_b,
                    nir,
                    weights,
                    modifiers,
                }
            }
            Some(other) => {
                return Err(ResolveError::Fatal(ComposatError::Recipe(format!(
                    "{g_label}: unsupported green channel kind '{other}' (expected 'hybrid_green', 'ndvi_hybrid_green', or 'synthetic_green')"
                ))));
            }
            None => TrueColorGreenSpec::Single(parse_single_tc("green", Some(raw_g))?),
        };

        let atmosphere = raw
            .atmosphere
            .clone()
            .unwrap_or_else(|| DEFAULT_ATMOSPHERE.to_string());

        let mut sunz = SunZenithConfig::default();
        if let Some(lim) = raw.sunz_correction_limit {
            if !lim.is_finite() || lim <= 0.0 || lim >= 90.0 {
                return Err(ResolveError::Fatal(ComposatError::Recipe(format!(
                    "composite '{comp_name}': sunz_correction_limit must be in (0, 90) (got {lim})"
                ))));
            }
            sunz.correction_limit_deg = lim;
        }
        if let Some(max_sza) = raw.sunz_max_sza {
            if !max_sza.is_finite() || max_sza <= sunz.correction_limit_deg || max_sza > 180.0 {
                return Err(ResolveError::Fatal(ComposatError::Recipe(format!(
                    "composite '{comp_name}': sunz_max_sza must be in ({}, 180] (got {max_sza})",
                    sunz.correction_limit_deg
                ))));
            }
            sunz.max_sza_deg = Some(max_sza);
        }

        let mut sunz_reducer = SunZenithReducerConfig::default();
        if let Some(lim) = raw.sunz_reduce_limit {
            if !lim.is_finite() || lim < 0.0 || lim >= 180.0 {
                return Err(ResolveError::Fatal(ComposatError::Recipe(format!(
                    "composite '{comp_name}': sunz_reduce_limit must be in [0, 180) (got {lim})"
                ))));
            }
            sunz_reducer.correction_limit_deg = lim;
        }
        if let Some(max_sza) = raw.sunz_reduce_max_sza {
            if !max_sza.is_finite()
                || max_sza <= sunz_reducer.correction_limit_deg
                || max_sza > 180.0
            {
                return Err(ResolveError::Fatal(ComposatError::Recipe(format!(
                    "composite '{comp_name}': sunz_reduce_max_sza must be in ({}, 180] (got {max_sza})",
                    sunz_reducer.correction_limit_deg
                ))));
            }
            sunz_reducer.max_sza_deg = max_sza;
        }
        if sunz_reducer.max_sza_deg <= sunz_reducer.correction_limit_deg {
            return Err(ResolveError::Fatal(ComposatError::Recipe(format!(
                "composite '{comp_name}': sunz_reduce_max_sza ({}) must be > sunz_reduce_limit ({})",
                sunz_reducer.max_sza_deg, sunz_reducer.correction_limit_deg
            ))));
        }
        if let Some(strength) = raw.sunz_reduce_strength {
            if !strength.is_finite() || strength <= 0.0 {
                return Err(ResolveError::Fatal(ComposatError::Recipe(format!(
                    "composite '{comp_name}': sunz_reduce_strength must be > 0 (got {strength})"
                ))));
            }
            sunz_reducer.strength = strength;
        }

        let sharpen = match &raw.sharpen {
            Some(s) => {
                let high_res_band = match s.high_res_band.as_deref() {
                    Some(b) => self.resolve_band_ident(&format!("composite '{comp_name}.sharpen'"), b)?,
                    None => red.band.clone(),
                };
                let max_ratio = s.max_ratio.unwrap_or(1.5);
                let min_ratio = s.min_ratio.unwrap_or(0.0);
                let min_low_res_refl = s.min_low_res_refl.unwrap_or(1e-3);
                if !min_ratio.is_finite()
                    || !max_ratio.is_finite()
                    || min_ratio < 0.0
                    || max_ratio <= min_ratio
                {
                    return Err(ResolveError::Fatal(ComposatError::Recipe(format!(
                        "composite '{comp_name}.sharpen': require 0 <= min_ratio < max_ratio (got {min_ratio}, {max_ratio})"
                    ))));
                }
                if !min_low_res_refl.is_finite() || min_low_res_refl < 0.0 {
                    return Err(ResolveError::Fatal(ComposatError::Recipe(format!(
                        "composite '{comp_name}.sharpen': min_low_res_refl must be >= 0 (got {min_low_res_refl})"
                    ))));
                }
                SharpenSpec {
                    enabled: s.enabled,
                    high_res_band,
                    max_ratio,
                    min_ratio,
                    min_low_res_refl,
                }
            }
            None => SharpenSpec {
                enabled: false,
                high_res_band: red.band.clone(),
                ..SharpenSpec::default()
            },
        };

        let enhancement = match &raw.enhancement {
            None => RgbEnhancement::CiraStretch,
            Some(eref) => {
                let (ename, preset) =
                    self.resolve_enhancement_ref(&format!("composite '{comp_name}.enhancement'"), eref)?;
                preset.to_rgb(&ename)?
            }
        };

        Ok(TrueColorSpec {
            red,
            green,
            blue,
            atmosphere,
            sunz,
            sunz_reducer,
            rayleigh: RayleighConfig::default(),
            sharpen,
            enhancement,
        })
    }

    fn resolve_day_night(
        &self,
        comp_name: &str,
        raw: &RawCompositeSpec,
        skipped: &BTreeSet<String>,
        skip_unsupported: bool,
    ) -> std::result::Result<DayNightSpec, ResolveError> {
        let day = if let Some(day_name) = raw.day.as_deref() {
            if raw.red.is_some()
                || raw.green.is_some()
                || raw.blue.is_some()
                || raw.modifiers.is_some()
                || raw.atmosphere.is_some()
                || raw.sharpen.is_some()
                || raw.enhancement.is_some()
                || raw.sunz_correction_limit.is_some()
                || raw.sunz_max_sza.is_some()
                || raw.sunz_reduce_limit.is_some()
                || raw.sunz_reduce_max_sza.is_some()
                || raw.sunz_reduce_strength.is_some()
            {
                return Err(ResolveError::Fatal(ComposatError::Recipe(format!(
                    "composite '{comp_name}': 'day = \"{day_name}\"' cannot be combined with inline true_color fields (red/green/blue/modifiers/atmosphere/sharpen/enhancement/sunz_*)"
                ))));
            }
            let day_name = day_name.trim();
            match self.composites.get(day_name) {
                Some(recipe) => match &recipe.kind {
                    CompositeKind::TrueColor(spec) => spec.clone(),
                    _ => {
                        return Err(ResolveError::Fatal(ComposatError::Recipe(format!(
                            "composite '{comp_name}': day = '{day_name}' must reference a 'true_color' composite"
                        ))));
                    }
                },
                None if skip_unsupported && skipped.contains(day_name) => {
                    return Err(ResolveError::UnmappedAlias(day_name.to_string()));
                }
                None => {
                    return Err(ResolveError::Fatal(ComposatError::Recipe(format!(
                        "composite '{comp_name}': day = '{day_name}' references unknown composite"
                    ))));
                }
            }
        } else {
            self.resolve_true_color(comp_name, raw)?
        };
        let lim_low_deg = raw.lim_low.unwrap_or(85.0);
        let lim_high_deg = raw.lim_high.unwrap_or(88.0);
        if !lim_low_deg.is_finite()
            || !lim_high_deg.is_finite()
            || !(0.0..=180.0).contains(&lim_low_deg)
            || !(0.0..=180.0).contains(&lim_high_deg)
            || lim_low_deg >= lim_high_deg
        {
            return Err(ResolveError::Fatal(ComposatError::Recipe(format!(
                "composite '{comp_name}': require 0 <= lim_low < lim_high <= 180 (got {lim_low_deg}, {lim_high_deg})"
            ))));
        }

        let raw_night = raw.night.as_ref().ok_or_else(|| {
            ComposatError::Recipe(format!(
                "composite '{comp_name}': day_night composite requires a 'night' section"
            ))
        })?;
        let n_label = format!("composite '{comp_name}.night'");
        let background_rgb = raw_night.background_rgb.unwrap_or([0.0, 0.0, 0.0]);
        for c in background_rgb {
            if !c.is_finite() || !(0.0..=1.0).contains(&c) {
                return Err(ResolveError::Fatal(ComposatError::Recipe(format!(
                    "{n_label}: background_rgb values must be in [0, 1] (got {background_rgb:?})"
                ))));
            }
        }

        let night = match raw_night.kind.trim() {
            "night_ir_alpha" => {
                let red =
                    self.resolve_night_channel(comp_name, "night.red", raw_night.red.as_ref())?;
                let green =
                    self.resolve_night_channel(comp_name, "night.green", raw_night.green.as_ref())?;
                let blue =
                    self.resolve_night_channel(comp_name, "night.blue", raw_night.blue.as_ref())?;
                let alpha =
                    self.resolve_night_channel(comp_name, "night.alpha", raw_night.alpha.as_ref())?;
                NightLayerSpec::NightIrAlpha(NightIrAlphaSpec {
                    red,
                    green,
                    blue,
                    alpha,
                    background_rgb,
                })
            }
            "geo_color_night" => {
                let btd_str = raw_night.low_btd.as_deref().ok_or_else(|| {
                    ComposatError::Recipe(format!("{n_label}: geo_color_night requires 'low_btd'"))
                })?;
                let low_btd = self.resolve_expr_str(&format!("{n_label}.low_btd"), btd_str)?;
                let win_str = raw_night.window_band.as_deref().ok_or_else(|| {
                    ComposatError::Recipe(format!("{n_label}: geo_color_night requires 'window_band'"))
                })?;
                let window_band = self.resolve_band_ident(&format!("{n_label}.window_band"), win_str)?;
                let low_range = raw_night.low_range.unwrap_or([0.0, 4.0]);
                let low_gamma = raw_night.low_gamma.unwrap_or(1.0);
                let low_min_bt_k = raw_night.low_min_bt_k.unwrap_or(230.0);
                let low_color_rgb = raw_night.low_color_rgb.unwrap_or([0.55, 0.75, 0.98]);
                let high_bt_min_limits = raw_night.high_bt_min_limits.unwrap_or([210.0, 230.0]);
                let high_lat_limits = raw_night.high_lat_limits.unwrap_or([30.0, 60.0]);
                let high_bt_max = raw_night.high_bt_max.unwrap_or(300.0);
                let high_gamma = raw_night.high_gamma.unwrap_or(1.0);
                let high_stretch_min = raw_night.high_stretch_min.unwrap_or(310.0);
                let high_stretch_max = raw_night.high_stretch_max.unwrap_or(190.0);

                if !low_range[0].is_finite()
                    || !low_range[1].is_finite()
                    || low_range[1] <= low_range[0]
                {
                    return Err(ResolveError::Fatal(ComposatError::Recipe(format!(
                        "{n_label}: low_range requires low_range[1] > low_range[0] (got {low_range:?})"
                    ))));
                }
                if !low_gamma.is_finite() || low_gamma <= 0.0 {
                    return Err(ResolveError::Fatal(ComposatError::Recipe(format!(
                        "{n_label}: low_gamma must be > 0 (got {low_gamma})"
                    ))));
                }
                if !high_lat_limits[0].is_finite()
                    || !high_lat_limits[1].is_finite()
                    || high_lat_limits[1] <= high_lat_limits[0]
                {
                    return Err(ResolveError::Fatal(ComposatError::Recipe(format!(
                        "{n_label}: high_lat_limits requires high_lat_limits[1] > high_lat_limits[0] (got {high_lat_limits:?})"
                    ))));
                }
                if !high_gamma.is_finite() || high_gamma <= 0.0 {
                    return Err(ResolveError::Fatal(ComposatError::Recipe(format!(
                        "{n_label}: high_gamma must be > 0 (got {high_gamma})"
                    ))));
                }
                if !high_stretch_min.is_finite()
                    || !high_stretch_max.is_finite()
                    || (high_stretch_max - high_stretch_min).abs() == 0.0
                {
                    return Err(ResolveError::Fatal(ComposatError::Recipe(format!(
                        "{n_label}: high_stretch_min and high_stretch_max must be finite and distinct (got {high_stretch_min}, {high_stretch_max})"
                    ))));
                }
                if !high_bt_max.is_finite()
                    || !high_bt_min_limits[0].is_finite()
                    || !high_bt_min_limits[1].is_finite()
                    || high_bt_max <= high_bt_min_limits[0]
                    || high_bt_max <= high_bt_min_limits[1]
                {
                    return Err(ResolveError::Fatal(ComposatError::Recipe(format!(
                        "{n_label}: high_bt_max ({high_bt_max}) must exceed both high_bt_min_limits ({high_bt_min_limits:?})"
                    ))));
                }
                if !low_min_bt_k.is_finite() {
                    return Err(ResolveError::Fatal(ComposatError::Recipe(format!(
                        "{n_label}: low_min_bt_k must be finite"
                    ))));
                }
                for c in low_color_rgb {
                    if !c.is_finite() || !(0.0..=1.0).contains(&c) {
                        return Err(ResolveError::Fatal(ComposatError::Recipe(format!(
                            "{n_label}: low_color_rgb values must be in [0, 1] (got {low_color_rgb:?})"
                        ))));
                    }
                }

                NightLayerSpec::GeoColorNight(GeoColorNightSpec {
                    low_btd,
                    window_band,
                    low_range,
                    low_gamma,
                    low_min_bt_k,
                    low_color_rgb,
                    high_bt_min_limits,
                    high_lat_limits,
                    high_bt_max,
                    high_gamma,
                    high_stretch_min,
                    high_stretch_max,
                    background_rgb,
                })
            }
            other => {
                return Err(ResolveError::Fatal(ComposatError::Recipe(format!(
                    "{n_label}: unsupported night layer kind '{other}' (expected 'night_ir_alpha' or 'geo_color_night')"
                ))));
            }
        };

        Ok(DayNightSpec {
            day,
            night,
            lim_low_deg,
            lim_high_deg,
        })
    }

    fn resolve_channel_expr(
        &self,
        label: &str,
        raw: &RawChannelSpec,
    ) -> std::result::Result<ChannelExpr, ResolveError> {
        if let Some(kind) = raw.kind.as_deref() {
            match kind.trim() {
                "nir_reflectance" => {
                    let nir_s = raw.nir.as_deref().ok_or_else(|| {
                        ComposatError::Recipe(format!("{label}: nir_reflectance requires 'nir' band"))
                    })?;
                    let th_s = raw.thermal.as_deref().ok_or_else(|| {
                        ComposatError::Recipe(format!(
                            "{label}: nir_reflectance requires 'thermal' band"
                        ))
                    })?;
                    let nir_band = self.resolve_band_ident(label, nir_s)?;
                    let thermal_band = self.resolve_band_ident(label, th_s)?;
                    let co2_band = match raw.co2.as_deref() {
                        Some(s) => Some(self.resolve_band_ident(label, s)?),
                        None => None,
                    };
                    let mut config = NirReflectanceConfig::default();
                    if let Some(st) = raw.sunz_threshold {
                        if !st.is_finite() || st <= 0.0 || st >= 90.0 {
                            return Err(ResolveError::Fatal(ComposatError::Recipe(format!(
                                "{label}: sunz_threshold must be in (0, 90) (got {st})"
                            ))));
                        }
                        config.sunz_threshold_deg = st;
                    }
                    if let Some(ml) = raw.masking_limit {
                        if !ml.is_finite() || ml <= 0.0 || ml > 180.0 {
                            return Err(ResolveError::Fatal(ComposatError::Recipe(format!(
                                "{label}: masking_limit must be in (0, 180] (got {ml})"
                            ))));
                        }
                        config.masking_limit_deg = Some(ml);
                    }
                    return Ok(ChannelExpr::NirReflectance {
                        nir_band,
                        thermal_band,
                        co2_band,
                        config,
                    });
                }
                other => {
                    return Err(ResolveError::Fatal(ComposatError::Recipe(format!(
                        "{label}: unsupported channel kind '{other}' (expected 'nir_reflectance')"
                    ))));
                }
            }
        }
        let expr_str = raw.expr.as_deref().ok_or_else(|| {
            ComposatError::Recipe(format!(
                "{label}: missing required 'expr' (or 'kind = \"nir_reflectance\"') field"
            ))
        })?;
        self.resolve_expr_str(label, expr_str)
    }

    fn resolve_enhancement_ref(
        &self,
        label: &str,
        raw: &RawEnhancementRef,
    ) -> Result<(String, EnhancementPreset)> {
        match raw {
            RawEnhancementRef::Named(name) => {
                let named = self.enhancements.get(name).ok_or_else(|| {
                    let available: Vec<&str> =
                        self.enhancements.keys().map(String::as_str).collect();
                    ComposatError::Recipe(format!(
                        "{label}: unknown enhancement preset '{name}' (available: {})",
                        available.join(", ")
                    ))
                })?;
                Ok((named.name.clone(), named.preset.clone()))
            }
            RawEnhancementRef::Inline(spec) => {
                let preset = parse_enhancement_spec(label, spec)?;
                Ok((label.to_string(), preset))
            }
        }
    }

    fn resolve_channel(
        &self,
        comp_name: &str,
        ch_name: &str,
        raw: &RawChannelSpec,
    ) -> std::result::Result<ChannelSpec, ResolveError> {
        let label = format!("composite '{comp_name}.{ch_name}'");
        let expr = self.resolve_channel_expr(&label, raw)?;
        let modifiers = parse_modifiers(&label, raw.modifiers.as_deref(), false)?;

        Ok(ChannelSpec { expr, modifiers })
    }

    fn resolve_night_channel(
        &self,
        comp_name: &str,
        ch_name: &str,
        raw_opt: Option<&RawChannelSpec>,
    ) -> std::result::Result<NightChannelSpec, ResolveError> {
        let raw = raw_opt.ok_or_else(|| {
            ComposatError::Recipe(format!(
                "composite '{comp_name}': missing required channel '{ch_name}'"
            ))
        })?;
        let label = format!("composite '{comp_name}.{ch_name}'");
        let expr = self.resolve_channel_expr(&label, raw)?;
        let stretch = parse_inline_stretch(&label, raw)?;
        Ok(NightChannelSpec { expr, stretch })
    }
}
