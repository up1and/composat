use std::collections::BTreeSet;

use super::expr::ChannelExpr;
use super::registry::RecipeRegistry;
use super::schema::{
    CompositeType, RawChannelSpec, RawCompositeSpec, RawEnhancementRef, RawEnhancementSpec,
    RawNightLayerSpec, RawTaggedChannel,
};
use super::types::{
    ChannelSpec, CompositeKind, CompositeRecipe, DayNightSpec, GeoColorNightSpec, ModifierKind,
    NamedEnhancement, NightChannelSpec, NightIrAlphaSpec, NightLayerSpec, SharpenSpec,
    TrueColorBandSpec, TrueColorGreenSpec, TrueColorSpec,
};
use crate::band::BandKey;
use crate::enhancer::{
    ChannelStretch, Colormap, ColormapSegmentSpec, EnhancementPreset, PiecewiseLinearStretch,
    RgbEnhancement, ScalarEnhancement,
};
use crate::error::{ComposatError, Result};
use crate::modifier::{
    NirReflectanceConfig, RayleighConfig, SunZenithConfig, SunZenithReducerConfig,
    DEFAULT_ATMOSPHERE,
};

macro_rules! ensure_recipe {
    ($cond:expr, $label:expr, $($arg:tt)*) => {
        if !($cond) {
            return Err(ComposatError::Recipe(format!("{}: {}", $label, format_args!($($arg)*))).into());
        }
    };
}

impl RawEnhancementSpec {
    pub(super) fn to_named(&self, name: &str, label: &str) -> Result<NamedEnhancement> {
        let (description, preset) = match self {
            Self::Linear { description, min, max, gamma } => (
                description,
                EnhancementPreset::Linear(validate_stretch(label, *min, *max, gamma.unwrap_or(1.0))?),
            ),
            Self::CiraStretch { description } => (description, EnhancementPreset::CiraStretch),
            Self::PiecewiseLinear { description, xp, fp, min, max, reference_scale_factor } => {
                let pw = match (xp, fp) {
                    (Some(xp), Some(fp)) => PiecewiseLinearStretch::new(
                        xp.clone(),
                        fp.clone(),
                        min.unwrap_or(0.0),
                        max.unwrap_or(100.0),
                        reference_scale_factor.unwrap_or(255.0),
                    )?,
                    (None, None) => PiecewiseLinearStretch::crefl_true_color(),
                    _ => return Err(err_recipe(label, "piecewise_linear requires both 'xp' and 'fp'")),
                };
                (description, EnhancementPreset::PiecewiseLinear(pw))
            }
            Self::Colormap { description, palettes } => {
                let segs: Vec<_> = palettes
                    .iter()
                    .map(|p| ColormapSegmentSpec {
                        palette: p.colors.clone(),
                        min_value: p.min_value,
                        max_value: p.max_value,
                    })
                    .collect();
                (description, EnhancementPreset::Colormap(Colormap::from_segments(&segs)?))
            }
            Self::PerChannel { description, red, green, blue } => (
                description,
                EnhancementPreset::PerChannel {
                    red: validate_stretch(&format!("{label}.red"), red.min, red.max, red.gamma.unwrap_or(1.0))?,
                    green: validate_stretch(&format!("{label}.green"), green.min, green.max, green.gamma.unwrap_or(1.0))?,
                    blue: validate_stretch(&format!("{label}.blue"), blue.min, blue.max, blue.gamma.unwrap_or(1.0))?,
                },
            ),
        };
        Ok(NamedEnhancement {
            name: name.to_string(),
            description: description.clone(),
            preset,
        })
    }
}

impl RawChannelSpec {
    fn inline_stretch(&self, label: &str) -> Result<ChannelStretch> {
        let (min, max, gamma) = match self {
            Self::Plain(p) => (p.min, p.max, p.gamma),
            Self::Tagged(RawTaggedChannel::NirReflectance { min, max, gamma, .. }) => (*min, *max, *gamma),
            Self::Tagged(_) => return Err(err_recipe(label, "stretch parameters unsupported for this channel kind")),
        };
        let min = min.ok_or_else(|| err_recipe(label, "missing 'min'"))?;
        let max = max.ok_or_else(|| err_recipe(label, "missing 'max'"))?;
        validate_stretch(label, min, max, gamma.unwrap_or(1.0))
    }
}

pub(super) enum ResolveError {
    UnmappedAlias(String),
    Fatal(ComposatError),
}

impl From<ComposatError> for ResolveError {
    fn from(e: ComposatError) -> Self { Self::Fatal(e) }
}

type RResult<T> = std::result::Result<T, ResolveError>;

fn err_recipe(label: &str, msg: impl std::fmt::Display) -> ComposatError {
    ComposatError::Recipe(format!("{label}: {msg}"))
}

fn validate_stretch(label: &str, min: f32, max: f32, gamma: f32) -> Result<ChannelStretch> {
    ensure_recipe!(min.is_finite() && max.is_finite(), label, "min/max must be finite (got {min}, {max})");
    ensure_recipe!((max - min).abs() != 0.0, label, "min and max must differ (both {min})");
    ensure_recipe!(gamma.is_finite() && gamma > 0.0, label, "gamma must be finite and > 0 (got {gamma})");
    Ok(ChannelStretch::new(min, max, gamma))
}

fn require<'a, T>(opt: Option<&'a T>, comp: &str, field: &str) -> Result<&'a T> {
    opt.ok_or_else(|| err_recipe(&format!("composite '{comp}'"), format!("missing required '{field}'")))
}

fn validate_unit_rgb(label: &str, name: &str, rgb: [f32; 3]) -> Result<()> {
    ensure_recipe!(rgb.iter().all(|c| c.is_finite() && (0.0..=1.0).contains(c)), label, "{name} values must be in [0, 1] (got {rgb:?})");
    Ok(())
}

impl RecipeRegistry {
    fn resolve_band_ident(&self, label: &str, raw: &str) -> RResult<BandKey> {
        let key = BandKey::parse_ident(raw.trim()).map_err(|e| err_recipe(label, format!("invalid band '{raw}': {e}")))?;
        if let Some(mapped) = self.band_aliases.get(key.as_str()) {
            return Ok(mapped.clone());
        }
        if self.known_aliases.contains(key.as_str()) {
            return Err(ResolveError::UnmappedAlias(key.as_str().to_string()));
        }
        Ok(key)
    }

    fn resolve_expr_str(&self, label: &str, input: &str) -> RResult<ChannelExpr> {
        let expr = ChannelExpr::parse(input).map_err(|e| err_recipe(label, e))?;
        expr.map_bands(|b| self.resolve_band_ident(label, b.as_str()))
    }

    pub(super) fn build_composite(
        &self,
        name: &str,
        raw: &RawCompositeSpec,
        skipped: &BTreeSet<String>,
        skip_unsupported: bool,
    ) -> RResult<CompositeRecipe> {
        let label = format!("composite '{name}'");
        ensure_recipe!(raw.native_resolution_m != Some(0), label, "native_resolution_m must be > 0");
        let kind_tag = raw.kind.ok_or_else(|| err_recipe(&label, "missing required 'type' field"))?;
        let kind = match kind_tag {
            CompositeType::RgbDiff => {
                let (rr, rg, rb) = (require(raw.red.as_ref(), name, "red")?, require(raw.green.as_ref(), name, "green")?, require(raw.blue.as_ref(), name, "blue")?);
                let red = self.resolve_channel(name, "red", rr)?;
                let green = self.resolve_channel(name, "green", rg)?;
                let blue = self.resolve_channel(name, "blue", rb)?;
                let enhancement = match &raw.enhancement {
                    Some(eref) => {
                        let (en, preset) = self.resolve_enhancement_ref(&format!("{label}.enhancement"), eref)?;
                        preset.to_rgb(&en)?
                    }
                    None => RgbEnhancement::PerChannel {
                        red: rr.inline_stretch(&format!("{label}.red"))?,
                        green: rg.inline_stretch(&format!("{label}.green"))?,
                        blue: rb.inline_stretch(&format!("{label}.blue"))?,
                    },
                };
                CompositeKind::RgbDiff { red, green, blue, enhancement }
            }
            CompositeType::SingleBand => {
                let rc = require(raw.channel.as_ref(), name, "channel")?;
                let channel = self.resolve_channel(name, "channel", rc)?;
                let enhancement = match &raw.enhancement {
                    Some(eref) => {
                        let (en, preset) = self.resolve_enhancement_ref(&format!("{label}.enhancement"), eref)?;
                        preset.to_scalar(&en)?
                    }
                    None => ScalarEnhancement::Linear(rc.inline_stretch(&format!("{label}.channel"))?),
                };
                CompositeKind::SingleBand { channel, enhancement }
            }
            CompositeType::TrueColor => CompositeKind::TrueColor(self.resolve_true_color(name, raw)?),
            CompositeType::DayNight => CompositeKind::DayNight(self.resolve_day_night(name, raw, skipped, skip_unsupported)?),
        };
        Ok(CompositeRecipe {
            name: name.to_string(),
            description: raw.description.clone().unwrap_or_default(),
            native_resolution_m: raw.native_resolution_m,
            calibration: raw.calibration.unwrap_or_default(),
            kind,
        })
    }

    fn resolve_true_color(&self, comp_name: &str, raw: &RawCompositeSpec) -> RResult<TrueColorSpec> {
        let comp_label = format!("composite '{comp_name}'");
        let default_mods = raw.modifiers.clone().unwrap_or_default();
        let mods = |list: Option<&[ModifierKind]>| list.map_or_else(|| default_mods.clone(), ToOwned::to_owned);
        let single = |ch_name: &str, raw_ch: &RawChannelSpec| -> RResult<TrueColorBandSpec> {
            let label = format!("{comp_label}.{ch_name}");
            let RawChannelSpec::Plain(p) = raw_ch else {
                return Err(err_recipe(&label, "expected plain band specification").into());
            };
            let s = p.band.as_deref().or(p.expr.as_deref()).ok_or_else(|| err_recipe(&label, "missing 'band' field"))?;
            Ok(TrueColorBandSpec { band: self.resolve_band_ident(&label, s)?, modifiers: mods(p.modifiers.as_deref()) })
        };

        let red = single("red", require(raw.red.as_ref(), comp_name, "red")?)?;
        let blue = single("blue", require(raw.blue.as_ref(), comp_name, "blue")?)?;
        let raw_g = require(raw.green.as_ref(), comp_name, "green")?;
        let gl = format!("{comp_label}.green");
        let band = |s: &str| self.resolve_band_ident(&gl, s);

        let green = match raw_g {
            RawChannelSpec::Plain(_) => TrueColorGreenSpec::Single(single("green", raw_g)?),
            RawChannelSpec::Tagged(RawTaggedChannel::HybridGreen { base, nir, fraction, modifiers }) => {
                let fraction = fraction.unwrap_or(0.15);
                ensure_recipe!(fraction.is_finite() && (0.0..=1.0).contains(&fraction), gl, "hybrid_green fraction must be in [0, 1] (got {fraction})");
                TrueColorGreenSpec::HybridGreen { base: band(base)?, nir: band(nir)?, fraction, modifiers: mods(modifiers.as_deref()) }
            }
            RawChannelSpec::Tagged(RawTaggedChannel::NdviHybridGreen { base, red: rs, nir, ndvi_min, ndvi_max, limits, strength, modifiers }) => {
                let (ndvi_min, ndvi_max, limits, strength) = (ndvi_min.unwrap_or(0.0), ndvi_max.unwrap_or(1.0), limits.unwrap_or([0.15, 0.05]), strength.unwrap_or(3.0));
                ensure_recipe!(ndvi_min.is_finite() && ndvi_max.is_finite() && ndvi_max > ndvi_min, gl, "ndvi_max must be > ndvi_min");
                ensure_recipe!(limits.iter().all(|l| l.is_finite() && (0.0..=1.0).contains(l)), gl, "limits must be in [0, 1] (got {limits:?})");
                ensure_recipe!(strength.is_finite() && strength > 0.0, gl, "strength must be > 0 (got {strength})");
                TrueColorGreenSpec::NdviHybridGreen { base: band(base)?, red: band(rs)?, nir: band(nir)?, ndvi_min, ndvi_max, limits, strength, modifiers: mods(modifiers.as_deref()) }
            }
            RawChannelSpec::Tagged(RawTaggedChannel::SyntheticGreen { red: rs, nir, blue: bs, weights, modifiers }) => {
                let weights = weights.unwrap_or([0.45, 0.10, 0.45]);
                ensure_recipe!(
                    weights.iter().all(|w| w.is_finite() && *w >= 0.0)
                        && weights.iter().sum::<f32>() > 0.0,
                    gl,
                    "synthetic_green weights must be finite, non-negative, and not all zero (got {weights:?})"
                );
                TrueColorGreenSpec::SyntheticGreen { red: band(rs)?, blue: band(bs)?, nir: band(nir)?, weights, modifiers: mods(modifiers.as_deref()) }
            }
            RawChannelSpec::Tagged(RawTaggedChannel::NirReflectance { .. }) => {
                return Err(err_recipe(&gl, "unsupported green channel kind 'nir_reflectance'").into());
            }
        };

        let mut sunz = SunZenithConfig::default();
        if let Some(lim) = raw.sunz_correction_limit {
            ensure_recipe!(lim.is_finite() && lim > 0.0 && lim < 90.0, comp_label, "sunz_correction_limit must be in (0, 90) (got {lim})");
            sunz.correction_limit_deg = lim;
        }
        if let Some(max_sza) = raw.sunz_max_sza {
            ensure_recipe!(max_sza.is_finite() && max_sza > sunz.correction_limit_deg && max_sza <= 180.0, comp_label, "sunz_max_sza must be in ({}, 180] (got {max_sza})", sunz.correction_limit_deg);
            sunz.max_sza_deg = Some(max_sza);
        }

        let mut sunz_reducer = SunZenithReducerConfig::default();
        if let Some(lim) = raw.sunz_reduce_limit {
            ensure_recipe!(lim.is_finite() && lim >= 0.0 && lim < 180.0, comp_label, "sunz_reduce_limit must be in [0, 180) (got {lim})");
            sunz_reducer.correction_limit_deg = lim;
        }
        if let Some(max_sza) = raw.sunz_reduce_max_sza {
            ensure_recipe!(max_sza.is_finite() && max_sza > sunz_reducer.correction_limit_deg && max_sza <= 180.0, comp_label, "sunz_reduce_max_sza must be in ({}, 180] (got {max_sza})", sunz_reducer.correction_limit_deg);
            sunz_reducer.max_sza_deg = max_sza;
        }
        ensure_recipe!(sunz_reducer.max_sza_deg > sunz_reducer.correction_limit_deg, comp_label, "sunz_reduce_max_sza must be > sunz_reduce_limit");
        if let Some(strength) = raw.sunz_reduce_strength {
            ensure_recipe!(strength.is_finite() && strength > 0.0, comp_label, "sunz_reduce_strength must be > 0 (got {strength})");
            sunz_reducer.strength = strength;
        }

        let sharpen = match &raw.sharpen {
            Some(s) => {
                let sl = format!("{comp_label}.sharpen");
                let high_res_band = match s.high_res_band.as_deref() {
                    Some(b) => self.resolve_band_ident(&sl, b)?,
                    None => red.band.clone(),
                };
                let (min_ratio, max_ratio, min_low_res_refl) = (s.min_ratio.unwrap_or(0.0), s.max_ratio.unwrap_or(1.5), s.min_low_res_refl.unwrap_or(1e-3));
                ensure_recipe!(min_ratio.is_finite() && max_ratio.is_finite() && min_ratio >= 0.0 && max_ratio > min_ratio, sl, "require 0 <= min_ratio < max_ratio");
                ensure_recipe!(min_low_res_refl.is_finite() && min_low_res_refl >= 0.0, sl, "min_low_res_refl must be >= 0");
                SharpenSpec { enabled: s.enabled.unwrap_or(true), high_res_band, max_ratio, min_ratio, min_low_res_refl }
            }
            None => SharpenSpec { high_res_band: red.band.clone(), ..SharpenSpec::default() },
        };

        let enhancement = match &raw.enhancement {
            None => RgbEnhancement::CiraStretch,
            Some(eref) => {
                let (en, preset) = self.resolve_enhancement_ref(&format!("{comp_label}.enhancement"), eref)?;
                preset.to_rgb(&en)?
            }
        };

        Ok(TrueColorSpec {
            red, green, blue,
            atmosphere: raw.atmosphere.clone().unwrap_or_else(|| DEFAULT_ATMOSPHERE.to_string()),
            sunz, sunz_reducer, rayleigh: RayleighConfig::default(), sharpen, enhancement,
        })
    }

    fn resolve_day_night(
        &self,
        comp_name: &str,
        raw: &RawCompositeSpec,
        skipped: &BTreeSet<String>,
        skip_unsupported: bool,
    ) -> RResult<DayNightSpec> {
        let comp_label = format!("composite '{comp_name}'");
        let day = if let Some(day_name) = raw.day.as_deref() {
            ensure_recipe!(!raw.has_inline_tc(), comp_label, "'day = \"{day_name}\"' cannot be combined with inline true_color fields");
            let day_name = day_name.trim();
            match self.composites.get(day_name) {
                Some(r) => match &r.kind {
                    CompositeKind::TrueColor(spec) => spec.clone(),
                    _ => return Err(err_recipe(&comp_label, format!("day = '{day_name}' must reference a 'true_color' composite")).into()),
                },
                None if skip_unsupported && skipped.contains(day_name) => return Err(ResolveError::UnmappedAlias(day_name.to_string())),
                None => return Err(err_recipe(&comp_label, format!("day = '{day_name}' references unknown composite")).into()),
            }
        } else {
            self.resolve_true_color(comp_name, raw)?
        };

        let (lim_low_deg, lim_high_deg) = (raw.lim_low.unwrap_or(85.0), raw.lim_high.unwrap_or(88.0));
        ensure_recipe!(
            lim_low_deg.is_finite() && lim_high_deg.is_finite() && (0.0..=180.0).contains(&lim_low_deg) && (0.0..=180.0).contains(&lim_high_deg) && lim_low_deg < lim_high_deg,
            comp_label, "require 0 <= lim_low < lim_high <= 180 (got {lim_low_deg}, {lim_high_deg})"
        );

        let raw_night = require(raw.night.as_ref(), comp_name, "night")?;
        let nl = format!("{comp_label}.night");
        let night = match raw_night {
            RawNightLayerSpec::NightIrAlpha { red, green, blue, alpha, background_rgb } => {
                let bg = background_rgb.unwrap_or([0.0; 3]);
                validate_unit_rgb(&nl, "background_rgb", bg)?;
                NightLayerSpec::NightIrAlpha(NightIrAlphaSpec {
                    red: self.resolve_night_channel(comp_name, "night.red", red)?,
                    green: self.resolve_night_channel(comp_name, "night.green", green)?,
                    blue: self.resolve_night_channel(comp_name, "night.blue", blue)?,
                    alpha: self.resolve_night_channel(comp_name, "night.alpha", alpha)?,
                    background_rgb: bg,
                })
            }
            RawNightLayerSpec::GeoColorNight {
                low_btd, window_band, low_range, low_gamma, low_min_bt_k, low_color_rgb,
                high_bt_min_limits, high_lat_limits, high_bt_max, high_gamma,
                high_stretch_min, high_stretch_max, background_rgb,
            } => {
                let bg = background_rgb.unwrap_or([0.0; 3]);
                let low_range = low_range.unwrap_or([0.0, 4.0]);
                let low_gamma = low_gamma.unwrap_or(1.0);
                let low_min_bt_k = low_min_bt_k.unwrap_or(230.0);
                let low_color_rgb = low_color_rgb.unwrap_or([0.55, 0.75, 0.98]);
                let high_bt_min_limits = high_bt_min_limits.unwrap_or([210.0, 230.0]);
                let high_lat_limits = high_lat_limits.unwrap_or([30.0, 60.0]);
                let high_bt_max = high_bt_max.unwrap_or(300.0);
                let high_gamma = high_gamma.unwrap_or(1.0);
                let high_stretch_min = high_stretch_min.unwrap_or(310.0);
                let high_stretch_max = high_stretch_max.unwrap_or(190.0);
                validate_unit_rgb(&nl, "background_rgb", bg)?;
                validate_unit_rgb(&nl, "low_color_rgb", low_color_rgb)?;
                ensure_recipe!(low_range[0].is_finite() && low_range[1].is_finite() && low_range[1] > low_range[0], nl, "low_range requires hi > lo");
                ensure_recipe!(low_gamma.is_finite() && low_gamma > 0.0, nl, "low_gamma must be > 0");
                ensure_recipe!(low_min_bt_k.is_finite(), nl, "low_min_bt_k must be finite");
                ensure_recipe!(high_lat_limits[0].is_finite() && high_lat_limits[1].is_finite() && high_lat_limits[1] > high_lat_limits[0], nl, "high_lat_limits requires hi > lo");
                ensure_recipe!(high_gamma.is_finite() && high_gamma > 0.0, nl, "high_gamma must be > 0");
                ensure_recipe!(high_stretch_min.is_finite() && high_stretch_max.is_finite() && (high_stretch_max - high_stretch_min).abs() != 0.0, nl, "high_stretch_min/max must be finite and distinct");
                ensure_recipe!(
                    high_bt_min_limits[0].is_finite()
                        && high_bt_min_limits[1].is_finite()
                        && high_bt_min_limits[0] <= high_bt_min_limits[1],
                    nl,
                    "high_bt_min_limits must be finite and non-decreasing (got {high_bt_min_limits:?})"
                );
                ensure_recipe!(high_bt_max.is_finite() && high_bt_min_limits.iter().all(|v| v.is_finite() && high_bt_max > *v), nl, "high_bt_max must exceed high_bt_min_limits");
                NightLayerSpec::GeoColorNight(GeoColorNightSpec {
                    low_btd: self.resolve_expr_str(&format!("{nl}.low_btd"), low_btd)?,
                    window_band: self.resolve_band_ident(&format!("{nl}.window_band"), window_band)?,
                    low_range, low_gamma, low_min_bt_k, low_color_rgb, high_bt_min_limits,
                    high_lat_limits, high_bt_max, high_gamma, high_stretch_min, high_stretch_max, background_rgb: bg,
                })
            }
        };
        Ok(DayNightSpec { day, night, lim_low_deg, lim_high_deg })
    }

    fn resolve_channel_expr<'a>(&self, label: &str, raw: &'a RawChannelSpec) -> RResult<(ChannelExpr, &'a [ModifierKind])> {
        match raw {
            RawChannelSpec::Tagged(RawTaggedChannel::NirReflectance { nir, thermal, co2, sunz_threshold, masking_limit, modifiers, .. }) => {
                let mut config = NirReflectanceConfig::default();
                if let Some(st) = sunz_threshold {
                    ensure_recipe!(st.is_finite() && *st > 0.0 && *st < 90.0, label, "sunz_threshold must be in (0, 90) (got {st})");
                    config.sunz_threshold_deg = *st;
                }
                if let Some(ml) = masking_limit {
                    ensure_recipe!(ml.is_finite() && *ml > 0.0 && *ml <= 180.0, label, "masking_limit must be in (0, 180] (got {ml})");
                    config.masking_limit_deg = Some(*ml);
                }
                let co2_band = match co2.as_deref() { Some(s) => Some(self.resolve_band_ident(label, s)?), None => None };
                Ok((ChannelExpr::NirReflectance { nir_band: self.resolve_band_ident(label, nir)?, thermal_band: self.resolve_band_ident(label, thermal)?, co2_band, config }, modifiers.as_slice()))
            }
            RawChannelSpec::Plain(p) => {
                let expr_str = p.expr.as_deref().ok_or_else(|| err_recipe(label, "missing required 'expr'"))?;
                Ok((self.resolve_expr_str(label, expr_str)?, p.modifiers.as_deref().unwrap_or(&[])))
            }
            RawChannelSpec::Tagged(_) => Err(err_recipe(label, "unsupported channel kind (expected 'nir_reflectance')").into()),
        }
    }

    fn resolve_enhancement_ref(&self, label: &str, raw: &RawEnhancementRef) -> Result<(String, EnhancementPreset)> {
        match raw {
            RawEnhancementRef::Named(name) => {
                let named = self.lookup_enhancement(Some(label), name)?;
                Ok((named.name.clone(), named.preset.clone()))
            }
            RawEnhancementRef::Inline(spec) => {
                let named = spec.to_named(label, label)?;
                Ok((named.name, named.preset))
            }
        }
    }

    fn resolve_channel(&self, comp: &str, ch: &str, raw: &RawChannelSpec) -> RResult<ChannelSpec> {
        let label = format!("composite '{comp}.{ch}'");
        let (expr, raw_mods) = self.resolve_channel_expr(&label, raw)?;
        ensure_recipe!(!raw_mods.contains(&ModifierKind::RayleighCorrected), label, "unsupported modifier 'rayleigh_corrected'");
        Ok(ChannelSpec { expr, modifiers: raw_mods.to_vec() })
    }

    fn resolve_night_channel(&self, comp: &str, ch: &str, raw: &RawChannelSpec) -> RResult<NightChannelSpec> {
        let label = format!("composite '{comp}.{ch}'");
        let (expr, _) = self.resolve_channel_expr(&label, raw)?;
        Ok(NightChannelSpec { expr, stretch: raw.inline_stretch(&label)? })
    }
}
