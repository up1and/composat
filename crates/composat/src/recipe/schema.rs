use std::collections::BTreeMap;

use serde::Deserialize;

use crate::enhancer::{
    ChannelStretch, Colormap, ColormapSegmentSpec, EnhancementPreset, PiecewiseLinearStretch,
};
use crate::error::{ComposatError, Result};

#[derive(Debug, Default, Deserialize)]
pub(super) struct SensorsFile {
    #[serde(default)]
    pub(super) sensors: BTreeMap<String, RawSensorConfig>,
}

#[derive(Debug, Default, Deserialize)]
pub(super) struct RawSensorConfig {
    #[serde(default)]
    pub(super) bands: BTreeMap<String, String>,
    #[serde(default)]
    pub(super) overrides: BTreeMap<String, RawCompositePatch>,
}

#[derive(Debug, Default, Deserialize)]
pub(super) struct RecipeFile {
    #[serde(default)]
    pub(super) bands: BTreeMap<String, String>,
    #[serde(default)]
    pub(super) enhancements: BTreeMap<String, RawEnhancementSpec>,
    #[serde(default)]
    pub(super) composites: BTreeMap<String, RawCompositeSpec>,
}

#[derive(Clone, Debug, Deserialize)]
pub(super) struct RawStretchParams {
    pub(super) min: f32,
    pub(super) max: f32,
    #[serde(default = "default_gamma")]
    pub(super) gamma: f32,
}

#[derive(Clone, Debug, Deserialize)]
pub(super) struct RawEnhancementSpec {
    pub(super) kind: String,
    #[serde(default)]
    pub(super) description: String,
    pub(super) min: Option<f32>,
    pub(super) max: Option<f32>,
    pub(super) gamma: Option<f32>,
    pub(super) xp: Option<Vec<f32>>,
    pub(super) fp: Option<Vec<f32>>,
    pub(super) reference_scale_factor: Option<f32>,
    pub(super) palettes: Option<Vec<RawPaletteSegment>>,
    pub(super) red: Option<RawStretchParams>,
    pub(super) green: Option<RawStretchParams>,
    pub(super) blue: Option<RawStretchParams>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub(super) enum RawEnhancementRef {
    Named(String),
    Inline(RawEnhancementSpec),
}

#[derive(Debug, Deserialize)]
pub(super) struct RawSharpenSpec {
    #[serde(default = "default_true")]
    pub(super) enabled: bool,
    pub(super) high_res_band: Option<String>,
    pub(super) max_ratio: Option<f32>,
    pub(super) min_ratio: Option<f32>,
    pub(super) min_low_res_refl: Option<f32>,
}

#[derive(Debug, Deserialize)]
pub(super) struct RawNightLayerSpec {
    pub(super) kind: String,
    // night_ir_alpha fields
    pub(super) red: Option<RawChannelSpec>,
    pub(super) green: Option<RawChannelSpec>,
    pub(super) blue: Option<RawChannelSpec>,
    pub(super) alpha: Option<RawChannelSpec>,
    pub(super) background_rgb: Option<[f32; 3]>,
    // geo_color_night fields
    pub(super) low_btd: Option<String>,
    pub(super) window_band: Option<String>,
    pub(super) low_range: Option<[f32; 2]>,
    pub(super) low_gamma: Option<f32>,
    pub(super) low_min_bt_k: Option<f32>,
    pub(super) low_color_rgb: Option<[f32; 3]>,
    pub(super) high_bt_min_limits: Option<[f32; 2]>,
    pub(super) high_lat_limits: Option<[f32; 2]>,
    pub(super) high_bt_max: Option<f32>,
    pub(super) high_gamma: Option<f32>,
    pub(super) high_stretch_min: Option<f32>,
    pub(super) high_stretch_max: Option<f32>,
}

#[derive(Clone, Debug, Deserialize)]
pub(super) struct RawPaletteSegment {
    pub(super) colors: String,
    pub(super) min_value: f32,
    pub(super) max_value: f32,
}

#[derive(Debug, Deserialize)]
pub(super) struct RawCompositeSpec {
    #[serde(rename = "type")]
    pub(super) kind: String,
    #[serde(default)]
    pub(super) description: String,
    pub(super) native_resolution_m: Option<u32>,
    pub(super) calibration: Option<String>,
    pub(super) modifiers: Option<Vec<String>>,
    pub(super) day: Option<String>,
    pub(super) red: Option<RawChannelSpec>,
    pub(super) green: Option<RawChannelSpec>,
    pub(super) blue: Option<RawChannelSpec>,
    pub(super) channel: Option<RawChannelSpec>,
    pub(super) atmosphere: Option<String>,
    pub(super) sharpen: Option<RawSharpenSpec>,
    pub(super) enhancement: Option<RawEnhancementRef>,
    pub(super) sunz_correction_limit: Option<f32>,
    pub(super) sunz_max_sza: Option<f32>,
    pub(super) sunz_reduce_limit: Option<f32>,
    pub(super) sunz_reduce_max_sza: Option<f32>,
    pub(super) sunz_reduce_strength: Option<f32>,
    // day_night fields
    pub(super) lim_low: Option<f32>,
    pub(super) lim_high: Option<f32>,
    pub(super) night: Option<RawNightLayerSpec>,
}

#[derive(Debug, Default, Deserialize)]
pub(super) struct RawCompositePatch {
    #[serde(rename = "type")]
    pub(super) kind: Option<String>,
    pub(super) description: Option<String>,
    pub(super) native_resolution_m: Option<u32>,
    pub(super) calibration: Option<String>,
    pub(super) modifiers: Option<Vec<String>>,
    pub(super) day: Option<String>,
    pub(super) red: Option<RawChannelSpec>,
    pub(super) green: Option<RawChannelSpec>,
    pub(super) blue: Option<RawChannelSpec>,
    pub(super) channel: Option<RawChannelSpec>,
    pub(super) atmosphere: Option<String>,
    pub(super) sharpen: Option<RawSharpenSpec>,
    pub(super) enhancement: Option<RawEnhancementRef>,
    pub(super) sunz_correction_limit: Option<f32>,
    pub(super) sunz_max_sza: Option<f32>,
    pub(super) sunz_reduce_limit: Option<f32>,
    pub(super) sunz_reduce_max_sza: Option<f32>,
    pub(super) sunz_reduce_strength: Option<f32>,
    pub(super) lim_low: Option<f32>,
    pub(super) lim_high: Option<f32>,
    pub(super) night: Option<RawNightLayerSpec>,
}

impl RawCompositeSpec {
    pub(super) fn apply_patch(&mut self, patch: RawCompositePatch) {
        if let Some(v) = patch.kind {
            self.kind = v;
        }
        if let Some(v) = patch.description {
            self.description = v;
        }
        if let Some(v) = patch.native_resolution_m {
            self.native_resolution_m = Some(v);
        }
        if let Some(v) = patch.calibration {
            self.calibration = Some(v);
        }
        if let Some(v) = patch.modifiers {
            self.modifiers = Some(v);
        }
        if let Some(v) = patch.day {
            self.day = Some(v);
        }
        if let Some(v) = patch.red {
            self.red = Some(v);
        }
        if let Some(v) = patch.green {
            self.green = Some(v);
        }
        if let Some(v) = patch.blue {
            self.blue = Some(v);
        }
        if let Some(v) = patch.channel {
            self.channel = Some(v);
        }
        if let Some(v) = patch.atmosphere {
            self.atmosphere = Some(v);
        }
        if let Some(v) = patch.sharpen {
            self.sharpen = Some(v);
        }
        if let Some(v) = patch.enhancement {
            self.enhancement = Some(v);
        }
        if let Some(v) = patch.sunz_correction_limit {
            self.sunz_correction_limit = Some(v);
        }
        if let Some(v) = patch.sunz_max_sza {
            self.sunz_max_sza = Some(v);
        }
        if let Some(v) = patch.sunz_reduce_limit {
            self.sunz_reduce_limit = Some(v);
        }
        if let Some(v) = patch.sunz_reduce_max_sza {
            self.sunz_reduce_max_sza = Some(v);
        }
        if let Some(v) = patch.sunz_reduce_strength {
            self.sunz_reduce_strength = Some(v);
        }
        if let Some(v) = patch.lim_low {
            self.lim_low = Some(v);
        }
        if let Some(v) = patch.lim_high {
            self.lim_high = Some(v);
        }
        if let Some(v) = patch.night {
            self.night = Some(v);
        }
    }

    pub(super) fn from_patch(name: &str, patch: RawCompositePatch) -> Result<Self> {
        let kind = patch.kind.ok_or_else(|| {
            ComposatError::Recipe(format!(
                "sensor override '{name}': new composite requires a 'type' field"
            ))
        })?;
        Ok(Self {
            kind,
            description: patch.description.unwrap_or_default(),
            native_resolution_m: patch.native_resolution_m,
            calibration: patch.calibration,
            modifiers: patch.modifiers,
            day: patch.day,
            red: patch.red,
            green: patch.green,
            blue: patch.blue,
            channel: patch.channel,
            atmosphere: patch.atmosphere,
            sharpen: patch.sharpen,
            enhancement: patch.enhancement,
            sunz_correction_limit: patch.sunz_correction_limit,
            sunz_max_sza: patch.sunz_max_sza,
            sunz_reduce_limit: patch.sunz_reduce_limit,
            sunz_reduce_max_sza: patch.sunz_reduce_max_sza,
            sunz_reduce_strength: patch.sunz_reduce_strength,
            lim_low: patch.lim_low,
            lim_high: patch.lim_high,
            night: patch.night,
        })
    }
}

#[derive(Clone, Debug, Deserialize)]
pub(super) struct RawChannelSpec {
    pub(super) expr: Option<String>,
    pub(super) min: Option<f32>,
    pub(super) max: Option<f32>,
    pub(super) gamma: Option<f32>,
    pub(super) band: Option<String>,
    pub(super) kind: Option<String>,
    pub(super) base: Option<String>,
    pub(super) red: Option<String>,
    pub(super) blue: Option<String>,
    pub(super) nir: Option<String>,
    pub(super) thermal: Option<String>,
    pub(super) co2: Option<String>,
    pub(super) weights: Option<[f32; 3]>,
    pub(super) sunz_threshold: Option<f32>,
    pub(super) masking_limit: Option<f32>,
    pub(super) fraction: Option<f32>,
    pub(super) ndvi_min: Option<f32>,
    pub(super) ndvi_max: Option<f32>,
    pub(super) limits: Option<[f32; 2]>,
    pub(super) strength: Option<f32>,
    pub(super) modifiers: Option<Vec<String>>,
}

fn default_gamma() -> f32 {
    1.0
}

fn default_true() -> bool {
    true
}

pub(super) fn validate_stretch(label: &str, stretch: ChannelStretch) -> Result<ChannelStretch> {
    if !stretch.min.is_finite() || !stretch.max.is_finite() {
        return Err(ComposatError::Recipe(format!(
            "{label}: min/max must be finite (got min={}, max={})",
            stretch.min, stretch.max
        )));
    }
    if (stretch.max - stretch.min).abs() == 0.0 {
        return Err(ComposatError::Recipe(format!(
            "{label}: min and max must differ (both {})",
            stretch.min
        )));
    }
    if !stretch.gamma.is_finite() || stretch.gamma <= 0.0 {
        return Err(ComposatError::Recipe(format!(
            "{label}: gamma must be finite and > 0 (got {})",
            stretch.gamma
        )));
    }
    Ok(stretch)
}

pub(super) fn parse_enhancement_spec(label: &str, raw: &RawEnhancementSpec) -> Result<EnhancementPreset> {
    match raw.kind.trim() {
        "linear" => {
            let min = raw.min.ok_or_else(|| {
                ComposatError::Recipe(format!("{label}: linear enhancement requires 'min'"))
            })?;
            let max = raw.max.ok_or_else(|| {
                ComposatError::Recipe(format!("{label}: linear enhancement requires 'max'"))
            })?;
            let stretch = validate_stretch(
                label,
                ChannelStretch {
                    min,
                    max,
                    gamma: raw.gamma.unwrap_or(1.0),
                },
            )?;
            Ok(EnhancementPreset::Linear(stretch))
        }
        "cira_stretch" => Ok(EnhancementPreset::CiraStretch),
        "piecewise_linear" => {
            let pw = match (&raw.xp, &raw.fp) {
                (Some(xp), Some(fp)) => PiecewiseLinearStretch::new(
                    xp.clone(),
                    fp.clone(),
                    raw.min.unwrap_or(0.0),
                    raw.max.unwrap_or(100.0),
                    raw.reference_scale_factor.unwrap_or(255.0),
                )?,
                (None, None) => PiecewiseLinearStretch::crefl_true_color(),
                _ => {
                    return Err(ComposatError::Recipe(format!(
                        "{label}: piecewise_linear requires both 'xp' and 'fp' (or neither for default)"
                    )));
                }
            };
            Ok(EnhancementPreset::PiecewiseLinear(pw))
        }
        "colormap" => {
            let raw_pals = raw.palettes.as_ref().ok_or_else(|| {
                ComposatError::Recipe(format!("{label}: colormap enhancement requires 'palettes'"))
            })?;
            let segments: Vec<ColormapSegmentSpec> = raw_pals
                .iter()
                .map(|p| ColormapSegmentSpec {
                    palette: p.colors.clone(),
                    min_value: p.min_value,
                    max_value: p.max_value,
                })
                .collect();
            let colormap = Colormap::from_segments(&segments)?;
            Ok(EnhancementPreset::Colormap(colormap))
        }
        "per_channel" => {
            let conv = |ch: &str, p: Option<&RawStretchParams>| -> Result<ChannelStretch> {
                let p = p.ok_or_else(|| {
                    ComposatError::Recipe(format!(
                        "{label}: per_channel enhancement requires '{ch}'"
                    ))
                })?;
                validate_stretch(
                    &format!("{label}.{ch}"),
                    ChannelStretch {
                        min: p.min,
                        max: p.max,
                        gamma: p.gamma,
                    },
                )
            };
            Ok(EnhancementPreset::PerChannel {
                red: conv("red", raw.red.as_ref())?,
                green: conv("green", raw.green.as_ref())?,
                blue: conv("blue", raw.blue.as_ref())?,
            })
        }
        other => Err(ComposatError::Recipe(format!(
            "{label}: unknown enhancement kind '{other}' (expected 'linear', 'cira_stretch', 'piecewise_linear', 'colormap', or 'per_channel')"
        ))),
    }
}

pub(super) fn parse_inline_stretch(label: &str, raw: &RawChannelSpec) -> Result<ChannelStretch> {
    let min = raw
        .min
        .ok_or_else(|| ComposatError::Recipe(format!("{label}: missing 'min'")))?;
    let max = raw
        .max
        .ok_or_else(|| ComposatError::Recipe(format!("{label}: missing 'max'")))?;
    validate_stretch(
        label,
        ChannelStretch {
            min,
            max,
            gamma: raw.gamma.unwrap_or(1.0),
        },
    )
}
