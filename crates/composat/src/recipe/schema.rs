use std::collections::BTreeMap;

use serde::Deserialize;

use super::types::ModifierKind;
use crate::band::CalibrationTarget;

#[derive(Copy, Clone, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum CompositeType {
    RgbDiff,
    SingleBand,
    TrueColor,
    DayNight,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct SensorsFile {
    #[serde(default)]
    pub(super) sensors: BTreeMap<String, RawSensorConfig>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct RawSensorConfig {
    #[serde(default)]
    pub(super) bands: BTreeMap<String, String>,
    #[serde(default)]
    pub(super) overrides: BTreeMap<String, RawCompositeSpec>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct RecipeFile {
    #[serde(default)]
    pub(super) bands: BTreeMap<String, String>,
    #[serde(default)]
    pub(super) enhancements: BTreeMap<String, RawEnhancementSpec>,
    #[serde(default)]
    pub(super) composites: BTreeMap<String, RawCompositeSpec>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct RawStretchParams {
    pub(super) min: f32,
    pub(super) max: f32,
    pub(super) gamma: Option<f32>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct RawPaletteSegment {
    pub(super) colors: String,
    pub(super) min_value: f32,
    pub(super) max_value: f32,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub(super) enum RawEnhancementSpec {
    Linear { #[serde(default)] description: String, min: f32, max: f32, gamma: Option<f32> },
    CiraStretch { #[serde(default)] description: String },
    PiecewiseLinear {
        #[serde(default)] description: String,
        xp: Option<Vec<f32>>,
        fp: Option<Vec<f32>>,
        min: Option<f32>,
        max: Option<f32>,
        reference_scale_factor: Option<f32>,
    },
    Colormap { #[serde(default)] description: String, palettes: Vec<RawPaletteSegment> },
    PerChannel {
        #[serde(default)] description: String,
        red: RawStretchParams,
        green: RawStretchParams,
        blue: RawStretchParams,
    },
}

#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub(super) enum RawEnhancementRef {
    Named(String),
    Inline(RawEnhancementSpec),
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct RawSharpenSpec {
    pub(super) enabled: Option<bool>,
    pub(super) high_res_band: Option<String>,
    pub(super) max_ratio: Option<f32>,
    pub(super) min_ratio: Option<f32>,
    pub(super) min_low_res_refl: Option<f32>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub(super) enum RawNightLayerSpec {
    NightIrAlpha {
        red: RawChannelSpec,
        green: RawChannelSpec,
        blue: RawChannelSpec,
        alpha: RawChannelSpec,
        background_rgb: Option<[f32; 3]>,
    },
    GeoColorNight {
        low_btd: String,
        window_band: String,
        low_range: Option<[f32; 2]>,
        low_gamma: Option<f32>,
        low_min_bt_k: Option<f32>,
        low_color_rgb: Option<[f32; 3]>,
        high_bt_min_limits: Option<[f32; 2]>,
        high_lat_limits: Option<[f32; 2]>,
        high_bt_max: Option<f32>,
        high_gamma: Option<f32>,
        high_stretch_min: Option<f32>,
        high_stretch_max: Option<f32>,
        background_rgb: Option<[f32; 3]>,
    },
}

#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub(super) enum RawTaggedChannel {
    NirReflectance {
        nir: String,
        thermal: String,
        co2: Option<String>,
        sunz_threshold: Option<f32>,
        masking_limit: Option<f32>,
        min: Option<f32>,
        max: Option<f32>,
        gamma: Option<f32>,
        #[serde(default)]
        modifiers: Vec<ModifierKind>,
    },
    HybridGreen { base: String, nir: String, fraction: Option<f32>, modifiers: Option<Vec<ModifierKind>> },
    NdviHybridGreen {
        base: String,
        red: String,
        nir: String,
        ndvi_min: Option<f32>,
        ndvi_max: Option<f32>,
        limits: Option<[f32; 2]>,
        strength: Option<f32>,
        modifiers: Option<Vec<ModifierKind>>,
    },
    SyntheticGreen {
        red: String,
        nir: String,
        blue: String,
        weights: Option<[f32; 3]>,
        modifiers: Option<Vec<ModifierKind>>,
    },
}

/// Intentionally omits `kind` so invalid `kind` values fail both variants under `deny_unknown_fields`.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct RawPlainChannel {
    pub(super) expr: Option<String>,
    pub(super) band: Option<String>,
    pub(super) min: Option<f32>,
    pub(super) max: Option<f32>,
    pub(super) gamma: Option<f32>,
    pub(super) modifiers: Option<Vec<ModifierKind>>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub(super) enum RawChannelSpec {
    Tagged(RawTaggedChannel),
    Plain(RawPlainChannel),
}

macro_rules! define_raw_composite_spec {
    ( $( $(#[$meta:meta])* $field:ident : $ty:ty ),* $(,)? ) => {
        #[derive(Clone, Debug, Default, Deserialize)]
        #[serde(deny_unknown_fields)]
        pub(super) struct RawCompositeSpec { $( $(#[$meta])* pub(super) $field: Option<$ty>, )* }
        impl RawCompositeSpec {
            pub(super) fn apply_patch(&mut self, patch: Self) {
                $( if patch.$field.is_some() { self.$field = patch.$field; } )*
            }
        }
    };
}

define_raw_composite_spec! {
    #[serde(rename = "type")] kind: CompositeType,
    description: String,
    native_resolution_m: u32,
    calibration: CalibrationTarget,
    modifiers: Vec<ModifierKind>,
    day: String,
    red: RawChannelSpec,
    green: RawChannelSpec,
    blue: RawChannelSpec,
    channel: RawChannelSpec,
    atmosphere: String,
    sharpen: RawSharpenSpec,
    enhancement: RawEnhancementRef,
    sunz_correction_limit: f32,
    sunz_max_sza: f32,
    sunz_reduce_limit: f32,
    sunz_reduce_max_sza: f32,
    sunz_reduce_strength: f32,
    lim_low: f32,
    lim_high: f32,
    night: RawNightLayerSpec,
}

impl RawCompositeSpec {
    pub(super) fn has_inline_tc(&self) -> bool {
        self.red.is_some() || self.green.is_some() || self.blue.is_some()
            || self.modifiers.is_some() || self.atmosphere.is_some()
            || self.sharpen.is_some() || self.enhancement.is_some()
            || self.sunz_correction_limit.is_some() || self.sunz_max_sza.is_some()
            || self.sunz_reduce_limit.is_some() || self.sunz_reduce_max_sza.is_some()
            || self.sunz_reduce_strength.is_some()
    }
}
