use std::collections::BTreeSet;

use super::expr::ChannelExpr;
use crate::band::{BandKey, BandMeta, CalibrationTarget, PhysicalQuantity};
use crate::enhancer::{
    ChannelStretch, EnhancementPreset, PixelFormat, RgbEnhancement, ScalarEnhancement,
};
use crate::error::{ComposatError, Result};
use crate::modifier::{
    RayleighConfig, SunZenithConfig, SunZenithReducerConfig, DEFAULT_ATMOSPHERE,
};
use crate::reader::SatelliteDataset;

/// A single physical channel definition (expression + optional angle-aware modifiers).
#[derive(Clone, Debug, PartialEq)]
pub struct ChannelSpec {
    pub expr: ChannelExpr,
    pub modifiers: Vec<ModifierKind>,
}

/// A channel paired with a per-channel linear stretch, used by `night_ir_alpha`.
#[derive(Clone, Debug, PartialEq)]
pub struct NightChannelSpec {
    pub expr: ChannelExpr,
    pub stretch: ChannelStretch,
}

/// Modifier applied to solar channels inside a `true_color` composite.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ModifierKind {
    SunzCorrected,
    RayleighCorrected,
    SunzReduced,
}

/// Single band + modifier chain inside a `true_color` composite.
#[derive(Clone, Debug, PartialEq)]
pub struct TrueColorBandSpec {
    pub band: BandKey,
    pub modifiers: Vec<ModifierKind>,
}

/// Green channel specification for `true_color` (`Single`, `HybridGreen`, `NdviHybridGreen`, or `SyntheticGreen`).
#[derive(Clone, Debug, PartialEq)]
pub enum TrueColorGreenSpec {
    Single(TrueColorBandSpec),
    HybridGreen {
        base: BandKey,
        nir: BandKey,
        fraction: f32,
        modifiers: Vec<ModifierKind>,
    },
    NdviHybridGreen {
        base: BandKey,
        red: BandKey,
        nir: BandKey,
        ndvi_min: f32,
        ndvi_max: f32,
        limits: [f32; 2],
        strength: f32,
        modifiers: Vec<ModifierKind>,
    },
    /// Three-band synthetic green for sensors without a native ~0.51 um green band (ABI, AGRI).
    /// `weights` are ordered `[w_red, w_nir, w_blue]`.
    SyntheticGreen {
        red: BandKey,
        blue: BandKey,
        nir: BandKey,
        weights: [f32; 3],
        modifiers: Vec<ModifierKind>,
    },
}

/// Configuration for optional high-resolution `RatioSharpenedRGB` spatial sharpening.
#[derive(Clone, Debug, PartialEq)]
pub struct SharpenSpec {
    pub enabled: bool,
    pub high_res_band: BandKey,
    pub max_ratio: f32,
    pub min_ratio: f32,
    pub min_low_res_refl: f32,
}

impl Default for SharpenSpec {
    fn default() -> Self {
        Self {
            enabled: false,
            high_res_band: BandKey::new(""),
            max_ratio: 1.5,
            min_ratio: 0.0,
            min_low_res_refl: 1e-3,
        }
    }
}

/// Full specification for a physically corrected true-color composite.
#[derive(Clone, Debug, PartialEq)]
pub struct TrueColorSpec {
    pub red: TrueColorBandSpec,
    pub green: TrueColorGreenSpec,
    pub blue: TrueColorBandSpec,
    pub atmosphere: String,
    pub sunz: SunZenithConfig,
    pub sunz_reducer: SunZenithReducerConfig,
    pub rayleigh: RayleighConfig,
    pub sharpen: SharpenSpec,
    pub enhancement: RgbEnhancement,
}

/// Nighttime IR alpha-composited layer specification (e.g. `true_color_with_night_ir`).
#[derive(Clone, Debug, PartialEq)]
pub struct NightIrAlphaSpec {
    pub red: NightChannelSpec,
    pub green: NightChannelSpec,
    pub blue: NightChannelSpec,
    pub alpha: NightChannelSpec,
    pub background_rgb: [f32; 3],
}

/// Multi-layer nighttime cloud stack (low split-window clouds + latitude-dependent high clouds).
#[derive(Clone, Debug, PartialEq)]
pub struct GeoColorNightSpec {
    pub low_btd: ChannelExpr,
    pub window_band: BandKey,
    pub low_range: [f32; 2],
    pub low_gamma: f32,
    pub low_min_bt_k: f32,
    pub low_color_rgb: [f32; 3],
    pub high_bt_min_limits: [f32; 2],
    pub high_lat_limits: [f32; 2],
    pub high_bt_max: f32,
    pub high_gamma: f32,
    pub high_stretch_min: f32,
    pub high_stretch_max: f32,
    pub background_rgb: [f32; 3],
}

/// Nighttime layer variants used by `CompositeKind::DayNight`.
#[derive(Clone, Debug, PartialEq)]
pub enum NightLayerSpec {
    NightIrAlpha(NightIrAlphaSpec),
    GeoColorNight(GeoColorNightSpec),
}

impl NightLayerSpec {
    pub fn required_bands(&self) -> Vec<BandKey> {
        let mut set = BTreeSet::new();
        match self {
            Self::NightIrAlpha(spec) => {
                for ch in [&spec.red, &spec.green, &spec.blue, &spec.alpha] {
                    for b in ch.expr.required_bands() {
                        set.insert(b);
                    }
                }
            }
            Self::GeoColorNight(spec) => {
                for b in spec.low_btd.required_bands() {
                    set.insert(b);
                }
                set.insert(spec.window_band.clone());
            }
        }
        set.into_iter().collect()
    }
}

/// Day/night cosine-zenith blended composite specification.
#[derive(Clone, Debug, PartialEq)]
pub struct DayNightSpec {
    pub day: TrueColorSpec,
    pub night: NightLayerSpec,
    pub lim_low_deg: f32,
    pub lim_high_deg: f32,
}

/// Strongly-typed composite recipe variants.
#[derive(Clone, Debug, PartialEq)]
pub enum CompositeKind {
    RgbDiff {
        red: ChannelSpec,
        green: ChannelSpec,
        blue: ChannelSpec,
        enhancement: RgbEnhancement,
    },
    SingleBand {
        channel: ChannelSpec,
        enhancement: ScalarEnhancement,
    },
    TrueColor(TrueColorSpec),
    DayNight(DayNightSpec),
}

/// Named enhancement preset registered in `RecipeRegistry`.
#[derive(Clone, Debug, PartialEq)]
pub struct NamedEnhancement {
    pub name: String,
    pub description: String,
    pub preset: EnhancementPreset,
}

/// Validated composite recipe ready for scheduling and evaluation.
#[derive(Clone, Debug, PartialEq)]
pub struct CompositeRecipe {
    pub name: String,
    pub description: String,
    /// Optional native output resolution override in meters.
    pub native_resolution_m: Option<u32>,
    pub calibration: CalibrationTarget,
    pub kind: CompositeKind,
}

impl CompositeRecipe {
    /// True if this recipe has a single scalar physical channel (`CompositeKind::SingleBand`).
    #[inline]
    pub fn is_single_band(&self) -> bool {
        matches!(self.kind, CompositeKind::SingleBand { .. })
    }

    /// True if this recipe produces an uncolored 1-channel raster eligible for `Gray8`
    /// (as opposed to [`is_single_band`](Self::is_single_band), which also includes colormapped single-band recipes).
    #[inline]
    pub fn is_scalar(&self) -> bool {
        matches!(
            &self.kind,
            CompositeKind::SingleBand { enhancement, .. } if !enhancement.is_colormap()
        )
    }

    /// Validate that this recipe (and its enhancement) can be encoded in `format`.
    pub fn validate_format(&self, format: PixelFormat) -> Result<()> {
        match format {
            PixelFormat::Float32 => match &self.kind {
                CompositeKind::SingleBand { .. } => Ok(()),
                _ => Err(ComposatError::Recipe(format!(
                    "composite '{}' is multi-band and cannot be encoded as Float32",
                    self.name
                ))),
            },
            PixelFormat::Gray8 { .. } => match &self.kind {
                CompositeKind::SingleBand { enhancement, .. } if enhancement.is_colormap() => {
                    Err(ComposatError::Recipe(format!(
                        "composite '{}' uses a colormap enhancement and cannot be encoded as Gray8",
                        self.name
                    )))
                }
                CompositeKind::SingleBand { .. } => Ok(()),
                _ => Err(ComposatError::Recipe(format!(
                    "composite '{}' is multi-band and cannot be encoded as Gray8",
                    self.name
                ))),
            },
            PixelFormat::Rgba8 | PixelFormat::Rgb8 { .. } => Ok(()),
        }
    }

    /// Return a clone of this recipe with its visual enhancement replaced by `preset`.
    /// For `DayNight` composites, replaces the daytime `TrueColorSpec` enhancement.
    pub fn with_enhancement(
        &self,
        preset_name: &str,
        preset: &EnhancementPreset,
    ) -> Result<Self> {
        let mut cloned = self.clone();
        match &mut cloned.kind {
            CompositeKind::SingleBand { enhancement, .. } => {
                *enhancement = preset.to_scalar(preset_name)?;
            }
            CompositeKind::RgbDiff { enhancement, .. } => {
                *enhancement = preset.to_rgb(preset_name)?;
            }
            CompositeKind::TrueColor(spec) => {
                spec.enhancement = preset.to_rgb(preset_name)?;
            }
            CompositeKind::DayNight(spec) => {
                spec.day.enhancement = preset.to_rgb(preset_name)?;
            }
        }
        Ok(cloned)
    }

    /// Build a single-band recipe for any discovered satellite band using its `BandMeta`.
    pub fn for_band_meta(meta: &BandMeta) -> Self {
        let (min, max) = match meta.quantity {
            PhysicalQuantity::ReflectancePercent => (0.0, 100.0),
            PhysicalQuantity::Radiance => (0.0, 100.0),
            PhysicalQuantity::BrightnessTemperatureK => {
                let wl = meta.central_wavelength_um;
                if (3.0..5.0).contains(&wl) {
                    (330.0, 200.0)
                } else if (5.5..6.6).contains(&wl) {
                    (260.0, 195.0)
                } else if (6.6..7.1).contains(&wl) {
                    (275.0, 200.0)
                } else if (7.1..8.0).contains(&wl) {
                    (285.0, 205.0)
                } else if (9.0..10.0).contains(&wl) || wl >= 12.8 {
                    (290.0, 195.0)
                } else {
                    (320.0, 190.0)
                }
            }
        };
        Self {
            name: meta.key.as_str().to_string(),
            description: format!("Single-band {} ({})", meta.key, meta.quantity),
            native_resolution_m: Some(meta.nominal_resolution_m),
            calibration: CalibrationTarget::Physical,
            kind: CompositeKind::SingleBand {
                channel: ChannelSpec {
                    expr: ChannelExpr::Band(meta.key.clone()),
                    modifiers: Vec::new(),
                },
                enhancement: ScalarEnhancement::Linear(ChannelStretch::new(min, max, 1.0)),
            },
        }
    }

    /// Sorted, deduplicated list of all input bands required by this composite.
    pub fn required_bands(&self) -> Vec<BandKey> {
        let mut set = BTreeSet::new();
        fn insert_tc_bands(spec: &TrueColorSpec, set: &mut BTreeSet<BandKey>) {
            set.insert(spec.red.band.clone());
            match &spec.green {
                TrueColorGreenSpec::Single(ch) => {
                    set.insert(ch.band.clone());
                }
                TrueColorGreenSpec::HybridGreen { base, nir, .. } => {
                    set.insert(base.clone());
                    set.insert(nir.clone());
                }
                TrueColorGreenSpec::NdviHybridGreen { base, red, nir, .. } => {
                    set.insert(base.clone());
                    set.insert(red.clone());
                    set.insert(nir.clone());
                }
                TrueColorGreenSpec::SyntheticGreen { red, blue, nir, .. } => {
                    set.insert(red.clone());
                    set.insert(blue.clone());
                    set.insert(nir.clone());
                }
            }
            set.insert(spec.blue.band.clone());
            if spec.sharpen.enabled {
                set.insert(spec.sharpen.high_res_band.clone());
            }
        }
        match &self.kind {
            CompositeKind::RgbDiff {
                red, green, blue, ..
            } => {
                for ch in [red, green, blue] {
                    for b in ch.expr.required_bands() {
                        set.insert(b);
                    }
                }
            }
            CompositeKind::SingleBand { channel, .. } => {
                for b in channel.expr.required_bands() {
                    set.insert(b);
                }
            }
            CompositeKind::TrueColor(spec) => {
                insert_tc_bands(spec, &mut set);
            }
            CompositeKind::DayNight(spec) => {
                insert_tc_bands(&spec.day, &mut set);
                for b in spec.night.required_bands() {
                    set.insert(b);
                }
            }
        }
        set.into_iter().collect()
    }

    /// Return the 3.7–3.9 um NIR band referenced by a `NirReflectance` channel expression, if any.
    pub fn nir_reflectance_band(&self) -> Option<&BandKey> {
        fn find_in_expr(expr: &ChannelExpr) -> Option<&BandKey> {
            match expr {
                ChannelExpr::NirReflectance { nir_band, .. } => Some(nir_band),
                _ => None,
            }
        }
        match &self.kind {
            CompositeKind::RgbDiff {
                red, green, blue, ..
            } => find_in_expr(&red.expr)
                .or_else(|| find_in_expr(&green.expr))
                .or_else(|| find_in_expr(&blue.expr)),
            CompositeKind::SingleBand { channel, .. } => find_in_expr(&channel.expr),
            CompositeKind::TrueColor(_) | CompositeKind::DayNight(_) => None,
        }
    }

    /// Calibration target (`Physical` by default, `Radiance` for e.g. `fire_temperature`).
    pub fn calibration_target(&self) -> CalibrationTarget {
        self.calibration
    }

    /// True if any modifier, NIR reflectance, or day/night blending requires observation angles.
    pub fn requires_angles(&self) -> bool {
        match &self.kind {
            CompositeKind::RgbDiff {
                red, green, blue, ..
            } => [red, green, blue]
                .iter()
                .any(|ch| ch.expr.requires_angles() || !ch.modifiers.is_empty()),
            CompositeKind::SingleBand { channel, .. } => {
                channel.expr.requires_angles() || !channel.modifiers.is_empty()
            }
            CompositeKind::TrueColor(spec) => {
                !spec.red.modifiers.is_empty()
                    || !spec.blue.modifiers.is_empty()
                    || match &spec.green {
                        TrueColorGreenSpec::Single(ch) => !ch.modifiers.is_empty(),
                        TrueColorGreenSpec::HybridGreen { modifiers, .. }
                        | TrueColorGreenSpec::NdviHybridGreen { modifiers, .. }
                        | TrueColorGreenSpec::SyntheticGreen { modifiers, .. } => {
                            !modifiers.is_empty()
                        }
                    }
            }
            CompositeKind::DayNight(_) => true,
        }
    }

    /// True if this composite can utilize an optional static nighttime background image.
    pub fn uses_night_background(&self) -> bool {
        matches!(self.kind, CompositeKind::DayNight(_))
    }

    /// Sorted, deduplicated list of bands requiring Rayleigh scattering correction.
    pub fn rayleigh_bands(&self) -> Vec<BandKey> {
        let mut set = BTreeSet::new();
        let tc = match &self.kind {
            CompositeKind::TrueColor(spec) => Some(spec),
            CompositeKind::DayNight(spec) => Some(&spec.day),
            _ => None,
        };
        if let Some(spec) = tc {
            if spec.red.modifiers.contains(&ModifierKind::RayleighCorrected) {
                set.insert(spec.red.band.clone());
            }
            match &spec.green {
                TrueColorGreenSpec::Single(ch) => {
                    if ch.modifiers.contains(&ModifierKind::RayleighCorrected) {
                        set.insert(ch.band.clone());
                    }
                }
                TrueColorGreenSpec::HybridGreen {
                    base, modifiers, ..
                } => {
                    if modifiers.contains(&ModifierKind::RayleighCorrected) {
                        set.insert(base.clone());
                    }
                }
                TrueColorGreenSpec::NdviHybridGreen {
                    base,
                    red,
                    modifiers,
                    ..
                } => {
                    if modifiers.contains(&ModifierKind::RayleighCorrected) {
                        set.insert(base.clone());
                        set.insert(red.clone());
                    }
                }
                TrueColorGreenSpec::SyntheticGreen {
                    red,
                    blue,
                    modifiers,
                    ..
                } => {
                    // Rayleigh applies to red and blue only, never to the NIR band.
                    if modifiers.contains(&ModifierKind::RayleighCorrected) {
                        set.insert(red.clone());
                        set.insert(blue.clone());
                    }
                }
            }
            if spec.blue.modifiers.contains(&ModifierKind::RayleighCorrected) {
                set.insert(spec.blue.band.clone());
            }
        }
        set.into_iter().collect()
    }

    /// Returns the atmosphere identifier if this recipe uses Rayleigh correction.
    pub fn atmosphere(&self) -> &str {
        match &self.kind {
            CompositeKind::TrueColor(spec) => &spec.atmosphere,
            CompositeKind::DayNight(spec) => &spec.day.atmosphere,
            _ => DEFAULT_ATMOSPHERE,
        }
    }

    /// True if this composite enables ratio sharpening when rendered at high resolution.
    pub fn sharpen_enabled(&self) -> bool {
        match &self.kind {
            CompositeKind::TrueColor(spec) => spec.sharpen.enabled,
            CompositeKind::DayNight(spec) => spec.day.sharpen.enabled,
            _ => false,
        }
    }

    /// Resolve the default native output resolution in meters using metadata from `dataset`.
    pub fn default_native_resolution_m_for(&self, dataset: &dyn SatelliteDataset) -> u32 {
        if let Some(res) = self.native_resolution_m {
            return res;
        }
        self.required_bands()
            .iter()
            .filter_map(|b| dataset.band_meta(b).ok().map(|m| m.nominal_resolution_m))
            .min()
            .unwrap_or(2000)
    }
}
