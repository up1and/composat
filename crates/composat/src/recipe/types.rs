use std::collections::BTreeSet;

use super::expr::ChannelExpr;
use crate::band::{BandKey, BandMeta, CalibrationTarget, PhysicalQuantity};
use crate::enhancer::{ChannelStretch, EnhancementPreset, PixelFormat, RgbEnhancement, ScalarEnhancement};
use crate::error::{ComposatError, Result};
use crate::modifier::{RayleighConfig, SunZenithConfig, SunZenithReducerConfig, DEFAULT_ATMOSPHERE};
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
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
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
    HybridGreen { base: BandKey, nir: BandKey, fraction: f32, modifiers: Vec<ModifierKind> },
    NdviHybridGreen {
        base: BandKey, red: BandKey, nir: BandKey,
        ndvi_min: f32, ndvi_max: f32, limits: [f32; 2], strength: f32,
        modifiers: Vec<ModifierKind>,
    },
    /// Three-band synthetic green for sensors without a native ~0.51 um green band (`weights`: `[r, nir, b]`).
    SyntheticGreen { red: BandKey, blue: BandKey, nir: BandKey, weights: [f32; 3], modifiers: Vec<ModifierKind> },
}

impl TrueColorGreenSpec {
    fn modifiers(&self) -> &[ModifierKind] {
        match self {
            Self::Single(ch) => &ch.modifiers,
            Self::HybridGreen { modifiers, .. }
            | Self::NdviHybridGreen { modifiers, .. }
            | Self::SyntheticGreen { modifiers, .. } => modifiers,
        }
    }

    fn push_bands(&self, set: &mut BTreeSet<BandKey>) {
        match self {
            Self::Single(ch) => { set.insert(ch.band.clone()); }
            Self::HybridGreen { base, nir, .. } => set.extend([base.clone(), nir.clone()]),
            Self::NdviHybridGreen { base, red, nir, .. } => set.extend([base.clone(), red.clone(), nir.clone()]),
            Self::SyntheticGreen { red, blue, nir, .. } => set.extend([red.clone(), blue.clone(), nir.clone()]),
        }
    }

    fn push_rayleigh_bands(&self, set: &mut BTreeSet<BandKey>) {
        if !self.modifiers().contains(&ModifierKind::RayleighCorrected) {
            return;
        }
        match self {
            Self::Single(ch) => { set.insert(ch.band.clone()); }
            Self::HybridGreen { base, .. } => { set.insert(base.clone()); }
            Self::NdviHybridGreen { base, red, .. } => set.extend([base.clone(), red.clone()]),
            // Rayleigh applies to red and blue only, never to the NIR band.
            Self::SyntheticGreen { red, blue, .. } => set.extend([red.clone(), blue.clone()]),
        }
    }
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
        Self { enabled: false, high_res_band: BandKey::new(""), max_ratio: 1.5, min_ratio: 0.0, min_low_res_refl: 1e-3 }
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

impl TrueColorSpec {
    fn push_required_bands(&self, set: &mut BTreeSet<BandKey>) {
        set.extend([self.red.band.clone(), self.blue.band.clone()]);
        self.green.push_bands(set);
        if self.sharpen.enabled {
            set.insert(self.sharpen.high_res_band.clone());
        }
    }

    fn push_rayleigh_bands(&self, set: &mut BTreeSet<BandKey>) {
        for ch in [&self.red, &self.blue] {
            if ch.modifiers.contains(&ModifierKind::RayleighCorrected) {
                set.insert(ch.band.clone());
            }
        }
        self.green.push_rayleigh_bands(set);
    }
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
            Self::NightIrAlpha(s) => {
                for ch in [&s.red, &s.green, &s.blue, &s.alpha] {
                    set.extend(ch.expr.required_bands());
                }
            }
            Self::GeoColorNight(s) => {
                set.extend(s.low_btd.required_bands());
                set.insert(s.window_band.clone());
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
    RgbDiff { red: ChannelSpec, green: ChannelSpec, blue: ChannelSpec, enhancement: RgbEnhancement },
    SingleBand { channel: ChannelSpec, enhancement: ScalarEnhancement },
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
    #[inline]
    fn true_color(&self) -> Option<&TrueColorSpec> {
        match &self.kind {
            CompositeKind::TrueColor(spec) => Some(spec),
            CompositeKind::DayNight(spec) => Some(&spec.day),
            _ => None,
        }
    }

    #[inline]
    pub fn is_single_band(&self) -> bool {
        matches!(self.kind, CompositeKind::SingleBand { .. })
    }

    #[inline]
    pub fn is_scalar(&self) -> bool {
        matches!(&self.kind, CompositeKind::SingleBand { enhancement, .. } if !enhancement.is_colormap())
    }

    /// Validate that this recipe (and its enhancement) can be encoded in `format`.
    pub fn validate_format(&self, format: PixelFormat) -> Result<()> {
        match (format, &self.kind) {
            (PixelFormat::Rgba8 | PixelFormat::Rgb8 { .. }, _)
            | (PixelFormat::Float32, CompositeKind::SingleBand { .. }) => Ok(()),
            (PixelFormat::Gray8 { .. }, CompositeKind::SingleBand { enhancement, .. })
                if !enhancement.is_colormap() => Ok(()),
            (PixelFormat::Gray8 { .. }, CompositeKind::SingleBand { .. }) => Err(ComposatError::Recipe(format!(
                "composite '{}' uses a colormap enhancement and cannot be encoded as Gray8", self.name
            ))),
            (fmt, _) => Err(ComposatError::Recipe(format!(
                "composite '{}' is multi-band and cannot be encoded as {fmt:?}", self.name
            ))),
        }
    }

    /// Return a clone of this recipe with its visual enhancement replaced by `preset`.
    pub fn with_enhancement(&self, preset_name: &str, preset: &EnhancementPreset) -> Result<Self> {
        let mut cloned = self.clone();
        match &mut cloned.kind {
            CompositeKind::SingleBand { enhancement, .. } => *enhancement = preset.to_scalar(preset_name)?,
            CompositeKind::RgbDiff { enhancement, .. } => *enhancement = preset.to_rgb(preset_name)?,
            CompositeKind::TrueColor(spec) => spec.enhancement = preset.to_rgb(preset_name)?,
            CompositeKind::DayNight(spec) => spec.day.enhancement = preset.to_rgb(preset_name)?,
        }
        Ok(cloned)
    }

    /// Build a single-band recipe for any discovered satellite band using its `BandMeta`.
    pub fn for_band_meta(meta: &BandMeta) -> Self {
        let (min, max) = match meta.quantity {
            PhysicalQuantity::ReflectancePercent | PhysicalQuantity::Radiance => (0.0, 100.0),
            PhysicalQuantity::BrightnessTemperatureK => match meta.central_wavelength_um {
                wl if (3.0..5.0).contains(&wl) => (330.0, 200.0),
                wl if (5.5..6.6).contains(&wl) => (260.0, 195.0),
                wl if (6.6..7.1).contains(&wl) => (275.0, 200.0),
                wl if (7.1..8.0).contains(&wl) => (285.0, 205.0),
                wl if (9.0..10.0).contains(&wl) || wl >= 12.8 => (290.0, 195.0),
                _ => (320.0, 190.0),
            },
        };
        Self {
            name: meta.key.as_str().to_string(),
            description: format!("Single-band {} ({})", meta.key, meta.quantity),
            native_resolution_m: Some(meta.nominal_resolution_m),
            calibration: CalibrationTarget::Physical,
            kind: CompositeKind::SingleBand {
                channel: ChannelSpec { expr: ChannelExpr::Band(meta.key.clone()), modifiers: Vec::new() },
                enhancement: ScalarEnhancement::Linear(ChannelStretch::new(min, max, 1.0)),
            },
        }
    }

    /// Sorted, deduplicated list of all input bands required by this composite.
    pub fn required_bands(&self) -> Vec<BandKey> {
        let mut set = BTreeSet::new();
        match &self.kind {
            CompositeKind::RgbDiff { red, green, blue, .. } => {
                for ch in [red, green, blue] { set.extend(ch.expr.required_bands()); }
            }
            CompositeKind::SingleBand { channel, .. } => set.extend(channel.expr.required_bands()),
            CompositeKind::TrueColor(spec) => spec.push_required_bands(&mut set),
            CompositeKind::DayNight(spec) => {
                spec.day.push_required_bands(&mut set);
                set.extend(spec.night.required_bands());
            }
        }
        set.into_iter().collect()
    }

    /// Return the 3.7–3.9 um NIR band referenced by a `NirReflectance` channel expression, if any.
    pub fn nir_reflectance_band(&self) -> Option<&BandKey> {
        fn find(expr: &ChannelExpr) -> Option<&BandKey> {
            match expr {
                ChannelExpr::NirReflectance { nir_band, .. } => Some(nir_band),
                _ => None,
            }
        }
        match &self.kind {
            CompositeKind::RgbDiff { red, green, blue, .. } => [red, green, blue].into_iter().find_map(|c| find(&c.expr)),
            CompositeKind::SingleBand { channel, .. } => find(&channel.expr),
            CompositeKind::TrueColor(_) | CompositeKind::DayNight(_) => None,
        }
    }

    #[inline]
    pub fn calibration_target(&self) -> CalibrationTarget { self.calibration }

    /// True if any modifier, NIR reflectance, or day/night blending requires observation angles.
    pub fn requires_angles(&self) -> bool {
        match &self.kind {
            CompositeKind::RgbDiff { red, green, blue, .. } => [red, green, blue].iter().any(|c| c.expr.requires_angles() || !c.modifiers.is_empty()),
            CompositeKind::SingleBand { channel, .. } => channel.expr.requires_angles() || !channel.modifiers.is_empty(),
            CompositeKind::TrueColor(s) => !s.red.modifiers.is_empty() || !s.blue.modifiers.is_empty() || !s.green.modifiers().is_empty(),
            CompositeKind::DayNight(_) => true,
        }
    }

    #[inline]
    pub fn uses_night_background(&self) -> bool { matches!(self.kind, CompositeKind::DayNight(_)) }

    pub fn rayleigh_bands(&self) -> Vec<BandKey> {
        let mut set = BTreeSet::new();
        if let Some(spec) = self.true_color() { spec.push_rayleigh_bands(&mut set); }
        set.into_iter().collect()
    }

    pub fn atmosphere(&self) -> &str { self.true_color().map_or(DEFAULT_ATMOSPHERE, |s| s.atmosphere.as_str()) }

    pub fn sharpen_enabled(&self) -> bool { self.true_color().is_some_and(|s| s.sharpen.enabled) }

    pub(crate) fn sharpen_high_res_band(&self) -> Option<&BandKey> {
        self.true_color()
            .filter(|s| s.sharpen.enabled)
            .map(|s| &s.sharpen.high_res_band)
    }

    /// Distinct input bands forming the daytime RGB channels of a `TrueColor` or `DayNight` recipe
    /// (excluding nighttime IR bands and any external sharpening guide band).
    pub(crate) fn sharpen_rgb_bands(&self) -> Vec<BandKey> {
        let Some(spec) = self.true_color() else {
            return Vec::new();
        };
        let mut set = BTreeSet::new();
        set.insert(spec.red.band.clone());
        set.insert(spec.blue.band.clone());
        spec.green.push_bands(&mut set);
        set.into_iter().collect()
    }

    /// Resolve the default native output resolution in meters using metadata from `dataset`.
    pub fn default_native_resolution_m_for(&self, dataset: &dyn SatelliteDataset) -> u32 {
        self.native_resolution_m.unwrap_or_else(|| {
            self.required_bands()
                .iter()
                .filter_map(|b| dataset.band_meta(b).ok().map(|m| m.nominal_resolution_m))
                .min()
                .unwrap_or(2000)
        })
    }
}
