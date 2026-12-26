use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::str::FromStr;

use serde::Deserialize;

use crate::band::{BandId, BandKey, BandMeta, CalibrationTarget, PhysicalQuantity, SensorKind};
use crate::enhancer::{
    ChannelStretch, Colormap, ColormapSegmentSpec, EnhancementPreset, PiecewiseLinearStretch,
    PixelFormat, RgbEnhancement, ScalarEnhancement,
};
use crate::error::{Result, ComposatError};
use crate::modifier::{
    NirReflectanceConfig, RayleighConfig, SunZenithConfig, SunZenithReducerConfig,
    DEFAULT_ATMOSPHERE,
};
use crate::reader::SatelliteDataset;

pub const BUILTIN_SENSORS_TOML: &str =
    include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../recipes/sensors.toml"));
pub const BUILTIN_ENHANCEMENTS_TOML: &str =
    include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../recipes/enhancements.toml"));
pub const BUILTIN_COMPOSITES_TOML: &str =
    include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../recipes/composites.toml"));

/// Parsed arithmetic channel expression over calibrated satellite bands.
#[derive(Clone, Debug, PartialEq)]
pub enum ChannelExpr {
    /// Single band value.
    Band(BandKey),
    /// Difference `a - b`.
    Difference(BandKey, BandKey),
    /// General weighted linear combination `sum(weight * band)`.
    Linear(Vec<(f32, BandKey)>),
    /// Daytime solar reflective component (%) of a 3.7–3.9 um NIR band.
    NirReflectance {
        nir_band: BandKey,
        thermal_band: BandKey,
        co2_band: Option<BandKey>,
        config: NirReflectanceConfig,
    },
}

impl ChannelExpr {
    /// Parse expressions such as `"B13"`, `"B15 - B13"`, `"B02 + B04"`,
    /// or `"0.85 * B02 + 0.15 * B04"`.
    pub fn parse(input: &str) -> Result<Self> {
        let s = input.trim();
        if s.is_empty() {
            return Err(ComposatError::Recipe("empty channel expression".to_string()));
        }

        // Tokenize signed additive terms split by '+' or '-'.
        let bytes = s.as_bytes();
        let mut terms: Vec<(f32, BandKey)> = Vec::new();
        let mut pos = 0usize;
        let mut next_sign = 1.0f32;
        let mut expect_term = true;

        while pos < bytes.len() {
            while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
                pos += 1;
            }
            if pos >= bytes.len() {
                break;
            }

            if !expect_term {
                match bytes[pos] {
                    b'+' => {
                        next_sign = 1.0;
                        pos += 1;
                        expect_term = true;
                        continue;
                    }
                    b'-' => {
                        next_sign = -1.0;
                        pos += 1;
                        expect_term = true;
                        continue;
                    }
                    other => {
                        return Err(ComposatError::Recipe(format!(
                            "unexpected character '{}' in expression '{input}'",
                            other as char
                        )));
                    }
                }
            }

            // Optional leading unary sign on a term.
            if bytes[pos] == b'+' {
                pos += 1;
                while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
                    pos += 1;
                }
            } else if bytes[pos] == b'-' {
                next_sign = -next_sign;
                pos += 1;
                while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
                    pos += 1;
                }
            }

            // Read until next top-level '+' or '-'.
            let start = pos;
            while pos < bytes.len() && bytes[pos] != b'+' && bytes[pos] != b'-' {
                pos += 1;
            }
            let raw_term = s[start..pos].trim();
            if raw_term.is_empty() {
                return Err(ComposatError::Recipe(format!(
                    "empty term in expression '{input}'"
                )));
            }

            let (weight, band) = if let Some((lhs, rhs)) = raw_term.split_once('*') {
                let w: f32 = lhs.trim().parse().map_err(|_| {
                    ComposatError::Recipe(format!(
                        "invalid numeric weight '{}' in expression '{input}'",
                        lhs.trim()
                    ))
                })?;
                if !w.is_finite() {
                    return Err(ComposatError::Recipe(format!(
                        "non-finite weight in expression '{input}'"
                    )));
                }
                let b = BandKey::parse_ident(rhs.trim()).map_err(|e| {
                    ComposatError::Recipe(format!("invalid band in expression '{input}': {e}"))
                })?;
                (next_sign * w, b)
            } else {
                let b = BandKey::parse_ident(raw_term).map_err(|e| {
                    ComposatError::Recipe(format!("invalid band in expression '{input}': {e}"))
                })?;
                (next_sign, b)
            };

            terms.push((weight, band));
            expect_term = false;
        }

        if expect_term || terms.is_empty() {
            return Err(ComposatError::Recipe(format!(
                "incomplete channel expression '{input}'"
            )));
        }

        match terms.as_slice() {
            [(w, b)] if (*w - 1.0).abs() <= f32::EPSILON => Ok(Self::Band(b.clone())),
            [(w1, b1), (w2, b2)]
                if (*w1 - 1.0).abs() <= f32::EPSILON && (*w2 + 1.0).abs() <= f32::EPSILON =>
            {
                Ok(Self::Difference(b1.clone(), b2.clone()))
            }
            _ => Ok(Self::Linear(terms)),
        }
    }

    /// Return deduplicated list of bands referenced by this expression.
    pub fn required_bands(&self) -> Vec<BandKey> {
        let mut set = BTreeSet::new();
        match self {
            Self::Band(b) => {
                set.insert(b.clone());
            }
            Self::Difference(a, b) => {
                set.insert(a.clone());
                set.insert(b.clone());
            }
            Self::Linear(terms) => {
                for (_, b) in terms {
                    set.insert(b.clone());
                }
            }
            Self::NirReflectance {
                nir_band,
                thermal_band,
                co2_band,
                ..
            } => {
                set.insert(nir_band.clone());
                set.insert(thermal_band.clone());
                if let Some(co2) = co2_band {
                    set.insert(co2.clone());
                }
            }
        }
        set.into_iter().collect()
    }

    /// True if evaluating this expression requires observation angles.
    pub fn requires_angles(&self) -> bool {
        matches!(self, Self::NirReflectance { .. })
    }

    /// Rewrite every band key referenced by this expression using `f`.
    pub fn map_bands<E>(
        &self,
        mut f: impl FnMut(&BandKey) -> std::result::Result<BandKey, E>,
    ) -> std::result::Result<Self, E> {
        match self {
            Self::Band(b) => Ok(Self::Band(f(b)?)),
            Self::Difference(a, b) => Ok(Self::Difference(f(a)?, f(b)?)),
            Self::Linear(terms) => {
                let mut out = Vec::with_capacity(terms.len());
                for (w, b) in terms {
                    out.push((*w, f(b)?));
                }
                Ok(Self::Linear(out))
            }
            Self::NirReflectance {
                nir_band,
                thermal_band,
                co2_band,
                config,
            } => {
                let nir_band = f(nir_band)?;
                let thermal_band = f(thermal_band)?;
                let co2_band = match co2_band {
                    Some(b) => Some(f(b)?),
                    None => None,
                };
                Ok(Self::NirReflectance {
                    nir_band,
                    thermal_band,
                    co2_band,
                    config: config.clone(),
                })
            }
        }
    }
}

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

    /// Build a single-band recipe for a raw calibrated AHI band (`B01..B16`).
    ///
    /// Default stretch bounds apply to `gray8`/`rgba8`/`rgb8` output; `float32` ignores stretch
    /// and writes physical values (`%` reflectance for VNIR, `K` brightness temperature for IR).
    pub fn for_band(band: BandId) -> Self {
        let (min, max) = match band {
            BandId::B01
            | BandId::B02
            | BandId::B03
            | BandId::B04
            | BandId::B05
            | BandId::B06 => (0.0, 100.0),
            BandId::B07 => (330.0, 200.0),
            BandId::B08 => (260.0, 195.0),
            BandId::B09 => (275.0, 200.0),
            BandId::B10 => (285.0, 205.0),
            BandId::B12 | BandId::B16 => (290.0, 195.0),
            BandId::B11 | BandId::B13 | BandId::B14 | BandId::B15 => (320.0, 190.0),
        };
        let key = BandKey::from(band);
        Self {
            name: band.code().to_string(),
            description: format!("Single-band AHI {} ({})", band.code(), band.quantity()),
            native_resolution_m: Some(band.nominal_resolution_m()),
            calibration: CalibrationTarget::Physical,
            kind: CompositeKind::SingleBand {
                channel: ChannelSpec {
                    expr: ChannelExpr::Band(key),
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

    /// Resolve the default native output resolution when no dataset is attached:
    /// returns explicit `native_resolution_m` if set, or infers AHI resolution when all
    /// required bands are AHI `BandId` codes.
    pub fn default_native_resolution_m(&self) -> Option<u32> {
        if let Some(res) = self.native_resolution_m {
            return Some(res);
        }
        let bands = self.required_bands();
        if bands.is_empty() {
            return None;
        }
        let mut min_res = u32::MAX;
        for b in &bands {
            let id = BandId::from_str(b.as_str()).ok()?;
            min_res = min_res.min(id.nominal_resolution_m());
        }
        Some(min_res)
    }
}

#[derive(Debug, Default, Deserialize)]
struct SensorsFile {
    #[serde(default)]
    sensors: BTreeMap<String, RawSensorConfig>,
}

#[derive(Debug, Default, Deserialize)]
struct RawSensorConfig {
    #[serde(default)]
    bands: BTreeMap<String, String>,
    #[serde(default)]
    overrides: BTreeMap<String, RawCompositePatch>,
}

#[derive(Debug, Default, Deserialize)]
struct RecipeFile {
    #[serde(default)]
    bands: BTreeMap<String, String>,
    #[serde(default)]
    enhancements: BTreeMap<String, RawEnhancementSpec>,
    #[serde(default)]
    composites: BTreeMap<String, RawCompositeSpec>,
}

#[derive(Clone, Debug, Deserialize)]
struct RawStretchParams {
    min: f32,
    max: f32,
    #[serde(default = "default_gamma")]
    gamma: f32,
}

#[derive(Clone, Debug, Deserialize)]
struct RawEnhancementSpec {
    kind: String,
    #[serde(default)]
    description: String,
    min: Option<f32>,
    max: Option<f32>,
    gamma: Option<f32>,
    xp: Option<Vec<f32>>,
    fp: Option<Vec<f32>>,
    reference_scale_factor: Option<f32>,
    palettes: Option<Vec<RawPaletteSegment>>,
    red: Option<RawStretchParams>,
    green: Option<RawStretchParams>,
    blue: Option<RawStretchParams>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
enum RawEnhancementRef {
    Named(String),
    Inline(RawEnhancementSpec),
}

#[derive(Debug, Deserialize)]
struct RawSharpenSpec {
    #[serde(default = "default_true")]
    enabled: bool,
    high_res_band: Option<String>,
    max_ratio: Option<f32>,
    min_ratio: Option<f32>,
    min_low_res_refl: Option<f32>,
}

#[derive(Debug, Deserialize)]
struct RawNightLayerSpec {
    kind: String,
    // night_ir_alpha fields
    red: Option<RawChannelSpec>,
    green: Option<RawChannelSpec>,
    blue: Option<RawChannelSpec>,
    alpha: Option<RawChannelSpec>,
    background_rgb: Option<[f32; 3]>,
    // geo_color_night fields
    low_btd: Option<String>,
    window_band: Option<String>,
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
}

#[derive(Clone, Debug, Deserialize)]
struct RawPaletteSegment {
    colors: String,
    min_value: f32,
    max_value: f32,
}

#[derive(Debug, Deserialize)]
struct RawCompositeSpec {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    description: String,
    native_resolution_m: Option<u32>,
    calibration: Option<String>,
    modifiers: Option<Vec<String>>,
    day: Option<String>,
    red: Option<RawChannelSpec>,
    green: Option<RawChannelSpec>,
    blue: Option<RawChannelSpec>,
    channel: Option<RawChannelSpec>,
    atmosphere: Option<String>,
    sharpen: Option<RawSharpenSpec>,
    enhancement: Option<RawEnhancementRef>,
    sunz_correction_limit: Option<f32>,
    sunz_max_sza: Option<f32>,
    sunz_reduce_limit: Option<f32>,
    sunz_reduce_max_sza: Option<f32>,
    sunz_reduce_strength: Option<f32>,
    // day_night fields
    lim_low: Option<f32>,
    lim_high: Option<f32>,
    night: Option<RawNightLayerSpec>,
}

#[derive(Debug, Default, Deserialize)]
struct RawCompositePatch {
    #[serde(rename = "type")]
    kind: Option<String>,
    description: Option<String>,
    native_resolution_m: Option<u32>,
    calibration: Option<String>,
    modifiers: Option<Vec<String>>,
    day: Option<String>,
    red: Option<RawChannelSpec>,
    green: Option<RawChannelSpec>,
    blue: Option<RawChannelSpec>,
    channel: Option<RawChannelSpec>,
    atmosphere: Option<String>,
    sharpen: Option<RawSharpenSpec>,
    enhancement: Option<RawEnhancementRef>,
    sunz_correction_limit: Option<f32>,
    sunz_max_sza: Option<f32>,
    sunz_reduce_limit: Option<f32>,
    sunz_reduce_max_sza: Option<f32>,
    sunz_reduce_strength: Option<f32>,
    lim_low: Option<f32>,
    lim_high: Option<f32>,
    night: Option<RawNightLayerSpec>,
}

impl RawCompositeSpec {
    fn apply_patch(&mut self, patch: RawCompositePatch) {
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

    fn from_patch(name: &str, patch: RawCompositePatch) -> Result<Self> {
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
struct RawChannelSpec {
    expr: Option<String>,
    min: Option<f32>,
    max: Option<f32>,
    gamma: Option<f32>,
    band: Option<String>,
    kind: Option<String>,
    base: Option<String>,
    red: Option<String>,
    blue: Option<String>,
    nir: Option<String>,
    thermal: Option<String>,
    co2: Option<String>,
    weights: Option<[f32; 3]>,
    sunz_threshold: Option<f32>,
    masking_limit: Option<f32>,
    fraction: Option<f32>,
    ndvi_min: Option<f32>,
    ndvi_max: Option<f32>,
    limits: Option<[f32; 2]>,
    strength: Option<f32>,
    modifiers: Option<Vec<String>>,
}

fn default_gamma() -> f32 {
    1.0
}

fn default_true() -> bool {
    true
}

fn validate_stretch(label: &str, stretch: ChannelStretch) -> Result<ChannelStretch> {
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

fn parse_enhancement_spec(label: &str, raw: &RawEnhancementSpec) -> Result<EnhancementPreset> {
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

enum ResolveError {
    UnmappedAlias(String),
    Fatal(ComposatError),
}

impl From<ComposatError> for ResolveError {
    fn from(e: ComposatError) -> Self {
        Self::Fatal(e)
    }
}

/// Registry holding built-in and user-supplied composite recipes, standard band aliases,
/// and unified named enhancement presets.
#[derive(Clone, Debug)]
pub struct RecipeRegistry {
    sensor: SensorKind,
    band_aliases: BTreeMap<String, BandKey>,
    known_aliases: BTreeSet<String>,
    enhancements: BTreeMap<String, NamedEnhancement>,
    composites: BTreeMap<String, CompositeRecipe>,
}

impl Default for RecipeRegistry {
    fn default() -> Self {
        Self {
            sensor: SensorKind::Ahi,
            band_aliases: BTreeMap::new(),
            known_aliases: BTreeSet::new(),
            enhancements: BTreeMap::new(),
            composites: BTreeMap::new(),
        }
    }
}

impl RecipeRegistry {
    /// Load built-in enhancement presets, standard spectral band aliases, generic composite
    /// recipes, and per-sensor overrides.
    pub fn builtin_for(sensor: SensorKind) -> Result<Self> {
        let mut reg = Self {
            sensor,
            band_aliases: BTreeMap::new(),
            known_aliases: BTreeSet::new(),
            enhancements: BTreeMap::new(),
            composites: BTreeMap::new(),
        };

        reg.load_toml_str(BUILTIN_ENHANCEMENTS_TOML)?;

        let mut sensors_file: SensorsFile = toml::from_str(BUILTIN_SENSORS_TOML)
            .map_err(|e| ComposatError::Recipe(format!("failed to parse built-in sensors.toml: {e}")))?;

        // Validate all alias entries and collect the global union of standard alias names.
        for (sensor_name, cfg) in &sensors_file.sensors {
            for (alias, target) in &cfg.bands {
                let alias_key = BandKey::parse_ident(alias).map_err(|e| {
                    ComposatError::Recipe(format!(
                        "sensors.{sensor_name}.bands: invalid alias '{alias}': {e}"
                    ))
                })?;
                BandKey::parse_ident(target).map_err(|e| {
                    ComposatError::Recipe(format!(
                        "sensors.{sensor_name}.bands.{alias}: invalid target band '{target}': {e}"
                    ))
                })?;
                reg.known_aliases.insert(alias_key.as_str().to_string());
            }
        }

        let Some(sensor_cfg) = sensors_file.sensors.remove(sensor.lut_prefix()) else {
            // Sensors without an entry in sensors.toml (e.g. AGRI) start with 0 built-in composites.
            return Ok(reg);
        };

        for (alias, target) in sensor_cfg.bands {
            reg.band_aliases
                .insert(alias.trim().to_string(), BandKey::new(target.trim()));
        }

        let mut file: RecipeFile = toml::from_str(BUILTIN_COMPOSITES_TOML).map_err(|e| {
            ComposatError::Recipe(format!("failed to parse built-in composites.toml: {e}"))
        })?;

        for (name, patch) in sensor_cfg.overrides {
            if let Some(base) = file.composites.get_mut(&name) {
                base.apply_patch(patch);
            } else {
                let created = RawCompositeSpec::from_patch(&name, patch)?;
                file.composites.insert(name, created);
            }
        }

        reg.merge_file(file, true)?;
        Ok(reg)
    }

    /// Load the embedded default Himawari AHI composite recipes.
    pub fn builtin() -> Result<Self> {
        Self::builtin_for(SensorKind::Ahi)
    }

    #[inline]
    pub fn sensor(&self) -> SensorKind {
        self.sensor
    }

    #[inline]
    pub fn band_aliases(&self) -> &BTreeMap<String, BandKey> {
        &self.band_aliases
    }

    /// Merge band aliases, enhancements, and composites from a TOML string (overriding matching names).
    pub fn load_toml_str(&mut self, toml_str: &str) -> Result<()> {
        let file: RecipeFile = toml::from_str(toml_str)
            .map_err(|e| ComposatError::Recipe(format!("failed to parse TOML recipe: {e}")))?;
        self.merge_file(file, false)
    }

    /// Merge band aliases, enhancements, and composites from a YAML string (overriding matching names).
    pub fn load_yaml_str(&mut self, yaml_str: &str) -> Result<()> {
        let file: RecipeFile = serde_saphyr::from_str(yaml_str)
            .map_err(|e| ComposatError::Recipe(format!("failed to parse YAML recipe: {e}")))?;
        self.merge_file(file, false)
    }

    /// Load and merge a recipe file from disk, dispatching by extension (`.yaml`/`.yml` vs `.toml`).
    pub fn load_file(&mut self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        let content = fs::read_to_string(path)?;
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();
        match ext.as_str() {
            "yaml" | "yml" => self.load_yaml_str(&content),
            "toml" => self.load_toml_str(&content),
            other => Err(ComposatError::Recipe(format!(
                "unsupported recipe extension '.{other}' in '{}' (expected .toml, .yaml, or .yml)",
                path.display()
            ))),
        }
    }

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

    fn merge_file(&mut self, file: RecipeFile, skip_unsupported: bool) -> Result<()> {
        for (alias, target) in file.bands {
            let alias_key = BandKey::parse_ident(&alias).map_err(|e| {
                ComposatError::Recipe(format!("invalid band alias '{alias}': {e}"))
            })?;
            let target_key = BandKey::parse_ident(&target).map_err(|e| {
                ComposatError::Recipe(format!(
                    "band alias '{alias}': invalid target band '{target}': {e}"
                ))
            })?;
            self.known_aliases.insert(alias_key.as_str().to_string());
            self.band_aliases
                .insert(alias_key.as_str().to_string(), target_key);
        }

        for (name, raw) in file.enhancements {
            let preset = parse_enhancement_spec(&format!("enhancement '{name}'"), &raw)?;
            self.enhancements.insert(
                name.clone(),
                NamedEnhancement {
                    name,
                    description: raw.description,
                    preset,
                },
            );
        }

        let mut pass1: Vec<(String, RawCompositeSpec)> = Vec::new();
        let mut pass2: Vec<(String, RawCompositeSpec)> = Vec::new();
        for (name, raw) in file.composites {
            if raw.kind == "day_night" && raw.day.is_some() {
                pass2.push((name, raw));
            } else {
                pass1.push((name, raw));
            }
        }

        let mut skipped: BTreeSet<String> = BTreeSet::new();
        for (name, raw) in pass1 {
            match self.build_composite(&name, &raw, &skipped, skip_unsupported) {
                Ok(recipe) => {
                    self.composites.insert(name, recipe);
                }
                Err(ResolveError::UnmappedAlias(_)) if skip_unsupported => {
                    skipped.insert(name);
                }
                Err(ResolveError::UnmappedAlias(alias)) => {
                    return Err(ComposatError::Recipe(format!(
                        "composite '{name}': standard band alias '{alias}' is not mapped for sensor {}",
                        self.sensor
                    )));
                }
                Err(ResolveError::Fatal(e)) => return Err(e),
            }
        }

        for (name, raw) in pass2 {
            match self.build_composite(&name, &raw, &skipped, skip_unsupported) {
                Ok(recipe) => {
                    self.composites.insert(name, recipe);
                }
                Err(ResolveError::UnmappedAlias(_)) if skip_unsupported => {
                    skipped.insert(name);
                }
                Err(ResolveError::UnmappedAlias(alias)) => {
                    return Err(ComposatError::Recipe(format!(
                        "composite '{name}': standard band alias '{alias}' is not mapped for sensor {}",
                        self.sensor
                    )));
                }
                Err(ResolveError::Fatal(e)) => return Err(e),
            }
        }
        Ok(())
    }

    fn build_composite(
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
        let kind = match raw.kind.as_str() {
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
            description: raw.description.clone(),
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
        let parse_mods = |label: &str, list: Option<&[String]>| -> Result<Vec<ModifierKind>> {
            let Some(items) = list else {
                return Ok(Vec::new());
            };
            let mut mods = Vec::with_capacity(items.len());
            for item in items {
                match item.trim() {
                    "sunz_corrected" => mods.push(ModifierKind::SunzCorrected),
                    "rayleigh_corrected" => mods.push(ModifierKind::RayleighCorrected),
                    "sunz_reduced" => mods.push(ModifierKind::SunzReduced),
                    other => {
                        return Err(ComposatError::Recipe(format!(
                            "{label}: unknown modifier '{other}' (expected 'sunz_corrected', 'rayleigh_corrected', or 'sunz_reduced')"
                        )));
                    }
                }
            }
            Ok(mods)
        };
        let default_mods = parse_mods(
            &format!("composite '{comp_name}'"),
            raw.modifiers.as_deref(),
        )?;
        let resolve_mods =
            |label: &str, list: Option<&[String]>| -> Result<Vec<ModifierKind>> {
                match list {
                    Some(items) => parse_mods(label, Some(items)),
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
            if !max_sza.is_finite() || max_sza <= sunz.correction_limit_deg {
                return Err(ResolveError::Fatal(ComposatError::Recipe(format!(
                    "composite '{comp_name}': sunz_max_sza must be > sunz_correction_limit (got {max_sza})"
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
            if !max_sza.is_finite() || max_sza <= sunz_reducer.correction_limit_deg {
                return Err(ResolveError::Fatal(ComposatError::Recipe(format!(
                    "composite '{comp_name}': sunz_reduce_max_sza must be > sunz_reduce_limit (got {max_sza})"
                ))));
            }
            sunz_reducer.max_sza_deg = max_sza;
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
            if raw.red.is_some() || raw.green.is_some() || raw.blue.is_some() {
                return Err(ResolveError::Fatal(ComposatError::Recipe(format!(
                    "composite '{comp_name}': 'day = \"{day_name}\"' cannot be combined with inline red/green/blue channels"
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

        let mut modifiers = Vec::new();
        if let Some(items) = &raw.modifiers {
            for item in items {
                match item.trim() {
                    "sunz_corrected" => modifiers.push(ModifierKind::SunzCorrected),
                    "sunz_reduced" => modifiers.push(ModifierKind::SunzReduced),
                    other => {
                        return Err(ResolveError::Fatal(ComposatError::Recipe(format!(
                            "{label}: unsupported channel modifier '{other}' (expected 'sunz_corrected' or 'sunz_reduced')"
                        ))));
                    }
                }
            }
        }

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

    #[inline]
    pub fn get(&self, name: &str) -> Result<&CompositeRecipe> {
        self.composites
            .get(name)
            .ok_or_else(|| ComposatError::CompositeNotFound(name.to_string()))
    }

    /// Resolve a registered composite by name, or fall back to a single-band recipe matching
    /// any available band in `dataset` (case-insensitive) or any mapped standard band alias.
    /// Registered recipes take precedence over native band names, which take precedence over aliases.
    pub fn resolve_for_dataset(
        &self,
        name: &str,
        dataset: &dyn SatelliteDataset,
    ) -> Result<CompositeRecipe> {
        if let Some(recipe) = self.composites.get(name) {
            return Ok(recipe.clone());
        }
        let trimmed = name.trim();
        for key in dataset.available_bands() {
            if key.as_str().eq_ignore_ascii_case(trimmed) {
                let meta = dataset.band_meta(&key)?;
                return Ok(CompositeRecipe::for_band_meta(meta));
            }
        }
        for (alias, mapped) in &self.band_aliases {
            if alias.eq_ignore_ascii_case(trimmed) {
                if let Ok(meta) = dataset.band_meta(mapped) {
                    return Ok(CompositeRecipe::for_band_meta(meta));
                }
            }
        }
        Err(ComposatError::CompositeNotFound(name.to_string()))
    }

    /// Resolve a registered composite by name, or fall back to a single-band AHI recipe when
    /// `self.sensor == SensorKind::Ahi` and `name` is an AHI band code (`B01`..`B16`) or mapped alias.
    pub fn resolve(&self, name: &str) -> Result<CompositeRecipe> {
        if let Some(recipe) = self.composites.get(name) {
            return Ok(recipe.clone());
        }
        if self.sensor == SensorKind::Ahi {
            let trimmed = name.trim();
            if trimmed.starts_with('B') || trimmed.starts_with('b') {
                if let Ok(band) = BandId::from_str(trimmed) {
                    return Ok(CompositeRecipe::for_band(band));
                }
            }
            for (alias, mapped) in &self.band_aliases {
                if alias.eq_ignore_ascii_case(trimmed) {
                    if let Ok(band) = BandId::from_str(mapped.as_str()) {
                        return Ok(CompositeRecipe::for_band(band));
                    }
                }
            }
        }
        Err(ComposatError::CompositeNotFound(name.to_string()))
    }

    #[inline]
    pub fn enhancement(&self, name: &str) -> Option<&NamedEnhancement> {
        self.enhancements.get(name)
    }

    pub fn list_enhancements(&self) -> Vec<&NamedEnhancement> {
        self.enhancements.values().collect()
    }

    /// Apply a registered enhancement preset to `recipe`, returning the updated recipe.
    pub fn apply_enhancement(
        &self,
        recipe: &CompositeRecipe,
        preset_name: &str,
    ) -> Result<CompositeRecipe> {
        let named = self.enhancements.get(preset_name).ok_or_else(|| {
            let available: Vec<&str> = self.enhancements.keys().map(String::as_str).collect();
            ComposatError::Recipe(format!(
                "unknown enhancement preset '{preset_name}' (available: {})",
                available.join(", ")
            ))
        })?;
        recipe.with_enhancement(&named.name, &named.preset)
    }

    pub fn list(&self) -> Vec<&CompositeRecipe> {
        self.composites.values().collect()
    }

    /// Return the deduplicated list of native band keys required by a composite name,
    /// native band code, or mapped standard spectral band alias.
    pub fn required_bands_for(&self, name: &str) -> Result<Vec<BandKey>> {
        if let Some(recipe) = self.composites.get(name) {
            return Ok(recipe.required_bands());
        }
        if let Ok(recipe) = self.resolve(name) {
            return Ok(recipe.required_bands());
        }
        let trimmed = name.trim();
        for (alias, mapped) in &self.band_aliases {
            if alias.eq_ignore_ascii_case(trimmed) {
                return Ok(vec![mapped.clone()]);
            }
        }
        for mapped in self.band_aliases.values() {
            if mapped.as_str().eq_ignore_ascii_case(trimmed) {
                return Ok(vec![mapped.clone()]);
            }
        }
        Err(ComposatError::CompositeNotFound(name.to_string()))
    }
}

fn parse_inline_stretch(label: &str, raw: &RawChannelSpec) -> Result<ChannelStretch> {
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
