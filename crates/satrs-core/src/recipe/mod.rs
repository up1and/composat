use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::str::FromStr;

use serde::Deserialize;

use crate::band::BandId;
use crate::enhancer::ChannelStretch;
use crate::error::{Result, SatrsError};

pub const BUILTIN_ENHANCEMENTS_TOML: &str =
    include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../recipes/ahi_enhancements.toml"));
pub const BUILTIN_COMPOSITES_TOML: &str =
    include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../recipes/ahi_composites.toml"));

/// Parsed arithmetic channel expression over calibrated AHI bands.
#[derive(Clone, Debug, PartialEq)]
pub enum ChannelExpr {
    /// Single band value.
    Band(BandId),
    /// Difference `a - b`.
    Difference(BandId, BandId),
    /// General weighted linear combination `sum(weight * band)`.
    Linear(Vec<(f32, BandId)>),
}

impl ChannelExpr {
    /// Parse expressions such as `"B13"`, `"B15 - B13"`, `"B02 + B04"`,
    /// or `"0.85 * B02 + 0.15 * B04"`.
    pub fn parse(input: &str) -> Result<Self> {
        let s = input.trim();
        if s.is_empty() {
            return Err(SatrsError::Recipe("empty channel expression".to_string()));
        }

        // Tokenize signed additive terms split by '+' or '-'.
        let bytes = s.as_bytes();
        let mut terms: Vec<(f32, BandId)> = Vec::new();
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
                        return Err(SatrsError::Recipe(format!(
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
                return Err(SatrsError::Recipe(format!(
                    "empty term in expression '{input}'"
                )));
            }

            let (weight, band) = if let Some((lhs, rhs)) = raw_term.split_once('*') {
                let w: f32 = lhs.trim().parse().map_err(|_| {
                    SatrsError::Recipe(format!(
                        "invalid numeric weight '{}' in expression '{input}'",
                        lhs.trim()
                    ))
                })?;
                if !w.is_finite() {
                    return Err(SatrsError::Recipe(format!(
                        "non-finite weight in expression '{input}'"
                    )));
                }
                let b = BandId::from_str(rhs.trim()).map_err(|e| {
                    SatrsError::Recipe(format!("invalid band in expression '{input}': {e}"))
                })?;
                (next_sign * w, b)
            } else {
                let b = BandId::from_str(raw_term).map_err(|e| {
                    SatrsError::Recipe(format!("invalid band in expression '{input}': {e}"))
                })?;
                (next_sign, b)
            };

            terms.push((weight, band));
            expect_term = false;
        }

        if expect_term || terms.is_empty() {
            return Err(SatrsError::Recipe(format!(
                "incomplete channel expression '{input}'"
            )));
        }

        match terms.as_slice() {
            [(w, b)] if (*w - 1.0).abs() <= f32::EPSILON => Ok(Self::Band(*b)),
            [(w1, b1), (w2, b2)]
                if (*w1 - 1.0).abs() <= f32::EPSILON && (*w2 + 1.0).abs() <= f32::EPSILON =>
            {
                Ok(Self::Difference(*b1, *b2))
            }
            _ => Ok(Self::Linear(terms)),
        }
    }

    /// Return deduplicated list of bands referenced by this expression.
    pub fn required_bands(&self) -> Vec<BandId> {
        let mut set = BTreeSet::new();
        match self {
            Self::Band(b) => {
                set.insert(*b);
            }
            Self::Difference(a, b) => {
                set.insert(*a);
                set.insert(*b);
            }
            Self::Linear(terms) => {
                for &(_, b) in terms {
                    set.insert(b);
                }
            }
        }
        set.into_iter().collect()
    }
}

/// A single output channel definition (expression + stretch/gamma enhancement).
#[derive(Clone, Debug, PartialEq)]
pub struct ChannelSpec {
    pub expr: ChannelExpr,
    pub stretch: ChannelStretch,
}

/// Strongly-typed composite recipe variants.
#[derive(Clone, Debug, PartialEq)]
pub enum CompositeKind {
    RgbDiff {
        red: ChannelSpec,
        green: ChannelSpec,
        blue: ChannelSpec,
    },
    SingleBand {
        channel: ChannelSpec,
    },
}

/// Validated composite recipe ready for scheduling and evaluation.
#[derive(Clone, Debug, PartialEq)]
pub struct CompositeRecipe {
    pub name: String,
    pub description: String,
    pub native_resolution_m: Option<u32>,
    pub kind: CompositeKind,
}

impl CompositeRecipe {
    /// Sorted, deduplicated list of all input bands required by this composite.
    pub fn required_bands(&self) -> Vec<BandId> {
        let mut set = BTreeSet::new();
        match &self.kind {
            CompositeKind::RgbDiff { red, green, blue } => {
                for ch in [red, green, blue] {
                    for b in ch.expr.required_bands() {
                        set.insert(b);
                    }
                }
            }
            CompositeKind::SingleBand { channel } => {
                for b in channel.expr.required_bands() {
                    set.insert(b);
                }
            }
        }
        set.into_iter().collect()
    }

    /// Resolve the default native output resolution in meters when no target area is specified.
    /// Uses explicit `native_resolution_m` if set, otherwise the coarsest band's nominal resolution.
    pub fn default_native_resolution_m(&self) -> u32 {
        if let Some(res) = self.native_resolution_m {
            return res;
        }
        self.required_bands()
            .into_iter()
            .map(BandId::nominal_resolution_m)
            .max()
            .unwrap_or(2000)
    }
}

#[derive(Debug, Default, Deserialize)]
struct RecipeFile {
    #[serde(default)]
    enhancements: BTreeMap<String, RawEnhancementSpec>,
    #[serde(default)]
    composites: BTreeMap<String, RawCompositeSpec>,
}

#[derive(Clone, Debug, Deserialize)]
struct RawEnhancementSpec {
    min: f32,
    max: f32,
    #[serde(default = "default_gamma")]
    gamma: f32,
}

#[derive(Debug, Deserialize)]
struct RawCompositeSpec {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    description: String,
    native_resolution_m: Option<u32>,
    red: Option<RawChannelSpec>,
    green: Option<RawChannelSpec>,
    blue: Option<RawChannelSpec>,
    channel: Option<RawChannelSpec>,
}

#[derive(Debug, Deserialize)]
struct RawChannelSpec {
    expr: String,
    enhancement: Option<String>,
    min: Option<f32>,
    max: Option<f32>,
    gamma: Option<f32>,
}

fn default_gamma() -> f32 {
    1.0
}

fn validate_stretch(label: &str, stretch: ChannelStretch) -> Result<ChannelStretch> {
    if !stretch.min.is_finite() || !stretch.max.is_finite() {
        return Err(SatrsError::Recipe(format!(
            "{label}: min/max must be finite (got min={}, max={})",
            stretch.min, stretch.max
        )));
    }
    if (stretch.max - stretch.min).abs() == 0.0 {
        return Err(SatrsError::Recipe(format!(
            "{label}: min and max must differ (both {})",
            stretch.min
        )));
    }
    if !stretch.gamma.is_finite() || stretch.gamma <= 0.0 {
        return Err(SatrsError::Recipe(format!(
            "{label}: gamma must be finite and > 0 (got {})",
            stretch.gamma
        )));
    }
    Ok(stretch)
}

/// Registry holding built-in and user-supplied composite recipes and enhancement presets.
#[derive(Clone, Debug, Default)]
pub struct RecipeRegistry {
    enhancements: BTreeMap<String, ChannelStretch>,
    composites: BTreeMap<String, CompositeRecipe>,
}

impl RecipeRegistry {
    /// Load the embedded default Himawari AHI enhancements and meteorological RGB recipes.
    pub fn builtin() -> Result<Self> {
        let mut reg = Self::default();
        reg.load_toml_str(BUILTIN_ENHANCEMENTS_TOML)?;
        reg.load_toml_str(BUILTIN_COMPOSITES_TOML)?;
        Ok(reg)
    }

    /// Merge enhancements and composites from a TOML string (overriding matching names).
    pub fn load_toml_str(&mut self, toml_str: &str) -> Result<()> {
        let file: RecipeFile = toml::from_str(toml_str)
            .map_err(|e| SatrsError::Recipe(format!("failed to parse TOML recipe: {e}")))?;
        self.merge_file(file)
    }

    /// Merge enhancements and composites from a YAML string (overriding matching names).
    pub fn load_yaml_str(&mut self, yaml_str: &str) -> Result<()> {
        let file: RecipeFile = serde_saphyr::from_str(yaml_str)
            .map_err(|e| SatrsError::Recipe(format!("failed to parse YAML recipe: {e}")))?;
        self.merge_file(file)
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
            other => Err(SatrsError::Recipe(format!(
                "unsupported recipe extension '.{other}' in '{}' (expected .toml, .yaml, or .yml)",
                path.display()
            ))),
        }
    }

    fn merge_file(&mut self, file: RecipeFile) -> Result<()> {
        for (name, raw) in file.enhancements {
            let stretch = validate_stretch(
                &format!("enhancement '{name}'"),
                ChannelStretch {
                    min: raw.min,
                    max: raw.max,
                    gamma: raw.gamma,
                },
            )?;
            self.enhancements.insert(name, stretch);
        }

        for (name, raw) in file.composites {
            if let Some(res) = raw.native_resolution_m {
                if res == 0 {
                    return Err(SatrsError::Recipe(format!(
                        "composite '{name}': native_resolution_m must be > 0"
                    )));
                }
            }
            let kind = match raw.kind.as_str() {
                "rgb_diff" => {
                    let red = self.resolve_channel(&name, "red", raw.red)?;
                    let green = self.resolve_channel(&name, "green", raw.green)?;
                    let blue = self.resolve_channel(&name, "blue", raw.blue)?;
                    CompositeKind::RgbDiff { red, green, blue }
                }
                "single_band" => {
                    let channel = self.resolve_channel(&name, "channel", raw.channel)?;
                    CompositeKind::SingleBand { channel }
                }
                other => {
                    return Err(SatrsError::Recipe(format!(
                        "composite '{name}': unsupported type '{other}' (expected 'rgb_diff' or 'single_band')"
                    )));
                }
            };
            self.composites.insert(
                name.clone(),
                CompositeRecipe {
                    name,
                    description: raw.description,
                    native_resolution_m: raw.native_resolution_m,
                    kind,
                },
            );
        }
        Ok(())
    }

    fn resolve_channel(
        &self,
        comp_name: &str,
        ch_name: &str,
        raw_opt: Option<RawChannelSpec>,
    ) -> Result<ChannelSpec> {
        let raw = raw_opt.ok_or_else(|| {
            SatrsError::Recipe(format!(
                "composite '{comp_name}': missing required channel '{ch_name}'"
            ))
        })?;
        let label = format!("composite '{comp_name}.{ch_name}'");
        let expr = ChannelExpr::parse(&raw.expr).map_err(|e| SatrsError::Recipe(format!("{label}: {e}")))?;

        let base = if let Some(preset_name) = &raw.enhancement {
            *self.enhancements.get(preset_name).ok_or_else(|| {
                SatrsError::Recipe(format!(
                    "{label}: unknown enhancement preset '{preset_name}'"
                ))
            })?
        } else {
            ChannelStretch {
                min: raw.min.ok_or_else(|| {
                    SatrsError::Recipe(format!("{label}: missing 'min' (or 'enhancement')"))
                })?,
                max: raw.max.ok_or_else(|| {
                    SatrsError::Recipe(format!("{label}: missing 'max' (or 'enhancement')"))
                })?,
                gamma: raw.gamma.unwrap_or(1.0),
            }
        };

        let stretch = validate_stretch(
            &label,
            ChannelStretch {
                min: raw.min.unwrap_or(base.min),
                max: raw.max.unwrap_or(base.max),
                gamma: raw.gamma.unwrap_or(base.gamma),
            },
        )?;

        Ok(ChannelSpec { expr, stretch })
    }

    #[inline]
    pub fn get(&self, name: &str) -> Result<&CompositeRecipe> {
        self.composites
            .get(name)
            .ok_or_else(|| SatrsError::CompositeNotFound(name.to_string()))
    }

    #[inline]
    pub fn enhancement(&self, name: &str) -> Option<ChannelStretch> {
        self.enhancements.get(name).copied()
    }

    pub fn list(&self) -> Vec<&CompositeRecipe> {
        self.composites.values().collect()
    }
}
