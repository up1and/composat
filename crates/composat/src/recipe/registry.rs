use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use super::resolve::ResolveError;
use super::schema::{CompositeType, RawCompositeSpec, RecipeFile, SensorsFile};
use super::types::{CompositeRecipe, NamedEnhancement};
use super::{BUILTIN_COMPOSITES_TOML, BUILTIN_ENHANCEMENTS_TOML, BUILTIN_SENSORS_TOML};
use crate::band::{BandKey, SensorKind};
use crate::error::{ComposatError, Result};
use crate::reader::SatelliteDataset;

/// Registry holding built-in and user-supplied composite recipes, standard band aliases,
/// and unified named enhancement presets.
#[derive(Clone, Debug)]
pub struct RecipeRegistry {
    pub(super) sensor: SensorKind,
    pub(super) band_aliases: BTreeMap<String, BandKey>,
    pub(super) known_aliases: BTreeSet<String>,
    pub(super) enhancements: BTreeMap<String, NamedEnhancement>,
    pub(super) composites: BTreeMap<String, CompositeRecipe>,
    pub(super) raw_composites: BTreeMap<String, RawCompositeSpec>,
}

impl Default for RecipeRegistry {
    fn default() -> Self {
        Self {
            sensor: SensorKind::Ahi,
            band_aliases: BTreeMap::new(),
            known_aliases: BTreeSet::new(),
            enhancements: BTreeMap::new(),
            composites: BTreeMap::new(),
            raw_composites: BTreeMap::new(),
        }
    }
}

fn validate_band_pair(label: &str, alias: &str, target: &str) -> Result<(BandKey, BandKey)> {
    let a = BandKey::parse_ident(alias).map_err(|e| ComposatError::Recipe(format!("{label}: invalid alias '{alias}': {e}")))?;
    let t = BandKey::parse_ident(target).map_err(|e| ComposatError::Recipe(format!("{label}.{alias}: invalid target band '{target}': {e}")))?;
    Ok((a, t))
}

fn merge_raw_composite(existing: Option<&RawCompositeSpec>, name: &str, incoming: RawCompositeSpec) -> Result<RawCompositeSpec> {
    if incoming.kind.is_some() {
        return Ok(incoming);
    }
    let mut merged = existing
        .ok_or_else(|| ComposatError::Recipe(format!("composite '{name}': missing 'type' field")))?
        .clone();
    merged.apply_patch(incoming);
    Ok(merged)
}

impl RecipeRegistry {
    /// Load built-in enhancement presets, standard spectral band aliases, generic composite
    /// recipes, and per-sensor overrides.
    pub fn builtin_for(sensor: SensorKind) -> Result<Self> {
        let mut reg = Self { sensor, ..Self::default() };
        reg.load_toml_str(BUILTIN_ENHANCEMENTS_TOML)?;

        let mut sensors_file: SensorsFile = toml::from_str(BUILTIN_SENSORS_TOML)
            .map_err(|e| ComposatError::Recipe(format!("failed to parse built-in sensors.toml: {e}")))?;
        for (sensor_name, cfg) in &sensors_file.sensors {
            let label = format!("sensors.{sensor_name}.bands");
            for (alias, target) in &cfg.bands {
                let (alias_key, _) = validate_band_pair(&label, alias, target)?;
                reg.known_aliases.insert(alias_key.as_str().to_string());
            }
        }

        let Some(cfg) = sensors_file.sensors.remove(sensor.lut_prefix()) else {
            return Ok(reg);
        };
        for (alias, target) in cfg.bands {
            reg.band_aliases.insert(alias.trim().to_string(), BandKey::new(target.trim()));
        }

        let mut file: RecipeFile = toml::from_str(BUILTIN_COMPOSITES_TOML)
            .map_err(|e| ComposatError::Recipe(format!("failed to parse built-in composites.toml: {e}")))?;
        for (name, patch) in cfg.overrides {
            let merged = merge_raw_composite(file.composites.get(&name), &name, patch)?;
            file.composites.insert(name, merged);
        }
        reg.merge_file(file, true)?;
        Ok(reg)
    }

    pub fn builtin() -> Result<Self> { Self::builtin_for(SensorKind::Ahi) }

    #[inline]
    pub fn sensor(&self) -> SensorKind { self.sensor }

    #[inline]
    pub fn band_aliases(&self) -> &BTreeMap<String, BandKey> { &self.band_aliases }

    fn lookup_alias_ci(&self, name: &str) -> Option<&BandKey> {
        self.band_aliases.iter().find(|(a, _)| a.eq_ignore_ascii_case(name)).map(|(_, m)| m)
    }

    pub(super) fn lookup_enhancement(&self, label: Option<&str>, name: &str) -> Result<&NamedEnhancement> {
        self.enhancements.get(name).ok_or_else(|| {
            let avail: Vec<&str> = self.enhancements.keys().map(String::as_str).collect();
            let prefix = label.map_or_else(String::new, |l| format!("{l}: "));
            ComposatError::Recipe(format!("{prefix}unknown enhancement preset '{name}' (available: {})", avail.join(", ")))
        })
    }

    pub fn load_toml_str(&mut self, toml_str: &str) -> Result<()> {
        let file: RecipeFile = toml::from_str(toml_str)
            .map_err(|e| ComposatError::Recipe(format!("failed to parse TOML recipe: {e}")))?;
        self.merge_file(file, false)
    }

    pub fn load_yaml_str(&mut self, yaml_str: &str) -> Result<()> {
        let file: RecipeFile = serde_saphyr::from_str(yaml_str)
            .map_err(|e| ComposatError::Recipe(format!("failed to parse YAML recipe: {e}")))?;
        self.merge_file(file, false)
    }

    pub fn load_file(&mut self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        let content = fs::read_to_string(path)?;
        let ext = path.extension().and_then(|s| s.to_str()).map(str::to_ascii_lowercase).unwrap_or_default();
        match ext.as_str() {
            "yaml" | "yml" => self.load_yaml_str(&content),
            "toml" => self.load_toml_str(&content),
            other => Err(ComposatError::Recipe(format!("unsupported recipe extension '.{other}' in '{}' (expected .toml, .yaml, or .yml)", path.display()))),
        }
    }

    fn merge_file(&mut self, file: RecipeFile, skip_unsupported: bool) -> Result<()> {
        for (alias, target) in file.bands {
            let (ak, tk) = validate_band_pair("band alias", &alias, &target)?;
            self.known_aliases.insert(ak.as_str().to_string());
            self.band_aliases.insert(ak.as_str().to_string(), tk);
        }
        for (name, raw) in file.enhancements {
            let named = raw.to_named(&name, &format!("enhancement '{name}'"))?;
            self.enhancements.insert(name, named);
        }

        let (mut pass1, mut pass2) = (Vec::new(), Vec::new());
        let (mut pass1_names, mut incoming_names) = (BTreeSet::new(), BTreeSet::new());
        for (name, raw) in file.composites {
            let merged = merge_raw_composite(self.raw_composites.get(&name), &name, raw)?;
            incoming_names.insert(name.clone());
            if merged.kind == Some(CompositeType::DayNight) && merged.day.is_some() {
                pass2.push((name, merged));
            } else {
                pass1_names.insert(name.clone());
                pass1.push((name, merged));
            }
        }
        // Re-resolve already-registered day_night composites whose referenced `day` was updated.
        for (dep_name, dep_raw) in &self.raw_composites {
            if !incoming_names.contains(dep_name)
                && self.composites.contains_key(dep_name)
                && dep_raw.kind == Some(CompositeType::DayNight)
                && dep_raw.day.as_deref().map(str::trim).is_some_and(|d| pass1_names.contains(d))
            {
                pass2.push((dep_name.clone(), dep_raw.clone()));
            }
        }

        let mut skipped = BTreeSet::new();
        for (name, raw) in pass1.into_iter().chain(pass2) {
            match self.build_composite(&name, &raw, &skipped, skip_unsupported) {
                Ok(recipe) => {
                    self.raw_composites.insert(name.clone(), raw);
                    self.composites.insert(name, recipe);
                }
                Err(ResolveError::UnmappedAlias(_)) if skip_unsupported => { skipped.insert(name); }
                Err(ResolveError::UnmappedAlias(alias)) => {
                    return Err(ComposatError::Recipe(format!("composite '{name}': standard band alias '{alias}' is not mapped for sensor {}", self.sensor)));
                }
                Err(ResolveError::Fatal(e)) => return Err(e),
            }
        }
        Ok(())
    }

    #[inline]
    pub fn get(&self, name: &str) -> Result<&CompositeRecipe> {
        self.composites.get(name).ok_or_else(|| ComposatError::CompositeNotFound(name.to_string()))
    }

    /// Resolve a composite by name, or fall back to a single-band recipe matching an available
    /// band (case-insensitive) or a mapped standard band alias.
    pub fn resolve_for_dataset(&self, name: &str, dataset: &dyn SatelliteDataset) -> Result<CompositeRecipe> {
        if let Some(recipe) = self.composites.get(name) {
            return Ok(recipe.clone());
        }
        let trimmed = name.trim();
        for key in dataset.available_bands() {
            if key.as_str().eq_ignore_ascii_case(trimmed) {
                return Ok(CompositeRecipe::for_band_meta(dataset.band_meta(&key)?));
            }
        }
        if let Some(mapped) = self.lookup_alias_ci(trimmed) {
            if let Ok(meta) = dataset.band_meta(mapped) {
                return Ok(CompositeRecipe::for_band_meta(meta));
            }
        }
        Err(ComposatError::CompositeNotFound(name.to_string()))
    }

    #[inline]
    pub fn enhancement(&self, name: &str) -> Option<&NamedEnhancement> { self.enhancements.get(name) }

    pub fn list_enhancements(&self) -> Vec<&NamedEnhancement> { self.enhancements.values().collect() }

    pub fn apply_enhancement(&self, recipe: &CompositeRecipe, preset_name: &str) -> Result<CompositeRecipe> {
        let named = self.lookup_enhancement(None, preset_name)?;
        recipe.with_enhancement(&named.name, &named.preset)
    }

    pub fn list(&self) -> Vec<&CompositeRecipe> { self.composites.values().collect() }

    /// Return the native band keys required by a composite name, native band code, or standard alias.
    pub fn required_bands_for(&self, name: &str) -> Result<Vec<BandKey>> {
        if let Some(recipe) = self.composites.get(name) {
            return Ok(recipe.required_bands());
        }
        let trimmed = name.trim();
        if let Some(m) = self.lookup_alias_ci(trimmed).or_else(|| self.band_aliases.values().find(|m| m.as_str().eq_ignore_ascii_case(trimmed))) {
            return Ok(vec![m.clone()]);
        }
        Err(ComposatError::CompositeNotFound(name.to_string()))
    }
}
