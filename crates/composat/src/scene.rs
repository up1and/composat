use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::band::{BandKey, CalibMode};
use crate::compositor::NightBackground;
use crate::enhancer::PixelFormat;
use crate::error::{Result, ComposatError};
use crate::geo::AreaDefinition;
use crate::modifier::{RayleighBandSet, RayleighMode};
use crate::reader::abi::{is_abi_dir, is_abi_file, AbiDataset};
use crate::reader::fci::{is_fci_dir, is_fci_file, FciDataset};
use crate::reader::hsd::{is_hsd_dir, is_hsd_file, HsdDataset};
use crate::reader::{BandAccessPattern, SatelliteDataset};
use crate::recipe::{CompositeRecipe, RecipeRegistry};
use crate::resample::{detect_strategy, ResampleMethod, ResampleStrategy};
use crate::scheduler::{RenderStats, ScheduleOptions, TileScheduler};
use crate::store::{BandStore, BandStoreMode, StoreStats, DEFAULT_LRU_BUDGET_BYTES};
use crate::writer::{
    BigTiffMode, CogOptions, CogWriter, Compression, GeoTiffOptions, GeoTiffWriter, ImageWriter,
    TiffLayout, BIGTIFF_AUTO_THRESHOLD_BYTES,
};

/// A single composite output request executed by `Scene::render_many`.
#[derive(Clone, Debug)]
pub struct CompositeRequest {
    pub composite: String,
    pub output_path: PathBuf,
    /// Optional per-request target area overriding `RenderOptions::target_area`.
    pub target_area: Option<AreaDefinition>,
    /// Optional enhancement preset name overriding the recipe default.
    pub enhancement: Option<String>,
}

impl CompositeRequest {
    pub fn new(composite: impl Into<String>, output_path: impl Into<PathBuf>) -> Self {
        Self {
            composite: composite.into(),
            output_path: output_path.into(),
            target_area: None,
            enhancement: None,
        }
    }

    pub fn with_target_area(mut self, area: AreaDefinition) -> Self {
        self.target_area = Some(area);
        self
    }

    pub fn with_enhancement(mut self, enhancement: impl Into<String>) -> Self {
        self.enhancement = Some(enhancement.into());
        self
    }
}

/// Shared rendering options for `Scene::render_many` / `Scene::render_composite`.
#[derive(Clone, Debug)]
pub struct RenderOptions {
    /// Target projection/grid area. `None` uses each composite's native GEOS grid.
    pub target_area: Option<AreaDefinition>,
    /// Optional native GEOS output resolution override in meters (e.g. `500`, `1000`, `2000`).
    /// Ignored when `target_area` is `Some`.
    pub native_resolution_m: Option<u32>,
    pub layout: TiffLayout,
    pub compression: Compression,
    pub format: PixelFormat,
    pub bigtiff: BigTiffMode,
    pub bigtiff_threshold_bytes: u64,
    /// Write Cloud Optimized GeoTIFF (2×2 overviews + IFDs-before-data layout). Requires tiled layout.
    pub cog: bool,
    pub resample_method: ResampleMethod,
    pub calib_mode: CalibMode,
    pub rayleigh_mode: RayleighMode,
    pub allow_sharpen: bool,
    /// Number of worker threads (`0` = auto).
    pub threads: usize,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            target_area: None,
            native_resolution_m: None,
            layout: TiffLayout::default(),
            compression: Compression::Deflate,
            format: PixelFormat::Rgba8,
            bigtiff: BigTiffMode::Auto,
            bigtiff_threshold_bytes: BIGTIFF_AUTO_THRESHOLD_BYTES,
            cog: false,
            resample_method: ResampleMethod::Bilinear,
            calib_mode: CalibMode::Nominal,
            rayleigh_mode: RayleighMode::LutRequired,
            allow_sharpen: true,
            threads: 0,
        }
    }
}

/// Report returned per composite rendered by `Scene`.
#[derive(Clone, Debug)]
pub struct RenderReport {
    pub composite: String,
    pub output_path: PathBuf,
    pub width: usize,
    pub height: usize,
    pub is_bigtiff: bool,
    pub overview_count: usize,
    pub stats: RenderStats,
    pub store_stats: StoreStats,
    pub elapsed: Duration,
}

/// High-level scene orchestrator managing dataset discovery, recipe overrides,
/// adaptive `BandStore` lifecycle & cross-call cache reuse, and multi-composite rendering.
pub struct Scene {
    dataset: Arc<dyn SatelliteDataset>,
    store_mode: BandStoreMode,
    cached_store: Mutex<Option<Arc<BandStore>>>,
    lut_dir: Option<PathBuf>,
    night_background: Option<Arc<NightBackground>>,
    registry: RecipeRegistry,
}

impl Scene {
    /// Auto-detect satellite dataset format at `path` and construct a `Scene`.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let p = path.as_ref();
        if p.is_dir() && is_hsd_dir(p) {
            return Self::from_hsd_dir(p);
        }
        if p.is_file() && is_hsd_file(p) {
            return Self::from_hsd_files(&[p.to_path_buf()]);
        }
        if p.is_dir() && is_abi_dir(p) {
            return Self::from_abi_dir(p);
        }
        if p.is_file() && is_abi_file(p) {
            return Self::from_abi_files(&[p.to_path_buf()]);
        }
        if p.is_dir() && is_fci_dir(p) {
            return Self::from_fci_dir(p);
        }
        if p.is_file() && is_fci_file(p) {
            return Self::from_fci_files(&[p.to_path_buf()]);
        }
        Err(ComposatError::Store(format!(
            "unsupported or unrecognized satellite dataset path '{}'",
            p.display()
        )))
    }

    pub fn from_hsd_dir(dir: impl AsRef<Path>) -> Result<Self> {
        let dataset = Arc::new(HsdDataset::from_dir(dir)?);
        Self::from_dataset(dataset)
    }

    pub fn from_hsd_files(paths: &[PathBuf]) -> Result<Self> {
        let dataset = Arc::new(HsdDataset::from_paths(paths)?);
        Self::from_dataset(dataset)
    }

    pub fn from_abi_dir(dir: impl AsRef<Path>) -> Result<Self> {
        let dataset = Arc::new(AbiDataset::from_dir(dir)?);
        Self::from_dataset(dataset)
    }

    pub fn from_abi_files(paths: &[PathBuf]) -> Result<Self> {
        let dataset = Arc::new(AbiDataset::from_files(paths)?);
        Self::from_dataset(dataset)
    }

    pub fn from_fci_dir(dir: impl AsRef<Path>) -> Result<Self> {
        let dataset = Arc::new(FciDataset::from_dir(dir)?);
        Self::from_dataset(dataset)
    }

    pub fn from_fci_files(paths: &[PathBuf]) -> Result<Self> {
        let dataset = Arc::new(FciDataset::from_files(paths)?);
        Self::from_dataset(dataset)
    }

    pub fn from_dataset(dataset: Arc<dyn SatelliteDataset>) -> Result<Self> {
        let registry = RecipeRegistry::builtin_for(dataset.sensor())?;
        Ok(Self {
            dataset,
            store_mode: BandStoreMode::Auto,
            cached_store: Mutex::new(None),
            lut_dir: None,
            night_background: None,
            registry,
        })
    }

    pub fn with_band_store(mut self, mode: BandStoreMode) -> Self {
        self.store_mode = mode;
        self.cached_store = Mutex::new(None);
        self
    }

    pub fn with_lut_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.lut_dir = Some(dir.into());
        self
    }

    pub fn with_night_background(mut self, path: impl AsRef<Path>) -> Result<Self> {
        self.night_background = Some(Arc::new(NightBackground::from_tiff(path)?));
        Ok(self)
    }

    pub fn with_recipes_from_file(mut self, path: impl AsRef<Path>) -> Result<Self> {
        self.registry.load_file(path)?;
        Ok(self)
    }

    #[inline]
    pub fn dataset(&self) -> &dyn SatelliteDataset {
        self.dataset.as_ref()
    }

    #[inline]
    pub fn dataset_arc(&self) -> Arc<dyn SatelliteDataset> {
        Arc::clone(&self.dataset)
    }

    #[inline]
    pub fn registry(&self) -> &RecipeRegistry {
        &self.registry
    }

    /// Release the persistent `BandStore`, dropping cached LRU blocks and spill tempfiles.
    pub fn clear_cache(&self) {
        if let Ok(mut guard) = self.cached_store.lock() {
            *guard = None;
        }
    }

    /// Snapshot cumulative I/O and cache statistics for the persistent `BandStore`.
    pub fn store_stats(&self) -> StoreStats {
        let Ok(guard) = self.cached_store.lock() else {
            return StoreStats::default();
        };
        guard.as_ref().map(|s| s.stats()).unwrap_or_default()
    }

    fn get_or_init_store(&self, mode: BandStoreMode) -> Result<Arc<BandStore>> {
        let mut guard = self
            .cached_store
            .lock()
            .map_err(|_| ComposatError::Store("scene band store lock poisoned".to_string()))?;
        if let Some(store) = guard.as_ref() {
            return Ok(Arc::clone(store));
        }
        let store = Arc::new(BandStore::new(Arc::clone(&self.dataset), mode));
        *guard = Some(Arc::clone(&store));
        Ok(store)
    }

    pub fn render_composite(
        &self,
        request: &CompositeRequest,
        options: &RenderOptions,
    ) -> Result<RenderReport> {
        let mut reports = self.render_many(std::slice::from_ref(request), options)?;
        Ok(reports.remove(0))
    }

    /// Render one or more composites sequentially while sharing the `Scene`'s persistent
    /// `BandStore` (for stateful modes) across calls until `clear_cache()` or `Scene` drop.
    pub fn render_many(
        &self,
        requests: &[CompositeRequest],
        options: &RenderOptions,
    ) -> Result<Vec<RenderReport>> {
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        if options.cog && !matches!(options.layout, TiffLayout::Tiled { .. }) {
            return Err(ComposatError::Writer(
                "COG output requires tiled layout (cannot combine cog with stripped layout)"
                    .to_string(),
            ));
        }

        // Pre-validate all composites, required bands, target areas, and Rayleigh LUTs
        // BEFORE opening any output GeoTIFF so missing LUTs leave no partial files on disk.
        let mut resolved: Vec<(&CompositeRequest, CompositeRecipe, AreaDefinition)> =
            Vec::with_capacity(requests.len());
        for req in requests {
            let mut recipe = self
                .registry
                .resolve_for_dataset(&req.composite, self.dataset.as_ref())?;
            if let Some(ref enh_name) = req.enhancement {
                if options.format == PixelFormat::Float32 {
                    return Err(ComposatError::Recipe(format!(
                        "composite '{}': --enhancement '{}' cannot be combined with Float32 format (Float32 writes raw physical values)",
                        req.composite, enh_name
                    )));
                }
                recipe = self.registry.apply_enhancement(&recipe, enh_name)?;
            }
            recipe.validate_format(options.format)?;
            let req_bands = recipe.required_bands();
            let mut wavelengths_um = Vec::with_capacity(req_bands.len());
            for band in &req_bands {
                self.dataset.ensure_band_complete(band)?;
                let meta = self.dataset.band_meta(band)?;
                wavelengths_um.push((band.clone(), meta.central_wavelength_um));
            }
            let ray_bands = recipe.rayleigh_bands();
            if !ray_bands.is_empty() {
                let _ = RayleighBandSet::load_for_bands(
                    self.dataset.sensor(),
                    &ray_bands,
                    recipe.atmosphere(),
                    options.rayleigh_mode,
                    self.lut_dir.as_deref(),
                    &wavelengths_um,
                )?;
            }
            let target_area = match req.target_area.as_ref().or(options.target_area.as_ref()) {
                Some(area) => area.clone(),
                None => {
                    self.resolve_native_area(&recipe, &req_bands, options.native_resolution_m)?
                }
            };
            resolved.push((req, recipe, target_area));
        }

        // Resolve adaptive BandStoreMode based on dataset access pattern.
        let effective_mode = match &self.store_mode {
            BandStoreMode::Auto => match self.dataset.access_pattern() {
                BandAccessPattern::RandomChunks => BandStoreMode::ChunkCached {
                    lru_budget_bytes: DEFAULT_LRU_BUDGET_BYTES,
                },
                BandAccessPattern::SequentialSegments => {
                    let can_stream = resolved.len() == 1
                        && resolved[0].0.target_area.is_none()
                        && options.target_area.is_none()
                        && matches!(options.layout, TiffLayout::Stripped { .. })
                        && {
                            let (_, ref recipe, ref target_area) = resolved[0];
                            recipe.required_bands().into_iter().all(|b| {
                                self.dataset.band_supports_streaming(&b)
                                    && self
                                        .dataset
                                        .band_meta(&b)
                                        .map(|m| {
                                            detect_strategy(&m.area, target_area)
                                                == ResampleStrategy::NativeDirect
                                        })
                                        .unwrap_or(false)
                            })
                        };
                    if can_stream {
                        BandStoreMode::NativeStreaming
                    } else {
                        BandStoreMode::SpillBacked {
                            cache_dir: None,
                            lru_budget_bytes: DEFAULT_LRU_BUDGET_BYTES,
                        }
                    }
                }
            },
            other => other.clone(),
        };

        let store = if matches!(effective_mode, BandStoreMode::NativeStreaming) {
            // NativeStreaming is stateless (lru_budget = 0, zero temp files); keep it ephemeral
            // so it never locks the Scene out of subsequent random-access renders.
            Arc::new(BandStore::new(Arc::clone(&self.dataset), effective_mode))
        } else {
            self.get_or_init_store(effective_mode)?
        };
        let sched_opts = ScheduleOptions {
            layout: options.layout,
            resample_method: options.resample_method,
            format: options.format,
            threads: options.threads,
            calib_mode: options.calib_mode,
            rayleigh_mode: options.rayleigh_mode,
            lut_dir: self.lut_dir.clone(),
            allow_sharpen: options.allow_sharpen,
            angle_coarse_step: crate::geo::DEFAULT_ANGLE_COARSE_STEP,
            night_background: self.night_background.clone(),
        };

        let cog_spool_dir: Option<&Path> = match &self.store_mode {
            BandStoreMode::SpillBacked { cache_dir, .. } => cache_dir.as_deref(),
            BandStoreMode::MemoryBounded { spill_dir, .. } => spill_dir.as_deref(),
            _ => None,
        };

        let mut reports = Vec::with_capacity(resolved.len());
        for (req, recipe, target_area) in resolved {
            let t0 = Instant::now();
            let gt_opts = GeoTiffOptions {
                layout: options.layout,
                compression: options.compression,
                format: options.format,
                bigtiff: options.bigtiff,
                bigtiff_threshold_bytes: options.bigtiff_threshold_bytes,
            };
            let (writer, bigtiff_flag, overview_count): (
                Box<dyn ImageWriter>,
                Option<Arc<std::sync::atomic::AtomicBool>>,
                usize,
            ) = if options.cog {
                let cog_opts = CogOptions::try_from(gt_opts)?;
                let w = CogWriter::create_in(&req.output_path, &target_area, cog_opts, cog_spool_dir)?;
                let flag = w.bigtiff_flag();
                let ovs = w.overview_dimensions().len();
                (Box::new(w), Some(flag), ovs)
            } else {
                let w = GeoTiffWriter::create(&req.output_path, &target_area, gt_opts)?;
                let is_big = w.is_bigtiff();
                let flag = Arc::new(std::sync::atomic::AtomicBool::new(is_big));
                (Box::new(w), Some(flag), 0)
            };
            let stats = TileScheduler::render_composite(
                store.as_ref(),
                &recipe,
                &target_area,
                writer,
                sched_opts.clone(),
            )?;
            let is_bigtiff = bigtiff_flag
                .map(|f| f.load(Ordering::Relaxed))
                .unwrap_or(false);
            reports.push(RenderReport {
                composite: req.composite.clone(),
                output_path: req.output_path.clone(),
                width: target_area.width(),
                height: target_area.height(),
                is_bigtiff,
                overview_count,
                stats,
                store_stats: store.stats(),
                elapsed: t0.elapsed(),
            });
        }

        Ok(reports)
    }

    fn resolve_native_area(
        &self,
        recipe: &CompositeRecipe,
        required_bands: &[BandKey],
        resolution_override_m: Option<u32>,
    ) -> Result<AreaDefinition> {
        let target_res = resolution_override_m
            .unwrap_or_else(|| recipe.default_native_resolution_m_for(self.dataset.as_ref()));
        // Prefer a required band whose nominal resolution matches `target_res`.
        for band in required_bands {
            if let Ok(meta) = self.dataset.band_meta(band) {
                if meta.nominal_resolution_m == target_res {
                    return Ok(meta.area.clone());
                }
            }
        }
        // Otherwise look for any complete band in the dataset at `target_res`.
        for band in self.dataset.available_bands() {
            if let Ok(meta) = self.dataset.band_meta(&band) {
                if meta.nominal_resolution_m == target_res
                    && self.dataset.ensure_band_complete(&band).is_ok()
                {
                    return Ok(meta.area.clone());
                }
            }
        }
        // Fallback: use the first required band.
        Ok(self.dataset.band_meta(&required_bands[0])?.area.clone())
    }
}
