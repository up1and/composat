use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::band::{BandKey, CalibMode, CalibrationTarget, PhysicalQuantity, SensorKind};
use crate::compositor::NightBackground;
use crate::enhancer::{PixelFormat, PixelFormatMode};
use crate::error::{ComposatError, Result};
use crate::geo::AreaDefinition;
use crate::modifier::{RayleighBandSet, RayleighMode, RayleighSource};
use crate::reader::abi::{is_abi_dir, is_abi_file, AbiDataset};
use crate::reader::agri::{is_agri_dir, is_agri_file, AgriDataset};
use crate::reader::fci::{is_fci_dir, is_fci_file, FciDataset};
use crate::reader::hsd::{is_hsd_dir, is_hsd_file, HsdDataset};
use crate::reader::{BandAccessPattern, SatelliteDataset};
use crate::recipe::{CompositeRecipe, RecipeRegistry};
use crate::resample::{CoordMapCacheStats, ResampleMethod, TileCoordMapCache};
use crate::scheduler::{
    resolve_thread_count, target_resolution_m, BatchCompositeTarget, BatchScheduleOptions,
    TileScheduler,
};
use crate::store::{BandStore, BandStoreMode, StoreStats};
use crate::writer::{
    BigTiffMode, CogOptions, CogWriter, Compression, GeoTiffOptions, GeoTiffWriter, ImageWriter,
    NetcdfMetadata, NetcdfOptions, NetcdfWriter, OutputFormat, PngOptions, PngWriter, TiffLayout,
    WebpOptions, WebpWriter, BIGTIFF_AUTO_THRESHOLD_BYTES, DEFAULT_NETCDF_DEFLATE_LEVEL,
    DEFAULT_PNG_STRIP_ROWS, MAX_WEBP_DIMENSION,
};

/// Rendering options for `Scene::render` and `Scene::validate`.
#[derive(Clone, Debug)]
pub struct RenderOptions {
    /// Target projection/grid area. `None` uses the composite's native GEOS grid.
    pub target_area: Option<AreaDefinition>,
    /// Optional enhancement preset name overriding the recipe default.
    pub enhancement: Option<String>,
    /// Optional native GEOS output resolution override in meters (e.g. `500`, `1000`, `2000`).
    /// Ignored when `target_area` is `Some`.
    pub native_resolution_m: Option<u32>,
    /// Optional output container format override. `None` infers from the output path extension in `Scene::render`.
    pub output_format: Option<OutputFormat>,
    pub layout: TiffLayout,
    pub compression: Compression,
    pub format: PixelFormatMode,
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
            enhancement: None,
            native_resolution_m: None,
            output_format: None,
            layout: TiffLayout::default(),
            compression: Compression::Deflate,
            format: PixelFormatMode::Auto { nodata: 0 },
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

/// Phase breakdown of wall-clock durations for a single `Scene::render` call.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct RenderTimings {
    pub prepare: Duration,
    pub render: Duration,
    pub finalize: Duration,
    pub total: Duration,
}

/// Report returned per composite rendered by `Scene`.
#[derive(Clone, Debug)]
pub struct RenderReport {
    pub composite: String,
    pub output_path: PathBuf,
    pub output_format: OutputFormat,
    pub pixel_format: PixelFormat,
    pub width: usize,
    pub height: usize,
    pub file_bytes: u64,
    pub is_bigtiff: bool,
    pub overview_count: usize,
    pub tiles_written: usize,
    pub used_analytic_rayleigh: bool,
    pub sharpened: bool,
    pub timings: RenderTimings,
    /// Per-render `BandStore` delta (`bytes_in_memory` holds the current snapshot).
    /// Use [`Scene::store_stats`] for cumulative lifetime totals.
    pub store_stats: StoreStats,
}

struct CachedThreadPool {
    inner: Mutex<Option<(usize, Arc<rayon::ThreadPool>)>>,
}

impl CachedThreadPool {
    fn new() -> Self {
        Self { inner: Mutex::new(None) }
    }

    fn get_or_init(&self, threads: usize) -> Result<Arc<rayon::ThreadPool>> {
        let n_threads = resolve_thread_count(threads);
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| ComposatError::Store("scene thread pool lock poisoned".to_string()))?;
        if let Some((cached_n, pool)) = guard.as_ref() {
            if *cached_n == n_threads {
                return Ok(Arc::clone(pool));
            }
        }
        let pool = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(n_threads)
                .build()
                .map_err(|e| ComposatError::Resample(format!("failed to create rayon pool: {e}")))?,
        );
        *guard = Some((n_threads, Arc::clone(&pool)));
        Ok(pool)
    }
}

enum WriterPlan {
    GeoTiff(GeoTiffOptions),
    Cog(CogOptions),
    Png { rows_per_strip: usize },
    Webp,
    NetCdf { deflate_level: Option<u8>, shuffle: bool },
}

struct ValidatedRenderPlan {
    recipe: CompositeRecipe,
    target_area: AreaDefinition,
    target_res_m: u32,
    rayleigh_set: Option<Arc<RayleighBandSet>>,
    layout: TiffLayout,
    format: PixelFormat,
    output_format: OutputFormat,
    writer: WriterPlan,
}

impl ValidatedRenderPlan {
    fn build(
        scene: &Scene,
        composite: &str,
        options: &RenderOptions,
        output_format: OutputFormat,
    ) -> Result<Self> {
        let mut recipe = scene.registry.resolve_for_dataset(composite, scene.dataset.as_ref())?;
        if let Some(ref enh_name) = options.enhancement {
            if options.format == PixelFormatMode::Explicit(PixelFormat::Float32) {
                return Err(ComposatError::Recipe(format!(
                    "composite '{composite}': enhancement override '{enh_name}' cannot be combined with Float32 format (Float32 writes raw physical values)"
                )));
            }
            recipe = scene.registry.apply_enhancement(&recipe, enh_name)?;
        }

        let format = match options.format {
            PixelFormatMode::Explicit(fmt) => fmt,
            PixelFormatMode::Auto { nodata } => {
                if recipe.is_scalar() && output_format != OutputFormat::Webp {
                    PixelFormat::Gray8 { nodata }
                } else {
                    PixelFormat::Rgba8
                }
            }
        };

        if options.cog && output_format != OutputFormat::GeoTiff {
            return Err(ComposatError::Writer("COG output is only supported for GeoTIFF".to_string()));
        }
        let (layout, writer) = match output_format {
            OutputFormat::GeoTiff => {
                let gt_opts = GeoTiffOptions {
                    layout: options.layout, compression: options.compression, format,
                    bigtiff: options.bigtiff, bigtiff_threshold_bytes: options.bigtiff_threshold_bytes,
                };
                if options.cog {
                    if !matches!(options.layout, TiffLayout::Tiled { .. }) {
                        return Err(ComposatError::Writer("COG output requires tiled layout (cannot combine cog with stripped layout)".to_string()));
                    }
                    (options.layout, WriterPlan::Cog(CogOptions::try_from(gt_opts)?))
                } else {
                    (options.layout, WriterPlan::GeoTiff(gt_opts))
                }
            }
            OutputFormat::Png => {
                if format == PixelFormat::Float32 {
                    return Err(ComposatError::Writer("PNG output does not support Float32 pixel format (use rgba8, rgb8, or gray8)".to_string()));
                }
                let rows_per_strip = match options.layout {
                    TiffLayout::Stripped { rows_per_strip } => rows_per_strip,
                    TiffLayout::Tiled { tile_height, .. } => tile_height.min(DEFAULT_PNG_STRIP_ROWS).max(1),
                };
                (TiffLayout::Stripped { rows_per_strip }, WriterPlan::Png { rows_per_strip })
            }
            OutputFormat::Webp => {
                if matches!(format, PixelFormat::Gray8 { .. } | PixelFormat::Float32) {
                    return Err(ComposatError::Writer("WebP output only supports rgba8 and rgb8 pixel formats (gray8 and float32 are not supported)".to_string()));
                }
                (options.layout, WriterPlan::Webp)
            }
            OutputFormat::NetCdf => {
                let (deflate_level, shuffle) = match options.compression {
                    Compression::Deflate => (Some(DEFAULT_NETCDF_DEFLATE_LEVEL), true),
                    Compression::None => (None, false),
                    Compression::Lzw | Compression::Zstd => return Err(ComposatError::Writer("NetCDF output only supports deflate and none compression (lzw and zstd are not supported)".to_string())),
                };
                (options.layout, WriterPlan::NetCdf { deflate_level, shuffle })
            }
        };

        recipe.validate_format(format)?;
        let req_bands = recipe.required_bands();
        let target_area = match options.target_area.as_ref() {
            Some(area) => area.clone(),
            None => scene.resolve_native_area(&recipe, &req_bands, options.native_resolution_m)?,
        };
        let target_res_m = target_resolution_m(&target_area);
        let wavelengths_um: Vec<_> = req_bands
            .iter()
            .map(|b| Ok((b.clone(), scene.dataset.band_meta_for_resolution(b, target_res_m)?.central_wavelength_um)))
            .collect::<Result<_>>()?;
        let ray_bands = recipe.rayleigh_bands();
        let rayleigh_set = if ray_bands.is_empty() { None }
            else { Some(scene.load_rayleigh_set(&ray_bands, recipe.atmosphere(), options.rayleigh_mode, &wavelengths_um)?) };
        let (w, h) = (target_area.width(), target_area.height());
        if output_format == OutputFormat::Png && (w > i32::MAX as usize || h > i32::MAX as usize) {
            return Err(ComposatError::Writer(format!("PNG dimensions {w}x{h} exceed maximum supported size {}x{}", i32::MAX, i32::MAX)));
        }
        if output_format == OutputFormat::Webp && (w > MAX_WEBP_DIMENSION || h > MAX_WEBP_DIMENSION) {
            return Err(ComposatError::Writer(format!("WebP dimensions {w}x{h} exceed WebP maximum size {MAX_WEBP_DIMENSION}x{MAX_WEBP_DIMENSION}; use --resolution or --bbox/--size (target_area) to downscale")));
        }
        Ok(Self { recipe, target_area, target_res_m, rayleigh_set, layout, format, output_format, writer })
    }

    fn create_writer(&self, out_path: &Path, composite: &str, scene: &Scene) -> Result<(Box<dyn ImageWriter>, Arc<AtomicBool>, usize)> {
        let no_big = || Arc::new(AtomicBool::new(false));
        let (w, h) = (self.target_area.width(), self.target_area.height());
        Ok(match self.writer {
            WriterPlan::GeoTiff(opts) => {
                let wr = GeoTiffWriter::create(out_path, &self.target_area, opts)?;
                let flag = wr.bigtiff_flag();
                (Box::new(wr), flag, 0)
            }
            WriterPlan::Cog(opts) => {
                let wr = CogWriter::create_in(out_path, &self.target_area, opts, scene.cog_spool_dir())?;
                let (flag, ovs) = (wr.bigtiff_flag(), wr.overview_dimensions().len());
                (Box::new(wr), flag, ovs)
            }
            WriterPlan::Png { rows_per_strip } => (
                Box::new(PngWriter::create(out_path, w, h, PngOptions { format: self.format, rows_per_strip })?), no_big(), 0,
            ),
            WriterPlan::Webp => (
                Box::new(WebpWriter::create(out_path, w, h, WebpOptions { layout: self.layout, format: self.format })?), no_big(), 0,
            ),
            WriterPlan::NetCdf { deflate_level, shuffle } => {
                let metadata = scene.build_netcdf_metadata(composite, &self.recipe, self.format, self.target_res_m);
                (Box::new(NetcdfWriter::create(out_path, &self.target_area, NetcdfOptions { layout: self.layout, format: self.format, deflate_level, shuffle, metadata })?), no_big(), 0)
            }
        })
    }
}

fn classify_sensor_file(path: &Path) -> Result<SensorKind> {
    if is_hsd_file(path) {
        Ok(SensorKind::Ahi)
    } else if is_abi_file(path) {
        Ok(SensorKind::Abi)
    } else if is_fci_file(path) {
        Ok(SensorKind::Fci)
    } else if is_agri_file(path) {
        Ok(SensorKind::Agri)
    } else {
        Err(ComposatError::Store(format!(
            "unsupported or unrecognized satellite dataset file '{}'",
            path.display()
        )))
    }
}

/// Single job entry for [`Scene::render_batch`].
#[derive(Clone, Debug)]
pub struct BatchRenderJob {
    pub composite: String,
    pub output_path: PathBuf,
    pub options: RenderOptions,
}

impl BatchRenderJob {
    pub fn new(
        composite: impl Into<String>,
        output_path: impl Into<PathBuf>,
        options: RenderOptions,
    ) -> Self {
        Self {
            composite: composite.into(),
            output_path: output_path.into(),
            options,
        }
    }
}

/// Maximum total memory budgeted to concurrent full-frame buffered writers
/// (`Webp` / `NetCdf`) within a single fused `Scene::render_batch` group (256 MiB).
const MAX_FUSED_FRAME_BUFFER_BYTES: usize = 256 * 1024 * 1024;

pub struct PreparedBatch {
    jobs: Vec<BatchRenderJob>,
    plans: Vec<ValidatedRenderPlan>,
    frame_buf_bytes: Vec<usize>,
    validate_elapsed: Duration,
}

impl PreparedBatch {
    #[inline]
    pub fn len(&self) -> usize { self.jobs.len() }

    #[inline]
    pub fn is_empty(&self) -> bool { self.jobs.is_empty() }

    #[inline]
    pub fn uses_rayleigh(&self, idx: usize) -> bool {
        self.plans.get(idx).is_some_and(|p| p.rayleigh_set.is_some())
    }
}

/// High-level scene orchestrator managing dataset discovery, recipe overrides,
/// adaptive `BandStore` lifecycle & cross-call cache reuse, and composite rendering.
pub struct Scene {
    dataset: Arc<dyn SatelliteDataset>,
    store_mode: BandStoreMode,
    cache_dir: Option<PathBuf>,
    max_cache_bytes: Option<u64>,
    cached_store: Mutex<Option<Arc<BandStore>>>,
    rayleigh_cache: Mutex<HashMap<(String, RayleighMode, BandKey, u64), RayleighSource>>,
    coord_map_cache: Arc<TileCoordMapCache>,
    thread_pool: CachedThreadPool,
    lut_dir: Option<PathBuf>,
    night_background: Option<Arc<NightBackground>>,
    registry: RecipeRegistry,
}

impl Scene {
    /// Auto-detect satellite dataset format at `path` and construct a `Scene`.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let p = path.as_ref();
        if p.is_dir() {
            if is_hsd_dir(p) {
                return Self::from_hsd_dir(p);
            }
            if is_abi_dir(p) {
                return Self::from_abi_dir(p);
            }
            if is_fci_dir(p) {
                return Self::from_fci_dir(p);
            }
            if is_agri_dir(p) {
                return Self::from_agri_dir(p);
            }
        } else if p.is_file() {
            return Self::open_files(&[p.to_path_buf()]);
        }
        Err(ComposatError::Store(format!(
            "unsupported or unrecognized satellite dataset path '{}'",
            p.display()
        )))
    }

    /// Auto-detect satellite dataset format from a non-empty, homogeneous list of files.
    pub fn open_files(paths: &[PathBuf]) -> Result<Self> {
        let Some((first_path, rest)) = paths.split_first() else {
            return Err(ComposatError::Store("no satellite dataset files provided".to_string()));
        };
        let first = classify_sensor_file(first_path)?;
        for p in rest {
            let sensor = classify_sensor_file(p)?;
            if sensor != first {
                return Err(ComposatError::Store(format!(
                    "mixed satellite dataset formats in file list: {first} and {sensor}"
                )));
            }
        }
        match first {
            SensorKind::Ahi => Self::from_hsd_files(paths),
            SensorKind::Abi => Self::from_abi_files(paths),
            SensorKind::Fci => Self::from_fci_files(paths),
            SensorKind::Agri => Self::from_agri_files(paths),
        }
    }

    pub fn from_hsd_dir(dir: impl AsRef<Path>) -> Result<Self> {
        Self::from_dataset(Arc::new(HsdDataset::from_dir(dir)?))
    }

    pub fn from_hsd_files(paths: &[PathBuf]) -> Result<Self> {
        Self::from_dataset(Arc::new(HsdDataset::from_paths(paths)?))
    }

    pub fn from_abi_dir(dir: impl AsRef<Path>) -> Result<Self> {
        Self::from_dataset(Arc::new(AbiDataset::from_dir(dir)?))
    }

    pub fn from_abi_files(paths: &[PathBuf]) -> Result<Self> {
        Self::from_dataset(Arc::new(AbiDataset::from_files(paths)?))
    }

    pub fn from_fci_dir(dir: impl AsRef<Path>) -> Result<Self> {
        Self::from_dataset(Arc::new(FciDataset::from_dir(dir)?))
    }

    pub fn from_fci_files(paths: &[PathBuf]) -> Result<Self> {
        Self::from_dataset(Arc::new(FciDataset::from_files(paths)?))
    }

    pub fn from_agri_dir(dir: impl AsRef<Path>) -> Result<Self> {
        Self::from_dataset(Arc::new(AgriDataset::from_dir(dir)?))
    }

    pub fn from_agri_files(paths: &[PathBuf]) -> Result<Self> {
        Self::from_dataset(Arc::new(AgriDataset::from_files(paths)?))
    }

    pub fn from_dataset(dataset: Arc<dyn SatelliteDataset>) -> Result<Self> {
        let registry = RecipeRegistry::builtin_for(dataset.sensor())?;
        Ok(Self {
            dataset,
            store_mode: BandStoreMode::auto(),
            cache_dir: None,
            max_cache_bytes: None,
            cached_store: Mutex::new(None),
            rayleigh_cache: Mutex::new(HashMap::new()),
            coord_map_cache: Arc::new(TileCoordMapCache::with_default_budget()),
            thread_pool: CachedThreadPool::new(),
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

    /// Set an optional persistent `mmap` cache directory retaining decoded bands across runs.
    ///
    /// Files stored here are NOT deleted by [`Scene::clear_cache`] or when `Scene` is dropped.
    pub fn with_cache_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.cache_dir = Some(dir.into());
        self.cached_store = Mutex::new(None);
        self
    }

    /// Set an optional soft byte cap for retained `.cmmap` files in the persistent cache directory.
    pub fn with_max_cache_bytes(mut self, max_bytes: Option<u64>) -> Self {
        self.max_cache_bytes = max_bytes;
        self.cached_store = Mutex::new(None);
        self
    }

    pub fn with_lut_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.lut_dir = Some(dir.into());
        self.rayleigh_cache = Mutex::new(HashMap::new());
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

    /// Return the composite's native output resolution in meters for this dataset.
    pub fn native_resolution(&self, composite: &str) -> Result<u32> {
        let recipe = self.registry.resolve_for_dataset(composite, self.dataset.as_ref())?;
        for band in recipe.required_bands() {
            self.dataset.band_meta(&band)?;
        }
        Ok(recipe.default_native_resolution_m_for(self.dataset.as_ref()))
    }

    /// Release the persistent `BandStore`, cached Rayleigh LUTs, and cached `TileCoordMap`s,
    /// dropping LRU blocks and spill tempfiles. The shared Rayon thread pool stays alive until `Scene` drop.
    pub fn clear_cache(&self) {
        if let Ok(mut guard) = self.cached_store.lock() {
            *guard = None;
        }
        if let Ok(mut guard) = self.rayleigh_cache.lock() {
            guard.clear();
        }
        self.coord_map_cache.clear();
    }

    /// Snapshot cumulative hit/miss counters for the shared inverse-projection `TileCoordMapCache`.
    pub fn coord_map_cache_stats(&self) -> CoordMapCacheStats {
        self.coord_map_cache.stats()
    }

    fn load_rayleigh_set(&self, bands: &[BandKey], atmosphere: &str, mode: RayleighMode, wavelengths_um: &[(BandKey, f64)]) -> Result<Arc<RayleighBandSet>> {
        let lock = || self.rayleigh_cache.lock().map_err(|_| ComposatError::Store("scene rayleigh cache lock poisoned".to_string()));
        let wl_bits = |band: &BandKey| {
            wavelengths_um
                .iter()
                .find(|(b, _)| b == band)
                .map_or(0u64, |(_, wl)| wl.to_bits())
        };
        let (mut set, mut missing) = (RayleighBandSet::new(), Vec::new());
        {
            let guard = lock()?;
            for band in bands {
                if let Some(src) = guard.get(&(atmosphere.to_string(), mode, band.clone(), wl_bits(band))) {
                    set.insert(band.clone(), src.clone());
                } else {
                    missing.push(band.clone());
                }
            }
        }
        if !missing.is_empty() {
            let loaded = RayleighBandSet::load_for_bands(self.dataset.sensor(), &missing, atmosphere, mode, self.lut_dir.as_deref(), wavelengths_um)?;
            let mut guard = lock()?;
            for (band, src) in loaded.entries() {
                let cached = guard
                    .entry((atmosphere.to_string(), mode, band.clone(), wl_bits(band)))
                    .or_insert_with(|| src.clone());
                set.insert(band.clone(), cached.clone());
            }
        }
        Ok(Arc::new(set))
    }

    /// Snapshot cumulative I/O and cache statistics for the persistent `BandStore`.
    pub fn store_stats(&self) -> StoreStats {
        self.cached_store.lock().ok().and_then(|g| g.as_ref().map(|s| s.stats())).unwrap_or_default()
    }

    fn resolve_store_mode(&self) -> BandStoreMode {
        match &self.store_mode {
            BandStoreMode::Auto { spill_dir, lru_budget_bytes } => match self.dataset.access_pattern() {
                BandAccessPattern::RandomChunks => BandStoreMode::ChunkCached { lru_budget_bytes: *lru_budget_bytes },
                BandAccessPattern::SequentialSegments => BandStoreMode::SpillBacked { spill_dir: spill_dir.clone(), lru_budget_bytes: *lru_budget_bytes },
            },
            other => other.clone(),
        }
    }

    fn cog_spool_dir(&self) -> Option<&Path> {
        match &self.store_mode {
            BandStoreMode::Auto { spill_dir, .. }
            | BandStoreMode::SpillBacked { spill_dir, .. }
            | BandStoreMode::MemoryBounded { spill_dir, .. } => spill_dir.as_deref(),
            BandStoreMode::ChunkCached { .. } => None,
        }
    }

    fn build_netcdf_metadata(
        &self,
        composite: &str,
        recipe: &CompositeRecipe,
        format: PixelFormat,
        target_res_m: u32,
    ) -> NetcdfMetadata {
        let long_name = if recipe.description.is_empty() { composite } else { &recipe.description };
        let units = (format == PixelFormat::Float32 && recipe.is_single_band()).then(|| {
            if recipe.calibration == CalibrationTarget::Radiance {
                Some(PhysicalQuantity::Radiance.unit().to_string())
            } else {
                let req = recipe.required_bands();
                (req.len() == 1)
                    .then(|| self.dataset.band_meta_for_resolution(&req[0], target_res_m).ok().map(|m| m.quantity.unit().to_string()))
                    .flatten()
            }
        }).flatten();
        NetcdfMetadata {
            variable_name: Some(composite.to_string()),
            long_name: Some(long_name.to_string()),
            units,
            platform: Some(self.dataset.platform().to_string()),
            sensor: Some(self.dataset.sensor().name().to_string()),
            observation_time: Some(crate::reader::mjd_to_utc_string(self.dataset.obs_time_midpoint_mjd())),
            composite: Some(composite.to_string()),
        }
    }

    fn get_or_init_store(&self) -> Result<Arc<BandStore>> {
        let mut guard = self
            .cached_store
            .lock()
            .map_err(|_| ComposatError::Store("scene band store lock poisoned".to_string()))?;
        if let Some(store) = guard.as_ref() {
            return Ok(Arc::clone(store));
        }
        let store = Arc::new(BandStore::with_cache_dir_and_limit(
            Arc::clone(&self.dataset),
            self.resolve_store_mode(),
            self.cache_dir.clone(),
            self.max_cache_bytes,
        ));
        *guard = Some(Arc::clone(&store));
        Ok(store)
    }

    #[inline]
    fn resolve_output_format(output_path: &Path, options: &RenderOptions) -> Result<OutputFormat> {
        options
            .output_format
            .map_or_else(|| OutputFormat::from_path(output_path), Ok)
    }

    /// Validate a composite render request without opening any output file.
    ///
    /// When `options.output_format` is `None`, this defaults to `OutputFormat::GeoTiff`.
    /// Callers inferring the container format from an output file extension should use
    /// [`validate_for_path`](Self::validate_for_path) so container-specific rules match
    /// [`render`](Self::render).
    ///
    /// Also warms the `Scene`-level Rayleigh LUT cache so a subsequent [`render`](Self::render)
    /// call does not reload `.rlut` files from disk.
    pub fn validate(&self, composite: &str, options: &RenderOptions) -> Result<()> {
        let output_format = options.output_format.unwrap_or(OutputFormat::GeoTiff);
        ValidatedRenderPlan::build(self, composite, options, output_format)?;
        Ok(())
    }

    /// Validate a composite render request against `output_path` without opening any output file.
    ///
    /// Resolves `OutputFormat` using the same rule as [`render`](Self::render): `options.output_format`
    /// if set, otherwise inferred from `output_path`'s extension.
    ///
    /// Also warms the `Scene`-level Rayleigh LUT cache so a subsequent [`render`](Self::render)
    /// call does not reload `.rlut` files from disk.
    pub fn validate_for_path(
        &self,
        composite: &str,
        output_path: impl AsRef<Path>,
        options: &RenderOptions,
    ) -> Result<()> {
        let output_format = Self::resolve_output_format(output_path.as_ref(), options)?;
        ValidatedRenderPlan::build(self, composite, options, output_format)?;
        Ok(())
    }

    /// Render a single composite while sharing the `Scene`'s persistent `BandStore`,
    /// Rayleigh LUT cache, and Rayon thread pool across calls until `clear_cache()` or drop.
    pub fn render(
        &self,
        composite: &str,
        output_path: impl AsRef<Path>,
        options: &RenderOptions,
    ) -> Result<RenderReport> {
        let mut reports = self.render_batch(&[BatchRenderJob::new(
            composite,
            output_path.as_ref(),
            options.clone(),
        )])?;
        Ok(reports.pop().expect("single-job batch returns one RenderReport"))
    }

    /// Validate all batch jobs once up front without creating any output files or directories.
    pub fn prepare_batch(&self, jobs: &[BatchRenderJob]) -> Result<PreparedBatch> {
        let t_validate = Instant::now();
        let mut plans = Vec::with_capacity(jobs.len());
        let mut frame_buf_bytes = Vec::with_capacity(jobs.len());
        for job in jobs {
            let output_format = Self::resolve_output_format(&job.output_path, &job.options)?;
            let plan = ValidatedRenderPlan::build(self, &job.composite, &job.options, output_format)?;
            let buf_bytes = match plan.writer {
                WriterPlan::Webp | WriterPlan::NetCdf { .. } => plan
                    .target_area
                    .width()
                    .saturating_mul(plan.target_area.height())
                    .saturating_mul(plan.format.bytes_per_pixel()),
                WriterPlan::GeoTiff(_) | WriterPlan::Cog(_) | WriterPlan::Png { .. } => 0,
            };
            frame_buf_bytes.push(buf_bytes);
            plans.push(plan);
        }
        Ok(PreparedBatch {
            jobs: jobs.to_vec(),
            plans,
            frame_buf_bytes,
            validate_elapsed: t_validate.elapsed(),
        })
    }

    /// Validate all jobs up front and render compatible jobs in fused multi-composite passes
    /// sharing `TileCoordMap`s, calibrated band planes, and angle buffers.
    ///
    /// Reports are returned in the exact same order as `jobs`.
    pub fn render_batch(&self, jobs: &[BatchRenderJob]) -> Result<Vec<RenderReport>> {
        if jobs.is_empty() {
            return Ok(Vec::new());
        }
        let prepared = self.prepare_batch(jobs)?;
        self.render_prepared_batch(prepared)
    }

    /// Execute a previously validated [`PreparedBatch`] without re-parsing recipes.
    pub fn render_prepared_batch(&self, prepared: PreparedBatch) -> Result<Vec<RenderReport>> {
        let PreparedBatch { jobs, plans, frame_buf_bytes, validate_elapsed } = prepared;
        if jobs.is_empty() {
            return Ok(Vec::new());
        }

        // Partition compatible jobs into fused groups without exceeding the in-memory frame buffer cap
        // or placing duplicate output paths in the same pass.
        struct FusedGroup {
            indices: Vec<usize>,
            frame_bytes: usize,
        }
        let mut groups: Vec<FusedGroup> = Vec::new();
        for idx in 0..jobs.len() {
            let job = &jobs[idx];
            let plan = &plans[idx];
            let need_bytes = frame_buf_bytes[idx];
            let found = groups.iter_mut().find(|g| {
                let rep_idx = g.indices[0];
                let rep_job = &jobs[rep_idx];
                let rep_plan = &plans[rep_idx];
                rep_plan.target_area.is_same_grid(&plan.target_area)
                    && rep_plan.layout == plan.layout
                    && rep_job.options.resample_method == job.options.resample_method
                    && rep_job.options.threads == job.options.threads
                    && g.indices
                        .iter()
                        .all(|&member| jobs[member].output_path != job.output_path)
                    && (need_bytes == 0
                        || g.frame_bytes.saturating_add(need_bytes) <= MAX_FUSED_FRAME_BUFFER_BYTES)
            });
            if let Some(group) = found {
                group.frame_bytes = group.frame_bytes.saturating_add(need_bytes);
                group.indices.push(idx);
            } else {
                groups.push(FusedGroup {
                    indices: vec![idx],
                    frame_bytes: need_bytes,
                });
            }
        }

        let store = self.get_or_init_store()?;
        let mut reports: Vec<Option<RenderReport>> = vec![None; jobs.len()];
        let per_job_validate = validate_elapsed / (jobs.len() as u32);

        for group in groups {
            let t_group = Instant::now();
            let rep_idx = group.indices[0];
            let rep_job = &jobs[rep_idx];
            let rep_plan = &plans[rep_idx];
            let thread_pool = Some(self.thread_pool.get_or_init(rep_job.options.threads)?);

            let mut targets = Vec::with_capacity(group.indices.len());
            let mut bigtiff_flags = Vec::with_capacity(group.indices.len());
            let mut overview_counts = Vec::with_capacity(group.indices.len());
            for &idx in &group.indices {
                let job = &jobs[idx];
                let plan = &plans[idx];
                let (writer, bigtiff_flag, overview_count) =
                    plan.create_writer(&job.output_path, &job.composite, self)?;
                bigtiff_flags.push(bigtiff_flag);
                overview_counts.push(overview_count);
                targets.push(BatchCompositeTarget {
                    recipe: &plan.recipe,
                    writer,
                    format: plan.format,
                    calib_mode: job.options.calib_mode,
                    rayleigh_mode: job.options.rayleigh_mode,
                    lut_dir: self.lut_dir.clone(),
                    rayleigh_set: plan.rayleigh_set.clone(),
                    allow_sharpen: job.options.allow_sharpen,
                });
            }

            let group_prepare = t_group.elapsed() + per_job_validate;
            let store_before = store.stats();
            let batch_opts = BatchScheduleOptions {
                layout: rep_plan.layout,
                resample_method: rep_job.options.resample_method,
                threads: rep_job.options.threads,
                thread_pool,
                angle_coarse_step: crate::geo::DEFAULT_ANGLE_COARSE_STEP,
                night_background: self.night_background.clone(),
                coord_map_cache: Some(Arc::clone(&self.coord_map_cache)),
            };
            let stats_vec = TileScheduler::render_batch(
                store.as_ref(),
                &rep_plan.target_area,
                targets,
                batch_opts,
            )?;
            let group_total = t_group.elapsed() + per_job_validate;
            let store_after = store.stats();
            let store_delta = store_after.delta_since(store_before);
            let live_only = StoreStats {
                bytes_in_memory: store_after.bytes_in_memory,
                block_cache_bytes: store_after.block_cache_bytes,
                ..StoreStats::default()
            };

            for (pos, &idx) in group.indices.iter().enumerate() {
                let job = &jobs[idx];
                let plan = &plans[idx];
                let stats = stats_vec[pos];
                let timings = RenderTimings {
                    prepare: group_prepare + stats.prepare_elapsed,
                    render: stats.render_elapsed,
                    finalize: stats.finalize_elapsed,
                    total: group_total,
                };
                reports[idx] = Some(RenderReport {
                    composite: job.composite.clone(),
                    output_path: job.output_path.clone(),
                    output_format: plan.output_format,
                    pixel_format: plan.format,
                    width: plan.target_area.width(),
                    height: plan.target_area.height(),
                    file_bytes: std::fs::metadata(&job.output_path).map(|m| m.len()).unwrap_or(0),
                    is_bigtiff: bigtiff_flags[pos].load(Ordering::Relaxed),
                    overview_count: overview_counts[pos],
                    tiles_written: stats.tiles_written,
                    used_analytic_rayleigh: stats.used_analytic_rayleigh,
                    sharpened: stats.sharpened,
                    timings,
                    // Attach the group's store delta to the first report so summing across reports
                    // does not double-count shared band decompressions.
                    store_stats: if pos == 0 { store_delta } else { live_only },
                });
            }
        }

        Ok(reports
            .into_iter()
            .map(|r| r.expect("every batch job produces a report"))
            .collect())
    }

    fn resolve_native_area(
        &self,
        recipe: &CompositeRecipe,
        required_bands: &[BandKey],
        resolution_override_m: Option<u32>,
    ) -> Result<AreaDefinition> {
        let target_res = resolution_override_m
            .unwrap_or_else(|| recipe.default_native_resolution_m_for(self.dataset.as_ref()));
        let find_matching = |bands: &[BandKey]| {
            bands.iter().find_map(|b| {
                self.dataset
                    .band_meta_for_resolution(b, target_res)
                    .ok()
                    .filter(|m| m.nominal_resolution_m == target_res)
                    .map(|m| m.area.clone())
            })
        };
        if let Some(area) = find_matching(required_bands) {
            return Ok(area);
        }
        let all_bands = self.dataset.available_bands();
        if let Some(area) = find_matching(&all_bands) {
            return Ok(area);
        }
        Ok(self.dataset.band_meta_for_resolution(&required_bands[0], target_res)?.area.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cached_thread_pool_reuse_and_resize() {
        let cached = CachedThreadPool::new();

        let p2a = cached.get_or_init(2).unwrap();
        let p2b = cached.get_or_init(2).unwrap();
        assert_eq!(p2a.current_num_threads(), 2);
        assert!(Arc::ptr_eq(&p2a, &p2b));

        let p3a = cached.get_or_init(3).unwrap();
        let p3b = cached.get_or_init(3).unwrap();
        assert_eq!(p3a.current_num_threads(), 3);
        assert!(!Arc::ptr_eq(&p2a, &p3a));
        assert!(Arc::ptr_eq(&p3a, &p3b));

        let p0a = cached.get_or_init(0).unwrap();
        let p0b = cached.get_or_init(0).unwrap();
        assert_eq!(p0a.current_num_threads(), resolve_thread_count(0));
        assert!(Arc::ptr_eq(&p0a, &p0b));
    }

    #[test]
    fn resolve_native_area_uses_resolution_variant_when_overridden() {
        use crate::band::BandMeta;
        use crate::geo::SatellitePosition;
        use crate::recipe::{ChannelExpr, ChannelSpec, CompositeKind};
        use crate::enhancer::{ChannelStretch, RgbEnhancement};
        use crate::reader::BandSource;
        use crate::store::BandStoreContext;

        struct MultiResSceneDs {
            b01_1000: BandMeta,
            b01_2000: BandMeta,
            b03_500: BandMeta,
            b03_2000: BandMeta,
        }
        impl MultiResSceneDs {
            fn pick(&self, band: &BandKey, target_res_m: Option<u32>) -> Result<&BandMeta> {
                let variants: [&BandMeta; 2] = match band.as_str() {
                    "B01" => [&self.b01_1000, &self.b01_2000],
                    "B03" => [&self.b03_500, &self.b03_2000],
                    _ => return Err(ComposatError::BandNotFound(band.clone())),
                };
                match target_res_m {
                    None => Ok(variants[0]),
                    Some(target) => Ok(variants
                        .into_iter()
                        .rev()
                        .find(|m| m.nominal_resolution_m <= target)
                        .unwrap_or(variants[0])),
                }
            }
        }
        impl SatelliteDataset for MultiResSceneDs {
            fn sensor(&self) -> SensorKind { SensorKind::Ahi }
            fn platform(&self) -> &str { "mock" }
            fn obs_time_midpoint_mjd(&self) -> f64 { 60_000.0 }
            fn satellite_position(&self) -> SatellitePosition {
                SatellitePosition { lon_deg: 140.7, lat_deg: 0.0, r_s_km: 42_164.0, r_eq_km: 6_378.137, r_pol_km: 6_356.752_3 }
            }
            fn available_bands(&self) -> Vec<BandKey> { vec![BandKey::new("B01"), BandKey::new("B03")] }
            fn band_meta(&self, band: &BandKey) -> Result<&BandMeta> { self.pick(band, None) }
            fn band_meta_for_resolution(&self, band: &BandKey, target_res_m: u32) -> Result<&BandMeta> {
                self.pick(band, Some(target_res_m))
            }
            fn open_band(&self, _band: &BandKey, _ctx: &BandStoreContext) -> Result<Arc<dyn BandSource>> {
                unreachable!("not opened in resolve_native_area test")
            }
        }

        let make_meta = |name: &str, res_m: u32, dim: usize| BandMeta {
            key: BandKey::new(name),
            area: AreaDefinition::from_lonlat_bbox(
                format!("{name}_{res_m}"),
                "EPSG:4326",
                [100.0, 0.0, 110.0, 10.0],
                dim,
                dim,
            )
            .unwrap(),
            central_wavelength_um: 0.64,
            nominal_resolution_m: res_m,
            quantity: PhysicalQuantity::ReflectancePercent,
        };
        let ds = Arc::new(MultiResSceneDs {
            b01_1000: make_meta("B01", 1000, 16),
            b01_2000: make_meta("B01", 2000, 8),
            b03_500: make_meta("B03", 500, 32),
            b03_2000: make_meta("B03", 2000, 8),
        });
        let scene = Scene::from_dataset(ds).unwrap();
        let req = [BandKey::new("B01"), BandKey::new("B03")];
        let st = ChannelStretch::new(0.0, 100.0, 1.0);
        let recipe = CompositeRecipe {
            name: "mock_multi".to_string(),
            description: "mock multi".to_string(),
            native_resolution_m: None,
            calibration: CalibrationTarget::Physical,
            kind: CompositeKind::RgbDiff {
                red: ChannelSpec { expr: ChannelExpr::Band(BandKey::new("B03")), modifiers: Vec::new() },
                green: ChannelSpec { expr: ChannelExpr::Band(BandKey::new("B03")), modifiers: Vec::new() },
                blue: ChannelSpec { expr: ChannelExpr::Band(BandKey::new("B01")), modifiers: Vec::new() },
                enhancement: RgbEnhancement::PerChannel { red: st, green: st, blue: st },
            },
        };

        assert_eq!(scene.resolve_native_area(&recipe, &req, None).unwrap().width(), 32);
        assert_eq!(scene.resolve_native_area(&recipe, &req, Some(2000)).unwrap().width(), 8);
        assert_eq!(scene.resolve_native_area(&recipe, &req, Some(1500)).unwrap().width(), 16);
    }

    #[test]
    fn validated_plan_and_rayleigh_cache_are_resolution_aware() {
        use crate::band::BandMeta;
        use crate::geo::SatellitePosition;
        use crate::modifier::analytic_rayleigh_optical_depth;
        use crate::reader::BandSource;
        use crate::store::BandStoreContext;

        struct MultiResWlDs {
            b01_1000: BandMeta,
            b01_2000: BandMeta,
            b02_1000: BandMeta,
            b02_2000: BandMeta,
            b03_1000: BandMeta,
            b03_2000: BandMeta,
            b04_1000: BandMeta,
            b04_2000: BandMeta,
        }
        impl MultiResWlDs {
            fn pick(&self, band: &BandKey, target_res_m: Option<u32>) -> Result<&BandMeta> {
                let variants: [&BandMeta; 2] = match band.as_str() {
                    "B01" => [&self.b01_1000, &self.b01_2000],
                    "B02" => [&self.b02_1000, &self.b02_2000],
                    "B03" => [&self.b03_1000, &self.b03_2000],
                    "B04" => [&self.b04_1000, &self.b04_2000],
                    _ => return Err(ComposatError::BandNotFound(band.clone())),
                };
                match target_res_m {
                    None => Ok(variants[0]),
                    Some(target) => Ok(variants
                        .into_iter()
                        .rev()
                        .find(|m| m.nominal_resolution_m <= target)
                        .unwrap_or(variants[0])),
                }
            }
        }
        impl SatelliteDataset for MultiResWlDs {
            fn sensor(&self) -> SensorKind { SensorKind::Ahi }
            fn platform(&self) -> &str { "mock" }
            fn obs_time_midpoint_mjd(&self) -> f64 { 60_000.0 }
            fn satellite_position(&self) -> SatellitePosition {
                SatellitePosition { lon_deg: 140.7, lat_deg: 0.0, r_s_km: 42_164.0, r_eq_km: 6_378.137, r_pol_km: 6_356.752_3 }
            }
            fn available_bands(&self) -> Vec<BandKey> {
                vec![BandKey::new("B01"), BandKey::new("B02"), BandKey::new("B03"), BandKey::new("B04")]
            }
            fn band_meta(&self, band: &BandKey) -> Result<&BandMeta> { self.pick(band, None) }
            fn band_meta_for_resolution(&self, band: &BandKey, target_res_m: u32) -> Result<&BandMeta> {
                self.pick(band, Some(target_res_m))
            }
            fn open_band(&self, _band: &BandKey, _ctx: &BandStoreContext) -> Result<Arc<dyn BandSource>> {
                unreachable!("not opened in ValidatedRenderPlan test")
            }
        }

        let make_meta = |name: &str, res_m: u32, wl_um: f64| BandMeta {
            key: BandKey::new(name),
            area: AreaDefinition::from_proj4(
                format!("{name}_{res_m}"),
                "+proj=merc +units=m +no_defs",
                16,
                16,
                [0.0, 0.0, (16 * res_m) as f64, (16 * res_m) as f64],
            )
            .unwrap(),
            central_wavelength_um: wl_um,
            nominal_resolution_m: res_m,
            quantity: PhysicalQuantity::ReflectancePercent,
        };
        let ds = Arc::new(MultiResWlDs {
            b01_1000: make_meta("B01", 1000, 0.46),
            b01_2000: make_meta("B01", 2000, 0.48),
            b02_1000: make_meta("B02", 1000, 0.51),
            b02_2000: make_meta("B02", 2000, 0.52),
            b03_1000: make_meta("B03", 1000, 0.64),
            b03_2000: make_meta("B03", 2000, 0.66),
            b04_1000: make_meta("B04", 1000, 0.86),
            b04_2000: make_meta("B04", 2000, 0.87),
        });
        let scene = Scene::from_dataset(ds).unwrap();
        let make_opts = |res_m: u32| RenderOptions {
            native_resolution_m: Some(res_m),
            rayleigh_mode: RayleighMode::AnalyticOnly,
            ..RenderOptions::default()
        };

        let p_fine = ValidatedRenderPlan::build(&scene, "true_color", &make_opts(1000), OutputFormat::GeoTiff).unwrap();
        let p_coarse = ValidatedRenderPlan::build(&scene, "true_color", &make_opts(2000), OutputFormat::GeoTiff).unwrap();
        assert_eq!(p_fine.target_res_m, 1000);
        assert_eq!(p_coarse.target_res_m, 2000);

        let b01 = BandKey::new("B01");
        let fine_src = p_fine.rayleigh_set.as_ref().unwrap().get(&b01).unwrap();
        let coarse_src = p_coarse.rayleigh_set.as_ref().unwrap().get(&b01).unwrap();
        match (fine_src, coarse_src) {
            (RayleighSource::Analytic { optical_depth: t1 }, RayleighSource::Analytic { optical_depth: t2 }) => {
                assert!((t1 - analytic_rayleigh_optical_depth(0.46)).abs() < 1e-6);
                assert!((t2 - analytic_rayleigh_optical_depth(0.48)).abs() < 1e-6);
                assert!((t1 - t2).abs() > 1e-3);
            }
            _ => panic!("expected analytic Rayleigh sources"),
        }
    }

    #[test]
    fn scene_open_and_open_files_autodetects_synthetic_agri() {
        use crate::reader::agri::discovery::test_util::write_synth_agri_file;

        let dir = tempfile::tempdir().unwrap();
        let ch_2000: Vec<(u8, u16)> = (1..=8).map(|c| (c, 200)).collect();
        let ch_4000: Vec<(u8, u16)> = (1..=15).map(|c| (c, 300)).collect();
        let f2000 = write_synth_agri_file(
            dir.path(),
            "FY4B-_AGRI--_N_DISK_1050E_L1-_FDI-_MULT_NOM_20261231010000_20261231011459_2000M_V0001.HDF",
            "DISK",
            105.0,
            56.0,
            16,
            0,
            0,
            &ch_2000,
            None,
        );
        let f4000 = write_synth_agri_file(
            dir.path(),
            "FY4B-_AGRI--_N_DISK_1050E_L1-_FDI-_MULT_NOM_20261231010000_20261231011459_4000M_V0001.HDF",
            "DISK",
            105.0,
            112.0,
            8,
            0,
            0,
            &ch_4000,
            None,
        );

        let scene_dir = Scene::open(dir.path()).unwrap();
        assert_eq!(scene_dir.dataset().sensor(), SensorKind::Agri);
        assert_eq!(scene_dir.dataset().available_bands().len(), 15);
        assert_eq!(scene_dir.registry().list().len(), 17);
        assert!(scene_dir.registry().get("airmass").is_err());
        assert_eq!(scene_dir.native_resolution("true_color").unwrap(), 2000);
        assert_eq!(scene_dir.native_resolution("fire_temperature").unwrap(), 2000);
        assert_eq!(scene_dir.native_resolution("dust").unwrap(), 4000);

        let scene_single = Scene::open(&f4000).unwrap();
        assert_eq!(scene_single.dataset().sensor(), SensorKind::Agri);
        assert_eq!(scene_single.native_resolution("true_color").unwrap(), 4000);

        let scene_files = Scene::open_files(&[f2000, f4000]).unwrap();
        assert_eq!(scene_files.dataset().sensor(), SensorKind::Agri);
        assert_eq!(scene_files.dataset().available_bands().len(), 15);
        assert_eq!(scene_files.native_resolution("true_color").unwrap(), 2000);
        assert_eq!(scene_files.native_resolution("dust").unwrap(), 4000);

        let out_dir = tempfile::tempdir().unwrap();
        let out_tif = out_dir.path().join("dust.tif");
        let report = scene_dir.render("dust", &out_tif, &RenderOptions::default()).unwrap();
        assert!(report.width > 0 && report.height > 0);
        assert!(out_tif.exists());
    }
}
