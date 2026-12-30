use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::band::{BandKey, CalibMode, CalibrationTarget, PhysicalQuantity, SensorKind};
use crate::compositor::NightBackground;
use crate::enhancer::{PixelFormat, PixelFormatMode};
use crate::error::{Result, ComposatError};
use crate::geo::AreaDefinition;
use crate::modifier::{RayleighBandSet, RayleighMode, RayleighSource};
use crate::reader::abi::{is_abi_dir, is_abi_file, AbiDataset};
use crate::reader::fci::{is_fci_dir, is_fci_file, FciDataset};
use crate::reader::hsd::{is_hsd_dir, is_hsd_file, HsdDataset};
use crate::reader::{BandAccessPattern, SatelliteDataset};
use crate::recipe::{CompositeRecipe, RecipeRegistry};
use crate::resample::{detect_strategy, ResampleMethod, ResampleStrategy};
use crate::scheduler::{resolve_thread_count, ScheduleOptions, TileScheduler};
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
    pub used_native_streaming: bool,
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
        Self {
            inner: Mutex::new(None),
        }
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
                .map_err(|e| {
                    ComposatError::Resample(format!("failed to create rayon pool: {e}"))
                })?,
        );
        *guard = Some((n_threads, Arc::clone(&pool)));
        Ok(pool)
    }
}

struct PreparedRender {
    recipe: CompositeRecipe,
    target_area: AreaDefinition,
    rayleigh_set: Option<Arc<RayleighBandSet>>,
    effective_layout: TiffLayout,
    effective_format: PixelFormat,
    output_format: OutputFormat,
}

/// High-level scene orchestrator managing dataset discovery, recipe overrides,
/// adaptive `BandStore` lifecycle & cross-call cache reuse, and composite rendering.
pub struct Scene {
    dataset: Arc<dyn SatelliteDataset>,
    store_mode: BandStoreMode,
    cached_store: Mutex<Option<Arc<BandStore>>>,
    rayleigh_cache: Mutex<HashMap<(String, RayleighMode, BandKey), RayleighSource>>,
    thread_pool: CachedThreadPool,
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
        if p.is_dir() && is_abi_dir(p) {
            return Self::from_abi_dir(p);
        }
        if p.is_dir() && is_fci_dir(p) {
            return Self::from_fci_dir(p);
        }
        if p.is_file() {
            return Self::open_files(&[p.to_path_buf()]);
        }
        Err(ComposatError::Store(format!(
            "unsupported or unrecognized satellite dataset path '{}'",
            p.display()
        )))
    }

    /// Auto-detect satellite dataset format from a non-empty, homogeneous list of files.
    pub fn open_files(paths: &[PathBuf]) -> Result<Self> {
        if paths.is_empty() {
            return Err(ComposatError::Store(
                "no satellite dataset files provided".to_string(),
            ));
        }

        let mut detected: Option<SensorKind> = None;
        for p in paths {
            let sensor = if is_hsd_file(p) {
                SensorKind::Ahi
            } else if is_abi_file(p) {
                SensorKind::Abi
            } else if is_fci_file(p) {
                SensorKind::Fci
            } else {
                return Err(ComposatError::Store(format!(
                    "unsupported or unrecognized satellite dataset file '{}'",
                    p.display()
                )));
            };
            if let Some(first) = detected {
                if sensor != first {
                    return Err(ComposatError::Store(format!(
                        "mixed satellite dataset formats in file list: {first} and {sensor}"
                    )));
                }
            } else {
                detected = Some(sensor);
            }
        }

        match detected.unwrap() {
            SensorKind::Ahi => Self::from_hsd_files(paths),
            SensorKind::Abi => Self::from_abi_files(paths),
            SensorKind::Fci => Self::from_fci_files(paths),
            SensorKind::Agri => unreachable!("open_files does not classify AGRI files"),
        }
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
            store_mode: BandStoreMode::auto(),
            cached_store: Mutex::new(None),
            rayleigh_cache: Mutex::new(HashMap::new()),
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
        let recipe = self
            .registry
            .resolve_for_dataset(composite, self.dataset.as_ref())?;
        for band in recipe.required_bands() {
            self.dataset.band_meta(&band)?;
        }
        Ok(recipe.default_native_resolution_m_for(self.dataset.as_ref()))
    }

    /// Release the persistent `BandStore` and cached Rayleigh LUTs, dropping LRU blocks
    /// and spill tempfiles. The shared Rayon thread pool stays alive until `Scene` drop.
    pub fn clear_cache(&self) {
        if let Ok(mut guard) = self.cached_store.lock() {
            *guard = None;
        }
        if let Ok(mut guard) = self.rayleigh_cache.lock() {
            guard.clear();
        }
    }

    fn load_rayleigh_set(
        &self,
        bands: &[BandKey],
        atmosphere: &str,
        mode: RayleighMode,
        wavelengths_um: &[(BandKey, f64)],
    ) -> Result<Arc<RayleighBandSet>> {
        let mut set = RayleighBandSet::new();
        let mut missing = Vec::new();
        {
            let guard = self.rayleigh_cache.lock().map_err(|_| {
                ComposatError::Store("scene rayleigh cache lock poisoned".to_string())
            })?;
            for band in bands {
                let key = (atmosphere.to_string(), mode, band.clone());
                if let Some(src) = guard.get(&key) {
                    set.insert(band.clone(), src.clone());
                } else {
                    missing.push(band.clone());
                }
            }
        }
        if !missing.is_empty() {
            let loaded = RayleighBandSet::load_for_bands(
                self.dataset.sensor(),
                &missing,
                atmosphere,
                mode,
                self.lut_dir.as_deref(),
                wavelengths_um,
            )?;
            let mut guard = self.rayleigh_cache.lock().map_err(|_| {
                ComposatError::Store("scene rayleigh cache lock poisoned".to_string())
            })?;
            for (band, src) in loaded.entries() {
                let key = (atmosphere.to_string(), mode, band.clone());
                let cached = guard.entry(key).or_insert_with(|| src.clone());
                set.insert(band.clone(), cached.clone());
            }
        }
        Ok(Arc::new(set))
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

    fn prepare_render(
        &self,
        composite: &str,
        options: &RenderOptions,
        output_format: OutputFormat,
    ) -> Result<PreparedRender> {
        let mut recipe = self
            .registry
            .resolve_for_dataset(composite, self.dataset.as_ref())?;
        if let Some(ref enh_name) = options.enhancement {
            if options.format == PixelFormatMode::Explicit(PixelFormat::Float32) {
                return Err(ComposatError::Recipe(format!(
                    "composite '{composite}': enhancement override '{enh_name}' cannot be combined with Float32 format (Float32 writes raw physical values)"
                )));
            }
            recipe = self.registry.apply_enhancement(&recipe, enh_name)?;
        }

        let effective_format = match options.format {
            PixelFormatMode::Explicit(fmt) => fmt,
            PixelFormatMode::Auto { nodata } => {
                if recipe.is_scalar() && output_format != OutputFormat::Webp {
                    PixelFormat::Gray8 { nodata }
                } else {
                    PixelFormat::Rgba8
                }
            }
        };

        let effective_layout = match output_format {
            OutputFormat::GeoTiff => {
                if options.cog && !matches!(options.layout, TiffLayout::Tiled { .. }) {
                    return Err(ComposatError::Writer(
                        "COG output requires tiled layout (cannot combine cog with stripped layout)"
                            .to_string(),
                    ));
                }
                options.layout
            }
            OutputFormat::Png => {
                if options.cog {
                    return Err(ComposatError::Writer(
                        "COG output is only supported for GeoTIFF".to_string(),
                    ));
                }
                if effective_format == PixelFormat::Float32 {
                    return Err(ComposatError::Writer(
                        "PNG output does not support Float32 pixel format (use rgba8, rgb8, or gray8)"
                            .to_string(),
                    ));
                }
                match options.layout {
                    TiffLayout::Stripped { rows_per_strip } => {
                        TiffLayout::Stripped { rows_per_strip }
                    }
                    TiffLayout::Tiled { tile_height, .. } => TiffLayout::Stripped {
                        rows_per_strip: tile_height.min(DEFAULT_PNG_STRIP_ROWS).max(1),
                    },
                }
            }
            OutputFormat::Webp => {
                if options.cog {
                    return Err(ComposatError::Writer(
                        "COG output is only supported for GeoTIFF".to_string(),
                    ));
                }
                if matches!(effective_format, PixelFormat::Gray8 { .. } | PixelFormat::Float32) {
                    return Err(ComposatError::Writer(
                        "WebP output only supports rgba8 and rgb8 pixel formats (gray8 and float32 are not supported)"
                            .to_string(),
                    ));
                }
                options.layout
            }
            OutputFormat::NetCdf => {
                if options.cog {
                    return Err(ComposatError::Writer(
                        "COG output is only supported for GeoTIFF".to_string(),
                    ));
                }
                if matches!(options.compression, Compression::Lzw | Compression::Zstd) {
                    return Err(ComposatError::Writer(
                        "NetCDF output only supports deflate and none compression (lzw and zstd are not supported)"
                            .to_string(),
                    ));
                }
                options.layout
            }
        };

        recipe.validate_format(effective_format)?;
        let req_bands = recipe.required_bands();
        let mut wavelengths_um = Vec::with_capacity(req_bands.len());
        for band in &req_bands {
            let meta = self.dataset.band_meta(band)?;
            wavelengths_um.push((band.clone(), meta.central_wavelength_um));
        }
        let ray_bands = recipe.rayleigh_bands();
        let rayleigh_set = if !ray_bands.is_empty() {
            Some(self.load_rayleigh_set(
                &ray_bands,
                recipe.atmosphere(),
                options.rayleigh_mode,
                &wavelengths_um,
            )?)
        } else {
            None
        };
        let target_area = match options.target_area.as_ref() {
            Some(area) => area.clone(),
            None => self.resolve_native_area(&recipe, &req_bands, options.native_resolution_m)?,
        };

        if output_format == OutputFormat::Png
            && (target_area.width() > i32::MAX as usize
                || target_area.height() > i32::MAX as usize)
        {
            return Err(ComposatError::Writer(format!(
                "PNG dimensions {}x{} exceed maximum supported size {}x{}",
                target_area.width(),
                target_area.height(),
                i32::MAX,
                i32::MAX
            )));
        }
        if output_format == OutputFormat::Webp
            && (target_area.width() > MAX_WEBP_DIMENSION
                || target_area.height() > MAX_WEBP_DIMENSION)
        {
            return Err(ComposatError::Writer(format!(
                "WebP dimensions {}x{} exceed WebP maximum size {MAX_WEBP_DIMENSION}x{MAX_WEBP_DIMENSION}; use --resolution or --bbox/--size (target_area) to downscale",
                target_area.width(),
                target_area.height(),
            )));
        }

        if matches!(self.store_mode, BandStoreMode::NativeStreaming) {
            if matches!(output_format, OutputFormat::Webp | OutputFormat::NetCdf) {
                return Err(ComposatError::Store(format!(
                    "NativeStreaming mode is not supported with {output_format} output (requires full-frame in-memory buffering; use geotiff or png for streaming)"
                )));
            }
            if self.dataset.access_pattern() != BandAccessPattern::SequentialSegments {
                return Err(ComposatError::Store(
                    "NativeStreaming mode requires a sequential-segment dataset (e.g. HSD)"
                        .to_string(),
                ));
            }
            if !matches!(effective_layout, TiffLayout::Stripped { .. }) {
                return Err(ComposatError::Store(
                    "NativeStreaming mode requires stripped layout".to_string(),
                ));
            }
            for band in &req_bands {
                if !self.dataset.band_supports_streaming(band) {
                    return Err(ComposatError::Store(format!(
                        "band '{band}' does not support NativeStreaming mode"
                    )));
                }
                let meta = self.dataset.band_meta(band)?;
                if detect_strategy(&meta.area, &target_area) != ResampleStrategy::NativeDirect {
                    return Err(ComposatError::Store(format!(
                        "NativeStreaming mode requires native-resolution direct mapping (band '{band}' needs resampling/reprojection)"
                    )));
                }
            }
        }

        Ok(PreparedRender {
            recipe,
            target_area,
            rayleigh_set,
            effective_layout,
            effective_format,
            output_format,
        })
    }

    #[inline]
    fn resolve_output_format(
        output_path: &Path,
        options: &RenderOptions,
    ) -> Result<OutputFormat> {
        match options.output_format {
            Some(fmt) => Ok(fmt),
            None => OutputFormat::from_path(output_path),
        }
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
        self.prepare_render(composite, options, output_format)?;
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
        self.prepare_render(composite, options, output_format)?;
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
        let t_total = Instant::now();
        let out_path = output_path.as_ref();
        let output_format = Self::resolve_output_format(out_path, options)?;
        let prepared = self.prepare_render(composite, options, output_format)?;

        // Resolve adaptive BandStoreMode based on dataset access pattern.
        let effective_mode = match &self.store_mode {
            BandStoreMode::Auto {
                cache_dir,
                lru_budget_bytes,
            } => match self.dataset.access_pattern() {
                BandAccessPattern::RandomChunks => BandStoreMode::ChunkCached {
                    lru_budget_bytes: *lru_budget_bytes,
                },
                BandAccessPattern::SequentialSegments => BandStoreMode::SpillBacked {
                    cache_dir: cache_dir.clone(),
                    lru_budget_bytes: *lru_budget_bytes,
                },
            },
            other => other.clone(),
        };

        let is_native_streaming = matches!(effective_mode, BandStoreMode::NativeStreaming);
        let store = if is_native_streaming {
            // NativeStreaming is stateless (lru_budget = 0, zero temp files); keep it ephemeral
            // so it never locks the Scene out of subsequent random-access renders.
            Arc::new(BandStore::new(Arc::clone(&self.dataset), effective_mode))
        } else {
            self.get_or_init_store(effective_mode)?
        };
        let thread_pool = if is_native_streaming {
            None
        } else {
            Some(self.thread_pool.get_or_init(options.threads)?)
        };
        let sched_opts = ScheduleOptions {
            layout: prepared.effective_layout,
            resample_method: options.resample_method,
            format: prepared.effective_format,
            threads: options.threads,
            calib_mode: options.calib_mode,
            rayleigh_mode: options.rayleigh_mode,
            lut_dir: self.lut_dir.clone(),
            rayleigh_set: prepared.rayleigh_set,
            thread_pool,
            allow_sharpen: options.allow_sharpen,
            angle_coarse_step: crate::geo::DEFAULT_ANGLE_COARSE_STEP,
            night_background: self.night_background.clone(),
        };

        let (writer, bigtiff_flag, overview_count): (
            Box<dyn ImageWriter>,
            Arc<std::sync::atomic::AtomicBool>,
            usize,
        ) = match prepared.output_format {
            OutputFormat::GeoTiff => {
                let cog_spool_dir: Option<&Path> = match &self.store_mode {
                    BandStoreMode::Auto { cache_dir, .. }
                    | BandStoreMode::SpillBacked { cache_dir, .. } => cache_dir.as_deref(),
                    BandStoreMode::MemoryBounded { spill_dir, .. } => spill_dir.as_deref(),
                    _ => None,
                };
                let gt_opts = GeoTiffOptions {
                    layout: prepared.effective_layout,
                    compression: options.compression,
                    format: prepared.effective_format,
                    bigtiff: options.bigtiff,
                    bigtiff_threshold_bytes: options.bigtiff_threshold_bytes,
                };
                if options.cog {
                    let cog_opts = CogOptions::try_from(gt_opts)?;
                    let w =
                        CogWriter::create_in(out_path, &prepared.target_area, cog_opts, cog_spool_dir)?;
                    let flag = w.bigtiff_flag();
                    let ovs = w.overview_dimensions().len();
                    (Box::new(w), flag, ovs)
                } else {
                    let w = GeoTiffWriter::create(out_path, &prepared.target_area, gt_opts)?;
                    let is_big = w.is_bigtiff();
                    (
                        Box::new(w),
                        Arc::new(std::sync::atomic::AtomicBool::new(is_big)),
                        0,
                    )
                }
            }
            OutputFormat::Png => {
                let TiffLayout::Stripped { rows_per_strip } = prepared.effective_layout else {
                    unreachable!("prepare_render normalizes PNG layout to Stripped");
                };
                let w = PngWriter::create(
                    out_path,
                    prepared.target_area.width(),
                    prepared.target_area.height(),
                    PngOptions {
                        format: prepared.effective_format,
                        rows_per_strip,
                    },
                )?;
                (
                    Box::new(w),
                    Arc::new(std::sync::atomic::AtomicBool::new(false)),
                    0,
                )
            }
            OutputFormat::Webp => {
                let w = WebpWriter::create(
                    out_path,
                    prepared.target_area.width(),
                    prepared.target_area.height(),
                    WebpOptions {
                        layout: prepared.effective_layout,
                        format: prepared.effective_format,
                    },
                )?;
                (
                    Box::new(w),
                    Arc::new(std::sync::atomic::AtomicBool::new(false)),
                    0,
                )
            }
            OutputFormat::NetCdf => {
                let (deflate_level, shuffle) = match options.compression {
                    Compression::Deflate => (Some(DEFAULT_NETCDF_DEFLATE_LEVEL), true),
                    Compression::None => (None, false),
                    Compression::Lzw | Compression::Zstd => {
                        unreachable!("prepare_render rejects lzw/zstd for NetCDF")
                    }
                };
                let long_name = if !prepared.recipe.description.is_empty() {
                    Some(prepared.recipe.description.clone())
                } else {
                    Some(composite.to_string())
                };
                let units = if prepared.effective_format == PixelFormat::Float32
                    && prepared.recipe.is_single_band()
                {
                    if prepared.recipe.calibration == CalibrationTarget::Radiance {
                        Some(PhysicalQuantity::Radiance.unit().to_string())
                    } else {
                        let req_bands = prepared.recipe.required_bands();
                        if req_bands.len() == 1 {
                            self.dataset
                                .band_meta(&req_bands[0])
                                .ok()
                                .map(|m| m.quantity.unit().to_string())
                        } else {
                            None
                        }
                    }
                } else {
                    None
                };
                let metadata = NetcdfMetadata {
                    variable_name: Some(composite.to_string()),
                    long_name,
                    units,
                    platform: Some(self.dataset.platform().to_string()),
                    sensor: Some(self.dataset.sensor().name().to_string()),
                    observation_time: Some(crate::reader::mjd_to_utc_string(
                        self.dataset.obs_time_midpoint_mjd(),
                    )),
                    composite: Some(composite.to_string()),
                };
                let w = NetcdfWriter::create(
                    out_path,
                    &prepared.target_area,
                    NetcdfOptions {
                        layout: prepared.effective_layout,
                        format: prepared.effective_format,
                        deflate_level,
                        shuffle,
                        metadata,
                    },
                )?;
                (
                    Box::new(w),
                    Arc::new(std::sync::atomic::AtomicBool::new(false)),
                    0,
                )
            }
        };
        let scene_prepare = t_total.elapsed();
        let store_before = store.stats();
        let stats = TileScheduler::render_composite(
            store.as_ref(),
            &prepared.recipe,
            &prepared.target_area,
            writer,
            sched_opts,
        )?;
        let is_bigtiff = bigtiff_flag.load(Ordering::Relaxed);
        let store_stats = store.stats().delta_since(store_before);
        let file_bytes = std::fs::metadata(out_path).map(|m| m.len()).unwrap_or(0);
        let timings = RenderTimings {
            prepare: scene_prepare + stats.prepare_elapsed,
            render: stats.render_elapsed,
            finalize: stats.finalize_elapsed,
            total: t_total.elapsed(),
        };
        Ok(RenderReport {
            composite: composite.to_string(),
            output_path: out_path.to_path_buf(),
            output_format: prepared.output_format,
            pixel_format: prepared.effective_format,
            width: prepared.target_area.width(),
            height: prepared.target_area.height(),
            file_bytes,
            is_bigtiff,
            overview_count,
            tiles_written: stats.tiles_written,
            used_native_streaming: stats.used_native_streaming,
            used_analytic_rayleigh: stats.used_analytic_rayleigh,
            sharpened: stats.sharpened,
            timings,
            store_stats,
        })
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
        // Otherwise look for any available band in the dataset at `target_res`.
        for band in self.dataset.available_bands() {
            if let Ok(meta) = self.dataset.band_meta(&band) {
                if meta.nominal_resolution_m == target_res {
                    return Ok(meta.area.clone());
                }
            }
        }
        // Fallback: use the first required band.
        Ok(self.dataset.band_meta(&required_bands[0])?.area.clone())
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
}
