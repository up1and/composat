use std::collections::HashSet;
use std::path::PathBuf;
use std::str::FromStr;

use composat::store::DEFAULT_LRU_BUDGET_BYTES;
use composat::{
    ahi_segments_for_bbox as core_ahi_segments_for_bbox, AreaDefinition as CoreAreaDefinition,
    BandStoreMode, BigTiffMode, CalibMode, CompositeRequest as CoreCompositeRequest, Compression,
    PixelFormat, RayleighMode, RecipeRegistry, RenderOptions, RenderReport as CoreRenderReport,
    ResampleMethod, Scene as CoreScene, SensorKind, StoreStats as CoreStoreStats, TiffLayout,
};
use pyo3::create_exception;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

create_exception!(_composat, ComposatError, PyRuntimeError);

fn to_py_err(err: composat::ComposatError) -> PyErr {
    ComposatError::new_err(err.to_string())
}

fn normalize_opt(s: &str) -> String {
    s.trim().to_ascii_lowercase().replace('-', "_")
}

fn parse_compression(s: &str) -> PyResult<Compression> {
    match normalize_opt(s).as_str() {
        "none" => Ok(Compression::None),
        "deflate" => Ok(Compression::Deflate),
        "lzw" => Ok(Compression::Lzw),
        "zstd" => Ok(Compression::Zstd),
        other => Err(PyValueError::new_err(format!(
            "unsupported compression '{other}' (expected none, deflate, lzw, or zstd)"
        ))),
    }
}

fn parse_pixel_format(s: &str, nodata: u8) -> PyResult<PixelFormat> {
    match normalize_opt(s).as_str() {
        "rgba8" => Ok(PixelFormat::Rgba8),
        "rgb8" => Ok(PixelFormat::Rgb8 { nodata }),
        "gray8" => Ok(PixelFormat::Gray8 { nodata }),
        "float32" => Ok(PixelFormat::Float32),
        other => Err(PyValueError::new_err(format!(
            "unsupported format '{other}' (expected rgba8, rgb8, gray8, or float32)"
        ))),
    }
}

fn parse_bigtiff(s: &str) -> PyResult<BigTiffMode> {
    match normalize_opt(s).as_str() {
        "auto" => Ok(BigTiffMode::Auto),
        "never" => Ok(BigTiffMode::Never),
        "always" => Ok(BigTiffMode::Always),
        other => Err(PyValueError::new_err(format!(
            "unsupported bigtiff mode '{other}' (expected auto, never, or always)"
        ))),
    }
}

fn parse_resample(s: &str) -> PyResult<ResampleMethod> {
    match normalize_opt(s).as_str() {
        "nearest" => Ok(ResampleMethod::Nearest),
        "bilinear" => Ok(ResampleMethod::Bilinear),
        other => Err(PyValueError::new_err(format!(
            "unsupported resample method '{other}' (expected nearest or bilinear)"
        ))),
    }
}

fn parse_calib(s: &str) -> PyResult<CalibMode> {
    match normalize_opt(s).as_str() {
        "nominal" => Ok(CalibMode::Nominal),
        "update" => Ok(CalibMode::Update),
        other => Err(PyValueError::new_err(format!(
            "unsupported calib mode '{other}' (expected nominal or update)"
        ))),
    }
}

fn parse_rayleigh(s: &str) -> PyResult<RayleighMode> {
    match normalize_opt(s).as_str() {
        "lut_required" => Ok(RayleighMode::LutRequired),
        "lut_or_analytic" => Ok(RayleighMode::LutOrAnalytic),
        "analytic_only" => Ok(RayleighMode::AnalyticOnly),
        other => Err(PyValueError::new_err(format!(
            "unsupported rayleigh mode '{other}' (expected lut_required, lut_or_analytic, or analytic_only)"
        ))),
    }
}

fn parse_store_mode(
    mode: &str,
    memory_mb: Option<usize>,
    cache_dir: Option<PathBuf>,
) -> PyResult<BandStoreMode> {
    let mb_to_bytes = |mb: usize| -> PyResult<usize> {
        mb.checked_mul(1024 * 1024)
            .ok_or_else(|| PyValueError::new_err(format!("memory_mb overflow: {mb}")))
    };

    match normalize_opt(mode).as_str() {
        "auto" => Ok(BandStoreMode::Auto),
        "streaming" | "native_streaming" => Ok(BandStoreMode::NativeStreaming),
        "spill" | "spill_backed" => {
            let lru_budget_bytes = match memory_mb {
                Some(mb) => mb_to_bytes(mb)?,
                None => DEFAULT_LRU_BUDGET_BYTES,
            };
            Ok(BandStoreMode::SpillBacked {
                cache_dir,
                lru_budget_bytes,
            })
        }
        "memory" | "memory_bounded" => {
            let max_memory_bytes = match memory_mb {
                Some(mb) => mb_to_bytes(mb)?,
                None => DEFAULT_LRU_BUDGET_BYTES,
            };
            Ok(BandStoreMode::MemoryBounded {
                max_memory_bytes,
                spill_dir: cache_dir,
            })
        }
        "chunk_cached" => {
            let lru_budget_bytes = match memory_mb {
                Some(mb) => mb_to_bytes(mb)?,
                None => DEFAULT_LRU_BUDGET_BYTES,
            };
            Ok(BandStoreMode::ChunkCached { lru_budget_bytes })
        }
        other => Err(PyValueError::new_err(format!(
            "unsupported store_mode '{other}' (expected auto, streaming, spill, memory, or chunk_cached)"
        ))),
    }
}

fn build_layout(tile_size: usize, stripped_rows: Option<usize>) -> PyResult<TiffLayout> {
    if let Some(rows) = stripped_rows {
        if rows == 0 {
            return Err(PyValueError::new_err("stripped_rows must be > 0"));
        }
        return Ok(TiffLayout::Stripped {
            rows_per_strip: rows,
        });
    }
    if tile_size == 0 {
        return Err(PyValueError::new_err("tile_size must be > 0"));
    }
    Ok(TiffLayout::Tiled {
        tile_width: tile_size,
        tile_height: tile_size,
    })
}

#[allow(clippy::too_many_arguments)]
fn build_render_options(
    target_area: Option<AreaDefinition>,
    native_resolution_m: Option<u32>,
    cog: bool,
    tile_size: usize,
    stripped_rows: Option<usize>,
    compression: &str,
    format: &str,
    nodata: u8,
    bigtiff: &str,
    resample: &str,
    calib: &str,
    rayleigh: &str,
    allow_sharpen: bool,
    threads: usize,
) -> PyResult<RenderOptions> {
    Ok(RenderOptions {
        target_area: target_area.map(|a| a.inner),
        native_resolution_m,
        layout: build_layout(tile_size, stripped_rows)?,
        compression: parse_compression(compression)?,
        format: parse_pixel_format(format, nodata)?,
        bigtiff: parse_bigtiff(bigtiff)?,
        cog,
        resample_method: parse_resample(resample)?,
        calib_mode: parse_calib(calib)?,
        rayleigh_mode: parse_rayleigh(rayleigh)?,
        allow_sharpen,
        threads,
        ..RenderOptions::default()
    })
}

fn configure_scene(
    mut scene: CoreScene,
    lut_dir: Option<PathBuf>,
    recipes: Option<PathBuf>,
    night_background: Option<PathBuf>,
    store_mode: &str,
    memory_mb: Option<usize>,
    cache_dir: Option<PathBuf>,
) -> PyResult<CoreScene> {
    let mode_norm = normalize_opt(store_mode);
    if mode_norm != "auto" || memory_mb.is_some() || cache_dir.is_some() {
        let mode = parse_store_mode(store_mode, memory_mb, cache_dir)?;
        scene = scene.with_band_store(mode);
    }
    if let Some(dir) = lut_dir {
        scene = scene.with_lut_dir(dir);
    }
    if let Some(path) = recipes {
        scene = scene.with_recipes_from_file(path).map_err(to_py_err)?;
    }
    if let Some(path) = night_background {
        scene = scene.with_night_background(path).map_err(to_py_err)?;
    }
    Ok(scene)
}

#[derive(FromPyObject)]
enum StringOrList {
    Single(String),
    Many(Vec<String>),
}

#[derive(FromPyObject)]
enum RequestInput {
    Request(CompositeRequest),
    Pair(String, PathBuf),
}

/// Return the 1-based Himawari AHI full-disk segment numbers covering `bbox` (`[lon_min, lat_min, lon_max, lat_max]`).
#[pyfunction]
fn ahi_segments_for_bbox(bbox: [f64; 4]) -> PyResult<Vec<u32>> {
    // Convert u8 -> u32 so PyO3 returns list[int] instead of bytes.
    core_ahi_segments_for_bbox(bbox)
        .map(|segs| segs.into_iter().map(u32::from).collect())
        .map_err(to_py_err)
}

/// Return deduplicated native band keys required by one or more composite names, band codes, or spectral aliases.
#[pyfunction]
#[pyo3(signature = (composites, *, sensor = "ahi", recipes = None))]
fn required_bands(
    composites: StringOrList,
    sensor: &str,
    recipes: Option<PathBuf>,
) -> PyResult<Vec<String>> {
    let sensor_kind = SensorKind::from_str(sensor).map_err(PyValueError::new_err)?;
    let mut reg = RecipeRegistry::builtin_for(sensor_kind).map_err(to_py_err)?;
    if let Some(path) = recipes {
        reg.load_file(path).map_err(to_py_err)?;
    }
    let names = match composites {
        StringOrList::Single(name) => vec![name],
        StringOrList::Many(names) => names,
    };
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for name in names {
        let bands = reg.required_bands_for(&name).map_err(to_py_err)?;
        for band in bands {
            let s = band.as_str().to_string();
            if seen.insert(s.clone()) {
                out.push(s);
            }
        }
    }
    Ok(out)
}

/// Raster grid definition describing projection, extent, and raster shape.
#[derive(Clone)]
#[pyclass(frozen, from_py_object)]
struct AreaDefinition {
    inner: CoreAreaDefinition,
}

#[pymethods]
impl AreaDefinition {
    #[staticmethod]
    fn from_proj4(
        name: &str,
        proj: &str,
        width: usize,
        height: usize,
        extent: [f64; 4],
    ) -> PyResult<Self> {
        let inner = CoreAreaDefinition::from_proj4(name, proj, width, height, extent)
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    fn from_lonlat_bbox(
        name: &str,
        proj: &str,
        bbox: [f64; 4],
        width: usize,
        height: usize,
    ) -> PyResult<Self> {
        let inner = CoreAreaDefinition::from_lonlat_bbox(name, proj, bbox, width, height)
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    fn from_lonlat_bbox_resolution(
        name: &str,
        proj: &str,
        bbox: [f64; 4],
        resolution_m: f64,
    ) -> PyResult<Self> {
        let inner =
            CoreAreaDefinition::from_lonlat_bbox_resolution(name, proj, bbox, resolution_m)
                .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn name(&self) -> &str {
        self.inner.name()
    }

    #[getter]
    fn width(&self) -> usize {
        self.inner.width()
    }

    #[getter]
    fn height(&self) -> usize {
        self.inner.height()
    }

    #[getter]
    fn extent(&self) -> [f64; 4] {
        self.inner.extent()
    }

    #[getter]
    fn pixel_size(&self) -> (f64, f64) {
        (self.inner.pixel_size_x(), self.inner.pixel_size_y())
    }

    fn __repr__(&self) -> String {
        format!(
            "AreaDefinition(name={:?}, size={}x{}, extent={:?})",
            self.inner.name(),
            self.inner.width(),
            self.inner.height(),
            self.inner.extent()
        )
    }
}

/// A single composite output request executed by `Scene.render_many`.
#[derive(Clone)]
#[pyclass(frozen, from_py_object)]
struct CompositeRequest {
    inner: CoreCompositeRequest,
}

#[pymethods]
impl CompositeRequest {
    #[new]
    #[pyo3(signature = (composite, output_path, *, target_area = None, enhancement = None))]
    fn new(
        composite: String,
        output_path: PathBuf,
        target_area: Option<AreaDefinition>,
        enhancement: Option<String>,
    ) -> Self {
        let mut inner = CoreCompositeRequest::new(composite, output_path);
        if let Some(area) = target_area {
            inner = inner.with_target_area(area.inner);
        }
        if let Some(enh) = enhancement {
            inner = inner.with_enhancement(enh);
        }
        Self { inner }
    }

    #[getter]
    fn composite(&self) -> String {
        self.inner.composite.clone()
    }

    #[getter]
    fn output_path(&self) -> String {
        self.inner.output_path.to_string_lossy().into_owned()
    }

    #[getter]
    fn target_area(&self) -> Option<AreaDefinition> {
        self.inner
            .target_area
            .clone()
            .map(|inner| AreaDefinition { inner })
    }

    #[getter]
    fn enhancement(&self) -> Option<String> {
        self.inner.enhancement.clone()
    }

    fn __repr__(&self) -> String {
        format!(
            "CompositeRequest(composite={:?}, output_path={:?})",
            self.inner.composite,
            self.inner.output_path.to_string_lossy()
        )
    }
}

/// Snapshot of cumulative BandStore I/O and cache statistics.
#[pyclass(frozen)]
struct StoreStats {
    inner: CoreStoreStats,
}

impl From<CoreStoreStats> for StoreStats {
    fn from(inner: CoreStoreStats) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl StoreStats {
    #[getter]
    fn segments_decompressed(&self) -> u64 {
        self.inner.segments_decompressed
    }

    #[getter]
    fn bytes_spilled(&self) -> u64 {
        self.inner.bytes_spilled
    }

    #[getter]
    fn bytes_in_memory(&self) -> u64 {
        self.inner.bytes_in_memory
    }

    #[getter]
    fn lru_hits(&self) -> u64 {
        self.inner.lru_hits
    }

    #[getter]
    fn lru_misses(&self) -> u64 {
        self.inner.lru_misses
    }

    fn __repr__(&self) -> String {
        format!(
            "StoreStats(segments_decompressed={}, bytes_spilled={}, bytes_in_memory={}, lru_hits={}, lru_misses={})",
            self.inner.segments_decompressed,
            self.inner.bytes_spilled,
            self.inner.bytes_in_memory,
            self.inner.lru_hits,
            self.inner.lru_misses,
        )
    }
}

/// Report returned per rendered composite.
#[pyclass(frozen)]
struct RenderReport {
    inner: CoreRenderReport,
}

impl From<CoreRenderReport> for RenderReport {
    fn from(inner: CoreRenderReport) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl RenderReport {
    #[getter]
    fn composite(&self) -> &str {
        &self.inner.composite
    }

    #[getter]
    fn output_path(&self) -> String {
        self.inner.output_path.to_string_lossy().into_owned()
    }

    #[getter]
    fn width(&self) -> usize {
        self.inner.width
    }

    #[getter]
    fn height(&self) -> usize {
        self.inner.height
    }

    #[getter]
    fn is_bigtiff(&self) -> bool {
        self.inner.is_bigtiff
    }

    #[getter]
    fn overview_count(&self) -> usize {
        self.inner.overview_count
    }

    #[getter]
    fn tiles_written(&self) -> usize {
        self.inner.stats.tiles_written
    }

    #[getter]
    fn used_native_streaming(&self) -> bool {
        self.inner.stats.used_native_streaming
    }

    #[getter]
    fn used_analytic_rayleigh(&self) -> bool {
        self.inner.stats.used_analytic_rayleigh
    }

    #[getter]
    fn sharpened(&self) -> bool {
        self.inner.stats.sharpened
    }

    #[getter]
    fn elapsed_seconds(&self) -> f64 {
        self.inner.elapsed.as_secs_f64()
    }

    #[getter]
    fn store_stats(&self) -> StoreStats {
        StoreStats::from(self.inner.store_stats)
    }

    fn __repr__(&self) -> String {
        format!(
            "RenderReport(composite={:?}, output_path={:?}, size={}x{}, overviews={}, elapsed_seconds={:.3})",
            self.inner.composite,
            self.inner.output_path.to_string_lossy(),
            self.inner.width,
            self.inner.height,
            self.inner.overview_count,
            self.inner.elapsed.as_secs_f64(),
        )
    }
}

/// High-level scene holding a satellite dataset, recipe registry, and persistent BandStore/LUT/thread caches.
#[pyclass(frozen)]
struct Scene {
    inner: CoreScene,
}

#[pymethods]
impl Scene {
    #[staticmethod]
    #[pyo3(signature = (path, *, lut_dir = None, recipes = None, night_background = None, store_mode = "auto", memory_mb = None, cache_dir = None))]
    #[allow(clippy::too_many_arguments)]
    fn open(
        py: Python<'_>,
        path: PathBuf,
        lut_dir: Option<PathBuf>,
        recipes: Option<PathBuf>,
        night_background: Option<PathBuf>,
        store_mode: &str,
        memory_mb: Option<usize>,
        cache_dir: Option<PathBuf>,
    ) -> PyResult<Self> {
        let store_mode_owned = store_mode.to_string();
        let inner = py.detach(move || {
            let scene = CoreScene::open(&path).map_err(to_py_err)?;
            configure_scene(
                scene,
                lut_dir,
                recipes,
                night_background,
                &store_mode_owned,
                memory_mb,
                cache_dir,
            )
        })?;
        Ok(Self { inner })
    }

    #[staticmethod]
    #[pyo3(signature = (paths, *, lut_dir = None, recipes = None, night_background = None, store_mode = "auto", memory_mb = None, cache_dir = None))]
    #[allow(clippy::too_many_arguments)]
    fn from_hsd_files(
        py: Python<'_>,
        paths: Vec<PathBuf>,
        lut_dir: Option<PathBuf>,
        recipes: Option<PathBuf>,
        night_background: Option<PathBuf>,
        store_mode: &str,
        memory_mb: Option<usize>,
        cache_dir: Option<PathBuf>,
    ) -> PyResult<Self> {
        let store_mode_owned = store_mode.to_string();
        let inner = py.detach(move || {
            let scene = CoreScene::from_hsd_files(&paths).map_err(to_py_err)?;
            configure_scene(
                scene,
                lut_dir,
                recipes,
                night_background,
                &store_mode_owned,
                memory_mb,
                cache_dir,
            )
        })?;
        Ok(Self { inner })
    }

    #[staticmethod]
    #[pyo3(signature = (paths, *, lut_dir = None, recipes = None, night_background = None, store_mode = "auto", memory_mb = None, cache_dir = None))]
    #[allow(clippy::too_many_arguments)]
    fn from_abi_files(
        py: Python<'_>,
        paths: Vec<PathBuf>,
        lut_dir: Option<PathBuf>,
        recipes: Option<PathBuf>,
        night_background: Option<PathBuf>,
        store_mode: &str,
        memory_mb: Option<usize>,
        cache_dir: Option<PathBuf>,
    ) -> PyResult<Self> {
        let store_mode_owned = store_mode.to_string();
        let inner = py.detach(move || {
            let scene = CoreScene::from_abi_files(&paths).map_err(to_py_err)?;
            configure_scene(
                scene,
                lut_dir,
                recipes,
                night_background,
                &store_mode_owned,
                memory_mb,
                cache_dir,
            )
        })?;
        Ok(Self { inner })
    }

    #[staticmethod]
    #[pyo3(signature = (paths, *, lut_dir = None, recipes = None, night_background = None, store_mode = "auto", memory_mb = None, cache_dir = None))]
    #[allow(clippy::too_many_arguments)]
    fn from_fci_files(
        py: Python<'_>,
        paths: Vec<PathBuf>,
        lut_dir: Option<PathBuf>,
        recipes: Option<PathBuf>,
        night_background: Option<PathBuf>,
        store_mode: &str,
        memory_mb: Option<usize>,
        cache_dir: Option<PathBuf>,
    ) -> PyResult<Self> {
        let store_mode_owned = store_mode.to_string();
        let inner = py.detach(move || {
            let scene = CoreScene::from_fci_files(&paths).map_err(to_py_err)?;
            configure_scene(
                scene,
                lut_dir,
                recipes,
                night_background,
                &store_mode_owned,
                memory_mb,
                cache_dir,
            )
        })?;
        Ok(Self { inner })
    }

    #[getter]
    fn sensor(&self) -> &'static str {
        self.inner.dataset().sensor().name()
    }

    #[getter]
    fn platform(&self) -> String {
        self.inner.dataset().platform().to_string()
    }

    #[getter]
    fn available_bands(&self) -> Vec<String> {
        self.inner
            .dataset()
            .available_bands()
            .into_iter()
            .map(|b| b.as_str().to_string())
            .collect()
    }

    #[getter]
    fn composites(&self) -> Vec<String> {
        self.inner
            .registry()
            .list()
            .into_iter()
            .map(|r| r.name.clone())
            .collect()
    }

    #[getter]
    fn enhancements(&self) -> Vec<String> {
        self.inner
            .registry()
            .list_enhancements()
            .into_iter()
            .map(|e| e.name.clone())
            .collect()
    }

    #[pyo3(signature = (
        composite,
        output_path,
        *,
        target_area = None,
        enhancement = None,
        native_resolution_m = None,
        cog = false,
        tile_size = 512,
        stripped_rows = None,
        compression = "deflate",
        format = "rgba8",
        nodata = 0,
        bigtiff = "auto",
        resample = "bilinear",
        calib = "nominal",
        rayleigh = "lut_required",
        allow_sharpen = true,
        threads = 0,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn render(
        &self,
        py: Python<'_>,
        composite: String,
        output_path: PathBuf,
        target_area: Option<AreaDefinition>,
        enhancement: Option<String>,
        native_resolution_m: Option<u32>,
        cog: bool,
        tile_size: usize,
        stripped_rows: Option<usize>,
        compression: &str,
        format: &str,
        nodata: u8,
        bigtiff: &str,
        resample: &str,
        calib: &str,
        rayleigh: &str,
        allow_sharpen: bool,
        threads: usize,
    ) -> PyResult<RenderReport> {
        let mut req = CoreCompositeRequest::new(composite, output_path);
        if let Some(enh) = enhancement {
            req = req.with_enhancement(enh);
        }
        let opts = build_render_options(
            target_area,
            native_resolution_m,
            cog,
            tile_size,
            stripped_rows,
            compression,
            format,
            nodata,
            bigtiff,
            resample,
            calib,
            rayleigh,
            allow_sharpen,
            threads,
        )?;
        let report = py
            .detach(|| self.inner.render_composite(&req, &opts))
            .map_err(to_py_err)?;
        Ok(RenderReport::from(report))
    }

    #[pyo3(signature = (
        requests,
        *,
        target_area = None,
        native_resolution_m = None,
        cog = false,
        tile_size = 512,
        stripped_rows = None,
        compression = "deflate",
        format = "rgba8",
        nodata = 0,
        bigtiff = "auto",
        resample = "bilinear",
        calib = "nominal",
        rayleigh = "lut_required",
        allow_sharpen = true,
        threads = 0,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn render_many(
        &self,
        py: Python<'_>,
        requests: Vec<RequestInput>,
        target_area: Option<AreaDefinition>,
        native_resolution_m: Option<u32>,
        cog: bool,
        tile_size: usize,
        stripped_rows: Option<usize>,
        compression: &str,
        format: &str,
        nodata: u8,
        bigtiff: &str,
        resample: &str,
        calib: &str,
        rayleigh: &str,
        allow_sharpen: bool,
        threads: usize,
    ) -> PyResult<Vec<RenderReport>> {
        let reqs: Vec<CoreCompositeRequest> = requests
            .into_iter()
            .map(|r| match r {
                RequestInput::Request(req) => req.inner,
                RequestInput::Pair(composite, output_path) => {
                    CoreCompositeRequest::new(composite, output_path)
                }
            })
            .collect();
        let opts = build_render_options(
            target_area,
            native_resolution_m,
            cog,
            tile_size,
            stripped_rows,
            compression,
            format,
            nodata,
            bigtiff,
            resample,
            calib,
            rayleigh,
            allow_sharpen,
            threads,
        )?;
        let reports = py
            .detach(|| self.inner.render_many(&reqs, &opts))
            .map_err(to_py_err)?;
        Ok(reports.into_iter().map(RenderReport::from).collect())
    }

    fn clear_cache(&self) {
        self.inner.clear_cache();
    }

    fn store_stats(&self) -> StoreStats {
        StoreStats::from(self.inner.store_stats())
    }

    fn __repr__(&self) -> String {
        format!(
            "Scene(sensor={:?}, platform={:?}, bands={})",
            self.inner.dataset().sensor().name(),
            self.inner.dataset().platform(),
            self.inner.dataset().available_bands().len(),
        )
    }
}

#[pymodule]
fn _composat(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("ComposatError", m.py().get_type::<ComposatError>())?;
    m.add_function(wrap_pyfunction!(ahi_segments_for_bbox, m)?)?;
    m.add_function(wrap_pyfunction!(required_bands, m)?)?;
    m.add_class::<AreaDefinition>()?;
    m.add_class::<CompositeRequest>()?;
    m.add_class::<StoreStats>()?;
    m.add_class::<RenderReport>()?;
    m.add_class::<Scene>()?;
    Ok(())
}
