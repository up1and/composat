use std::collections::HashSet;
use std::path::PathBuf;
use std::str::FromStr;

use composat::store::mib_to_bytes;
use composat::{
    segments_for_bbox as core_segments_for_bbox, AreaDefinition as CoreAreaDefinition,
    BandStoreMode, RenderOptions, RenderReport as CoreRenderReport, Scene as CoreScene, SensorKind,
    StoreStats as CoreStoreStats, TiffLayout,
};
use pyo3::create_exception;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

create_exception!(_composat, ComposatError, PyRuntimeError);

fn to_py_err(err: composat::ComposatError) -> PyErr {
    ComposatError::new_err(err.to_string())
}

fn parse_opt<T: FromStr<Err = String>>(s: &str) -> PyResult<T> {
    s.parse().map_err(PyValueError::new_err)
}

macro_rules! py_readonly_wrapper {
    (
        $(#[$meta:meta])*
        $vis:vis struct $name:ident($inner_ty:ty);
        repr($fmt:expr, $( |$ra:ident| $repr_arg:expr ),+ $(,)?);
        fields { $( $field:ident : $fty:ty => |$fi:ident| $expr:expr ),+ $(,)? }
        extra_dict { $( $ekey:literal => |$py:ident, $ei:ident| $eval:expr ),* $(,)? }
        extra_methods { $( $extra:item )* }
    ) => {
        $(#[$meta])*
        #[pyclass(frozen)]
        $vis struct $name {
            inner: $inner_ty,
        }

        impl From<$inner_ty> for $name {
            fn from(inner: $inner_ty) -> Self { Self { inner } }
        }

        #[pymethods]
        impl $name {
            $(
                #[getter]
                fn $field(&self) -> $fty {
                    let $fi = &self.inner;
                    $expr
                }
            )+
            $( $extra )*
            fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
                let d = PyDict::new(py);
                $(
                    let $fi = &self.inner;
                    d.set_item(stringify!($field), $expr)?;
                )+
                $(
                    let $py = py;
                    let $ei = &self.inner;
                    d.set_item($ekey, $eval?)?;
                )*
                Ok(d)
            }

            fn __repr__(&self) -> String {
                format!($fmt, $( { let $ra = &self.inner; $repr_arg } ),+)
            }
        }
    };
}

#[derive(FromPyObject)]
enum StringOrList {
    Single(String),
    Many(Vec<String>),
}

// Keep `Single(PathBuf)` before `Many(Vec<PathBuf>)` so `str` is not extracted char-by-char.
#[derive(FromPyObject)]
enum PathOrPaths {
    Single(PathBuf),
    Many(Vec<PathBuf>),
}

/// Return 1-based full-disk segment/chunk numbers for `sensor` covering `bbox` (`[lon_min, lat_min, lon_max, lat_max]`).
#[pyfunction]
fn segments_for_bbox(sensor: &str, bbox: [f64; 4]) -> PyResult<Vec<u32>> {
    let sensor_kind: SensorKind = parse_opt(sensor)?;
    // Convert u8 -> u32 so PyO3 returns list[int] instead of bytes.
    core_segments_for_bbox(sensor_kind, bbox)
        .map(|segs| segs.into_iter().map(u32::from).collect())
        .map_err(to_py_err)
}

/// Return deduplicated native band keys required by one or more composite names, band codes, or spectral aliases.
#[pyfunction]
#[pyo3(signature = (sensor, composites, *, recipes = None))]
fn required_bands(
    py: Python<'_>,
    sensor: &str,
    composites: StringOrList,
    recipes: Option<PathBuf>,
) -> PyResult<Vec<String>> {
    let sensor_kind: SensorKind = parse_opt(sensor)?;
    let names = match composites {
        StringOrList::Single(name) => vec![name],
        StringOrList::Many(names) => names,
    };
    py.detach(move || -> composat::Result<Vec<String>> {
        let mut reg = composat::RecipeRegistry::builtin_for(sensor_kind)?;
        if let Some(path) = recipes {
            reg.load_file(path)?;
        }
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        for name in names {
            for band in reg.required_bands_for(&name)? {
                let s = band.as_str().to_string();
                if seen.insert(s.clone()) {
                    out.push(s);
                }
            }
        }
        Ok(out)
    })
    .map_err(to_py_err)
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
    fn from_proj4(name: &str, proj: &str, width: usize, height: usize, extent: [f64; 4]) -> PyResult<Self> {
        CoreAreaDefinition::from_proj4(name, proj, width, height, extent)
            .map(|inner| Self { inner })
            .map_err(to_py_err)
    }

    #[staticmethod]
    fn from_lonlat_bbox(name: &str, proj: &str, bbox: [f64; 4], width: usize, height: usize) -> PyResult<Self> {
        CoreAreaDefinition::from_lonlat_bbox(name, proj, bbox, width, height)
            .map(|inner| Self { inner })
            .map_err(to_py_err)
    }

    #[staticmethod]
    fn from_lonlat_bbox_resolution(name: &str, proj: &str, bbox: [f64; 4], resolution_m: f64) -> PyResult<Self> {
        CoreAreaDefinition::from_lonlat_bbox_resolution(name, proj, bbox, resolution_m)
            .map(|inner| Self { inner })
            .map_err(to_py_err)
    }

    #[getter]
    fn name(&self) -> &str { self.inner.name() }
    #[getter]
    fn width(&self) -> usize { self.inner.width() }
    #[getter]
    fn height(&self) -> usize { self.inner.height() }
    #[getter]
    fn extent(&self) -> [f64; 4] { self.inner.extent() }
    #[getter]
    fn pixel_size(&self) -> (f64, f64) { (self.inner.pixel_size_x(), self.inner.pixel_size_y()) }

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

fn store_stats_to_dict<'py>(py: Python<'py>, stats: CoreStoreStats) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("segments_decompressed", stats.segments_decompressed)?;
    d.set_item("bytes_spilled", stats.bytes_spilled)?;
    d.set_item("bytes_in_memory", stats.bytes_in_memory)?;
    d.set_item("block_cache_bytes", stats.block_cache_bytes)?;
    d.set_item("chunks_decompressed", stats.chunks_decompressed)?;
    d.set_item("lru_hits", stats.lru_hits)?;
    d.set_item("lru_misses", stats.lru_misses)?;
    d.set_item("persistent_cache_hits", stats.persistent_cache_hits)?;
    d.set_item("persistent_cache_writes", stats.persistent_cache_writes)?;
    Ok(d)
}

py_readonly_wrapper! {
    /// Snapshot of cumulative BandStore I/O and cache statistics.
    struct StoreStats(CoreStoreStats);
    repr(
        "StoreStats(segments_decompressed={}, chunks_decompressed={}, bytes_spilled={}, bytes_in_memory={}, block_cache_bytes={}, lru_hits={}, lru_misses={}, persistent_cache_hits={}, persistent_cache_writes={})",
        |s| s.segments_decompressed,
        |s| s.chunks_decompressed,
        |s| s.bytes_spilled,
        |s| s.bytes_in_memory,
        |s| s.block_cache_bytes,
        |s| s.lru_hits,
        |s| s.lru_misses,
        |s| s.persistent_cache_hits,
        |s| s.persistent_cache_writes,
    );
    fields {
        segments_decompressed: u64 => |s| s.segments_decompressed,
        chunks_decompressed: u64 => |s| s.chunks_decompressed,
        bytes_spilled: u64 => |s| s.bytes_spilled,
        bytes_in_memory: u64 => |s| s.bytes_in_memory,
        block_cache_bytes: u64 => |s| s.block_cache_bytes,
        lru_hits: u64 => |s| s.lru_hits,
        lru_misses: u64 => |s| s.lru_misses,
        persistent_cache_hits: u64 => |s| s.persistent_cache_hits,
        persistent_cache_writes: u64 => |s| s.persistent_cache_writes,
    }
    extra_dict {}
    extra_methods {}
}

py_readonly_wrapper! {
    /// Report returned per rendered composite.
    struct RenderReport(CoreRenderReport);
    repr(
        "RenderReport(composite={:?}, output_path={:?}, size={}x{}, overviews={}, elapsed_seconds={:.3})",
        |r| &r.composite,
        |r| r.output_path.to_string_lossy(),
        |r| r.width,
        |r| r.height,
        |r| r.overview_count,
        |r| r.timings.total.as_secs_f64(),
    );
    fields {
        composite: &str => |r| r.composite.as_str(),
        output_path: String => |r| r.output_path.to_string_lossy().into_owned(),
        output_format: &'static str => |r| r.output_format.name(),
        pixel_format: &'static str => |r| r.pixel_format.name(),
        width: usize => |r| r.width,
        height: usize => |r| r.height,
        file_bytes: u64 => |r| r.file_bytes,
        is_bigtiff: bool => |r| r.is_bigtiff,
        overview_count: usize => |r| r.overview_count,
        tiles_written: usize => |r| r.tiles_written,
        used_analytic_rayleigh: bool => |r| r.used_analytic_rayleigh,
        sharpened: bool => |r| r.sharpened,
        prepare_seconds: f64 => |r| r.timings.prepare.as_secs_f64(),
        render_seconds: f64 => |r| r.timings.render.as_secs_f64(),
        finalize_seconds: f64 => |r| r.timings.finalize.as_secs_f64(),
        elapsed_seconds: f64 => |r| r.timings.total.as_secs_f64(),
    }
    extra_dict {
        "store_stats" => |py, r| store_stats_to_dict(py, r.store_stats),
    }
    extra_methods {
        #[getter]
        fn store_stats(&self) -> StoreStats {
            StoreStats::from(self.inner.store_stats)
        }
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
    #[pyo3(signature = (path_or_paths, *, lut_dir = None, recipes = None, night_background = None, store_mode = "auto", memory_mb = None, spill_dir = None, cache_dir = None))]
    #[allow(clippy::too_many_arguments)]
    fn open(
        py: Python<'_>,
        path_or_paths: PathOrPaths,
        lut_dir: Option<PathBuf>,
        recipes: Option<PathBuf>,
        night_background: Option<PathBuf>,
        store_mode: &str,
        memory_mb: Option<usize>,
        spill_dir: Option<PathBuf>,
        cache_dir: Option<PathBuf>,
    ) -> PyResult<Self> {
        let memory_bytes = memory_mb.map(mib_to_bytes).transpose().map_err(PyValueError::new_err)?;
        let band_store_mode = BandStoreMode::parse_with_options(store_mode, memory_bytes, spill_dir)
            .map_err(PyValueError::new_err)?;
        let inner = py.detach(move || {
            let mut scene = match path_or_paths {
                PathOrPaths::Single(path) => CoreScene::open(&path),
                PathOrPaths::Many(paths) => CoreScene::open_files(&paths),
            }
            .map_err(to_py_err)?
            .with_band_store(band_store_mode);
            if let Some(dir) = cache_dir {
                scene = scene.with_cache_dir(dir);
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
            Ok::<_, PyErr>(scene)
        })?;
        Ok(Self { inner })
    }

    #[getter]
    fn sensor(&self) -> &'static str { self.inner.dataset().sensor().name() }
    #[getter]
    fn platform(&self) -> String { self.inner.dataset().platform().to_string() }
    #[getter]
    fn available_bands(&self) -> Vec<String> {
        self.inner.dataset().available_bands().into_iter().map(|b| b.as_str().to_string()).collect()
    }
    #[getter]
    fn composites(&self) -> Vec<String> {
        self.inner.registry().list().into_iter().map(|r| r.name.clone()).collect()
    }
    #[getter]
    fn enhancements(&self) -> Vec<String> {
        self.inner.registry().list_enhancements().into_iter().map(|e| e.name.clone()).collect()
    }

    /// Return the composite's native output resolution in meters for this dataset.
    fn native_resolution(&self, composite: &str) -> PyResult<u32> {
        self.inner.native_resolution(composite).map_err(to_py_err)
    }

    #[pyo3(signature = (
        composite,
        output_path,
        *,
        target_area = None,
        enhancement = None,
        native_resolution_m = None,
        output_format = None,
        cog = false,
        tile_size = 512,
        stripped_rows = None,
        compression = "deflate",
        format = "auto",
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
        output_format: Option<&str>,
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
        let opts = RenderOptions {
            target_area: target_area.map(|a| a.inner),
            enhancement,
            native_resolution_m,
            output_format: output_format.map(parse_opt).transpose()?,
            layout: TiffLayout::from_options(tile_size, stripped_rows).map_err(PyValueError::new_err)?,
            compression: parse_opt(compression)?,
            format: composat::PixelFormatMode::parse_with_nodata(format, nodata)
                .map_err(PyValueError::new_err)?,
            bigtiff: parse_opt(bigtiff)?,
            cog,
            resample_method: parse_opt(resample)?,
            calib_mode: parse_opt(calib)?,
            rayleigh_mode: parse_opt(rayleigh)?,
            allow_sharpen,
            threads,
            ..RenderOptions::default()
        };
        let report = py
            .detach(|| self.inner.render(&composite, &output_path, &opts))
            .map_err(to_py_err)?;
        Ok(RenderReport::from(report))
    }

    #[pyo3(signature = (
        jobs,
        *,
        target_area = None,
        native_resolution_m = None,
        output_format = None,
        cog = false,
        tile_size = 512,
        stripped_rows = None,
        compression = "deflate",
        format = "auto",
        nodata = 0,
        bigtiff = "auto",
        resample = "bilinear",
        calib = "nominal",
        rayleigh = "lut_required",
        allow_sharpen = true,
        threads = 0,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn render_batch(
        &self,
        py: Python<'_>,
        jobs: Vec<(String, PathBuf)>,
        target_area: Option<AreaDefinition>,
        native_resolution_m: Option<u32>,
        output_format: Option<&str>,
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
        let opts = RenderOptions {
            target_area: target_area.map(|a| a.inner),
            enhancement: None,
            native_resolution_m,
            output_format: output_format.map(parse_opt).transpose()?,
            layout: TiffLayout::from_options(tile_size, stripped_rows).map_err(PyValueError::new_err)?,
            compression: parse_opt(compression)?,
            format: composat::PixelFormatMode::parse_with_nodata(format, nodata)
                .map_err(PyValueError::new_err)?,
            bigtiff: parse_opt(bigtiff)?,
            cog,
            resample_method: parse_opt(resample)?,
            calib_mode: parse_opt(calib)?,
            rayleigh_mode: parse_opt(rayleigh)?,
            allow_sharpen,
            threads,
            ..RenderOptions::default()
        };
        let batch_jobs: Vec<composat::BatchRenderJob> = jobs
            .into_iter()
            .map(|(comp, path)| composat::BatchRenderJob::new(comp, path, opts.clone()))
            .collect();
        let reports = py
            .detach(|| self.inner.render_batch(&batch_jobs))
            .map_err(to_py_err)?;
        Ok(reports.into_iter().map(RenderReport::from).collect())
    }

    fn clear_cache(&self) { self.inner.clear_cache(); }
    fn store_stats(&self) -> StoreStats { StoreStats::from(self.inner.store_stats()) }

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
    m.add_function(wrap_pyfunction!(segments_for_bbox, m)?)?;
    m.add_function(wrap_pyfunction!(required_bands, m)?)?;
    m.add_class::<AreaDefinition>()?;
    m.add_class::<StoreStats>()?;
    m.add_class::<RenderReport>()?;
    m.add_class::<Scene>()?;
    Ok(())
}
