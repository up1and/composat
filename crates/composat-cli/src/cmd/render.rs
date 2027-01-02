use std::path::PathBuf;
use std::time::Instant;

use clap::Args;
use composat::store::parse_memory_limit_bytes;
use composat::{
    BandStoreMode, BatchRenderJob, Compression, OutputFormat, PixelFormatMode, RayleighMode,
    RenderOptions, ResampleMethod, Scene, TiffLayout,
};

use super::{AreaArgs, CliResult};

#[derive(Args)]
pub struct RenderArgs {
    /// Path to a directory (or file) containing satellite dataset files (HSD, GOES ABI, Meteosat-12 FCI, or FY-4B AGRI).
    #[arg(short, long)]
    pub input: PathBuf,
    /// Comma-separated composite names or band codes (e.g. dust, true_color, B13, C02, ir_105).
    #[arg(short, long)]
    pub composites: String,
    /// Output file path (valid when rendering a single composite; extension selects format unless `--output-format` is set).
    #[arg(short, long)]
    pub output: Option<PathBuf>,
    /// Output directory (names files `<out_dir>/<composite>.<ext>`).
    #[arg(long)]
    pub out_dir: Option<PathBuf>,
    /// Output container format (`geotiff`, `png`, `webp`, or `netcdf`/`nc`; defaults to inferring from `--output`, or `geotiff` with `--out-dir`).
    #[arg(long)]
    pub output_format: Option<OutputFormat>,
    #[command(flatten)]
    pub area: AreaArgs,
    /// Output block layout (`tiled` or `stripped`; defaults to `tiled`; PNG always normalizes to `stripped`, NetCDF aligns HDF5 chunk shape to the layout).
    #[arg(long)]
    pub layout: Option<TiffLayout>,
    /// Tile edge size (multiple of 16) or strip height in rows.
    #[arg(long, default_value_t = 512)]
    pub tile_size: usize,
    /// Compression codec (`deflate`, `zstd`, `lzw`, or `none`; NetCDF supports `deflate` and `none`; pure Rust).
    #[arg(long, default_value = "deflate")]
    pub compression: Compression,
    /// Output pixel format (`auto`, `rgba8`, `rgb8`, `gray8`, or `float32`; `auto` selects `gray8` for uncolored single-band recipes and `rgba8` for RGB, colormapped, or WebP outputs; `gray8`/`float32` require single-band recipes or band codes like `B13`).
    #[arg(long, default_value = "auto")]
    pub format: PixelFormatMode,
    /// NoData value written in `rgb8` and `gray8` modes (including `auto` when it resolves to `gray8`; `GDAL_NODATA`).
    #[arg(long, default_value_t = 0)]
    pub nodata: u8,
    /// Resampling kernel (`nearest` or `bilinear`).
    #[arg(long, default_value = "bilinear")]
    pub method: ResampleMethod,
    /// Memory budget (e.g. `512`, `512M`, `1G`) for `MemoryBounded` BandStore caching.
    #[arg(long)]
    pub memory_limit: Option<String>,
    /// Optional directory for temporary spill files (removed on exit).
    #[arg(long)]
    pub spill_dir: Option<PathBuf>,
    /// Optional persistent mmap cache directory for reusing decoded bands across runs.
    #[arg(long)]
    pub cache_dir: Option<PathBuf>,
    /// Optional directory containing precomputed `.rlut` Rayleigh lookup tables.
    #[arg(long)]
    pub lut_dir: Option<PathBuf>,
    /// Optional RGB8/RGBA8 geographic TIFF/GeoTIFF background for day/night composites (e.g. Black Marble).
    #[arg(long)]
    pub night_background: Option<PathBuf>,
    /// Rayleigh scattering correction policy (`lut-required`, `lut-or-analytic`, or `analytic-only`).
    #[arg(long, default_value = "lut-required")]
    pub rayleigh: RayleighMode,
    /// Override target resolution in meters for all outputs (default: each composite's finest band resolution).
    #[arg(long)]
    pub resolution: Option<u32>,
    /// Disable 500 m RatioSharpenedRGB sharpening for `true_color`.
    #[arg(long, default_value_t = false)]
    pub no_sharpen: bool,
    /// Override visual enhancement preset (e.g. `crefl_true_color` or `true_color=crefl_true_color,ir_105=ir_clouds_spectral`).
    #[arg(long)]
    pub enhancement: Option<String>,
    /// Write Cloud Optimized GeoTIFF (2x2 overviews + IFDs-before-data layout; requires tiled layout).
    #[arg(long, default_value_t = false)]
    pub cog: bool,
    /// Optional external TOML/YAML recipe override file.
    #[arg(long)]
    pub recipe: Option<PathBuf>,
    /// Worker threads (`0` = auto).
    #[arg(long, default_value_t = 0)]
    pub threads: usize,
}

enum OutputTarget {
    SingleFile(PathBuf),
    Directory(PathBuf),
}

pub fn run(args: RenderArgs) -> CliResult {
    let names: Vec<String> = args
        .composites
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect();
    if names.is_empty() {
        return Err("no composite names provided via --composites".into());
    }
    if args.output.is_some() && args.out_dir.is_some() {
        return Err("--output and --out-dir cannot be used together".into());
    }
    if names.len() > 1 && args.output.is_some() {
        return Err(
            "--output can only be used with a single composite; use --out-dir (and optionally --output-format) for multiple composites"
                .into(),
        );
    }
    let enhancement_overrides = match args.enhancement.as_deref() {
        Some(spec) => parse_enhancement_overrides(spec, &names)?,
        None => vec![None; names.len()],
    };
    let layout = match args.layout {
        Some(l) => l.with_block_size(args.tile_size)?,
        None => TiffLayout::tiled(args.tile_size)?,
    };
    let memory_bytes = args.memory_limit.as_deref().map(parse_memory_limit_bytes).transpose()?;
    let mode_name = if memory_bytes.is_some() { "memory" } else { "auto" };
    let store_mode = BandStoreMode::parse_with_options(mode_name, memory_bytes, args.spill_dir.clone())?;

    let mut scene = Scene::open(&args.input)?.with_band_store(store_mode);
    if let Some(ref dir) = args.cache_dir {
        scene = scene.with_cache_dir(dir);
    }
    if let Some(ref dir) = args.lut_dir {
        scene = scene.with_lut_dir(dir);
    }
    if let Some(ref bg_path) = args.night_background {
        scene = scene.with_night_background(bg_path)?;
    }
    if let Some(ref path) = args.recipe {
        scene = scene.with_recipes_from_file(path)?;
    }
    run_with_scene(scene, args, &names, &enhancement_overrides, layout)
}

fn run_with_scene(
    scene: Scene,
    args: RenderArgs,
    names: &[String],
    enhancement_overrides: &[Option<String>],
    layout: TiffLayout,
) -> CliResult {
    let output_target = match args.output {
        Some(path) => OutputTarget::SingleFile(path),
        None => OutputTarget::Directory(args.out_dir.unwrap_or_else(|| PathBuf::from("."))),
    };
    let job_format = match args.output_format {
        Some(fmt) => fmt,
        None => match &output_target {
            OutputTarget::SingleFile(p) => OutputFormat::from_path(p)?,
            OutputTarget::Directory(_) => OutputFormat::GeoTiff,
        },
    };
    let base_options = RenderOptions {
        native_resolution_m: args.resolution,
        output_format: Some(job_format),
        layout,
        compression: args.compression,
        format: args.format.with_nodata(args.nodata),
        cog: args.cog,
        resample_method: args.method,
        rayleigh_mode: args.rayleigh,
        allow_sharpen: !args.no_sharpen,
        threads: args.threads,
        ..RenderOptions::default()
    };

    let mut jobs = Vec::with_capacity(names.len());
    for (idx, name) in names.iter().enumerate() {
        let default_res = scene.native_resolution(name)?;
        let out_path = match &output_target {
            OutputTarget::SingleFile(p) => p.clone(),
            OutputTarget::Directory(dir) => dir.join(format!("{name}.{}", job_format.extension())),
        };
        let opts = RenderOptions {
            target_area: args.area.resolve(args.resolution, default_res)?,
            enhancement: enhancement_overrides[idx].clone(),
            ..base_options.clone()
        };
        jobs.push((name.clone(), out_path, opts));
    }

    // Fail-fast single-pass validation before creating any output directory or opening any output file.
    let batch_jobs: Vec<BatchRenderJob> = jobs
        .iter()
        .map(|(name, out_path, opts)| BatchRenderJob::new(name.clone(), out_path.clone(), opts.clone()))
        .collect();
    let prepared = scene.prepare_batch(&batch_jobs)?;
    let uses_rayleigh: Vec<bool> = (0..jobs.len()).map(|i| prepared.uses_rayleigh(i)).collect();
    if let OutputTarget::Directory(ref dir) = output_target {
        std::fs::create_dir_all(dir)?;
    }

    let t0 = Instant::now();
    let reports = scene.render_prepared_batch(prepared)?;
    for ((idx, (_, _, opts)), r) in jobs.iter().enumerate().zip(reports.iter()) {
        let rayleigh_label = if r.used_analytic_rayleigh {
            "analytic"
        } else if uses_rayleigh[idx] {
            "lut"
        } else {
            "none"
        };
        println!(
            "Rendered {:<26} -> {} | fmt={} | pix={} | {}x{} | bigtiff={} | cog={} | overviews={} | rayleigh={} | sharpen={} | size={:.2} MB | tiles={} | elapsed={:.2?}",
            r.composite,
            r.output_path.display(),
            r.output_format,
            r.pixel_format,
            r.width,
            r.height,
            r.is_bigtiff,
            opts.cog,
            r.overview_count,
            rayleigh_label,
            r.sharpened,
            (r.file_bytes as f64) / (1024.0 * 1024.0),
            r.tiles_written,
            r.timings.total
        );
    }
    println!(
        "Batch done ({} composite(s)) in {:.2?} | store={:?}",
        jobs.len(),
        t0.elapsed(),
        scene.store_stats()
    );
    Ok(())
}

fn parse_enhancement_overrides(
    spec: &str,
    composite_names: &[String],
) -> Result<Vec<Option<String>>, Box<dyn std::error::Error>> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err("empty --enhancement value".into());
    }
    if !trimmed.contains('=') {
        if trimmed.contains(',') {
            return Err(
                "multiple --enhancement values require 'composite=preset' syntax (e.g. true_color=crefl_true_color,ir_105=ir_clouds_spectral)"
                    .into(),
            );
        }
        return Ok(vec![Some(trimmed.to_string()); composite_names.len()]);
    }
    let mut out = vec![None; composite_names.len()];
    for entry in trimmed.split(',').map(str::trim) {
        let (comp, preset) = entry.split_once('=').ok_or_else(|| {
            format!("invalid --enhancement entry '{entry}' (expected 'composite=preset')")
        })?;
        let (comp, preset) = (comp.trim(), preset.trim());
        if comp.is_empty() || preset.is_empty() {
            return Err(format!(
                "invalid --enhancement entry '{entry}' (both composite and preset must be non-empty)"
            )
            .into());
        }
        let idx = composite_names.iter().position(|c| c == comp).ok_or_else(|| {
            format!("--enhancement references composite '{comp}', which is not in --composites")
        })?;
        if out[idx].is_some() {
            return Err(format!("duplicate --enhancement entry for composite '{comp}'").into());
        }
        out[idx] = Some(preset.to_string());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use clap::Parser;

    use super::super::test_support::{mock_band_meta, MockDataset};
    use super::*;

    #[derive(Parser)]
    struct Wrapper {
        #[command(flatten)]
        args: RenderArgs,
    }

    fn mock_scene() -> Scene {
        Scene::from_dataset(Arc::new(MockDataset {
            sensor: composat::SensorKind::Ahi,
            bands: vec![mock_band_meta("B13", 16, 10.407, 2000)],
        }))
        .unwrap()
    }

    fn assert_validation_fails_without_creating_dir(tag: &str, composite: &str, extra_args: &[&str]) {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "composat_cli_render_{tag}_{}_{nanos}",
            std::process::id()
        ));
        let mut argv = vec!["test", "-i", "in", "-c", composite, "--out-dir", dir.to_str().unwrap()];
        argv.extend_from_slice(extra_args);
        let w = Wrapper::parse_from(argv);
        let err = run_with_scene(
            mock_scene(),
            w.args,
            &[composite.to_string()],
            &[None],
            TiffLayout::default(),
        );
        let existed = dir.exists();
        if existed {
            let _ = std::fs::remove_dir_all(&dir);
        }
        assert!(err.is_err(), "expected validation failure for {tag}");
        assert!(!existed, "--out-dir must not be created when {tag} fails");
    }

    #[test]
    fn rejects_output_with_multiple_composites() {
        let w = Wrapper::parse_from(["test", "-i", "in", "-c", "B13,B07", "-o", "out.png"]);
        let err = run(w.args).unwrap_err().to_string();
        assert!(err.contains("--output") && err.contains("--out-dir"), "{err}");
    }

    #[test]
    fn rejects_output_with_out_dir() {
        let w = Wrapper::parse_from(["test", "-i", "in", "-c", "B13", "-o", "out.png", "--out-dir", "out"]);
        let err = run(w.args).unwrap_err().to_string();
        assert!(err.contains("--output") && err.contains("--out-dir"), "{err}");
    }

    #[test]
    fn validation_failure_does_not_create_out_dir() {
        assert_validation_fails_without_creating_dir(
            "invalid_fmt",
            "B13",
            &["--output-format", "png", "--format", "float32"],
        );
        assert_validation_fails_without_creating_dir("unknown_comp", "does_not_exist", &[]);
    }

    #[test]
    fn orphan_extent_failure_does_not_create_out_dir() {
        assert_validation_fails_without_creating_dir(
            "orphan_extent",
            "B13",
            &["--extent", "100,10,110,20"],
        );
    }
}
