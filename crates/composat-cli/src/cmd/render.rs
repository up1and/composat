use std::path::PathBuf;
use std::time::Instant;

use clap::{Args, ValueEnum};
use composat::store::DEFAULT_LRU_BUDGET_BYTES;
use composat::writer::BIGTIFF_AUTO_THRESHOLD_BYTES;
use composat::{
    BandStoreMode, BigTiffMode, CalibMode, Compression, PixelFormat, RayleighMode, RenderOptions,
    ResampleMethod, Scene, TiffLayout,
};

use super::{AreaArgs, CliResult};

#[derive(Copy, Clone, Debug, ValueEnum)]
pub enum CliTiffLayout {
    Tiled,
    Stripped,
}

#[derive(Copy, Clone, Debug, ValueEnum)]
pub enum CliPixelFormat {
    Rgba8,
    Rgb8,
    Gray8,
    Float32,
}

#[derive(Args)]
pub struct RenderArgs {
    /// Path to a directory containing satellite dataset files (HSD, GOES ABI, or Meteosat-12 FCI).
    #[arg(short, long)]
    pub input: PathBuf,
    /// Comma-separated composite names or AHI band codes (e.g. dust or B07,B13).
    #[arg(short, long)]
    pub composites: String,
    /// Output GeoTIFF path (valid when rendering a single composite).
    #[arg(short, long)]
    pub output: Option<PathBuf>,
    /// Output directory (names files `<out_dir>/<composite>.tif`).
    #[arg(long)]
    pub out_dir: Option<PathBuf>,
    #[command(flatten)]
    pub area: AreaArgs,
    /// Output GeoTIFF block layout (defaults to `tiled`, or `stripped` when `--streaming` is set).
    #[arg(long, value_enum)]
    pub layout: Option<CliTiffLayout>,
    /// Use zero-temp-file sequential streaming for native GEOS HSD (implies `--layout stripped`).
    #[arg(long, default_value_t = false)]
    pub streaming: bool,
    /// Tile edge size (multiple of 16) or strip height in rows.
    #[arg(long, default_value_t = 512)]
    pub tile_size: usize,
    /// GeoTIFF compression codec (`deflate`, `zstd`, `lzw`, or `none`; pure Rust).
    #[arg(long, default_value = "deflate")]
    pub compression: Compression,
    /// Output pixel format (`gray8` and `float32` require single-band recipes or band codes like `B13`).
    #[arg(long, value_enum, default_value_t = CliPixelFormat::Rgba8)]
    pub format: CliPixelFormat,
    /// NoData value written in `rgb8` and `gray8` modes (`GDAL_NODATA`).
    #[arg(long, default_value_t = 0)]
    pub nodata: u8,
    /// Resampling kernel (`nearest` or `bilinear`).
    #[arg(long, default_value = "bilinear")]
    pub method: ResampleMethod,
    /// Memory budget (e.g. `512`, `512M`, `1G`) for `MemoryBounded` BandStore caching.
    #[arg(long)]
    pub memory_limit: Option<String>,
    /// Optional directory for temporary spill files.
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

pub fn run(args: RenderArgs) -> CliResult {
    let names: Vec<String> = args
        .composites
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    if names.is_empty() {
        return Err("no composite names provided via --composites".into());
    }
    let enhancement_overrides = match args.enhancement.as_deref() {
        Some(spec) => parse_enhancement_overrides(spec, &names)?,
        None => vec![None; names.len()],
    };

    if args.streaming {
        if args.cog {
            return Err("--streaming cannot be combined with --cog (COG requires tiled layout)".into());
        }
        if args.memory_limit.is_some() || args.cache_dir.is_some() {
            return Err("--streaming cannot be combined with --memory-limit or --cache-dir".into());
        }
        if matches!(args.layout, Some(CliTiffLayout::Tiled)) {
            return Err("--streaming requires stripped layout (cannot combine with --layout tiled)".into());
        }
    }
    let effective_layout = args.layout.unwrap_or(if args.streaming {
        CliTiffLayout::Stripped
    } else {
        CliTiffLayout::Tiled
    });

    let store_mode = if args.streaming {
        BandStoreMode::NativeStreaming
    } else {
        match (args.memory_limit, args.cache_dir) {
            (Some(spec), spill_dir) => BandStoreMode::MemoryBounded {
                max_memory_bytes: parse_memory_limit_bytes(&spec)?,
                spill_dir,
            },
            (None, Some(dir)) => BandStoreMode::SpillBacked {
                cache_dir: Some(dir),
                lru_budget_bytes: DEFAULT_LRU_BUDGET_BYTES,
            },
            (None, None) => BandStoreMode::Auto,
        }
    };

    let mut scene = Scene::open(&args.input)?.with_band_store(store_mode);
    if let Some(dir) = args.lut_dir {
        scene = scene.with_lut_dir(dir);
    }
    if let Some(bg_path) = args.night_background {
        scene = scene.with_night_background(bg_path)?;
    }
    if let Some(path) = args.recipe {
        scene = scene.with_recipes_from_file(path)?;
    }

    let single_output = if names.len() == 1 { args.output } else { None };
    let out_dir_path = if single_output.is_none() {
        let dir = args.out_dir.unwrap_or_else(|| PathBuf::from("."));
        std::fs::create_dir_all(&dir)?;
        Some(dir)
    } else {
        None
    };

    let base_options = RenderOptions {
        target_area: None,
        enhancement: None,
        native_resolution_m: args.resolution,
        layout: match effective_layout {
            CliTiffLayout::Tiled => TiffLayout::Tiled {
                tile_width: args.tile_size,
                tile_height: args.tile_size,
            },
            CliTiffLayout::Stripped => TiffLayout::Stripped {
                rows_per_strip: args.tile_size,
            },
        },
        compression: args.compression,
        format: match args.format {
            CliPixelFormat::Rgba8 => PixelFormat::Rgba8,
            CliPixelFormat::Rgb8 => PixelFormat::Rgb8 { nodata: args.nodata },
            CliPixelFormat::Gray8 => PixelFormat::Gray8 { nodata: args.nodata },
            CliPixelFormat::Float32 => PixelFormat::Float32,
        },
        bigtiff: BigTiffMode::Auto,
        bigtiff_threshold_bytes: BIGTIFF_AUTO_THRESHOLD_BYTES,
        cog: args.cog,
        resample_method: args.method,
        calib_mode: CalibMode::Nominal,
        rayleigh_mode: args.rayleigh,
        allow_sharpen: !args.no_sharpen,
        threads: args.threads,
    };

    let mut jobs: Vec<(String, PathBuf, RenderOptions)> = Vec::with_capacity(names.len());
    for (idx, name) in names.iter().enumerate() {
        let resolved_recipe = scene
            .registry()
            .resolve_for_dataset(name, scene.dataset())?;
        let default_res = resolved_recipe.default_native_resolution_m_for(scene.dataset());
        let req_area = args.area.resolve(args.resolution, default_res)?;
        let out_path = if idx == 0 {
            if let Some(ref p) = single_output {
                p.clone()
            } else {
                out_dir_path.as_ref().unwrap().join(format!("{name}.tif"))
            }
        } else {
            out_dir_path.as_ref().unwrap().join(format!("{name}.tif"))
        };
        let mut opts = base_options.clone();
        opts.target_area = req_area;
        opts.enhancement = enhancement_overrides[idx].clone();
        jobs.push((name.clone(), out_path, opts));
    }

    // Fail-fast validation before opening any output file (also warms Rayleigh LUT cache).
    for (name, _, opts) in &jobs {
        scene.validate(name, opts)?;
    }

    let t0 = Instant::now();
    let mut last_store_stats = None;
    for (name, out_path, opts) in &jobs {
        let r = scene.render(name, out_path, opts)?;
        let file_bytes = std::fs::metadata(&r.output_path)
            .map(|m| m.len())
            .unwrap_or(0);
        let rayleigh_label = if r.stats.used_analytic_rayleigh {
            "analytic"
        } else if scene
            .registry()
            .resolve_for_dataset(&r.composite, scene.dataset())
            .map(|c| !c.rayleigh_bands().is_empty())
            .unwrap_or(false)
        {
            "lut"
        } else {
            "none"
        };
        println!(
            "Rendered {:<26} -> {} | {}x{} | bigtiff={} | cog={} | overviews={} | stream={} | rayleigh={} | sharpen={} | size={:.2} MB | tiles={} | elapsed={:.2?}",
            r.composite,
            r.output_path.display(),
            r.width,
            r.height,
            r.is_bigtiff,
            opts.cog,
            r.overview_count,
            r.stats.used_native_streaming,
            rayleigh_label,
            r.stats.sharpened,
            (file_bytes as f64) / (1024.0 * 1024.0),
            r.stats.tiles_written,
            r.elapsed
        );
        last_store_stats = Some(r.store_stats);
    }
    if let Some(stats) = last_store_stats {
        println!(
            "Batch done ({} composite(s)) in {:.2?} | store={:?}",
            jobs.len(),
            t0.elapsed(),
            stats
        );
    }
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
    for entry in trimmed.split(',') {
        let entry = entry.trim();
        let (comp, preset) = entry.split_once('=').ok_or_else(|| {
            format!("invalid --enhancement entry '{entry}' (expected 'composite=preset')")
        })?;
        let comp = comp.trim();
        let preset = preset.trim();
        if comp.is_empty() || preset.is_empty() {
            return Err(format!(
                "invalid --enhancement entry '{entry}' (both composite and preset must be non-empty)"
            )
            .into());
        }
        let idx = composite_names
            .iter()
            .position(|c| c == comp)
            .ok_or_else(|| {
                format!(
                    "--enhancement references composite '{comp}', which is not in --composites"
                )
            })?;
        if out[idx].is_some() {
            return Err(format!("duplicate --enhancement entry for composite '{comp}'").into());
        }
        out[idx] = Some(preset.to_string());
    }
    Ok(out)
}

fn parse_memory_limit_bytes(s: &str) -> Result<usize, Box<dyn std::error::Error>> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Err("empty --memory-limit value".into());
    }
    let upper = trimmed.to_ascii_uppercase();
    let (num_str, mult): (&str, usize) =
        if let Some(n) = upper.strip_suffix("GIB").or_else(|| upper.strip_suffix('G')) {
            (n, 1024 * 1024 * 1024)
        } else if let Some(n) = upper.strip_suffix("MIB").or_else(|| upper.strip_suffix('M')) {
            (n, 1024 * 1024)
        } else if let Some(n) = upper.strip_suffix("KIB").or_else(|| upper.strip_suffix('K')) {
            (n, 1024)
        } else if let Some(n) = upper.strip_suffix('B') {
            (n, 1)
        } else {
            // Bare integer interpreted as MiB for backwards compatibility.
            (upper.as_str(), 1024 * 1024)
        };
    let value: usize = num_str.trim().parse()?;
    Ok(value.saturating_mul(mult))
}
