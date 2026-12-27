use std::path::PathBuf;
use std::time::Instant;

use clap::Args;
use composat::store::parse_memory_limit_bytes;
use composat::writer::BIGTIFF_AUTO_THRESHOLD_BYTES;
use composat::{
    BandStoreMode, BigTiffMode, CalibMode, Compression, OutputFormat, PixelFormatMode,
    RayleighMode, RenderOptions, ResampleMethod, Scene, TiffLayout,
};

use super::{AreaArgs, CliResult};

#[derive(Args)]
pub struct RenderArgs {
    /// Path to a directory containing satellite dataset files (HSD, GOES ABI, or Meteosat-12 FCI).
    #[arg(short, long)]
    pub input: PathBuf,
    /// Comma-separated composite names or AHI band codes (e.g. dust or B07,B13).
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
    /// Output block layout (`tiled` or `stripped`; defaults to `tiled`, or `stripped` when `--streaming` is set; PNG always normalizes to `stripped`, NetCDF aligns HDF5 chunk shape to the layout).
    #[arg(long)]
    pub layout: Option<TiffLayout>,
    /// Use zero-temp-file sequential streaming for native GEOS HSD (implies `--layout stripped`).
    #[arg(long, default_value_t = false)]
    pub streaming: bool,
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

    if args.streaming {
        if args.cog {
            return Err("--streaming cannot be combined with --cog (COG requires tiled layout)".into());
        }
        if args.memory_limit.is_some() || args.cache_dir.is_some() {
            return Err("--streaming cannot be combined with --memory-limit or --cache-dir".into());
        }
        if args.layout.is_some_and(TiffLayout::is_tiled) {
            return Err("--streaming requires stripped layout (cannot combine with --layout tiled)".into());
        }
    }
    let layout = match args.layout {
        Some(l) => l.with_block_size(args.tile_size)?,
        None if args.streaming => TiffLayout::stripped(args.tile_size)?,
        None => TiffLayout::tiled(args.tile_size)?,
    };

    let memory_bytes = args
        .memory_limit
        .as_deref()
        .map(parse_memory_limit_bytes)
        .transpose()?;
    let mode_name = if args.streaming {
        "streaming"
    } else if memory_bytes.is_some() {
        "memory"
    } else {
        "auto"
    };
    let store_mode = BandStoreMode::parse_with_options(mode_name, memory_bytes, args.cache_dir)?;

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

    let single_output = args.output;
    let out_dir_path = if single_output.is_none() {
        let dir = args.out_dir.unwrap_or_else(|| PathBuf::from("."));
        std::fs::create_dir_all(&dir)?;
        Some(dir)
    } else {
        None
    };

    let job_format = match args.output_format {
        Some(fmt) => fmt,
        None => match single_output.as_deref() {
            Some(p) => OutputFormat::from_path(p)?,
            None => OutputFormat::GeoTiff,
        },
    };

    let base_options = RenderOptions {
        target_area: None,
        enhancement: None,
        native_resolution_m: args.resolution,
        output_format: Some(job_format),
        layout,
        compression: args.compression,
        format: args.format.with_nodata(args.nodata),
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
                out_dir_path
                    .as_ref()
                    .unwrap()
                    .join(format!("{name}.{}", job_format.extension()))
            }
        } else {
            out_dir_path
                .as_ref()
                .unwrap()
                .join(format!("{name}.{}", job_format.extension()))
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
    for (name, out_path, opts) in &jobs {
        let r = scene.render(name, out_path, opts)?;
        let rayleigh_label = if r.used_analytic_rayleigh {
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
            "Rendered {:<26} -> {} | fmt={} | pix={} | {}x{} | bigtiff={} | cog={} | overviews={} | stream={} | rayleigh={} | sharpen={} | size={:.2} MB | tiles={} | elapsed={:.2?}",
            r.composite,
            r.output_path.display(),
            r.output_format,
            r.pixel_format,
            r.width,
            r.height,
            r.is_bigtiff,
            opts.cog,
            r.overview_count,
            r.used_native_streaming,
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

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct Wrapper {
        #[command(flatten)]
        args: RenderArgs,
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
}
