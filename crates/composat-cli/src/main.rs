use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use clap::{Parser, Subcommand, ValueEnum};
use composat::band::CalibrationTarget;
use composat::geo::{
    compute_tile_angles, pixel_angles, solar_position_from_mjd, Proj4Projection, Projection,
    DEFAULT_ANGLE_COARSE_STEP,
};
use composat::reader::abi::is_abi_file;
use composat::reader::fci::is_fci_file;
use composat::reader::hsd::{
    is_hsd_dir, mjd_to_utc_string, read_hsd_header_from_path, BandCalibrationHeader, HsdDataset,
};
use composat::reader::BandAccessPattern;
use composat::resample::{BandResampler, ResampleScratch, TileRect};
use composat::store::{BandStore, DEFAULT_LRU_BUDGET_BYTES};
use composat::writer::BIGTIFF_AUTO_THRESHOLD_BYTES;
use composat::{
    AreaDefinition, BandKey, BandStoreMode, BigTiffMode, CalibMode, Compression, CrsDescriptor,
    PixelFormat, RayleighMode, RecipeRegistry, RenderOptions, ResampleMethod, SatelliteDataset,
    Scene, SensorKind, TiffLayout,
};

#[derive(Parser)]
#[command(name = "composat", version, about = "Low-memory geostationary satellite imagery processor in pure Rust (Himawari AHI HSD, GOES ABI NetCDF-4, Meteosat-12 FCI NetCDF-4)")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Inspect a satellite dataset file or directory (HSD, GOES ABI, or Meteosat-12 FCI NetCDF-4).
    Inspect {
        /// Path to an HSD/ABI/FCI file or directory.
        #[arg(short, long)]
        input: PathBuf,
    },
    /// Stream or randomly read and calibrate one band to verify integrity and performance.
    VerifyRead {
        /// Path to a directory (or file) containing satellite dataset files.
        #[arg(short, long)]
        input: PathBuf,
        /// Band identifier (e.g. B01, B03, B13, C02, C13, vis_06, ir_105).
        #[arg(short, long)]
        band: BandKey,
        /// BandStore access mode.
        #[arg(long, value_enum, default_value_t = ReadMode::Auto)]
        mode: ReadMode,
        /// Rows per strip/window.
        #[arg(long, default_value_t = 256)]
        strip_rows: usize,
        /// Memory budget (MiB) used by memory mode or LRU budget in spill/chunk-cached mode.
        #[arg(long, default_value_t = 512)]
        memory_limit_mb: usize,
        /// Optional temporary directory for spill files.
        #[arg(long)]
        cache_dir: Option<PathBuf>,
        /// Repeat a full row-window pass twice in spill/memory mode to confirm zero re-decompression.
        #[arg(long, default_value_t = false)]
        repeat: bool,
    },
    /// Verify GEOS projection, observation angles, and tiled resampling on a satellite dataset.
    VerifyGeo {
        /// Path to a directory containing satellite dataset files (HSD, GOES ABI, or Meteosat-12 FCI).
        #[arg(short, long)]
        input: PathBuf,
        /// Band identifier (e.g. B01, B03, B13).
        #[arg(short, long, default_value = "B13")]
        band: BandKey,
        /// Optional target PROJ4 string or EPSG code (e.g. EPSG:4326, EPSG:3857, or +proj=lcc ...).
        #[arg(long, allow_hyphen_values = true)]
        proj: Option<String>,
        /// Optional target extent as `min_x,min_y,max_x,max_y`.
        #[arg(long, allow_hyphen_values = true)]
        extent: Option<String>,
        /// Optional geographic bounding box as `lon_min,lat_min,lon_max,lat_max` (WGS84 degrees).
        #[arg(long, allow_hyphen_values = true)]
        bbox: Option<String>,
        /// Optional target raster size as `WxH`.
        #[arg(long)]
        size: Option<String>,
        /// Resampling kernel.
        #[arg(long, value_enum, default_value_t = CliResampleMethod::Bilinear)]
        method: CliResampleMethod,
    },
    /// List all built-in and optional custom recipe composites.
    ListComposites {
        /// Sensor family whose built-in composites should be listed (ahi, abi, fci, agri).
        #[arg(long, default_value = "ahi")]
        sensor: SensorKind,
        /// Optional external TOML/YAML recipe override file.
        #[arg(long)]
        recipe: Option<PathBuf>,
    },
    /// List all built-in and optional custom enhancement presets.
    ListEnhancements {
        /// Optional external TOML/YAML recipe file defining additional enhancements.
        #[arg(long)]
        recipe: Option<PathBuf>,
    },
    /// Render one or more meteorological RGB composites to streaming GeoTIFF(s).
    Render {
        /// Path to a directory containing satellite dataset files (HSD, GOES ABI, or Meteosat-12 FCI).
        #[arg(short, long)]
        input: PathBuf,
        /// Comma-separated composite names or AHI band codes (e.g. dust or B07,B13).
        #[arg(short, long)]
        composites: String,
        /// Output GeoTIFF path (valid when rendering a single composite).
        #[arg(short, long)]
        output: Option<PathBuf>,
        /// Output directory (names files `<out_dir>/<composite>.tif`).
        #[arg(long)]
        out_dir: Option<PathBuf>,
        /// Optional target PROJ4 string or EPSG code (e.g. EPSG:4326, EPSG:3857, or +proj=lcc ...).
        #[arg(long, allow_hyphen_values = true)]
        proj: Option<String>,
        /// Optional target extent as `min_x,min_y,max_x,max_y`.
        #[arg(long, allow_hyphen_values = true)]
        extent: Option<String>,
        /// Optional geographic bounding box as `lon_min,lat_min,lon_max,lat_max` (WGS84 degrees).
        #[arg(long, allow_hyphen_values = true)]
        bbox: Option<String>,
        /// Optional target raster size as `WxH`.
        #[arg(long)]
        size: Option<String>,
        /// Output GeoTIFF block layout (defaults to `tiled`, or `stripped` when `--streaming` is set).
        #[arg(long, value_enum)]
        layout: Option<CliTiffLayout>,
        /// Use zero-temp-file sequential streaming for native GEOS HSD (implies `--layout stripped`).
        #[arg(long, default_value_t = false)]
        streaming: bool,
        /// Tile edge size (multiple of 16) or strip height in rows.
        #[arg(long, default_value_t = 512)]
        tile_size: usize,
        /// GeoTIFF compression codec (pure Rust).
        #[arg(long, value_enum, default_value_t = CliCompression::Deflate)]
        compression: CliCompression,
        /// Output pixel format (`gray8` and `float32` require single-band recipes or band codes like `B13`).
        #[arg(long, value_enum, default_value_t = CliPixelFormat::Rgba8)]
        format: CliPixelFormat,
        /// NoData value written in `rgb8` and `gray8` modes (`GDAL_NODATA`).
        #[arg(long, default_value_t = 0)]
        nodata: u8,
        /// Resampling kernel.
        #[arg(long, value_enum, default_value_t = CliResampleMethod::Bilinear)]
        method: CliResampleMethod,
        /// Memory budget (e.g. `512`, `512M`, `1G`) for `MemoryBounded` BandStore caching.
        #[arg(long)]
        memory_limit: Option<String>,
        /// Optional directory for temporary spill files.
        #[arg(long)]
        cache_dir: Option<PathBuf>,
        /// Optional directory containing precomputed `.rlut` Rayleigh lookup tables.
        #[arg(long)]
        lut_dir: Option<PathBuf>,
        /// Optional RGB8/RGBA8 geographic TIFF/GeoTIFF background for day/night composites (e.g. Black Marble).
        #[arg(long)]
        night_background: Option<PathBuf>,
        /// Fallback policy when `.rlut` Rayleigh lookup tables are missing.
        #[arg(long, value_enum, default_value_t = CliRayleighFallback::None)]
        rayleigh_fallback: CliRayleighFallback,
        /// Override target resolution in meters for all outputs (default: each composite's finest band resolution).
        #[arg(long)]
        resolution: Option<u32>,
        /// Disable 500 m RatioSharpenedRGB sharpening for `true_color`.
        #[arg(long, default_value_t = false)]
        no_sharpen: bool,
        /// Override visual enhancement preset (e.g. `crefl_true_color` or `true_color=crefl_true_color,ir_105=ir_clouds_spectral`).
        #[arg(long)]
        enhancement: Option<String>,
        /// Write Cloud Optimized GeoTIFF (2x2 overviews + IFDs-before-data layout; requires tiled layout).
        #[arg(long, default_value_t = false)]
        cog: bool,
        /// Optional external TOML/YAML recipe override file.
        #[arg(long)]
        recipe: Option<PathBuf>,
        /// Worker threads (`0` = auto).
        #[arg(long, default_value_t = 0)]
        threads: usize,
    },
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum CliRayleighFallback {
    None,
    Analytic,
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum CliResampleMethod {
    Nearest,
    Bilinear,
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum CliTiffLayout {
    Tiled,
    Stripped,
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum CliCompression {
    Deflate,
    Zstd,
    Lzw,
    None,
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum CliPixelFormat {
    Rgba8,
    Rgb8,
    Gray8,
    Float32,
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum ReadMode {
    Auto,
    Streaming,
    Spill,
    Memory,
    ChunkCached,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .init();

    let cli = Cli::parse();
    match cli.command {
        Commands::Inspect { input } => cmd_inspect(&input)?,
        Commands::VerifyRead {
            input,
            band,
            mode,
            strip_rows,
            memory_limit_mb,
            cache_dir,
            repeat,
        } => cmd_verify_read(
            &input,
            band,
            mode,
            strip_rows,
            memory_limit_mb,
            cache_dir,
            repeat,
        )?,
        Commands::VerifyGeo {
            input,
            band,
            proj,
            extent,
            bbox,
            size,
            method,
        } => cmd_verify_geo(&input, band, proj, extent, bbox, size, method)?,
        Commands::ListComposites { sensor, recipe } => cmd_list_composites(sensor, recipe)?,
        Commands::ListEnhancements { recipe } => cmd_list_enhancements(recipe)?,
        Commands::Render {
            input,
            composites,
            output,
            out_dir,
            proj,
            extent,
            bbox,
            size,
            layout,
            streaming,
            tile_size,
            compression,
            format,
            nodata,
            method,
            memory_limit,
            cache_dir,
            lut_dir,
            night_background,
            rayleigh_fallback,
            resolution,
            no_sharpen,
            enhancement,
            cog,
            recipe,
            threads,
        } => cmd_render(
            &input,
            &composites,
            output,
            out_dir,
            proj,
            extent,
            bbox,
            size,
            layout,
            streaming,
            tile_size,
            compression,
            format,
            nodata,
            method,
            memory_limit,
            cache_dir,
            lut_dir,
            night_background,
            rayleigh_fallback,
            resolution,
            no_sharpen,
            enhancement,
            cog,
            recipe,
            threads,
        )?,
    }
    Ok(())
}

fn cmd_inspect(input: &PathBuf) -> Result<(), Box<dyn std::error::Error>> {
    if input.is_file() && !is_abi_file(input) && !is_fci_file(input) {
        let hdr = read_hsd_header_from_path(input)?;
        println!("File: {}", input.display());
        println!(
            "Satellite: {} | Area: {} | Timeline: {:04}",
            hdr.basic.satellite_name, hdr.basic.observation_area, hdr.basic.observation_timeline
        );
        println!(
            "Obs UTC: {} -> {}",
            mjd_to_utc_string(hdr.basic.observation_start_time_mjd),
            mjd_to_utc_string(hdr.basic.observation_end_time_mjd)
        );
        println!(
            "Format: {} | ByteOrder: {:?} | HeaderLen: {} | DataLen: {}",
            hdr.basic.file_format_version,
            hdr.basic.byte_order,
            hdr.basic.total_header_length,
            hdr.basic.total_data_length
        );
        println!(
            "Band: {:?} ({:.4} um) | ValidBits: {} | Dims: {}x{} | Seg: {}/{} (first line {})",
            hdr.band_id(),
            hdr.calib.central_wavelength_um,
            hdr.calib.valid_bits_per_pixel,
            hdr.data.num_cols,
            hdr.data.num_lines,
            hdr.segment.segment_seq_no,
            hdr.segment.total_segments,
            hdr.segment.first_line_no
        );
        println!(
            "Proj: sub_lon={:.4} cfac={} lfac={} coff={:.2} loff={:.2} r_s={:.3} r_eq={:.3} r_pol={:.3}",
            hdr.proj.sub_lon,
            hdr.proj.cfac,
            hdr.proj.lfac,
            hdr.proj.coff,
            hdr.proj.loff,
            hdr.proj.distance_from_earth_center,
            hdr.proj.earth_equatorial_radius,
            hdr.proj.earth_polar_radius
        );
        println!(
            "Calib: gain={:.8} offset={:.8} err={} outside={}",
            hdr.calib.gain,
            hdr.calib.offset,
            hdr.calib.error_pixel_count,
            hdr.calib.outside_scan_count
        );
        return Ok(());
    }

    if input.is_dir() && is_hsd_dir(input) {
        let ds = HsdDataset::from_dir(input)?;
        let Some(first) = ds.first_header() else {
            println!("No HSD files found in {}", input.display());
            return Ok(());
        };

        println!("Dataset: {}", input.display());
        println!(
            "Satellite: {} | Area: {} | Timeline: {:04}",
            first.basic.satellite_name, first.basic.observation_area, first.basic.observation_timeline
        );
        println!(
            "Obs UTC: {} -> {}",
            mjd_to_utc_string(first.basic.observation_start_time_mjd),
            mjd_to_utc_string(first.basic.observation_end_time_mjd)
        );
        println!(
            "Sub-satellite lon: {:.4} deg | r_s: {:.3} km | r_eq: {:.3} km | r_pol: {:.3} km | ByteOrder: {:?}",
            first.proj.sub_lon,
            first.proj.distance_from_earth_center,
            first.proj.earth_equatorial_radius,
            first.proj.earth_polar_radius,
            first.basic.byte_order
        );
        println!();
        println!(
            "{:<5} {:>8} {:>6} {:>12} {:>7} {:>6} {:>14} {:>14}",
            "Band", "Wave(um)", "Res(m)", "Size(WxH)", "Segs", "Bits", "Gain", "Offset"
        );
        println!("{}", "-".repeat(80));
        for (&band, segs) in ds.bands() {
            let h = segs.first_header();
            let seg_str = format!("{}/{}", segs.segments().len(), segs.expected_segments());
            let status = if segs.is_complete() { "" } else { "!" };
            println!(
                "{:<5} {:>8.4} {:>6} {:>12} {:>6}{} {:>6} {:>14.6e} {:>14.6e}",
                band.code(),
                h.calib.central_wavelength_um,
                band.nominal_resolution_m(),
                format!("{}x{}", segs.width(), segs.height()),
                seg_str,
                status,
                h.calib.valid_bits_per_pixel,
                h.calib.gain,
                h.calib.offset,
            );
            if let BandCalibrationHeader::Vnir(v) = &h.calib.band_specific {
                tracing::debug!("{band} rad_to_albedo={}", v.rad_to_albedo);
            }
        }
        return Ok(());
    }

    let scene = Scene::open(input)?;
    let ds = scene.dataset();
    let sat = ds.satellite_position();
    let bands = ds.available_bands();
    let sweep = bands
        .first()
        .and_then(|b| ds.band_meta(b).ok())
        .and_then(|m| m.area.projection().as_geos())
        .map(|g| g.sweep().as_char())
        .unwrap_or('?');

    println!("Dataset: {}", input.display());
    println!(
        "Sensor: {} | Platform: {} | Access: {:?}",
        ds.sensor(),
        ds.platform(),
        ds.access_pattern()
    );
    println!("Obs UTC (mid): {}", mjd_to_utc_string(ds.obs_time_midpoint_mjd()));
    println!(
        "Sub-satellite lon: {:.4} deg | r_s: {:.3} km | r_eq: {:.3} km | r_pol: {:.3} km | sweep={}",
        sat.lon_deg, sat.r_s_km, sat.r_eq_km, sat.r_pol_km, sweep
    );
    println!();
    println!(
        "{:<10} {:>8} {:>6} {:>14}  {}",
        "Band", "Wave(um)", "Res(m)", "Size(WxH)", "Quantity"
    );
    println!("{}", "-".repeat(70));
    for b in &bands {
        if let Ok(m) = ds.band_meta(b) {
            println!(
                "{:<10} {:>8.4} {:>6} {:>14}  {}",
                m.key.as_str(),
                m.central_wavelength_um,
                m.nominal_resolution_m,
                format!("{}x{}", m.area.width(), m.area.height()),
                m.quantity
            );
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_verify_read(
    input: &PathBuf,
    band: BandKey,
    mode: ReadMode,
    strip_rows: usize,
    memory_limit_mb: usize,
    cache_dir: Option<PathBuf>,
    repeat: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let t0 = Instant::now();
    let ds: Arc<dyn SatelliteDataset> = Scene::open(input)?.dataset_arc();
    let meta = ds.band_meta(&band)?.clone();
    let width = meta.area.width();
    let height = meta.area.height();

    let budget_bytes = memory_limit_mb.saturating_mul(1024 * 1024);
    let effective_budget = if budget_bytes == 0 {
        DEFAULT_LRU_BUDGET_BYTES
    } else {
        budget_bytes
    };
    let effective_mode = match mode {
        ReadMode::Auto => match ds.access_pattern() {
            BandAccessPattern::SequentialSegments => ReadMode::Streaming,
            BandAccessPattern::RandomChunks => ReadMode::ChunkCached,
        },
        other => other,
    };
    let store_mode = match effective_mode {
        ReadMode::Auto => unreachable!(),
        ReadMode::Streaming => BandStoreMode::NativeStreaming,
        ReadMode::Spill => BandStoreMode::SpillBacked {
            cache_dir,
            lru_budget_bytes: effective_budget,
        },
        ReadMode::Memory => BandStoreMode::MemoryBounded {
            max_memory_bytes: budget_bytes,
            spill_dir: cache_dir,
        },
        ReadMode::ChunkCached => BandStoreMode::ChunkCached {
            lru_budget_bytes: effective_budget,
        },
    };

    let store = BandStore::new(ds, store_mode);
    let band_src = store.open_band(&band)?;
    let lut = band_src.build_calibrator(CalibMode::Nominal, CalibrationTarget::Physical)?;
    let passes = if repeat && !matches!(effective_mode, ReadMode::Streaming) {
        2
    } else {
        1
    };

    let mut total_pixels = 0u64;
    let mut valid_pixels = 0u64;
    let mut nan_pixels = 0u64;
    let mut min_val = f64::INFINITY;
    let mut max_val = f64::NEG_INFINITY;
    let mut sum_val = 0.0f64;

    let mut phys_buf = vec![0.0f32; width * strip_rows];
    let mut raw_buf = Vec::new();

    for pass in 0..passes {
        total_pixels = 0;
        valid_pixels = 0;
        nan_pixels = 0;
        min_val = f64::INFINITY;
        max_val = f64::NEG_INFINITY;
        sum_val = 0.0f64;

        let tp = Instant::now();
        match effective_mode {
            ReadMode::Auto => unreachable!(),
            ReadMode::Streaming => {
                let mut stream = store.stream_rows(&band, strip_rows)?;
                while let Some(strip) = stream.next_strip()? {
                    let n = strip.counts.len();
                    phys_buf.resize(n, 0.0);
                    lut.calibrate_slice(strip.counts, &mut phys_buf[..n]);
                    accumulate_stats(
                        &phys_buf[..n],
                        &mut total_pixels,
                        &mut valid_pixels,
                        &mut nan_pixels,
                        &mut min_val,
                        &mut max_val,
                        &mut sum_val,
                    );
                }
            }
            ReadMode::Spill | ReadMode::Memory | ReadMode::ChunkCached => {
                let mut y = 0usize;
                while y < height {
                    let rows = (height - y).min(strip_rows);
                    let n = width * rows;
                    raw_buf.resize(n, 0);
                    store.read_row_range(&band, y, rows, &mut raw_buf[..n])?;
                    phys_buf.resize(n, 0.0);
                    lut.calibrate_slice(&raw_buf[..n], &mut phys_buf[..n]);
                    accumulate_stats(
                        &phys_buf[..n],
                        &mut total_pixels,
                        &mut valid_pixels,
                        &mut nan_pixels,
                        &mut min_val,
                        &mut max_val,
                        &mut sum_val,
                    );
                    y += rows;
                }
            }
        }
        let stats = store.stats();
        let mean = if valid_pixels > 0 {
            sum_val / (valid_pixels as f64)
        } else {
            f64::NAN
        };
        println!(
            "Pass {} ({:?}): band={} dims={}x{} unit={} total={} valid={} nan={} min={:.4} max={:.4} mean={:.4} elapsed={:.2?} stats={:?}",
            pass + 1,
            effective_mode,
            band,
            width,
            height,
            meta.quantity.unit(),
            total_pixels,
            valid_pixels,
            nan_pixels,
            min_val,
            max_val,
            mean,
            tp.elapsed(),
            stats
        );
    }

    let _ = (total_pixels, valid_pixels, nan_pixels, min_val, max_val, sum_val);
    println!("Total elapsed: {:.2?}", t0.elapsed());
    Ok(())
}

fn parse_extent(s: &str) -> Result<[f64; 4], Box<dyn std::error::Error>> {
    let parts: Vec<f64> = s
        .split(',')
        .map(|p| p.trim().parse::<f64>())
        .collect::<Result<Vec<_>, _>>()?;
    if parts.len() != 4 {
        return Err(format!("invalid --extent '{s}': expected min_x,min_y,max_x,max_y").into());
    }
    Ok([parts[0], parts[1], parts[2], parts[3]])
}

fn parse_size(s: &str) -> Result<(usize, usize), Box<dyn std::error::Error>> {
    let lower = s.trim().to_ascii_lowercase();
    let (w, h) = lower
        .split_once('x')
        .ok_or_else(|| format!("invalid --size '{s}': expected WxH"))?;
    Ok((w.trim().parse()?, h.trim().parse()?))
}

fn resolve_target_area_for_resolution(
    proj: Option<&str>,
    extent: Option<&str>,
    bbox: Option<&str>,
    size: Option<&str>,
    resolution: Option<u32>,
    default_resolution_m: u32,
) -> Result<Option<AreaDefinition>, Box<dyn std::error::Error>> {
    if bbox.is_some() && extent.is_some() {
        return Err("cannot specify both --bbox and --extent".into());
    }
    if let Some(bbox_str) = bbox {
        let proj_spec = proj.unwrap_or("EPSG:4326");
        let bbox_deg = parse_extent(bbox_str)
            .map_err(|_| format!("invalid --bbox '{bbox_str}': expected lon_min,lat_min,lon_max,lat_max"))?;
        let area = if let Some(sz) = size {
            let (dw, dh) = parse_size(sz)?;
            AreaDefinition::from_lonlat_bbox("cli_target", proj_spec, bbox_deg, dw, dh)?
        } else {
            let res_m = resolution.unwrap_or(default_resolution_m) as f64;
            AreaDefinition::from_lonlat_bbox_resolution("cli_target", proj_spec, bbox_deg, res_m)?
        };
        return Ok(Some(area));
    }

    if let Some(spec) = proj {
        let ext = match extent {
            Some(e) => parse_extent(e)?,
            None => [100.0, 10.0, 145.0, 45.0],
        };
        let (dw, dh) = if let Some(sz) = size {
            parse_size(sz)?
        } else if resolution.is_some() || extent.is_some() {
            let res_m = resolution.unwrap_or(default_resolution_m) as f64;
            let p = Proj4Projection::from_proj4(spec)?;
            let step = match p.crs_descriptor() {
                CrsDescriptor::GeographicWgs84
                | CrsDescriptor::Proj4 {
                    is_geographic: true,
                    ..
                } => res_m / 111_320.0,
                _ => res_m,
            };
            let w = ((ext[2] - ext[0]) / step).round().max(1.0) as usize;
            let h = ((ext[3] - ext[1]) / step).round().max(1.0) as usize;
            (w, h)
        } else {
            (1000, 1000)
        };
        return Ok(Some(AreaDefinition::from_proj4("cli_target", spec, dw, dh, ext)?));
    }

    Ok(None)
}

fn cmd_verify_geo(
    input: &PathBuf,
    band: BandKey,
    proj: Option<String>,
    extent: Option<String>,
    bbox: Option<String>,
    size: Option<String>,
    method: CliResampleMethod,
) -> Result<(), Box<dyn std::error::Error>> {
    let ds: Arc<dyn SatelliteDataset> = Scene::open(input)?.dataset_arc();
    ds.ensure_band_complete(&band)?;
    let meta = ds.band_meta(&band)?.clone();

    println!("=== Native GEOS AreaDefinitions ===");
    for b in ds.available_bands() {
        if let Ok(m) = ds.band_meta(&b) {
            if ds.ensure_band_complete(&b).is_ok() {
                let area = &m.area;
                let e = area.extent();
                println!(
                    "  {:<8} {:>5}x{:<5} extent=[{:.3}, {:.3}, {:.3}, {:.3}] px=({:.3}, {:.3}) m",
                    b.as_str(),
                    area.width(),
                    area.height(),
                    e[0],
                    e[1],
                    e[2],
                    e[3],
                    area.pixel_size_x(),
                    area.pixel_size_y()
                );
            }
        }
    }

    let native_area = meta.area.clone();
    let geos = native_area
        .projection()
        .as_geos()
        .ok_or("expected GEOS native projection")?
        .clone();
    let w = native_area.width();
    let h = native_area.height();

    let corner_none = native_area.pixel_to_lonlat(0.0, 0.0).is_none();
    let mut max_px_err = 0.0f64;
    let step = (w / 60).max(1);
    for l in (0..h).step_by(step) {
        for c in (0..w).step_by(step) {
            if let Some((lon, lat)) = geos.pixel_to_lonlat(c as f64, l as f64) {
                if let Some((c2, l2)) = geos.lonlat_to_pixel(lon, lat) {
                    max_px_err = max_px_err.max((c as f64 - c2).hypot(l as f64 - l2));
                }
            }
        }
    }
    println!();
    println!(
        "=== GEOS Sanity Check (sweep={}) ===\n  Space mask at (0,0): {corner_none} | Max round-trip err: {max_px_err:.3e} px",
        geos.sweep().as_char()
    );

    let sat = ds.satellite_position();
    let cities = [
        ("Sub-satellite", sat.lon_deg, 0.0),
        ("Tokyo", 139.69, 35.69),
        ("Beijing", 116.40, 39.90),
        ("Sydney", 151.21, -33.87),
        ("Samoa", -171.76, -13.83),
        ("New York", -74.01, 40.71),
        ("Bogota", -74.07, 4.71),
        ("Mexico City", -99.13, 19.43),
        ("Buenos Aires", -58.38, -34.60),
        ("London", -0.12, 51.51),
        ("Paris", 2.35, 48.86),
        ("Cairo", 31.24, 30.04),
        ("Lagos", 3.38, 6.52),
        ("Cape Town", 18.42, -33.92),
    ];
    for (name, lon, lat) in cities {
        if let Some((col, line)) = native_area.lonlat_to_pixel(lon, lat) {
            let (lon2, lat2) = native_area.pixel_to_lonlat(col, line).unwrap();
            let err = (lon - lon2).hypot(lat - lat2);
            println!(
                "  {name:<14} ({lon:>7.2}, {lat:>6.2}) -> px=({col:>8.2}, {line:>8.2}) err={err:.3e} deg"
            );
        }
    }

    // Compare coarse-grid vs exact per-pixel angles on interior & limb 512x512 tiles.
    let mjd = ds.obs_time_midpoint_mjd();
    let sun = solar_position_from_mjd(mjd);
    println!();
    println!(
        "=== Observation Angles (UTC {}) ===",
        mjd_to_utc_string(mjd)
    );
    println!(
        "  sub_solar_lon={:.3} deg | decl={:.3} deg | sat_lon={:.3} deg",
        sun.sub_solar_lon_deg, sun.declination_deg, sat.lon_deg
    );
    let tw = 512.min(w);
    let th = 512.min(h);
    let test_tiles = [
        ("interior", TileRect::new(w / 4, h / 4, tw, th)),
        ("limb", TileRect::new(w / 50, h / 2 - th / 2, tw, th)),
    ];
    for (label, tile) in test_tiles {
        let t0 = Instant::now();
        let coarse = compute_tile_angles(&native_area, tile, sun, sat, DEFAULT_ANGLE_COARSE_STEP);
        let dt_coarse = t0.elapsed();
        let t1 = Instant::now();
        let mut max_sunz = 0.0f64;
        let mut max_satz = 0.0f64;
        let mut max_azi = 0.0f64;
        for ly in 0..tile.height {
            for lx in 0..tile.width {
                let idx = ly * tile.width + lx;
                if let Some((lon, lat)) =
                    native_area.pixel_to_lonlat((tile.x + lx) as f64, (tile.y + ly) as f64)
                {
                    let a = pixel_angles(lon, lat, sun, sat);
                    max_sunz =
                        max_sunz.max((coarse.sun_zenith[idx] as f64 - a.sun_zenith).abs());
                    max_satz =
                        max_satz.max((coarse.sat_zenith[idx] as f64 - a.sat_zenith).abs());
                    max_azi = max_azi
                        .max((coarse.relative_azimuth[idx] as f64 - a.relative_azimuth).abs());
                }
            }
        }
        let dt_exact = t1.elapsed();
        println!(
            "  tile={label:<8} max_err(sunz/satz/azi)=({max_sunz:.4}, {max_satz:.4}, {max_azi:.4}) deg | coarse={dt_coarse:.2?} vs exact={dt_exact:.2?}"
        );
    }

    // Build target AreaDefinition for tiled resampling.
    let target_area = match resolve_target_area_for_resolution(
        proj.as_deref(),
        extent.as_deref(),
        bbox.as_deref(),
        size.as_deref(),
        None,
        meta.nominal_resolution_m,
    )? {
        Some(area) => area,
        None => {
            let b01 = BandKey::new("B01");
            if let Ok(m) = ds.band_meta(&b01) {
                if ds.ensure_band_complete(&b01).is_ok() {
                    m.area.clone()
                } else {
                    native_area.clone()
                }
            } else {
                native_area.clone()
            }
        }
    };

    let kernel = match method {
        CliResampleMethod::Nearest => ResampleMethod::Nearest,
        CliResampleMethod::Bilinear => ResampleMethod::Bilinear,
    };

    let store = BandStore::new(ds, BandStoreMode::Auto);
    let resampler = BandResampler::new(&store, &band, CalibMode::Nominal)?;
    let strategy = resampler.strategy_for(&target_area);

    println!();
    println!(
        "=== Resampling {band} -> {} ({}x{}) | strategy={strategy:?} | method={kernel:?} ===",
        target_area.name(),
        target_area.width(),
        target_area.height()
    );

    let tp = Instant::now();
    let tile_size = 512usize;
    let mut scratch = ResampleScratch::new();
    let mut tile_buf = Vec::new();
    let mut total_pixels = 0u64;
    let mut valid_pixels = 0u64;
    let mut nan_pixels = 0u64;
    let mut min_val = f64::INFINITY;
    let mut max_val = f64::NEG_INFINITY;
    let mut sum_val = 0.0f64;

    let mut y = 0usize;
    while y < target_area.height() {
        let th = (target_area.height() - y).min(tile_size);
        let mut x = 0usize;
        while x < target_area.width() {
            let tw = (target_area.width() - x).min(tile_size);
            let tile = TileRect::new(x, y, tw, th);
            tile_buf.resize(tile.pixel_count(), 0.0);
            resampler.resample_tile(&target_area, tile, kernel, &mut scratch, &mut tile_buf)?;
            accumulate_stats(
                &tile_buf,
                &mut total_pixels,
                &mut valid_pixels,
                &mut nan_pixels,
                &mut min_val,
                &mut max_val,
                &mut sum_val,
            );
            x += tw;
        }
        y += th;
    }

    let mean = if valid_pixels > 0 {
        sum_val / (valid_pixels as f64)
    } else {
        f64::NAN
    };
    println!(
        "  total={total_pixels} valid={valid_pixels} nan={nan_pixels} min={min_val:.4} max={max_val:.4} mean={mean:.4} {} | elapsed={:.2?} | stats={:?}",
        meta.quantity.unit(),
        tp.elapsed(),
        store.stats()
    );
    Ok(())
}

fn cmd_list_composites(
    sensor: SensorKind,
    recipe: Option<PathBuf>,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut reg = RecipeRegistry::builtin_for(sensor)?;
    if let Some(path) = recipe {
        reg.load_file(&path)?;
    }
    println!(
        "{:<26} {:>7}  {:<28}  Description",
        "Composite", "Res(m)", "Bands"
    );
    println!("{}", "-".repeat(102));
    for comp in reg.list() {
        let req = comp.required_bands();
        let bands: Vec<&str> = req.iter().map(BandKey::as_str).collect();
        let res_str = comp
            .default_native_resolution_m()
            .map(|r| r.to_string())
            .unwrap_or_else(|| "auto".to_string());
        println!(
            "{:<26} {:>7}  {:<28}  {}",
            comp.name,
            res_str,
            bands.join(","),
            comp.description
        );
    }
    Ok(())
}

fn cmd_list_enhancements(recipe: Option<PathBuf>) -> Result<(), Box<dyn std::error::Error>> {
    let mut reg = RecipeRegistry::builtin()?;
    if let Some(path) = recipe {
        reg.load_file(&path)?;
    }
    println!(
        "{:<24} {:<8} {:<18} Description",
        "Enhancement", "Target", "Kind"
    );
    println!("{}", "-".repeat(102));
    for enh in reg.list_enhancements() {
        println!(
            "{:<24} {:<8} {:<18} {}",
            enh.name,
            enh.preset.target_label(),
            enh.preset.kind_name(),
            enh.description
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
    let (num_str, mult): (&str, usize) = if let Some(n) = upper.strip_suffix("GIB").or_else(|| upper.strip_suffix('G')) {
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

#[allow(clippy::too_many_arguments)]
fn cmd_render(
    input: &PathBuf,
    composites_csv: &str,
    output: Option<PathBuf>,
    out_dir: Option<PathBuf>,
    proj: Option<String>,
    extent: Option<String>,
    bbox: Option<String>,
    size: Option<String>,
    layout: Option<CliTiffLayout>,
    streaming: bool,
    tile_size: usize,
    compression: CliCompression,
    format: CliPixelFormat,
    nodata: u8,
    method: CliResampleMethod,
    memory_limit: Option<String>,
    cache_dir: Option<PathBuf>,
    lut_dir: Option<PathBuf>,
    night_background: Option<PathBuf>,
    rayleigh_fallback: CliRayleighFallback,
    resolution: Option<u32>,
    no_sharpen: bool,
    enhancement: Option<String>,
    cog: bool,
    recipe: Option<PathBuf>,
    threads: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let names: Vec<String> = composites_csv
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    if names.is_empty() {
        return Err("no composite names provided via --composites".into());
    }
    let enhancement_overrides = match enhancement.as_deref() {
        Some(spec) => parse_enhancement_overrides(spec, &names)?,
        None => vec![None; names.len()],
    };

    if streaming {
        if cog {
            return Err("--streaming cannot be combined with --cog (COG requires tiled layout)".into());
        }
        if memory_limit.is_some() || cache_dir.is_some() {
            return Err("--streaming cannot be combined with --memory-limit or --cache-dir".into());
        }
        if matches!(layout, Some(CliTiffLayout::Tiled)) {
            return Err("--streaming requires stripped layout (cannot combine with --layout tiled)".into());
        }
    }
    let effective_layout = layout.unwrap_or(if streaming {
        CliTiffLayout::Stripped
    } else {
        CliTiffLayout::Tiled
    });

    let store_mode = if streaming {
        BandStoreMode::NativeStreaming
    } else {
        match (memory_limit, cache_dir) {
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

    let mut scene = Scene::open(input)?.with_band_store(store_mode);
    if let Some(dir) = lut_dir {
        scene = scene.with_lut_dir(dir);
    }
    if let Some(bg_path) = night_background {
        scene = scene.with_night_background(bg_path)?;
    }
    if let Some(path) = recipe {
        scene = scene.with_recipes_from_file(path)?;
    }

    let single_output = if names.len() == 1 { output } else { None };
    let out_dir_path = if single_output.is_none() {
        let dir = out_dir.unwrap_or_else(|| PathBuf::from("."));
        std::fs::create_dir_all(&dir)?;
        Some(dir)
    } else {
        None
    };

    let rayleigh_mode = match rayleigh_fallback {
        CliRayleighFallback::None => RayleighMode::LutRequired,
        CliRayleighFallback::Analytic => RayleighMode::LutOrAnalytic,
    };

    let base_options = RenderOptions {
        target_area: None,
        enhancement: None,
        native_resolution_m: resolution,
        layout: match effective_layout {
            CliTiffLayout::Tiled => TiffLayout::Tiled {
                tile_width: tile_size,
                tile_height: tile_size,
            },
            CliTiffLayout::Stripped => TiffLayout::Stripped {
                rows_per_strip: tile_size,
            },
        },
        compression: match compression {
            CliCompression::Deflate => Compression::Deflate,
            CliCompression::Zstd => Compression::Zstd,
            CliCompression::Lzw => Compression::Lzw,
            CliCompression::None => Compression::None,
        },
        format: match format {
            CliPixelFormat::Rgba8 => PixelFormat::Rgba8,
            CliPixelFormat::Rgb8 => PixelFormat::Rgb8 { nodata },
            CliPixelFormat::Gray8 => PixelFormat::Gray8 { nodata },
            CliPixelFormat::Float32 => PixelFormat::Float32,
        },
        bigtiff: BigTiffMode::Auto,
        bigtiff_threshold_bytes: BIGTIFF_AUTO_THRESHOLD_BYTES,
        cog,
        resample_method: match method {
            CliResampleMethod::Nearest => ResampleMethod::Nearest,
            CliResampleMethod::Bilinear => ResampleMethod::Bilinear,
        },
        calib_mode: CalibMode::Nominal,
        rayleigh_mode,
        allow_sharpen: !no_sharpen,
        threads,
    };

    let mut jobs: Vec<(String, PathBuf, RenderOptions)> = Vec::with_capacity(names.len());
    for (idx, name) in names.iter().enumerate() {
        let resolved_recipe = scene
            .registry()
            .resolve_for_dataset(name, scene.dataset())?;
        let default_res = resolved_recipe.default_native_resolution_m_for(scene.dataset());
        let req_area = resolve_target_area_for_resolution(
            proj.as_deref(),
            extent.as_deref(),
            bbox.as_deref(),
            size.as_deref(),
            resolution,
            default_res,
        )?;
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

#[inline]
fn accumulate_stats(
    vals: &[f32],
    total: &mut u64,
    valid: &mut u64,
    nans: &mut u64,
    min_val: &mut f64,
    max_val: &mut f64,
    sum_val: &mut f64,
) {
    *total += vals.len() as u64;
    for &v in vals {
        if v.is_nan() {
            *nans += 1;
        } else {
            let vd = v as f64;
            *valid += 1;
            if vd < *min_val {
                *min_val = vd;
            }
            if vd > *max_val {
                *max_val = vd;
            }
            *sum_val += vd;
        }
    }
}
