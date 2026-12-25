use std::path::PathBuf;
use std::time::Instant;

use clap::{Parser, Subcommand, ValueEnum};
use satrs_core::{
    mjd_to_utc_string, read_hsd_header_from_path, BandCalibrationHeader, BandId, BandStore,
    BandStoreMode, CalibMode, Calibrator, HsdDataset, DEFAULT_LRU_BUDGET_BYTES,
};

#[derive(Parser)]
#[command(name = "satrs", version, about = "Low-memory Himawari satellite imagery processor in pure Rust")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Inspect a single HSD file or a directory of HSD segments.
    Inspect {
        /// Path to an HSD file (.DAT / .DAT.bz2) or directory.
        #[arg(short, long)]
        input: PathBuf,
    },
    /// Stream or randomly read and calibrate one band to verify integrity and performance.
    VerifyRead {
        /// Path to a directory containing HSD segment files.
        #[arg(short, long)]
        input: PathBuf,
        /// Band identifier (e.g. B01, B03, B13).
        #[arg(short, long)]
        band: BandId,
        /// BandStore access mode.
        #[arg(long, value_enum, default_value_t = ReadMode::Streaming)]
        mode: ReadMode,
        /// Rows per strip/window.
        #[arg(long, default_value_t = 256)]
        strip_rows: usize,
        /// Memory budget (MiB) used by memory mode or LRU budget in spill mode.
        #[arg(long, default_value_t = 128)]
        memory_limit_mb: usize,
        /// Optional temporary directory for spill files.
        #[arg(long)]
        cache_dir: Option<PathBuf>,
        /// Repeat a full row-window pass twice in spill/memory mode to confirm zero re-decompression.
        #[arg(long, default_value_t = false)]
        repeat: bool,
    },
}

#[derive(Copy, Clone, Debug, ValueEnum)]
enum ReadMode {
    Streaming,
    Spill,
    Memory,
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
    }
    Ok(())
}

fn cmd_inspect(input: &PathBuf) -> Result<(), Box<dyn std::error::Error>> {
    if input.is_file() {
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
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_verify_read(
    input: &PathBuf,
    band: BandId,
    mode: ReadMode,
    strip_rows: usize,
    memory_limit_mb: usize,
    cache_dir: Option<PathBuf>,
    repeat: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let t0 = Instant::now();
    let ds = HsdDataset::from_dir(input)?;
    let segs = ds.band(band)?;
    let hdr = segs.first_header().clone();
    let width = segs.width();
    let height = segs.height();
    let calib = Calibrator::from_header(&hdr, CalibMode::Nominal)?;
    let lut = calib.build_lut();

    let budget_bytes = memory_limit_mb.saturating_mul(1024 * 1024);
    let store_mode = match mode {
        ReadMode::Streaming => BandStoreMode::NativeStreaming,
        ReadMode::Spill => BandStoreMode::SpillBacked {
            cache_dir,
            lru_budget_bytes: if budget_bytes == 0 {
                DEFAULT_LRU_BUDGET_BYTES
            } else {
                budget_bytes
            },
        },
        ReadMode::Memory => BandStoreMode::MemoryBounded {
            max_memory_bytes: budget_bytes,
            spill_dir: cache_dir,
        },
    };

    let store = BandStore::new(ds, store_mode);
    let passes = if repeat && !matches!(mode, ReadMode::Streaming) {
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
        match mode {
            ReadMode::Streaming => {
                let mut stream = store.stream_rows(band, strip_rows)?;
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
            ReadMode::Spill | ReadMode::Memory => {
                let mut y = 0usize;
                while y < height {
                    let rows = (height - y).min(strip_rows);
                    let n = width * rows;
                    raw_buf.resize(n, 0);
                    store.read_row_range(band, y, rows, &mut raw_buf[..n])?;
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
            mode,
            band.code(),
            width,
            height,
            band.quantity().unit(),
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
