use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use clap::Args;
use composat::band::CalibrationTarget;
use composat::geo::{
    compute_tile_angles, pixel_angles, solar_position_from_mjd, DEFAULT_ANGLE_COARSE_STEP,
};
use composat::reader::{mjd_to_utc_string, BandAccessPattern};
use composat::resample::{BandResampler, ResampleScratch, TileRect};
use composat::store::{mib_to_bytes, BandStore, DEFAULT_LRU_BUDGET_BYTES};
use composat::{
    AreaDefinition, BandKey, BandStoreMode, CalibMode, ResampleMethod, SatelliteDataset, Scene,
};

use super::{AreaArgs, CliResult};

fn parse_positive_usize(s: &str) -> Result<usize, String> {
    let v: usize = s.parse().map_err(|_| format!("invalid integer '{s}' (expected >= 1)"))?;
    if v == 0 {
        return Err("strip_rows must be >= 1".to_string());
    }
    Ok(v)
}

fn parse_positive_u32(s: &str) -> Result<u32, String> {
    let v: u32 = s.parse().map_err(|_| format!("invalid resolution '{s}' (expected >= 1)"))?;
    if v == 0 {
        return Err("resolution must be >= 1".to_string());
    }
    Ok(v)
}

#[derive(Args)]
pub struct VerifyReadArgs {
    /// Path to a directory (or file) containing satellite dataset files.
    #[arg(short, long)]
    pub input: PathBuf,
    /// Band identifier (e.g. B01, B03, B13, C02, C13, vis_06, ir_105).
    #[arg(short, long)]
    pub band: BandKey,
    /// Optional target resolution in meters for multi-resolution sensors (e.g. 500, 1000, 2000, 4000).
    #[arg(long, value_parser = parse_positive_u32)]
    pub resolution: Option<u32>,
    /// BandStore access mode (`auto`, `spill`, `memory`, or `chunk_cached`).
    #[arg(long, default_value = "auto")]
    pub mode: BandStoreMode,
    /// Rows per strip/window (must be >= 1).
    #[arg(long, default_value_t = 256, value_parser = parse_positive_usize)]
    pub strip_rows: usize,
    /// Memory budget (MiB) used by memory mode or LRU budget in spill/chunk-cached mode.
    #[arg(long, default_value_t = 512)]
    pub memory_limit_mb: usize,
    /// Optional temporary directory for spill files (removed on exit).
    #[arg(long)]
    pub spill_dir: Option<PathBuf>,
    /// Optional persistent mmap cache directory for reusing decoded bands across runs.
    #[arg(long)]
    pub cache_dir: Option<PathBuf>,
    /// Repeat a full row-window pass twice in spill/memory mode to confirm zero re-decompression.
    #[arg(long, default_value_t = false)]
    pub repeat: bool,
}

#[derive(Args)]
pub struct VerifyGeoArgs {
    /// Path to a directory containing satellite dataset files (HSD, GOES ABI, Meteosat-12 FCI, or FY-4B AGRI).
    #[arg(short, long)]
    pub input: PathBuf,
    /// Band identifier (e.g. B01, B03, B13, C13, ir_105; defaults to B13 if available, otherwise the first available band).
    #[arg(short, long)]
    pub band: Option<BandKey>,
    /// Optional target resolution in meters for multi-resolution sensors (e.g. 500, 1000, 2000, 4000).
    #[arg(long, value_parser = parse_positive_u32)]
    pub resolution: Option<u32>,
    #[command(flatten)]
    pub area: AreaArgs,
    /// Resampling kernel (`nearest` or `bilinear`).
    #[arg(long, default_value = "bilinear")]
    pub method: ResampleMethod,
}

struct PixelStats {
    total: u64,
    valid: u64,
    nans: u64,
    min: f64,
    max: f64,
    sum: f64,
}

impl PixelStats {
    fn new() -> Self {
        Self { total: 0, valid: 0, nans: 0, min: f64::INFINITY, max: f64::NEG_INFINITY, sum: 0.0 }
    }

    fn accumulate(&mut self, vals: &[f32]) {
        self.total += vals.len() as u64;
        for &v in vals {
            if v.is_nan() {
                self.nans += 1;
            } else {
                let vd = v as f64;
                self.valid += 1;
                self.min = self.min.min(vd);
                self.max = self.max.max(vd);
                self.sum += vd;
            }
        }
    }

    fn mean(&self) -> f64 {
        if self.valid > 0 { self.sum / self.valid as f64 } else { f64::NAN }
    }
}

fn select_verify_band(
    ds: &dyn SatelliteDataset,
    requested: Option<BandKey>,
) -> Result<BandKey, Box<dyn std::error::Error>> {
    if let Some(band) = requested {
        return Ok(band);
    }
    let b13 = BandKey::new("B13");
    if ds.band_meta(&b13).is_ok() {
        return Ok(b13);
    }
    ds.available_bands()
        .into_iter()
        .next()
        .ok_or_else(|| "dataset contains no available bands".into())
}

fn select_default_target_area(ds: &dyn SatelliteDataset, native_area: &AreaDefinition) -> AreaDefinition {
    ds.available_bands()
        .into_iter()
        .find_map(|b| ds.band_meta(&b).ok().map(|m| m.area.clone()))
        .unwrap_or_else(|| native_area.clone())
}

pub fn run_read(args: VerifyReadArgs) -> CliResult {
    if args.strip_rows == 0 {
        return Err("strip_rows must be > 0".into());
    }
    let t0 = Instant::now();
    let ds: Arc<dyn SatelliteDataset> = Scene::open(&args.input)?.dataset_arc();
    let meta = match args.resolution {
        Some(res) => ds.band_meta_for_resolution(&args.band, res)?.clone(),
        None => ds.band_meta(&args.band)?.clone(),
    };
    let (width, height) = (meta.area.width(), meta.area.height());

    let budget_bytes = mib_to_bytes(args.memory_limit_mb)?;
    let lru_budget_bytes = if budget_bytes == 0 { DEFAULT_LRU_BUDGET_BYTES } else { budget_bytes };
    let store_mode = match args.mode {
        BandStoreMode::MemoryBounded { .. } => BandStoreMode::MemoryBounded {
            max_memory_bytes: budget_bytes,
            spill_dir: args.spill_dir,
        },
        BandStoreMode::ChunkCached { .. } => BandStoreMode::ChunkCached { lru_budget_bytes },
        BandStoreMode::Auto { .. } if ds.access_pattern() == BandAccessPattern::RandomChunks => {
            BandStoreMode::ChunkCached { lru_budget_bytes }
        }
        BandStoreMode::Auto { .. } | BandStoreMode::SpillBacked { .. } => {
            BandStoreMode::SpillBacked { spill_dir: args.spill_dir, lru_budget_bytes }
        }
    };
    let mode_label = format!("{store_mode:?}");

    let store = BandStore::with_cache_dir(ds, store_mode, args.cache_dir);
    let band_src = match args.resolution {
        Some(res) => store.open_band_for_resolution(&args.band, res)?,
        None => store.open_band(&args.band)?,
    };
    let lut = band_src.build_calibrator(CalibMode::Nominal, CalibrationTarget::Physical)?;
    let mut phys_buf = vec![0.0f32; width * args.strip_rows];
    let mut raw_buf = Vec::new();

    for pass in 0..(if args.repeat { 2 } else { 1 }) {
        let mut ps = PixelStats::new();
        let tp = Instant::now();
        let mut y = 0usize;
        while y < height {
            let rows = (height - y).min(args.strip_rows);
            let n = width * rows;
            raw_buf.resize(n, 0);
            band_src.read_rect_raw(0, y, width, rows, &mut raw_buf[..n])?;
            phys_buf.resize(n, 0.0);
            lut.calibrate_slice(&raw_buf[..n], &mut phys_buf[..n]);
            ps.accumulate(&phys_buf[..n]);
            y += rows;
        }
        println!(
            "Pass {} ({mode_label}): band={} res={}m dims={}x{} unit={} total={} valid={} nan={} min={:.4} max={:.4} mean={:.4} elapsed={:.2?} stats={:?}",
            pass + 1, args.band, meta.nominal_resolution_m, width, height, meta.quantity.unit(),
            ps.total, ps.valid, ps.nans, ps.min, ps.max, ps.mean(), tp.elapsed(), store.stats()
        );
    }

    println!("Total elapsed: {:.2?}", t0.elapsed());
    Ok(())
}

pub fn run_geo(args: VerifyGeoArgs) -> CliResult {
    let ds: Arc<dyn SatelliteDataset> = Scene::open(&args.input)?.dataset_arc();
    let band = select_verify_band(ds.as_ref(), args.band)?;
    let meta = match args.resolution {
        Some(res) => ds.band_meta_for_resolution(&band, res)?.clone(),
        None => ds.band_meta(&band)?.clone(),
    };

    println!("=== Native GEOS AreaDefinitions ===");
    for b in ds.available_bands() {
        if let Ok(m) = ds.band_meta(&b) {
            let area = &m.area;
            let e = area.extent();
            println!(
                "  {:<8} {:>5}x{:<5} extent=[{:.3}, {:.3}, {:.3}, {:.3}] px=({:.3}, {:.3}) m",
                b.as_str(), area.width(), area.height(), e[0], e[1], e[2], e[3],
                area.pixel_size_x(), area.pixel_size_y()
            );
        }
    }

    let native_area = meta.area.clone();
    let geos = native_area
        .projection()
        .as_geos()
        .ok_or("expected GEOS native projection")?
        .clone();
    let (w, h) = (native_area.width(), native_area.height());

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
    println!(
        "\n=== GEOS Sanity Check (sweep={}) ===\n  Space mask at (0,0): {corner_none} | Max round-trip err: {max_px_err:.3e} px",
        geos.sweep().as_char()
    );

    let sat = ds.satellite_position();
    for (name, lon, lat) in [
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
    ] {
        if let Some((col, line)) = native_area.lonlat_to_pixel(lon, lat) {
            if let Some((lon2, lat2)) = native_area.pixel_to_lonlat(col, line) {
                let err = (lon - lon2).hypot(lat - lat2);
                println!("  {name:<14} ({lon:>7.2}, {lat:>6.2}) -> px=({col:>8.2}, {line:>8.2}) err={err:.3e} deg");
            } else {
                println!("  {name:<14} ({lon:>7.2}, {lat:>6.2}) -> px=({col:>8.2}, {line:>8.2}) inverse=None (limb)");
            }
        }
    }

    // Compare coarse-grid vs exact per-pixel angles on interior & limb 512x512 tiles.
    let mjd = ds.obs_time_midpoint_mjd();
    let sun = solar_position_from_mjd(mjd);
    println!("\n=== Observation Angles (UTC {}) ===", mjd_to_utc_string(mjd));
    println!(
        "  sub_solar_lon={:.3} deg | decl={:.3} deg | sat_lon={:.3} deg",
        sun.sub_solar_lon_deg, sun.declination_deg, sat.lon_deg
    );
    let (tw, th) = (512.min(w), 512.min(h));
    for (label, tile) in [
        ("interior", TileRect::new(w / 4, h / 4, tw, th)),
        ("limb", TileRect::new(w / 50, h / 2 - th / 2, tw, th)),
    ] {
        let t0 = Instant::now();
        let coarse = compute_tile_angles(&native_area, tile, sun, sat, DEFAULT_ANGLE_COARSE_STEP);
        let dt_coarse = t0.elapsed();
        let t1 = Instant::now();
        let (mut max_sunz, mut max_satz, mut max_azi) = (0.0f64, 0.0f64, 0.0f64);
        for ly in 0..tile.height {
            for lx in 0..tile.width {
                let idx = ly * tile.width + lx;
                if let Some((lon, lat)) =
                    native_area.pixel_to_lonlat((tile.x + lx) as f64, (tile.y + ly) as f64)
                {
                    let a = pixel_angles(lon, lat, sun, sat);
                    max_sunz = max_sunz.max((coarse.sun_zenith[idx] as f64 - a.sun_zenith).abs());
                    max_satz = max_satz.max((coarse.sat_zenith[idx] as f64 - a.sat_zenith).abs());
                    max_azi = max_azi.max((coarse.relative_azimuth[idx] as f64 - a.relative_azimuth).abs());
                }
            }
        }
        println!(
            "  tile={label:<8} max_err(sunz/satz/azi)=({max_sunz:.4}, {max_satz:.4}, {max_azi:.4}) deg | coarse={dt_coarse:.2?} vs exact={:.2?}",
            t1.elapsed()
        );
    }

    let target_area = match args.area.resolve(args.resolution, meta.nominal_resolution_m)? {
        Some(area) => area,
        None if args.resolution.is_some() => native_area.clone(),
        None => select_default_target_area(ds.as_ref(), &native_area),
    };
    let store = BandStore::new(ds, BandStoreMode::auto());
    let resampler = match args.resolution {
        Some(res) => BandResampler::new_for_resolution(
            &store,
            &band,
            CalibMode::Nominal,
            CalibrationTarget::Physical,
            res,
        )?,
        None => BandResampler::new(&store, &band, CalibMode::Nominal)?,
    };
    println!(
        "\n=== Resampling {} -> {} ({}x{}) | strategy={:?} | method={:?} ===",
        band, target_area.name(), target_area.width(), target_area.height(),
        resampler.strategy_for(&target_area), args.method
    );

    let tp = Instant::now();
    let tile_size = 512usize;
    let mut scratch = ResampleScratch::new();
    let mut tile_buf = Vec::new();
    let mut ps = PixelStats::new();
    let mut y = 0usize;
    while y < target_area.height() {
        let th = (target_area.height() - y).min(tile_size);
        let mut x = 0usize;
        while x < target_area.width() {
            let tw = (target_area.width() - x).min(tile_size);
            let tile = TileRect::new(x, y, tw, th);
            tile_buf.resize(tile.pixel_count(), 0.0);
            resampler.resample_tile(&target_area, tile, args.method, &mut scratch, &mut tile_buf)?;
            ps.accumulate(&tile_buf);
            x += tw;
        }
        y += th;
    }
    println!(
        "  total={} valid={} nan={} min={:.4} max={:.4} mean={:.4} {} | elapsed={:.2?} | stats={:?}",
        ps.total, ps.valid, ps.nans, ps.min, ps.max, ps.mean(),
        meta.quantity.unit(), tp.elapsed(), store.stats()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    use super::super::test_support::{mock_band_meta, MockDataset};
    use super::*;

    #[derive(Parser)]
    struct Wrapper {
        #[command(flatten)]
        args: VerifyReadArgs,
    }

    #[derive(Parser)]
    struct GeoWrapper {
        #[command(flatten)]
        args: VerifyGeoArgs,
    }

    #[test]
    fn clap_rejects_zero_strip_rows_and_accepts_positive() {
        assert!(Wrapper::try_parse_from(["test", "-i", "in", "-b", "B01", "--strip-rows", "0"]).is_err());
        assert!(Wrapper::try_parse_from(["test", "-i", "in", "-b", "B01", "--resolution", "0"]).is_err());
        let ok = Wrapper::try_parse_from(["test", "-i", "in", "-b", "B01", "--strip-rows", "128", "--resolution", "2000"])
            .expect("positive strip_rows and resolution should parse");
        assert_eq!(ok.args.strip_rows, 128);
        assert_eq!(ok.args.resolution, Some(2000));
    }

    #[test]
    fn verify_geo_args_band_optional() {
        assert!(GeoWrapper::try_parse_from(["test", "-i", "in"]).unwrap().args.band.is_none());
        assert!(GeoWrapper::try_parse_from(["test", "-i", "in", "--resolution", "0"]).is_err());
        let explicit = GeoWrapper::try_parse_from(["test", "-i", "in", "-b", "vis_06", "--resolution", "4000"]).unwrap();
        assert_eq!(explicit.args.band, Some(BandKey::new("vis_06")));
        assert_eq!(explicit.args.resolution, Some(4000));
    }

    #[test]
    fn select_verify_band_handles_ahi_fci_and_empty() {
        let ahi = MockDataset {
            sensor: composat::SensorKind::Ahi,
            bands: vec![
                mock_band_meta("B03", 64, 0.64, 500),
                mock_band_meta("B13", 16, 10.4, 2000),
            ],
        };
        assert_eq!(select_verify_band(&ahi, Some(BandKey::new("B03"))).unwrap(), BandKey::new("B03"));
        assert_eq!(select_verify_band(&ahi, None).unwrap(), BandKey::new("B13"));

        let fci = MockDataset {
            sensor: composat::SensorKind::Fci,
            bands: vec![
                mock_band_meta("ir_105", 16, 10.5, 2000),
                mock_band_meta("vis_04", 32, 0.44, 1000),
            ],
        };
        assert_eq!(select_verify_band(&fci, None).unwrap(), BandKey::new("ir_105"));

        let empty = MockDataset { sensor: composat::SensorKind::Fci, bands: vec![] };
        assert!(select_verify_band(&empty, None).is_err());
    }

    #[test]
    fn select_default_target_area_picks_first_available_or_native() {
        let fci = MockDataset {
            sensor: composat::SensorKind::Fci,
            bands: vec![
                mock_band_meta("vis_04", 32, 0.44, 1000),
                mock_band_meta("ir_105", 16, 10.5, 2000),
            ],
        };
        let native = fci.bands[1].area.clone();
        let chosen = select_default_target_area(&fci, &native);
        assert_eq!(chosen.name(), "vis_04");
        assert_eq!((chosen.width(), chosen.height()), (32, 32));

        let empty = MockDataset { sensor: composat::SensorKind::Fci, bands: vec![] };
        assert_eq!(select_default_target_area(&empty, &native).name(), "ir_105");
    }

    #[test]
    fn run_read_rejects_zero_strip_rows_immediately() {
        let args = VerifyReadArgs {
            input: PathBuf::from("/nonexistent"),
            band: BandKey::new("B01"),
            resolution: None,
            mode: BandStoreMode::auto(),
            strip_rows: 0,
            memory_limit_mb: 512,
            spill_dir: None,
            cache_dir: None,
            repeat: false,
        };
        let err = run_read(args).unwrap_err();
        assert!(err.to_string().contains("strip_rows"), "unexpected error: {err}");
    }

    #[test]
    fn run_read_respects_resolution_on_multires_agri_dir() {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../data/fy4b/FY4B_20261231_0100_DISK");
        if !dir.is_dir() {
            return;
        }
        let args = VerifyReadArgs {
            input: dir,
            band: BandKey::new("C02"),
            resolution: Some(4000),
            mode: BandStoreMode::auto(),
            strip_rows: 256,
            memory_limit_mb: 512,
            spill_dir: None,
            cache_dir: None,
            repeat: false,
        };
        run_read(args).expect("verify-read C02 at 4000m should succeed without reading 500m variant");
    }
}
