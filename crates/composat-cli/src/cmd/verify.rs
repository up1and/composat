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
    let v: usize = s
        .parse()
        .map_err(|_| format!("invalid integer '{s}' (expected >= 1)"))?;
    if v == 0 {
        return Err("strip_rows must be >= 1".to_string());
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
    /// BandStore access mode (`auto`, `streaming`, `spill`, `memory`, or `chunk_cached`).
    #[arg(long, default_value = "auto")]
    pub mode: BandStoreMode,
    /// Rows per strip/window (must be >= 1).
    #[arg(long, default_value_t = 256, value_parser = parse_positive_usize)]
    pub strip_rows: usize,
    /// Memory budget (MiB) used by memory mode or LRU budget in spill/chunk-cached mode.
    #[arg(long, default_value_t = 512)]
    pub memory_limit_mb: usize,
    /// Optional temporary directory for spill files.
    #[arg(long)]
    pub cache_dir: Option<PathBuf>,
    /// Repeat a full row-window pass twice in spill/memory mode to confirm zero re-decompression.
    #[arg(long, default_value_t = false)]
    pub repeat: bool,
}

#[derive(Args)]
pub struct VerifyGeoArgs {
    /// Path to a directory containing satellite dataset files (HSD, GOES ABI, or Meteosat-12 FCI).
    #[arg(short, long)]
    pub input: PathBuf,
    /// Band identifier (e.g. B01, B03, B13, C13, ir_105; defaults to B13 if available, otherwise the first available band).
    #[arg(short, long)]
    pub band: Option<BandKey>,
    #[command(flatten)]
    pub area: AreaArgs,
    /// Resampling kernel (`nearest` or `bilinear`).
    #[arg(long, default_value = "bilinear")]
    pub method: ResampleMethod,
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

fn select_default_target_area(
    ds: &dyn SatelliteDataset,
    native_area: &AreaDefinition,
) -> AreaDefinition {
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
    let meta = ds.band_meta(&args.band)?.clone();
    let width = meta.area.width();
    let height = meta.area.height();

    let budget_bytes = mib_to_bytes(args.memory_limit_mb)?;
    let effective_budget = if budget_bytes == 0 {
        DEFAULT_LRU_BUDGET_BYTES
    } else {
        budget_bytes
    };
    let store_mode = match args.mode {
        BandStoreMode::Auto { .. } => match ds.access_pattern() {
            BandAccessPattern::SequentialSegments => BandStoreMode::NativeStreaming,
            BandAccessPattern::RandomChunks => BandStoreMode::ChunkCached {
                lru_budget_bytes: effective_budget,
            },
        },
        BandStoreMode::NativeStreaming => BandStoreMode::NativeStreaming,
        BandStoreMode::SpillBacked { .. } => BandStoreMode::SpillBacked {
            cache_dir: args.cache_dir,
            lru_budget_bytes: effective_budget,
        },
        BandStoreMode::MemoryBounded { .. } => BandStoreMode::MemoryBounded {
            max_memory_bytes: budget_bytes,
            spill_dir: args.cache_dir,
        },
        BandStoreMode::ChunkCached { .. } => BandStoreMode::ChunkCached {
            lru_budget_bytes: effective_budget,
        },
    };
    let is_streaming = matches!(store_mode, BandStoreMode::NativeStreaming);
    let mode_label = format!("{store_mode:?}");

    let store = BandStore::new(ds, store_mode);
    let band_src = store.open_band(&args.band)?;
    let lut = band_src.build_calibrator(CalibMode::Nominal, CalibrationTarget::Physical)?;
    let passes = if args.repeat && !is_streaming {
        2
    } else {
        1
    };

    let mut phys_buf = vec![0.0f32; width * args.strip_rows];
    let mut raw_buf = Vec::new();

    for pass in 0..passes {
        let mut total_pixels = 0u64;
        let mut valid_pixels = 0u64;
        let mut nan_pixels = 0u64;
        let mut min_val = f64::INFINITY;
        let mut max_val = f64::NEG_INFINITY;
        let mut sum_val = 0.0f64;

        let tp = Instant::now();
        if is_streaming {
            let mut stream = store.stream_rows(&args.band, args.strip_rows)?;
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
        } else {
            let mut y = 0usize;
            while y < height {
                let rows = (height - y).min(args.strip_rows);
                let n = width * rows;
                raw_buf.resize(n, 0);
                store.read_row_range(&args.band, y, rows, &mut raw_buf[..n])?;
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
        let stats = store.stats();
        let mean = if valid_pixels > 0 {
            sum_val / (valid_pixels as f64)
        } else {
            f64::NAN
        };
        println!(
            "Pass {} ({mode_label}): band={} dims={}x{} unit={} total={} valid={} nan={} min={:.4} max={:.4} mean={:.4} elapsed={:.2?} stats={:?}",
            pass + 1,
            args.band,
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

    println!("Total elapsed: {:.2?}", t0.elapsed());
    Ok(())
}

pub fn run_geo(args: VerifyGeoArgs) -> CliResult {
    let ds: Arc<dyn SatelliteDataset> = Scene::open(&args.input)?.dataset_arc();
    let band = select_verify_band(ds.as_ref(), args.band)?;
    let meta = ds.band_meta(&band)?.clone();

    println!("=== Native GEOS AreaDefinitions ===");
    for b in ds.available_bands() {
        if let Ok(m) = ds.band_meta(&b) {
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
            if let Some((lon2, lat2)) = native_area.pixel_to_lonlat(col, line) {
                let err = (lon - lon2).hypot(lat - lat2);
                println!(
                    "  {name:<14} ({lon:>7.2}, {lat:>6.2}) -> px=({col:>8.2}, {line:>8.2}) err={err:.3e} deg"
                );
            } else {
                println!(
                    "  {name:<14} ({lon:>7.2}, {lat:>6.2}) -> px=({col:>8.2}, {line:>8.2}) inverse=None (limb)"
                );
            }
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
    let target_area = match args.area.resolve(None, meta.nominal_resolution_m)? {
        Some(area) => area,
        None => select_default_target_area(ds.as_ref(), &native_area),
    };

    let store = BandStore::new(ds, BandStoreMode::auto());
    let resampler = BandResampler::new(&store, &band, CalibMode::Nominal)?;
    let strategy = resampler.strategy_for(&target_area);

    println!();
    println!(
        "=== Resampling {} -> {} ({}x{}) | strategy={strategy:?} | method={:?} ===",
        band,
        target_area.name(),
        target_area.width(),
        target_area.height(),
        args.method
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
            resampler.resample_tile(&target_area, tile, args.method, &mut scratch, &mut tile_buf)?;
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

#[cfg(test)]
mod tests {
    use clap::Parser;

    use super::*;

    #[derive(Parser)]
    struct Wrapper {
        #[command(flatten)]
        args: VerifyReadArgs,
    }

    #[test]
    fn clap_rejects_zero_strip_rows_and_accepts_positive() {
        assert!(Wrapper::try_parse_from(["test", "-i", "in", "-b", "B01", "--strip-rows", "0"]).is_err());
        let ok = Wrapper::try_parse_from(["test", "-i", "in", "-b", "B01", "--strip-rows", "128"])
            .expect("positive strip_rows should parse");
        assert_eq!(ok.args.strip_rows, 128);
    }

    #[derive(Parser)]
    struct GeoWrapper {
        #[command(flatten)]
        args: VerifyGeoArgs,
    }

    struct MockDataset {
        sensor: composat::SensorKind,
        bands: Vec<composat::BandMeta>,
    }

    impl SatelliteDataset for MockDataset {
        fn sensor(&self) -> composat::SensorKind {
            self.sensor
        }

        fn platform(&self) -> &str {
            "mock"
        }

        fn obs_time_midpoint_mjd(&self) -> f64 {
            60_000.0
        }

        fn satellite_position(&self) -> composat::geo::SatellitePosition {
            composat::geo::SatellitePosition {
                lon_deg: 140.7,
                lat_deg: 0.0,
                r_s_km: 42_164.0,
                r_eq_km: 6_378.137,
                r_pol_km: 6_356.752_3,
            }
        }

        fn available_bands(&self) -> Vec<BandKey> {
            self.bands.iter().map(|m| m.key.clone()).collect()
        }

        fn band_meta(&self, band: &BandKey) -> composat::Result<&composat::BandMeta> {
            self.bands
                .iter()
                .find(|m| &m.key == band)
                .ok_or_else(|| composat::ComposatError::BandNotFound(band.clone()))
        }

        fn open_band(
            &self,
            band: &BandKey,
            _store_ctx: &composat::store::BandStoreContext,
        ) -> composat::Result<Arc<dyn composat::reader::BandSource>> {
            Err(composat::ComposatError::BandNotFound(band.clone()))
        }
    }

    fn mock_meta(name: &str, size: usize, wl: f64, res_m: u32) -> composat::BandMeta {
        composat::BandMeta {
            key: BandKey::new(name),
            area: AreaDefinition::from_lonlat_bbox(
                name,
                "EPSG:4326",
                [0.0, 0.0, 10.0, 10.0],
                size,
                size,
            )
            .unwrap(),
            central_wavelength_um: wl,
            nominal_resolution_m: res_m,
            quantity: composat::band::PhysicalQuantity::BrightnessTemperatureK,
        }
    }

    #[test]
    fn verify_geo_args_band_optional() {
        let omitted = GeoWrapper::try_parse_from(["test", "-i", "in"]).unwrap();
        assert!(omitted.args.band.is_none());

        let explicit = GeoWrapper::try_parse_from(["test", "-i", "in", "-b", "vis_06"]).unwrap();
        assert_eq!(explicit.args.band, Some(BandKey::new("vis_06")));
    }

    #[test]
    fn select_verify_band_handles_ahi_fci_and_empty() {
        let ahi = MockDataset {
            sensor: composat::SensorKind::Ahi,
            bands: vec![
                mock_meta("B03", 64, 0.64, 500),
                mock_meta("B13", 16, 10.4, 2000),
            ],
        };
        assert_eq!(
            select_verify_band(&ahi, Some(BandKey::new("B03"))).unwrap(),
            BandKey::new("B03")
        );
        assert_eq!(select_verify_band(&ahi, None).unwrap(), BandKey::new("B13"));

        let fci = MockDataset {
            sensor: composat::SensorKind::Fci,
            bands: vec![
                mock_meta("ir_105", 16, 10.5, 2000),
                mock_meta("vis_04", 32, 0.44, 1000),
            ],
        };
        assert_eq!(select_verify_band(&fci, None).unwrap(), BandKey::new("ir_105"));

        let empty = MockDataset {
            sensor: composat::SensorKind::Fci,
            bands: vec![],
        };
        assert!(select_verify_band(&empty, None).is_err());
    }

    #[test]
    fn select_default_target_area_picks_first_available_or_native() {
        let fci = MockDataset {
            sensor: composat::SensorKind::Fci,
            bands: vec![
                mock_meta("vis_04", 32, 0.44, 1000),
                mock_meta("ir_105", 16, 10.5, 2000),
            ],
        };
        let native = fci.bands[1].area.clone();
        let chosen = select_default_target_area(&fci, &native);
        assert_eq!(chosen.name(), "vis_04");
        assert_eq!((chosen.width(), chosen.height()), (32, 32));

        let empty = MockDataset {
            sensor: composat::SensorKind::Fci,
            bands: vec![],
        };
        let fallback = select_default_target_area(&empty, &native);
        assert_eq!(fallback.name(), "ir_105");
    }

    #[test]
    fn run_read_rejects_zero_strip_rows_immediately() {
        let args = VerifyReadArgs {
            input: PathBuf::from("/nonexistent"),
            band: BandKey::new("B01"),
            mode: BandStoreMode::auto(),
            strip_rows: 0,
            memory_limit_mb: 512,
            cache_dir: None,
            repeat: false,
        };
        let err = run_read(args).unwrap_err();
        assert!(
            err.to_string().contains("strip_rows"),
            "unexpected error: {err}"
        );
    }
}
