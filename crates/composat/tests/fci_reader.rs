#[path = "common/fci.rs"]
mod fci_fixture;

use std::f64::consts::PI;
use std::path::PathBuf;
use std::sync::Arc;

use composat::band::{CalibrationTarget, PhysicalQuantity};
use composat::geo::SweepAxis;
use composat::reader::fci::FciDataset;
use composat::reader::{mjd_to_utc_string, BandAccessPattern};
use composat::store::{BandStore, DEFAULT_LRU_BUDGET_BYTES};
use composat::{
    AreaDefinition, BandKey, BandStoreMode, CalibMode, RayleighMode, RecipeRegistry, RenderOptions,
    SatelliteDataset, Scene, SensorKind,
};
use fci_fixture::{write_synth_fci_3band_chunk, write_vis06_chunk, FciChunkSpec};

#[test]
fn test_synthetic_fci_calibration_flip_dual_gain_and_recipes() {
    let dir = tempfile::tempdir().unwrap();
    // Intentionally give chunk 2 an earlier filename timestamp than chunk 1 to ensure sorting
    // uses `start_position_row` rather than filename order.
    let chunk1_path = dir
        .path()
        .join("W_XX_MTI1+FCI-1C-RRAD-FDHSI-FD--CHK-BODY---NC4E_20251215090900_0001.nc");
    let chunk2_path = dir
        .path()
        .join("W_XX_MTI1+FCI-1C-RRAD-FDHSI-FD--CHK-BODY---NC4E_20251215090100_0002.nc");

    let w = 16usize;
    let full_h = 12usize;
    let step_rad = 2.794_357_632_339_99e-5;
    // 2025-12-15T09:04:00Z = 819104640 seconds since 2000-01-01T00:00:00Z
    let time_sec = 819_104_640.0;
    let esd_km = 147_221_100.0;

    // Chunk 1 covers South-up rows 1..=5 (height 5).
    // Chunk 2 covers South-up rows 7..=12 (height 6).
    // South-up row 6 (North-up row 6) is intentionally omitted to verify gap -> NaN handling.
    let make_chunk = |row_start_1: usize, h: usize, ir38_warm: bool| {
        let mut v06 = Vec::with_capacity(h * w);
        let mut i38 = Vec::with_capacity(h * w);
        let mut i105 = Vec::with_capacity(h * w);
        for ly in 0..h {
            let yf = row_start_1 - 1 + ly;
            for x in 0..w {
                if yf == 0 && x == 0 {
                    v06.push(65_535); // _FillValue
                    i38.push(65_535);
                    i105.push(5_000); // outside valid_range [0, 4095]
                } else if ir38_warm && ly == h - 1 && x == w - 1 {
                    v06.push(1500);
                    i38.push(5000); // warm-range DN (> 4095, <= 8191)
                    i105.push(2500);
                } else {
                    v06.push((500 + yf * 100 + x) as u16);
                    i38.push((1000 + yf * 100 + x) as u16);
                    i105.push((1500 + yf * 50 + x) as u16);
                }
            }
        }
        (v06, i38, i105)
    };

    let (v1, i38_1, i105_1) = make_chunk(1, 5, false);
    let (v2, i38_2, i105_2) = make_chunk(7, 6, true);

    write_synth_fci_3band_chunk(&chunk1_path, w, full_h, 1, 5, step_rad, time_sec, esd_km, &v1, &i38_1, &i105_1);
    write_synth_fci_3band_chunk(&chunk2_path, w, full_h, 7, 12, step_rad, time_sec, esd_km, &v2, &i38_2, &i105_2);

    let ds = Arc::new(FciDataset::from_dir(dir.path()).expect("open synthetic FCI dir"));
    assert_eq!(ds.sensor(), SensorKind::Fci);
    assert_eq!(ds.platform(), "MTG-I1");
    assert_eq!(ds.access_pattern(), BandAccessPattern::RandomChunks);
    assert_eq!(mjd_to_utc_string(ds.obs_time_midpoint_mjd()), "2025-12-15T09:04:00Z");

    let vis06 = BandKey::new("vis_06");
    let ir38 = BandKey::new("ir_38");
    let ir105 = BandKey::new("ir_105");
    assert_eq!(ds.available_bands(), vec![ir105.clone(), ir38.clone(), vis06.clone()]);

    let v06_meta = ds.band_meta(&vis06).unwrap();
    let ir38_meta = ds.band_meta(&ir38).unwrap();
    let ir105_meta = ds.band_meta(&ir105).unwrap();
    assert_eq!(v06_meta.quantity, PhysicalQuantity::ReflectancePercent);
    assert_eq!(ir38_meta.quantity, PhysicalQuantity::BrightnessTemperatureK); // NOT misclassified as VNIR!
    assert_eq!(ir105_meta.quantity, PhysicalQuantity::BrightnessTemperatureK);
    assert_eq!(v06_meta.area.width(), w);
    assert_eq!(v06_meta.area.height(), full_h);
    assert_eq!(v06_meta.nominal_resolution_m, 1000);

    let geos = v06_meta.area.projection().as_geos().unwrap();
    assert_eq!(geos.sweep(), SweepAxis::Y);
    assert!(geos.x0_rad() < 0.0, "expected negative (West) x0_rad, got {}", geos.x0_rad());
    assert!(geos.y0_rad() > 0.0, "expected positive (North) y0_rad, got {}", geos.y0_rad());
    let ext = v06_meta.area.extent();
    assert!((ext[0] + ext[2]).abs() < 1e-6, "expected symmetric E/W extent: {ext:?}");
    assert!((ext[1] + ext[3]).abs() < 1e-6, "expected symmetric N/S extent: {ext:?}");

    // Read North-up raster through BandStore and verify vertical flip, gap -> NaN, and LRU hits.
    let store = BandStore::new(
        ds.clone(),
        BandStoreMode::ChunkCached {
            lru_budget_bytes: DEFAULT_LRU_BUDGET_BYTES,
        },
    );
    let mut raw_v06 = vec![0u16; w * full_h];
    store.read_rect(&vis06, 0, 0, w, full_h, &mut raw_v06).unwrap();
    let s1 = store.stats();
    assert!(s1.chunks_decompressed > 0);
    assert_eq!(s1.segments_decompressed, 0);
    // Repeat read hits LRU with zero additional decompressions.
    store.read_rect(&vis06, 0, 0, w, full_h, &mut raw_v06).unwrap();
    let s2 = store.stats();
    assert_eq!(s2.chunks_decompressed, s1.chunks_decompressed);
    assert!(s2.lru_hits > s1.lru_hits);

    // North-up row 0 (yn=0 -> yf=11) must equal chunk 2's top row (ly=5, col 0 -> 500 + 11*100 + 0 = 1600).
    assert_eq!(raw_v06[0], 1600);
    // North-up row 0, col 15 (yn=0 -> yf=11, x=15) -> warm pixel marker 1500.
    assert_eq!(raw_v06[15], 1500);
    // North-up row 6 (yn=6 -> yf=5, omitted row 6) must be filled with _FillValue (65535).
    assert_eq!(raw_v06[6 * w], 65_535);
    // North-up row 11 (yn=11 -> yf=0, x=0) must equal chunk 1's _FillValue (65535), x=1 -> 501.
    assert_eq!(raw_v06[11 * w], 65_535);
    assert_eq!(raw_v06[11 * w + 1], 501);

    // Verify VNIR reflectance % calibration (with earth_sun_distance km -> AU).
    let v06_lut = store
        .open_band(&vis06)
        .unwrap()
        .build_calibrator(CalibMode::Nominal, CalibrationTarget::Physical)
        .unwrap();
    let d_au = esd_km / 149_597_870.7;
    let expected_refl = (100.0 * PI * (0.007 * 1600.0 - 1.4) * d_au * d_au / 65.7) as f32;
    assert!((v06_lut.calibrate_pixel(1600) - expected_refl).abs() < 1e-4);
    assert!(v06_lut.calibrate_pixel(65_535).is_nan());

    // Verify IR Planck BT and out-of-range valid_range -> NaN for ir_105.
    let ir105_lut = store
        .open_band(&ir105)
        .unwrap()
        .build_calibrator(CalibMode::Nominal, CalibrationTarget::Physical)
        .unwrap();
    let rad_105 = 0.0528 * 2000.0 - 10.77;
    let expected_bt_105 = ((1.438_774_94 * 949.97)
        / (1.0 + 1.191_042_97e-5 * 949.97_f64.powi(3) / rad_105).ln()
        - 0.3644)
        / 0.9990;
    assert!((ir105_lut.calibrate_pixel(2000) - expected_bt_105 as f32).abs() < 1e-3);
    assert!(ir105_lut.calibrate_pixel(5_000).is_nan());

    // Verify dual-gain cold vs warm calibration + radiance unit conversion for ir_38.
    let ir38_bt_lut = store
        .open_band(&ir38)
        .unwrap()
        .build_calibrator(CalibMode::Nominal, CalibrationTarget::Physical)
        .unwrap();
    let ir38_rad_lut = store
        .open_band(&ir38)
        .unwrap()
        .build_calibrator(CalibMode::Nominal, CalibrationTarget::Radiance)
        .unwrap();
    let bt_cold = ir38_bt_lut.calibrate_pixel(2000);
    let bt_warm = ir38_bt_lut.calibrate_pixel(5000);
    let rad_warm_wn = 0.024 * 5000.0 - 94.0;
    let expected_bt_warm = ((1.438_774_94 * 2644.33)
        / (1.0 + 1.191_042_97e-5 * 2644.33_f64.powi(3) / rad_warm_wn).ln()
        - 2.2584)
        / 0.9967;
    assert!(bt_warm > bt_cold && bt_warm > 300.0);
    assert!((bt_warm - expected_bt_warm as f32).abs() < 1e-3);
    assert!((ir38_rad_lut.calibrate_pixel(5000) - (rad_warm_wn * 0.6972) as f32).abs() < 1e-4);
    assert!(ir38_bt_lut.calibrate_pixel(9000).is_nan());

    // All 18 built-in FCI recipes must load and validate cleanly.
    let reg = RecipeRegistry::builtin_for(SensorKind::Fci).unwrap();
    assert_eq!(reg.list().len(), 18);
    assert!(reg.get("true_color").is_ok());
    assert!(reg.get("dust").is_ok());
    assert!(reg.get("airmass").is_ok());
    assert!(reg.get("fire_temperature").is_ok());
}

#[test]
fn test_real_meteosat12_fci_dataset_if_present() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(
        "../../data/meteosat/W_XX-EUMETSAT-Darmstadt,IMG+SAT,MTI1+FCI-1C-RRAD-FDHSI-FD--x-x---x_C_EUMT_20251215090305_IDPFI_OPE_20251215090007_20251215090923_N__O_0055_0000",
    );
    if !dir.is_dir() {
        eprintln!("skipping real Meteosat-12 test: {} not present", dir.display());
        return;
    }

    let scene = Scene::open(&dir).expect("Scene::open Meteosat-12 FCI dir");
    let ds = scene.dataset();
    assert_eq!(ds.sensor(), SensorKind::Fci);
    assert_eq!(ds.platform(), "MTG-I1");
    assert_eq!(ds.available_bands().len(), 16);

    let utc = mjd_to_utc_string(ds.obs_time_midpoint_mjd());
    assert!(utc.starts_with("2025-12-15T09:0"), "unexpected UTC {utc}");
    assert!((ds.satellite_position().lon_deg - 0.0).abs() < 1e-4);

    let v06 = BandKey::new("vis_06");
    let ir105 = BandKey::new("ir_105");
    let v06_meta = ds.band_meta(&v06).unwrap();
    let ir105_meta = ds.band_meta(&ir105).unwrap();
    assert_eq!((v06_meta.area.width(), v06_meta.area.height()), (11_136, 11_136));
    assert_eq!((ir105_meta.area.width(), ir105_meta.area.height()), (5_568, 5_568));
    assert_eq!(v06_meta.nominal_resolution_m, 1000);
    assert_eq!(ir105_meta.nominal_resolution_m, 2000);

    let geos = ir105_meta.area.projection().as_geos().unwrap();
    assert_eq!(geos.sweep(), SweepAxis::Y);
    let ext = ir105_meta.area.extent();
    assert!((ext[0] - (-5_568_000.0)).abs() < 1500.0, "unexpected extent {ext:?}");
    assert!((ext[1] - (-5_568_000.0)).abs() < 1500.0, "unexpected extent {ext:?}");
    assert!((ext[2] - 5_568_000.0).abs() < 1500.0, "unexpected extent {ext:?}");
    assert!((ext[3] - 5_568_000.0).abs() < 1500.0, "unexpected extent {ext:?}");

    // Verify space corner is NaN and interior ir_105 BT is physically realistic.
    let store = BandStore::new(
        scene.dataset_arc(),
        BandStoreMode::ChunkCached {
            lru_budget_bytes: DEFAULT_LRU_BUDGET_BYTES,
        },
    );
    let ir_lut = store
        .open_band(&ir105)
        .unwrap()
        .build_calibrator(CalibMode::Nominal, CalibrationTarget::Physical)
        .unwrap();
    let mut corner = [0u16; 1];
    store.read_rect(&ir105, 0, 0, 1, 1, &mut corner).unwrap();
    assert!(ir_lut.calibrate_pixel(corner[0]).is_nan(), "space corner should be NaN");

    let mut center_buf = vec![0u16; 64 * 64];
    store
        .read_rect(&ir105, 2750, 2750, 64, 64, &mut center_buf)
        .unwrap();
    let mut valid = 0usize;
    for &dn in &center_buf {
        let bt = ir_lut.calibrate_pixel(dn);
        if bt.is_finite() {
            assert!((170.0..340.0).contains(&bt), "unrealistic ir_105 BT {bt} K");
            valid += 1;
        }
    }
    assert!(valid > 3500, "expected mostly valid interior pixels, got {valid}");

    // Empirical East/West sunlit orientation check on vis_06 at 09:00 UTC in northern subtropics.
    // East (Arabia/East Africa, x~8500..9000) is in bright mid-morning sun;
    // far West (Atlantic, x~1500..2000) is near the morning terminator and much dimmer.
    let v06_lut = store
        .open_band(&v06)
        .unwrap()
        .build_calibrator(CalibMode::Nominal, CalibrationTarget::Physical)
        .unwrap();
    let mean_refl = |x0: usize, y0: usize| {
        let mut buf = vec![0u16; 128 * 128];
        store.read_rect(&v06, x0, y0, 128, 128, &mut buf).unwrap();
        let (mut sum, mut cnt) = (0.0f64, 0usize);
        for &dn in &buf {
            let r = v06_lut.calibrate_pixel(dn);
            if r.is_finite() {
                sum += r as f64;
                cnt += 1;
            }
        }
        assert!(cnt > 1000, "too few valid pixels at ({x0},{y0}): {cnt}");
        sum / (cnt as f64)
    };
    let west_mean = mean_refl(1500, 3000);
    let east_mean = mean_refl(8500, 3000);
    assert!(
        east_mean > west_mean + 5.0,
        "expected East sunlit side brighter than West at 09:00Z (east={east_mean:.2}%, west={west_mean:.2}%)"
    );

    // Render 256x256 EPSG:4326 Europe/Africa crops for key composites.
    let out_dir = tempfile::tempdir().unwrap();
    let target = AreaDefinition::from_lonlat_bbox(
        "europe_africa",
        "EPSG:4326",
        [-10.0, 10.0, 35.0, 50.0],
        256,
        256,
    )
    .unwrap();
    let opts = RenderOptions {
        target_area: Some(target),
        rayleigh_mode: RayleighMode::AnalyticOnly,
        ..RenderOptions::default()
    };
    for comp in ["true_color", "dust", "airmass", "day_microphysics", "fire_temperature"] {
        let out_path = out_dir.path().join(format!("{comp}.tif"));
        let report = scene
            .render(comp, &out_path, &opts)
            .unwrap_or_else(|e| panic!("failed to render {comp}: {e}"));
        assert_eq!((report.width, report.height), (256, 256));
        assert!(out_path.metadata().unwrap().len() > 1024, "tiny TIFF for {comp}");
    }
}

#[test]
fn test_fci_rejects_inconsistent_chunk_metadata() {
    let dir = tempfile::tempdir().unwrap();
    let base = FciChunkSpec { start_row_1: 1, end_row_1: 6, ..Default::default() };
    let c1 = write_vis06_chunk(dir.path(), "chunk1.nc", &base);
    let c2_ok = write_vis06_chunk(dir.path(), "chunk2_ok.nc", &FciChunkSpec { start_row_1: 7, end_row_1: 12, ..Default::default() });
    assert!(FciDataset::from_files(&[c1.clone(), c2_ok]).is_ok());

    let cases = [
        ("scale_factor", FciChunkSpec { start_row_1: 7, end_row_1: 12, scale_factor: 0.008, ..Default::default() }),
        ("flip_y", FciChunkSpec { start_row_1: 7, end_row_1: 12, y_scale_sign: -1.0, ..Default::default() }),
        ("fill_value", FciChunkSpec { start_row_1: 7, end_row_1: 12, fill_value: 65_534, ..Default::default() }),
        ("valid_range", FciChunkSpec { start_row_1: 7, end_row_1: 12, valid_range: [0, 2047], ..Default::default() }),
        ("signed_raw", FciChunkSpec { start_row_1: 7, end_row_1: 12, signed_i16: true, ..Default::default() }),
    ];

    for (expected_field, spec) in cases {
        let c2 = write_vis06_chunk(dir.path(), &format!("chunk2_bad_{expected_field}.nc"), &spec);
        let err = FciDataset::from_files(&[c1.clone(), c2])
            .expect_err(&format!("expected mismatch error for {expected_field}"));
        assert!(
            matches!(err, composat::ComposatError::Hdf5 { ref message, .. } if message.contains(expected_field)),
            "expected Hdf5 error mentioning '{expected_field}', got: {err:?}"
        );
    }
}

#[test]
fn test_fci_signed_fill_value_incomplete_coverage() {
    let dir = tempfile::tempdir().unwrap();
    let path = write_vis06_chunk(
        dir.path(),
        "signed_partial.nc",
        &FciChunkSpec {
            width: 8,
            full_height: 10,
            start_row_1: 1,
            end_row_1: 5,
            signed_i16: true,
            fill_value: -32_768,
            valid_range: [-10, 4095],
            add_offset: 0.0,
            ..Default::default()
        },
    );

    let ds = Arc::new(FciDataset::from_files(&[path]).unwrap());
    let key = BandKey::new("vis_06");
    let entry = ds.bands().get(&key).unwrap();
    assert_eq!(entry.fill_value_u16, (-32_768_i16) as u16);
    assert!(!entry.is_complete_coverage);

    let store = BandStore::new(ds, BandStoreMode::ChunkCached { lru_budget_bytes: 0 });
    let src = store.open_band(&key).unwrap();
    let lut = src.build_calibrator(CalibMode::Nominal, CalibrationTarget::Physical).unwrap();

    // flip_y = true: native rows 1..=5 map to bottom half (north-up rows 5..10).
    let mut raw = vec![0_u16; 8 * 10];
    src.read_rect_raw(0, 0, 8, 10, &mut raw).unwrap();
    assert_eq!(raw[0], (-32_768_i16) as u16);
    assert!(lut.calibrate_pixel(raw[0]).is_nan());
    assert!(lut.calibrate_pixel(raw[9 * 8]).is_finite());
    assert!(lut.calibrate_pixel((-1_i16) as u16).is_finite());
}

#[test]
fn test_fci_mixed_esd_units_and_fill_values() {
    let dir = tempfile::tempdir().unwrap();
    let (au_km, d1_au, d2_au) = (149_597_870.7_f64, 0.985_f64, 1.015_f64);
    let (valid_t1, valid_t2) = (819_104_600.0_f64, 819_104_800.0_f64);

    let c1 = write_vis06_chunk(
        dir.path(),
        "esd_km.nc",
        &FciChunkSpec {
            width: 8,
            full_height: 10,
            start_row_1: 1,
            end_row_1: 5,
            add_offset: 0.0,
            time_vals: vec![valid_t1, 999_999.0],
            time_fill: Some(999_999.0),
            esd: Some((vec![d1_au * au_km, 999_999.0], "km", Some(999_999.0))),
            ..Default::default()
        },
    );
    let c2 = write_vis06_chunk(
        dir.path(),
        "esd_au.nc",
        &FciChunkSpec {
            width: 8,
            full_height: 10,
            start_row_1: 6,
            end_row_1: 10,
            add_offset: 0.0,
            time_vals: vec![valid_t2],
            time_fill: Some(999_999.0),
            esd: Some((vec![d2_au], "AU", Some(999_999.0))),
            ..Default::default()
        },
    );

    let ds = FciDataset::from_files(&[c1, c2]).unwrap();
    let entry = ds.bands().get(&BandKey::new("vis_06")).unwrap();
    let expected_au = 0.5 * (d1_au + d2_au);
    assert!((entry.calib.earth_sun_distance_au - expected_au).abs() < 1e-6);
    let expected_mjd = 51_544.0 + 0.5 * (valid_t1 + valid_t2) / 86_400.0;
    assert!((ds.obs_time_midpoint_mjd() - expected_mjd).abs() < 1e-9);
}

#[test]
fn test_fci_rejects_invalid_valid_range_and_row_bounds() {
    let dir = tempfile::tempdir().unwrap();
    let base = || FciChunkSpec { width: 8, full_height: 10, start_row_1: 1, end_row_1: 5, add_offset: 0.0, ..Default::default() };
    let cases = [
        ("x_neg_hi", FciChunkSpec { x_valid_range: Some([-5, -1]), ..base() }),
        ("x_zero_hi", FciChunkSpec { x_valid_range: Some([0, 0]), ..base() }),
        ("y_neg_hi", FciChunkSpec { y_valid_range: Some([1, -4]), ..base() }),
        ("y_zero_hi", FciChunkSpec { y_valid_range: Some([0, 0]), ..base() }),
        ("row_exceeds_max", FciChunkSpec { pos_row_override: Some((2_000_000.0, None)), ..base() }),
        ("row_matches_fill", FciChunkSpec { pos_row_override: Some((5.0, Some(5.0))), ..base() }),
        ("end_row_exceeds_y_height", FciChunkSpec { y_valid_range: Some([1, 4]), ..base() }),
    ];

    for (label, spec) in cases {
        let p = write_vis06_chunk(dir.path(), &format!("{label}.nc"), &spec);
        let err = FciDataset::from_files(&[p]).expect_err(&format!("expected error for {label}"));
        assert!(matches!(err, composat::ComposatError::Hdf5 { .. }), "expected Hdf5 for {label}, got {err:?}");
    }
}

#[test]
fn test_fci_platform_and_product_id_consistency() {
    let dir = tempfile::tempdir().unwrap();
    let mk = |name, platform, product_id, width, full_height, start_row_1, end_row_1| {
        write_vis06_chunk(
            dir.path(),
            name,
            &FciChunkSpec { platform, product_id, width, full_height, start_row_1, end_row_1, add_offset: 0.0, ..Default::default() },
        )
    };
    let fdhsi = mk("fdhsi_1.nc", "MTI1", "FCI-1C-RRAD-FDHSI-FD", 16, 12, 1, 6);
    let hrfi_larger = mk("hrfi_large.nc", "MTI1", "FCI-1C-RRAD-HRFI-FD", 32, 24, 1, 24);

    for (file, plat, prod, expected) in [
        ("mti2.nc", "MTI2", "FCI-1C-RRAD-FDHSI-FD", "platform"),
        ("q4.nc", "MTI1", "FCI-1C-RRAD-FDHSI-Q4", "product_id"),
        ("hrfi_same_dims.nc", "MTI1", "FCI-1C-RRAD-HRFI-FD", "product_id"),
    ] {
        let bad = mk(file, plat, prod, 16, 12, 7, 12);
        let err = FciDataset::from_files(&[fdhsi.clone(), bad]).unwrap_err();
        assert!(err.to_string().contains(expected), "expected {expected} mismatch, got: {err}");
    }

    // Coexisting FDHSI (16x12) and HRFI (32x24) succeed and produce vis_06 + vis_06_fdhsi.
    let ds = FciDataset::from_files(&[fdhsi, hrfi_larger]).unwrap();
    let keys: Vec<String> = ds.available_bands().into_iter().map(|b| b.to_string()).collect();
    assert!(keys.contains(&"vis_06".to_string()) && keys.contains(&"vis_06_fdhsi".to_string()), "got keys: {keys:?}");
}
