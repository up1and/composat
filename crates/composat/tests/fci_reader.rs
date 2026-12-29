use std::f64::consts::PI;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};

use hdf5_writer::{
    AttributeBuilder, DatasetBuilder, FilterDescription, Hdf5Builder, WriteOptions, FILTER_DEFLATE,
};
use composat::band::{CalibrationTarget, PhysicalQuantity};
use composat::geo::SweepAxis;
use composat::reader::fci::FciDataset;
use composat::reader::{mjd_to_utc_string, BandAccessPattern};
use composat::store::{BandStore, BlockCacheKey, SharedBlockCache, DEFAULT_LRU_BUDGET_BYTES};
use composat::{
    AreaDefinition, BandKey, BandStoreMode, CalibMode, RayleighMode, RecipeRegistry, RenderOptions,
    SatelliteDataset, Scene, SensorKind,
};

const NC_FILL_F32: f64 = 9.969_209_97e36;

#[allow(clippy::too_many_arguments)]
fn build_synthetic_fci_chunk(
    path: &Path,
    width: usize,
    full_height: usize,
    start_row_1: usize,
    end_row_1: usize,
    step_rad: f64,
    time_sec: f64,
    esd_km: f64,
    vis06_dn: &[u16],
    ir38_dn: &[u16],
    ir105_dn: &[u16],
) {
    let chunk_h = end_row_1 - start_row_1 + 1;
    assert_eq!(vis06_dn.len(), chunk_h * width);
    assert_eq!(ir38_dn.len(), chunk_h * width);
    assert_eq!(ir105_dn.len(), chunk_h * width);

    let x_raw: Vec<i16> = (1..=width).map(|i| i as i16).collect();
    let y_raw: Vec<i16> = (start_row_1..=end_row_1).map(|i| i as i16).collect();
    // FCI convention: x_scale < 0 (positive-West azimuth), y_scale > 0 (South-to-North).
    let half_w = 0.5 * ((width + 1) as f64) * step_rad;
    let half_h = 0.5 * ((full_height + 1) as f64) * step_rad;

    let mut fb = Hdf5Builder::new()
        .attribute(AttributeBuilder::fixed_string("platform", "MTI1"))
        .attribute(AttributeBuilder::fixed_string(
            "product_id",
            "FCI-1C-RRAD-FDHSI-FD",
        ))
        .attribute(AttributeBuilder::fixed_string(
            "time_coverage_start",
            "20251215090400",
        ))
        .attribute(AttributeBuilder::fixed_string(
            "time_coverage_end",
            "20251215090400",
        ))
        .dataset(DatasetBuilder::typed_data("time", vec![1], &[time_sec]).unwrap())
        .dataset(
            DatasetBuilder::typed_data("state/celestial/earth_sun_distance", vec![1], &[esd_km])
                .unwrap()
                .attribute(AttributeBuilder::fixed_string("units", "km")),
        )
        .dataset(
            DatasetBuilder::typed_data("data/mtg_geos_projection", vec![1], &[0_i32])
                .unwrap()
                .attribute(
                    AttributeBuilder::scalar("longitude_of_projection_origin", 0.0_f64).unwrap(),
                )
                .attribute(
                    AttributeBuilder::scalar("perspective_point_height", 35_786_400.0_f64)
                        .unwrap(),
                )
                .attribute(AttributeBuilder::scalar("semi_major_axis", 6_378_137.0_f64).unwrap())
                .attribute(
                    AttributeBuilder::scalar("semi_minor_axis", 6_356_752.31424518_f64).unwrap(),
                )
                .attribute(AttributeBuilder::fixed_string("sweep_angle_axis", "y")),
        );

    let add_channel = |mut fb: Hdf5Builder,
                       name: &str,
                       dn: &[u16],
                       scale: f64,
                       offset: f64,
                       warm_scale: f64,
                       warm_offset: f64,
                       valid_max: i64,
                       cold_max: i64,
                       irrad: f64,
                       vc: f64,
                       a: f64,
                       b: f64,
                       c1: f64,
                       c2: f64,
                       uconv: f64| {
        let p = format!("data/{name}/measured");
        fb = fb
            .dataset(
                DatasetBuilder::typed_data(
                    format!("{p}/start_position_row"),
                    vec![1],
                    &[start_row_1 as u16],
                )
                .unwrap(),
            )
            .dataset(
                DatasetBuilder::typed_data(
                    format!("{p}/end_position_row"),
                    vec![1],
                    &[end_row_1 as u16],
                )
                .unwrap(),
            )
            .dataset(
                DatasetBuilder::typed_data(format!("{p}/x"), vec![width as u64], &x_raw)
                    .unwrap()
                    .attribute(AttributeBuilder::scalar("scale_factor", -step_rad).unwrap())
                    .attribute(AttributeBuilder::scalar("add_offset", half_w).unwrap())
                    .attribute(
                        AttributeBuilder::vector("valid_range", &[1_i64, width as i64]).unwrap(),
                    ),
            )
            .dataset(
                DatasetBuilder::typed_data(format!("{p}/y"), vec![chunk_h as u64], &y_raw)
                    .unwrap()
                    .attribute(AttributeBuilder::scalar("scale_factor", step_rad).unwrap())
                    .attribute(AttributeBuilder::scalar("add_offset", -half_h).unwrap())
                    .attribute(
                        AttributeBuilder::vector("valid_range", &[1_i64, full_height as i64])
                            .unwrap(),
                    ),
            )
            .dataset(
                DatasetBuilder::typed_data(
                    format!("{p}/effective_radiance"),
                    vec![chunk_h as u64, width as u64],
                    dn,
                )
                .unwrap()
                .chunked(vec![chunk_h.min(4) as u64, width.min(8) as u64])
                .filter(FilterDescription {
                    id: FILTER_DEFLATE,
                    name: None,
                    client_data: vec![1],
                })
                .attribute(AttributeBuilder::scalar("scale_factor", scale).unwrap())
                .attribute(AttributeBuilder::scalar("add_offset", offset).unwrap())
                .attribute(AttributeBuilder::scalar("warm_scale_factor", warm_scale).unwrap())
                .attribute(AttributeBuilder::scalar("warm_add_offset", warm_offset).unwrap())
                .attribute(AttributeBuilder::scalar("_FillValue", 65_535_i64).unwrap())
                .attribute(AttributeBuilder::vector("valid_range", &[0_i64, valid_max]).unwrap())
                .attribute(
                    AttributeBuilder::vector("valid_cold_range", &[0_i64, cold_max]).unwrap(),
                ),
            )
            .dataset(
                DatasetBuilder::typed_data(
                    format!("{p}/channel_effective_solar_irradiance"),
                    vec![1],
                    &[irrad],
                )
                .unwrap()
                .attribute(AttributeBuilder::scalar("_FillValue", NC_FILL_F32).unwrap()),
            )
            .dataset(
                DatasetBuilder::typed_data(
                    format!("{p}/radiance_to_bt_conversion_coefficient_wavenumber"),
                    vec![1],
                    &[vc],
                )
                .unwrap()
                .attribute(AttributeBuilder::scalar("_FillValue", NC_FILL_F32).unwrap()),
            )
            .dataset(
                DatasetBuilder::typed_data(
                    format!("{p}/radiance_to_bt_conversion_coefficient_a"),
                    vec![1],
                    &[a],
                )
                .unwrap()
                .attribute(AttributeBuilder::scalar("_FillValue", NC_FILL_F32).unwrap()),
            )
            .dataset(
                DatasetBuilder::typed_data(
                    format!("{p}/radiance_to_bt_conversion_coefficient_b"),
                    vec![1],
                    &[b],
                )
                .unwrap()
                .attribute(AttributeBuilder::scalar("_FillValue", NC_FILL_F32).unwrap()),
            )
            .dataset(
                DatasetBuilder::typed_data(
                    format!("{p}/radiance_to_bt_conversion_constant_c1"),
                    vec![1],
                    &[c1],
                )
                .unwrap()
                .attribute(AttributeBuilder::scalar("_FillValue", NC_FILL_F32).unwrap()),
            )
            .dataset(
                DatasetBuilder::typed_data(
                    format!("{p}/radiance_to_bt_conversion_constant_c2"),
                    vec![1],
                    &[c2],
                )
                .unwrap()
                .attribute(AttributeBuilder::scalar("_FillValue", NC_FILL_F32).unwrap()),
            )
            .dataset(
                DatasetBuilder::typed_data(
                    format!("{p}/radiance_unit_conversion_coefficient"),
                    vec![1],
                    &[uconv],
                )
                .unwrap()
                .attribute(AttributeBuilder::scalar("_FillValue", NC_FILL_F32).unwrap()),
            );
        fb
    };

    fb = add_channel(
        fb,
        "vis_06",
        vis06_dn,
        0.007,
        -1.4,
        0.0,
        0.0,
        4095,
        4095,
        65.7,
        NC_FILL_F32,
        NC_FILL_F32,
        NC_FILL_F32,
        NC_FILL_F32,
        NC_FILL_F32,
        24.666,
    );
    fb = add_channel(
        fb,
        "ir_38",
        ir38_dn,
        0.0012,
        -0.25,
        0.024,
        -94.0,
        8191,
        4095,
        15.37,
        2644.33,
        0.9967,
        2.2584,
        1.191_042_97e-5,
        1.438_774_94,
        0.6972,
    );
    fb = add_channel(
        fb,
        "ir_105",
        ir105_dn,
        0.0528,
        -10.77,
        1.0,
        0.0,
        4095,
        4095,
        NC_FILL_F32,
        949.97,
        0.9990,
        0.3644,
        1.191_042_97e-5,
        1.438_774_94,
        0.08997,
    );

    let bytes = fb
        .into_plan()
        .expect("plan synthetic FCI HDF5 file")
        .encode(WriteOptions::default())
        .expect("encode synthetic FCI HDF5 file");
    std::fs::write(path, bytes).expect("write synthetic FCI HDF5 file");
}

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

    build_synthetic_fci_chunk(&chunk1_path, w, full_h, 1, 5, step_rad, time_sec, esd_km, &v1, &i38_1, &i105_1);
    build_synthetic_fci_chunk(&chunk2_path, w, full_h, 7, 12, step_rad, time_sec, esd_km, &v2, &i38_2, &i105_2);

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
    assert!(s1.segments_decompressed > 0);
    // Repeat read hits LRU with zero additional decompressions.
    store.read_rect(&vis06, 0, 0, w, full_h, &mut raw_v06).unwrap();
    let s2 = store.stats();
    assert_eq!(s2.segments_decompressed, s1.segments_decompressed);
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
fn test_shared_block_cache_single_flight_deduplication() {
    let cache = Arc::new(SharedBlockCache::new(1024 * 1024));
    let key = BlockCacheKey {
        band_slot: 3,
        part_idx: 7,
        block_idx: 1,
    };
    let n_threads = 8usize;
    let barrier = Arc::new(Barrier::new(n_threads));
    let load_count = Arc::new(AtomicUsize::new(0));
    let expected: Arc<[u16]> = Arc::from(vec![42u16; 256]);

    let handles: Vec<_> = (0..n_threads)
        .map(|_| {
            let cache = Arc::clone(&cache);
            let barrier = Arc::clone(&barrier);
            let load_count = Arc::clone(&load_count);
            let expected = Arc::clone(&expected);
            std::thread::spawn(move || {
                barrier.wait();
                let (data, _hit) = cache
                    .get_or_load(key, || {
                        load_count.fetch_add(1, Ordering::SeqCst);
                        std::thread::sleep(std::time::Duration::from_millis(25));
                        Ok(Arc::clone(&expected))
                    })
                    .expect("get_or_load succeeded");
                data
            })
        })
        .collect();

    for h in handles {
        let data = h.join().expect("worker thread completed");
        assert_eq!(&*data, &*expected);
    }
    assert_eq!(
        load_count.load(Ordering::SeqCst),
        1,
        "expected concurrent misses on same key to invoke loader exactly once"
    );
}

#[derive(Clone, Copy)]
struct Vis06ChunkSpec {
    y_scale_sign: f64,
    scale_factor: f64,
    add_offset: f64,
    warm_scale: f64,
    fill_value: i64,
    valid_max: i64,
    signed_i16: bool,
}

impl Default for Vis06ChunkSpec {
    fn default() -> Self {
        Self {
            y_scale_sign: 1.0,
            scale_factor: 0.007,
            add_offset: -1.4,
            warm_scale: 0.0,
            fill_value: 65_535,
            valid_max: 4095,
            signed_i16: false,
        }
    }
}

fn write_single_channel_fci_chunk(
    path: &Path,
    width: usize,
    full_height: usize,
    start_row_1: usize,
    end_row_1: usize,
    spec: Vis06ChunkSpec,
) {
    let chunk_h = end_row_1 - start_row_1 + 1;
    let step_rad = 2.794_357_632_339_99e-5;
    let x_raw: Vec<i16> = (1..=width).map(|i| i as i16).collect();
    let y_raw: Vec<i16> = (start_row_1..=end_row_1).map(|i| i as i16).collect();
    let half_w = 0.5 * ((width + 1) as f64) * step_rad;
    let half_h = 0.5 * ((full_height + 1) as f64) * step_rad;
    let y_scale = spec.y_scale_sign * step_rad;
    let y_off = if y_scale > 0.0 {
        -half_h
    } else {
        half_h
    };
    let p = "data/vis_06/measured";

    let rad_ds = if spec.signed_i16 {
        let dn = vec![100_i16; chunk_h * width];
        DatasetBuilder::typed_data(
            format!("{p}/effective_radiance"),
            vec![chunk_h as u64, width as u64],
            &dn,
        )
        .unwrap()
    } else {
        let dn = vec![100_u16; chunk_h * width];
        DatasetBuilder::typed_data(
            format!("{p}/effective_radiance"),
            vec![chunk_h as u64, width as u64],
            &dn,
        )
        .unwrap()
    }
    .attribute(AttributeBuilder::scalar("scale_factor", spec.scale_factor).unwrap())
    .attribute(AttributeBuilder::scalar("add_offset", spec.add_offset).unwrap())
    .attribute(AttributeBuilder::scalar("warm_scale_factor", spec.warm_scale).unwrap())
    .attribute(AttributeBuilder::scalar("warm_add_offset", 0.0_f64).unwrap())
    .attribute(AttributeBuilder::scalar("_FillValue", spec.fill_value).unwrap())
    .attribute(AttributeBuilder::vector("valid_range", &[0_i64, spec.valid_max]).unwrap())
    .attribute(AttributeBuilder::vector("valid_cold_range", &[0_i64, 4095_i64]).unwrap());

    let fb = Hdf5Builder::new()
        .attribute(AttributeBuilder::fixed_string("platform", "MTI1"))
        .attribute(AttributeBuilder::fixed_string(
            "product_id",
            "FCI-1C-RRAD-FDHSI-FD",
        ))
        .attribute(AttributeBuilder::fixed_string(
            "time_coverage_start",
            "20251215090400",
        ))
        .attribute(AttributeBuilder::fixed_string(
            "time_coverage_end",
            "20251215090400",
        ))
        .dataset(DatasetBuilder::typed_data("time", vec![1], &[819_104_640.0_f64]).unwrap())
        .dataset(
            DatasetBuilder::typed_data("data/mtg_geos_projection", vec![1], &[0_i32])
                .unwrap()
                .attribute(
                    AttributeBuilder::scalar("longitude_of_projection_origin", 0.0_f64).unwrap(),
                )
                .attribute(
                    AttributeBuilder::scalar("perspective_point_height", 35_786_400.0_f64)
                        .unwrap(),
                )
                .attribute(AttributeBuilder::scalar("semi_major_axis", 6_378_137.0_f64).unwrap())
                .attribute(
                    AttributeBuilder::scalar("semi_minor_axis", 6_356_752.31424518_f64).unwrap(),
                )
                .attribute(AttributeBuilder::fixed_string("sweep_angle_axis", "y")),
        )
        .dataset(
            DatasetBuilder::typed_data(
                format!("{p}/start_position_row"),
                vec![1],
                &[start_row_1 as u16],
            )
            .unwrap(),
        )
        .dataset(
            DatasetBuilder::typed_data(
                format!("{p}/end_position_row"),
                vec![1],
                &[end_row_1 as u16],
            )
            .unwrap(),
        )
        .dataset(
            DatasetBuilder::typed_data(format!("{p}/x"), vec![width as u64], &x_raw)
                .unwrap()
                .attribute(AttributeBuilder::scalar("scale_factor", -step_rad).unwrap())
                .attribute(AttributeBuilder::scalar("add_offset", half_w).unwrap())
                .attribute(
                    AttributeBuilder::vector("valid_range", &[1_i64, width as i64]).unwrap(),
                ),
        )
        .dataset(
            DatasetBuilder::typed_data(format!("{p}/y"), vec![chunk_h as u64], &y_raw)
                .unwrap()
                .attribute(AttributeBuilder::scalar("scale_factor", y_scale).unwrap())
                .attribute(AttributeBuilder::scalar("add_offset", y_off).unwrap())
                .attribute(
                    AttributeBuilder::vector("valid_range", &[1_i64, full_height as i64]).unwrap(),
                ),
        )
        .dataset(rad_ds)
        .dataset(
            DatasetBuilder::typed_data(
                format!("{p}/channel_effective_solar_irradiance"),
                vec![1],
                &[65.7_f64],
            )
            .unwrap(),
        )
        .dataset(
            DatasetBuilder::typed_data(
                format!("{p}/radiance_unit_conversion_coefficient"),
                vec![1],
                &[24.666_f64],
            )
            .unwrap(),
        );

    let bytes = fb
        .into_plan()
        .expect("plan synthetic single-channel FCI chunk")
        .encode(WriteOptions::default())
        .expect("encode synthetic single-channel FCI chunk");
    std::fs::write(path, bytes).expect("write synthetic single-channel FCI chunk");
}

#[test]
fn test_fci_rejects_inconsistent_chunk_metadata() {
    let dir = tempfile::tempdir().unwrap();
    let w = 16usize;
    let full_h = 12usize;
    let c1 = dir.path().join("chunk1.nc");
    let base = Vis06ChunkSpec::default();
    write_single_channel_fci_chunk(&c1, w, full_h, 1, 6, base);

    // Consistent pair succeeds.
    let c2_ok = dir.path().join("chunk2_ok.nc");
    write_single_channel_fci_chunk(&c2_ok, w, full_h, 7, 12, base);
    assert!(FciDataset::from_files(&[c1.clone(), c2_ok]).is_ok());

    let cases = [
        (
            "scale_factor",
            Vis06ChunkSpec {
                scale_factor: 0.008,
                ..base
            },
        ),
        (
            "flip_y",
            Vis06ChunkSpec {
                y_scale_sign: -1.0,
                ..base
            },
        ),
        (
            "fill_value",
            Vis06ChunkSpec {
                fill_value: 65_534,
                ..base
            },
        ),
        (
            "valid_range",
            Vis06ChunkSpec {
                valid_max: 2047,
                ..base
            },
        ),
        (
            "signed_raw",
            Vis06ChunkSpec {
                signed_i16: true,
                ..base
            },
        ),
    ];

    for (expected_field, spec) in cases {
        let c2 = dir.path().join(format!("chunk2_bad_{expected_field}.nc"));
        write_single_channel_fci_chunk(&c2, w, full_h, 7, 12, spec);
        let err = FciDataset::from_files(&[c1.clone(), c2])
            .expect_err(&format!("expected mismatch error for {expected_field}"));
        match err {
            composat::ComposatError::Hdf5 { message, .. } => assert!(
                message.contains(expected_field),
                "expected error mentioning '{expected_field}', got: {message}"
            ),
            other => panic!("expected ComposatError::Hdf5 for {expected_field}, got: {other:?}"),
        }
    }
}

struct CustomVis06Chunk<'a> {
    platform: &'a str,
    product_id: &'a str,
    width: usize,
    full_height: usize,
    start_row_1: usize,
    end_row_1: usize,
    pos_row_override: Option<(f64, Option<f64>)>,
    x_valid_range: [i64; 2],
    y_valid_range: [i64; 2],
    signed_i16: bool,
    fill_value: i64,
    valid_range: [i64; 2],
    time_vals: Vec<f64>,
    time_fill: Option<f64>,
    esd: Option<(Vec<f64>, &'a str, Option<f64>)>,
}

fn write_custom_vis06_chunk(path: &Path, spec: &CustomVis06Chunk<'_>) {
    let chunk_h = spec.end_row_1 - spec.start_row_1 + 1;
    let step_rad = 2.794_357_632_339_99e-5;
    let x_raw: Vec<i16> = (1..=spec.width).map(|i| i as i16).collect();
    let y_raw: Vec<i16> = (spec.start_row_1..=spec.end_row_1)
        .map(|i| i as i16)
        .collect();
    let half_w = 0.5 * ((spec.width + 1) as f64) * step_rad;
    let half_h = 0.5 * ((spec.full_height + 1) as f64) * step_rad;
    let p = "data/vis_06/measured";

    let mut time_ds =
        DatasetBuilder::typed_data("time", vec![spec.time_vals.len() as u64], &spec.time_vals)
            .unwrap();
    if let Some(fill) = spec.time_fill {
        time_ds = time_ds.attribute(AttributeBuilder::scalar("_FillValue", fill).unwrap());
    }

    let rad_ds = if spec.signed_i16 {
        let dn = vec![100_i16; chunk_h * spec.width];
        DatasetBuilder::typed_data(
            format!("{p}/effective_radiance"),
            vec![chunk_h as u64, spec.width as u64],
            &dn,
        )
        .unwrap()
    } else {
        let dn = vec![100_u16; chunk_h * spec.width];
        DatasetBuilder::typed_data(
            format!("{p}/effective_radiance"),
            vec![chunk_h as u64, spec.width as u64],
            &dn,
        )
        .unwrap()
    }
    .attribute(AttributeBuilder::scalar("scale_factor", 0.007_f64).unwrap())
    .attribute(AttributeBuilder::scalar("add_offset", 0.0_f64).unwrap())
    .attribute(AttributeBuilder::scalar("_FillValue", spec.fill_value).unwrap())
    .attribute(AttributeBuilder::vector("valid_range", &spec.valid_range).unwrap());

    let mut end_row_ds = match spec.pos_row_override {
        Some((val, _)) => DatasetBuilder::typed_data(
            format!("{p}/end_position_row"),
            vec![1],
            &[val],
        )
        .unwrap(),
        None => DatasetBuilder::typed_data(
            format!("{p}/end_position_row"),
            vec![1],
            &[spec.end_row_1 as u16],
        )
        .unwrap(),
    };
    if let Some((_, Some(fill))) = spec.pos_row_override {
        end_row_ds = end_row_ds.attribute(AttributeBuilder::scalar("_FillValue", fill).unwrap());
    }

    let mut fb = Hdf5Builder::new()
        .attribute(AttributeBuilder::fixed_string("platform", spec.platform))
        .attribute(AttributeBuilder::fixed_string(
            "product_id",
            spec.product_id,
        ))
        .attribute(AttributeBuilder::fixed_string(
            "time_coverage_start",
            "20251215090400",
        ))
        .attribute(AttributeBuilder::fixed_string(
            "time_coverage_end",
            "20251215090400",
        ))
        .dataset(time_ds)
        .dataset(
            DatasetBuilder::typed_data("data/mtg_geos_projection", vec![1], &[0_i32])
                .unwrap()
                .attribute(
                    AttributeBuilder::scalar("longitude_of_projection_origin", 0.0_f64).unwrap(),
                )
                .attribute(
                    AttributeBuilder::scalar("perspective_point_height", 35_786_400.0_f64)
                        .unwrap(),
                )
                .attribute(AttributeBuilder::scalar("semi_major_axis", 6_378_137.0_f64).unwrap())
                .attribute(
                    AttributeBuilder::scalar("semi_minor_axis", 6_356_752.31424518_f64).unwrap(),
                )
                .attribute(AttributeBuilder::fixed_string("sweep_angle_axis", "y")),
        )
        .dataset(
            DatasetBuilder::typed_data(
                format!("{p}/start_position_row"),
                vec![1],
                &[spec.start_row_1 as u16],
            )
            .unwrap(),
        )
        .dataset(end_row_ds)
        .dataset(
            DatasetBuilder::typed_data(format!("{p}/x"), vec![spec.width as u64], &x_raw)
                .unwrap()
                .attribute(AttributeBuilder::scalar("scale_factor", -step_rad).unwrap())
                .attribute(AttributeBuilder::scalar("add_offset", half_w).unwrap())
                .attribute(AttributeBuilder::vector("valid_range", &spec.x_valid_range).unwrap()),
        )
        .dataset(
            DatasetBuilder::typed_data(format!("{p}/y"), vec![chunk_h as u64], &y_raw)
                .unwrap()
                .attribute(AttributeBuilder::scalar("scale_factor", step_rad).unwrap())
                .attribute(AttributeBuilder::scalar("add_offset", -half_h).unwrap())
                .attribute(AttributeBuilder::vector("valid_range", &spec.y_valid_range).unwrap()),
        )
        .dataset(rad_ds)
        .dataset(
            DatasetBuilder::typed_data(
                format!("{p}/channel_effective_solar_irradiance"),
                vec![1],
                &[65.7_f64],
            )
            .unwrap(),
        )
        .dataset(
            DatasetBuilder::typed_data(
                format!("{p}/radiance_unit_conversion_coefficient"),
                vec![1],
                &[24.666_f64],
            )
            .unwrap(),
        );

    if let Some((ref vals, units, fill_opt)) = spec.esd {
        let mut esd_ds = DatasetBuilder::typed_data(
            "state/celestial/earth_sun_distance",
            vec![vals.len() as u64],
            vals,
        )
        .unwrap()
        .attribute(AttributeBuilder::fixed_string("units", units));
        if let Some(fill) = fill_opt {
            esd_ds = esd_ds.attribute(AttributeBuilder::scalar("_FillValue", fill).unwrap());
        }
        fb = fb.dataset(esd_ds);
    }

    let bytes = fb
        .into_plan()
        .expect("plan custom FCI chunk")
        .encode(WriteOptions::default())
        .expect("encode custom FCI chunk");
    std::fs::write(path, bytes).expect("write custom FCI chunk");
}

#[test]
fn test_fci_signed_fill_value_incomplete_coverage() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("signed_partial.nc");
    let spec = CustomVis06Chunk {
        platform: "MTI1",
        product_id: "FCI-1C-RRAD-FDHSI-FD",
        width: 8,
        full_height: 10,
        start_row_1: 1,
        end_row_1: 5,
        pos_row_override: None,
        x_valid_range: [1, 8],
        y_valid_range: [1, 10],
        signed_i16: true,
        fill_value: -32_768,
        valid_range: [-10, 4095],
        time_vals: vec![819_104_640.0],
        time_fill: None,
        esd: None,
    };
    write_custom_vis06_chunk(&path, &spec);

    let ds = Arc::new(FciDataset::from_files(&[path]).unwrap());
    let key = BandKey::new("vis_06");
    let entry = ds.bands().get(&key).unwrap();
    assert_eq!(entry.fill_value_u16, (-32_768_i16) as u16);
    assert!(!entry.is_complete_coverage);

    let store = BandStore::new(ds, BandStoreMode::ChunkCached { lru_budget_bytes: 0 });
    let src = store.open_band(&key).unwrap();
    let lut = src
        .build_calibrator(CalibMode::Nominal, CalibrationTarget::Physical)
        .unwrap();

    // flip_y = true: native rows 1..=5 map to the bottom half (north-up rows 5..10).
    // Top row (y=0) is uncovered and must be filled with -32768 -> NaN (not -1 -> valid).
    let mut raw = vec![0_u16; 8 * 10];
    src.read_rect_raw(0, 0, 8, 10, &mut raw).unwrap();
    assert_eq!(raw[0], (-32_768_i16) as u16);
    assert!(lut.calibrate_pixel(raw[0]).is_nan());
    // Covered pixel should calibrate cleanly.
    assert!(lut.calibrate_pixel(raw[9 * 8]).is_finite());
    // Also confirm dn = -1 is genuinely valid under valid_range [-10, 4095], proving why the bug mattered.
    assert!(lut.calibrate_pixel((-1_i16) as u16).is_finite());
}

#[test]
fn test_fci_mixed_esd_units_and_fill_values() {
    let dir = tempfile::tempdir().unwrap();
    let c1 = dir.path().join("esd_km.nc");
    let c2 = dir.path().join("esd_au.nc");
    let au_km = 149_597_870.7_f64;
    let d1_au = 0.985_f64;
    let d2_au = 1.015_f64;
    let valid_t1 = 819_104_600.0_f64;
    let valid_t2 = 819_104_800.0_f64;

    write_custom_vis06_chunk(
        &c1,
        &CustomVis06Chunk {
            platform: "MTI1",
            product_id: "FCI-1C-RRAD-FDHSI-FD",
            width: 8,
            full_height: 10,
            start_row_1: 1,
            end_row_1: 5,
            pos_row_override: None,
            x_valid_range: [1, 8],
            y_valid_range: [1, 10],
            signed_i16: false,
            fill_value: 65_535,
            valid_range: [0, 4095],
            time_vals: vec![valid_t1, 999_999.0],
            time_fill: Some(999_999.0),
            esd: Some((vec![d1_au * au_km, 999_999.0], "km", Some(999_999.0))),
        },
    );
    write_custom_vis06_chunk(
        &c2,
        &CustomVis06Chunk {
            platform: "MTI1",
            product_id: "FCI-1C-RRAD-FDHSI-FD",
            width: 8,
            full_height: 10,
            start_row_1: 6,
            end_row_1: 10,
            pos_row_override: None,
            x_valid_range: [1, 8],
            y_valid_range: [1, 10],
            signed_i16: false,
            fill_value: 65_535,
            valid_range: [0, 4095],
            time_vals: vec![valid_t2],
            time_fill: Some(999_999.0),
            esd: Some((vec![d2_au], "AU", Some(999_999.0))),
        },
    );

    let ds = FciDataset::from_files(&[c1, c2]).unwrap();
    let entry = ds.bands().get(&BandKey::new("vis_06")).unwrap();
    let expected_au = 0.5 * (d1_au + d2_au);
    assert!(
        (entry.calib.earth_sun_distance_au - expected_au).abs() < 1e-6,
        "expected {expected_au}, got {}",
        entry.calib.earth_sun_distance_au
    );
    let expected_mjd = 51_544.0 + 0.5 * (valid_t1 + valid_t2) / 86_400.0;
    assert!(
        (ds.obs_time_midpoint_mjd() - expected_mjd).abs() < 1e-9,
        "expected mjd {expected_mjd}, got {}",
        ds.obs_time_midpoint_mjd()
    );
}

#[test]
fn test_fci_rejects_invalid_valid_range_and_row_bounds() {
    let dir = tempfile::tempdir().unwrap();
    let base = || CustomVis06Chunk {
        platform: "MTI1",
        product_id: "FCI-1C-RRAD-FDHSI-FD",
        width: 8,
        full_height: 10,
        start_row_1: 1,
        end_row_1: 5,
        pos_row_override: None,
        x_valid_range: [1, 8],
        y_valid_range: [1, 10],
        signed_i16: false,
        fill_value: 65_535,
        valid_range: [0, 4095],
        time_vals: vec![819_104_640.0],
        time_fill: None,
        esd: None,
    };

    let cases = [
        ("x_neg_hi", {
            let mut s = base();
            s.x_valid_range = [-5, -1];
            s
        }),
        ("x_zero_hi", {
            let mut s = base();
            s.x_valid_range = [0, 0];
            s
        }),
        ("y_neg_hi", {
            let mut s = base();
            s.y_valid_range = [1, -4];
            s
        }),
        ("y_zero_hi", {
            let mut s = base();
            s.y_valid_range = [0, 0];
            s
        }),
        ("row_exceeds_max", {
            let mut s = base();
            s.pos_row_override = Some((2_000_000.0, None));
            s
        }),
        ("row_matches_fill", {
            let mut s = base();
            s.pos_row_override = Some((5.0, Some(5.0)));
            s
        }),
        ("end_row_exceeds_y_height", {
            let mut s = base();
            s.y_valid_range = [1, 4];
            s
        }),
    ];

    for (label, spec) in cases {
        let p = dir.path().join(format!("{label}.nc"));
        write_custom_vis06_chunk(&p, &spec);
        let err = FciDataset::from_files(&[p]).expect_err(&format!("expected error for {label}"));
        assert!(
            matches!(err, composat::ComposatError::Hdf5 { .. }),
            "expected ComposatError::Hdf5 for {label}, got {err:?}"
        );
    }
}

#[test]
fn test_fci_dual_gain_missing_warm_coeffs_returns_nan() {
    use composat::reader::fci::FciCalibParams;

    let cases = [
        ("none_scale", None, Some(-94.0)),
        ("zero_scale", Some(0.0), Some(-94.0)),
        ("nan_scale", Some(f64::NAN), Some(-94.0)),
        ("none_offset", Some(0.024), None),
    ];

    for (label, warm_scale_factor, warm_add_offset) in cases {
        let params = FciCalibParams {
            band: BandKey::new("ir_38"),
            is_vnir: false,
            central_wavelength_um: 3.8,
            scale_factor: 0.0012,
            add_offset: -0.25,
            warm_scale_factor,
            warm_add_offset,
            fill_value: Some(65_535),
            valid_range: Some((0, 8191)),
            valid_cold_range: Some((0, 4095)),
            signed_raw: false,
            radiance_unit_conversion: Some(0.6972),
            solar_irradiance: Some(15.37),
            earth_sun_distance_au: 1.0,
            vc: Some(2644.33),
            a: Some(0.9967),
            b: Some(2.2584),
            c1: Some(1.191_042_97e-5),
            c2: Some(1.438_774_94),
        };
        let lut = params
            .build_lut(CalibMode::Nominal, CalibrationTarget::Physical)
            .unwrap();
        assert!(
            lut.calibrate_pixel(2000).is_finite(),
            "{label}: cold-range pixel should calibrate"
        );
        assert!(
            lut.calibrate_pixel(4095).is_finite(),
            "{label}: cmax boundary pixel should calibrate with cold gain"
        );
        assert!(
            lut.calibrate_pixel(4096).is_nan(),
            "{label}: warm-range pixel without valid warm coefficients must be NaN"
        );
        assert!(
            lut.calibrate_pixel(6000).is_nan(),
            "{label}: warm-range pixel without valid warm coefficients must be NaN"
        );
    }
}

#[test]
fn test_fci_platform_and_product_id_consistency() {
    let dir = tempfile::tempdir().unwrap();
    let fdhsi = dir.path().join("fdhsi_1.nc");
    let diff_platform = dir.path().join("mti2.nc");
    let diff_product = dir.path().join("q4.nc");
    let hrfi_same_bucket = dir.path().join("hrfi_same_dims.nc");
    let hrfi_larger = dir.path().join("hrfi_large.nc");

    let base_chunk = |platform, product_id, width, full_height, start_row_1, end_row_1| {
        CustomVis06Chunk {
            platform,
            product_id,
            width,
            full_height,
            start_row_1,
            end_row_1,
            pos_row_override: None,
            x_valid_range: [1, width as i64],
            y_valid_range: [1, full_height as i64],
            signed_i16: false,
            fill_value: 65_535,
            valid_range: [0, 4095],
            time_vals: vec![819_104_640.0],
            time_fill: None,
            esd: None,
        }
    };

    write_custom_vis06_chunk(
        &fdhsi,
        &base_chunk("MTI1", "FCI-1C-RRAD-FDHSI-FD", 16, 12, 1, 6),
    );
    write_custom_vis06_chunk(
        &diff_platform,
        &base_chunk("MTI2", "FCI-1C-RRAD-FDHSI-FD", 16, 12, 7, 12),
    );
    write_custom_vis06_chunk(
        &diff_product,
        &base_chunk("MTI1", "FCI-1C-RRAD-FDHSI-Q4", 16, 12, 7, 12),
    );
    write_custom_vis06_chunk(
        &hrfi_same_bucket,
        &base_chunk("MTI1", "FCI-1C-RRAD-HRFI-FD", 16, 12, 7, 12),
    );
    write_custom_vis06_chunk(
        &hrfi_larger,
        &base_chunk("MTI1", "FCI-1C-RRAD-HRFI-FD", 32, 24, 1, 24),
    );

    let err_plat = FciDataset::from_files(&[fdhsi.clone(), diff_platform]).unwrap_err();
    assert!(
        err_plat.to_string().contains("platform"),
        "expected platform mismatch, got: {err_plat}"
    );

    let err_prod = FciDataset::from_files(&[fdhsi.clone(), diff_product]).unwrap_err();
    assert!(
        err_prod.to_string().contains("product_id"),
        "expected product_id mismatch, got: {err_prod}"
    );

    let err_bucket = FciDataset::from_files(&[fdhsi.clone(), hrfi_same_bucket]).unwrap_err();
    assert!(
        err_bucket.to_string().contains("product_id"),
        "expected per-bucket product_id mismatch, got: {err_bucket}"
    );

    // Coexisting FDHSI (16x12) and HRFI (32x24) succeed and produce vis_06 + vis_06_fdhsi.
    let ds = FciDataset::from_files(&[fdhsi, hrfi_larger]).unwrap();
    let keys: Vec<String> = ds.available_bands().into_iter().map(|b| b.to_string()).collect();
    assert!(keys.contains(&"vis_06".to_string()), "got keys: {keys:?}");
    assert!(
        keys.contains(&"vis_06_fdhsi".to_string()),
        "got keys: {keys:?}"
    );
}
