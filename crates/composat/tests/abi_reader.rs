#[path = "common/abi.rs"]
mod abi_fixture;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use abi_fixture::{write_abi_file, AbiBaseSpec, NC_FILL_FLOAT};
use hdf5_writer::{AttributeBuilder, DatasetBuilder};
use composat::band::{CalibrationTarget, PhysicalQuantity};
use composat::geo::SweepAxis;
use composat::reader::abi::AbiDataset;
use composat::reader::{mjd_to_utc_string, BandAccessPattern};
use composat::store::{BandStore, DEFAULT_LRU_BUDGET_BYTES};
use composat::{
    AreaDefinition, BandKey, BandStoreMode, CalibMode, RayleighMode, RecipeRegistry, RenderOptions,
    SatelliteDataset, Scene, SensorKind,
};

#[allow(clippy::too_many_arguments)]
fn build_synthetic_abi_file(
    path: &Path,
    band_id: i32,
    wavelength_um: f64,
    width: usize,
    height: usize,
    chunk_w: usize,
    chunk_h: usize,
    rad_data: &[i16],
    scale_factor: f64,
    add_offset: f64,
    fill_value: i64,
    valid_range: [i64; 2],
    units: &str,
    step_rad: f64,
    is_vnir: bool,
) {
    let spec = AbiBaseSpec {
        band_id,
        wavelength_um,
        width,
        height,
        chunk_hw: Some((chunk_h, chunk_w)),
        rad_data,
        scale_factor,
        add_offset,
        fill_value,
        valid_range,
        units,
        step_rad,
    };
    write_abi_file(path.parent().unwrap(), path.file_name().unwrap().to_str().unwrap(), &spec, |fb| {
        if is_vnir {
            fb.dataset(DatasetBuilder::typed_data("kappa0", vec![1], &[0.002_f64]).unwrap())
        } else {
            fb.dataset(DatasetBuilder::typed_data("planck_fk1", vec![1], &[10_803.3_f64]).unwrap())
                .dataset(DatasetBuilder::typed_data("planck_fk2", vec![1], &[1_392.74_f64]).unwrap())
                .dataset(DatasetBuilder::typed_data("planck_bc1", vec![1], &[0.0755_f64]).unwrap())
                .dataset(DatasetBuilder::typed_data("planck_bc2", vec![1], &[0.99975_f64]).unwrap())
        }
    });
}

#[test]
fn test_synthetic_abi_calibration_chunk_cache_and_recipes() {
    let dir = tempfile::tempdir().unwrap();
    let c02_path = dir
        .path()
        .join("OR_ABI-L1b-RadF-M6C02_G19_s20261000400211_e20261000409520_c20261000409544.nc");
    let c13_path = dir
        .path()
        .join("OR_ABI-L1b-RadF-M6C13_G19_s20261000400211_e20261000409531_c20261000409568.nc");

    let w = 16usize;
    let h = 12usize;
    let mut c02_dn = Vec::with_capacity(w * h);
    let mut c13_dn = Vec::with_capacity(w * h);
    for y in 0..h {
        for x in 0..w {
            if x == 0 && y == 0 {
                c02_dn.push(4095); // _FillValue
                c13_dn.push(4095);
            } else {
                c02_dn.push((100 + y * w + x) as i16);
                c13_dn.push((1500 + y * w + x) as i16);
            }
        }
    }

    build_synthetic_abi_file(
        &c02_path,
        2,
        0.64,
        w,
        h,
        8,
        6,
        &c02_dn,
        0.5,
        0.0,
        4095,
        [0, 4094],
        "W m-2 sr-1 um-1",
        1.4e-5,
        true,
    );
    build_synthetic_abi_file(
        &c13_path,
        13,
        10.33,
        w,
        h,
        8,
        6,
        &c13_dn,
        0.05,
        -1.0,
        4095,
        [0, 4094],
        "mW m-2 sr-1 (cm-1)-1",
        5.6e-5,
        false,
    );

    let scene = Scene::open(dir.path()).expect("Scene::open synthetic ABI dir");
    let ds = scene.dataset_arc();
    assert_eq!(ds.sensor(), SensorKind::Abi);
    assert_eq!(ds.platform(), "GOES-19");
    assert_eq!(ds.access_pattern(), BandAccessPattern::RandomChunks);
    assert_eq!(
        ds.available_bands(),
        vec![BandKey::new("C02"), BandKey::new("C13")]
    );
    assert_eq!(
        mjd_to_utc_string(ds.obs_time_midpoint_mjd()),
        "2026-04-10T04:05:00Z"
    );

    let c02 = BandKey::new("C02");
    let c13 = BandKey::new("C13");
    let c02_meta = ds.band_meta(&c02).unwrap();
    let c13_meta = ds.band_meta(&c13).unwrap();
    assert_eq!(c02_meta.nominal_resolution_m, 500);
    assert_eq!(c13_meta.nominal_resolution_m, 2000);
    assert_eq!(c02_meta.quantity, PhysicalQuantity::ReflectancePercent);
    assert_eq!(c13_meta.quantity, PhysicalQuantity::BrightnessTemperatureK);
    assert_eq!(c02_meta.area.projection().as_geos().unwrap().sweep(), SweepAxis::X);
    assert_eq!(c13_meta.area.projection().as_geos().unwrap().sweep(), SweepAxis::X);

    let store = BandStore::new(
        Arc::clone(&ds),
        BandStoreMode::ChunkCached {
            lru_budget_bytes: DEFAULT_LRU_BUDGET_BYTES,
        },
    );

    // Read across all 4 chunks of C02, then re-read to verify LRU hits.
    let mut raw = vec![0u16; 10 * 8];
    store.read_rect(&c02, 3, 2, 10, 8, &mut raw).unwrap();
    let stats1 = store.stats();
    assert_eq!(stats1.lru_misses, 4);
    assert_eq!(stats1.lru_hits, 0);
    assert_eq!(stats1.chunks_decompressed, 4);
    assert_eq!(stats1.segments_decompressed, 0);
    for ry in 0..8usize {
        for rx in 0..10usize {
            assert_eq!(raw[ry * 10 + rx], c02_dn[(ry + 2) * w + (rx + 3)] as u16);
        }
    }

    store.read_rect(&c02, 3, 2, 10, 8, &mut raw).unwrap();
    let stats2 = store.stats();
    assert_eq!(stats2.lru_misses, 4);
    assert_eq!(stats2.lru_hits, 4);
    assert_eq!(stats2.chunks_decompressed, 4);
    assert_eq!(stats2.segments_decompressed, 0);

    // Check VNIR reflectance % & _FillValue -> NaN.
    let c02_src = store.open_band(&c02).unwrap();
    let c02_lut = c02_src
        .build_calibrator(CalibMode::Nominal, CalibrationTarget::Physical)
        .unwrap();
    assert!(c02_lut.calibrate_pixel(4095).is_nan());
    // dn = 100 -> rad = 50.0 -> refl_pct = 50.0 * 0.002 * 100.0 = 10.0%
    assert!((c02_lut.calibrate_pixel(100) - 10.0).abs() < 1e-4);

    // Check IR brightness temperature K & wavenumber->wavelength radiance conversion.
    let c13_src = store.open_band(&c13).unwrap();
    let c13_bt_lut = c13_src
        .build_calibrator(CalibMode::Nominal, CalibrationTarget::Physical)
        .unwrap();
    assert!(c13_bt_lut.calibrate_pixel(4095).is_nan());
    let dn = 1500u16;
    let rad_wn = 0.05 * (dn as f64) - 1.0; // 74.0 mW m-2 sr-1 (cm-1)-1
    let expected_bt = (1_392.74 / (10_803.3 / rad_wn + 1.0).ln() - 0.0755) / 0.99975;
    assert!((c13_bt_lut.calibrate_pixel(dn) as f64 - expected_bt).abs() < 1e-3);

    let c13_rad_lut = c13_src
        .build_calibrator(CalibMode::Nominal, CalibrationTarget::Radiance)
        .unwrap();
    let expected_rad_um = rad_wn * (10.0 / (10.33 * 10.33));
    assert!((c13_rad_lut.calibrate_pixel(dn) as f64 - expected_rad_um).abs() < 1e-4);

    // Check all 18 ABI recipes load and resolve cleanly.
    let reg = RecipeRegistry::builtin_for(SensorKind::Abi).unwrap();
    assert_eq!(reg.list().len(), 18); // 18 composites matching ahi_composites.toml
    for name in [
        "true_color",
        "geo_color",
        "dust",
        "fire_temperature",
        "day_microphysics",
        "C13",
    ] {
        let r = reg.resolve_for_dataset(name, ds.as_ref()).unwrap();
        assert_eq!(r.name, name);
    }
    let alias_r = reg.resolve_for_dataset("ir_105", ds.as_ref()).unwrap();
    assert_eq!(alias_r.required_bands(), vec![BandKey::new("C13")]);
}

#[test]
fn test_real_goes19_dataset_if_present() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("data")
        .join("goes")
        .join("GOES19_2026d100_0400");
    if !dir.is_dir() {
        eprintln!("skipping real GOES-19 test: {} not present", dir.display());
        return;
    }

    let ds = Arc::new(AbiDataset::from_dir(&dir).expect("open GOES-19 dataset"));
    assert_eq!(ds.sensor(), SensorKind::Abi);
    assert_eq!(ds.platform(), "GOES-19");
    let bands = ds.available_bands();
    assert_eq!(bands.len(), 16);
    assert_eq!(bands[0], BandKey::new("C01"));
    assert_eq!(bands[15], BandKey::new("C16"));

    let obs_utc = mjd_to_utc_string(ds.obs_time_midpoint_mjd());
    assert!(
        obs_utc.starts_with("2026-04-10T04:05:"),
        "unexpected obs_utc: {obs_utc}"
    );
    assert!((ds.satellite_position().lon_deg - (-75.0)).abs() < 1e-4);

    assert_eq!(ds.band_meta(&BandKey::new("C02")).unwrap().nominal_resolution_m, 500);
    assert_eq!(ds.band_meta(&BandKey::new("C01")).unwrap().nominal_resolution_m, 1000);
    assert_eq!(ds.band_meta(&BandKey::new("C03")).unwrap().nominal_resolution_m, 1000);
    assert_eq!(ds.band_meta(&BandKey::new("C05")).unwrap().nominal_resolution_m, 1000);
    assert_eq!(ds.band_meta(&BandKey::new("C13")).unwrap().nominal_resolution_m, 2000);

    let c01_ext = ds.band_meta(&BandKey::new("C01")).unwrap().area.extent();
    assert!((c01_ext[0] - (-5_434_894.955)).abs() < 0.5, "c01 ext={c01_ext:?}");
    assert!((c01_ext[2] - 5_434_894.964).abs() < 0.5, "c01 ext={c01_ext:?}");

    let c13_ext = ds.band_meta(&BandKey::new("C13")).unwrap().area.extent();
    assert!((c13_ext[0] - (-5_434_894.701)).abs() < 0.5, "c13 ext={c13_ext:?}");
    assert!((c13_ext[2] - 5_434_895.218).abs() < 0.5, "c13 ext={c13_ext:?}");

    let c13_geos = ds
        .band_meta(&BandKey::new("C13"))
        .unwrap()
        .area
        .projection()
        .as_geos()
        .unwrap();
    assert_eq!(c13_geos.sweep(), SweepAxis::X);

    // Sample interior windows and confirm realistic physical ranges + space NaN mask.
    let store = BandStore::new(
        Arc::clone(&ds) as Arc<dyn SatelliteDataset>,
        BandStoreMode::ChunkCached {
            lru_budget_bytes: 32 * 1024 * 1024,
        },
    );
    let mut raw = vec![0u16; 256 * 256];
    for (code, is_vnir) in [("C01", true), ("C02", true), ("C07", false), ("C13", false)] {
        let key = BandKey::new(code);
        let meta = ds.band_meta(&key).unwrap();
        let cx = meta.area.width() / 2 - 128;
        let cy = meta.area.height() / 2 - 128;
        store.read_rect(&key, cx, cy, 256, 256, &mut raw).unwrap();
        let src = store.open_band(&key).unwrap();
        let lut = src
            .build_calibrator(CalibMode::Nominal, CalibrationTarget::Physical)
            .unwrap();
        let mut valid = 0usize;
        for &dn in &raw {
            let v = lut.calibrate_pixel(dn);
            if v.is_finite() {
                valid += 1;
                if is_vnir {
                    assert!(
                        (-10.0..=150.0).contains(&v),
                        "{code} out-of-range reflectance {v} (dn={dn})"
                    );
                } else {
                    assert!(
                        (150.0..=360.0).contains(&v),
                        "{code} out-of-range BT {v} (dn={dn})"
                    );
                }
            }
        }
        assert!(valid > 60_000, "{code} expected mostly valid nadir pixels, got {valid}");
    }

    // Space corner of C13 should be NaN.
    let mut corner = [0u16; 1];
    store.read_rect(&BandKey::new("C13"), 0, 0, 1, 1, &mut corner).unwrap();
    let c13_lut = store
        .open_band(&BandKey::new("C13"))
        .unwrap()
        .build_calibrator(CalibMode::Nominal, CalibrationTarget::Physical)
        .unwrap();
    assert!(c13_lut.calibrate_pixel(corner[0]).is_nan());

    // Render small geographic crops of multiple composites.
    let out_dir = tempfile::tempdir().unwrap();
    let crop = AreaDefinition::from_lonlat_bbox(
        "goes19_crop",
        "EPSG:4326",
        [-90.0, 10.0, -60.0, 35.0],
        256,
        256,
    )
    .unwrap();
    let scene = Scene::from_dataset(ds).unwrap();
    let opts = RenderOptions {
        target_area: Some(crop),
        rayleigh_mode: RayleighMode::AnalyticOnly,
        ..RenderOptions::default()
    };
    for name in ["true_color", "dust", "day_microphysics", "fire_temperature"] {
        let r = scene
            .render(name, out_dir.path().join(format!("{name}.tif")), &opts)
            .expect("render GOES-19 crops");
        let bytes = std::fs::read(&r.output_path).unwrap();
        assert!(bytes.len() >= 8, "{} output truncated: {}", r.composite, bytes.len());
        assert_eq!(&bytes[..2], b"II", "{} invalid TIFF byte order", r.composite);
        let ver = u16::from_le_bytes([bytes[2], bytes[3]]);
        assert!(ver == 42 || ver == 43, "{} invalid TIFF version {ver}", r.composite);
    }
}

#[test]
fn test_abi_filters_netcdf_fill_sentinels_for_calibration_scalars() {
    let dir = tempfile::tempdir().unwrap();
    let rad_data = vec![100_i16; 64];
    let (c02_scale, c02_offset, esun, d_au) = (0.5_f64, 10.0_f64, 1631.3351_f64, 1.0_f64);

    let c02_path = write_abi_file(
        dir.path(),
        "OR_ABI-L1b-RadF-M6C02_G19_s20261000400000.nc",
        &AbiBaseSpec::unchunked(2, 0.64, &rad_data, c02_scale, c02_offset, "W m-2 sr-1 um-1"),
        |fb| {
            fb.dataset(DatasetBuilder::typed_data("planck_fk1", vec![1], &[NC_FILL_FLOAT]).unwrap())
                .dataset(DatasetBuilder::typed_data("planck_fk2", vec![1], &[NC_FILL_FLOAT]).unwrap())
                .dataset(DatasetBuilder::typed_data("planck_bc1", vec![1], &[NC_FILL_FLOAT]).unwrap())
                .dataset(DatasetBuilder::typed_data("planck_bc2", vec![1], &[NC_FILL_FLOAT]).unwrap())
                .dataset(
                    DatasetBuilder::typed_data("kappa0", vec![1], &[9999.0_f64])
                        .unwrap()
                        .attribute(AttributeBuilder::scalar("_FillValue", 9999.0_f64).unwrap()),
                )
                .dataset(DatasetBuilder::typed_data("esun", vec![1], &[esun]).unwrap())
                .dataset(DatasetBuilder::typed_data("earth_sun_distance_anomaly_in_AU", vec![1], &[d_au]).unwrap())
        },
    );
    let c13_path = write_abi_file(
        dir.path(),
        "OR_ABI-L1b-RadF-M6C13_G19_s20261000400000.nc",
        &AbiBaseSpec::unchunked(13, 10.35, &rad_data, 0.05, 0.0, "mW m-2 sr-1 (cm-1)-1"),
        |fb| {
            fb.dataset(DatasetBuilder::typed_data("planck_fk1", vec![1], &[10_803.3_f64]).unwrap())
                .dataset(DatasetBuilder::typed_data("planck_fk2", vec![1], &[1_392.74_f64]).unwrap())
                .dataset(
                    DatasetBuilder::typed_data("planck_bc1", vec![1], &[-999.0_f64])
                        .unwrap()
                        .attribute(AttributeBuilder::scalar("_FillValue", -999.0_f64).unwrap()),
                )
                .dataset(DatasetBuilder::typed_data("planck_bc2", vec![1], &[0.99975_f64]).unwrap())
        },
    );

    let ds = Arc::new(AbiDataset::from_files(&[c02_path, c13_path]).expect("open ABI files"));
    let store = BandStore::new(Arc::clone(&ds) as Arc<dyn SatelliteDataset>, BandStoreMode::ChunkCached { lru_budget_bytes: 8 * 1024 * 1024 });

    let c02_key = BandKey::new("C02");
    assert_eq!(ds.band_meta(&c02_key).unwrap().quantity, PhysicalQuantity::ReflectancePercent);
    let c02_lut = store.open_band(&c02_key).unwrap().build_calibrator(CalibMode::Nominal, CalibrationTarget::Physical).unwrap();
    let expected_refl_pct = (c02_scale * 100.0 + c02_offset) * (std::f64::consts::PI * d_au * d_au / esun) * 100.0;
    assert!((c02_lut.calibrate_pixel(100) as f64 - expected_refl_pct).abs() < 1e-3);

    let c13_key = BandKey::new("C13");
    assert_eq!(ds.band_meta(&c13_key).unwrap().quantity, PhysicalQuantity::BrightnessTemperatureK);
    let err = store.open_band(&c13_key).unwrap().build_calibrator(CalibMode::Nominal, CalibrationTarget::Physical).err().unwrap().to_string();
    assert!(err.contains("planck_bc1"), "expected error mentioning planck_bc1, got: {err}");
}

#[test]
fn test_abi_discovery_requires_valid_bc1_bc2_for_planck_classification() {
    let dir = tempfile::tempdir().unwrap();
    let rad_data = vec![100_i16; 64];

    for (name, bc1, bc2) in [
        ("OR_ABI-L1b-RadF-M6C02_G19_zero_bc2.nc", Some(0.0755_f64), 0.0_f64),
        ("OR_ABI-L1b-RadF-M6C02_G19_missing_bc1.nc", None, 0.99975_f64),
    ] {
        let p = write_abi_file(dir.path(), name, &AbiBaseSpec::unchunked(2, 0.64, &rad_data, 0.5, 0.0, "W m-2 sr-1 um-1"), |mut fb| {
            fb = fb
                .dataset(DatasetBuilder::typed_data("kappa0", vec![1], &[0.002_f64]).unwrap())
                .dataset(DatasetBuilder::typed_data("planck_fk1", vec![1], &[10_803.3_f64]).unwrap())
                .dataset(DatasetBuilder::typed_data("planck_fk2", vec![1], &[1_392.74_f64]).unwrap())
                .dataset(DatasetBuilder::typed_data("planck_bc2", vec![1], &[bc2]).unwrap());
            if let Some(v) = bc1 {
                fb = fb.dataset(DatasetBuilder::typed_data("planck_bc1", vec![1], &[v]).unwrap());
            }
            fb
        });
        let ds = Arc::new(AbiDataset::from_files(&[p]).unwrap());
        let c02 = BandKey::new("C02");
        assert_eq!(ds.band_meta(&c02).unwrap().quantity, PhysicalQuantity::ReflectancePercent);
        let store = BandStore::new(ds, BandStoreMode::ChunkCached { lru_budget_bytes: 8 * 1024 * 1024 });
        let lut = store.open_band(&c02).unwrap().build_calibrator(CalibMode::Nominal, CalibrationTarget::Physical).unwrap();
        assert!((lut.calibrate_pixel(100) - 10.0).abs() < 1e-4);
    }

    let c13_path = write_abi_file(
        dir.path(),
        "OR_ABI-L1b-RadF-M6C13_G19_zero_bc2.nc",
        &AbiBaseSpec::unchunked(13, 10.33, &rad_data, 0.05, -1.0, "mW m-2 sr-1 (cm-1)-1"),
        |fb| {
            fb.dataset(DatasetBuilder::typed_data("planck_fk1", vec![1], &[10_803.3_f64]).unwrap())
                .dataset(DatasetBuilder::typed_data("planck_fk2", vec![1], &[1_392.74_f64]).unwrap())
                .dataset(DatasetBuilder::typed_data("planck_bc1", vec![1], &[0.0755_f64]).unwrap())
                .dataset(DatasetBuilder::typed_data("planck_bc2", vec![1], &[0.0_f64]).unwrap())
        },
    );
    let ds = Arc::new(AbiDataset::from_files(&[c13_path]).unwrap());
    let c13 = BandKey::new("C13");
    assert_eq!(ds.band_meta(&c13).unwrap().quantity, PhysicalQuantity::BrightnessTemperatureK);
    let store = BandStore::new(ds, BandStoreMode::ChunkCached { lru_budget_bytes: 8 * 1024 * 1024 });
    let src = store.open_band(&c13).unwrap();
    assert!(src.build_calibrator(CalibMode::Nominal, CalibrationTarget::Radiance).is_ok());
    let err = src.build_calibrator(CalibMode::Nominal, CalibrationTarget::Physical).err().unwrap().to_string();
    assert!(err.contains("Planck"), "expected error mentioning Planck, got: {err}");
}

#[test]
fn test_abi_persistent_mmap_cache_reuses_across_scenes() {
    let dir = tempfile::tempdir().unwrap();
    let cache_dir = dir.path().join("cache");
    let (w, h) = (16usize, 12usize);
    let rad_data: Vec<i16> = (0..(w * h)).map(|i| (100 + (i * 7) % 500) as i16).collect();
    let spec = AbiBaseSpec {
        band_id: 13,
        wavelength_um: 10.33,
        width: w,
        height: h,
        chunk_hw: Some((6, 8)),
        rad_data: &rad_data,
        scale_factor: 0.05,
        add_offset: -1.0,
        fill_value: -1,
        valid_range: [0, 4095],
        units: "mW m-2 sr-1 (cm-1)-1",
        step_rad: 5.6e-5,
    };
    let path = write_abi_file(dir.path(), "OR_ABI-L1b-RadF-M6C13_G19_mmap.nc", &spec, |fb| {
        fb.dataset(DatasetBuilder::typed_data("planck_fk1", vec![1], &[10_803.3_f64]).unwrap())
            .dataset(DatasetBuilder::typed_data("planck_fk2", vec![1], &[1_392.74_f64]).unwrap())
            .dataset(DatasetBuilder::typed_data("planck_bc1", vec![1], &[0.0755_f64]).unwrap())
            .dataset(DatasetBuilder::typed_data("planck_bc2", vec![1], &[0.99975_f64]).unwrap())
    });

    let c13 = BandKey::new("C13");
    let ds = Arc::new(AbiDataset::from_files(&[path]).unwrap());
    let cold_store = BandStore::with_cache_dir(
        Arc::clone(&ds) as Arc<dyn SatelliteDataset>,
        BandStoreMode::auto(),
        Some(cache_dir.clone()),
    );
    let mut cold_full = vec![0u16; w * h];
    cold_store.read_rect(&c13, 0, 0, w, h, &mut cold_full).unwrap();
    let cold_stats = cold_store.stats();
    assert_eq!((cold_stats.persistent_cache_writes, cold_stats.persistent_cache_hits), (1, 0));

    let warm_store = BandStore::with_cache_dir(
        ds as Arc<dyn SatelliteDataset>,
        BandStoreMode::auto(),
        Some(cache_dir),
    );
    let mut warm_full = vec![0u16; w * h];
    warm_store.read_rect(&c13, 0, 0, w, h, &mut warm_full).unwrap();
    assert_eq!(warm_full, cold_full);

    let mut sub = vec![0u16; 7 * 5];
    warm_store.read_rect(&c13, 3, 4, 7, 5, &mut sub).unwrap();
    for ry in 0..5 {
        for rx in 0..7 {
            assert_eq!(sub[ry * 7 + rx], cold_full[(4 + ry) * w + (3 + rx)]);
        }
    }
    let warm_stats = warm_store.stats();
    assert_eq!(warm_stats.segments_decompressed, 0);
    assert_eq!(warm_stats.persistent_cache_hits, 1);
}
