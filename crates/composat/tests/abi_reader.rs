use std::path::{Path, PathBuf};
use std::sync::Arc;

use hdf5_pure::{AttrValue, DeflateLevel, FileBuilder};
use composat::band::{CalibrationTarget, PhysicalQuantity};
use composat::geo::SweepAxis;
use composat::reader::abi::AbiDataset;
use composat::reader::hsd::mjd_to_utc_string;
use composat::reader::BandAccessPattern;
use composat::store::{BandStore, DEFAULT_LRU_BUDGET_BYTES};
use composat::{
    AreaDefinition, BandKey, BandStoreMode, CalibMode, CompositeRequest, RayleighMode,
    RecipeRegistry, RenderOptions, SatelliteDataset, Scene, SensorKind,
};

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
    let mut fb = FileBuilder::new();
    fb.set_attr("platform_ID", AttrValue::String("G19".to_string()));
    fb.set_attr("scene_id", AttrValue::String("Full Disk".to_string()));

    fb.create_dataset("band_id")
        .with_i32_data(&[band_id])
        .with_shape(&[1]);
    fb.create_dataset("band_wavelength")
        .with_f64_data(&[wavelength_um])
        .with_shape(&[1]);
    // 2026-04-10T04:05:00Z = 829065900 seconds since 2000-01-01T12:00:00Z (J2000 noon)
    fb.create_dataset("t").with_f64_data(&[829_065_900.0]);

    let x_raw: Vec<i16> = (0..width).map(|i| i as i16).collect();
    let y_raw: Vec<i16> = (0..height).map(|i| i as i16).collect();
    let x_offset = -0.5 * ((width - 1) as f64) * step_rad;
    let y_offset = 0.5 * ((height - 1) as f64) * step_rad;

    fb.create_dataset("x")
        .with_i16_data(&x_raw)
        .with_shape(&[width as u64])
        .set_attr("scale_factor", AttrValue::F64(step_rad))
        .set_attr("add_offset", AttrValue::F64(x_offset))
        .set_attr("units", AttrValue::String("rad".to_string()));

    fb.create_dataset("y")
        .with_i16_data(&y_raw)
        .with_shape(&[height as u64])
        .set_attr("scale_factor", AttrValue::F64(-step_rad))
        .set_attr("add_offset", AttrValue::F64(y_offset))
        .set_attr("units", AttrValue::String("rad".to_string()));

    fb.create_dataset("goes_imager_projection")
        .with_i32_data(&[0])
        .set_attr(
            "longitude_of_projection_origin",
            AttrValue::F64(-75.0),
        )
        .set_attr("perspective_point_height", AttrValue::F64(35_786_023.0))
        .set_attr("semi_major_axis", AttrValue::F64(6_378_137.0))
        .set_attr("semi_minor_axis", AttrValue::F64(6_356_752.31414))
        .set_attr("sweep_angle_axis", AttrValue::String("x".to_string()));

    fb.create_dataset("Rad")
        .with_i16_data(rad_data)
        .with_shape(&[height as u64, width as u64])
        .with_chunks(&[chunk_h as u64, chunk_w as u64])
        .with_deflate(DeflateLevel::One)
        .set_attr("scale_factor", AttrValue::F64(scale_factor))
        .set_attr("add_offset", AttrValue::F64(add_offset))
        .set_attr("_FillValue", AttrValue::I64(fill_value))
        .set_attr(
            "valid_range",
            AttrValue::I64Array(vec![valid_range[0], valid_range[1]]),
        )
        .set_attr("_Unsigned", AttrValue::String("true".to_string()))
        .set_attr("units", AttrValue::String(units.to_string()));

    if is_vnir {
        fb.create_dataset("kappa0").with_f64_data(&[0.002]);
    } else {
        fb.create_dataset("planck_fk1").with_f64_data(&[10_803.3]);
        fb.create_dataset("planck_fk2").with_f64_data(&[1_392.74]);
        fb.create_dataset("planck_bc1").with_f64_data(&[0.0755]);
        fb.create_dataset("planck_bc2").with_f64_data(&[0.99975]);
    }

    fb.write(path).expect("write synthetic ABI HDF5 file");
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
    assert_eq!(stats1.segments_decompressed, 4);
    for ry in 0..8usize {
        for rx in 0..10usize {
            assert_eq!(raw[ry * 10 + rx], c02_dn[(ry + 2) * w + (rx + 3)] as u16);
        }
    }

    store.read_rect(&c02, 3, 2, 10, 8, &mut raw).unwrap();
    let stats2 = store.stats();
    assert_eq!(stats2.lru_misses, 4);
    assert_eq!(stats2.lru_hits, 4);
    assert_eq!(stats2.segments_decompressed, 4);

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
    let requests: Vec<CompositeRequest> = ["true_color", "dust", "day_microphysics", "fire_temperature"]
        .into_iter()
        .map(|name| {
            CompositeRequest::new(name, out_dir.path().join(format!("{name}.tif")))
                .with_target_area(crop.clone())
        })
        .collect();
    let opts = RenderOptions {
        rayleigh_mode: RayleighMode::AnalyticOnly,
        ..RenderOptions::default()
    };
    let reports = scene.render_many(&requests, &opts).expect("render GOES-19 crops");
    assert_eq!(reports.len(), 4);
    for r in reports {
        let len = std::fs::metadata(&r.output_path).unwrap().len();
        assert!(len > 1024, "{} output unexpectedly small: {len}", r.composite);
    }
}
