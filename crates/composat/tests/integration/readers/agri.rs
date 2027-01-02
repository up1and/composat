use std::path::PathBuf;

use composat::geo::SweepAxis;
use composat::store::DEFAULT_LRU_BUDGET_BYTES;
use composat::{RayleighMode, RenderOptions, Scene, SensorKind};

#[test]
fn test_real_fy4b_agri_scene_if_present() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/fy4b/FY4B_20261231_0100_DISK");
    if !dir.is_dir() {
        eprintln!("skipping real FY-4B AGRI scene test: {} not present", dir.display());
        return;
    }

    let scene = Scene::open(&dir).expect("Scene::open FY-4B AGRI dir");
    super::assert_real_dataset_smoke(
        scene.dataset_arc(),
        &super::RealDatasetSmoke {
            sensor: SensorKind::Agri,
            platform: "FY-4B",
            band_count: 15,
            utc_prefix: "2026-12-31T01:0",
            sub_lon_deg: 105.0,
            sweep_band: "C13",
            expected_sweep: SweepAxis::Y,
            res_checks: &[("C01", 1000), ("C02", 500), ("C05", 2000), ("C13", 4000)],
            space_band: "C13",
            interior_checks: &[("C05", true), ("C13", false)],
            lru_budget_bytes: DEFAULT_LRU_BUDGET_BYTES,
        },
    );

    assert_eq!(scene.registry().list().len(), 17);
    assert!(scene.registry().get("airmass").is_err());
    assert_eq!(scene.native_resolution("true_color").unwrap(), 500);
    assert_eq!(scene.native_resolution("fire_temperature").unwrap(), 2000);
    assert_eq!(scene.native_resolution("dust").unwrap(), 4000);

    let file_2000m = dir.join(
        "FY4B-_AGRI--_N_DISK_1050E_L1-_FDI-_MULT_NOM_20261231010000_20261231011459_2000M_V0001.HDF",
    );
    let file_4000m = dir.join(
        "FY4B-_AGRI--_N_DISK_1050E_L1-_FDI-_MULT_NOM_20261231010000_20261231011459_4000M_V0001.HDF",
    );
    assert!(file_2000m.is_file() && file_4000m.is_file());

    let scene_4000 = Scene::open(&file_4000m).expect("Scene::open single 4000M file");
    assert_eq!(scene_4000.dataset().sensor(), SensorKind::Agri);
    assert_eq!(scene_4000.native_resolution("true_color").unwrap(), 4000);

    let scene_2000_4000 = Scene::open_files(&[file_2000m, file_4000m]).expect("Scene::open_files 2000M+4000M");
    assert_eq!(scene_2000_4000.dataset().sensor(), SensorKind::Agri);
    assert_eq!(scene_2000_4000.native_resolution("true_color").unwrap(), 2000);

    let out_dir = tempfile::tempdir().unwrap();
    let out_tif = out_dir.path().join("true_color_4000.tif");
    let opts = RenderOptions {
        native_resolution_m: Some(4000),
        rayleigh_mode: RayleighMode::AnalyticOnly,
        ..RenderOptions::default()
    };
    let report = scene.render("true_color", &out_tif, &opts).expect("render 4000m true_color");
    assert_eq!(report.width, 2748);
    assert_eq!(report.height, 2748);
    assert!(!report.sharpened);
    assert!(report.used_analytic_rayleigh);
    assert_eq!(report.store_stats.bytes_spilled, 0);
}
