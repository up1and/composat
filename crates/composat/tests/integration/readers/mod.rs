mod abi;
mod agri;
mod fci;
mod hsd;

use std::sync::Arc;

use composat::band::{CalibMode, CalibrationTarget};
use composat::geo::SweepAxis;
use composat::reader::mjd_to_utc_string;
use composat::store::{BandStore, BandStoreMode};
use composat::{BandKey, SatelliteDataset, SensorKind};

pub(super) struct RealDatasetSmoke<'a> {
    pub sensor: SensorKind,
    pub platform: &'a str,
    pub band_count: usize,
    pub utc_prefix: &'a str,
    pub sub_lon_deg: f64,
    pub sweep_band: &'a str,
    pub expected_sweep: SweepAxis,
    pub res_checks: &'a [(&'a str, u32)],
    pub space_band: &'a str,
    pub interior_checks: &'a [(&'a str, bool)],
    pub lru_budget_bytes: usize,
}

pub(super) fn assert_real_dataset_smoke(ds: Arc<dyn SatelliteDataset>, spec: &RealDatasetSmoke<'_>) {
    assert_eq!(ds.sensor(), spec.sensor);
    assert_eq!(ds.platform(), spec.platform);
    assert_eq!(ds.available_bands().len(), spec.band_count);
    let utc = mjd_to_utc_string(ds.obs_time_midpoint_mjd());
    assert!(utc.starts_with(spec.utc_prefix), "unexpected obs UTC {utc}");
    assert!((ds.satellite_position().lon_deg - spec.sub_lon_deg).abs() < 1e-4);
    for &(code, res_m) in spec.res_checks {
        assert_eq!(ds.band_meta(&BandKey::new(code)).unwrap().nominal_resolution_m, res_m, "{code}");
    }
    let sweep = ds
        .band_meta(&BandKey::new(spec.sweep_band))
        .unwrap()
        .area
        .projection()
        .as_geos()
        .unwrap()
        .sweep();
    assert_eq!(sweep, spec.expected_sweep);

    let store = BandStore::new(Arc::clone(&ds), BandStoreMode::Auto { spill_dir: None, lru_budget_bytes: spec.lru_budget_bytes });
    let mut corner = [0u16; 1];
    let sb = BandKey::new(spec.space_band);
    store.read_rect(&sb, 0, 0, 1, 1, &mut corner).unwrap();
    let sb_lut = store.open_band(&sb).unwrap().build_calibrator(CalibMode::Nominal, CalibrationTarget::Physical).unwrap();
    assert!(sb_lut.calibrate_pixel(corner[0]).is_nan(), "{} space corner should be NaN", spec.space_band);

    let mut raw = vec![0u16; 64 * 64];
    for &(code, is_vnir) in spec.interior_checks {
        let key = BandKey::new(code);
        let meta = ds.band_meta(&key).unwrap();
        let (cx, cy) = (meta.area.width() / 2 - 32, meta.area.height() / 2 - 32);
        store.read_rect(&key, cx, cy, 64, 64, &mut raw).unwrap();
        let lut = store.open_band(&key).unwrap().build_calibrator(CalibMode::Nominal, CalibrationTarget::Physical).unwrap();
        let (lo, hi) = if is_vnir { (-10.0, 150.0) } else { (150.0, 360.0) };
        let valid = raw.iter().filter(|&&dn| {
            let v = lut.calibrate_pixel(dn);
            if v.is_finite() { assert!((lo..=hi).contains(&v), "{code} out of range: {v}"); true } else { false }
        }).count();
        assert!(valid > 3500, "{code} expected mostly valid interior pixels, got {valid}");
    }
}
