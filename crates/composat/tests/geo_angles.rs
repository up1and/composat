mod common;

use std::sync::Arc;

use common::hsd::himawari_proj_info;
use composat::geo::{
    fill_tile_angles, pixel_angles, relative_azimuth_deg, satellite_angles, solar_angles,
    solar_position_from_mjd, sun_earth_distance_au, GeosProjection, SatellitePosition,
    SolarPosition, TileAngles, DEFAULT_ANGLE_COARSE_STEP,
};
use composat::resample::TileRect;
use composat::AreaDefinition;

#[test]
fn test_solar_position_and_angles_known_epochs() {
    // 2026-12-25T02:20:21Z -> MJD 61399.09746527778
    let mjd_dec = 61399.09746527778;
    let sun_dec = solar_position_from_mjd(mjd_dec);
    assert!(
        (sun_dec.declination_deg - (-23.4)).abs() < 0.2,
        "decl={}",
        sun_dec.declination_deg
    );
    assert!(
        (sun_dec.sub_solar_lon_deg - 145.0).abs() < 1.0,
        "sub_solar_lon={}",
        sun_dec.sub_solar_lon_deg
    );

    // Vernal equinox 2025-03-20T12:00:00Z -> days from 1970-01-01 = 20167.5 -> MJD 60754.5
    let sun_eq = solar_position_from_mjd(60_754.5);
    assert!(
        sun_eq.declination_deg.abs() < 0.5,
        "equinox decl={}",
        sun_eq.declination_deg
    );

    // Cardinal azimuths at equinox (decl = 0, sub_solar_lon = 0).
    let eq = SolarPosition {
        sub_solar_lon_deg: 0.0,
        declination_deg: 0.0,
    };
    let (z_noon, a_noon) = solar_angles(0.0, 45.0, eq);
    assert!((z_noon - 45.0).abs() < 1e-6);
    assert!((a_noon - 180.0).abs() < 1e-6, "noon azi={a_noon}");

    let (z_am, a_am) = solar_angles(-90.0, 0.0, eq);
    assert!((z_am - 90.0).abs() < 1e-6);
    assert!((a_am - 90.0).abs() < 1e-6, "6AM azi={a_am}");

    let (z_pm, a_pm) = solar_angles(90.0, 0.0, eq);
    assert!((z_pm - 90.0).abs() < 1e-6);
    assert!((a_pm - 270.0).abs() < 1e-6, "6PM azi={a_pm}");
}

#[test]
fn test_satellite_angles_and_relative_azimuth() {
    let sat = SatellitePosition {
        lon_deg: 140.7,
        lat_deg: 0.0,
        r_s_km: 42164.0,
        r_eq_km: 6378.137,
        r_pol_km: 6356.7523,
    };

    let (z_ssp, _) = satellite_angles(140.7, 0.0, sat);
    assert!(z_ssp.abs() < 1e-9, "sub-satellite zenith={z_ssp}");

    let (z_tokyo, a_tokyo) = satellite_angles(139.69, 35.69, sat);
    assert!(
        (z_tokyo - 41.5).abs() < 0.5,
        "Tokyo sat_zenith={z_tokyo}"
    );
    assert!(
        (a_tokyo - 178.4).abs() < 1.0,
        "Tokyo sat_azimuth={a_tokyo}"
    );

    assert!((relative_azimuth_deg(45.0, 45.0) - 0.0).abs() < 1e-9);
    assert!((relative_azimuth_deg(45.0, 225.0) - 180.0).abs() < 1e-9);
    assert!((relative_azimuth_deg(10.0, 350.0) - 20.0).abs() < 1e-9);
    assert!((relative_azimuth_deg(350.0, 10.0) - 20.0).abs() < 1e-9);
}

#[test]
fn test_tile_angles_coarse_grid_accuracy_and_sentinel_coverage() {
    let geos = GeosProjection::from_hsd_projection(&himawari_proj_info(20_466_275, 20_466_275, 2750.5, 2750.5)).unwrap();
    let extent = geos.band_extent(5500, 5500, 0);
    let area = AreaDefinition::new("himawari_2km", Arc::new(geos.clone()), 5500, 5500, extent).unwrap();
    let sun = solar_position_from_mjd(61399.09746527778);
    let sat = SatellitePosition::from_geos(&geos);
    let sentinel = -999.0f32;

    let cases: &[(&str, TileRect, usize)] = &[
        ("interior", TileRect::new(1500, 1500, 512, 512), DEFAULT_ANGLE_COARSE_STEP),
        ("subpoint", TileRect::new(2500, 2500, 512, 512), DEFAULT_ANGLE_COARSE_STEP),
        ("limb", TileRect::new(100, 2500, 512, 512), DEFAULT_ANGLE_COARSE_STEP),
        ("int_17x23", TileRect::new(1500, 1500, 17, 23), 8),
        ("int_32x32", TileRect::new(1500, 1500, 32, 32), 8),
        ("int_65x49", TileRect::new(1500, 1500, 65, 49), 8),
        ("int_2x2", TileRect::new(1500, 1500, 2, 2), 8),
        ("int_1x5", TileRect::new(1500, 1500, 1, 5), 8),
        ("int_5x1", TileRect::new(1500, 1500, 5, 1), 8),
        ("limb_17x23", TileRect::new(100, 2500, 17, 23), 8),
        ("limb_5x1", TileRect::new(100, 2500, 5, 1), 8),
    ];

    for &(label, tile, step) in cases {
        let n = tile.pixel_count();
        let mut out = TileAngles {
            width: tile.width, height: tile.height,
            sun_zenith: vec![sentinel; n], sat_zenith: vec![sentinel; n],
            relative_azimuth: vec![sentinel; n], latitude: vec![sentinel; n],
        };
        fill_tile_angles(&area, tile, sun, sat, step, &mut out);
        for ly in 0..tile.height {
            for lx in 0..tile.width {
                let idx = ly * tile.width + lx;
                assert_ne!(out.sun_zenith[idx], sentinel, "{label} ({lx},{ly}) sunz");
                assert_ne!(out.sat_zenith[idx], sentinel, "{label} ({lx},{ly}) satz");
                assert_ne!(out.relative_azimuth[idx], sentinel, "{label} ({lx},{ly}) azi");
                assert_ne!(out.latitude[idx], sentinel, "{label} ({lx},{ly}) lat");
                match area.pixel_to_lonlat((tile.x + lx) as f64, (tile.y + ly) as f64).map(|(lon, lat)| (pixel_angles(lon, lat, sun, sat), lat)) {
                    None => assert!(out.sun_zenith[idx].is_nan() && out.sat_zenith[idx].is_nan() && out.relative_azimuth[idx].is_nan() && out.latitude[idx].is_nan(), "{label}"),
                    Some((ex, lat)) => assert!(
                        (out.sun_zenith[idx] as f64 - ex.sun_zenith).abs() < 0.05
                            && (out.sat_zenith[idx] as f64 - ex.sat_zenith).abs() < 0.05
                            && (out.relative_azimuth[idx] as f64 - ex.relative_azimuth).abs() < 0.05
                            && (out.latitude[idx] as f64 - lat).abs() < 0.05,
                        "{label} ({lx},{ly})"
                    ),
                }
            }
        }
    }
}

#[test]
fn test_sun_earth_distance_au_perihelion_aphelion_and_fallback() {
    let d_peri = sun_earth_distance_au(61_043.7);
    assert!((0.983..0.984).contains(&d_peri), "perihelion distance={d_peri}");
    let d_aphe = sun_earth_distance_au(61_227.7);
    assert!((1.016..1.017).contains(&d_aphe), "aphelion distance={d_aphe}");
    assert_eq!(sun_earth_distance_au(f64::NAN), 1.0);
    assert_eq!(sun_earth_distance_au(f64::INFINITY), 1.0);
}
