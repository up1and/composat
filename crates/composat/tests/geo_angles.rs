use std::sync::Arc;

use composat::geo::{
    compute_tile_angles, pixel_angles, relative_azimuth_deg, satellite_angles, solar_angles,
    solar_position_from_mjd, sun_earth_distance_au, GeosProjection, SatellitePosition,
    SolarPosition, DEFAULT_ANGLE_COARSE_STEP,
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
fn test_tile_angles_coarse_grid_accuracy_interior_subpoint_and_limb() {
    let proj = composat::reader::hsd::ProjectionInfo {
        sub_lon: 140.7,
        cfac: 20_466_275,
        lfac: 20_466_275,
        coff: 2750.5,
        loff: 2750.5,
        distance_from_earth_center: 42164.0,
        earth_equatorial_radius: 6378.137,
        earth_polar_radius: 6356.7523,
        req2_rpol2_by_req2: 0.00669438444,
        rpol2_by_req2: 0.993305616,
        req2_by_rpol2: 1.006739501,
        coefficient_for_sd: 1737122264.0,
        resampling_types: 1,
        resampling_size: 4,
    };
    let geos = GeosProjection::from_hsd_projection(&proj).unwrap();
    let extent = geos.band_extent(5500, 5500, 0);
    let area = AreaDefinition::new("himawari_2km", Arc::new(geos.clone()), 5500, 5500, extent)
        .unwrap();
    let sun = solar_position_from_mjd(61399.09746527778);
    let sat = SatellitePosition::from_geos(&geos);

    let tiles = [
        ("interior", TileRect::new(1500, 1500, 512, 512)),
        ("subpoint", TileRect::new(2500, 2500, 512, 512)),
        ("limb", TileRect::new(100, 2500, 512, 512)),
    ];

    for (label, tile) in tiles {
        let coarse = compute_tile_angles(&area, tile, sun, sat, DEFAULT_ANGLE_COARSE_STEP);
        let mut max_sunz_err = 0.0f64;
        let mut max_satz_err = 0.0f64;
        let mut max_azi_err = 0.0f64;

        for ly in 0..tile.height {
            for lx in 0..tile.width {
                let idx = ly * tile.width + lx;
                let exact = area
                    .pixel_to_lonlat((tile.x + lx) as f64, (tile.y + ly) as f64)
                    .map(|(lon, lat)| pixel_angles(lon, lat, sun, sat));
                match exact {
                    None => {
                        assert!(coarse.sun_zenith[idx].is_nan(), "{label}: expected NaN sunz");
                        assert!(coarse.sat_zenith[idx].is_nan(), "{label}: expected NaN satz");
                        assert!(
                            coarse.relative_azimuth[idx].is_nan(),
                            "{label}: expected NaN azidiff"
                        );
                    }
                    Some(ex) => {
                        max_sunz_err =
                            max_sunz_err.max((coarse.sun_zenith[idx] as f64 - ex.sun_zenith).abs());
                        max_satz_err =
                            max_satz_err.max((coarse.sat_zenith[idx] as f64 - ex.sat_zenith).abs());
                        max_azi_err = max_azi_err
                            .max((coarse.relative_azimuth[idx] as f64 - ex.relative_azimuth).abs());
                    }
                }
            }
        }
        assert!(
            max_sunz_err < 0.05 && max_satz_err < 0.05 && max_azi_err < 0.05,
            "{label}: max errs sunz={max_sunz_err:.4}, satz={max_satz_err:.4}, azi={max_azi_err:.4}"
        );
    }
}

#[test]
fn test_sun_earth_distance_au_perihelion_aphelion_and_fallback() {
    // 2026-01-03T17:15Z (perihelion) -> MJD ~61043.7
    let d_peri = sun_earth_distance_au(61_043.7);
    assert!(
        (0.983..0.984).contains(&d_peri),
        "perihelion distance={d_peri}"
    );
    // 2026-07-06T17:30Z (aphelion) -> MJD ~61227.7
    let d_aphe = sun_earth_distance_au(61_227.7);
    assert!(
        (1.016..1.017).contains(&d_aphe),
        "aphelion distance={d_aphe}"
    );
    assert_eq!(sun_earth_distance_au(f64::NAN), 1.0);
    assert_eq!(sun_earth_distance_au(f64::INFINITY), 1.0);
}

#[test]
fn test_fill_tile_angles_covers_all_pixels_without_sentinels() {
    use composat::geo::{fill_tile_angles, TileAngles};

    let proj = composat::reader::hsd::ProjectionInfo {
        sub_lon: 140.7,
        cfac: 20_466_275,
        lfac: 20_466_275,
        coff: 2750.5,
        loff: 2750.5,
        distance_from_earth_center: 42164.0,
        earth_equatorial_radius: 6378.137,
        earth_polar_radius: 6356.7523,
        req2_rpol2_by_req2: 0.00669438444,
        rpol2_by_req2: 0.993305616,
        req2_by_rpol2: 1.006739501,
        coefficient_for_sd: 1737122264.0,
        resampling_types: 1,
        resampling_size: 4,
    };
    let geos = GeosProjection::from_hsd_projection(&proj).unwrap();
    let extent = geos.band_extent(5500, 5500, 0);
    let area = AreaDefinition::new("himawari_2km", Arc::new(geos.clone()), 5500, 5500, extent)
        .unwrap();
    let sun = solar_position_from_mjd(61399.09746527778);
    let sat = SatellitePosition::from_geos(&geos);

    let sentinel = -999.0f32;
    let shapes = [(17, 23), (32, 32), (65, 49), (2, 2), (1, 5), (5, 1)];
    for (tw, th) in shapes {
        // Test both an interior origin (bilinear cells) and a limb origin (fallback cells).
        for (label, ox, oy) in [("interior", 1500, 1500), ("limb", 100, 2500)] {
            let tile = TileRect::new(ox, oy, tw, th);
            let n = tile.pixel_count();
            let mut out = TileAngles {
                width: tw,
                height: th,
                sun_zenith: vec![sentinel; n],
                sat_zenith: vec![sentinel; n],
                relative_azimuth: vec![sentinel; n],
                latitude: vec![sentinel; n],
            };
            fill_tile_angles(&area, tile, sun, sat, 8, &mut out);

            for ly in 0..th {
                for lx in 0..tw {
                    let idx = ly * tw + lx;
                    assert_ne!(out.sun_zenith[idx], sentinel, "{label} {tw}x{th} ({lx},{ly}) sunz");
                    assert_ne!(out.sat_zenith[idx], sentinel, "{label} {tw}x{th} ({lx},{ly}) satz");
                    assert_ne!(out.relative_azimuth[idx], sentinel, "{label} {tw}x{th} ({lx},{ly}) azi");
                    assert_ne!(out.latitude[idx], sentinel, "{label} {tw}x{th} ({lx},{ly}) lat");

                    let exact = area
                        .pixel_to_lonlat((tile.x + lx) as f64, (tile.y + ly) as f64)
                        .map(|(lon, lat)| (pixel_angles(lon, lat, sun, sat), lat));
                    match exact {
                        None => {
                            assert!(out.sun_zenith[idx].is_nan());
                            assert!(out.sat_zenith[idx].is_nan());
                            assert!(out.relative_azimuth[idx].is_nan());
                            assert!(out.latitude[idx].is_nan());
                        }
                        Some((ex, lat)) => {
                            assert!((out.sun_zenith[idx] as f64 - ex.sun_zenith).abs() < 0.05);
                            assert!((out.sat_zenith[idx] as f64 - ex.sat_zenith).abs() < 0.05);
                            assert!(
                                (out.relative_azimuth[idx] as f64 - ex.relative_azimuth).abs()
                                    < 0.05
                            );
                            assert!((out.latitude[idx] as f64 - lat).abs() < 0.05);
                        }
                    }
                }
            }
        }
    }
}
