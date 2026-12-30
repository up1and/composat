use std::f64::consts::FRAC_PI_4;

use composat::geo::{wrap_lon_180, GeosProjection, Proj4Projection, Projection};
use composat::reader::hsd::ProjectionInfo;
use composat::AreaDefinition;

fn himawari_proj_info(cfac: u32, lfac: u32, coff: f32, loff: f32) -> ProjectionInfo {
    ProjectionInfo {
        sub_lon: 140.7,
        cfac,
        lfac,
        coff,
        loff,
        distance_from_earth_center: 42164.0,
        earth_equatorial_radius: 6378.137,
        earth_polar_radius: 6356.7523,
        req2_rpol2_by_req2: 0.00669438444,
        rpol2_by_req2: 0.993305616,
        req2_by_rpol2: 1.006739501,
        coefficient_for_sd: 1737122264.0,
        resampling_types: 1,
        resampling_size: 4,
    }
}

fn ang_diff_deg(a: f64, b: f64) -> f64 {
    wrap_lon_180(a - b).abs()
}

#[test]
fn test_geos_roundtrip_full_disk_under_1e_6_deg() {
    let configs = [
        ("B13", 20_466_275, 2750.5f32, 5500usize),
        ("B01", 40_932_549, 5500.5f32, 11000usize),
        ("B03", 81_865_099, 11000.5f32, 22000usize),
    ];

    for (name, fac, off, dim) in configs {
        let geos = GeosProjection::from_hsd_projection(&himawari_proj_info(fac, fac, off, off))
            .expect("valid GEOS projection");

        let step = dim / 110;
        let mut max_px_err = 0.0f64;
        let mut tested = 0usize;

        for line in (0..dim).step_by(step) {
            for col in (0..dim).step_by(step) {
                let c = col as f64;
                let l = line as f64;
                let Some((lon, lat)) = geos.pixel_to_lonlat(c, l) else {
                    continue;
                };
                let (c2, l2) = geos
                    .lonlat_to_pixel(lon, lat)
                    .unwrap_or_else(|| panic!("{name}: forward failed for ({lon}, {lat})"));
                let err = (c - c2).hypot(l - l2);
                max_px_err = max_px_err.max(err);
                tested += 1;
            }
        }
        assert!(tested > 5000, "{name}: expected dense disk coverage, got {tested}");
        assert!(
            max_px_err < 1e-6,
            "{name}: max pixel round-trip error {max_px_err:.3e} >= 1e-6"
        );

        // Verify lon/lat -> (x, y) -> lon/lat including antimeridian & near-limb points.
        let sample_points = [
            (140.7, 0.0),
            (139.69, 35.69),
            (116.40, 39.90),
            (151.21, -33.87),
            (179.9, 10.0),
            (-179.9, -10.0),
            (-170.0, 20.0),
            (100.0, 50.0),
            (140.7, 68.0),
            (140.7, -68.0),
            (72.0, 0.0),
            (-150.0, 0.0),
        ];
        let mut max_deg_err = 0.0f64;
        for (lon, lat) in sample_points {
            let (x, y) = geos
                .forward(lon, lat)
                .unwrap_or_else(|| panic!("{name}: expected visible point ({lon}, {lat})"));
            let (lon2, lat2) = geos
                .inverse(x, y)
                .unwrap_or_else(|| panic!("{name}: inverse failed for ({x}, {y})"));
            let err = ang_diff_deg(lon, lon2).hypot(lat - lat2);
            max_deg_err = max_deg_err.max(err);
        }
        assert!(
            max_deg_err < 1e-6,
            "{name}: max angular round-trip error {max_deg_err:.3e} >= 1e-6 deg"
        );
    }
}

#[test]
fn test_geos_space_mask_and_backside_visibility() {
    let geos =
        GeosProjection::from_hsd_projection(&himawari_proj_info(20_466_275, 20_466_275, 2750.5, 2750.5))
            .unwrap();

    // Four corners of the square full-disk image are deep space.
    assert!(geos.pixel_to_lonlat(0.0, 0.0).is_none());
    assert!(geos.pixel_to_lonlat(5499.0, 0.0).is_none());
    assert!(geos.pixel_to_lonlat(0.0, 5499.0).is_none());
    assert!(geos.pixel_to_lonlat(5499.0, 5499.0).is_none());

    // Opposite side of Earth and poles are behind the horizon.
    assert!(geos.forward(-39.3, 0.0).is_none());
    assert!(geos.forward(140.7, 90.0).is_none());
    assert!(geos.forward(140.7, -90.0).is_none());
    assert!(geos.forward(0.0, 0.0).is_none());

    // Sub-satellite point is clearly visible.
    assert!(geos.forward(140.7, 0.0).is_some());
}

#[test]
fn test_geos_area_extent_and_pixel_center_parity() {
    let geos =
        GeosProjection::from_hsd_projection(&himawari_proj_info(20_466_275, 20_466_275, 2750.5, 2750.5))
            .unwrap();
    let extent = geos.band_extent(5500, 5500, 0);

    // Standard Himawari AHI full-disk extent (~[-5500000, -5500000, 5500000, 5500000]).
    assert!((extent[0] - (-5_500_000.0)).abs() < 1.0, "min_x={}", extent[0]);
    assert!((extent[1] - (-5_500_000.0)).abs() < 1.0, "min_y={}", extent[1]);
    assert!((extent[2] - 5_500_000.0).abs() < 1.0, "max_x={}", extent[2]);
    assert!((extent[3] - 5_500_000.0).abs() < 1.0, "max_y={}", extent[3]);

    let area = AreaDefinition::new(
        "himawari_2km",
        std::sync::Arc::new(geos.clone()),
        5500,
        5500,
        extent,
    )
    .unwrap();

    for (col, line) in [(0.0, 0.0), (123.5, 456.25), (2749.5, 2749.5), (5499.0, 5499.0)] {
        let (ax, ay) = area.pixel_to_xy(col, line);
        let (gx, gy) = geos.pixel_to_xy(col, line);
        assert!((ax - gx).abs() < 1e-8, "x mismatch at ({col},{line}): {ax} vs {gx}");
        assert!((ay - gy).abs() < 1e-8, "y mismatch at ({col},{line}): {ay} vs {gy}");
    }

    // Center pixel midpoint (0-based 2749.5 == 1-based 2750.5) maps to sub-satellite point.
    let (lon, lat) = area.pixel_to_lonlat(2749.5, 2749.5).unwrap();
    assert!((lon - 140.7).abs() < 1e-9, "lon={lon}");
    assert!(lat.abs() < 1e-9, "lat={lat}");
}

#[test]
fn test_proj4_4326_3857_lcc_stere_roundtrip() {
    let sample_points = [
        (100.0, 10.0),
        (116.40, 39.90),
        (139.69, 35.69),
        (145.0, 45.0),
        (105.0, 35.0),
    ];

    let specs = [
        "EPSG:4326",
        "EPSG:3857",
        "+proj=lcc +lat_1=25 +lat_2=47 +lat_0=35 +lon_0=105 +ellps=WGS84",
        "+proj=stere +lat_0=90 +lon_0=140 +ellps=WGS84",
        "+proj=eqc +datum=WGS84",
    ];

    for spec in specs {
        let proj = Proj4Projection::from_proj4(spec)
            .unwrap_or_else(|e| panic!("failed to construct {spec}: {e}"));
        for &(lon, lat) in &sample_points {
            let (x, y) = proj
                .forward(lon, lat)
                .unwrap_or_else(|| panic!("{spec}: forward failed for ({lon}, {lat})"));
            let (lon2, lat2) = proj
                .inverse(x, y)
                .unwrap_or_else(|| panic!("{spec}: inverse failed for ({x}, {y})"));
            let err = ang_diff_deg(lon, lon2).hypot(lat - lat2);
            assert!(
                err < 1e-6,
                "{spec}: round-trip error {err:.3e} >= 1e-6 deg at ({lon}, {lat})"
            );
        }
    }

    // Verify EPSG:3857 against closed-form spherical Web Mercator formula (< 1e-3 m).
    let merc = Proj4Projection::from_proj4("EPSG:3857").unwrap();
    let r = 6_378_137.0f64;
    for &(lon, lat) in &sample_points {
        let (x, y) = merc.forward(lon, lat).unwrap();
        let expected_x = r * lon.to_radians();
        let expected_y = r * (FRAC_PI_4 + 0.5 * lat.to_radians()).tan().ln();
        assert!((x - expected_x).abs() < 1e-3, "3857 x mismatch");
        assert!((y - expected_y).abs() < 1e-3, "3857 y mismatch");
    }
}

#[test]
fn test_web_mercator_aliases_bbox_and_tile_latitude() {
    use composat::geo::{
        compute_tile_angles, solar_position_from_mjd, SatellitePosition, DEFAULT_ANGLE_COARSE_STEP,
    };
    use composat::resample::TileRect;
    use composat::CrsDescriptor;

    for alias in ["EPSG:3857", "web_mercator", "WebMercator", "mercator"] {
        let p = Proj4Projection::from_proj4(alias).unwrap();
        assert_eq!(p.crs_descriptor(), CrsDescriptor::WebMercator, "alias={alias}");
    }

    let bbox = [75.0, 0.0, 160.0, 55.0];
    let area = AreaDefinition::from_lonlat_bbox_resolution("wm_asia", "EPSG:3857", bbox, 2000.0)
        .unwrap();
    let ext = area.extent();
    assert!((ext[0] - 8_348_961.805).abs() < 1.0, "min_x={}", ext[0]);
    assert!(ext[1].abs() < 1e-6, "min_y={}", ext[1]);
    assert!((ext[2] - 17_811_118.517).abs() < 1.0, "max_x={}", ext[2]);
    assert!((ext[3] - 7_361_866.113).abs() < 1.0, "max_y={}", ext[3]);
    assert_eq!((area.width(), area.height()), (4731, 3681));

    // Check explicit-size bbox constructor & corner lon/lat mapping.
    let area_small =
        AreaDefinition::from_lonlat_bbox("wm_small", "web_mercator", bbox, 100, 80).unwrap();
    let (lon_nw, lat_nw) = area_small.pixel_to_lonlat(-0.5, -0.5).unwrap();
    let (lon_se, lat_se) = area_small.pixel_to_lonlat(99.5, 79.5).unwrap();
    assert!((lon_nw - 75.0).abs() < 1e-6 && (lat_nw - 55.0).abs() < 1e-6);
    assert!((lon_se - 160.0).abs() < 1e-6 && (lat_se - 0.0).abs() < 1e-6);

    // Latitude > 85.0511 deg must be rejected for Web Mercator.
    assert!(AreaDefinition::from_lonlat_bbox("bad_wm", "EPSG:3857", [0.0, 0.0, 10.0, 89.0], 10, 10).is_err());

    // TileAngles::latitude must match pixel_to_lonlat accurately.
    let sun = solar_position_from_mjd(61399.097);
    let sat = SatellitePosition {
        lon_deg: 140.7,
        lat_deg: 0.0,
        r_s_km: 42164.0,
        r_eq_km: 6378.137,
        r_pol_km: 6356.7523,
    };
    let rect = TileRect::new(0, 0, 100, 80);
    let angles = compute_tile_angles(&area_small, rect, sun, sat, DEFAULT_ANGLE_COARSE_STEP);
    assert_eq!(angles.latitude.len(), 100 * 80);
    for (lx, ly) in [(0, 0), (50, 40), (99, 79)] {
        let (_, expected_lat) = area_small.pixel_to_lonlat(lx as f64, ly as f64).unwrap();
        let got_lat = angles.latitude[ly * 100 + lx] as f64;
        assert!(
            (got_lat - expected_lat).abs() < 0.05,
            "lat mismatch at ({lx},{ly}): got={got_lat}, expected={expected_lat}"
        );
    }
}

#[test]
fn test_geos_sweep_x_roundtrip_and_fixed_grid() {
    use composat::geo::SweepAxis;
    use composat::CrsDescriptor;

    // GOES-19 ABI 2 km full-disk nominal fixed-grid parameters (5424x5424, 56 urad).
    let sub_lon = -75.2;
    let r_s_km = 42_164.16;
    let r_eq_km = 6_378.137;
    let r_pol_km = 6_356.752_314_14;
    let dim = 5424usize;
    let d_rad = 56.0e-6;
    let x0_rad = -0.151_844;
    let y0_rad = 0.151_844;

    let geos_x = GeosProjection::from_fixed_grid(
        sub_lon,
        r_s_km,
        r_eq_km,
        r_pol_km,
        x0_rad,
        y0_rad,
        d_rad,
        d_rad,
        SweepAxis::X,
    )
    .expect("valid GOES-19 sweep=x projection");

    assert_eq!(geos_x.sweep(), SweepAxis::X);
    assert!(geos_x.proj4_string().contains("+sweep=x"), "{}", geos_x.proj4_string());
    match geos_x.crs_descriptor() {
        CrsDescriptor::Geostationary { sweep, lon_0, .. } => {
            assert_eq!(sweep, 'x');
            assert!((lon_0 - sub_lon).abs() < 1e-12);
        }
        other => panic!("expected Geostationary CRS, got {other:?}"),
    }

    // Same geometry but SweepAxis::Y must NOT be compatible nominal.
    let geos_y = GeosProjection::from_fixed_grid(
        sub_lon,
        r_s_km,
        r_eq_km,
        r_pol_km,
        x0_rad,
        y0_rad,
        d_rad,
        d_rad,
        SweepAxis::Y,
    )
    .unwrap();
    assert!(!geos_x.is_compatible_nominal(&geos_y));
    assert!(geos_x.is_compatible_nominal(&geos_x));

    // Space mask corners and horizon backside rejection.
    assert!(geos_x.pixel_to_lonlat(0.0, 0.0).is_none());
    assert!(geos_x.pixel_to_lonlat((dim - 1) as f64, 0.0).is_none());
    assert!(geos_x.pixel_to_lonlat(0.0, (dim - 1) as f64).is_none());
    assert!(geos_x.pixel_to_lonlat((dim - 1) as f64, (dim - 1) as f64).is_none());
    assert!(geos_x.forward(104.8, 0.0).is_none()); // antipode
    assert!(geos_x.forward(sub_lon, 90.0).is_none());

    // Dense full-disk pixel <-> lon/lat round-trip < 1e-6 px.
    let step = dim / 100;
    let mut max_px_err = 0.0f64;
    let mut tested = 0usize;
    for line in (0..dim).step_by(step) {
        for col in (0..dim).step_by(step) {
            let Some((lon, lat)) = geos_x.pixel_to_lonlat(col as f64, line as f64) else {
                continue;
            };
            let (c2, l2) = geos_x
                .lonlat_to_pixel(lon, lat)
                .unwrap_or_else(|| panic!("sweep=x forward failed for ({lon}, {lat})"));
            max_px_err = max_px_err.max((col as f64 - c2).hypot(line as f64 - l2));
            tested += 1;
        }
    }
    assert!(tested > 5000, "expected dense coverage, got {tested}");
    assert!(
        max_px_err < 1e-6,
        "sweep=x max pixel round-trip error {max_px_err:.3e} >= 1e-6"
    );

    // Representative Americas points lon/lat <-> (x, y) round-trip < 1e-6 deg.
    let mut max_deg_err = 0.0f64;
    for (lon, lat) in [
        (-75.2, 0.0),
        (-74.006, 40.7128),
        (-80.1918, 25.7617),
        (-118.2437, 34.0522),
        (-46.6333, -23.5505),
        (-99.1332, 19.4326),
        (-75.2, 65.0),
        (-75.2, -65.0),
    ] {
        let (x, y) = geos_x.forward(lon, lat).unwrap();
        let (lon2, lat2) = geos_x.inverse(x, y).unwrap();
        max_deg_err = max_deg_err.max(ang_diff_deg(lon, lon2).hypot(lat - lat2));
    }
    assert!(
        max_deg_err < 1e-6,
        "sweep=x max angular round-trip error {max_deg_err:.3e} >= 1e-6 deg"
    );
}

#[test]
fn test_proj4_rejects_invalid_ellipsoid_flattening_and_axis_params() {
    use composat::{ComposatError, CrsDescriptor};

    for bad in [
        "+proj=eqc +a=6371000 +rf=0.5",
        "+proj=eqc +a=6371000 +rf=1.0",
        "+proj=eqc +a=6371000 +f=1.0",
        "+proj=eqc +a=6371000 +f=1.5",
        "+proj=longlat +ellps=WGS84 +rf=0.5",
        "+proj=eqc +R=0",
        "+proj=eqc +a=-1",
        "+proj=eqc +a=6378137 +b=0",
    ] {
        assert!(
            matches!(Proj4Projection::from_proj4(bad), Err(ComposatError::Projection(_))),
            "expected Projection error for '{bad}'"
        );
    }

    let custom_sphere =
        Proj4Projection::from_proj4("+proj=longlat +ellps=WGS84 +R=6371000").unwrap();
    assert!(
        !matches!(custom_sphere.crs_descriptor(), CrsDescriptor::GeographicWgs84),
        "+proj=longlat +ellps=WGS84 +R=6371000 must not take GeographicWgs84 fast path"
    );
}

#[test]
fn test_antimeridian_lonlat_bbox_and_west_boundary() {
    use composat::geo::{project_lonlat_bbox, SweepAxis};
    use composat::ComposatError;

    let assert_roundtrip = |area: &AreaDefinition, tol_deg: f64| {
        let (max_c, max_l) = ((area.width() - 1) as f64, (area.height() - 1) as f64);
        for (lon, lat) in [(175.0, 5.0), (-175.0, -5.0)] {
            let (col, line) = area.lonlat_to_pixel(lon, lat).unwrap();
            assert!(col > 0.0 && col < max_c && line > 0.0 && line < max_l);
            let (lon2, lat2) = area.pixel_to_lonlat(col, line).unwrap();
            assert!(ang_diff_deg(lon2, lon) < tol_deg && (lat2 - lat).abs() < tol_deg);
        }
    };

    let wrap = [170.0, -20.0, -170.0, 20.0];
    let ext = [170.0, -20.0, 190.0, 20.0];
    let west = [-180.0, 0.0, -170.0, 10.0];

    // EPSG:4326 equivalence, edges, round-trip, and -180.0 west edge preservation.
    let a4326 = AreaDefinition::from_lonlat_bbox("fiji", "EPSG:4326", wrap, 20, 40).unwrap();
    let a4326_ext = AreaDefinition::from_lonlat_bbox("ext", "EPSG:4326", ext, 20, 40).unwrap();
    assert_eq!(a4326.extent(), ext);
    assert_eq!(a4326.extent(), a4326_ext.extent());
    for (col, exp_lon) in [(-0.5, 170.0), (9.5, 180.0), (19.5, -170.0)] {
        assert!(ang_diff_deg(a4326.pixel_to_lonlat(col, 19.5).unwrap().0, exp_lon) < 1e-9);
    }
    assert_roundtrip(&a4326, 1e-9);
    assert_eq!(
        AreaDefinition::from_lonlat_bbox("west", "EPSG:4326", west, 10, 10)
            .unwrap()
            .extent(),
        west
    );

    // EPSG:3857 continuous extent, resolution sizing, round-trip, and -180.0 west edge.
    let wm = AreaDefinition::from_lonlat_bbox("wm", "EPSG:3857", wrap, 100, 100).unwrap();
    assert!(wm.extent()[2] > 20_037_508.0);
    assert!(((wm.extent()[2] - wm.extent()[0]) - 2_226_389.816).abs() < 1.0);
    let wm_res = AreaDefinition::from_lonlat_bbox_resolution("wm_res", "EPSG:3857", wrap, 10_000.0)
        .unwrap();
    assert!((220..=226).contains(&wm_res.width()));
    assert_roundtrip(&wm, 1e-6);
    let wm_west = AreaDefinition::from_lonlat_bbox("wm_west", "EPSG:3857", west, 10, 10)
        .unwrap()
        .extent();
    assert!((wm_west[0] + 20_037_508.343).abs() < 1.0 && (wm_west[2] + 18_924_313.435).abs() < 1.0);

    // GeosProjection equivalence.
    let geos = GeosProjection::from_cgms(
        140.7, 42_164.0, 6_378.137, 6_356.752_3, 20_466_275, 20_466_275, 2750.5, 2750.5,
        SweepAxis::Y,
    )
    .unwrap();
    assert_eq!(project_lonlat_bbox(&geos, wrap).unwrap(), project_lonlat_bbox(&geos, ext).unwrap());

    // Pacific-centered Mercator, LCC, and polar stereographic projections.
    for (proj_str, bbox) in [
        ("+proj=merc +lon_0=180 +datum=WGS84 +units=m +no_defs", wrap),
        (
            "+proj=lcc +lat_1=30 +lat_2=60 +lat_0=45 +lon_0=180 +datum=WGS84 +units=m +no_defs",
            [170.0, 30.0, -170.0, 60.0],
        ),
        ("+proj=stere +lat_0=90 +lon_0=0 +datum=WGS84 +units=m +no_defs", [170.0, 65.0, -170.0, 80.0]),
    ] {
        let area = AreaDefinition::from_lonlat_bbox("pac", proj_str, bbox, 64, 64).unwrap();
        let width_m = area.extent()[2] - area.extent()[0];
        assert!(width_m > 0.0 && width_m < 2_500_000.0, "proj='{proj_str}' width_m={width_m}");
        for (lon, lat) in [(bbox[0], bbox[1]), (bbox[2], bbox[1]), (bbox[0], bbox[3]), (bbox[2], bbox[3])] {
            let (col, line) = area.lonlat_to_pixel(lon, lat).unwrap();
            assert!((-0.51..=63.51).contains(&col) && (-0.51..=63.51).contains(&line));
        }
    }

    // Non-WGS84 geographic Proj4 unwrapping and round-trip.
    let grs80 = AreaDefinition::from_lonlat_bbox(
        "grs80",
        "+proj=longlat +ellps=GRS80 +no_defs",
        wrap,
        40,
        40,
    )
    .unwrap();
    for (got, want) in grs80.extent().into_iter().zip(ext) {
        assert!((got - want).abs() < 1e-6);
    }
    assert_roundtrip(&grs80, 1e-6);

    // Cut-meridian rejection and invalid bboxes.
    let merc_cut =
        Proj4Projection::from_proj4("+proj=merc +lon_0=0 +datum=WGS84 +units=m +no_defs").unwrap();
    assert!(matches!(project_lonlat_bbox(&merc_cut, wrap), Err(ComposatError::InvalidArea(_))));
    let wgs84 = Proj4Projection::from_proj4("EPSG:4326").unwrap();
    for bad in [
        [10.0, 0.0, 10.0, 10.0],
        [180.0, 0.0, -180.0, 10.0],
        [200.0, 0.0, 170.0, 10.0],
        [-100.0, 0.0, 300.0, 10.0],
        [-190.0, 0.0, 10.0, 10.0],
    ] {
        assert!(matches!(project_lonlat_bbox(&wgs84, bad), Err(ComposatError::InvalidArea(_))));
    }
}
