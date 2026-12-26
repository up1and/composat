use std::fs::File;
use std::io::Write;
use std::path::Path;
use std::sync::Arc;

use composat::reader::hsd::header::{
    BLOCK1_LEN, BLOCK2_LEN, BLOCK3_LEN, BLOCK4_LEN, BLOCK5_LEN, BLOCK6_LEN, BLOCK7_LEN,
};
use composat::geo::{
    compute_tile_angles, pixel_angles, relative_azimuth_deg, satellite_angles, solar_angles,
    solar_position_from_mjd, GeosProjection, SatellitePosition, SolarPosition,
    DEFAULT_ANGLE_COARSE_STEP,
};
use composat::reader::hsd::HsdDataset;
use composat::resample::{
    detect_strategy, BandResampler, ResampleScratch, ResampleStrategy, TileCoordMap, TileRect,
};
use composat::store::BandStore;
use composat::{AreaDefinition, BandId, BandKey, BandStoreMode, CalibMode, ResampleMethod};
use tempfile::TempDir;

fn push_ascii(buf: &mut Vec<u8>, s: &str, len: usize) {
    let mut fixed = vec![b' '; len];
    let b = s.as_bytes();
    let n = b.len().min(len);
    fixed[..n].copy_from_slice(&b[..n]);
    buf.extend_from_slice(&fixed);
}

#[allow(clippy::too_many_arguments)]
fn write_synth_geos_band(
    dir: &Path,
    name: &str,
    band_number: u16,
    width: u16,
    height: u16,
    cfac: u32,
    coff: f32,
    pixels: &[u16],
) {
    assert_eq!(pixels.len(), (width as usize) * (height as usize));
    let total_header_len =
        (BLOCK1_LEN + BLOCK2_LEN + BLOCK3_LEN + BLOCK4_LEN + BLOCK5_LEN + BLOCK6_LEN + BLOCK7_LEN)
            as u32;
    let total_data_len = (pixels.len() * 2) as u32;
    let mut out = Vec::with_capacity(total_header_len as usize + total_data_len as usize);

    // Block #1
    out.push(1);
    out.extend_from_slice(&(BLOCK1_LEN as u16).to_le_bytes());
    out.extend_from_slice(&11u16.to_le_bytes());
    out.push(0); // LE
    push_ascii(&mut out, "Himawari-9", 16);
    push_ascii(&mut out, "MSC", 16);
    push_ascii(&mut out, "FLDK", 4);
    push_ascii(&mut out, "  ", 2);
    out.extend_from_slice(&220u16.to_le_bytes());
    out.extend_from_slice(&61399.097465f64.to_le_bytes());
    out.extend_from_slice(&61399.097847f64.to_le_bytes());
    out.extend_from_slice(&61399.098f64.to_le_bytes());
    out.extend_from_slice(&total_header_len.to_le_bytes());
    out.extend_from_slice(&total_data_len.to_le_bytes());
    out.extend_from_slice(&[0u8; 4]);
    push_ascii(&mut out, "1.3", 32);
    push_ascii(&mut out, name, 128);
    out.extend_from_slice(&[0u8; 40]);

    // Block #2
    out.push(2);
    out.extend_from_slice(&(BLOCK2_LEN as u16).to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(&width.to_le_bytes());
    out.extend_from_slice(&height.to_le_bytes());
    out.push(0);
    out.extend_from_slice(&[0u8; 40]);

    // Block #3
    out.push(3);
    out.extend_from_slice(&(BLOCK3_LEN as u16).to_le_bytes());
    out.extend_from_slice(&140.7f64.to_le_bytes());
    out.extend_from_slice(&cfac.to_le_bytes());
    out.extend_from_slice(&cfac.to_le_bytes());
    out.extend_from_slice(&coff.to_le_bytes());
    out.extend_from_slice(&coff.to_le_bytes());
    out.extend_from_slice(&42164.0f64.to_le_bytes());
    out.extend_from_slice(&6378.137f64.to_le_bytes());
    out.extend_from_slice(&6356.7523f64.to_le_bytes());
    out.extend_from_slice(&0.00669438444f64.to_le_bytes());
    out.extend_from_slice(&0.993305616f64.to_le_bytes());
    out.extend_from_slice(&1.006739501f64.to_le_bytes());
    out.extend_from_slice(&1737122264.0f64.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&4u16.to_le_bytes());
    out.extend_from_slice(&[0u8; 40]);

    // Block #4
    out.push(4);
    out.extend_from_slice(&(BLOCK4_LEN as u16).to_le_bytes());
    out.extend_from_slice(&61399.0975f64.to_le_bytes());
    out.extend_from_slice(&140.7f64.to_le_bytes());
    out.extend_from_slice(&0.0f64.to_le_bytes());
    out.extend_from_slice(&42164.0f64.to_le_bytes());
    out.extend_from_slice(&140.7f64.to_le_bytes());
    out.extend_from_slice(&0.0f64.to_le_bytes());
    for _ in 0..6 {
        out.extend_from_slice(&0.0f64.to_le_bytes());
    }
    out.extend_from_slice(&[0u8; 40]);

    // Block #5 (VNIR simple linear: reflectance% = count * 0.1)
    out.push(5);
    out.extend_from_slice(&(BLOCK5_LEN as u16).to_le_bytes());
    out.extend_from_slice(&band_number.to_le_bytes());
    out.extend_from_slice(&0.47f64.to_le_bytes());
    out.extend_from_slice(&11u16.to_le_bytes());
    out.extend_from_slice(&65535u16.to_le_bytes());
    out.extend_from_slice(&65534u16.to_le_bytes());
    out.extend_from_slice(&0.001f64.to_le_bytes()); // gain
    out.extend_from_slice(&0.0f64.to_le_bytes()); // offset
    out.extend_from_slice(&1.0f64.to_le_bytes()); // rad_to_albedo -> 0.001 * 1.0 * 100 = 0.1%
    out.extend_from_slice(&0.0f64.to_le_bytes());
    out.extend_from_slice(&0.0f64.to_le_bytes());
    out.extend_from_slice(&0.0f64.to_le_bytes());
    out.extend_from_slice(&[0u8; 80]);

    // Block #6
    out.push(6);
    out.extend_from_slice(&(BLOCK6_LEN as u16).to_le_bytes());
    out.extend_from_slice(&[0u8; BLOCK6_LEN - 3]);

    // Block #7
    out.push(7);
    out.extend_from_slice(&(BLOCK7_LEN as u16).to_le_bytes());
    out.push(1); // total segments
    out.push(1); // seq no
    out.extend_from_slice(&1u16.to_le_bytes()); // first line 1-based
    out.extend_from_slice(&[0u8; 40]);

    assert_eq!(out.len(), total_header_len as usize);
    for &p in pixels {
        out.extend_from_slice(&p.to_le_bytes());
    }

    let mut f = File::create(dir.join(name)).unwrap();
    f.write_all(&out).unwrap();
}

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
fn test_native_multires_resample_parity_and_nan_safety() {
    let tmp = TempDir::new().unwrap();
    // Create matching 40x40 (coarse) and 80x80 (fine) synthetic full-disk-centered GEOS grids.
    let sw = 40usize;
    let dw = 80usize;
    let cfac_s = 148_800u32;
    let cfac_d = 297_600u32;
    let coff_s = 20.5f32;
    let coff_d = 40.5f32;

    let mut src_px = vec![0u16; sw * sw];
    for y in 0..sw {
        for x in 0..sw {
            // Leave outer ring as Space Mask (65534) to test NaN-safety.
            if x < 2 || y < 2 || x >= sw - 2 || y >= sw - 2 {
                src_px[y * sw + x] = 65534;
            } else {
                src_px[y * sw + x] = (x * 10 + y * 5 + 100) as u16;
            }
        }
    }
    let dst_px = vec![100u16; dw * dw];

    write_synth_geos_band(tmp.path(), "B05_2KM.DAT", 5, sw as u16, sw as u16, cfac_s, coff_s, &src_px);
    write_synth_geos_band(tmp.path(), "B01_1KM.DAT", 1, dw as u16, dw as u16, cfac_d, coff_d, &dst_px);

    let ds = Arc::new(HsdDataset::from_dir(tmp.path()).unwrap());
    let store = BandStore::new(ds, BandStoreMode::Auto);

    let b05 = BandKey::from(BandId::B05);
    let b01 = BandKey::from(BandId::B01);
    let coarse = BandResampler::new(&store, &b05, CalibMode::Nominal).unwrap();
    let fine = BandResampler::new(&store, &b01, CalibMode::Nominal).unwrap();

    assert_eq!(
        detect_strategy(coarse.src_area(), coarse.src_area()),
        ResampleStrategy::NativeDirect
    );
    assert_eq!(
        detect_strategy(coarse.src_area(), fine.src_area()),
        ResampleStrategy::NativeUpsample { ratio: 2 }
    );
    assert_eq!(
        detect_strategy(fine.src_area(), coarse.src_area()),
        ResampleStrategy::NativeDownsample { ratio: 2 }
    );

    let mut scratch = ResampleScratch::new();

    // Upsample fast path vs generic TileCoordMap.
    let tile_up = TileRect::new(0, 0, dw, dw);
    let mut fast_up = vec![0.0f32; dw * dw];
    let mut gen_up = vec![0.0f32; dw * dw];
    coarse
        .resample_tile(
            fine.src_area(),
            tile_up,
            ResampleMethod::Bilinear,
            &mut scratch,
            &mut fast_up,
        )
        .unwrap();
    let map_up =
        TileCoordMap::compute(coarse.src_area(), fine.src_area(), tile_up, ResampleMethod::Bilinear)
            .unwrap();
    coarse
        .resample_tile_with_map(&map_up, ResampleMethod::Bilinear, &mut scratch, &mut gen_up)
        .unwrap();

    let mut compared_on_disk = 0usize;
    for y in 4..dw - 4 {
        for x in 4..dw - 4 {
            let idx = y * dw + x;
            let a = fast_up[idx];
            let b = gen_up[idx];
            if b.is_nan() {
                continue; // Outside Earth disk in inverse projection
            }
            assert!(
                (a - b).abs() < 1e-2,
                "upsample mismatch at ({x},{y}): fast={a} vs generic={b}"
            );
            compared_on_disk += 1;
        }
    }
    assert!(compared_on_disk > 2000, "expected dense on-disk comparison, got {compared_on_disk}");
    // Outer ring nearest corner is Space Mask -> must stay NaN (no bleed!).
    assert!(fast_up[0].is_nan());
    assert!(fast_up[dw + 1].is_nan());

    // Downsample fast path vs generic TileCoordMap.
    let tile_dn = TileRect::new(0, 0, sw, sw);
    let mut fast_dn = vec![0.0f32; sw * sw];
    let mut gen_dn = vec![0.0f32; sw * sw];
    fine.resample_tile(
        coarse.src_area(),
        tile_dn,
        ResampleMethod::Bilinear,
        &mut scratch,
        &mut fast_dn,
    )
    .unwrap();
    let map_dn =
        TileCoordMap::compute(fine.src_area(), coarse.src_area(), tile_dn, ResampleMethod::Bilinear)
            .unwrap();
    fine.resample_tile_with_map(&map_dn, ResampleMethod::Bilinear, &mut scratch, &mut gen_dn)
        .unwrap();
    for i in 0..(sw * sw) {
        if !fast_dn[i].is_nan() && !gen_dn[i].is_nan() {
            assert!((fast_dn[i] - gen_dn[i]).abs() < 1e-2);
        }
    }
}

#[test]
fn test_cross_projection_resample_4326_and_lcc_minimal_io() {
    let tmp = TempDir::new().unwrap();
    // 200x200 full-disk-ish GEOS grid encoding smooth linear f(lon, lat).
    let dim = 200usize;
    let cfac = 744_000u32;
    let coff = 100.5f32;
    let proj_info = composat::reader::hsd::ProjectionInfo {
        sub_lon: 140.7,
        cfac,
        lfac: cfac,
        coff,
        loff: coff,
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
    let geos = GeosProjection::from_hsd_projection(&proj_info).unwrap();

    let field_fn = |lon: f64, lat: f64| -> f64 { (lon - 90.0) * 1.0 + (lat + 60.0) * 2.0 };
    let mut px_b1 = vec![65534u16; dim * dim];
    let mut px_b2 = vec![65534u16; dim * dim];
    for y in 0..dim {
        for x in 0..dim {
            if let Some((lon, lat)) = geos.pixel_to_lonlat(x as f64, y as f64) {
                let v = (field_fn(lon, lat) * 10.0).round().clamp(0.0, 60000.0) as u16;
                px_b1[y * dim + x] = v;
                px_b2[y * dim + x] = v.saturating_add(50); // +5.0%
            }
        }
    }

    write_synth_geos_band(tmp.path(), "B01.DAT", 1, dim as u16, dim as u16, cfac, coff, &px_b1);
    write_synth_geos_band(tmp.path(), "B02.DAT", 2, dim as u16, dim as u16, cfac, coff, &px_b2);

    let ds = Arc::new(HsdDataset::from_dir(tmp.path()).unwrap());
    let store = BandStore::new(ds, BandStoreMode::Auto);
    let b01 = BandKey::from(BandId::B01);
    let b02 = BandKey::from(BandId::B02);
    let r1 = BandResampler::new(&store, &b01, CalibMode::Nominal).unwrap();
    let r2 = BandResampler::new(&store, &b02, CalibMode::Nominal).unwrap();

    // Resample to East Asia EPSG:4326 and reuse TileCoordMap across B01 & B02.
    let area_4326 =
        AreaDefinition::from_proj4("east_asia", "EPSG:4326", 45, 35, [100.0, 10.0, 145.0, 45.0])
            .unwrap();
    let tile = TileRect::new(0, 0, 45, 35);
    let map = TileCoordMap::compute(r1.src_area(), &area_4326, tile, ResampleMethod::Bilinear)
        .unwrap();
    let mut scratch = ResampleScratch::new();
    let mut out1 = vec![0.0f32; 45 * 35];
    let mut out2 = vec![0.0f32; 45 * 35];
    r1.resample_tile_with_map(&map, ResampleMethod::Bilinear, &mut scratch, &mut out1)
        .unwrap();
    r2.resample_tile_with_map(&map, ResampleMethod::Bilinear, &mut scratch, &mut out2)
        .unwrap();

    for ly in 2..33 {
        for lx in 2..43 {
            let idx = ly * 45 + lx;
            let (lon, lat) = area_4326.pixel_to_lonlat(lx as f64, ly as f64).unwrap();
            let expected = field_fn(lon, lat);
            assert!(
                (out1[idx] as f64 - expected).abs() < 0.2,
                "4326 mismatch at ({lon},{lat}): got {}, expected {expected}",
                out1[idx]
            );
            assert!(
                (out2[idx] - out1[idx] - 5.0).abs() < 0.05,
                "TileCoordMap reuse mismatch: b2={}, b1={}",
                out2[idx],
                out1[idx]
            );
        }
    }

    // Resample to China LCC.
    let area_lcc = AreaDefinition::from_proj4(
        "china_lcc",
        "+proj=lcc +lat_1=25 +lat_2=47 +lat_0=35 +lon_0=105 +ellps=WGS84",
        30,
        24,
        [-1_500_000.0, -1_000_000.0, 1_500_000.0, 1_000_000.0],
    )
    .unwrap();
    let mut out_lcc = vec![0.0f32; 30 * 24];
    r1.resample_tile(
        &area_lcc,
        TileRect::new(0, 0, 30, 24),
        ResampleMethod::Bilinear,
        &mut scratch,
        &mut out_lcc,
    )
    .unwrap();
    for ly in 2..22 {
        for lx in 2..28 {
            let (lon, lat) = area_lcc.pixel_to_lonlat(lx as f64, ly as f64).unwrap();
            let expected = field_fn(lon, lat);
            assert!(
                (out_lcc[ly * 30 + lx] as f64 - expected).abs() < 0.2,
                "LCC mismatch at ({lon},{lat}): got {}, expected {expected}",
                out_lcc[ly * 30 + lx]
            );
        }
    }

    // Out-of-disk tile produces all NaN with zero decompression.
    let far_area =
        AreaDefinition::from_proj4("atlantic", "EPSG:4326", 16, 16, [-50.0, -10.0, -30.0, 10.0])
            .unwrap();
    let mut out_far = vec![0.0f32; 16 * 16];
    let far_map = TileCoordMap::compute(
        r1.src_area(),
        &far_area,
        TileRect::new(0, 0, 16, 16),
        ResampleMethod::Bilinear,
    )
    .unwrap();
    assert!(far_map.src_bounds().is_none());
    r1.resample_tile_with_map(&far_map, ResampleMethod::Bilinear, &mut scratch, &mut out_far)
        .unwrap();
    assert!(out_far.iter().all(|v| v.is_nan()));
    assert_eq!(store.stats().segments_decompressed, 0);
}
