mod common;

use std::sync::Arc;

use composat::geo::GeosProjection;
use composat::reader::hsd::HsdDataset;
use composat::resample::{
    detect_strategy, BandResampler, ResampleScratch, ResampleStrategy, TileCoordMap, TileRect,
};
use composat::store::BandStore;
use composat::{AreaDefinition, BandKey, BandStoreMode, CalibMode, ResampleMethod};
use tempfile::TempDir;

use common::hsd::{write_synth_geos_band};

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
    let store = BandStore::new(ds, BandStoreMode::auto());

    let b05 = BandKey::new("B05");
    let b01 = BandKey::new("B01");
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
    let store = BandStore::new(ds, BandStoreMode::auto());
    let b01 = BandKey::new("B01");
    let b02 = BandKey::new("B02");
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

#[test]
fn test_native_downsample_box_mean_and_nan_safety() {
    let tmp = TempDir::new().unwrap();
    let dst_dim = 16usize;
    let base_cfac = 148_800u32;

    // B01: 16x16 target grid.
    let px_b01 = vec![0u16; dst_dim * dst_dim];
    write_synth_geos_band(
        tmp.path(),
        "B01_COARSE.DAT",
        1,
        dst_dim as u16,
        dst_dim as u16,
        base_cfac,
        8.5,
        &px_b01,
    );

    // B02: 32x32 (ratio = 2), block (3, 3) has v11 = Space Mask (65534 -> NaN).
    let d2 = dst_dim * 2;
    let mut px_b02 = vec![100u16; d2 * d2];
    let bx0 = 3 * 2;
    let by0 = 3 * 2;
    px_b02[by0 * d2 + bx0] = 100;
    px_b02[by0 * d2 + bx0 + 1] = 200;
    px_b02[(by0 + 1) * d2 + bx0] = 300;
    px_b02[(by0 + 1) * d2 + bx0 + 1] = 65534;
    write_synth_geos_band(
        tmp.path(),
        "B02_R2.DAT",
        2,
        d2 as u16,
        d2 as u16,
        base_cfac * 2,
        16.5,
        &px_b02,
    );

    // B03: 48x48 (ratio = 3), center pixel = 900 (90.0%), outer 8 = 0 (0.0%) -> mean = 10.0%.
    let d3 = dst_dim * 3;
    let mut px_b03 = vec![0u16; d3 * d3];
    for dy in 0..dst_dim {
        for dx in 0..dst_dim {
            px_b03[(dy * 3 + 1) * d3 + (dx * 3 + 1)] = 900;
        }
    }
    write_synth_geos_band(
        tmp.path(),
        "B03_R3.DAT",
        3,
        d3 as u16,
        d3 as u16,
        base_cfac * 3,
        24.5,
        &px_b03,
    );

    // B04: 64x64 (ratio = 4), inner 2x2 = 1000 (100.0%), outer 12 = 200 (20.0%) -> mean = 40.0%.
    let d4 = dst_dim * 4;
    let mut px_b04 = vec![200u16; d4 * d4];
    for dy in 0..dst_dim {
        for dx in 0..dst_dim {
            for ky in 1..=2 {
                for kx in 1..=2 {
                    px_b04[(dy * 4 + ky) * d4 + (dx * 4 + kx)] = 1000;
                }
            }
        }
    }
    // Cell (5, 4): inner 2x2 set to Space Mask (65534) -> finite outer 12 mean = 20.0%.
    for ky in 1..=2 {
        for kx in 1..=2 {
            px_b04[(4 * 4 + ky) * d4 + (5 * 4 + kx)] = 65534;
        }
    }
    // Cell (6, 4): all 16 pixels set to Space Mask (65534) -> NaN.
    for ky in 0..4 {
        for kx in 0..4 {
            px_b04[(4 * 4 + ky) * d4 + (6 * 4 + kx)] = 65534;
        }
    }
    write_synth_geos_band(
        tmp.path(),
        "B04_R4.DAT",
        4,
        d4 as u16,
        d4 as u16,
        base_cfac * 4,
        32.5,
        &px_b04,
    );

    let ds = Arc::new(HsdDataset::from_dir(tmp.path()).unwrap());
    let store = BandStore::new(ds, BandStoreMode::auto());

    let r_dst = BandResampler::new(&store, &BandKey::new("B01"), CalibMode::Nominal).unwrap();
    let r2 = BandResampler::new(&store, &BandKey::new("B02"), CalibMode::Nominal).unwrap();
    let r3 = BandResampler::new(&store, &BandKey::new("B03"), CalibMode::Nominal).unwrap();
    let r4 = BandResampler::new(&store, &BandKey::new("B04"), CalibMode::Nominal).unwrap();

    assert_eq!(
        detect_strategy(r2.src_area(), r_dst.src_area()),
        ResampleStrategy::NativeDownsample { ratio: 2 }
    );
    assert_eq!(
        detect_strategy(r3.src_area(), r_dst.src_area()),
        ResampleStrategy::NativeDownsample { ratio: 3 }
    );
    assert_eq!(
        detect_strategy(r4.src_area(), r_dst.src_area()),
        ResampleStrategy::NativeDownsample { ratio: 4 }
    );

    let full_tile = TileRect::new(0, 0, dst_dim, dst_dim);
    let mut scratch = ResampleScratch::new();

    // Ratio 4: full tile Bilinear box-mean + NaN handling.
    let mut out4 = vec![0.0f32; full_tile.pixel_count()];
    r4.resample_tile(
        r_dst.src_area(),
        full_tile,
        ResampleMethod::Bilinear,
        &mut scratch,
        &mut out4,
    )
    .unwrap();
    for dy in 0..dst_dim {
        for dx in 0..dst_dim {
            let v = out4[dy * dst_dim + dx];
            match (dx, dy) {
                (5, 4) => assert!(
                    (v - 20.0).abs() < 1e-4,
                    "ratio=4 partial-NaN cell (5,4): expected 20.0, got {v}"
                ),
                (6, 4) => assert!(
                    v.is_nan(),
                    "ratio=4 all-NaN cell (6,4): expected NaN, got {v}"
                ),
                _ => assert!(
                    (v - 40.0).abs() < 1e-4,
                    "ratio=4 cell ({dx},{dy}): expected 40.0, got {v}"
                ),
            }
        }
    }

    // Ratio 4: non-zero-origin sub-tile matches exact box-mean values.
    let sub_tile = TileRect::new(4, 3, 6, 5);
    let mut out4_sub = vec![0.0f32; sub_tile.pixel_count()];
    r4.resample_tile(
        r_dst.src_area(),
        sub_tile,
        ResampleMethod::Bilinear,
        &mut scratch,
        &mut out4_sub,
    )
    .unwrap();
    for ly in 0..sub_tile.height {
        for lx in 0..sub_tile.width {
            let dx = sub_tile.x + lx;
            let dy = sub_tile.y + ly;
            let v = out4_sub[ly * sub_tile.width + lx];
            match (dx, dy) {
                (5, 4) => assert!(
                    (v - 20.0).abs() < 1e-4,
                    "ratio=4 sub-tile (5,4): expected 20.0, got {v}"
                ),
                (6, 4) => assert!(
                    v.is_nan(),
                    "ratio=4 sub-tile (6,4): expected NaN, got {v}"
                ),
                _ => assert!(
                    (v - 40.0).abs() < 1e-4,
                    "ratio=4 sub-tile ({dx},{dy}): expected 40.0, got {v}"
                ),
            }
        }
    }

    // Ratio 4: Nearest still point-samples inner pixel (100.0), not box-mean (40.0).
    let mut out4_nn = vec![0.0f32; full_tile.pixel_count()];
    r4.resample_tile(
        r_dst.src_area(),
        full_tile,
        ResampleMethod::Nearest,
        &mut scratch,
        &mut out4_nn,
    )
    .unwrap();
    assert!(
        (out4_nn[2 * dst_dim + 2] - 100.0).abs() < 1e-4,
        "ratio=4 nearest cell (2,2): expected 100.0, got {}",
        out4_nn[2 * dst_dim + 2]
    );

    // Ratio 3: full tile Bilinear box-mean averages all 9 pixels -> 10.0%.
    let mut out3 = vec![0.0f32; full_tile.pixel_count()];
    r3.resample_tile(
        r_dst.src_area(),
        full_tile,
        ResampleMethod::Bilinear,
        &mut scratch,
        &mut out3,
    )
    .unwrap();
    for (i, &v) in out3.iter().enumerate() {
        assert!(
            (v - 10.0).abs() < 1e-4,
            "ratio=3 pixel {i}: expected 10.0, got {v}"
        );
    }

    // Ratio 2: partial NaN at bottom-right corner v11 uses symmetric finite mean (20.0%).
    let mut out2 = vec![0.0f32; full_tile.pixel_count()];
    r2.resample_tile(
        r_dst.src_area(),
        full_tile,
        ResampleMethod::Bilinear,
        &mut scratch,
        &mut out2,
    )
    .unwrap();
    let v_nan_edge = out2[3 * dst_dim + 3];
    assert!(
        (v_nan_edge - 20.0).abs() < 1e-4,
        "ratio=2 partial-NaN cell (3,3): expected 20.0, got {v_nan_edge}"
    );
}
