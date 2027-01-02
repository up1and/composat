//! Group 2: GEOS/Proj4 round-trip, antimeridian bbox, NightBackground [0,360] wrap,
//! coarse angle grid, NativeDownsample f64 oracle, and inverse-projection bounds.
//! Covers historical fixes: `5cfab46`, `d6081c7`, `c85f118`, `c9c9e99`, `870738d`.

use std::sync::Arc;

use proptest::prelude::*;

use composat::band::{BandKey, BandMeta, CalibMode, CalibrationLut, CalibrationTarget, PhysicalQuantity, SensorKind};
use composat::compositor::NightBackground;
use composat::error::Result;
use composat::geo::{
    fill_tile_angles, normalize_geographic_bbox, AreaDefinition, GeosProjection, Proj4Projection,
    Projection, SatellitePosition, SolarPosition, SweepAxis, TileAngles,
};
use composat::reader::{segments_for_bbox, BandSource, SatelliteDataset};
use composat::resample::{BandResampler, ResampleMethod, ResampleScratch, TileCoordMap, TileRect};
use composat::store::{BandStore, BandStoreContext, BandStoreMode};

fn himawari_geos(width: usize, height: usize, sweep: SweepAxis) -> AreaDefinition {
    let step = 0.307_428_08 / (height as f64);
    let half = 0.5 * 0.307_428_08;
    let geos = GeosProjection::from_fixed_grid(
        140.7,
        42_164.0,
        6_378.137,
        6_356.7523,
        -half + 0.5 * step,
        half - 0.5 * step,
        step,
        step,
        sweep,
    )
    .unwrap();
    AreaDefinition::from_geos_grid("geos_prop", geos, width, height, 0).unwrap()
}

struct MemBandSource {
    meta: BandMeta,
    data: Vec<u16>,
    fill: u16,
}

impl BandSource for MemBandSource {
    fn meta(&self) -> &BandMeta {
        &self.meta
    }

    fn read_rect_raw(&self, x: usize, y: usize, w: usize, h: usize, dst: &mut [u16]) -> Result<()> {
        let sw = self.meta.area.width();
        for row in 0..h {
            let src_off = (y + row) * sw + x;
            let dst_off = row * w;
            dst[dst_off..dst_off + w].copy_from_slice(&self.data[src_off..src_off + w]);
        }
        Ok(())
    }

    fn build_calibrator(
        &self,
        _mode: CalibMode,
        _target: CalibrationTarget,
    ) -> Result<CalibrationLut> {
        let fill = self.fill;
        Ok(CalibrationLut::from_fn(
            self.meta.key.clone(),
            PhysicalQuantity::BrightnessTemperatureK,
            move |dn| if dn == fill { f32::NAN } else { dn as f32 * 0.1 },
        ))
    }
}

struct MemDataset {
    meta: BandMeta,
    source: Arc<dyn BandSource>,
}

impl SatelliteDataset for MemDataset {
    fn sensor(&self) -> SensorKind {
        SensorKind::Ahi
    }
    fn platform(&self) -> &str {
        "Mock"
    }
    fn obs_time_midpoint_mjd(&self) -> f64 {
        60_000.0
    }
    fn satellite_position(&self) -> SatellitePosition {
        SatellitePosition {
            lon_deg: 140.7,
            lat_deg: 0.0,
            r_s_km: 42_164.0,
            r_eq_km: 6_378.137,
            r_pol_km: 6_356.7523,
        }
    }
    fn available_bands(&self) -> Vec<BandKey> {
        vec![self.meta.key.clone()]
    }
    fn band_meta(&self, _band: &BandKey) -> Result<&BandMeta> {
        Ok(&self.meta)
    }
    fn open_band(&self, _band: &BandKey, _ctx: &BandStoreContext) -> Result<Arc<dyn BandSource>> {
        Ok(Arc::clone(&self.source))
    }
}

proptest! {
    #[test]
    fn geos_and_proj4_round_trip(
        lon_off in -55.0_f64..55.0,
        lat in -55.0_f64..55.0,
        sweep_x in any::<bool>(),
    ) {
        let sweep = if sweep_x { SweepAxis::X } else { SweepAxis::Y };
        let geos = GeosProjection::from_fixed_grid(
            140.7, 42_164.0, 6_378.137, 6_356.7523, -0.15, 0.15, 5e-5, 5e-5, sweep,
        ).unwrap();
        let lon = 140.7 + lon_off;
        if let Some((x, y)) = geos.forward(lon, lat) {
            let (rlon, rlat) = geos.inverse(x, y).expect("inverse must succeed for forward point");
            let dlon = (rlon - lon + 180.0).rem_euclid(360.0) - 180.0;
            prop_assert!(dlon.abs() < 1e-6 && (rlat - lat).abs() < 1e-6, "GEOS round-trip err: dlon={dlon}, dlat={}", rlat - lat);
        }

        for crs in ["EPSG:4326", "EPSG:3857"] {
            let p = Proj4Projection::from_proj4(crs).unwrap();
            let (x, y) = p.forward(lon_off, lat).unwrap();
            let (rlon, rlat) = p.inverse(x, y).unwrap();
            prop_assert!((rlon - lon_off).abs() < 1e-6 && (rlat - lat).abs() < 1e-6);
        }
    }

    #[test]
    fn antimeridian_bbox_and_segments_equivalence(
        lon_min in 120.0_f64..179.0,
        lon_max_neg in -179.0_f64..-120.0,
        lat_min in -50.0_f64..20.0,
        lat_span in 5.0_f64..40.0,
    ) {
        let lat_max = (lat_min + lat_span).min(55.0);
        let b_wrap = [lon_min, lat_min, lon_max_neg, lat_max];
        let b_ext = [lon_min, lat_min, lon_max_neg + 360.0, lat_max];
        let n_wrap = normalize_geographic_bbox(b_wrap).unwrap();
        let n_ext = normalize_geographic_bbox(b_ext).unwrap();
        for i in 0..4 {
            prop_assert!((n_wrap[i] - n_ext[i]).abs() < 1e-9);
        }
        let s_wrap = segments_for_bbox(SensorKind::Ahi, b_wrap).unwrap();
        let s_ext = segments_for_bbox(SensorKind::Ahi, b_ext).unwrap();
        prop_assert_eq!(s_wrap, s_ext);
    }

    #[test]
    fn night_background_0_360_matches_neg180_180(
        lon in prop_oneof![-165.0_f64..-15.0, 15.0_f64..165.0],
        lat in -80.0_f64..80.0,
    ) {
        let w = 36usize;
        let h = 18usize;
        let mut rgb_180 = vec![0u8; w * h * 3];
        let mut rgb_360 = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let lon_180 = -180.0 + (x as f64 + 0.5) * 10.0;
                let x_360 = ((lon_180.rem_euclid(360.0)) / 10.0).floor() as usize % w;
                let r = ((lon_180 + 180.0) / 360.0 * 250.0) as u8;
                let g = (y as u8) * 12;
                let b = 255u8.saturating_sub(r);
                let i1 = (y * w + x) * 3;
                let i2 = (y * w + x_360) * 3;
                rgb_180[i1..i1 + 3].copy_from_slice(&[r, g, b]);
                rgb_360[i2..i2 + 3].copy_from_slice(&[r, g, b]);
            }
        }
        let bg_180 = NightBackground::from_rgb(w, h, [-180.0, -90.0, 180.0, 90.0], rgb_180).unwrap();
        let bg_360 = NightBackground::from_rgb(w, h, [0.0, -90.0, 360.0, 90.0], rgb_360).unwrap();
        let c1 = bg_180.sample_lonlat(lon, lat);
        let c2 = bg_360.sample_lonlat(lon, lat);
        for k in 0..3 {
            prop_assert!((c1[k] - c2[k]).abs() < 1e-4, "lon={lon} lat={lat}: {c1:?} vs {c2:?}");
        }
    }

    #[test]
    fn fill_tile_angles_coarse_matches_exact_with_no_holes(
        tx in 300usize..650,
        ty in 300usize..650,
        tw in 16usize..64,
        th in 16usize..64,
    ) {
        let area = himawari_geos(1024, 1024, SweepAxis::Y);
        let rect = TileRect::new(tx, ty, tw, th);
        let sun = SolarPosition { sub_solar_lon_deg: 145.0, declination_deg: -10.0 };
        let sat = SatellitePosition {
            lon_deg: 140.7, lat_deg: 0.0, r_s_km: 42_164.0, r_eq_km: 6_378.137, r_pol_km: 6_356.7523,
        };
        let mut coarse = TileAngles::new();
        let mut exact = TileAngles::new();
        fill_tile_angles(&area, rect, sun, sat, 16, &mut coarse);
        fill_tile_angles(&area, rect, sun, sat, 1, &mut exact);

        for i in 0..rect.pixel_count() {
            prop_assert!(coarse.sun_zenith[i].is_finite() && exact.sun_zenith[i].is_finite());
            prop_assert!((coarse.sun_zenith[i] - exact.sun_zenith[i]).abs() < 0.25);
            prop_assert!((coarse.sat_zenith[i] - exact.sat_zenith[i]).abs() < 0.25);
        }
    }

    #[test]
    fn native_downsample_matches_f64_box_mean_oracle(
        ratio in 2usize..=5,
        dw in 2usize..=6,
        dh in 2usize..=6,
        seed in any::<u64>(),
    ) {
        let sw = dw * ratio;
        let sh = dh * ratio;
        let fill = u16::MAX;
        let mut data = Vec::with_capacity(sw * sh);
        let mut state = seed.wrapping_add(1);
        for _ in 0..(sw * sh) {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let r = (state >> 32) as u32;
            if r % 7 == 0 {
                data.push(fill);
            } else {
                data.push((r % 3000) as u16);
            }
        }

        let src_area = himawari_geos(sw, sh, SweepAxis::Y);
        let dst_area = himawari_geos(dw, dh, SweepAxis::Y);
        let key = BandKey::new("B13");
        let meta = BandMeta {
            key: key.clone(),
            area: src_area,
            central_wavelength_um: 10.4,
            nominal_resolution_m: 2000,
            quantity: PhysicalQuantity::BrightnessTemperatureK,
        };
        let ds: Arc<dyn SatelliteDataset> = Arc::new(MemDataset {
            meta: meta.clone(),
            source: Arc::new(MemBandSource { meta, data: data.clone(), fill }),
        });
        let store = BandStore::new(ds, BandStoreMode::Auto { spill_dir: None, lru_budget_bytes: 0 });
        let resampler = BandResampler::new(&store, &key, CalibMode::Nominal).unwrap();
        let mut scratch = ResampleScratch::new();
        let mut got = vec![0.0_f32; dw * dh];
        resampler.resample_tile(&dst_area, TileRect::new(0, 0, dw, dh), ResampleMethod::Bilinear, &mut scratch, &mut got).unwrap();

        for dy in 0..dh {
            for dx in 0..dw {
                let mut sum = 0.0_f64;
                let mut cnt = 0usize;
                for sy in (dy * ratio)..((dy + 1) * ratio) {
                    for sx in (dx * ratio)..((dx + 1) * ratio) {
                        let dn = data[sy * sw + sx];
                        if dn != fill {
                            sum += dn as f64 * 0.1;
                            cnt += 1;
                        }
                    }
                }
                let actual = got[dy * dw + dx];
                if cnt == 0 {
                    prop_assert!(actual.is_nan());
                } else {
                    let expected = (sum / cnt as f64) as f32;
                    prop_assert!((actual - expected).abs() < 1e-3, "got {actual}, expected {expected}");
                }
            }
        }

        // Also verify a non-zero sub-tile matches the corresponding full-tile slice bit-for-bit.
        let (ox, oy) = (1usize, 1usize);
        let (tw, th) = (dw - ox, dh - oy);
        let mut sub = vec![0.0_f32; tw * th];
        resampler.resample_tile(&dst_area, TileRect::new(ox, oy, tw, th), ResampleMethod::Bilinear, &mut scratch, &mut sub).unwrap();
        for sy in 0..th {
            for sx in 0..tw {
                let a = sub[sy * tw + sx];
                let b = got[(oy + sy) * dw + (ox + sx)];
                prop_assert!((a.is_nan() && b.is_nan()) || a.to_bits() == b.to_bits());
            }
        }
    }

    #[test]
    fn tile_coord_map_coarse_matches_exact_within_subpixel_tolerance(
        sweep_x in any::<bool>(),
        use_3857 in any::<bool>(),
        lon_center in 50.0_f64..230.0,
        lat_center in -75.0_f64..75.0,
        lon_span in 10.0_f64..70.0,
        lat_span in 10.0_f64..50.0,
        w in 17usize..85,
        h in 17usize..85,
        use_nearest in any::<bool>(),
    ) {
        let sweep = if sweep_x { SweepAxis::X } else { SweepAxis::Y };
        let src = himawari_geos(2048, 2048, sweep);
        let crs = if use_3857 { "EPSG:3857" } else { "EPSG:4326" };
        let max_lat = if use_3857 { 82.0 } else { 88.0 };
        let lat_min = (lat_center - 0.5 * lat_span).max(-max_lat);
        let lat_max = (lat_center + 0.5 * lat_span).min(max_lat);
        prop_assume!(lat_max > lat_min + 2.0);
        let lon_min = (lon_center - 0.5 * lon_span).max(-180.0);
        let lon_max = (lon_center + 0.5 * lon_span).min(360.0);
        prop_assume!(lon_max > lon_min + 2.0 && lon_max - lon_min < 350.0);

        let dst = AreaDefinition::from_lonlat_bbox("dst_prop", crs, [lon_min, lat_min, lon_max, lat_max], w, h).unwrap();
        let method = if use_nearest { ResampleMethod::Nearest } else { ResampleMethod::Bilinear };
        let tile = TileRect::new(0, 0, w, h);
        let map = TileCoordMap::compute(&src, &dst, tile, method).unwrap();

        let (src_w, src_h) = (src.width(), src.height());
        let (max_c, max_l) = ((src_w - 1) as f64, (src_h - 1) as f64);
        let (edge_max_c, edge_max_l) = (src_w as f64 - 0.5, src_h as f64 - 0.5);
        for ly in 0..h {
            let py = ly as f64;
            for lx in 0..w {
                let exact = dst
                    .pixel_to_lonlat(lx as f64, py)
                    .and_then(|(lon, lat)| src.lonlat_to_pixel(lon, lat))
                    .filter(|&(sc, sl)| {
                        sc.is_finite()
                            && sl.is_finite()
                            && sc >= -0.5
                            && sc <= edge_max_c
                            && sl >= -0.5
                            && sl <= edge_max_l
                    })
                    .map(|(sc, sl)| (sc.clamp(0.0, max_c), sl.clamp(0.0, max_l)));
                let got = map.src_pixel_at(lx, ly);
                match (got, exact) {
                    (Some((gc, gl)), Some((ec, el))) => {
                        let err = (gc - ec).abs().max((gl - el).abs());
                        prop_assert!(
                            err < 0.01,
                            "crs={crs} sweep={sweep:?} method={method:?} bbox=[{lon_min},{lat_min},{lon_max},{lat_max}] ({lx},{ly}): got=({gc},{gl}) exact=({ec},{el}) err={err}"
                        );
                    }
                    (None, None) => {}
                    (g, e) => {
                        prop_assert!(
                            false,
                            "crs={crs} sweep={sweep:?} method={method:?} bbox=[{lon_min},{lat_min},{lon_max},{lat_max}] ({lx},{ly}) validity mismatch: got={g:?} exact={e:?}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn inverse_projection_rejects_out_of_bounds_tile() {
    let src = himawari_geos(64, 64, SweepAxis::Y);
    let dst = AreaDefinition::from_lonlat_bbox("d", "EPSG:4326", [120.0, 0.0, 160.0, 30.0], 32, 32).unwrap();
    let err = TileCoordMap::compute(&src, &dst, TileRect::new(20, 0, 20, 16), ResampleMethod::Bilinear);
    assert!(err.is_err());
}
