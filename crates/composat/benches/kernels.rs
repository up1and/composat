use std::hint::black_box;
use std::sync::Arc;
use std::time::Duration;

use composat::enhancer::{encode_rgb_tile, ChannelStretch, PixelFormat, RgbEnhancement};
use composat::geo::{
    fill_tile_angles, AreaDefinition, GeosProjection, SatellitePosition, SolarPosition, SweepAxis,
    TileAngles, DEFAULT_ANGLE_COARSE_STEP,
};
use composat::modifier::{
    rayleigh_correct_slice, RayleighConfig, RayleighLut, RayleighSource, DEFAULT_ATMOSPHERE,
};
use composat::resample::{ResampleMethod, TileCoordMap, TileRect};
use composat::writer::{BigTiffMode, Compression, GeoTiffOptions, GeoTiffWriter, TiffLayout};
use criterion::{criterion_group, criterion_main, Criterion};

fn himawari_geos_2km() -> AreaDefinition {
    let geos = GeosProjection::from_fixed_grid(
        140.7,
        42_164.0,
        6_378.137,
        6_356.7523,
        -0.153_714_04,
        0.153_714_04,
        5.588_799e-5,
        5.588_799e-5,
        SweepAxis::Y,
    )
    .expect("valid GEOS 2km");
    AreaDefinition::from_geos_grid("himawari_2km", geos, 5500, 5500, 0).expect("valid area")
}

fn synthetic_rayleigh_lut() -> RayleighLut {
    let sunz: Vec<f32> = (0..16).map(|i| 1.0 + i as f32 * 0.6).collect();
    let satz: Vec<f32> = (0..16).map(|i| 1.0 + i as f32 * 0.4).collect();
    let azi: Vec<f32> = (0..19).map(|i| i as f32 * 10.0).collect();
    let mut refl = Vec::with_capacity(sunz.len() * satz.len() * azi.len());
    for &s in &sunz {
        for &v in &satz {
            for &a in &azi {
                let val = (0.8 * s + 0.5 * v + 0.01 * (180.0 - a)).clamp(0.0, 40.0);
                refl.push(val);
            }
        }
    }
    RayleighLut::new(DEFAULT_ATMOSPHERE, "ahi", "B01", 0, sunz, satz, azi, refl)
        .expect("valid synthetic RLUT")
}

fn bench_tile_coord_map(c: &mut Criterion) {
    let src = himawari_geos_2km();
    let dst_4326 = AreaDefinition::from_lonlat_bbox(
        "east_asia_4326",
        "EPSG:4326",
        [75.0, 0.0, 160.0, 55.0],
        2048,
        1536,
    )
    .unwrap();
    let dst_3857 = AreaDefinition::from_lonlat_bbox(
        "east_asia_3857",
        "EPSG:3857",
        [75.0, 0.0, 160.0, 55.0],
        2048,
        1536,
    )
    .unwrap();
    let tile = TileRect::new(512, 512, 512, 512);
    let mut map = TileCoordMap::empty();

    let mut g = c.benchmark_group("tile_coord_map_512x512");
    g.sample_size(20).measurement_time(Duration::from_secs(3));
    g.bench_function("geos_to_epsg4326", |b| {
        b.iter(|| {
            map.compute_into(&src, &dst_4326, tile, ResampleMethod::Bilinear)
                .unwrap();
            black_box(&map);
        })
    });
    g.bench_function("geos_to_epsg3857", |b| {
        b.iter(|| {
            map.compute_into(&src, &dst_3857, tile, ResampleMethod::Bilinear)
                .unwrap();
            black_box(&map);
        })
    });
    g.finish();
}

fn bench_fill_tile_angles(c: &mut Criterion) {
    let area = himawari_geos_2km();
    let tile = TileRect::new(2048, 2048, 512, 512);
    let sun = SolarPosition {
        sub_solar_lon_deg: 144.8,
        declination_deg: -23.4,
    };
    let sat = SatellitePosition {
        lon_deg: 140.7,
        lat_deg: 0.0,
        r_s_km: 42_164.0,
        r_eq_km: 6_378.137,
        r_pol_km: 6_356.7523,
    };
    let mut buf = TileAngles::new();

    let mut g = c.benchmark_group("fill_tile_angles_512x512");
    g.sample_size(20).measurement_time(Duration::from_secs(3));
    g.bench_function("coarse_step_32", |b| {
        b.iter(|| {
            fill_tile_angles(&area, tile, sun, sat, DEFAULT_ANGLE_COARSE_STEP, &mut buf);
            black_box(&buf.sun_zenith);
        })
    });
    g.bench_function("exact_step_1", |b| {
        b.iter(|| {
            fill_tile_angles(&area, tile, sun, sat, 1, &mut buf);
            black_box(&buf.sun_zenith);
        })
    });
    g.finish();
}

fn bench_rayleigh_correct(c: &mut Criterion) {
    let area = himawari_geos_2km();
    let tile = TileRect::new(2048, 2048, 512, 512);
    let n = tile.pixel_count();
    let sun = SolarPosition {
        sub_solar_lon_deg: 144.8,
        declination_deg: -23.4,
    };
    let sat = SatellitePosition {
        lon_deg: 140.7,
        lat_deg: 0.0,
        r_s_km: 42_164.0,
        r_eq_km: 6_378.137,
        r_pol_km: 6_356.7523,
    };
    let mut angles = TileAngles::new();
    fill_tile_angles(&area, tile, sun, sat, DEFAULT_ANGLE_COARSE_STEP, &mut angles);

    let src_sunz: Vec<f32> = (0..n).map(|i| 15.0 + (i % 70) as f32).collect();
    let red_sunz: Vec<f32> = (0..n).map(|i| 10.0 + (i % 50) as f32).collect();
    let mut dst = vec![0.0f32; n];
    let cfg = RayleighConfig::default();

    let analytic = RayleighSource::Analytic {
        optical_depth: 0.23,
    };
    let lut = RayleighSource::Lut(Arc::new(synthetic_rayleigh_lut()));

    let mut g = c.benchmark_group("rayleigh_correct_512x512");
    g.sample_size(20).measurement_time(Duration::from_secs(3));
    g.bench_function("analytic", |b| {
        b.iter(|| {
            rayleigh_correct_slice(&src_sunz, Some(&red_sunz), &angles, &analytic, cfg, &mut dst);
            black_box(&dst);
        })
    });
    g.bench_function("lut_3d", |b| {
        b.iter(|| {
            rayleigh_correct_slice(&src_sunz, Some(&red_sunz), &angles, &lut, cfg, &mut dst);
            black_box(&dst);
        })
    });
    g.finish();
}

fn bench_enhancer_stretch_pack(c: &mut Criterion) {
    let n = 512 * 512;
    let r: Vec<f32> = (0..n).map(|i| (i % 1000) as f32 * 0.1).collect();
    let g_ch: Vec<f32> = (0..n).map(|i| ((i + 333) % 1000) as f32 * 0.1).collect();
    let b_ch: Vec<f32> = (0..n).map(|i| ((i + 666) % 1000) as f32 * 0.1).collect();
    let mut out = vec![0u8; n * 4];

    let per_channel = RgbEnhancement::PerChannel {
        red: ChannelStretch::new(0.0, 100.0, 2.5),
        green: ChannelStretch::new(0.0, 100.0, 2.5),
        blue: ChannelStretch::new(0.0, 100.0, 2.5),
    };
    let cira = RgbEnhancement::CiraStretch;

    let mut g = c.benchmark_group("enhancer_stretch_pack_512x512");
    g.sample_size(20).measurement_time(Duration::from_secs(3));
    g.bench_function("per_channel_gamma25_rgba8", |b| {
        b.iter(|| {
            encode_rgb_tile(&r, &g_ch, &b_ch, &per_channel, PixelFormat::Rgba8, &mut out);
            black_box(&out);
        })
    });
    g.bench_function("cira_stretch_rgba8", |b| {
        b.iter(|| {
            encode_rgb_tile(&r, &g_ch, &b_ch, &cira, PixelFormat::Rgba8, &mut out);
            black_box(&out);
        })
    });
    g.finish();
}

fn bench_geotiff_deflate(c: &mut Criterion) {
    let area = AreaDefinition::from_lonlat_bbox(
        "bench_1024",
        "EPSG:4326",
        [100.0, 10.0, 120.0, 30.0],
        1024,
        1024,
    )
    .unwrap();
    let tile_bytes: Vec<u8> = (0..(512 * 512 * 4))
        .map(|i| ((i * 31) ^ (i >> 7)) as u8)
        .collect();
    let tmp = tempfile::tempdir().unwrap();
    let opts = GeoTiffOptions {
        layout: TiffLayout::tiled(512).unwrap(),
        compression: Compression::Deflate,
        format: PixelFormat::Rgba8,
        bigtiff: BigTiffMode::Never,
        ..GeoTiffOptions::default()
    };

    let mut g = c.benchmark_group("geotiff_deflate_1024x1024");
    g.sample_size(20).measurement_time(Duration::from_secs(3));
    g.bench_function("4x512_rgba8_deflate", |b| {
        let mut idx = 0usize;
        b.iter(|| {
            let path = tmp.path().join(format!("out_{idx}.tif"));
            idx += 1;
            let mut writer = GeoTiffWriter::create(&path, &area, opts).unwrap();
            for ty in 0..2 {
                for tx in 0..2 {
                    composat::writer::ImageWriter::write_tile(
                        &mut writer,
                        tx,
                        ty,
                        512,
                        512,
                        &tile_bytes,
                    )
                    .unwrap();
                }
            }
            writer.finish_owned().unwrap();
            let _ = std::fs::remove_file(&path);
        })
    });
    g.finish();
}

criterion_group!(
    benches,
    bench_tile_coord_map,
    bench_fill_tile_angles,
    bench_rayleigh_correct,
    bench_enhancer_stretch_pack,
    bench_geotiff_deflate,
);
criterion_main!(benches);
