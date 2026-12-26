use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::Arc;

use bzip2::write::BzEncoder;
use bzip2::Compression as BzCompression;
use composat::reader::hsd::header::{
    BLOCK1_LEN, BLOCK2_LEN, BLOCK3_LEN, BLOCK4_LEN, BLOCK5_LEN, BLOCK6_LEN, BLOCK7_LEN,
};
use composat::{
    AreaDefinition, BigTiffMode, CompositeRequest, Compression, GeoTiffOptions, GeoTiffWriter,
    GeosProjection, ImageWriter, PixelFormat, RenderOptions, Scene, TiffLayout, TAG_GDAL_NODATA,
    TAG_GEO_ASCII_PARAMS, TAG_GEO_DOUBLE_PARAMS, TAG_GEO_KEY_DIRECTORY, TAG_MODEL_PIXEL_SCALE,
    TAG_MODEL_TIEPOINT,
};
use tempfile::TempDir;
use tiff::decoder::{Decoder, DecodingResult};
use tiff::tags::Tag;

fn make_pattern_bytes(w: usize, h: usize, spp: usize) -> Vec<u8> {
    let mut out = vec![0u8; w * h * spp];
    for y in 0..h {
        for x in 0..w {
            let off = (y * w + x) * spp;
            out[off] = ((x * 7 + y * 3) % 256) as u8;
            out[off + 1] = ((x * 5 + y * 11) % 256) as u8;
            out[off + 2] = ((x * 13 + y * 2) % 256) as u8;
            if spp == 4 {
                out[off + 3] = if (x + y) % 9 == 0 { 0 } else { 255 };
            }
        }
    }
    out
}

fn write_pattern_geotiff(
    path: &Path,
    area: &AreaDefinition,
    data: &[u8],
    options: GeoTiffOptions,
) -> bool {
    let mut writer = GeoTiffWriter::create(path, area, options).unwrap();
    let is_big = writer.is_bigtiff();
    let bpp = options.format.bytes_per_pixel();
    let w = area.width();
    let h = area.height();

    match options.layout {
        TiffLayout::Tiled {
            tile_width,
            tile_height,
        } => {
            let mut ty = 0;
            let mut y = 0;
            while y < h {
                let bh = (h - y).min(tile_height);
                let mut tx = 0;
                let mut x = 0;
                while x < w {
                    let bw = (w - x).min(tile_width);
                    let mut tile = vec![0u8; bw * bh * bpp];
                    for r in 0..bh {
                        let s0 = ((y + r) * w + x) * bpp;
                        let d0 = r * bw * bpp;
                        tile[d0..d0 + bw * bpp].copy_from_slice(&data[s0..s0 + bw * bpp]);
                    }
                    writer.write_tile(tx, ty, bw, bh, &tile).unwrap();
                    x += bw;
                    tx += 1;
                }
                y += bh;
                ty += 1;
            }
        }
        TiffLayout::Stripped { rows_per_strip } => {
            let mut ty = 0;
            let mut y = 0;
            while y < h {
                let bh = (h - y).min(rows_per_strip);
                let s0 = y * w * bpp;
                let len = bh * w * bpp;
                writer.write_tile(0, ty, w, bh, &data[s0..s0 + len]).unwrap();
                y += bh;
                ty += 1;
            }
        }
    }
    writer.finish_owned().unwrap();
    is_big
}

fn decode_with_tiff_crate(path: &Path) -> Vec<u8> {
    let f = File::open(path).unwrap();
    let mut dec = Decoder::new(f).unwrap();
    match dec.read_image().unwrap() {
        DecodingResult::U8(v) => v,
        other => panic!("expected U8 image, got {other:?}"),
    }
}

fn undo_horizontal_predictor(buf: &mut [u8], width: usize, height: usize, spp: usize) {
    let stride = width * spp;
    for row in 0..height {
        let off = row * stride;
        for i in spp..stride {
            buf[off + i] = buf[off + i].wrapping_add(buf[off + i - spp]);
        }
    }
}

#[test]
fn test_geotiff_tiled_stripped_compressions_and_geokeys_roundtrip() {
    let tmp = TempDir::new().unwrap();
    let proj_info = composat::reader::hsd::ProjectionInfo {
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
    let geos = GeosProjection::from_hsd_projection(&proj_info).unwrap();

    // Non-multiple-of-tile-size dimensions to exercise edge padding.
    let w = 73usize;
    let h = 59usize;
    let areas = [
        (
            "4326",
            AreaDefinition::from_proj4("4326", "EPSG:4326", w, h, [100.0, 10.0, 145.0, 45.0])
                .unwrap(),
            false,
        ),
        (
            "3857",
            AreaDefinition::from_proj4("3857", "EPSG:3857", w, h, [0.0, 0.0, 1e6, 1e6]).unwrap(),
            false,
        ),
        (
            "geos",
            AreaDefinition::new(
                "geos",
                Arc::new(geos.clone()),
                w,
                h,
                [-5_500_000.0, -5_500_000.0, 5_500_000.0, 5_500_000.0],
            )
            .unwrap(),
            true,
        ),
        (
            "lcc",
            AreaDefinition::from_proj4(
                "lcc",
                "+proj=lcc +lat_1=25 +lat_2=47 +lat_0=35 +lon_0=105 +ellps=WGS84",
                w,
                h,
                [-2_500_000.0, -2_000_000.0, 2_500_000.0, 2_000_000.0],
            )
            .unwrap(),
            true,
        ),
    ];

    for (name, area, expect_doubles) in &areas {
        for (codec, layout, format) in [
            (
                Compression::None,
                TiffLayout::Stripped { rows_per_strip: 16 },
                PixelFormat::Rgba8,
            ),
            (
                Compression::Deflate,
                TiffLayout::Tiled {
                    tile_width: 32,
                    tile_height: 32,
                },
                PixelFormat::Rgba8,
            ),
            (
                Compression::Lzw,
                TiffLayout::Tiled {
                    tile_width: 32,
                    tile_height: 32,
                },
                PixelFormat::Rgb8 { nodata: 0 },
            ),
        ] {
            let expected = make_pattern_bytes(w, h, format.samples_per_pixel());
            let path = tmp.path().join(format!("{name}_{codec:?}.tif"));
            let is_big = write_pattern_geotiff(
                &path,
                area,
                &expected,
                GeoTiffOptions {
                    layout,
                    compression: codec,
                    format,
                    bigtiff: BigTiffMode::Never,
                    bigtiff_threshold_bytes: u64::MAX,
                },
            );
            assert!(!is_big);

            let actual = decode_with_tiff_crate(&path);
            assert_eq!(actual, expected, "pixel mismatch for {name} / {codec:?}");

            // Verify GeoTIFF tags exist via `Tag::from_u16`.
            let mut dec = Decoder::new(File::open(&path).unwrap()).unwrap();
            let t_scale = Tag::from_u16(TAG_MODEL_PIXEL_SCALE).unwrap();
            let t_tie = Tag::from_u16(TAG_MODEL_TIEPOINT).unwrap();
            let t_gkd = Tag::from_u16(TAG_GEO_KEY_DIRECTORY).unwrap();
            let t_gdp = Tag::from_u16(TAG_GEO_DOUBLE_PARAMS).unwrap();
            let t_gap = Tag::from_u16(TAG_GEO_ASCII_PARAMS).unwrap();
            let t_nodata = Tag::from_u16(TAG_GDAL_NODATA).unwrap();
            assert!(dec.get_tag(t_scale).is_ok());
            assert!(dec.get_tag(t_tie).is_ok());
            assert!(dec.get_tag(t_gkd).is_ok());
            if *expect_doubles {
                assert!(dec.get_tag(t_gdp).is_ok());
            }
            if *name == "geos" {
                assert!(dec.get_tag(t_gap).is_ok());
            }
            if matches!(format, PixelFormat::Rgb8 { .. }) {
                let nodata = dec.get_tag_ascii_string(t_nodata).unwrap();
                assert_eq!(nodata, "0");
            }
        }
    }

    // Verify GeoTIFF tags for a sweep=x GEOS projection embed `+sweep=x`.
    let goes_geos = GeosProjection::from_fixed_grid(
        -75.2,
        42_164.16,
        6_378.137,
        6_356.752_314_14,
        -0.151_844,
        0.151_844,
        56.0e-6,
        56.0e-6,
        composat::SweepAxis::X,
    )
    .unwrap();
    let goes_area = AreaDefinition::from_geos_grid("goes_test", goes_geos, 32, 32, 0).unwrap();
    let goes_path = tmp.path().join("goes_sweep_x.tif");
    let goes_data = make_pattern_bytes(32, 32, 4);
    write_pattern_geotiff(
        &goes_path,
        &goes_area,
        &goes_data,
        GeoTiffOptions {
            layout: TiffLayout::Stripped { rows_per_strip: 16 },
            compression: Compression::Deflate,
            format: PixelFormat::Rgba8,
            bigtiff: BigTiffMode::Never,
            bigtiff_threshold_bytes: u64::MAX,
        },
    );
    let mut dec = Decoder::new(File::open(&goes_path).unwrap()).unwrap();
    let t_gap = Tag::from_u16(TAG_GEO_ASCII_PARAMS).unwrap();
    let ascii = dec.get_tag_ascii_string(t_gap).unwrap();
    assert!(
        ascii.contains("+sweep=x"),
        "expected +sweep=x in GeoAsciiParamsTag, got: {ascii}"
    );

    // Verify Zstd compression tag (50000) and byte-for-byte decode via mzstd.
    let zstd_path = tmp.path().join("zstd_stripped.tif");
    let zstd_area = &areas[0].1;
    let zstd_expected = make_pattern_bytes(w, h, 4);
    write_pattern_geotiff(
        &zstd_path,
        zstd_area,
        &zstd_expected,
        GeoTiffOptions {
            layout: TiffLayout::Stripped { rows_per_strip: h },
            compression: Compression::Zstd,
            format: PixelFormat::Rgba8,
            bigtiff: BigTiffMode::Never,
            bigtiff_threshold_bytes: u64::MAX,
        },
    );
    let mut dec = Decoder::new(File::open(&zstd_path).unwrap()).unwrap();
    assert_eq!(dec.get_tag_u32(Tag::Compression).unwrap(), 50_000);
    let strip_off = dec.get_tag_u32(Tag::StripOffsets).unwrap() as u64;
    let strip_len = dec.get_tag_u32(Tag::StripByteCounts).unwrap() as usize;
    let mut f = File::open(&zstd_path).unwrap();
    f.seek(SeekFrom::Start(strip_off)).unwrap();
    let mut comp = vec![0u8; strip_len];
    f.read_exact(&mut comp).unwrap();
    let mut restored = mzstd::Decompressor::default().decompress(&comp).unwrap();
    undo_horizontal_predictor(&mut restored, w, h, 4);
    assert_eq!(restored, zstd_expected);
}

#[test]
fn test_bigtiff_auto_switch_roundtrip() {
    let tmp = TempDir::new().unwrap();
    let path = tmp.path().join("auto_bigtiff.tif");
    let w = 64usize;
    let h = 48usize;
    let area =
        AreaDefinition::from_proj4("4326", "EPSG:4326", w, h, [100.0, 10.0, 145.0, 45.0]).unwrap();
    let expected = make_pattern_bytes(w, h, 4);

    let is_big = write_pattern_geotiff(
        &path,
        &area,
        &expected,
        GeoTiffOptions {
            layout: TiffLayout::Tiled {
                tile_width: 32,
                tile_height: 32,
            },
            compression: Compression::Deflate,
            format: PixelFormat::Rgba8,
            bigtiff: BigTiffMode::Auto,
            bigtiff_threshold_bytes: 1024, // force auto-switch on 12 KB image
        },
    );
    assert!(is_big);

    let mut hdr = [0u8; 8];
    File::open(&path).unwrap().read_exact(&mut hdr).unwrap();
    assert_eq!(&hdr, b"II\x2b\x00\x08\x00\x00\x00");

    let actual = decode_with_tiff_crate(&path);
    assert_eq!(actual, expected);
}

fn push_ascii(buf: &mut Vec<u8>, s: &str, len: usize) {
    let mut fixed = vec![b' '; len];
    let b = s.as_bytes();
    let n = b.len().min(len);
    fixed[..n].copy_from_slice(&b[..n]);
    buf.extend_from_slice(&fixed);
}

/// Write a single-segment compressed IR `.DAT.bz2` band with simple exact linear BT:
/// Using a known radiance-to-BT curve via `gain`/`offset` and constant counts so every pixel
/// can be verified analytically against the recipe ranges.
fn write_synth_ir_bz2(dir: &Path, name: &str, band_number: u16, wavelength_um: f64, width: u16, height: u16, pixels: &[u16]) {
    let total_header_len =
        (BLOCK1_LEN + BLOCK2_LEN + BLOCK3_LEN + BLOCK4_LEN + BLOCK5_LEN + BLOCK6_LEN + BLOCK7_LEN)
            as u32;
    let total_data_len = (pixels.len() * 2) as u32;
    let mut raw = Vec::with_capacity(total_header_len as usize + total_data_len as usize);

    // Block #1
    raw.push(1);
    raw.extend_from_slice(&(BLOCK1_LEN as u16).to_le_bytes());
    raw.extend_from_slice(&11u16.to_le_bytes());
    raw.push(0);
    push_ascii(&mut raw, "Himawari-9", 16);
    push_ascii(&mut raw, "MSC", 16);
    push_ascii(&mut raw, "FLDK", 4);
    push_ascii(&mut raw, "  ", 2);
    raw.extend_from_slice(&220u16.to_le_bytes());
    raw.extend_from_slice(&61399.097f64.to_le_bytes());
    raw.extend_from_slice(&61399.098f64.to_le_bytes());
    raw.extend_from_slice(&61399.099f64.to_le_bytes());
    raw.extend_from_slice(&total_header_len.to_le_bytes());
    raw.extend_from_slice(&total_data_len.to_le_bytes());
    raw.extend_from_slice(&[0u8; 4]);
    push_ascii(&mut raw, "1.3", 32);
    push_ascii(&mut raw, name, 128);
    raw.extend_from_slice(&[0u8; 40]);

    // Block #2
    raw.push(2);
    raw.extend_from_slice(&(BLOCK2_LEN as u16).to_le_bytes());
    raw.extend_from_slice(&16u16.to_le_bytes());
    raw.extend_from_slice(&width.to_le_bytes());
    raw.extend_from_slice(&height.to_le_bytes());
    raw.push(0);
    raw.extend_from_slice(&[0u8; 40]);

    // Block #3
    raw.push(3);
    raw.extend_from_slice(&(BLOCK3_LEN as u16).to_le_bytes());
    raw.extend_from_slice(&140.7f64.to_le_bytes());
    raw.extend_from_slice(&20_466_275u32.to_le_bytes());
    raw.extend_from_slice(&20_466_275u32.to_le_bytes());
    raw.extend_from_slice(&2750.5f32.to_le_bytes());
    raw.extend_from_slice(&2750.5f32.to_le_bytes());
    raw.extend_from_slice(&42164.0f64.to_le_bytes());
    raw.extend_from_slice(&6378.137f64.to_le_bytes());
    raw.extend_from_slice(&6356.7523f64.to_le_bytes());
    raw.extend_from_slice(&0.00669438444f64.to_le_bytes());
    raw.extend_from_slice(&0.993305616f64.to_le_bytes());
    raw.extend_from_slice(&1.006739501f64.to_le_bytes());
    raw.extend_from_slice(&1737122264.0f64.to_le_bytes());
    raw.extend_from_slice(&1u16.to_le_bytes());
    raw.extend_from_slice(&4u16.to_le_bytes());
    raw.extend_from_slice(&[0u8; 40]);

    // Block #4
    raw.push(4);
    raw.extend_from_slice(&(BLOCK4_LEN as u16).to_le_bytes());
    raw.extend_from_slice(&61399.0975f64.to_le_bytes());
    raw.extend_from_slice(&140.7f64.to_le_bytes());
    raw.extend_from_slice(&0.0f64.to_le_bytes());
    raw.extend_from_slice(&42164.0f64.to_le_bytes());
    raw.extend_from_slice(&140.7f64.to_le_bytes());
    raw.extend_from_slice(&0.0f64.to_le_bytes());
    for _ in 0..6 {
        raw.extend_from_slice(&0.0f64.to_le_bytes());
    }
    raw.extend_from_slice(&[0u8; 40]);

    // Block #5 (IR constants)
    let c = 299_792_458.0f64;
    let h = 6.626_070_15e-34f64;
    let k = 1.380_649e-23f64;
    raw.push(5);
    raw.extend_from_slice(&(BLOCK5_LEN as u16).to_le_bytes());
    raw.extend_from_slice(&band_number.to_le_bytes());
    raw.extend_from_slice(&wavelength_um.to_le_bytes());
    raw.extend_from_slice(&12u16.to_le_bytes());
    raw.extend_from_slice(&65535u16.to_le_bytes());
    raw.extend_from_slice(&65534u16.to_le_bytes());
    raw.extend_from_slice(&0.0f64.to_le_bytes()); // gain = 0 -> constant radiance = offset
    raw.extend_from_slice(&7.0f64.to_le_bytes()); // offset = 7 W m-2 sr-1 um-1 (~270-290 K)
    raw.extend_from_slice(&0.0f64.to_le_bytes()); // c0
    raw.extend_from_slice(&1.0f64.to_le_bytes()); // c1
    raw.extend_from_slice(&0.0f64.to_le_bytes()); // c2
    raw.extend_from_slice(&0.0f64.to_le_bytes());
    raw.extend_from_slice(&0.0f64.to_le_bytes());
    raw.extend_from_slice(&0.0f64.to_le_bytes());
    raw.extend_from_slice(&c.to_le_bytes());
    raw.extend_from_slice(&h.to_le_bytes());
    raw.extend_from_slice(&k.to_le_bytes());
    raw.extend_from_slice(&[0u8; 40]);

    // Block #6
    raw.push(6);
    raw.extend_from_slice(&(BLOCK6_LEN as u16).to_le_bytes());
    raw.extend_from_slice(&[0u8; BLOCK6_LEN - 3]);

    // Block #7
    raw.push(7);
    raw.extend_from_slice(&(BLOCK7_LEN as u16).to_le_bytes());
    raw.push(1);
    raw.push(1);
    raw.extend_from_slice(&1u16.to_le_bytes());
    raw.extend_from_slice(&[0u8; 40]);

    for &p in pixels {
        raw.extend_from_slice(&p.to_le_bytes());
    }

    let file = File::create(dir.join(name)).unwrap();
    let mut enc = BzEncoder::new(file, BzCompression::fast());
    enc.write_all(&raw).unwrap();
    enc.finish().unwrap();
}

#[test]
fn test_scene_render_many_shared_bandstore_and_native_streaming() {
    let tmp = TempDir::new().unwrap();
    let hsd_dir = tmp.path().join("hsd");
    std::fs::create_dir_all(&hsd_dir).unwrap();
    let out_dir = tmp.path().join("out");
    std::fs::create_dir_all(&out_dir).unwrap();

    let w = 48u16;
    let h = 48u16;
    let mut pixels = vec![1000u16; (w as usize) * (h as usize)];
    // Mark top-left pixel as Space Mask.
    pixels[0] = 65534;

    write_synth_ir_bz2(&hsd_dir, "B07.DAT.bz2", 7, 3.885, w, h, &pixels);
    write_synth_ir_bz2(&hsd_dir, "B11.DAT.bz2", 11, 8.593, w, h, &pixels);
    write_synth_ir_bz2(&hsd_dir, "B13.DAT.bz2", 13, 10.407, w, h, &pixels);
    write_synth_ir_bz2(&hsd_dir, "B15.DAT.bz2", 15, 12.381, w, h, &pixels);

    let scene = Scene::from_hsd_dir(&hsd_dir).unwrap();
    let requests = vec![
        CompositeRequest::new("dust", out_dir.join("dust.tif")),
        CompositeRequest::new("ash", out_dir.join("ash.tif")),
        CompositeRequest::new("night_microphysics", out_dir.join("night_microphysics.tif")),
    ];
    let opts = RenderOptions {
        layout: TiffLayout::Tiled {
            tile_width: 32,
            tile_height: 32,
        },
        compression: Compression::Deflate,
        format: PixelFormat::Rgba8,
        threads: 2,
        ..Default::default()
    };

    let reports = scene.render_many(&requests, &opts).unwrap();
    assert_eq!(reports.len(), 3);
    // 4 unique `.DAT.bz2` segments across 3 composites sharing B13 & B15 -> decompressed ONCE each!
    assert_eq!(reports[2].store_stats.segments_decompressed, 4);

    for rep in &reports {
        let img = decode_with_tiff_crate(&rep.output_path);
        assert_eq!(img.len(), (w as usize) * (h as usize) * 4);
        // Top-left Space Mask pixel must be transparent.
        assert_eq!(&img[0..4], &[0, 0, 0, 0]);
        // Interior pixel must be opaque.
        assert_eq!(img[4 + 3], 255);
    }

    // Single native GEOS stripped composite in Auto mode must use zero-temp-file NativeStreaming.
    let stream_out = out_dir.join("dust_stream.tif");
    let stream_rep = scene
        .render_composite(
            &CompositeRequest::new("dust", &stream_out),
            &RenderOptions {
                layout: TiffLayout::Stripped { rows_per_strip: 16 },
                compression: Compression::Deflate,
                format: PixelFormat::Rgba8,
                threads: 2,
                ..Default::default()
            },
        )
        .unwrap();
    assert!(stream_rep.stats.used_native_streaming);
    assert_eq!(stream_rep.store_stats.bytes_spilled, 0);
    let stream_img = decode_with_tiff_crate(&stream_out);
    assert_eq!(&stream_img[0..4], &[0, 0, 0, 0]);
    assert_eq!(stream_img[7], 255);
}

fn undo_fp_predictor_f32(buf: &mut [u8], width: usize, height: usize) -> Vec<f32> {
    let row_stride = width * 4;
    let mut out = Vec::with_capacity(width * height);
    for row in 0..height {
        let off = row * row_stride;
        let r = &mut buf[off..off + row_stride];
        for i in 1..row_stride {
            r[i] = r[i].wrapping_add(r[i - 1]);
        }
        for x in 0..width {
            let bits = u32::from_be_bytes([r[x], r[width + x], r[2 * width + x], r[3 * width + x]]);
            out.push(f32::from_bits(bits));
        }
    }
    out
}

fn assert_f32_slice_eq_with_nan(actual: &[f32], expected: &[f32], label: &str) {
    assert_eq!(actual.len(), expected.len(), "length mismatch for {label}");
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        if e.is_nan() {
            assert!(a.is_nan(), "{label} pixel {i}: expected NaN, got {a}");
        } else {
            assert_eq!(
                a.to_bits(),
                e.to_bits(),
                "{label} pixel {i}: expected {e}, got {a}"
            );
        }
    }
}

#[test]
fn test_geotiff_single_band_gray8_and_float32_roundtrip() {
    let tmp = TempDir::new().unwrap();
    let w = 73usize;
    let h = 59usize;
    let area =
        AreaDefinition::from_proj4("4326", "EPSG:4326", w, h, [100.0, 10.0, 145.0, 45.0]).unwrap();

    // Gray8 pattern
    let gray_expected: Vec<u8> = (0..(w * h)).map(|i| ((i * 17 + 3) % 256) as u8).collect();
    // Float32 pattern with NaN values
    let f32_expected: Vec<f32> = (0..(w * h))
        .map(|i| {
            if i % 13 == 0 {
                f32::NAN
            } else {
                190.0 + ((i * 37) % 1400) as f32 * 0.1
            }
        })
        .collect();
    let mut f32_bytes = Vec::with_capacity(f32_expected.len() * 4);
    for &v in &f32_expected {
        f32_bytes.extend_from_slice(&v.to_le_bytes());
    }

    let t_nodata = Tag::from_u16(TAG_GDAL_NODATA).unwrap();

    for (codec, layout, bigtiff) in [
        (
            Compression::None,
            TiffLayout::Stripped { rows_per_strip: 16 },
            BigTiffMode::Never,
        ),
        (
            Compression::Deflate,
            TiffLayout::Tiled {
                tile_width: 32,
                tile_height: 32,
            },
            BigTiffMode::Never,
        ),
        (
            Compression::Lzw,
            TiffLayout::Tiled {
                tile_width: 32,
                tile_height: 32,
            },
            BigTiffMode::Never,
        ),
        (
            Compression::Deflate,
            TiffLayout::Tiled {
                tile_width: 32,
                tile_height: 32,
            },
            BigTiffMode::Always,
        ),
    ] {
        // Gray8
        let gray_path = tmp
            .path()
            .join(format!("gray_{codec:?}_{bigtiff:?}.tif"));
        write_pattern_geotiff(
            &gray_path,
            &area,
            &gray_expected,
            GeoTiffOptions {
                layout,
                compression: codec,
                format: PixelFormat::Gray8 { nodata: 0 },
                bigtiff,
                bigtiff_threshold_bytes: u64::MAX,
            },
        );
        let mut dec = Decoder::new(File::open(&gray_path).unwrap()).unwrap();
        assert_eq!(dec.get_tag_u32(Tag::PhotometricInterpretation).unwrap(), 1);
        assert_eq!(dec.get_tag_u32(Tag::SamplesPerPixel).unwrap(), 1);
        assert_eq!(dec.get_tag_u32(Tag::BitsPerSample).unwrap(), 8);
        assert_eq!(dec.get_tag_u32(Tag::SampleFormat).unwrap(), 1);
        let expected_pred = if codec == Compression::None { 1 } else { 2 };
        assert_eq!(dec.get_tag_u32(Tag::Predictor).unwrap(), expected_pred);
        assert_eq!(dec.get_tag_ascii_string(t_nodata).unwrap(), "0");
        assert_eq!(decode_with_tiff_crate(&gray_path), gray_expected);

        // Float32
        let f32_path = tmp
            .path()
            .join(format!("f32_{codec:?}_{bigtiff:?}.tif"));
        let is_big = write_pattern_geotiff(
            &f32_path,
            &area,
            &f32_bytes,
            GeoTiffOptions {
                layout,
                compression: codec,
                format: PixelFormat::Float32,
                bigtiff,
                bigtiff_threshold_bytes: u64::MAX,
            },
        );
        assert_eq!(is_big, matches!(bigtiff, BigTiffMode::Always));
        let mut dec = Decoder::new(File::open(&f32_path).unwrap()).unwrap();
        assert_eq!(dec.get_tag_u32(Tag::PhotometricInterpretation).unwrap(), 1);
        assert_eq!(dec.get_tag_u32(Tag::SamplesPerPixel).unwrap(), 1);
        assert_eq!(dec.get_tag_u32(Tag::BitsPerSample).unwrap(), 32);
        assert_eq!(dec.get_tag_u32(Tag::SampleFormat).unwrap(), 3);
        let expected_pred_f32 = if codec == Compression::None { 1 } else { 3 };
        assert_eq!(dec.get_tag_u32(Tag::Predictor).unwrap(), expected_pred_f32);
        assert_eq!(dec.get_tag_ascii_string(t_nodata).unwrap(), "nan");
        match dec.read_image().unwrap() {
            DecodingResult::F32(actual) => {
                assert_f32_slice_eq_with_nan(&actual, &f32_expected, &format!("{codec:?}/{bigtiff:?}"));
            }
            other => panic!("expected F32 image, got {other:?}"),
        }
    }

    // Zstd Float32 round-trip check
    let zstd_path = tmp.path().join("f32_zstd.tif");
    write_pattern_geotiff(
        &zstd_path,
        &area,
        &f32_bytes,
        GeoTiffOptions {
            layout: TiffLayout::Stripped { rows_per_strip: h },
            compression: Compression::Zstd,
            format: PixelFormat::Float32,
            bigtiff: BigTiffMode::Never,
            bigtiff_threshold_bytes: u64::MAX,
        },
    );
    let mut dec = Decoder::new(File::open(&zstd_path).unwrap()).unwrap();
    assert_eq!(dec.get_tag_u32(Tag::Compression).unwrap(), 50_000);
    assert_eq!(dec.get_tag_u32(Tag::Predictor).unwrap(), 3);
    let strip_off = dec.get_tag_u32(Tag::StripOffsets).unwrap() as u64;
    let strip_len = dec.get_tag_u32(Tag::StripByteCounts).unwrap() as usize;
    let mut f = File::open(&zstd_path).unwrap();
    f.seek(SeekFrom::Start(strip_off)).unwrap();
    let mut comp = vec![0u8; strip_len];
    f.read_exact(&mut comp).unwrap();
    let mut restored = mzstd::Decompressor::default().decompress(&comp).unwrap();
    let restored_f32 = undo_fp_predictor_f32(&mut restored, w, h);
    assert_f32_slice_eq_with_nan(&restored_f32, &f32_expected, "zstd_f32");
}

#[test]
fn test_scene_render_single_bands_float32_and_gray8() {
    let tmp = TempDir::new().unwrap();
    let hsd_dir = tmp.path().join("hsd");
    std::fs::create_dir_all(&hsd_dir).unwrap();
    let out_dir = tmp.path().join("out");
    std::fs::create_dir_all(&out_dir).unwrap();

    let w = 48u16;
    let h = 48u16;
    let mut pixels = vec![1000u16; (w as usize) * (h as usize)];
    pixels[0] = 65534; // Space Mask

    write_synth_ir_bz2(&hsd_dir, "B07.DAT.bz2", 7, 3.885, w, h, &pixels);
    write_synth_ir_bz2(&hsd_dir, "B13.DAT.bz2", 13, 10.407, w, h, &pixels);

    let scene = Scene::from_hsd_dir(&hsd_dir).unwrap();
    let b13_key = composat::BandKey::from(composat::BandId::B13);
    let b13_src = composat::BandStore::new(scene.dataset_arc(), composat::BandStoreMode::Auto)
        .open_band(&b13_key)
        .unwrap();
    let b13_lut = b13_src
        .build_calibrator(composat::CalibMode::Nominal, composat::CalibrationTarget::Physical)
        .unwrap();
    let expected_bt_b13 = b13_lut.calibrate_pixel(1000);

    // Tiled Float32 for B07,B13
    let requests = vec![
        CompositeRequest::new("B07", out_dir.join("B07_f32.tif")),
        CompositeRequest::new("B13", out_dir.join("B13_f32.tif")),
    ];
    let reports = scene
        .render_many(
            &requests,
            &RenderOptions {
                layout: TiffLayout::Tiled {
                    tile_width: 32,
                    tile_height: 32,
                },
                compression: Compression::Deflate,
                format: PixelFormat::Float32,
                threads: 2,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(reports.len(), 2);

    let mut dec = Decoder::new(File::open(&reports[1].output_path).unwrap()).unwrap();
    match dec.read_image().unwrap() {
        DecodingResult::F32(vals) => {
            assert_eq!(vals.len(), (w as usize) * (h as usize));
            assert!(vals[0].is_nan(), "space mask pixel must be NaN");
            assert!(
                (vals[1] - expected_bt_b13).abs() < 1e-4,
                "expected {expected_bt_b13}, got {}",
                vals[1]
            );
        }
        other => panic!("expected F32 image, got {other:?}"),
    }

    // NativeStreaming stripped Float32 for B13
    let stream_out = out_dir.join("B13_stream_f32.tif");
    let stream_rep = scene
        .render_composite(
            &CompositeRequest::new("B13", &stream_out),
            &RenderOptions {
                layout: TiffLayout::Stripped { rows_per_strip: 16 },
                compression: Compression::Deflate,
                format: PixelFormat::Float32,
                threads: 2,
                ..Default::default()
            },
        )
        .unwrap();
    assert!(stream_rep.stats.used_native_streaming);
    let mut dec = Decoder::new(File::open(&stream_out).unwrap()).unwrap();
    match dec.read_image().unwrap() {
        DecodingResult::F32(vals) => {
            assert!(vals[0].is_nan());
            assert!((vals[1] - expected_bt_b13).abs() < 1e-4);
        }
        other => panic!("expected F32 image, got {other:?}"),
    }

    // Gray8 for B13
    let gray_out = out_dir.join("B13_gray8.tif");
    scene
        .render_composite(
            &CompositeRequest::new("B13", &gray_out),
            &RenderOptions {
                layout: TiffLayout::Tiled {
                    tile_width: 32,
                    tile_height: 32,
                },
                compression: Compression::Deflate,
                format: PixelFormat::Gray8 { nodata: 0 },
                threads: 2,
                ..Default::default()
            },
        )
        .unwrap();
    let gray = decode_with_tiff_crate(&gray_out);
    assert_eq!(gray.len(), (w as usize) * (h as usize));
    assert_eq!(gray[0], 0);
    assert!(gray[1] > 0);

    // RGB composites must reject single-band formats without creating output files.
    for fmt in [PixelFormat::Float32, PixelFormat::Gray8 { nodata: 0 }] {
        let bad_out = out_dir.join(format!("bad_dust_{fmt:?}.tif").replace(['{', '}', ':', ' '], "_"));
        let err = scene
            .render_composite(
                &CompositeRequest::new("dust", &bad_out),
                &RenderOptions {
                    format: fmt,
                    ..Default::default()
                },
            )
            .expect_err("multi-band composite must reject single-band format");
        assert!(matches!(err, composat::ComposatError::Recipe(_)));
        assert!(!bad_out.exists(), "output file must not be created on error");
    }
}

#[test]
fn test_scene_render_many_per_request_target_areas() {
    let tmp = TempDir::new().unwrap();
    let hsd_dir = tmp.path().join("hsd");
    std::fs::create_dir_all(&hsd_dir).unwrap();
    let out_dir = tmp.path().join("out");
    std::fs::create_dir_all(&out_dir).unwrap();

    let w = 48u16;
    let h = 48u16;
    let pixels = vec![1000u16; (w as usize) * (h as usize)];

    write_synth_ir_bz2(&hsd_dir, "B07.DAT.bz2", 7, 3.885, w, h, &pixels);
    write_synth_ir_bz2(&hsd_dir, "B11.DAT.bz2", 11, 8.593, w, h, &pixels);
    write_synth_ir_bz2(&hsd_dir, "B13.DAT.bz2", 13, 10.407, w, h, &pixels);
    write_synth_ir_bz2(&hsd_dir, "B15.DAT.bz2", 15, 12.381, w, h, &pixels);

    let scene = Scene::from_hsd_dir(&hsd_dir).unwrap();
    let b13_meta = scene
        .dataset()
        .band_meta(&composat::BandKey::from(composat::BandId::B13))
        .unwrap();
    let native_b13 = b13_meta.area.clone();
    let geos = native_b13.projection_arc();
    let ext = native_b13.extent();
    let area_hi = AreaDefinition::new(
        "hi",
        Arc::clone(&geos),
        96,
        96,
        ext,
    )
    .unwrap();
    let area_lo = AreaDefinition::new(
        "lo",
        Arc::clone(&geos),
        24,
        24,
        ext,
    )
    .unwrap();

    let requests = vec![
        CompositeRequest::new("dust", out_dir.join("dust_hi.tif")).with_target_area(area_hi),
        CompositeRequest::new("ash", out_dir.join("ash_lo.tif")).with_target_area(area_lo),
    ];

    let reports = scene
        .render_many(
            &requests,
            &RenderOptions {
                layout: TiffLayout::Tiled {
                    tile_width: 32,
                    tile_height: 32,
                },
                compression: Compression::Deflate,
                format: PixelFormat::Rgba8,
                threads: 2,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(reports.len(), 2);
    assert_eq!((reports[0].width, reports[0].height), (96, 96));
    assert_eq!((reports[1].width, reports[1].height), (24, 24));
    // `dust` and `ash` share B11, B13, B15 (3 unique segments), decompressed once each.
    assert_eq!(reports[1].store_stats.segments_decompressed, 3);
}

#[allow(clippy::too_many_arguments)]
fn write_synth_ir_seg_bz2(
    dir: &Path,
    name: &str,
    band_number: u16,
    wavelength_um: f64,
    width: u16,
    lines: u16,
    total_segments: u8,
    segment_seq_no: u8,
    first_line_no: u16,
    cfac_lfac: u32,
    coff_loff: f32,
    gain: f64,
    offset: f64,
    pixels: &[u16],
) -> std::path::PathBuf {
    let total_header_len =
        (BLOCK1_LEN + BLOCK2_LEN + BLOCK3_LEN + BLOCK4_LEN + BLOCK5_LEN + BLOCK6_LEN + BLOCK7_LEN)
            as u32;
    let total_data_len = (pixels.len() * 2) as u32;
    let mut raw = Vec::with_capacity(total_header_len as usize + total_data_len as usize);

    // Block #1
    raw.push(1);
    raw.extend_from_slice(&(BLOCK1_LEN as u16).to_le_bytes());
    raw.extend_from_slice(&11u16.to_le_bytes());
    raw.push(0);
    push_ascii(&mut raw, "Himawari-9", 16);
    push_ascii(&mut raw, "MSC", 16);
    push_ascii(&mut raw, "FLDK", 4);
    push_ascii(&mut raw, "  ", 2);
    raw.extend_from_slice(&220u16.to_le_bytes());
    raw.extend_from_slice(&61399.097f64.to_le_bytes());
    raw.extend_from_slice(&61399.098f64.to_le_bytes());
    raw.extend_from_slice(&61399.099f64.to_le_bytes());
    raw.extend_from_slice(&total_header_len.to_le_bytes());
    raw.extend_from_slice(&total_data_len.to_le_bytes());
    raw.extend_from_slice(&[0u8; 4]);
    push_ascii(&mut raw, "1.3", 32);
    push_ascii(&mut raw, name, 128);
    raw.extend_from_slice(&[0u8; 40]);

    // Block #2
    raw.push(2);
    raw.extend_from_slice(&(BLOCK2_LEN as u16).to_le_bytes());
    raw.extend_from_slice(&16u16.to_le_bytes());
    raw.extend_from_slice(&width.to_le_bytes());
    raw.extend_from_slice(&lines.to_le_bytes());
    raw.push(0);
    raw.extend_from_slice(&[0u8; 40]);

    // Block #3
    raw.push(3);
    raw.extend_from_slice(&(BLOCK3_LEN as u16).to_le_bytes());
    raw.extend_from_slice(&140.7f64.to_le_bytes());
    raw.extend_from_slice(&cfac_lfac.to_le_bytes());
    raw.extend_from_slice(&cfac_lfac.to_le_bytes());
    raw.extend_from_slice(&coff_loff.to_le_bytes());
    raw.extend_from_slice(&coff_loff.to_le_bytes());
    raw.extend_from_slice(&42164.0f64.to_le_bytes());
    raw.extend_from_slice(&6378.137f64.to_le_bytes());
    raw.extend_from_slice(&6356.7523f64.to_le_bytes());
    raw.extend_from_slice(&0.00669438444f64.to_le_bytes());
    raw.extend_from_slice(&0.993305616f64.to_le_bytes());
    raw.extend_from_slice(&1.006739501f64.to_le_bytes());
    raw.extend_from_slice(&1737122264.0f64.to_le_bytes());
    raw.extend_from_slice(&1u16.to_le_bytes());
    raw.extend_from_slice(&4u16.to_le_bytes());
    raw.extend_from_slice(&[0u8; 40]);

    // Block #4
    raw.push(4);
    raw.extend_from_slice(&(BLOCK4_LEN as u16).to_le_bytes());
    raw.extend_from_slice(&61399.0975f64.to_le_bytes());
    raw.extend_from_slice(&140.7f64.to_le_bytes());
    raw.extend_from_slice(&0.0f64.to_le_bytes());
    raw.extend_from_slice(&42164.0f64.to_le_bytes());
    raw.extend_from_slice(&140.7f64.to_le_bytes());
    raw.extend_from_slice(&0.0f64.to_le_bytes());
    for _ in 0..6 {
        raw.extend_from_slice(&0.0f64.to_le_bytes());
    }
    raw.extend_from_slice(&[0u8; 40]);

    // Block #5
    let c = 299_792_458.0f64;
    let h = 6.626_070_15e-34f64;
    let k = 1.380_649e-23f64;
    raw.push(5);
    raw.extend_from_slice(&(BLOCK5_LEN as u16).to_le_bytes());
    raw.extend_from_slice(&band_number.to_le_bytes());
    raw.extend_from_slice(&wavelength_um.to_le_bytes());
    raw.extend_from_slice(&12u16.to_le_bytes());
    raw.extend_from_slice(&65535u16.to_le_bytes());
    raw.extend_from_slice(&65534u16.to_le_bytes());
    raw.extend_from_slice(&gain.to_le_bytes());
    raw.extend_from_slice(&offset.to_le_bytes());
    raw.extend_from_slice(&0.0f64.to_le_bytes());
    raw.extend_from_slice(&1.0f64.to_le_bytes());
    raw.extend_from_slice(&0.0f64.to_le_bytes());
    raw.extend_from_slice(&0.0f64.to_le_bytes());
    raw.extend_from_slice(&0.0f64.to_le_bytes());
    raw.extend_from_slice(&0.0f64.to_le_bytes());
    raw.extend_from_slice(&c.to_le_bytes());
    raw.extend_from_slice(&h.to_le_bytes());
    raw.extend_from_slice(&k.to_le_bytes());
    raw.extend_from_slice(&[0u8; 40]);

    // Block #6
    raw.push(6);
    raw.extend_from_slice(&(BLOCK6_LEN as u16).to_le_bytes());
    raw.extend_from_slice(&[0u8; BLOCK6_LEN - 3]);

    // Block #7
    raw.push(7);
    raw.extend_from_slice(&(BLOCK7_LEN as u16).to_le_bytes());
    raw.push(total_segments);
    raw.push(segment_seq_no);
    raw.extend_from_slice(&first_line_no.to_le_bytes());
    raw.extend_from_slice(&[0u8; 40]);

    for &p in pixels {
        raw.extend_from_slice(&p.to_le_bytes());
    }

    let path = dir.join(name);
    let file = File::create(&path).unwrap();
    let mut enc = BzEncoder::new(file, BzCompression::fast());
    enc.write_all(&raw).unwrap();
    enc.finish().unwrap();
    path
}

#[test]
fn test_scene_from_hsd_files_partial_segments_reprojected_parity() {
    let tmp = TempDir::new().unwrap();
    let hsd_dir = tmp.path().join("hsd");
    std::fs::create_dir_all(&hsd_dir).unwrap();
    let out_dir = tmp.path().join("out");
    std::fs::create_dir_all(&out_dir).unwrap();

    // 10x coarser Himawari-like grid: 550 cols x 240 rows (4 segments of 60 rows).
    let width = 550u16;
    let lines_per_seg = 60u16;
    let total_segs = 4u8;
    let cfac_lfac = 2_046_627u32;
    let coff_loff = 275.5f32;

    let mut seg_paths = Vec::new();
    for seg in 1..=total_segs {
        let first_line = (seg as u16 - 1) * lines_per_seg + 1;
        let mut pixels = Vec::with_capacity((width as usize) * (lines_per_seg as usize));
        for ly in 0..lines_per_seg as usize {
            let gy = (first_line as usize - 1) + ly;
            for x in 0..width as usize {
                // Radiance = 18 - 0.005 * count -> count in [1000..2200] gives valid BT.
                pixels.push((1000 + (gy % 12) * 80 + (x % 20) * 10) as u16);
            }
        }
        let p = write_synth_ir_seg_bz2(
            &hsd_dir,
            &format!("B13_S{:02}04.DAT.bz2", seg),
            13,
            10.407,
            width,
            lines_per_seg,
            total_segs,
            seg,
            first_line,
            cfac_lfac,
            coff_loff,
            -0.005,
            18.0,
            &pixels,
        );
        seg_paths.push(p);
    }

    // Target area strictly inside S02..S03 (rows 60..180).
    let crop_area = AreaDefinition::from_lonlat_bbox(
        "crop_s02_s03",
        "EPSG:4326",
        [130.0, 22.0, 150.0, 38.0],
        48,
        48,
    )
    .unwrap();
    let render_opts = RenderOptions {
        target_area: Some(crop_area),
        layout: TiffLayout::Tiled {
            tile_width: 32,
            tile_height: 32,
        },
        compression: Compression::Deflate,
        format: PixelFormat::Rgba8,
        resample_method: composat::ResampleMethod::Bilinear,
        threads: 2,
        ..Default::default()
    };

    let full_out = out_dir.join("full_crop.tif");
    Scene::from_hsd_files(&seg_paths)
        .unwrap()
        .render_composite(&CompositeRequest::new("B13", &full_out), &render_opts)
        .unwrap();

    let partial_out = out_dir.join("partial_crop.tif");
    Scene::from_hsd_files(&[seg_paths[1].clone(), seg_paths[2].clone()])
        .unwrap()
        .render_composite(&CompositeRequest::new("B13", &partial_out), &render_opts)
        .unwrap();

    let full_rgba = decode_with_tiff_crate(&full_out);
    let partial_rgba = decode_with_tiff_crate(&partial_out);
    assert_eq!(full_rgba, partial_rgba);
    assert!(full_rgba.chunks_exact(4).all(|px| px[3] == 255));

    // Non-contiguous subset S02 + S04 under Auto mode must leave S03 gap transparent (alpha = 0).
    let gap_area = AreaDefinition::from_lonlat_bbox(
        "gap_s02_s04",
        "EPSG:4326",
        [130.0, 10.0, 150.0, 42.0],
        48,
        64,
    )
    .unwrap();
    let gap_out = out_dir.join("gap_s02_s04.tif");
    let gap_report = Scene::from_hsd_files(&[seg_paths[1].clone(), seg_paths[3].clone()])
        .unwrap()
        .render_composite(
            &CompositeRequest::new("B13", &gap_out),
            &RenderOptions {
                target_area: Some(gap_area),
                ..render_opts
            },
        )
        .unwrap();
    assert!(!gap_report.stats.used_native_streaming);
    let gap_rgba = decode_with_tiff_crate(&gap_out);
    let opaque_count = gap_rgba.chunks_exact(4).filter(|px| px[3] == 255).count();
    let transparent_count = gap_rgba.chunks_exact(4).filter(|px| px[3] == 0).count();
    assert!(opaque_count > 0 && transparent_count > 0);
}
