use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::Arc;

use bzip2::write::BzEncoder;
use bzip2::Compression as BzCompression;
use composat::geo::GeosProjection;
use composat::reader::hsd::header::{
    BLOCK1_LEN, BLOCK2_LEN, BLOCK3_LEN, BLOCK4_LEN, BLOCK5_LEN, BLOCK6_LEN, BLOCK7_LEN,
};
use composat::writer::{
    compute_overview_dimensions, CogOptions, CogWriter, GeoTiffOptions, GeoTiffWriter,
    ImageWriter, TAG_GDAL_NODATA, TAG_GEO_ASCII_PARAMS, TAG_GEO_DOUBLE_PARAMS,
    TAG_GEO_KEY_DIRECTORY, TAG_MODEL_PIXEL_SCALE, TAG_MODEL_TIEPOINT,
};
use composat::{
    AreaDefinition, BandStoreMode, BigTiffMode, Compression, PixelFormat, RenderOptions, Scene,
    TiffLayout,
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
        composat::geo::SweepAxis::X,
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
fn test_scene_shared_bandstore_and_explicit_native_streaming() {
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

    let reports: Vec<_> = ["dust", "ash", "night_microphysics"]
        .into_iter()
        .map(|name| scene.render(name, out_dir.join(format!("{name}.tif")), &opts).unwrap())
        .collect();
    assert_eq!(reports.len(), 3);
    // 4 unique `.DAT.bz2` segments across 3 composites sharing B13 & B15 -> decompressed ONCE each!
    assert_eq!(reports[0].store_stats.segments_decompressed, 3);
    assert_eq!(reports[1].store_stats.segments_decompressed, 0);
    assert_eq!(reports[2].store_stats.segments_decompressed, 1);
    assert_eq!(scene.store_stats().segments_decompressed, 4);

    for rep in &reports {
        assert_eq!(
            rep.file_bytes,
            std::fs::metadata(&rep.output_path).unwrap().len()
        );
        assert!(rep.timings.total >= rep.timings.finalize);
        let img = decode_with_tiff_crate(&rep.output_path);
        assert_eq!(img.len(), (w as usize) * (h as usize) * 4);
        // Top-left Space Mask pixel must be transparent.
        assert_eq!(&img[0..4], &[0, 0, 0, 0]);
        // Interior pixel must be opaque.
        assert_eq!(img[4 + 3], 255);
    }

    // Explicit NativeStreaming uses zero-temp-file streaming for native GEOS stripped output.
    let stream_scene = Scene::from_hsd_dir(&hsd_dir)
        .unwrap()
        .with_band_store(BandStoreMode::NativeStreaming);
    let bad_tiled = out_dir.join("dust_stream_bad_tiled.tif");
    assert!(stream_scene.validate("dust", &opts).is_err());
    assert!(stream_scene.render("dust", &bad_tiled, &opts).is_err());
    assert!(!bad_tiled.exists(), "output file must not be created on error");

    let stream_out = out_dir.join("dust_stream.tif");
    let stream_rep = stream_scene
        .render(
            "dust",
            &stream_out,
            &RenderOptions {
                layout: TiffLayout::Stripped { rows_per_strip: 16 },
                compression: Compression::Deflate,
                format: PixelFormat::Rgba8,
                threads: 2,
                ..Default::default()
            },
        )
        .unwrap();
    assert!(stream_rep.used_native_streaming);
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
    let b13_key = composat::BandKey::new("B13");
    let b13_src =
        composat::store::BandStore::new(scene.dataset_arc(), composat::BandStoreMode::auto())
            .open_band(&b13_key)
            .unwrap();
    let b13_lut = b13_src
        .build_calibrator(
            composat::CalibMode::Nominal,
            composat::band::CalibrationTarget::Physical,
        )
        .unwrap();
    let expected_bt_b13 = b13_lut.calibrate_pixel(1000);

    // Tiled Float32 for B07,B13
    let f32_opts = RenderOptions {
        layout: TiffLayout::Tiled {
            tile_width: 32,
            tile_height: 32,
        },
        compression: Compression::Deflate,
        format: PixelFormat::Float32,
        threads: 2,
        ..Default::default()
    };
    let reports: Vec<_> = ["B07", "B13"]
        .into_iter()
        .map(|name| scene.render(name, out_dir.join(format!("{name}_f32.tif")), &f32_opts).unwrap())
        .collect();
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

    // Explicit NativeStreaming stripped Float32 for B13
    let stream_out = out_dir.join("B13_stream_f32.tif");
    let stream_rep = Scene::from_hsd_dir(&hsd_dir)
        .unwrap()
        .with_band_store(BandStoreMode::NativeStreaming)
        .render(
            "B13",
            &stream_out,
            &RenderOptions {
                layout: TiffLayout::Stripped { rows_per_strip: 16 },
                compression: Compression::Deflate,
                format: PixelFormat::Float32,
                threads: 2,
                ..Default::default()
            },
        )
        .unwrap();
    assert!(stream_rep.used_native_streaming);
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
        .render(
            "B13",
            &gray_out,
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
            .render(
                "dust",
                &bad_out,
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
fn test_scene_reuses_bandstore_across_different_target_areas() {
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
        .band_meta(&composat::BandKey::new("B13"))
        .unwrap();
    let native_b13 = b13_meta.area.clone();
    let geos = native_b13.projection_arc();
    let ext = native_b13.extent();
    let area_hi = AreaDefinition::new("hi", Arc::clone(&geos), 96, 96, ext).unwrap();
    let area_lo = AreaDefinition::new("lo", Arc::clone(&geos), 24, 24, ext).unwrap();

    let base_opts = RenderOptions {
        layout: TiffLayout::Tiled {
            tile_width: 32,
            tile_height: 32,
        },
        compression: Compression::Deflate,
        format: PixelFormat::Rgba8,
        threads: 2,
        ..Default::default()
    };

    let rep_hi = scene
        .render(
            "dust",
            out_dir.join("dust_hi.tif"),
            &RenderOptions {
                target_area: Some(area_hi),
                ..base_opts.clone()
            },
        )
        .unwrap();
    let rep_lo = scene
        .render(
            "ash",
            out_dir.join("ash_lo.tif"),
            &RenderOptions {
                target_area: Some(area_lo),
                ..base_opts
            },
        )
        .unwrap();
    assert_eq!((rep_hi.width, rep_hi.height), (96, 96));
    assert_eq!((rep_lo.width, rep_lo.height), (24, 24));
    // `dust` and `ash` share B11, B13, B15 (3 unique segments), decompressed once each.
    assert_eq!(rep_hi.store_stats.segments_decompressed, 3);
    assert_eq!(rep_lo.store_stats.segments_decompressed, 0);
    assert_eq!(scene.store_stats().segments_decompressed, 3);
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
        .render("B13", &full_out, &render_opts)
        .unwrap();

    let partial_out = out_dir.join("partial_crop.tif");
    Scene::from_hsd_files(&[seg_paths[1].clone(), seg_paths[2].clone()])
        .unwrap()
        .render("B13", &partial_out, &render_opts)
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
        .render(
            "B13",
            &gap_out,
            &RenderOptions {
                target_area: Some(gap_area),
                ..render_opts
            },
        )
        .unwrap();
    assert!(!gap_report.used_native_streaming);
    let gap_rgba = decode_with_tiff_crate(&gap_out);
    let opaque_count = gap_rgba.chunks_exact(4).filter(|px| px[3] == 255).count();
    let transparent_count = gap_rgba.chunks_exact(4).filter(|px| px[3] == 0).count();
    assert!(opaque_count > 0 && transparent_count > 0);
}

fn read_u16_le(bytes: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([bytes[off], bytes[off + 1]])
}

fn read_u32_le(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

fn read_u64_le(bytes: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        bytes[off],
        bytes[off + 1],
        bytes[off + 2],
        bytes[off + 3],
        bytes[off + 4],
        bytes[off + 5],
        bytes[off + 6],
        bytes[off + 7],
    ])
}

fn tiff_type_size(field_type: u16) -> u64 {
    match field_type {
        1 | 2 | 6 | 7 => 1,
        3 | 8 => 2,
        4 | 9 | 11 => 4,
        5 | 10 | 12 | 16 | 17 | 18 => 8,
        _ => panic!("unexpected TIFF field type {field_type}"),
    }
}

struct ParsedIfd {
    ifd_start: u64,
    ifd_end: u64,
    entries: std::collections::BTreeMap<u16, (u16, u64, Vec<u8>)>,
    out_of_line_ranges: Vec<(u64, u64)>,
}

fn parse_tiff_ifds(bytes: &[u8], expect_bigtiff: bool, expect_ghost: bool) -> Vec<ParsedIfd> {
    assert_eq!(&bytes[0..2], b"II");
    let magic = read_u16_le(bytes, 2);
    let (header_len, first_ifd) = if expect_bigtiff {
        assert_eq!(magic, 43);
        assert_eq!(read_u16_le(bytes, 4), 8);
        assert_eq!(read_u16_le(bytes, 6), 0);
        (16u64, read_u64_le(bytes, 8))
    } else {
        assert_eq!(magic, 42);
        (8u64, read_u32_le(bytes, 4) as u64)
    };

    let ghost_len = if expect_ghost {
        let prefix_len = 43usize;
        let prefix = std::str::from_utf8(&bytes[header_len as usize..header_len as usize + prefix_len])
            .expect("ghost header prefix utf8");
        assert!(prefix.starts_with("GDAL_STRUCTURAL_METADATA_SIZE="));
        assert!(prefix.ends_with(" bytes\n"));
        let body_len: usize = prefix[30..36].parse().expect("ghost body len");
        let body = std::str::from_utf8(
            &bytes[header_len as usize + prefix_len..header_len as usize + prefix_len + body_len],
        )
        .expect("ghost header body utf8");
        assert!(body.contains("LAYOUT=IFDS_BEFORE_DATA\n"));
        assert!(body.contains("BLOCK_ORDER=ROW_MAJOR\n"));
        assert!(body.contains("KNOWN_INCOMPATIBLE_EDITION=NO\n"));
        assert!(!body.contains("BLOCK_LEADER"));
        assert!(!body.contains("BLOCK_TRAILER"));
        (prefix_len + body_len) as u64
    } else {
        0u64
    };
    assert_eq!(
        first_ifd,
        header_len + ghost_len,
        "first IFD should immediately follow header (+ ghost)"
    );

    let inline_limit = if expect_bigtiff { 8u64 } else { 4u64 };
    let mut out = Vec::new();
    let mut cur = first_ifd;
    while cur != 0 {
        let mut off = cur as usize;
        let entry_count = if expect_bigtiff {
            let n = read_u64_le(bytes, off);
            off += 8;
            n
        } else {
            let n = read_u16_le(bytes, off) as u64;
            off += 2;
            n
        };
        let mut entries = std::collections::BTreeMap::new();
        let mut out_of_line_ranges = Vec::new();
        let mut prev_tag = None;
        for _ in 0..entry_count {
            let tag = read_u16_le(bytes, off);
            let field_type = read_u16_le(bytes, off + 2);
            if let Some(pt) = prev_tag {
                assert!(tag > pt, "IFD tags not strictly ascending: {pt} then {tag}");
            }
            prev_tag = Some(tag);
            let (count, val_field_off) = if expect_bigtiff {
                (read_u64_le(bytes, off + 4), off + 12)
            } else {
                (read_u32_le(bytes, off + 4) as u64, off + 8)
            };
            let byte_len = count * tiff_type_size(field_type);
            let data = if byte_len <= inline_limit {
                bytes[val_field_off..val_field_off + byte_len as usize].to_vec()
            } else {
                let data_off = if expect_bigtiff {
                    read_u64_le(bytes, val_field_off)
                } else {
                    read_u32_le(bytes, val_field_off) as u64
                };
                out_of_line_ranges.push((data_off, data_off + byte_len));
                bytes[data_off as usize..(data_off + byte_len) as usize].to_vec()
            };
            entries.insert(tag, (field_type, count, data));
            off += if expect_bigtiff { 20 } else { 12 };
        }
        let next_ifd = if expect_bigtiff {
            let n = read_u64_le(bytes, off);
            off += 8;
            n
        } else {
            let n = read_u32_le(bytes, off) as u64;
            off += 4;
            n
        };
        out.push(ParsedIfd {
            ifd_start: cur,
            ifd_end: off as u64,
            entries,
            out_of_line_ranges,
        });
        cur = next_ifd;
    }
    out
}

fn read_ifd_u32(ifd: &ParsedIfd, tag: u16) -> u32 {
    let (ft, count, data) = ifd.entries.get(&tag).expect("missing tag");
    assert_eq!(*count, 1);
    match *ft {
        3 => read_u16_le(data, 0) as u32,
        4 => read_u32_le(data, 0),
        _ => panic!("unexpected field type {ft} for tag {tag}"),
    }
}

fn read_ifd_offsets_vec(ifd: &ParsedIfd, tag: u16, bigtiff: bool) -> Vec<u64> {
    let (ft, count, data) = ifd.entries.get(&tag).expect("missing tag");
    if bigtiff {
        assert_eq!(*ft, 16);
        (0..*count as usize)
            .map(|i| read_u64_le(data, i * 8))
            .collect()
    } else {
        assert_eq!(*ft, 4);
        (0..*count as usize)
            .map(|i| read_u32_le(data, i * 4) as u64)
            .collect()
    }
}

fn assert_valid_cog_structure(
    path: &Path,
    expected_dims: &[(usize, usize)],
    expect_bigtiff: bool,
    expect_ghost: bool,
) {
    let bytes = std::fs::read(path).unwrap();
    let ifds = parse_tiff_ifds(&bytes, expect_bigtiff, expect_ghost);
    assert_eq!(ifds.len(), expected_dims.len(), "IFD count mismatch");

    let mut max_meta_end = 0u64;
    let mut min_tile_start = u64::MAX;
    let mut prev_ifd_start = 0u64;
    let mut level_ranges: Vec<(u64, u64)> = Vec::new();

    for (i, (ifd, &(ew, eh))) in ifds.iter().zip(expected_dims.iter()).enumerate() {
        assert!(ifd.ifd_start > prev_ifd_start, "IFD offsets must increase");
        prev_ifd_start = ifd.ifd_start;
        max_meta_end = max_meta_end.max(ifd.ifd_end);
        for &(_, end) in &ifd.out_of_line_ranges {
            max_meta_end = max_meta_end.max(end);
        }

        assert_eq!(read_ifd_u32(ifd, 256) as usize, ew);
        assert_eq!(read_ifd_u32(ifd, 257) as usize, eh);
        assert!(ifd.entries.contains_key(&322));
        assert!(ifd.entries.contains_key(&323));
        assert!(!ifd.entries.contains_key(&273));
        assert!(!ifd.entries.contains_key(&279));

        if i == 0 {
            assert!(!ifd.entries.contains_key(&254));
            assert!(ifd.entries.contains_key(&TAG_MODEL_PIXEL_SCALE));
            assert!(ifd.entries.contains_key(&TAG_MODEL_TIEPOINT));
            assert!(ifd.entries.contains_key(&TAG_GEO_KEY_DIRECTORY));
        } else {
            assert_eq!(read_ifd_u32(ifd, 254), 1, "overview IFD must set NewSubfileType=1");
            assert!(!ifd.entries.contains_key(&TAG_MODEL_PIXEL_SCALE));
            assert!(!ifd.entries.contains_key(&TAG_MODEL_TIEPOINT));
            assert!(!ifd.entries.contains_key(&TAG_GEO_KEY_DIRECTORY));
            assert!(!ifd.entries.contains_key(&TAG_GDAL_NODATA));
        }

        let offsets = read_ifd_offsets_vec(ifd, 324, expect_bigtiff);
        let counts = read_ifd_offsets_vec(ifd, 325, expect_bigtiff);
        assert_eq!(offsets.len(), counts.len());
        assert!(!offsets.is_empty());

        let mut prev_end = 0u64;
        for (&off, &cnt) in offsets.iter().zip(counts.iter()) {
            assert!(off >= prev_end, "tiles in IFD {i} overlap or out of order");
            assert!(off + cnt <= bytes.len() as u64);
            prev_end = off + cnt;
            min_tile_start = min_tile_start.min(off);
        }
        level_ranges.push((offsets[0], prev_end));
    }

    assert!(
        max_meta_end <= min_tile_start,
        "metadata end ({max_meta_end}) must precede smallest tile offset ({min_tile_start})"
    );

    // Coarsest overview (last IFD) -> ... -> IFD 1 -> main image (IFD 0).
    let mut prev_lvl_end = 0u64;
    for i in (0..level_ranges.len()).rev() {
        let (start, end) = level_ranges[i];
        assert!(
            start >= prev_lvl_end,
            "IFD {i} tile start {start} must be >= previous coarser level end {prev_lvl_end}"
        );
        prev_lvl_end = end;
    }
}

fn ref_downsample_2x2(src: &[u8], w: usize, h: usize, format: PixelFormat) -> (usize, usize, Vec<u8>) {
    let dw = w.div_ceil(2);
    let dh = h.div_ceil(2);
    let bpp = format.bytes_per_pixel();
    let mut dst = vec![0u8; dw * dh * bpp];
    for dy in 0..dh {
        let y0 = dy * 2;
        let y1 = (y0 + 1).min(h - 1);
        for dx in 0..dw {
            let x0 = dx * 2;
            let x1 = (x0 + 1).min(w - 1);
            match format {
                PixelFormat::Rgba8 => {
                    let (mut sr, mut sg, mut sb, mut sa, mut n) = (0u32, 0u32, 0u32, 0u32, 0u32);
                    for sy in y0..=y1 {
                        for sx in x0..=x1 {
                            let off = (sy * w + sx) * 4;
                            let a = src[off + 3] as u32;
                            sr += src[off] as u32 * a;
                            sg += src[off + 1] as u32 * a;
                            sb += src[off + 2] as u32 * a;
                            sa += a;
                            n += 1;
                        }
                    }
                    let d = (dy * dw + dx) * 4;
                    if sa > 0 {
                        dst[d] = ((sr + sa / 2) / sa) as u8;
                        dst[d + 1] = ((sg + sa / 2) / sa) as u8;
                        dst[d + 2] = ((sb + sa / 2) / sa) as u8;
                        dst[d + 3] = ((sa + n / 2) / n) as u8;
                    }
                }
                PixelFormat::Rgb8 { nodata } => {
                    let (mut sr, mut sg, mut sb, mut v) = (0u32, 0u32, 0u32, 0u32);
                    for sy in y0..=y1 {
                        for sx in x0..=x1 {
                            let off = (sy * w + sx) * 3;
                            let (r, g, b) = (src[off], src[off + 1], src[off + 2]);
                            if r == nodata && g == nodata && b == nodata {
                                continue;
                            }
                            sr += r as u32;
                            sg += g as u32;
                            sb += b as u32;
                            v += 1;
                        }
                    }
                    let d = (dy * dw + dx) * 3;
                    if v == 0 {
                        dst[d..d + 3].copy_from_slice(&[nodata, nodata, nodata]);
                    } else {
                        dst[d] = ((sr + v / 2) / v) as u8;
                        dst[d + 1] = ((sg + v / 2) / v) as u8;
                        dst[d + 2] = ((sb + v / 2) / v) as u8;
                    }
                }
                PixelFormat::Gray8 { nodata } => {
                    let (mut s, mut v) = (0u32, 0u32);
                    for sy in y0..=y1 {
                        for sx in x0..=x1 {
                            let px = src[sy * w + sx];
                            if px == nodata {
                                continue;
                            }
                            s += px as u32;
                            v += 1;
                        }
                    }
                    dst[dy * dw + dx] = if v == 0 { nodata } else { ((s + v / 2) / v) as u8 };
                }
                PixelFormat::Float32 => {
                    let (mut s, mut v) = (0.0f64, 0u32);
                    for sy in y0..=y1 {
                        for sx in x0..=x1 {
                            let off = (sy * w + sx) * 4;
                            let val = f32::from_le_bytes([
                                src[off],
                                src[off + 1],
                                src[off + 2],
                                src[off + 3],
                            ]);
                            if val.is_finite() {
                                s += val as f64;
                                v += 1;
                            }
                        }
                    }
                    let out_v = if v == 0 { f32::NAN } else { (s / v as f64) as f32 };
                    let d = (dy * dw + dx) * 4;
                    dst[d..d + 4].copy_from_slice(&out_v.to_le_bytes());
                }
            }
        }
    }
    (dw, dh, dst)
}

fn write_pattern_cog(
    path: &Path,
    area: &AreaDefinition,
    data: &[u8],
    options: CogOptions,
    reverse_order: bool,
) -> (bool, Vec<(usize, usize)>) {
    let mut writer = CogWriter::create(path, area, options).unwrap();
    let is_big = writer.is_bigtiff();
    let ovs = writer.overview_dimensions().to_vec();
    let bpp = options.format.bytes_per_pixel();
    let w = area.width();
    let h = area.height();
    let tw = options.tile_width;
    let th = options.tile_height;

    let mut tiles = Vec::new();
    let mut ty = 0;
    let mut y = 0;
    while y < h {
        let bh = (h - y).min(th);
        let mut tx = 0;
        let mut x = 0;
        while x < w {
            let bw = (w - x).min(tw);
            tiles.push((tx, ty, x, y, bw, bh));
            x += bw;
            tx += 1;
        }
        y += bh;
        ty += 1;
    }
    if reverse_order {
        tiles.reverse();
    }
    for (tx, ty, x, y, bw, bh) in tiles {
        let mut tile = vec![0u8; bw * bh * bpp];
        for r in 0..bh {
            let s0 = ((y + r) * w + x) * bpp;
            let d0 = r * bw * bpp;
            tile[d0..d0 + bw * bpp].copy_from_slice(&data[s0..s0 + bw * bpp]);
        }
        writer.write_tile(tx, ty, bw, bh, &tile).unwrap();
    }
    writer.finish_owned().unwrap();
    (is_big, ovs)
}

fn decode_all_ifds(path: &Path) -> Vec<((u32, u32), DecodingResult)> {
    let f = File::open(path).unwrap();
    let mut dec = Decoder::new(f).unwrap();
    let mut out = Vec::new();
    loop {
        let dims = dec.dimensions().unwrap();
        let img = dec.read_image().unwrap();
        out.push((dims, img));
        if !dec.more_images() {
            break;
        }
        dec.next_image().unwrap();
    }
    out
}

#[test]
fn test_cog_writer_overviews_layout_formats_and_compressions() {
    let tmp = TempDir::new().unwrap();
    let w = 131usize;
    let h = 97usize;
    let tw = 32usize;
    let th = 32usize;
    let expected_ovs = compute_overview_dimensions(w, h, tw, th);
    assert_eq!(expected_ovs, vec![(66, 49), (33, 25), (17, 13)]);
    let mut expected_dims = vec![(w, h)];
    expected_dims.extend_from_slice(&expected_ovs);

    let area =
        AreaDefinition::from_proj4("4326", "EPSG:4326", w, h, [100.0, 10.0, 145.0, 45.0]).unwrap();

    // 1. RGBA8 with transparent limb adjacent to opaque colored pixel (alpha-weighted check).
    let mut rgba = make_pattern_bytes(w, h, 4);
    rgba[0..4].copy_from_slice(&[0, 0, 0, 0]);
    rgba[4..8].copy_from_slice(&[200, 100, 50, 255]);
    rgba[w * 4..w * 4 + 4].copy_from_slice(&[0, 0, 0, 0]);
    rgba[w * 4 + 4..w * 4 + 8].copy_from_slice(&[0, 0, 0, 0]);

    let rgba_path = tmp.path().join("rgba_deflate.tif");
    let (is_big, ovs) = write_pattern_cog(
        &rgba_path,
        &area,
        &rgba,
        CogOptions {
            tile_width: tw,
            tile_height: th,
            compression: Compression::Deflate,
            format: PixelFormat::Rgba8,
            bigtiff: BigTiffMode::Never,
            bigtiff_threshold_bytes: u64::MAX,
            write_gdal_ghost_header: true,
        },
        false,
    );
    assert!(!is_big);
    assert_eq!(ovs, expected_ovs);
    assert_valid_cog_structure(&rgba_path, &expected_dims, false, true);

    let decoded = decode_all_ifds(&rgba_path);
    assert_eq!(decoded.len(), expected_dims.len());
    let mut cur_w = w;
    let mut cur_h = h;
    let mut cur_data = rgba.clone();
    for (lvl, ((dw, dh), img)) in decoded.into_iter().enumerate() {
        assert_eq!((dw as usize, dh as usize), (cur_w, cur_h));
        match img {
            DecodingResult::U8(v) => {
                assert_eq!(v, cur_data, "RGBA8 mismatch at level {lvl}");
                if lvl == 1 {
                    // Single opaque [200,100,50,255] + 3 transparent pixels -> color preserved, alpha=64.
                    assert_eq!(&v[0..4], &[200, 100, 50, 64]);
                }
            }
            other => panic!("expected U8, got {other:?}"),
        }
        if lvl + 1 < expected_dims.len() {
            let (nw, nh, nd) = ref_downsample_2x2(&cur_data, cur_w, cur_h, PixelFormat::Rgba8);
            cur_w = nw;
            cur_h = nh;
            cur_data = nd;
        }
    }

    // Out-of-order tile writes produce identical valid COG pixels.
    let rev_path = tmp.path().join("rgba_reversed.tif");
    write_pattern_cog(
        &rev_path,
        &area,
        &rgba,
        CogOptions {
            tile_width: tw,
            tile_height: th,
            compression: Compression::Deflate,
            format: PixelFormat::Rgba8,
            bigtiff: BigTiffMode::Never,
            bigtiff_threshold_bytes: u64::MAX,
            write_gdal_ghost_header: true,
        },
        true,
    );
    assert_valid_cog_structure(&rev_path, &expected_dims, false, true);
    let rev_decoded = decode_all_ifds(&rev_path);
    for (lvl, ((_, _), img)) in rev_decoded.into_iter().enumerate() {
        let orig = decode_all_ifds(&rgba_path).into_iter().nth(lvl).unwrap().1;
        match (img, orig) {
            (DecodingResult::U8(a), DecodingResult::U8(b)) => assert_eq!(a, b),
            _ => panic!("unexpected format"),
        }
    }

    // 2. RGB8 (nodata=0) with LZW, Gray8 (nodata=0) with None, Float32 (NaN-skipping) with Deflate & BigTIFF.
    let mut rgb = make_pattern_bytes(w, h, 3);
    rgb[0..3].copy_from_slice(&[0, 0, 0]);
    let rgb_path = tmp.path().join("rgb_lzw.tif");
    write_pattern_cog(
        &rgb_path,
        &area,
        &rgb,
        CogOptions {
            tile_width: tw,
            tile_height: th,
            compression: Compression::Lzw,
            format: PixelFormat::Rgb8 { nodata: 0 },
            bigtiff: BigTiffMode::Never,
            bigtiff_threshold_bytes: u64::MAX,
            write_gdal_ghost_header: true,
        },
        false,
    );
    assert_valid_cog_structure(&rgb_path, &expected_dims, false, true);
    let mut cur_w = w;
    let mut cur_h = h;
    let mut cur_rgb = rgb;
    for (lvl, (_, img)) in decode_all_ifds(&rgb_path).into_iter().enumerate() {
        match img {
            DecodingResult::U8(v) => assert_eq!(v, cur_rgb, "RGB8 mismatch at level {lvl}"),
            other => panic!("expected U8, got {other:?}"),
        }
        if lvl + 1 < expected_dims.len() {
            let (nw, nh, nd) =
                ref_downsample_2x2(&cur_rgb, cur_w, cur_h, PixelFormat::Rgb8 { nodata: 0 });
            cur_w = nw;
            cur_h = nh;
            cur_rgb = nd;
        }
    }

    let gray: Vec<u8> = (0..(w * h))
        .map(|i| if i % 11 == 0 { 0 } else { ((i * 19 + 5) % 255 + 1) as u8 })
        .collect();
    let gray_path = tmp.path().join("gray_none.tif");
    write_pattern_cog(
        &gray_path,
        &area,
        &gray,
        CogOptions {
            tile_width: tw,
            tile_height: th,
            compression: Compression::None,
            format: PixelFormat::Gray8 { nodata: 0 },
            bigtiff: BigTiffMode::Never,
            bigtiff_threshold_bytes: u64::MAX,
            write_gdal_ghost_header: false,
        },
        false,
    );
    assert_valid_cog_structure(&gray_path, &expected_dims, false, false);
    let mut cur_w = w;
    let mut cur_h = h;
    let mut cur_gray = gray;
    for (lvl, (_, img)) in decode_all_ifds(&gray_path).into_iter().enumerate() {
        match img {
            DecodingResult::U8(v) => assert_eq!(v, cur_gray, "Gray8 mismatch at level {lvl}"),
            other => panic!("expected U8, got {other:?}"),
        }
        if lvl + 1 < expected_dims.len() {
            let (nw, nh, nd) =
                ref_downsample_2x2(&cur_gray, cur_w, cur_h, PixelFormat::Gray8 { nodata: 0 });
            cur_w = nw;
            cur_h = nh;
            cur_gray = nd;
        }
    }

    // Float32 with BigTIFF Auto switch.
    let f32_vals: Vec<f32> = (0..(w * h))
        .map(|i| {
            if i % 7 == 0 {
                f32::NAN
            } else {
                200.0 + ((i * 29) % 1000) as f32 * 0.1
            }
        })
        .collect();
    let mut f32_bytes = Vec::with_capacity(f32_vals.len() * 4);
    for &v in &f32_vals {
        f32_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let f32_path = tmp.path().join("f32_bigtiff.tif");
    let (is_big, _) = write_pattern_cog(
        &f32_path,
        &area,
        &f32_bytes,
        CogOptions {
            tile_width: tw,
            tile_height: th,
            compression: Compression::Deflate,
            format: PixelFormat::Float32,
            bigtiff: BigTiffMode::Auto,
            bigtiff_threshold_bytes: 1024,
            write_gdal_ghost_header: true,
        },
        false,
    );
    assert!(is_big);
    assert_valid_cog_structure(&f32_path, &expected_dims, true, true);
    let mut cur_w = w;
    let mut cur_h = h;
    let mut cur_f32_bytes = f32_bytes;
    for (lvl, (_, img)) in decode_all_ifds(&f32_path).into_iter().enumerate() {
        let expected_f32: Vec<f32> = cur_f32_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        match img {
            DecodingResult::F32(actual) => {
                assert_f32_slice_eq_with_nan(&actual, &expected_f32, &format!("cog_f32_lvl_{lvl}"));
            }
            other => panic!("expected F32, got {other:?}"),
        }
        if lvl + 1 < expected_dims.len() {
            let (nw, nh, nd) =
                ref_downsample_2x2(&cur_f32_bytes, cur_w, cur_h, PixelFormat::Float32);
            cur_w = nw;
            cur_h = nh;
            cur_f32_bytes = nd;
        }
    }

    // 3. Zstd compression structure + first-tile decompression check.
    let zstd_path = tmp.path().join("rgba_zstd.tif");
    write_pattern_cog(
        &zstd_path,
        &area,
        &rgba,
        CogOptions {
            tile_width: tw,
            tile_height: th,
            compression: Compression::Zstd,
            format: PixelFormat::Rgba8,
            bigtiff: BigTiffMode::Always,
            bigtiff_threshold_bytes: u64::MAX,
            write_gdal_ghost_header: true,
        },
        false,
    );
    assert_valid_cog_structure(&zstd_path, &expected_dims, true, true);
    let raw_zstd = std::fs::read(&zstd_path).unwrap();
    let zstd_ifds = parse_tiff_ifds(&raw_zstd, true, true);
    assert_eq!(read_ifd_u32(&zstd_ifds[0], 259), 50_000);
    let zstd_offs = read_ifd_offsets_vec(&zstd_ifds[0], 324, true);
    let zstd_cnts = read_ifd_offsets_vec(&zstd_ifds[0], 325, true);
    let comp_tile0 = &raw_zstd[zstd_offs[0] as usize..(zstd_offs[0] + zstd_cnts[0]) as usize];
    let mut tile0 = mzstd::Decompressor::default().decompress(comp_tile0).unwrap();
    undo_horizontal_predictor(&mut tile0, tw, th, 4);
    for r in 0..th {
        let s0 = r * w * 4;
        let d0 = r * tw * 4;
        assert_eq!(&tile0[d0..d0 + tw * 4], &rgba[s0..s0 + tw * 4]);
    }

    // 4. Single-tile image (0 overviews).
    let small_area =
        AreaDefinition::from_proj4("4326", "EPSG:4326", 24, 20, [100.0, 10.0, 110.0, 20.0])
            .unwrap();
    let small_rgba = make_pattern_bytes(24, 20, 4);
    let small_path = tmp.path().join("single_tile_cog.tif");
    let (_, small_ovs) = write_pattern_cog(
        &small_path,
        &small_area,
        &small_rgba,
        CogOptions {
            tile_width: 32,
            tile_height: 32,
            compression: Compression::Deflate,
            format: PixelFormat::Rgba8,
            bigtiff: BigTiffMode::Never,
            bigtiff_threshold_bytes: u64::MAX,
            write_gdal_ghost_header: true,
        },
        false,
    );
    assert!(small_ovs.is_empty());
    assert_valid_cog_structure(&small_path, &[(24, 20)], false, true);
    assert_eq!(decode_with_tiff_crate(&small_path), small_rgba);
}

#[test]
fn test_scene_render_cog_and_reject_stripped() {
    let tmp = TempDir::new().unwrap();
    let hsd_dir = tmp.path().join("hsd");
    std::fs::create_dir_all(&hsd_dir).unwrap();
    let out_dir = tmp.path().join("out");
    std::fs::create_dir_all(&out_dir).unwrap();

    let w = 72u16;
    let h = 56u16;
    let mut pixels = vec![1000u16; (w as usize) * (h as usize)];
    pixels[0] = 65534; // Space Mask
    write_synth_ir_bz2(&hsd_dir, "B07.DAT.bz2", 7, 3.885, w, h, &pixels);
    write_synth_ir_bz2(&hsd_dir, "B11.DAT.bz2", 11, 8.593, w, h, &pixels);
    write_synth_ir_bz2(&hsd_dir, "B13.DAT.bz2", 13, 10.407, w, h, &pixels);
    write_synth_ir_bz2(&hsd_dir, "B15.DAT.bz2", 15, 12.381, w, h, &pixels);

    let scene = Scene::from_hsd_dir(&hsd_dir).unwrap();

    // Stripped + cog must fail before creating output file.
    let bad_out = out_dir.join("bad_stripped_cog.tif");
    let err = scene
        .render(
            "dust",
            &bad_out,
            &RenderOptions {
                layout: TiffLayout::Stripped { rows_per_strip: 16 },
                cog: true,
                ..Default::default()
            },
        )
        .expect_err("cog + stripped must fail");
    assert!(err.to_string().contains("tiled"));
    assert!(!bad_out.exists());

    // Tiled + cog produces valid COG with 2 overviews: (36, 28) -> (18, 14).
    let cog_out = out_dir.join("dust_cog.tif");
    let regular_out = out_dir.join("dust_regular.tif");
    let base_opts = RenderOptions {
        layout: TiffLayout::Tiled {
            tile_width: 32,
            tile_height: 32,
        },
        compression: Compression::Deflate,
        format: PixelFormat::Rgba8,
        threads: 2,
        ..Default::default()
    };
    let cog_rep = scene
        .render(
            "dust",
            &cog_out,
            &RenderOptions {
                cog: true,
                ..base_opts.clone()
            },
        )
        .unwrap();
    let reg_rep = scene.render("dust", &regular_out, &base_opts).unwrap();

    assert_eq!(cog_rep.overview_count, 2);
    assert_eq!(reg_rep.overview_count, 0);
    assert_valid_cog_structure(&cog_out, &[(72, 56), (36, 28), (18, 14)], false, true);
    assert_eq!(decode_with_tiff_crate(&cog_out), decode_with_tiff_crate(&regular_out));
}

#[test]
fn test_scene_reuses_bandstore_across_render_calls() {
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
    write_synth_ir_bz2(&hsd_dir, "B11.DAT.bz2", 11, 8.593, w, h, &pixels);
    write_synth_ir_bz2(&hsd_dir, "B13.DAT.bz2", 13, 10.407, w, h, &pixels);
    write_synth_ir_bz2(&hsd_dir, "B15.DAT.bz2", 15, 12.381, w, h, &pixels);

    let scene = Scene::from_hsd_dir(&hsd_dir).unwrap();

    // 1. Auto mode with stripped native GEOS resolves to SpillBacked and shares cache across calls.
    let stripped_opts = RenderOptions {
        layout: TiffLayout::Stripped { rows_per_strip: 16 },
        compression: Compression::Deflate,
        format: PixelFormat::Rgba8,
        threads: 2,
        ..Default::default()
    };
    let strip_rep1 = scene
        .render("dust", out_dir.join("dust_strip_1.tif"), &stripped_opts)
        .unwrap();
    assert!(!strip_rep1.used_native_streaming);
    assert_eq!(strip_rep1.store_stats.segments_decompressed, 3);
    assert_eq!(scene.store_stats().segments_decompressed, 3);

    let strip_rep2 = scene
        .render("ash", out_dir.join("ash_strip_2.tif"), &stripped_opts)
        .unwrap();
    assert!(!strip_rep2.used_native_streaming);
    assert_eq!(strip_rep2.store_stats.segments_decompressed, 0);
    assert!(strip_rep2.store_stats.lru_hits > 0);
    assert_eq!(scene.store_stats().segments_decompressed, 3);

    // 2. Subsequent tiled render() calls continue reusing the same persistent BandStore.
    let tiled_opts = RenderOptions {
        layout: TiffLayout::Tiled {
            tile_width: 32,
            tile_height: 32,
        },
        compression: Compression::Deflate,
        format: PixelFormat::Rgba8,
        threads: 2,
        ..Default::default()
    };

    let rep1 = scene
        .render("dust", out_dir.join("dust_1.tif"), &tiled_opts)
        .unwrap();
    assert_eq!(rep1.store_stats.segments_decompressed, 0);
    assert!(rep1.store_stats.lru_hits > 0);
    assert_eq!(scene.store_stats().segments_decompressed, 3);

    let rep2 = scene
        .render("ash", out_dir.join("ash_2.tif"), &tiled_opts)
        .unwrap();
    assert_eq!(rep2.store_stats.segments_decompressed, 0);
    assert!(rep2.store_stats.lru_hits > 0);
    assert_eq!(scene.store_stats().segments_decompressed, 3);

    let rep3 = scene
        .render("night_microphysics", out_dir.join("night_3.tif"), &tiled_opts)
        .unwrap();
    assert_eq!(rep3.store_stats.segments_decompressed, 1);
    assert_eq!(scene.store_stats().segments_decompressed, 4);

    // 3. clear_cache() drops the persistent BandStore and resets cumulative stats.
    scene.clear_cache();
    assert_eq!(scene.store_stats().segments_decompressed, 0);
    let rep4 = scene
        .render("dust", out_dir.join("dust_4.tif"), &tiled_opts)
        .unwrap();
    assert_eq!(rep4.store_stats.segments_decompressed, 3);
    assert_eq!(scene.store_stats().segments_decompressed, 3);

    // 4. with_band_store resets cached store and works with MemoryBounded.
    let scene = scene.with_band_store(composat::BandStoreMode::MemoryBounded {
        max_memory_bytes: 16 * 1024 * 1024,
        spill_dir: None,
    });
    assert_eq!(scene.store_stats().segments_decompressed, 0);
    let mem_rep1 = scene
        .render("dust", out_dir.join("dust_mem1.tif"), &tiled_opts)
        .unwrap();
    assert_eq!(mem_rep1.store_stats.segments_decompressed, 3);
    assert_eq!(mem_rep1.store_stats.bytes_spilled, 0);
    assert!(mem_rep1.store_stats.bytes_in_memory > 0);
    let mem_rep2 = scene
        .render("ash", out_dir.join("ash_mem2.tif"), &tiled_opts)
        .unwrap();
    assert_eq!(mem_rep2.store_stats.segments_decompressed, 0);
    assert!(mem_rep2.store_stats.bytes_in_memory > 0);
    assert_eq!(scene.store_stats().segments_decompressed, 3);
}

#[test]
fn test_core_enum_from_str() {
    use std::str::FromStr;
    use composat::{CalibMode, RayleighMode, ResampleMethod};

    assert_eq!(Compression::from_str("none").unwrap(), Compression::None);
    assert_eq!(Compression::from_str(" DEFLATE ").unwrap(), Compression::Deflate);
    assert_eq!(Compression::from_str("Lzw").unwrap(), Compression::Lzw);
    assert_eq!(Compression::from_str("zstd").unwrap(), Compression::Zstd);
    assert!(Compression::from_str("lz4").is_err());

    assert_eq!(BigTiffMode::from_str("auto").unwrap(), BigTiffMode::Auto);
    assert_eq!(BigTiffMode::from_str(" NEVER ").unwrap(), BigTiffMode::Never);
    assert_eq!(BigTiffMode::from_str("Always").unwrap(), BigTiffMode::Always);
    assert!(BigTiffMode::from_str("maybe").is_err());

    assert_eq!(ResampleMethod::from_str("nearest").unwrap(), ResampleMethod::Nearest);
    assert_eq!(ResampleMethod::from_str(" Bilinear ").unwrap(), ResampleMethod::Bilinear);
    assert!(ResampleMethod::from_str("cubic").is_err());

    assert_eq!(CalibMode::from_str("nominal").unwrap(), CalibMode::Nominal);
    assert_eq!(CalibMode::from_str(" UPDATE ").unwrap(), CalibMode::Update);
    assert!(CalibMode::from_str("raw").is_err());

    assert_eq!(RayleighMode::from_str("lut_required").unwrap(), RayleighMode::LutRequired);
    assert_eq!(RayleighMode::from_str(" lut-or-analytic ").unwrap(), RayleighMode::LutOrAnalytic);
    assert_eq!(RayleighMode::from_str("ANALYTIC-ONLY").unwrap(), RayleighMode::AnalyticOnly);
    assert!(RayleighMode::from_str("disabled").is_err());

    // PixelFormat FromStr + nodata helpers
    assert_eq!(PixelFormat::from_str("rgba8").unwrap(), PixelFormat::Rgba8);
    assert_eq!(
        PixelFormat::from_str(" RGB8 ").unwrap(),
        PixelFormat::Rgb8 { nodata: 0 }
    );
    assert_eq!(
        PixelFormat::from_str("Gray8").unwrap().with_nodata(7),
        PixelFormat::Gray8 { nodata: 7 }
    );
    assert_eq!(
        PixelFormat::parse_with_nodata("rgb8", 255).unwrap(),
        PixelFormat::Rgb8 { nodata: 255 }
    );
    assert_eq!(PixelFormat::from_str("float32").unwrap(), PixelFormat::Float32);
    assert_eq!(
        PixelFormat::Rgba8.with_nodata(9),
        PixelFormat::Rgba8
    );
    assert!(PixelFormat::from_str("uint16").is_err());

    // TiffLayout FromStr + builders
    assert_eq!(
        TiffLayout::from_str("tiled").unwrap(),
        TiffLayout::Tiled {
            tile_width: TiffLayout::DEFAULT_BLOCK_SIZE,
            tile_height: TiffLayout::DEFAULT_BLOCK_SIZE,
        }
    );
    assert_eq!(
        TiffLayout::from_str(" STRIPPED ").unwrap(),
        TiffLayout::Stripped {
            rows_per_strip: TiffLayout::DEFAULT_BLOCK_SIZE,
        }
    );
    assert!(TiffLayout::from_str("chunked").is_err());
    assert!(TiffLayout::tiled(0).is_err());
    assert!(TiffLayout::stripped(0).is_err());
    assert_eq!(
        TiffLayout::from_options(256, None).unwrap(),
        TiffLayout::Tiled {
            tile_width: 256,
            tile_height: 256,
        }
    );
    assert_eq!(
        TiffLayout::from_options(256, Some(64)).unwrap(),
        TiffLayout::Stripped { rows_per_strip: 64 }
    );
    assert_eq!(
        TiffLayout::from_str("stripped")
            .unwrap()
            .with_block_size(128)
            .unwrap(),
        TiffLayout::Stripped {
            rows_per_strip: 128
        }
    );

    // BandStoreMode FromStr + parse_with_options
    use composat::store::{mib_to_bytes, parse_memory_limit_bytes, DEFAULT_LRU_BUDGET_BYTES};
    assert_eq!(BandStoreMode::from_str("auto").unwrap(), BandStoreMode::auto());
    assert_eq!(
        BandStoreMode::from_str("native-streaming").unwrap(),
        BandStoreMode::NativeStreaming
    );
    assert_eq!(
        BandStoreMode::from_str("streaming").unwrap(),
        BandStoreMode::NativeStreaming
    );
    assert_eq!(
        BandStoreMode::from_str("spill").unwrap(),
        BandStoreMode::SpillBacked {
            cache_dir: None,
            lru_budget_bytes: DEFAULT_LRU_BUDGET_BYTES,
        }
    );
    assert_eq!(
        BandStoreMode::from_str("memory_bounded").unwrap(),
        BandStoreMode::MemoryBounded {
            max_memory_bytes: DEFAULT_LRU_BUDGET_BYTES,
            spill_dir: None,
        }
    );
    assert_eq!(
        BandStoreMode::from_str("chunk-cached").unwrap(),
        BandStoreMode::ChunkCached {
            lru_budget_bytes: DEFAULT_LRU_BUDGET_BYTES,
        }
    );
    assert!(BandStoreMode::from_str("disk").is_err());
    assert!(BandStoreMode::parse_with_options("streaming", Some(16), None).is_err());
    assert!(
        BandStoreMode::parse_with_options("streaming", None, Some(std::path::PathBuf::from("/tmp")))
            .is_err()
    );
    assert!(
        BandStoreMode::parse_with_options("chunk_cached", None, Some(std::path::PathBuf::from("/tmp")))
            .is_err()
    );
    assert_eq!(
        BandStoreMode::parse_with_options(
            "memory",
            Some(128),
            Some(std::path::PathBuf::from("/tmp/spill"))
        )
        .unwrap(),
        BandStoreMode::MemoryBounded {
            max_memory_bytes: 128,
            spill_dir: Some(std::path::PathBuf::from("/tmp/spill")),
        }
    );

    // Memory limit parsing and overflow checks
    assert_eq!(mib_to_bytes(2).unwrap(), 2 * 1024 * 1024);
    assert!(mib_to_bytes(usize::MAX).is_err());
    assert_eq!(parse_memory_limit_bytes("512").unwrap(), 512 * 1024 * 1024);
    assert_eq!(parse_memory_limit_bytes("64M").unwrap(), 64 * 1024 * 1024);
    assert_eq!(parse_memory_limit_bytes("64mib").unwrap(), 64 * 1024 * 1024);
    assert_eq!(parse_memory_limit_bytes("2G").unwrap(), 2 * 1024 * 1024 * 1024);
    assert_eq!(parse_memory_limit_bytes("1GiB").unwrap(), 1024 * 1024 * 1024);
    assert_eq!(parse_memory_limit_bytes("16K").unwrap(), 16 * 1024);
    assert_eq!(parse_memory_limit_bytes("32KiB").unwrap(), 32 * 1024);
    assert_eq!(parse_memory_limit_bytes("4096B").unwrap(), 4096);
    assert!(parse_memory_limit_bytes("").is_err());
    assert!(parse_memory_limit_bytes("abc").is_err());
    assert!(parse_memory_limit_bytes(&format!("{}G", usize::MAX)).is_err());

    // OutputFormat FromStr + Display + from_path
    use composat::OutputFormat;
    assert_eq!(OutputFormat::from_str("geotiff").unwrap(), OutputFormat::GeoTiff);
    assert_eq!(OutputFormat::from_str(" TIF ").unwrap(), OutputFormat::GeoTiff);
    assert_eq!(OutputFormat::from_str("tiff").unwrap(), OutputFormat::GeoTiff);
    assert_eq!(OutputFormat::from_str(" PNG ").unwrap(), OutputFormat::Png);
    assert_eq!(OutputFormat::from_str(" WebP ").unwrap(), OutputFormat::Webp);
    assert_eq!(OutputFormat::from_str("netcdf").unwrap(), OutputFormat::NetCdf);
    assert_eq!(OutputFormat::from_str("nc").unwrap(), OutputFormat::NetCdf);
    assert_eq!(OutputFormat::from_str(" NC4 ").unwrap(), OutputFormat::NetCdf);
    assert_eq!(OutputFormat::from_str("netcdf4").unwrap(), OutputFormat::NetCdf);
    assert!(OutputFormat::from_str("bmp").is_err());
    assert_eq!(OutputFormat::GeoTiff.to_string(), "geotiff");
    assert_eq!(OutputFormat::Png.to_string(), "png");
    assert_eq!(OutputFormat::Webp.to_string(), "webp");
    assert_eq!(OutputFormat::NetCdf.to_string(), "netcdf");
    assert_eq!(OutputFormat::GeoTiff.extension(), "tif");
    assert_eq!(OutputFormat::Png.extension(), "png");
    assert_eq!(OutputFormat::Webp.extension(), "webp");
    assert_eq!(OutputFormat::NetCdf.extension(), "nc");
    assert_eq!(OutputFormat::from_path(Path::new("out.tif")).unwrap(), OutputFormat::GeoTiff);
    assert_eq!(OutputFormat::from_path(Path::new("out.TIFF")).unwrap(), OutputFormat::GeoTiff);
    assert_eq!(OutputFormat::from_path(Path::new("out.png")).unwrap(), OutputFormat::Png);
    assert_eq!(OutputFormat::from_path(Path::new("out.PNG")).unwrap(), OutputFormat::Png);
    assert_eq!(OutputFormat::from_path(Path::new("out.webp")).unwrap(), OutputFormat::Webp);
    assert_eq!(OutputFormat::from_path(Path::new("out.WEBP")).unwrap(), OutputFormat::Webp);
    assert_eq!(OutputFormat::from_path(Path::new("out.nc")).unwrap(), OutputFormat::NetCdf);
    assert_eq!(OutputFormat::from_path(Path::new("out.NC")).unwrap(), OutputFormat::NetCdf);
    assert_eq!(OutputFormat::from_path(Path::new("out.nc4")).unwrap(), OutputFormat::NetCdf);
    assert!(OutputFormat::from_path(Path::new("out.bmp")).is_err());
    assert!(OutputFormat::from_path(Path::new("out_no_ext")).is_err());
}

#[test]
fn test_scene_open_files_autodetect_and_validation() {
    let dir = TempDir::new().unwrap();
    let hsd_name = "HS_H09_20261225_0220_B13_FLDK_R20_S0110.DAT.bz2";
    let hsd_path = dir.path().join(hsd_name);
    let pixels = vec![1000u16; 32 * 32];
    write_synth_ir_bz2(dir.path(), hsd_name, 13, 10.4, 32, 32, &pixels);

    // Empty list rejected.
    let err = Scene::open_files(&[]).err().unwrap();
    assert!(err.to_string().contains("no satellite dataset files"));

    // Unrecognized file rejected.
    let unknown_path = dir.path().join("random.bin");
    std::fs::write(&unknown_path, b"not a satellite file").unwrap();
    let err = Scene::open_files(&[unknown_path]).err().unwrap();
    assert!(err.to_string().contains("unsupported or unrecognized"));

    // Mixed sensor files rejected.
    let abi_name = dir
        .path()
        .join("OR_ABI-L1b-RadF-M6C13_G19_s20260010000000_e20260010010000_c20260010010000.nc");
    std::fs::write(&abi_name, b"placeholder").unwrap();
    let err = Scene::open_files(&[hsd_path.clone(), abi_name]).err().unwrap();
    assert!(err.to_string().contains("mixed satellite dataset formats"));

    // Valid homogeneous HSD file list succeeds.
    let scene = Scene::open_files(&[hsd_path]).unwrap();
    assert_eq!(scene.dataset().sensor().name(), "AHI");
    assert_eq!(scene.dataset().available_bands().len(), 1);
}

#[test]
fn test_auto_store_mode_forwards_cache_dir_and_lru_budget() {
    let dir = TempDir::new().unwrap();
    let hsd_name = "HS_H09_20261225_0220_B13_FLDK_R20_S0110.DAT.bz2";
    let pixels = vec![1000u16; 32 * 32];
    write_synth_ir_bz2(dir.path(), hsd_name, 13, 10.4, 32, 32, &pixels);

    let cache_dir = dir.path().join("auto_cache");
    let out_dir = dir.path().join("out");
    std::fs::create_dir_all(&out_dir).unwrap();
    assert!(!cache_dir.exists());

    let scene = Scene::from_hsd_dir(dir.path())
        .unwrap()
        .with_band_store(BandStoreMode::Auto {
            cache_dir: Some(cache_dir.clone()),
            lru_budget_bytes: 0,
        });

    let opts = RenderOptions {
        layout: TiffLayout::Tiled {
            tile_width: 16,
            tile_height: 16,
        },
        format: PixelFormat::Gray8 { nodata: 0 },
        ..RenderOptions::default()
    };

    let rep1 = scene
        .render("B13", out_dir.join("r1.tif"), &opts)
        .unwrap();
    let rep2 = scene
        .render("B13", out_dir.join("r2.tif"), &opts)
        .unwrap();

    assert!(cache_dir.is_dir(), "expected auto cache_dir to be created for spill files");
    assert!(rep1.store_stats.bytes_spilled > 0);
    assert_eq!(rep1.store_stats.segments_decompressed, 1);
    assert_eq!(rep2.store_stats.segments_decompressed, 0);
    assert_eq!(scene.store_stats().segments_decompressed, 1);
    assert_eq!(rep2.store_stats.lru_hits, 0, "expected lru_budget_bytes=0 to disable LRU hits");
}

fn list_composat_tmp_files(dir: &Path) -> Vec<String> {
    std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|name| name.starts_with(".composat_") && name.ends_with(".tmp"))
        .collect()
}

#[test]
fn test_atomic_output_cleanup_and_overwrite() {
    let dir = TempDir::new().unwrap();
    let area = AreaDefinition::from_lonlat_bbox(
        "atomic_test",
        "EPSG:4326",
        [100.0, 20.0, 101.0, 21.0],
        16,
        16,
    )
    .unwrap();
    let opts = GeoTiffOptions {
        layout: TiffLayout::Tiled {
            tile_width: 16,
            tile_height: 16,
        },
        compression: Compression::Deflate,
        format: PixelFormat::Gray8 { nodata: 0 },
        ..GeoTiffOptions::default()
    };

    // 1. Dropping an unfinished GeoTiffWriter leaves neither target nor temp file in nested dir.
    let nested_dir = dir.path().join("nested").join("out");
    let new_path = nested_dir.join("unfinished.tif");
    {
        let mut w = GeoTiffWriter::create(&new_path, &area, opts).unwrap();
        let tile = vec![7u8; 16 * 16];
        w.write_tile(0, 0, 16, 16, &tile).unwrap();
    }
    assert!(!new_path.exists());
    assert!(list_composat_tmp_files(&nested_dir).is_empty());

    // 2. Dropping an unfinished GeoTiffWriter preserves an existing target file.
    let existing_path = dir.path().join("existing.tif");
    let sentinel = b"original-contents";
    std::fs::write(&existing_path, sentinel).unwrap();
    {
        let _w = GeoTiffWriter::create(&existing_path, &area, opts).unwrap();
    }
    assert_eq!(std::fs::read(&existing_path).unwrap(), sentinel);
    assert!(list_composat_tmp_files(dir.path()).is_empty());

    // 3. Failing CogWriter::finish_owned preserves existing target file and leaves no temp file.
    let cog_opts = CogOptions {
        tile_width: 16,
        tile_height: 16,
        compression: Compression::Deflate,
        format: PixelFormat::Gray8 { nodata: 0 },
        ..CogOptions::default()
    };
    let cog = CogWriter::create(&existing_path, &area, cog_opts).unwrap();
    assert!(cog.finish_owned().is_err());
    assert_eq!(std::fs::read(&existing_path).unwrap(), sentinel);
    assert!(list_composat_tmp_files(dir.path()).is_empty());

    // 4. Finished GeoTiffWriter atomically replaces existing file with a valid TIFF.
    let mut w = GeoTiffWriter::create(&existing_path, &area, opts).unwrap();
    let tile = vec![123u8; 16 * 16];
    w.write_tile(0, 0, 16, 16, &tile).unwrap();
    w.finish_owned().unwrap();
    assert!(list_composat_tmp_files(dir.path()).is_empty());
    let mut decoder = Decoder::new(File::open(&existing_path).unwrap()).unwrap();
    assert_eq!(decoder.dimensions().unwrap(), (16, 16));
    match decoder.read_image().unwrap() {
        DecodingResult::U8(px) => assert_eq!(px, tile),
        other => panic!("unexpected decoded result: {other:?}"),
    }
}
