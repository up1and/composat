use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::Arc;

use bzip2::write::BzEncoder;
use bzip2::Compression as BzCompression;
use satrs_core::reader::hsd::header::{
    BLOCK1_LEN, BLOCK2_LEN, BLOCK3_LEN, BLOCK4_LEN, BLOCK5_LEN, BLOCK6_LEN, BLOCK7_LEN,
};
use satrs_core::{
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
    let spp = options.format.samples_per_pixel();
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
                    let mut tile = vec![0u8; bw * bh * spp];
                    for r in 0..bh {
                        let s0 = ((y + r) * w + x) * spp;
                        let d0 = r * bw * spp;
                        tile[d0..d0 + bw * spp].copy_from_slice(&data[s0..s0 + bw * spp]);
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
                let s0 = y * w * spp;
                let len = bh * w * spp;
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
    let proj_info = satrs_core::reader::hsd::ProjectionInfo {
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
