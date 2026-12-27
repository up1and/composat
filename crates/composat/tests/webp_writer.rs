use std::fs::File;
use std::io::{BufReader, Write};
use std::path::Path;

use bzip2::write::BzEncoder;
use bzip2::Compression as BzCompression;
use composat::reader::hsd::header::{
    BLOCK1_LEN, BLOCK2_LEN, BLOCK3_LEN, BLOCK4_LEN, BLOCK5_LEN, BLOCK6_LEN, BLOCK7_LEN,
};
use composat::writer::{ImageWriter, WebpOptions, WebpWriter, MAX_WEBP_DIMENSION};
use composat::{
    AreaDefinition, BandStoreMode, OutputFormat, PixelFormat, RenderOptions, Scene, TiffLayout,
};
use image_webp::WebPDecoder;
use tempfile::TempDir;
use tiff::decoder::{Decoder as TiffDecoder, DecodingResult};

fn push_ascii(buf: &mut Vec<u8>, s: &str, len: usize) {
    let bytes = s.as_bytes();
    let take = bytes.len().min(len);
    buf.extend_from_slice(&bytes[..take]);
    buf.resize(buf.len() + (len - take), b' ');
}

fn write_synth_ir_bz2(
    dir: &Path,
    name: &str,
    band_number: u16,
    wavelength_um: f64,
    width: u16,
    height: u16,
    pixels: &[u16],
) {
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
    raw.extend_from_slice(&((width as f32) / 2.0 + 0.5).to_le_bytes());
    raw.extend_from_slice(&((height as f32) / 2.0 + 0.5).to_le_bytes());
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
    raw.extend_from_slice(&0.01f64.to_le_bytes());
    raw.extend_from_slice(&2.0f64.to_le_bytes());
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

fn make_pattern(w: usize, h: usize, spp: usize) -> Vec<u8> {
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

fn decode_webp(path: &Path) -> ((u32, u32), bool, Vec<u8>) {
    let file = File::open(path).unwrap();
    let mut decoder = WebPDecoder::new(BufReader::new(file)).unwrap();
    let dims = decoder.dimensions();
    let has_alpha = decoder.has_alpha();
    let mut buf = vec![0u8; decoder.output_buffer_size().unwrap()];
    decoder.read_image(&mut buf).unwrap();
    (dims, has_alpha, buf)
}

fn decode_tiff_u8(path: &Path) -> Vec<u8> {
    let file = File::open(path).unwrap();
    let mut decoder = TiffDecoder::new(file).unwrap();
    match decoder.read_image().unwrap() {
        DecodingResult::U8(v) => v,
        other => panic!("expected U8 TIFF, got {other:?}"),
    }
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
fn test_webp_writer_roundtrip_tiled_and_stripped_out_of_order() {
    let dir = TempDir::new().unwrap();
    let w = 23usize;
    let h = 19usize;

    for (name, format, expect_alpha, layout) in [
        (
            "tiled_rgba.webp",
            PixelFormat::Rgba8,
            true,
            TiffLayout::Tiled {
                tile_width: 8,
                tile_height: 7,
            },
        ),
        (
            "tiled_rgb.webp",
            PixelFormat::Rgb8 { nodata: 0 },
            false,
            TiffLayout::Tiled {
                tile_width: 8,
                tile_height: 7,
            },
        ),
        (
            "stripped_rgba.webp",
            PixelFormat::Rgba8,
            true,
            TiffLayout::Stripped { rows_per_strip: 5 },
        ),
        (
            "stripped_rgb.webp",
            PixelFormat::Rgb8 { nodata: 0 },
            false,
            TiffLayout::Stripped { rows_per_strip: 5 },
        ),
    ] {
        let spp = format.bytes_per_pixel();
        let data = make_pattern(w, h, spp);
        let path = dir.path().join(name);
        let mut writer = WebpWriter::create(&path, w, h, WebpOptions { layout, format }).unwrap();

        match layout {
            TiffLayout::Tiled {
                tile_width,
                tile_height,
            } => {
                let tiles_x = w.div_ceil(tile_width);
                let tiles_y = h.div_ceil(tile_height);
                // Reverse order to verify out-of-order tile placement.
                for ty in (0..tiles_y).rev() {
                    for tx in (0..tiles_x).rev() {
                        let x0 = tx * tile_width;
                        let y0 = ty * tile_height;
                        let tw = (w - x0).min(tile_width);
                        let th = (h - y0).min(tile_height);
                        let mut tile = vec![0u8; tw * th * spp];
                        for r in 0..th {
                            let s0 = ((y0 + r) * w + x0) * spp;
                            let d0 = r * tw * spp;
                            tile[d0..d0 + tw * spp].copy_from_slice(&data[s0..s0 + tw * spp]);
                        }
                        writer.write_tile(tx, ty, tw, th, &tile).unwrap();
                    }
                }
            }
            TiffLayout::Stripped { rows_per_strip } => {
                for ty in [2usize, 0, 3, 1] {
                    let y0 = ty * rows_per_strip;
                    let sh = (h - y0).min(rows_per_strip);
                    let s0 = y0 * w * spp;
                    let s1 = s0 + sh * w * spp;
                    writer.write_tile(0, ty, w, sh, &data[s0..s1]).unwrap();
                }
            }
        }
        writer.finish_owned().unwrap();

        let (dims, has_alpha, decoded) = decode_webp(&path);
        assert_eq!(dims, (w as u32, h as u32), "{name}");
        assert_eq!(has_alpha, expect_alpha, "{name}");
        assert_eq!(decoded, data, "{name}");
        assert!(list_composat_tmp_files(dir.path()).is_empty());
    }
}

#[test]
fn test_webp_writer_validation_and_atomic_cleanup() {
    let dir = TempDir::new().unwrap();

    // Unsupported formats.
    assert!(WebpWriter::create(
        dir.path().join("gray.webp"),
        8,
        8,
        WebpOptions {
            format: PixelFormat::Gray8 { nodata: 0 },
            ..WebpOptions::default()
        },
    )
    .is_err());
    assert!(WebpWriter::create(
        dir.path().join("f32.webp"),
        8,
        8,
        WebpOptions {
            format: PixelFormat::Float32,
            ..WebpOptions::default()
        },
    )
    .is_err());

    // Dimension limits.
    let err_w = WebpWriter::create(
        dir.path().join("wide.webp"),
        MAX_WEBP_DIMENSION + 1,
        16,
        WebpOptions::default(),
    )
    .err()
    .unwrap();
    assert!(err_w.to_string().contains("16383"));
    let err_h = WebpWriter::create(
        dir.path().join("tall.webp"),
        16,
        MAX_WEBP_DIMENSION + 1,
        WebpOptions::default(),
    )
    .err()
    .unwrap();
    assert!(err_h.to_string().contains("16383"));
    assert!(WebpWriter::create(dir.path().join("zero_w.webp"), 0, 8, WebpOptions::default()).is_err());
    assert!(WebpWriter::create(dir.path().join("zero_h.webp"), 8, 0, WebpOptions::default()).is_err());
    assert!(WebpWriter::create(
        dir.path().join("zero_tile.webp"),
        8,
        8,
        WebpOptions {
            layout: TiffLayout::Tiled {
                tile_width: 0,
                tile_height: 4,
            },
            format: PixelFormat::Rgba8,
        },
    )
    .is_err());
    assert!(WebpWriter::create(
        dir.path().join("zero_strip.webp"),
        8,
        8,
        WebpOptions {
            layout: TiffLayout::Stripped { rows_per_strip: 0 },
            format: PixelFormat::Rgba8,
        },
    )
    .is_err());

    // Block validation and incomplete finish().
    let val_path = dir.path().join("val.webp");
    let mut writer = WebpWriter::create(
        &val_path,
        8,
        6,
        WebpOptions {
            layout: TiffLayout::Tiled {
                tile_width: 4,
                tile_height: 4,
            },
            format: PixelFormat::Rgb8 { nodata: 0 },
        },
    )
    .unwrap();
    assert!(writer.write_tile(2, 0, 4, 4, &vec![0u8; 4 * 4 * 3]).is_err()); // tx out of bounds
    assert!(writer.write_tile(0, 2, 4, 2, &vec![0u8; 4 * 2 * 3]).is_err()); // ty out of bounds
    assert!(writer.write_tile(0, 0, 3, 4, &vec![0u8; 3 * 4 * 3]).is_err()); // wrong width
    assert!(writer.write_tile(0, 0, 4, 3, &vec![0u8; 4 * 3 * 3]).is_err()); // wrong height
    assert!(writer.write_tile(0, 0, 4, 4, &vec![0u8; 4 * 4 * 3 - 1]).is_err()); // wrong byte len

    writer.write_tile(0, 0, 4, 4, &vec![9u8; 4 * 4 * 3]).unwrap();
    assert!(writer.write_tile(0, 0, 4, 4, &vec![9u8; 4 * 4 * 3]).is_err()); // duplicate
    assert!(writer.finish_owned().is_err());
    assert!(!val_path.exists());
    assert!(list_composat_tmp_files(dir.path()).is_empty());

    // Dropping an unfinished WebpWriter preserves existing target file and deletes temp file.
    let existing = dir.path().join("existing.webp");
    let sentinel = b"keep-me-intact";
    std::fs::write(&existing, sentinel).unwrap();
    {
        let mut w = WebpWriter::create(
            &existing,
            8,
            8,
            WebpOptions {
                layout: TiffLayout::Stripped { rows_per_strip: 4 },
                format: PixelFormat::Rgba8,
            },
        )
        .unwrap();
        w.write_tile(0, 0, 8, 4, &vec![42u8; 8 * 4 * 4]).unwrap();
    }
    assert_eq!(std::fs::read(&existing).unwrap(), sentinel);
    assert!(list_composat_tmp_files(dir.path()).is_empty());
}

#[test]
fn test_scene_webp_render_parity_streaming_and_validation() {
    let dir = TempDir::new().unwrap();
    let w = 64u16;
    let h = 48u16;
    let mut pixels = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        for x in 0..w {
            pixels.push(500 + ((x * 19 + y * 37) % 1800));
        }
    }
    let hsd_name = "HS_H09_20261225_0220_B13_FLDK_R20_S0110.DAT.bz2";
    write_synth_ir_bz2(dir.path(), hsd_name, 13, 10.4, w, h, &pixels);

    let out_dir = dir.path().join("out");
    std::fs::create_dir_all(&out_dir).unwrap();
    let scene = Scene::from_hsd_dir(dir.path()).unwrap();

    // 1. Multi-threaded tiled WebP matches GeoTIFF pixel-for-pixel for Rgba8 and Rgb8.
    for (label, format, expect_alpha) in [
        ("rgba8", PixelFormat::Rgba8, true),
        ("rgb8", PixelFormat::Rgb8 { nodata: 0 }, false),
    ] {
        let opts = RenderOptions {
            layout: TiffLayout::Tiled {
                tile_width: 16,
                tile_height: 16,
            },
            format: format.into(),
            threads: 4,
            ..RenderOptions::default()
        };
        let tif_out = out_dir.join(format!("b13_{label}.tif"));
        let webp_out = out_dir.join(format!("b13_{label}.webp"));
        let r_tif = scene.render("B13", &tif_out, &opts).unwrap();
        let r_webp = scene.render("B13", &webp_out, &opts).unwrap();
        assert_eq!(r_tif.output_format, OutputFormat::GeoTiff);
        assert_eq!(r_webp.output_format, OutputFormat::Webp);
        assert!(!r_webp.is_bigtiff);
        assert_eq!(r_webp.overview_count, 0);
        assert_eq!((r_webp.width, r_webp.height), (w as usize, h as usize));
        let (dims, has_alpha, webp_px) = decode_webp(&webp_out);
        assert_eq!(dims, (w as u32, h as u32));
        assert_eq!(has_alpha, expect_alpha);
        assert_eq!(webp_px, decode_tiff_u8(&tif_out));
    }

    // 2. Explicit output_format overrides non-.webp extension.
    let custom_out = out_dir.join("b13.dat");
    let explicit_opts = RenderOptions {
        output_format: Some(OutputFormat::Webp),
        format: PixelFormat::Rgb8 { nodata: 0 }.into(),
        target_area: Some(
            AreaDefinition::from_lonlat_bbox(
                "crop",
                "EPSG:4326",
                [139.0, -1.0, 142.0, 1.0],
                20,
                16,
            )
            .unwrap(),
        ),
        ..RenderOptions::default()
    };
    let r_exp = scene.render("B13", &custom_out, &explicit_opts).unwrap();
    assert_eq!(r_exp.output_format, OutputFormat::Webp);
    let (exp_dims, exp_alpha, _) = decode_webp(&custom_out);
    assert_eq!(exp_dims, (20, 16));
    assert!(!exp_alpha);

    // 3. Reject NativeStreaming + WebP in both validate() and render().
    let stream_scene = Scene::from_hsd_dir(dir.path())
        .unwrap()
        .with_band_store(BandStoreMode::NativeStreaming);
    let stream_out = out_dir.join("b13_stream.webp");
    let stream_val_opts = RenderOptions {
        output_format: Some(OutputFormat::Webp),
        layout: TiffLayout::Stripped { rows_per_strip: 16 },
        format: PixelFormat::Rgba8.into(),
        ..RenderOptions::default()
    };
    let stream_render_opts = RenderOptions {
        output_format: None,
        ..stream_val_opts.clone()
    };
    assert!(stream_scene.validate("B13", &stream_val_opts).is_err());
    assert!(stream_scene
        .render("B13", &stream_out, &stream_render_opts)
        .is_err());
    assert!(!stream_out.exists());

    // 4. Reject invalid combinations in both validate() and render().
    let gray_opts = RenderOptions {
        output_format: Some(OutputFormat::Webp),
        format: PixelFormat::Gray8 { nodata: 0 }.into(),
        ..RenderOptions::default()
    };
    assert!(scene.validate("B13", &gray_opts).is_err());
    let gray_path = out_dir.join("bad_gray.webp");
    assert!(scene.render("B13", &gray_path, &gray_opts).is_err());
    assert!(!gray_path.exists());

    let f32_opts = RenderOptions {
        output_format: Some(OutputFormat::Webp),
        format: PixelFormat::Float32.into(),
        ..RenderOptions::default()
    };
    assert!(scene.validate("B13", &f32_opts).is_err());
    let f32_path = out_dir.join("bad_f32.webp");
    assert!(scene.render("B13", &f32_path, &f32_opts).is_err());
    assert!(!f32_path.exists());

    let cog_opts = RenderOptions {
        output_format: Some(OutputFormat::Webp),
        cog: true,
        ..RenderOptions::default()
    };
    assert!(scene.validate("B13", &cog_opts).is_err());
    let cog_path = out_dir.join("bad_cog.webp");
    assert!(scene.render("B13", &cog_path, &cog_opts).is_err());
    assert!(!cog_path.exists());

    // Target area exceeding 16,383 fails in validate() and render() without allocating/writing.
    let huge_area = AreaDefinition::from_lonlat_bbox(
        "huge",
        "EPSG:4326",
        [139.0, -1.0, 142.0, 1.0],
        MAX_WEBP_DIMENSION + 1,
        16,
    )
    .unwrap();
    let huge_opts = RenderOptions {
        output_format: Some(OutputFormat::Webp),
        target_area: Some(huge_area),
        ..RenderOptions::default()
    };
    let huge_err = scene.validate("B13", &huge_opts).err().unwrap();
    assert!(huge_err.to_string().contains("16383"));
    let huge_path = out_dir.join("bad_huge.webp");
    assert!(scene.render("B13", &huge_path, &huge_opts).is_err());
    assert!(!huge_path.exists());
}
