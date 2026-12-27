use std::fs::File;
use std::io::{BufReader, Write};
use std::path::Path;

use bzip2::write::BzEncoder;
use bzip2::Compression as BzCompression;
use composat::reader::hsd::header::{
    BLOCK1_LEN, BLOCK2_LEN, BLOCK3_LEN, BLOCK4_LEN, BLOCK5_LEN, BLOCK6_LEN, BLOCK7_LEN,
};
use composat::writer::{ImageWriter, PngOptions, PngWriter};
use composat::{
    AreaDefinition, BandStoreMode, OutputFormat, PixelFormat, RenderOptions, Scene, TiffLayout,
};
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
            if spp >= 3 {
                out[off + 1] = ((x * 5 + y * 11) % 256) as u8;
                out[off + 2] = ((x * 13 + y * 2) % 256) as u8;
            }
            if spp == 4 {
                out[off + 3] = if (x + y) % 9 == 0 { 0 } else { 255 };
            }
        }
    }
    out
}

fn decode_png(path: &Path) -> (png::OutputInfo, Vec<u8>) {
    let file = File::open(path).unwrap();
    let decoder = png::Decoder::new(BufReader::new(file));
    let mut reader = decoder.read_info().unwrap();
    let mut buf = vec![0u8; reader.output_buffer_size().unwrap()];
    let info = reader.next_frame(&mut buf).unwrap();
    buf.truncate(info.buffer_size());
    (info, buf)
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
fn test_png_writer_roundtrip_formats_and_out_of_order_strips() {
    let dir = TempDir::new().unwrap();
    let w = 23usize;
    let h = 19usize;
    let rows_per_strip = 5usize; // 4 strips: heights 5, 5, 5, 4

    for (name, format, expected_color) in [
        ("rgba8.png", PixelFormat::Rgba8, png::ColorType::Rgba),
        (
            "rgb8.png",
            PixelFormat::Rgb8 { nodata: 0 },
            png::ColorType::Rgb,
        ),
        (
            "gray8.png",
            PixelFormat::Gray8 { nodata: 0 },
            png::ColorType::Grayscale,
        ),
    ] {
        let spp = format.bytes_per_pixel();
        let data = make_pattern(w, h, spp);
        let path = dir.path().join(name);
        let mut writer = PngWriter::create(
            &path,
            w,
            h,
            PngOptions {
                format,
                rows_per_strip,
            },
        )
        .unwrap();

        // Deliver strips out of order: 2, 0, 3, 1.
        for ty in [2usize, 0, 3, 1] {
            let y0 = ty * rows_per_strip;
            let sh = (h - y0).min(rows_per_strip);
            let s0 = y0 * w * spp;
            let s1 = s0 + sh * w * spp;
            writer.write_tile(0, ty, w, sh, &data[s0..s1]).unwrap();
        }
        writer.finish_owned().unwrap();

        let (info, decoded) = decode_png(&path);
        assert_eq!(info.width, w as u32);
        assert_eq!(info.height, h as u32);
        assert_eq!(info.color_type, expected_color);
        assert_eq!(info.bit_depth, png::BitDepth::Eight);
        assert_eq!(decoded, data);
        assert!(list_composat_tmp_files(dir.path()).is_empty());
    }
}

#[test]
fn test_png_writer_validation_and_atomic_cleanup() {
    let dir = TempDir::new().unwrap();

    // Unsupported Float32 / invalid dimensions / zero strip height.
    assert!(PngWriter::create(
        dir.path().join("f32.png"),
        8,
        8,
        PngOptions {
            format: PixelFormat::Float32,
            rows_per_strip: 4,
        },
    )
    .is_err());
    assert!(PngWriter::create(dir.path().join("zero.png"), 0, 8, PngOptions::default()).is_err());
    assert!(PngWriter::create(
        dir.path().join("zero_strip.png"),
        8,
        8,
        PngOptions {
            format: PixelFormat::Rgba8,
            rows_per_strip: 0,
        },
    )
    .is_err());

    // Strip validation errors.
    let mut writer = PngWriter::create(
        dir.path().join("val.png"),
        8,
        6,
        PngOptions {
            format: PixelFormat::Gray8 { nodata: 0 },
            rows_per_strip: 4,
        },
    )
    .unwrap();
    assert!(writer.write_tile(1, 0, 8, 4, &vec![0u8; 32]).is_err()); // tx != 0
    assert!(writer.write_tile(0, 2, 8, 2, &vec![0u8; 16]).is_err()); // ty out of bounds
    assert!(writer.write_tile(0, 0, 7, 4, &vec![0u8; 28]).is_err()); // wrong width
    assert!(writer.write_tile(0, 0, 8, 3, &vec![0u8; 24]).is_err()); // wrong height
    assert!(writer.write_tile(0, 0, 8, 4, &vec![0u8; 31]).is_err()); // wrong byte len

    // Write valid strip 0, reject duplicate strip 0, then fail incomplete finish().
    writer.write_tile(0, 0, 8, 4, &vec![9u8; 32]).unwrap();
    assert!(writer.write_tile(0, 0, 8, 4, &vec![9u8; 32]).is_err());
    assert!(writer.finish_owned().is_err());
    assert!(!dir.path().join("val.png").exists());
    assert!(list_composat_tmp_files(dir.path()).is_empty());

    // Dropping an unfinished PngWriter preserves existing target file and cleans temp file.
    let existing = dir.path().join("existing.png");
    let sentinel = b"keep-me-intact";
    std::fs::write(&existing, sentinel).unwrap();
    {
        let mut w = PngWriter::create(
            &existing,
            8,
            8,
            PngOptions {
                format: PixelFormat::Rgb8 { nodata: 0 },
                rows_per_strip: 4,
            },
        )
        .unwrap();
        w.write_tile(0, 0, 8, 4, &vec![42u8; 8 * 4 * 3]).unwrap();
    }
    assert_eq!(std::fs::read(&existing).unwrap(), sentinel);
    assert!(list_composat_tmp_files(dir.path()).is_empty());
}

#[test]
fn test_scene_png_render_parity_streaming_and_validation() {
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

    // 1. Multi-threaded PNG render with default tiled RenderOptions matches GeoTIFF pixels.
    let tif_opts = RenderOptions {
        layout: TiffLayout::Tiled {
            tile_width: 16,
            tile_height: 16,
        },
        format: PixelFormat::Rgba8.into(),
        threads: 4,
        ..RenderOptions::default()
    };
    let tif_out = out_dir.join("b13.tif");
    let png_out = out_dir.join("b13.png");
    let r_tif = scene.render("B13", &tif_out, &tif_opts).unwrap();
    let r_png = scene.render("B13", &png_out, &tif_opts).unwrap();
    assert_eq!(r_tif.output_format, OutputFormat::GeoTiff);
    assert_eq!(r_png.output_format, OutputFormat::Png);
    assert!(!r_png.is_bigtiff);
    assert_eq!(r_png.overview_count, 0);
    assert_eq!((r_png.width, r_png.height), (w as usize, h as usize));
    let (info, png_px) = decode_png(&png_out);
    assert_eq!(info.width, w as u32);
    assert_eq!(info.height, h as u32);
    assert_eq!(info.color_type, png::ColorType::Rgba);
    assert_eq!(png_px, decode_tiff_u8(&tif_out));

    // 2. Explicit output_format overrides non-.png extension.
    let custom_out = out_dir.join("b13.dat");
    let explicit_opts = RenderOptions {
        output_format: Some(OutputFormat::Png),
        format: PixelFormat::Gray8 { nodata: 0 }.into(),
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
    assert_eq!(r_exp.output_format, OutputFormat::Png);
    let (exp_info, _) = decode_png(&custom_out);
    assert_eq!((exp_info.width, exp_info.height), (20, 16));
    assert_eq!(exp_info.color_type, png::ColorType::Grayscale);

    // 3. NativeStreaming + PNG works even with default tiled RenderOptions.
    let stream_scene = Scene::from_hsd_dir(dir.path())
        .unwrap()
        .with_band_store(BandStoreMode::NativeStreaming);
    let stream_out = out_dir.join("b13_stream.png");
    let r_stream = stream_scene
        .render(
            "B13",
            &stream_out,
            &RenderOptions {
                format: PixelFormat::Rgb8 { nodata: 0 }.into(),
                ..RenderOptions::default()
            },
        )
        .unwrap();
    assert!(r_stream.used_native_streaming);
    assert_eq!(r_stream.output_format, OutputFormat::Png);
    let (stream_info, _) = decode_png(&stream_out);
    assert_eq!((stream_info.width, stream_info.height), (w as u32, h as u32));
    assert_eq!(stream_info.color_type, png::ColorType::Rgb);

    // 4. Reject invalid combinations via validate and render without creating output files.
    let f32_png_opts = RenderOptions {
        output_format: Some(OutputFormat::Png),
        format: PixelFormat::Float32.into(),
        ..RenderOptions::default()
    };
    assert!(scene.validate("B13", &f32_png_opts).is_err());
    let f32_path = out_dir.join("bad_f32.png");
    assert!(scene.render("B13", &f32_path, &f32_png_opts).is_err());
    assert!(!f32_path.exists());

    let cog_png_opts = RenderOptions {
        output_format: Some(OutputFormat::Png),
        cog: true,
        ..RenderOptions::default()
    };
    assert!(scene.validate("B13", &cog_png_opts).is_err());
    let cog_path = out_dir.join("bad_cog.png");
    assert!(scene.render("B13", &cog_path, &cog_png_opts).is_err());
    assert!(!cog_path.exists());

    let unknown_ext = out_dir.join("bad.unknown");
    assert!(scene
        .render("B13", &unknown_ext, &RenderOptions::default())
        .is_err());
    assert!(!unknown_ext.exists());
}
