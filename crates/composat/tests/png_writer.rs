mod common;

use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use common::geotiff::{make_pattern_bytes, write_blocks};
use common::hsd::write_synth_ir_centered_bz2;
use common::tiff::decode_u8_tiff;
use common::util::list_composat_tmp_files;
use composat::writer::{ImageWriter, PngOptions, PngWriter};
use composat::{AreaDefinition, OutputFormat, PixelFormat, RenderOptions, Scene, TiffLayout};
use tempfile::TempDir;

fn decode_png(path: &Path) -> (png::OutputInfo, Vec<u8>) {
    let mut reader = png::Decoder::new(BufReader::new(File::open(path).unwrap())).read_info().unwrap();
    let mut buf = vec![0u8; reader.output_buffer_size().unwrap()];
    let info = reader.next_frame(&mut buf).unwrap();
    buf.truncate(info.buffer_size());
    (info, buf)
}

#[test]
fn test_png_writer_roundtrip_formats_and_out_of_order_strips() {
    let dir = TempDir::new().unwrap();
    let (w, h, rows_per_strip) = (23usize, 19usize, 5usize);
    for (name, format, expected_color) in [
        ("rgba8.png", PixelFormat::Rgba8, png::ColorType::Rgba),
        ("rgb8.png", PixelFormat::Rgb8 { nodata: 0 }, png::ColorType::Rgb),
        ("gray8.png", PixelFormat::Gray8 { nodata: 0 }, png::ColorType::Grayscale),
    ] {
        let spp = format.bytes_per_pixel();
        let data = make_pattern_bytes(w, h, spp);
        let path = dir.path().join(name);
        let mut writer = PngWriter::create(&path, w, h, PngOptions { format, rows_per_strip }).unwrap();
        write_blocks(&mut writer, w, h, spp, TiffLayout::Stripped { rows_per_strip }, &data, true);
        writer.finish_owned().unwrap();

        let (info, decoded) = decode_png(&path);
        assert_eq!((info.width, info.height, info.color_type, info.bit_depth), (w as u32, h as u32, expected_color, png::BitDepth::Eight));
        assert_eq!(decoded, data);
        assert!(list_composat_tmp_files(dir.path()).is_empty());
    }
}

#[test]
fn test_png_writer_validation_and_atomic_cleanup() {
    let dir = TempDir::new().unwrap();
    for (name, w, h, opts) in [
        ("f32.png", 8, 8, PngOptions { format: PixelFormat::Float32, rows_per_strip: 4 }),
        ("zero.png", 0, 8, PngOptions::default()),
        ("zero_strip.png", 8, 8, PngOptions { format: PixelFormat::Rgba8, rows_per_strip: 0 }),
    ] {
        assert!(PngWriter::create(dir.path().join(name), w, h, opts).is_err(), "{name}");
    }

    let mut writer = PngWriter::create(dir.path().join("val.png"), 8, 6, PngOptions { format: PixelFormat::Gray8 { nodata: 0 }, rows_per_strip: 4 }).unwrap();
    for (tx, ty, tw, th, len) in [(1, 0, 8, 4, 32), (0, 2, 8, 2, 16), (0, 0, 7, 4, 28), (0, 0, 8, 3, 24), (0, 0, 8, 4, 31)] {
        assert!(writer.write_tile(tx, ty, tw, th, &vec![0u8; len]).is_err());
    }
    writer.write_tile(0, 0, 8, 4, &vec![9u8; 32]).unwrap();
    assert!(writer.write_tile(0, 0, 8, 4, &vec![9u8; 32]).is_err());
    assert!(writer.finish_owned().is_err());
    assert!(!dir.path().join("val.png").exists() && list_composat_tmp_files(dir.path()).is_empty());

    let existing = dir.path().join("existing.png");
    let sentinel = b"keep-me-intact";
    std::fs::write(&existing, sentinel).unwrap();
    {
        let mut w = PngWriter::create(&existing, 8, 8, PngOptions { format: PixelFormat::Rgb8 { nodata: 0 }, rows_per_strip: 4 }).unwrap();
        w.write_tile(0, 0, 8, 4, &vec![42u8; 96]).unwrap();
    }
    assert_eq!(std::fs::read(&existing).unwrap(), sentinel);
    assert!(list_composat_tmp_files(dir.path()).is_empty());
}

#[test]
fn test_scene_png_render_parity_and_validation() {
    let dir = TempDir::new().unwrap();
    let (w, h) = (64u16, 48u16);
    let pixels: Vec<u16> = (0..h).flat_map(|y| (0..w).map(move |x| 500 + ((x * 19 + y * 37) % 1800))).collect();
    write_synth_ir_centered_bz2(dir.path(), "HS_H09_20261225_0220_B13_FLDK_R20_S0110.DAT.bz2", 13, 10.4, w, h, &pixels);
    let out_dir = dir.path().join("out");
    std::fs::create_dir_all(&out_dir).unwrap();
    let scene = Scene::from_hsd_dir(dir.path()).unwrap();

    // Tiled RenderOptions adapt to stripped PNG and match GeoTIFF pixel-for-pixel.
    let tif_opts = RenderOptions { layout: TiffLayout::Tiled { tile_width: 16, tile_height: 16 }, format: PixelFormat::Rgba8.into(), threads: 4, ..Default::default() };
    let (tif_out, png_out) = (out_dir.join("b13.tif"), out_dir.join("b13.png"));
    let (r_tif, r_png) = (scene.render("B13", &tif_out, &tif_opts).unwrap(), scene.render("B13", &png_out, &tif_opts).unwrap());
    assert_eq!((r_tif.output_format, r_png.output_format), (OutputFormat::GeoTiff, OutputFormat::Png));
    assert!(!r_png.is_bigtiff && r_png.overview_count == 0 && (r_png.width, r_png.height) == (w as usize, h as usize));
    let (info, png_px) = decode_png(&png_out);
    assert_eq!((info.width, info.height, info.color_type), (w as u32, h as u32, png::ColorType::Rgba));
    assert_eq!(png_px, decode_u8_tiff(&tif_out));

    let custom_out = out_dir.join("b13.dat");
    let r_exp = scene.render("B13", &custom_out, &RenderOptions {
        output_format: Some(OutputFormat::Png),
        format: PixelFormat::Gray8 { nodata: 0 }.into(),
        target_area: Some(AreaDefinition::from_lonlat_bbox("crop", "EPSG:4326", [139.0, -1.0, 142.0, 1.0], 20, 16).unwrap()),
        ..Default::default()
    }).unwrap();
    assert_eq!(r_exp.output_format, OutputFormat::Png);
    let (exp_info, _) = decode_png(&custom_out);
    assert_eq!((exp_info.width, exp_info.height, exp_info.color_type), (20, 16, png::ColorType::Grayscale));

    let rgb_out = out_dir.join("b13_rgb.png");
    let r_rgb = scene.render("B13", &rgb_out, &RenderOptions { format: PixelFormat::Rgb8 { nodata: 0 }.into(), ..Default::default() }).unwrap();
    assert_eq!(r_rgb.output_format, OutputFormat::Png);
    let (rgb_info, _) = decode_png(&rgb_out);
    assert_eq!((rgb_info.width, rgb_info.height, rgb_info.color_type), (w as u32, h as u32, png::ColorType::Rgb));

    for (name, opts) in [
        ("bad_f32.png", RenderOptions { output_format: Some(OutputFormat::Png), format: PixelFormat::Float32.into(), ..Default::default() }),
        ("bad_cog.png", RenderOptions { output_format: Some(OutputFormat::Png), cog: true, ..Default::default() }),
    ] {
        assert!(scene.validate("B13", &opts).is_err(), "{name}");
        let p = out_dir.join(name);
        assert!(scene.render("B13", &p, &opts).is_err() && !p.exists(), "{name}");
    }
    let unknown_ext = out_dir.join("bad.unknown");
    assert!(scene.render("B13", &unknown_ext, &Default::default()).is_err() && !unknown_ext.exists());
}
