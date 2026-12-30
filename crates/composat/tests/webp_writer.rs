mod common;

use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use common::geotiff::{make_pattern_bytes, write_blocks};
use common::hsd::write_synth_ir_centered_bz2;
use common::tiff::decode_u8_tiff;
use common::util::list_composat_tmp_files;
use composat::writer::{ImageWriter, WebpOptions, WebpWriter, MAX_WEBP_DIMENSION};
use composat::{AreaDefinition, OutputFormat, PixelFormat, RenderOptions, Scene, TiffLayout};
use image_webp::WebPDecoder;
use tempfile::TempDir;

fn decode_webp(path: &Path) -> ((u32, u32), bool, Vec<u8>) {
    let mut decoder = WebPDecoder::new(BufReader::new(File::open(path).unwrap())).unwrap();
    let (dims, has_alpha) = (decoder.dimensions(), decoder.has_alpha());
    let mut buf = vec![0u8; decoder.output_buffer_size().unwrap()];
    decoder.read_image(&mut buf).unwrap();
    (dims, has_alpha, buf)
}

#[test]
fn test_webp_writer_roundtrip_tiled_and_stripped_out_of_order() {
    let dir = TempDir::new().unwrap();
    let (w, h) = (23usize, 19usize);
    for (name, format, expect_alpha, layout) in [
        ("tiled_rgba.webp", PixelFormat::Rgba8, true, TiffLayout::Tiled { tile_width: 8, tile_height: 7 }),
        ("tiled_rgb.webp", PixelFormat::Rgb8 { nodata: 0 }, false, TiffLayout::Tiled { tile_width: 8, tile_height: 7 }),
        ("stripped_rgba.webp", PixelFormat::Rgba8, true, TiffLayout::Stripped { rows_per_strip: 5 }),
        ("stripped_rgb.webp", PixelFormat::Rgb8 { nodata: 0 }, false, TiffLayout::Stripped { rows_per_strip: 5 }),
    ] {
        let data = make_pattern_bytes(w, h, format.bytes_per_pixel());
        let path = dir.path().join(name);
        let mut writer = WebpWriter::create(&path, w, h, WebpOptions { layout, format }).unwrap();
        write_blocks(&mut writer, w, h, format.bytes_per_pixel(), layout, &data, true);
        writer.finish_owned().unwrap();

        let (dims, has_alpha, decoded) = decode_webp(&path);
        assert_eq!((dims, has_alpha, decoded), ((w as u32, h as u32), expect_alpha, data), "{name}");
        assert!(list_composat_tmp_files(dir.path()).is_empty());
    }
}

#[test]
fn test_webp_writer_validation_and_atomic_cleanup() {
    let dir = TempDir::new().unwrap();
    for (name, w, h, opts, substr) in [
        ("gray.webp", 8, 8, WebpOptions { format: PixelFormat::Gray8 { nodata: 0 }, ..Default::default() }, None),
        ("f32.webp", 8, 8, WebpOptions { format: PixelFormat::Float32, ..Default::default() }, None),
        ("wide.webp", MAX_WEBP_DIMENSION + 1, 16, WebpOptions::default(), Some("16383")),
        ("tall.webp", 16, MAX_WEBP_DIMENSION + 1, WebpOptions::default(), Some("16383")),
        ("zero_w.webp", 0, 8, WebpOptions::default(), None),
        ("zero_h.webp", 8, 0, WebpOptions::default(), None),
        ("zero_tile.webp", 8, 8, WebpOptions { layout: TiffLayout::Tiled { tile_width: 0, tile_height: 4 }, format: PixelFormat::Rgba8 }, None),
        ("zero_strip.webp", 8, 8, WebpOptions { layout: TiffLayout::Stripped { rows_per_strip: 0 }, format: PixelFormat::Rgba8 }, None),
    ] {
        let err = WebpWriter::create(dir.path().join(name), w, h, opts).err().expect(name);
        if let Some(sub) = substr { assert!(err.to_string().contains(sub), "{name}: {err}"); }
    }

    let val_path = dir.path().join("val.webp");
    let mut writer = WebpWriter::create(&val_path, 8, 6, WebpOptions { layout: TiffLayout::Tiled { tile_width: 4, tile_height: 4 }, format: PixelFormat::Rgb8 { nodata: 0 } }).unwrap();
    for (tx, ty, tw, th, len) in [(2, 0, 4, 4, 48), (0, 2, 4, 2, 24), (0, 0, 3, 4, 36), (0, 0, 4, 3, 36), (0, 0, 4, 4, 47)] {
        assert!(writer.write_tile(tx, ty, tw, th, &vec![0u8; len]).is_err());
    }
    writer.write_tile(0, 0, 4, 4, &vec![9u8; 48]).unwrap();
    assert!(writer.write_tile(0, 0, 4, 4, &vec![9u8; 48]).is_err());
    assert!(writer.finish_owned().is_err());
    assert!(!val_path.exists() && list_composat_tmp_files(dir.path()).is_empty());

    let existing = dir.path().join("existing.webp");
    let sentinel = b"keep-me-intact";
    std::fs::write(&existing, sentinel).unwrap();
    {
        let mut w = WebpWriter::create(&existing, 8, 8, WebpOptions { layout: TiffLayout::Stripped { rows_per_strip: 4 }, format: PixelFormat::Rgba8 }).unwrap();
        w.write_tile(0, 0, 8, 4, &vec![42u8; 128]).unwrap();
    }
    assert_eq!(std::fs::read(&existing).unwrap(), sentinel);
    assert!(list_composat_tmp_files(dir.path()).is_empty());
}

#[test]
fn test_scene_webp_render_parity_and_validation() {
    let dir = TempDir::new().unwrap();
    let (w, h) = (64u16, 48u16);
    let pixels: Vec<u16> = (0..h).flat_map(|y| (0..w).map(move |x| 500 + ((x * 19 + y * 37) % 1800))).collect();
    write_synth_ir_centered_bz2(dir.path(), "HS_H09_20261225_0220_B13_FLDK_R20_S0110.DAT.bz2", 13, 10.4, w, h, &pixels);
    let out_dir = dir.path().join("out");
    std::fs::create_dir_all(&out_dir).unwrap();
    let scene = Scene::from_hsd_dir(dir.path()).unwrap();

    for (label, format, expect_alpha) in [("rgba8", PixelFormat::Rgba8, true), ("rgb8", PixelFormat::Rgb8 { nodata: 0 }, false)] {
        let opts = RenderOptions { layout: TiffLayout::Tiled { tile_width: 16, tile_height: 16 }, format: format.into(), threads: 4, ..RenderOptions::default() };
        let (tif_out, webp_out) = (out_dir.join(format!("b13_{label}.tif")), out_dir.join(format!("b13_{label}.webp")));
        let (r_tif, r_webp) = (scene.render("B13", &tif_out, &opts).unwrap(), scene.render("B13", &webp_out, &opts).unwrap());
        assert_eq!((r_tif.output_format, r_webp.output_format), (OutputFormat::GeoTiff, OutputFormat::Webp));
        assert!(!r_webp.is_bigtiff && r_webp.overview_count == 0 && (r_webp.width, r_webp.height) == (w as usize, h as usize));
        let (dims, has_alpha, webp_px) = decode_webp(&webp_out);
        assert_eq!((dims, has_alpha, webp_px), ((w as u32, h as u32), expect_alpha, decode_u8_tiff(&tif_out)));
    }

    let custom_out = out_dir.join("b13.dat");
    let r_exp = scene.render("B13", &custom_out, &RenderOptions {
        output_format: Some(OutputFormat::Webp),
        format: PixelFormat::Rgb8 { nodata: 0 }.into(),
        target_area: Some(AreaDefinition::from_lonlat_bbox("crop", "EPSG:4326", [139.0, -1.0, 142.0, 1.0], 20, 16).unwrap()),
        ..RenderOptions::default()
    }).unwrap();
    assert_eq!(r_exp.output_format, OutputFormat::Webp);
    let (exp_dims, exp_alpha, _) = decode_webp(&custom_out);
    assert_eq!((exp_dims, exp_alpha), ((20, 16), false));

    let huge = AreaDefinition::from_lonlat_bbox("huge", "EPSG:4326", [139.0, -1.0, 142.0, 1.0], MAX_WEBP_DIMENSION + 1, 16).unwrap();
    for (name, opts, substr) in [
        ("bad_gray.webp", RenderOptions { output_format: Some(OutputFormat::Webp), format: PixelFormat::Gray8 { nodata: 0 }.into(), ..Default::default() }, None),
        ("bad_f32.webp", RenderOptions { output_format: Some(OutputFormat::Webp), format: PixelFormat::Float32.into(), ..Default::default() }, None),
        ("bad_cog.webp", RenderOptions { output_format: Some(OutputFormat::Webp), cog: true, ..Default::default() }, None),
        ("bad_huge.webp", RenderOptions { output_format: Some(OutputFormat::Webp), target_area: Some(huge), ..Default::default() }, Some("16383")),
    ] {
        let err = scene.validate("B13", &opts).err().expect(name);
        if let Some(sub) = substr { assert!(err.to_string().contains(sub), "{name}: {err}"); }
        let p = out_dir.join(name);
        assert!(scene.render("B13", &p, &opts).is_err() && !p.exists(), "{name}");
    }
}
