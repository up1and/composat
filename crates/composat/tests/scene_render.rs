mod common;

use std::fs::File;

use composat::{
    AreaDefinition, BandStoreMode, Compression, PixelFormat, RenderOptions, Scene,
    TiffLayout,
};
use tempfile::TempDir;
use tiff::decoder::{Decoder, DecodingResult};

use common::cog::{assert_valid_cog_structure};
use common::hsd::{write_synth_ir_bz2, write_synth_ir_seg_bz2};
use common::tiff::{decode_u8_tiff};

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
        format: PixelFormat::Float32.into(),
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
                format: PixelFormat::Float32.into(),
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
                format: PixelFormat::Gray8 { nodata: 0 }.into(),
                threads: 2,
                ..Default::default()
            },
        )
        .unwrap();
    let gray = decode_u8_tiff(&gray_out);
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
                    format: fmt.into(),
                    ..Default::default()
                },
            )
            .expect_err("multi-band composite must reject single-band format");
        assert!(matches!(err, composat::ComposatError::Recipe(_)));
        assert!(!bad_out.exists(), "output file must not be created on error");
    }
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
        format: PixelFormat::Rgba8.into(),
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

    let full_rgba = decode_u8_tiff(&full_out);
    let partial_rgba = decode_u8_tiff(&partial_out);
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
    let gap_rgba = decode_u8_tiff(&gap_out);
    let opaque_count = gap_rgba.chunks_exact(4).filter(|px| px[3] == 255).count();
    let transparent_count = gap_rgba.chunks_exact(4).filter(|px| px[3] == 0).count();
    assert!(opaque_count > 0 && transparent_count > 0);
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
        format: PixelFormat::Rgba8.into(),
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
    assert_eq!(decode_u8_tiff(&cog_out), decode_u8_tiff(&regular_out));
}

#[test]
fn test_scene_render_pixel_format_auto() {
    use composat::{OutputFormat, PixelFormatMode};

    let tmp = TempDir::new().unwrap();
    let hsd_dir = tmp.path().join("hsd");
    std::fs::create_dir_all(&hsd_dir).unwrap();
    let out_dir = tmp.path().join("out");
    std::fs::create_dir_all(&out_dir).unwrap();

    let w = 32u16;
    let h = 32u16;
    let mut pixels = vec![1000u16; (w as usize) * (h as usize)];
    pixels[0] = 65534; // Space Mask
    write_synth_ir_bz2(&hsd_dir, "B07.DAT.bz2", 7, 3.885, w, h, &pixels);
    write_synth_ir_bz2(&hsd_dir, "B11.DAT.bz2", 11, 8.593, w, h, &pixels);
    write_synth_ir_bz2(&hsd_dir, "B13.DAT.bz2", 13, 10.407, w, h, &pixels);
    write_synth_ir_bz2(&hsd_dir, "B15.DAT.bz2", 15, 12.381, w, h, &pixels);

    let scene = Scene::from_hsd_dir(&hsd_dir).unwrap();
    let default_opts = RenderOptions::default();

    // Uncolored single-band -> Gray8 for GeoTIFF, PNG, and NetCDF.
    let tif_r = scene.render("B13", out_dir.join("b13.tif"), &default_opts).unwrap();
    assert_eq!(tif_r.pixel_format, PixelFormat::Gray8 { nodata: 0 });
    assert_eq!(decode_u8_tiff(&tif_r.output_path).len(), (w as usize) * (h as usize));

    let nodata_r = scene
        .render(
            "B13",
            out_dir.join("b13_nd7.tif"),
            &RenderOptions {
                format: PixelFormatMode::Auto { nodata: 7 },
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(nodata_r.pixel_format, PixelFormat::Gray8 { nodata: 7 });
    assert_eq!(decode_u8_tiff(&nodata_r.output_path)[0], 7);

    let png_r = scene.render("B13", out_dir.join("b13.png"), &default_opts).unwrap();
    assert_eq!(png_r.output_format, OutputFormat::Png);
    assert_eq!(png_r.pixel_format, PixelFormat::Gray8 { nodata: 0 });

    let nc_r = scene.render("B13", out_dir.join("b13.nc"), &default_opts).unwrap();
    assert_eq!(nc_r.output_format, OutputFormat::NetCdf);
    assert_eq!(nc_r.pixel_format, PixelFormat::Gray8 { nodata: 0 });

    // Single-band with colormap enhancement -> Rgba8.
    let col_r = scene
        .render(
            "B13",
            out_dir.join("b13_color.tif"),
            &RenderOptions {
                enhancement: Some("ir_clouds_spectral".to_string()),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(col_r.pixel_format, PixelFormat::Rgba8);
    assert_eq!(decode_u8_tiff(&col_r.output_path).len(), (w as usize) * (h as usize) * 4);

    // Single-band to WebP falls back from Gray8 to Rgba8.
    let webp_r = scene.render("B13", out_dir.join("b13.webp"), &default_opts).unwrap();
    assert_eq!(webp_r.output_format, OutputFormat::Webp);
    assert_eq!(webp_r.pixel_format, PixelFormat::Rgba8);

    // Multi-band RGB composite -> Rgba8.
    let dust_r = scene.render("dust", out_dir.join("dust.tif"), &default_opts).unwrap();
    assert_eq!(dust_r.pixel_format, PixelFormat::Rgba8);
}

#[test]
fn test_scene_native_resolution() {
    use common::hsd::write_synth_vnir_bz2;

    let tmp = TempDir::new().unwrap();
    let hsd_dir = tmp.path().join("hsd");
    std::fs::create_dir_all(&hsd_dir).unwrap();

    let pixels_2k = vec![1000u16; 16 * 16];
    let pixels_500 = vec![20u16; 16 * 16];
    write_synth_ir_bz2(&hsd_dir, "B07.DAT.bz2", 7, 3.885, 16, 16, &pixels_2k);
    write_synth_ir_bz2(&hsd_dir, "B11.DAT.bz2", 11, 8.593, 16, 16, &pixels_2k);
    write_synth_ir_bz2(&hsd_dir, "B13.DAT.bz2", 13, 10.407, 16, 16, &pixels_2k);
    write_synth_ir_bz2(&hsd_dir, "B15.DAT.bz2", 15, 12.381, 16, 16, &pixels_2k);

    let ir_only = Scene::from_hsd_dir(&hsd_dir).unwrap();
    assert_eq!(ir_only.native_resolution("B13").unwrap(), 2000);
    assert_eq!(ir_only.native_resolution("ir_105").unwrap(), 2000);
    assert_eq!(ir_only.native_resolution("dust").unwrap(), 2000);
    assert!(ir_only.native_resolution("no_such_comp").is_err());
    // Missing required bands must fail instead of falling back to 2000.
    assert!(ir_only.native_resolution("true_color").is_err());

    // Add VNIR bands (including 500 m B03) and a custom explicit override recipe.
    write_synth_vnir_bz2(&hsd_dir, "B01.DAT.bz2", 1, 0.4706, 16, 16, 40_932_550, 8.5, &pixels_500);
    write_synth_vnir_bz2(&hsd_dir, "B02.DAT.bz2", 2, 0.5100, 16, 16, 40_932_550, 8.5, &pixels_500);
    write_synth_vnir_bz2(&hsd_dir, "B03.DAT.bz2", 3, 0.6391, 16, 16, 81_865_100, 8.5, &pixels_500);
    write_synth_vnir_bz2(&hsd_dir, "B04.DAT.bz2", 4, 0.8639, 16, 16, 40_932_550, 8.5, &pixels_500);
    let custom_recipe = tmp.path().join("custom.toml");
    std::fs::write(
        &custom_recipe,
        "[composites.dust_1k]\ntype = \"rgb_diff\"\nnative_resolution_m = 1000\nred = { expr = \"B15 - B13\", min = -4.0, max = 2.0 }\ngreen = { expr = \"B13 - B11\", min = 0.0, max = 15.0 }\nblue = { expr = \"B13\", min = 260.0, max = 290.0 }\n",
    )
    .unwrap();
    let full = Scene::from_hsd_dir(&hsd_dir)
        .unwrap()
        .with_recipes_from_file(&custom_recipe)
        .unwrap();
    assert_eq!(full.native_resolution("B03").unwrap(), 500);
    assert_eq!(full.native_resolution("true_color").unwrap(), 500);
    assert_eq!(full.native_resolution("dust_1k").unwrap(), 1000);
}
