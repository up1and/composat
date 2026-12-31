use std::fs::File;

use composat::{
    AreaDefinition, Compression, PixelFormat, RenderOptions, Scene,
    TiffLayout,
};
use tempfile::TempDir;
use tiff::decoder::{Decoder, DecodingResult};

use crate::common::hsd::{write_synth_ir_bz2, write_synth_ir_seg_bz2};
use crate::common::tiff::{assert_valid_cog_structure, decode_u8_tiff};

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

    // Stripped Float32 for B13
    let stripped_out = out_dir.join("B13_stripped_f32.tif");
    scene
        .render(
            "B13",
            &stripped_out,
            &RenderOptions {
                layout: TiffLayout::Stripped { rows_per_strip: 16 },
                compression: Compression::Deflate,
                format: PixelFormat::Float32.into(),
                threads: 2,
                ..Default::default()
            },
        )
        .unwrap();
    let mut dec = Decoder::new(File::open(&stripped_out).unwrap()).unwrap();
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
    Scene::from_hsd_files(&[seg_paths[1].clone(), seg_paths[3].clone()])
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

    let (w, h) = (72u16, 56u16);
    let mut pixels = vec![1000u16; (w as usize) * (h as usize)];
    pixels[0] = 65534; // Space Mask
    crate::common::hsd::write_synth_ir4_dir(&hsd_dir, w, h, &pixels);

    let scene = Scene::from_hsd_dir(&hsd_dir).unwrap();

    // Stripped + cog must fail before creating output file.
    let bad_out = out_dir.join("bad_stripped_cog.tif");
    let err = scene
        .render("dust", &bad_out, &RenderOptions { layout: TiffLayout::Stripped { rows_per_strip: 16 }, cog: true, ..Default::default() })
        .expect_err("cog + stripped must fail");
    assert!(err.to_string().contains("tiled") && !bad_out.exists());

    // Tiled + cog produces valid COG with 2 overviews: (36, 28) -> (18, 14).
    let (cog_out, regular_out) = (out_dir.join("dust_cog.tif"), out_dir.join("dust_regular.tif"));
    let base_opts = RenderOptions {
        layout: TiffLayout::Tiled { tile_width: 32, tile_height: 32 },
        compression: Compression::Deflate,
        format: PixelFormat::Rgba8.into(),
        threads: 2,
        ..Default::default()
    };
    let cog_rep = scene.render("dust", &cog_out, &RenderOptions { cog: true, ..base_opts.clone() }).unwrap();
    let reg_rep = scene.render("dust", &regular_out, &base_opts).unwrap();
    assert_eq!((cog_rep.overview_count, reg_rep.overview_count), (2, 0));
    assert_valid_cog_structure(&cog_out, &[(72, 56), (36, 28), (18, 14)], false, true);
    assert_eq!(decode_u8_tiff(&cog_out), decode_u8_tiff(&regular_out));
}

#[test]
fn test_scene_render_pixel_format_auto() {
    use composat::{OutputFormat, PixelFormatMode};

    let tmp = TempDir::new().unwrap();
    let (hsd_dir, out_dir) = (tmp.path().join("hsd"), tmp.path().join("out"));
    std::fs::create_dir_all(&hsd_dir).unwrap();
    std::fs::create_dir_all(&out_dir).unwrap();
    let (w, h) = (32u16, 32u16);
    let mut pixels = vec![1000u16; (w as usize) * (h as usize)];
    pixels[0] = 65534;
    crate::common::hsd::write_synth_ir4_dir(&hsd_dir, w, h, &pixels);
    let scene = Scene::from_hsd_dir(&hsd_dir).unwrap();

    for (comp, name, opts, exp_ofmt, exp_pfmt) in [
        ("B13", "b13.tif", RenderOptions::default(), OutputFormat::GeoTiff, PixelFormat::Gray8 { nodata: 0 }),
        ("B13", "b13_nd7.tif", RenderOptions { format: PixelFormatMode::Auto { nodata: 7 }, ..Default::default() }, OutputFormat::GeoTiff, PixelFormat::Gray8 { nodata: 7 }),
        ("B13", "b13.png", RenderOptions::default(), OutputFormat::Png, PixelFormat::Gray8 { nodata: 0 }),
        ("B13", "b13.nc", RenderOptions::default(), OutputFormat::NetCdf, PixelFormat::Gray8 { nodata: 0 }),
        ("B13", "b13_color.tif", RenderOptions { enhancement: Some("ir_clouds_spectral".to_string()), ..Default::default() }, OutputFormat::GeoTiff, PixelFormat::Rgba8),
        ("B13", "b13.webp", RenderOptions::default(), OutputFormat::Webp, PixelFormat::Rgba8),
        ("dust", "dust.tif", RenderOptions::default(), OutputFormat::GeoTiff, PixelFormat::Rgba8),
    ] {
        let rep = scene.render(comp, out_dir.join(name), &opts).unwrap();
        assert_eq!((rep.output_format, rep.pixel_format), (exp_ofmt, exp_pfmt), "{name}");
        if exp_ofmt == OutputFormat::GeoTiff {
            let px = decode_u8_tiff(&rep.output_path);
            assert_eq!(px.len(), (w as usize) * (h as usize) * exp_pfmt.bytes_per_pixel(), "{name}");
            if name == "b13_nd7.tif" { assert_eq!(px[0], 7); }
        }
    }
}

#[test]
fn test_scheduler_worker_compression_and_sparse_parity() {
    use tiff::tags::Tag;

    let tmp = TempDir::new().unwrap();
    let (hsd_dir, out_dir) = (tmp.path().join("hsd"), tmp.path().join("out"));
    std::fs::create_dir_all(&hsd_dir).unwrap();
    std::fs::create_dir_all(&out_dir).unwrap();

    // 64x64 with left half space mask (65534 -> RGBA8 [0,0,0,0]) so left tile column is sparse.
    let (w, h) = (64usize, 64usize);
    let mut pixels = vec![1000u16; w * h];
    for y in 0..h {
        for x in 0..(w / 2) {
            pixels[y * w + x] = 65534;
        }
    }
    crate::common::hsd::write_synth_ir4_dir(&hsd_dir, w as u16, h as u16, &pixels);
    let scene = Scene::from_hsd_dir(&hsd_dir).unwrap();

    let tiled = TiffLayout::Tiled { tile_width: 32, tile_height: 32 };
    let stripped = TiffLayout::Stripped { rows_per_strip: 16 };

    let mut tiled_ref = None;
    let mut stripped_ref = None;
    let mut cog_ref = None;

    for threads in [1usize, 4usize] {
        let tiled_out = out_dir.join(format!("tiled_{threads}.tif"));
        scene.render("dust", &tiled_out, &RenderOptions {
            layout: tiled, compression: Compression::Deflate, format: PixelFormat::Rgba8.into(),
            threads, ..Default::default()
        }).unwrap();
        let px_tiled = decode_u8_tiff(&tiled_out);
        let mut dec = Decoder::new(std::fs::File::open(&tiled_out).unwrap()).unwrap();
        let offs = dec.get_tag_u64_vec(Tag::TileOffsets).unwrap();
        let cnts = dec.get_tag_u64_vec(Tag::TileByteCounts).unwrap();
        assert_eq!((offs[0], cnts[0]), (0, 0), "left-top tile must be sparse");
        assert_eq!((offs[2], cnts[2]), (0, 0), "left-bottom tile must be sparse");
        assert!(offs[1] > 0 && cnts[1] > 0 && offs[3] > 0 && cnts[3] > 0);
        if let Some(ref r) = tiled_ref { assert_eq!(&px_tiled, r); } else { tiled_ref = Some(px_tiled.clone()); }

        let stripped_out = out_dir.join(format!("stripped_{threads}.tif"));
        scene.render("dust", &stripped_out, &RenderOptions {
            layout: stripped, compression: Compression::Deflate, format: PixelFormat::Rgba8.into(),
            threads, ..Default::default()
        }).unwrap();
        let px_stripped = decode_u8_tiff(&stripped_out);
        assert_eq!(px_stripped, px_tiled);
        if let Some(ref r) = stripped_ref { assert_eq!(&px_stripped, r); } else { stripped_ref = Some(px_stripped); }

        let cog_out = out_dir.join(format!("cog_{threads}.tif"));
        scene.render("dust", &cog_out, &RenderOptions {
            layout: tiled, compression: Compression::Deflate, format: PixelFormat::Rgba8.into(),
            cog: true, threads, ..Default::default()
        }).unwrap();
        assert_valid_cog_structure(&cog_out, &[(64, 64), (32, 32)], false, true);
        let px_cog = decode_u8_tiff(&cog_out);
        assert_eq!(px_cog, px_tiled);
        if let Some(ref r) = cog_ref { assert_eq!(&px_cog, r); } else { cog_ref = Some(px_cog); }
    }
}

#[test]
fn test_scene_native_resolution() {
    use crate::common::hsd::write_synth_vnir_bz2;

    let tmp = TempDir::new().unwrap();
    let hsd_dir = tmp.path().join("hsd");
    std::fs::create_dir_all(&hsd_dir).unwrap();
    crate::common::hsd::write_synth_ir4_dir(&hsd_dir, 16, 16, &vec![1000u16; 16 * 16]);

    let ir_only = Scene::from_hsd_dir(&hsd_dir).unwrap();
    assert_eq!(ir_only.native_resolution("B13").unwrap(), 2000);
    assert_eq!(ir_only.native_resolution("ir_105").unwrap(), 2000);
    assert_eq!(ir_only.native_resolution("dust").unwrap(), 2000);
    assert!(ir_only.native_resolution("no_such_comp").is_err());
    assert!(ir_only.native_resolution("true_color").is_err());

    let pixels_500 = vec![20u16; 16 * 16];
    for (name, num, wl, fac) in [
        ("B01.DAT.bz2", 1u16, 0.4706, 40_932_550u32),
        ("B02.DAT.bz2", 2, 0.5100, 40_932_550),
        ("B03.DAT.bz2", 3, 0.6391, 81_865_100),
        ("B04.DAT.bz2", 4, 0.8639, 40_932_550),
    ] {
        write_synth_vnir_bz2(&hsd_dir, name, num, wl, 16, 16, fac, 8.5, &pixels_500);
    }
    let custom_recipe = tmp.path().join("custom.toml");
    std::fs::write(
        &custom_recipe,
        "[composites.dust_1k]\ntype = \"rgb_diff\"\nnative_resolution_m = 1000\nred = { expr = \"B15 - B13\", min = -4.0, max = 2.0 }\ngreen = { expr = \"B13 - B11\", min = 0.0, max = 15.0 }\nblue = { expr = \"B13\", min = 260.0, max = 290.0 }\n",
    )
    .unwrap();
    let full = Scene::from_hsd_dir(&hsd_dir).unwrap().with_recipes_from_file(&custom_recipe).unwrap();
    assert_eq!((full.native_resolution("B03").unwrap(), full.native_resolution("true_color").unwrap(), full.native_resolution("dust_1k").unwrap()), (500, 500, 1000));
}

#[test]
fn test_scene_render_batch_fused_parity_and_coord_map_cache() {
    use composat::{BatchRenderJob, CoordMapCacheStats};

    let tmp = TempDir::new().unwrap();
    let (hsd_dir, out_dir) = (tmp.path().join("hsd"), tmp.path().join("out"));
    std::fs::create_dir_all(&hsd_dir).unwrap();
    std::fs::create_dir_all(&out_dir).unwrap();

    // Coarser 550x240 Himawari-like IR4 scene (single segment per band) for fast EPSG:4326 reprojection.
    let (w, h) = (550u16, 240u16);
    let cfac_lfac = 2_046_627u32;
    let coff_loff = 275.5f32;
    for (band_num, wl, base_count) in [(7u16, 3.885, 900u16), (11, 8.59, 1050), (13, 10.407, 1200), (15, 12.38, 1350)] {
        let mut pixels = Vec::with_capacity((w as usize) * (h as usize));
        for y in 0..h as usize {
            for x in 0..w as usize {
                pixels.push(base_count + ((y % 12) * 40 + (x % 20) * 8) as u16);
            }
        }
        write_synth_ir_seg_bz2(
            &hsd_dir,
            &format!("B{band_num:02}_S0101.DAT.bz2"),
            band_num,
            wl,
            w,
            h,
            1,
            1,
            1,
            cfac_lfac,
            coff_loff,
            -0.005,
            18.0,
            &pixels,
        );
    }

    let area_a = AreaDefinition::from_lonlat_bbox("area_a", "EPSG:4326", [130.0, 22.0, 150.0, 38.0], 64, 48).unwrap();
    let area_b = AreaDefinition::from_lonlat_bbox("area_b", "EPSG:4326", [132.0, 24.0, 148.0, 36.0], 48, 36).unwrap();
    let tiled = TiffLayout::Tiled { tile_width: 32, tile_height: 32 }; // 2x2 = 4 tiles on area_a
    let tile_count_a = 4u64;

    let opts_a = RenderOptions {
        target_area: Some(area_a.clone()),
        layout: tiled,
        compression: Compression::Deflate,
        threads: 2,
        ..Default::default()
    };
    let opts_a_cog = RenderOptions { cog: true, ..opts_a.clone() };
    let opts_b = RenderOptions { target_area: Some(area_b), ..opts_a.clone() };

    let batch_scene = Scene::from_hsd_dir(&hsd_dir).unwrap();
    assert_eq!(batch_scene.coord_map_cache_stats(), CoordMapCacheStats { hits: 0, misses: 0 });

    let batch_jobs = vec![
        BatchRenderJob::new("dust", out_dir.join("batch_dust_cog.tif"), opts_a_cog.clone()),
        BatchRenderJob::new("ash", out_dir.join("batch_ash.tif"), opts_a.clone()),
        BatchRenderJob::new("night_microphysics", out_dir.join("batch_night.tif"), opts_a.clone()),
        BatchRenderJob::new("B13", out_dir.join("batch_b13.tif"), opts_a.clone()),
    ];
    let batch_reports = batch_scene.render_batch(&batch_jobs).unwrap();
    assert_eq!(batch_reports.len(), 4);
    assert_eq!(batch_reports[0].overview_count, 1);
    assert_eq!(batch_reports[3].pixel_format, PixelFormat::Gray8 { nodata: 0 });
    assert_eq!(
        batch_scene.coord_map_cache_stats(),
        CoordMapCacheStats { hits: 0, misses: tile_count_a },
        "fused 4-composite batch must compute each tile coord map only once"
    );

    // Follow-up single render on the same target_area must hit the cached TileCoordMaps.
    let followup = out_dir.join("followup_dust.tif");
    batch_scene.render("dust", &followup, &opts_a).unwrap();
    assert_eq!(
        batch_scene.coord_map_cache_stats(),
        CoordMapCacheStats { hits: tile_count_a, misses: tile_count_a }
    );

    // Bit-exact parity against fresh individual renders.
    let ref_scene = Scene::from_hsd_dir(&hsd_dir).unwrap();
    for (idx, (comp, opts)) in [
        ("dust", &opts_a_cog),
        ("ash", &opts_a),
        ("night_microphysics", &opts_a),
        ("B13", &opts_a),
    ]
    .into_iter()
    .enumerate()
    {
        let ref_path = out_dir.join(format!("ref_{idx}_{comp}.tif"));
        ref_scene.render(comp, &ref_path, opts).unwrap();
        assert_eq!(
            decode_u8_tiff(&batch_reports[idx].output_path),
            decode_u8_tiff(&ref_path),
            "fused batch pixel mismatch for {comp}"
        );
    }

    // clear_cache() resets coord_map_cache_stats().
    batch_scene.clear_cache();
    assert_eq!(batch_scene.coord_map_cache_stats(), CoordMapCacheStats { hits: 0, misses: 0 });

    // Mixed-grid batch preserves original report order and matches individual renders.
    let mixed_jobs = vec![
        BatchRenderJob::new("dust", out_dir.join("mixed_0_dust_a.tif"), opts_a.clone()),
        BatchRenderJob::new("ash", out_dir.join("mixed_1_ash_b.tif"), opts_b.clone()),
        BatchRenderJob::new("B13", out_dir.join("mixed_2_b13_a.tif"), opts_a.clone()),
    ];
    let mixed_reports = batch_scene.render_batch(&mixed_jobs).unwrap();
    assert_eq!(
        mixed_reports.iter().map(|r| r.composite.as_str()).collect::<Vec<_>>(),
        vec!["dust", "ash", "B13"]
    );
    assert_eq!((mixed_reports[0].width, mixed_reports[1].width, mixed_reports[2].width), (64, 48, 64));
    let ref_ash_b = out_dir.join("ref_ash_b.tif");
    ref_scene.render("ash", &ref_ash_b, &opts_b).unwrap();
    assert_eq!(decode_u8_tiff(&mixed_reports[1].output_path), decode_u8_tiff(&ref_ash_b));
    assert_eq!(decode_u8_tiff(&mixed_reports[2].output_path), decode_u8_tiff(&batch_reports[3].output_path));

    // Fail-fast batch validation: invalid 2nd job fails before creating the 1st job's output file.
    let first_out = out_dir.join("must_not_exist.tif");
    let invalid_jobs = vec![
        BatchRenderJob::new("dust", &first_out, opts_a.clone()),
        BatchRenderJob::new("does_not_exist", out_dir.join("bad.tif"), opts_a),
    ];
    assert!(batch_scene.render_batch(&invalid_jobs).is_err());
    assert!(!first_out.exists(), "fail-fast validation must prevent creating earlier outputs");
}
