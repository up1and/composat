mod common;

use std::sync::Arc;

use composat::{
    AreaDefinition, BandStoreMode, Compression, PixelFormat, RenderOptions, Scene,
    TiffLayout,
};
use tempfile::TempDir;

use common::hsd::{write_synth_ir_bz2};
use common::tiff::{decode_u8_tiff};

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
        format: PixelFormat::Rgba8.into(),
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
        let img = decode_u8_tiff(&rep.output_path);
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
                format: PixelFormat::Rgba8.into(),
                threads: 2,
                ..Default::default()
            },
        )
        .unwrap();
    assert!(stream_rep.used_native_streaming);
    assert_eq!(stream_rep.store_stats.bytes_spilled, 0);
    let stream_img = decode_u8_tiff(&stream_out);
    assert_eq!(&stream_img[0..4], &[0, 0, 0, 0]);
    assert_eq!(stream_img[7], 255);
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
        format: PixelFormat::Rgba8.into(),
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
        format: PixelFormat::Rgba8.into(),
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
        format: PixelFormat::Rgba8.into(),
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
        format: PixelFormat::Gray8 { nodata: 0 }.into(),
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

#[test]
fn test_scene_validate_for_path_infers_output_format() {
    use composat::OutputFormat;

    let dir = TempDir::new().unwrap();
    let hsd_name = "HS_H09_20261225_0220_B13_FLDK_R20_S0110.DAT.bz2";
    let pixels = vec![1000u16; 32 * 32];
    write_synth_ir_bz2(dir.path(), hsd_name, 13, 10.4, 32, 32, &pixels);

    let scene = Scene::from_hsd_dir(dir.path()).unwrap();
    let base = RenderOptions {
        output_format: None,
        layout: TiffLayout::Tiled {
            tile_width: 16,
            tile_height: 16,
        },
        ..RenderOptions::default()
    };

    // Valid combinations inferred from extension.
    assert!(scene.validate_for_path("B13", "out.tif", &base).is_ok());
    assert!(scene.validate_for_path("B13", "out.png", &base).is_ok());
    assert!(scene.validate_for_path("B13", "out.webp", &base).is_ok());
    assert!(scene.validate_for_path("B13", "out.nc", &base).is_ok());

    // Float32 on .png (validate() defaults to GeoTiff and accepts; validate_for_path() rejects).
    let f32_opts = RenderOptions {
        format: PixelFormat::Float32.into(),
        ..base.clone()
    };
    assert!(scene.validate("B13", &f32_opts).is_ok());
    assert!(scene.validate_for_path("B13", "out.png", &f32_opts).is_err());

    // Explicit output_format overrides path extension.
    let explicit_gtiff = RenderOptions {
        output_format: Some(OutputFormat::GeoTiff),
        ..f32_opts
    };
    assert!(scene.validate_for_path("B13", "out.png", &explicit_gtiff).is_ok());

    // COG on .png.
    let cog_opts = RenderOptions {
        cog: true,
        ..base.clone()
    };
    assert!(scene.validate_for_path("B13", "out.png", &cog_opts).is_err());

    // Gray8 on .webp.
    let gray_opts = RenderOptions {
        format: PixelFormat::Gray8 { nodata: 0 }.into(),
        ..base.clone()
    };
    assert!(scene.validate_for_path("B13", "out.webp", &gray_opts).is_err());

    // Zstd compression on .nc.
    let zstd_opts = RenderOptions {
        compression: Compression::Zstd,
        ..base.clone()
    };
    assert!(scene.validate_for_path("B13", "out.nc", &zstd_opts).is_err());

    // Unknown extension.
    assert!(scene.validate_for_path("B13", "out.xyz", &base).is_err());

    // NativeStreaming disallowed on .webp and .nc.
    let stream_scene = Scene::from_hsd_dir(dir.path())
        .unwrap()
        .with_band_store(BandStoreMode::NativeStreaming);
    let stream_opts = RenderOptions {
        output_format: None,
        layout: TiffLayout::Stripped { rows_per_strip: 16 },
        ..RenderOptions::default()
    };
    assert!(stream_scene.validate("B13", &stream_opts).is_ok());
    assert!(stream_scene.validate_for_path("B13", "out.webp", &stream_opts).is_err());
    assert!(stream_scene.validate_for_path("B13", "out.nc", &stream_opts).is_err());
    assert!(stream_scene.validate_for_path("B13", "out.tif", &stream_opts).is_ok());
}
