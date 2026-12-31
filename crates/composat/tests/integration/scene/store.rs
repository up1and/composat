use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier};

use crate::common::hsd::{write_synth_ir4_dir, write_synth_ir_bz2};
use crate::common::tiff::decode_u8_tiff;
use composat::store::{BlockCacheKey, SharedBlockCache};
use composat::{AreaDefinition, BandStoreMode, Compression, OutputFormat, PixelFormat, RenderOptions, Scene, TiffLayout};
use tempfile::TempDir;

#[test]
fn test_shared_block_cache_single_flight_deduplication() {
    let cache = Arc::new(SharedBlockCache::new(1024 * 1024));
    let key = BlockCacheKey { band_slot: 3, part_idx: 7, block_idx: 1 };
    let (n_threads, load_count) = (8usize, Arc::new(AtomicUsize::new(0)));
    let barrier = Arc::new(Barrier::new(n_threads));
    let expected: Arc<[u16]> = Arc::from(vec![42u16; 256]);
    let handles: Vec<_> = (0..n_threads)
        .map(|_| {
            let (cache, barrier, load_count, expected) = (Arc::clone(&cache), Arc::clone(&barrier), Arc::clone(&load_count), Arc::clone(&expected));
            std::thread::spawn(move || {
                barrier.wait();
                cache.get_or_load(key, || {
                    load_count.fetch_add(1, Ordering::SeqCst);
                    std::thread::sleep(std::time::Duration::from_millis(25));
                    Ok(Arc::clone(&expected))
                }).unwrap().0
            })
        })
        .collect();
    for h in handles {
        assert_eq!(&*h.join().unwrap(), &*expected);
    }
    assert_eq!(load_count.load(Ordering::SeqCst), 1);
}

#[test]
fn test_scene_reuses_bandstore_across_different_target_areas() {
    let tmp = TempDir::new().unwrap();
    let (hsd_dir, out_dir) = (tmp.path().join("hsd"), tmp.path().join("out"));
    std::fs::create_dir_all(&hsd_dir).unwrap();
    std::fs::create_dir_all(&out_dir).unwrap();
    write_synth_ir4_dir(&hsd_dir, 48, 48, &vec![1000u16; 48 * 48]);

    let scene = Scene::from_hsd_dir(&hsd_dir).unwrap();
    let native = scene.dataset().band_meta(&composat::BandKey::new("B13")).unwrap().area.clone();
    let (geos, ext) = (native.projection_arc(), native.extent());
    let base_opts = RenderOptions { layout: TiffLayout::Tiled { tile_width: 32, tile_height: 32 }, compression: Compression::Deflate, format: PixelFormat::Rgba8.into(), threads: 2, ..Default::default() };

    let rep_hi = scene.render("dust", out_dir.join("dust_hi.tif"), &RenderOptions { target_area: Some(AreaDefinition::new("hi", Arc::clone(&geos), 96, 96, ext).unwrap()), ..base_opts.clone() }).unwrap();
    let rep_lo = scene.render("ash", out_dir.join("ash_lo.tif"), &RenderOptions { target_area: Some(AreaDefinition::new("lo", geos, 24, 24, ext).unwrap()), ..base_opts }).unwrap();
    assert_eq!(((rep_hi.width, rep_hi.height), (rep_lo.width, rep_lo.height)), ((96, 96), (24, 24)));
    assert_eq!((rep_hi.store_stats.segments_decompressed, rep_lo.store_stats.segments_decompressed, scene.store_stats().segments_decompressed), (3, 0, 3));
}

#[test]
fn test_scene_reuses_bandstore_across_render_calls() {
    let tmp = TempDir::new().unwrap();
    let (hsd_dir, out_dir) = (tmp.path().join("hsd"), tmp.path().join("out"));
    std::fs::create_dir_all(&hsd_dir).unwrap();
    std::fs::create_dir_all(&out_dir).unwrap();
    let (w, h) = (48u16, 48u16);
    let mut pixels = vec![1000u16; (w as usize) * (h as usize)];
    pixels[0] = 65534; // Space Mask
    write_synth_ir4_dir(&hsd_dir, w, h, &pixels);

    let scene = Scene::from_hsd_dir(&hsd_dir).unwrap();
    let stripped = RenderOptions { layout: TiffLayout::Stripped { rows_per_strip: 16 }, compression: Compression::Deflate, format: PixelFormat::Rgba8.into(), threads: 2, ..Default::default() };
    let tiled = RenderOptions { layout: TiffLayout::Tiled { tile_width: 32, tile_height: 32 }, ..stripped.clone() };

    let s1 = scene.render("dust", out_dir.join("dust_strip_1.tif"), &stripped).unwrap();
    let s2 = scene.render("ash", out_dir.join("ash_strip_2.tif"), &stripped).unwrap();
    assert_eq!((s1.store_stats.segments_decompressed, s2.store_stats.segments_decompressed, scene.store_stats().segments_decompressed), (3, 0, 3));
    assert!(s2.store_stats.lru_hits > 0);

    let r1 = scene.render("dust", out_dir.join("dust_1.tif"), &tiled).unwrap();
    let r2 = scene.render("ash", out_dir.join("ash_2.tif"), &tiled).unwrap();
    let r3 = scene.render("night_microphysics", out_dir.join("night_3.tif"), &tiled).unwrap();
    assert_eq!((r1.store_stats.segments_decompressed, r2.store_stats.segments_decompressed, r3.store_stats.segments_decompressed, scene.store_stats().segments_decompressed), (0, 0, 1, 4));
    assert!(r1.store_stats.lru_hits > 0 && r2.store_stats.lru_hits > 0);
    for rep in [&r1, &r2, &r3] {
        assert_eq!(rep.file_bytes, std::fs::metadata(&rep.output_path).unwrap().len());
        assert!(rep.timings.total >= rep.timings.finalize);
        let img = decode_u8_tiff(&rep.output_path);
        assert_eq!(img.len(), (w as usize) * (h as usize) * 4);
        assert_eq!(&img[0..4], &[0, 0, 0, 0]);
        assert_eq!(img[4 + 3], 255);
    }

    scene.clear_cache();
    assert_eq!(scene.store_stats().segments_decompressed, 0);
    assert_eq!(scene.render("dust", out_dir.join("dust_4.tif"), &tiled).unwrap().store_stats.segments_decompressed, 3);
    assert_eq!(scene.store_stats().segments_decompressed, 3);

    let scene = scene.with_band_store(BandStoreMode::MemoryBounded { max_memory_bytes: 16 * 1024 * 1024, spill_dir: None });
    assert_eq!(scene.store_stats().segments_decompressed, 0);
    let m1 = scene.render("dust", out_dir.join("dust_mem1.tif"), &tiled).unwrap();
    let m2 = scene.render("ash", out_dir.join("ash_mem2.tif"), &tiled).unwrap();
    assert_eq!((m1.store_stats.segments_decompressed, m1.store_stats.bytes_spilled, m2.store_stats.segments_decompressed), (3, 0, 0));
    assert!(m1.store_stats.bytes_in_memory > 0 && m2.store_stats.bytes_in_memory > 0 && scene.store_stats().segments_decompressed == 3);
}

#[test]
fn test_scene_open_files_autodetect_and_validation() {
    let dir = TempDir::new().unwrap();
    let hsd_name = "HS_H09_20261225_0220_B13_FLDK_R20_S0110.DAT.bz2";
    let hsd_path = dir.path().join(hsd_name);
    write_synth_ir_bz2(dir.path(), hsd_name, 13, 10.4, 32, 32, &vec![1000u16; 32 * 32]);

    assert!(Scene::open_files(&[]).err().unwrap().to_string().contains("no satellite dataset files"));
    let unknown_path = dir.path().join("random.bin");
    std::fs::write(&unknown_path, b"not a satellite file").unwrap();
    assert!(Scene::open_files(&[unknown_path]).err().unwrap().to_string().contains("unsupported or unrecognized"));
    let abi_name = dir.path().join("OR_ABI-L1b-RadF-M6C13_G19_s20260010000000_e20260010010000_c20260010010000.nc");
    std::fs::write(&abi_name, b"placeholder").unwrap();
    assert!(Scene::open_files(&[hsd_path.clone(), abi_name]).err().unwrap().to_string().contains("mixed satellite dataset formats"));

    let scene = Scene::open_files(&[hsd_path]).unwrap();
    assert_eq!((scene.dataset().sensor().name(), scene.dataset().available_bands().len()), ("AHI", 1));
}

#[test]
fn test_auto_store_mode_forwards_spill_dir_and_lru_budget() {
    let dir = TempDir::new().unwrap();
    write_synth_ir_bz2(dir.path(), "HS_H09_20261225_0220_B13_FLDK_R20_S0110.DAT.bz2", 13, 10.4, 32, 32, &vec![1000u16; 32 * 32]);
    let (spill_dir, out_dir) = (dir.path().join("auto_spill"), dir.path().join("out"));
    std::fs::create_dir_all(&out_dir).unwrap();
    assert!(!spill_dir.exists());

    let scene = Scene::from_hsd_dir(dir.path()).unwrap().with_band_store(BandStoreMode::Auto { spill_dir: Some(spill_dir.clone()), lru_budget_bytes: 0 });
    let opts = RenderOptions { layout: TiffLayout::Tiled { tile_width: 16, tile_height: 16 }, format: PixelFormat::Gray8 { nodata: 0 }.into(), ..Default::default() };
    let r1 = scene.render("B13", out_dir.join("r1.tif"), &opts).unwrap();
    let r2 = scene.render("B13", out_dir.join("r2.tif"), &opts).unwrap();
    assert!(spill_dir.is_dir() && r1.store_stats.bytes_spilled > 0);
    assert_eq!((r1.store_stats.segments_decompressed, r2.store_stats.segments_decompressed, scene.store_stats().segments_decompressed, r2.store_stats.lru_hits), (1, 0, 1, 0));
}

#[test]
fn test_scene_persistent_mmap_cache_reuses_across_scenes_and_recovers_from_corruption() {
    let tmp = TempDir::new().unwrap();
    let (hsd_dir, cache_dir, out_dir) = (tmp.path().join("hsd"), tmp.path().join("cache"), tmp.path().join("out"));
    std::fs::create_dir_all(&hsd_dir).unwrap();
    std::fs::create_dir_all(&out_dir).unwrap();
    let (w, h) = (32u16, 32u16);
    let base_pixels = vec![1000u16; (w as usize) * (h as usize)];
    write_synth_ir4_dir(&hsd_dir, w, h, &base_pixels);

    let opts = RenderOptions {
        layout: TiffLayout::Tiled { tile_width: 16, tile_height: 16 },
        compression: Compression::Deflate,
        format: PixelFormat::Rgba8.into(),
        threads: 2,
        ..Default::default()
    };

    // 1. Cold run populates persistent mmap cache without spilling.
    let cold_scene = Scene::from_hsd_dir(&hsd_dir).unwrap().with_cache_dir(&cache_dir);
    let cold_out = out_dir.join("dust_cold.tif");
    let r_cold = cold_scene.render("dust", &cold_out, &opts).unwrap();
    assert_eq!(
        (
            r_cold.store_stats.segments_decompressed,
            r_cold.store_stats.persistent_cache_writes,
            r_cold.store_stats.persistent_cache_hits,
            r_cold.store_stats.bytes_spilled,
        ),
        (3, 3, 0, 0)
    );
    let cold_img = decode_u8_tiff(&cold_out);
    drop(cold_scene);

    // 2. Warm run on a brand-new Scene reuses mmap cache with bit-exact output.
    let warm_scene = Scene::from_hsd_dir(&hsd_dir).unwrap().with_cache_dir(&cache_dir);
    let warm_out = out_dir.join("dust_warm.tif");
    let r_warm = warm_scene.render("dust", &warm_out, &opts).unwrap();
    assert_eq!(
        (
            r_warm.store_stats.segments_decompressed,
            r_warm.store_stats.persistent_cache_writes,
            r_warm.store_stats.persistent_cache_hits,
            r_warm.store_stats.bytes_spilled,
        ),
        (0, 0, 3, 0)
    );
    assert_eq!(decode_u8_tiff(&warm_out), cold_img);

    // Also render a different composite & target area reusing the same mmap cache.
    let native = warm_scene.dataset().band_meta(&composat::BandKey::new("B13")).unwrap().area.clone();
    let scaled_area = AreaDefinition::new("lo", native.projection_arc(), 16, 16, native.extent()).unwrap();
    let r_ash = warm_scene
        .render("ash", out_dir.join("ash_lo.tif"), &RenderOptions { target_area: Some(scaled_area), ..opts.clone() })
        .unwrap();
    assert_eq!((r_ash.store_stats.segments_decompressed, r_ash.store_stats.persistent_cache_hits), (0, 0));
    drop(warm_scene);

    // 3. Corrupt one cache entry and confirm transparent self-healing.
    let mut cache_files: Vec<_> = std::fs::read_dir(&cache_dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|ext| ext == "cmmap"))
        .collect();
    cache_files.sort();
    assert_eq!(cache_files.len(), 3);
    let mut corrupted = std::fs::read(&cache_files[0]).unwrap();
    corrupted[64] ^= 0xff;
    std::fs::write(&cache_files[0], corrupted).unwrap();

    let heal_scene = Scene::from_hsd_dir(&hsd_dir).unwrap().with_cache_dir(&cache_dir);
    let heal_out = out_dir.join("dust_heal.tif");
    let r_heal = heal_scene.render("dust", &heal_out, &opts).unwrap();
    assert_eq!(
        (
            r_heal.store_stats.segments_decompressed,
            r_heal.store_stats.persistent_cache_writes,
            r_heal.store_stats.persistent_cache_hits,
        ),
        (1, 1, 2)
    );
    assert_eq!(decode_u8_tiff(&heal_out), cold_img);
    drop(heal_scene);

    // 4. Modify source B13 with pseudo-random data + Space Mask (changes bzip2 size + pixels) to verify staleness detection.
    let mut changed_pixels: Vec<u16> = (0..(w as usize * h as usize)).map(|i| (1000 + (i * 97) % 1500) as u16).collect();
    changed_pixels[0] = 65534;
    write_synth_ir_bz2(&hsd_dir, "B13.DAT.bz2", 13, 10.4, w, h, &changed_pixels);
    let stale_scene = Scene::from_hsd_dir(&hsd_dir).unwrap().with_cache_dir(&cache_dir);
    let stale_out = out_dir.join("dust_stale.tif");
    let r_stale = stale_scene.render("dust", &stale_out, &opts).unwrap();
    assert!(r_stale.store_stats.segments_decompressed >= 1);
    assert!(r_stale.store_stats.persistent_cache_writes >= 1);
    assert_ne!(decode_u8_tiff(&stale_out), cold_img);
}

#[test]
fn test_scene_validate_for_path_infers_output_format() {
    let dir = TempDir::new().unwrap();
    write_synth_ir_bz2(dir.path(), "HS_H09_20261225_0220_B13_FLDK_R20_S0110.DAT.bz2", 13, 10.4, 32, 32, &vec![1000u16; 32 * 32]);
    let scene = Scene::from_hsd_dir(dir.path()).unwrap();
    let base = RenderOptions { output_format: None, layout: TiffLayout::Tiled { tile_width: 16, tile_height: 16 }, ..Default::default() };
    let f32_opts = RenderOptions { format: PixelFormat::Float32.into(), ..base.clone() };
    assert!(scene.validate("B13", &f32_opts).is_ok());

    for (path, opts, ok) in [
        ("out.tif", base.clone(), true),
        ("out.png", base.clone(), true),
        ("out.webp", base.clone(), true),
        ("out.nc", base.clone(), true),
        ("out.png", f32_opts.clone(), false),
        ("out.png", RenderOptions { output_format: Some(OutputFormat::GeoTiff), ..f32_opts }, true),
        ("out.png", RenderOptions { cog: true, ..base.clone() }, false),
        ("out.webp", RenderOptions { format: PixelFormat::Gray8 { nodata: 0 }.into(), ..base.clone() }, false),
        ("out.nc", RenderOptions { compression: Compression::Zstd, ..base.clone() }, false),
        ("out.xyz", base, false),
    ] {
        assert_eq!(scene.validate_for_path("B13", path, &opts).is_ok(), ok, "{path}");
    }
}
