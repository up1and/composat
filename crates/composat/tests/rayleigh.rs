mod common;


use composat::modifier::{
    analytic_rayleigh_optical_depth, cloud_attenuation_weight, high_zenith_reduction,
    sunz_correct_pixel, RayleighBandSet, RayleighConfig, RayleighLut, SunZenithConfig,
};
use composat::{
    BandKey, Compression, PixelFormat, RayleighMode, RecipeRegistry, RenderOptions,
    Scene, SensorKind, TiffLayout,
};
use tempfile::TempDir;

use common::hsd::{write_synth_vnir_bz2};
use common::tiff::{decode_u8_tiff};

#[test]
fn test_rlut_binary_roundtrip_crc_and_trilinear_interpolation() {
    // Linear 3D function f(sec_s, sec_v, azi) = 2*sec_s + 3*sec_v + 0.05*azi.
    let s_axis = vec![1.0f32, 1.5, 2.5];
    let v_axis = vec![1.0f32, 2.0, 3.0];
    let a_axis = vec![0.0f32, 90.0, 180.0];
    let mut refl = Vec::with_capacity(s_axis.len() * v_axis.len() * a_axis.len());
    for &s in &s_axis {
        for &v in &v_axis {
            for &a in &a_axis {
                refl.push(2.0 * s + 3.0 * v + 0.05 * a);
            }
        }
    }

    let lut = RayleighLut::new(
        "us-standard",
        "ahi",
        "B01",
        0,
        s_axis.clone(),
        v_axis.clone(),
        a_axis.clone(),
        refl,
    )
    .unwrap();

    let tmp = TempDir::new().unwrap();
    let path = tmp.path().join("ahi_B01_us-standard.rlut");
    lut.write_to_file(&path).unwrap();
    let loaded = RayleighLut::from_file(&path).unwrap();
    assert_eq!(loaded.atmosphere, "us-standard");
    assert_eq!(loaded.sensor, "ahi");
    assert_eq!(loaded.band, "B01");

    // Exact trilinear recovery at interior point.
    let sunz = 41.409_622f32; // sec ~ 1.3333
    let satz = 53.130_104f32; // sec ~ 1.6667
    let azi = 60.0f32;
    let sec_s = 1.0 / sunz.to_radians().cos();
    let sec_v = 1.0 / satz.to_radians().cos();
    let expected = 2.0 * sec_s + 3.0 * sec_v + 0.05 * azi;
    let got = loaded.interpolate(sunz, satz, azi);
    assert!((got - expected).abs() < 1e-4, "got={got}, expected={expected}");

    // Boundary clamping, smooth high-zenith clamping across 90 deg, and NaN propagation.
    let clamped = loaded.interpolate(85.0, 85.0, 200.0);
    let expected_max = 2.0 * 2.5 + 3.0 * 3.0 + 0.05 * 180.0;
    assert!((clamped - expected_max).abs() < 1e-4);
    let expected_smax = 2.0 * 2.5 + 3.0 * (1.0 / 20.0f32.to_radians().cos()) + 0.05 * 45.0;
    assert!((loaded.interpolate(90.0, 20.0, 45.0) - expected_smax).abs() < 1e-4);
    assert!((loaded.interpolate(95.0, 20.0, 45.0) - expected_smax).abs() < 1e-4);
    assert!(
        (loaded.interpolate(89.9, 20.0, 45.0) - loaded.interpolate(90.1, 20.0, 45.0)).abs() < 1e-4
    );
    assert!(loaded.interpolate(f32::NAN, 20.0, 45.0).is_nan());

    // CRC-32 corruption rejection.
    let mut bad = lut.to_bytes();
    let last = bad.len() - 1;
    bad[last] ^= 0xFF;
    let err = RayleighLut::from_bytes(&bad).expect_err("must reject corrupted CRC");
    assert!(err.to_string().contains("CRC-32 mismatch"), "err={err}");

    // Bad magic and version rejection.
    let mut bad_magic = lut.to_bytes();
    bad_magic[0] = b'X';
    assert!(RayleighLut::from_bytes(&bad_magic).is_err());

    let mut bad_ver = lut.to_bytes();
    bad_ver[4..6].copy_from_slice(&99u16.to_le_bytes());
    assert!(RayleighLut::from_bytes(&bad_ver).is_err());
}

#[test]
fn test_sunz_rayleigh_cloud_attenuation_and_analytic_fallback() {
    let cfg = SunZenithConfig::default();
    assert!((sunz_correct_pixel(25.0, 0.0, cfg) - 25.0).abs() < 1e-5);
    assert!((sunz_correct_pixel(25.0, 60.0, cfg) - 50.0).abs() < 1e-4);
    let at_lim = sunz_correct_pixel(10.0, 88.0, cfg);
    let mid_taper = sunz_correct_pixel(10.0, 91.5, cfg);
    let expected_mid = (1.0 - 1.5_f32.log2()) * at_lim;
    assert!((mid_taper - expected_mid).abs() < 1e-3);
    assert_eq!(sunz_correct_pixel(10.0, 95.0, cfg), 0.0);
    assert_eq!(sunz_correct_pixel(10.0, 100.0, cfg), 0.0);
    assert!(sunz_correct_pixel(f32::NAN, 45.0, cfg).is_nan());

    let no_max = SunZenithConfig {
        correction_limit_deg: 88.0,
        max_sza_deg: None,
    };
    assert!((sunz_correct_pixel(10.0, 94.0, no_max) - at_lim).abs() < 1e-4);

    // Red-band cloud attenuation and high-zenith damping (default: disabled).
    assert_eq!(cloud_attenuation_weight(10.0, 20.0), 1.0);
    assert_eq!(cloud_attenuation_weight(20.0, 20.0), 1.0);
    assert!((cloud_attenuation_weight(60.0, 20.0) - 0.5).abs() < 1e-6);
    assert_eq!(cloud_attenuation_weight(100.0, 20.0), 0.0);

    let rcfg = RayleighConfig::default();
    assert_eq!(rcfg.reduce_strength, 0.0);
    assert_eq!(high_zenith_reduction(50.0, rcfg), 1.0);
    assert_eq!(high_zenith_reduction(90.0, rcfg), 1.0);

    let custom_rcfg = RayleighConfig {
        redband_threshold_pct: 20.0,
        reduce_lim_low_deg: 70.0,
        reduce_lim_high_deg: 95.0,
        reduce_strength: 0.6,
    };
    assert_eq!(high_zenith_reduction(50.0, custom_rcfg), 1.0);
    assert!((high_zenith_reduction(82.5, custom_rcfg) - 0.7).abs() < 1e-5);
    assert!((high_zenith_reduction(90.0, custom_rcfg) - 0.52).abs() < 1e-5);
    assert!((high_zenith_reduction(95.0, custom_rcfg) - 0.4).abs() < 1e-5);

    // Optical depth ordering: blue > green > red.
    let tau_b = analytic_rayleigh_optical_depth(0.4706);
    let tau_g = analytic_rayleigh_optical_depth(0.5100);
    let tau_r = analytic_rayleigh_optical_depth(0.6391);
    assert!(tau_b > tau_g && tau_g > tau_r && tau_r > 0.0);

    let b01 = BandKey::new("B01");
    let b02 = BandKey::new("B02");
    let b03 = BandKey::new("B03");

    // Missing LUT must fail cleanly in LutRequired mode with actionable instructions.
    let empty_dir = TempDir::new().unwrap();
    let err = RayleighBandSet::load_for_bands(
        SensorKind::Ahi,
        &[b01.clone(), b02.clone(), b03.clone()],
        "nonexistent-atm-test",
        RayleighMode::LutRequired,
        Some(empty_dir.path()),
        &[(b01.clone(), 0.4706), (b02.clone(), 0.5100), (b03.clone(), 0.6391)],
    )
    .expect_err("must fail when LUT missing");
    let msg = err.to_string();
    assert!(msg.contains("pyspectral_h5_to_rlut.py"), "msg={msg}");
    assert!(msg.contains("--sensor ahi"), "msg={msg}");
    assert!(msg.contains("RayleighMode::LutOrAnalytic"), "msg={msg}");
    assert!(!msg.contains("--rayleigh-fallback"), "msg={msg}");

    // Analytic fallback succeeds.
    let fallback = RayleighBandSet::load_for_bands(
        SensorKind::Ahi,
        &[b01.clone(), b02.clone(), b03.clone()],
        "nonexistent-atm-test",
        RayleighMode::LutOrAnalytic,
        Some(empty_dir.path()),
        &[(b01.clone(), 0.4706), (b02.clone(), 0.5100), (b03.clone(), 0.6391)],
    )
    .unwrap();
    assert!(fallback.used_analytic_fallback());
    let rb = fallback.get(&b01).unwrap().reflectance_pct(30.0, 20.0, 90.0);
    let rr = fallback.get(&b03).unwrap().reflectance_pct(30.0, 20.0, 90.0);
    assert!(rb > rr && rr > 0.0 && rb < 30.0);

    // Analytic fallback must also stay continuous across 90 deg.
    let a_pre = fallback.get(&b01).unwrap().reflectance_pct(89.9, 20.0, 90.0);
    let a_post = fallback.get(&b01).unwrap().reflectance_pct(90.1, 20.0, 90.0);
    assert!((a_pre - a_post).abs() < 1e-4);

    // Standalone rayleigh_corrected (without sunz_corrected) must still use SunZ-normalized
    // red reflectance for cloud attenuation at high solar zenith angle.
    let mut reg = RecipeRegistry::builtin().unwrap();
    reg.load_toml_str(
        r#"
[composites.rayleigh_only_tc]
type = "true_color"
modifiers = ["rayleigh_corrected"]
red   = { band = "B03" }
green = { band = "B02" }
blue  = { band = "B01" }
sharpen = { enabled = false }
"#,
    )
    .unwrap();
    let recipe = reg.get("rayleigh_only_tc").unwrap();
    let angles = composat::geo::TileAngles {
        width: 1,
        height: 1,
        sun_zenith: vec![75.0],
        sat_zenith: vec![20.0],
        relative_azimuth: vec![90.0],
        latitude: vec![0.0],
    };
    let raw_r = [20.7f32]; // 20.7 / cos(75 deg) ~= 80% SunZ-normalized cloud reflectance
    let raw_g = [40.0f32];
    let raw_b = [40.0f32];
    let mut bands = composat::compositor::BandTileMap::new();
    bands.insert(b03.clone(), &raw_r);
    bands.insert(b02.clone(), &raw_g);
    bands.insert(b01.clone(), &raw_b);
    let ctx = composat::compositor::CompositeContext {
        tile_width: 1,
        tile_height: 1,
        angles: Some(&angles),
        rayleigh: Some(&fallback),
        ..Default::default()
    };
    let mut scratch = composat::compositor::CompositeScratch::new();
    let mut out = [0u8; 4];
    composat::compositor::evaluate_composite_tile_with_context(
        recipe,
        &bands,
        ctx,
        PixelFormat::Rgba8,
        &mut scratch,
        &mut out,
    )
    .unwrap();
    let r_sunz = sunz_correct_pixel(raw_r[0], 75.0, SunZenithConfig::default());
    let ray_b = fallback.get(&b01).unwrap().reflectance_pct(75.0, 20.0, 90.0);
    let expected_b = raw_b[0] - ray_b * cloud_attenuation_weight(r_sunz, 20.0);
    let unnorm_b = raw_b[0] - ray_b * cloud_attenuation_weight(raw_r[0], 20.0);
    assert!(
        (scratch.b[0] - expected_b).abs() < 1e-4,
        "got {}, expected {expected_b}",
        scratch.b[0]
    );
    assert!(
        (scratch.b[0] - unnorm_b).abs() > 1.0,
        "standalone rayleigh_corrected should differ markedly from un-normalized cloud attenuation"
    );
}

#[test]
fn test_scene_caches_rayleigh_luts_and_reuses_across_calls() {
    let tmp = TempDir::new().unwrap();
    let hsd_dir = tmp.path().join("hsd");
    let lut_dir = tmp.path().join("luts");
    let out_dir = tmp.path().join("out");
    std::fs::create_dir_all(&hsd_dir).unwrap();
    std::fs::create_dir_all(&lut_dir).unwrap();
    std::fs::create_dir_all(&out_dir).unwrap();

    let w_hi = 64u16;
    let h_hi = 64u16;
    let w_lo = 32u16;
    let h_lo = 32u16;
    let b01 = vec![15u16; (w_lo as usize) * (h_lo as usize)];
    let b02 = vec![15u16; (w_lo as usize) * (h_lo as usize)];
    let b03 = vec![20u16; (w_hi as usize) * (h_hi as usize)];
    let b04 = vec![25u16; (w_lo as usize) * (h_lo as usize)];

    write_synth_vnir_bz2(&hsd_dir, "B01.DAT.bz2", 1, 0.4706, w_lo, h_lo, 40_932_550, 16.5, &b01);
    write_synth_vnir_bz2(&hsd_dir, "B02.DAT.bz2", 2, 0.5100, w_lo, h_lo, 40_932_550, 16.5, &b02);
    write_synth_vnir_bz2(&hsd_dir, "B03.DAT.bz2", 3, 0.6391, w_hi, h_hi, 81_865_100, 32.5, &b03);
    write_synth_vnir_bz2(&hsd_dir, "B04.DAT.bz2", 4, 0.8639, w_lo, h_lo, 40_932_550, 16.5, &b04);

    for (band, val) in [("B01", 4.0f32), ("B02", 3.0f32), ("B03", 2.0f32)] {
        let lut = RayleighLut::new(
            "us-standard",
            "ahi",
            band,
            0,
            vec![1.0, 5.0],
            vec![1.0, 5.0],
            vec![0.0, 180.0],
            vec![val; 8],
        )
        .unwrap();
        lut.write_to_file(lut_dir.join(format!("ahi_{band}_us-standard.rlut")))
            .unwrap();
    }

    let scene = Scene::from_hsd_dir(&hsd_dir).unwrap().with_lut_dir(&lut_dir);
    let base_opts = RenderOptions {
        layout: TiffLayout::Tiled {
            tile_width: 32,
            tile_height: 32,
        },
        compression: Compression::Deflate,
        format: PixelFormat::Rgba8.into(),
        rayleigh_mode: RayleighMode::LutRequired,
        threads: 2,
        ..Default::default()
    };

    let out1 = out_dir.join("out1.tif");
    let rep1 = scene.render("true_color", &out1, &base_opts).unwrap();
    assert!(!rep1.used_analytic_rayleigh);
    let expected_img = decode_u8_tiff(&out1);

    // Overwrite all .rlut files with corrupt bytes; any subsequent disk read fails immediately.
    for band in ["B01", "B02", "B03"] {
        std::fs::write(lut_dir.join(format!("ahi_{band}_us-standard.rlut")), b"CORRUPT").unwrap();
    }

    // Consecutive render() calls with cached LUTs and same pool size.
    let out2 = out_dir.join("out2.tif");
    let out3 = out_dir.join("out3.tif");
    let batch_reports = [
        scene.render("true_color", &out2, &base_opts).unwrap(),
        scene.render("true_color", &out3, &base_opts).unwrap(),
    ];
    for rep in &batch_reports {
        assert!(!rep.used_analytic_rayleigh);
        assert_eq!(decode_u8_tiff(&rep.output_path), expected_img);
    }

    // render() with a different thread count still reuses cached LUTs.
    let out4 = out_dir.join("out4.tif");
    let rep4 = scene
        .render(
            "true_color",
            &out4,
            &RenderOptions {
                threads: 3,
                ..base_opts.clone()
            },
        )
        .unwrap();
    assert!(!rep4.used_analytic_rayleigh);
    assert_eq!(decode_u8_tiff(&out4), expected_img);

    // Switching RayleighMode bypasses LutRequired cache entries.
    let out_analytic = out_dir.join("out_analytic.tif");
    let rep_analytic = scene
        .render(
            "true_color",
            &out_analytic,
            &RenderOptions {
                rayleigh_mode: RayleighMode::AnalyticOnly,
                ..base_opts.clone()
            },
        )
        .unwrap();
    assert!(rep_analytic.used_analytic_rayleigh);

    // clear_cache() invalidates the Rayleigh LUT cache so the corrupt files on disk are hit.
    scene.clear_cache();
    let out_after_clear = out_dir.join("out_after_clear.tif");
    let err = scene.render("true_color", &out_after_clear, &base_opts);
    assert!(err.is_err(), "expected error reading corrupted .rlut after clear_cache()");
}

#[test]
fn test_rayleigh_and_sunz_non_finite_and_limit_guards() {
    use composat::modifier::{
        rayleigh_correct_slice, sunz_reduce_pixel, RayleighSource, SunZenithReducerConfig,
    };
    use std::sync::Arc;

    // 1. RayleighLut::new rejects NaN / +Inf / -Inf in reflectance.
    let axis2 = vec![1.0f32, 2.0];
    let azi2 = vec![0.0f32, 180.0];
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut refl = vec![5.0f32; 8];
        refl[3] = bad;
        let err = RayleighLut::new(
            "us-standard",
            "ahi",
            "B01",
            0,
            axis2.clone(),
            axis2.clone(),
            azi2.clone(),
            refl,
        )
        .expect_err("must reject non-finite reflectance");
        assert!(err.to_string().contains("non-finite"), "err={err}");
    }

    // 2. RayleighLut::interpolate & Analytic reflectance_pct reject ±Inf angles.
    let lut = RayleighLut::new(
        "us-standard",
        "ahi",
        "B01",
        0,
        axis2.clone(),
        axis2,
        azi2,
        vec![5.0f32; 8],
    )
    .unwrap();
    let analytic = RayleighSource::Analytic { optical_depth: 0.1 };
    let lut_src = RayleighSource::Lut(Arc::new(lut.clone()));

    for inf in [f32::INFINITY, f32::NEG_INFINITY] {
        assert!(lut.interpolate(inf, 20.0, 45.0).is_nan());
        assert!(lut.interpolate(20.0, inf, 45.0).is_nan());
        assert!(lut.interpolate(20.0, 20.0, inf).is_nan());

        assert!(analytic.reflectance_pct(inf, 20.0, 45.0).is_nan());
        assert!(analytic.reflectance_pct(20.0, inf, 45.0).is_nan());
        assert!(analytic.reflectance_pct(20.0, 20.0, inf).is_nan());
    }

    // 3. rayleigh_correct_slice outputs NaN when reflectance or any angle is ±Inf.
    let src = [10.0, f32::INFINITY, f32::NEG_INFINITY, 10.0, 10.0, 10.0];
    let angles = composat::geo::TileAngles {
        width: 6,
        height: 1,
        sun_zenith: vec![30.0, 30.0, 30.0, f32::INFINITY, 30.0, 30.0],
        sat_zenith: vec![20.0, 20.0, 20.0, 20.0, f32::NEG_INFINITY, 20.0],
        relative_azimuth: vec![45.0, 45.0, 45.0, 45.0, 45.0, f32::INFINITY],
        latitude: vec![0.0; 6],
    };
    let mut dst = [0.0f32; 6];
    rayleigh_correct_slice(
        &src,
        None,
        &angles,
        &lut_src,
        RayleighConfig::default(),
        &mut dst,
    );
    assert!(dst[0].is_finite(), "pixel 0 should remain finite");
    for (i, &val) in dst.iter().enumerate().skip(1) {
        assert!(val.is_nan(), "pixel {i} expected NaN, got {val}");
    }

    // 4. sunz_correct_pixel guards correction_limit_deg >= 90, non-finite limits, and ±Inf inputs.
    for bad_lim in [90.0f32, 95.0, f32::NAN, f32::INFINITY] {
        let cfg = SunZenithConfig {
            correction_limit_deg: bad_lim,
            max_sza_deg: None,
        };
        assert!(sunz_correct_pixel(20.0, 30.0, cfg).is_nan(), "bad_lim={bad_lim}");
        assert!(sunz_correct_pixel(20.0, 92.0, cfg).is_nan(), "bad_lim={bad_lim}");
    }
    let bad_max_cfg = SunZenithConfig {
        correction_limit_deg: 88.0,
        max_sza_deg: Some(f32::INFINITY),
    };
    assert!(sunz_correct_pixel(20.0, 90.0, bad_max_cfg).is_nan());

    let default_cfg = SunZenithConfig::default();
    for inf in [f32::INFINITY, f32::NEG_INFINITY] {
        assert!(sunz_correct_pixel(inf, 30.0, default_cfg).is_nan());
        assert!(sunz_correct_pixel(20.0, inf, default_cfg).is_nan());
    }

    // 5. sunz_reduce_pixel rejects ±Inf inputs, non-finite config fields, and strength <= 0.
    let rcfg = SunZenithReducerConfig::default();
    for inf in [f32::INFINITY, f32::NEG_INFINITY] {
        assert!(sunz_reduce_pixel(inf, 85.0, rcfg).is_nan());
        assert!(sunz_reduce_pixel(20.0, inf, rcfg).is_nan());
    }
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let bad_lim = SunZenithReducerConfig {
            correction_limit_deg: bad,
            ..rcfg
        };
        let bad_max = SunZenithReducerConfig {
            max_sza_deg: bad,
            ..rcfg
        };
        let bad_str = SunZenithReducerConfig {
            strength: bad,
            ..rcfg
        };
        for sza in [50.0f32, 85.0, 95.0] {
            assert!(sunz_reduce_pixel(20.0, sza, bad_lim).is_nan(), "bad_lim={bad} sza={sza}");
            assert!(sunz_reduce_pixel(20.0, sza, bad_max).is_nan(), "bad_max={bad} sza={sza}");
            assert!(sunz_reduce_pixel(20.0, sza, bad_str).is_nan(), "bad_str={bad} sza={sza}");
        }
    }
    for bad_s in [0.0f32, -1.0] {
        let bad_str = SunZenithReducerConfig {
            strength: bad_s,
            ..rcfg
        };
        for sza in [50.0f32, 85.0, 95.0] {
            assert!(
                sunz_reduce_pixel(20.0, sza, bad_str).is_nan(),
                "strength={bad_s} sza={sza}"
            );
        }
    }
    let inverted_rcfg = SunZenithReducerConfig {
        correction_limit_deg: 85.0,
        max_sza_deg: 80.0,
        strength: 1.3,
    };
    assert_eq!(sunz_reduce_pixel(20.0, 85.0, inverted_rcfg), 0.0);
    assert_eq!(sunz_reduce_pixel(20.0, 90.0, inverted_rcfg), 0.0);
    let eq_rcfg = SunZenithReducerConfig {
        correction_limit_deg: 85.0,
        max_sza_deg: 85.0,
        strength: 1.3,
    };
    assert_eq!(sunz_reduce_pixel(20.0, 85.0, eq_rcfg), 0.0);
}
