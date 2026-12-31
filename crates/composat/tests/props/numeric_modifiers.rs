//! Group 1: Numerical totality, divide-by-zero guards, modifier reuse, and twilight blending.
//! Covers historical fixes: `94fc117`, `c85f118`, `a35186c`, `85f25cd`, `9ca16e2`, `3dc7864`, `f8da7cd`.

use proptest::prelude::*;

use composat::band::BandKey;
use composat::compositor::{
    evaluate_composite_tile_with_context, BandTileMap, CompositeContext, CompositeScratch,
};
use composat::enhancer::{
    apply_enhancement_in_place, cira_stretch_pixel, encode_rgb_tile, encode_scalar_tile,
    quantize_unit_to_u8, ChannelStretch, PixelFormat, RgbEnhancement, ScalarEnhancement,
    CIRA_MIN_REFLECTANCE,
};
use composat::geo::TileAngles;
use composat::modifier::{
    analytic_rayleigh_optical_depth, cloud_attenuation_weight, high_zenith_reduction,
    nir_reflectance_pixel, rayleigh_correct_slice, sunz_correct_pixel, sunz_reduce_pixel,
    NirReflectanceConfig, RayleighConfig, RayleighSource, SunZenithConfig, SunZenithReducerConfig,
};
use composat::recipe::{
    ChannelExpr, CompositeKind, CompositeRecipe, DayNightSpec, ModifierKind, NightChannelSpec,
    NightIrAlphaSpec, NightLayerSpec, SharpenSpec, TrueColorBandSpec, TrueColorGreenSpec,
    TrueColorSpec,
};
use composat::band::CalibrationTarget;

use super::any_f32_special;

fn single_angle_tile(sunz: f32) -> TileAngles {
    TileAngles {
        width: 1,
        height: 1,
        sun_zenith: vec![sunz],
        sat_zenith: vec![20.0],
        relative_azimuth: vec![45.0],
        latitude: vec![10.0],
    }
}

fn minimal_true_color(
    red_mods: Vec<ModifierKind>,
    blue_mods: Vec<ModifierKind>,
    green: TrueColorGreenSpec,
    sharpen: SharpenSpec,
) -> TrueColorSpec {
    TrueColorSpec {
        red: TrueColorBandSpec {
            band: BandKey::new("B03"),
            modifiers: red_mods,
        },
        green,
        blue: TrueColorBandSpec {
            band: BandKey::new("B01"),
            modifiers: blue_mods,
        },
        atmosphere: "us-standard".to_string(),
        sunz: SunZenithConfig {
            correction_limit_deg: 85.0,
            max_sza_deg: Some(95.0),
        },
        sunz_reducer: SunZenithReducerConfig::default(),
        rayleigh: RayleighConfig::default(),
        sharpen,
        enhancement: RgbEnhancement::PerChannel {
            red: ChannelStretch::new(0.0, 100.0, 1.0),
            green: ChannelStretch::new(0.0, 100.0, 1.0),
            blue: ChannelStretch::new(0.0, 100.0, 1.0),
        },
    }
}

proptest! {
    #[test]
    fn stretch_is_total_and_bounded(
        min in any_f32_special(),
        max in any_f32_special(),
        gamma in any_f32_special(),
        v in any_f32_special(),
    ) {
        let out = ChannelStretch::new(min, max, gamma).apply_pixel(v);
        let invalid_params = !min.is_finite()
            || !max.is_finite()
            || !gamma.is_finite()
            || gamma <= 0.0
            || !(max - min).is_finite()
            || !(1.0 / (max - min)).is_finite()
            || !(1.0 / gamma).is_finite();
        if !v.is_finite() || invalid_params {
            prop_assert!(out.is_nan(), "expected NaN for min={min}, max={max}, gamma={gamma}, v={v}, got {out}");
        } else {
            prop_assert!((0.0..=1.0).contains(&out), "out of [0,1]: {out}");
        }
    }

    #[test]
    fn sunz_guards_never_panic_or_emit_inf(
        refl in any_f32_special(),
        sza in any_f32_special(),
        limit in any_f32_special(),
        max_sza in any_f32_special(),
        strength in any_f32_special(),
        use_max in any::<bool>(),
    ) {
        let cfg = SunZenithConfig {
            correction_limit_deg: limit,
            max_sza_deg: if use_max { Some(max_sza) } else { None },
        };
        let out = sunz_correct_pixel(refl, sza, cfg);
        prop_assert!(!out.is_infinite(), "sunz_correct_pixel emitted inf: {out}");
        if !refl.is_finite() || !sza.is_finite() || !limit.is_finite() || limit >= 90.0 {
            prop_assert!(out.is_nan());
        }

        let rcfg = SunZenithReducerConfig {
            correction_limit_deg: limit,
            max_sza_deg: max_sza,
            strength,
        };
        let rout = sunz_reduce_pixel(refl, sza, rcfg);
        prop_assert!(!rout.is_infinite(), "sunz_reduce_pixel emitted inf: {rout}");
        if !refl.is_finite() || !sza.is_finite() || !limit.is_finite() || !max_sza.is_finite() || !strength.is_finite() || strength <= 0.0 {
            prop_assert!(rout.is_nan(), "expected NaN for sunz_reduce_pixel, got {rout}");
        } else if sza >= limit && (sza >= max_sza || !(max_sza - limit).is_finite() || max_sza <= limit) {
            prop_assert_eq!(rout, 0.0);
        }
    }

    #[test]
    fn rayleigh_analytic_and_weights_are_bounded(
        sunz in any_f32_special(),
        satz in any_f32_special(),
        azi in any_f32_special(),
        wl_um in 0.35_f64..2.0,
        redband in any_f32_special(),
        threshold in any_f32_special(),
        lim_lo in any_f32_special(),
        lim_hi in any_f32_special(),
        strength in any_f32_special(),
    ) {
        let src = RayleighSource::Analytic {
            optical_depth: analytic_rayleigh_optical_depth(wl_um),
        };
        let r = src.reflectance_pct(sunz, satz, azi);
        if !sunz.is_finite() || !satz.is_finite() || !azi.is_finite() {
            prop_assert!(r.is_nan());
        } else {
            prop_assert!((0.0..=100.0).contains(&r), "rayleigh out of [0,100]: {r}");
        }

        let wc = cloud_attenuation_weight(redband, threshold);
        prop_assert!((0.0..=1.0).contains(&wc), "cloud weight out of [0,1]: {wc}");

        let cfg = RayleighConfig {
            redband_threshold_pct: threshold,
            reduce_lim_low_deg: lim_lo,
            reduce_lim_high_deg: lim_hi,
            reduce_strength: strength,
        };
        let wz = high_zenith_reduction(sunz, cfg);
        prop_assert!((0.0..=1.0).contains(&wz), "high zenith weight out of [0,1]: {wz}");

        let angles = TileAngles {
            width: 1,
            height: 1,
            sun_zenith: vec![sunz],
            sat_zenith: vec![satz],
            relative_azimuth: vec![azi],
            latitude: vec![0.0],
        };
        let mut dst = [0.0_f32];
        rayleigh_correct_slice(&[50.0], Some(&[redband]), &angles, &src, cfg, &mut dst);
        prop_assert!(!dst[0].is_infinite(), "rayleigh_correct_slice emitted inf: {}", dst[0]);
        if !sunz.is_finite() || !satz.is_finite() || !azi.is_finite() {
            prop_assert!(dst[0].is_nan());
        }
    }

    #[test]
    fn nir_refl_esd_scaling_and_totality(
        bt39 in 275.0_f32..320.0,
        bt11 in 260.0_f32..295.0,
        sunz in 10.0_f32..70.0,
        d1 in 0.96_f64..1.00,
        d2 in 1.005_f64..1.05,
    ) {
        let cfg = NirReflectanceConfig::default();
        let r1 = nir_reflectance_pixel(bt39, bt11, None, sunz, 3.885, d1, cfg);
        let r2 = nir_reflectance_pixel(bt39, bt11, None, sunz, 3.885, d2, cfg);
        prop_assert!(!r1.is_infinite() && !r2.is_infinite());
        if r1.is_finite() && r2.is_finite() && r1 > 0.0 && r2 > 0.0 {
            prop_assert!(
                r2 > r1,
                "larger Earth-Sun distance must yield strictly higher reflectance: d1={d1} r1={r1}, d2={d2} r2={r2}"
            );
        }
    }

    #[test]
    fn twilight_blend_preserves_valid_side(
        sunz in 78.0_f32..89.0,
        day_val in 15.0_f32..85.0,
        night_val in 210.0_f32..290.0,
        nan_on_day in any::<bool>(),
    ) {
        let stretch = ChannelStretch::new(0.0, 100.0, 1.0);
        let n_stretch = ChannelStretch::new(200.0, 300.0, 1.0);
        let day = minimal_true_color(
            vec![],
            vec![],
            TrueColorGreenSpec::Single(TrueColorBandSpec {
                band: BandKey::new("B02"),
                modifiers: vec![],
            }),
            SharpenSpec::default(),
        );
        let night = NightLayerSpec::NightIrAlpha(NightIrAlphaSpec {
            red: NightChannelSpec { expr: ChannelExpr::Band(BandKey::new("B13")), stretch: n_stretch },
            green: NightChannelSpec { expr: ChannelExpr::Band(BandKey::new("B13")), stretch: n_stretch },
            blue: NightChannelSpec { expr: ChannelExpr::Band(BandKey::new("B13")), stretch: n_stretch },
            alpha: NightChannelSpec { expr: ChannelExpr::Band(BandKey::new("B13")), stretch: ChannelStretch::new(100.0, 101.0, 1.0) },
            background_rgb: [0.2, 0.4, 0.6],
        });
        let recipe = CompositeRecipe {
            name: "twilight_prop".to_string(),
            description: String::new(),
            native_resolution_m: None,
            calibration: CalibrationTarget::Physical,
            kind: CompositeKind::DayNight(DayNightSpec {
                day,
                night,
                lim_low_deg: 75.0,
                lim_high_deg: 90.0,
            }),
        };

        let d = if nan_on_day { [f32::NAN] } else { [day_val] };
        let n = if nan_on_day { [night_val] } else { [f32::NAN] };
        let mut bands = BandTileMap::new();
        bands.insert(BandKey::new("B01"), &d);
        bands.insert(BandKey::new("B02"), &d);
        bands.insert(BandKey::new("B03"), &d);
        bands.insert(BandKey::new("B13"), &n);

        let angles = single_angle_tile(sunz);
        let ctx = CompositeContext {
            tile_width: 1,
            tile_height: 1,
            angles: Some(&angles),
            ..CompositeContext::default()
        };
        let mut scratch = CompositeScratch::new();
        let mut out = [0u8; 4];
        evaluate_composite_tile_with_context(&recipe, &bands, ctx, PixelFormat::Rgba8, &mut scratch, &mut out)
            .unwrap();

        prop_assert_eq!(out[3], 255, "single valid side must stay opaque in twilight");
        if nan_on_day {
            let expected = (n_stretch.apply_pixel(night_val) * 255.0 + 0.5) as u8;
            prop_assert_eq!(out[0], expected);
        } else {
            let expected = (stretch.apply_pixel(day_val) * 255.0 + 0.5) as u8;
            prop_assert_eq!(out[0], expected);
        }

        // Both valid in twilight -> opaque blend between day & night; pure day/night/both-NaN edges.
        let day_arr = [day_val];
        let night_arr = [night_val];
        let nan_arr = [f32::NAN];
        let mut both = BandTileMap::new();
        both.insert(BandKey::new("B01"), &day_arr);
        both.insert(BandKey::new("B02"), &day_arr);
        both.insert(BandKey::new("B03"), &day_arr);
        both.insert(BandKey::new("B13"), &night_arr);
        evaluate_composite_tile_with_context(&recipe, &both, ctx, PixelFormat::Rgba8, &mut scratch, &mut out).unwrap();
        let dv = (stretch.apply_pixel(day_val) * 255.0 + 0.5) as u8;
        let nv = (n_stretch.apply_pixel(night_val) * 255.0 + 0.5) as u8;
        prop_assert_eq!(out[3], 255);
        prop_assert!(out[0] >= dv.min(nv).saturating_sub(1) && out[0] <= dv.max(nv).saturating_add(1));

        let mut none_b = BandTileMap::new();
        none_b.insert(BandKey::new("B01"), &nan_arr);
        none_b.insert(BandKey::new("B02"), &nan_arr);
        none_b.insert(BandKey::new("B03"), &nan_arr);
        none_b.insert(BandKey::new("B13"), &nan_arr);
        evaluate_composite_tile_with_context(&recipe, &none_b, ctx, PixelFormat::Rgba8, &mut scratch, &mut out).unwrap();
        prop_assert_eq!(out[3], 0);

        for (edge_sza, d_ok) in [(40.0_f32, true), (95.0_f32, false)] {
            let ea = single_angle_tile(edge_sza);
            let ectx = CompositeContext { tile_width: 1, tile_height: 1, angles: Some(&ea), ..CompositeContext::default() };
            let mut bm = BandTileMap::new();
            let v_day: &[f32] = if d_ok { &day_arr } else { &nan_arr };
            let v_night: &[f32] = if d_ok { &nan_arr } else { &night_arr };
            bm.insert(BandKey::new("B01"), v_day);
            bm.insert(BandKey::new("B02"), v_day);
            bm.insert(BandKey::new("B03"), v_day);
            bm.insert(BandKey::new("B13"), v_night);
            evaluate_composite_tile_with_context(&recipe, &bm, ectx, PixelFormat::Rgba8, &mut scratch, &mut out).unwrap();
            prop_assert_eq!(out[3], 255);
            prop_assert_eq!(out[0], if d_ok { dv } else { nv });
        }
    }

    #[test]
    fn synthetic_and_hybrid_green_check_modifiers_before_reuse(
        raw_r in 5.0_f32..30.0,
        raw_b in 5.0_f32..30.0,
        raw_n in 5.0_f32..30.0,
        sunz in 30.0_f32..75.0,
        use_hybrid in any::<bool>(),
    ) {
        // Red & blue have NO SunZ modifier, while the green variant requests SunzCorrected.
        let green = if use_hybrid {
            TrueColorGreenSpec::NdviHybridGreen {
                base: BandKey::new("B02"),
                red: BandKey::new("B03"),
                nir: BandKey::new("B04"),
                ndvi_min: 0.0,
                ndvi_max: 1.0,
                limits: [0.15, 0.05],
                strength: 0.15,
                modifiers: vec![ModifierKind::SunzCorrected],
            }
        } else {
            TrueColorGreenSpec::SyntheticGreen {
                red: BandKey::new("B03"),
                blue: BandKey::new("B01"),
                nir: BandKey::new("B04"),
                weights: [0.45, 0.10, 0.45],
                modifiers: vec![ModifierKind::SunzCorrected],
            }
        };
        let recipe = CompositeRecipe {
            name: "syn_mod_check".to_string(),
            description: String::new(),
            native_resolution_m: None,
            calibration: CalibrationTarget::Physical,
            kind: CompositeKind::TrueColor(minimal_true_color(vec![], vec![], green, SharpenSpec::default())),
        };

        let r_arr = [raw_r];
        let g_arr = [raw_r];
        let b_arr = [raw_b];
        let n_arr = [raw_n];
        let mut bands = BandTileMap::new();
        bands.insert(BandKey::new("B03"), &r_arr);
        bands.insert(BandKey::new("B02"), &g_arr);
        bands.insert(BandKey::new("B01"), &b_arr);
        bands.insert(BandKey::new("B04"), &n_arr);

        let angles = single_angle_tile(sunz);
        let ctx = CompositeContext {
            tile_width: 1,
            tile_height: 1,
            angles: Some(&angles),
            ..CompositeContext::default()
        };
        let mut scratch = CompositeScratch::new();
        let mut out = [0u8; 4];
        evaluate_composite_tile_with_context(&recipe, &bands, ctx, PixelFormat::Rgba8, &mut scratch, &mut out)
            .unwrap();

        let cfg = SunZenithConfig { correction_limit_deg: 85.0, max_sza_deg: Some(95.0) };
        let cr = sunz_correct_pixel(raw_r, sunz, cfg);
        let cb = sunz_correct_pixel(raw_b, sunz, cfg);
        let cn = sunz_correct_pixel(raw_n, sunz, cfg);
        if !use_hybrid {
            let expected_g = 0.45 * cr + 0.10 * cn + 0.45 * cb;
            let exp_u8 = (expected_g.clamp(0.0, 100.0) / 100.0 * 255.0 + 0.5) as u8;
            prop_assert!((out[1] as i16 - exp_u8 as i16).abs() <= 1, "got {}, expected {}", out[1], exp_u8);
        } else {
            // Hybrid green must differ from raw un-corrected baseline whenever SunZ scales > 1.
            let raw_recipe = CompositeRecipe {
                name: "syn_mod_raw".to_string(),
                description: String::new(),
                native_resolution_m: None,
                calibration: CalibrationTarget::Physical,
                kind: CompositeKind::TrueColor(minimal_true_color(
                    vec![],
                    vec![],
                    TrueColorGreenSpec::NdviHybridGreen {
                        base: BandKey::new("B02"),
                        red: BandKey::new("B03"),
                        nir: BandKey::new("B04"),
                        ndvi_min: 0.0,
                        ndvi_max: 1.0,
                        limits: [0.15, 0.05],
                        strength: 0.15,
                        modifiers: vec![],
                    },
                    SharpenSpec::default(),
                )),
            };
            let mut out_raw = [0u8; 4];
            evaluate_composite_tile_with_context(&raw_recipe, &bands, ctx, PixelFormat::Rgba8, &mut scratch, &mut out_raw).unwrap();
            prop_assert!(out[1] >= out_raw[1], "SunZ-corrected hybrid green {} < raw {}", out[1], out_raw[1]);
        }
    }

    #[test]
    fn enhancer_batch_matches_f64_reference_within_sub_lsb(
        min in -50.0_f32..50.0,
        span in 0.5_f32..150.0,
        invert in any::<bool>(),
        gamma in 0.2_f32..5.0,
        len in 1usize..65,
        raw in prop::collection::vec(prop_oneof![
            -20.0_f32..140.0,
            Just(f32::from_bits(1)),
            Just(f32::NAN),
            Just(f32::INFINITY),
            Just(f32::NEG_INFINITY),
        ], 1..65),
    ) {
        let n = len.min(raw.len());
        let (s_min, s_max) = if invert { (min + span, min) } else { (min, min + span) };
        let s = ChannelStretch::new(s_min, s_max, gamma);
        let rv = &raw[..n];
        let mut gv = rv.to_vec();
        gv.reverse();
        let bv: Vec<f32> = rv.iter().map(|&v| if v.is_finite() { v * 0.5 + 10.0 } else { v }).collect();

        let ref_stretch = |v: f32| -> f32 {
            let t = (((v as f64) - (s_min as f64)) / ((s_max - s_min) as f64)).clamp(0.0, 1.0);
            t.powf(1.0 / (gamma as f64)).clamp(0.0, 1.0) as f32
        };
        let ref_cira = |v: f32| -> f32 {
            let x = (v as f64) * 0.01;
            let min_r = CIRA_MIN_REFLECTANCE as f64;
            if x <= min_r { 0.0 } else {
                let lr = min_r.log10();
                ((x.log10() - lr) / ((1.0 - lr) * 0.75)).clamp(0.0, 1.0) as f32
            }
        };

        let enh = RgbEnhancement::PerChannel { red: s, green: s, blue: s };
        let (mut ri, mut gi, mut bi) = (rv.to_vec(), gv.clone(), bv.clone());
        apply_enhancement_in_place(&mut ri, &mut gi, &mut bi, &enh);
        let mut rgba = vec![0u8; n * 4];
        encode_rgb_tile(rv, &gv, &bv, &enh, PixelFormat::Rgba8, &mut rgba);
        let mut gray = vec![0u8; n];
        encode_scalar_tile(rv, &ScalarEnhancement::Linear(s), PixelFormat::Gray8 { nodata: 7 }, &mut gray);

        for i in 0..n {
            if rv[i].is_finite() {
                let er = ref_stretch(rv[i]);
                prop_assert!((ri[i] - er).abs() < 1e-4, "gamma={gamma} v={} got={} exp={er}", rv[i], ri[i]);
                let eq = quantize_unit_to_u8(er);
                prop_assert!((gray[i] as i16 - eq as i16).abs() <= 1);
            } else {
                prop_assert!(ri[i].is_nan());
                prop_assert_eq!(gray[i], 7);
            }
            if rv[i].is_finite() && gv[i].is_finite() && bv[i].is_finite() {
                let eq = quantize_unit_to_u8(ref_stretch(rv[i]));
                prop_assert!((rgba[i * 4] as i16 - eq as i16).abs() <= 1);
                prop_assert_eq!(rgba[i * 4 + 3], 255);
            } else {
                prop_assert_eq!(&rgba[i * 4..i * 4 + 4], &[0, 0, 0, 0]);
            }
        }

        let mut cira_rgba = vec![0u8; n * 4];
        encode_rgb_tile(rv, &gv, &bv, &RgbEnhancement::CiraStretch, PixelFormat::Rgba8, &mut cira_rgba);
        for i in 0..n {
            if rv[i].is_finite() {
                prop_assert!((cira_stretch_pixel(rv[i]) - ref_cira(rv[i])).abs() < 1e-5);
            }
            if rv[i].is_finite() && gv[i].is_finite() && bv[i].is_finite() {
                let eq = quantize_unit_to_u8(ref_cira(rv[i]));
                prop_assert!((cira_rgba[i * 4] as i16 - eq as i16).abs() <= 1);
                prop_assert_eq!(cira_rgba[i * 4 + 3], 255);
            } else {
                prop_assert_eq!(&cira_rgba[i * 4..i * 4 + 4], &[0, 0, 0, 0]);
            }
        }
    }

    #[test]
    fn rayleigh_coarse_matches_exact_on_smooth_tiles(
        w in 4usize..40,
        h in 4usize..40,
        base_sunz in 12.0_f32..75.0,
        base_satz in 12.0_f32..65.0,
        base_azi in 10.0_f32..165.0,
        d_sunz in -0.1_f32..0.1,
        d_satz in -0.1_f32..0.1,
        d_azi in -0.15_f32..0.15,
        wl_um in 0.44_f64..0.70,
        reduce_strength in 0.0_f32..0.8,
        use_red in any::<bool>(),
        inject_nan in any::<bool>(),
    ) {
        let n = w * h;
        let mut sun_zenith = Vec::with_capacity(n);
        let mut sat_zenith = Vec::with_capacity(n);
        let mut relative_azimuth = Vec::with_capacity(n);
        let mut src = Vec::with_capacity(n);
        let mut red = Vec::with_capacity(n);
        for y in 0..h {
            for x in 0..w {
                let (fx, fy) = (x as f32, y as f32);
                sun_zenith.push((base_sunz + d_sunz * fx + 0.5 * d_sunz * fy).clamp(0.0, 95.0));
                sat_zenith.push((base_satz + d_satz * fy + 0.5 * d_satz * fx).clamp(0.0, 85.0));
                relative_azimuth.push((base_azi + d_azi * (fx - fy)).clamp(0.0, 180.0));
                src.push(15.0 + ((x + y) % 70) as f32);
                red.push(10.0 + ((x * 3 + y) % 85) as f32);
            }
        }
        if inject_nan {
            sun_zenith[(h / 2) * w + (w / 2)] = f32::NAN;
            src[1] = f32::INFINITY;
        }
        let angles = TileAngles {
            width: w,
            height: h,
            sun_zenith,
            sat_zenith,
            relative_azimuth,
            latitude: vec![0.0; n],
        };
        let source = RayleighSource::Analytic {
            optical_depth: analytic_rayleigh_optical_depth(wl_um),
        };
        let cfg = RayleighConfig {
            redband_threshold_pct: 20.0,
            reduce_lim_low_deg: 60.0,
            reduce_lim_high_deg: 90.0,
            reduce_strength,
        };
        let red_opt = if use_red { Some(red.as_slice()) } else { None };
        let mut got = vec![0.0f32; n];
        rayleigh_correct_slice(&src, red_opt, &angles, &source, cfg, &mut got);

        for i in 0..n {
            let v = src[i];
            let (sz, vz, az) = (angles.sun_zenith[i], angles.sat_zenith[i], angles.relative_azimuth[i]);
            let exp = if !v.is_finite() || !sz.is_finite() || !vz.is_finite() || !az.is_finite() {
                f32::NAN
            } else {
                let r = source.reflectance_pct(sz, vz, az);
                let wc = match red_opt {
                    Some(rb) => cloud_attenuation_weight(rb[i], cfg.redband_threshold_pct),
                    None => 1.0,
                };
                v - r * wc * high_zenith_reduction(sz, cfg)
            };
            prop_assert_eq!(got[i].is_nan(), exp.is_nan(), "NaN mismatch at {}", i);
            if exp.is_finite() {
                prop_assert!((got[i] - exp).abs() <= 0.02, "at {i}: got={} exp={exp}", got[i]);
            }
        }
    }
}

#[test]
fn external_sharpen_guide_applies_solar_modifiers() {
    // Compare sharpening using an external guide band that has identical values to B03.
    let raw = [10.0_f32, 30.0, 20.0, 40.0];
    let angles = TileAngles {
        width: 2,
        height: 2,
        sun_zenith: vec![60.0, 60.0, 60.0, 60.0],
        sat_zenith: vec![10.0; 4],
        relative_azimuth: vec![90.0; 4],
        latitude: vec![0.0; 4],
    };
    let make_recipe = |guide: &str| CompositeRecipe {
        name: "sharpen_ext".to_string(),
        description: String::new(),
        native_resolution_m: None,
        calibration: CalibrationTarget::Physical,
        kind: CompositeKind::TrueColor(minimal_true_color(
            vec![ModifierKind::SunzCorrected],
            vec![ModifierKind::SunzCorrected],
            TrueColorGreenSpec::Single(TrueColorBandSpec {
                band: BandKey::new("B02"),
                modifiers: vec![ModifierKind::SunzCorrected],
            }),
            SharpenSpec {
                enabled: true,
                high_res_band: BandKey::new(guide),
                max_ratio: 1.5,
                min_ratio: 0.0,
                min_low_res_refl: 1e-3,
            },
        )),
    };

    let mut bands = BandTileMap::new();
    bands.insert(BandKey::new("B01"), &raw);
    bands.insert(BandKey::new("B02"), &raw);
    bands.insert(BandKey::new("B03"), &raw);
    bands.insert(BandKey::new("B99"), &raw);

    let ctx = CompositeContext {
        tile_width: 2,
        tile_height: 2,
        angles: Some(&angles),
        enable_sharpen: true,
        ..CompositeContext::default()
    };
    let mut scratch = CompositeScratch::new();
    let mut out_red = [0u8; 16];
    let mut out_ext = [0u8; 16];
    evaluate_composite_tile_with_context(&make_recipe("B03"), &bands, ctx, PixelFormat::Rgba8, &mut scratch, &mut out_red).unwrap();
    evaluate_composite_tile_with_context(&make_recipe("B99"), &bands, ctx, PixelFormat::Rgba8, &mut scratch, &mut out_ext).unwrap();
    // GuideChannel::Red leaves R unsharpened while GuideChannel::External sharpens R, G, B.
    // G and B must match identically when the external guide has identical values and receives solar modifiers.
    for i in 0..4 {
        assert_eq!(out_red[i * 4 + 1..i * 4 + 3], out_ext[i * 4 + 1..i * 4 + 3]);
    }
}
