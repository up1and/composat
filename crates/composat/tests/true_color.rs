mod common;


use composat::enhancer::{cira_stretch_pixel, PiecewiseLinearStretch};
use composat::modifier::{
    RayleighBandSet, RayleighLut,
};
use composat::recipe::CompositeKind;
use composat::{
    BandKey, ComposatError, Compression, PixelFormat, RayleighMode, RecipeRegistry, RenderOptions,
    Scene, SensorKind, TiffLayout,
};
use tempfile::TempDir;

use common::hsd::{write_synth_vnir4_and_rluts, write_synth_vnir_bz2};
use common::tiff::{decode_u8_tiff};

#[test]
fn test_cira_and_piecewise_linear_stretches() {
    assert_eq!(cira_stretch_pixel(-5.0), 0.0);
    assert_eq!(cira_stretch_pixel(0.0), 0.0);
    assert_eq!(cira_stretch_pixel(2.23), 0.0);
    assert!(cira_stretch_pixel(f32::NAN).is_nan());

    let c10 = cira_stretch_pixel(10.0);
    let c50 = cira_stretch_pixel(50.0);
    let c100 = cira_stretch_pixel(100.0);
    assert!(0.0 < c10 && c10 < c50 && c50 < c100 && c100 <= 1.0);
    // Exact check for 10%: (log10(0.1) - log10(0.0223)) / ((1 - log10(0.0223)) * 0.75)
    let log_root = 0.0223f32.log10();
    let expected_10 = ((-1.0 - log_root) / ((1.0 - log_root) * 0.75)).clamp(0.0, 1.0);
    assert!((c10 - expected_10).abs() < 1e-6);

    let pw = PiecewiseLinearStretch::crefl_true_color();
    assert!((pw.apply_pixel(0.0) - 0.0).abs() < 1e-6);
    assert!((pw.apply_pixel(100.0) - 1.0).abs() < 1e-6);
    let knot25 = 25.0 / 255.0 * 100.0;
    assert!((pw.apply_pixel(knot25) - 90.0 / 255.0).abs() < 1e-5);
    assert!(pw.apply_pixel(f32::NAN).is_nan());

    // Validate TOML recipe loading of custom `piecewise_linear` and invalid fraction rejection.
    let mut reg = RecipeRegistry::builtin().unwrap();
    reg.load_toml_str(
        r#"
[composites.true_color_crefl]
type = "true_color"
description = "True color with Polar2Grid piecewise linear stretch"
red   = { band = "B03", modifiers = ["sunz_corrected", "rayleigh_corrected"] }
green = { kind = "hybrid_green", base = "B02", nir = "B04", fraction = 0.15, modifiers = ["sunz_corrected", "rayleigh_corrected"] }
blue  = { band = "B01", modifiers = ["sunz_corrected", "rayleigh_corrected"] }
sharpen = { enabled = true, high_res_band = "B03" }
enhancement = { kind = "piecewise_linear" }
"#,
    )
    .unwrap();
    assert!(reg.get("true_color_crefl").is_ok());

    // Invalid fraction rejected.
    let err = reg.load_toml_str(
        r#"
[composites.bad_tc]
type = "true_color"
red   = { band = "B03" }
green = { kind = "hybrid_green", base = "B02", nir = "B04", fraction = 1.5 }
blue  = { band = "B01" }
"#,
    );
    assert!(matches!(err, Err(ComposatError::Recipe(_))));
}

#[test]
fn test_true_color_hybrid_green_and_ratio_sharpening_end_to_end() {
    let tmp = TempDir::new().unwrap();
    let hsd_dir = tmp.path().join("hsd");
    let lut_dir = tmp.path().join("luts");
    let out_dir = tmp.path().join("out");
    std::fs::create_dir_all(&hsd_dir).unwrap();
    std::fs::create_dir_all(&lut_dir).unwrap();
    std::fs::create_dir_all(&out_dir).unwrap();

    // Multi-res synthetic disk centered at sub-satellite point (daytime at 2026-12-25T02:20Z):
    // B03 (0.5 km): 64x64, B01/B02/B04 (1 km): 32x32 covering exact same extent.
    // 20466275 * 2 = 40932550 (1 km) and 81865100 (0.5 km).
    let w_hi = 64u16;
    let h_hi = 64u16;
    let w_lo = 32u16;
    let h_lo = 32u16;

    // Make B03 high-res bright at top-left pixel of each 2x2 cell to test ratio sharpening.
    let mut b03 = vec![20u16; (w_hi as usize) * (h_hi as usize)];
    for y in (0..h_hi as usize).step_by(2) {
        for x in (0..w_hi as usize).step_by(2) {
            b03[y * (w_hi as usize) + x] = 50; // 2x2 mean = 27.5, ratio = 50/27.5 = 1.818 -> clamped to 1.5!
        }
    }
    let b01 = vec![15u16; (w_lo as usize) * (h_lo as usize)];
    let b02 = vec![15u16; (w_lo as usize) * (h_lo as usize)];
    let mut b04 = vec![15u16; (w_lo as usize) * (h_lo as usize)];
    // Right half has strong NIR vegetation signal -> HybridGreen must lift G above B!
    for y in 0..h_lo as usize {
        for x in (w_lo as usize / 2)..(w_lo as usize) {
            b04[y * (w_lo as usize) + x] = 75;
        }
    }

    write_synth_vnir4_and_rluts(&hsd_dir, &lut_dir, w_lo, &b01, &b02, &b03, &b04);

    let scene = Scene::from_hsd_dir(&hsd_dir).unwrap().with_lut_dir(&lut_dir);

    // 1. 500 m true_color -> uses .rlut and enables RatioSharpenedRGB.
    let out_500 = out_dir.join("tc_500.tif");
    let rep_500 = scene
        .render(
            "true_color",
            &out_500,
            &RenderOptions {
                layout: TiffLayout::Tiled {
                    tile_width: 32,
                    tile_height: 32,
                },
                compression: Compression::Deflate,
                format: PixelFormat::Rgba8.into(),
                threads: 2,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!((rep_500.width, rep_500.height), (64, 64));
    assert!(!rep_500.used_analytic_rayleigh);
    assert!(rep_500.sharpened);

    let img_500 = decode_u8_tiff(&out_500);
    let px = |x: usize, y: usize| -> &[u8] {
        let off = (y * 64 + x) * 4;
        &img_500[off..off + 4]
    };
    // Ratio sharpening makes (0,0) brighter than (1,0) on B channel and keeps alpha=255.
    assert_eq!(px(0, 0)[3], 255);
    assert!(px(0, 0)[2] > px(1, 0)[2], "expected sharpened blue px(0,0) > px(1,0): {:?} vs {:?}", px(0, 0), px(1, 0));
    // HybridGreen lifts green on the NIR-bright right half (x=48) vs left half (x=16).
    assert!(px(48, 32)[1] > px(16, 32)[1], "expected HybridGreen lift: {:?} vs {:?}", px(48, 32), px(16, 32));

    // 2. 1 km true_color -> automatically skips ratio sharpening.
    let out_1000 = out_dir.join("tc_1000.tif");
    let rep_1000 = scene
        .render(
            "true_color",
            &out_1000,
            &RenderOptions {
                native_resolution_m: Some(1000),
                layout: TiffLayout::Tiled {
                    tile_width: 32,
                    tile_height: 32,
                },
                compression: Compression::Deflate,
                format: PixelFormat::Rgba8.into(),
                threads: 2,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!((rep_1000.width, rep_1000.height), (32, 32));
    assert!(!rep_1000.sharpened);

    // 3. Custom true_color_raw (SunZ only) works without .rlut files.
    let raw_recipe_path = tmp.path().join("tc_raw.toml");
    std::fs::write(
        &raw_recipe_path,
        r#"
[composites.true_color_raw]
type = "true_color"
native_resolution_m = 1000
red   = { band = "B03", modifiers = ["sunz_corrected"] }
green = { band = "B02", modifiers = ["sunz_corrected"] }
blue  = { band = "B01", modifiers = ["sunz_corrected"] }
sharpen = { enabled = false, high_res_band = "B03" }
enhancement = { kind = "linear", min = 0.0, max = 100.0, gamma = 1.0 }
"#,
    )
    .unwrap();
    let scene_no_lut = Scene::from_hsd_dir(&hsd_dir)
        .unwrap()
        .with_recipes_from_file(&raw_recipe_path)
        .unwrap();
    let out_raw = out_dir.join("tc_raw.tif");
    let rep_raw = scene_no_lut
        .render(
            "true_color_raw",
            &out_raw,
            &RenderOptions {
                layout: TiffLayout::Tiled {
                    tile_width: 32,
                    tile_height: 32,
                },
                compression: Compression::Deflate,
                format: PixelFormat::Rgba8.into(),
                threads: 2,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!((rep_raw.width, rep_raw.height), (32, 32));
    assert!(!rep_raw.used_analytic_rayleigh);
    assert!(!rep_raw.sharpened);
}

#[test]
fn test_sunz_reducer_and_natural_color_blue_sharpening() {
    use composat::modifier::{sunz_reduce_pixel, SunZenithReducerConfig};

    let rcfg = SunZenithReducerConfig::default();
    assert_eq!(sunz_reduce_pixel(42.0, 50.0, rcfg), 42.0);
    assert_eq!(sunz_reduce_pixel(42.0, 79.9, rcfg), 42.0);
    let mid = sunz_reduce_pixel(42.0, 85.0, rcfg);
    assert!(mid > 0.0 && mid < 42.0, "mid={mid}");
    assert_eq!(sunz_reduce_pixel(42.0, 90.0, rcfg), 0.0);
    assert_eq!(sunz_reduce_pixel(42.0, 95.0, rcfg), 0.0);
    assert!(sunz_reduce_pixel(f32::NAN, 85.0, rcfg).is_nan());
    assert!(sunz_reduce_pixel(10.0, f32::NAN, rcfg).is_nan());

    // Natural color: R=B05, G=B04, B=B03 (high-res guide). Verify R and G are sharpened by B03.
    let tmp = TempDir::new().unwrap();
    let hsd_dir = tmp.path().join("hsd");
    let out_dir = tmp.path().join("out");
    std::fs::create_dir_all(&hsd_dir).unwrap();
    std::fs::create_dir_all(&out_dir).unwrap();

    let mut b03 = vec![20u16; 64 * 64];
    for y in (0..64).step_by(2) {
        for x in (0..64).step_by(2) {
            b03[y * 64 + x] = 50; // ratio clamped to 1.5
        }
    }
    let b04 = vec![25u16; 32 * 32];
    let b05 = vec![30u16; 32 * 32];
    write_synth_vnir_bz2(&hsd_dir, "B03.DAT.bz2", 3, 0.6391, 64, 64, 81_865_100, 32.5, &b03);
    write_synth_vnir_bz2(&hsd_dir, "B04.DAT.bz2", 4, 0.8639, 32, 32, 40_932_550, 16.5, &b04);
    write_synth_vnir_bz2(&hsd_dir, "B05.DAT.bz2", 5, 1.6100, 32, 32, 40_932_550, 16.5, &b05);

    let scene = Scene::from_hsd_dir(&hsd_dir).unwrap();
    let out_nat = out_dir.join("natural_color.tif");
    let rep = scene
        .render(
            "natural_color",
            &out_nat,
            &RenderOptions {
                layout: TiffLayout::Tiled {
                    tile_width: 32,
                    tile_height: 32,
                },
                compression: Compression::Deflate,
                format: PixelFormat::Rgba8.into(),
                threads: 2,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!((rep.width, rep.height), (64, 64));
    assert!(rep.sharpened);

    let img = decode_u8_tiff(&out_nat);
    let px = |x: usize, y: usize| -> &[u8] {
        let off = (y * 64 + x) * 4;
        &img[off..off + 4]
    };
    assert_eq!(px(0, 0)[3], 255);
    assert!(
        px(0, 0)[0] > px(1, 0)[0] && px(0, 0)[1] > px(1, 0)[1],
        "expected B03 ratio sharpening on R & G: {:?} vs {:?}",
        px(0, 0),
        px(1, 0)
    );
}

#[test]
fn test_day_night_true_color_ir_and_geo_color_evaluation() {
    use composat::compositor::{
        evaluate_composite_tile_with_context, BandTileMap, CompositeContext, CompositeScratch,
        NightBackground,
    };
    use composat::geo::TileAngles;
    use composat::AreaDefinition;

    let reg = RecipeRegistry::builtin().unwrap();
    let tcn = reg.get("true_color_with_night_ir").unwrap();
    let gc = reg.get("geo_color").unwrap();

    // 4 pixels:
    // 0: Daytime (SZA=30, lat=20)
    // 1: Nighttime warm clear with low cloud (B13=285, B07=280 -> BTD=5, SZA=110, lat=20)
    // 2: Nighttime cold high cloud (B13=200, B07=200 -> noisy B13<230, SZA=110, lat=20)
    // 3: Space mask (NaN angles)
    let b01 = [20.0f32, 0.0, 0.0, f32::NAN];
    let b02 = [25.0f32, 0.0, 0.0, f32::NAN];
    let b03 = [30.0f32, 0.0, 0.0, f32::NAN];
    let b04 = [40.0f32, 0.0, 0.0, f32::NAN]; // also tests NDVIHybridGreen zero-denom at night
    let b07 = [285.0f32, 280.0, 200.0, f32::NAN];
    let b13 = [285.0f32, 285.0, 200.0, f32::NAN];
    let b15 = [283.0f32, 283.0, 200.0, f32::NAN];

    let mut map = BandTileMap::new();
    map.insert(BandKey::new("B01"), &b01);
    map.insert(BandKey::new("B02"), &b02);
    map.insert(BandKey::new("B03"), &b03);
    map.insert(BandKey::new("B04"), &b04);
    map.insert(BandKey::new("B07"), &b07);
    map.insert(BandKey::new("B13"), &b13);
    map.insert(BandKey::new("B15"), &b15);

    let angles = TileAngles {
        width: 4,
        height: 1,
        sun_zenith: vec![30.0, 110.0, 110.0, f32::NAN],
        sat_zenith: vec![15.0, 15.0, 15.0, f32::NAN],
        relative_azimuth: vec![90.0, 90.0, 90.0, f32::NAN],
        latitude: vec![20.0, 20.0, 20.0, f32::NAN],
    };

    let b01_k = BandKey::new("B01");
    let b02_k = BandKey::new("B02");
    let b03_k = BandKey::new("B03");
    let ray = RayleighBandSet::load_for_bands(
        SensorKind::Ahi,
        &[b01_k.clone(), b02_k.clone(), b03_k.clone()],
        "us-standard",
        RayleighMode::LutOrAnalytic,
        None,
        &[
            (b01_k, 0.4706),
            (b02_k, 0.5100),
            (b03_k, 0.6391),
        ],
    )
    .unwrap();

    // Provide a bright amber night background image so night clear pixels reflect it.
    let area = AreaDefinition::from_proj4("bg_test", "EPSG:4326", 4, 1, [100.0, 19.0, 104.0, 21.0])
        .unwrap();
    let bg = NightBackground::from_rgb(
        2,
        2,
        [-180.0, -90.0, 180.0, 90.0],
        vec![200, 100, 20, 200, 100, 20, 200, 100, 20, 200, 100, 20],
    )
    .unwrap();

    let ctx = CompositeContext {
        tile_width: 4,
        tile_height: 1,
        angles: Some(&angles),
        rayleigh: Some(&ray),
        enable_sharpen: false,
        target_area: Some(&area),
        tile_origin: (0, 0),
        night_background: Some(&bg),
        nir_wavelength_um: 3.885,
        sun_earth_distance_au: 1.0,
        guide_wavelength_um: None,
    };

    let mut scratch = CompositeScratch::new();
    let mut out_tcn = vec![0u8; 4 * 4];
    evaluate_composite_tile_with_context(tcn, &map, ctx, PixelFormat::Rgba8, &mut scratch, &mut out_tcn)
        .unwrap();
    // Day pixel opaque & non-zero.
    assert_eq!(out_tcn[3], 255);
    assert!(out_tcn[0] > 50 && out_tcn[1] > 50 && out_tcn[2] > 50);
    // Night warm clear pixel shows amber night background tint (R > B).
    assert_eq!(out_tcn[4 + 3], 255);
    assert!(out_tcn[4] > out_tcn[6], "expected amber bg tint: {:?}", &out_tcn[4..8]);
    // Night cold cloud pixel is bright white.
    assert_eq!(out_tcn[8 + 3], 255);
    assert!(out_tcn[8] > 230 && out_tcn[9] > 230 && out_tcn[10] > 230);
    // Space mask pixel transparent.
    assert_eq!(&out_tcn[12..16], &[0, 0, 0, 0]);

    let mut out_gc = vec![0u8; 4 * 4];
    evaluate_composite_tile_with_context(gc, &map, ctx, PixelFormat::Rgba8, &mut scratch, &mut out_gc)
        .unwrap();
    assert_eq!(out_gc[3], 255);
    // Night low cloud (BTD=5, B13=285) should be pale blue (B > R) over amber bg.
    assert_eq!(out_gc[4 + 3], 255);
    assert!(
        out_gc[6] > out_gc[4],
        "expected pale-blue low cloud in geo_color: {:?}",
        &out_gc[4..8]
    );
    // Night cold cloud (B13=200 < 230) must suppress blue low-cloud layer and appear opaque white/gray.
    assert_eq!(out_gc[8 + 3], 255);
    assert!(
        out_gc[8] > 200 && out_gc[8] == out_gc[9] && out_gc[9] == out_gc[10],
        "expected neutral cold high cloud: {:?}",
        &out_gc[8..12]
    );
    // Space mask transparent.
    assert_eq!(&out_gc[12..16], &[0, 0, 0, 0]);
}

#[test]
fn test_nir_reflectance_39um_and_radiance_calibration_target() {
    use composat::band::{CalibrationTarget, PhysicalQuantity};
    use composat::modifier::{nir_reflectance_pixel, NirReflectanceConfig};
    use composat::reader::hsd::{Calibrator, HsdDataset};
    use composat::CalibMode;

    let cfg = NirReflectanceConfig::default();
    let warm_refl = nir_reflectance_pixel(290.0, 270.0, Some(255.0), 45.0, 3.8289, 1.0, cfg);
    assert!(
        warm_refl.is_finite() && warm_refl > 5.0 && warm_refl < 30.0,
        "warm_refl={warm_refl}"
    );
    let cold_ice = nir_reflectance_pixel(230.0, 225.0, Some(220.0), 45.0, 3.8289, 1.0, cfg);
    assert!(cold_ice.is_finite() && cold_ice < 1.0, "cold_ice={cold_ice}");
    assert!(nir_reflectance_pixel(290.0, 270.0, Some(255.0), 95.0, 3.8289, 1.0, cfg).is_nan());
    assert!(nir_reflectance_pixel(f32::NAN, 270.0, None, 45.0, 3.8289, 1.0, cfg).is_nan());

    // Earth–Sun distance scaling: perihelion increases solar irradiance (lower reflectance),
    // aphelion decreases it (higher reflectance), and non-positive/non-finite falls back to 1 AU.
    let peri_d = 0.9833_f64;
    let aphe_d = 1.0167_f64;
    let peri_refl = nir_reflectance_pixel(290.0, 270.0, Some(255.0), 45.0, 3.8289, peri_d, cfg);
    let aphe_refl = nir_reflectance_pixel(290.0, 270.0, Some(255.0), 45.0, 3.8289, aphe_d, cfg);
    assert!(peri_refl < warm_refl && warm_refl < aphe_refl,
        "expected peri ({peri_refl}) < 1AU ({warm_refl}) < aphe ({aphe_refl})");
    {
        use composat::modifier::{planck_radiance_um, solar_irradiance_um};
        let l_th = planck_radiance_um(3.8289, 270.0)
            * ((270.0_f64 - 0.25 * (270.0 - 255.0)) / 270.0).powi(4);
        let l_nir = planck_radiance_um(3.8289, 290.0);
        let l_sun_1au = solar_irradiance_um(3.8289) * 45.0_f64.to_radians().cos() / std::f64::consts::PI;
        let expected_peri = ((l_nir - l_th) / (l_sun_1au / (peri_d * peri_d) - l_th) * 100.0) as f32;
        let expected_aphe = ((l_nir - l_th) / (l_sun_1au / (aphe_d * aphe_d) - l_th) * 100.0) as f32;
        assert!((peri_refl - expected_peri).abs() < 1e-4, "peri={peri_refl}, expected={expected_peri}");
        assert!((aphe_refl - expected_aphe).abs() < 1e-4, "aphe={aphe_refl}, expected={expected_aphe}");
    }
    for bad_d in [f64::NAN, 0.0, -1.0] {
        let fallback = nir_reflectance_pixel(290.0, 270.0, Some(255.0), 45.0, 3.8289, bad_d, cfg);
        assert!((fallback - warm_refl).abs() < 1e-6, "bad_d={bad_d}: {fallback} != {warm_refl}");
    }

    // Verify CalibrationTarget::Radiance returns raw gain*count+offset instead of albedo/BT.
    let tmp = TempDir::new().unwrap();
    let b06 = [250u16; 16];
    write_synth_vnir_bz2(tmp.path(), "B06.DAT.bz2", 6, 2.257, 4, 4, 20_466_275, 2.5, &b06);
    let ds = HsdDataset::from_dir(tmp.path()).unwrap();
    let hdr = ds
        .band(&BandKey::new("B06"))
        .unwrap()
        .first_header();
    let cal_phys = Calibrator::from_header(hdr, CalibMode::Nominal).unwrap();
    let cal_rad =
        Calibrator::from_header_with_target(hdr, CalibMode::Nominal, CalibrationTarget::Radiance)
            .unwrap();
    assert_eq!(cal_phys.quantity(), PhysicalQuantity::ReflectancePercent);
    assert_eq!(cal_rad.quantity(), PhysicalQuantity::Radiance);
    // Synth VNIR header has gain=0.01, offset=0.0, rad_to_albedo=1.0 -> count 250:
    // rad = 2.5, physical albedo % = 250.0.
    assert!((cal_rad.calibrate_pixel_exact(250) - 2.5).abs() < 1e-5);
    assert!((cal_phys.calibrate_pixel_exact(250) - 250.0).abs() < 1e-4);
}

#[test]
fn test_synthetic_green_recipe_and_compositor() {
    use composat::compositor::{
        evaluate_composite_tile_with_context, BandTileMap, CompositeContext, CompositeScratch,
    };
    use composat::enhancer::quantize_unit_to_u8;
    use composat::geo::TileAngles;

    let mut reg = RecipeRegistry::builtin_for(SensorKind::Abi).unwrap();
    reg.load_toml_str(
        r#"
[composites.true_color]
type = "true_color"
description = "GOES ABI synthetic green true color"
atmosphere = "us-standard"
red   = { band = "C02", modifiers = ["sunz_corrected", "rayleigh_corrected"] }
green = { kind = "synthetic_green", red = "C02", nir = "C03", blue = "C01", weights = [0.45, 0.10, 0.45], modifiers = ["sunz_corrected", "rayleigh_corrected"] }
blue  = { band = "C01", modifiers = ["sunz_corrected", "rayleigh_corrected"] }
sharpen = { enabled = false, high_res_band = "C02" }
enhancement = { kind = "linear", min = 0.0, max = 100.0, gamma = 1.0 }
"#,
    )
    .unwrap();

    let tc = reg.get("true_color").unwrap();
    let c01 = BandKey::new("C01");
    let c02 = BandKey::new("C02");
    let c03 = BandKey::new("C03");
    assert_eq!(tc.required_bands(), vec![c01.clone(), c02.clone(), c03.clone()]);
    // NIR band C03 must NOT require Rayleigh LUT.
    assert_eq!(tc.rayleigh_bands(), vec![c01.clone(), c02.clone()]);

    // Write ABI-prefixed .rlut files and verify RayleighBandSet::load_for_bands(SensorKind::Abi, ...).
    let tmp = TempDir::new().unwrap();
    for (band, val) in [("C01", 4.0f32), ("C02", 2.0f32)] {
        let lut = RayleighLut::new(
            "us-standard",
            "abi",
            band,
            0,
            vec![1.0, 5.0],
            vec![1.0, 5.0],
            vec![0.0, 180.0],
            vec![val; 8],
        )
        .unwrap();
        lut.write_to_file(tmp.path().join(format!("abi_{band}_us-standard.rlut")))
            .unwrap();
    }
    let ray = RayleighBandSet::load_for_bands(
        SensorKind::Abi,
        &[c01.clone(), c02.clone()],
        "us-standard",
        RayleighMode::LutRequired,
        Some(tmp.path()),
        &[(c01.clone(), 0.470), (c02.clone(), 0.640)],
    )
    .unwrap();
    assert!(!ray.used_analytic_fallback());

    // SunZ = 0 deg -> cos(sunz) = 1.0; R=20 (ray=2 -> 18), B=16 (ray=4 -> 12), NIR=50 (no ray -> 50).
    // Synthetic green = 0.45 * 18 + 0.10 * 50 + 0.45 * 12 = 8.1 + 5.0 + 5.4 = 18.5.
    let c01_px = [16.0f32];
    let c02_px = [20.0f32];
    let c03_px = [50.0f32];
    let mut map = BandTileMap::new();
    map.insert(c01, &c01_px);
    map.insert(c02, &c02_px);
    map.insert(c03, &c03_px);

    let angles = TileAngles {
        width: 1,
        height: 1,
        sun_zenith: vec![0.0],
        sat_zenith: vec![0.0],
        relative_azimuth: vec![0.0],
        latitude: vec![0.0],
    };
    let ctx = CompositeContext {
        tile_width: 1,
        tile_height: 1,
        angles: Some(&angles),
        rayleigh: Some(&ray),
        enable_sharpen: false,
        target_area: None,
        tile_origin: (0, 0),
        night_background: None,
        nir_wavelength_um: 3.9,
        sun_earth_distance_au: 1.0,
        guide_wavelength_um: None,
    };
    let mut scratch = CompositeScratch::new();
    let mut out = [0u8; 4];
    evaluate_composite_tile_with_context(tc, &map, ctx, PixelFormat::Rgba8, &mut scratch, &mut out)
        .unwrap();

    assert_eq!(out[0], quantize_unit_to_u8(18.0 / 100.0));
    assert_eq!(out[1], quantize_unit_to_u8(18.5 / 100.0));
    assert_eq!(out[2], quantize_unit_to_u8(12.0 / 100.0));
    assert_eq!(out[3], 255);
}

#[test]
fn test_external_guide_channel_applies_sunz_and_available_rayleigh() {
    use composat::compositor::{
        evaluate_composite_tile_with_context, BandTileMap, CompositeContext, CompositeScratch,
    };
    use composat::enhancer::quantize_unit_to_u8;
    use composat::geo::TileAngles;
    use composat::modifier::RayleighSource;
    use std::sync::Arc;

    let mut reg = RecipeRegistry::builtin().unwrap();
    reg.load_toml_str(
        r#"
[composites.ext_rayleigh_applied]
type = "true_color"
modifiers = ["sunz_corrected", "rayleigh_corrected"]
red   = { band = "B03" }
green = { kind = "hybrid_green", base = "B02", nir = "B04", fraction = 0.15 }
blue  = { band = "B01" }
sharpen = { enabled = true, high_res_band = "B02", max_ratio = 2.0 }
enhancement = { kind = "linear", min = 0.0, max = 100.0, gamma = 1.0 }

[composites.ext_rayleigh_missing]
type = "true_color"
modifiers = ["sunz_corrected", "rayleigh_corrected"]
red   = { band = "B03" }
green = { kind = "hybrid_green", base = "B02", nir = "B04", fraction = 0.15 }
blue  = { band = "B01" }
sharpen = { enabled = true, high_res_band = "B04", min_low_res_refl = 1.0, max_ratio = 2.0 }
enhancement = { kind = "linear", min = 0.0, max = 100.0, gamma = 1.0 }
"#,
    )
    .unwrap();

    let make_const_lut = |band: &str, val: f32| {
        RayleighSource::Lut(Arc::new(
            RayleighLut::new("us-standard", "ahi", band, 0, vec![1.0, 2.0], vec![1.0, 2.0], vec![0.0, 180.0], vec![val; 8]).unwrap(),
        ))
    };
    let mut ray_set = RayleighBandSet::new();
    for (b, v) in [("B01", 0.0), ("B02", 10.0), ("B03", 0.0)] {
        ray_set.insert(BandKey::new(b), make_const_lut(b, v));
    }

    let eval = |name: &str, sza: f32, b_rb: [f32; 4], b02: [f32; 4], b04: [f32; 4]| {
        let angles = TileAngles { width: 2, height: 2, sun_zenith: vec![sza; 4], sat_zenith: vec![0.0; 4], relative_azimuth: vec![0.0; 4], latitude: vec![0.0; 4] };
        let ctx = CompositeContext { tile_width: 2, tile_height: 2, angles: Some(&angles), rayleigh: Some(&ray_set), enable_sharpen: true, ..Default::default() };
        let mut map = BandTileMap::new();
        map.insert(BandKey::new("B01"), &b_rb);
        map.insert(BandKey::new("B02"), &b02);
        map.insert(BandKey::new("B03"), &b_rb);
        map.insert(BandKey::new("B04"), &b04);
        let mut out = [0u8; 16];
        evaluate_composite_tile_with_context(reg.get(name).unwrap(), &map, ctx, PixelFormat::Rgba8, &mut CompositeScratch::new(), &mut out).unwrap();
        out
    };

    // B1: external guide B02 has Rayleigh source -> B02-10=[4,12,4,12], ratios=[0.5,1.5], R/B=[8,24].
    let out_b1 = eval("ext_rayleigh_applied", 0.0, [16.0; 4], [14.0, 22.0, 14.0, 22.0], [20.0; 4]);
    for (px, exp) in [8.0f32, 24.0, 8.0, 24.0].into_iter().enumerate() {
        let q = quantize_unit_to_u8(exp / 100.0);
        assert_eq!((out_b1[px * 4], out_b1[px * 4 + 2]), (q, q), "px={px}");
    }
    // B2: external guide B04 lacks dedicated LUT -> falls back to analytic Rayleigh (0.64 um default)
    // alongside SunZ correction.
    let out_b2 = eval("ext_rayleigh_missing", 60.0, [10.0; 4], [10.0; 4], [6.0, 9.0, 6.0, 9.0]);
    let analytic = RayleighSource::Analytic {
        optical_depth: composat::modifier::analytic_rayleigh_optical_depth(0.64),
    };
    let ray_r = analytic.reflectance_pct(60.0, 0.0, 0.0);
    let g_lo_hi = [12.0 - ray_r, 18.0 - ray_r];
    let mean_g = 0.5 * (g_lo_hi[0] + g_lo_hi[1]);
    let exp_b2 = [
        20.0 * (g_lo_hi[0] / mean_g).clamp(0.0, 1.5),
        20.0 * (g_lo_hi[1] / mean_g).clamp(0.0, 1.5),
    ];
    for (px, exp) in [exp_b2[0], exp_b2[1], exp_b2[0], exp_b2[1]].into_iter().enumerate() {
        let q = quantize_unit_to_u8(exp / 100.0);
        assert_eq!((out_b2[px * 4], out_b2[px * 4 + 2]), (q, q), "b2 px={px}");
    }
}

#[test]
fn test_degenerate_true_color_and_day_night_specs_return_recipe_error() {
    use composat::compositor::{
        evaluate_composite_tile_with_context, BandTileMap, CompositeContext, CompositeScratch,
    };
    use composat::geo::TileAngles;
    use composat::recipe::{DayNightSpec, NightLayerSpec, TrueColorGreenSpec, TrueColorSpec};

    let reg = RecipeRegistry::builtin().unwrap();
    let base_geo = reg.get("geo_color").unwrap();
    let base_dn = match &base_geo.kind {
        CompositeKind::DayNight(dn) => dn.clone(),
        _ => panic!("expected geo_color to be DayNight"),
    };
    let mut tc_base = base_dn.day.clone();
    tc_base.red.modifiers.clear();
    tc_base.blue.modifiers.clear();
    if let TrueColorGreenSpec::NdviHybridGreen { modifiers, .. } = &mut tc_base.green {
        modifiers.clear();
    }

    let (b01, b02, b03, b04, b07, b13) = ([20.0f32], [25.0f32], [30.0f32], [35.0f32], [280.0f32], [285.0f32]);
    let mut map = BandTileMap::new();
    for (k, v) in [("B01", &b01), ("B02", &b02), ("B03", &b03), ("B04", &b04), ("B07", &b07), ("B13", &b13)] {
        map.insert(BandKey::new(k), v);
    }
    let angles = TileAngles { width: 1, height: 1, sun_zenith: vec![85.0], sat_zenith: vec![10.0], relative_azimuth: vec![45.0], latitude: vec![30.0] };
    let ctx = CompositeContext { tile_width: 1, tile_height: 1, angles: Some(&angles), nir_wavelength_um: 3.885, sun_earth_distance_au: 1.0, ..Default::default() };

    let tc_err = |mutate: fn(&mut TrueColorSpec)| {
        let mut tc = tc_base.clone();
        mutate(&mut tc);
        let mut r = base_geo.clone();
        r.kind = CompositeKind::TrueColor(tc);
        r
    };
    let dn_err = |mutate: fn(&mut DayNightSpec)| {
        let mut dn = base_dn.clone();
        dn.day = tc_base.clone();
        mutate(&mut dn);
        let mut r = base_geo.clone();
        r.kind = CompositeKind::DayNight(dn);
        r
    };
    for (label, recipe) in [
        ("ndvi_min == ndvi_max", tc_err(|tc| if let TrueColorGreenSpec::NdviHybridGreen { ndvi_min, ndvi_max, .. } = &mut tc.green { *ndvi_min = 0.5; *ndvi_max = 0.5; })),
        ("ndvi strength == 0.0", tc_err(|tc| if let TrueColorGreenSpec::NdviHybridGreen { strength, .. } = &mut tc.green { *strength = 0.0; })),
        ("lim_low == lim_high", dn_err(|dn| { dn.lim_low_deg = 85.0; dn.lim_high_deg = 85.0; })),
        ("cos_low == cos_high", dn_err(|dn| { dn.lim_low_deg = 0.0; dn.lim_high_deg = 1e-6; })),
        ("low_range degenerate", dn_err(|dn| if let NightLayerSpec::GeoColorNight(g) = &mut dn.night { g.low_range = [2.0, 2.0]; })),
        ("high_lat_limits degenerate", dn_err(|dn| if let NightLayerSpec::GeoColorNight(g) = &mut dn.night { g.high_lat_limits = [45.0, 45.0]; })),
        ("high_bt_max <= min", dn_err(|dn| if let NightLayerSpec::GeoColorNight(g) = &mut dn.night { g.high_bt_min_limits = [210.0, 240.0]; g.high_bt_max = 240.0; })),
        ("high_stretch degenerate", dn_err(|dn| if let NightLayerSpec::GeoColorNight(g) = &mut dn.night { g.high_stretch_min = 250.0; g.high_stretch_max = 250.0; })),
    ] {
        let err = evaluate_composite_tile_with_context(&recipe, &map, ctx, PixelFormat::Rgba8, &mut CompositeScratch::new(), &mut [0u8; 4]).expect_err(label);
        assert!(matches!(err, ComposatError::Recipe(_)), "{label}: {err:?}");
    }
}
