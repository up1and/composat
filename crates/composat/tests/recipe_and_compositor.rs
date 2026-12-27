use composat::band::{CalibrationTarget, PhysicalQuantity};
use composat::compositor::{evaluate_composite_tile, BandTileMap, CompositeScratch};
use composat::enhancer::{
    encode_rgb_tile, encode_scalar_tile, ChannelStretch, EnhancementPreset, RgbEnhancement,
    ScalarEnhancement,
};
use composat::recipe::{ChannelExpr, CompositeKind, CompositeRecipe};
use composat::{AreaDefinition, BandKey, BandMeta, ComposatError, PixelFormat, RecipeRegistry};
use tempfile::TempDir;

fn bk(s: &str) -> BandKey {
    BandKey::new(s)
}

fn bks(items: &[&str]) -> Vec<BandKey> {
    items.iter().map(|s| BandKey::new(s)).collect()
}

#[test]
fn test_builtin_recipes_load_and_validate() {
    let reg = RecipeRegistry::builtin().expect("built-in recipes must load cleanly");
    for name in [
        "true_color",
        "true_color_with_night_ir",
        "geo_color",
        "colorized_ir_clouds",
        "natural_color",
        "airmass",
        "dust",
        "ash",
        "night_microphysics",
        "fog",
        "day_microphysics",
        "convection",
        "fire_temperature",
        "cloud_phase_distinction",
        "cloudtop",
        "simple_water_vapor",
        "differential_water_vapor",
        "snow",
    ] {
        let comp = reg
            .get(name)
            .unwrap_or_else(|e| panic!("missing built-in composite '{name}': {e}"));
        assert!(!comp.required_bands().is_empty());
    }
    assert_eq!(reg.list().len(), 18);

    // Removed legacy aliases must not be present.
    for removed in [
        "true_color_raw",
        "fog_ahi",
        "day_microphysics_ahi",
        "water_vapors1",
        "mid_vapor",
        "solar_reflectance_39um",
    ] {
        assert!(reg.get(removed).is_err(), "expected '{removed}' to be removed");
    }

    let fog = reg.get("fog").unwrap();
    assert_eq!(fog.required_bands(), bks(&["B11", "B13", "B14", "B15"]));
    if let CompositeKind::RgbDiff {
        red,
        green,
        blue,
        enhancement: RgbEnhancement::PerChannel { red: sr, green: sg, blue: sb },
    } = &fog.kind
    {
        assert_eq!(red.expr, ChannelExpr::Difference(bk("B15"), bk("B13")));
        assert_eq!((sr.min, sr.max), (-4.0, 2.0));
        assert_eq!(green.expr, ChannelExpr::Difference(bk("B14"), bk("B11")));
        assert_eq!((sg.min, sg.max), (0.0, 6.0));
        assert_eq!(blue.expr, ChannelExpr::Band(bk("B13")));
        assert_eq!((sb.min, sb.max), (243.0, 283.0));
    } else {
        panic!("expected fog to be RgbDiff with PerChannel enhancement");
    }

    let dm = reg.get("day_microphysics").unwrap();
    assert!(dm.requires_angles());
    assert_eq!(
        dm.required_bands(),
        bks(&["B04", "B07", "B13", "B14", "B16"])
    );
    if let CompositeKind::RgbDiff {
        green,
        enhancement: RgbEnhancement::PerChannel { green: sg, blue: sb, .. },
        ..
    } = &dm.kind
    {
        assert!(matches!(green.expr, ChannelExpr::NirReflectance { .. }));
        assert!((sg.gamma - 2.5).abs() < 1e-6);
        assert_eq!((sb.min, sb.max), (203.0, 323.0));
    } else {
        panic!("expected day_microphysics to be RgbDiff with PerChannel enhancement");
    }

    let fire = reg.get("fire_temperature").unwrap();
    assert_eq!(fire.calibration_target(), CalibrationTarget::Radiance);
    assert_eq!(fire.required_bands(), bks(&["B05", "B06", "B07"]));

    let cpd = reg.get("cloud_phase_distinction").unwrap();
    assert_eq!(cpd.required_bands(), bks(&["B03", "B05", "B13"]));

    let ct = reg.get("cloudtop").unwrap();
    assert_eq!(ct.required_bands(), bks(&["B07", "B14", "B15"]));

    let swv = reg.get("simple_water_vapor").unwrap();
    assert_eq!(swv.required_bands(), bks(&["B08", "B10", "B13"]));
    if let CompositeKind::RgbDiff {
        enhancement: RgbEnhancement::PerChannel { red: sr, green: sg, blue: sb },
        ..
    } = &swv.kind
    {
        assert!((sr.min - 278.96).abs() < 1e-4 && (sr.max - 202.29).abs() < 1e-4);
        assert!((sr.gamma - 10.0).abs() < 1e-5);
        assert!((sg.gamma - 5.5).abs() < 1e-5);
        assert!((sb.gamma - 5.5).abs() < 1e-5);
    } else {
        panic!("expected simple_water_vapor to be RgbDiff with PerChannel enhancement");
    }

    let dwv = reg.get("differential_water_vapor").unwrap();
    assert_eq!(dwv.required_bands(), bks(&["B08", "B10"]));
    if let CompositeKind::RgbDiff {
        red,
        enhancement: RgbEnhancement::PerChannel { red: sr, green: sg, blue: sb },
        ..
    } = &dwv.kind
    {
        assert_eq!(red.expr, ChannelExpr::Difference(bk("B10"), bk("B08")));
        assert_eq!((sr.min, sr.max), (30.0, -3.0));
        assert!((sr.gamma - 3.5).abs() < 1e-5);
        assert!((sg.gamma - 2.5).abs() < 1e-5);
        assert!((sb.gamma - 2.5).abs() < 1e-5);
    } else {
        panic!("expected differential_water_vapor to be RgbDiff with PerChannel enhancement");
    }

    let snow = reg.get("snow").unwrap();
    assert!(snow.requires_angles());
    assert_eq!(
        snow.required_bands(),
        bks(&["B04", "B05", "B07", "B14", "B16"])
    );
    if let CompositeKind::RgbDiff {
        blue,
        enhancement: RgbEnhancement::PerChannel { red: sr, green: sg, blue: sb },
        ..
    } = &snow.kind
    {
        assert!(matches!(blue.expr, ChannelExpr::NirReflectance { .. }));
        assert!((sr.gamma - 1.7).abs() < 1e-6);
        assert!((sg.gamma - 1.7).abs() < 1e-6);
        assert!((sb.gamma - 1.7).abs() < 1e-6);
    } else {
        panic!("expected snow to be RgbDiff with PerChannel enhancement");
    }

    let cir = reg.get("colorized_ir_clouds").unwrap();
    assert_eq!(cir.required_bands(), bks(&["B13"]));
    assert!(matches!(
        cir.kind,
        CompositeKind::SingleBand {
            enhancement: ScalarEnhancement::Colormap(_),
            ..
        }
    ));

    let nat = reg.get("natural_color").unwrap();
    assert_eq!(nat.required_bands(), bks(&["B03", "B04", "B05"]));
    assert!(nat.rayleigh_bands().is_empty());
    assert!(nat.sharpen_enabled());

    let tcn = reg.get("true_color_with_night_ir").unwrap();
    assert!(tcn.requires_angles() && tcn.uses_night_background());
    assert_eq!(tcn.rayleigh_bands(), bks(&["B01", "B02", "B03"]));

    let gc = reg.get("geo_color").unwrap();
    assert!(gc.requires_angles() && gc.uses_night_background());
    assert_eq!(gc.rayleigh_bands(), bks(&["B01", "B02", "B03"]));

    let dust = reg.get("dust").unwrap();
    assert_eq!(dust.required_bands(), bks(&["B11", "B13", "B15"]));
    if let CompositeKind::RgbDiff {
        red,
        green,
        blue,
        enhancement: RgbEnhancement::PerChannel { green: sg, .. },
    } = &dust.kind
    {
        assert_eq!(red.expr, ChannelExpr::Difference(bk("B15"), bk("B13")));
        assert_eq!(green.expr, ChannelExpr::Difference(bk("B13"), bk("B11")));
        assert_eq!(blue.expr, ChannelExpr::Band(bk("B13")));
        assert!((sg.gamma - 2.5).abs() < 1e-6);
    } else {
        panic!("expected dust to be RgbDiff with PerChannel enhancement");
    }

    let airmass = reg.get("airmass").unwrap();
    if let CompositeKind::RgbDiff {
        enhancement: RgbEnhancement::PerChannel { blue: sb, .. },
        ..
    } = &airmass.kind
    {
        assert_eq!(sb.min, 243.0);
        assert_eq!(sb.max, 208.0);
    } else {
        panic!("expected airmass to be RgbDiff with PerChannel enhancement");
    }

    let conv = reg.get("convection").unwrap();
    assert_eq!(conv.native_resolution_m, None);
    assert_eq!(
        conv.required_bands(),
        bks(&["B03", "B05", "B07", "B08", "B10", "B13"])
    );

    // Built-in composites do not hardcode native_resolution_m (derived from dataset at render time).
    for name in [
        "true_color",
        "true_color_with_night_ir",
        "geo_color",
        "natural_color",
        "convection",
        "cloud_phase_distinction",
        "day_microphysics",
        "snow",
        "colorized_ir_clouds",
        "airmass",
        "dust",
        "ash",
        "night_microphysics",
        "fog",
        "fire_temperature",
        "cloudtop",
        "simple_water_vapor",
        "differential_water_vapor",
    ] {
        let comp = reg.get(name).unwrap();
        assert_eq!(comp.native_resolution_m, None, "{name} should not hardcode native_resolution_m");
    }
}

#[test]
fn test_external_toml_and_yaml_override_and_validation_errors() {
    let mut reg = RecipeRegistry::builtin().unwrap();

    // Override `dust` and add weighted `hybrid_test` via TOML, using composite-level `[enhancements]`.
    let toml_override = r#"
[enhancements.dust_vivid]
kind = "per_channel"
description = "Custom vivid dust stretch"
red   = { min = -4.0, max = 2.0, gamma = 1.0 }
green = { min = 0.0,  max = 15.0, gamma = 2.0 }
blue  = { min = 260.0, max = 290.0 }

[enhancements.ir_custom_gray]
kind = "linear"
min = 200.0
max = 310.0

[composites.dust]
type = "rgb_diff"
description = "Custom Dust"
red   = { expr = "B15 - B13" }
green = { expr = "B13 - B11" }
blue  = { expr = "B13" }
enhancement = "dust_vivid"

[composites.hybrid_test]
type = "rgb_diff"
native_resolution_m = 2000
red   = { expr = "B03", min = 0.0, max = 100.0 }
green = { expr = "0.85 * B02 + 0.15 * B04", min = 0.0, max = 100.0 }
blue  = { expr = "B01", min = 0.0, max = 100.0 }
"#;
    reg.load_toml_str(toml_override).unwrap();
    assert_eq!(reg.get("dust").unwrap().description, "Custom Dust");
    if let CompositeKind::RgbDiff {
        enhancement: RgbEnhancement::PerChannel { green, .. },
        ..
    } = &reg.get("dust").unwrap().kind
    {
        assert!((green.gamma - 2.0).abs() < 1e-6);
    } else {
        panic!("expected PerChannel enhancement on custom dust");
    }
    let hybrid = reg.get("hybrid_test").unwrap();
    assert_eq!(hybrid.native_resolution_m, Some(2000));
    if let CompositeKind::RgbDiff { green, .. } = &hybrid.kind {
        assert!(matches!(green.expr, ChannelExpr::Linear(_)));
    }

    // Load a single-band YAML recipe referencing a named enhancement from disk.
    let tmp = TempDir::new().unwrap();
    let yaml_path = tmp.path().join("custom.yaml");
    std::fs::write(
        &yaml_path,
        r#"
composites:
  ir_gray:
    type: single_band
    description: Grayscale B13
    channel:
      expr: B13
    enhancement: ir_custom_gray
"#,
    )
    .unwrap();
    reg.load_file(&yaml_path).unwrap();
    assert_eq!(reg.get("ir_gray").unwrap().required_bands(), bks(&["B13"]));

    // Validation errors (syntactically invalid band identifiers and bad ranges/gammas/exprs).
    for bad_toml in [
        r#"
[composites.bad_band]
type = "single_band"
channel = { expr = "123bad", min = 0.0, max = 1.0 }
"#,
        r#"
[composites.bad_range]
type = "single_band"
channel = { expr = "B13", min = 250.0, max = 250.0 }
"#,
        r#"
[composites.bad_gamma]
type = "single_band"
channel = { expr = "B13", min = 200.0, max = 300.0, gamma = -1.0 }
"#,
        r#"
[composites.bad_expr]
type = "single_band"
channel = { expr = "B13 / B15", min = 0.0, max = 1.0 }
"#,
    ] {
        let mut r = RecipeRegistry::builtin().unwrap();
        let err = r.load_toml_str(bad_toml).expect_err("must reject invalid recipe");
        assert!(matches!(err, ComposatError::Recipe(_)), "unexpected err: {err:?}");
    }
}

#[test]
fn test_stretch_inverted_range_gamma_and_nan_quantization() {
    // Test airmass inverted blue [243, 208], dust green gamma=2.5, and NaN masking.
    let sr = ChannelStretch::new(0.0, 10.0, 1.0);
    let sg = ChannelStretch::new(0.0, 15.0, 2.5);
    let sb = ChannelStretch::new(243.0, 208.0, 1.0);

    let r = [0.0f32, 5.0, 10.0, f32::NAN];
    let g = [0.0f32, 7.5, 15.0, 7.5];
    let b = [243.0f32, 225.5, 208.0, 225.5];

    let enh = RgbEnhancement::PerChannel {
        red: sr,
        green: sg,
        blue: sb,
    };
    let mut rgba = vec![0u8; 4 * 4];
    encode_rgb_tile(&r, &g, &b, &enh, PixelFormat::Rgba8, &mut rgba);

    assert_eq!(&rgba[0..4], &[0, 0, 0, 255]);
    let expected_g = (0.5f32.powf(1.0 / 2.5) * 255.0 + 0.5) as u8;
    assert_eq!(rgba[4], 128);
    assert_eq!(rgba[5], expected_g); // 193
    assert_eq!(rgba[6], 128);
    assert_eq!(rgba[7], 255);
    assert_eq!(&rgba[8..12], &[255, 255, 255, 255]);
    assert_eq!(&rgba[12..16], &[0, 0, 0, 0]);

    let mut rgb = vec![0u8; 4 * 3];
    encode_rgb_tile(
        &r,
        &g,
        &b,
        &enh,
        PixelFormat::Rgb8 { nodata: 7 },
        &mut rgb,
    );
    assert_eq!(&rgb[9..12], &[7, 7, 7]);
}

#[test]
fn test_colorized_ir_clouds_colormap() {
    let reg = RecipeRegistry::builtin().unwrap();
    let cir = reg.get("colorized_ir_clouds").unwrap();
    let enh = match &cir.kind {
        CompositeKind::SingleBand { enhancement, .. } => enhancement,
        _ => panic!("expected SingleBand with Colormap"),
    };
    assert!(enh.is_colormap());

    // 193.15 K -> spectral crimson [158, 1, 66]
    // 253.14 K -> spectral purple [94, 79, 162]
    // 253.15 K -> greys white [255, 255, 255]
    // 303.15 K -> greys black [0, 0, 0]
    // NaN -> transparent [0, 0, 0, 0]
    let vals = [193.15f32, 253.14, 253.15, 303.15, f32::NAN];
    let mut out = vec![0u8; vals.len() * 4];
    encode_scalar_tile(&vals, enh, PixelFormat::Rgba8, &mut out);
    assert_eq!(&out[0..4], &[158, 1, 66, 255]);
    assert_eq!(&out[4..8], &[94, 79, 162, 255]);
    assert_eq!(&out[8..12], &[255, 255, 255, 255]);
    assert_eq!(&out[12..16], &[0, 0, 0, 255]);
    assert_eq!(&out[16..20], &[0, 0, 0, 0]);
}

#[test]
fn test_single_band_resolve_and_encode() {
    let reg = RecipeRegistry::builtin().unwrap();
    assert_eq!(reg.list().len(), 18);

    let dummy_area =
        AreaDefinition::from_lonlat_bbox("dummy", "EPSG:4326", [100.0, 10.0, 110.0, 20.0], 4, 4)
            .unwrap();
    for (query, expected_band, wavelength_um, expected_res, quantity) in [
        ("B13", "B13", 10.407, 2000, PhysicalQuantity::BrightnessTemperatureK),
        ("b07", "B07", 3.885, 2000, PhysicalQuantity::BrightnessTemperatureK),
        ("B03", "B03", 0.64, 500, PhysicalQuantity::ReflectancePercent),
    ] {
        let meta = BandMeta {
            key: bk(expected_band),
            area: dummy_area.clone(),
            central_wavelength_um: wavelength_um,
            nominal_resolution_m: expected_res,
            quantity,
        };
        let recipe = CompositeRecipe::for_band_meta(&meta);
        assert!(recipe.is_single_band());
        assert_eq!(recipe.required_bands(), bks(&[expected_band]));
        assert_eq!(recipe.native_resolution_m, Some(expected_res));
        assert_eq!(recipe.calibration_target(), CalibrationTarget::Physical);
        assert_eq!(reg.required_bands_for(query).unwrap(), bks(&[expected_band]));
    }
    assert!(reg.required_bands_for("nonexistent_band").is_err());

    // Direct encode_scalar_tile for Float32 (preserves raw values & NaN) and Gray8 (inverted + gamma).
    let vals = [320.0f32, 255.0, 190.0, f32::NAN];
    let enh = ScalarEnhancement::Linear(ChannelStretch::new(320.0, 190.0, 1.0));
    let mut f32_out = vec![0u8; vals.len() * 4];
    encode_scalar_tile(&vals, &enh, PixelFormat::Float32, &mut f32_out);
    let decoded: Vec<f32> = f32_out
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(decoded[0], 320.0);
    assert_eq!(decoded[1], 255.0);
    assert_eq!(decoded[2], 190.0);
    assert!(decoded[3].is_nan());

    let mut gray_out = vec![0u8; vals.len()];
    encode_scalar_tile(&vals, &enh, PixelFormat::Gray8 { nodata: 9 }, &mut gray_out);
    assert_eq!(gray_out, vec![0, 128, 255, 9]);

    // Multi-band composite rejects single-band PixelFormat.
    let dust = reg.get("dust").unwrap();
    let b = [280.0f32];
    let mut map = BandTileMap::new();
    map.insert(bk("B11"), &b);
    map.insert(bk("B13"), &b);
    map.insert(bk("B15"), &b);
    let mut scratch = CompositeScratch::new();
    let mut out = vec![0u8; 4];
    let err = evaluate_composite_tile(dust, &map, PixelFormat::Float32, &mut scratch, &mut out)
        .expect_err("RGB composite must reject Float32");
    assert!(matches!(err, ComposatError::Recipe(_)));
}

#[test]
fn test_unknown_band_rejected_at_dataset_boundary() {
    let mut reg = RecipeRegistry::builtin().unwrap();
    reg.load_toml_str(
        r#"
[composites.uses_missing_band]
type = "single_band"
channel = { expr = "B99", min = 0.0, max = 1.0 }
"#,
    )
    .unwrap();
    let recipe = reg.get("uses_missing_band").unwrap();
    assert_eq!(recipe.required_bands(), bks(&["B99"]));

    // Evaluating against a BandTileMap without B99 fails cleanly with BandNotFound("B99").
    let map = BandTileMap::new();
    let mut scratch = CompositeScratch::new();
    let mut out = vec![0u8; 4];
    let err = evaluate_composite_tile(recipe, &map, PixelFormat::Rgba8, &mut scratch, &mut out)
        .expect_err("missing band B99 must fail");
    assert!(matches!(err, ComposatError::BandNotFound(ref k) if k == "B99"));
}

#[test]
fn test_multi_sensor_builtin_parity() {
    use composat::recipe::{ModifierKind, TrueColorGreenSpec};
    use composat::SensorKind;

    let ahi = RecipeRegistry::builtin_for(SensorKind::Ahi).unwrap();
    let abi = RecipeRegistry::builtin_for(SensorKind::Abi).unwrap();
    let fci = RecipeRegistry::builtin_for(SensorKind::Fci).unwrap();
    let agri = RecipeRegistry::builtin_for(SensorKind::Agri).unwrap();

    assert_eq!(ahi.list().len(), 18);
    assert_eq!(abi.list().len(), 18);
    assert_eq!(fci.list().len(), 18);
    assert_eq!(agri.list().len(), 0);

    // Same composite names across AHI, ABI, and FCI.
    let names = |r: &RecipeRegistry| -> Vec<String> {
        r.list().into_iter().map(|c| c.name.clone()).collect()
    };
    assert_eq!(names(&ahi), names(&abi));
    assert_eq!(names(&ahi), names(&fci));

    // True color green variant & Rayleigh bands.
    match &ahi.get("true_color").unwrap().kind {
        CompositeKind::TrueColor(spec) => {
            assert_eq!(spec.red.band, bk("B03"));
            assert_eq!(spec.blue.band, bk("B01"));
            assert!(matches!(
                &spec.green,
                TrueColorGreenSpec::HybridGreen { base, nir, fraction, modifiers }
                if *base == bk("B02") && *nir == bk("B04") && (*fraction - 0.15).abs() < 1e-6
                    && modifiers == &[ModifierKind::SunzCorrected, ModifierKind::RayleighCorrected]
            ));
            assert_eq!(spec.sharpen.high_res_band, bk("B03"));
        }
        _ => panic!("expected AHI true_color to be TrueColor"),
    }
    assert_eq!(ahi.get("true_color").unwrap().rayleigh_bands(), bks(&["B01", "B02", "B03"]));

    match &abi.get("true_color").unwrap().kind {
        CompositeKind::TrueColor(spec) => {
            assert_eq!(spec.red.band, bk("C02"));
            assert_eq!(spec.blue.band, bk("C01"));
            assert!(matches!(
                &spec.green,
                TrueColorGreenSpec::SyntheticGreen { red, nir, blue, weights, modifiers }
                if *red == bk("C02") && *nir == bk("C03") && *blue == bk("C01")
                    && *weights == [0.45, 0.10, 0.45]
                    && modifiers == &[ModifierKind::SunzCorrected, ModifierKind::RayleighCorrected]
            ));
            assert_eq!(spec.sharpen.high_res_band, bk("C02"));
        }
        _ => panic!("expected ABI true_color to be TrueColor"),
    }
    assert_eq!(abi.get("true_color").unwrap().rayleigh_bands(), bks(&["C01", "C02"]));

    match &fci.get("true_color").unwrap().kind {
        CompositeKind::TrueColor(spec) => {
            assert_eq!(spec.red.band, bk("vis_06"));
            assert_eq!(spec.blue.band, bk("vis_04"));
            assert!(matches!(
                &spec.green,
                TrueColorGreenSpec::HybridGreen { base, nir, .. }
                if *base == bk("vis_05") && *nir == bk("vis_08")
            ));
            assert_eq!(spec.sharpen.high_res_band, bk("vis_06"));
        }
        _ => panic!("expected FCI true_color to be TrueColor"),
    }
    assert_eq!(fci.get("true_color").unwrap().rayleigh_bands(), bks(&["vis_04", "vis_05", "vis_06"]));

    // GeoColor green variant & inherited modifiers (including sunz_reduced).
    for (reg, is_synthetic) in [(&ahi, false), (&fci, false), (&abi, true)] {
        match &reg.get("geo_color").unwrap().kind {
            CompositeKind::DayNight(dn) => {
                assert_eq!(dn.lim_low_deg, 78.0);
                assert_eq!(dn.lim_high_deg, 88.0);
                let expected_mods = [
                    ModifierKind::SunzCorrected,
                    ModifierKind::RayleighCorrected,
                    ModifierKind::SunzReduced,
                ];
                assert_eq!(dn.day.red.modifiers, expected_mods);
                assert_eq!(dn.day.blue.modifiers, expected_mods);
                match &dn.day.green {
                    TrueColorGreenSpec::SyntheticGreen { modifiers, .. } => {
                        assert!(is_synthetic);
                        assert_eq!(modifiers, &expected_mods);
                    }
                    TrueColorGreenSpec::NdviHybridGreen { modifiers, .. } => {
                        assert!(!is_synthetic);
                        assert_eq!(modifiers, &expected_mods);
                    }
                    other => panic!("unexpected geo_color green: {other:?}"),
                }
            }
            _ => panic!("expected geo_color to be DayNight"),
        }
    }

    // true_color_with_night_ir day spec must match true_color spec verbatim on all 3 sensors.
    for reg in [&ahi, &abi, &fci] {
        let tc_spec = match &reg.get("true_color").unwrap().kind {
            CompositeKind::TrueColor(s) => s,
            _ => panic!("expected TrueColor"),
        };
        let tcn_day = match &reg.get("true_color_with_night_ir").unwrap().kind {
            CompositeKind::DayNight(dn) => &dn.day,
            _ => panic!("expected DayNight"),
        };
        assert_eq!(tc_spec, tcn_day, "day spec mismatch on {}", reg.sensor());
    }

    // natural_color must sharpen with red (0.64um), not nir_16.
    assert_eq!(
        match &ahi.get("natural_color").unwrap().kind {
            CompositeKind::TrueColor(s) => s.sharpen.high_res_band.clone(),
            _ => panic!("expected TrueColor"),
        },
        bk("B03")
    );
    assert_eq!(
        match &abi.get("natural_color").unwrap().kind {
            CompositeKind::TrueColor(s) => s.sharpen.high_res_band.clone(),
            _ => panic!("expected TrueColor"),
        },
        bk("C02")
    );
    assert_eq!(
        match &fci.get("natural_color").unwrap().kind {
            CompositeKind::TrueColor(s) => s.sharpen.high_res_band.clone(),
            _ => panic!("expected TrueColor"),
        },
        bk("vis_06")
    );

    // FCI maps ir_112 -> ir_105 for fog, day_microphysics, cloudtop, and snow.
    assert_eq!(fci.get("fog").unwrap().required_bands(), bks(&["ir_105", "ir_123", "ir_87"]));
    assert_eq!(
        fci.get("day_microphysics").unwrap().required_bands(),
        bks(&["ir_105", "ir_133", "ir_38", "vis_08"])
    );
    assert_eq!(
        fci.get("cloudtop").unwrap().required_bands(),
        bks(&["ir_105", "ir_123", "ir_38"])
    );
    assert_eq!(
        fci.get("snow").unwrap().required_bands(),
        bks(&["ir_105", "ir_133", "ir_38", "nir_16", "vis_08"])
    );

    // ABI spot checks for alias mapping.
    assert_eq!(abi.get("dust").unwrap().required_bands(), bks(&["C11", "C13", "C15"]));
    assert_eq!(abi.get("airmass").unwrap().required_bands(), bks(&["C08", "C10", "C12", "C13"]));
    assert_eq!(abi.get("fire_temperature").unwrap().required_bands(), bks(&["C05", "C06", "C07"]));
    assert_eq!(abi.get("fire_temperature").unwrap().calibration_target(), CalibrationTarget::Radiance);
}

#[test]
fn test_day_reference_and_top_level_modifiers() {
    use composat::recipe::{ModifierKind, TrueColorGreenSpec};

    let mut reg = RecipeRegistry::builtin().unwrap();
    reg.load_toml_str(
        r#"
[composites.aaa_night]
type = "day_night"
day = "zzz_day"
[composites.aaa_night.night]
kind = "night_ir_alpha"
red   = { expr = "ir_39",  min = 305.0, max = 220.0 }
green = { expr = "ir_105", min = 300.0, max = 210.0 }
blue  = { expr = "ir_123", min = 298.0, max = 210.0 }
alpha = { expr = "ir_105", min = 300.0, max = 210.0 }

[composites.zzz_day]
type = "true_color"
modifiers = ["sunz_corrected", "rayleigh_corrected"]
red   = { band = "vis_red" }
green = { band = "vis_green", modifiers = [] }
blue  = { band = "vis_blue" }
"#,
    )
    .unwrap();

    let day_spec = match &reg.get("zzz_day").unwrap().kind {
        CompositeKind::TrueColor(s) => s.clone(),
        _ => panic!("expected TrueColor"),
    };
    assert_eq!(
        day_spec.red.modifiers,
        vec![ModifierKind::SunzCorrected, ModifierKind::RayleighCorrected]
    );
    assert_eq!(
        day_spec.blue.modifiers,
        vec![ModifierKind::SunzCorrected, ModifierKind::RayleighCorrected]
    );
    match &day_spec.green {
        TrueColorGreenSpec::Single(ch) => assert!(ch.modifiers.is_empty()),
        _ => panic!("expected Single green"),
    }

    let night_day_spec = match &reg.get("aaa_night").unwrap().kind {
        CompositeKind::DayNight(dn) => dn.day.clone(),
        _ => panic!("expected DayNight"),
    };
    assert_eq!(day_spec, night_day_spec);

    // Partial patch override on `true_color` (omitting `type`) preserves channels/modifiers
    // and propagates the updated day spec to already-registered `true_color_with_night_ir`.
    reg.load_toml_str(
        r#"
[composites.true_color]
description = "Patched True Color"
enhancement = "crefl_true_color"
"#,
    )
    .unwrap();
    let patched_tc = reg.get("true_color").unwrap();
    assert_eq!(patched_tc.description, "Patched True Color");
    let patched_tc_spec = match &patched_tc.kind {
        CompositeKind::TrueColor(s) => s,
        _ => panic!("expected TrueColor"),
    };
    assert!(matches!(patched_tc_spec.enhancement, RgbEnhancement::PiecewiseLinear(_)));
    assert_eq!(
        patched_tc_spec.red.modifiers,
        vec![ModifierKind::SunzCorrected, ModifierKind::RayleighCorrected]
    );
    match &reg.get("true_color_with_night_ir").unwrap().kind {
        CompositeKind::DayNight(dn) => assert_eq!(&dn.day, patched_tc_spec),
        _ => panic!("expected DayNight"),
    }

    // Patching an unknown composite without `type` must fail.
    let err = reg
        .load_toml_str(
            r#"
[composites.nonexistent_patch]
description = "Missing type"
"#,
        )
        .expect_err("must reject patch without type for new composite");
    assert!(matches!(err, ComposatError::Recipe(_)), "unexpected err: {err:?}");

    // Invalid day references and mixing day with inline channels must fail.
    for bad in [
        r#"
[composites.bad_day_missing]
type = "day_night"
day = "does_not_exist"
[composites.bad_day_missing.night]
kind = "night_ir_alpha"
red   = { expr = "ir_39",  min = 305.0, max = 220.0 }
green = { expr = "ir_105", min = 300.0, max = 210.0 }
blue  = { expr = "ir_123", min = 298.0, max = 210.0 }
alpha = { expr = "ir_105", min = 300.0, max = 210.0 }
"#,
        r#"
[composites.bad_day_wrong_type]
type = "day_night"
day = "dust"
[composites.bad_day_wrong_type.night]
kind = "night_ir_alpha"
red   = { expr = "ir_39",  min = 305.0, max = 220.0 }
green = { expr = "ir_105", min = 300.0, max = 210.0 }
blue  = { expr = "ir_123", min = 298.0, max = 210.0 }
alpha = { expr = "ir_105", min = 300.0, max = 210.0 }
"#,
        r#"
[composites.bad_day_with_inline]
type = "day_night"
day = "true_color"
red = { band = "vis_red" }
[composites.bad_day_with_inline.night]
kind = "night_ir_alpha"
red   = { expr = "ir_39",  min = 305.0, max = 220.0 }
green = { expr = "ir_105", min = 300.0, max = 210.0 }
blue  = { expr = "ir_123", min = 298.0, max = 210.0 }
alpha = { expr = "ir_105", min = 300.0, max = 210.0 }
"#,
        r#"
[composites.bad_day_with_atmosphere]
type = "day_night"
day = "true_color"
atmosphere = "midlatitude_summer"
[composites.bad_day_with_atmosphere.night]
kind = "night_ir_alpha"
red   = { expr = "ir_39",  min = 305.0, max = 220.0 }
green = { expr = "ir_105", min = 300.0, max = 210.0 }
blue  = { expr = "ir_123", min = 298.0, max = 210.0 }
alpha = { expr = "ir_105", min = 300.0, max = 210.0 }
"#,
        r#"
[composites.bad_day_with_modifiers]
type = "day_night"
day = "true_color"
modifiers = ["sunz_corrected"]
[composites.bad_day_with_modifiers.night]
kind = "night_ir_alpha"
red   = { expr = "ir_39",  min = 305.0, max = 220.0 }
green = { expr = "ir_105", min = 300.0, max = 210.0 }
blue  = { expr = "ir_123", min = 298.0, max = 210.0 }
alpha = { expr = "ir_105", min = 300.0, max = 210.0 }
"#,
        r#"
[composites.bad_day_with_enhancement]
type = "day_night"
day = "true_color"
enhancement = "crefl_true_color"
[composites.bad_day_with_enhancement.night]
kind = "night_ir_alpha"
red   = { expr = "ir_39",  min = 305.0, max = 220.0 }
green = { expr = "ir_105", min = 300.0, max = 210.0 }
blue  = { expr = "ir_123", min = 298.0, max = 210.0 }
alpha = { expr = "ir_105", min = 300.0, max = 210.0 }
"#,
        r#"
[composites.bad_day_with_sharpen]
type = "day_night"
day = "true_color"
sharpen = { enabled = false }
[composites.bad_day_with_sharpen.night]
kind = "night_ir_alpha"
red   = { expr = "ir_39",  min = 305.0, max = 220.0 }
green = { expr = "ir_105", min = 300.0, max = 210.0 }
blue  = { expr = "ir_123", min = 298.0, max = 210.0 }
alpha = { expr = "ir_105", min = 300.0, max = 210.0 }
"#,
    ] {
        let mut r = RecipeRegistry::builtin().unwrap();
        let err = r.load_toml_str(bad).expect_err("must reject invalid day_night");
        assert!(matches!(err, ComposatError::Recipe(_)), "unexpected err: {err:?}");
    }

    // Scientific-notation weights parse properly while band names ending in 'e' still split on '-'.
    assert_eq!(
        ChannelExpr::parse("1e-3 * B01 - 2.5E+1 * B02").unwrap(),
        ChannelExpr::Linear(vec![(1e-3, bk("B01")), (-25.0, bk("B02"))])
    );
    assert_eq!(
        ChannelExpr::parse("-1.e-2 * B03").unwrap(),
        ChannelExpr::Linear(vec![(-1e-2, bk("B03"))])
    );
    assert_eq!(
        ChannelExpr::parse("vis_blue-B01").unwrap(),
        ChannelExpr::Difference(bk("vis_blue"), bk("B01"))
    );
}

#[test]
fn test_standard_aliases_in_external_recipes_and_single_band_resolve() {
    use composat::SensorKind;

    let custom = r#"
[composites.custom_split]
type = "single_band"
channel = { expr = "ir_123 - ir_105", min = -4.0, max = 2.0 }
"#;

    for (sensor, expected_a, expected_b) in [
        (SensorKind::Ahi, "B15", "B13"),
        (SensorKind::Abi, "C15", "C13"),
        (SensorKind::Fci, "ir_123", "ir_105"),
    ] {
        let mut reg = RecipeRegistry::builtin_for(sensor).unwrap();
        reg.load_toml_str(custom).unwrap();
        match &reg.get("custom_split").unwrap().kind {
            CompositeKind::SingleBand { channel, .. } => {
                assert_eq!(channel.expr, ChannelExpr::Difference(bk(expected_a), bk(expected_b)));
            }
            _ => panic!("expected SingleBand"),
        }
    }

    // External recipe using unmapped standard alias `vis_green` on ABI must error immediately.
    let mut abi = RecipeRegistry::builtin_for(SensorKind::Abi).unwrap();
    let err = abi
        .load_toml_str(
            r#"
[composites.needs_green]
type = "single_band"
channel = { expr = "vis_green", min = 0.0, max = 100.0 }
"#,
        )
        .expect_err("unmapped vis_green alias on ABI must fail");
    assert!(matches!(err, ComposatError::Recipe(_)));

    // required_bands_for supports standard aliases on AHI.
    let ahi = RecipeRegistry::builtin_for(SensorKind::Ahi).unwrap();
    assert_eq!(ahi.required_bands_for("ir_105").unwrap(), bks(&["B13"]));
}

#[test]
fn test_unified_enhancement_presets_and_overrides() {
    use composat::SensorKind;

    let reg = RecipeRegistry::builtin_for(SensorKind::Ahi).unwrap();
    let agri = RecipeRegistry::builtin_for(SensorKind::Agri).unwrap();
    assert_eq!(reg.list_enhancements().len(), 5);
    assert_eq!(agri.list_enhancements().len(), 5);
    assert_eq!(agri.list().len(), 0);
    for name in [
        "cira_true_color",
        "crefl_true_color",
        "natural_color_gamma",
        "ir_clouds_spectral",
        "ir_clouds_grey",
    ] {
        assert!(reg.enhancement(name).is_some(), "missing enhancement '{name}'");
    }

    // colorized_ir_clouds is SingleBand with Colormap: allows Rgba8/Rgb8/Float32, rejects Gray8.
    let cir = reg.get("colorized_ir_clouds").unwrap();
    assert!(cir.is_single_band());
    assert!(cir.validate_format(PixelFormat::Rgba8).is_ok());
    assert!(cir.validate_format(PixelFormat::Rgb8 { nodata: 0 }).is_ok());
    assert!(cir.validate_format(PixelFormat::Float32).is_ok());
    assert!(matches!(
        cir.validate_format(PixelFormat::Gray8 { nodata: 0 }),
        Err(ComposatError::Recipe(_))
    ));

    // Applying crefl_true_color overrides true_color and geo_color day enhancement.
    let tc = reg.get("true_color").unwrap();
    let tc_crefl = reg.apply_enhancement(tc, "crefl_true_color").unwrap();
    match &tc_crefl.kind {
        CompositeKind::TrueColor(spec) => {
            assert!(matches!(spec.enhancement, RgbEnhancement::PiecewiseLinear(_)));
        }
        _ => panic!("expected TrueColor"),
    }
    let gc = reg.get("geo_color").unwrap();
    let gc_crefl = reg.apply_enhancement(gc, "crefl_true_color").unwrap();
    match &gc_crefl.kind {
        CompositeKind::DayNight(dn) => {
            assert!(matches!(dn.day.enhancement, RgbEnhancement::PiecewiseLinear(_)));
        }
        _ => panic!("expected DayNight"),
    }

    // Applying ir_clouds_spectral to single-band B13 renders exact colormap RGBA and rejects Gray8.
    let dummy_area =
        AreaDefinition::from_lonlat_bbox("dummy", "EPSG:4326", [100.0, 10.0, 110.0, 20.0], 4, 4)
            .unwrap();
    let ir105 = CompositeRecipe::for_band_meta(&BandMeta {
        key: bk("B13"),
        area: dummy_area,
        central_wavelength_um: 10.407,
        nominal_resolution_m: 2000,
        quantity: PhysicalQuantity::BrightnessTemperatureK,
    });
    let ir105_colored = reg.apply_enhancement(&ir105, "ir_clouds_spectral").unwrap();
    assert!(matches!(
        ir105_colored.validate_format(PixelFormat::Gray8 { nodata: 0 }),
        Err(ComposatError::Recipe(_))
    ));
    let vals = [193.15f32, 253.15, 303.15, f32::NAN];
    let mut map = BandTileMap::new();
    map.insert(bk("B13"), &vals);
    let mut scratch = CompositeScratch::new();
    let mut out = vec![0u8; vals.len() * 4];
    evaluate_composite_tile(&ir105_colored, &map, PixelFormat::Rgba8, &mut scratch, &mut out)
        .unwrap();
    assert_eq!(&out[0..4], &[158, 1, 66, 255]);
    assert_eq!(&out[4..8], &[255, 255, 255, 255]);
    assert_eq!(&out[8..12], &[0, 0, 0, 255]);
    assert_eq!(&out[12..16], &[0, 0, 0, 0]);

    // Incompatible or unknown presets fail cleanly.
    let dust = reg.get("dust").unwrap();
    assert!(matches!(
        reg.apply_enhancement(dust, "ir_clouds_spectral"),
        Err(ComposatError::Recipe(_))
    ));
    assert!(matches!(
        reg.apply_enhancement(tc, "ir_clouds_spectral"),
        Err(ComposatError::Recipe(_))
    ));
    assert!(matches!(
        reg.apply_enhancement(&ir105, "cira_true_color"),
        Err(ComposatError::Recipe(_))
    ));
    assert!(matches!(
        reg.apply_enhancement(tc, "does_not_exist"),
        Err(ComposatError::Recipe(_))
    ));
    // Double-check EnhancementPreset metadata helpers.
    assert_eq!(reg.enhancement("ir_clouds_spectral").unwrap().preset.target_label(), "scalar");
    assert_eq!(reg.enhancement("cira_true_color").unwrap().preset.target_label(), "rgb");
    assert_eq!(reg.enhancement("crefl_true_color").unwrap().preset.target_label(), "any");
    assert!(matches!(
        reg.enhancement("ir_clouds_spectral").unwrap().preset,
        EnhancementPreset::Colormap(_)
    ));

    // Legacy type = "colorized_band" is no longer supported.
    let mut r = RecipeRegistry::builtin().unwrap();
    let err = r
        .load_toml_str(
            r#"
[composites.legacy_cir]
type = "colorized_band"
channel = { expr = "B13" }
palettes = [{ colors = "greys", min_value = 200.0, max_value = 300.0 }]
"#,
        )
        .expect_err("legacy colorized_band type must be rejected");
    assert!(matches!(err, ComposatError::Recipe(_)));
}

#[test]
fn test_required_bands_for_sensors_and_aliases() {
    use composat::SensorKind;

    let ahi = RecipeRegistry::builtin_for(SensorKind::Ahi).unwrap();
    assert_eq!(
        ahi.required_bands_for("true_color_with_night_ir").unwrap(),
        vec![
            bk("B01"),
            bk("B02"),
            bk("B03"),
            bk("B04"),
            bk("B07"),
            bk("B13"),
            bk("B15"),
        ]
    );
    assert_eq!(ahi.required_bands_for("B13").unwrap(), vec![bk("B13")]);
    assert_eq!(ahi.required_bands_for("ir_105").unwrap(), vec![bk("B13")]);
    assert!(matches!(
        ahi.required_bands_for("unknown_composite"),
        Err(ComposatError::CompositeNotFound(_))
    ));

    let abi = RecipeRegistry::builtin_for(SensorKind::Abi).unwrap();
    assert_eq!(
        abi.required_bands_for("true_color").unwrap(),
        vec![bk("C01"), bk("C02"), bk("C03")]
    );
    assert_eq!(abi.required_bands_for("C13").unwrap(), vec![bk("C13")]);
    assert_eq!(abi.required_bands_for("ir_105").unwrap(), vec![bk("C13")]);

    let fci = RecipeRegistry::builtin_for(SensorKind::Fci).unwrap();
    assert_eq!(
        fci.required_bands_for("dust").unwrap(),
        vec![bk("ir_105"), bk("ir_123"), bk("ir_87")]
    );
    assert_eq!(fci.required_bands_for("ir_105").unwrap(), vec![bk("ir_105")]);
    assert_eq!(fci.required_bands_for("ir_112").unwrap(), vec![bk("ir_105")]);
    assert!(matches!(
        fci.required_bands_for("does_not_exist"),
        Err(ComposatError::CompositeNotFound(_))
    ));
}
