use composat::band::CalibrationTarget;
use composat::compositor::{evaluate_composite_tile, BandTileMap, CompositeScratch};
use composat::enhancer::{
    RgbEnhancement,
    ScalarEnhancement,
};
use composat::recipe::{ChannelExpr, CompositeKind};
use composat::{ComposatError, PixelFormat, RecipeRegistry};
use tempfile::TempDir;

use crate::common::util::{bk, bks};

#[test]
fn test_builtin_recipes_load_and_validate() {
    let reg = RecipeRegistry::builtin().expect("built-in recipes must load cleanly");
    let names = [
        "true_color", "true_color_with_night_ir", "geo_color", "colorized_ir_clouds",
        "natural_color", "airmass", "dust", "ash", "night_microphysics", "fog",
        "day_microphysics", "convection", "fire_temperature", "cloud_phase_distinction",
        "cloudtop", "simple_water_vapor", "differential_water_vapor", "snow",
    ];
    for name in names {
        let comp = reg.get(name).unwrap_or_else(|e| panic!("missing '{name}': {e}"));
        assert!(!comp.required_bands().is_empty());
        assert_eq!(comp.native_resolution_m, None, "{name} should not hardcode native_resolution_m");
    }
    assert_eq!(reg.list().len(), 18);

    for removed in ["true_color_raw", "fog_ahi", "day_microphysics_ahi", "water_vapors1", "mid_vapor", "solar_reflectance_39um"] {
        assert!(reg.get(removed).is_err(), "expected '{removed}' to be removed");
    }

    let get_rgb_diff = |name: &str| match &reg.get(name).unwrap().kind {
        CompositeKind::RgbDiff { red, green, blue, enhancement: RgbEnhancement::PerChannel { red: sr, green: sg, blue: sb } } => (red, green, blue, sr, sg, sb),
        _ => panic!("expected {name} to be RgbDiff with PerChannel enhancement"),
    };

    let (r, g, b, sr, sg, sb) = get_rgb_diff("fog");
    assert_eq!(reg.get("fog").unwrap().required_bands(), bks(&["B11", "B13", "B14", "B15"]));
    assert_eq!((&r.expr, &g.expr, &b.expr), (&ChannelExpr::Difference(bk("B15"), bk("B13")), &ChannelExpr::Difference(bk("B14"), bk("B11")), &ChannelExpr::Band(bk("B13"))));
    assert_eq!(((sr.min, sr.max), (sg.min, sg.max), (sb.min, sb.max)), ((-4.0, 2.0), (0.0, 6.0), (243.0, 283.0)));

    let dm = reg.get("day_microphysics").unwrap();
    let (_, g, _, _, sg, sb) = get_rgb_diff("day_microphysics");
    assert!(dm.requires_angles() && dm.required_bands() == bks(&["B04", "B07", "B13", "B14", "B16"]));
    assert!(matches!(g.expr, ChannelExpr::NirReflectance { .. }) && (sg.gamma - 2.5).abs() < 1e-6 && (sb.min, sb.max) == (203.0, 323.0));

    let fire = reg.get("fire_temperature").unwrap();
    assert_eq!((fire.calibration_target(), fire.required_bands()), (CalibrationTarget::Radiance, bks(&["B05", "B06", "B07"])));
    assert_eq!(reg.get("cloud_phase_distinction").unwrap().required_bands(), bks(&["B03", "B05", "B13"]));
    assert_eq!(reg.get("cloudtop").unwrap().required_bands(), bks(&["B07", "B14", "B15"]));

    let (_, _, _, sr, sg, sb) = get_rgb_diff("simple_water_vapor");
    assert_eq!(reg.get("simple_water_vapor").unwrap().required_bands(), bks(&["B08", "B10", "B13"]));
    assert!((sr.min - 278.96).abs() < 1e-4 && (sr.max - 202.29).abs() < 1e-4 && (sr.gamma - 10.0).abs() < 1e-5 && (sg.gamma - 5.5).abs() < 1e-5 && (sb.gamma - 5.5).abs() < 1e-5);

    let (r, _, _, sr, sg, sb) = get_rgb_diff("differential_water_vapor");
    assert_eq!(reg.get("differential_water_vapor").unwrap().required_bands(), bks(&["B08", "B10"]));
    assert!(r.expr == ChannelExpr::Difference(bk("B10"), bk("B08")) && (sr.min, sr.max) == (30.0, -3.0) && (sr.gamma - 3.5).abs() < 1e-5 && (sg.gamma - 2.5).abs() < 1e-5 && (sb.gamma - 2.5).abs() < 1e-5);

    let snow = reg.get("snow").unwrap();
    let (_, _, b, sr, sg, sb) = get_rgb_diff("snow");
    assert!(snow.requires_angles() && snow.required_bands() == bks(&["B04", "B05", "B07", "B14", "B16"]));
    assert!(matches!(b.expr, ChannelExpr::NirReflectance { .. }) && (sr.gamma - 1.7).abs() < 1e-6 && (sg.gamma - 1.7).abs() < 1e-6 && (sb.gamma - 1.7).abs() < 1e-6);

    let cir = reg.get("colorized_ir_clouds").unwrap();
    assert!(cir.required_bands() == bks(&["B13"]) && matches!(cir.kind, CompositeKind::SingleBand { enhancement: ScalarEnhancement::Colormap(_), .. }));

    let nat = reg.get("natural_color").unwrap();
    assert!(nat.required_bands() == bks(&["B03", "B04", "B05"]) && nat.rayleigh_bands().is_empty() && nat.sharpen_enabled());

    for name in ["true_color_with_night_ir", "geo_color"] {
        let c = reg.get(name).unwrap();
        assert!(c.requires_angles() && c.uses_night_background() && c.rayleigh_bands() == bks(&["B01", "B02", "B03"]));
    }

    let (r, g, b, _, sg, _) = get_rgb_diff("dust");
    assert_eq!(reg.get("dust").unwrap().required_bands(), bks(&["B11", "B13", "B15"]));
    assert!(r.expr == ChannelExpr::Difference(bk("B15"), bk("B13")) && g.expr == ChannelExpr::Difference(bk("B13"), bk("B11")) && b.expr == ChannelExpr::Band(bk("B13")) && (sg.gamma - 2.5).abs() < 1e-6);

    let (_, _, _, _, _, sb) = get_rgb_diff("airmass");
    assert_eq!((sb.min, sb.max), (243.0, 208.0));
    assert_eq!(reg.get("convection").unwrap().required_bands(), bks(&["B03", "B05", "B07", "B08", "B10", "B13"]));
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
fn test_standard_aliases_and_required_bands_for_sensors() {
    use composat::SensorKind;

    let custom = "[composites.custom_split]\ntype = \"single_band\"\nchannel = { expr = \"ir_123 - ir_105\", min = -4.0, max = 2.0 }\n";
    for (sensor, expected_a, expected_b) in [
        (SensorKind::Ahi, "B15", "B13"),
        (SensorKind::Abi, "C15", "C13"),
        (SensorKind::Fci, "ir_123", "ir_105"),
        (SensorKind::Agri, "C14", "C13"),
    ] {
        let mut reg = RecipeRegistry::builtin_for(sensor).unwrap();
        reg.load_toml_str(custom).unwrap();
        match &reg.get("custom_split").unwrap().kind {
            CompositeKind::SingleBand { channel, .. } => assert_eq!(channel.expr, ChannelExpr::Difference(bk(expected_a), bk(expected_b))),
            _ => panic!("expected SingleBand"),
        }
    }

    let mut abi = RecipeRegistry::builtin_for(SensorKind::Abi).unwrap();
    assert!(matches!(
        abi.load_toml_str("[composites.needs_green]\ntype = \"single_band\"\nchannel = { expr = \"vis_green\", min = 0.0, max = 100.0 }\n"),
        Err(ComposatError::Recipe(_))
    ));
    let mut agri = RecipeRegistry::builtin_for(SensorKind::Agri).unwrap();
    for unmapped in ["vis_green", "ir_97"] {
        assert!(matches!(
            agri.load_toml_str(&format!("[composites.needs_{unmapped}]\ntype = \"single_band\"\nchannel = {{ expr = \"{unmapped}\", min = 0.0, max = 100.0 }}\n")),
            Err(ComposatError::Recipe(_))
        ), "expected AGRI unmapped alias error for {unmapped}");
    }

    for (sensor, query, expected) in [
        (SensorKind::Ahi, "true_color_with_night_ir", &["B01", "B02", "B03", "B04", "B07", "B13", "B15"][..]),
        (SensorKind::Ahi, "B13", &["B13"]),
        (SensorKind::Ahi, "ir_105", &["B13"]),
        (SensorKind::Abi, "true_color", &["C01", "C02", "C03"]),
        (SensorKind::Abi, "C13", &["C13"]),
        (SensorKind::Abi, "ir_105", &["C13"]),
        (SensorKind::Fci, "dust", &["ir_105", "ir_123", "ir_87"]),
        (SensorKind::Fci, "ir_105", &["ir_105"]),
        (SensorKind::Fci, "ir_112", &["ir_105"]),
        (SensorKind::Agri, "true_color", &["C01", "C02", "C03"]),
        (SensorKind::Agri, "true_color_with_night_ir", &["C01", "C02", "C03", "C08", "C13", "C14"]),
        (SensorKind::Agri, "fire_temperature", &["C05", "C06", "C07"]),
        (SensorKind::Agri, "dust", &["C12", "C13", "C14"]),
        (SensorKind::Agri, "ir_39", &["C08"]),
        (SensorKind::Agri, "ir_112", &["C13"]),
        (SensorKind::Agri, "C13", &["C13"]),
    ] {
        let reg = RecipeRegistry::builtin_for(sensor).unwrap();
        assert_eq!(reg.required_bands_for(query).unwrap(), bks(expected), "{sensor}/{query}");
    }
    for (sensor, missing) in [
        (SensorKind::Ahi, "unknown_composite"),
        (SensorKind::Fci, "does_not_exist"),
        (SensorKind::Agri, "airmass"),
    ] {
        let reg = RecipeRegistry::builtin_for(sensor).unwrap();
        assert!(matches!(reg.required_bands_for(missing), Err(ComposatError::CompositeNotFound(_))));
    }
}

#[test]
fn test_recipe_schema_denies_unknown_fields_and_validates_sza_bounds() {
    use composat::SensorKind;

    for sensor in [SensorKind::Ahi, SensorKind::Abi, SensorKind::Fci, SensorKind::Agri] {
        RecipeRegistry::builtin_for(sensor).unwrap_or_else(|e| panic!("builtin_for({sensor}) failed: {e}"));
    }

    for (label, toml_str) in [
        ("RecipeFile", "typo_top = true\n"),
        ("RawChannelSpec", "[composites.bad]\ntype = \"single_band\"\nchannel = { expr = \"B13\", min = 200.0, max = 300.0, gmma = 2.0 }\n"),
        ("RawSharpenSpec", "[composites.bad]\ntype = \"true_color\"\nred = { band = \"B03\" }\ngreen = { band = \"B02\" }\nblue = { band = \"B01\" }\nsharpen = { enabled = true, high_res_band = \"B03\", unknown_sharpen = 1 }\n"),
        ("RawNightLayerSpec", "[composites.bad]\ntype = \"day_night\"\nday = \"true_color\"\n[composites.bad.night]\nkind = \"night_ir_alpha\"\nred = { expr = \"ir_39\", min = 305.0, max = 220.0 }\ngreen = { expr = \"ir_105\", min = 300.0, max = 210.0 }\nblue = { expr = \"ir_123\", min = 298.0, max = 210.0 }\nalpha = { expr = \"ir_105\", min = 300.0, max = 210.0 }\nextra_night = true\n"),
        ("RawEnhancementSpec", "[enhancements.bad]\nkind = \"linear\"\nmin = 0.0\nmax = 100.0\nextra_enh = 1\n"),
        ("Inline Enh", "[composites.bad]\ntype = \"single_band\"\nchannel = { expr = \"B13\" }\nenhancement = { kind = \"linear\", min = 200.0, max = 300.0, bogus = 2 }\n"),
        ("RawPaletteSegment", "[enhancements.bad]\nkind = \"colormap\"\npalettes = [{ colors = \"greys\", min_value = 200.0, max_value = 300.0, extra_pal = 1 }]\n"),
        ("RawStretchParams", "[enhancements.bad]\nkind = \"per_channel\"\nred = { min = 0.0, max = 1.0, extra_s = 1 }\ngreen = { min = 0.0, max = 1.0 }\nblue = { min = 0.0, max = 1.0 }\n"),
    ] {
        let mut reg = RecipeRegistry::builtin().unwrap();
        assert!(matches!(reg.load_toml_str(toml_str), Err(ComposatError::Recipe(_))), "{label}");
    }
    assert!(matches!(RecipeRegistry::builtin().unwrap().load_yaml_str("unknown_yaml_key: 123\n"), Err(ComposatError::Recipe(_))));

    let tc_with = |extra: &str| format!("[composites.sza_test]\ntype = \"true_color\"\nred = {{ band = \"B03\" }}\ngreen = {{ band = \"B02\" }}\nblue = {{ band = \"B01\" }}\n{extra}\n");
    for (extra, ok) in [
        ("sunz_reduce_max_sza = 180.1", false),
        ("sunz_reduce_limit = 95.0", false),
        ("sunz_max_sza = 180.0", true),
        ("sunz_reduce_max_sza = 180.0", true),
        ("sunz_reduce_limit = 95.0\nsunz_reduce_max_sza = 180.0", true),
    ] {
        let mut r = RecipeRegistry::builtin().unwrap();
        let res = r.load_toml_str(&tc_with(extra));
        assert_eq!(res.is_ok(), ok, "{extra}: {res:?}");
    }
}
