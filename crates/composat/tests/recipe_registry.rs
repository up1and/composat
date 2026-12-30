mod common;

use composat::band::CalibrationTarget;
use composat::compositor::{evaluate_composite_tile, BandTileMap, CompositeScratch};
use composat::enhancer::{
    RgbEnhancement,
    ScalarEnhancement,
};
use composat::recipe::{ChannelExpr, CompositeKind};
use composat::{ComposatError, PixelFormat, RecipeRegistry};
use tempfile::TempDir;

use common::util::{bk, bks};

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

#[test]
fn test_recipe_schema_denies_unknown_fields_and_validates_sza_bounds() {
    use composat::SensorKind;

    // 1. Built-in recipes for all sensors remain valid under deny_unknown_fields.
    for sensor in [
        SensorKind::Ahi,
        SensorKind::Abi,
        SensorKind::Fci,
        SensorKind::Agri,
    ] {
        RecipeRegistry::builtin_for(sensor)
            .unwrap_or_else(|e| panic!("builtin_for({sensor}) failed: {e}"));
    }

    // 2. Unknown fields rejected across all recipe TOML structs.
    let bad_tomls: &[(&str, &str)] = &[
        ("RecipeFile top-level", "typo_top = true\n"),
        (
            "RawCompositeSpec",
            r#"
[composites.bad]
type = "single_band"
channel = { expr = "B13", min = 200.0, max = 300.0 }
unknown_comp_field = 1
"#,
        ),
        (
            "RawChannelSpec",
            r#"
[composites.bad]
type = "single_band"
channel = { expr = "B13", min = 200.0, max = 300.0, gmma = 2.0 }
"#,
        ),
        (
            "RawSharpenSpec",
            r#"
[composites.bad]
type = "true_color"
red = { band = "B03" }
green = { band = "B02" }
blue = { band = "B01" }
sharpen = { enabled = true, high_res_band = "B03", unknown_sharpen = 1 }
"#,
        ),
        (
            "RawNightLayerSpec",
            r#"
[composites.bad]
type = "day_night"
day = "true_color"
[composites.bad.night]
kind = "night_ir_alpha"
red = { expr = "ir_39", min = 305.0, max = 220.0 }
green = { expr = "ir_105", min = 300.0, max = 210.0 }
blue = { expr = "ir_123", min = 298.0, max = 210.0 }
alpha = { expr = "ir_105", min = 300.0, max = 210.0 }
extra_night = true
"#,
        ),
        (
            "RawEnhancementSpec",
            r#"
[enhancements.bad]
kind = "linear"
min = 0.0
max = 100.0
extra_enh = 1
"#,
        ),
        (
            "Inline RawEnhancementSpec",
            r#"
[composites.bad]
type = "single_band"
channel = { expr = "B13" }
enhancement = { kind = "linear", min = 200.0, max = 300.0, bogus = 2 }
"#,
        ),
        (
            "RawPaletteSegment",
            r#"
[enhancements.bad]
kind = "colormap"
palettes = [{ colors = "greys", min_value = 200.0, max_value = 300.0, extra_pal = 1 }]
"#,
        ),
        (
            "RawStretchParams",
            r#"
[enhancements.bad]
kind = "per_channel"
red = { min = 0.0, max = 1.0, extra_s = 1 }
green = { min = 0.0, max = 1.0 }
blue = { min = 0.0, max = 1.0 }
"#,
        ),
    ];
    for &(label, toml_str) in bad_tomls {
        let mut reg = RecipeRegistry::builtin().unwrap();
        let err = reg
            .load_toml_str(toml_str)
            .expect_err(&format!("{label}: expected unknown field error"));
        assert!(
            matches!(err, ComposatError::Recipe(_)),
            "{label}: unexpected err {err:?}"
        );
    }

    // 3. Unknown top-level field rejected in YAML as well.
    let mut reg = RecipeRegistry::builtin().unwrap();
    let yaml_err = reg
        .load_yaml_str("unknown_yaml_key: 123\n")
        .expect_err("expected YAML unknown field error");
    assert!(matches!(yaml_err, ComposatError::Recipe(_)), "{yaml_err:?}");

    // 4. SZA upper bounds (<= 180.0) and sunz_reduce_limit vs default max_sza_deg (90.0).
    let tc_with = |extra: &str| {
        format!(
            r#"
[composites.sza_test]
type = "true_color"
red = {{ band = "B03" }}
green = {{ band = "B02" }}
blue = {{ band = "B01" }}
{extra}
"#
        )
    };
    for (label, extra) in [
        ("sunz_max_sza > 180", "sunz_max_sza = 180.1"),
        ("sunz_reduce_max_sza > 180", "sunz_reduce_max_sza = 180.1"),
        (
            "sunz_reduce_limit >= default max_sza_deg",
            "sunz_reduce_limit = 95.0",
        ),
    ] {
        let mut r = RecipeRegistry::builtin().unwrap();
        let err = r
            .load_toml_str(&tc_with(extra))
            .expect_err(&format!("{label}: expected Recipe error"));
        assert!(
            matches!(err, ComposatError::Recipe(_)),
            "{label}: unexpected err {err:?}"
        );
    }
    for (label, extra) in [
        ("sunz_max_sza == 180", "sunz_max_sza = 180.0"),
        ("sunz_reduce_max_sza == 180", "sunz_reduce_max_sza = 180.0"),
        (
            "sunz_reduce_limit = 95 with max = 180",
            "sunz_reduce_limit = 95.0\nsunz_reduce_max_sza = 180.0",
        ),
    ] {
        let mut r = RecipeRegistry::builtin().unwrap();
        r.load_toml_str(&tc_with(extra))
            .unwrap_or_else(|e| panic!("{label}: expected Ok, got {e}"));
    }
}
