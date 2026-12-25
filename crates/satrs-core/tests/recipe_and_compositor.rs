use satrs_core::{
    encode_rgb_tile, BandId, ChannelExpr, ChannelStretch, CompositeKind, PixelFormat,
    RecipeRegistry, SatrsError,
};
use tempfile::TempDir;

#[test]
fn test_builtin_recipes_load_and_validate() {
    let reg = RecipeRegistry::builtin().expect("built-in recipes must load cleanly");
    for name in [
        "airmass",
        "dust",
        "ash",
        "night_microphysics",
        "convection",
    ] {
        let comp = reg
            .get(name)
            .unwrap_or_else(|e| panic!("missing built-in composite '{name}': {e}"));
        assert!(!comp.required_bands().is_empty());
    }

    let dust = reg.get("dust").unwrap();
    assert_eq!(
        dust.required_bands(),
        vec![BandId::B11, BandId::B13, BandId::B15]
    );
    if let CompositeKind::RgbDiff { red, green, blue } = &dust.kind {
        assert_eq!(red.expr, ChannelExpr::Difference(BandId::B15, BandId::B13));
        assert_eq!(green.expr, ChannelExpr::Difference(BandId::B13, BandId::B11));
        assert_eq!(blue.expr, ChannelExpr::Band(BandId::B13));
        assert!((green.stretch.gamma - 2.5).abs() < 1e-6);
    } else {
        panic!("expected dust to be RgbDiff");
    }

    let airmass = reg.get("airmass").unwrap();
    if let CompositeKind::RgbDiff { blue, .. } = &airmass.kind {
        assert_eq!(blue.stretch.min, 243.0);
        assert_eq!(blue.stretch.max, 208.0);
    } else {
        panic!("expected airmass to be RgbDiff");
    }

    let conv = reg.get("convection").unwrap();
    assert_eq!(conv.native_resolution_m, Some(2000));
    assert_eq!(
        conv.required_bands(),
        vec![
            BandId::B03,
            BandId::B05,
            BandId::B07,
            BandId::B08,
            BandId::B10,
            BandId::B13
        ]
    );
}

#[test]
fn test_external_toml_and_yaml_override_and_validation_errors() {
    let mut reg = RecipeRegistry::builtin().unwrap();

    // Override `dust` and add weighted `hybrid_test` via TOML.
    let toml_override = r#"
[composites.dust]
type = "rgb_diff"
description = "Custom Dust"
red   = { expr = "B15 - B13", enhancement = "split_window_diff" }
green = { expr = "B13 - B11", enhancement = "dust_green_gamma", gamma = 2.0 }
blue  = { expr = "B13", min = 260.0, max = 290.0 }

[composites.hybrid_test]
type = "rgb_diff"
red   = { expr = "B03", min = 0.0, max = 100.0 }
green = { expr = "0.85 * B02 + 0.15 * B04", min = 0.0, max = 100.0 }
blue  = { expr = "B01", min = 0.0, max = 100.0 }
"#;
    reg.load_toml_str(toml_override).unwrap();
    assert_eq!(reg.get("dust").unwrap().description, "Custom Dust");
    if let CompositeKind::RgbDiff { green, .. } = &reg.get("dust").unwrap().kind {
        assert!((green.stretch.gamma - 2.0).abs() < 1e-6);
    }
    let hybrid = reg.get("hybrid_test").unwrap();
    if let CompositeKind::RgbDiff { green, .. } = &hybrid.kind {
        assert!(matches!(green.expr, ChannelExpr::Linear(_)));
    }

    // Load a single-band YAML recipe from disk.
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
      min: 200.0
      max: 310.0
"#,
    )
    .unwrap();
    reg.load_file(&yaml_path).unwrap();
    assert_eq!(reg.get("ir_gray").unwrap().required_bands(), vec![BandId::B13]);

    // Validation errors.
    for bad_toml in [
        r#"
[composites.bad_band]
type = "single_band"
channel = { expr = "B99", min = 0.0, max = 1.0 }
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
        assert!(matches!(err, SatrsError::Recipe(_)), "unexpected err: {err:?}");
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

    let mut rgba = vec![0u8; 4 * 4];
    encode_rgb_tile(&r, &g, &b, sr, sg, sb, PixelFormat::Rgba8, &mut rgba);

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
        sr,
        sg,
        sb,
        PixelFormat::Rgb8 { nodata: 7 },
        &mut rgb,
    );
    assert_eq!(&rgb[9..12], &[7, 7, 7]);
}
