//! Group 5: Recipe schema strictness, SZA upper bounds, day_night conflicts, and ChannelExpr parsing.
//! Covers historical fixes: `0f78839`, `3ceb75d`.

use proptest::prelude::*;

use composat::band::BandKey;
use composat::compositor::{eval_channel_expr, BandTileMap};
use composat::recipe::ChannelExpr;
use composat::{ComposatError, RecipeRegistry};

const BANDS: [&str; 4] = ["B01", "B03", "vis_blue", "ir_105"];

proptest! {
    #[test]
    fn channel_expr_sci_notation_parse_and_eval(
        terms in prop::collection::vec(
            (
                (-50.0_f32..50.0_f32).prop_filter("non-zero weight", |w| w.abs() > 0.01),
                0usize..4,
                any::<bool>(),
            ),
            1..=4,
        ),
        b0 in 10.0_f32..300.0,
        b1 in 10.0_f32..300.0,
        b2 in 10.0_f32..300.0,
        b3 in 10.0_f32..300.0,
    ) {
        let vals = [b0, b1, b2, b3];
        let mut expr_str = String::new();
        let mut expected = 0.0_f64;

        for (idx, &(w, bi, use_sci)) in terms.iter().enumerate() {
            let abs_w = w.abs();
            let w_fmt = if use_sci {
                format!("{abs_w:.3e}")
            } else {
                format!("{abs_w:.3}")
            };
            let parsed_w: f64 = w_fmt.parse().unwrap();
            if idx == 0 {
                if w < 0.0 {
                    expr_str.push('-');
                    expected -= parsed_w * vals[bi] as f64;
                } else {
                    expected += parsed_w * vals[bi] as f64;
                }
            } else if w < 0.0 {
                expr_str.push_str(" - ");
                expected -= parsed_w * vals[bi] as f64;
            } else {
                expr_str.push_str(" + ");
                expected += parsed_w * vals[bi] as f64;
            }
            expr_str.push_str(&format!("{w_fmt} * {}", BANDS[bi]));
        }

        let expr = ChannelExpr::parse(&expr_str)
            .unwrap_or_else(|e| panic!("failed to parse '{expr_str}': {e}"));
        let mut map = BandTileMap::new();
        let a0 = [b0];
        let a1 = [b1];
        let a2 = [b2];
        let a3 = [b3];
        map.insert(BandKey::new(BANDS[0]), &a0);
        map.insert(BandKey::new(BANDS[1]), &a1);
        map.insert(BandKey::new(BANDS[2]), &a2);
        map.insert(BandKey::new(BANDS[3]), &a3);

        let mut out = [0.0_f32];
        eval_channel_expr(&expr, &map, &mut out).unwrap();
        let diff = (out[0] as f64 - expected).abs();
        prop_assert!(diff < 0.05, "expr='{expr_str}' got={} expected={} diff={diff}", out[0], expected);
    }

    #[test]
    fn recipe_schema_rejects_unknown_fields(
        bad_key in "[a-z][a-z0-9_]{3,10}".prop_filter("not real field", |k| {
            !matches!(k.as_str(), "type" | "description" | "channel" | "red" | "green" | "blue" | "calibration" | "enhancement" | "native_resolution_m" | "day" | "night" | "modifiers" | "atmosphere" | "sharpen")
        }),
    ) {
        let toml_str = format!(
            "[composites.bad_comp]\ntype = \"single_band\"\nchannel = {{ expr = \"B13\" }}\n{bad_key} = 123\n"
        );
        let mut reg = RecipeRegistry::builtin().unwrap();
        let err = reg.load_toml_str(&toml_str).unwrap_err();
        prop_assert!(matches!(err, ComposatError::Recipe(_)), "unexpected err: {err:?}");
    }

    #[test]
    fn recipe_rejects_sza_above_180(sza in 180.1_f32..500.0_f32) {
        let toml_str = format!(
            "[composites.true_color]\nsunz_max_sza = {sza}\n"
        );
        let mut reg = RecipeRegistry::builtin().unwrap();
        let err = reg.load_toml_str(&toml_str).unwrap_err();
        prop_assert!(matches!(err, ComposatError::Recipe(_)), "unexpected err: {err:?}");
    }
}

#[test]
fn day_night_rejects_conflicting_day_ref_and_inline_fields() {
    for extra in [
        "modifiers = [\"sunz_corrected\"]",
        "atmosphere = \"us-standard\"",
        "sharpen = { enabled = false }",
    ] {
        let toml_str = format!(
            "[composites.true_color_with_night_ir]\nday = \"true_color\"\n{extra}\n"
        );
        let mut reg = RecipeRegistry::builtin().unwrap();
        assert!(reg.load_toml_str(&toml_str).is_err(), "expected error for {extra}");
    }
}
