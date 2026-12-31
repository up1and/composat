#[path = "../common/mod.rs"]
mod common;

use proptest::prelude::*;

mod crs_metadata;
mod geo_resample;
mod numeric_modifiers;
mod recipe_expr;
mod sensor_calib_time;
mod store_scheduler;
mod writers_atomic;

/// Generates arbitrary `f32` values with extra weight on edge cases (`NaN`, `±Inf`, `±0.0`, extremes).
pub(crate) fn any_f32_special() -> impl Strategy<Value = f32> {
    prop_oneof![
        3 => any::<f32>(),
        1 => Just(f32::NAN),
        1 => Just(f32::INFINITY),
        1 => Just(f32::NEG_INFINITY),
        1 => Just(0.0_f32),
        1 => Just(-0.0_f32),
        1 => Just(f32::MAX),
        1 => Just(f32::MIN),
        1 => Just(f32::MIN_POSITIVE),
        1 => Just(-f32::MIN_POSITIVE),
    ]
}

/// Generates arbitrary `f64` values with extra weight on edge cases.
pub(crate) fn any_f64_special() -> impl Strategy<Value = f64> {
    prop_oneof![
        3 => any::<f64>(),
        1 => Just(f64::NAN),
        1 => Just(f64::INFINITY),
        1 => Just(f64::NEG_INFINITY),
        1 => Just(0.0_f64),
        1 => Just(-0.0_f64),
        1 => Just(9.969_209_97e36_f64),
    ]
}
