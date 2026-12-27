//! Small misc helpers (band key shorthand, temp-file listing, float assertions).

use std::path::Path;

use composat::BandKey;

pub fn assert_f32_slice_eq_with_nan(actual: &[f32], expected: &[f32], label: &str) {
    assert_eq!(actual.len(), expected.len(), "length mismatch for {label}");
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        if e.is_nan() {
            assert!(a.is_nan(), "{label} pixel {i}: expected NaN, got {a}");
        } else {
            assert_eq!(
                a.to_bits(),
                e.to_bits(),
                "{label} pixel {i}: expected {e}, got {a}"
            );
        }
    }
}

pub fn list_composat_tmp_files(dir: &Path) -> Vec<String> {
    std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|name| name.starts_with(".composat_") && name.ends_with(".tmp"))
        .collect()
}

pub fn bk(s: &str) -> BandKey {
    BandKey::new(s)
}

pub fn bks(items: &[&str]) -> Vec<BandKey> {
    items.iter().map(|s| BandKey::new(s)).collect()
}
