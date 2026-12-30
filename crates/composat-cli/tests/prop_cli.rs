//! Group 8: CLI boundary guards (strip_rows=0, isolated area flags, conflicting --output, deferred --out-dir creation).
//! Covers historical fixes: `edbbc01`, `a999810`.

use std::process::Command;

use proptest::prelude::*;

fn bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_composat"))
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(16))]

    #[test]
    fn render_invalid_flags_fail_without_creating_out_dir(
        tag in "[a-z0-9]{4,8}",
        case_kind in 0u8..4,
    ) {
        let tmp = tempfile::tempdir().unwrap();
        let out_dir = tmp.path().join(format!("should_not_exist_{tag}"));
        let in_dir = tmp.path().join("empty_in");
        std::fs::create_dir_all(&in_dir).unwrap();

        let mut cmd = bin();
        cmd.args(["render", "-i"]).arg(&in_dir);
        match case_kind {
            0 => {
                cmd.args(["-c", "dust", "--extent", "0,0,10,10", "--out-dir"]).arg(&out_dir);
            }
            1 => {
                cmd.args(["-c", "dust", "--size", "64x64", "--out-dir"]).arg(&out_dir);
            }
            2 => {
                cmd.args(["-c", "dust,ash", "-o"]).arg(out_dir.join("out.tif"));
            }
            _ => {
                cmd.args(["-c", "dust", "-o"]).arg(out_dir.join("out.tif")).arg("--out-dir").arg(&out_dir);
            }
        }
        let status = cmd.output().expect("spawn composat").status;
        prop_assert!(!status.success(), "case {case_kind} should fail");
        prop_assert!(!out_dir.exists(), "out_dir must not be created on validation failure");
    }
}

#[test]
fn verify_read_rejects_zero_strip_rows() {
    let tmp = tempfile::tempdir().unwrap();
    let out = bin()
        .args(["verify-read", "-i"])
        .arg(tmp.path())
        .args(["-b", "B13", "--strip-rows", "0"])
        .output()
        .expect("spawn composat");
    assert!(!out.status.success());
}
