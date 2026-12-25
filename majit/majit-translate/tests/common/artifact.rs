//! Presence check for the extracted artefacts under `target/llbc`, shared by
//! the unit tests (`src/test_support.rs`) and the integration tests.

/// Whether every artefact in `paths` is on disk, so the caller can skip.
/// A job that provides the artefacts sets `MAJIT_REQUIRE_LLBC`; there a
/// missing one fails the test instead.
pub fn artifacts_present(paths: &[&str]) -> bool {
    all_present(paths, std::env::var_os("MAJIT_REQUIRE_LLBC").is_some())
}

fn all_present(paths: &[&str], required: bool) -> bool {
    let missing = paths
        .iter()
        .find(|path| !std::path::Path::new(path).is_file());
    let Some(missing) = missing else {
        return true;
    };
    let advice = format!("{missing} is missing; run `python3 scripts/extract-llbc.py`");
    assert!(!required, "MAJIT_REQUIRE_LLBC is set, but {advice}");
    eprintln!("skipping: {advice}");
    false
}

#[test]
fn a_missing_artifact_skips_unless_required() {
    let present = concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml");
    let missing = concat!(env!("CARGO_MANIFEST_DIR"), "/no-such.ullbc");
    assert!(all_present(&[present], true));
    assert!(!all_present(&[present, missing], false));
    std::panic::catch_unwind(|| all_present(&[present, missing], true))
        .expect_err("a required artefact must not be skipped");
}
