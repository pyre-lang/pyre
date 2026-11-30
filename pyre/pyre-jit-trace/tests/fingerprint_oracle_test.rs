//! Exercise the build-script oracle without changing its process deadline or
//! stamp configuration replay contract.
#[path = "../build/fingerprint_oracle.rs"]
mod fingerprint_oracle;

#[test]
#[ignore = "requires python3 + the extraction driver; run with --ignored"]
fn real_oracle_batches_preserve_each_stamps_feature_and_layout_settings() {
    use fingerprint_oracle::OracleRequest;
    let mut root = std::env::current_dir().unwrap();
    while !root.join("scripts/llbc_extract.py").is_file() {
        assert!(root.pop(), "repository extraction engine is required");
    }
    let driver = root.join("scripts/extract-llbc.py");
    let request = |crate_name, features: &str, layout_targets: &str| OracleRequest {
        crate_name,
        features: features.into(),
        layout_targets: layout_targets.into(),
    };
    let requests = [
        request("pyre-object", "dynasm", "wasm32-unknown-unknown"),
        request("pyre-jit", "dynasm", ""),
        request("pyre-interpreter", "dynasm", "wasm32-unknown-unknown"),
        request("pyre-object", "cranelift", ""),
    ];
    let batch = fingerprint_oracle::current_fingerprints(
        &root,
        &driver,
        &root.join("target/llbc"),
        &requests,
    );
    for (request, answer) in requests.iter().zip(batch) {
        let output = std::process::Command::new("python3")
            .arg(&driver)
            .args(["--fingerprint", request.crate_name])
            .current_dir(&root)
            .env("CARGO_FEATURES", &request.features)
            .env("LLBC_LAYOUT_TARGETS", &request.layout_targets)
            .env("LLBC_DEST", root.join("target/llbc"))
            .output()
            .expect("python3 is required");
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let text = String::from_utf8(output.stdout).unwrap();
        let expected =
            llbc_fingerprint::parse_fingerprint_fields(&text).expect("individual answer");
        assert_eq!(answer, Some(expected), "{request:?}");
    }
}
#[allow(dead_code)]
#[path = "../src/llbc_fingerprint.rs"]
mod llbc_fingerprint;
