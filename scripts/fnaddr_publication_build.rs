//! Owner-crate build helper for generated fnaddr fragments.
//!
//! Included from each owner `build.rs` via `#[path]`. Feature
//! `fnaddr-publication` is enabled by `pyre-jit-trace` on its runtime
//! dependencies; a standalone owner build leaves fragments off.

use std::path::PathBuf;

fn env_nonempty(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|value| !value.is_empty())
}

fn extraction_on() -> bool {
    std::env::var_os("MAJIT_LLBC_EXTRACTION").as_deref() == Some(std::ffi::OsStr::new("1"))
}

fn repo_root() -> PathBuf {
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    manifest.join("..").join("..")
}

fn llbc_dir() -> PathBuf {
    println!("cargo::rerun-if-env-changed=LLBC_DEST");
    match std::env::var_os("LLBC_DEST") {
        Some(raw) if !raw.is_empty() => {
            let path = PathBuf::from(raw);
            if path.is_absolute() {
                path
            } else {
                repo_root().join(path)
            }
        }
        _ => repo_root().join("target").join("llbc"),
    }
}

fn fail(message: &str) -> ! {
    println!("cargo::error={message}");
    std::process::exit(1);
}

/// Emit `majit_fnaddr_fragments` when the publication directory is ready.
///
/// `crate_dir_name` is the cargo package directory under the keyed
/// publication (`majit-rlib`, `pyre-object`, …).
pub fn emit(crate_dir_name: &str) {
    println!("cargo::rerun-if-env-changed=MAJIT_LLBC_EXTRACTION");
    println!("cargo::rerun-if-env-changed=MAJIT_FNADDR_BOOTSTRAP");
    println!("cargo::rustc-check-cfg=cfg(majit_fnaddr_fragments)");
    if std::env::var_os("CARGO_FEATURE_FNADDR_PUBLICATION").is_none() {
        return;
    }
    if extraction_on() || env_nonempty("MAJIT_FNADDR_BOOTSTRAP") {
        return;
    }
    let pub_root = llbc_dir().join("fnaddr-publication");
    let current_path = pub_root.join("current");
    println!("cargo::rerun-if-changed={}", current_path.display());
    let key = match std::fs::read_to_string(&current_path) {
        Ok(text) => text.trim().to_string(),
        Err(_) => fail(&format!(
            "fnaddr publication: missing {}; run python3 scripts/extract-llbc.py",
            current_path.display()
        )),
    };
    if key.is_empty() || key.contains('/') || key.contains('\\') {
        fail(&format!(
            "fnaddr publication: invalid current key at {}; run python3 scripts/extract-llbc.py",
            current_path.display()
        ));
    }
    let keyed = pub_root.join(&key);
    let manifest = keyed.join("manifest.json");
    println!("cargo::rerun-if-changed={}", manifest.display());
    if !manifest.is_file() {
        fail(&format!(
            "fnaddr publication: missing {}; run python3 scripts/extract-llbc.py",
            manifest.display()
        ));
    }
    let crate_dir = keyed.join(crate_dir_name);
    let index = crate_dir.join("__index.rs");
    if !index.is_file() {
        fail(&format!(
            "fnaddr publication: missing {}; run python3 scripts/extract-llbc.py",
            index.display()
        ));
    }
    let dir = crate_dir
        .canonicalize()
        .unwrap_or(crate_dir)
        .to_string_lossy()
        .into_owned();
    println!("cargo::rustc-cfg=majit_fnaddr_fragments");
    println!("cargo::rustc-env=MAJIT_FNADDR_PUBLICATION_DIR={dir}");
}
