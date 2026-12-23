fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    // Passed by the build command, never emitted here (`src/icf.rs`).
    println!("cargo:rustc-check-cfg=cfg(majit_no_mergefunc)");
}
