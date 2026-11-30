fn main() {
    // Bake `option_env!("MAJIT_LLBC_EXTRACTION")` into this proc-macro crate.
    // Expansion-time `std::env::var` is not a reliable switch: Charon sets the
    // env on the crate being extracted, not on a cached pyre-macros dylib.
    // `scripts/llbc_extract.py` sets the env so CodeWriter.make_jitcodes sees
    // the un-gctransformed body (BaseFrameworkGCTransformer.gct_direct_call
    // runs after that).
    println!("cargo::rerun-if-env-changed=MAJIT_LLBC_EXTRACTION");
}
