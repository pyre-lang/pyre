//! Cross-crate integration tests between `pyre-jit-trace` and
//! `majit-translate` / `majit-charon-reader`.
//!
//! Kept in a separate workspace test crate so `pyre-jit-trace` does not pull
//! `majit-translate` (~1M LOC at `opt-level = 2`) or `majit-charon-reader`
//! through `[dev-dependencies]` during `cache-restore` test builds.

/// `pypy/module/pypyjit/policy.py`, which the build script links for the
/// translation (`pyre-jit-trace/build/prepass.rs`); compiled here for its
/// unit tests so `pyre-jit-trace` needs no `[dev-dependencies]` edge on
/// `majit-translate`.
#[cfg(test)]
#[path = "../../pyre-interpreter/src/module/pypyjit/policy.rs"]
mod pypyjit_policy;
