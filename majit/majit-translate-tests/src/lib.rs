//! Integration-test-only crate covering cross-crate contracts between
//! `majit-translate` and `majit-metainterp`.
//!
//! Kept outside `majit-metainterp`'s `[dev-dependencies]` so running
//! `majit-metainterp` tests (especially the cranelift integration pass) does
//! not compile `majit-translate`.
