//! Consolidated `majit-backend-dynasm` integration test harness.
//!
//! Consolidates 10 independent backend integration test files into one
//! binary while keeping `x86_op_emit.rs` (process env mutation),
//! `ops_log.rs` (re-execs itself by `--exact log_probe`), and
//! `eager.rs` (`mod conformance`) standalone.

#[path = "../common/mod.rs"]
mod common;

#[cfg(target_arch = "aarch64")]
mod aarch64_frame_realloc;
mod basic_loop;
mod deadframe_slot_values;
mod force_deadframe_gc;
mod guard_not_invalidated;
mod int_signext;
mod relocation_guard;
#[cfg(target_arch = "x86_64")]
mod singlefloat_cast;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod wb_slowpath;
#[cfg(target_arch = "x86_64")]
mod x86_rx86_encoding;
