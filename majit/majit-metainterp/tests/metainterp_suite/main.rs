//! Consolidated `majit-metainterp` integration test harness (`metainterp_suite`).
//!
//! Cargo builds and links every top-level `tests/*.rs` file as a separate
//! binary statically linking `majit-metainterp`, `majit-translate`, and the
//! selected JIT backend (twice in CI: once for `dynasm` and once for
//! `cranelift`). Splitting process-isolated test suites into three balanced
//! harnesses eliminates 86 redundant link invocations per backend while
//! keeping each binary's unwind table under macOS's 16 MiB compact-unwind
//! limit and keeping tests that install process-global allocators, GC
//! singletons, or global jitcode pools in their own binaries.

mod abort_blackhole_virt_array;
mod array_write_set_invalidation;
mod arraybase_vable_has_no_emitter;
mod boolean_result_bounds;
mod degraded_arm_refusal_kind;
mod elidable_canary_test;
mod elidable_ref_canary_test;
mod getarrayitem_raw_i_unaligned;
mod immutable_fields_declaration;
mod immutable_fields_layout;
mod int_trunc_inline;
mod jit_driver_descriptor_parity;
mod jit_driver_runtime_parity;
mod jit_inline_self_recursive;
mod jit_inline_varsize_virtual;
mod jitcode_names;
mod peeled_const_index_array_items;
mod peeled_guard_isnull;
mod resume_parity;
mod struct_layout_conflict;
mod unroll_skip_reason;
mod vable_array_blackhole_cpu;
mod vable_array_promote_order;
mod vable_ownerless_length_offset;
