//! Consolidated `majit-metainterp` integration test harness (`jit_interp_b`).
//!
//! Cargo builds and links every top-level `tests/*.rs` file as a separate
//! binary statically linking `majit-metainterp`, `majit-translate`, and the
//! selected JIT backend (twice in CI: once for `dynasm` and once for
//! `cranelift`). Splitting process-isolated test suites into three balanced
//! harnesses eliminates 86 redundant link invocations per backend while
//! keeping each binary's unwind table under macOS's 16 MiB compact-unwind
//! limit and keeping tests that install process-global allocators, GC
//! singletons, or global jitcode pools in their own binaries.

mod jit_interp_array_field_state_ref_base;
mod jit_interp_block_arm_break;
mod jit_interp_call_returns_ref;
mod jit_interp_degraded_arm_accumulates_refusals;
mod jit_interp_discarded_inline_result;
mod jit_interp_dispatch_match_choice;
mod jit_interp_exception_preservation;
mod jit_interp_float_state_field;
mod jit_interp_green_key_helper;
mod jit_interp_heap_vable_plain_int_array;
mod jit_interp_immutable_field_folds;
mod jit_interp_inline_helper_plain_int_array;
mod jit_interp_label_entry_deopt_resume;
mod jit_interp_macro_init_is_opaque;
mod jit_interp_matchless_portal;
mod jit_interp_plain_array_compound_assign;
mod jit_interp_plain_int_and_float_array;
mod jit_interp_plain_int_array_float_scalar;
mod jit_interp_plain_int_array_reuse_across_lengths;
mod jit_interp_plain_int_array_store_guard_fail;
mod jit_interp_polymorphic_liveness;
mod jit_interp_ref_local_binding;
mod jit_interp_residual_array_write;
mod jit_interp_split_dispatch_plain_int_array;
mod jit_interp_split_dispatch_scalar_store_blackhole;
mod jit_interp_suffix_loop_int_return;
mod jit_interp_two_virt_arrays_runtime_indexed;
mod jit_interp_unconsulted_field_declaration;
mod jit_interp_vable_tag_overflow_gives_up;
mod jit_interp_virt_array_recursive_fresh_alloc;
mod jit_interp_virt_array_spills_to_ref_chain;
