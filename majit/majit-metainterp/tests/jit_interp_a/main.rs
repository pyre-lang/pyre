//! Consolidated `majit-metainterp` integration test harness (`jit_interp_a`).
//!
//! Cargo builds and links every top-level `tests/*.rs` file as a separate
//! binary statically linking `majit-metainterp`, `majit-translate`, and the
//! selected JIT backend (twice in CI: once for `dynasm` and once for
//! `cranelift`). Splitting process-isolated test suites into three balanced
//! harnesses eliminates 86 redundant link invocations per backend while
//! keeping each binary's unwind table under macOS's 16 MiB compact-unwind
//! limit and keeping tests that install process-global allocators, GC
//! singletons, or global jitcode pools in their own binaries.

mod jit_interp_array_element_signedness;
mod jit_interp_array_field_write_kind;
mod jit_interp_bridge_drops_opcode_tail;
mod jit_interp_compound_assign_lowering;
mod jit_interp_degraded_stub_abort_resume;
mod jit_interp_dispatch_ir_shape;
mod jit_interp_entry_values_are_the_word_form_paired;
mod jit_interp_fixed_array_identity_slot;
mod jit_interp_from_endian_bytes_sign;
mod jit_interp_halt_arm_post_loop_expression;
mod jit_interp_heap_vable_with_other_ref_fields;
mod jit_interp_inline_helper_declared_args_only;
mod jit_interp_inline_helper_typed_return;
mod jit_interp_inlined_prefix;
mod jit_interp_int_portal_result;
mod jit_interp_loop_carried_green_resume;
mod jit_interp_match_const_patterns;
mod jit_interp_opaque_state_field;
mod jit_interp_plain_float_array;
mod jit_interp_plain_int_array_any_length;
mod jit_interp_plain_int_array_last_index;
mod jit_interp_plain_int_array_store;
mod jit_interp_plain_int_array_with_virt;
mod jit_interp_pool_array_layout;
mod jit_interp_ref_state_field;
mod jit_interp_split_arm_array_after_many_locals;
mod jit_interp_split_dispatch_ref_green_state_vable;
mod jit_interp_split_dispatch_str_state_field;
mod jit_interp_two_machines_one_module;
mod jit_interp_two_virt_arrays_with_scalar;
mod jit_interp_undrainable_return_post_loop_expression;
mod jit_interp_virt_array_gc_block_backing;
mod jit_interp_virt_array_ring_index_advances;
mod jit_interp_virt_array_stack_has_no_memory_ops;
