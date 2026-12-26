//! Interpreter / object / module lowering integration tests sharing one process.
//!
//! `tests/common` caches `Llbc::load` and `LowerContext::new` per process.
//! Cargo runs each `tests/*.rs` binary separately, so every separate binary
//! re-parses the ~1.5 GB production `.ullbc` JSON set and rebuilds its
//! `LowerContext`. This harness pays that setup once.

#[path = "../common/mod.rs"]
mod common;

mod alloc_instance_object;
mod arguments_new_gc_vec_field;
mod arguments_new_lower;
mod calldescr_kinds_mir;
mod clause_specialize;
mod dyn_fat_vtable;
mod dyn_impl_vtables;
mod fast2locals_codewriter;
mod fixed_list_as_slice;
mod fn_ptr_abi;
mod gc_root_type_ids;
mod getitem_slot_string_not_str;
mod import_mir;
mod kwargs_length_inline_vec;
mod not_rpython_boundaries;
mod range_iter_lower;
mod raw_scalar_call_result;
mod rbigint_mir;
mod rdict_len_field;
mod residual_dunder_arg_slots;
mod result_exc_lowering;
mod root_bracket_foreign_effects;
mod shared_opcode_pop_n;
mod textio_pending_bytes;
mod trait_assoc_type_bank;
mod trait_const_mir;
mod tuple_items_not_host_vec;
mod typed_byte_pointer_cast;
mod unicode_error_codewriter;
mod unroll_safe_inventory;
mod unwind_cleanup;
mod vable_array_len;
mod w_set_items_lower;
