//! Integration tests of the translator sharing one process.
//!
//! `tests/common` caches `Llbc::load` and `LowerContext::new` per process.
//! Cargo runs each `tests/*.rs` binary separately, so every separate binary
//! links the crate again, re-parses the ~1.5 GB production `.ullbc` JSON set
//! and rebuilds its `LowerContext`. This harness pays that setup once. A test
//! that sets an environment variable needs a process of its own and stays a
//! file under `tests/`.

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
mod helper_roots;
mod import_mir;
mod kwargs_storage_lists;
mod not_rpython_boundaries;
mod range_iter_lower;
mod raw_scalar_call_result;
mod rbigint_mir;
mod rdict_len_field;
mod residual_dunder_arg_slots;
mod result_exc_lowering;
mod root_bracket_foreign_effects;
mod shared_opcode_pop_n;
mod test_annotator_model;
mod test_argument;
mod test_build_flow_integration;
mod test_bytecode_py315;
mod test_cell_ptr_callback_args;
mod test_checkgraph;
mod test_empty_class_instance;
mod test_epic_acceptance_greps;
mod test_fixed_array_repeat;
mod test_float_predicate_mir;
mod test_framestate;
mod test_headered_strategy;
mod test_legacy_ord_unichr_codewriter;
mod test_mir_atomic_load;
mod test_mir_cell;
mod test_mir_frontend;
mod test_mir_unit;
mod test_model;
mod test_option_fn_result;
mod test_option_raw_ptr_result;
mod test_phase_d_find_all_graphs_parity;
mod test_root_bracket_close;
mod test_rordereddict_mir;
mod test_str_managed_inline_reskind;
mod test_user_drop;
mod test_zst_closure;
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
