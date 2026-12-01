//! Interpreter / object / module lowering integration tests sharing one process.
//!
//! `tests/common` caches `Llbc::load` and `LowerContext::new` per process.
//! Cargo runs each `tests/*.rs` binary separately, so 1–6-test files each
//! repaid that setup. This harness pays it once.

#[path = "../common/mod.rs"]
mod common;

mod alloc_instance_object;
mod dyn_impl_vtables;
mod fast2locals_codewriter;
mod gc_root_type_ids;
mod getitem_slot_string_not_str;
mod kwargs_length_inline_vec;
mod not_rpython_boundaries;
mod range_iter_lower;
mod rdict_len_field;
mod residual_dunder_arg_slots;
mod trait_assoc_type_bank;
mod trait_const_mir;
mod unicode_error_codewriter;
mod unroll_safe_inventory;
mod vable_array_len;
mod w_set_items_lower;
