//! Consolidated `pyrex` launcher integration test harness.
//!
//! Every module below exercises `CARGO_BIN_EXE_pyre-dynasm` in a child
//! process. Grouping them into one harness eliminates 20 redundant links
//! of the full `pyrex` + interpreter + JIT stack.

#![cfg(feature = "dynasm")]

mod bridge_carrier_depth_decline;
mod builtin_module_init_raises;
mod complex_float_subclass_rooting;
mod exception_trace_virtualization;
#[cfg(feature = "pyre-module")]
mod exec_namespace_constptr_intern_gc_roots;
mod float_nan_compare_inverse;
mod gil_env_switch;
mod heap_limit_memory_error;
mod heap_type_ready_rooting;
mod heap_type_slots_rooting;
mod io_file_read_seek_rooting;
mod jit_trace_shape;
mod lazy_app_handles_raise;
mod list_set_extend_rooting;
mod next_lookup_moving_gc_roots;
mod process_memory_ceiling;
#[cfg(unix)]
mod pythonstartup_warning_filename;
mod set_copy_storage_rooting;
#[cfg(feature = "pyre-module")]
mod shutdown_finalizers;
mod stdio_buffer_textio_rooting;
mod tuple_slice_index_rooting;
mod vable_identity_slot;
