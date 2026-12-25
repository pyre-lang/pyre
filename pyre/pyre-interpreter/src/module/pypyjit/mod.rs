//! `pypyjit` module — PyPy: `pypy/module/pypyjit/moduledef.py`.
//!
//! Exposes `set_param`, `defaults`, `PARAMETER_DOCS`, `residual_call`,
//! `not_from_assembler`, `get_jitcell_at_key`, `dont_trace_here`,
//! `mark_as_being_traced`, `trace_next_iteration`, `trace_next_iteration_hash`,
//! `releaseall`, `get_stats_snapshot`, `get_stats_asmmemmgr`, `ResOperation`,
//! `GuardOp`, `DebugMergePoint`, and `JitLoopInfo`.
//! The JIT itself lives in the higher `pyre-jit` crate, so control functions
//! route through the hooks that `pyre-jit` registers at boot (`call.rs`).
//! Because the hooks are in-process function pointers rather than an env lever,
//! `pypyjit` works on every backend including the wasm guest.

pub mod interp_jit;
pub mod interp_resop;

pub(crate) fn gc_types(types: &mut Vec<pyre_interpreter::importing::ModuleGcType>) {
    interp_resop::gc_types(types);
}

pyre_interpreter::py_module! {
    "pypyjit",
    interpleveldefs: {
        "set_param" => pyre_interpreter::gateway::make_module_builtin_function_passthrough0(
            "set_param",
            interp_jit::set_param,
            interp_jit::set_param_args,
        ),
        "defaults" => interp_jit::build_defaults_dict(),
        "PARAMETER_DOCS" => interp_jit::build_parameter_docs_dict(),
        "residual_call" => pyre_interpreter::gateway::make_module_builtin_function_passthrough0(
            "residual_call",
            interp_jit::residual_call,
            interp_jit::residual_call_args,
        ),
        "not_from_assembler" => interp_jit::not_from_assembler::public_type(),
        "get_stats_snapshot" => pyre_interpreter::gateway::make_module_builtin_function_with_doc(
            "get_stats_snapshot",
            interp_resop::get_stats_snapshot,
            " Get the jit status in the specific moment in time. Note that this\n    is eager - the attribute access is not lazy, if you need new stats\n    you need to call this function again.\n    ",
        ),
        "get_stats_asmmemmgr" => pyre_interpreter::gateway::make_module_builtin_function_with_doc(
            "get_stats_asmmemmgr",
            interp_resop::get_stats_asmmemmgr,
            "Returns the raw memory currently used by the JIT backend,\n    as a pair (total_memory_allocated, memory_in_use).",
        ),
        "ResOperation" => interp_resop::wrapped_op::public_type(),
        "GuardOp" => interp_resop::guard_op::public_type(),
        "DebugMergePoint" => interp_resop::debug_merge_point::public_type(),
        "JitLoopInfo" => interp_resop::jit_loop_info::public_type(),
    },
    module_functions: {
        "get_jitcell_at_key" / 3 = interp_jit::get_jitcell_at_key,
        "dont_trace_here" / 3 = interp_jit::dont_trace_here,
        "mark_as_being_traced" / 3 = interp_jit::mark_as_being_traced,
        "trace_next_iteration" / 3 = interp_jit::trace_next_iteration,
        "trace_next_iteration_hash" / 1 = interp_jit::trace_next_iteration_hash,
        "releaseall" / 0 = interp_jit::releaseall,
    },
}
