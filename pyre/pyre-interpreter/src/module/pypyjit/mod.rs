//! `pypyjit` module — PyPy: `pypy/module/pypyjit/moduledef.py`.
//!
//! Exposes `set_param`, `defaults`, `PARAMETER_DOCS`, `residual_call`,
//! `not_from_assembler`, `get_jitcell_at_key`, `dont_trace_here`,
//! `mark_as_being_traced`, `trace_next_iteration`, `trace_next_iteration_hash`,
//! `releaseall`, `get_stats_snapshot`, `get_stats_asmmemmgr`, `ResOperation`,
//! `GuardOp`, `DebugMergePoint`, `JitLoopInfo`, `set_compile_hook`,
//! `set_abort_hook`, and `set_trace_too_long_hook`.
//! The JIT itself lives in the higher `pyre-jit` crate, so control functions
//! route through the hooks that `pyre-jit` registers at boot (`call.rs`).
//! Because the hooks are in-process function pointers rather than an env lever,
//! `pypyjit` works on every backend including the wasm guest.

pub mod hooks;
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
        "set_compile_hook" => pyre_interpreter::gateway::function_set_null_positional_defaults(
            pyre_interpreter::gateway::make_module_builtin_function_with_arity_sig_and_doc(
                "set_compile_hook",
                interp_resop::set_compile_hook,
                pyre_interpreter::gateway::HOPELESS,
                pyre_interpreter::gateway::Signature::new(
                    vec!["hook", "operations"],
                    None,
                    None,
                    0,
                    0,
                ),
                " set_compile_hook(hook, operations=True)\n\n    Set a compiling hook that will be called each time a loop is compiled.\n\n    The hook will be called with the pypyjit.JitLoopInfo object. Refer to it's\n    docstring for details.\n\n    Note that jit hook is not reentrant. It means that if the code\n    inside the jit hook is itself jitted, it will get compiled, but the\n    jit hook won't be called for that.\n    ",
            ),
            1,
        ),
        "set_abort_hook" => pyre_interpreter::gateway::make_module_builtin_function_with_arity_sig_and_doc(
            "set_abort_hook",
            interp_resop::set_abort_hook,
            1,
            pyre_interpreter::gateway::Signature::new(vec!["hook"], None, None, 0, 0),
            " set_abort_hook(hook)\n\n    Set a hook (callable) that will be called each time there is tracing\n    aborted due to some reason.\n\n    The hook will be called with the signature:\n\n        hook(jitdriver_name, greenkey, reason, operations)\n\n    Reason is a string, the meaning of other arguments is the same\n    as attributes on JitLoopInfo object.\n    ",
        ),
        "set_trace_too_long_hook" => pyre_interpreter::gateway::make_module_builtin_function_with_arity_sig_and_doc(
            "set_trace_too_long_hook",
            interp_resop::set_trace_too_long_hook,
            1,
            pyre_interpreter::gateway::Signature::new(vec!["hook"], None, None, 0, 0),
            " set_trace_too_long_hook(hook)\n\n    Set a hook (callable) that will be called each time we abort\n    tracing because the trace is too long.\n\n    The hook will be called with the signature:\n\n        hook(jitdriver_name, greenkey)\n    ",
        ),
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
