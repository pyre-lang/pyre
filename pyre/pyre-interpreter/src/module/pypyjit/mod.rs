//! `pypyjit` module — PyPy: `pypy/module/pypyjit/moduledef.py`.
//!
//! Exposes `set_param`, `defaults`, `PARAMETER_DOCS`, `residual_call`,
//! `get_jitcell_at_key`, `dont_trace_here`, `mark_as_being_traced`,
//! `trace_next_iteration`, `trace_next_iteration_hash`, and `releaseall`.
//! The JIT itself lives in the higher `pyre-jit` crate, so control functions
//! route through the hooks that `pyre-jit` registers at boot (`call.rs`).
//! Because the hooks are in-process function pointers rather than an env lever,
//! `pypyjit` works on every backend including the wasm guest.

pub mod interp_jit;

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
