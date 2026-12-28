#![allow(
    // Trace-time code is generated from, or structurally paired with, the
    // RPython/PyPy interpreter pipeline. JitCode ownership must stay shared
    // across registries, and explicit frame/descriptor arguments, indexed
    // register walks, raw-handle wrappers, and generated control flow retain
    // the translator's source shape.
    clippy::approx_constant,
    clippy::arc_with_non_send_sync,
    clippy::cloned_ref_to_slice_refs,
    clippy::collapsible_if,
    clippy::declare_interior_mutable_const,
    clippy::doc_lazy_continuation,
    clippy::doc_overindented_list_items,
    clippy::empty_line_after_doc_comments,
    clippy::eq_op,
    clippy::explicit_counter_loop,
    clippy::field_reassign_with_default,
    clippy::filter_map_bool_then,
    clippy::if_same_then_else,
    clippy::int_plus_one,
    clippy::let_and_return,
    clippy::manual_contains,
    clippy::manual_div_ceil,
    clippy::manual_is_multiple_of,
    clippy::manual_map,
    clippy::manual_memcpy,
    clippy::manual_option_zip,
    clippy::manual_pattern_char_comparison,
    clippy::manual_range_contains,
    clippy::manual_repeat_n,
    clippy::map_identity,
    clippy::missing_const_for_thread_local,
    clippy::missing_safety_doc,
    clippy::needless_borrow,
    clippy::needless_range_loop,
    clippy::nonminimal_bool,
    clippy::not_unsafe_ptr_arg_deref,
    clippy::ptr_eq,
    clippy::question_mark,
    clippy::redundant_closure,
    clippy::too_many_arguments,
    clippy::type_complexity,
    clippy::unnecessary_cast,
    clippy::unnecessary_lazy_evaluations,
    clippy::unnecessary_map_or,
    clippy::unnecessary_mut_passed,
    clippy::useless_conversion,
    clippy::vec_box,
    clippy::while_let_on_iterator,
    non_snake_case,
    private_interfaces,
    unsafe_op_in_unsafe_fn,
    unused_doc_comments
)]

//! pyre-jit-trace: Trace-time JIT for pyre.
//!
//! This crate contains MIFrame (the meta-interpreter frame) and all
//! trace-time logic. It is compiled as a separate compilation unit
//! from pyre-jit's eval_loop_jit to prevent MIFrame's monomorphization
//! of `execute_opcode_step<E>` from bloating the eval loop's codegen.

// Self-alias so include!()'d codegen written for `majit-translate`'s
// crate name keeps compiling when its source is also `include!`d into
// this crate's `generated*` modules (jit_trace_gen.rs).  Allows generic
// bounds like `F: pyre_jit_trace::walker_frame_ops::WalkerFrameOps` to
// resolve from both sides.
extern crate self as pyre_jit_trace;

/// Hold the production mutator GIL for the whole unit test, including drops.
#[cfg(test)]
pub(crate) struct TestGilGuard {
    release: bool,
    assembler: Option<crate::assembler::AssemblerState>,
}

#[cfg(test)]
impl TestGilGuard {
    pub(crate) fn acquire() -> Self {
        let release = !majit_gc::rgil::am_i_holding_the_gil();
        if !pyre_interpreter::module::thread::runtime_thread_entered() {
            pyre_interpreter::module::thread::ensure_runtime_thread();
        } else if release {
            majit_gc::rgil::acquire_maybe_in_new_thread();
        }
        // `WarmRunnerDesc.finish` establishes shared jitcodes before tracing.
        // Keep continuation indices and liveness on the canonical owner before
        // a fixture temporarily publishes its own table or swaps staticdata.
        static PREPARED: std::sync::Once = std::sync::Once::new();
        PREPARED.call_once(|| {
            let _ = crate::ctor_continuation::jitcode_index();
            crate::operator_continuation::prepare_test_levels();
            crate::jitcode_dispatch::prepare_send_ex_test_level();
        });
        Self {
            release,
            assembler: release.then(crate::assembler::test_snapshot),
        }
    }
}

#[cfg(test)]
impl Drop for TestGilGuard {
    fn drop(&mut self) {
        if let Some(assembler) = self.assembler.take() {
            crate::assembler::test_restore_if_replaced(assembler);
        }
        if self.release && majit_gc::rgil::am_i_holding_the_gil() {
            majit_gc::rgil::release();
        }
    }
}

/// Run `body` in a process of its own: the current test, started again with
/// `--exact`. A child that ran no test is a failure. For tests that install or
/// need the absence of process-global state, such as a collector.
#[cfg(all(test, not(target_arch = "wasm32")))]
pub(crate) fn run_in_child(body: impl FnOnce()) {
    if std::env::var_os("PYRE_JIT_TRACE_TEST_CHILD").is_some() {
        return body();
    }
    let current = std::thread::current();
    let test = current.name().expect("libtest names the test thread");
    let output = std::process::Command::new(std::env::current_exe().expect("test executable"))
        .args(["--exact", test, "--nocapture", "--test-threads=1"])
        .env("PYRE_JIT_TRACE_TEST_CHILD", "1")
        .output()
        .expect("start the child");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success() && stdout.contains("test result: ok. 1 passed"),
        "{test}: {}\n{stdout}\n{}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
}

pub mod assembler;
pub mod callbacks;
#[cfg(test)]
mod codegen_cache;
pub mod ctor_continuation;
pub mod descr;
pub mod driver;
pub mod frame_layout;
pub mod helpers;
pub mod jitcode_dispatch;
pub mod jitcode_runtime;
pub mod liveness;
pub mod llbc_fingerprint;
mod memo;
pub mod minted_exception_classes;
pub mod operator_continuation;
pub mod py_coord;
pub mod pyjitcode;
pub mod pyjitpl;
pub mod pypyjit_driver_layout;
pub mod pyre_cpu;
pub mod runtime_fnaddr_patch;
/// genc-analogue residual shims generated by the translation prepass.
#[allow(dead_code, unsafe_op_in_unsafe_fn, unused_imports, non_snake_case)]
mod generated_residual_shims {
    include!(concat!(env!("OUT_DIR"), "/generated_residual_shims.rs"));
}
pub mod state;
pub mod super_inst_expand;
mod trace_opcode;

pub mod extend_state;
pub mod filter_state;
pub mod genentry_state;
pub mod sortkey_state;
pub mod tuplehash_state;
#[cfg(test)]
mod ullbc_semantic;
pub mod unpack_into_state;
pub mod unpack_state;
pub mod update_set_state;
pub use pyjitcode::{PyJitCode, PyJitCodeMetadata};
pub mod trace;
pub mod virtualizable_gen;
pub mod virtualizable_spec;
pub mod walker_frame_ops;

/// Build a standalone trace context on a libtest thread after installing the
/// interpreter's test-only dict hash hooks for that thread.
#[cfg(test)]
pub(crate) fn trace_ctx_for_test(num_inputs: usize) -> majit_metainterp::TraceCtx {
    pyre_interpreter::test_hooks::install_hash_hook();
    majit_metainterp::TraceCtx::for_test(num_inputs)
}

/// Put the original address back. `intern` finds a slot by the address
/// currently stored there, so a forwarded slot would mint a second index.
#[cfg(test)]
pub(crate) struct RestoreConstPtr {
    pub index: u32,
    pub addr: majit_ir::GcRef,
}

#[cfg(test)]
impl RestoreConstPtr {
    pub fn intern(addr: usize) -> Self {
        let addr = majit_ir::GcRef(addr);
        Self {
            index: majit_ir::const_ptr_table::intern(addr),
            addr,
        }
    }
}

#[cfg(test)]
impl Drop for RestoreConstPtr {
    fn drop(&mut self) {
        majit_ir::const_ptr_table::set_slot(self.index, self.addr);
    }
}

// pyre-jit-trace local invariant: PyFrame's `_virtualizable_` declares
// exactly one extra red (ec, see `virtualizable_gen.rs`'s `extra_reds` and
// `pypy/module/pypyjit/interp_jit.py reds = ['frame', 'ec']`).
// `majit-macros::virtualizable!` itself is generic over `extra_reds.len()`
// (mod.rs), so this assertion is *pyre-local*. Tracing-time helpers
// that seed/push the ec slot rely on this invariant; bumping it requires
// re-auditing every ec wiring callsite.
const _: () = assert!(
    virtualizable_gen::NUM_EXTRA_REDS == 1,
    "pyre's PyFrame virtualizable layout requires exactly one extra red (ec)",
);

/// `MAJIT_PROBE_SUBSCR` env-var gate cached once on first read. The
/// state.rs/jitcode_dispatch.rs probe sites are on hot paths; sampling
/// `std::env::var_os` on every cache hit would dominate the cost when
/// the probe is off.
pub(crate) fn probe_subscr_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("MAJIT_PROBE_SUBSCR").is_some())
}

/// Auto-generated trace functions from majit-translate.
#[allow(unsafe_op_in_unsafe_fn, unused_imports, unused_variables)]
pub mod generated {
    use pyre_interpreter::bytecode::{BinaryOperator, ComparisonOperator};
    include!(concat!(env!("OUT_DIR"), "/jit_trace_gen.rs"));
}

// Re-export top-level auto-generated functions for crate-level access.
// Keep generated-code lint allowances scoped to this include wrapper.
#[allow(unsafe_op_in_unsafe_fn, unused_variables)]
mod generated_root {
    include!(concat!(env!("OUT_DIR"), "/jit_trace_gen.rs"));
}
pub use generated_root::*;

// Fixed trace helpers (operator dispatch tables, concrete computation,
// unbox/box/binop trace primitives, typed `generated_*` operations). These
// are hand-maintained Rust — the `pyjitpl.py`/`executor.py` analogs — not
// translator output, so they live in a real module. Re-exported at crate
// root because call sites reference them as `crate::<name>`.
#[allow(unsafe_op_in_unsafe_fn, unused_imports, unused_variables)]
mod trace_helpers;
pub use trace_helpers::*;

#[cfg(all(test, feature = "dynasm", not(target_arch = "wasm32")))]
mod headered_strategy_tests;
