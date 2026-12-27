//! A Dynamic call that loads a stored fn-pointer struct field lowers to
//! `indirect_call` with no family in both states of `MAJIT_FNPTR_INDIRECT`
//! (`jtransform.py` `rewrite_op_indirect_call` / `handle_residual_indirect_call`).
//!
//! The switch no longer moves these fixtures; the "on" assertion pins that
//! turning it on does not break them. Its own test binary, holding exactly
//! one `#[test]`, because the switch is still read from the process
//! environment at lowering time: a `set_var` inside `test_mir_frontend.rs`
//! would race the seventeen tests libtest runs alongside it.

#[expect(dead_code, reason = "this binary uses a subset of the shared helpers")]
mod common;

use common::lower_function;
use common::{CORPUS_LLBC, load_llbc};
use majit_charon_reader::Llbc;
use majit_translate::model::{CallTarget, OpKind};

/// The two corpus fixtures that call through a `fn`-pointer field: the
/// direct spelling and the one-hop `Option<fn-ptr>` deref.
const FIXTURES: [&str; 2] = ["host_registry_dispatch", "host_registry_dispatch_optional"];

#[derive(Debug, Default, PartialEq, Eq)]
struct Shape {
    /// `OpKind::IndirectCall { graphs: None }` — `indirect_call` with an
    /// unknown PBC family.
    indirect_unknown_family: usize,
    /// `Call(FunctionPath["__dyn_call"])` — the placeholder.
    dyn_call: usize,
}

fn shape_of(llbc: &Llbc, name: &str) -> Shape {
    let graph = lower_function(llbc, name).expect("lowering");
    let mut shape = Shape::default();
    for b in &graph.blocks {
        for op in &b.operations {
            match &op.kind {
                OpKind::IndirectCall { graphs, args, .. } => {
                    // `None`, not `Some([])`, is load-bearing and asserted
                    // here rather than left to `is_some()`: `graphs is None`
                    // is upstream's "cannot follow the indirect call"
                    // (`call.py:105`/`137`, `jtransform.py rewrite_op_indirect_call`) and the  allow-line-citation
                    // one value that keeps every family analyzer on its top
                    // result.  `Some([])` reads as an *empty* family and
                    // collapses canraise / can_invalidate /
                    // forces_virtualizable to their bottom result.
                    assert_eq!(
                        graphs.as_deref(),
                        None,
                        "{name}: a runtime-installed callback has no \
                         statically recoverable PBC family",
                    );
                    // The callee moves out of the argument list into the op's
                    // own `funcptr` slot, so the arity is one below the
                    // `__dyn_call` spelling of the same call.
                    assert_eq!(
                        args.len(),
                        1,
                        "{name}: the callee lives in `funcptr`, not in args[0]",
                    );
                    shape.indirect_unknown_family += 1;
                }
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    args,
                    ..
                } if segments.last().map(String::as_str) == Some("__dyn_call") => {
                    assert_eq!(
                        args.len(),
                        2,
                        "{name}: __dyn_call threads the callee as args[0]",
                    );
                    shape.dyn_call += 1;
                }
                _ => {}
            }
        }
    }
    shape
}

/// A stored fn-pointer field call is `IndirectCall` with no family whether
/// `MAJIT_FNPTR_INDIRECT` is unset or set (`jtransform.py`
/// `rewrite_op_indirect_call` / `handle_residual_indirect_call`). The switch
/// no longer moves these fixtures; the "on" assertion pins that turning it
/// on does not break them.
///
/// The switch is opt-in rather than on-by-default for a reason recorded at
/// `front::mir::fnptr_indirect_enabled`: turning it on propagates
/// `EF_RANDOM_EFFECTS` out of the newly visible indirect calls and trips
/// `getcalldescr`'s elidable post-condition on pyre's
/// `#[elidable_cannot_raise]` bigint helpers.  These fixtures no longer
/// depend on the switch; the remaining switch-dependent paths are still
/// that pyre-side blocker.
#[test]
fn fnptr_field_call_lowers_to_indirect_call_in_both_switch_states() {
    let llbc = load_llbc(CORPUS_LLBC);
    let expected = Shape {
        indirect_unknown_family: 1,
        dyn_call: 0,
    };

    // SAFETY: `set_var` is unsafe in Rust 2024 because concurrent
    // environment mutation races.  This file's test binary holds exactly
    // one test, so nothing else in the process reads or writes the
    // environment while it runs.
    unsafe { std::env::remove_var("MAJIT_FNPTR_INDIRECT") };
    for name in FIXTURES {
        assert_eq!(
            shape_of(llbc, name),
            expected,
            "{name}: default (switch unset) is indirect_call with no family",
        );
    }

    unsafe { std::env::set_var("MAJIT_FNPTR_INDIRECT", "1") };
    for name in FIXTURES {
        assert_eq!(
            shape_of(llbc, name),
            expected,
            "{name}: switch on keeps indirect_call with no family",
        );
    }

    unsafe { std::env::remove_var("MAJIT_FNPTR_INDIRECT") };
}
