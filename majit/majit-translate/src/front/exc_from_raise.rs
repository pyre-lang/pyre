//! RPython `exc_from_raise` lowering for raise sites.
//!
//! ## Positioning
//!
//! The authoritative reference implementation is
//! `flowspace::flowcontext::FlowContext::exc_from_raise`
//! (`majit-translate/src/flowspace/flowcontext.rs`), which is a
//! line-by-line port of upstream `rpython/flowspace/flowcontext.py`:
//!
//! ```python
//! def exc_from_raise(self, w_arg1, w_arg2):
//!     check_not_none = False
//!     w_is_type = op.isinstance(w_arg1, const(type)).eval(self)
//!     if self.guessbool(w_is_type):
//!         if self.guessbool(op.is_(w_arg2, w_None).eval(self)):
//!             w_value = op.simple_call(w_arg1).eval(self)
//!         else:
//!             w_valuetype = op.type(w_arg2).eval(self)
//!             if self.guessbool(op.issubtype(w_valuetype, w_arg1).eval(self)):
//!                 w_value = w_arg2
//!                 check_not_none = True
//!             else:
//!                 w_value = op.simple_call(w_arg1, w_arg2).eval(self)
//!     else:
//!         ...
//!     if check_not_none:
//!         w_value = op.simple_call(const(ll_assert_not_none), w_value).eval(self)
//!     w_type = op.type(w_value).eval(self)
//!     return FSException(w_type, w_value)
//! ```
//!
//! `front::mir` lowering reaches the raise machinery through
//! Rust macros (`panic!`, `assert!`, `unreachable!`, …) whose adapter
//! always produces the *(Class, optional args)* shape — `w_arg1` is a
//! statically known exception class, and whatever the macro passes as
//! a message becomes the rest of `simple_call(w_arg1, *args)`. That
//! corresponds to the constant-foldable slice of the flowspace
//! implementation: `is_type_const=True` + either `arg2_is_none_const=True`
//! (no message) or no `issubtype` hit (message is not a pre-built
//! exception instance), which reduces to:
//!
//! ```text
//! evalue = op.simple_call(const(exc_class), *message_args)
//! etype  = op.type(evalue)
//! graph.set_raise_values(block, etype, evalue)
//! ```
//!
//! ### The `etype` link arg
//!
//! Flatten's 2-arg `make_return` reads only `args[1]` (`flatten.py`).
//! The rtyper sees the link first: `setup_block_entry` forces
//! exceptblock slot 0 to `ExceptionData.r_exception_type`
//! (`RootClassRepr`).  `op.type(evalue)` is the upstream producer of
//! that class/vtable value (`unaryop.py type_SomeObject` →
//! `SomeTypeOf`; `InstanceRepr.rtype_type` → `__class__` / `ll_type`).
//!
//! ### Operand shape
//!
//! Upstream encodes the exception class as a `Constant(class_obj)`
//! living in `SpaceOperation.args` — `flowspace/model.py` makes
//! `args` a mixed `Variable | Constant` list, and
//! `flowspace/operation.py SimpleCall.eval` reads
//! `w_callable, args_w = self.args[0], self.args[1:]`.  The helper
//! emits that list: `args[0]` is
//! `LinkArg::Const(HostObject(exc_class))` from
//! `HOST_ENV.lookup_builtin`, and the message Variables occupy
//! `args[1..]`.  The Call's `FunctionPath` is the op name
//! `["simple_call"]`; the adapter does not wrap a second callable.
//!
//! The Rust macro → RPython exception class mapping is an adapter
//! decision (mirroring upstream's per-bytecode adapter at
//! `flowcontext.py Instruction::RaiseVarargs`, which maps
//! `BareRaise` / `Raise` / `RaiseCause` to the canonical `(w_arg1,
//! w_arg2)` input of `exc_from_raise`).  Keeping the version- /
//! host-specific wiring out of this helper means `front::mir` lowering
//! and flowspace lowering both converge on the same inlined op sequence.
//!
//! ## What this helper is not
//!
//! - It is **not** a synthetic helper. The call target emitted here
//!   is the RPython op name itself (`simple_call`), so any downstream
//!   reader sees the same op namespace upstream uses.
//! - There are no `__pyre_exc_from_raise__` / `__pyre_exception_type_of__`
//!   opaque Call targets any more — that earlier deviation is removed
//!   by the same change that introduced this module.

use crate::flowspace::model::Variable;
#[cfg(test)]
use crate::flowspace::model::{ConstValue, HOST_ENV};
use crate::model::{BlockId, CallTarget, FunctionGraph, LinkArg, OpKind, ValueType};

/// `op.type(w_value)` (`flowcontext.py exc_from_raise`).  The result
/// is class/vtable-shaped (`SomeTypeOf` / `RootClassRepr`), which
/// `setup_block_entry` requires on exceptblock slot 0.
pub(crate) fn push_type_of(graph: &mut FunctionGraph, block: BlockId, value: Variable) -> Variable {
    graph
        .push_op_var(
            block,
            OpKind::Call {
                target: CallTarget::function_path(["type"]),
                args: crate::model::call_args(vec![value]),
                result_ty: ValueType::Ref(None),
            },
            true,
        )
        .expect("op.type(evalue) must produce a Ref type object")
}

/// Close `block` with `FSException(type(evalue), evalue)`.
///
/// Instance-raise is the `exc_from_raise` `check_not_none` arm:
/// `w_value = op.simple_call(const(ll_assert_not_none), w_value)` then
/// `w_type = op.type(w_value)`.
pub(crate) fn set_raise_from_instance(graph: &mut FunctionGraph, block: BlockId, evalue: Variable) {
    // One `check_not_none` per instance (`exc_from_raise`). Drop leftover
    // void `debug_assert_not_none` of this value (`rtype_ll_assert_not_none`)
    // so this site emits the remaining check.
    graph
        .block_mut(block)
        .operations
        .retain(|op| op.result.is_some() || ll_assert_not_none_arg(&op.kind) != Some(&evalue));
    let evalue = push_ll_assert_not_none(graph, block, evalue);
    let etype = push_type_of(graph, block, evalue.clone());
    graph.set_raise_values(block, etype, evalue);
}

/// `op.simple_call(const(ll_assert_not_none), w_value)` (`exc_from_raise`).
fn push_ll_assert_not_none(graph: &mut FunctionGraph, block: BlockId, value: Variable) -> Variable {
    graph
        .push_op_var(
            block,
            OpKind::Call {
                target: CallTarget::function_path(["majit_rlib", "debug", "ll_assert_not_none"]),
                args: crate::model::call_args(vec![value]),
                result_ty: ValueType::Ref(None),
            },
            true,
        )
        .expect("ll_assert_not_none must produce the non-None instance")
}

/// Same callee identity as `registration_decline`
/// `skip-ll-assert-not-none-extregistry-entry` (`cutover.rs`):
/// canonical `["debug", leaf]` with
/// `template_callable_leaf(leaf) == "ll_assert_not_none"`.
/// Front emits `["majit_rlib", "debug", "ll_assert_not_none"]`
/// (`rlib/debug.py` `Entry(_about_=ll_assert_not_none)`).
pub(crate) fn is_ll_assert_not_none_target(target: &CallTarget) -> bool {
    let CallTarget::FunctionPath { segments, .. } = target else {
        return false;
    };
    match segments.as_slice() {
        [module, leaf] if module == "debug" => {
            crate::front::clause_spec::template_callable_leaf(leaf) == "ll_assert_not_none"
        }
        [root, module, leaf] if root == "majit_rlib" && module == "debug" => {
            crate::front::clause_spec::template_callable_leaf(leaf) == "ll_assert_not_none"
        }
        _ => false,
    }
}

/// Operand of `ll_assert_not_none` (`debug.py`). Identity at the value:
/// the result is the argument, proven non-None.
///
/// `Entry.specialize_call` (`debug.py`) / `rtype_ll_assert_not_none`
/// emits void `debug_assert_not_none` and returns v0; `jtransform.py`
/// `rewrite_op_debug_assert_not_none` turns a Variable operand into
/// void `assert_not_none`. Those are the same `check_not_none` as the
/// Call [`is_ll_assert_not_none_target`] matches.
pub(crate) fn ll_assert_not_none_arg(kind: &OpKind) -> Option<&Variable> {
    match kind {
        OpKind::Call { target, args, .. } if is_ll_assert_not_none_target(target) => {
            args.first().and_then(LinkArg::as_variable)
        }
        OpKind::LoweredBlackholeOp { opname, args }
            if opname == "assert_not_none" || opname == "debug_assert_not_none" =>
        {
            args.first().and_then(LinkArg::as_variable)
        }
        _ => None,
    }
}

/// Close `block` with an `(etype, evalue)` Link to `exceptblock`
/// whose value comes from the canonical RPython `exc_from_raise` op
/// sequence (`op.simple_call(const(exc_class), *args)` then
/// `op.type(w_value)`).
///
/// `exc_class_name` is the Python-layer exception class name
/// (`"AssertionError"`, `"ValueError"`, …).  It is resolved through
/// `HOST_ENV.lookup_builtin` and placed at `simple_call.args[0]` as
/// a `Constant`, matching `flowcontext.py exc_from_raise`
/// (`op.simple_call(w_arg1, …)` when `w_arg1` is a class Constant).
///
/// `message_args` is the pre-evaluated list of message `Variable`s
/// (side effects already on the graph from the caller's walk).
/// Empty for bare `panic!()` / `assert!(cond)`; single element for
/// `panic!(msg)` / `assert!(cond, msg)`; multiple for
/// `panic!("fmt", a, b)`.  They become `simple_call.args[1..]`.
/// `simple_call` is variadic upstream (`flowspace/operation.py
/// SimpleCall` / `CallOp.args = [callable, *args]`).
// exercised by tests; raise-class sites call this helper
#[cfg(test)]
pub(crate) fn lower_exc_from_raise(
    graph: &mut FunctionGraph,
    block: BlockId,
    exc_class_name: &str,
    message_args: Vec<Variable>,
) {
    // `op.simple_call(const(exc_class), *args)` — `flowcontext.py`.
    let exc_class = HOST_ENV.lookup_builtin(exc_class_name).unwrap_or_else(|| {
        panic!("lower_exc_from_raise: {exc_class_name} is not a HOST_ENV builtin exception class")
    });
    let mut args = Vec::with_capacity(message_args.len() + 1);
    args.push(LinkArg::from(ConstValue::HostObject(exc_class)));
    args.extend(message_args.into_iter().map(LinkArg::from));
    let evalue_var = graph
        .push_op_var(
            block,
            OpKind::Call {
                target: CallTarget::function_path(["simple_call"]),
                args,
                result_ty: ValueType::Ref(None),
            },
            true,
        )
        .expect("op.simple_call(exc_class, ...) must produce a Ref exception instance");
    // Class-construction arm of `exc_from_raise`: `simple_call` already
    // built a fresh instance, so `check_not_none` is false.  `op.type`
    // then `set_raise_values` — `ll_assert_not_none` is the instance-raise
    // arm (`set_raise_from_instance`).
    let etype = push_type_of(graph, block, evalue_var.clone());
    graph.set_raise_values(block, etype, evalue_var);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{CallTarget, FunctionGraph, OpKind};

    #[test]
    fn lower_exc_from_raise_puts_class_constant_at_args_0() {
        let mut graph = FunctionGraph::new("exc_from_raise_shape");
        let start = graph.startblock;
        let msg = graph.alloc_value_var();
        lower_exc_from_raise(&mut graph, start, "ValueError", vec![msg.clone()]);
        let op = graph.blocks[start.0]
            .operations
            .iter()
            .find(|op| {
                matches!(
                    &op.kind,
                    OpKind::Call {
                        target: CallTarget::FunctionPath { segments, .. },
                        ..
                    } if segments.as_slice() == ["simple_call"]
                )
            })
            .expect("simple_call must be emitted");
        let OpKind::Call { args, .. } = &op.kind else {
            panic!("expected Call, got {:?}", op.kind);
        };
        assert_eq!(args.len(), 2);
        let LinkArg::Const(class) = &args[0] else {
            panic!("args[0] must be the class Constant");
        };
        let expected = HOST_ENV
            .lookup_builtin("ValueError")
            .expect("ValueError is a builtin exception");
        assert!(
            matches!(&class.value, ConstValue::HostObject(h) if *h == expected),
            "args[0] must be HOST_ENV ValueError"
        );
        assert_eq!(args[1], LinkArg::from(msg));
        let evalue = graph.blocks[start.0]
            .operations
            .iter()
            .find_map(|op| match &op.kind {
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                } if segments.as_slice() == ["simple_call"] => op.result.clone(),
                _ => None,
            })
            .expect("simple_call result");
        let type_op = graph.blocks[start.0]
            .operations
            .iter()
            .find_map(|op| match &op.kind {
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    args,
                    ..
                } if segments.as_slice() == ["type"] => Some((op.result.clone(), args.clone())),
                _ => None,
            })
            .expect("op.type(evalue) must follow simple_call");
        let (etype, type_args) = type_op;
        assert_eq!(type_args.as_slice(), &[LinkArg::from(evalue.clone())]);
        let raise_link = graph.blocks[start.0]
            .exits
            .iter()
            .find(|l| l.target == graph.exceptblock)
            .expect("raise link");
        assert_eq!(raise_link.args.len(), 2);
        assert_eq!(
            raise_link.args[0].as_variable(),
            etype.as_ref(),
            "etype must be type(evalue), not the instance"
        );
        assert_eq!(raise_link.args[1].as_variable(), Some(&evalue));
    }

    #[test]
    fn set_raise_from_instance_emits_ll_assert_not_none() {
        // Instance-raise arm of `exc_from_raise`: `check_not_none` is
        // true, so `op.simple_call(const(ll_assert_not_none), w_value)`
        // then `op.type(w_value)`.
        let mut graph = FunctionGraph::new("raise_from_instance");
        let start = graph.startblock;
        let inst = graph.alloc_value_var();
        set_raise_from_instance(&mut graph, start, inst.clone());
        let asserted = graph.blocks[start.0]
            .operations
            .iter()
            .find_map(|op| match &op.kind {
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    args,
                    ..
                } if segments.as_slice() == ["majit_rlib", "debug", "ll_assert_not_none"] => {
                    assert_eq!(args.as_slice(), &[LinkArg::from(inst.clone())]);
                    op.result.clone()
                }
                _ => None,
            })
            .expect("ll_assert_not_none (exc_from_raise check_not_none)");
        let type_op = graph.blocks[start.0]
            .operations
            .iter()
            .find_map(|op| match &op.kind {
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    args,
                    ..
                } if segments.as_slice() == ["type"] => Some((op.result.clone(), args.clone())),
                _ => None,
            })
            .expect("op.type after ll_assert_not_none");
        let (etype, type_args) = type_op;
        assert_eq!(type_args.as_slice(), &[LinkArg::from(asserted.clone())]);
        let raise_link = graph.blocks[start.0]
            .exits
            .iter()
            .find(|l| l.target == graph.exceptblock)
            .expect("raise link");
        assert_eq!(raise_link.args[0].as_variable(), etype.as_ref());
        assert_eq!(raise_link.args[1].as_variable(), Some(&asserted));
    }

    #[test]
    fn ll_assert_not_none_arg_reads_the_instance() {
        let inst = Variable::new();
        let call = OpKind::Call {
            target: CallTarget::function_path(["majit_rlib", "debug", "ll_assert_not_none"]),
            args: crate::model::call_args(vec![inst.clone()]),
            result_ty: ValueType::Ref(None),
        };
        assert_eq!(ll_assert_not_none_arg(&call), Some(&inst));
        let debug_leaf = OpKind::Call {
            target: CallTarget::function_path(["debug", "ll_assert_not_none"]),
            args: crate::model::call_args(vec![inst.clone()]),
            result_ty: ValueType::Ref(None),
        };
        assert_eq!(ll_assert_not_none_arg(&debug_leaf), Some(&inst));
        let rtyped = OpKind::LoweredBlackholeOp {
            opname: "assert_not_none".into(),
            args: vec![inst.clone().into()],
        };
        assert_eq!(ll_assert_not_none_arg(&rtyped), Some(&inst));
        let debug_llop = OpKind::LoweredBlackholeOp {
            opname: "debug_assert_not_none".into(),
            args: vec![inst.clone().into()],
        };
        assert_eq!(ll_assert_not_none_arg(&debug_llop), Some(&inst));
    }
}
