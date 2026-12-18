//! The error carrier's exception edges, converted to the runtime exception
//! value.
//!
//! The front raises and catches the interpreter's error carrier
//! (`crate::ErrorCarrierSpec`) the way PyPy raises and catches
//! `OperationError`: `return Err(e)` becomes `raise e`, and a handler that
//! reads the error catches with the carrier class
//! ([`ExitCase::ErrorCarrier`]) and receives the carrier.  The annotator
//! and rtyper see that shape.
//!
//! The runtime exception value is a different object from the carrier.
//! The residual-call ABI stores the carrier's `to_exc_object`
//! materialisation in `BH_LAST_EXC_VALUE`, and `bh_classof` reads the
//! class off that object.  This pass rewrites the carrier's edges into
//! that domain on the graph the codewriter consumes, after annotation.
//! It is the carrier-level analogue of `translator/exceptiontransform.py`
//! fixing the exception representation after rtyping:
//!
//! - A `PyError::<kind>(msg)` raise becomes `raise to_exc_object(e)` so
//!   `fuse_kind_ctor_raise` can rewrite the transparent constructor.
//! - `error.py OperationError.setup` / `oefmt` malloc a carrier and raise
//!   it as itself. `pyopcode.py FOR_ITER` `e.match` reads `e.w_type`;
//!   `handle_operation_error` is the sole `normalize_exception` before a
//!   Python stack push.
//! - An `except OperationError as e` link lands on a fresh block computing
//!   `e = from_exc_object(last_exc_value)`, and the link becomes catch-all.
//!   Every exception the runtime delivers is carrier-derived, so the class
//!   test the carrier exitcase asks for always holds.
//!
//! With the conversion in place, `fuse_kind_ctor_raise` folds a raise site's
//! literal-message constructor into its materialisation.
//!
//! A pipeline that names no carrier leaves the graph untouched.  So does a
//! carrier that is its own exception value (no `to_exc_object` /
//! `from_exc_object` declared), apart from turning its exitcase into the
//! catch-all.

use std::collections::{HashMap, HashSet};

use crate::flowspace::model::Variable;
use crate::model::{
    BlockId, CallTarget, ConcreteType, ExitCase, FunctionGraph, Link, LinkArg, OpKind, ValueType,
};

pub fn lower_error_carrier_edges(
    graph: &mut FunctionGraph,
    carrier: &crate::OwnedErrorCarrierSpec,
    class_belongs: &dyn Fn(&str) -> bool,
) {
    if carrier.carrier_path.is_empty() {
        return;
    }
    let from_exc_object = carrier.from_exc_object.as_ref().map(|(_, method)| {
        let owner = crate::front::mir::strip_crate_prefix(&carrier.carrier_path);
        crate::parse::CallPath::for_impl_method(&owner, method).segments
    });
    lower_carrier_catches(graph, from_exc_object.as_deref());
    if let Some(to_exc_object) = carrier.to_exc_object.as_deref() {
        lower_carrier_raises(graph, carrier, to_exc_object, class_belongs);
        crate::front::result_exc::fuse_kind_ctor_raise(graph);
    }
}

/// `except OperationError as e` → catch-all link landing on
/// `e = from_exc_object(last_exc_value)`.
fn lower_carrier_catches(graph: &mut FunctionGraph, from_exc_object: Option<&[String]>) {
    for bi in 0..graph.blocks.len() {
        for li in 0..graph.blocks[bi].exits.len() {
            if graph.blocks[bi].exits[li].exitcase != Some(ExitCase::ErrorCarrier) {
                continue;
            }
            if let Some(segments) = from_exc_object {
                let link = graph.blocks[bi].exits[li].clone();
                if let Some(landing) = land_from_exc_object(graph, &link, segments) {
                    graph.blocks[bi].exits[li].target = landing;
                }
            }
            // `BlockRecorder.guessexception`: catch-all `Exception` mints a
            // Variable `last_exception`. The carrier class's `Constant(case)`
            // is rewritten here with the exitcase.
            let last_exception = LinkArg::Value(graph.alloc_value_var());
            let link = &mut graph.blocks[bi].exits[li];
            if let Some(old) = link.last_exception.clone() {
                for arg in &mut link.args {
                    if *arg == old {
                        *arg = last_exception.clone();
                    }
                }
            }
            link.last_exception = Some(last_exception);
            link.exitcase = Some(crate::model::exception_exitcase());
            link.llexitcase = None;
        }
    }
}

/// A block taking `link`'s arguments, converting the caught
/// `last_exc_value` into the carrier, and forwarding to `link.target`.
///
/// `None` when the handler never receives the caught value (`Err(_)`):
/// there is nothing to convert.
fn land_from_exc_object(
    graph: &mut FunctionGraph,
    link: &Link,
    segments: &[String],
) -> Option<BlockId> {
    let caught = link
        .last_exc_value
        .as_ref()
        .and_then(LinkArg::as_variable)
        .cloned()?;
    let pos = link
        .args
        .iter()
        .position(|arg| matches!(arg, LinkArg::Value(v) if *v == caught))?;
    let (landing, inputs) = graph.create_block_with_arg_vars(link.args.len());
    for (input, arg) in inputs.iter().zip(&link.args) {
        if let LinkArg::Value(v) = arg {
            input.set_concretetype(v.concretetype.borrow().clone());
        }
    }
    FunctionGraph::set_concretetype_of_inline(&inputs[pos], ConcreteType::GcRef);
    let carrier = push_call(graph, landing, segments, inputs[pos].clone());
    let forwarded: Vec<Variable> = inputs
        .iter()
        .enumerate()
        .map(|(i, input)| match &link.args[i] {
            LinkArg::Value(v) if *v == caught => carrier.clone(),
            _ => input.clone(),
        })
        .collect();
    graph.set_goto(landing, link.target, forwarded);
    Some(landing)
}

/// `raise e` → `raise to_exc_object(e)` for a kind-ctor / unknown class.
/// `error.py OperationError.setup` keeps the carrier.
fn lower_carrier_raises(
    graph: &mut FunctionGraph,
    carrier: &crate::OwnedErrorCarrierSpec,
    to_exc_object: &[String],
    class_belongs: &dyn Fn(&str) -> bool,
) {
    let exceptblock = graph.exceptblock;
    for bi in 0..graph.blocks.len() {
        let block_id = graph.blocks[bi].id;
        let block = &graph.blocks[bi];
        if block_id == exceptblock || block.exitswitch.is_some() {
            continue;
        }
        let [link] = block.exits.as_slice() else {
            continue;
        };
        if link.target != exceptblock
            || link.last_exception.is_some()
            || link.last_exc_value.is_some()
        {
            continue;
        }
        let [etype_arg, LinkArg::Value(evalue)] = link.args.as_slice() else {
            continue;
        };
        let evalue = evalue.clone();
        // A raise builds its type as `etype = type(evalue)` in the raising
        // block (`exc_from_raise`), or its rtyped Spine-B lowerings
        // (`InstanceRepr.rtype_type`: `ll_inst_type(v)`, `getfield(v,
        // "typeptr")`, or a constant `LLPtr` vtable). A goto forwarding a
        // caught `(etype, evalue)` pair is a propagation and already carries
        // the runtime exception value.
        let Some(raise_type_op) = find_raise_type_op(block, etype_arg, &evalue) else {
            continue;
        };
        // A minted exception-class instance is already the runtime value.
        // The class is the value's, not the constructor's.
        // `to_exc_object` would wrap it in a second shell.
        if crate::front::result_exc::raised_value_skips_exc_conversion(
            graph,
            &evalue,
            class_belongs,
        ) {
            continue;
        }
        // `exceptiontransform.py comes_from_last_exception`: the raised
        // evalue is the caught `last_exc_value` (through `cast_pointer`).
        // That is a reraise of the runtime exception the residual ABI
        // already stored in `BH_LAST_EXC_VALUE`. `to_exc_object` would
        // treat that object as a carrier. `raise_link_through_closes`
        // is this shape: cleanup, then `type(caught)` + exceptblock.
        if comes_from_last_exception(graph, block_id) {
            continue;
        }
        // `error.py OperationError.setup` mallocs a carrier and raises it.
        // `pyopcode.py FOR_ITER` `e.match` reads `e.w_type` and drops the
        // value; `handle_operation_error` is the sole `normalize_exception`
        // before a Python stack push. Kind-ctor sites still convert so
        // `fuse_kind_ctor_raise` can rewrite them.
        if crate::front::result_exc::raised_value_keeps_carrier(graph, carrier, &evalue) {
            continue;
        }
        // The raise below takes the type of the converted value instead.
        if let Some((idx, etype, type_operand)) = raise_type_op
            && !variable_used_outside(graph, bi, idx, &etype)
        {
            graph.blocks[bi].operations.remove(idx);
            // Spine B `InstanceRepr.rtype_type` upcasts `evalue` to `OBJECTPTR`
            // via `cast_pointer` (`same_as`) solely to feed `ll_inst_type` /
            // `getfield(..., "typeptr")`. Drop that single-use alias too so
            // `fuse_kind_ctor_raise` sees the exact single use of the ctor.
            if type_operand != evalue
                && let Some(cast_idx) = graph.blocks[bi].operations.iter().position(|op| {
                    op.result.as_ref() == Some(&type_operand)
                        && cast_pointer_operand(&op.kind).is_some()
                })
                && !variable_used_outside(graph, bi, cast_idx, &type_operand)
            {
                graph.blocks[bi].operations.remove(cast_idx);
            }
        }
        // `exc_from_raise` instance-raise wraps the payload in
        // `ll_assert_not_none` before `type`. Drop that identity when it
        // is only the raise operand so `to_exc_object` sees the carrier.
        let mut payload = evalue.clone();
        if let Some(assert_idx) = graph.blocks[bi].operations.iter().position(|op| {
            op.result.as_ref() == Some(&payload)
                && crate::front::exc_from_raise::ll_assert_not_none_arg(&op.kind).is_some()
        }) && !variable_used_outside(graph, bi, assert_idx, &payload)
        {
            let operand = crate::front::exc_from_raise::ll_assert_not_none_arg(
                &graph.blocks[bi].operations[assert_idx].kind,
            )
            .expect("ll_assert_not_none operand")
            .clone();
            graph.blocks[bi].operations.remove(assert_idx);
            payload = operand;
        }
        // A leftover `ll_assert_not_none` of the carrier (`exc_from_raise`
        // `check_not_none`) still uses it after the raise operand is
        // rewritten to v0. Drop that identity so `fuse_kind_ctor_raise`
        // sees the ctor's single use.
        let drop_payload = payload.clone();
        graph.blocks[bi].operations.retain(|op| {
            crate::front::exc_from_raise::ll_assert_not_none_arg(&op.kind) != Some(&drop_payload)
        });
        let exc = push_call(graph, block_id, to_exc_object, payload);
        crate::front::exc_from_raise::set_raise_from_instance(graph, block_id, exc);
    }
}

/// `exceptiontransform.py ExceptionTransformer.comes_from_last_exception`.
///
/// Walks `evalue` (`link.args[1]`) back through `cast_pointer` / `same_as`
/// and incoming links. True when it is some link's `last_exc_value`.
fn comes_from_last_exception(graph: &FunctionGraph, raise_block: BlockId) -> bool {
    let raise_link = &graph.block(raise_block).exits[0];
    let Some(start) = raise_link
        .args
        .get(1)
        .and_then(LinkArg::as_variable)
        .cloned()
    else {
        return false;
    };
    let mut entrymap: HashMap<BlockId, Vec<(BlockId, usize)>> = HashMap::new();
    for src in graph.iterblocks_order() {
        for (idx, exit) in graph.block(src).exits.iter().enumerate() {
            entrymap.entry(exit.target).or_default().push((src, idx));
        }
    }
    let mut seen: HashSet<(BlockId, usize, Variable)> = HashSet::new();
    let mut pending = vec![(raise_block, 0, start)];
    while let Some((src, idx, mut v)) = pending.pop() {
        if !seen.insert((src, idx, v.clone())) {
            continue;
        }
        let link = &graph.block(src).exits[idx];
        if link.last_exc_value.as_ref().and_then(LinkArg::as_variable) == Some(&v) {
            return true;
        }
        let block = src;
        for op in graph.block(block).operations.iter().rev() {
            if op.result.as_ref() != Some(&v) {
                continue;
            }
            if let Some(operand) = cast_pointer_operand(&op.kind) {
                v = operand.clone();
                continue;
            }
            break;
        }
        let Some(incoming) = entrymap.get(&block) else {
            continue;
        };
        let inputs = &graph.block(block).inputargs;
        for &(pred, pred_idx) in incoming {
            let pred_link = &graph.block(pred).exits[pred_idx];
            for (arg, input) in pred_link.args.iter().zip(inputs.iter()) {
                if input != &v {
                    continue;
                }
                if let Some(arg_var) = arg.as_variable() {
                    pending.push((pred, pred_idx, arg_var.clone()));
                }
            }
        }
    }
    false
}

/// Peel block-local identity casts (`same_as` / `cast_pointer` /
/// `__cast_instance_intrinsic`) back to the underlying variable.
fn peel_block_cast(block: &crate::model::Block, var: &Variable) -> Variable {
    let mut cur = var.clone();
    for op in block.operations.iter().rev() {
        if op.result.as_ref() == Some(&cur)
            && let Some(src) = cast_pointer_operand(&op.kind)
        {
            cur = src.clone();
        }
    }
    cur
}

/// Match a fresh raise's `etype` derivation from `evalue` in `block`.
///
/// Returns:
/// - `Some(Some((idx, etype, raw_operand)))` when `etype` is computed in `block`
///   by `type(evalue)` (Spine A), `ll_inst_type(evalue)` (Spine B
///   `InstanceRepr.rtype_type` `can_be_none`), or `getfield(evalue, "typeptr")`
///   (Spine B `InstanceRepr.rtype_type` non-null).
/// - `Some(None)` when `InstanceRepr.rtype_type` folded `type(evalue)` to a
///   constant vtable `LLPtr` (a caught-exception propagation always forwards a
///   `Variable` `last_exception`, never a constant vtable).
/// - `None` otherwise (e.g. a re-raise / propagation forwarding `(etype, evalue)`).
fn find_raise_type_op(
    block: &crate::model::Block,
    etype_arg: &LinkArg,
    evalue: &Variable,
) -> Option<Option<(usize, Variable, Variable)>> {
    match etype_arg {
        LinkArg::Const(c) if matches!(c.value, crate::flowspace::model::ConstValue::LLPtr(_)) => {
            Some(None)
        }
        LinkArg::Value(etype) => {
            let evalue_root = peel_block_cast(block, evalue);
            block.operations.iter().enumerate().find_map(|(idx, op)| {
                if op.result.as_ref() != Some(etype) {
                    return None;
                }
                let raw_operand = match &op.kind {
                    OpKind::Call {
                        target: CallTarget::FunctionPath { segments, .. },
                        args,
                        ..
                    } if args.len() == 1
                        && (segments.as_slice() == ["type"]
                            || segments.last().map(|s| {
                                crate::codewriter::strfind::unspecialized_helper_name(
                                    crate::front::clause_spec::unspecialized_leaf(s),
                                )
                            }) == Some("ll_inst_type")) =>
                    {
                        args[0].as_variable()?.clone()
                    }
                    OpKind::FieldRead { base, field, .. }
                        if field.name == "typeptr" && field.owner_typeptr_hint =>
                    {
                        base.clone()
                    }
                    _ => return None,
                };
                if peel_block_cast(block, &raw_operand) == evalue_root {
                    Some(Some((idx, etype.clone(), raw_operand)))
                } else {
                    None
                }
            })
        }
        _ => None,
    }
}

/// Operand of an identity cast (`cast_pointer` / `same_as` /
/// `__cast_instance_intrinsic`). RPython peels `cast_pointer` only;
/// pyre's jtransform folds that family to `same_as`.
fn cast_pointer_operand(kind: &OpKind) -> Option<&Variable> {
    if let Some(src) = crate::front::exc_from_raise::ll_assert_not_none_arg(kind) {
        return Some(src);
    }
    match kind {
        OpKind::UnaryOp { op, operand, .. } if op == "same_as" || op == "cast_pointer" => {
            Some(operand)
        }
        OpKind::Call { args, .. }
            if crate::model::cast_pointer_root(kind).is_some()
                || crate::model::cast_instance_root(kind).is_some() =>
        {
            args.first().and_then(LinkArg::as_variable)
        }
        _ => None,
    }
}

/// True when `var` is read anywhere other than as the defining op at
/// `graph.blocks[block].operations[def_idx]` and the raise link of `block`.
fn variable_used_outside(
    graph: &FunctionGraph,
    block: usize,
    def_idx: usize,
    var: &Variable,
) -> bool {
    graph.blocks.iter().enumerate().any(|(bi, b)| {
        b.operations.iter().enumerate().any(|(oi, op)| {
            !(bi == block && oi == def_idx)
                && crate::front::result_exc::op_operand_vars(&op.kind).contains(var)
        }) || (bi != block
            && b.exits
                .iter()
                .any(|l| l.args.iter().any(|a| a.as_variable() == Some(var))))
            || matches!(&b.exitswitch, Some(crate::model::ExitSwitch::Value(v)) if v == var)
    })
}

fn push_call(
    graph: &mut FunctionGraph,
    block: BlockId,
    segments: &[String],
    arg: Variable,
) -> Variable {
    let result = graph
        .push_op_var(
            block,
            OpKind::Call {
                target: CallTarget::function_path(segments.iter().cloned()),
                args: crate::model::call_args(vec![arg]),
                result_ty: ValueType::Ref(None),
            },
            true,
        )
        .expect("a conversion call produces a value");
    FunctionGraph::set_concretetype_of_inline(&result, ConcreteType::GcRef);
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::ExitSwitch;

    fn carrier() -> crate::OwnedErrorCarrierSpec {
        crate::OwnedErrorCarrierSpec {
            carrier_path: "pyre_interpreter::error::PyError".into(),
            carrier_class: "error::PyErrorObject".into(),
            carrier_wrappers: Vec::new(),
            to_exc_object: Some(vec![
                "pyre_interpreter".into(),
                "error".into(),
                "pyerror_to_exc_object".into(),
            ]),
            from_exc_object: Some(("PyError".into(), "from_exc_object".into())),
        }
    }

    fn call_segments(op: &SpaceOperation) -> Option<&[String]> {
        match &op.kind {
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } => Some(segments),
            _ => None,
        }
    }

    use crate::model::SpaceOperation;

    /// `raise e` stores `to_exc_object(e)`, typed by `type()` of that value.
    #[test]
    fn a_carrier_raise_stores_the_materialised_exception_object() {
        let mut graph = FunctionGraph::new("raise_carrier");
        let entry = graph.startblock;
        let e = graph
            .push_op_var(
                entry,
                OpKind::Call {
                    target: CallTarget::function_path(["make_error"]),
                    args: Vec::new(),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        crate::front::exc_from_raise::set_raise_from_instance(&mut graph, entry, e.clone());
        lower_error_carrier_edges(&mut graph, &carrier(), &|_| false);

        let block = &graph.blocks[entry.0];
        let names: Vec<_> = block
            .operations
            .iter()
            .map(|op| call_segments(op).map(|s| s.join("::")))
            .collect();
        assert_eq!(
            names,
            vec![
                Some("make_error".to_string()),
                Some("pyre_interpreter::error::pyerror_to_exc_object".to_string()),
                Some("majit_rlib::debug::ll_assert_not_none".to_string()),
                Some("type".to_string()),
            ],
            "the carrier's own `type(e)` gives way to `type(to_exc_object(e))`"
        );
        let asserted = block.operations[2].result.clone().unwrap();
        let [_, LinkArg::Value(raised)] = block.exits[0].args.as_slice() else {
            panic!("raise link");
        };
        assert_eq!(*raised, asserted);
        assert_eq!(block.exits[0].target, graph.exceptblock);
    }

    /// `raise_link_through_closes`: cleanup, then raise the caught
    /// `last_exc_value`. `comes_from_last_exception` is true, so the
    /// runtime exception is not passed through `to_exc_object`.
    #[test]
    fn a_reraise_after_cleanup_does_not_convert_last_exc_value() {
        let mut graph = FunctionGraph::new("reraise_after_cleanup");
        let entry = graph.startblock;
        let r = graph
            .push_op_var(
                entry,
                OpKind::Call {
                    target: CallTarget::function_path(["may_raise"]),
                    args: Vec::new(),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let (normal, _) = graph.create_block_with_arg_vars(1);
        graph.set_return(normal, Some(graph.blocks[normal.0].inputargs[0].clone()));
        let (cleanup, cleanup_in) = graph.create_block_with_arg_vars(3);
        graph.push_op_var(
            cleanup,
            OpKind::Call {
                target: CallTarget::function_path(["pop_roots"]),
                args: crate::model::call_args(vec![cleanup_in[0].clone()]),
                result_ty: ValueType::Void,
            },
            true,
        );
        crate::front::exc_from_raise::set_raise_from_instance(
            &mut graph,
            cleanup,
            cleanup_in[2].clone(),
        );
        let close_arg = graph.alloc_value_var();
        let etype = graph.alloc_value_var();
        let evalue = graph.alloc_value_var();
        let mut exc = Link::new_mixed(
            vec![
                LinkArg::Value(close_arg),
                LinkArg::Value(etype.clone()),
                LinkArg::Value(evalue.clone()),
            ],
            cleanup,
            Some(crate::model::exception_exitcase()),
        );
        exc.last_exception = Some(LinkArg::Value(etype));
        exc.last_exc_value = Some(LinkArg::Value(evalue));
        graph.set_control_flow_metadata(
            entry,
            Some(ExitSwitch::LastException),
            vec![Link::new_mixed(vec![LinkArg::Value(r)], normal, None), exc],
        );
        lower_error_carrier_edges(&mut graph, &carrier(), &|_| false);

        let names: Vec<_> = graph.blocks[cleanup.0]
            .operations
            .iter()
            .filter_map(|op| call_segments(op).map(|s| s.join("::")))
            .collect();
        assert!(
            names.iter().any(|n| n.ends_with("pop_roots")),
            "cleanup stays on the raise edge: {names:?}"
        );
        assert!(
            !names.iter().any(|n| n.contains("pyerror_to_exc_object")),
            "reraise of last_exc_value must not convert: {names:?}"
        );
    }

    /// `except OperationError as e` lands on `e = from_exc_object(caught)`
    /// through a catch-all link.
    #[test]
    fn a_carrier_catch_lands_on_from_exc_object_through_a_catch_all_link() {
        let mut graph = FunctionGraph::new("catch_carrier");
        let entry = graph.startblock;
        graph.push_op_var(
            entry,
            OpKind::Call {
                target: CallTarget::function_path(["may_raise"]),
                args: Vec::new(),
                result_ty: ValueType::Ref(None),
            },
            true,
        );
        let (normal, _) = graph.create_block_with_arg_vars(0);
        graph.set_return(normal, None);
        let (handler, handler_in) = graph.create_block_with_arg_vars(2);
        graph.set_return(handler, Some(handler_in[1].clone()));
        let last_exception = crate::model::error_carrier_last_exception();
        let evalue = graph.alloc_value_var();
        let mut exc = Link::new_mixed(
            vec![last_exception.clone(), LinkArg::Value(evalue.clone())],
            handler,
            Some(crate::model::error_carrier_exitcase()),
        );
        exc.last_exception = Some(last_exception);
        exc.last_exc_value = Some(LinkArg::Value(evalue));
        graph.set_control_flow_metadata(
            entry,
            Some(ExitSwitch::LastException),
            vec![Link::new_mixed(Vec::new(), normal, None), exc],
        );
        lower_error_carrier_edges(&mut graph, &carrier(), &|_| false);

        let link = &graph.blocks[entry.0].exits[1];
        assert!(link.catches_all_exceptions());
        assert!(
            matches!(link.last_exception, Some(LinkArg::Value(_))),
            "catch-all last_exception is a Variable (`case is Exception`)"
        );
        let landing = &graph.blocks[link.target.0];
        assert_eq!(landing.operations.len(), 1);
        assert_eq!(
            call_segments(&landing.operations[0]).map(|s| s.join("::")),
            Some("error::PyError::from_exc_object".to_string()),
        );
        let carrier_value = landing.operations[0].result.clone().unwrap();
        assert_eq!(landing.exits[0].target, handler);
        assert_eq!(
            landing.exits[0].args[1].as_variable(),
            Some(&carrier_value),
            "the handler receives the carrier in the caught value's slot"
        );
    }

    /// `Err(_)`: the handler never receives the caught value, so the link
    /// only turns catch-all and keeps its target.
    #[test]
    fn a_carrier_catch_that_drops_the_caught_value_needs_no_landing() {
        let mut graph = FunctionGraph::new("catch_carrier_unused");
        let entry = graph.startblock;
        graph.push_op_var(
            entry,
            OpKind::Call {
                target: CallTarget::function_path(["may_raise"]),
                args: Vec::new(),
                result_ty: ValueType::Ref(None),
            },
            true,
        );
        let (normal, _) = graph.create_block_with_arg_vars(0);
        graph.set_return(normal, None);
        let (handler, _) = graph.create_block_with_arg_vars(0);
        graph.set_return(handler, None);
        let mut exc = Link::new_mixed(
            Vec::new(),
            handler,
            Some(crate::model::error_carrier_exitcase()),
        );
        exc.last_exception = Some(crate::model::error_carrier_last_exception());
        exc.last_exc_value = Some(LinkArg::Value(graph.alloc_value_var()));
        graph.set_control_flow_metadata(
            entry,
            Some(ExitSwitch::LastException),
            vec![Link::new_mixed(Vec::new(), normal, None), exc],
        );
        let nblocks = graph.blocks.len();
        lower_error_carrier_edges(&mut graph, &carrier(), &|_| false);

        let link = &graph.blocks[entry.0].exits[1];
        assert!(link.catches_all_exceptions());
        assert!(
            matches!(link.last_exception, Some(LinkArg::Value(_))),
            "catch-all last_exception is a Variable (`case is Exception`)"
        );
        assert_eq!(link.target, handler);
        assert_eq!(graph.blocks.len(), nblocks);
    }

    /// `error.py OperationError.setup` mallocs a carrier and raises it.
    /// `pyopcode.py FOR_ITER` `e.match` reads `e.w_type`; `to_exc_object` is
    /// `handle_operation_error`, not the raise.
    #[test]
    fn a_looked_inside_setup_raise_keeps_the_carrier() {
        let spec = carrier();
        let mut graph = FunctionGraph::new("setup_raise");
        let entry = graph.startblock;
        let e = graph
            .push_op_var(
                entry,
                OpKind::Call {
                    target: CallTarget::function_path([
                        "pyre_object",
                        "lltype",
                        "malloc_typed_managed",
                    ]),
                    args: Vec::new(),
                    result_ty: ValueType::Ref(Some(spec.carrier_class.clone())),
                },
                true,
            )
            .unwrap();
        crate::front::exc_from_raise::set_raise_from_instance(&mut graph, entry, e);
        lower_error_carrier_edges(&mut graph, &spec, &|_| false);

        let names: Vec<_> = graph.blocks[entry.0]
            .operations
            .iter()
            .filter_map(|op| call_segments(op).and_then(|s| s.last()).map(String::as_str))
            .collect();
        assert!(
            names.contains(&"malloc_typed_managed"),
            "looked-inside setup keeps the malloc: {names:?}"
        );
        assert!(
            !names.contains(&"pyerror_to_exc_object"),
            "setup raise must not convert: {names:?}"
        );
    }

    /// `return Err(e)` after a close block: the raise reads a block input
    /// whose predecessor is the looked-inside setup Call. `error.py
    /// OperationError.setup` still raises the carrier.
    #[test]
    fn a_raise_of_a_forwarded_setup_call_keeps_the_carrier() {
        let spec = carrier();
        let mut graph = FunctionGraph::new("forwarded_setup_raise");
        let entry = graph.startblock;
        let e = graph
            .push_op_var(
                entry,
                OpKind::Call {
                    target: CallTarget::function_path([
                        "pyre_interpreter",
                        "error",
                        "oefmt_noargs",
                    ]),
                    args: Vec::new(),
                    result_ty: ValueType::Ref(Some(spec.carrier_path.clone())),
                },
                true,
            )
            .unwrap();
        let (raise_block, inputs) = graph.create_block_with_arg_vars(1);
        graph.set_goto(entry, raise_block, vec![e]);
        crate::front::exc_from_raise::set_raise_from_instance(
            &mut graph,
            raise_block,
            inputs[0].clone(),
        );
        lower_error_carrier_edges(&mut graph, &spec, &|_| false);

        let names: Vec<_> = graph.blocks[raise_block.0]
            .operations
            .iter()
            .filter_map(|op| call_segments(op).and_then(|s| s.last()).map(String::as_str))
            .collect();
        assert!(
            !names.contains(&"pyerror_to_exc_object"),
            "forwarded setup raise must not convert: {names:?}"
        );
    }

    /// `impl From<BytecodeCorruption> for PyError` is a method on the
    /// carrier type. `eval_loop` raises that `from` result as itself.
    #[test]
    fn a_from_impl_raise_keeps_the_carrier() {
        let spec = carrier();
        let mut graph = FunctionGraph::new("from_impl_raise");
        let entry = graph.startblock;
        let e = graph
            .push_op_var(
                entry,
                OpKind::Call {
                    target: CallTarget::function_path([
                        "error",
                        "PyError::<impl core::convert::From<pyre_interpreter::error::PyError,pyre_interpreter::pycode::BytecodeCorruption>>",
                        "from",
                    ]),
                    args: Vec::new(),
                    result_ty: ValueType::Ref(Some(spec.carrier_path.clone())),
                },
                true,
            )
            .unwrap();
        crate::front::exc_from_raise::set_raise_from_instance(&mut graph, entry, e);
        lower_error_carrier_edges(&mut graph, &spec, &|_| false);

        let names: Vec<_> = graph.blocks[entry.0]
            .operations
            .iter()
            .filter_map(|op| call_segments(op).and_then(|s| s.last()).map(String::as_str))
            .collect();
        assert!(
            !names.contains(&"pyerror_to_exc_object"),
            "From::from raise must not convert: {names:?}"
        );
    }

    /// A merge keeps the carrier only when every predecessor does. One
    /// carrier-typed source and one untyped `make_error` therefore
    /// convert: the input's own type is not the carrier's.
    #[test]
    fn a_mixed_predecessor_merge_converts() {
        let spec = carrier();
        let mut graph = FunctionGraph::new("mixed_pred_raise");
        let entry = graph.startblock;
        let (left, _) = graph.create_block_with_arg_vars(0);
        let (right, _) = graph.create_block_with_arg_vars(0);
        let (merge, inputs) = graph.create_block_with_arg_vars(1);
        let e_keep = graph
            .push_op_var(
                left,
                OpKind::Call {
                    target: CallTarget::function_path(["lltype", "malloc_typed_managed"]),
                    args: Vec::new(),
                    result_ty: ValueType::Ref(Some(spec.carrier_class.clone())),
                },
                true,
            )
            .unwrap();
        graph.set_goto(left, merge, vec![e_keep]);
        let e_unknown = graph
            .push_op_var(
                right,
                OpKind::Call {
                    target: CallTarget::function_path(["make_error"]),
                    args: Vec::new(),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        graph.set_goto(right, merge, vec![e_unknown]);
        crate::front::exc_from_raise::set_raise_from_instance(&mut graph, merge, inputs[0].clone());
        let cond = graph
            .push_op_var(entry, OpKind::ConstBool(true), true)
            .unwrap();
        graph.set_branch(entry, cond, left, Vec::new(), right, Vec::new());
        lower_error_carrier_edges(&mut graph, &spec, &|_| false);

        let names: Vec<_> = graph.blocks[merge.0]
            .operations
            .iter()
            .filter_map(|op| call_segments(op).and_then(|s| s.last()).map(String::as_str))
            .collect();
        assert!(
            names.contains(&"pyerror_to_exc_object"),
            "mixed predecessor merge must convert: {names:?}"
        );
    }

    /// `raise PyError::value_error("literal")` in one block fuses through
    /// `to_exc_object` into the published helper. `ll_math.py ll_math_sqrt`
    /// is this shape after `lower_carrier_raises`.
    #[test]
    fn a_same_block_literal_value_error_fuses_its_constructor() {
        let mut graph = FunctionGraph::new("same_block_value_error");
        let entry = graph.startblock;
        let v_msg = graph
            .push_op_var(entry, OpKind::ConstStr(b"math domain error".to_vec()), true)
            .unwrap();
        let v_err = graph
            .push_op_var(
                entry,
                OpKind::Call {
                    target: CallTarget::function_path([
                        "pyre_interpreter",
                        "error",
                        "PyError",
                        "value_error",
                    ]),
                    args: crate::model::call_args(vec![v_msg]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        crate::front::exc_from_raise::set_raise_from_instance(&mut graph, entry, v_err);
        lower_error_carrier_edges(&mut graph, &carrier(), &|_| false);

        let names: Vec<_> = graph.blocks[entry.0]
            .operations
            .iter()
            .filter_map(|op| call_segments(op).and_then(|s| s.last()).map(String::as_str))
            .collect();
        assert!(
            names.contains(&"pyerror_value_error_to_exc_object"),
            "same-block ctor+to_exc_object must fuse: {names:?}"
        );
        assert!(
            !names.contains(&"value_error"),
            "PyError::value_error must not survive: {names:?}"
        );
        assert!(
            !names.contains(&"pyerror_to_exc_object"),
            "unfused materialisation must not survive: {names:?}"
        );
    }

    /// A `repr(transparent)` cast between the constructor and the raise
    /// is the same word; fusion still fires (`ll_math_sqrt`'s production
    /// graph inserts `__cast_instance_intrinsic`).
    #[test]
    fn a_same_block_cast_value_error_fuses_its_constructor() {
        let mut graph = FunctionGraph::new("same_block_cast_value_error");
        let entry = graph.startblock;
        let v_msg = graph
            .push_op_var(entry, OpKind::ConstStr(b"math domain error".to_vec()), true)
            .unwrap();
        let v_err = graph
            .push_op_var(
                entry,
                OpKind::Call {
                    target: CallTarget::function_path([
                        "pyre_interpreter",
                        "error",
                        "PyError",
                        "value_error",
                    ]),
                    args: crate::model::call_args(vec![v_msg]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let v_cast = graph
            .push_op_var(
                entry,
                OpKind::Call {
                    target: CallTarget::function_path(["__cast_instance_intrinsic"]),
                    args: crate::model::call_args(vec![v_err]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        crate::front::exc_from_raise::set_raise_from_instance(&mut graph, entry, v_cast);
        lower_error_carrier_edges(&mut graph, &carrier(), &|_| false);

        let names: Vec<_> = graph.blocks[entry.0]
            .operations
            .iter()
            .filter_map(|op| call_segments(op).and_then(|s| s.last()).map(String::as_str))
            .collect();
        assert!(
            names.contains(&"pyerror_value_error_to_exc_object"),
            "same-block cast ctor must fuse: {names:?}"
        );
        assert!(
            !names.contains(&"value_error"),
            "PyError::value_error must not survive: {names:?}"
        );
        assert!(
            !names.contains(&"__cast_instance_intrinsic"),
            "the transparent cast must drop with the constructor: {names:?}"
        );
    }

    /// No carrier named: the graph is left alone.
    #[test]
    fn a_pipeline_without_a_carrier_is_untouched() {
        let mut graph = FunctionGraph::new("no_carrier");
        let entry = graph.startblock;
        let e = graph
            .push_op_var(
                entry,
                OpKind::Call {
                    target: CallTarget::function_path(["make_error"]),
                    args: Vec::new(),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        crate::front::exc_from_raise::set_raise_from_instance(&mut graph, entry, e);
        let before = format!("{graph:?}");
        lower_error_carrier_edges(
            &mut graph,
            &crate::OwnedErrorCarrierSpec::default(),
            &|_| false,
        );
        assert_eq!(format!("{graph:?}"), before);
    }

    fn e_hints() -> Vec<crate::front::llbc_hints::ExceptionClassHint> {
        vec![crate::front::llbc_hints::ExceptionClassHint::new(
            "synth::E",
            "C(B)",
            vec!["A".into(), "B".into(), "C".into()],
        )]
    }

    fn lower_with_e_hints(graph: &mut FunctionGraph) {
        let hints = e_hints();
        lower_error_carrier_edges(graph, &carrier(), &|name| {
            crate::front::llbc_hints::exception_class_name_belongs(&hints, name)
        });
    }

    fn call_leafs(graph: &FunctionGraph) -> Vec<String> {
        graph
            .blocks
            .iter()
            .flat_map(|block| block.operations.iter())
            .filter_map(|op| call_segments(op).and_then(|segs| segs.last()).cloned())
            .collect()
    }

    fn check_not_none_count(graph: &FunctionGraph) -> usize {
        graph
            .blocks
            .iter()
            .flat_map(|block| block.operations.iter())
            .filter(|op| crate::front::exc_from_raise::ll_assert_not_none_arg(&op.kind).is_some())
            .count()
    }

    fn fresh_evalue(graph: &FunctionGraph) -> Variable {
        let mut found = Vec::new();
        for block in &graph.blocks {
            for link in &block.exits {
                if link.target != graph.exceptblock
                    || link.last_exception.is_some()
                    || link.last_exc_value.is_some()
                {
                    continue;
                }
                if let [LinkArg::Value(_), LinkArg::Value(evalue)] = link.args.as_slice() {
                    let peeled = block
                        .operations
                        .iter()
                        .find(|op| op.result.as_ref() == Some(evalue))
                        .and_then(|op| {
                            crate::front::exc_from_raise::ll_assert_not_none_arg(&op.kind).cloned()
                        })
                        .unwrap_or_else(|| evalue.clone());
                    found.push(peeled);
                }
            }
        }
        assert_eq!(found.len(), 1, "{}", graph.dump());
        found.pop().unwrap()
    }

    fn raise_variant(graph: &mut FunctionGraph, owner: &str, name: &str, class: &str) -> Variable {
        let entry = graph.startblock;
        let value = graph
            .push_op_var(
                entry,
                OpKind::Call {
                    target: CallTarget::synthetic_transparent_ctor_with_owner(
                        vec![owner.into()],
                        name,
                    ),
                    args: Vec::new(),
                    result_ty: ValueType::Ref(Some(class.into())),
                },
                true,
            )
            .unwrap();
        crate::front::exc_from_raise::set_raise_from_instance(graph, entry, value.clone());
        value
    }

    /// A payload enum with no marker used to be skipped because its ctor
    /// writes no `__discriminant`. Its class is not minted, so it converts.
    #[test]
    fn an_unmarked_payload_enum_ctor_still_converts() {
        let mut graph = FunctionGraph::new("unmarked_enum");
        let value = raise_variant(&mut graph, "synth::T", "Y", "synth::T::Y");
        assert_eq!(
            crate::front::result_exc::raised_value_class_name(&graph, &value).as_deref(),
            Some("synth::T::Y")
        );
        lower_with_e_hints(&mut graph);
        let leafs = call_leafs(&graph);
        assert!(
            leafs.iter().any(|leaf| leaf == "pyerror_to_exc_object"),
            "unmarked enum must convert: {leafs:?}"
        );
    }

    #[test]
    fn a_marked_exception_ctor_skips_exc_conversion() {
        let mut graph = FunctionGraph::new("marked_ctor");
        let value = raise_variant(&mut graph, "synth::E", "B", "synth::E::B");
        assert_eq!(
            crate::front::result_exc::raised_value_class_name(&graph, &value).as_deref(),
            Some("synth::E::B")
        );
        lower_with_e_hints(&mut graph);
        assert_eq!(fresh_evalue(&graph), value);
        assert!(
            !call_leafs(&graph)
                .iter()
                .any(|leaf| leaf == "pyerror_to_exc_object"),
            "{}",
            graph.dump()
        );
    }

    #[test]
    fn a_marked_err_payload_field_read_skips_exc_conversion() {
        let mut graph = FunctionGraph::new("marked_field");
        let entry = graph.startblock;
        let base = graph.alloc_value_var();
        let value = graph
            .push_op_var(
                entry,
                OpKind::FieldRead {
                    base,
                    field: crate::model::FieldDescriptor::new(
                        "__pos_0",
                        Some("result::Result<u64,E>::Err".into()),
                    ),
                    ty: ValueType::Ref(Some("synth::E".into())),
                    pure: true,
                },
                true,
            )
            .unwrap();
        crate::front::exc_from_raise::set_raise_from_instance(&mut graph, entry, value.clone());
        assert_eq!(
            crate::front::result_exc::raised_value_class_name(&graph, &value).as_deref(),
            Some("synth::E")
        );
        lower_with_e_hints(&mut graph);
        assert_eq!(fresh_evalue(&graph), value);
        assert!(
            !call_leafs(&graph)
                .iter()
                .any(|leaf| leaf == "pyerror_to_exc_object"),
            "{}",
            graph.dump()
        );
    }

    #[test]
    fn a_classless_block_input_converts_until_its_class_is_carried() {
        let mut plain = FunctionGraph::new("phi_unstamped");
        let entry = plain.startblock;
        let made = plain
            .push_op_var(
                entry,
                OpKind::Call {
                    target: CallTarget::function_path(["make_error"]),
                    args: Vec::new(),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let (handler, inputs) = plain.create_block_with_arg_vars(1);
        plain.set_goto(entry, handler, vec![made]);
        let input = inputs[0].clone();
        assert!(crate::front::result_exc::raised_value_class_name(&plain, &input).is_none());
        crate::front::exc_from_raise::set_raise_from_instance(&mut plain, handler, input);
        lower_with_e_hints(&mut plain);
        assert!(
            call_leafs(&plain)
                .iter()
                .any(|leaf| leaf == "pyerror_to_exc_object"),
            "class-less input must convert\n{}",
            plain.dump()
        );

        let mut stamped_graph = FunctionGraph::new("phi_stamped");
        let entry = stamped_graph.startblock;
        let made = stamped_graph
            .push_op_var(
                entry,
                OpKind::Call {
                    target: CallTarget::function_path(["make_error"]),
                    args: Vec::new(),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let (handler, inputs) = stamped_graph.create_block_with_arg_vars(1);
        stamped_graph.set_goto(entry, handler, vec![made]);
        let stamped = crate::front::result_exc::carry_raised_exception_class(
            &mut stamped_graph,
            handler,
            inputs[0].clone(),
            "synth::E",
        );
        assert_eq!(
            crate::front::result_exc::raised_value_class_name(&stamped_graph, &stamped).as_deref(),
            Some("synth::E")
        );
        crate::front::exc_from_raise::set_raise_from_instance(
            &mut stamped_graph,
            handler,
            stamped.clone(),
        );
        lower_with_e_hints(&mut stamped_graph);
        assert_eq!(fresh_evalue(&stamped_graph), stamped);
        assert!(
            !call_leafs(&stamped_graph)
                .iter()
                .any(|leaf| leaf == "pyerror_to_exc_object"),
            "{}",
            stamped_graph.dump()
        );
    }

    /// Spine B `InstanceRepr.rtype_type` lowers `op.type(v_err)` to
    /// `cast_pointer` (`same_as`) + `ll_inst_type(v_inst)` when `can_be_none`.
    /// `lower_carrier_raises` must still recognize that raise, drop both the
    /// `ll_inst_type` and its single-use `same_as` upcast, and let
    /// `fuse_kind_ctor_raise` fold `PyError::zero_division(ConstStr)` into
    /// `pyerror_zero_division_to_exc_object`.
    #[test]
    fn spine_b_ll_inst_type_kind_ctor_raise_fuses_to_pyerror_zero_division_to_exc_object() {
        let mut graph = FunctionGraph::new("truediv_spine_b");
        let entry = graph.startblock;
        let msg = graph
            .push_op_var(entry, OpKind::ConstStr(b"division by zero".to_vec()), true)
            .unwrap();
        let err = graph
            .push_op_var(
                entry,
                OpKind::Call {
                    target: CallTarget::function_path([
                        "pyre_interpreter",
                        "error",
                        "PyError",
                        "zero_division",
                    ]),
                    args: crate::model::call_args(vec![msg]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let upcast = graph
            .push_op_var(
                entry,
                OpKind::UnaryOp {
                    op: "same_as".into(),
                    operand: err.clone(),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let etype = graph
            .push_op_var(
                entry,
                OpKind::Call {
                    target: CallTarget::function_path(["ll_inst_type"]),
                    args: crate::model::call_args(vec![upcast]),
                    result_ty: ValueType::Int,
                },
                true,
            )
            .unwrap();
        graph.set_goto(entry, graph.exceptblock, vec![etype, err]);

        lower_error_carrier_edges(&mut graph, &carrier(), &|_| false);

        let leafs = call_leafs(&graph);
        assert!(
            leafs
                .iter()
                .any(|leaf| leaf == "pyerror_zero_division_to_exc_object"),
            "Spine-B ll_inst_type raise must fuse to pyerror_zero_division_to_exc_object; leafs={leafs:?}\n{}",
            graph.dump()
        );
        assert!(
            !leafs
                .iter()
                .any(|leaf| leaf == "zero_division" || leaf == "ll_inst_type"),
            "raw zero_division and ll_inst_type must be removed; leafs={leafs:?}\n{}",
            graph.dump()
        );
    }

    /// Spine B `register_lowlevel_helper_callees` specializes `ll_inst_type`
    /// to `ll_inst_type__<argtypes>`; carrier raise lowering must peel `__*` too.
    #[test]
    fn spine_b_specialized_ll_inst_type_kind_ctor_raise_fuses() {
        let mut graph = FunctionGraph::new("truediv_spine_b_specialized");
        let entry = graph.startblock;
        let msg = graph
            .push_op_var(entry, OpKind::ConstStr(b"division by zero".to_vec()), true)
            .unwrap();
        let err = graph
            .push_op_var(
                entry,
                OpKind::Call {
                    target: CallTarget::function_path([
                        "pyre_interpreter",
                        "error",
                        "PyError",
                        "zero_division",
                    ]),
                    args: crate::model::call_args(vec![msg]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let upcast = graph
            .push_op_var(
                entry,
                OpKind::UnaryOp {
                    op: "same_as".into(),
                    operand: err.clone(),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let etype = graph
            .push_op_var(
                entry,
                OpKind::Call {
                    target: CallTarget::function_path(["ll_inst_type__Ptr_object"]),
                    args: crate::model::call_args(vec![upcast]),
                    result_ty: ValueType::Int,
                },
                true,
            )
            .unwrap();
        graph.set_goto(entry, graph.exceptblock, vec![etype, err]);

        lower_error_carrier_edges(&mut graph, &carrier(), &|_| false);

        let leafs = call_leafs(&graph);
        assert!(
            leafs
                .iter()
                .any(|leaf| leaf == "pyerror_zero_division_to_exc_object"),
            "specialized ll_inst_type raise must fuse to pyerror_zero_division_to_exc_object; leafs={leafs:?}\n{}",
            graph.dump()
        );
        assert!(
            !leafs
                .iter()
                .any(|leaf| leaf == "zero_division" || leaf.starts_with("ll_inst_type")),
            "raw zero_division and specialized ll_inst_type must be removed; leafs={leafs:?}\n{}",
            graph.dump()
        );
    }

    /// Spine B `InstanceRepr.rtype_type` non-null arm lowers `op.type(v_err)`
    /// to `FieldRead("typeptr")` with `owner_typeptr_hint = true`.
    #[test]
    fn spine_b_typeptr_kind_ctor_raise_fuses() {
        // FieldRead("typeptr") with owner_typeptr_hint
        let mut g_field = FunctionGraph::new("raise_typeptr_field");
        let entry = g_field.startblock;
        let msg = g_field
            .push_op_var(entry, OpKind::ConstStr(b"division by zero".to_vec()), true)
            .unwrap();
        let err = g_field
            .push_op_var(
                entry,
                OpKind::Call {
                    target: CallTarget::function_path([
                        "pyre_interpreter",
                        "error",
                        "PyError",
                        "zero_division",
                    ]),
                    args: crate::model::call_args(vec![msg]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let field = crate::model::FieldDescriptor::new("typeptr", Some("OBJECT".to_string()))
            .with_owner_typeptr_hint(true);
        let etype = g_field
            .push_op_var(
                entry,
                OpKind::FieldRead {
                    base: err.clone(),
                    field,
                    ty: ValueType::Int,
                    pure: true,
                },
                true,
            )
            .unwrap();
        g_field.set_goto(entry, g_field.exceptblock, vec![etype, err]);

        lower_error_carrier_edges(&mut g_field, &carrier(), &|_| false);
        let leafs = call_leafs(&g_field);
        assert!(
            leafs
                .iter()
                .any(|leaf| leaf == "pyerror_zero_division_to_exc_object"),
            "typeptr FieldRead raise must fuse; leafs={leafs:?}\n{}",
            g_field.dump()
        );
    }

    fn push_ll_assert_not_none(
        graph: &mut FunctionGraph,
        block: BlockId,
        value: Variable,
    ) -> Variable {
        graph
            .push_op_var(
                block,
                OpKind::Call {
                    target: CallTarget::function_path([
                        "majit_rlib",
                        "debug",
                        "ll_assert_not_none",
                    ]),
                    args: crate::model::call_args(vec![value]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap()
    }

    /// `exc_from_raise` `check_not_none` between the kind ctor and
    /// `pyerror_to_exc_object` is identity; fusion peels it the same way
    /// it peels `__cast_instance_intrinsic`.
    #[test]
    fn kind_ctor_raise_fuses_through_ll_assert_not_none_before_materialiser() {
        let mut graph = FunctionGraph::new("truediv_assert_before_mat");
        let entry = graph.startblock;
        let msg = graph
            .push_op_var(entry, OpKind::ConstStr(b"division by zero".to_vec()), true)
            .unwrap();
        let err = graph
            .push_op_var(
                entry,
                OpKind::Call {
                    target: CallTarget::function_path([
                        "pyre_interpreter",
                        "error",
                        "PyError",
                        "zero_division",
                    ]),
                    args: crate::model::call_args(vec![msg]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let asserted = push_ll_assert_not_none(&mut graph, entry, err);
        let exc = graph
            .push_op_var(
                entry,
                OpKind::Call {
                    target: CallTarget::function_path([
                        "pyre_interpreter",
                        "error",
                        "pyerror_to_exc_object",
                    ]),
                    args: crate::model::call_args(vec![asserted]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        crate::front::exc_from_raise::set_raise_from_instance(&mut graph, entry, exc);

        crate::front::result_exc::fuse_kind_ctor_raise(&mut graph);

        let leafs = call_leafs(&graph);
        assert!(
            leafs
                .iter()
                .any(|leaf| leaf == "pyerror_zero_division_to_exc_object"),
            "ll_assert_not_none before the materialiser must not block fusion; leafs={leafs:?}\n{}",
            graph.dump()
        );
        assert!(
            !leafs
                .iter()
                .any(|leaf| leaf == "zero_division" || leaf == "pyerror_to_exc_object"),
            "raw ctor and materialiser must be fused away; leafs={leafs:?}\n{}",
            graph.dump()
        );
        assert_eq!(
            check_not_none_count(&graph),
            1,
            "one exc_from_raise check_not_none after fusion\n{}",
            graph.dump()
        );
    }

    /// Two-block twin: the predecessor forwards `ll_assert_not_none` of
    /// the kind ctor; fusion still rewrites the constructor.
    #[test]
    fn two_block_kind_ctor_raise_fuses_through_ll_assert_not_none() {
        let mut graph = FunctionGraph::new("truediv_two_block_assert");
        let entry = graph.startblock;
        let msg = graph
            .push_op_var(entry, OpKind::ConstStr(b"division by zero".to_vec()), true)
            .unwrap();
        let err = graph
            .push_op_var(
                entry,
                OpKind::Call {
                    target: CallTarget::function_path([
                        "pyre_interpreter",
                        "error",
                        "PyError",
                        "zero_division",
                    ]),
                    args: crate::model::call_args(vec![msg]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        let asserted = push_ll_assert_not_none(&mut graph, entry, err);
        let (succ, inputs) = graph.create_block_with_arg_vars(1);
        graph.set_goto(entry, succ, vec![asserted]);
        let exc = graph
            .push_op_var(
                succ,
                OpKind::Call {
                    target: CallTarget::function_path([
                        "pyre_interpreter",
                        "error",
                        "pyerror_to_exc_object",
                    ]),
                    args: crate::model::call_args(vec![inputs[0].clone()]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        crate::front::exc_from_raise::set_raise_from_instance(&mut graph, succ, exc);

        crate::front::result_exc::fuse_kind_ctor_raise(&mut graph);

        let leafs = call_leafs(&graph);
        assert!(
            leafs
                .iter()
                .any(|leaf| leaf == "pyerror_zero_division_to_exc_object"),
            "two-block ll_assert_not_none must not block fusion; leafs={leafs:?}\n{}",
            graph.dump()
        );
        assert!(
            !leafs
                .iter()
                .any(|leaf| leaf == "zero_division" || leaf == "pyerror_to_exc_object"),
            "raw ctor and materialiser must be fused away; leafs={leafs:?}\n{}",
            graph.dump()
        );
        assert_eq!(
            check_not_none_count(&graph),
            1,
            "one exc_from_raise check_not_none after two-block fusion\n{}",
            graph.dump()
        );
    }

    /// Spine B `rtype_ll_assert_not_none` is void `debug_assert_not_none`
    /// (`jtransform.py rewrite_op_debug_assert_not_none` → `assert_not_none`).
    /// Fusion must count that leftover the same way as the Call form.
    #[test]
    fn kind_ctor_raise_fuses_through_void_assert_not_none() {
        let mut graph = FunctionGraph::new("truediv_void_assert");
        let entry = graph.startblock;
        let msg = graph
            .push_op_var(entry, OpKind::ConstStr(b"division by zero".to_vec()), true)
            .unwrap();
        let err = graph
            .push_op_var(
                entry,
                OpKind::Call {
                    target: CallTarget::function_path([
                        "pyre_interpreter",
                        "error",
                        "PyError",
                        "zero_division",
                    ]),
                    args: crate::model::call_args(vec![msg]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        graph.push_op_var(
            entry,
            OpKind::LoweredBlackholeOp {
                opname: "assert_not_none".into(),
                args: vec![err.clone().into()],
            },
            false,
        );
        crate::front::exc_from_raise::set_raise_from_instance(&mut graph, entry, err);

        crate::codewriter::error_carrier_edges::lower_error_carrier_edges(
            &mut graph,
            &carrier(),
            &|_| false,
        );

        let leafs = call_leafs(&graph);
        assert!(
            leafs
                .iter()
                .any(|leaf| leaf == "pyerror_zero_division_to_exc_object"),
            "void assert_not_none must not block fusion; leafs={leafs:?}\n{}",
            graph.dump()
        );
        assert!(
            !leafs
                .iter()
                .any(|leaf| leaf == "zero_division" || leaf == "pyerror_to_exc_object"),
            "raw ctor and materialiser must be fused away; leafs={leafs:?}\n{}",
            graph.dump()
        );
        assert_eq!(
            check_not_none_count(&graph),
            1,
            "one exc_from_raise check_not_none after void leftover fusion\n{}",
            graph.dump()
        );
    }

    /// Two-block Spine B leftover: void `assert_not_none` of the ctor lives
    /// in the predecessor (`rtype_ll_assert_not_none`). Fusion must drop
    /// that leftover so `set_raise_from_instance` emits the one remaining
    /// `exc_from_raise` `check_not_none`.
    #[test]
    fn two_block_kind_ctor_raise_drops_pred_void_assert_not_none() {
        let mut graph = FunctionGraph::new("truediv_two_block_void_assert");
        let entry = graph.startblock;
        let msg = graph
            .push_op_var(entry, OpKind::ConstStr(b"division by zero".to_vec()), true)
            .unwrap();
        let err = graph
            .push_op_var(
                entry,
                OpKind::Call {
                    target: CallTarget::function_path([
                        "pyre_interpreter",
                        "error",
                        "PyError",
                        "zero_division",
                    ]),
                    args: crate::model::call_args(vec![msg]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        graph.push_op_var(
            entry,
            OpKind::LoweredBlackholeOp {
                opname: "assert_not_none".into(),
                args: vec![err.clone().into()],
            },
            false,
        );
        let (succ, inputs) = graph.create_block_with_arg_vars(1);
        graph.set_goto(entry, succ, vec![err]);
        let exc = graph
            .push_op_var(
                succ,
                OpKind::Call {
                    target: CallTarget::function_path([
                        "pyre_interpreter",
                        "error",
                        "pyerror_to_exc_object",
                    ]),
                    args: crate::model::call_args(vec![inputs[0].clone()]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        crate::front::exc_from_raise::set_raise_from_instance(&mut graph, succ, exc);

        crate::front::result_exc::fuse_kind_ctor_raise(&mut graph);

        let leafs = call_leafs(&graph);
        assert!(
            leafs
                .iter()
                .any(|leaf| leaf == "pyerror_zero_division_to_exc_object"),
            "two-block void leftover must not block fusion; leafs={leafs:?}\n{}",
            graph.dump()
        );
        assert_eq!(
            check_not_none_count(&graph),
            1,
            "pred leftover of the ctor must drop; one check_not_none remains\n{}",
            graph.dump()
        );
    }
}
