//! The error carrier's exception edges after annotation.
//!
//! The front raises and catches the interpreter's error carrier
//! (`crate::ErrorCarrierSpec`) the way PyPy raises and catches
//! `OperationError`: `return Err(e)` becomes `raise e`, and a handler that
//! reads the error catches with the carrier class
//! ([`ExitCase::ErrorCarrier`]) and receives the carrier.  The annotator
//! and rtyper see that shape.
//!
//! Both raises and catches live in the `OperationError` carrier domain.
//! A raise of the carrier stays the carrier: `blackhole.py
//! _exit_frame_with_exception` and the residual cells carry that word.
//! Only an `except OperationError as e` catch needs a rewrite: the link
//! lands on a fresh block computing `e = from_exc_object(last_exc_value)`,
//! and the link becomes catch-all.  `PyError::from_exc_object` /
//! `pyerror_from_exc_object` is idempotent for a non-prebuilt carrier.
//!
//! A pipeline that names no carrier leaves the graph untouched.  So does a
//! carrier that is its own exception value (no `from_exc_object` declared),
//! apart from turning its exitcase into the catch-all.

use crate::flowspace::model::Variable;
use crate::model::{
    BlockId, CallTarget, ConcreteType, ExitCase, FunctionGraph, Link, LinkArg, OpKind, ValueType,
};

pub fn lower_error_carrier_edges(
    graph: &mut FunctionGraph,
    carrier: &crate::OwnedErrorCarrierSpec,
) {
    if carrier.carrier_path.is_empty() {
        return;
    }
    let from_exc_object = carrier.from_exc_object.as_ref().map(|(_, method)| {
        let owner = crate::front::mir::strip_crate_prefix(&carrier.carrier_path);
        crate::parse::CallPath::for_impl_method(&owner, method).segments
    });
    lower_carrier_catches(graph, from_exc_object.as_deref());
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

    /// `raise e` stays the carrier; `to_exc_object` is the handler landing.
    #[test]
    fn a_carrier_raise_stays_the_carrier() {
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
        lower_error_carrier_edges(&mut graph, &carrier());

        let block = &graph.blocks[entry.0];
        let names: Vec<_> = block
            .operations
            .iter()
            .map(|op| call_segments(op).map(|s| s.join("::")))
            .collect();
        assert!(
            !names.iter().any(|n| n
                .as_ref()
                .is_some_and(|s| s.contains("pyerror_to_exc_object"))),
            "a raise stays in the carrier domain: {names:?}"
        );
        let [_, LinkArg::Value(raised)] = block.exits[0].args.as_slice() else {
            panic!("raise link");
        };
        let asserted = block
            .operations
            .iter()
            .find_map(|op| match &op.kind {
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    args,
                    ..
                } if segments.last().map(String::as_str) == Some("ll_assert_not_none")
                    && args.first().and_then(LinkArg::as_variable) == Some(&e) =>
                {
                    op.result.clone()
                }
                _ => None,
            })
            .expect("exc_from_raise check_not_none of the carrier");
        assert_eq!(
            *raised, asserted,
            "exceptblock evalue is the original carrier"
        );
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
        lower_error_carrier_edges(&mut graph, &carrier());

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
        lower_error_carrier_edges(&mut graph, &carrier());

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
        lower_error_carrier_edges(&mut graph, &carrier());

        let link = &graph.blocks[entry.0].exits[1];
        assert!(link.catches_all_exceptions());
        assert!(
            matches!(link.last_exception, Some(LinkArg::Value(_))),
            "catch-all last_exception is a Variable (`case is Exception`)"
        );
        assert_eq!(link.target, handler);
        assert_eq!(graph.blocks.len(), nblocks);
    }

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
        lower_error_carrier_edges(&mut graph, &crate::OwnedErrorCarrierSpec::default());
        assert_eq!(format!("{graph:?}"), before);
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
