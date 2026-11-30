//! `Arguments::new` after Option::map(fn item) of `copy_object_slice`.
//!
//! Overlay `Option<Vec<PyObjectRef>>` dest is the header word (Signed / 0).
//! A join phi left as GcRef would make flatten emit `ref_copy` from an
//! arm that only wrote int 0 — walker `read_ref_reg` uninitialized.

use crate::common;

use common::{interpreter_llbc, with_shared_lowering};
use majit_charon_reader::Llbc;
use majit_translate::front::mir::{LowerContext, lower_fun_decl_with_static_addrs};
use majit_translate::model::{ConcreteType, FunctionGraph, LinkArg, OpKind};
use majit_translate::{ErrorCarrierSpec, HostStaticAddrs};

fn lower_arguments_new(llbc: &Llbc, context: &LowerContext<'_>) -> FunctionGraph {
    let fd = llbc
        .iter_local_fns()
        .find(|fd| {
            let p = fd.item_meta.name_path_str();
            p.contains("argument") && p.ends_with("::new") && !p.contains("new_unchecked")
        })
        .unwrap_or_else(|| panic!("Arguments::new present in the shipped LLBC"));
    let static_addrs = HostStaticAddrs {
        error_carrier: ErrorCarrierSpec {
            carrier_path: "pyre_interpreter::error::PyError",
            carrier_class: "",
            carrier_wrappers: &[],
            to_exc_object: Some(&["pyre_interpreter", "error", "pyerror_to_exc_object"]),
            from_exc_object: Some(("PyError", "from_exc_object")),
        },
        ..Default::default()
    };
    lower_fun_decl_with_static_addrs(context, fd, static_addrs)
        .unwrap_or_else(|e| panic!("lower Arguments::new: {e:?}"))
}

fn assert_defined_link_args(graph: &FunctionGraph) {
    let mut defined = std::collections::HashSet::new();
    for block in &graph.blocks {
        for input in &block.inputargs {
            defined.insert(input.id());
        }
        for op in &block.operations {
            if let Some(result) = &op.result {
                defined.insert(result.id());
            }
        }
    }
    for (bi, block) in graph.blocks.iter().enumerate() {
        if matches!(
            block.exitswitch,
            Some(majit_translate::model::ExitSwitch::LastException)
        ) {
            continue;
        }
        for (ei, link) in block.exits.iter().enumerate() {
            for (ai, arg) in link.args.iter().enumerate() {
                let LinkArg::Value(var) = arg else {
                    continue;
                };
                assert!(
                    defined.contains(&var.id()),
                    "undefined link arg block {bi} exit {ei} slot {ai}: {var:?}\n{}",
                    graph.dump()
                );
            }
        }
    }
}

/// Signed predecessors must not join a GcRef phi: that is the uninit-ref
/// register (`flatten.py` `insert_renamings` copies within one kind).
fn assert_signed_joins_stay_signed(graph: &FunctionGraph) {
    for block in &graph.blocks {
        for link in &block.exits {
            let Some(target) = graph.blocks.iter().find(|b| b.id == link.target) else {
                continue;
            };
            for (arg, input) in link.args.iter().zip(target.inputargs.iter()) {
                let Some(var) = arg.as_variable() else {
                    continue;
                };
                if FunctionGraph::concretetype_of(var) != ConcreteType::Signed {
                    continue;
                }
                let in_ty = FunctionGraph::concretetype_of(input);
                assert_ne!(
                    in_ty,
                    ConcreteType::GcRef,
                    "Signed overlay joined a GcRef phi {} <- {}\n{}",
                    input.name(),
                    var.name(),
                    graph.dump()
                );
            }
        }
    }
}

#[test]
fn arguments_new_option_vec_map_join_is_signed() {
    let llbc = interpreter_llbc();
    with_shared_lowering(llbc, |context| {
        let graph = lower_arguments_new(llbc, context);
        assert!(
            graph.blocks.iter().flat_map(|b| &b.operations).all(|op| {
                !matches!(
                    &op.kind,
                    OpKind::Call {
                        target,
                        ..
                    } if target.path_segments().is_some_and(|s| s.last().copied() == Some("map"))
                )
            }),
            "Option::map(fn item) must rewrite; dump={}",
            graph.dump()
        );
        assert_defined_link_args(&graph);
        assert_signed_joins_stay_signed(&graph);
        let combine_calls: Vec<_> = graph
            .blocks
            .iter()
            .flat_map(|b| &b.operations)
            .filter_map(|op| match &op.kind {
                OpKind::Call { target, args, .. }
                    if target
                        .path_segments()
                        .is_some_and(|s| s.last().copied() == Some("_combine_wrapped")) =>
                {
                    Some((format!("{target:?}"), args.len()))
                }
                _ => None,
            })
            .collect();
        let combine_args = combine_calls.first().map(|(_, n)| *n);
        if let Some(n) = combine_args {
            assert!(
                n >= 6,
                "residual tagged Option<*mut T> formals are two words; got {n} calls={combine_calls:?}"
            );
        }
        let copy_calls: Vec<_> = graph
            .blocks
            .iter()
            .flat_map(|b| &b.operations)
            .filter_map(|op| match &op.kind {
                OpKind::Call { target, args, .. }
                    if target
                        .path_segments()
                        .is_some_and(|s| s.last().copied() == Some("copy_object_slice")) =>
                {
                    Some((
                        target.resolved_path().map(|p| p.segments.join("::")),
                        args.len(),
                    ))
                }
                _ => None,
            })
            .collect();
        assert!(
            !copy_calls.is_empty(),
            "Arguments::new calls copy_object_slice after map rewrite"
        );
        assert!(
            copy_calls.iter().all(|(resolved, _)| resolved.is_some()),
            "fn-item Call stamps FunDecl identity; got {copy_calls:?}"
        );
    });
}

fn startblock_input_count(graph: &FunctionGraph) -> usize {
    graph
        .blocks
        .first()
        .map(|block| {
            block
                .operations
                .iter()
                .filter(|op| matches!(op.kind, OpKind::Input { .. }))
                .count()
        })
        .unwrap_or(0)
}

fn call_arg_counts(graph: &FunctionGraph, leaf: &str) -> Vec<usize> {
    graph
        .blocks
        .iter()
        .flat_map(|b| &b.operations)
        .filter_map(|op| match &op.kind {
            OpKind::Call { target, args, .. }
                if target
                    .path_segments()
                    .is_some_and(|s| s.last().copied() == Some(leaf)) =>
            {
                Some(args.len())
            }
            _ => None,
        })
        .collect()
}

/// L3: a `dont_look_inside` callee with a tagged `Option<*mut T>` formal
/// is two startblock words. CALL sites (same crate) must splice the tag
/// so `getcalldescr` sees matching `FUNC.ARGS`.
#[test]
fn receiver_mismatch_call_arity_matches_split_formals() {
    let llbc = interpreter_llbc();
    with_shared_lowering(llbc, |context| {
        let static_addrs = HostStaticAddrs {
            error_carrier: ErrorCarrierSpec {
                carrier_path: "pyre_interpreter::error::PyError",
                carrier_class: "",
                carrier_wrappers: &[],
                to_exc_object: Some(&["pyre_interpreter", "error", "pyerror_to_exc_object"]),
                from_exc_object: Some(("PyError", "from_exc_object")),
            },
            ..Default::default()
        };
        let callee = llbc
            .iter_local_fns()
            .find(|fd| {
                fd.item_meta
                    .name_path_str()
                    .ends_with("::receiver_mismatch")
            })
            .expect("receiver_mismatch in interpreter LLBC");
        let callee_graph = lower_fun_decl_with_static_addrs(context, callee, static_addrs.clone())
            .unwrap_or_else(|e| panic!("lower receiver_mismatch: {e:?}"));
        let expected = startblock_input_count(&callee_graph);
        assert!(
            expected >= 4,
            "tagged Option formal is tag+payload; inputs={expected}\n{}",
            callee_graph.dump()
        );
        let caller = llbc
            .iter_local_fns()
            .find(|fd| fd.item_meta.name_path_str().contains("__fastfunc_getvalue"))
            .expect("__fastfunc_getvalue in interpreter LLBC");
        let caller_graph = lower_fun_decl_with_static_addrs(context, caller, static_addrs)
            .unwrap_or_else(|e| panic!("lower __fastfunc_getvalue: {e:?}"));
        let counts = call_arg_counts(&caller_graph, "receiver_mismatch");
        assert!(
            !counts.is_empty(),
            "__fastfunc_getvalue must call receiver_mismatch\n{}",
            caller_graph.dump()
        );
        assert!(
            counts.iter().all(|n| *n == expected),
            "CALL arity {counts:?} must match callee inputs {expected}\n{}",
            caller_graph.dump()
        );
    });
}

/// L2: `copy_object_slice` body is `Vec::with_capacity` + indexed `push`.
/// The walker looks inside when this graph is a candidate (`call.py`
/// `look_inside_graph`). A counted append loop without `unroll_safe` is
/// declined; the residual CALL then has no adapter (private, slice ABI).
#[test]
fn copy_object_slice_body_is_newempty_extend() {
    let llbc = interpreter_llbc();
    with_shared_lowering(llbc, |context| {
        let fd = llbc
            .iter_local_fns()
            .find(|fd| {
                fd.item_meta
                    .name_path_str()
                    .ends_with("::copy_object_slice")
            })
            .unwrap_or_else(|| panic!("copy_object_slice present in the shipped LLBC"));
        let static_addrs = HostStaticAddrs {
            error_carrier: ErrorCarrierSpec {
                carrier_path: "pyre_interpreter::error::PyError",
                carrier_class: "",
                carrier_wrappers: &[],
                to_exc_object: Some(&["pyre_interpreter", "error", "pyerror_to_exc_object"]),
                from_exc_object: Some(("PyError", "from_exc_object")),
            },
            ..Default::default()
        };
        let graph = lower_fun_decl_with_static_addrs(context, fd, static_addrs)
            .unwrap_or_else(|e| panic!("lower copy_object_slice: {e:?}"));
        let names: Vec<String> = graph
            .blocks
            .iter()
            .flat_map(|b| &b.operations)
            .filter_map(|op| match &op.kind {
                OpKind::Call { target, .. } => target
                    .path_segments()
                    .and_then(|s| s.last().map(|leaf| leaf.to_string())),
                _ => None,
            })
            .collect();
        assert!(
            names.iter().any(|n| n.contains("ll_vec_newemptylist_r")),
            "copy loop is ll_copy via NewEmpty; names={names:?} unroll_safe={} hints={:?}\n{}",
            graph.func.unroll_safe,
            graph.hints,
            graph.dump()
        );
        assert!(
            names.iter().any(|n| n.contains("ll_vec_extend_r")),
            "copy loop is ll_extend of the GcArray; names={names:?}\n{}",
            graph.dump()
        );
        assert!(
            names
                .iter()
                .all(|n| n != "__majit_range" && n != "__iter_next"),
            "copy loop must be loop-free; names={names:?}\n{}",
            graph.dump()
        );
        assert!(
            names
                .iter()
                .all(|n| !n.contains("append") && !n.contains("newlist_hint")),
            "counted append must fold; names={names:?}\n{}",
            graph.dump()
        );
    });
}
