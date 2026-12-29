//! `Arguments::new` takes `*mut FixedObjectArray` list fields.
//! Overlay joins must stay Signed; `copy_object_slice` is not part of `new`.

use crate::common;

use common::{interpreter_llbc, with_shared_lowering};
use majit_charon_reader::Llbc;
use majit_translate::front::mir::{LowerContext, lower_fun_decl_with_static_addrs};
use majit_translate::model::{ConcreteType, FunctionGraph, LinkArg, OpKind};
use majit_translate::{ErrorCarrierSpec, HostStaticAddrs};

fn lower_arguments_method(llbc: &Llbc, context: &LowerContext<'_>, method: &str) -> FunctionGraph {
    let suffix = format!("::{method}");
    let fd = llbc
        .iter_local_fns()
        .find(|fd| {
            let p = fd.item_meta.name_path_str();
            p.contains("argument") && p.ends_with(&suffix)
        })
        .unwrap_or_else(|| panic!("Arguments::{method} present in the shipped LLBC"));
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
        .unwrap_or_else(|e| panic!("lower Arguments::{method}: {e:?}"))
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
        let graph = lower_arguments_method(llbc, context, "new");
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
        // `_combine_wrapped` is looked inside, so an `Option` formal stays one
        // value; the tag+payload split belongs to `dont_look_inside` callees
        // (`receiver_mismatch_call_arity_matches_split_formals`).
        let combine = lower_arguments_method(llbc, context, "_combine_wrapped");
        let formals = startblock_input_count(&combine);
        assert_eq!(
            call_arg_counts(&graph, "_combine_wrapped"),
            [formals],
            "Arguments::new calls _combine_wrapped once with one word per formal\n{}",
            combine.dump()
        );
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
        // argument.py `Arguments.__init__`: `self.arguments_w = args_w`
        // (and the keywords lists). `Arguments::new` takes the
        // fixed-size arrays and hands the pointers to `from_lists`;
        // it does not call `copy_object_slice`.
        assert!(
            copy_calls.is_empty(),
            "Arguments::new assigns the list pointers and does not call copy_object_slice; \
             argument.py Arguments.__init__: {copy_calls:?}"
        );
        // `from_lists` takes the three lists and `methodcall`; its stores
        // are checked in `arguments_gc_list_field`.
        assert_eq!(
            call_arg_counts(&graph, "from_lists"),
            [4],
            "Arguments::new hands its lists to from_lists once\n{}",
            graph.dump()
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

/// `rlist.py` `ll_concat` is one `ll_newlist` and one `ll_arraycopy` per
/// list, with no oopspec of its own: the graph names those two operations and
/// no root-stack helper. `ll_copy` is the same with one list.
/// `Arguments.prepend` is the concatenation of `[w_firstarg]` and
/// `self.arguments_w`.
#[test]
fn argument_list_concat_is_an_allocation_and_two_copies() {
    let llbc = interpreter_llbc();
    with_shared_lowering(llbc, |context| {
        let concat = lower_arguments_method(llbc, context, "concat_arrays");
        assert_defined_link_args(&concat);
        assert_eq!(
            call_arg_counts(&concat, "new_args_list"),
            [1],
            "concat_arrays allocates one list\n{}",
            concat.dump()
        );
        assert_eq!(
            call_arg_counts(&concat, "ll_arraycopy_fixed_array"),
            [5, 5],
            "concat_arrays copies each source list once\n{}",
            concat.dump()
        );
        assert_no_root_stack_calls(&concat, "concat_arrays");
        let copy = lower_arguments_method(llbc, context, "copy_array");
        assert_defined_link_args(&copy);
        assert_eq!(
            call_arg_counts(&copy, "new_args_list"),
            [1],
            "copy_array allocates one list\n{}",
            copy.dump()
        );
        assert_eq!(
            call_arg_counts(&copy, "ll_arraycopy_fixed_array"),
            [5],
            "copy_array copies the list once\n{}",
            copy.dump()
        );
        assert_no_root_stack_calls(&copy, "copy_array");
        let prepend = lower_arguments_method(llbc, context, "prepend");
        assert_defined_link_args(&prepend);
        assert_eq!(
            call_arg_counts(&prepend, "concat_arrays").len(),
            1,
            "prepend is one concatenation\n{}",
            prepend.dump()
        );
        assert_no_root_stack_calls(&prepend, "prepend");
    });
}

fn assert_no_root_stack_calls(graph: &FunctionGraph, function: &str) {
    for leaf in ["publish_roots", "normalize_roots", "shadow_stack_get"] {
        assert!(
            call_arg_counts(graph, leaf).is_empty(),
            "{function} must not call {leaf}\n{}",
            graph.dump()
        );
    }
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
