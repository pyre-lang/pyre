//! A `newlist_clear` `FixedObjectArray` passed through `as_slice` to a
//! `&[T]` callee is the array itself: identity, not a host-Vec copy.
//!
//! `descroperation.py get_and_call_function` `list(args_w)` is that
//! shape. A `Vec` of GC pointers would residualize `gcarray_from_pyobject_vec`
//! / `ll_vec_*_r` (`rrustvec.rs` RAW buffer).

use crate::common;

use common::{INTERPRETER_LLBC, load_llbc, lower_function};
use majit_charon_reader::Llbc;
use majit_translate::model::{
    CallTarget, FunctionGraph, LinkArg, OpKind, ValueType, cast_instance_root,
};

fn interpreter_llbc() -> &'static Llbc {
    load_llbc(INTERPRETER_LLBC)
}

fn call_leaf(target: &CallTarget) -> Option<&str> {
    match target {
        CallTarget::FunctionPath { segments, .. } => segments.last().map(String::as_str),
        _ => None,
    }
}

fn graph_calls_named(graph: &FunctionGraph, leaf: &str) -> bool {
    graph.blocks.iter().any(|block| {
        block.operations.iter().any(|op| match &op.kind {
            OpKind::Call { target, .. } => call_leaf(target) == Some(leaf),
            _ => false,
        })
    })
}

fn graph_calls_ll_vec_r(graph: &FunctionGraph) -> bool {
    graph.blocks.iter().any(|block| {
        block.operations.iter().any(|op| match &op.kind {
            OpKind::Call { target, .. } => call_leaf(target)
                .is_some_and(|leaf| leaf.starts_with("ll_vec_") && leaf.ends_with("_r")),
            _ => false,
        })
    })
}

fn is_alloc_leaf(leaf: &str) -> bool {
    matches!(
        leaf,
        "alloc_args_array"
            | "alloc_object_array_young_nonmoving_clear"
            | "alloc_frame_locals_array_clear"
    )
}

fn is_slice_identity_leaf(leaf: &str) -> bool {
    matches!(leaf, "as_slice" | "as_mut_slice")
}

fn is_pin_root_leaf(leaf: &str) -> bool {
    leaf == "pin_root"
}

fn value_arg_ids_in(args: &[LinkArg], ids: &std::collections::HashSet<u64>) -> bool {
    args.iter().any(|arg| match arg {
        LinkArg::Value(var) => ids.contains(&var.id()),
        _ => false,
    })
}

fn first_value_arg_in(args: &[LinkArg], ids: &std::collections::HashSet<u64>) -> bool {
    args.iter()
        .find_map(|arg| match arg {
            LinkArg::Value(var) => Some(ids.contains(&var.id())),
            _ => None,
        })
        .unwrap_or(false)
}

/// `FixedObjectArray` / `Result<*mut FixedObjectArray, _>` result types.
fn ty_is_fixed_array(ty: &ValueType) -> bool {
    matches!(ty, ValueType::Ref(Some(s)) if s.contains("FixedObjectArray"))
}

/// Native `as *mut FixedObjectArray` after `RootScope.get` / `pin_root`.
fn is_fixed_array_cast(kind: &OpKind) -> bool {
    if cast_instance_root(kind).is_some_and(|root| root.contains("FixedObjectArray")) {
        return true;
    }
    matches!(kind, OpKind::Call { result_ty, .. } if ty_is_fixed_array(result_ty))
}

fn graph_writes_object_ref_gcarray(graph: &FunctionGraph) -> bool {
    graph.blocks.iter().any(|block| {
        block.operations.iter().any(|op| match &op.kind {
            OpKind::ArrayWrite {
                array_type_id: Some(id),
                ..
            } => id == "majit::object_ref_gcarray",
            _ => false,
        })
    })
}

fn var_ids_of_alloc_and_aliases(graph: &FunctionGraph) -> std::collections::HashSet<u64> {
    let mut ids = std::collections::HashSet::new();
    for block in &graph.blocks {
        for op in &block.operations {
            let is_alloc = match &op.kind {
                OpKind::NewArrayClear { .. } => true,
                OpKind::Call { target, .. } => {
                    call_leaf(target).is_some_and(is_alloc_leaf) || is_fixed_array_cast(&op.kind)
                }
                _ => false,
            };
            if is_alloc {
                if let Some(result) = &op.result {
                    ids.insert(result.id());
                }
            }
        }
    }
    let mut grew = true;
    while grew {
        grew = false;
        for block in &graph.blocks {
            for op in &block.operations {
                let Some(result) = &op.result else {
                    continue;
                };
                if ids.contains(&result.id()) {
                    continue;
                }
                let alias = match &op.kind {
                    OpKind::FieldRead { base, field, .. } => {
                        ids.contains(&base.id()) && field.name != "__discriminant"
                    }
                    OpKind::Call { target, args, .. } => {
                        let leaf = call_leaf(target);
                        if leaf == Some("__cast_instance_intrinsic") {
                            first_value_arg_in(args, &ids)
                        } else if leaf.is_some_and(is_pin_root_leaf) {
                            value_arg_ids_in(args, &ids)
                        } else if leaf
                            .is_some_and(|l| is_slice_identity_leaf(l) || is_alloc_leaf(l))
                        {
                            value_arg_ids_in(args, &ids)
                        } else {
                            false
                        }
                    }
                    _ => false,
                };
                if alias {
                    ids.insert(result.id());
                    grew = true;
                }
            }
            for link in &block.exits {
                let Some(target) = graph.blocks.iter().find(|b| b.id == link.target) else {
                    continue;
                };
                for (arg, input) in link.args.iter().zip(target.inputargs.iter()) {
                    let LinkArg::Value(var) = arg else {
                        continue;
                    };
                    if ids.contains(&var.id()) && ids.insert(input.id()) {
                        grew = true;
                    }
                }
            }
        }
    }
    ids
}

fn callee_arg_is_alloc(graph: &FunctionGraph, callee: &str) -> bool {
    let ids = var_ids_of_alloc_and_aliases(graph);
    if ids.is_empty() {
        return false;
    }
    graph.blocks.iter().any(|block| {
        block.operations.iter().any(|op| {
            let OpKind::Call { target, args, .. } = &op.kind else {
                return false;
            };
            if call_leaf(target) != Some(callee) {
                return false;
            }
            args.iter().any(|arg| match arg {
                LinkArg::Value(var) => ids.contains(&var.id()),
                _ => false,
            })
        })
    })
}

fn assert_cleared_array_to_callee(graph: &FunctionGraph, callee: &str, path: &str) {
    assert!(
        !graph_calls_named(graph, "gcarray_from_pyobject_vec"),
        "{path} must not residualize gcarray_from_pyobject_vec\n{}",
        graph.dump()
    );
    assert!(
        !graph_calls_ll_vec_r(graph),
        "{path} must not call an ll_vec_*_r leaf\n{}",
        graph.dump()
    );
    let ids = var_ids_of_alloc_and_aliases(graph);
    assert!(
        !ids.is_empty(),
        "{path} allocates a cleared fixed list\n{}",
        graph.dump()
    );
    assert!(
        graph_writes_object_ref_gcarray(graph),
        "{path} fills the array with setarrayitem_gc\n{}",
        graph.dump()
    );
    assert!(
        callee_arg_is_alloc(graph, callee),
        "{callee} must take the allocated array, not a copy\n{}",
        graph.dump()
    );
}

/// `get_and_call_function_slow` n>4 builds `list(args_w)` as a
/// `newlist_clear` array and passes `(*arr).as_slice()` to
/// `call_function_impl_result`. That slice is identity on the GcArray.
#[test]
fn slow_call_args_are_the_cleared_array() {
    let llbc = interpreter_llbc();
    let graph = lower_function(llbc, "get_and_call_function_slow")
        .unwrap_or_else(|e| panic!("lower get_and_call_function_slow: {e:?}"));
    assert_cleared_array_to_callee(&graph, "call_function_impl_result", "n>4 args");
}

/// Fast-path `get_and_call_function` n>4 is the same list, handed to
/// `funccall_result`.
#[test]
fn fast_call_args_are_the_cleared_array() {
    let llbc = interpreter_llbc();
    let graph = lower_function(llbc, "get_and_call_function")
        .unwrap_or_else(|e| panic!("lower get_and_call_function: {e:?}"));
    assert_cleared_array_to_callee(&graph, "funccall_result", "n>4 args");
}

/// `passthrough_args1_funcrun_obj` rebuilds `args_w` as the array and
/// passes it to `builtin_code_call`.
#[test]
fn passthrough_args_are_the_cleared_array() {
    let llbc = interpreter_llbc();
    let graph = lower_function(llbc, "passthrough_args1_funcrun_obj")
        .unwrap_or_else(|e| panic!("lower passthrough_args1_funcrun_obj: {e:?}"));
    assert_cleared_array_to_callee(&graph, "builtin_code_call", "PASSTHROUGHARGS1");
}
