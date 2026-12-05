//! `type_name_of` is `to_string` of a string-family value
//! (`rstr.py AbstractStringRepr.ll_str` identity), so the result is
//! `Ptr(STR)` even though the rust signature is `String`.
//! `getitem_slot`'s `format!("'{}' object is not subscriptable", …)`
//! collapses via `str(value)` then `add` of rstr `STR` pieces; leftover
//! `str` of that Call is identity, not `jit_ll_str_from_rust_string`.
//! A `-> String` body that is not that identity (e.g. `repr_addr`) keeps
//! the rust-heap header and must not paint as `Str`.
use crate::common;

use common::{INTERPRETER_LLBC, load_llbc, lower_named_with_static_addrs};
use majit_translate::model::{CallTarget, LinkArg, OpKind, ValueType};
use majit_translate::{ErrorCarrierSpec, HostStaticAddrs};
use std::collections::HashSet;

fn addrs() -> HostStaticAddrs<'static> {
    HostStaticAddrs {
        error_carrier: ErrorCarrierSpec {
            carrier_path: "pyre_interpreter::error::PyError",
            carrier_class: "",
            carrier_wrappers: &[],
            to_exc_object: Some(&["pyre_interpreter", "error", "pyerror_to_exc_object"]),
            from_exc_object: Some(("PyError", "from_exc_object")),
        },
        ..Default::default()
    }
}

fn lower(name: &str) -> majit_translate::model::FunctionGraph {
    let llbc = load_llbc(INTERPRETER_LLBC);
    lower_named_with_static_addrs(llbc, name, addrs())
        .unwrap_or_else(|e| panic!("lower {name}: {e:?}"))
}

fn names_from_rust_string(graph: &majit_translate::model::FunctionGraph) -> bool {
    graph.blocks.iter().any(|block| {
        block.operations.iter().any(|op| match &op.kind {
            OpKind::ConstFnAddr { path, .. } => path.contains("from_rust_string"),
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } => segments.last().map(String::as_str) == Some("jit_ll_str_from_rust_string"),
            _ => false,
        })
    })
}

fn jtransform(
    graph: &majit_translate::model::FunctionGraph,
) -> majit_translate::model::FunctionGraph {
    majit_translate::jtransform::transform_graph(
        graph,
        &majit_translate::jtransform::GraphTransformConfig::default(),
    )
    .graph
}

#[test]
fn type_name_of_ll_str_identity_is_rstr() {
    let graph = lower("pyre_interpreter::error::type_name_of");
    assert!(
        graph.return_is_str,
        "to_string of type_name_str is AbstractStringRepr.ll_str: return_is_str={}",
        graph.return_is_str
    );
}

#[test]
fn object_functionstr_type_name_ll_str_identity_is_rstr() {
    let graph = lower("pyre_interpreter::baseobjspace::object_functionstr_type_name");
    assert!(
        graph.return_is_str,
        "to_string of w_type_get_name is AbstractStringRepr.ll_str: return_is_str={}",
        graph.return_is_str
    );
}

#[test]
fn repr_addr_returns_instance_string_not_rstr() {
    let graph = lower("pyre_interpreter::display::repr_addr");
    assert!(
        !graph.return_is_str,
        "String::with_capacity body is not Ptr(STR): return_is_str={}",
        graph.return_is_str
    );
    assert_eq!(graph.return_class_root.as_deref(), Some("string::String"));
}

#[test]
fn repr_gc_addr_does_not_paint_repr_addr_as_str() {
    let graph = lower("pyre_interpreter::display::repr_gc_addr");
    let mut tys = Vec::new();
    for block in &graph.blocks {
        for op in &block.operations {
            if let OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                result_ty,
                ..
            } = &op.kind
                && segments.last().map(String::as_str) == Some("repr_addr")
            {
                tys.push(result_ty.clone());
            }
        }
    }
    assert!(
        !tys.is_empty() && tys.iter().all(|ty| !matches!(ty, ValueType::Str)),
        "repr_addr must not paint as Str: {tys:?}"
    );
}

#[test]
fn getitem_slot_does_not_concat_rust_string_as_rstr() {
    let graph = lower("pyre_interpreter::baseobjspace::getitem_slot");
    let mut type_name_tys = Vec::new();
    let mut type_name_ids = Vec::new();
    let mut raw_string_adds = 0usize;
    let mut str_adds = 0usize;
    let mut format_calls = 0usize;
    let mut unary_str = 0usize;
    for block in &graph.blocks {
        for op in &block.operations {
            if let OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                result_ty,
                ..
            } = &op.kind
            {
                let leaf = segments.last().map(String::as_str).unwrap_or("");
                if leaf == "type_name_of" {
                    type_name_tys.push(result_ty.clone());
                    if let Some(r) = &op.result {
                        type_name_ids.push(r.id());
                    }
                }
            }
        }
    }
    for block in &graph.blocks {
        for op in &block.operations {
            match &op.kind {
                OpKind::UnaryOp { op: uop, .. } if uop == "str" => {
                    unary_str += 1;
                }
                OpKind::BinOp {
                    op: bin,
                    lhs,
                    rhs,
                    result_ty,
                } if bin == "add" => {
                    if matches!(result_ty, ValueType::Ref(_) | ValueType::Str) {
                        str_adds += 1;
                    }
                    if type_name_ids
                        .iter()
                        .any(|id| lhs.id() == *id || rhs.id() == *id)
                    {
                        raw_string_adds += 1;
                    }
                }
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                } => {
                    let leaf = segments.last().map(String::as_str).unwrap_or("");
                    if segments.iter().any(|s| s == "fmt") && leaf == "format" {
                        format_calls += 1;
                    }
                }
                _ => {}
            }
        }
    }
    assert!(
        !type_name_tys.is_empty() && type_name_tys.iter().all(|ty| matches!(ty, ValueType::Str)),
        "type_name_of yields Ptr(STR): {type_name_tys:?}"
    );
    assert_eq!(
        raw_string_adds, 0,
        "ll_strconcat must not consume a type_name_of String header"
    );
    assert_eq!(
        format_calls, 0,
        "format! with a string-family interpolant must collapse; leftover format={format_calls}"
    );
    assert!(
        str_adds > 0,
        "collapse must emit add of rstr STR pieces: str_adds={str_adds}"
    );

    // Front-end collapse still emits `UnaryOp str` (`Repr.rtype_str`);
    // the operand is already `Ptr(STR)`, so jtransform identity-folds it
    // (`AbstractStringRepr.ll_str`).
    let aliases = ssa_aliases_of(&graph, &type_name_ids);
    let mut str_of_type_name = 0usize;
    for block in &graph.blocks {
        for op in &block.operations {
            match &op.kind {
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                } if segments.last().map(String::as_str) == Some("jit_ll_str_from_rust_string") => {
                    panic!(
                        "front-end must emit UnaryOp str; jtransform names the host helper, \
                         got FunctionPath {segments:?}"
                    );
                }
                OpKind::UnaryOp {
                    op: uop, operand, ..
                } if uop == "str" && aliases.contains(&operand.id()) => {
                    str_of_type_name += 1;
                }
                _ => {}
            }
        }
    }
    assert!(
        str_of_type_name > 0 && unary_str > 0,
        "collapse must emit str of type_name_of: \
         str_of_type_name={str_of_type_name} unary_str={unary_str}"
    );
    let transformed = jtransform(&graph);
    assert!(
        !names_from_rust_string(&transformed),
        "already-STR type_name_of must not residualize jit_ll_str_from_rust_string"
    );
}

#[test]
fn binop_type_error_leftover_str_is_identity_ll_str() {
    let graph = lower("pyre_interpreter::objspace::descroperation::binop_type_error");
    let mut name_tys = Vec::new();
    for block in &graph.blocks {
        for op in &block.operations {
            if let OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                result_ty,
                ..
            } = &op.kind
                && segments.last().map(String::as_str) == Some("object_functionstr_type_name")
            {
                name_tys.push(result_ty.clone());
            }
        }
    }
    assert!(
        !name_tys.is_empty() && name_tys.iter().all(|ty| matches!(ty, ValueType::Str)),
        "object_functionstr_type_name yields Ptr(STR): {name_tys:?}"
    );
    let transformed = jtransform(&graph);
    assert!(
        !names_from_rust_string(&transformed),
        "binop_type_error leftover str of object_functionstr_type_name is identity ll_str"
    );
}

/// SSA aliases of `seeds`: `__cast_instance_intrinsic` results and block
/// inputargs forwarded from those ids.
fn ssa_aliases_of(graph: &majit_translate::model::FunctionGraph, seeds: &[u64]) -> HashSet<u64> {
    let mut ids: HashSet<u64> = seeds.iter().copied().collect();
    let mut changed = true;
    while changed {
        changed = false;
        for block in &graph.blocks {
            for op in &block.operations {
                if let OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    args,
                    ..
                } = &op.kind
                    && segments.iter().any(|s| s == "__cast_instance_intrinsic")
                    && let Some(r) = &op.result
                    && args.iter().any(|a| match a {
                        LinkArg::Value(v) => ids.contains(&v.id()),
                        _ => false,
                    })
                    && ids.insert(r.id())
                {
                    changed = true;
                }
            }
            for link in &block.exits {
                for (i, a) in link.args.iter().enumerate() {
                    if let LinkArg::Value(v) = a
                        && ids.contains(&v.id())
                        && let Some(target) = graph.blocks.iter().find(|b| b.id == link.target)
                        && let Some(inp) = target.inputargs.get(i)
                        && ids.insert(inp.id())
                    {
                        changed = true;
                    }
                }
            }
        }
    }
    ids
}
