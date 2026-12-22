//! `type_name_of` is `to_string` of a string-family value
//! (`rstr.py AbstractStringRepr.ll_str` identity), so the result is
//! `Ptr(STR)` even though the rust signature is `String`.
//! `getitem_slot`'s `format!("'{}' object is not subscriptable", …)`
//! collapses via `str(value)` then `add` of rstr `STR` pieces; leftover
//! `str` of that Call is identity, not `jit_ll_str_from_rust_string`.
use crate::common;

use common::{INTERPRETER_LLBC, load_llbc, lower_named_with_static_addrs};
use majit_translate::codewriter::jtransform::{GraphTransformConfig, Transformer};
use majit_translate::model::{CallTarget, LinkArg, OpKind, ValueType};
use majit_translate::translator::rtyper::lltypesystem::rstr::STRPTR;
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
        type_name_tys.iter().all(|ty| matches!(ty, ValueType::Str)),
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

    // Follow SSA through `__cast_instance_intrinsic` and block inputargs so
    // `str()` of the type-name `STR` sits between `type_name_of` and `add`.
    // The front end emits `UnaryOp str` (`Repr.rtype_str`); jtransform
    // folds that op as `AbstractStringRepr.ll_str` identity.
    let aliases = ssa_aliases_of(&graph, &type_name_ids);
    let mut conversion_results = Vec::new();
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
                    if let Some(r) = &op.result {
                        assert_ne!(
                            r.id(),
                            operand.id(),
                            "str() of a rust-heap String must allocate a new STR, \
                             not alias the String header"
                        );
                        conversion_results.push(r.id());
                    }
                }
                _ => {}
            }
        }
    }
    let mut add_uses_converted = 0usize;
    for block in &graph.blocks {
        for op in &block.operations {
            if let OpKind::BinOp {
                op: bin, lhs, rhs, ..
            } = &op.kind
                && bin == "add"
                && conversion_results
                    .iter()
                    .any(|id| lhs.id() == *id || rhs.id() == *id)
            {
                add_uses_converted += 1;
            }
        }
    }
    assert!(
        !conversion_results.is_empty() && add_uses_converted > 0,
        "str() of type_name_of must sit between the call and add: \
         conversions={} add_uses_converted={add_uses_converted} unary_str={unary_str}",
        conversion_results.len()
    );
}

/// The crash graph: leftover `str` of `type_name_of` was
/// `jit_ll_str_from_rust_string` over a `Ptr(STR)` typed `Ref("String")`.
/// After the Call result is `Str`, `operand_is_rstr_str` identity fires.
#[test]
fn getitem_slot_str_of_type_name_of_is_ll_str_identity() {
    let graph = lower("pyre_interpreter::baseobjspace::getitem_slot");
    let type_name_ids: Vec<u64> = graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter_map(|op| match &op.kind {
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } if segments.last().map(String::as_str) == Some("type_name_of") => {
                op.result.as_ref().map(|r| r.id())
            }
            _ => None,
        })
        .collect();
    assert!(!type_name_ids.is_empty(), "getitem_slot calls type_name_of");
    let aliases = ssa_aliases_of(&graph, &type_name_ids);
    let transformed = Transformer::new(&GraphTransformConfig::default()).transform(&graph);
    let mut copy_of_type_name = 0usize;
    for block in &transformed.graph.blocks {
        for (i, op) in block.operations.iter().enumerate() {
            let OpKind::ConstFnAddr { path, .. } = &op.kind else {
                continue;
            };
            if path != "jit_ll_str_from_rust_string" {
                continue;
            }
            let Some(call) = block.operations.get(i + 1) else {
                continue;
            };
            let OpKind::CallResidual { args_r, .. } = &call.kind else {
                continue;
            };
            if args_r.iter().any(|v| aliases.contains(&v.id())) {
                copy_of_type_name += 1;
            }
        }
    }
    assert_eq!(
        copy_of_type_name, 0,
        "str(type_name_of) is AbstractStringRepr.ll_str identity, not a rust-heap copy"
    );
}

/// A shared borrow of an owned `String` passed to an `&str` formal is the
/// semantic rstr value (`signature.py annotationoftype(str)`), not the owned
/// Rust header. `rstr.py StringRepr` chooses `Ptr(STR)` during rtyping.
#[test]
fn string_borrow_call_argument_is_rstr() {
    let graph = lower("pyre_interpreter::pyframe::<Impl>::locals2fast");
    let str_results: Vec<_> = graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter_map(|op| match (&op.result, &op.kind) {
            (
                Some(result),
                OpKind::UnaryOp {
                    op,
                    result_ty: ValueType::Str,
                    ..
                },
            ) if op == "str" => Some(result.id()),
            _ => None,
        })
        .collect();
    let str_aliases = ssa_aliases_of(&graph, &str_results);
    let mut arguments = Vec::new();
    for block in &graph.blocks {
        for op in &block.operations {
            if let OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                args,
                ..
            } = &op.kind
                && segments.last().map(String::as_str) == Some("finditem_str_object")
                && let Some(LinkArg::Value(name)) = args.get(1)
            {
                arguments.push(name.clone());
            }
        }
    }
    assert_eq!(arguments.len(), 2, "{}", graph.dump());
    for argument in arguments {
        assert_eq!(argument.concretetype().as_ref(), Some(&*STRPTR));
        assert!(
            str_aliases.contains(&argument.id()),
            "owned String borrow must cross the existing UnaryOp str boundary: {}",
            graph.dump()
        );
    }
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
