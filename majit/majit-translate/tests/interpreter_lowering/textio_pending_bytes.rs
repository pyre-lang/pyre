//! `W_TextIOWrapper` must not residualize `Option::is_none`, `is_some` or
//! `as_mut` of `pending_bytes`.
//!
//! The receiver `pending_bytes: Option<Vec<Vec<u8>>>` is the cap-niched
//! Vec header (`tyref_is_niche_option` is false;
//! `vec_layout::option_none_cap_niche`). The predicates lower as a
//! registered tag read and `as_mut` as a tagged diamond;
//! `finish_gc_header_views` rewrites the tag to `getattr` + `is None`
//! (`rnone.py` `rtype_is_None`), which jtransform compares on `cap`.

use crate::common;

use common::{interpreter_llbc, with_shared_lowering};
use majit_charon_reader::Llbc;
use majit_translate::front::mir::{LowerContext, lower_fun_decl_with_static_addrs};
use majit_translate::model::{CallTarget, FunctionGraph, OpKind, VecFieldPart};
use majit_translate::{ErrorCarrierSpec, HostStaticAddrs};

fn interpreter_static_addrs() -> HostStaticAddrs<'static> {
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

fn lower_textio_leaf(llbc: &Llbc, context: &LowerContext<'_>, leaf: &str) -> FunctionGraph {
    let suffix = format!("::{leaf}");
    let mut candidates: Vec<_> = llbc
        .iter_local_fns()
        .filter(|fd| {
            let path = fd.item_meta.name_path_str();
            path.contains("interp_textio") && path.ends_with(&suffix)
        })
        .collect();
    let wrapper: Vec<_> = candidates
        .iter()
        .copied()
        .filter(|fd| fd.item_meta.name_path_str().contains("W_TextIOWrapper"))
        .collect();
    if wrapper.len() == 1 {
        candidates = wrapper;
    }
    assert_eq!(
        candidates.len(),
        1,
        "expected one W_TextIOWrapper {leaf} FunDecl, got {}: {:?}",
        candidates.len(),
        candidates
            .iter()
            .map(|fd| fd.item_meta.name_path_str())
            .collect::<Vec<_>>()
    );
    let fd = candidates[0];
    lower_fun_decl_with_static_addrs(context, fd, interpreter_static_addrs())
        .unwrap_or_else(|e| panic!("lower W_TextIOWrapper::{leaf}: {e:?}"))
}

fn option_call_paths(graph: &FunctionGraph, leaf: &str) -> Vec<String> {
    let mut paths = Vec::new();
    for block in &graph.blocks {
        for op in &block.operations {
            let OpKind::Call { target, .. } = &op.kind else {
                continue;
            };
            match target {
                CallTarget::Method { name, .. } if name == leaf => {
                    paths.push(name.clone());
                }
                CallTarget::FunctionPath { segments, .. }
                    if segments.last().map(String::as_str) == Some(leaf) =>
                {
                    paths.push(segments.join("::"));
                }
                _ => {}
            }
        }
    }
    paths
}

/// `getattr(pending_bytes) is None` whose niche word is `cap`.
fn pending_bytes_is_none_test(graph: &FunctionGraph) -> bool {
    let ops = || graph.blocks.iter().flat_map(|block| &block.operations);
    ops().any(|op| {
        let OpKind::FieldRead { field, .. } = &op.kind else {
            return false;
        };
        field.name == "pending_bytes"
            && field.vec_part == Some(VecFieldPart::OptionCap)
            && ops().any(|test| {
                matches!(&test.kind, OpKind::BinOp { op: name, lhs, .. }
                    if name == "is_" && op.result.as_ref() == Some(lhs))
            })
    })
}

fn pending_bytes_raw_disc(graph: &FunctionGraph) -> bool {
    graph.blocks.iter().any(|block| {
        block.operations.iter().any(|op| {
            matches!(
                &op.kind,
                OpKind::FieldRead { field, .. }
                    if field.name == "__discriminant"
                        && field
                            .owner_root
                            .as_deref()
                            .is_some_and(|owner| owner.contains("W_TextIOWrapper"))
            )
        })
    })
}

#[test]
fn textio_pending_bytes_option_calls_are_none_tests() {
    let llbc = interpreter_llbc();
    for (method, option_call) in [
        ("write", "as_mut"),
        ("write_flush", "is_none"),
        ("write_flush_loop", "is_some"),
    ] {
        let graph = with_shared_lowering(llbc, |context| lower_textio_leaf(llbc, context, method));
        let leftover = option_call_paths(&graph, option_call);
        assert!(
            leftover.is_empty(),
            "{method}: {option_call} of the cap-niched header must lower; leftover={leftover:?}"
        );
        assert!(
            !pending_bytes_raw_disc(&graph),
            "{method}: pending_bytes must not keep a raw __discriminant FieldRead on W_TextIOWrapper"
        );
        assert!(
            pending_bytes_is_none_test(&graph),
            "{method}: {option_call} must be `pending_bytes is None` on the cap word"
        );
    }
}
