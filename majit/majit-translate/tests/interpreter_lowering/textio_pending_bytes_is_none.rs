//! `W_TextIOWrapper::write_flush` must not residualize `Option::is_none`.
//!
//! The receiver `pending_bytes: Option<Vec<Vec<u8>>>` is the cap-niched
//! Vec header (`tyref_is_niche_option` is false;
//! `vec_layout::option_none_cap_niche`). `is_none` / `is_some` lower as
//! a registered tag read; `finish_gc_header_views` rewrites it to
//! `cap != None niche` (`rptr.py` `InteriorPtrRepr`).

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

fn option_predicate_call_paths(graph: &FunctionGraph, leaf: &str) -> Vec<String> {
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

fn pending_bytes_cap_ne_none_niche(graph: &FunctionGraph) -> bool {
    let niche = majit_translate::vec_layout::option_none_cap_niche(
        majit_translate::layout::target_word_size(),
    ) as u64;
    let mut cap_results = Vec::new();
    let mut niche_results = Vec::new();
    let mut ne_pairs = Vec::new();
    for block in &graph.blocks {
        for op in &block.operations {
            match &op.kind {
                OpKind::FieldRead { field, .. }
                    if field.name == "pending_bytes"
                        && field.vec_part == Some(VecFieldPart::Cap) =>
                {
                    if let Some(result) = op.result.as_ref() {
                        cap_results.push(result.clone());
                    }
                }
                OpKind::ConstUInt(value) if *value == niche => {
                    if let Some(result) = op.result.as_ref() {
                        niche_results.push(result.clone());
                    }
                }
                OpKind::BinOp {
                    op: name, lhs, rhs, ..
                } if name == "ne" => {
                    ne_pairs.push((lhs.clone(), rhs.clone()));
                }
                _ => {}
            }
        }
    }
    ne_pairs
        .iter()
        .any(|(lhs, rhs)| cap_results.contains(lhs) && niche_results.contains(rhs))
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
fn textio_pending_bytes_write_flush_is_none_is_cap_niche() {
    let llbc = interpreter_llbc();
    let graph = with_shared_lowering(llbc, |context| {
        lower_textio_leaf(llbc, context, "write_flush")
    });
    let leftover = option_predicate_call_paths(&graph, "is_none");
    assert!(
        leftover.is_empty(),
        "is_none of the cap-niched header must lower; leftover={leftover:?}"
    );
    assert!(
        !pending_bytes_raw_disc(&graph),
        "pending_bytes must not keep a raw __discriminant FieldRead on W_TextIOWrapper"
    );
    assert!(
        pending_bytes_cap_ne_none_niche(&graph),
        "write_flush is_none must be pending_bytes cap != option_none_cap_niche"
    );
}

#[test]
fn textio_pending_bytes_write_flush_loop_is_some_is_cap_niche() {
    let llbc = interpreter_llbc();
    let graph = with_shared_lowering(llbc, |context| {
        lower_textio_leaf(llbc, context, "write_flush_loop")
    });
    let leftover = option_predicate_call_paths(&graph, "is_some");
    assert!(
        leftover.is_empty(),
        "is_some of the cap-niched header must lower; leftover={leftover:?}"
    );
    assert!(
        !pending_bytes_raw_disc(&graph),
        "pending_bytes must not keep a raw __discriminant FieldRead on W_TextIOWrapper"
    );
    assert!(
        pending_bytes_cap_ne_none_niche(&graph),
        "write_flush_loop is_some must be pending_bytes cap != option_none_cap_niche"
    );
}
