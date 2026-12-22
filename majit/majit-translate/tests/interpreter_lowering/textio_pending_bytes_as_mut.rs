//! `W_TextIOWrapper::write` must not treat `Option::as_mut` as identity.
//!
//! The receiver `pending_bytes: Option<Vec<Vec<u8>>>` is the cap-niched
//! Vec header (`tyref_is_niche_option` is false;
//! `vec_layout::option_none_cap_niche`). `as_mut` lowers as a tagged
//! diamond; `finish_gc_header_views` rewrites the registered receiver
//! tag to `cap != None niche` (`rptr.py` `InteriorPtrRepr`). The leftover
//! `Option::as_mut` call is gone. Remaining `__discriminant` FieldReads
//! belong to the dest `Option<&mut Vec<_>>` / local Option shells, not
//! to the GC-inline `pending_bytes` field.

use crate::common;

use common::{interpreter_llbc, with_shared_lowering};
use majit_charon_reader::Llbc;
use majit_translate::front::mir::{LowerContext, lower_fun_decl_with_static_addrs};
use majit_translate::model::{FunctionGraph, OpKind, VecFieldPart};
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

fn lower_textio_write(llbc: &Llbc, context: &LowerContext<'_>) -> FunctionGraph {
    let mut candidates: Vec<_> = llbc
        .iter_local_fns()
        .filter(|fd| {
            let path = fd.item_meta.name_path_str();
            path.contains("interp_textio") && path.ends_with("::write")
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
        "expected one W_TextIOWrapper write FunDecl, got {}: {:?}",
        candidates.len(),
        candidates
            .iter()
            .map(|fd| fd.item_meta.name_path_str())
            .collect::<Vec<_>>()
    );
    let fd = candidates[0];
    lower_fun_decl_with_static_addrs(context, fd, interpreter_static_addrs())
        .unwrap_or_else(|e| panic!("lower W_TextIOWrapper::write: {e:?}"))
}

fn as_mut_call_paths(graph: &FunctionGraph) -> Vec<String> {
    let mut paths = Vec::new();
    for block in &graph.blocks {
        for op in &block.operations {
            let OpKind::Call { target, .. } = &op.kind else {
                continue;
            };
            let Some(segs) = target.path_segments() else {
                continue;
            };
            let path = segs.join("::");
            if path.ends_with("Option::as_mut")
                || path.ends_with("option::Option::as_mut")
                || (path.ends_with("::as_mut") && path.to_ascii_lowercase().contains("option"))
                || path == "as_mut"
            {
                paths.push(path);
            }
        }
    }
    paths
}

#[test]
fn textio_pending_bytes_as_mut_is_not_identity() {
    let llbc = interpreter_llbc();
    let graph = with_shared_lowering(llbc, |context| lower_textio_write(llbc, context));
    let leftover = as_mut_call_paths(&graph);
    assert!(
        leftover.is_empty(),
        "as_mut of the cap-niched header must lower; leftover={leftover:?}"
    );
    let mut inline_pending = false;
    let mut cap_tag = false;
    let mut wrapper_disc = false;
    for block in &graph.blocks {
        for op in &block.operations {
            let OpKind::FieldRead { field, .. } = &op.kind else {
                continue;
            };
            if field.name == "pending_bytes" && field.inline_vec {
                inline_pending = true;
            }
            if field.name == "pending_bytes" && field.vec_part == Some(VecFieldPart::Cap) {
                cap_tag = true;
            }
            if field.name == "__discriminant"
                && field
                    .owner_root
                    .as_deref()
                    .is_some_and(|owner| owner.contains("W_TextIOWrapper"))
            {
                wrapper_disc = true;
            }
        }
    }
    assert!(
        inline_pending,
        "pending_bytes must be the GC-inline Vec header"
    );
    assert!(
        cap_tag,
        "registered as_mut tag must rewrite to pending_bytes Cap"
    );
    assert!(
        !wrapper_disc,
        "pending_bytes must not keep a raw __discriminant FieldRead on W_TextIOWrapper"
    );
}
