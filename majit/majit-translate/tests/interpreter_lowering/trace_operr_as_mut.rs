//! `executioncontext::_trace` must not residualize `Option::as_mut`.
//!
//! `operr: Option<&mut OperationError>` is a pointer-niche Option, so
//! `as_mut` is identity in the lifted value model (`&mut T` and `T` are
//! one word; the Option tag is unchanged). An Opaque `as_mut` FunDecl
//! has no graph and cannot publish a C fnaddr.

use crate::common;

use common::{interpreter_llbc, with_shared_lowering};
use majit_charon_reader::Llbc;
use majit_translate::front::mir::{LowerContext, lower_fun_decl_with_static_addrs};
use majit_translate::model::{FunctionGraph, OpKind};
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

fn lower_trace(llbc: &Llbc, context: &LowerContext<'_>) -> FunctionGraph {
    let fd = llbc
        .iter_local_fns()
        .find(|fd| {
            let path = fd.item_meta.name_path_str();
            path.contains("executioncontext") && path.ends_with("::_trace")
        })
        .unwrap_or_else(|| panic!("executioncontext::_trace present in the shipped LLBC"));
    lower_fun_decl_with_static_addrs(context, fd, interpreter_static_addrs())
        .unwrap_or_else(|e| panic!("lower executioncontext::_trace: {e:?}"))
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
fn trace_operr_as_mut_is_identity() {
    let llbc = interpreter_llbc();
    let graph = with_shared_lowering(llbc, |context| lower_trace(llbc, context));
    let leftover = as_mut_call_paths(&graph);
    assert!(
        leftover.is_empty(),
        "_trace must not residualize Option::as_mut; leftover={leftover:?}"
    );
}
