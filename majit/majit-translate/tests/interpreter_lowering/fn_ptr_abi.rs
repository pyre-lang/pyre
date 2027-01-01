//! A residual call passes words. A Rust function pointer whose native ABI is
//! not those words is called through the call stub of its type
//! (`descr.py CallDescr.create_call_stub`).

use super::common::{interpreter_llbc, lower_named, object_llbc, with_shared_lowering};
use majit_charon_reader::ullbc::TypeDeclSrc;
use majit_translate::fnaddr_publication::{FnPtrResidual, fn_ptr_residual};
use majit_translate::front::mir::lower_fun_decl_with_static_addrs;
use majit_translate::model::{FunctionGraph, OpKind};
use majit_translate::pipeline::TyShape;
use majit_translate::policy::contains_unsupported_variable_type;
use majit_translate::{ErrorCarrierSpec, HostStaticAddrs};

fn interpreter_static_addrs() -> HostStaticAddrs<'static> {
    HostStaticAddrs {
        error_carrier: ErrorCarrierSpec {
            carrier_path: "pyre_interpreter::error::PyError",
            carrier_class: "error::PyErrorObject",
            carrier_wrappers: &[],
            to_exc_object: Some(&["pyre_interpreter", "error", "pyerror_to_exc_object"]),
            from_exc_object: Some(("PyError", "from_exc_object")),
        },
        ..Default::default()
    }
}

/// `(residual form, native result)` of every indirect call.
fn indirect_calls(graph: &FunctionGraph) -> Vec<(FnPtrResidual, TyShape)> {
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter_map(|op| match &op.kind {
            OpKind::IndirectCall {
                args, signature, ..
            } => {
                let signature = signature.as_deref();
                let form = fn_ptr_residual(signature, args.len())
                    .unwrap_or_else(|reason| panic!("{}: {reason}: {signature:?}", graph.name));
                Some((form, signature.expect("signature").output.clone()))
            }
            _ => None,
        })
        .collect()
}

/// `BuiltinCode2.fastcall_2` calls `self.fastfunc_2`, a
/// `fn(PyObjectRef, PyObjectRef) -> Result<PyObjectRef, PyError>`.
#[test]
fn a_builtin_fastfunc_is_called_through_its_stub() {
    let llbc = interpreter_llbc();
    let bodies: Vec<u64> = llbc
        .iter_type_decls()
        .filter_map(|td| match &td.src {
            TypeDeclSrc::Closure(info)
                if td
                    .item_meta
                    .name_path_str()
                    .contains("builtin_code_fastcall_2") =>
            {
                info.closure_body_id
            }
            _ => None,
        })
        .collect();
    let graphs: Vec<FunctionGraph> = with_shared_lowering(llbc, |ctx| {
        bodies
            .iter()
            .filter_map(|id| llbc.fn_by_id(*id))
            .map(|fd| {
                lower_fun_decl_with_static_addrs(ctx, fd, interpreter_static_addrs())
                    .expect("the closure body lowers")
            })
            .collect()
    });
    let calls: Vec<_> = graphs.iter().flat_map(indirect_calls).collect();
    assert!(!calls.is_empty());
    for (form, output) in calls {
        assert_eq!(form, FnPtrResidual::Stub, "{output:?}");
        assert!(
            matches!(&output, TyShape::Adt { path, .. } if path.ends_with("result::Result")),
            "{output:?}"
        );
    }
    for graph in &graphs {
        assert!(!contains_unsupported_variable_type(graph, true, true, true));
    }
}

/// `DictStrategy::strategy_kind` returns the tag of a fieldless enum, whose
/// upper register bits are undefined.
#[test]
fn a_vtable_slot_returning_an_enum_is_called_through_its_stub() {
    let graph = lower_named(
        object_llbc(),
        "pyre_object::dictstrategy::<Impl>::strategy_kind",
    )
    .expect("DictStrategy::strategy_kind lowers");
    let stubbed: Vec<_> = indirect_calls(&graph)
        .into_iter()
        .filter(|(form, _)| *form == FnPtrResidual::Stub)
        .collect();
    assert!(!stubbed.is_empty());
    for (_, output) in stubbed {
        assert!(
            matches!(&output, TyShape::FieldlessEnum { path } if path.ends_with("StrategyKind")),
            "{output:?}"
        );
    }
}

/// `DictStrategy::view_as_kwargs` is `MethodsPBCRepr.redispatch_call` of a
/// pair of GC arrays. The call stub of that FUNC returns one TupleRepr
/// GCREF (`rtuple.py`, `residual_gc_ptr_pair_to_word`).
#[test]
fn a_vtable_slot_returning_a_gc_tuple_is_called_through_its_stub() {
    let graph = lower_named(
        object_llbc(),
        "pyre_object::dictstrategy::<Impl>::view_as_kwargs",
    )
    .expect("DictStrategy::view_as_kwargs lowers");
    let stubbed: Vec<_> = indirect_calls(&graph)
        .into_iter()
        .filter(|(form, _)| *form == FnPtrResidual::Stub)
        .collect();
    assert!(!stubbed.is_empty());
    for (_, output) in stubbed {
        assert!(
            matches!(
                &output,
                TyShape::Tuple { elems }
                    if elems.len() == 2
                        && elems.iter().all(|elem| matches!(
                            elem,
                            TyShape::RawPtr { sized: true, pointee, .. }
                                if matches!(
                                    pointee.as_ref(),
                                    TyShape::Adt { path, .. }
                                        if path.ends_with("FixedObjectArray")
                                )
                        ))
            ),
            "{output:?}"
        );
    }
}
