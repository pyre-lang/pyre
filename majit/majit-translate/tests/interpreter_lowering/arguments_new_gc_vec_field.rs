//! `Arguments::new` GC array pointer fields.
//!
//! Each list is a `make_sure_not_resized` array stored as a pointer on
//! the parent (`argument.py` `Arguments.__init__`). Null is PyPy None.

use crate::common;

use common::{interpreter_llbc, with_shared_lowering};
use majit_charon_reader::Llbc;
use majit_translate::front::mir::{LowerContext, lower_fun_decl_with_static_addrs};
use majit_translate::model::{
    FieldDescriptor, FunctionGraph, OpKind, UnknownKind, UnsupportedExprKind, ValueType,
    VecFieldPart,
};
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

fn lower_arguments_method(llbc: &Llbc, context: &LowerContext<'_>, method: &str) -> FunctionGraph {
    let name = format!("pyre_interpreter::argument::<Impl>::{method}");
    let fd = llbc
        .iter_local_fns()
        .find(|fd| {
            fd.item_meta.name_path_str() == name
                && (method != "new" || fd.signature.inputs.len() == 7)
        })
        .unwrap_or_else(|| panic!("missing {name}"));
    lower_fun_decl_with_static_addrs(context, fd, interpreter_static_addrs())
        .unwrap_or_else(|e| panic!("lower Arguments::{method}: {e:?}"))
}

fn producer_kind<'a>(
    graph: &'a FunctionGraph,
    var: &majit_translate::flowspace::model::Variable,
) -> Option<&'a OpKind> {
    graph.blocks.iter().find_map(|block| {
        block
            .operations
            .iter()
            .find(|op| op.result.as_ref() == Some(var))
            .map(|op| &op.kind)
    })
}

fn is_keyword_array_field(name: &str) -> bool {
    name.contains("keyword_names_w") || name.contains("keywords_w")
}

fn any_op(graph: &FunctionGraph, pred: impl Fn(&OpKind) -> bool) -> bool {
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .any(|op| pred(&op.kind))
}

/// A GC `Arguments` array pointer field.
fn is_gc_arguments_array(field: &FieldDescriptor) -> bool {
    field.owner_declared_gc == Some(true)
        && (is_keyword_array_field(&field.name) || field.name.contains("arguments_w"))
        && field.vec_part.is_none()
}

fn owner_contains(field: &FieldDescriptor, text: &str) -> bool {
    field
        .owner_root
        .as_deref()
        .is_some_and(|owner| owner.contains(text))
}

#[test]
fn arguments_new_gc_option_vec_fields_are_parent_getfields() {
    let llbc = interpreter_llbc();
    let graph = with_shared_lowering(llbc, |context| lower_arguments_method(llbc, context, "new"));
    let reads = |pred: &dyn Fn(&FieldDescriptor, &ValueType) -> bool| {
        any_op(
            &graph,
            |kind| matches!(kind, OpKind::FieldRead { field, ty, .. } if pred(field, ty)),
        )
    };
    let writes_vec_part = |part: VecFieldPart| {
        any_op(&graph, |kind| {
            matches!(kind, OpKind::FieldWrite { field, .. }
                if (is_keyword_array_field(&field.name) || field.name.contains("arguments_w"))
                    && field.vec_part == Some(part))
        })
    };
    let writes_pointer = |needle: &str| {
        any_op(&graph, |kind| {
            matches!(kind, OpKind::FieldWrite { field, .. }
                if field.name.contains(needle) && field.vec_part.is_none())
        })
    };
    let raw_addr_abort = any_op(&graph, |kind| {
        matches!(
            kind,
            OpKind::Abort {
                kind: UnknownKind::UnsupportedExpr {
                    variant: UnsupportedExprKind::RawAddr,
                },
            }
        )
    });
    let taken = any_op(&graph, |kind| {
        matches!(kind, OpKind::FieldRead { field, .. } | OpKind::FieldWrite { field, .. }
            if field.taken_by_address && is_gc_arguments_array(field))
    });
    // (property, observed, expected)
    for (property, observed, expected) in [
        ("Abort RawAddr", raw_addr_abort, false),
        ("GC array field taken_by_address", taken, false),
        (
            "GC FieldRead of Option.__discriminant",
            reads(&|field, _| {
                field.name == "__discriminant"
                    && field.owner_declared_gc == Some(true)
                    && owner_contains(field, "option::Option")
            }),
            false,
        ),
        (
            "24-byte inline_vec Int load as the discriminant",
            reads(&|field, ty| {
                (is_keyword_array_field(&field.name) || field.name.contains("arguments_w"))
                    && field.inline_vec
                    && field.vec_part.is_none()
                    && matches!(ty, ValueType::Int)
            }),
            false,
        ),
        (
            "parent Cap setfield",
            writes_vec_part(VecFieldPart::Cap),
            false,
        ),
        (
            "parent Buf setfield",
            writes_vec_part(VecFieldPart::Buf),
            false,
        ),
        (
            "parent Len setfield",
            writes_vec_part(VecFieldPart::Len),
            false,
        ),
        (
            "parent Len getfield",
            reads(&|field, _| {
                (is_keyword_array_field(&field.name) || field.name.contains("arguments_w"))
                    && field.vec_part == Some(VecFieldPart::Len)
            }),
            false,
        ),
        (
            "FieldWrite of arguments_w pointer",
            writes_pointer("arguments_w"),
            true,
        ),
        (
            "FieldWrite of keyword_names_w or keywords_w pointer",
            writes_pointer("keyword_names_w") || writes_pointer("keywords_w"),
            true,
        ),
    ] {
        assert_eq!(observed, expected, "{property}\n{}", graph.dump());
    }
}

/// `unpack` reads the `arguments_w` pointer and copies items; it does not
/// copy a Vec header off the GC object.
#[test]
fn arguments_unpack_spills_gc_vec_header_for_native_slice_copy() {
    let llbc = interpreter_llbc();
    let graph = with_shared_lowering(llbc, |context| {
        lower_arguments_method(llbc, context, "_orig_unpack")
    });
    let bare_option_tag = graph.blocks.iter().flat_map(|b| &b.operations).any(|op| {
        matches!(&op.kind, OpKind::FieldRead { field, .. }
            if field.name == "__discriminant"
                && field.owner_root.as_deref().is_some_and(|root| root.contains("Option<Vec<")))
    });
    assert!(
        !bare_option_tag,
        "keyword None is a null array pointer, not Option<Vec>\n{}",
        graph.dump()
    );
    let mut pointer_read = false;
    let mut cap_read = false;
    for block in &graph.blocks {
        for op in &block.operations {
            if let OpKind::FieldRead { field, .. } = &op.kind {
                if field.name.contains("arguments_w") {
                    if field.vec_part == Some(VecFieldPart::Cap) {
                        cap_read = true;
                    }
                    if field.vec_part.is_none() {
                        pointer_read = true;
                    }
                }
            }
        }
    }
    assert!(
        pointer_read,
        "unpack must read the Arguments.arguments_w pointer\n{}",
        graph.dump()
    );
    assert!(
        !cap_read,
        "unpack must not copy a Vec header off Arguments.arguments_w\n{}",
        graph.dump()
    );
}

/// `topacked` tests `self.keyword_names_w is not None` as a null pointer
/// (`argument.py` `topacked`).
#[test]
fn arguments_topacked_option_vec_as_deref_is_a_none_test() {
    let llbc = interpreter_llbc();
    let graph = with_shared_lowering(llbc, |context| {
        lower_arguments_method(llbc, context, "topacked")
    });
    let mut has_names_ptr_read = false;
    let mut has_names_null_test = false;
    let mut has_option_cap = false;
    for block in &graph.blocks {
        for op in &block.operations {
            match &op.kind {
                OpKind::FieldRead { field, .. }
                    if field.name.contains("keyword_names_w") && field.vec_part.is_none() =>
                {
                    has_names_ptr_read = true;
                }
                OpKind::FieldRead { field, .. }
                    if is_keyword_array_field(&field.name)
                        && field.vec_part == Some(VecFieldPart::OptionCap) =>
                {
                    has_option_cap = true;
                }
                OpKind::BinOp {
                    op: name, lhs, rhs, ..
                } => {
                    let Some(OpKind::FieldRead { field, .. }) = producer_kind(&graph, lhs) else {
                        continue;
                    };
                    if !field.name.contains("keyword_names_w") || field.vec_part.is_some() {
                        continue;
                    }
                    match (name.as_str(), producer_kind(&graph, rhs)) {
                        ("eq" | "ne" | "is_" | "is_not", Some(OpKind::ConstInt(0)))
                        | ("eq" | "ne" | "is_" | "is_not", Some(OpKind::ConstNone)) => {
                            has_names_null_test = true;
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
        }
    }
    assert!(
        has_names_ptr_read,
        "topacked must read the keyword_names_w pointer\n{}",
        graph.dump()
    );
    assert!(
        has_names_null_test,
        "topacked must test keyword_names_w is null (`argument.py` topacked)\n{}",
        graph.dump()
    );
    assert!(
        !has_option_cap,
        "keyword None is a null array pointer, not OptionCap\n{}",
        graph.dump()
    );
}
