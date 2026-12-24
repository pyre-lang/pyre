//! `Arguments::new` GC `Vec` / `Option<Vec>` fields.
//!
//! Native residual ABI stores the 24-byte cap-niched header in the parent
//! (`rptr.py` `InteriorPtrRepr` field-only `parentptrtype`;
//! `jtransform.py` `rewrite_op_getsubstruct` is raw-only). A header
//! address or `__discriminant` of `Option` as a GC object is the
//! getsubstruct / blackhole abort.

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

fn is_keyword_option_vec_field(name: &str) -> bool {
    name.contains("keyword_names_w") || name.contains("keywords_w")
}

fn any_op(graph: &FunctionGraph, pred: impl Fn(&OpKind) -> bool) -> bool {
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .any(|op| pred(&op.kind))
}

/// A GC `Arguments` Vec / Option<Vec> field.
fn is_gc_arguments_vec(field: &FieldDescriptor) -> bool {
    field.owner_declared_gc == Some(true)
        && (is_keyword_option_vec_field(&field.name) || field.name.contains("arguments_w"))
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
    let writes = |part: VecFieldPart| {
        any_op(&graph, |kind| {
            matches!(kind, OpKind::FieldWrite { field, .. }
                if is_gc_arguments_vec(field) && field.vec_part == Some(part))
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
            if field.taken_by_address && is_gc_arguments_vec(field))
    });
    // (property, observed, expected)
    for (property, observed, expected) in [
        ("Abort RawAddr", raw_addr_abort, false),
        ("GC Vec field taken_by_address", taken, false),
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
                is_gc_arguments_vec(field)
                    && field.inline_vec
                    && field.vec_part.is_none()
                    && matches!(ty, ValueType::Int)
            }),
            false,
        ),
        ("parent Cap setfield", writes(VecFieldPart::Cap), true),
        ("parent Buf setfield", writes(VecFieldPart::Buf), true),
        ("parent Len setfield", writes(VecFieldPart::Len), true),
        (
            "parent Len getfield",
            reads(&|field, _| {
                is_gc_arguments_vec(field) && field.vec_part == Some(VecFieldPart::Len)
            }),
            true,
        ),
        (
            "Tuple<Option<Vec>, ..> item is a GC pointer (`rtuple.py` TUPLE_TYPE)",
            reads(&|field, ty| {
                field.name.starts_with("__pos_")
                    && owner_contains(field, "Tuple<")
                    && owner_contains(field, "Option<Vec")
                    && matches!(ty, ValueType::Ref(_))
            }),
            true,
        ),
    ] {
        assert_eq!(observed, expected, "{property}\n{}", graph.dump());
    }
}

/// A native residual cannot receive `InteriorPtrRepr.parentptrtype` as a
/// raw Vec address. The GC field words must be spilled before the call.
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
        "tuple transport must preserve native GC Option header provenance\n{}",
        graph.dump()
    );
    let mut copied = false;
    for block in &graph.blocks {
        for op in &block.operations {
            if let OpKind::FieldRead { field, .. } = &op.kind {
                copied |= field.name == "arguments_w" && field.vec_part == Some(VecFieldPart::Cap);
            }
        }
    }
    assert!(
        copied,
        "native slice copy must read the Arguments vector header words\n{}",
        graph.dump()
    );
    assert!(
        graph
            .blocks
            .iter()
            .flat_map(|b| &b.operations)
            .any(|op| matches!(op.kind, OpKind::RawFree { .. })),
        "temporary native header must be released after the cannot-raise residual"
    );
}

/// `Option<Vec>::as_deref` on a GC parent field must test the cap niche,
/// not `ne(header, 0)` (`rptr.py` `InteriorPtrRepr`; `finish_gc_header_views`
/// `Fix::Tag`).
#[test]
fn arguments_topacked_option_vec_as_deref_tests_the_cap_niche() {
    let llbc = interpreter_llbc();
    let graph = with_shared_lowering(llbc, |context| {
        lower_arguments_method(llbc, context, "topacked")
    });
    let none_niche = usize::MAX as u64;
    let mut has_cap_niche = false;
    let mut has_header_ne_zero = false;
    for block in &graph.blocks {
        for op in &block.operations {
            let OpKind::BinOp {
                op: name, lhs, rhs, ..
            } = &op.kind
            else {
                continue;
            };
            if name != "ne" {
                continue;
            }
            let Some(OpKind::FieldRead { field, .. }) = producer_kind(&graph, lhs) else {
                continue;
            };
            if !is_keyword_option_vec_field(&field.name) {
                continue;
            }
            match (field.vec_part, producer_kind(&graph, rhs)) {
                (Some(VecFieldPart::Cap), Some(OpKind::ConstUInt(n))) if *n == none_niche => {
                    has_cap_niche = true;
                }
                (None, Some(OpKind::ConstInt(0))) => {
                    has_header_ne_zero = true;
                }
                _ => {}
            }
        }
    }
    assert!(
        has_cap_niche,
        "as_deref disc of a GC Option<Vec> field must be ne(cap, None niche)\n{}",
        graph.dump()
    );
    assert!(
        !has_header_ne_zero,
        "as_deref disc of a GC Option<Vec> field must not be ne(field, 0)\n{}",
        graph.dump()
    );
}
