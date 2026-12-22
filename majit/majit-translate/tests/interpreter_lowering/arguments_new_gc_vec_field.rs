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
use majit_translate::codewriter::call::CallControl;
use majit_translate::codewriter::codewriter::CodeWriter;
use majit_translate::codewriter::jitcode::JitCode;
use majit_translate::codewriter::jtransform::Transformer;
use majit_translate::front::mir::{LowerContext, lower_fun_decl_with_static_addrs};
use majit_translate::model::{
    FunctionGraph, OpKind, UnknownKind, UnsupportedExprKind, ValueType, VecFieldPart,
};
use majit_translate::{CallPath, ErrorCarrierSpec, GraphTransformConfig, HostStaticAddrs};

fn arguments_new_graph() -> FunctionGraph {
    let llbc = interpreter_llbc();
    with_shared_lowering(llbc, |context| lower_arguments_new(llbc, context))
}

fn lower_arguments_new(llbc: &Llbc, context: &LowerContext<'_>) -> FunctionGraph {
    lower_arguments_method(llbc, context, "new")
}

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

fn summarize(graph: &FunctionGraph) -> String {
    let mut lines = Vec::new();
    for (bi, block) in graph.blocks.iter().enumerate() {
        for (oi, op) in block.operations.iter().enumerate() {
            match &op.kind {
                OpKind::Abort { kind } => {
                    lines.push(format!("bb{bi}.{oi} Abort {kind:?}"));
                }
                OpKind::FieldRead {
                    field, ty, pure, ..
                } => {
                    let interesting = field.taken_by_address
                        || field.inline_vec
                        || field.vec_part.is_some()
                        || field.name.contains("keyword")
                        || field.name.contains("arguments_w")
                        || field.name.contains("discriminant")
                        || field
                            .owner_root
                            .as_deref()
                            .is_some_and(|o| o.contains("Option") || o.contains("Arguments"));
                    if interesting {
                        lines.push(format!(
                            "bb{bi}.{oi} FieldRead name={} owner={:?} taken={} inline_vec={} vec_part={:?} gc={:?} ty={ty:?} pure={pure}",
                            field.name,
                            field.owner_root,
                            field.taken_by_address,
                            field.inline_vec,
                            field.vec_part,
                            field.owner_declared_gc
                        ));
                    }
                }
                OpKind::FieldWrite { field, ty, .. } => {
                    let interesting = field.taken_by_address
                        || field.inline_vec
                        || field.vec_part.is_some()
                        || field.name.contains("keyword")
                        || field.name.contains("arguments_w")
                        || field.name.contains("discriminant")
                        || field
                            .owner_root
                            .as_deref()
                            .is_some_and(|o| o.contains("Option") || o.contains("Arguments"));
                    if interesting {
                        lines.push(format!(
                            "bb{bi}.{oi} FieldWrite name={} owner={:?} taken={} inline_vec={} vec_part={:?} gc={:?} ty={ty:?}",
                            field.name,
                            field.owner_root,
                            field.taken_by_address,
                            field.inline_vec,
                            field.vec_part,
                            field.owner_declared_gc
                        ));
                    }
                }
                OpKind::Call { target, .. } => {
                    if let Some(segments) = target.path_segments()
                        && let Some(leaf) = segments.last()
                        && (*leaf == "abort"
                            || leaf.starts_with("ll_vec_length")
                            || *leaf == "as_ref"
                            || *leaf == "as_deref"
                            || *leaf == "cast_ptr_to_int")
                    {
                        lines.push(format!("bb{bi}.{oi} Call {leaf}"));
                    }
                }
                OpKind::BinOp { op, lhs, rhs, .. } if op == "ne" => {
                    lines.push(format!(
                        "bb{bi}.{oi} BinOp ne lhs={} rhs={}",
                        summarize_producer(graph, lhs),
                        summarize_producer(graph, rhs)
                    ));
                }
                _ => {}
            }
        }
    }
    lines.join("\n")
}

fn summarize_producer(
    graph: &FunctionGraph,
    var: &majit_translate::flowspace::model::Variable,
) -> String {
    match producer_kind(graph, var) {
        Some(OpKind::FieldRead { field, .. }) => format!(
            "FieldRead(name={} vec_part={:?})",
            field.name, field.vec_part
        ),
        Some(OpKind::ConstInt(n)) => format!("ConstInt({n})"),
        Some(OpKind::ConstUInt(n)) => format!("ConstUInt({n})"),
        Some(OpKind::Call { target, .. }) => {
            let leaf = target
                .path_segments()
                .and_then(|s| s.last().copied())
                .unwrap_or("?");
            format!("Call({leaf})")
        }
        Some(other) => format!("{other:?}"),
        None => "missing".to_string(),
    }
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

fn is_arguments_vec_field(name: &str) -> bool {
    name.contains("keyword_names_w") || name.contains("keywords_w") || name.contains("arguments_w")
}

fn graph_has_rawaddr_abort(graph: &FunctionGraph) -> bool {
    graph.blocks.iter().any(|block| {
        block.operations.iter().any(|op| {
            matches!(
                &op.kind,
                OpKind::Abort {
                    kind: UnknownKind::UnsupportedExpr {
                        variant: UnsupportedExprKind::RawAddr,
                    },
                }
            )
        })
    })
}

#[test]
fn arguments_new_gc_option_vec_fields_are_parent_getfields() {
    let graph = arguments_new_graph();
    let summary = summarize(&graph);
    assert!(
        !graph_has_rawaddr_abort(&graph),
        "Arguments::new must not emit Abort RawAddr in the lowered graph\n{summary}"
    );

    let taken_gc_vec = graph.blocks.iter().any(|block| {
        block.operations.iter().any(|op| match &op.kind {
            OpKind::FieldRead { field, .. } | OpKind::FieldWrite { field, .. } => {
                field.taken_by_address
                    && field.owner_declared_gc == Some(true)
                    && is_arguments_vec_field(&field.name)
            }
            _ => false,
        })
    });
    assert!(
        !taken_gc_vec,
        "GC Arguments Vec/Option<Vec> fields must not be taken_by_address\n{summary}"
    );

    let option_disc = graph.blocks.iter().any(|block| {
        block.operations.iter().any(|op| match &op.kind {
            OpKind::FieldRead { field, .. } => {
                field.name == "__discriminant"
                    && field.owner_declared_gc == Some(true)
                    && field
                        .owner_root
                        .as_deref()
                        .is_some_and(|o| o.contains("option::Option") || o.ends_with("::Option"))
            }
            _ => false,
        })
    });
    assert!(
        !option_disc,
        "match &arguments.keyword_names_w must not FieldRead Option.__discriminant as GC\n{summary}"
    );

    let writes_cap = graph.blocks.iter().any(|block| {
        block.operations.iter().any(|op| match &op.kind {
            OpKind::FieldWrite { field, .. } => {
                field.owner_declared_gc == Some(true)
                    && is_arguments_vec_field(&field.name)
                    && field.vec_part == Some(VecFieldPart::Cap)
            }
            _ => false,
        })
    });
    let writes_buf = graph.blocks.iter().any(|block| {
        block.operations.iter().any(|op| match &op.kind {
            OpKind::FieldWrite { field, .. } => {
                field.owner_declared_gc == Some(true)
                    && is_arguments_vec_field(&field.name)
                    && field.vec_part == Some(VecFieldPart::Buf)
            }
            _ => false,
        })
    });
    let writes_len = graph.blocks.iter().any(|block| {
        block.operations.iter().any(|op| match &op.kind {
            OpKind::FieldWrite { field, .. } => {
                field.owner_declared_gc == Some(true)
                    && is_arguments_vec_field(&field.name)
                    && field.vec_part == Some(VecFieldPart::Len)
            }
            _ => false,
        })
    });
    assert!(
        writes_cap && writes_buf && writes_len,
        "GC Arguments Vec/Option<Vec> stores must be parent Cap/Buf/Len setfields\n{summary}"
    );

    let tag_load_inline_vec = graph.blocks.iter().any(|block| {
        block.operations.iter().any(|op| match &op.kind {
            OpKind::FieldRead { field, ty, .. } => {
                field.owner_declared_gc == Some(true)
                    && is_arguments_vec_field(&field.name)
                    && field.inline_vec
                    && field.vec_part.is_none()
                    && matches!(ty, ValueType::Int)
            }
            _ => false,
        })
    });
    assert!(
        !tag_load_inline_vec,
        "Discriminant of a GC Option<Vec> field is the 8-byte cap word, not a 24-byte inline_vec Int load\n{summary}"
    );

    let reads_parent_len = graph.blocks.iter().any(|block| {
        block.operations.iter().any(|op| match &op.kind {
            OpKind::FieldRead { field, .. } => {
                field.owner_declared_gc == Some(true)
                    && is_arguments_vec_field(&field.name)
                    && field.vec_part == Some(VecFieldPart::Len)
            }
            _ => false,
        })
    });
    assert!(
        reads_parent_len,
        "match Some(names) of a GC Option<Vec> field must getfield parent {{field}}.len\n{summary}"
    );

    let tuple_option_vec_ref = graph.blocks.iter().any(|block| {
        block.operations.iter().any(|op| match &op.kind {
            OpKind::FieldRead { field, ty, .. } => {
                field.name.starts_with("__pos_")
                    && field
                        .owner_root
                        .as_deref()
                        .is_some_and(|o| o.starts_with("Tuple<") && o.contains("Option<Vec"))
                    && matches!(ty, ValueType::Ref(_))
            }
            _ => false,
        })
    });
    assert!(
        tuple_option_vec_ref,
        "Tuple<Option<Vec>, …> item is a GC pointer (`rtuple.py` TUPLE_TYPE)\n{summary}"
    );
}

/// `jtransform.py` `rewrite_op_getsubstruct` is raw-only. Driving the
/// graph through the codewriter must not abort GC field storage.
#[test]
fn arguments_new_codewriter_does_not_abort_gc_vec_fields() {
    let graph = arguments_new_graph();
    let path = CallPath::from_segments(["pyre_interpreter", "argument", "new"]);
    let cfg = GraphTransformConfig::default();
    let mut callcontrol = CallControl::new();
    let llbc = interpreter_llbc();
    callcontrol.set_struct_fields(with_shared_lowering(llbc, |ctx| {
        ctx.struct_field_registry()
    }));
    callcontrol.register_function_graph(path.clone(), graph.clone());
    let transformed = Transformer::new(&cfg)
        .with_callcontrol(&mut callcontrol)
        .transform(&graph);
    let abort_ops: Vec<_> = transformed
        .graph
        .blocks
        .iter()
        .flat_map(|block| block.operations.iter())
        .filter(|op| matches!(op.kind, OpKind::Abort { .. }))
        .map(|op| format!("{:?}", op.kind))
        .collect();
    assert!(
        abort_ops.is_empty(),
        "codewriter must not abort GC Option/Vec field storage in Arguments::new: {abort_ops:?}"
    );
    let whole_field_ref = transformed.graph.blocks.iter().any(|block| {
        block.operations.iter().any(|op| match &op.kind {
            OpKind::FieldRead { field, ty, .. } => {
                field.owner_declared_gc == Some(true)
                    && is_arguments_vec_field(&field.name)
                    && field.vec_part.is_none()
                    && matches!(ty, ValueType::Ref(_))
            }
            _ => false,
        })
    });
    assert!(
        !whole_field_ref,
        "InteriorPtrRepr field-only: GC Option/Vec whole-field Ref is the parent, not getfield of the niched cap"
    );
    let mut codewriter = CodeWriter::new();
    let jitcode = std::sync::Arc::new(JitCode::new("arguments_new"));
    codewriter.transform_graph_to_jitcode(
        &graph,
        &path,
        &mut callcontrol,
        &cfg,
        &jitcode,
        false,
        0,
    );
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
        summarize(&graph)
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
        summarize(&graph)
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
    let summary = summarize(&graph);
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
        "as_deref disc of a GC Option<Vec> field must be ne(cap, None niche)\n{summary}"
    );
    assert!(
        !has_header_ne_zero,
        "as_deref disc of a GC Option<Vec> field must not be ne(field, 0)\n{summary}"
    );
}
