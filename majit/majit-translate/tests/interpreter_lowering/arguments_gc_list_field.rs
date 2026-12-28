//! `Arguments` list fields are pointers to fixed-size GC arrays.
//!
//! `argument.py` `Arguments.__init__` assigns `arguments_w`,
//! `keyword_names_w` and `keywords_w`, and `make_sure_not_resized` makes
//! each one a `FixedSizeListRepr` (`rlist.py`), a pointer to a `GcArray`.
//! Every access is therefore one whole-field `Ref` word, and `None` is the
//! null pointer (`rnone.py` `rtype_is_None`).

use crate::common;

use common::{interpreter_llbc, with_shared_lowering};
use majit_charon_reader::Llbc;
use majit_translate::codewriter::call::CallControl;
use majit_translate::codewriter::codewriter::CodeWriter;
use majit_translate::codewriter::jitcode::JitCode;
use majit_translate::codewriter::jtransform::Transformer;
use majit_translate::flowspace::model::Variable;
use majit_translate::front::mir::{LowerContext, lower_fun_decl_with_static_addrs};
use majit_translate::model::{
    FieldDescriptor, FunctionGraph, OpKind, UnknownKind, UnsupportedExprKind, ValueType,
};
use majit_translate::{CallPath, ErrorCarrierSpec, GraphTransformConfig, HostStaticAddrs};

const LIST_FIELDS: [&str; 3] = ["arguments_w", "keyword_names_w", "keywords_w"];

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

fn arguments_graph(method: &str) -> FunctionGraph {
    let llbc = interpreter_llbc();
    with_shared_lowering(llbc, |context| {
        lower_arguments_method(llbc, context, method)
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Access {
    Read,
    Write,
}

fn is_list_field(field: &FieldDescriptor) -> bool {
    LIST_FIELDS.contains(&field.name.as_str())
        && field
            .owner_root
            .as_deref()
            .is_some_and(|owner| owner.ends_with("argument::Arguments"))
}

/// Every `getfield` / `setfield` of the three list fields.
fn list_field_accesses(graph: &FunctionGraph) -> Vec<(Access, &FieldDescriptor, &ValueType)> {
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter_map(|op| match &op.kind {
            OpKind::FieldRead { field, ty, .. } => Some((Access::Read, field, ty)),
            OpKind::FieldWrite { field, ty, .. } => Some((Access::Write, field, ty)),
            _ => None,
        })
        .filter(|(_, field, _)| is_list_field(field))
        .collect()
}

/// The access names the pointer word itself, not a word of an inline
/// `Vec` header.
fn is_whole_field_ref(field: &FieldDescriptor, ty: &ValueType) -> bool {
    field.vec_part.is_none()
        && !field.inline_vec
        && !field.taken_by_address
        && matches!(ty, ValueType::Ref(_))
}

fn assert_list_accesses_are_whole_field_refs(graph: &FunctionGraph) {
    let partial: Vec<_> = list_field_accesses(graph)
        .into_iter()
        .filter(|(_, field, ty)| !is_whole_field_ref(field, ty))
        .map(|(_, field, ty)| format!("{field:?}: {ty:?}"))
        .collect();
    assert!(
        partial.is_empty(),
        "Arguments list fields are whole-field Ref words, got {partial:#?}\n{}",
        graph.dump()
    );
}

/// `Option`'s tag does not exist in the pointer form of the lists.
fn assert_no_option_vec_discriminant_read(graph: &FunctionGraph) {
    let tag_read = graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .any(|op| {
            matches!(&op.kind, OpKind::FieldRead { field, .. }
            if field.name == "__discriminant"
                && field.owner_root.as_deref().is_some_and(|root| {
                    root.contains("Option<Vec<")
                        || (field.owner_declared_gc == Some(true)
                            && (root.contains("option::Option") || root.ends_with("::Option")))
                }))
        });
    assert!(
        !tag_read,
        "an Arguments list has no Option.__discriminant\n{}",
        graph.dump()
    );
}

fn producer<'a>(graph: &'a FunctionGraph, var: &Variable) -> Option<&'a OpKind> {
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .find(|op| op.result.as_ref() == Some(var))
        .map(|op| &op.kind)
}

/// Producer of `var` behind the pointer casts that keep its word
/// (`cast_instance`, `same_as`).
fn producer_behind_casts<'a>(graph: &'a FunctionGraph, var: &Variable) -> Option<&'a OpKind> {
    let kind = producer(graph, var)?;
    let source = match kind {
        OpKind::UnaryOp { op, operand, .. } if op == "same_as" => Some(operand),
        OpKind::Call { target, args, .. }
            if target.path_segments().is_some_and(|segments| {
                matches!(
                    segments.last().copied(),
                    Some("__cast_instance_intrinsic" | "same_as")
                )
            }) =>
        {
            args.first().and_then(|arg| arg.as_variable())
        }
        _ => None,
    };
    match source {
        Some(source) => producer_behind_casts(graph, source),
        None => Some(kind),
    }
}

/// `argument.py` `Arguments.__init__`: `self.arguments_w = args_w` and the
/// two keyword lists are one `setfield` of the array pointer each. `new`
/// hands the lists to `from_lists`, which stores them.
#[test]
fn arguments_new_list_fields_are_whole_field_setfields() {
    let new_graph = arguments_graph("new");
    let store_graph = arguments_graph("from_lists");
    for (method, graph) in [("new", &new_graph), ("from_lists", &store_graph)] {
        let raw_addr_abort = graph
            .blocks
            .iter()
            .flat_map(|block| &block.operations)
            .any(|op| {
                matches!(
                    &op.kind,
                    OpKind::Abort {
                        kind: UnknownKind::UnsupportedExpr {
                            variant: UnsupportedExprKind::RawAddr,
                        },
                    }
                )
            });
        assert!(
            !raw_addr_abort,
            "Arguments::{method} must not emit Abort RawAddr\n{}",
            graph.dump()
        );
        assert_no_option_vec_discriminant_read(graph);
        assert_list_accesses_are_whole_field_refs(graph);
    }

    let stores = list_field_accesses(&store_graph);
    for name in LIST_FIELDS {
        // The stores that build the fresh instance leave
        // `owner_declared_gc` unrecorded; none may name a raw owner.
        assert!(
            stores.iter().any(|(access, field, _)| {
                *access == Access::Write
                    && field.name == name
                    && field.owner_declared_gc != Some(false)
            }),
            "Arguments::from_lists must setfield {name}\n{}",
            store_graph.dump()
        );
    }
    // `self.keyword_names_w is None or jit.isconstant(len(...))` rereads the
    // field from the GC instance after `_combine_wrapped`.
    assert!(
        list_field_accesses(&new_graph)
            .iter()
            .any(|(access, field, _)| {
                *access == Access::Read
                    && field.name == "keyword_names_w"
                    && field.owner_declared_gc == Some(true)
            }),
        "_jit_few_keywords must getfield keyword_names_w of the GC instance\n{}",
        new_graph.dump()
    );
}

/// The codewriter keeps the lists as `getfield_gc_r` / `setfield_gc_r`
/// words and assembles the graph without an abort.
#[test]
fn arguments_new_codewriter_does_not_abort_list_fields() {
    let graph = arguments_graph("new");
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
        "codewriter must not abort list field storage in Arguments::new: {abort_ops:?}"
    );
    assert_list_accesses_are_whole_field_refs(&transformed.graph);
    assert!(
        list_field_accesses(&transformed.graph)
            .iter()
            .any(|(access, field, _)| {
                *access == Access::Read && field.owner_declared_gc == Some(true)
            }),
        "the reread of keyword_names_w stays a getfield of the GC instance\n{}",
        transformed.graph.dump()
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

/// `argument.py` `unpack` returns `self.arguments_w`: the array pointer is
/// read as one word and no `Vec` header is copied.
#[test]
fn arguments_unpack_reads_list_fields_whole() {
    let graph = arguments_graph("_orig_unpack");
    assert_no_option_vec_discriminant_read(&graph);
    assert_list_accesses_are_whole_field_refs(&graph);
    assert!(
        list_field_accesses(&graph)
            .iter()
            .any(|(access, field, _)| {
                *access == Access::Read
                    && field.name == "arguments_w"
                    && field.owner_declared_gc == Some(true)
            }),
        "unpack must getfield arguments_w of the GC instance\n{}",
        graph.dump()
    );
}

/// `argument.py` `unpack` tests `self.keyword_names_w`: `None` is the null
/// array pointer, tested as `bool(p)` (`rptr.py` `PtrRepr.rtype_bool`) or
/// `p is None` (`rnone.py` `rtype_is_None`).
#[test]
fn arguments_unpack_keyword_names_none_is_the_null_pointer() {
    let graph = arguments_graph("_orig_unpack");
    let is_keyword_names_read = |var: &Variable| {
        matches!(producer_behind_casts(&graph, var), Some(OpKind::FieldRead { field, ty, .. })
            if is_list_field(field)
                && field.name == "keyword_names_w"
                && is_whole_field_ref(field, ty))
    };
    let is_null = |var: &Variable| match producer_behind_casts(&graph, var) {
        Some(OpKind::ConstNone) => true,
        Some(OpKind::Call { target, .. }) => target
            .path_segments()
            .is_some_and(|segments| segments.last().copied() == Some("null_mut")),
        _ => false,
    };
    let is_list_read = |var: &Variable| {
        matches!(producer_behind_casts(&graph, var), Some(OpKind::FieldRead { field, .. })
            if is_list_field(field))
    };
    // The cap niche an `Option<Vec>` header would store for `None`.
    let is_cap_niche = |var: &Variable| matches!(producer(&graph, var), Some(OpKind::ConstUInt(n)) if *n == usize::MAX as u64);
    let mut null_test = false;
    let mut niche_test = false;
    for op in graph.blocks.iter().flat_map(|block| &block.operations) {
        match &op.kind {
            OpKind::UnaryOp { op, operand, .. } if op == "bool" => {
                null_test |= is_keyword_names_read(operand);
            }
            OpKind::BinOp { op, lhs, rhs, .. } => {
                null_test |= op == "is_" && is_keyword_names_read(lhs) && is_null(rhs);
                niche_test |= (is_list_read(lhs) && is_cap_niche(rhs))
                    || (is_cap_niche(lhs) && is_list_read(rhs));
            }
            _ => {}
        }
    }
    assert!(
        null_test,
        "keyword_names_w is None must test the array pointer for null\n{}",
        graph.dump()
    );
    assert!(
        !niche_test,
        "keyword_names_w has no usize::MAX cap niche\n{}",
        graph.dump()
    );
}
