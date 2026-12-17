use super::simplify_lowered_graph_expanding;
use crate::front::mir::operation::gc_ptr_to_signed;
use crate::front::mir::tests::{field_keys, size_parent};
use crate::front::mir::tuple_field_value_type;
use crate::front::mir::value_type_is_gc_ptr;

use super::harden_duplicate_leaf_metadata;

use super::{
    cast_pointer_marker_op, dont_look_inside_return_token, no_tombstoned_leaves,
    push_cast_ptr_to_int, push_direct_ptradd, push_ptr_to_unsigned_cast,
    scalar_replace_named_struct_aggregates, tyref_to_attr_value_type_for_struct_field,
    tyref_to_value_type,
};

use crate::flowspace::model::Variable;

use crate::model::{
    CallTarget, FieldDescriptor, FrameState, FunctionGraph, LinkArg, OpKind, SpaceOperation,
    ValueType, VecFieldPart,
};

use majit_charon_reader::{Llbc, ullbc::TyRef};

use crate::front::mir::tests::{
    adt_node, boxing_cluster_ctor_new_counts, boxing_cluster_with_nested_header, c_layout,
    calls_leaf, code_struct, control_flow_enum, count_branch_calls, count_method_calls, disc_site,
    empty_llbc, empty_struct_attrs, fixture_item_meta, fixture_llbc, graph_call_leaves, graph_ops,
    i64_field, ident_path, interior_assign, interior_bb, interior_caller, interior_i64,
    interior_local, interior_meta, interior_opaque, interior_place, interior_raw_mut,
    interior_return, interior_struct, interior_use, interior_usize, leftover_fmt_message_paths,
    llbc_with_types, llbc_with_types_and_traits, llbc_with_types_traits, lower_object_fn,
    named_adt, ok_ctor_shape, option_adt_node, option_enum, option_int_arg, option_ok_or_else_site,
    push_fn_const, replace_struct_ctors, result_adt_node, result_enum, rows, same_as_count,
    some_ctor_ops, some_ctor_shape, struct_ctor_graph, struct_ctor_ops, struct_decl, struct_news,
    type_decl_struct, tyref_to_attr_value_type, window_call_leafs, window_empty_generics,
    window_graph_ops, window_llbc, window_local, window_meta, window_mut_u8_ptr, window_opaque_fun,
    window_place, window_shared_slice, window_slice, window_span, window_u8,
    window_unwind_and_return_blocks, window_usize,
};

/// Per-graph simplification after lowering — the model-layer slice of
/// RPython `simplify_graph(graph)` (`simplify.py`), which
/// upstream runs on every freshly built flow graph.  Only the passes
/// the Abort → `RaiseImplicit` fold needs are wired:
///
/// - `eliminate_empty_blocks` (simplify.py) collapses the empty
///   raise block between a discriminant switch's `else
///   unreachable!()` exit and `exceptblock`, exposing the
///   `[Constant(AssertionError), …]` link to the next pass.
/// - `retarget_assert_raise_blocks` points an edge into a bare
///   implicit-raise block at `exceptblock` instead, which is where
///   upstream's flow space puts it and what the next pass matches.
/// - `remove_assertion_errors` (simplify.py) prunes the
///   shouldn't-occur branch and promotes the surviving exit to an
///   unconditional link.
/// - `prune_dead_phis` (`transform_dead_op_vars`, simplify.py)
///   melts the now-dead condition ops — the `__discriminant`
///   FieldRead feeding the dropped exitswitch
///   (`removeassert.py` `remove_asserts` "now melt away the (hopefully) dead
///   operation that compute the condition").  Upstream leaves this to
///   the later backendopt sweep (`backendopt/all.py`); the model
///   layer has no later sweep, so it runs here — see `sweep_dead_vars`
///   below for when.
///
/// `sweep_dead_vars` selects which of the two call sites this is.  The
/// end-of-lowering call passes `true` and runs `prune_dead_phis`
/// unconditionally, as `all_passes` does.  The result-exc pre-pass passes
/// `false`: `rewire_result_exc_call_sites` walks the `Result` diamond by
/// following one `Variable` identity from link args into the target's
/// inputargs, and a `Result` that is dead downstream is exactly what the
/// sweep removes — the walk then fails the whole graph with "block N's exit
/// does not carry the tracked value".  Measured: three `_io` `__init__`
/// graphs stopped lowering, taking the `reader_reset_buf` /
/// `writer_reset_buf` callees they queue with them.  The pre-pass is
/// pyre-only and exists so the diamond matcher sees a pruned discriminant
/// switch; keeping the sweep out of it leaves one sweep per graph, which is
/// what upstream has.
fn simplify_lowered_graph(
    graph: &mut FunctionGraph,
    struct_field_attrs: &std::collections::HashMap<String, Vec<(String, ValueType)>>,
    sweep_dead_vars: bool,
) {
    simplify_lowered_graph_expanding(
        graph,
        struct_field_attrs,
        sweep_dead_vars,
        &|_, _| crate::model::InlineFieldShape::NotInline,
        &std::collections::HashMap::new(),
    )
    .expect("inline-struct expansion is off");
}

/// A missing Charon layout on `GcEntries { length: usize, items: [T; 0] }`
/// still has to place items at the length word rounded up to `T`'s
/// alignment (`array_items_base`). A 4-byte wasm32 word and an 8-aligned
/// `Entry<i64, PyObjectRef>` therefore sit at 8, not 4; a 64-bit word
/// already satisfies that alignment.
#[test]
fn array_field_tail_offset_rounds_length_word_to_element_align() {
    assert_eq!(
        super::Lowering::array_field_tail_offset_fallback(4, Some(8)),
        Some(8)
    );
    assert_eq!(
        super::Lowering::array_field_tail_offset_fallback(8, Some(8)),
        Some(8)
    );
    assert_eq!(
        super::Lowering::array_field_tail_offset_fallback(4, None),
        None
    );
}

/// `get_array_token` uses the actual array type. An 8-aligned source
/// tail must not pick up a 16-aligned `.cast()` dest.
#[test]
fn array_tail_elem_align_prefers_source_array_over_cast_dest() {
    assert_eq!(
        super::Lowering::array_tail_instantiated_elem_align(Some(8), None, Some(16)),
        Some(8)
    );
    assert_eq!(
        super::Lowering::array_tail_instantiated_elem_align(None, Some(8), Some(16)),
        Some(8)
    );
    assert_eq!(
        super::Lowering::array_tail_instantiated_elem_align(None, None, Some(8)),
        Some(8)
    );
}

/// `direct_arrayitems` constructs a pointer to item zero. Unknown
/// items offset stops translation rather than emit a different op.
#[test]
fn unknown_array_items_offset_stops_direct_arrayitems() {
    let err = super::Lowering::array_field_items_offset(None, "GcEntries", "items")
        .expect_err("unknown items offset must stop translation");
    assert!(err.to_string().contains("direct_arrayitems"), "{err}");
    assert_eq!(
        super::Lowering::array_field_items_offset(Some(8), "GcEntries", "items").unwrap(),
        8
    );
}

/// `entries_item_ptr` of `GcEntries<i64, PyObjectRef>` is
/// `addr_of_mut!((*header).items).cast()`. The result is
/// `InteriorPtrRepr` (`rptr.py`): `(array, 0)`, not the items address.
/// `rewrite_op_getinteriorfield` adds `array_items_base` (8 for this
/// `Entry`, pinned by `array_field_items_offset` above).
#[test]
fn entries_item_ptr_gcentries_i64_gcref_items_offset_is_8() {
    use crate::model::{CallTarget, OpKind};
    let path = crate::runtime_names::artifacts::OBJECT_ULLBC;
    let llbc = crate::test_support::load_ullbc(path);
    let name_path = "pyre_object::rordereddict_entries::entries_item_ptr";
    let fd = llbc
        .iter_local_fns()
        .find(|fd| fd.item_meta.name_path_str() == name_path)
        .unwrap_or_else(|| panic!("{name_path} in pyre-object LLBC"));
    let gcref_id = llbc
        .iter_type_decls()
        .find(|td| td.item_meta.name_path_str() == "pyre_object::pyobject::PyObject")
        .unwrap_or_else(|| panic!("PyObject in pyre-object LLBC"))
        .def_id;
    let i64_ty = serde_json::json!({"Scalar": {"Integer": {"Signed": "I64"}}});
    let gcref_ty = serde_json::json!({
        "RawPtr": [
            {
                "Adt": {
                    "id": gcref_id,
                    "generics": {
                        "regions": [],
                        "types": [],
                        "const_generics": [],
                        "trait_refs": []
                    },
                    "builtin": null
                }
            },
            "Mut"
        ]
    });
    let body = crate::front::clause_spec::substituted_unstructured(
        fd,
        llbc,
        &[],
        &[i64_ty, gcref_ty],
        &[],
    )
    .expect("substituted entries_item_ptr body");
    crate::test_support::with_lowering(llbc, |context| {
        // The lowering context's harvested `gc_struct_ids` mark `GcEntries`
        // as a declared `GcArray`, so `*mut Entry` is `InteriorPtrRepr`.
        // `class_identity` names `*mut PyObject` as `OBJECTPTR`
        // (`field_row_lltype`); the registry copy does not carry it.
        let mut struct_fields = context.struct_field_registry();
        let pointee_root = "pyobject::PyObject";
        let identity = crate::front::semantic::ClassIdentity::new(
            majit_ir::descr::StructId::from_canonical(pointee_root),
            pointee_root,
            crate::front::semantic::LayoutKind::ObjectHeaded,
        );
        for key in [
            "PyObject",
            "pyobject::PyObject",
            "pyre_object::pyobject::PyObject",
        ] {
            struct_fields
                .class_identity
                .insert(key.to_string(), Some(identity.clone()));
        }
        let accum = super::AccumulatorFacts::build(llbc, &body);
        let jitdriver_receiver_roots =
            crate::codewriter::jtransform::default_jitdriver_receiver_roots();
        let graph = super::lower_unstructured_with_static_addrs_and_attrs(
            llbc,
            fd,
            &body,
            crate::HostStaticAddrs::default(),
            &jitdriver_receiver_roots,
            &context.struct_field_attrs,
            &struct_fields,
            Default::default(),
            &context.dont_look_inside,
            &context.specialize_memo,
            &std::collections::HashSet::new(),
            &context.tombstoned_leaves,
            &context.gc_struct_ids,
            &context.immutable_fields,
            &context.raw_alloc_flavor_structs,
            &[],
            accum.has_builder,
            &accum,
            &super::RootStackAnalyzer::new(llbc, &super::RootStackState::new(llbc)),
            None,
            true,
            None,
            None,
            None,
            None,
            &context.func_hints,
            crate::front::repr_binding::BindingKey::all_one(),
            None,
            String::new(),
            None,
        )
        .unwrap_or_else(|err| panic!("lower substituted {name_path}: {err:?}"));

        // `*mut Entry` is `rptr.py` `InteriorPtrRepr` (`numitemoffsets > 0`):
        // malloc of `GcStruct('Interior', ('ptr', ARRAY), ('index', Signed))`
        // at index 0 (`rtype_getitem`). `jtransform.py`
        // `rewrite_op_getinteriorfield` adds `array_items_base`, so the
        // items byte offset is not `cast_int_to_ptr` of an interior address
        // (`rewrite_op_direct_ptradd` is raw-only).
        let mut saw_interior = false;
        let mut saw_ptr = false;
        let mut saw_index = false;
        let mut saw_cast = false;
        let mut nonzero_const = None;
        for block in &graph.blocks {
            for op in &block.operations {
                match &op.kind {
                    OpKind::New { owner, .. } if owner == "Interior" => saw_interior = true,
                    OpKind::FieldWrite { field, .. }
                        if field.owner_root.as_deref() == Some("Interior")
                            && field.name == "ptr" =>
                    {
                        saw_ptr = true;
                    }
                    OpKind::FieldWrite { field, .. }
                        if field.owner_root.as_deref() == Some("Interior")
                            && field.name == "index" =>
                    {
                        saw_index = true;
                    }
                    OpKind::Call {
                        target: CallTarget::FunctionPath { segments, .. },
                        ..
                    } if segments
                        .last()
                        .is_some_and(|leaf| leaf == "cast_int_to_ptr") =>
                    {
                        saw_cast = true;
                    }
                    OpKind::ConstInt(n) if *n != 0 => nonzero_const = Some(*n),
                    _ => {}
                }
            }
        }
        assert!(
            saw_interior && saw_ptr && saw_index,
            "entries_item_ptr returns Interior(array, 0); interior={saw_interior} ptr={saw_ptr} index={saw_index}; {}",
            graph.dump()
        );
        assert!(
            !saw_cast,
            "a GcArray item pointer is not cast_int_to_ptr of an interior address"
        );
        assert_eq!(
            nonzero_const, None,
            "the items byte offset is not stored in the interior word, got {nonzero_const:?}"
        );
    });
}

/// `inline_vec_field_part` emits the component read from the SSI
/// local (`ssa.py` `SSA_to_SSI`), not the dominating producer.
#[test]
fn inline_vec_field_part_uses_ssi_local_as_field_read_base() {
    let mut graph = FunctionGraph::new("inline_vec_ssi_base");
    let pred = graph.startblock;
    let target = graph.create_block();
    let base = graph
        .push_op_var(
            pred,
            OpKind::Input {
                name: "holder".into(),
                ty: ValueType::Ref(Some("Holder".into())),
                class_root: None,
                param: None,
            },
            true,
        )
        .unwrap();
    let vec_var = graph.alloc_value_var();
    graph.block_mut(pred).operations.push(SpaceOperation {
        result: Some(vec_var.clone()),
        kind: OpKind::FieldRead {
            base: base.clone(),
            field: FieldDescriptor::new("items", Some("Holder".into())).with_inline_vec(true),
            ty: ValueType::Ref(None),
            pure: true,
        },
    });
    graph.set_goto(pred, target, vec![]);

    let len = super::inline_vec_field_part(
        &mut graph,
        target,
        &vec_var,
        VecFieldPart::Len,
        ValueType::Int,
    )
    .expect("inline vec len read");
    graph.thread_undefined_field_bases();
    let op = graph
        .block(target)
        .operations
        .iter()
        .find(|op| op.result.as_ref() == Some(&len))
        .expect("len FieldRead");
    match &op.kind {
        OpKind::FieldRead {
            base: read_base, ..
        } => {
            assert!(
                graph.variable_defined_in_block(target, read_base),
                "component read base is defined in the use block"
            );
            assert_ne!(
                read_base.id(),
                base.id(),
                "component read does not bind the dominating producer"
            );
        }
        _ => panic!("expected FieldRead, got {:?}", op.kind),
    }
}

/// `match &self.keyword_names_w { Some(names) => names.len() }` passes the
/// GC Option<Vec> FieldRead through a successor phi, then
/// `__cast_instance_intrinsic` onto `Option::Some`. `.len()` is still
/// `{field}.len` (`rptr.py` `InteriorPtrRepr` field-only `parentptrtype`).
#[test]
fn inline_vec_len_retargets_gc_option_field_through_phi_and_cast() {
    let mut graph = FunctionGraph::new("inline_vec_phi_cast");
    let pred = graph.startblock;
    let target = graph.create_block();
    let holder = graph
        .push_op_var(
            pred,
            OpKind::Input {
                name: "arguments".into(),
                ty: ValueType::Ref(Some("argument::Arguments".into())),
                class_root: None,
                param: None,
            },
            true,
        )
        .unwrap();
    let header = graph.alloc_value_var();
    graph.block_mut(pred).operations.push(SpaceOperation {
        result: Some(header.clone()),
        kind: OpKind::FieldRead {
            base: holder.clone(),
            field: FieldDescriptor::new("keyword_names_w", Some("argument::Arguments".into()))
                .with_inline_vec(true)
                .with_owner_declared_gc(Some(true)),
            ty: ValueType::Ref(Some("option::Option<Vec<*mut PyObject>>".into())),
            pure: false,
        },
    });
    let phi = header.copy();
    graph.block_mut(target).inputargs = vec![phi.clone()];
    graph.set_goto(pred, target, vec![header.clone()]);
    let cast = graph.alloc_value_var();
    graph.block_mut(target).operations.push(SpaceOperation {
        result: Some(cast.clone()),
        kind: crate::model::cast_instance_call("option::Option<Vec<*mut PyObject>>::Some", phi),
    });

    let len =
        super::inline_vec_field_part(&mut graph, target, &cast, VecFieldPart::Len, ValueType::Int)
            .expect("GC Option<Vec> Some-arm len");
    graph.thread_undefined_field_bases();
    let op = graph
        .block(target)
        .operations
        .iter()
        .find(|op| op.result.as_ref() == Some(&len))
        .expect("len FieldRead");
    match &op.kind {
        OpKind::FieldRead { field, base, .. } => {
            assert_eq!(field.name, "keyword_names_w");
            assert_eq!(field.vec_part, Some(VecFieldPart::Len));
            assert_eq!(field.owner_declared_gc, Some(true));
            assert!(
                graph.variable_defined_in_block(target, base),
                "Len getfield base is defined in the Some arm"
            );
        }
        other => panic!("expected FieldRead, got {other:?}"),
    }
}

/// `dyn_receiver_data_word` emits FatData from the SSI local, not the
/// dominating producer (`ssa.py` `SSA_to_SSI`).
#[test]
fn dyn_receiver_data_word_uses_ssi_local_as_field_read_base() {
    let mut graph = FunctionGraph::new("dyn_receiver_ssi_base");
    let pred = graph.startblock;
    let target = graph.create_block();
    let base = graph
        .push_op_var(
            pred,
            OpKind::Input {
                name: "strategy".into(),
                ty: ValueType::Ref(Some("Strategy".into())),
                class_root: None,
                param: None,
            },
            true,
        )
        .unwrap();
    let recv = graph.alloc_value_var();
    graph.block_mut(pred).operations.push(SpaceOperation {
        result: Some(recv.clone()),
        kind: OpKind::FieldRead {
            base: base.clone(),
            field: FieldDescriptor::new("imp", Some("Strategy".into()))
                .with_vec_part(VecFieldPart::FatMeta),
            ty: ValueType::Int,
            pure: true,
        },
    });
    graph.set_goto(pred, target, vec![]);

    let data =
        super::emit_dyn_receiver_data_word(&mut graph, target, &recv).expect("fat data word");
    let op = graph
        .block(target)
        .operations
        .iter()
        .find(|op| op.result.as_ref() == Some(&data))
        .expect("FatData FieldRead");
    match &op.kind {
        OpKind::FieldRead {
            base: read_base, ..
        } => {
            assert!(
                graph.variable_defined_in_block(target, read_base),
                "FatData read base is defined in the use block"
            );
            assert_ne!(
                read_base.id(),
                base.id(),
                "FatData read does not bind the dominating producer"
            );
        }
        other => panic!("expected FieldRead, got {other:?}"),
    }
}

/// View `.len()` must not put a predecessor Variable on a consumer
/// link (`FrameState.getoutputargs`, `checkgraph` `definevar`).
#[test]
fn array_view_len_link_operand_is_defined_in_the_consumer_block() {
    let mut graph = FunctionGraph::new("array_view_len_consumer");
    let pred = graph.startblock;
    let consumer = graph.create_block();
    let len_var = graph.alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
    graph.block_mut(pred).operations.push(SpaceOperation {
        result: Some(len_var.clone()),
        kind: OpKind::ConstInt(3),
    });
    graph.set_goto(pred, consumer, vec![]);

    assert!(
        !graph.variable_defined_in_block(consumer, &len_var),
        "predecessor length is not a definition in the consumer"
    );
    let bound = super::bind_array_view_len_in_block(&mut graph, consumer, len_var.clone());
    assert_ne!(
        bound.id(),
        len_var.id(),
        "consumer must not name the predecessor Variable on a link"
    );
    assert!(
        graph.variable_defined_in_block(consumer, &bound),
        "same_as result is defined in the consumer (`checkgraph` definevar)"
    );
    match graph.block(consumer).operations.last().map(|op| &op.kind) {
        Some(OpKind::UnaryOp { op, operand, .. }) if op == "same_as" => {
            assert_eq!(operand.id(), len_var.id());
        }
        other => panic!("expected same_as of the predecessor length, got {other:?}"),
    }
    graph.set_return(consumer, Some(bound.clone()));
    match graph.block(consumer).exits[0].args.as_slice() {
        [LinkArg::Value(v)] => {
            assert!(
                graph.variable_defined_in_block(consumer, v),
                "return link operand is defined in the source block"
            );
            assert_eq!(v.id(), bound.id());
        }
        other => panic!("expected one return value, got {other:?}"),
    }
    let same = super::bind_array_view_len_in_block(&mut graph, pred, len_var.clone());
    assert_eq!(
        same.id(),
        len_var.id(),
        "a length already defined in the block is reused"
    );
}

fn result_flow_llbc() -> Llbc {
    let span = serde_json::json!({"data": {
        "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
    }});
    let meta = |path: &[&str]| {
        serde_json::json!({
            "name": path.iter().map(|seg| serde_json::json!({"Ident": [seg, 0]})).collect::<Vec<_>>(),
            "span": span.clone(),
            "source_text": null,
            "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
            "is_local": false
        })
    };
    let enum_decl = |def_id: u64, path: &[&str], variants: &[(&str, u64, u64)]| {
        serde_json::json!({
            "def_id": def_id,
            "item_meta": meta(path),
            "kind": {"Enum": variants.iter().map(|(name, disc, tvar)| serde_json::json!({
                "name": name,
                "fields": [{"name": null, "ty": {"TypeVar": {"Bound": [0, tvar]}}}],
                "discriminant": {"Scalar": {"Signed": ["Isize", disc.to_string()]}}
            })).collect::<Vec<_>>()},
            "layout": []
        })
    };
    let file = serde_json::json!({
        "charon_version": "0.1.201",
        "has_errors": false,
        "translated": {
            "crate_name": "fixture",
            "type_decls": [
                enum_decl(0, &["core", "result", "Result"], &[("Ok", 0, 0), ("Err", 1, 1)]),
                // `ControlFlow<B, C>`: Continue(C) is variant 0 (type var 1),
                // Break(B) is variant 1 (type var 0).
                enum_decl(1, &["core", "ops", "control_flow", "ControlFlow"], &[("Continue", 0, 1), ("Break", 1, 0)]),
                // Charon `type_by_id` indexes `type_decls` (`Llbc::type_by_id`).
                // `Result<Infallible, i64>` at id 2 so the Ok arg is a
                // named empty enum, not `??adt#99`.
                enum_decl(2, &["core", "convert", "Infallible"], &[]),
            ],
            "fun_decls": [],
            "global_decls": [],
            "trait_decls": [],
            "trait_impls": []
        }
    });
    Llbc::from_slice(file.to_string().as_bytes()).expect("result/controlflow llbc")
}

fn branch_adt_ty(def_id: u64, args: &[serde_json::Value]) -> TyRef {
    serde_json::from_value(serde_json::json!({
        "Adt": {
            "id": def_id,
            "generics": {"regions": [], "types": args, "const_generics": [], "trait_refs": []}
        }
    }))
    .expect("adt ty")
}

fn branch_graph(payloads: crate::model::ResultBranchPayloads) -> FunctionGraph {
    let mut graph = FunctionGraph::new("result_branch_payload");
    let entry = graph.startblock;
    let operand = graph
        .push_op_var(entry, OpKind::ConstInt(1), true)
        .expect("operand");
    let result = graph
        .push_op_var(
            entry,
            OpKind::Call {
                target: CallTarget::method("branch", Some("core::result::Result".into()))
                    .with_branch_payloads(payloads),
                args: vec![LinkArg::Value(operand)],
                result_ty: ValueType::Ref(Some("core::ops::control_flow::ControlFlow".into())),
            },
            true,
        )
        .expect("branch");
    graph.set_return(entry, Some(result));
    graph
}

fn payload_field_tys(graph: &FunctionGraph) -> (Vec<ValueType>, Vec<ValueType>) {
    let mut reads = Vec::new();
    let mut writes = Vec::new();
    for op in graph
        .blocks
        .iter()
        .flat_map(|block| block.operations.iter())
    {
        match &op.kind {
            OpKind::FieldRead { field, ty, .. } if field.name == "__pos_0" => {
                reads.push(ty.clone());
            }
            OpKind::FieldWrite { field, ty, .. } if field.name == "__pos_0" => {
                writes.push(ty.clone());
            }
            _ => {}
        }
    }
    (reads, writes)
}

#[test]
fn result_branch_match_uses_int_payloads_from_the_type_decls() {
    let i64_ty = serde_json::json!({"Scalar": {"Integer": {"Signed": "I64"}}});
    let u8_ty = serde_json::json!({"Scalar": {"Integer": {"Unsigned": "U8"}}});
    let llbc = result_flow_llbc();
    let result_ty = branch_adt_ty(0, &[i64_ty.clone(), u8_ty.clone()]);
    // ControlFlow<B, C = U8, I64>: Break is B, Continue is C.
    let flow_ty = branch_adt_ty(1, &[u8_ty, i64_ty]);
    let tombstoned = std::collections::HashSet::new();
    let payloads = crate::model::ResultBranchPayloads {
        ok: super::adt_variant_payload_type(
            &result_ty,
            "Ok",
            &llbc,
            &tombstoned,
            &super::harvest_declared_gc_facts(&llbc).gc_struct_ids(),
            &std::collections::HashSet::<String>::new(),
            None,
        ),
        err: super::adt_variant_payload_type(
            &result_ty,
            "Err",
            &llbc,
            &tombstoned,
            &super::harvest_declared_gc_facts(&llbc).gc_struct_ids(),
            &std::collections::HashSet::<String>::new(),
            None,
        ),
        continue_ty: super::adt_variant_payload_type(
            &flow_ty,
            "Continue",
            &llbc,
            &tombstoned,
            &super::harvest_declared_gc_facts(&llbc).gc_struct_ids(),
            &std::collections::HashSet::<String>::new(),
            None,
        ),
        break_ty: super::adt_variant_payload_type(
            &flow_ty,
            "Break",
            &llbc,
            &tombstoned,
            &super::harvest_declared_gc_facts(&llbc).gc_struct_ids(),
            &std::collections::HashSet::<String>::new(),
            None,
        ),
        ..Default::default()
    };
    assert_eq!(payloads.ok, Some(ValueType::Int));
    assert_eq!(payloads.err, Some(ValueType::Unsigned));
    assert_eq!(payloads.continue_ty, Some(ValueType::Int));
    assert_eq!(payloads.break_ty, Some(ValueType::Unsigned));
    let mut graph = branch_graph(payloads);
    super::lower_result_branch_to_control_flow(&mut graph);
    let (reads, writes) = payload_field_tys(&graph);
    assert_eq!(reads, vec![ValueType::Int, ValueType::Unsigned]);
    assert_eq!(writes, vec![ValueType::Int, ValueType::Unsigned]);
}

/// `Result<RefCell<i64>, _>::Ok` with harvested intern rows of the cell:
/// [`adt_variant_payload_type`] and ordinary payload classification share
/// the cell class (`Ref`), the same `lltypes[index]` both sites read
/// (`rtuple.py` `TupleRepr.getitem_internal`).
#[test]
fn adt_variant_payload_type_shares_layout_present_refcell_with_ordinary_payload() {
    let i64_ty = serde_json::json!({"Scalar": {"Integer": {"Signed": "I64"}}});
    let named_field = |name: &str| {
        serde_json::json!({
            "name": name,
            "ty": i64_ty.clone(),
            "attr_info": null
        })
    };
    let llbc = llbc_with_types(
        "fixture",
        vec![
            result_enum(0),
            type_decl_struct(
                1,
                &["core", "cell", "RefCell"],
                vec![named_field("borrow"), named_field("value")],
            ),
        ],
        vec![],
    );
    let refcell_ty = TyRef::Other(named_adt(1, vec![i64_ty.clone()]).into());
    let result_ty = branch_adt_ty(0, &[named_adt(1, vec![i64_ty.clone()]), i64_ty]);
    let tombstoned = std::collections::HashSet::new();
    let gc = super::harvest_declared_gc_facts(&llbc).gc_struct_ids();
    let raw = std::collections::HashSet::<String>::new();
    let mut registry = crate::front::semantic::StructFieldRegistry::default();
    registry.fields.insert(
        "cell::RefCell".to_string(),
        rows(&[("borrow", "i64"), ("value", "i64")]),
    );
    let ordinary = super::tyref_enum_payload_value_type(
        &refcell_ty,
        &llbc,
        &tombstoned,
        &gc,
        &raw,
        Some(&registry),
    );
    let via_variant = super::adt_variant_payload_type(
        &result_ty,
        "Ok",
        &llbc,
        &tombstoned,
        &gc,
        &raw,
        Some(&registry),
    );
    assert!(
        matches!(ordinary, ValueType::Ref(_)),
        "layout-present RefCell with registry is Ref, got {ordinary:?}"
    );
    assert_eq!(via_variant, Some(ordinary));
}

/// Harvested `RefCell<i64>` intern rows (`borrow`, `value`): the
/// `dont_look_inside` FUNC.RESULT token and ordinary return lowering
/// share the cell class (`Ref`). `call.py` `CallControl.getcalldescr`
/// requires `RESULT == FUNC.RESULT`.
#[test]
fn dont_look_inside_return_token_shares_layout_present_refcell_with_ordinary_return() {
    let i64_ty = serde_json::json!({"Scalar": {"Integer": {"Signed": "I64"}}});
    let named_field = |name: &str| {
        serde_json::json!({
            "name": name,
            "ty": i64_ty.clone(),
            "attr_info": null
        })
    };
    let llbc = llbc_with_types(
        "fixture",
        vec![type_decl_struct(
            0,
            &["core", "cell", "RefCell"],
            vec![named_field("borrow"), named_field("value")],
        )],
        vec![],
    );
    let refcell_ty = TyRef::Other(named_adt(0, vec![i64_ty]).into());
    let tombstoned = std::collections::HashSet::new();
    let gc = super::harvest_declared_gc_facts(&llbc).gc_struct_ids();
    let raw = std::collections::HashSet::<String>::new();
    let mut registry = crate::front::semantic::StructFieldRegistry::default();
    registry.fields.insert(
        "cell::RefCell".to_string(),
        rows(&[("borrow", "i64"), ("value", "i64")]),
    );
    let ordinary = super::tyref_to_value_type_with(
        &refcell_ty,
        &llbc,
        &tombstoned,
        &gc,
        &raw,
        Some(&registry),
    );
    let token = dont_look_inside_return_token(
        &refcell_ty,
        &llbc,
        crate::ErrorCarrierSpec::default(),
        &gc,
        &raw,
        Some(&registry),
    );
    assert!(
        matches!(&ordinary, ValueType::Ref(Some(root)) if root.contains("RefCell")),
        "layout-present RefCell ordinary return is the cell class, got {ordinary:?}"
    );
    assert_eq!(
        token.as_deref(),
        Some("ref"),
        "dont_look_inside FUNC.RESULT of a layout-present RefCell is Ref, got {token:?}"
    );
}

/// Harvested intern rows: stub FUNC.RESULT (`collect_unsafe_fn_stubs`)
/// and field-layout spelling of a `RefCell<i64>` agree with ordinary
/// lowering (`Ref` / cell class). `call.py` `CallControl.getcalldescr`
/// requires `RESULT == FUNC.RESULT`.
#[test]
fn harvested_refcell_stub_token_and_field_layout_agree_with_ordinary() {
    let i64_ty = serde_json::json!({"Scalar": {"Integer": {"Signed": "I64"}}});
    let named_field = |name: &str| {
        serde_json::json!({
            "name": name,
            "ty": i64_ty.clone(),
            "attr_info": null
        })
    };
    let refcell_output = named_adt(0, vec![i64_ty.clone()]);
    let fun = serde_json::json!({
        "def_id": 0,
        "item_meta": {
            "name": [{"Ident": ["fixture", 0]}, {"Ident": ["cell_result", 0]}],
            "span": {"data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}},
            "source_text": null,
            "attr_info": {"attributes": [], "inline": null, "rename": null, "public": false},
            "is_local": true
        },
        "signature": {"is_unsafe": true, "inputs": [], "output": refcell_output},
        "body": "Opaque"
    });
    let llbc = llbc_with_types(
        "fixture",
        vec![type_decl_struct(
            0,
            &["core", "cell", "RefCell"],
            vec![named_field("borrow"), named_field("value")],
        )],
        vec![fun],
    );
    let refcell_ty = TyRef::Other(named_adt(0, vec![i64_ty]).into());
    let tombstoned = std::collections::HashSet::new();
    let gc = super::harvest_declared_gc_facts(&llbc).gc_struct_ids();
    let raw = std::collections::HashSet::<String>::new();
    let mut registry = crate::front::semantic::StructFieldRegistry::default();
    registry.fields.insert(
        "cell::RefCell".to_string(),
        rows(&[("borrow", "i64"), ("value", "i64")]),
    );
    let ordinary = super::tyref_to_value_type_with(
        &refcell_ty,
        &llbc,
        &tombstoned,
        &gc,
        &raw,
        Some(&registry),
    );
    let token = dont_look_inside_return_token(
        &refcell_ty,
        &llbc,
        crate::ErrorCarrierSpec::default(),
        &gc,
        &raw,
        Some(&registry),
    );
    let layout =
        super::tyref_to_field_layout_string(&refcell_ty, &llbc, &gc, &raw, Some(&registry));
    let stubs = super::collect_unsafe_fn_stubs_from_llbc(
        &llbc,
        &gc,
        crate::ErrorCarrierSpec::default(),
        &raw,
        Some(&registry),
    );
    assert!(
        matches!(&ordinary, ValueType::Ref(Some(root)) if root.contains("RefCell")),
        "layout-present RefCell ordinary return is the cell class, got {ordinary:?}"
    );
    assert_eq!(
        token.as_deref(),
        Some("ref"),
        "dont_look_inside FUNC.RESULT of a layout-present RefCell is Ref, got {token:?}"
    );
    assert!(
        layout.contains("RefCell"),
        "field layout of a layout-present RefCell is the cell class, got {layout}"
    );
    let stub_token = stubs.iter().find_map(|(segments, _, tok, _, _, _, _)| {
        segments
            .last()
            .is_some_and(|leaf| leaf == "cell_result")
            .then_some(tok.as_deref())
    });
    if let Some(stub_token) = stub_token {
        assert_eq!(
            stub_token,
            token.as_deref(),
            "collected stub FUNC.RESULT matches ordinary dont_look_inside token"
        );
    }
}

#[test]
fn charon_never_value_wrapper_renders_as_never_type() {
    let llbc = result_flow_llbc();
    let never = serde_json::json!({"Value": [7, "Never"]});
    assert_eq!(
        super::charon_type_value_to_ast_string(&never, &llbc, 0),
        "Never"
    );
}

#[test]
fn result_branch_break_pos0_uses_ensured_variant_struct_id() {
    use crate::codewriter::call::StructLayoutTable;
    use std::cell::RefCell;
    use std::collections::HashMap;
    use std::rc::Rc;

    let i64_ty = serde_json::json!({"Scalar": {"Integer": {"Signed": "I64"}}});
    let u8_ty = serde_json::json!({"Scalar": {"Integer": {"Unsigned": "U8"}}});
    let llbc = result_flow_llbc();
    let result_ty = branch_adt_ty(0, &[i64_ty.clone(), u8_ty.clone()]);
    let flow_ty = branch_adt_ty(1, &[u8_ty, i64_ty]);
    let tombstoned = std::collections::HashSet::new();
    let gc = super::harvest_declared_gc_facts(&llbc).gc_struct_ids();
    let raw = std::collections::HashSet::<String>::new();
    let layouts: StructLayoutTable = Rc::new(RefCell::new(HashMap::new()));
    let continue_vsid = super::stamp_enum_variant_instance_layout(
        &llbc,
        &flow_ty,
        "Continue",
        &tombstoned,
        &gc,
        &raw,
        &layouts,
    )
    .expect("Continue instance")
    .expect("Continue vsid");
    let break_vsid = super::stamp_enum_variant_instance_layout(
        &llbc,
        &flow_ty,
        "Break",
        &tombstoned,
        &gc,
        &raw,
        &layouts,
    )
    .expect("Break instance")
    .expect("Break vsid");
    let ok_vsid = super::stamp_enum_variant_instance_layout(
        &llbc,
        &result_ty,
        "Ok",
        &tombstoned,
        &gc,
        &raw,
        &layouts,
    )
    .expect("Ok instance")
    .expect("Ok vsid");
    let err_vsid = super::stamp_enum_variant_instance_layout(
        &llbc,
        &result_ty,
        "Err",
        &tombstoned,
        &gc,
        &raw,
        &layouts,
    )
    .expect("Err instance")
    .expect("Err vsid");
    let row = |vsid: majit_ir::descr::StructId| {
        let table = layouts.borrow();
        let layout = table.get(&vsid).expect("ensured layout");
        layout
            .fields
            .iter()
            .map(|field| (field.name.clone(), field.offset))
            .collect::<Vec<_>>()
    };
    let continue_row = row(continue_vsid);
    let break_row = row(break_vsid);
    assert_eq!(continue_row[0], ("__discriminant".to_string(), 0));
    assert!(
        continue_row
            .iter()
            .any(|(name, off)| name == "__pos_0" && *off > 0),
        "Continue layout {continue_row:?}"
    );
    assert_eq!(break_row[0], ("__discriminant".to_string(), 0));
    assert!(
        break_row
            .iter()
            .any(|(name, off)| name == "__pos_0" && *off > 0),
        "Break layout {break_row:?}"
    );
    let payloads = crate::model::ResultBranchPayloads {
        ok: super::adt_variant_payload_type(&result_ty, "Ok", &llbc, &tombstoned, &gc, &raw, None),
        err: super::adt_variant_payload_type(
            &result_ty,
            "Err",
            &llbc,
            &tombstoned,
            &gc,
            &raw,
            None,
        ),
        continue_ty: super::adt_variant_payload_type(
            &flow_ty,
            "Continue",
            &llbc,
            &tombstoned,
            &gc,
            &raw,
            None,
        ),
        break_ty: super::adt_variant_payload_type(
            &flow_ty,
            "Break",
            &llbc,
            &tombstoned,
            &gc,
            &raw,
            None,
        ),
        continue_vsid: Some(continue_vsid),
        break_vsid: Some(break_vsid),
        ok_vsid: Some(ok_vsid),
        err_vsid: Some(err_vsid),
    };
    let mut graph = branch_graph(payloads);
    super::lower_result_branch_to_control_flow(&mut graph);
    let mut break_pos0 = None;
    let mut continue_pos0 = None;
    for op in graph
        .blocks
        .iter()
        .flat_map(|block| block.operations.iter())
    {
        if let OpKind::FieldWrite { field, .. } = &op.kind
            && field.name == "__pos_0"
        {
            let owner = field.owner_root.as_deref().unwrap_or("");
            if owner.ends_with("::Break") {
                break_pos0 = field.owner_id;
            } else if owner.ends_with("::Continue") {
                continue_pos0 = field.owner_id;
            }
        }
    }
    assert_eq!(break_pos0, Some(break_vsid));
    assert_eq!(continue_pos0, Some(continue_vsid));
}

/// Synthetic raw/C-layout form, not production Utf16Or32Form.
fn utf16or32form_shaped_flow_llbc() -> Llbc {
    utf16or32form_shaped_flow_llbc_with(true)
}

fn utf16or32form_shaped_flow_llbc_with(raw: bool) -> Llbc {
    let span = serde_json::json!({"data": {
        "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
    }});
    let meta = |path: &[&str]| {
        serde_json::json!({
            "name": path.iter().map(|seg| serde_json::json!({"Ident": [seg, 0]})).collect::<Vec<_>>(),
            "span": span.clone(),
            "source_text": null,
            "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
            "is_local": false
        })
    };
    let bool_ty = serde_json::json!({"Scalar": "Bool"});
    let u8_ty = serde_json::json!({"Scalar": {"Integer": {"Unsigned": "U8"}}});
    let mut form = type_decl_struct(
        2,
        &["type_methods", "Utf16Or32Form"],
        vec![
            serde_json::json!({"name": "is32", "ty": bool_ty.clone(), "attr_info": null}),
            serde_json::json!({"name": "order", "ty": u8_ty, "attr_info": null}),
            serde_json::json!({"name": "bom", "ty": bool_ty, "attr_info": null}),
        ],
    );
    let mut value = serde_json::json!({
        "size": 3,
        "align": 1,
        "variant_layouts": [{"field_offsets": [0, 1, 2]}],
    });
    if raw {
        value["repr"] = serde_json::json!({"repr_algo": "C", "transparent": false});
    }
    form["layout"] = serde_json::json!([{
        "key": "",
        "value": value
    }]);
    let flow = serde_json::json!({
        "def_id": 0,
        "item_meta": meta(&["core", "ops", "control_flow", "ControlFlow"]),
        "kind": {"Enum": [
            {
                "name": "Continue",
                "fields": [{"name": null, "ty": {"TypeVar": {"Bound": [0, 1]}}, "attr_info": null}],
                "discriminant": {"Scalar": {"Signed": ["Isize", "0"]}}
            },
            {
                "name": "Break",
                "fields": [{"name": null, "ty": {"TypeVar": {"Bound": [0, 0]}}, "attr_info": null}],
                "discriminant": {"Scalar": {"Signed": ["Isize", "1"]}}
            }
        ]},
        "layout": []
    });
    llbc_with_types("fixture", vec![flow, option_enum(1), form], vec![])
}

/// Stamping a concrete variant whose payload is a by-value struct
/// (`Utf16Or32Form`-shaped) must emit intern's FieldRow list: the
/// logical `__pos_0` with no ExactLayout offset (so residual
/// `getattr(STRUCT, __pos_0)` still hits the layout) plus the dotted
/// leaves (`lltypesystem/lltype.py` Struct inlined substructure /
/// `heaptracker.all_fielddescrs`).
#[test]
fn enum_variant_instance_layout_stamps_by_value_struct_dotted_leaves() {
    use crate::codewriter::call::StructLayoutTable;
    use std::cell::RefCell;
    use std::collections::HashMap;
    use std::rc::Rc;

    let u8_ty = serde_json::json!({"Scalar": {"Integer": {"Unsigned": "U8"}}});
    let form_node = named_adt(2, vec![]);
    let llbc = utf16or32form_shaped_flow_llbc();
    let flow_ty = branch_adt_ty(0, &[u8_ty, form_node.clone()]);
    let option_ty: TyRef =
        serde_json::from_value(option_adt_node(1, form_node.clone())).expect("Option<Form>");
    let form_ty: TyRef = serde_json::from_value(form_node).expect("Form");
    let tombstoned = std::collections::HashSet::new();
    let gc = super::harvest_declared_gc_facts(&llbc).gc_struct_ids();
    let raw = std::collections::HashSet::<String>::new();
    let layouts: StructLayoutTable = Rc::new(RefCell::new(HashMap::new()));
    let continue_vsid = super::stamp_enum_variant_instance_layout(
        &llbc,
        &flow_ty,
        "Continue",
        &tombstoned,
        &gc,
        &raw,
        &layouts,
    )
    .expect("Continue instance")
    .expect("Continue vsid");
    let some_vsid = super::stamp_enum_variant_instance_layout(
        &llbc,
        &option_ty,
        "Some",
        &tombstoned,
        &gc,
        &raw,
        &layouts,
    )
    .expect("Some instance")
    .expect("Some vsid");
    let names = |vsid: majit_ir::descr::StructId| {
        let table = layouts.borrow();
        let layout = table.get(&vsid).expect("ensured layout");
        layout
            .fields
            .iter()
            .map(|field| (field.name.clone(), field.offset))
            .collect::<Vec<_>>()
    };
    let assert_dotted = |vsid: majit_ir::descr::StructId, label: &str| {
        let row = names(vsid);
        assert_eq!(
            row[0],
            ("__discriminant".to_string(), 0),
            "{label}: {row:?}"
        );
        for (leaf, off) in [
            ("__pos_0.is32", 8u64),
            ("__pos_0.order", 9),
            ("__pos_0.bom", 10),
        ] {
            assert!(
                row.iter()
                    .any(|(name, got)| name == leaf && *got == off as usize),
                "{label} missing {leaf}@{off}: {row:?}"
            );
        }
        // Intern keeps the logical `__pos_0` FieldRow without an
        // ExactLayout offset; `from_type_strings` still lists it.
        assert!(
            row.iter().any(|(name, _)| name == "__pos_0"),
            "{label} intern getattr residual __pos_0: {row:?}"
        );
        let table = layouts.borrow();
        let layout = table.get(&vsid).expect("ensured layout");
        assert!(
            layout
                .fields
                .iter()
                .any(|field| field.name == "__pos_0.is32"),
            "{label} fielddescrof __pos_0.is32: {row:?}"
        );
    };
    assert_dotted(continue_vsid, "Continue");
    assert_dotted(some_vsid, "Some");

    let owner = "ops::control_flow::ControlFlow<u8,type_methods::Utf16Or32Form>::Continue";
    let specs = [super::InlineVariantField {
        owner: owner.to_string(),
        owner_is_gc: true,
        field: "__pos_0".to_string(),
        payload_offset: 8,
        payload_ty: form_ty.clone(),
    }];
    let crate::model::InlineFieldShape::Inline(expansion) = super::expand_inline_field(
        &llbc,
        &tombstoned,
        &gc,
        &raw,
        &specs,
        owner,
        "__pos_0",
        None,
    ) else {
        panic!("expand __pos_0 of stamped Continue");
    };
    let table = layouts.borrow();
    let stamped = table.get(&continue_vsid).expect("Continue layout");
    for leaf in &expansion.leaves {
        let dotted = format!("__pos_0.{}{}", leaf.super_path, leaf.field.name);
        assert!(
            stamped.fields.iter().any(|field| field.name == dotted),
            "stamped layout missing expanded {dotted}: {:?}",
            stamped
                .fields
                .iter()
                .map(|field| field.name.as_str())
                .collect::<Vec<_>>()
        );
    }
    drop(table);

    let mut graph = FunctionGraph::new("stamp_inline_payload_expand");
    let entry = graph.startblock;
    let dst = graph.alloc_value_var();
    let src = graph.alloc_value_var();
    graph.block_mut(entry).inputargs = vec![dst.clone(), src.clone()];
    graph.push_op_var(
        entry,
        OpKind::FieldWrite {
            base: dst,
            field: FieldDescriptor::new("__pos_0", Some(owner.into()))
                .with_owner_id(Some(continue_vsid)),
            value: LinkArg::Value(src),
            ty: ValueType::Ref(None),
        },
        false,
    );
    graph.set_return(entry, None);
    let expand = |field_owner: &str, field: &str| {
        super::expand_inline_field(
            &llbc,
            &tombstoned,
            &gc,
            &raw,
            &specs,
            field_owner,
            field,
            None,
        )
    };
    super::simplify_lowered_graph_expanding(
        &mut graph,
        &std::collections::HashMap::new(),
        true,
        &std::collections::HashSet::new(),
        &expand,
        &std::collections::HashMap::new(),
    )
    .expect("final expanding simplify");
    let writes: Vec<String> = graph
        .blocks
        .iter()
        .flat_map(|block| block.operations.iter())
        .filter_map(|op| match &op.kind {
            OpKind::FieldWrite { field, .. } => Some(field.name.clone()),
            _ => None,
        })
        .collect();
    assert!(
        writes.iter().all(|name| name != "__pos_0"),
        "expanding simplify must not leave __pos_0: {writes:?}"
    );
    for leaf in ["__pos_0.is32", "__pos_0.order", "__pos_0.bom"] {
        assert!(
            writes.iter().any(|name| name == leaf),
            "expanding simplify writes {leaf}: {writes:?}"
        );
        let table = layouts.borrow();
        let stamped = table.get(&continue_vsid).expect("Continue layout");
        assert!(
            stamped.fields.iter().any(|field| field.name == *leaf),
            "stamped layout resolves {leaf} after simplify"
        );
    }
}

fn c_struct_layout(size: u64, align: u64, field_offsets: Vec<u64>) -> serde_json::Value {
    serde_json::json!([{
        "key": "",
        "value": {
            "size": size,
            "align": align,
            "variant_layouts": [{"field_offsets": field_offsets}],
            "repr": {"repr_algo": "C", "transparent": false}
        }
    }])
}

fn pair_of_by_value_structs_llbc() -> Llbc {
    let u8_ty = serde_json::json!({"Scalar": {"Integer": {"Unsigned": "U8"}}});
    let bool_ty = serde_json::json!({"Scalar": "Bool"});
    let span = serde_json::json!({"data": {
        "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
    }});
    let mut left = type_decl_struct(
        1,
        &["type_methods", "FormA"],
        vec![
            serde_json::json!({"name": "is32", "ty": bool_ty.clone(), "attr_info": null}),
            serde_json::json!({"name": "order", "ty": u8_ty.clone(), "attr_info": null}),
        ],
    );
    left["layout"] = c_struct_layout(2, 1, vec![0, 1]);
    let mut right = type_decl_struct(
        2,
        &["type_methods", "FormB"],
        vec![
            serde_json::json!({"name": "bom", "ty": bool_ty, "attr_info": null}),
            serde_json::json!({"name": "order", "ty": u8_ty, "attr_info": null}),
        ],
    );
    right["layout"] = c_struct_layout(2, 1, vec![0, 1]);
    let pair = serde_json::json!({
        "def_id": 0,
        "item_meta": {
            "name": [
                {"Ident": ["fixture", 0]},
                {"Ident": ["Pair", 0]}
            ],
            "span": span,
            "source_text": null,
            "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
            "is_local": false
        },
        "kind": {"Enum": [
            {
                "name": "Both",
                "fields": [
                    {"name": null, "ty": {"TypeVar": {"Bound": [0, 0]}}, "attr_info": null},
                    {"name": null, "ty": {"TypeVar": {"Bound": [0, 1]}}, "attr_info": null}
                ],
                "discriminant": {"Scalar": {"Signed": ["Isize", "0"]}}
            }
        ]},
        "layout": []
    });
    llbc_with_types("fixture", vec![pair, left, right], vec![])
}

fn align16_option_llbc() -> Llbc {
    let u64_ty = serde_json::json!({"Scalar": {"Integer": {"Unsigned": "U64"}}});
    let mut align16 = type_decl_struct(
        1,
        &["fixture", "Align16"],
        vec![
            serde_json::json!({"name": "lo", "ty": u64_ty.clone(), "attr_info": null}),
            serde_json::json!({"name": "hi", "ty": u64_ty, "attr_info": null}),
        ],
    );
    align16["layout"] = c_struct_layout(16, 16, vec![0, 8]);
    llbc_with_types("fixture", vec![option_enum(0), align16], vec![])
}

/// Two by-value struct payloads in one variant must not share offset 8
/// (`get_field_token`). The intern helper declines a multi-field by-value
/// layout rather than overlapping the dotted leaves.
#[test]
fn enum_variant_instance_layout_declines_two_field_by_value_payload() {
    use crate::codewriter::call::StructLayoutTable;
    use std::cell::RefCell;
    use std::collections::HashMap;
    use std::rc::Rc;

    let llbc = pair_of_by_value_structs_llbc();
    let pair_ty = branch_adt_ty(0, &[named_adt(1, vec![]), named_adt(2, vec![])]);
    let tombstoned = std::collections::HashSet::new();
    let gc = super::harvest_declared_gc_facts(&llbc).gc_struct_ids();
    let raw = std::collections::HashSet::<String>::new();
    let layouts: StructLayoutTable = Rc::new(RefCell::new(HashMap::new()));
    let vsid = super::stamp_enum_variant_instance_layout(
        &llbc,
        &pair_ty,
        "Both",
        &tombstoned,
        &gc,
        &raw,
        &layouts,
    )
    .expect("Both instance id");
    let table = layouts.borrow();
    match vsid.as_ref().and_then(|id| table.get(id)) {
        None => {}
        Some(layout) => {
            let mut offsets: Vec<usize> = layout
                .fields
                .iter()
                .filter(|field| field.name != "__discriminant")
                .map(|field| field.offset)
                .collect();
            offsets.sort_unstable();
            let unique = {
                let mut seen = offsets.clone();
                seen.dedup();
                seen
            };
            assert_eq!(
                offsets,
                unique,
                "two-field by-value variant must decline or use distinct offsets: {:?}",
                layout
                    .fields
                    .iter()
                    .map(|field| (field.name.as_str(), field.offset))
                    .collect::<Vec<_>>()
            );
            let payload = layout
                .fields
                .iter()
                .filter(|field| field.name != "__discriminant")
                .filter(|field| field.offset == 8)
                .count();
            assert!(
                payload <= 1,
                "two-field by-value variant overlapped at payload 8: {:?}",
                layout
                    .fields
                    .iter()
                    .map(|field| (field.name.as_str(), field.offset))
                    .collect::<Vec<_>>()
            );
        }
    }
}

/// A sole by-value payload whose align is 16 begins at 16, not 8
/// (`get_field_token`).
#[test]
fn enum_variant_instance_layout_aligns_payload_past_discriminant() {
    use crate::codewriter::call::StructLayoutTable;
    use std::cell::RefCell;
    use std::collections::HashMap;
    use std::rc::Rc;

    let form_node = named_adt(1, vec![]);
    let llbc = align16_option_llbc();
    let option_ty: TyRef =
        serde_json::from_value(option_adt_node(0, form_node)).expect("Option<Align16>");
    let tombstoned = std::collections::HashSet::new();
    let gc = super::harvest_declared_gc_facts(&llbc).gc_struct_ids();
    let raw = std::collections::HashSet::<String>::new();
    let layouts: StructLayoutTable = Rc::new(RefCell::new(HashMap::new()));
    let vsid = super::stamp_enum_variant_instance_layout(
        &llbc,
        &option_ty,
        "Some",
        &tombstoned,
        &gc,
        &raw,
        &layouts,
    )
    .expect("Some instance")
    .expect("Some vsid");
    let table = layouts.borrow();
    let layout = table.get(&vsid).expect("Some layout");
    let row: Vec<(String, usize)> = layout
        .fields
        .iter()
        .map(|field| (field.name.clone(), field.offset))
        .collect();
    assert_eq!(row[0], ("__discriminant".to_string(), 0), "{row:?}");
    assert!(
        row.iter()
            .any(|(name, off)| name == "__pos_0.lo" && *off == 16),
        "align-16 payload starts at 16: {row:?}"
    );
    assert!(
        row.iter()
            .any(|(name, off)| name == "__pos_0.hi" && *off == 24),
        "align-16 second leaf at 24: {row:?}"
    );
}

/// `render_adt_type_args` peels `&T` except raw storage, so
/// `Option<&Form>` of an ordinary instance shares intern's `Option<Form>`
/// vsid; the payload is the `InstanceRepr` pointer row, and the stamper
/// recovers the same rows intern registered.
#[test]
fn enum_variant_instance_layout_stamps_ref_wrapped_payload_as_intern_pointer() {
    use crate::codewriter::call::StructLayoutTable;
    use majit_charon_reader::ullbc::TypeDeclKind;
    use majit_ir::descr::ArrayFlag;
    use std::cell::RefCell;
    use std::collections::HashMap;
    use std::rc::Rc;

    let form_node = named_adt(2, vec![]);
    let llbc = utf16or32form_shaped_flow_llbc_with(false);
    let option_node = option_adt_node(1, form_node.clone());
    let form_ref = serde_json::json!({"Ref": ["Erased", form_node.clone(), "Shared"]});
    let option_ref_node = option_adt_node(1, form_ref);
    let option_ty: TyRef = serde_json::from_value(option_node.clone()).expect("Option<Form>");
    let option_ref_ty: TyRef =
        serde_json::from_value(option_ref_node.clone()).expect("Option<&Form>");
    let option_adt = option_node
        .get("Adt")
        .and_then(serde_json::Value::as_object)
        .cloned()
        .expect("Option<Form> Adt");
    let option_ref_adt = option_ref_node
        .get("Adt")
        .and_then(serde_json::Value::as_object)
        .cloned()
        .expect("Option<&Form> Adt");
    let tombstoned = std::collections::HashSet::new();
    let gc = super::harvest_declared_gc_facts(&llbc).gc_struct_ids();
    let raw = std::collections::HashSet::<String>::new();
    let by_value_vsid = super::concrete_adt_struct_id(
        majit_ir::descr::StructId::from_canonical("option::Option::Some"),
        Some(&option_adt),
        &llbc,
        &tombstoned,
    );
    let ref_vsid = super::concrete_adt_struct_id(
        majit_ir::descr::StructId::from_canonical("option::Option::Some"),
        Some(&option_ref_adt),
        &llbc,
        &tombstoned,
    );
    assert_eq!(
        ref_vsid, by_value_vsid,
        "render_adt_type_args peels shared & onto intern's Option<Form> vsid"
    );

    let td = llbc.type_by_id(1).expect("Option");
    let TypeDeclKind::Enum(variants) = &td.kind else {
        panic!("Option is an enum");
    };
    let some_idx = variants
        .iter()
        .position(|variant| variant.name == "Some")
        .expect("Some");
    let ref_args = super::render_adt_type_args(&option_ref_adt, &llbc, 0, &tombstoned);
    let intern_args = super::render_adt_type_args(&option_adt, &llbc, 0, &tombstoned);

    let word = crate::layout::target_word_size();
    let assert_intern_pointer = |layouts: &StructLayoutTable, vsid, label: &str| {
        let table = layouts.borrow();
        let layout = table.get(&vsid).expect(label);
        let names: Vec<&str> = layout
            .fields
            .iter()
            .map(|field| field.name.as_str())
            .collect();
        assert_eq!(names[0], "__discriminant", "{label}: {names:?}");
        assert!(
            names.iter().any(|name| *name == "__pos_0"),
            "{label} intern getattr residual __pos_0: {names:?}"
        );
        assert!(
            names.iter().all(|name| !name.starts_with("__pos_0.")),
            "{label} instance payload has no dotted leaves: {names:?}"
        );
        let pos0 = layout
            .fields
            .iter()
            .find(|field| field.name == "__pos_0")
            .expect(label);
        assert_eq!(pos0.flag, ArrayFlag::Pointer, "{label}: {pos0:?}");
        assert_eq!(pos0.size, word, "{label}: {pos0:?}");
        assert_eq!(layout.size, 2 * word, "{label} size={}", layout.size);
    };

    // getattr-shaped stamp alone: intern never wrote this table.
    let ref_only: StructLayoutTable = Rc::new(RefCell::new(HashMap::new()));
    super::ensure_enum_variant_instance_layout(
        &llbc,
        td,
        some_idx,
        &ref_args,
        Some(&option_ref_adt),
        Some(&option_ref_ty),
        ref_vsid,
        &tombstoned,
        &gc,
        &raw,
        &ref_only,
    )
    .expect("ref-wrapped only");
    assert_intern_pointer(&ref_only, ref_vsid, "ref-wrapped only");

    // intern-like stamp, then getattr overwrite of the same vsid.
    let layouts: StructLayoutTable = Rc::new(RefCell::new(HashMap::new()));
    super::stamp_enum_variant_instance_layout(
        &llbc,
        &option_ty,
        "Some",
        &tombstoned,
        &gc,
        &raw,
        &layouts,
    )
    .expect("intern-like Some");
    assert_intern_pointer(&layouts, by_value_vsid, "intern-like Some");
    super::ensure_enum_variant_instance_layout(
        &llbc,
        td,
        some_idx,
        &ref_args,
        Some(&option_ref_adt),
        Some(&option_ref_ty),
        ref_vsid,
        &tombstoned,
        &gc,
        &raw,
        &layouts,
    )
    .expect("ref-wrapped Some");
    assert_intern_pointer(&layouts, ref_vsid, "after ref-wrapped overwrite");
    super::ensure_enum_variant_instance_layout(
        &llbc,
        td,
        some_idx,
        &intern_args,
        Some(&option_adt),
        Some(&option_ty),
        by_value_vsid,
        &tombstoned,
        &gc,
        &raw,
        &layouts,
    )
    .expect("intern-like restamp");
    assert_intern_pointer(&layouts, by_value_vsid, "after intern-like restamp");
}

/// A non-generic enum still getattr `__pos_0`; intern does not dotted-expand it.
#[test]
fn enum_variant_instance_layout_nongeneric_struct_payload_keeps_pos0() {
    use crate::codewriter::call::StructLayoutTable;
    use std::cell::RefCell;
    use std::collections::HashMap;
    use std::rc::Rc;

    let span = serde_json::json!({"data": {
        "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
    }});
    let bool_ty = serde_json::json!({"Scalar": "Bool"});
    let u8_ty = serde_json::json!({"Scalar": {"Integer": {"Unsigned": "U8"}}});
    let mut form = type_decl_struct(
        1,
        &["type_methods", "Utf16Or32Form"],
        vec![
            serde_json::json!({"name": "is32", "ty": bool_ty.clone(), "attr_info": null}),
            serde_json::json!({"name": "order", "ty": u8_ty, "attr_info": null}),
            serde_json::json!({"name": "bom", "ty": bool_ty, "attr_info": null}),
        ],
    );
    form["layout"] = serde_json::json!([{
        "key": "",
        "value": {
            "size": 3,
            "align": 1,
            "variant_layouts": [{"field_offsets": [0, 1, 2]}]
        }
    }]);
    let encoder = serde_json::json!({
        "def_id": 0,
        "item_meta": {
            "name": [
                {"Ident": ["type_methods", 0]},
                {"Ident": ["BuiltinEncoder", 0]}
            ],
            "span": span,
            "source_text": null,
            "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
            "is_local": false
        },
        "kind": {"Enum": [{
            "name": "Utf16Or32",
            "fields": [{"name": null, "ty": named_adt(1, vec![]), "attr_info": null}],
            "discriminant": {"Scalar": {"Signed": ["Isize", "0"]}}
        }]},
        "layout": []
    });
    let llbc = llbc_with_types("fixture", vec![encoder, form], vec![]);
    let encoder_ty: TyRef = serde_json::from_value(named_adt(0, vec![])).expect("encoder ty");
    let tombstoned = std::collections::HashSet::new();
    let gc = super::harvest_declared_gc_facts(&llbc).gc_struct_ids();
    let raw = std::collections::HashSet::<String>::new();
    let layouts: StructLayoutTable = Rc::new(RefCell::new(HashMap::new()));
    let vsid = super::stamp_enum_variant_instance_layout(
        &llbc,
        &encoder_ty,
        "Utf16Or32",
        &tombstoned,
        &gc,
        &raw,
        &layouts,
    )
    .expect("Utf16Or32 instance")
    .expect("Utf16Or32 vsid");
    let table = layouts.borrow();
    let layout = table.get(&vsid).expect("ensured layout");
    let names: Vec<&str> = layout
        .fields
        .iter()
        .map(|field| field.name.as_str())
        .collect();
    assert!(
        names.iter().any(|name| *name == "__pos_0"),
        "non-generic variant keeps physical __pos_0: {names:?}"
    );
    assert!(
        names.iter().all(|name| !name.contains('.')),
        "non-generic variant is not dotted-stamped: {names:?}"
    );
}

fn vec_payload_flow_llbc() -> Llbc {
    let span = serde_json::json!({"data": {
        "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
    }});
    let meta = |path: &[&str]| {
        serde_json::json!({
            "name": path.iter().map(|seg| serde_json::json!({"Ident": [seg, 0]})).collect::<Vec<_>>(),
            "span": span.clone(),
            "source_text": null,
            "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
            "is_local": false
        })
    };
    let enum_decl = |def_id: u64, path: &[&str], variants: &[(&str, u64, u64)]| {
        serde_json::json!({
            "def_id": def_id,
            "item_meta": meta(path),
            "kind": {"Enum": variants.iter().map(|(name, disc, tvar)| serde_json::json!({
                "name": name,
                "fields": [{"name": null, "ty": {"TypeVar": {"Bound": [0, tvar]}}}],
                "discriminant": {"Scalar": {"Signed": ["Isize", disc.to_string()]}}
            })).collect::<Vec<_>>()},
            "layout": []
        })
    };
    let file = serde_json::json!({
        "charon_version": "0.1.201",
        "has_errors": false,
        "translated": {
            "crate_name": "fixture",
            "type_decls": [
                enum_decl(0, &["core", "result", "Result"], &[("Ok", 0, 0), ("Err", 1, 1)]),
                enum_decl(1, &["core", "ops", "control_flow", "ControlFlow"], &[("Continue", 0, 1), ("Break", 1, 0)]),
                {
                    "def_id": 2,
                    "item_meta": meta(&["alloc", "vec", "Vec"]),
                    "kind": "Opaque",
                    "layout": []
                },
            ],
            "fun_decls": [],
            "global_decls": [],
            "trait_decls": [],
            "trait_impls": []
        }
    });
    Llbc::from_slice(file.to_string().as_bytes()).expect("vec payload llbc")
}

fn vec_u8_adt() -> serde_json::Value {
    let u8_ty = serde_json::json!({"Scalar": {"Integer": {"Unsigned": "U8"}}});
    serde_json::json!({
        "Adt": {
            "id": 2,
            "generics": {"regions": [], "types": [u8_ty], "const_generics": [], "trait_refs": []}
        }
    })
}

#[test]
fn enum_variant_vec_u8_payload_gets_two_field_layout_and_owner_id() {
    use crate::codewriter::call::StructLayoutTable;
    use std::cell::RefCell;
    use std::collections::HashMap;
    use std::rc::Rc;

    assert!(
        super::enum_variant_row_occupies_storage("Vec<u8>"),
        "Vec<u8> occupying predicate"
    );
    let word = crate::layout::target_word_size() as u64;
    let rows = [
        ("__discriminant".to_string(), "i64".to_string()),
        ("__pos_0".to_string(), "Vec<u8>".to_string()),
    ];
    let mut exact = HashMap::new();
    exact.insert("__discriminant".to_string(), 0);
    exact.insert("__pos_0".to_string(), 8);
    let exact = crate::front::semantic::ExactFieldMap::from_offsets(exact);
    let heuristic = crate::layout::struct_layout_from_rows_and_exact(
        &rows,
        &exact,
        Some(8 + 3 * word),
        &std::collections::HashSet::new(),
        &std::collections::HashMap::new(),
        &std::collections::HashMap::new(),
        &std::collections::HashMap::new(),
        &std::collections::HashSet::new(),
        &std::collections::HashMap::new(),
    );
    assert!(
        heuristic
            .fields
            .iter()
            .any(|field| field.name == "__pos_0" && field.offset > 0),
        "from_type_strings/apply_exact drops Vec: {:?}",
        heuristic
            .fields
            .iter()
            .map(|field| (field.name.clone(), field.offset, field.size))
            .collect::<Vec<_>>()
    );

    let i32_ty = serde_json::json!({"Scalar": {"Integer": {"Signed": "I32"}}});
    let never = serde_json::json!({"Value": [7, "Never"]});
    let llbc = vec_payload_flow_llbc();
    let result_ty = branch_adt_ty(0, &[vec_u8_adt(), i32_ty.clone()]);
    let residual = serde_json::json!({
        "Adt": {
            "id": 0,
            "generics": {
                "regions": [],
                "types": [never, i32_ty],
                "const_generics": [],
                "trait_refs": []
            }
        }
    });
    let flow_ty = branch_adt_ty(1, &[residual, vec_u8_adt()]);
    let tombstoned = std::collections::HashSet::new();
    let gc = super::harvest_declared_gc_facts(&llbc).gc_struct_ids();
    let raw = std::collections::HashSet::<String>::new();
    let layouts: StructLayoutTable = Rc::new(RefCell::new(HashMap::new()));
    let ok_vsid = super::stamp_enum_variant_instance_layout(
        &llbc,
        &result_ty,
        "Ok",
        &tombstoned,
        &gc,
        &raw,
        &layouts,
    )
    .expect("Ok instance")
    .expect("Ok vsid");
    let continue_vsid = super::stamp_enum_variant_instance_layout(
        &llbc,
        &flow_ty,
        "Continue",
        &tombstoned,
        &gc,
        &raw,
        &layouts,
    )
    .expect("Continue instance")
    .expect("Continue vsid");
    let row = |vsid: majit_ir::descr::StructId| {
        let table = layouts.borrow();
        let layout = table.get(&vsid).expect("ensured layout");
        layout
            .fields
            .iter()
            .map(|field| (field.name.clone(), field.offset))
            .collect::<Vec<_>>()
    };
    let ok_row = row(ok_vsid);
    assert_eq!(ok_row[0], ("__discriminant".to_string(), 0));
    assert!(
        ok_row
            .iter()
            .any(|(name, off)| name == "__pos_0" && *off > 0),
        "Result<Vec<u8>, i32>::Ok layout {ok_row:?}"
    );
    let continue_row = row(continue_vsid);
    assert_eq!(continue_row[0], ("__discriminant".to_string(), 0));
    assert!(
        continue_row
            .iter()
            .any(|(name, off)| name == "__pos_0" && *off > 0),
        "ControlFlow Continue Vec<u8> layout {continue_row:?}"
    );

    let payloads = crate::model::ResultBranchPayloads {
        ok: super::adt_variant_payload_type(&result_ty, "Ok", &llbc, &tombstoned, &gc, &raw, None),
        err: super::adt_variant_payload_type(
            &result_ty,
            "Err",
            &llbc,
            &tombstoned,
            &gc,
            &raw,
            None,
        ),
        continue_ty: super::adt_variant_payload_type(
            &flow_ty,
            "Continue",
            &llbc,
            &tombstoned,
            &gc,
            &raw,
            None,
        ),
        break_ty: super::adt_variant_payload_type(
            &flow_ty,
            "Break",
            &llbc,
            &tombstoned,
            &gc,
            &raw,
            None,
        ),
        continue_vsid: Some(continue_vsid),
        break_vsid: None,
        ok_vsid: Some(ok_vsid),
        err_vsid: None,
    };
    let mut graph = branch_graph(payloads);
    super::lower_result_branch_to_control_flow(&mut graph);
    let mut continue_pos0 = None;
    let mut ok_pos0 = None;
    for op in graph
        .blocks
        .iter()
        .flat_map(|block| block.operations.iter())
    {
        if let OpKind::FieldWrite { field, .. } | OpKind::FieldRead { field, .. } = &op.kind
            && field.name == "__pos_0"
        {
            let owner = field.owner_root.as_deref().unwrap_or("");
            if owner.ends_with("::Continue") {
                continue_pos0 = field.owner_id;
            } else if owner.ends_with("::Ok") {
                ok_pos0 = field.owner_id;
            }
        }
    }
    assert_eq!(continue_pos0, Some(continue_vsid));
    assert_eq!(ok_pos0, Some(ok_vsid));

    let cc = crate::codewriter::call::CallControl::with_struct_layouts(layouts.clone());
    let ok_parent = size_parent(
        &cc,
        "__pos_0",
        "core::result::Result<Vec<u8>,i32>::Ok",
        ok_vsid,
    );
    let continue_parent = size_parent(
        &cc,
        "__pos_0",
        "core::ops::control_flow::ControlFlow<Result<!,i32>,Vec<u8>>::Continue",
        continue_vsid,
    );
    let ok_keys = field_keys(&ok_parent);
    assert_eq!(ok_keys.first().map(String::as_str), Some("__discriminant"));
    assert!(
        ok_parent
            .all_fielddescrs
            .iter()
            .any(|field| field.field_key() == "__pos_0" && field.offset > 0),
        "Result<Vec<u8>,i32>::Ok SizeSpec {ok_keys:?}"
    );
    assert!(
        ok_parent
            .all_fielddescrs
            .iter()
            .all(|field| field.offset + field.field_size <= ok_parent.size),
        "Result Ok SizeSpec size {} does not cover {:?}",
        ok_parent.size,
        ok_parent
            .all_fielddescrs
            .iter()
            .map(|field| (field.field_key(), field.offset, field.field_size))
            .collect::<Vec<_>>()
    );
    let continue_keys = field_keys(&continue_parent);
    assert_eq!(
        continue_keys.first().map(String::as_str),
        Some("__discriminant")
    );
    assert!(
        continue_parent
            .all_fielddescrs
            .iter()
            .any(|field| field.field_key() == "__pos_0" && field.offset > 0),
        "ControlFlow Continue Vec<u8> SizeSpec {continue_keys:?}"
    );
    assert!(
        continue_parent
            .all_fielddescrs
            .iter()
            .all(|field| field.offset + field.field_size <= continue_parent.size),
        "Continue SizeSpec size {} does not cover {:?}",
        continue_parent.size,
        continue_parent
            .all_fielddescrs
            .iter()
            .map(|field| (field.field_key(), field.offset, field.field_size))
            .collect::<Vec<_>>()
    );
}

#[test]
fn ensure_enum_variant_instance_layout_skips_unsplit_payload() {
    use crate::codewriter::call::StructLayoutTable;
    use majit_charon_reader::ullbc::TypeDeclKind;
    use std::cell::RefCell;
    use std::collections::HashMap;
    use std::rc::Rc;

    let llbc = llbc_with_types("fixture", vec![option_enum(0)], vec![]);
    let td = llbc.type_by_id(0).expect("Option");
    let TypeDeclKind::Enum(variants) = &td.kind else {
        panic!("Option is an enum");
    };
    let none_idx = variants
        .iter()
        .position(|variant| variant.name == "None")
        .expect("None");
    let some_idx = variants
        .iter()
        .position(|variant| variant.name == "Some")
        .expect("Some");
    let tombstoned = std::collections::HashSet::new();
    let gc = super::harvest_declared_gc_facts(&llbc).gc_struct_ids();
    let raw = std::collections::HashSet::<String>::new();
    let layouts: StructLayoutTable = Rc::new(RefCell::new(HashMap::new()));
    let some_tmpl = majit_ir::descr::StructId::from_canonical("core::option::Option::Some");
    let none_tmpl = majit_ir::descr::StructId::from_canonical("core::option::Option::None");
    // Unbound TraitType projection (`resolve_trait_assoc_type` has no impl).
    let unresolved_node = option_adt_node(
        0,
        serde_json::json!({
            "TraitType": [
                { "trait_decl_ref": { "skip_binder": { "id": 1 } } },
                0,
                { "regions": [], "types": [], "const_generics": [], "trait_refs": [] }
            ]
        }),
    );
    // Concrete Void payload: `()` is a known type (`get_size_descr` cache[STRUCT]).
    let unit_node = option_adt_node(0, serde_json::json!({"Tuple": []}));
    let i64_node = option_adt_node(0, option_int_arg(true));
    let unresolved_adt = unresolved_node
        .get("Adt")
        .and_then(serde_json::Value::as_object)
        .cloned()
        .expect("unresolved Adt");
    let unit_adt = unit_node
        .get("Adt")
        .and_then(serde_json::Value::as_object)
        .cloned()
        .expect("unit Adt");
    let i64_adt = i64_node
        .get("Adt")
        .and_then(serde_json::Value::as_object)
        .cloned()
        .expect("i64 Adt");
    let unresolved_args = super::render_adt_type_args(&unresolved_adt, &llbc, 0, &tombstoned);
    let unit_args = super::render_adt_type_args(&unit_adt, &llbc, 0, &tombstoned);
    let i64_args = super::render_adt_type_args(&i64_adt, &llbc, 0, &tombstoned);
    let unresolved_some =
        super::concrete_adt_struct_id(some_tmpl, Some(&unresolved_adt), &llbc, &tombstoned);
    let unresolved_none =
        super::concrete_adt_struct_id(none_tmpl, Some(&unresolved_adt), &llbc, &tombstoned);
    let unit_some = super::concrete_adt_struct_id(some_tmpl, Some(&unit_adt), &llbc, &tombstoned);
    let concrete_some =
        super::concrete_adt_struct_id(some_tmpl, Some(&i64_adt), &llbc, &tombstoned);
    super::ensure_enum_variant_instance_layout(
        &llbc,
        td,
        some_idx,
        &unresolved_args,
        Some(&unresolved_adt),
        None,
        unresolved_some,
        &tombstoned,
        &gc,
        &raw,
        &layouts,
    )
    .expect("unresolved Some instance");
    super::ensure_enum_variant_instance_layout(
        &llbc,
        td,
        none_idx,
        &unresolved_args,
        Some(&unresolved_adt),
        None,
        unresolved_none,
        &tombstoned,
        &gc,
        &raw,
        &layouts,
    )
    .expect("unresolved None instance");
    super::ensure_enum_variant_instance_layout(
        &llbc,
        td,
        some_idx,
        &unit_args,
        Some(&unit_adt),
        None,
        unit_some,
        &tombstoned,
        &gc,
        &raw,
        &layouts,
    )
    .expect("unit Some instance");
    super::ensure_enum_variant_instance_layout(
        &llbc,
        td,
        some_idx,
        &i64_args,
        Some(&i64_adt),
        None,
        concrete_some,
        &tombstoned,
        &gc,
        &raw,
        &layouts,
    )
    .expect("i64 Some instance");
    assert!(
        !layouts.borrow().contains_key(&unresolved_some),
        "unbound TraitType instantiation is not a known class"
    );
    assert!(
        !layouts.borrow().contains_key(&unresolved_none),
        "non-concrete instantiation skips every variant"
    );
    let unit_row = {
        let table = layouts.borrow();
        let layout = table
            .get(&unit_some)
            .expect("concrete () instantiation still registers tag-only");
        layout
            .fields
            .iter()
            .map(|field| field.name.clone())
            .collect::<Vec<_>>()
    };
    assert_eq!(unit_row, vec!["__discriminant".to_string()]);
    let some_row = {
        let table = layouts.borrow();
        let layout = table
            .get(&concrete_some)
            .expect("concrete payload instantiation still registers");
        layout
            .fields
            .iter()
            .map(|field| field.name.clone())
            .collect::<Vec<_>>()
    };
    assert_eq!(some_row.first().map(String::as_str), Some("__discriminant"));
    assert!(
        some_row.iter().any(|name| name == "__pos_0"),
        "concrete Some layout {some_row:?}"
    );
}

#[test]
fn result_branch_break_of_infallible_result_builds_err() {
    let i64_ty = serde_json::json!({"Scalar": {"Integer": {"Signed": "I64"}}});
    let llbc = result_flow_llbc();
    let infallible = serde_json::json!({
        "Adt": {"id": 2, "generics": {"regions": [], "types": [], "const_generics": [], "trait_refs": []}}
    });
    let residual = serde_json::json!({
        "Adt": {
            "id": 0,
            "generics": {"regions": [], "types": [infallible, i64_ty.clone()], "const_generics": [], "trait_refs": []}
        }
    });
    let result_ty = branch_adt_ty(0, &[i64_ty.clone(), i64_ty.clone()]);
    // ControlFlow<Result<Infallible, i64>, i64>: type 0 is Break, type 1 is Continue.
    let flow_ty = branch_adt_ty(1, &[residual, i64_ty]);
    let tombstoned = std::collections::HashSet::new();
    let payloads = crate::model::ResultBranchPayloads {
        ok: super::adt_variant_payload_type(
            &result_ty,
            "Ok",
            &llbc,
            &tombstoned,
            &super::harvest_declared_gc_facts(&llbc).gc_struct_ids(),
            &std::collections::HashSet::<String>::new(),
            None,
        ),
        err: super::adt_variant_payload_type(
            &result_ty,
            "Err",
            &llbc,
            &tombstoned,
            &super::harvest_declared_gc_facts(&llbc).gc_struct_ids(),
            &std::collections::HashSet::<String>::new(),
            None,
        ),
        continue_ty: super::adt_variant_payload_type(
            &flow_ty,
            "Continue",
            &llbc,
            &tombstoned,
            &super::harvest_declared_gc_facts(&llbc).gc_struct_ids(),
            &std::collections::HashSet::<String>::new(),
            None,
        ),
        break_ty: super::adt_variant_payload_type(
            &flow_ty,
            "Break",
            &llbc,
            &tombstoned,
            &super::harvest_declared_gc_facts(&llbc).gc_struct_ids(),
            &std::collections::HashSet::<String>::new(),
            None,
        ),
        ..Default::default()
    };
    assert_eq!(payloads.ok, Some(ValueType::Int));
    assert_eq!(payloads.err, Some(ValueType::Int));
    assert_eq!(payloads.continue_ty, Some(ValueType::Int));
    assert_ne!(
        payloads.break_ty, payloads.err,
        "Result<Infallible, i64> is not banked as i64"
    );
    let Some(ValueType::Ref(Some(write_owner))) = payloads.break_ty.clone() else {
        panic!(
            "Break payload type must be a classed Result, got {:?}",
            payloads.break_ty
        );
    };
    let mut graph = branch_graph(payloads);
    super::lower_result_branch_to_control_flow(&mut graph);
    let mut ctors = Vec::new();
    let mut err_owners = Vec::new();
    for block in &graph.blocks {
        for op in &block.operations {
            if let OpKind::Call {
                target:
                    CallTarget::SyntheticTransparentCtor {
                        name, owner_path, ..
                    },
                ..
            } = &op.kind
            {
                if name == "Err" {
                    err_owners.push(owner_path.join("::"));
                }
                ctors.push(name.clone());
            }
        }
    }
    assert!(
        ctors.iter().any(|name| name == "Err"),
        "Break payload must be Result::Err, got {ctors:?}"
    );
    let (reads, writes) = payload_field_tys(&graph);
    assert_eq!(reads, vec![ValueType::Int, ValueType::Int]);
    assert!(
        writes.iter().any(|ty| matches!(
            ty,
            ValueType::Ref(Some(name)) if name.starts_with("result::Result<")
        )),
        "Break stores the Result value, got {writes:?}"
    );
    assert!(
        err_owners.iter().any(|owner| owner == &write_owner),
        "Err ctor owner_path must be the Break payload Result, got {err_owners:?} want {write_owner}"
    );
}

#[test]
fn result_branch_match_emits_nothing_for_void_payloads() {
    let unit = serde_json::json!({"Adt": {"id": 0, "builtin": "Tuple", "generics": {"types": []}}});
    let llbc = result_flow_llbc();
    let result_ty = branch_adt_ty(0, &[unit.clone(), unit.clone()]);
    let flow_ty = branch_adt_ty(1, &[unit.clone(), unit]);
    let tombstoned = std::collections::HashSet::new();
    let payloads = crate::model::ResultBranchPayloads {
        ok: super::adt_variant_payload_type(
            &result_ty,
            "Ok",
            &llbc,
            &tombstoned,
            &super::harvest_declared_gc_facts(&llbc).gc_struct_ids(),
            &std::collections::HashSet::<String>::new(),
            None,
        ),
        err: super::adt_variant_payload_type(
            &result_ty,
            "Err",
            &llbc,
            &tombstoned,
            &super::harvest_declared_gc_facts(&llbc).gc_struct_ids(),
            &std::collections::HashSet::<String>::new(),
            None,
        ),
        continue_ty: super::adt_variant_payload_type(
            &flow_ty,
            "Continue",
            &llbc,
            &tombstoned,
            &super::harvest_declared_gc_facts(&llbc).gc_struct_ids(),
            &std::collections::HashSet::<String>::new(),
            None,
        ),
        break_ty: super::adt_variant_payload_type(
            &flow_ty,
            "Break",
            &llbc,
            &tombstoned,
            &super::harvest_declared_gc_facts(&llbc).gc_struct_ids(),
            &std::collections::HashSet::<String>::new(),
            None,
        ),
        ..Default::default()
    };
    assert_eq!(payloads.ok, None);
    assert_eq!(payloads.err, None);
    assert_eq!(payloads.continue_ty, None);
    assert_eq!(payloads.break_ty, None);
    let mut graph = branch_graph(payloads);
    super::lower_result_branch_to_control_flow(&mut graph);
    let (reads, writes) = payload_field_tys(&graph);
    assert!(reads.is_empty(), "void payload emits no read: {reads:?}");
    assert!(writes.is_empty(), "void payload emits no field: {writes:?}");
    assert_eq!(count_branch_calls(&graph), 0);
}

/// A block emptied *after* the head `eliminate_empty_blocks` must still
/// be rewired past, so the values riding the link into it do not survive
/// lowering as dead link args.
///
/// Shape reproduced from `pyre_interpreter::pyframe::<Impl>::set_locals_w`:
/// the forwarding block holds one dead unit-`()` constructor, so it is
/// *not* empty when the head call runs; `prune_dead_boxing_remnants` /
/// `remove_dead_aggregates` drop that constructor, and the block is empty
/// only from then on.  The array the entry block writes to rides the link
/// into it, and `prune_dead_phis` cannot reclaim that link arg because the
/// forwarding block reuses the predecessor's `Variable` identities, so
/// per-variable liveness sees the array as read — by the predecessor's own
/// `ArrayWrite`.
#[test]
fn block_emptied_after_the_head_collapse_is_still_rewired_past() {
    let unit_ctor = || OpKind::Call {
        target: CallTarget::synthetic_transparent_ctor("Tuple"),
        args: Vec::new(),
        result_ty: ValueType::Ref(Some("Tuple".to_string())),
    };

    let mut graph = FunctionGraph::new("test");
    let entry = graph.startblock;
    let array = graph
        .push_op_var(entry, OpKind::ConstInt(1), true)
        .expect("array var");
    let index = graph
        .push_op_var(entry, OpKind::ConstInt(0), true)
        .expect("index var");
    let value = graph
        .push_op_var(entry, OpKind::ConstInt(7), true)
        .expect("value var");
    // Side-effecting, so `prune_dead_phis` pins `array` in `read_vars`.
    graph.push_op_var(
        entry,
        OpKind::ArrayWrite {
            base: array.clone(),
            index,
            value: LinkArg::Value(value),
            item_ty: ValueType::Int,
            array_type_id: None,
            array: None,
            nolength: false,
            gckind: crate::model::ArrayGcKind::Gc,
        },
        false,
    );
    // The dead unit-`()` value the entry block also builds.
    graph.push_op_var(entry, unit_ctor(), true);

    let forwarding = graph.create_block();
    // The forwarding block reuses the predecessor's `Variable`, which is
    // what defeats positional liveness in the real graph.
    graph.block_mut(forwarding).inputargs = vec![array.clone()];
    graph.push_op_var(forwarding, unit_ctor(), true);
    graph.set_goto(entry, forwarding, vec![array.clone()]);
    graph.set_return(forwarding, None);

    simplify_lowered_graph(&mut graph, &std::collections::HashMap::new(), true);

    let entry_exit = &graph.block(entry).exits[0];
    assert_eq!(
        entry_exit.target, graph.returnblock,
        "the emptied forwarding block must be rewired past"
    );
    assert!(
        !entry_exit
            .args
            .iter()
            .any(|arg| arg.as_variable() == Some(&array)),
        "the array must not survive as a dead link arg: {:?}",
        entry_exit.args
    );
    assert!(
        graph.block(forwarding).inputargs.is_empty(),
        "the orphaned block must be cleared, not left naming the array: {:?}",
        graph.block(forwarding).inputargs
    );
}

fn pair_field_attrs() -> std::collections::HashMap<String, Vec<(String, ValueType)>> {
    let mut attrs = std::collections::HashMap::new();
    attrs.insert(
        "Pair".to_string(),
        vec![
            ("a".to_string(), ValueType::Int),
            ("b".to_string(), ValueType::Int),
        ],
    );
    attrs
}

fn push_pair_ctor(graph: &mut FunctionGraph, block: crate::model::BlockId) -> Variable {
    graph
        .push_op_var(
            block,
            OpKind::Call {
                target: CallTarget::synthetic_transparent_struct_ctor(
                    vec!["pair".to_string()],
                    "Pair",
                ),
                args: Vec::new(),
                result_ty: ValueType::Ref(Some("Pair".to_string())),
            },
            true,
        )
        .expect("pair ctor")
}

fn push_pair_write(
    graph: &mut FunctionGraph,
    block: crate::model::BlockId,
    base: &Variable,
    field: &str,
    value: Variable,
) {
    graph.push_op_var(
        block,
        OpKind::FieldWrite {
            base: base.clone(),
            field: FieldDescriptor::new(field, Some("Pair".to_string())),
            value: LinkArg::Value(value),
            ty: ValueType::Int,
        },
        false,
    );
}

fn push_pair_read(
    graph: &mut FunctionGraph,
    block: crate::model::BlockId,
    base: &Variable,
    field: &str,
) -> Variable {
    graph
        .push_op_var(
            block,
            OpKind::FieldRead {
                base: base.clone(),
                field: FieldDescriptor::new(field, Some("Pair".to_string())),
                ty: ValueType::Int,
                pure: false,
            },
            true,
        )
        .expect("field read")
}

fn graph_has_ctor_or_new(graph: &FunctionGraph) -> bool {
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .any(|op| {
            matches!(
                &op.kind,
                OpKind::New { .. }
                    | OpKind::Call {
                        target: CallTarget::SyntheticTransparentCtor {
                            is_struct: true,
                            ..
                        },
                        ..
                    }
            )
        })
}

fn same_as_operand(graph: &FunctionGraph, result: &Variable) -> Option<Variable> {
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .find_map(|op| match &op.kind {
            OpKind::UnaryOp {
                op: name, operand, ..
            } if name == "same_as" && op.result.as_ref() == Some(result) => Some(operand.clone()),
            _ => None,
        })
}

/// `malloc.py` `flowin` across one link: the field value is the new link
/// arg, and the successor read is an alias of that input.
#[test]
fn malloc_removal_follows_a_link() {
    let mut graph = FunctionGraph::new("malloc_removal_link");
    let entry = graph.startblock;
    let x = graph.alloc_value_var();
    graph.block_mut(entry).inputargs = vec![x.clone()];
    let agg = push_pair_ctor(&mut graph, entry);
    push_pair_write(&mut graph, entry, &agg, "a", x.clone());
    let (next, _) = graph.create_block_with_arg_vars(0);
    graph.block_mut(next).inputargs = vec![agg.clone()];
    let read = push_pair_read(&mut graph, next, &agg, "a");
    graph.set_goto(entry, next, vec![agg]);
    graph.set_return(next, Some(read.clone()));

    scalar_replace_named_struct_aggregates(&mut graph, &pair_field_attrs());

    assert!(!graph_has_ctor_or_new(&graph));
    assert_eq!(
        graph.block(entry).exits[0].args.first(),
        Some(&LinkArg::Value(x))
    );
    let field_input = graph.block(next).inputargs.first().cloned();
    assert_eq!(same_as_operand(&graph, &read), field_input);
}

/// Two mallocs of one struct join. The join reads a per-field input.
#[test]
fn malloc_removal_merges_two_ctors_at_a_join() {
    let mut graph = FunctionGraph::new("malloc_removal_join");
    let entry = graph.startblock;
    let x = graph.alloc_value_var();
    let y = graph.alloc_value_var();
    graph.block_mut(entry).inputargs = vec![x.clone(), y.clone()];
    let cond = graph
        .push_op_var(entry, OpKind::ConstBool(true), true)
        .expect("cond");
    let (left, _) = graph.create_block_with_arg_vars(0);
    let (right, _) = graph.create_block_with_arg_vars(0);
    let (join, _) = graph.create_block_with_arg_vars(0);
    let agg_l = push_pair_ctor(&mut graph, left);
    push_pair_write(&mut graph, left, &agg_l, "a", x);
    let agg_r = push_pair_ctor(&mut graph, right);
    push_pair_write(&mut graph, right, &agg_r, "a", y.clone());
    graph.block_mut(join).inputargs = vec![agg_l.clone()];
    let read = push_pair_read(&mut graph, join, &agg_l, "a");
    graph.set_goto(left, join, vec![agg_l]);
    graph.set_goto(right, join, vec![agg_r]);
    graph.set_return(join, Some(read.clone()));
    graph.block_mut(entry).exitswitch = Some(crate::model::ExitSwitch::Value(cond));
    graph.block_mut(entry).exits = vec![
        crate::model::Link::from_variables(
            &graph,
            vec![],
            left,
            Some(crate::model::ExitCase::Bool(true)),
        )
        .with_prevblock(entry),
        crate::model::Link::from_variables(
            &graph,
            vec![],
            right,
            Some(crate::model::ExitCase::Bool(false)),
        )
        .with_prevblock(entry),
    ];

    scalar_replace_named_struct_aggregates(&mut graph, &pair_field_attrs());

    assert!(!graph_has_ctor_or_new(&graph));
    assert_eq!(graph.block(join).inputargs.len(), 2);
    assert_eq!(
        graph.block(left).exits[0]
            .args
            .first()
            .and_then(LinkArg::as_variable),
        graph.block(entry).inputargs.first()
    );
    assert_eq!(
        graph.block(right).exits[0].args.first(),
        Some(&LinkArg::Value(y))
    );
    assert_eq!(
        same_as_operand(&graph, &read),
        graph.block(join).inputargs.first().cloned()
    );
}

/// A returned aggregate escapes. `foreign_field_ops` keeps the `New` fallback.
#[test]
fn malloc_removal_keeps_an_escaping_aggregate() {
    let mut graph = FunctionGraph::new("malloc_removal_escape");
    let entry = graph.startblock;
    let x = graph.alloc_value_var();
    graph.block_mut(entry).inputargs = vec![x.clone()];
    let agg = push_pair_ctor(&mut graph, entry);
    push_pair_write(&mut graph, entry, &agg, "a", x);
    let (next, _) = graph.create_block_with_arg_vars(0);
    graph.block_mut(next).inputargs = vec![agg.clone()];
    push_pair_read(&mut graph, next, &agg, "a");
    graph.set_goto(entry, next, vec![agg.clone()]);
    graph.set_return(next, Some(agg));

    scalar_replace_named_struct_aggregates(&mut graph, &pair_field_attrs());

    assert!(graph_has_ctor_or_new(&graph));
    assert!(
        graph
            .blocks
            .iter()
            .flat_map(|block| &block.operations)
            .any(|op| { matches!(op.kind, OpKind::New { ref owner, .. } if owner == "Pair") })
    );
}

fn interior_malloc_concretetype_of(
    item: crate::translator::rtyper::lltypesystem::lltype::LowLevelType,
) -> crate::translator::rtyper::lltypesystem::lltype::LowLevelType {
    use crate::translator::rtyper::lltypesystem::lltype::{Array, LowLevelType, Ptr, PtrTarget};
    let parent = Ptr {
        TO: PtrTarget::Array(Array::gc(item.clone())),
    };
    let interior = parent._interior_ptr_type_with_index(&item);
    LowLevelType::Ptr(Box::new(Ptr {
        TO: PtrTarget::Struct(interior),
    }))
}

fn interior_malloc_concretetype() -> crate::translator::rtyper::lltypesystem::lltype::LowLevelType {
    use crate::translator::rtyper::lltypesystem::lltype::{LowLevelType, Struct};
    interior_malloc_concretetype_of(LowLevelType::Struct(Box::new(Struct::new(
        "Entry",
        vec![("n".to_string(), LowLevelType::Signed)],
    ))))
}

fn interior_ptr_field_type(
    var: &Variable,
) -> crate::translator::rtyper::lltypesystem::lltype::LowLevelType {
    use crate::translator::rtyper::lltypesystem::lltype::{LowLevelType, PtrTarget};
    let Some(LowLevelType::Ptr(ptr)) = var.concretetype() else {
        panic!("interior malloc result concretetype");
    };
    let PtrTarget::Struct(struct_t) = &ptr.TO else {
        panic!("interior malloc points at a struct");
    };
    struct_t.getattr_field_type("ptr").expect("ptr FIELDTYPE")
}

fn push_interior_malloc_typed(
    graph: &mut FunctionGraph,
    block: crate::model::BlockId,
    ct: crate::translator::rtyper::lltypesystem::lltype::LowLevelType,
) -> Variable {
    let interior = graph
        .push_op_var(
            block,
            OpKind::New {
                owner: "Interior".to_string(),
                owner_id: None,
            },
            true,
        )
        .expect("Interior malloc");
    interior.set_concretetype(Some(ct));
    interior
}

fn push_interior_malloc(graph: &mut FunctionGraph, block: crate::model::BlockId) -> Variable {
    push_interior_malloc_typed(graph, block, interior_malloc_concretetype())
}

fn push_interior_field_write(
    graph: &mut FunctionGraph,
    block: crate::model::BlockId,
    base: &Variable,
    name: &str,
    value: Variable,
    ty: ValueType,
) {
    graph.push_op_var(
        block,
        OpKind::FieldWrite {
            base: base.clone(),
            field: FieldDescriptor::new(name, Some("Interior".to_string())),
            value: LinkArg::Value(value),
            ty,
        },
        false,
    );
}

fn push_interior_field_read(
    graph: &mut FunctionGraph,
    block: crate::model::BlockId,
    base: &Variable,
    name: &str,
    ty: ValueType,
) -> Variable {
    graph
        .push_op_var(
            block,
            OpKind::FieldRead {
                base: base.clone(),
                field: FieldDescriptor::new(name, Some("Interior".to_string())),
                ty,
                pure: false,
            },
            true,
        )
        .expect("Interior field read")
}

fn graph_has_interior_new(graph: &FunctionGraph) -> bool {
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .any(|op| matches!(&op.kind, OpKind::New { owner, .. } if owner == "Interior"))
}

/// The interior word crosses one link. `flowin` expands the link to
/// `ptr` then `index`, and the successor `getfield` aliases that input.
#[test]
fn interior_malloc_removal_follows_a_link() {
    let mut graph = FunctionGraph::new("interior_malloc_link");
    let entry = graph.startblock;
    let array = graph.alloc_value_var();
    let index = graph.alloc_value_var();
    graph.block_mut(entry).inputargs = vec![array.clone(), index.clone()];
    let interior = push_interior_malloc(&mut graph, entry);
    let expected_ptr = interior_ptr_field_type(&interior);
    push_interior_field_write(
        &mut graph,
        entry,
        &interior,
        "ptr",
        array.clone(),
        ValueType::Ref(None),
    );
    push_interior_field_write(
        &mut graph,
        entry,
        &interior,
        "index",
        index.clone(),
        ValueType::Int,
    );
    let (next, _) = graph.create_block_with_arg_vars(0);
    let next_interior = graph.alloc_value_var();
    next_interior.set_concretetype(interior.concretetype());
    graph.block_mut(next).inputargs = vec![next_interior.clone()];
    let ptr = push_interior_field_read(
        &mut graph,
        next,
        &next_interior,
        "ptr",
        ValueType::Ref(None),
    );
    let next_index =
        push_interior_field_read(&mut graph, next, &next_interior, "index", ValueType::Int);
    graph.set_goto(entry, next, vec![interior]);
    graph.set_return(next, Some(ptr.clone()));

    scalar_replace_named_struct_aggregates(&mut graph, &pair_field_attrs());

    assert!(!graph_has_interior_new(&graph));
    assert_eq!(
        graph.block(entry).exits[0].args.first(),
        Some(&LinkArg::Value(array))
    );
    assert_eq!(
        graph.block(entry).exits[0].args.get(1),
        Some(&LinkArg::Value(index))
    );
    assert_eq!(
        same_as_operand(&graph, &ptr),
        graph.block(next).inputargs.first().cloned()
    );
    assert_eq!(
        same_as_operand(&graph, &next_index),
        graph.block(next).inputargs.get(1).cloned()
    );
    // `malloc.py` `_try_inline_malloc`: `newvar.concretetype = FIELDTYPE`
    // (`Ptr` of the parent array, not a bank GcRef).
    assert_eq!(
        graph
            .block(next)
            .inputargs
            .first()
            .and_then(|var| var.concretetype()),
        Some(expected_ptr)
    );
}

/// A returned interior pointer escapes (`MallocUse::Other` on the
/// return block's first input). The `New` stays.
#[test]
fn interior_malloc_removal_keeps_a_returned_pointer() {
    let mut graph = FunctionGraph::new("interior_malloc_escape");
    let entry = graph.startblock;
    let array = graph.alloc_value_var();
    let index = graph.alloc_value_var();
    graph.block_mut(entry).inputargs = vec![array.clone(), index.clone()];
    let interior = push_interior_malloc(&mut graph, entry);
    push_interior_field_write(
        &mut graph,
        entry,
        &interior,
        "ptr",
        array,
        ValueType::Ref(None),
    );
    push_interior_field_write(&mut graph, entry, &interior, "index", index, ValueType::Int);
    graph.set_return(entry, Some(interior));

    scalar_replace_named_struct_aggregates(&mut graph, &pair_field_attrs());

    assert!(graph_has_interior_new(&graph));
}

/// Owner string alone is not `Ptr._interior_ptr_type_with_index`.
/// The `New` stays, and `ptr` is still a field read.
#[test]
fn interior_malloc_removal_keeps_owner_string_without_interior_concretetype() {
    let mut graph = FunctionGraph::new("interior_malloc_owner_only");
    let entry = graph.startblock;
    let array = graph.alloc_value_var();
    let index = graph.alloc_value_var();
    graph.block_mut(entry).inputargs = vec![array.clone(), index.clone()];
    let interior = graph
        .push_op_var(
            entry,
            OpKind::New {
                owner: "Interior".to_string(),
                owner_id: None,
            },
            true,
        )
        .expect("owner-only Interior malloc");
    push_interior_field_write(
        &mut graph,
        entry,
        &interior,
        "ptr",
        array,
        ValueType::Ref(None),
    );
    push_interior_field_write(&mut graph, entry, &interior, "index", index, ValueType::Int);
    let ptr = push_interior_field_read(&mut graph, entry, &interior, "ptr", ValueType::Ref(None));
    graph.set_return(entry, Some(ptr.clone()));

    scalar_replace_named_struct_aggregates(&mut graph, &pair_field_attrs());

    assert!(graph_has_interior_new(&graph));
    assert_eq!(same_as_operand(&graph, &ptr), None);
}

/// `has_gcstruct_a_vtable(OBJECT)` is false: the header type itself
/// (first field is the typeptr) lowers to plain `new`.
#[test]
fn malloc_removal_header_type_is_plain_new() {
    let mut attrs = std::collections::HashMap::new();
    attrs.insert(
        "PyObject".to_string(),
        vec![
            ("ob_type".to_string(), ValueType::Ref(None)),
            ("payload".to_string(), ValueType::Int),
        ],
    );
    let mut graph = FunctionGraph::new("malloc_removal_header_new");
    let entry = graph.startblock;
    let payload = graph.alloc_value_var();
    graph.block_mut(entry).inputargs = vec![payload.clone()];
    let agg = graph
        .push_op_var(
            entry,
            OpKind::Call {
                target: CallTarget::synthetic_transparent_struct_ctor(
                    vec!["pyobject".to_string()],
                    "PyObject",
                ),
                args: Vec::new(),
                result_ty: ValueType::Ref(Some("PyObject".to_string())),
            },
            true,
        )
        .expect("ctor");
    graph.push_op_var(
        entry,
        OpKind::FieldWrite {
            base: agg.clone(),
            field: FieldDescriptor::new("payload", Some("PyObject".to_string())),
            value: LinkArg::Value(payload),
            ty: ValueType::Int,
        },
        false,
    );
    let (next, _) = graph.create_block_with_arg_vars(0);
    graph.block_mut(next).inputargs = vec![agg.clone()];
    graph.set_goto(entry, next, vec![agg.clone()]);
    graph.set_return(next, Some(agg));

    scalar_replace_named_struct_aggregates(&mut graph, &attrs);

    assert!(
        graph
            .blocks
            .iter()
            .flat_map(|block| &block.operations)
            .any(|op| matches!(op.kind, OpKind::New { ref owner, .. } if owner == "PyObject"))
    );
    assert!(
        !graph
            .blocks
            .iter()
            .flat_map(|block| &block.operations)
            .any(|op| matches!(op.kind, OpKind::NewWithVtable { .. }))
    );
}

/// `rewrite_op_malloc`: first-field chain of inlined structs reaches
/// the typeptr header → `new_with_vtable`.
#[test]
fn malloc_removal_stamps_nested_header_typeptr_as_new_with_vtable() {
    let mut attrs = std::collections::HashMap::new();
    attrs.insert(
        "PyObject".to_string(),
        vec![("ob_type".to_string(), ValueType::Ref(None))],
    );
    attrs.insert(
        "Boxed".to_string(),
        vec![
            (
                "ob_header".to_string(),
                ValueType::Ref(Some("PyObject".into())),
            ),
            ("payload".to_string(), ValueType::Int),
        ],
    );
    let mut graph = FunctionGraph::new("malloc_removal_nested_typeptr");
    let entry = graph.startblock;
    let payload = graph.alloc_value_var();
    graph.block_mut(entry).inputargs = vec![payload.clone()];
    let cls = graph
        .push_op_var(entry, OpKind::ConstRefAddr(0x1020_3040), true)
        .expect("cls");
    let header = graph
        .push_op_var(
            entry,
            OpKind::Call {
                target: CallTarget::synthetic_transparent_struct_ctor(
                    vec!["pyobject".to_string()],
                    "PyObject",
                ),
                args: Vec::new(),
                result_ty: ValueType::Ref(Some("PyObject".to_string())),
            },
            true,
        )
        .expect("header");
    graph.push_op_var(
        entry,
        OpKind::FieldWrite {
            base: header.clone(),
            field: FieldDescriptor::new("ob_type", Some("PyObject".to_string())),
            value: LinkArg::Value(cls),
            ty: ValueType::Ref(None),
        },
        false,
    );
    let agg = graph
        .push_op_var(
            entry,
            OpKind::Call {
                target: CallTarget::synthetic_transparent_struct_ctor(
                    vec!["boxed".to_string()],
                    "Boxed",
                ),
                args: Vec::new(),
                result_ty: ValueType::Ref(Some("Boxed".to_string())),
            },
            true,
        )
        .expect("ctor");
    graph.push_op_var(
        entry,
        OpKind::FieldWrite {
            base: agg.clone(),
            field: FieldDescriptor::new("ob_header", Some("Boxed".to_string())),
            value: LinkArg::Value(header),
            ty: ValueType::Ref(Some("PyObject".to_string())),
        },
        false,
    );
    graph.push_op_var(
        entry,
        OpKind::FieldWrite {
            base: agg.clone(),
            field: FieldDescriptor::new("payload", Some("Boxed".to_string())),
            value: LinkArg::Value(payload),
            ty: ValueType::Int,
        },
        false,
    );
    let (next, _) = graph.create_block_with_arg_vars(0);
    graph.block_mut(next).inputargs = vec![agg.clone()];
    graph.set_goto(entry, next, vec![agg.clone()]);
    graph.set_return(next, Some(agg));

    scalar_replace_named_struct_aggregates(&mut graph, &attrs);

    assert!(
        graph
            .blocks
            .iter()
            .flat_map(|block| &block.operations)
            .any(|op| {
                matches!(
                    &op.kind,
                    OpKind::NewWithVtable { owner, .. } if owner == "Boxed"
                )
            }),
        "first-field chain to typeptr header must become NewWithVtable"
    );
    assert!(
        !graph
            .blocks
            .iter()
            .flat_map(|block| &block.operations)
            .any(|op| matches!(op.kind, OpKind::New { ref owner, .. } if owner == "Boxed")),
        "vtable-bearing Boxed must not lower to plain New"
    );
    assert!(
        graph
            .blocks
            .iter()
            .flat_map(|block| &block.operations)
            .any(|op| matches!(
                &op.kind,
                OpKind::FieldWrite { field, .. } if field.name == "ob_type"
            )),
        "the typeptr store stays until fuse_boxing_alloc / rewrite_op_setfield"
    );
}

/// A vtable-bearing aggregate can also carry a flattened `ob_type` write
/// (`Function.ob` is the nested header, and a field write names `ob_type`).
/// `emit_materialized_struct_copy` must keep that store so
/// `fuse_boxing_alloc` / `resolve_header_plan` still sees the constant
/// type word.
#[test]
fn malloc_removal_keeps_a_flattened_typeptr_store_on_a_vtable_copy() {
    let mut attrs = std::collections::HashMap::new();
    attrs.insert(
        "PyObject".to_string(),
        vec![("ob_type".to_string(), ValueType::Ref(None))],
    );
    attrs.insert(
        "Function".to_string(),
        vec![
            ("ob".to_string(), ValueType::Ref(Some("PyObject".into()))),
            ("code".to_string(), ValueType::Ref(None)),
        ],
    );
    let mut graph = FunctionGraph::new("malloc_removal_flat_typeptr");
    let entry = graph.startblock;
    let code = graph.alloc_value_var();
    graph.block_mut(entry).inputargs = vec![code.clone()];
    let cls = graph
        .push_op_var(entry, OpKind::ConstRefAddr(0x1020_3040), true)
        .expect("cls");
    let agg = graph
        .push_op_var(
            entry,
            OpKind::Call {
                target: CallTarget::synthetic_transparent_struct_ctor(
                    vec!["function".to_string()],
                    "Function",
                ),
                args: Vec::new(),
                result_ty: ValueType::Ref(Some("Function".to_string())),
            },
            true,
        )
        .expect("ctor");
    graph.push_op_var(
        entry,
        OpKind::FieldWrite {
            base: agg.clone(),
            field: FieldDescriptor::new("ob_type", Some("Function".to_string())),
            value: LinkArg::Value(cls),
            ty: ValueType::Ref(None),
        },
        false,
    );
    graph.push_op_var(
        entry,
        OpKind::FieldWrite {
            base: agg.clone(),
            field: FieldDescriptor::new("code", Some("Function".to_string())),
            value: LinkArg::Value(code),
            ty: ValueType::Ref(None),
        },
        false,
    );
    let (next, _) = graph.create_block_with_arg_vars(0);
    graph.block_mut(next).inputargs = vec![agg.clone()];
    graph.set_goto(entry, next, vec![agg.clone()]);
    graph.set_return(next, Some(agg));

    scalar_replace_named_struct_aggregates(&mut graph, &attrs);

    assert!(
        graph
            .blocks
            .iter()
            .flat_map(|block| &block.operations)
            .any(|op| {
                matches!(
                    &op.kind,
                    OpKind::NewWithVtable { owner, .. } if owner == "Function"
                )
            }),
        "Function's nested header makes the ctor new_with_vtable"
    );
    assert!(
        graph
            .blocks
            .iter()
            .flat_map(|block| &block.operations)
            .any(|op| matches!(
                &op.kind,
                OpKind::FieldWrite { field, .. } if field.name == "ob_type"
            )),
        "flattened ob_type store must survive scalar_replace"
    );
}

/// A field that is never stored is the typed zero (`malloc.py` `flatconstants`).
#[test]
fn malloc_removal_reads_zero_for_an_unwritten_field() {
    let mut graph = FunctionGraph::new("malloc_removal_zero");
    let entry = graph.startblock;
    let x = graph.alloc_value_var();
    graph.block_mut(entry).inputargs = vec![x.clone()];
    let agg = push_pair_ctor(&mut graph, entry);
    push_pair_write(&mut graph, entry, &agg, "a", x);
    let (next, _) = graph.create_block_with_arg_vars(0);
    graph.block_mut(next).inputargs = vec![agg.clone()];
    let read = push_pair_read(&mut graph, next, &agg, "b");
    graph.set_goto(entry, next, vec![agg]);
    graph.set_return(next, Some(read));

    scalar_replace_named_struct_aggregates(&mut graph, &pair_field_attrs());

    assert!(!graph_has_ctor_or_new(&graph));
    let zero = graph.block(entry).exits[0].args.get(1).cloned();
    assert_eq!(
        zero,
        Some(LinkArg::Const(crate::flowspace::model::Constant::new(
            crate::flowspace::model::ConstValue::Int(0)
        )))
    );
}

/// An `indirect_call` that takes a struct by value must materialise `New`
/// at that argument; a stack alias would be the walker's C frame. Same
/// escape as `Call`.
#[test]
fn aggregate_passed_by_value_to_an_indirect_call() {
    let mut graph = FunctionGraph::new("struct_ctor_indirect");
    let entry = graph.startblock;
    let owner = "error::DictKeyError";
    let result = graph
        .push_op_var(
            entry,
            OpKind::Call {
                target: CallTarget::synthetic_transparent_struct_ctor(
                    vec!["error".to_string()],
                    "DictKeyError",
                ),
                args: Vec::new(),
                result_ty: ValueType::Ref(Some(owner.to_string())),
            },
            true,
        )
        .expect("struct ctor");
    let payload = graph
        .push_op_var(entry, OpKind::ConstInt(1), true)
        .expect("payload");
    graph.push_op_var(
        entry,
        OpKind::FieldWrite {
            base: result.clone(),
            field: FieldDescriptor::new("kind", Some(owner.to_string())),
            value: LinkArg::Value(payload),
            ty: ValueType::Int,
        },
        false,
    );
    let funcptr = graph
        .push_op_var(entry, OpKind::ConstRefAddr(0x1000), true)
        .expect("funcptr");
    graph.push_op_var(
        entry,
        OpKind::IndirectCall {
            funcptr,
            args: vec![result],
            graphs: None,
            family_key: None,
            result_ty: ValueType::Int,
        },
        true,
    );
    graph.set_return(entry, None);

    assert_eq!(replace_struct_ctors(&mut graph), 1);
    assert_eq!(struct_ctor_ops(&graph), (0, 1, 1));
    let news = struct_news(&graph);
    assert_eq!(news.len(), 1);
    let call_arg = graph
        .block(graph.startblock)
        .operations
        .iter()
        .find_map(|op| match &op.kind {
            OpKind::IndirectCall { args, .. } => args.first().cloned(),
            _ => None,
        });
    assert_eq!(call_arg.as_ref(), Some(&news[0]));
}

/// `FunctionReprBase.call` builds one `vlist` for the single
/// `indirect_call`. The same aggregate in two argument positions is
/// one object; a second aggregate is a second object.
#[test]
fn aggregate_passed_twice_to_an_indirect_call_shares_one_copy() {
    let mut graph = FunctionGraph::new("struct_ctor_indirect_dup");
    let entry = graph.startblock;
    let owner = "error::DictKeyError";
    let first = graph
        .push_op_var(
            entry,
            OpKind::Call {
                target: CallTarget::synthetic_transparent_struct_ctor(
                    vec!["error".to_string()],
                    "DictKeyError",
                ),
                args: Vec::new(),
                result_ty: ValueType::Ref(Some(owner.to_string())),
            },
            true,
        )
        .expect("first struct ctor");
    let first_payload = graph
        .push_op_var(entry, OpKind::ConstInt(1), true)
        .expect("first payload");
    graph.push_op_var(
        entry,
        OpKind::FieldWrite {
            base: first.clone(),
            field: FieldDescriptor::new("kind", Some(owner.to_string())),
            value: LinkArg::Value(first_payload),
            ty: ValueType::Int,
        },
        false,
    );
    let second = graph
        .push_op_var(
            entry,
            OpKind::Call {
                target: CallTarget::synthetic_transparent_struct_ctor(
                    vec!["error".to_string()],
                    "DictKeyError",
                ),
                args: Vec::new(),
                result_ty: ValueType::Ref(Some(owner.to_string())),
            },
            true,
        )
        .expect("second struct ctor");
    let second_payload = graph
        .push_op_var(entry, OpKind::ConstInt(2), true)
        .expect("second payload");
    graph.push_op_var(
        entry,
        OpKind::FieldWrite {
            base: second.clone(),
            field: FieldDescriptor::new("kind", Some(owner.to_string())),
            value: LinkArg::Value(second_payload),
            ty: ValueType::Int,
        },
        false,
    );
    let funcptr = graph
        .push_op_var(entry, OpKind::ConstRefAddr(0x1000), true)
        .expect("funcptr");
    graph.push_op_var(
        entry,
        OpKind::IndirectCall {
            funcptr,
            args: vec![first.clone(), first, second],
            graphs: None,
            family_key: None,
            result_ty: ValueType::Int,
        },
        true,
    );
    graph.set_return(entry, None);

    assert_eq!(replace_struct_ctors(&mut graph), 2);
    assert_eq!(struct_ctor_ops(&graph), (0, 2, 2));
    let news = struct_news(&graph);
    assert_eq!(news.len(), 2);
    let call_args = graph
        .block(graph.startblock)
        .operations
        .iter()
        .find_map(|op| match &op.kind {
            OpKind::IndirectCall { args, .. } => Some(args.clone()),
            _ => None,
        })
        .expect("indirect call");
    assert_eq!(call_args.len(), 3);
    assert_eq!(call_args[0], call_args[1]);
    assert_ne!(call_args[0], call_args[2]);
    assert!(news.contains(&call_args[0]));
    assert!(news.contains(&call_args[2]));
    assert_ne!(news[0], news[1]);
}

/// The successor parameter is the aggregate variable itself. The body
/// must read the materialized copy, not the constructor variable the
/// replacement removed.
#[test]
fn shared_inputarg_reads_the_materialized_struct_copy() {
    let mut graph = FunctionGraph::new("struct_ctor_shared_phi");
    let entry = graph.startblock;
    let owner = "error::DictKeyError";
    let result = graph
        .push_op_var(
            entry,
            OpKind::Call {
                target: CallTarget::synthetic_transparent_struct_ctor(
                    vec!["error".to_string()],
                    "DictKeyError",
                ),
                args: Vec::new(),
                result_ty: ValueType::Ref(Some(owner.to_string())),
            },
            true,
        )
        .expect("struct ctor");
    let payload = graph
        .push_op_var(entry, OpKind::ConstInt(1), true)
        .expect("payload");
    graph.push_op_var(
        entry,
        OpKind::FieldWrite {
            base: result.clone(),
            field: FieldDescriptor::new("kind", Some(owner.to_string())),
            value: LinkArg::Value(payload),
            ty: ValueType::Int,
        },
        false,
    );
    let (join, _) = graph.create_block_with_arg_vars(1);
    graph.block_mut(join).inputargs = vec![result.clone()];
    graph.push_op_var(
        join,
        OpKind::Call {
            target: CallTarget::function_path(["slice", "index"]),
            args: crate::model::call_args(vec![result.clone()]),
            result_ty: ValueType::Int,
        },
        true,
    );
    graph.set_goto(entry, join, vec![result.clone()]);
    graph.set_return(join, None);

    assert_eq!(replace_struct_ctors(&mut graph), 1);
    let news = struct_news(&graph);
    assert_eq!(news.len(), 1);
    let passed = graph.block(entry).exits[0]
        .args
        .first()
        .and_then(LinkArg::as_variable)
        .cloned();
    assert_eq!(passed.as_ref(), Some(&news[0]));
    let join_block = graph.block(join);
    let call_arg = join_block.operations.iter().find_map(|op| match &op.kind {
        OpKind::Call { args, .. } => args.first().and_then(LinkArg::as_variable).cloned(),
        _ => None,
    });
    assert_eq!(call_arg.as_ref(), join_block.inputargs.first());
    assert_eq!(call_arg, passed);
}

/// Two edges into one shared parameter each pass their own copy, and the
/// join reads one phi rather than the first edge's object.
#[test]
fn two_edges_into_a_shared_inputarg_keep_both_copies() {
    let mut graph = FunctionGraph::new("struct_ctor_two_edges");
    let entry = graph.startblock;
    let owner = "error::DictKeyError";
    let result = graph
        .push_op_var(
            entry,
            OpKind::Call {
                target: CallTarget::synthetic_transparent_struct_ctor(
                    vec!["error".to_string()],
                    "DictKeyError",
                ),
                args: Vec::new(),
                result_ty: ValueType::Ref(Some(owner.to_string())),
            },
            true,
        )
        .expect("struct ctor");
    let payload = graph
        .push_op_var(entry, OpKind::ConstInt(1), true)
        .expect("payload");
    graph.push_op_var(
        entry,
        OpKind::FieldWrite {
            base: result.clone(),
            field: FieldDescriptor::new("kind", Some(owner.to_string())),
            value: LinkArg::Value(payload),
            ty: ValueType::Int,
        },
        false,
    );
    let cond = graph
        .push_op_var(entry, OpKind::ConstBool(true), true)
        .expect("cond");
    let (join, _) = graph.create_block_with_arg_vars(1);
    graph.block_mut(join).inputargs = vec![result.clone()];
    graph.push_op_var(
        join,
        OpKind::Call {
            target: CallTarget::function_path(["slice", "index"]),
            args: crate::model::call_args(vec![result.clone()]),
            result_ty: ValueType::Int,
        },
        true,
    );
    graph.set_return(join, None);
    graph.block_mut(entry).exitswitch = Some(crate::model::ExitSwitch::Value(cond));
    graph.block_mut(entry).exits = vec![
        crate::model::Link::from_variables(
            &graph,
            vec![result.clone()],
            join,
            Some(crate::model::ExitCase::Bool(true)),
        )
        .with_prevblock(entry),
        crate::model::Link::from_variables(
            &graph,
            vec![result.clone()],
            join,
            Some(crate::model::ExitCase::Bool(false)),
        )
        .with_prevblock(entry),
    ];

    assert_eq!(replace_struct_ctors(&mut graph), 1);
    let news = struct_news(&graph);
    assert_eq!(news.len(), 2);
    let passed: Vec<_> = graph
        .block(entry)
        .exits
        .iter()
        .map(|link| link.args.first().and_then(LinkArg::as_variable).cloned())
        .collect();
    assert_eq!(passed[0].as_ref(), Some(&news[0]));
    assert_eq!(passed[1].as_ref(), Some(&news[1]));
    assert_ne!(passed[0], passed[1]);
    let join_block = graph.block(join);
    let call_arg = join_block.operations.iter().find_map(|op| match &op.kind {
        OpKind::Call { args, .. } => args.first().and_then(LinkArg::as_variable).cloned(),
        _ => None,
    });
    assert_eq!(call_arg.as_ref(), join_block.inputargs.first());
    assert_ne!(call_arg, passed[0]);
    assert_ne!(call_arg, passed[1]);
}

/// Two by-value copies of one aggregate are two allocations. Mutating
/// one copy's field does not write the other.
#[test]
fn by_value_copy_then_mutation_does_not_change_the_other() {
    let mut graph = FunctionGraph::new("struct_ctor_copy");
    let entry = graph.startblock;
    let owner = "error::DictKeyError";
    let result = graph
        .push_op_var(
            entry,
            OpKind::Call {
                target: CallTarget::synthetic_transparent_struct_ctor(
                    vec!["error".to_string()],
                    "DictKeyError",
                ),
                args: Vec::new(),
                result_ty: ValueType::Ref(Some(owner.to_string())),
            },
            true,
        )
        .expect("struct ctor");
    let payload = graph
        .push_op_var(entry, OpKind::ConstInt(1), true)
        .expect("payload");
    graph.push_op_var(
        entry,
        OpKind::FieldWrite {
            base: result.clone(),
            field: FieldDescriptor::new("kind", Some(owner.to_string())),
            value: LinkArg::Value(payload.clone()),
            ty: ValueType::Int,
        },
        false,
    );
    let (next, args) = graph.create_block_with_arg_vars(2);
    let orig = args[0].clone();
    let copy = args[1].clone();
    graph.push_op_var(
        next,
        OpKind::FieldWrite {
            base: copy.clone(),
            field: FieldDescriptor::new("kind", Some(owner.to_string())),
            value: LinkArg::Value(payload),
            ty: ValueType::Int,
        },
        false,
    );
    graph.push_op_var(
        next,
        OpKind::FieldRead {
            base: orig.clone(),
            field: FieldDescriptor::new("kind", Some(owner.to_string())),
            ty: ValueType::Int,
            pure: true,
        },
        true,
    );
    graph.set_goto(entry, next, vec![result.clone(), result]);
    graph.set_return(next, None);

    assert_eq!(replace_struct_ctors(&mut graph), 1);
    let news = struct_news(&graph);
    assert_eq!(news.len(), 2);
    assert_ne!(news[0], news[1]);
    let entry = graph.block(graph.startblock);
    let link_args: Vec<&Variable> = entry.exits[0]
        .args
        .iter()
        .filter_map(LinkArg::as_variable)
        .collect();
    assert_eq!(link_args, vec![&news[0], &news[1]]);
    let join = &graph.blocks[entry.exits[0].target.0];
    assert_eq!(join.inputargs.len(), 2);
    assert_ne!(join.inputargs[0], join.inputargs[1]);
    let mutated = join.operations.iter().find_map(|op| match &op.kind {
        OpKind::FieldWrite { base, field, .. } if field.name == "kind" => Some(base.clone()),
        _ => None,
    });
    let read = join.operations.iter().find_map(|op| match &op.kind {
        OpKind::FieldRead { base, field, .. } if field.name == "kind" => Some(base.clone()),
        _ => None,
    });
    assert_eq!(mutated.as_ref(), Some(&join.inputargs[1]));
    assert_eq!(read.as_ref(), Some(&join.inputargs[0]));
    assert_ne!(mutated, read);
}

/// The rewrite is the last step of the final simplify, after boxing fusion
/// and the consumer rewrites that still match a constructor. The pre-pass
/// simplify must not steal those constructors.
#[test]
fn final_simplify_rewrites_struct_ctors_prepass_does_not() {
    let mut graph = struct_ctor_graph(false);
    simplify_lowered_graph(&mut graph, &empty_struct_attrs(), false);
    assert_eq!(struct_ctor_ops(&graph), (1, 0, 1));
    simplify_lowered_graph(&mut graph, &empty_struct_attrs(), true);
    assert_eq!(struct_ctor_ops(&graph), (0, 0, 0));
    assert_eq!(same_as_count(&graph), 0);
}

/// A field-less struct has no size descr (`all_fielddescrs` is empty),
/// so a by-value escape keeps the constructor rather than allocating.
#[test]
fn field_less_struct_ctor_is_not_allocated() {
    let mut graph = FunctionGraph::new("unit_struct");
    let entry = graph.startblock;
    let owner = "ops::RangeFull";
    let result = graph
        .push_op_var(
            entry,
            OpKind::Call {
                target: CallTarget::synthetic_transparent_struct_ctor(
                    vec!["ops".to_string()],
                    "RangeFull",
                ),
                args: Vec::new(),
                result_ty: ValueType::Ref(Some(owner.to_string())),
            },
            true,
        )
        .expect("struct ctor");
    graph.set_return(entry, Some(result));
    assert_eq!(replace_struct_ctors(&mut graph), 0);
    let ctors = graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter(|op| {
            matches!(
                &op.kind,
                OpKind::Call {
                    target: CallTarget::SyntheticTransparentCtor {
                        is_struct: true,
                        ..
                    },
                    ..
                }
            )
        })
        .count();
    let news = graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter(|op| matches!(&op.kind, OpKind::New { .. }))
        .count();
    assert_eq!(ctors, 1);
    assert_eq!(news, 0);
}

/// A closure environment has no registered layout, so it is never a `New`.
#[test]
fn closure_env_ctor_is_not_allocated() {
    let mut graph = FunctionGraph::new("closure_ctor");
    let entry = graph.startblock;
    let owner = "body::closure";
    let result = graph
        .push_op_var(
            entry,
            OpKind::Call {
                target: CallTarget::synthetic_transparent_struct_ctor(
                    vec!["body".to_string()],
                    "closure",
                ),
                args: Vec::new(),
                result_ty: ValueType::Ref(Some(owner.to_string())),
            },
            true,
        )
        .expect("closure ctor");
    let payload = graph
        .push_op_var(entry, OpKind::ConstInt(1), true)
        .expect("capture");
    graph.push_op_var(
        entry,
        OpKind::FieldWrite {
            base: result.clone(),
            field: FieldDescriptor::new("capture", Some(owner.to_string())),
            value: LinkArg::Value(payload),
            ty: ValueType::Int,
        },
        false,
    );
    graph.set_return(entry, Some(result));
    assert_eq!(replace_struct_ctors(&mut graph), 0);
    let news = graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter(|op| matches!(&op.kind, OpKind::New { .. }))
        .count();
    assert_eq!(news, 0);
}

#[test]
fn declined_disc_combinator_leaves_disconnected_blocks_that_cleanup_removes() {
    let mut graph = FunctionGraph::new("result_map_missing_closure");
    let entry = graph.startblock;
    let recv = graph
        .push_op_var(entry, OpKind::ConstInt(0), true)
        .expect("receiver");
    let result = graph
        .push_op_var(
            entry,
            OpKind::Call {
                target: CallTarget::method("map", Some("core::result::Result".to_string())),
                args: crate::model::call_args(vec![recv]),
                result_ty: ValueType::Ref(None),
            },
            true,
        )
        .expect("map");
    let cont = graph.create_block();
    graph.set_goto(entry, cont, vec![]);
    graph.set_return(cont, None);
    let site = super::DiscCombinatorSite {
        kind: super::DiscCombinator::ResultMap,
        result_var: result,
        call_args: Vec::new(),
        recv_owner: "core::result::Result".into(),
        recv_tag0_owner: "core::result::Result::Ok".into(),
        recv_tag1_owner: "core::result::Result::Err".into(),
        payload0_ty: ValueType::Int,
        payload1_ty: ValueType::Int,
        payload0_class: None,
        payload1_class: None,
        payload0_is_raw_u8: false,
        payload1_is_raw_u8: false,
        result_owner: "core::result::Result".into(),
        result_tag0_owner: "core::result::Result::Ok".into(),
        result_tag1_owner: "core::result::Result::Err".into(),
        result_payload0_ty: ValueType::Int,
        result_payload1_ty: ValueType::Int,
        result_payload0_class: None,
        result_payload1_class: None,
        call_once_owner: String::new(),
        fn_item_segments: None,
        fn_item_resolved_path: None,
        fn_item_ctor: None,
        args_tuple_suffix: String::new(),
        gc_mut_ref_root: None,
        call_result_ty: ValueType::Int,
        call_result_class: None,
        carrier_recv: false,
        recv_niche: false,
        recv_ty: None,
        scalar_niche: false,
        result_niche: false,
        result_scalar_niche: false,
        result_option_of_rust_vec: false,
        niche_null_cast: None,
        int_null: None,
        result_int_null: None,
        result_niche_null_cast: None,
        recv_tag0_vsid: None,
        recv_tag1_vsid: None,
        result_tag0_vsid: None,
        result_tag1_vsid: None,
        result_none_vsid: None,
        stored_scoped_result: None,
    };
    let live_before: std::collections::HashSet<_> =
        graph.blocks.iter().map(|block| block.id).collect();
    let rewritten = super::rewire_disc_combinator_sites(
        &mut graph,
        &[site],
        crate::ErrorCarrierSpec::default(),
    );
    assert_eq!(rewritten, 0);
    let leftovers: Vec<_> = graph
        .blocks
        .iter()
        .filter(|block| !live_before.contains(&block.id))
        .map(|block| block.id)
        .collect();
    assert!(
        !leftovers.is_empty(),
        "a declined combinator site must leave the blocks it created"
    );
    crate::model::clear_unreachable_blocks(&mut graph);
    for id in leftovers {
        let block = graph.block(id);
        assert!(
            block.operations.is_empty() && block.exits.is_empty(),
            "clear_unreachable_blocks must empty disconnected decline leftovers"
        );
    }
}

/// Final simplify must not steal the cluster either: fusion still has
/// to see the construct-on-stack spelling after class addresses land.
#[test]
fn final_simplify_leaves_boxing_cluster_ctors_including_nested_header() {
    let mut graph = boxing_cluster_with_nested_header();
    simplify_lowered_graph(&mut graph, &std::collections::HashMap::new(), true);
    assert_eq!(boxing_cluster_ctor_new_counts(&graph), (2, 0));
}

/// A declared-Raw ADT pointer is a raw address word (`history.py`
/// `getkind` of a raw `Ptr` is `"int"`), so
/// `dont_look_inside_return_token` is `"raw:Owner"` — the int-bank
/// token `raw_address_owner_root` names. Look-inside graphs stamp
/// that token as FUNC.RESULT (`call.py` `RESULT == FUNC.RESULT`).
/// Residual callees keep the token through `stamp_return_token`.
#[test]
fn ordinary_raw_adt_pointer_stamps_raw_owner_func_result() {
    use std::collections::{HashMap, HashSet};
    let mut owner = struct_decl(0, ident_path(&["fixture", "Owner"]), i64_field(), false);
    owner["layout"] = c_layout();
    let fun = |def_id: u64, leaf: &str, output: serde_json::Value| {
        serde_json::json!({
            "def_id": def_id,
            "item_meta": fixture_item_meta(ident_path(&["fixture", leaf])),
            "signature": {
                "is_unsafe": false,
                "inputs": [],
                "output": output
            },
            "body": "Opaque"
        })
    };
    let file = serde_json::json!({
        "charon_version": "0.1.201",
        "has_errors": false,
        "translated": {
            "crate_name": "fixture",
            "type_decls": [owner],
            "fun_decls": [
                fun(0, "get_raw_owner", serde_json::json!({
                    "RawPtr": [
                        {"Adt": {"id": 0, "generics": {
                            "regions": [], "types": [],
                            "const_generics": [], "trait_refs": []
                        }, "builtin": null}},
                        "Const"
                    ]
                })),
                fun(1, "returns_i64", serde_json::json!({
                    "Scalar": {"Integer": {"Signed": "I64"}}
                }))
            ],
            "global_decls": [],
            "trait_decls": [],
            "trait_impls": []
        }
    });
    let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture Llbc parses");
    let empty_gc: HashSet<majit_ir::descr::StructId> = HashSet::new();
    let empty_names: HashSet<String> = HashSet::new();
    let empty_hints: HashMap<String, Vec<String>> = HashMap::new();
    let spec = crate::ErrorCarrierSpec::default();
    let header_of = |fd: &majit_charon_reader::ullbc::FunDecl| {
        super::SemanticFunctionHeader::new(
            &llbc,
            fd,
            fd.item_meta
                .name_path_str()
                .rsplit("::")
                .next()
                .unwrap()
                .to_string(),
            "fixture".into(),
            &fd.signature,
            &empty_names,
            &empty_names,
            &empty_names,
            &empty_hints,
            spec,
            &empty_gc,
            &std::collections::HashSet::<String>::new(),
            &empty_names,
            &format!(
                "fixture::{}",
                fd.item_meta.name_path_str().rsplit("::").next().unwrap()
            ),
            None,
        )
    };

    let ptr_fd = llbc.fn_by_id(0).expect("get_raw_owner");
    assert_eq!(
        dont_look_inside_return_token(
            &ptr_fd.signature.output,
            &llbc,
            spec,
            &empty_gc,
            &std::collections::HashSet::<String>::new(),
            None,
        )
        .as_deref(),
        Some("raw:Owner"),
        "declared-Raw ADT pointer stays an int-bank residual token"
    );
    let ptr_header = header_of(ptr_fd);
    assert_eq!(
        ptr_header.return_type.as_deref(),
        Some("raw:Owner"),
        "look_inside FUNC.RESULT of a raw Ptr is the int-bank token, got {:?}",
        ptr_header.return_type
    );

    let i64_fd = llbc.fn_by_id(1).expect("returns_i64");
    assert_eq!(
        dont_look_inside_return_token(
            &i64_fd.signature.output,
            &llbc,
            spec,
            &empty_gc,
            &std::collections::HashSet::<String>::new(),
            None,
        )
        .as_deref(),
        Some("i64")
    );
    assert_eq!(
        header_of(i64_fd).return_type.as_deref(),
        Some("i64"),
        "a machine i64 result still stamps FUNC.RESULT"
    );
}

/// `push_roots() -> RootScope` is a by-value raw ADT (save_point word).
/// `history.getkind` of that word is int; a `"ref"` token would put the
/// save_point in a JITFRAME GCREF slot.
#[test]
fn by_value_raw_adt_stamps_raw_owner_return_token() {
    use std::collections::HashSet;
    let owner = struct_decl(0, ident_path(&["fixture", "RootScope"]), i64_field(), false);
    let fun = serde_json::json!({
        "def_id": 0,
        "item_meta": fixture_item_meta(ident_path(&["fixture", "push_roots"])),
        "signature": {
            "is_unsafe": false,
            "inputs": [],
            "output": {"Adt": {"id": 0, "generics": {
                "regions": [], "types": [],
                "const_generics": [], "trait_refs": []
            }, "builtin": null}}
        },
        "body": "Opaque"
    });
    let file = serde_json::json!({
        "charon_version": "0.1.201",
        "has_errors": false,
        "translated": {
            "crate_name": "fixture",
            "type_decls": [owner],
            "fun_decls": [fun],
            "global_decls": [],
            "trait_decls": [],
            "trait_impls": []
        }
    });
    let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture Llbc parses");
    let empty_gc: HashSet<majit_ir::descr::StructId> = HashSet::new();
    let fd = llbc.fn_by_id(0).expect("push_roots");
    assert!(
        matches!(
            tyref_to_value_type(&fd.signature.output, &llbc),
            ValueType::Int
        ),
        "by-value one-word raw ADT lives in the int bank, matching FUNC.RESULT"
    );
    assert_eq!(
        dont_look_inside_return_token(
            &fd.signature.output,
            &llbc,
            crate::ErrorCarrierSpec::default(),
            &empty_gc,
            &HashSet::<String>::new(),
            None,
        )
        .as_deref(),
        Some("raw:RootScope"),
        "by-value raw ADT residual stays an int-bank token"
    );
}

/// Loads the real interpreter LLBC to anchor fixed-array effect identity
/// to `_random::Random::genrand32`.
#[test]
#[ignore]
fn random_genrand32_fixed_array_keeps_concrete_identity() {
    use crate::model::{OpKind, ValueType};

    let path = crate::runtime_names::artifacts::INTERPRETER_ULLBC;
    let llbc = crate::test_support::load_ullbc(path);
    let fd = llbc
        .iter_local_fns()
        .find(|fd| fd.item_meta.name_path_str().ends_with("::genrand32"))
        .expect("_random::Random::genrand32 in interpreter LLBC");
    crate::test_support::with_lowering(llbc, |context| {
        let graph = super::lower_fun_decl(context, fd).expect("lower Random::genrand32");

        let mut reads = 0usize;
        let mut writes = 0usize;
        for op in graph.blocks.iter().flat_map(|block| &block.operations) {
            match &op.kind {
                OpKind::ArrayRead {
                    item_ty,
                    array_type_id,
                    nolength,
                    ..
                } => {
                    reads += 1;
                    assert_eq!(*item_ty, ValueType::Unsigned);
                    assert_eq!(array_type_id.as_deref(), Some("[u32;624]"));
                    assert!(*nolength);
                }
                OpKind::ArrayWrite {
                    item_ty,
                    array_type_id,
                    nolength,
                    ..
                } => {
                    writes += 1;
                    assert_eq!(*item_ty, ValueType::Unsigned);
                    assert_eq!(array_type_id.as_deref(), Some("[u32;624]"));
                    assert!(*nolength);
                }
                _ => {}
            }
        }
        assert!(reads >= 1);
        assert!(writes >= 1);
    });
}

/// `UnsafeCell::{new,get,get_mut}` on `RBigIntGcRoot` is the cell word.
/// Charon spells the callee `core::cell::<Impl>::new`, and the annotator
/// then sees `cell::UnsafeCell::new`. The lowering aliases that call to
/// its operand, so the graph must not keep the call.
#[test]
fn rbigint_gc_root_unsafecell_calls_are_word_identity() {
    use crate::model::{CallTarget, OpKind};

    let path = crate::runtime_names::artifacts::MAJIT_RLIB_ULLBC;
    let llbc = crate::test_support::load_ullbc(path);
    for name in [
        "majit_rlib::rbigint::gc::<Impl>::new",
        "majit_rlib::rbigint::gc::<Impl>::set",
    ] {
        let fd = llbc
            .iter_local_fns()
            .find(|fd| fd.item_meta.name_path_str() == name)
            .unwrap_or_else(|| panic!("{name} in majit-rlib LLBC"));
        crate::test_support::with_lowering(llbc, |context| {
            let graph =
                super::lower_fun_decl(context, fd).unwrap_or_else(|e| panic!("lower {name}: {e}"));
            for op in graph.blocks.iter().flat_map(|block| &block.operations) {
                let OpKind::Call { target, .. } = &op.kind else {
                    continue;
                };
                let hit = match target {
                    CallTarget::FunctionPath { segments, .. } => {
                        segments.iter().any(|s| s.contains("UnsafeCell"))
                    }
                    CallTarget::Method { receiver_root, .. } => receiver_root
                        .as_deref()
                        .is_some_and(|root| root.contains("UnsafeCell")),
                    _ => false,
                };
                assert!(!hit, "{name} still calls {target:?}");
            }
        });
    }
}

/// `s.flag.get()` of `S { flag: Cell<bool> }` is that field's value read.
/// `g(&Cell<bool>)` is an offset-0 `raw_load` (`FnPtrCell::get`).
/// `h(s.ptr.get())` of `Cell<*mut u8>` is the `ptr` field's value read.
/// The existing UnsafeCell identity test loads real majit-rlib LLBC and
/// cannot spell a struct field plus `Cell::get`.
#[test]
fn cell_get_of_a_struct_field_is_that_fields_value_read() {
    use crate::model::{CallTarget, OpKind, ValueType};

    let bool_ty = serde_json::json!({"Scalar": "Bool"});
    let ptr_ty = window_mut_u8_ptr();
    let cell_adt = serde_json::json!({
        "Adt": {
            "id": 1,
            "builtin": null,
            "generics": {
                "regions": [],
                "types": [bool_ty.clone()],
                "const_generics": [],
                "trait_refs": []
            }
        }
    });
    let cell_ptr_adt = serde_json::json!({
        "Adt": {
            "id": 1,
            "builtin": null,
            "generics": {
                "regions": [],
                "types": [ptr_ty.clone()],
                "const_generics": [],
                "trait_refs": []
            }
        }
    });
    let cell_ref = serde_json::json!({"Ref": ["Erased", cell_adt.clone(), "Shared"]});
    let cell_ptr_ref = serde_json::json!({"Ref": ["Erased", cell_ptr_adt.clone(), "Shared"]});
    let s_adt = serde_json::json!({
        "Adt": {"id": 0, "builtin": null, "generics": window_empty_generics()}
    });
    let s_ref = serde_json::json!({"Ref": ["Erased", s_adt.clone(), "Shared"]});
    let s_decl = serde_json::json!({
        "def_id": 0,
        "item_meta": window_meta(&["fixture", "S"], true),
        "kind": {"Struct": [
            {
                "name": "flag",
                "ty": cell_adt.clone(),
                "attr_info": null
            },
            {
                "name": "ptr",
                "ty": cell_ptr_adt.clone(),
                "attr_info": null
            }
        ]}
    });
    let typevar_t = serde_json::json!({"TypeVar": {"Bound": [0, 0]}});
    let transparent_layout = serde_json::json!([{
        "key": "x86_64-unknown-linux-gnu",
        "value": {
            "size": 8,
            "align": 8,
            "variant_layouts": [{"field_offsets": [0]}],
            "repr": {"repr_algo": "Rust", "transparent": true}
        }
    }]);
    let unsafecell_decl = serde_json::json!({
        "def_id": 2,
        "item_meta": window_meta(&["core", "cell", "UnsafeCell"], false),
        "kind": {"Struct": [{
            "name": "value",
            "ty": typevar_t.clone(),
            "attr_info": null
        }]},
        "layout": transparent_layout.clone()
    });
    let cell_decl = serde_json::json!({
        "def_id": 1,
        "item_meta": window_meta(&["core", "cell", "Cell"], false),
        "kind": {"Struct": [{
            "name": "value",
            "ty": {
                "Adt": {
                    "id": 2,
                    "builtin": null,
                    "generics": {
                        "regions": [],
                        "types": [typevar_t],
                        "const_generics": [],
                        "trait_refs": []
                    }
                }
            },
            "attr_info": null
        }]},
        "layout": transparent_layout
    });
    let unit_ty = serde_json::json!({
        "Adt": {"builtin": "Tuple", "generics": {"types": []}}
    });
    let cell_get = window_opaque_fun(
        2,
        &["cell", "Cell", "get"],
        vec![cell_ref.clone()],
        bool_ty.clone(),
    );
    let cell_set = window_opaque_fun(
        6,
        &["core", "cell", "Cell", "set"],
        vec![cell_ref.clone(), bool_ty.clone()],
        unit_ty.clone(),
    );
    let user_cell_get = window_opaque_fun(
        4,
        &["fixture", "Cell", "get"],
        vec![cell_ref.clone()],
        bool_ty.clone(),
    );
    let flag_place = window_place(
        serde_json::json!({"Projection": [
            window_place(serde_json::json!({"Projection": [
                window_place(serde_json::json!({"Local": 1}), &s_ref),
                "Deref"
            ]}), &s_adt),
            {"Field": [null, 0]}
        ]}),
        &cell_adt,
    );
    let ptr_place = window_place(
        serde_json::json!({"Projection": [
            window_place(serde_json::json!({"Projection": [
                window_place(serde_json::json!({"Local": 1}), &s_ref),
                "Deref"
            ]}), &s_adt),
            {"Field": [null, 1]}
        ]}),
        &cell_ptr_adt,
    );
    let (unwind, ret) = window_unwind_and_return_blocks();
    let call_get = |fun: u64,
                    arg_ty: &serde_json::Value,
                    arg_local: u64,
                    dest_ty: &serde_json::Value| {
        serde_json::json!({"Call": {"call": {
            "func": {"Regular": {
                "kind": {"Fun": fun},
                "generics": window_empty_generics()
            }},
            "args": [{"Read": window_place(serde_json::json!({"Local": arg_local}), arg_ty)}]}, "dest": window_place(serde_json::json!({"Local": 0}), dest_ty), "target": 2, "on_unwind": 1}})
    };
    let f = serde_json::json!({
        "def_id": 0,
        "item_meta": window_meta(&["fixture", "f"], true),
        "signature": {"is_unsafe": false, "inputs": [s_ref.clone()], "output": bool_ty.clone()},
        "body": {"Unstructured": {
            "span": window_span(),
            "locals": {"arg_count": 1, "locals": [
                window_local(0, &bool_ty),
                window_local(1, &s_ref),
                window_local(2, &cell_ref)
            ]},
            "body": [
                {
                    "statements": [{
                        "span": window_span(),
                        "kind": {"Assign": [
                            window_place(serde_json::json!({"Local": 2}), &cell_ref),
                            {"Ref": {
                                "place": flag_place.clone(),
                                "kind": "Shared",
                                "ptr_metadata": null
                            }}
                        ]}
                    }],
                    "kind": "Regular",
                    "terminator": {"span": window_span(), "kind": call_get(2, &cell_ref, 2, &bool_ty)}
                },
                unwind.clone(),
                ret.clone()
            ]
        }}
    });
    let g = serde_json::json!({
        "def_id": 1,
        "item_meta": window_meta(&["fixture", "g"], true),
        "signature": {"is_unsafe": false, "inputs": [cell_ref.clone()], "output": bool_ty.clone()},
        "body": {"Unstructured": {
            "span": window_span(),
            "locals": {"arg_count": 1, "locals": [
                window_local(0, &bool_ty),
                window_local(1, &cell_ref)
            ]},
            "body": [
                {
                    "statements": [],
                    "kind": "Regular",
                    "terminator": {"span": window_span(), "kind": call_get(2, &cell_ref, 1, &bool_ty)}
                },
                unwind.clone(),
                ret.clone()
            ]
        }}
    });
    let h = serde_json::json!({
        "def_id": 3,
        "item_meta": window_meta(&["fixture", "h"], true),
        "signature": {"is_unsafe": false, "inputs": [s_ref.clone()], "output": ptr_ty.clone()},
        "body": {"Unstructured": {
            "span": window_span(),
            "locals": {"arg_count": 1, "locals": [
                window_local(0, &ptr_ty),
                window_local(1, &s_ref),
                window_local(2, &cell_ptr_ref)
            ]},
            "body": [
                {
                    "statements": [{
                        "span": window_span(),
                        "kind": {"Assign": [
                            window_place(serde_json::json!({"Local": 2}), &cell_ptr_ref),
                            {"Ref": {
                                "place": ptr_place,
                                "kind": "Shared",
                                "ptr_metadata": null
                            }}
                        ]}
                    }],
                    "kind": "Regular",
                    "terminator": {"span": window_span(), "kind": call_get(2, &cell_ptr_ref, 2, &ptr_ty)}
                },
                unwind.clone(),
                ret.clone()
            ]
        }}
    });
    let call_set = serde_json::json!({"Call": {"call": {
        "func": {"Regular": {
            "kind": {"Fun": 6},
            "generics": window_empty_generics()
        }},
        "args": [
            {"Move": window_place(serde_json::json!({"Local": 2}), &cell_ref)},
            {"Const": [{"Bool": true}, {"Scalar": "Bool"}]}
        ]
    }, "dest": window_place(serde_json::json!({"Local": 0}), &unit_ty), "target": 2, "on_unwind": 1}});
    let set_flag = serde_json::json!({
        "def_id": 7,
        "item_meta": window_meta(&["fixture", "set_flag"], true),
        "signature": {"is_unsafe": false, "inputs": [s_ref.clone()], "output": unit_ty.clone()},
        "body": {"Unstructured": {
            "span": window_span(),
            "locals": {"arg_count": 1, "locals": [
                window_local(0, &unit_ty),
                window_local(1, &s_ref),
                window_local(2, &cell_ref)
            ]},
            "body": [
                {
                    "statements": [{
                        "span": window_span(),
                        "kind": {"Assign": [
                            window_place(serde_json::json!({"Local": 2}), &cell_ref),
                            {"Ref": {
                                "place": flag_place.clone(),
                                "kind": "Shared",
                                "ptr_metadata": null
                            }}
                        ]}
                    }],
                    "kind": "Regular",
                    "terminator": {"span": window_span(), "kind": call_set}
                },
                unwind.clone(),
                ret.clone()
            ]
        }}
    });
    let user_get = serde_json::json!({
        "def_id": 5,
        "item_meta": window_meta(&["fixture", "user_get"], true),
        "signature": {"is_unsafe": false, "inputs": [s_ref.clone()], "output": bool_ty.clone()},
        "body": {"Unstructured": {
            "span": window_span(),
            "locals": {"arg_count": 1, "locals": [
                window_local(0, &bool_ty),
                window_local(1, &s_ref),
                window_local(2, &cell_ref)
            ]},
            "body": [
                {
                    "statements": [{
                        "span": window_span(),
                        "kind": {"Assign": [
                            window_place(serde_json::json!({"Local": 2}), &cell_ref),
                            {"Ref": {
                                "place": flag_place,
                                "kind": "Shared",
                                "ptr_metadata": null
                            }}
                        ]}
                    }],
                    "kind": "Regular",
                    "terminator": {"span": window_span(), "kind": call_get(4, &cell_ref, 2, &bool_ty)}
                },
                unwind,
                ret
            ]
        }}
    });
    let llbc = window_llbc(
        vec![s_decl, cell_decl, unsafecell_decl],
        vec![
            f,
            g,
            cell_get,
            h,
            user_cell_get,
            user_get,
            cell_set,
            set_flag,
        ],
    );
    let is_cell_value_descr = |field: &FieldDescriptor| {
        field.name == "value"
            && field.owner_root.as_deref().is_some_and(|owner| {
                owner == "Cell" || owner.ends_with("::Cell") || owner.contains("cell::Cell")
            })
    };
    let field_is_outer_flag = |field: &FieldDescriptor| {
        field.name == "flag"
            && field.owner_root.as_deref().is_some_and(|owner| {
                (owner == "S" || owner.ends_with("::S")) && !owner.contains("Cell")
            })
    };
    let call_target_ends_with = |op: &crate::model::SpaceOperation, leaf_name: &str| match &op.kind
    {
        OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            ..
        } => segments.last().is_some_and(|leaf| leaf == leaf_name),
        OpKind::Call {
            target: CallTarget::Method { name, .. },
            ..
        } => name == leaf_name,
        _ => false,
    };
    let f_graph = crate::test_support::lower_function(&llbc, "f").expect("lower f");
    let f_ops: Vec<_> = f_graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .collect();
    let s_input = f_ops
        .iter()
        .find_map(|op| match &op.kind {
            OpKind::Input { .. } => op.result.clone(),
            _ => None,
        })
        .expect("f has a struct input");
    let flag_reads: Vec<_> = f_ops
        .iter()
        .filter(
            |op| matches!(&op.kind, OpKind::FieldRead { field, .. } if field_is_outer_flag(field)),
        )
        .collect();
    assert_eq!(
        flag_reads.len(),
        1,
        "f must have exactly one FieldRead of outer flag; graph={}",
        f_graph.dump()
    );
    match &flag_reads[0].kind {
        OpKind::FieldRead {
            base,
            field,
            ty,
            pure,
        } => {
            assert_eq!(field.name, "flag");
            assert!(!field.taken_by_address);
            assert_eq!(*ty, ValueType::Bool);
            assert!(
                !*pure,
                "Cell field read is not _pure; graph={}",
                f_graph.dump()
            );
            assert_eq!(
                base,
                &s_input,
                "flag is read from the struct input; graph={}",
                f_graph.dump()
            );
        }
        other => panic!("expected FieldRead, got {other:?}"),
    }
    assert!(
        f_ops.iter().all(|op| match &op.kind {
            OpKind::FieldRead { field, .. } | OpKind::FieldWrite { field, .. } => {
                !is_cell_value_descr(field)
            }
            _ => true,
        }),
        "f must not emit core::cell::Cell.value; graph={}",
        f_graph.dump()
    );
    assert!(
        f_ops.iter().all(|op| !call_target_ends_with(op, "get")),
        "f must not keep Cell::get as a Call; graph={}",
        f_graph.dump()
    );
    let g_err = crate::test_support::lower_function(&llbc, "g")
        .expect_err("g(&Cell<bool>) has no field place and its word is not an address");
    assert!(
        g_err.to_string().contains("the word is not an address"),
        "g(&Cell<bool>) is refused, not aliased; got {g_err}"
    );
    let h_graph = crate::test_support::lower_function(&llbc, "h").expect("lower h");
    let h_ops: Vec<_> = h_graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .collect();
    let ptr_reads: Vec<_> = h_ops
        .iter()
        .filter(|op| matches!(&op.kind, OpKind::FieldRead { field, .. } if field.name == "ptr"))
        .collect();
    assert_eq!(
        ptr_reads.len(),
        1,
        "h must FieldRead outer ptr; graph={}",
        h_graph.dump()
    );
    assert!(
        h_ops.iter().all(|op| !call_target_ends_with(op, "get")),
        "h(s.ptr.get()) of Cell<*mut u8> is that field's value; graph={}",
        h_graph.dump()
    );
    let user_err = crate::test_support::lower_function(&llbc, "user_get")
        .expect_err("a residual callee cannot take &Cell<bool>");
    let user_err = user_err.to_string();
    assert!(
        user_err.contains("repr(transparent) scalar"),
        "user Cell::get must not fold as core::cell::Cell::get; got {user_err}"
    );
    let set_graph = crate::test_support::lower_function(&llbc, "set_flag").expect("lower set_flag");
    let set_ops: Vec<_> = set_graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .collect();
    let set_input = set_ops
        .iter()
        .find_map(|op| match &op.kind {
            OpKind::Input { .. } => op.result.clone(),
            _ => None,
        })
        .expect("set_flag has a struct input");
    let flag_writes: Vec<_> = set_ops
        .iter()
        .filter(
            |op| matches!(&op.kind, OpKind::FieldWrite { field, .. } if field_is_outer_flag(field)),
        )
        .collect();
    assert_eq!(
        flag_writes.len(),
        1,
        "set_flag must have exactly one FieldWrite of outer flag; graph={}",
        set_graph.dump()
    );
    match &flag_writes[0].kind {
        OpKind::FieldWrite { base, field, .. } => {
            assert_eq!(field.name, "flag");
            assert_eq!(
                base,
                &set_input,
                "flag is written on the struct input; graph={}",
                set_graph.dump()
            );
        }
        other => panic!("expected FieldWrite, got {other:?}"),
    }
    assert!(
        set_ops.iter().all(|op| match &op.kind {
            OpKind::FieldRead { field, .. } | OpKind::FieldWrite { field, .. } => {
                !is_cell_value_descr(field)
            }
            _ => true,
        }),
        "set_flag must not emit core::cell::Cell.value; graph={}",
        set_graph.dump()
    );
    assert!(
        set_ops.iter().all(|op| !call_target_ends_with(op, "set")),
        "set_flag must not keep Cell::set as a Call; graph={}",
        set_graph.dump()
    );
}

/// `Cell::get` of a `core::cell::Cell<bool>` parameter has no containing
/// field place, so the result stays the call (`jtransform.py
/// rewrite_op_getfield` has no field to rewrite).
#[test]
fn cell_get_of_an_opaque_cell_without_a_field_place_stays_a_call() {
    use crate::model::{CallTarget, LinkArg, OpKind};

    let bool_ty = serde_json::json!({"Scalar": "Bool"});
    let cell_adt = serde_json::json!({
        "Adt": {
            "id": 0,
            "builtin": null,
            "generics": {
                "regions": [],
                "types": [bool_ty.clone()],
                "const_generics": [],
                "trait_refs": []
            }
        }
    });
    let cell_ref = serde_json::json!({"Ref": ["Erased", cell_adt.clone(), "Shared"]});
    let cell_decl = serde_json::json!({
        "def_id": 0,
        "item_meta": window_meta(&["core", "cell", "Cell"], false),
        "kind": "Opaque"
    });
    let cell_get = window_opaque_fun(
        1,
        &["core", "cell", "Cell", "get"],
        vec![cell_ref.clone()],
        bool_ty.clone(),
    );
    let (unwind, ret) = window_unwind_and_return_blocks();
    let call_get = serde_json::json!({"Call": {"call": {
        "func": {"Regular": {
            "kind": {"Fun": 1},
            "generics": window_empty_generics()
        }},
        "args": [{"Move": window_place(serde_json::json!({"Local": 1}), &cell_ref)}]
    }, "dest": window_place(serde_json::json!({"Local": 0}), &bool_ty), "target": 2, "on_unwind": 1}});
    let f = serde_json::json!({
        "def_id": 0,
        "item_meta": window_meta(&["fixture", "f"], true),
        "signature": {"is_unsafe": false, "inputs": [cell_ref.clone()], "output": bool_ty.clone()},
        "body": {"Unstructured": {
            "span": window_span(),
            "locals": {"arg_count": 1, "locals": [
                window_local(0, &bool_ty),
                window_local(1, &cell_ref)
            ]},
            "body": [
                {
                    "statements": [],
                    "kind": "Regular",
                    "terminator": {"span": window_span(), "kind": call_get}
                },
                unwind,
                ret
            ]
        }}
    });
    let llbc = window_llbc(vec![cell_decl], vec![f, cell_get]);
    let call_target_ends_with = |op: &crate::model::SpaceOperation, leaf_name: &str| match &op.kind
    {
        OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            ..
        } => segments.last().is_some_and(|leaf| leaf == leaf_name),
        OpKind::Call {
            target: CallTarget::Method { name, .. },
            ..
        } => name == leaf_name,
        _ => false,
    };
    let graph = crate::test_support::lower_function(&llbc, "f").expect("lower f");
    let ops: Vec<_> = graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .collect();
    assert!(
        ops.iter().any(|op| call_target_ends_with(op, "get")),
        "opaque Cell::get stays a Call; graph={}",
        graph.dump()
    );
    let input = ops
        .iter()
        .find_map(|op| match &op.kind {
            OpKind::Input { .. } => op.result.clone(),
            _ => None,
        })
        .expect("f has a Cell argument");
    let returned = graph
        .blocks
        .iter()
        .find_map(|block| {
            block
                .exits
                .iter()
                .find_map(|link| (link.target == graph.returnblock).then(|| link.args.first()))
        })
        .flatten()
        .and_then(LinkArg::as_variable);
    assert_ne!(
        returned,
        Some(&input),
        "opaque Cell::get must not alias the argument; graph={}",
        graph.dump()
    );
}

#[test]
fn cell_get_through_raw_struct_pointer_reads_the_field_value() {
    let bool_ty = serde_json::json!({"Scalar": "Bool"});
    let adt = |id| {
        serde_json::json!({"Adt": {
            "id": id, "builtin": null, "generics": window_empty_generics()
        }})
    };
    let owner = adt(0);
    let mut cell = adt(1);
    cell["Adt"]["generics"]["types"] = serde_json::json!([bool_ty.clone()]);
    let type_var = serde_json::json!({"TypeVar": {"Bound": [0, 0]}});
    let mut unsafe_cell = adt(2);
    unsafe_cell["Adt"]["generics"]["types"] = serde_json::json!([type_var.clone()]);
    let ptr = serde_json::json!({"RawPtr": [owner.clone(), "Shared"]});
    let cell_ref = serde_json::json!({"Ref": ["Erased", cell.clone(), "Shared"]});
    let family = serde_json::json!({
        "def_id": 0, "item_meta": window_meta(&["fixture", "CellFamily"], true),
        "kind": {"Struct": [
            {"name": "ever_mutated", "ty": cell.clone(), "attr_info": null}
        ]}
    });
    let cell_decl = serde_json::json!({
        "def_id": 1, "item_meta": window_meta(&["core", "cell", "Cell"], false),
        "kind": {"Struct": [{"name": "value", "ty": unsafe_cell.clone(), "attr_info": null}]},
        "layout": [{"key": "fixture", "value": {"repr": {
            "repr_algo": "Rust", "align_modif": null, "transparent": true
        }, "variant_layouts": []}}]
    });
    let unsafe_cell_decl = serde_json::json!({
        "def_id": 2, "item_meta": window_meta(&["core", "cell", "UnsafeCell"], false),
        "kind": {"Struct": [{"name": "value", "ty": type_var.clone(), "attr_info": null}]},
        "layout": [{"key": "fixture", "value": {"repr": {
            "repr_algo": "Rust", "align_modif": null, "transparent": true
        }, "variant_layouts": []}}]
    });
    let mut generic_cell = adt(1);
    generic_cell["Adt"]["generics"]["types"] = serde_json::json!([type_var.clone()]);
    let generic_cell_ref = serde_json::json!({"Ref": ["Erased", generic_cell.clone(), "Shared"]});
    let mut get = window_opaque_fun(
        1,
        &["core", "cell", "get"],
        vec![generic_cell_ref],
        type_var,
    );
    get["item_meta"]["name"] = serde_json::json!([
        {"Ident": ["core", 0]}, {"Ident": ["cell", 0]},
        {"Impl": {"Ty": {"params": {
            "regions": [], "types": [{"index": 0, "name": "T", "variance": "Unknown"}],
            "const_generics": [], "trait_clauses": [], "regions_outlive": [],
            "types_outlive": [], "trait_type_constraints": []
        }, "skip_binder": {"Value": [900, generic_cell]}, "kind": "InherentImplBlock"}}},
        {"Ident": ["get", 0]}
    ]);
    get["src"] = serde_json::json!("Normal");
    let place = window_place(
        serde_json::json!({"Projection": [
            window_place(serde_json::json!({"Projection": [
                window_place(serde_json::json!({"Local": 1}), &ptr), "Deref"
            ]}), &owner), {"Field": [null, 0]}
        ]}),
        &cell,
    );
    let f = serde_json::json!({
        "def_id": 0, "item_meta": window_meta(&["fixture", "w_cell_get"], true),
        "signature": {"is_unsafe": true, "inputs": [ptr.clone()], "output": bool_ty.clone()},
        "body": {"Unstructured": {
            "span": window_span(),
            "locals": {"arg_count": 1, "locals": [
                window_local(0, &bool_ty), window_local(1, &ptr), window_local(2, &cell_ref)
            ]},
            "body": [{
                "statements": [{"span": window_span(), "kind": {"Assign": [
                    window_place(serde_json::json!({"Local": 2}), &cell_ref),
                    {"Ref": {"place": place, "kind": "Shared", "ptr_metadata": null}}
                ]}}], "kind": "Regular",
                "terminator": {"span": window_span(), "kind": {"Call": {
                    "call": {
                        "func": {"Regular": {"kind": {"Fun": 1}, "generics": {
                            "regions": [], "types": [bool_ty.clone()], "const_generics": [], "trait_refs": []
                        }}},
                        "args": [{"Move": window_place(serde_json::json!({"Local": 2}), &cell_ref)}]
                    }, "dest": window_place(serde_json::json!({"Local": 0}), &bool_ty), "target": 1, "on_unwind": 2
                }}}
            }, {"statements": [], "kind": "Regular", "terminator": {
                "span": window_span(), "kind": "Return"
            }}, {"statements": [], "kind": "Cleanup", "terminator": {
                "span": window_span(), "kind": "UnwindResume"
            }}]
        }}
    });
    let llbc = window_llbc(vec![family, cell_decl, unsafe_cell_decl], vec![f, get]);
    assert_eq!(
        super::impl_method_owner_for_fundecl(&llbc, llbc.fn_by_id(1).unwrap()),
        Some(("cell::Cell".to_string(), "get".to_string()))
    );
    let graph = crate::test_support::lower_function(&llbc, "w_cell_get").unwrap();
    let ops: Vec<_> = graph.blocks.iter().flat_map(|b| &b.operations).collect();
    assert!(
        ops.iter().any(|op| matches!(&op.kind,
            OpKind::FieldRead { field, ty: ValueType::Bool, .. }
                if field.name == "ever_mutated" && !field.taken_by_address
        )),
        "{}",
        graph.dump()
    );
    let is_get_call = |op: &crate::model::SpaceOperation| match &op.kind {
        OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            ..
        } => segments.last().is_some_and(|name| name == "get"),
        OpKind::Call {
            target: CallTarget::Method { name, .. },
            ..
        } => name == "get",
        _ => false,
    };
    assert!(
        !ops.iter()
            .any(|op| is_get_call(op) || matches!(&op.kind, OpKind::RawLoad { .. })),
        "{}",
        graph.dump()
    );
}

/// `live_rbigint` clones `&RBigInt` and passes the by-value result to
/// `RBigIntGcRoot::new`. The clone's destination is the `RBigInt` ADT,
/// which `tyref_to_value_type` paints `Ref(None)`. Without the
/// `__cast_instance_intrinsic` narrow, `annotationoftype` never calls
/// `getuniqueclassdef` and `SomeInstance.getattr("_digits")` sees
/// `classdef=None`.
#[test]
fn live_rbigint_clone_result_is_rbigint_instance() {
    let path = crate::runtime_names::artifacts::MAJIT_RLIB_ULLBC;
    let llbc = crate::test_support::load_ullbc(path);
    let fd = llbc
        .iter_local_fns()
        .find(|fd| fd.item_meta.name_path_str() == "majit_rlib::rbigint::gc::live_rbigint")
        .expect("live_rbigint in majit-rlib LLBC");
    crate::test_support::with_lowering(llbc, |context| {
        let graph = super::lower_fun_decl(context, fd).expect("lower live_rbigint");
        let rooted = graph
            .blocks
            .iter()
            .flat_map(|block| &block.operations)
            .any(|op| crate::model::cast_instance_root(&op.kind) == Some("rbigint::RBigInt"));
        assert!(
            rooted,
            "live_rbigint clone result must be cast to rbigint::RBigInt, got ops: {}",
            graph
                .blocks
                .iter()
                .flat_map(|block| &block.operations)
                .map(|op| format!("{:?}", std::mem::discriminant(&op.kind)))
                .collect::<Vec<_>>()
                .join(", ")
        );
    });
}

/// `RBigInt::pow` fills `[RBigIntGcRoot; 32]` with `array::from_fn`.
/// That is `[f(0), …, f(31)]`: 32 calls of the closure body and an
/// Array aggregate, not a residual `from_fn` and not `__array_repeat`.
#[test]
fn pow_from_fn_table_is_array_of_closure_calls() {
    use crate::model::{CallTarget, OpKind};

    let path = crate::runtime_names::artifacts::MAJIT_RLIB_ULLBC;
    let llbc = crate::test_support::load_ullbc(path);
    let fd = llbc
        .iter_local_fns()
        .find(|fd| {
            fd.item_meta
                .name_path_str()
                .ends_with("rbigint::<Impl>::pow")
        })
        .expect("RBigInt::pow in majit-rlib LLBC");
    crate::test_support::with_lowering(llbc, |context| {
        let graph = super::lower_fun_decl(context, fd)
            .unwrap_or_else(|err| panic!("lower RBigInt::pow: {err}"));
        let mut from_fn = 0usize;
        let mut repeats = 0usize;
        let mut closure_calls = 0usize;
        let mut array_ctors = 0usize;
        for op in graph.blocks.iter().flat_map(|block| &block.operations) {
            let OpKind::Call { target, .. } = &op.kind else {
                continue;
            };
            match target {
                CallTarget::FunctionPath { segments, .. }
                    if segments.last().map(String::as_str) == Some("from_fn") =>
                {
                    from_fn += 1;
                }
                CallTarget::FunctionPath { segments, .. }
                    if segments.as_slice() == ["__array_repeat"] =>
                {
                    repeats += 1;
                }
                CallTarget::Method { name, .. }
                    if matches!(name.as_str(), "call_mut" | "call_once") =>
                {
                    closure_calls += 1;
                }
                CallTarget::FunctionPath { segments, .. }
                    if segments
                        .last()
                        .is_some_and(|leaf| matches!(leaf.as_str(), "call_mut" | "call_once")) =>
                {
                    closure_calls += 1;
                }
                CallTarget::SyntheticTransparentCtor { name, .. }
                    if name == "Array" || name.starts_with("Array<") =>
                {
                    array_ctors += 1;
                }
                _ => {}
            }
        }
        assert_eq!(from_fn, 0, "pow still residualizes array::from_fn");
        assert_eq!(repeats, 0, "pow from_fn must not become __array_repeat");
        assert!(
            closure_calls >= 32,
            "pow from_fn must call the closure N times, got call_mut/call_once={closure_calls}"
        );
        assert!(
            array_ctors >= 1,
            "pow from_fn must build an Array aggregate, got array_ctors={array_ctors}"
        );
    });
}

/// `_int_bitwise_and` stores a handle in `Option<RBigIntGcRoot>`. The
/// handle is the `RBigInt` it roots, so `live_rbigint`'s value is not
/// wrapped again in `RBigIntGcRoot::new`.
#[test]
fn a_kept_handle_is_the_producer_value() {
    use crate::model::{CallTarget, OpKind};

    let path = crate::runtime_names::artifacts::MAJIT_RLIB_ULLBC;
    let llbc = crate::test_support::load_ullbc(path);
    let fd = llbc
        .iter_local_fns()
        .find(|fd| fd.item_meta.name_path_str() == "majit_rlib::rbigint::_int_bitwise_and")
        .expect("_int_bitwise_and in majit-rlib LLBC");
    crate::test_support::with_lowering(llbc, |context| {
        let graph = super::lower_fun_decl(context, fd).expect("lower _int_bitwise_and");
        let mut disc_reads = 0usize;
        let mut payload_reads = 0usize;
        for op in graph.blocks.iter().flat_map(|block| &block.operations) {
            match &op.kind {
                OpKind::Call { target, .. } => {
                    let names_handle = match target {
                        CallTarget::FunctionPath { segments, .. } => {
                            segments.iter().any(|s| s == "RBigIntGcRoot")
                        }
                        CallTarget::Method { receiver_root, .. } => receiver_root
                            .as_deref()
                            .is_some_and(|root| root.contains("RBigIntGcRoot")),
                        _ => false,
                    };
                    assert!(
                        !names_handle,
                        "_int_bitwise_and still calls the handle: {target:?}"
                    );
                    let as_ref_or_deref = match target {
                        CallTarget::FunctionPath { segments, .. } => {
                            matches!(
                                segments.last().map(String::as_str),
                                Some("as_ref" | "as_deref" | "as_mut" | "as_deref_mut")
                            )
                        }
                        CallTarget::Method { name, .. } => {
                            matches!(
                                name.as_str(),
                                "as_ref" | "as_deref" | "as_mut" | "as_deref_mut"
                            )
                        }
                        _ => false,
                    };
                    assert!(
                        !as_ref_or_deref,
                        "_int_bitwise_and still residualizes Option as_ref/as_deref: {target:?}"
                    );
                }
                OpKind::FieldRead { field, .. } => {
                    if field.name == "__discriminant" {
                        disc_reads += 1;
                    }
                    if field.name == "__pos_0" {
                        payload_reads += 1;
                    }
                }
                _ => {}
            }
        }
        assert!(
            disc_reads >= 1 && payload_reads >= 1,
            "_int_bitwise_and as_deref must be tagged-to-niche (disc + payload), \
             got disc={disc_reads} payload={payload_reads}"
        );
        let closure = llbc
            .iter_local_fns()
            .find(|fd| {
                fd.item_meta.name_path_str()
                    == "majit_rlib::rbigint::_int_bitwise_and::<Impl>::call_once"
            })
            .expect("_int_bitwise_and closure in majit-rlib LLBC");
        super::lower_fun_decl(context, closure).expect("lower the _int_bitwise_and closure");
    });
}

/// `live_rbigint` clones and roots the clone. Its handle only leaves
/// through the return place, so the graph returns the clone itself and
/// never enters `RBigIntGcRoot::new`, whose `acquire_owner_root` has no
/// JIT counterpart.
#[test]
fn live_rbigint_returns_the_rooted_value() {
    use crate::model::{CallTarget, OpKind};

    let path = crate::runtime_names::artifacts::MAJIT_RLIB_ULLBC;
    let llbc = crate::test_support::load_ullbc(path);
    let fd = llbc
        .iter_local_fns()
        .find(|fd| fd.item_meta.name_path_str() == "majit_rlib::rbigint::gc::live_rbigint")
        .expect("live_rbigint in majit-rlib LLBC");
    crate::test_support::with_lowering(llbc, |context| {
        let graph = super::lower_fun_decl(context, fd).expect("lower live_rbigint");
        for op in graph.blocks.iter().flat_map(|block| &block.operations) {
            let OpKind::Call { target, .. } = &op.kind else {
                continue;
            };
            let names_handle = match target {
                CallTarget::FunctionPath { segments, .. } => segments
                    .iter()
                    .any(|s| s.contains("RBigIntGcRoot") || s.contains("owner_root")),
                CallTarget::Method { receiver_root, .. } => receiver_root
                    .as_deref()
                    .is_some_and(|root| root.contains("RBigIntGcRoot")),
                _ => false,
            };
            assert!(!names_handle, "live_rbigint still calls {target:?}");
        }
    });
}

/// `ll_list_obj_setitem_fast` is `items_block_set_ref(l.items, index,
/// item)`. The call becomes the one `setarrayitem_gc` on the object
/// items array, the same collapse `FixedObjectArray::set_ref` gets.
/// The ArrayWrite base is the object-strategy unerase of the
/// `ItemsBlock` (`rerased.py` / `ListStrategy.unerase`).
#[test]
fn items_block_set_ref_call_is_one_array_write() {
    use crate::model::OpKind;
    let graph = lower_object_fn("pyre_object::listobject::ll_list_obj_setitem_fast");
    assert!(
        !calls_leaf(&graph, "items_block_set_ref"),
        "ll_list_obj_setitem_fast still calls items_block_set_ref"
    );
    let mut writes = Vec::new();
    let mut object_items_casts = Vec::new();
    for op in graph.blocks.iter().flat_map(|block| &block.operations) {
        if crate::model::cast_instance_root(&op.kind) == Some("[pyobject::PyObject]")
            && let Some(result) = op.result.as_ref()
        {
            object_items_casts.push(result.clone());
        }
        if let OpKind::ArrayWrite {
            base,
            item_ty,
            array_type_id,
            array: _,
            ..
        } = &op.kind
        {
            writes.push((base.clone(), item_ty.clone(), array_type_id.clone()));
        }
    }
    assert_eq!(
        writes
            .iter()
            .map(|(_, item_ty, array_type_id)| (item_ty.clone(), array_type_id.clone()))
            .collect::<Vec<_>>(),
        vec![(
            crate::model::ValueType::Ref(None),
            Some(super::OBJECT_REF_GCARRAY_TYPE_ID.to_string())
        )],
        "expected one object-array setarrayitem"
    );
    assert!(
        object_items_casts.contains(&writes[0].0),
        "ArrayWrite base must be the [PyObject] unerase of the ItemsBlock"
    );
}

/// `roots[i] = GcRef(digits as usize)` must store `Ptr(GCREF)`, the
/// same word as `GcRef::NULL` (`ConstRefNull`). The transparent
/// `usize` field would otherwise store `Integer` and
/// `listdef.generalize` refuses `Ptr(GCREF) ∪ Integer`.
#[test]
fn gcref_address_cast_store_keeps_gcref_pointer() {
    use crate::model::OpKind;

    let path = crate::runtime_names::artifacts::MAJIT_RLIB_ULLBC;
    let llbc = crate::test_support::load_ullbc(path);
    let fd = llbc
        .iter_local_fns()
        .find(|fd| {
            fd.item_meta.name_path_str()
                == "majit_rlib::rbigint::<Impl>::with_size_reloading_digits"
        })
        .expect("with_size_reloading_digits");
    crate::test_support::with_lowering(llbc, |context| {
        let graph = super::lower_fun_decl(context, fd).expect("lower with_size_reloading_digits");
        let mut gcref_casts = 0;
        let mut pointer_stores = 0;
        for op in graph.blocks.iter().flat_map(|block| &block.operations) {
            if crate::model::cast_instance_root(&op.kind) == Some("GCREF") {
                gcref_casts += 1;
            }
            if let OpKind::ArrayWrite {
                item_ty: crate::model::ValueType::Ref(_),
                ..
            } = &op.kind
            {
                pointer_stores += 1;
            }
        }
        assert!(
            gcref_casts >= 2,
            "address-cast GcRef construction must retype to GCREF, casts={gcref_casts}"
        );
        assert!(
            pointer_stores >= 2,
            "GcRef list stores must be pointer words, pointer_stores={pointer_stores}"
        );
    });
}

/// Count regular calls of an extracted `core::{option,result}::<Impl>` body.
/// Carrier `Result<T, PyError>` unwrap/expect is rewritten by `result_exc`
/// and does not survive as a call. Method sites with no owner fall through
/// only for `option` (the cv9 Method-only spelling).
fn core_impl_call_count(graph: &crate::model::FunctionGraph, leaf: &str, owner_seg: &str) -> usize {
    use crate::model::{CallTarget, OpKind};
    graph
        .blocks
        .iter()
        .flat_map(|block| block.operations.iter())
        .filter(|op| match &op.kind {
            OpKind::Call {
                target:
                    CallTarget::Method {
                        name,
                        resolved_path,
                        receiver_root,
                        ..
                    },
                ..
            } => {
                if name != leaf {
                    return false;
                }
                if let Some(path) = resolved_path {
                    return path.segments.iter().any(|s| s == owner_seg);
                }
                if let Some(root) = receiver_root {
                    let leaf_root = majit_ir::descr::class_root_leaf(root);
                    return match owner_seg {
                        "option" => leaf_root == "Option" || leaf_root.starts_with("Option<"),
                        "result" => leaf_root == "Result" || leaf_root.starts_with("Result<"),
                        _ => false,
                    };
                }
                owner_seg == "option"
            }
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } => {
                segments.last().map(String::as_str) == Some(leaf)
                    && segments.iter().any(|s| s == owner_seg)
            }
            _ => false,
        })
        .count()
}

/// Residual `usize::try_from` shells unique look-inside still executes:
/// `ptr_try_from_impls::<Impl>::try_from`, `convert::num::<Impl>::try_from`,
/// and the 2-segment `CallKind::Trait` path `TryFrom::try_from`.
fn leftover_core_try_from_paths(graph: &crate::model::FunctionGraph) -> Vec<String> {
    use crate::model::{CallTarget, OpKind};
    graph
        .blocks
        .iter()
        .flat_map(|block| block.operations.iter())
        .filter_map(|op| match &op.kind {
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } if segments.last().is_some_and(|leaf| {
                crate::front::clause_spec::unspecialized_leaf(leaf) == "try_from"
            }) =>
            {
                Some(segments.join("::"))
            }
            OpKind::Call {
                target:
                    CallTarget::Method {
                        name,
                        resolved_path,
                        receiver_root,
                        ..
                    },
                ..
            } if crate::front::clause_spec::unspecialized_leaf(name) == "try_from" => Some(
                format!("Method({name}, path={resolved_path:?}, recv={receiver_root:?})"),
            ),
            _ => None,
        })
        .collect()
}

/// `Arg::<T>::get` / `try_get` that unique look-inside residualizes when
/// `oparg_arg_get_alias` misses a `__spec_` leaf.
fn leftover_oparg_get_paths(graph: &crate::model::FunctionGraph) -> Vec<String> {
    use crate::model::{CallTarget, OpKind};
    graph
        .blocks
        .iter()
        .flat_map(|block| block.operations.iter())
        .filter_map(|op| match &op.kind {
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } => {
                let leaf = segments.last().map(String::as_str)?;
                let base = crate::front::clause_spec::unspecialized_leaf(leaf);
                (base == "get").then(|| segments.join("::"))
            }
            OpKind::Call {
                target: CallTarget::Method { name, .. },
                ..
            } => {
                let base = crate::front::clause_spec::unspecialized_leaf(name);
                (base == "get").then(|| format!("Method({name})"))
            }
            _ => None,
        })
        .collect()
}

/// Residual `gc_roots::push_roots` unique look-inside still executes.
/// `gctransform` inserts the native bracket after `make_jitcodes`; pyre
/// writes it in source, so lowering must erase it from jitcode
/// (`shadow_stack_erase` / `zip_two_tuple_next`).
fn leftover_push_roots_paths(graph: &crate::model::FunctionGraph) -> Vec<String> {
    use crate::model::{CallTarget, OpKind};
    graph
        .blocks
        .iter()
        .flat_map(|block| block.operations.iter())
        .filter_map(|op| match &op.kind {
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } => {
                let leaf = segments.last().map(String::as_str)?;
                let base = crate::front::clause_spec::unspecialized_leaf(leaf);
                (base == "push_roots" && segments.iter().any(|s| s == "gc_roots"))
                    .then(|| segments.join("::"))
            }
            OpKind::Call {
                target:
                    CallTarget::Method {
                        name,
                        resolved_path,
                        ..
                    },
                ..
            } => {
                let base = crate::front::clause_spec::unspecialized_leaf(name);
                (base == "push_roots").then(|| format!("Method({name}, path={resolved_path:?})"))
            }
            _ => None,
        })
        .collect()
}

/// RED dump: leftover residual of unique look-inside is a Call whose
/// fnaddr never rebinds. List FunctionPath and Method so a leftover
/// `push_roots` assertion names the combinator (`map_err` / `inspect_err`)
/// `shadow_stack_erase` refused on (`calls-stack-sensitive-fn`).
fn leftover_call_summaries(graph: &crate::model::FunctionGraph) -> Vec<String> {
    use crate::model::{CallTarget, OpKind};
    graph
        .blocks
        .iter()
        .flat_map(|block| block.operations.iter())
        .filter_map(|op| match &op.kind {
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } => Some(format!("FunctionPath({})", segments.join("::"))),
            OpKind::Call {
                target:
                    CallTarget::Method {
                        name,
                        resolved_path,
                        ..
                    },
                ..
            } => Some(format!("Method({name}, path={resolved_path:?})")),
            _ => None,
        })
        .collect()
}

/// Unique look-inside of `getcode` / `co_flags` residualizes
/// `cast_int_to_ptr/i>r` of a flavor-raw `*const CodeObject`. PyPy
/// `history.getkind` of a raw `Ptr` is `'int'`; BH `bhimpl_cast_int_to_ptr`
/// asserts a tagged GCREF odd int (`blackhole.py` `bhimpl_cast_int_to_ptr`).
fn leftover_cast_int_to_ptr_summaries(graph: &crate::model::FunctionGraph) -> Vec<String> {
    use crate::model::{CallTarget, FunctionGraph, OpKind};
    graph
        .blocks
        .iter()
        .flat_map(|block| block.operations.iter())
        .filter_map(|op| {
            let result_ct = op.result.as_ref().map(FunctionGraph::concretetype_of);
            match &op.kind {
                OpKind::UnaryOp {
                    op: name,
                    result_ty,
                    ..
                } if name == "cast_int_to_ptr" => Some(format!(
                    "UnaryOp dest={result_ty:?} result_ct={result_ct:?}"
                )),
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    result_ty,
                    ..
                } if segments.last().map(String::as_str) == Some("cast_int_to_ptr") => {
                    Some(format!("Call dest={result_ty:?} result_ct={result_ct:?}"))
                }
                _ => None,
            }
        })
        .collect()
}

fn leftover_cast_ptr_to_int_summaries(graph: &crate::model::FunctionGraph) -> Vec<String> {
    use crate::model::{CallTarget, FunctionGraph, OpKind};
    graph
        .blocks
        .iter()
        .flat_map(|block| block.operations.iter())
        .filter_map(|op| {
            let result_ct = op.result.as_ref().map(FunctionGraph::concretetype_of);
            match &op.kind {
                OpKind::UnaryOp {
                    op: name,
                    operand,
                    result_ty,
                    ..
                } if name == "cast_ptr_to_int" => {
                    let src_ct = FunctionGraph::concretetype_of(operand);
                    Some(format!(
                        "UnaryOp dest={result_ty:?} result_ct={result_ct:?} src={operand} src_ct={src_ct:?}"
                    ))
                }
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    result_ty,
                    ..
                } if segments.last().map(String::as_str) == Some("cast_ptr_to_int") => {
                    Some(format!("Call dest={result_ty:?} result_ct={result_ct:?}"))
                }
                _ => None,
            }
        })
        .collect()
}

fn dump_graph_ops(graph: &crate::model::FunctionGraph) -> Vec<String> {
    use crate::model::{CallTarget, FunctionGraph, OpKind};
    graph
        .blocks
        .iter()
        .enumerate()
        .flat_map(|(bi, block)| {
            block.operations.iter().enumerate().map(move |(oi, op)| {
                let dest = match op.result.as_ref() {
                    Some(v) => format!("v{}:{:?}", v.id(), FunctionGraph::concretetype_of(v)),
                    None => "_".into(),
                };
                match &op.kind {
                    OpKind::Call {
                        target: CallTarget::FunctionPath { segments, .. },
                        result_ty,
                        ..
                    } => format!(
                        "{bi}.{oi} {dest} Call({}) ty={result_ty:?}",
                        segments.join("::")
                    ),
                    OpKind::Call {
                        target:
                            CallTarget::Method {
                                name,
                                resolved_path,
                                ..
                            },
                        result_ty,
                        ..
                    } => format!(
                        "{bi}.{oi} {dest} Method({name}, {resolved_path:?}) ty={result_ty:?}"
                    ),
                    OpKind::UnaryOp {
                        op: name,
                        result_ty,
                        operand,
                    } => format!(
                        "{bi}.{oi} {dest} Unary({name}) ty={result_ty:?} src=v{}:{:?}",
                        operand.id(),
                        FunctionGraph::concretetype_of(operand),
                    ),
                    OpKind::CallResidual {
                        funcptr,
                        args_i,
                        args_r,
                        result_kind,
                        ..
                    } => {
                        let name = match funcptr {
                            crate::model::CallFuncPtr::Target(target) => match target {
                                CallTarget::FunctionPath { segments, .. } => segments.join("::"),
                                CallTarget::Method { name, .. } => name.clone(),
                                other => format!("{other:?}"),
                            },
                            crate::model::CallFuncPtr::Value(v) => format!("v{}", v.id()),
                        };
                        format!(
                            "{bi}.{oi} {dest} CallResidual({name}) i={} r={} res={result_kind}",
                            args_i.len(),
                            args_r.len(),
                        )
                    }
                    OpKind::Input { name, ty, .. } => {
                        format!("{bi}.{oi} {dest} Input({name}) ty={ty:?}")
                    }
                    OpKind::FieldRead { field, ty, .. } => format!(
                        "{bi}.{oi} {dest} FieldRead({}.{}) ty={ty:?} owner_gc={:?}",
                        field.owner_root.as_deref().unwrap_or("?"),
                        field.name,
                        field.owner_declared_gc
                    ),
                    OpKind::Hint { kind, .. } => format!("{bi}.{oi} {dest} Hint({kind:?})"),
                    OpKind::InlineCall {
                        jitcode,
                        args_i,
                        args_r,
                        arg_classes,
                        result_kind,
                        ..
                    } => format!(
                        "{bi}.{oi} {dest} InlineCall({:?}) i={} r={} classes={arg_classes} res={result_kind}",
                        jitcode.name,
                        args_i.len(),
                        args_r.len(),
                    ),
                    other => format!("{bi}.{oi} {dest} {other:?}"),
                }
            })
        })
        .collect()
}

fn core_option_impl_expect_call_count(graph: &crate::model::FunctionGraph) -> usize {
    core_impl_call_count(graph, "expect", "option")
}

fn assert_extracted_core_body_lowers(llbc: &Llbc, suffix: &str) {
    crate::test_support::with_lowering(llbc, |ctx| {
        let mut lowered_core_bodies = 0usize;
        for fd in llbc.iter_fun_decls() {
            if !fd.has_unstructured_body() {
                continue;
            }
            let name_path = fd.item_meta.name_path_str();
            if !name_path.ends_with(suffix) {
                continue;
            }
            let graph =
                super::lower_fun_decl(ctx, fd).unwrap_or_else(|e| panic!("lower {name_path}: {e}"));
            let leftover_divergent = graph
                .blocks
                .iter()
                .flat_map(|block| &block.operations)
                .any(call_leaf_is_diverging_panic);
            assert!(
                !leftover_divergent,
                "{name_path}: failing arm must not residualize the Never abort callee; ops={:?}",
                graph
                    .blocks
                    .iter()
                    .flat_map(|block| &block.operations)
                    .map(|op| format!("{:?}", op.kind))
                    .collect::<Vec<_>>()
            );
            assert!(
                !graph_has_live_assertion_branch(&graph),
                "{name_path}: failing arm is implicit AssertionError removed by remove_assertion_errors"
            );
            assert!(
                leftover_fmt_message_paths(&graph).is_empty(),
                "{name_path}: abort-message chain must melt; leftover={:?}",
                leftover_fmt_message_paths(&graph)
            );
            lowered_core_bodies += 1;
        }
        assert_eq!(
            lowered_core_bodies, 1,
            "extracted {suffix} FunDecl bodies must lower, got {lowered_core_bodies}"
        );
    });
}

fn call_leaf_is_diverging_panic(op: &crate::model::SpaceOperation) -> bool {
    use crate::model::{CallTarget, OpKind};
    let OpKind::Call { target, .. } = &op.kind else {
        return false;
    };
    let segs: Vec<&str> = match target {
        CallTarget::FunctionPath { segments, .. } => segments.iter().map(String::as_str).collect(),
        CallTarget::Method {
            name,
            resolved_path,
            ..
        } => resolved_path
            .as_ref()
            .map(|p| p.segments.iter().map(String::as_str).collect())
            .unwrap_or_else(|| vec![name.as_str()]),
        _ => return false,
    };
    let leaf = segs.last().copied();
    leaf == Some("expect_failed")
        || leaf == Some("unwrap_failed")
        || leaf == Some("panic")
        || leaf == Some("panic_fmt")
        || segs.contains(&"panicking")
}

fn graph_has_live_assertion_branch(graph: &crate::model::FunctionGraph) -> bool {
    graph.blocks.iter().any(|block| {
        block.exits.len() >= 2
            && block
                .exits
                .iter()
                .any(|exit| exit.target == graph.exceptblock)
    })
}

/// `W_Random::rnd` is `Random::from_obj(self.rnd).expect(...)`.
/// Niche `Option<&mut Random>` caller: keeps one regular call of the
/// extracted core body. The rewrite's caller-side `null_mut` guard is
/// gone; `remove_assertion_errors` prunes the body's None arm.
#[test]
fn random_rnd_keeps_regular_call_to_core_body() {
    // `_random` lives in `pyre-module`, so its graphs are in that artefact.
    let path = crate::runtime_names::artifacts::MODULE_ULLBC;
    let llbc = crate::test_support::load_ullbc(path);
    let fd = llbc
        .iter_local_fns()
        .find(|fd| fd.item_meta.name_path_str() == "pyre_module::module::_random::<Impl>::rnd")
        .expect("W_Random::rnd");
    crate::test_support::with_lowering(llbc, |context| {
        let graph = super::lower_fun_decl(context, fd).expect("lower rnd");
        assert_eq!(
            core_option_impl_expect_call_count(&graph),
            1,
            "rnd keeps one regular call to the core expect body"
        );
        let leftover_divergent = graph
            .blocks
            .iter()
            .flat_map(|block| &block.operations)
            .any(call_leaf_is_diverging_panic);
        assert!(
            !leftover_divergent,
            "rnd must not residualize the Never abort callee"
        );
        assert!(
            !graph_has_live_assertion_branch(&graph),
            "rnd must not keep a live AssertionError raise after simplify"
        );
    });
}

#[test]
#[ignore]
fn random_wrapper_narrows_nullable_self_to_w_random() {
    use crate::model::{CallTarget, OpKind};

    let path = crate::runtime_names::artifacts::INTERPRETER_ULLBC;
    let llbc = crate::test_support::load_ullbc(path);
    let fd = llbc
        .iter_local_fns()
        .find(|fd| {
            fd.item_meta
                .name_path_str()
                .ends_with("::__majit_wrap_random")
        })
        .expect("_random::__majit_wrap_random");
    crate::test_support::with_lowering(llbc, |context| {
        let graph = super::lower_fun_decl(context, fd).expect("lower wrapper");
        let receiver = graph
            .blocks
            .iter()
            .flat_map(|block| &block.operations)
            .find_map(|op| match &op.kind {
                OpKind::Call {
                    target: CallTarget::Method { name, .. },
                    args,
                    ..
                } if name == "random" => args.first().cloned(),
                _ => None,
            })
            .expect("random receiver");
        // The receiver reaches the `random` call across a block link, which
        // renames the value: `Variable` equality is object identity, so a flat
        // scan for an op whose `result` is this variable finds nothing.
        // `resolve_to_producer_op` walks the links back to the producing op —
        // the same resolver `extract_fmt_chain` opens with.
        let (block_id, idx) =
            super::resolve_to_producer_op(&graph, &receiver).expect("random receiver producer");
        let producer = &graph
            .blocks
            .iter()
            .find(|block| block.id == block_id)
            .expect("producer block")
            .operations[idx];
        assert_eq!(
            crate::model::cast_instance_root(&producer.kind),
            Some("W_Random")
        );
    });
}

#[test]
fn resolve_to_producer_op_follows_cross_block_inputarg_link() {
    use super::resolve_to_producer_op;
    use crate::flowspace::model::Variable;
    use crate::model::{FunctionGraph, Link, OpKind, SpaceOperation};

    let mut graph = FunctionGraph::new("xblock");
    let a = graph.create_block();
    let b = graph.create_block();

    // block A produces `x` via a ConstInt op.
    let x = Variable::new();
    graph.block_mut(a).operations.push(SpaceOperation {
        result: Some(x.clone()),
        kind: OpKind::ConstInt(7),
    });

    // block B takes `w` as its single inputarg; A links to B passing
    // `x` for `w` (the cross-block threading the recognizer sees).
    let w = Variable::new();
    graph.block_mut(b).inputargs = vec![w.clone()];
    let link = Link::from_variables(&graph, vec![x.clone()], b, None).with_prevblock(a);
    graph.block_mut(a).exits = vec![link];

    // `w` (block B inputarg) back-traces to A's ConstInt op.
    assert_eq!(resolve_to_producer_op(&graph, &w), Some((a, 0)));
    // A direct op result resolves to itself.
    assert_eq!(resolve_to_producer_op(&graph, &x), Some((a, 0)));
    // An unrelated free Variable has no producer.
    assert_eq!(resolve_to_producer_op(&graph, &Variable::new()), None);
}

fn vec_alloc_and_set_r(result: Variable) -> SpaceOperation {
    use majit_ir::rvec::{VecItemKind, VecOp, vec_helper_path};
    SpaceOperation {
        result: Some(result),
        kind: OpKind::Call {
            target: CallTarget::function_path(
                vec_helper_path(VecOp::AllocAndSet, VecItemKind::Ref).split("::"),
            ),
            args: crate::model::call_args(vec![Variable::new(), Variable::new()]),
            result_ty: ValueType::Int,
        },
    }
}

fn vec_call_result(result: Variable, leaf: &str) -> SpaceOperation {
    SpaceOperation {
        result: Some(result),
        kind: OpKind::Call {
            target: CallTarget::function_path(["other", leaf]),
            args: vec![],
            result_ty: ValueType::Int,
        },
    }
}

/// `rewrite_op_free` frees a header that reached the drop through a
/// return/unwind phi: both incoming Links carry the same in-graph
/// `ll_vec_alloc_and_set` result, so the drop emits `ll_vec_free`.
#[test]
fn rust_vec_drop_frees_phi_merged_header() {
    use super::{emit_rust_vec_drop_if_allocated, rust_vec_header_allocated_in_graph};
    use crate::model::Link;
    use majit_ir::rvec::VecItemKind;

    let mut graph = FunctionGraph::new("phi_vec_drop");
    let alloc_bb = graph.create_block();
    let ok_bb = graph.create_block();
    let err_bb = graph.create_block();
    let drop_bb = graph.create_block();

    let allocated = Variable::new();
    graph
        .block_mut(alloc_bb)
        .operations
        .push(vec_alloc_and_set_r(allocated.clone()));

    let ok_h = Variable::new();
    graph.block_mut(ok_bb).inputargs = vec![ok_h.clone()];
    let err_h = Variable::new();
    graph.block_mut(err_bb).inputargs = vec![err_h.clone()];
    let drop_h = Variable::new();
    graph.block_mut(drop_bb).inputargs = vec![drop_h.clone()];

    graph.block_mut(alloc_bb).exits = vec![
        Link::from_variables(&graph, vec![allocated.clone()], ok_bb, None).with_prevblock(alloc_bb),
        Link::from_variables(&graph, vec![allocated.clone()], err_bb, None)
            .with_prevblock(alloc_bb),
    ];
    graph.block_mut(ok_bb).exits =
        vec![Link::from_variables(&graph, vec![ok_h.clone()], drop_bb, None).with_prevblock(ok_bb)];
    graph.block_mut(err_bb).exits = vec![
        Link::from_variables(&graph, vec![err_h.clone()], drop_bb, None).with_prevblock(err_bb),
    ];

    // The drop header is a two-predecessor phi: `resolve_to_producer_op`
    // has no single producer, which is the leak the SSA walk closes.
    assert_eq!(super::resolve_to_producer_op(&graph, &drop_h), None);
    assert!(rust_vec_header_allocated_in_graph(&graph, &drop_h));
    assert!(emit_rust_vec_drop_if_allocated(
        &mut graph,
        drop_bb,
        &drop_h,
        VecItemKind::Ref,
    ));
    let leaves = graph_call_leaves(&graph);
    assert!(
        leaves.iter().any(|leaf| leaf == "ll_vec_free_r"),
        "phi-merged in-graph header must be freed: {leaves:?}"
    );
}

/// A header that is only a call result in this graph is not this
/// graph's `raw_malloc` allocation; `rewrite_op_free` of it would
/// free a pointer another graph (or a residual) owns.
#[test]
fn rust_vec_drop_does_not_free_call_result_header() {
    use super::{emit_rust_vec_drop_if_allocated, rust_vec_header_allocated_in_graph};
    use crate::model::Link;
    use majit_ir::rvec::VecItemKind;

    let mut graph = FunctionGraph::new("call_result_vec_drop");
    let call_bb = graph.create_block();
    let drop_bb = graph.create_block();

    let returned = Variable::new();
    graph
        .block_mut(call_bb)
        .operations
        .push(vec_call_result(returned.clone(), "returns_vec"));

    let drop_h = Variable::new();
    graph.block_mut(drop_bb).inputargs = vec![drop_h.clone()];
    graph.block_mut(call_bb).exits = vec![
        Link::from_variables(&graph, vec![returned.clone()], drop_bb, None).with_prevblock(call_bb),
    ];

    assert!(!rust_vec_header_allocated_in_graph(&graph, &drop_h));
    assert!(!rust_vec_header_allocated_in_graph(&graph, &returned));
    assert!(!emit_rust_vec_drop_if_allocated(
        &mut graph,
        drop_bb,
        &drop_h,
        VecItemKind::Ref,
    ));
    let leaves = graph_call_leaves(&graph);
    assert!(
        !leaves.iter().any(|leaf| leaf.starts_with("ll_vec_free")),
        "call-result header must not be freed by this graph: {leaves:?}"
    );
}

/// A phi that mixes an in-graph alloc with a call result cannot prove
/// ownership of the live header.
#[test]
fn rust_vec_drop_does_not_free_mixed_phi_header() {
    use super::{emit_rust_vec_drop_if_allocated, rust_vec_header_allocated_in_graph};
    use crate::model::Link;
    use majit_ir::rvec::VecItemKind;

    let mut graph = FunctionGraph::new("mixed_phi_vec_drop");
    let alloc_bb = graph.create_block();
    let call_bb = graph.create_block();
    let drop_bb = graph.create_block();

    let allocated = Variable::new();
    graph
        .block_mut(alloc_bb)
        .operations
        .push(vec_alloc_and_set_r(allocated.clone()));
    let returned = Variable::new();
    graph
        .block_mut(call_bb)
        .operations
        .push(vec_call_result(returned.clone(), "returns_vec"));

    let drop_h = Variable::new();
    graph.block_mut(drop_bb).inputargs = vec![drop_h.clone()];
    graph.block_mut(alloc_bb).exits = vec![
        Link::from_variables(&graph, vec![allocated.clone()], drop_bb, None)
            .with_prevblock(alloc_bb),
    ];
    graph.block_mut(call_bb).exits = vec![
        Link::from_variables(&graph, vec![returned.clone()], drop_bb, None).with_prevblock(call_bb),
    ];

    assert!(!rust_vec_header_allocated_in_graph(&graph, &drop_h));
    assert!(!emit_rust_vec_drop_if_allocated(
        &mut graph,
        drop_bb,
        &drop_h,
        VecItemKind::Ref,
    ));
    let leaves = graph_call_leaves(&graph);
    assert!(
        !leaves.iter().any(|leaf| leaf.starts_with("ll_vec_free")),
        "mixed phi must not free: {leaves:?}"
    );
}

/// A loop-carried copy of an in-graph `ll_vec_alloc_and_set` header is
/// the same raw pointer. The latch is visited before the alloc arm, so
/// its phi is a cycle; that cycle must not count as a foreign owner.
/// `rtype_free_non_gc_object` still emits `free`, and `rewrite_op_free`
/// rewrites flavor `raw` to `raw_free`.
#[test]
fn rust_vec_drop_frees_loop_carried_header() {
    use super::{emit_rust_vec_drop_if_allocated, rust_vec_header_allocated_in_graph};
    use crate::model::Link;
    use majit_ir::rvec::VecItemKind;

    let mut graph = FunctionGraph::new("loop_vec_drop");
    // Latch first so the header's incoming walk sees the back edge
    // before the allocating predecessor.
    let latch_bb = graph.create_block();
    let alloc_bb = graph.create_block();
    let header_bb = graph.create_block();
    let drop_bb = graph.create_block();

    let allocated = Variable::new();
    graph
        .block_mut(alloc_bb)
        .operations
        .push(vec_alloc_and_set_r(allocated.clone()));

    let carried = Variable::new();
    graph.block_mut(header_bb).inputargs = vec![carried.clone()];
    let latch_h = Variable::new();
    graph.block_mut(latch_bb).inputargs = vec![latch_h.clone()];
    let drop_h = Variable::new();
    graph.block_mut(drop_bb).inputargs = vec![drop_h.clone()];

    graph.block_mut(latch_bb).exits = vec![
        Link::from_variables(&graph, vec![latch_h.clone()], header_bb, None)
            .with_prevblock(latch_bb),
    ];
    graph.block_mut(alloc_bb).exits = vec![
        Link::from_variables(&graph, vec![allocated.clone()], header_bb, None)
            .with_prevblock(alloc_bb),
    ];
    graph.block_mut(header_bb).exits = vec![
        Link::from_variables(&graph, vec![carried.clone()], latch_bb, None)
            .with_prevblock(header_bb),
        Link::from_variables(&graph, vec![carried.clone()], drop_bb, None)
            .with_prevblock(header_bb),
    ];

    assert!(rust_vec_header_allocated_in_graph(&graph, &drop_h));
    assert!(rust_vec_header_allocated_in_graph(&graph, &latch_h));
    assert!(emit_rust_vec_drop_if_allocated(
        &mut graph,
        drop_bb,
        &drop_h,
        VecItemKind::Ref,
    ));
    let leaves = graph_call_leaves(&graph);
    assert!(
        leaves.iter().any(|leaf| leaf == "ll_vec_free_r"),
        "loop-carried in-graph header must be freed: {leaves:?}"
    );
}

/// A loop phi that also merges a call result is not wholly this
/// graph's malloc. `rewrite_op_free` must not run on that header.
#[test]
fn rust_vec_drop_does_not_free_loop_mixed_with_call_result() {
    use super::{emit_rust_vec_drop_if_allocated, rust_vec_header_allocated_in_graph};
    use crate::model::Link;
    use majit_ir::rvec::VecItemKind;

    let mut graph = FunctionGraph::new("loop_mixed_vec_drop");
    let latch_bb = graph.create_block();
    let alloc_bb = graph.create_block();
    let call_bb = graph.create_block();
    let header_bb = graph.create_block();
    let drop_bb = graph.create_block();

    let allocated = Variable::new();
    graph
        .block_mut(alloc_bb)
        .operations
        .push(vec_alloc_and_set_r(allocated.clone()));
    let returned = Variable::new();
    graph
        .block_mut(call_bb)
        .operations
        .push(vec_call_result(returned.clone(), "returns_vec"));

    let carried = Variable::new();
    graph.block_mut(header_bb).inputargs = vec![carried.clone()];
    let latch_h = Variable::new();
    graph.block_mut(latch_bb).inputargs = vec![latch_h.clone()];
    let drop_h = Variable::new();
    graph.block_mut(drop_bb).inputargs = vec![drop_h.clone()];

    graph.block_mut(latch_bb).exits = vec![
        Link::from_variables(&graph, vec![latch_h.clone()], header_bb, None)
            .with_prevblock(latch_bb),
    ];
    graph.block_mut(alloc_bb).exits = vec![
        Link::from_variables(&graph, vec![allocated.clone()], header_bb, None)
            .with_prevblock(alloc_bb),
    ];
    graph.block_mut(call_bb).exits = vec![
        Link::from_variables(&graph, vec![returned.clone()], latch_bb, None)
            .with_prevblock(call_bb),
    ];
    graph.block_mut(header_bb).exits = vec![
        Link::from_variables(&graph, vec![carried.clone()], latch_bb, None)
            .with_prevblock(header_bb),
        Link::from_variables(&graph, vec![carried.clone()], drop_bb, None)
            .with_prevblock(header_bb),
    ];

    assert!(!rust_vec_header_allocated_in_graph(&graph, &drop_h));
    assert!(!emit_rust_vec_drop_if_allocated(
        &mut graph,
        drop_bb,
        &drop_h,
        VecItemKind::Ref,
    ));
    let leaves = graph_call_leaves(&graph);
    assert!(
        !leaves.iter().any(|leaf| leaf.starts_with("ll_vec_free")),
        "loop mixed with a call result must not free: {leaves:?}"
    );
}

/// `&*(*p).f` reads the value the field holds; `&(*p).f` names the
/// field's address.
///
/// Both reach `build_rvalue`'s `Ref` / `RawPtr` arms as a
/// `PlaceKind::Projection`, so a bare `matches!(.., Projection(..))`
/// calls them both an address-of.  On `locals_cells_stack_w` the false
/// mark is not inert: `rewrite_op_getfield` reads
/// `suppresses_virtualizable` and skips the `vable_array_vars`
/// registration, so the read leaves the protocol and becomes a plain
/// `getarrayitem_gc` against a heap array that is only synchronised at
/// the three `sync_virtualizable_*` points — a stale read, not a slow
/// equivalent.  `locals_w!` expands to the deref-then-ref spelling, so
/// every one of its readers took that path.
#[test]
fn a_deref_last_projection_reads_a_value_rather_than_naming_an_address() {
    use super::Lowering;
    use majit_charon_reader::ullbc::{Place, PlaceKind, ProjectionElem};

    fn ty() -> TyRef {
        TyRef::Other(serde_json::Value::Null.into())
    }
    fn place(kind: PlaceKind) -> Place {
        Place { kind, ty: ty() }
    }
    fn field(inner: Place, name: &str) -> Place {
        place(PlaceKind::Projection(
            Box::new(inner),
            ProjectionElem::Tagged(serde_json::json!({ "Field": name }).into()),
        ))
    }
    fn deref(inner: Place) -> Place {
        place(PlaceKind::Projection(
            Box::new(inner),
            ProjectionElem::Atom("Deref".to_string()),
        ))
    }

    let local = || place(PlaceKind::Local(0));
    let is_addr = Lowering::place_ref_is_address_of;

    // `&(*p).f` — the outermost step names a field, so the reference
    // stands for that field's address and the mark is owed.
    assert!(is_addr(&field(deref(local()), "locals_cells_stack_w")));

    // `&*(*p).f` — the outermost step dereferences what the field
    // holds, so the reference stands for the pointee.  The field read
    // underneath is an ordinary value read.
    assert!(!is_addr(&deref(field(
        deref(local()),
        "locals_cells_stack_w"
    ))));

    // `&*p`, the same shape one level in, and a bare local: neither
    // names a field address either.
    assert!(!is_addr(&deref(local())));
    assert!(!is_addr(&local()));

    // A nested field is still an address-of at its outermost step.
    assert!(is_addr(&field(field(deref(local()), "a"), "b")));
}

#[test]
fn extract_fmt_chain_recovers_pieces_and_args_cross_block() {
    use super::{FmtArgKind, extract_fmt_chain};
    use crate::flowspace::model::Variable;
    use crate::model::{
        CallTarget, FieldDescriptor, FunctionGraph, Link, OpKind, SpaceOperation, ValueType,
    };

    // Reconstruct the real `format!("hi{}", ctx)` front-end shape:
    // block A builds the `Argument::new_display(&ctx)` through the
    // argument Tuple (`&(ctx,).0`); block B builds the args + pieces
    // arrays and `Arguments::new`. The args-array element is the
    // new_display result threaded across the A→B link, so extraction
    // must follow the cross-block inputarg back to it.
    let mut graph = FunctionGraph::new("fmt_chain");
    let a = graph.create_block();
    let b = graph.create_block();

    // ── block A: Argument::new_display(&ctx) via the arg Tuple ──
    let ctx = Variable::new();
    let tuple = Variable::new();
    graph.block_mut(a).operations.push(SpaceOperation {
        result: Some(tuple.clone()),
        kind: OpKind::Call {
            target: CallTarget::synthetic_transparent_ctor("Tuple"),
            args: crate::model::call_args(vec![]),
            result_ty: ValueType::Ref(Some("Tuple".to_string())),
        },
    });
    graph.block_mut(a).operations.push(SpaceOperation {
        result: None,
        kind: OpKind::FieldWrite {
            base: tuple.clone(),
            field: FieldDescriptor::new("__pos_0", Some("Tuple".to_string())),
            value: crate::model::LinkArg::Value(ctx.clone()),
            ty: ValueType::Ref(None),
        },
    });
    let arg_ref = Variable::new();
    graph.block_mut(a).operations.push(SpaceOperation {
        result: Some(arg_ref.clone()),
        kind: OpKind::FieldRead {
            base: tuple,
            field: FieldDescriptor::new("__pos_0", Some("Tuple".to_string())),
            ty: ValueType::Ref(None),
            pure: false,
        },
    });
    let argument = Variable::new();
    graph.block_mut(a).operations.push(SpaceOperation {
        result: Some(argument.clone()),
        kind: OpKind::Call {
            target: CallTarget::FunctionPath {
                segments: vec![
                    "fmt".to_string(),
                    "rt".to_string(),
                    "Argument".to_string(),
                    "new_display".to_string(),
                ],
                resolved_path: None,
                fun_decl_id: None,
                generic_rust_args: Vec::new(),
                specialization: crate::parse::GraphSpecialization::Regular,
                is_closure_body: false,
            },
            args: crate::model::call_args(vec![arg_ref]),
            result_ty: ValueType::Ref(Some("Argument".to_string())),
        },
    });

    // block B takes the new_display result as its single inputarg.
    let arg_in = Variable::new();
    graph.block_mut(b).inputargs = vec![arg_in.clone()];
    let link = Link::from_variables(&graph, vec![argument], b, None).with_prevblock(a);
    graph.block_mut(a).exits = vec![link];

    // ── block B: args array, pieces array, Arguments::new ──
    let args_arr = Variable::new();
    graph.block_mut(b).operations.push(SpaceOperation {
        result: Some(args_arr.clone()),
        kind: OpKind::Call {
            target: CallTarget::synthetic_transparent_ctor("Array"),
            args: crate::model::call_args(vec![]),
            result_ty: ValueType::Ref(Some("Array".to_string())),
        },
    });
    graph.block_mut(b).operations.push(SpaceOperation {
        result: None,
        kind: OpKind::FieldWrite {
            base: args_arr.clone(),
            field: FieldDescriptor::new("__pos_0", Some("Array".to_string())),
            value: crate::model::LinkArg::Value(arg_in),
            ty: ValueType::Ref(None),
        },
    });
    let pieces_arr = Variable::new();
    graph.block_mut(b).operations.push(SpaceOperation {
        result: Some(pieces_arr.clone()),
        kind: OpKind::Call {
            target: CallTarget::synthetic_transparent_ctor("Array"),
            args: crate::model::call_args(vec![]),
            result_ty: ValueType::Ref(Some("Array".to_string())),
        },
    });
    // `format!("hi{}")` packed template: [2, 'h', 'i', 0xC0, 0].
    for (i, byte) in [2i64, 104, 105, 0xC0, 0].iter().enumerate() {
        let v = Variable::new();
        graph.block_mut(b).operations.push(SpaceOperation {
            result: Some(v.clone()),
            kind: OpKind::ConstInt(*byte),
        });
        graph.block_mut(b).operations.push(SpaceOperation {
            result: None,
            kind: OpKind::FieldWrite {
                base: pieces_arr.clone(),
                field: FieldDescriptor::new(format!("__pos_{i}"), Some("Array".to_string())),
                value: crate::model::LinkArg::Value(v),
                ty: ValueType::Int,
            },
        });
    }
    let fmt_args = Variable::new();
    graph.block_mut(b).operations.push(SpaceOperation {
        result: Some(fmt_args.clone()),
        kind: OpKind::Call {
            target: CallTarget::FunctionPath {
                segments: vec![
                    "fmt".to_string(),
                    "Arguments".to_string(),
                    "new".to_string(),
                ],
                resolved_path: None,
                fun_decl_id: None,
                generic_rust_args: Vec::new(),
                specialization: crate::parse::GraphSpecialization::Regular,
                is_closure_body: false,
            },
            args: crate::model::call_args(vec![pieces_arr.clone(), args_arr]),
            result_ty: ValueType::Ref(Some("Arguments".to_string())),
        },
    });

    let chain = extract_fmt_chain(&graph, &fmt_args).expect("recognized fmt chain");
    assert_eq!(chain.pieces, vec!["hi".to_string(), String::new()]);
    assert_eq!(chain.args.len(), 1);
    assert_eq!(chain.args[0].kind, FmtArgKind::Display);
    // The recovered value is `ctx`, unwrapped through the arg Tuple.
    assert_eq!(chain.args[0].value.id(), ctx.id());

    // A non-`Arguments::new` producer is not recognized.
    assert!(extract_fmt_chain(&graph, &pieces_arr).is_none());
}

#[test]
fn extract_fmt_chain_sees_through_convertvar_on_tuple_and_args_array() {
    use super::{FmtArgKind, extract_fmt_chain};
    use crate::flowspace::model::Variable;
    use crate::model::{
        CallTarget, FieldDescriptor, FunctionGraph, Link, OpKind, SpaceOperation, ValueType,
    };

    // `positional_aggregate_field_rows` fills declared_ty, so
    // `ctor_ccharp_field_store` emits `__cast_instance_intrinsic` between
    // the interpolant / `new_display` and the Tuple/Array FieldWrite
    // (`rclass.py` `InstanceRepr.rtype_setattr` convertvar).
    let mut graph = FunctionGraph::new("fmt_chain_convertvar");
    let a = graph.create_block();
    let b = graph.create_block();

    let ctx = Variable::new();
    let tuple = Variable::new();
    graph.block_mut(a).operations.push(SpaceOperation {
        result: Some(tuple.clone()),
        kind: OpKind::Call {
            target: CallTarget::synthetic_transparent_ctor("Tuple"),
            args: crate::model::call_args(vec![]),
            result_ty: ValueType::Ref(Some("Tuple".to_string())),
        },
    });
    let ctx_cast = Variable::new();
    graph.block_mut(a).operations.push(SpaceOperation {
        result: Some(ctx_cast.clone()),
        kind: crate::model::cast_instance_call("Wtf8Buf", ctx.clone()),
    });
    graph.block_mut(a).operations.push(SpaceOperation {
        result: None,
        kind: OpKind::FieldWrite {
            base: tuple.clone(),
            field: FieldDescriptor::new("__pos_0", Some("Tuple".to_string())),
            value: crate::model::LinkArg::Value(ctx_cast),
            ty: ValueType::Ref(Some("Wtf8Buf".to_string())),
        },
    });
    let arg_ref = Variable::new();
    graph.block_mut(a).operations.push(SpaceOperation {
        result: Some(arg_ref.clone()),
        kind: OpKind::FieldRead {
            base: tuple,
            field: FieldDescriptor::new("__pos_0", Some("Tuple".to_string())),
            ty: ValueType::Ref(None),
            pure: false,
        },
    });
    let argument = Variable::new();
    graph.block_mut(a).operations.push(SpaceOperation {
        result: Some(argument.clone()),
        kind: OpKind::Call {
            target: CallTarget::FunctionPath {
                segments: vec![
                    "fmt".to_string(),
                    "rt".to_string(),
                    "Argument".to_string(),
                    "new_display".to_string(),
                ],
                resolved_path: None,
                fun_decl_id: None,
                generic_rust_args: Vec::new(),
                specialization: crate::parse::GraphSpecialization::Regular,
                is_closure_body: false,
            },
            args: crate::model::call_args(vec![arg_ref]),
            result_ty: ValueType::Ref(Some("Argument".to_string())),
        },
    });

    let arg_in = Variable::new();
    graph.block_mut(b).inputargs = vec![arg_in.clone()];
    let link = Link::from_variables(&graph, vec![argument], b, None).with_prevblock(a);
    graph.block_mut(a).exits = vec![link];

    let args_arr = Variable::new();
    graph.block_mut(b).operations.push(SpaceOperation {
        result: Some(args_arr.clone()),
        kind: OpKind::Call {
            target: CallTarget::synthetic_transparent_ctor("Array"),
            args: crate::model::call_args(vec![]),
            result_ty: ValueType::Ref(Some("Array".to_string())),
        },
    });
    let arg_cast = Variable::new();
    graph.block_mut(b).operations.push(SpaceOperation {
        result: Some(arg_cast.clone()),
        kind: crate::model::cast_instance_call("fmt::rt::Argument", arg_in),
    });
    graph.block_mut(b).operations.push(SpaceOperation {
        result: None,
        kind: OpKind::FieldWrite {
            base: args_arr.clone(),
            field: FieldDescriptor::new("__pos_0", Some("Array".to_string())),
            value: crate::model::LinkArg::Value(arg_cast),
            ty: ValueType::Ref(Some("fmt::rt::Argument".to_string())),
        },
    });
    let pieces_arr = Variable::new();
    graph.block_mut(b).operations.push(SpaceOperation {
        result: Some(pieces_arr.clone()),
        kind: OpKind::Call {
            target: CallTarget::synthetic_transparent_ctor("Array"),
            args: crate::model::call_args(vec![]),
            result_ty: ValueType::Ref(Some("Array".to_string())),
        },
    });
    for (i, byte) in [2i64, 104, 105, 0xC0, 0].iter().enumerate() {
        let v = Variable::new();
        graph.block_mut(b).operations.push(SpaceOperation {
            result: Some(v.clone()),
            kind: OpKind::ConstInt(*byte),
        });
        graph.block_mut(b).operations.push(SpaceOperation {
            result: None,
            kind: OpKind::FieldWrite {
                base: pieces_arr.clone(),
                field: FieldDescriptor::new(format!("__pos_{i}"), Some("Array".to_string())),
                value: crate::model::LinkArg::Value(v),
                ty: ValueType::Int,
            },
        });
    }
    let fmt_args = Variable::new();
    graph.block_mut(b).operations.push(SpaceOperation {
        result: Some(fmt_args.clone()),
        kind: OpKind::Call {
            target: CallTarget::FunctionPath {
                segments: vec![
                    "fmt".to_string(),
                    "Arguments".to_string(),
                    "new".to_string(),
                ],
                resolved_path: None,
                fun_decl_id: None,
                generic_rust_args: Vec::new(),
                specialization: crate::parse::GraphSpecialization::Regular,
                is_closure_body: false,
            },
            args: crate::model::call_args(vec![pieces_arr, args_arr]),
            result_ty: ValueType::Ref(Some("Arguments".to_string())),
        },
    });

    let chain =
        extract_fmt_chain(&graph, &fmt_args).expect("recognized fmt chain through convertvar");
    assert_eq!(chain.pieces, vec!["hi".to_string(), String::new()]);
    assert_eq!(chain.args.len(), 1);
    assert_eq!(chain.args[0].kind, FmtArgKind::Display);
    assert_eq!(chain.args[0].value.id(), ctx.id());
}

/// Call-scoped residual `&T` cell the front emits around `Argument::new_*`
/// (`address.rs` `RAW_SCALAR_SPILL_OWNER`): RawMalloc + ConstInt(0) +
/// RawStore of `stored`. The caller emits the `new_*` call and RawFree.
fn push_call_scoped_fmt_arg_spill(
    graph: &mut crate::model::FunctionGraph,
    bb: crate::model::BlockId,
    stored: crate::flowspace::model::Variable,
) -> crate::flowspace::model::Variable {
    use crate::model::{OpKind, SpaceOperation, ValueType};
    let ptr = crate::flowspace::model::Variable::new();
    graph.block_mut(bb).operations.push(SpaceOperation {
        result: Some(ptr.clone()),
        kind: OpKind::raw_malloc(super::super::RAW_SCALAR_SPILL_OWNER, false, None),
    });
    let offset = crate::flowspace::model::Variable::new();
    graph.block_mut(bb).operations.push(SpaceOperation {
        result: Some(offset.clone()),
        kind: OpKind::ConstInt(0),
    });
    graph.block_mut(bb).operations.push(SpaceOperation {
        result: None,
        kind: OpKind::RawStore {
            base: ptr.clone(),
            offset,
            value: stored,
            item_ty: ValueType::Int,
            itemsize: 8,
            is_item_signed: true,
        },
    });
    ptr
}

/// Function-scope Char-varsize cell (`RAW_SCALAR_CELL_OWNER`) the front
/// emits for a residual `&T` of a parameter or field.
fn push_function_scope_fmt_arg_spill(
    graph: &mut crate::model::FunctionGraph,
    bb: crate::model::BlockId,
    stored: crate::flowspace::model::Variable,
) -> crate::flowspace::model::Variable {
    let ptr = super::super::emit_raw_cell_malloc(graph, bb, 8);
    super::super::emit_raw_cell_store(
        graph,
        bb,
        ptr.clone(),
        stored,
        crate::model::ValueType::Int,
        8,
        true,
    );
    ptr
}

fn graph_has_raw_cell_ops(graph: &crate::model::FunctionGraph) -> bool {
    use crate::model::OpKind;
    graph.blocks.iter().any(|block| {
        block.operations.iter().any(|op| {
            matches!(
                &op.kind,
                OpKind::RawMalloc { .. }
                    | OpKind::RawStore { .. }
                    | OpKind::RawFree { .. }
                    | OpKind::RawLoad { .. }
            )
        })
    })
}

fn single_arg_display_fmt_fixture(
    ctx_input_root: Option<&str>,
) -> (
    crate::model::FunctionGraph,
    crate::model::BlockId,
    crate::model::BlockId,
    crate::model::BlockId,
    crate::flowspace::model::Variable,
    crate::flowspace::model::Variable,
    crate::flowspace::model::Variable,
    crate::flowspace::model::Variable,
) {
    single_arg_display_fmt_fixture_spill(ctx_input_root, false)
}

fn single_arg_display_fmt_fixture_spill(
    ctx_input_root: Option<&str>,
    char_cell: bool,
) -> (
    crate::model::FunctionGraph,
    crate::model::BlockId,
    crate::model::BlockId,
    crate::model::BlockId,
    crate::flowspace::model::Variable,
    crate::flowspace::model::Variable,
    crate::flowspace::model::Variable,
    crate::flowspace::model::Variable,
) {
    use crate::flowspace::model::Variable;
    use crate::model::{
        CallTarget, FieldDescriptor, FunctionGraph, Link, LinkArg, OpKind, SpaceOperation,
        ValueType,
    };

    let mut graph = FunctionGraph::new("fmt_collapse");
    let b0 = graph.create_block();
    let bp = graph.create_block();
    let bf = graph.create_block();
    let bret = graph.create_block();

    let ctx = Variable::new();
    graph.block_mut(b0).inputargs = vec![ctx.clone()];
    if let Some(root) = ctx_input_root {
        graph.block_mut(b0).operations.push(SpaceOperation {
            result: Some(ctx.clone()),
            kind: OpKind::Input {
                name: "ctx".to_string(),
                ty: ValueType::Ref(Some(root.to_string())),
                class_root: Some(root.to_string()),
                param: None,
            },
        });
    }
    let tuple = Variable::new();
    graph.block_mut(b0).operations.push(SpaceOperation {
        result: Some(tuple.clone()),
        kind: OpKind::Call {
            target: CallTarget::synthetic_transparent_ctor("Tuple"),
            args: crate::model::call_args(vec![]),
            result_ty: ValueType::Ref(Some("Tuple".to_string())),
        },
    });
    graph.block_mut(b0).operations.push(SpaceOperation {
        result: None,
        kind: OpKind::FieldWrite {
            base: tuple.clone(),
            field: FieldDescriptor::new("__pos_0", Some("Tuple".to_string())),
            value: LinkArg::Value(ctx.clone()),
            ty: ValueType::Ref(None),
        },
    });
    let arg_ref = Variable::new();
    graph.block_mut(b0).operations.push(SpaceOperation {
        result: Some(arg_ref.clone()),
        kind: OpKind::FieldRead {
            base: tuple,
            field: FieldDescriptor::new("__pos_0", Some("Tuple".to_string())),
            ty: ValueType::Ref(None),
            pure: false,
        },
    });
    // Residual `&T` spill: FieldRead stored in a per-call `Tuple<i64>`
    // cell or a function-scope Char-varsize cell; `new_display` receives
    // the malloc pointer.
    let spilled = if char_cell {
        push_function_scope_fmt_arg_spill(&mut graph, b0, arg_ref)
    } else {
        push_call_scoped_fmt_arg_spill(&mut graph, b0, arg_ref)
    };
    let new_display = Variable::new();
    graph.block_mut(b0).operations.push(SpaceOperation {
        result: Some(new_display.clone()),
        kind: OpKind::Call {
            target: CallTarget::FunctionPath {
                segments: ["fmt", "rt", "Argument", "new_display"]
                    .iter()
                    .map(|s| s.to_string())
                    .collect(),
                resolved_path: None,
                fun_decl_id: None,
                generic_rust_args: Vec::new(),
                specialization: crate::parse::GraphSpecialization::Regular,
                is_closure_body: false,
            },
            args: crate::model::call_args(vec![spilled.clone()]),
            result_ty: ValueType::Ref(None),
        },
    });
    graph.block_mut(b0).operations.push(SpaceOperation {
        result: None,
        kind: OpKind::RawFree { ptr: spilled },
    });
    let arg_in = Variable::new();
    graph.block_mut(bp).inputargs = vec![arg_in.clone()];
    graph.block_mut(b0).exits =
        vec![Link::from_variables(&graph, vec![new_display], bp, None).with_prevblock(b0)];

    // ── Bp: args array, pieces array, Arguments::new ──
    let args_arr = Variable::new();
    graph.block_mut(bp).operations.push(SpaceOperation {
        result: Some(args_arr.clone()),
        kind: OpKind::Call {
            target: CallTarget::synthetic_transparent_ctor("Array"),
            args: crate::model::call_args(vec![]),
            result_ty: ValueType::Ref(Some("Array".to_string())),
        },
    });
    graph.block_mut(bp).operations.push(SpaceOperation {
        result: None,
        kind: OpKind::FieldWrite {
            base: args_arr.clone(),
            field: FieldDescriptor::new("__pos_0", Some("Array".to_string())),
            value: LinkArg::Value(arg_in.clone()),
            ty: ValueType::Ref(None),
        },
    });
    let pieces_arr = Variable::new();
    graph.block_mut(bp).operations.push(SpaceOperation {
        result: Some(pieces_arr.clone()),
        kind: OpKind::Call {
            target: CallTarget::synthetic_transparent_ctor("Array"),
            args: crate::model::call_args(vec![]),
            result_ty: ValueType::Ref(Some("Array".to_string())),
        },
    });
    for (i, byte) in [2i64, 104, 105, 0xC0, 0].iter().enumerate() {
        let v = Variable::new();
        graph.block_mut(bp).operations.push(SpaceOperation {
            result: Some(v.clone()),
            kind: OpKind::ConstInt(*byte),
        });
        graph.block_mut(bp).operations.push(SpaceOperation {
            result: None,
            kind: OpKind::FieldWrite {
                base: pieces_arr.clone(),
                field: FieldDescriptor::new(format!("__pos_{i}"), Some("Array".to_string())),
                value: LinkArg::Value(v),
                ty: ValueType::Int,
            },
        });
    }
    let fmt_args = Variable::new();
    graph.block_mut(bp).operations.push(SpaceOperation {
        result: Some(fmt_args.clone()),
        kind: OpKind::Call {
            target: CallTarget::FunctionPath {
                segments: ["fmt", "Arguments", "new"]
                    .iter()
                    .map(|s| s.to_string())
                    .collect(),
                resolved_path: None,
                fun_decl_id: None,
                generic_rust_args: Vec::new(),
                specialization: crate::parse::GraphSpecialization::Regular,
                is_closure_body: false,
            },
            args: crate::model::call_args(vec![pieces_arr, args_arr]),
            result_ty: ValueType::Ref(None),
        },
    });
    let fmt_args_in = Variable::new();
    graph.block_mut(bf).inputargs = vec![fmt_args_in.clone()];
    graph.block_mut(bp).exits =
        vec![Link::from_variables(&graph, vec![fmt_args], bf, None).with_prevblock(bp)];

    // ── Bf: alloc::fmt::format(args) → String ──
    let formatted = Variable::new();
    graph.block_mut(bf).operations.push(SpaceOperation {
        result: Some(formatted.clone()),
        kind: OpKind::Call {
            target: CallTarget::FunctionPath {
                segments: ["alloc", "fmt", "format"]
                    .iter()
                    .map(|s| s.to_string())
                    .collect(),
                resolved_path: None,
                fun_decl_id: None,
                generic_rust_args: Vec::new(),
                specialization: crate::parse::GraphSpecialization::Regular,
                is_closure_body: false,
            },
            args: crate::model::call_args(vec![fmt_args_in.clone()]),
            result_ty: ValueType::Ref(None),
        },
    });
    let ret = Variable::new();
    graph.block_mut(bret).inputargs = vec![ret];
    graph.block_mut(bf).exits =
        vec![Link::from_variables(&graph, vec![formatted.clone()], bret, None).with_prevblock(bf)];
    (graph, b0, bp, bf, ctx, arg_in, fmt_args_in, formatted)
}

#[test]
fn collapse_fmt_chains_expands_single_arg_chain_to_str_concat() {
    use super::collapse_fmt_chains;
    use crate::flowspace::model::Variable;
    use crate::model::{
        CallTarget, FieldDescriptor, FunctionGraph, Link, LinkArg, OpKind, SpaceOperation,
        ValueType,
    };

    // Reconstruct the full `f(format!("hi{}", ctx))` shape charon
    // lowers across three blocks: B0 builds `new_display(&ctx)` off the
    // arg Tuple, Bp builds the args/pieces arrays + `Arguments::new`,
    // Bf calls `alloc::fmt::format`, then returns the String.
    let mut graph = FunctionGraph::new("fmt_collapse");
    let b0 = graph.create_block();
    let bp = graph.create_block();
    let bf = graph.create_block();
    let bret = graph.create_block();

    // ── B0: Argument::new_display(&ctx) via the arg Tuple ──
    let ctx = Variable::new();
    graph.block_mut(b0).inputargs = vec![ctx.clone()];
    let tuple = Variable::new();
    graph.block_mut(b0).operations.push(SpaceOperation {
        result: Some(tuple.clone()),
        kind: OpKind::Call {
            target: CallTarget::synthetic_transparent_ctor("Tuple"),
            args: crate::model::call_args(vec![]),
            result_ty: ValueType::Ref(Some("Tuple".to_string())),
        },
    });
    graph.block_mut(b0).operations.push(SpaceOperation {
        result: None,
        kind: OpKind::FieldWrite {
            base: tuple.clone(),
            field: FieldDescriptor::new("__pos_0", Some("Tuple".to_string())),
            value: LinkArg::Value(ctx.clone()),
            ty: ValueType::Ref(None),
        },
    });
    let arg_ref = Variable::new();
    graph.block_mut(b0).operations.push(SpaceOperation {
        result: Some(arg_ref.clone()),
        kind: OpKind::FieldRead {
            base: tuple,
            field: FieldDescriptor::new("__pos_0", Some("Tuple".to_string())),
            ty: ValueType::Ref(None),
            pure: false,
        },
    });
    let new_display = Variable::new();
    graph.block_mut(b0).operations.push(SpaceOperation {
        result: Some(new_display.clone()),
        kind: OpKind::Call {
            target: CallTarget::FunctionPath {
                segments: ["fmt", "rt", "Argument", "new_display"]
                    .iter()
                    .map(|s| s.to_string())
                    .collect(),
                resolved_path: None,
                fun_decl_id: None,
                generic_rust_args: Vec::new(),
                specialization: crate::parse::GraphSpecialization::Regular,
                is_closure_body: false,
            },
            args: crate::model::call_args(vec![arg_ref]),
            result_ty: ValueType::Ref(None),
        },
    });
    let arg_in = Variable::new();
    graph.block_mut(bp).inputargs = vec![arg_in.clone()];
    graph.block_mut(b0).exits =
        vec![Link::from_variables(&graph, vec![new_display], bp, None).with_prevblock(b0)];

    // ── Bp: args array, pieces array, Arguments::new ──
    let args_arr = Variable::new();
    graph.block_mut(bp).operations.push(SpaceOperation {
        result: Some(args_arr.clone()),
        kind: OpKind::Call {
            target: CallTarget::synthetic_transparent_ctor("Array"),
            args: crate::model::call_args(vec![]),
            result_ty: ValueType::Ref(Some("Array".to_string())),
        },
    });
    graph.block_mut(bp).operations.push(SpaceOperation {
        result: None,
        kind: OpKind::FieldWrite {
            base: args_arr.clone(),
            field: FieldDescriptor::new("__pos_0", Some("Array".to_string())),
            value: LinkArg::Value(arg_in.clone()),
            ty: ValueType::Ref(None),
        },
    });
    let pieces_arr = Variable::new();
    graph.block_mut(bp).operations.push(SpaceOperation {
        result: Some(pieces_arr.clone()),
        kind: OpKind::Call {
            target: CallTarget::synthetic_transparent_ctor("Array"),
            args: crate::model::call_args(vec![]),
            result_ty: ValueType::Ref(Some("Array".to_string())),
        },
    });
    for (i, byte) in [2i64, 104, 105, 0xC0, 0].iter().enumerate() {
        let v = Variable::new();
        graph.block_mut(bp).operations.push(SpaceOperation {
            result: Some(v.clone()),
            kind: OpKind::ConstInt(*byte),
        });
        graph.block_mut(bp).operations.push(SpaceOperation {
            result: None,
            kind: OpKind::FieldWrite {
                base: pieces_arr.clone(),
                field: FieldDescriptor::new(format!("__pos_{i}"), Some("Array".to_string())),
                value: LinkArg::Value(v),
                ty: ValueType::Int,
            },
        });
    }
    let fmt_args = Variable::new();
    graph.block_mut(bp).operations.push(SpaceOperation {
        result: Some(fmt_args.clone()),
        kind: OpKind::Call {
            target: CallTarget::FunctionPath {
                segments: ["fmt", "Arguments", "new"]
                    .iter()
                    .map(|s| s.to_string())
                    .collect(),
                resolved_path: None,
                fun_decl_id: None,
                generic_rust_args: Vec::new(),
                specialization: crate::parse::GraphSpecialization::Regular,
                is_closure_body: false,
            },
            args: crate::model::call_args(vec![pieces_arr, args_arr]),
            result_ty: ValueType::Ref(None),
        },
    });
    let fmt_args_in = Variable::new();
    graph.block_mut(bf).inputargs = vec![fmt_args_in.clone()];
    graph.block_mut(bp).exits =
        vec![Link::from_variables(&graph, vec![fmt_args], bf, None).with_prevblock(bp)];

    // ── Bf: alloc::fmt::format(args) → String ──
    let formatted = Variable::new();
    graph.block_mut(bf).operations.push(SpaceOperation {
        result: Some(formatted.clone()),
        kind: OpKind::Call {
            target: CallTarget::FunctionPath {
                segments: ["alloc", "fmt", "format"]
                    .iter()
                    .map(|s| s.to_string())
                    .collect(),
                resolved_path: None,
                fun_decl_id: None,
                generic_rust_args: Vec::new(),
                specialization: crate::parse::GraphSpecialization::Regular,
                is_closure_body: false,
            },
            args: crate::model::call_args(vec![fmt_args_in.clone()]),
            result_ty: ValueType::Ref(None),
        },
    });
    let ret = Variable::new();
    graph.block_mut(bret).inputargs = vec![ret];
    graph.block_mut(bf).exits =
        vec![Link::from_variables(&graph, vec![formatted.clone()], bret, None).with_prevblock(bf)];

    collapse_fmt_chains(&mut graph);

    // Bf's `alloc::fmt::format` is replaced by the orthodox
    // `"hi" + str(value)` expansion (pieces ["hi", ""]; the empty
    // trailing piece is skipped), reusing `formatted` on the final
    // `add` so the return link still forwards the String.
    let bf_block = graph.blocks.iter().find(|b| b.id == bf).unwrap();
    assert_eq!(bf_block.operations.len(), 3);
    match &bf_block.operations[0].kind {
        OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            args,
            ..
        } => {
            assert_eq!(segments, &vec!["__str_const".to_string(), "hi".to_string()]);
            assert!(args.is_empty());
        }
        other => panic!("Bf op[0] not a __str_const: {other:?}"),
    }
    match &bf_block.operations[1].kind {
        OpKind::UnaryOp { op, operand, .. } => {
            assert_eq!(op, "str");
            assert_eq!(operand.id(), fmt_args_in.id());
        }
        other => panic!("Bf op[1] not a str UnaryOp: {other:?}"),
    }
    match &bf_block.operations[2].kind {
        OpKind::BinOp { op, lhs, rhs, .. } => {
            assert_eq!(op, "add");
            assert_eq!(
                lhs.id(),
                bf_block.operations[0].result.as_ref().unwrap().id()
            );
            assert_eq!(
                rhs.id(),
                bf_block.operations[1].result.as_ref().unwrap().id()
            );
        }
        other => panic!("Bf op[2] not an add BinOp: {other:?}"),
    }
    assert_eq!(
        bf_block.operations[2].result.as_ref().unwrap().id(),
        formatted.id()
    );

    // The chain ops are gone: B0 keeps no Tuple/new_display ops, Bp
    // keeps no array/Arguments ops.
    let b0_block = graph.blocks.iter().find(|b| b.id == b0).unwrap();
    assert!(b0_block.operations.is_empty(), "B0 chain ops not deleted");
    let bp_block = graph.blocks.iter().find(|b| b.id == bp).unwrap();
    assert!(bp_block.operations.is_empty(), "Bp chain ops not deleted");

    // The rendered value threads straight through: B0→Bp forwards
    // `ctx`, Bp→Bf forwards Bp's inputarg (now bound to `ctx`).
    let b0_exit = &b0_block.exits[0];
    assert_eq!(b0_exit.args[0].as_variable().unwrap().id(), ctx.id());
    let bp_exit = &bp_block.exits[0];
    assert_eq!(bp_exit.args[0].as_variable().unwrap().id(), arg_in.id());
}

#[test]
fn collapse_fmt_chains_expands_lower_hex_to_mod_pct_x() {
    use super::{collapse_fmt_chains, fmt_path_ends_with};
    use crate::flowspace::model::Variable;
    use crate::model::{
        CallTarget, FieldDescriptor, FunctionGraph, Link, LinkArg, OpKind, SpaceOperation,
        ValueType,
    };

    // `format!("0x{:x}", n)` — default-spec LowerHex over an Int.
    let mut graph = FunctionGraph::new("fmt_hex_collapse");
    let b0 = graph.create_block();
    let bp = graph.create_block();
    let bf = graph.create_block();
    let bret = graph.create_block();

    let ctx = Variable::new();
    graph.block_mut(b0).operations.push(SpaceOperation {
        result: Some(ctx.clone()),
        kind: OpKind::Input {
            name: "n".into(),
            ty: ValueType::Int,
            class_root: None,
            param: None,
        },
    });
    let tuple = Variable::new();
    graph.block_mut(b0).operations.push(SpaceOperation {
        result: Some(tuple.clone()),
        kind: OpKind::Call {
            target: CallTarget::synthetic_transparent_ctor("Tuple<i64>"),
            args: crate::model::call_args(vec![]),
            result_ty: ValueType::Ref(Some("Tuple<i64>".to_string())),
        },
    });
    graph.block_mut(b0).operations.push(SpaceOperation {
        result: None,
        kind: OpKind::FieldWrite {
            base: tuple.clone(),
            field: FieldDescriptor::new("__pos_0", Some("Tuple<i64>".to_string())),
            value: LinkArg::Value(ctx.clone()),
            ty: ValueType::Int,
        },
    });
    let arg_ref = Variable::new();
    graph.block_mut(b0).operations.push(SpaceOperation {
        result: Some(arg_ref.clone()),
        kind: OpKind::FieldRead {
            base: tuple,
            field: FieldDescriptor::new("__pos_0", Some("Tuple<i64>".to_string())),
            ty: ValueType::Int,
            pure: false,
        },
    });
    let new_lower_hex = Variable::new();
    graph.block_mut(b0).operations.push(SpaceOperation {
        result: Some(new_lower_hex.clone()),
        kind: OpKind::Call {
            target: CallTarget::FunctionPath {
                segments: ["fmt", "rt", "Argument", "new_lower_hex"]
                    .iter()
                    .map(|s| s.to_string())
                    .collect(),
                resolved_path: None,
                fun_decl_id: None,
                generic_rust_args: Vec::new(),
                specialization: crate::parse::GraphSpecialization::Regular,
                is_closure_body: false,
            },
            args: crate::model::call_args(vec![arg_ref]),
            result_ty: ValueType::Ref(None),
        },
    });
    let arg_in = Variable::new();
    graph.block_mut(bp).inputargs = vec![arg_in.clone()];
    graph.block_mut(b0).exits =
        vec![Link::from_variables(&graph, vec![new_lower_hex], bp, None).with_prevblock(b0)];

    let args_arr = Variable::new();
    graph.block_mut(bp).operations.push(SpaceOperation {
        result: Some(args_arr.clone()),
        kind: OpKind::Call {
            target: CallTarget::synthetic_transparent_ctor("Array"),
            args: crate::model::call_args(vec![]),
            result_ty: ValueType::Ref(Some("Array".to_string())),
        },
    });
    graph.block_mut(bp).operations.push(SpaceOperation {
        result: None,
        kind: OpKind::FieldWrite {
            base: args_arr.clone(),
            field: FieldDescriptor::new("__pos_0", Some("Array".to_string())),
            value: LinkArg::Value(arg_in.clone()),
            ty: ValueType::Ref(None),
        },
    });
    let pieces_arr = Variable::new();
    graph.block_mut(bp).operations.push(SpaceOperation {
        result: Some(pieces_arr.clone()),
        kind: OpKind::Call {
            target: CallTarget::synthetic_transparent_ctor("Array"),
            args: crate::model::call_args(vec![]),
            result_ty: ValueType::Ref(Some("Array".to_string())),
        },
    });
    for (i, byte) in [2i64, b'0' as i64, b'x' as i64, 0xC0, 0].iter().enumerate() {
        let v = Variable::new();
        graph.block_mut(bp).operations.push(SpaceOperation {
            result: Some(v.clone()),
            kind: OpKind::ConstInt(*byte),
        });
        graph.block_mut(bp).operations.push(SpaceOperation {
            result: None,
            kind: OpKind::FieldWrite {
                base: pieces_arr.clone(),
                field: FieldDescriptor::new(format!("__pos_{i}"), Some("Array".to_string())),
                value: LinkArg::Value(v),
                ty: ValueType::Int,
            },
        });
    }
    let fmt_args = Variable::new();
    graph.block_mut(bp).operations.push(SpaceOperation {
        result: Some(fmt_args.clone()),
        kind: OpKind::Call {
            target: CallTarget::FunctionPath {
                segments: ["fmt", "Arguments", "new"]
                    .iter()
                    .map(|s| s.to_string())
                    .collect(),
                resolved_path: None,
                fun_decl_id: None,
                generic_rust_args: Vec::new(),
                specialization: crate::parse::GraphSpecialization::Regular,
                is_closure_body: false,
            },
            args: crate::model::call_args(vec![pieces_arr, args_arr]),
            result_ty: ValueType::Ref(None),
        },
    });
    let fmt_args_in = Variable::new();
    graph.block_mut(bf).inputargs = vec![fmt_args_in.clone()];
    graph.block_mut(bp).exits =
        vec![Link::from_variables(&graph, vec![fmt_args], bf, None).with_prevblock(bp)];

    let formatted = Variable::new();
    graph.block_mut(bf).operations.push(SpaceOperation {
        result: Some(formatted.clone()),
        kind: OpKind::Call {
            target: CallTarget::FunctionPath {
                segments: ["alloc", "fmt", "format"]
                    .iter()
                    .map(|s| s.to_string())
                    .collect(),
                resolved_path: None,
                fun_decl_id: None,
                generic_rust_args: Vec::new(),
                specialization: crate::parse::GraphSpecialization::Regular,
                is_closure_body: false,
            },
            args: crate::model::call_args(vec![fmt_args_in.clone()]),
            result_ty: ValueType::Ref(None),
        },
    });
    let ret = Variable::new();
    graph.block_mut(bret).inputargs = vec![ret];
    graph.block_mut(bf).exits =
        vec![Link::from_variables(&graph, vec![formatted.clone()], bret, None).with_prevblock(bf)];

    collapse_fmt_chains(&mut graph);

    let bf_block = graph.blocks.iter().find(|b| b.id == bf).unwrap();
    let kinds: Vec<&OpKind> = bf_block.operations.iter().map(|op| &op.kind).collect();
    assert!(
        kinds.iter().any(|kind| matches!(
            kind,
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } if segments == &vec!["__str_const".to_string(), "0x".to_string()]
        )),
        "leading literal 0x: {kinds:?}"
    );
    assert!(
        kinds.iter().any(|kind| matches!(
            kind,
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } if segments == &vec!["__str_const".to_string(), "%x".to_string()]
        )),
        "hex placeholder is __str_const(\"%x\"): {kinds:?}"
    );
    assert!(
        kinds.iter().any(|kind| matches!(
            kind,
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } if segments.last().map(String::as_str) == Some("r_uint")
        )),
        "signed interpolant is r_uint-cast: {kinds:?}"
    );
    let mod_op = kinds
        .iter()
        .find(|kind| matches!(kind, OpKind::BinOp { op, .. } if op == "mod"));
    let Some(OpKind::BinOp { lhs, .. }) = mod_op else {
        panic!("hex placeholder is BinOp mod: {kinds:?}");
    };
    let lhs_op = bf_block
        .operations
        .iter()
        .find(|op| op.result.as_ref().map(|r| r.id()) == Some(lhs.id()));
    assert!(
        matches!(
            lhs_op.map(|op| &op.kind),
            Some(OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            }) if segments == &vec!["__str_const".to_string(), "%x".to_string()]
        ),
        "mod lhs is __str_const(\"%x\"): {lhs_op:?}"
    );
    assert!(
        !bf_block.operations.iter().any(|op| matches!(
            &op.kind,
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } if fmt_path_ends_with(segments, &["fmt", "format"])
        )),
        "alloc::fmt::format must be consumed"
    );
    let getslice = bf_block
        .operations
        .iter()
        .filter(|op| {
            matches!(
                &op.kind,
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                } if segments.last().map(String::as_str) == Some("__getslice_rangeto")
            )
        })
        .count();
    assert!(
        getslice <= 2,
        "hex collapse must not unroll digits: {getslice} __getslice_rangeto"
    );
}

#[test]
fn collapse_fmt_chains_expands_zero_padded_u32_hex() {
    use super::{collapse_fmt_chains, fmt_path_ends_with};
    use crate::model::{CallTarget, OpKind, ValueType};

    // `format!("'\\u{:04x}'", n: u32)` — zero-padded LowerHex over unsigned.
    let piece_bytes = [
        3i64,
        b'\'' as i64,
        b'\\' as i64,
        b'u' as i64,
        0xC3,
        0x20,
        0,
        0,
        0x69,
        4,
        0,
        1,
        b'\'' as i64,
        0,
    ];
    let mut graph =
        single_arg_lower_hex_fmt_graph(&piece_bytes, false, "Tuple<u32>", ValueType::Unsigned);
    collapse_fmt_chains(&mut graph);

    assert!(
        !graph_has_fmt_format(&graph),
        "alloc::fmt::format must be consumed"
    );
    let bf_block = graph
        .blocks
        .iter()
        .find(|b| {
            b.operations.iter().any(|op| {
                matches!(
                    &op.kind,
                    OpKind::Call {
                        target: CallTarget::FunctionPath { segments, .. },
                        ..
                    } if segments == &vec!["__str_const".to_string(), "%x".to_string()]
                )
            })
        })
        .expect("hex placeholder is __str_const(\"%x\")");
    let kinds: Vec<&OpKind> = bf_block.operations.iter().map(|op| &op.kind).collect();
    assert!(
        kinds.iter().any(|kind| matches!(
            kind,
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } if segments == &vec!["__str_const".to_string(), "'\\u".to_string()]
        )),
        "leading literal '\\\\u: {kinds:?}"
    );
    assert!(
        kinds.iter().any(|kind| matches!(
            kind,
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } if segments == &vec!["__str_const".to_string(), "'".to_string()]
        )),
        "trailing quote: {kinds:?}"
    );
    assert!(
        kinds
            .iter()
            .any(|kind| matches!(kind, OpKind::BinOp { op, .. } if op == "mod")),
        "hex digits are '%x' % n (`ll_int2hex`): {kinds:?}"
    );
    assert!(
        !kinds.iter().any(|kind| matches!(
            kind,
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } if segments.last().map(String::as_str) == Some("r_uint")
        )),
        "unsigned interpolant skips r_uint: {kinds:?}"
    );
    assert!(
        kinds.iter().any(|kind| matches!(
            kind,
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } if segments == &vec!["__strlen".to_string()]
        )),
        "pad measures digit length with __strlen: {kinds:?}"
    );
    assert!(
        kinds.iter().any(|kind| matches!(kind, OpKind::ConstInt(4))),
        "pad width is ConstInt(4): {kinds:?}"
    );
    assert!(
        kinds.iter().any(|kind| matches!(kind, OpKind::ConstInt(0))),
        "pad clamps with ConstInt(0): {kinds:?}"
    );
    assert!(
        kinds.iter().any(|kind| matches!(
            kind,
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } if segments == &vec!["core".to_string(), "cmp".to_string(), "max".to_string()]
        )),
        "pad_len is max(0, width-len) (`builtin_max`): {kinds:?}"
    );
    assert!(
        kinds.iter().any(|kind| matches!(
            kind,
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } if segments == &vec!["__str_const".to_string(), "0000".to_string()]
        )),
        "zero pad source is four zeros: {kinds:?}"
    );
    assert!(
        kinds.iter().any(|kind| matches!(
            kind,
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } if segments.last().map(String::as_str) == Some("__getslice_rangeto")
        )),
        "pad is zeros[:width-len] (`ll_stringslice_startstop`): {kinds:?}"
    );
    assert!(
        !bf_block.operations.iter().any(|op| matches!(
            &op.kind,
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } if fmt_path_ends_with(segments, &["fmt", "format"])
        )),
        "alloc::fmt::format must be consumed"
    );
}

#[test]
fn collapse_fmt_chains_zero_pads_lower_hex_width_8() {
    use crate::model::{CallTarget, OpKind, ValueType};

    // Width 8 on a 2-digit value pads 6 zeros: raw = 8 - __strlen(digits),
    // pad_len = max(0, raw) (`std_wp_number` / `builtin_max`), then
    // `__getslice_rangeto("00000000", pad_len)` (`_ll_stringslice`).
    let piece_bytes = [0xC3i64, 0x20, 0, 0, 0x69, 8, 0, 0];
    let mut graph =
        single_arg_lower_hex_fmt_graph(&piece_bytes, false, "Tuple<u32>", ValueType::Unsigned);
    super::collapse_fmt_chains(&mut graph);

    assert!(
        !graph_has_fmt_format(&graph),
        "alloc::fmt::format must be consumed"
    );
    let bf_block = graph
        .blocks
        .iter()
        .find(|b| {
            b.operations
                .iter()
                .any(|op| matches!(&op.kind, OpKind::ConstInt(8)))
        })
        .expect("pad width ConstInt(8)");
    let width_var = bf_block
        .operations
        .iter()
        .find(|op| matches!(&op.kind, OpKind::ConstInt(8)))
        .and_then(|op| op.result.clone())
        .expect("ConstInt(8) result");
    let strlen_var = bf_block
        .operations
        .iter()
        .find(|op| {
            matches!(
                &op.kind,
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                } if segments == &vec!["__strlen".to_string()]
            )
        })
        .and_then(|op| op.result.clone())
        .expect("__strlen result");
    let sub = bf_block.operations.iter().find(|op| {
        matches!(
            &op.kind,
            OpKind::BinOp { op, lhs, rhs, .. }
                if op == "sub" && lhs.id() == width_var.id() && rhs.id() == strlen_var.id()
        )
    });
    let Some(OpKind::BinOp { .. }) = sub.map(|op| &op.kind) else {
        panic!(
            "raw pad is ConstInt(8) - __strlen: {:?}",
            bf_block.operations
        );
    };
    let raw_pad = sub.and_then(|op| op.result.clone()).expect("sub result");
    let zero = bf_block
        .operations
        .iter()
        .find(|op| matches!(&op.kind, OpKind::ConstInt(0)))
        .and_then(|op| op.result.clone())
        .expect("ConstInt(0) for max");
    let max_op = bf_block.operations.iter().find(|op| {
        matches!(
            &op.kind,
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                args,
                ..
            } if segments == &vec!["core".to_string(), "cmp".to_string(), "max".to_string()]
                && args.first().map(|a| a.id()) == Some(zero.id())
                && args.get(1).map(|a| a.id()) == Some(raw_pad.id())
        )
    });
    let pad_len = max_op
        .and_then(|op| op.result.clone())
        .expect("pad_len is max(0, 8-len)");
    let zeros = bf_block
        .operations
        .iter()
        .find(|op| {
            matches!(
                &op.kind,
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                } if segments == &vec!["__str_const".to_string(), "00000000".to_string()]
            )
        })
        .and_then(|op| op.result.clone())
        .expect("eight-zero const");
    let getslice = bf_block.operations.iter().find(|op| {
        matches!(
            &op.kind,
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                args,
                ..
            } if segments.last().map(String::as_str) == Some("__getslice_rangeto")
                && args.first().map(|a| a.id()) == Some(zeros.id())
                && args.get(1).map(|a| a.id()) == Some(pad_len.id())
        )
    });
    assert!(
        getslice.is_some(),
        "pad is zeros[:8-len]; ops={:?}",
        bf_block.operations
    );
}

#[test]
fn collapse_fmt_chains_leaves_u8_byte_hex_for_nibble_collapse() {
    use crate::model::ValueType;

    // `format!("\\x{c:02x}")` over `Tuple<u8>` stays residual here so
    // `collapse_lower_hex_byte_fmt_chains` can emit the nibble lookup.
    let piece_bytes = [
        2i64,
        b'\\' as i64,
        b'x' as i64,
        0xC3,
        0x20,
        0,
        0,
        0x69,
        2,
        0,
        0,
    ];
    let mut graph =
        single_arg_lower_hex_fmt_graph(&piece_bytes, false, "Tuple<u8>", ValueType::Unsigned);
    super::collapse_fmt_chains(&mut graph);
    assert!(
        graph_has_fmt_format(&graph),
        "u8 {{:02x}} must not be stolen from the nibble collapse"
    );
}

fn single_arg_lower_hex_fmt_fixture(
    piece_bytes: &[i64],
    spill: bool,
) -> crate::model::FunctionGraph {
    single_arg_lower_hex_fmt_graph(
        piece_bytes,
        spill,
        "Tuple<i64>",
        crate::model::ValueType::Int,
    )
}

fn single_arg_lower_hex_fmt_graph(
    piece_bytes: &[i64],
    spill: bool,
    tuple_ctor: &str,
    value_ty: crate::model::ValueType,
) -> crate::model::FunctionGraph {
    use crate::flowspace::model::Variable;
    use crate::model::{
        CallTarget, FieldDescriptor, FunctionGraph, Link, LinkArg, OpKind, SpaceOperation,
        ValueType,
    };

    let mut graph = FunctionGraph::new("fmt_hex_spill");
    let b0 = graph.create_block();
    let bp = graph.create_block();
    let bf = graph.create_block();
    let bret = graph.create_block();

    let ctx = Variable::new();
    graph.block_mut(b0).operations.push(SpaceOperation {
        result: Some(ctx.clone()),
        kind: OpKind::Input {
            name: "n".into(),
            ty: value_ty.clone(),
            class_root: None,
            param: None,
        },
    });
    let tuple = Variable::new();
    graph.block_mut(b0).operations.push(SpaceOperation {
        result: Some(tuple.clone()),
        kind: OpKind::Call {
            target: CallTarget::synthetic_transparent_ctor(tuple_ctor),
            args: crate::model::call_args(vec![]),
            result_ty: ValueType::Ref(Some(tuple_ctor.to_string())),
        },
    });
    graph.block_mut(b0).operations.push(SpaceOperation {
        result: None,
        kind: OpKind::FieldWrite {
            base: tuple.clone(),
            field: FieldDescriptor::new("__pos_0", Some(tuple_ctor.to_string())),
            value: LinkArg::Value(ctx.clone()),
            ty: value_ty.clone(),
        },
    });
    let arg_ref = Variable::new();
    graph.block_mut(b0).operations.push(SpaceOperation {
        result: Some(arg_ref.clone()),
        kind: OpKind::FieldRead {
            base: tuple,
            field: FieldDescriptor::new("__pos_0", Some(tuple_ctor.to_string())),
            ty: value_ty,
            pure: false,
        },
    });
    let new_arg = if spill {
        push_call_scoped_fmt_arg_spill(&mut graph, b0, arg_ref)
    } else {
        arg_ref
    };
    let new_lower_hex = Variable::new();
    graph.block_mut(b0).operations.push(SpaceOperation {
        result: Some(new_lower_hex.clone()),
        kind: OpKind::Call {
            target: CallTarget::FunctionPath {
                segments: ["fmt", "rt", "Argument", "new_lower_hex"]
                    .iter()
                    .map(|s| s.to_string())
                    .collect(),
                resolved_path: None,
                fun_decl_id: None,
                generic_rust_args: Vec::new(),
                specialization: crate::parse::GraphSpecialization::Regular,
                is_closure_body: false,
            },
            args: crate::model::call_args(vec![new_arg.clone()]),
            result_ty: ValueType::Ref(None),
        },
    });
    if spill {
        graph.block_mut(b0).operations.push(SpaceOperation {
            result: None,
            kind: OpKind::RawFree { ptr: new_arg },
        });
    }
    let arg_in = Variable::new();
    graph.block_mut(bp).inputargs = vec![arg_in.clone()];
    graph.block_mut(b0).exits =
        vec![Link::from_variables(&graph, vec![new_lower_hex], bp, None).with_prevblock(b0)];

    let args_arr = Variable::new();
    graph.block_mut(bp).operations.push(SpaceOperation {
        result: Some(args_arr.clone()),
        kind: OpKind::Call {
            target: CallTarget::synthetic_transparent_ctor("Array"),
            args: crate::model::call_args(vec![]),
            result_ty: ValueType::Ref(Some("Array".to_string())),
        },
    });
    graph.block_mut(bp).operations.push(SpaceOperation {
        result: None,
        kind: OpKind::FieldWrite {
            base: args_arr.clone(),
            field: FieldDescriptor::new("__pos_0", Some("Array".to_string())),
            value: LinkArg::Value(arg_in.clone()),
            ty: ValueType::Ref(None),
        },
    });
    let pieces_arr = Variable::new();
    graph.block_mut(bp).operations.push(SpaceOperation {
        result: Some(pieces_arr.clone()),
        kind: OpKind::Call {
            target: CallTarget::synthetic_transparent_ctor("Array"),
            args: crate::model::call_args(vec![]),
            result_ty: ValueType::Ref(Some("Array".to_string())),
        },
    });
    for (i, byte) in piece_bytes.iter().enumerate() {
        let v = Variable::new();
        graph.block_mut(bp).operations.push(SpaceOperation {
            result: Some(v.clone()),
            kind: OpKind::ConstInt(*byte),
        });
        graph.block_mut(bp).operations.push(SpaceOperation {
            result: None,
            kind: OpKind::FieldWrite {
                base: pieces_arr.clone(),
                field: FieldDescriptor::new(format!("__pos_{i}"), Some("Array".to_string())),
                value: LinkArg::Value(v),
                ty: ValueType::Int,
            },
        });
    }
    let fmt_args = Variable::new();
    graph.block_mut(bp).operations.push(SpaceOperation {
        result: Some(fmt_args.clone()),
        kind: OpKind::Call {
            target: CallTarget::FunctionPath {
                segments: ["fmt", "Arguments", "new"]
                    .iter()
                    .map(|s| s.to_string())
                    .collect(),
                resolved_path: None,
                fun_decl_id: None,
                generic_rust_args: Vec::new(),
                specialization: crate::parse::GraphSpecialization::Regular,
                is_closure_body: false,
            },
            args: crate::model::call_args(vec![pieces_arr, args_arr]),
            result_ty: ValueType::Ref(None),
        },
    });
    let fmt_args_in = Variable::new();
    graph.block_mut(bf).inputargs = vec![fmt_args_in.clone()];
    graph.block_mut(bp).exits =
        vec![Link::from_variables(&graph, vec![fmt_args], bf, None).with_prevblock(bp)];

    let formatted = Variable::new();
    graph.block_mut(bf).operations.push(SpaceOperation {
        result: Some(formatted.clone()),
        kind: OpKind::Call {
            target: CallTarget::FunctionPath {
                segments: ["alloc", "fmt", "format"]
                    .iter()
                    .map(|s| s.to_string())
                    .collect(),
                resolved_path: None,
                fun_decl_id: None,
                generic_rust_args: Vec::new(),
                specialization: crate::parse::GraphSpecialization::Regular,
                is_closure_body: false,
            },
            args: crate::model::call_args(vec![fmt_args_in.clone()]),
            result_ty: ValueType::Ref(None),
        },
    });
    let ret = Variable::new();
    graph.block_mut(bret).inputargs = vec![ret];
    graph.block_mut(bf).exits =
        vec![Link::from_variables(&graph, vec![formatted.clone()], bret, None).with_prevblock(bf)];
    graph
}

fn graph_has_fmt_format(graph: &crate::model::FunctionGraph) -> bool {
    use super::fmt_path_ends_with;
    use crate::model::{CallTarget, OpKind};
    graph.blocks.iter().any(|block| {
        block.operations.iter().any(|op| {
            matches!(
                &op.kind,
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                } if fmt_path_ends_with(segments, &["fmt", "format"])
            )
        })
    })
}

#[test]
fn collapse_fmt_chains_sees_through_call_scoped_spill() {
    use super::collapse_fmt_chains;
    use crate::model::{CallTarget, OpKind};

    // `format!("0x{:x}", n)` with the residual `&T` cell around `&tuple.0`.
    let mut graph = single_arg_lower_hex_fmt_fixture(&[2, b'0' as i64, b'x' as i64, 0xC0, 0], true);
    assert!(
        graph_has_raw_cell_ops(&graph),
        "fixture must install the call-scoped spill"
    );
    collapse_fmt_chains(&mut graph);
    assert!(
        !graph_has_fmt_format(&graph),
        "alloc::fmt::format must be consumed through the spill"
    );
    assert!(
        !graph_has_raw_cell_ops(&graph),
        "collapsed chain must delete the now-dead RawMalloc/RawStore/RawFree"
    );
    let has_pct_x_mod = graph.blocks.iter().any(|block| {
        block.operations.iter().any(|op| {
            let OpKind::BinOp { op: name, lhs, .. } = &op.kind else {
                return false;
            };
            if name != "mod" {
                return false;
            }
            graph.blocks.iter().any(|b| {
                b.operations.iter().any(|prod| {
                    prod.result.as_ref().map(|r| r.id()) == Some(lhs.id())
                        && matches!(
                            &prod.kind,
                            OpKind::Call {
                                target: CallTarget::FunctionPath { segments, .. },
                                ..
                            } if segments.as_slice()
                                == ["__str_const".to_string(), "%x".to_string()]
                        )
                })
            })
        })
    });
    assert!(
        has_pct_x_mod,
        "default-spec {{:x}} must become '%x' % r_uint"
    );
}

#[test]
fn peel_call_scoped_fmt_arg_spill_sees_function_scope_cell() {
    use super::peel_call_scoped_fmt_arg_spill;
    use crate::model::{
        CallTarget, FieldDescriptor, FunctionGraph, Link, LinkArg, OpKind, SpaceOperation,
        ValueType,
    };

    let mut graph = FunctionGraph::new("fmt_cell");
    let b0 = graph.create_block();
    let b1 = graph.create_block();
    let tuple = crate::flowspace::model::Variable::new();
    graph.block_mut(b0).operations.push(SpaceOperation {
        result: Some(tuple.clone()),
        kind: OpKind::Call {
            target: CallTarget::synthetic_transparent_ctor("Tuple"),
            args: crate::model::call_args(vec![]),
            result_ty: ValueType::Ref(Some("Tuple".to_string())),
        },
    });
    let ctx = crate::flowspace::model::Variable::new();
    graph.block_mut(b0).operations.push(SpaceOperation {
        result: Some(ctx.clone()),
        kind: OpKind::Input {
            name: "n".to_string(),
            ty: ValueType::Int,
            class_root: None,
            param: None,
        },
    });
    graph.block_mut(b0).operations.push(SpaceOperation {
        result: None,
        kind: OpKind::FieldWrite {
            base: tuple.clone(),
            field: FieldDescriptor::new("__pos_0", Some("Tuple".to_string())),
            value: LinkArg::Value(ctx.clone()),
            ty: ValueType::Int,
        },
    });
    let arg_ref = crate::flowspace::model::Variable::new();
    graph.block_mut(b0).operations.push(SpaceOperation {
        result: Some(arg_ref.clone()),
        kind: OpKind::FieldRead {
            base: tuple,
            field: FieldDescriptor::new("__pos_0", Some("Tuple".to_string())),
            ty: ValueType::Int,
            pure: false,
        },
    });
    let spilled = push_function_scope_fmt_arg_spill(&mut graph, b0, arg_ref.clone());
    let new_display = crate::flowspace::model::Variable::new();
    graph.block_mut(b0).operations.push(SpaceOperation {
        result: Some(new_display.clone()),
        kind: OpKind::Call {
            target: CallTarget::FunctionPath {
                segments: ["fmt", "rt", "Argument", "new_display"]
                    .iter()
                    .map(|s| s.to_string())
                    .collect(),
                resolved_path: None,
                fun_decl_id: None,
                generic_rust_args: Vec::new(),
                specialization: crate::parse::GraphSpecialization::Regular,
                is_closure_body: false,
            },
            args: crate::model::call_args(vec![spilled.clone()]),
            result_ty: ValueType::Ref(None),
        },
    });
    let spill_in = crate::flowspace::model::Variable::new();
    graph.block_mut(b1).inputargs = vec![spill_in.clone()];
    graph.block_mut(b0).exits =
        vec![Link::from_variables(&graph, vec![spilled.clone()], b1, None).with_prevblock(b0)];
    graph.block_mut(b1).operations.push(SpaceOperation {
        result: None,
        kind: OpKind::RawFree {
            ptr: spill_in.clone(),
        },
    });

    let (field_read, extra_dead) = peel_call_scoped_fmt_arg_spill(&graph, &spilled)
        .expect("function-scope Char-varsize cell is a recognized fmt spill");
    assert_eq!(field_read.id(), arg_ref.id());
    assert!(
        extra_dead.contains(&spilled.id()),
        "peel marks the malloc pointer dead"
    );
    let (from_slot, _) = peel_call_scoped_fmt_arg_spill(&graph, &spill_in)
        .expect("extra-slot inputarg of a later block names the same cell");
    assert_eq!(from_slot.id(), arg_ref.id());
}

#[test]
fn peel_call_scoped_fmt_arg_spill_sees_join_phi_cell() {
    use super::{peel_call_scoped_fmt_arg_spill, resolve_to_producer_op};
    use crate::model::{
        CallTarget, FieldDescriptor, FunctionGraph, Link, LinkArg, OpKind, SpaceOperation,
        ValueType,
    };

    let mut graph = FunctionGraph::new("fmt_join_phi_cell");
    let alloc_bb = graph.create_block();
    let ok_bb = graph.create_block();
    let err_bb = graph.create_block();
    let join_bb = graph.create_block();
    let drop_bb = graph.create_block();

    let tuple = crate::flowspace::model::Variable::new();
    graph.block_mut(alloc_bb).operations.push(SpaceOperation {
        result: Some(tuple.clone()),
        kind: OpKind::Call {
            target: CallTarget::synthetic_transparent_ctor("Tuple"),
            args: crate::model::call_args(vec![]),
            result_ty: ValueType::Ref(Some("Tuple".to_string())),
        },
    });
    let ctx = crate::flowspace::model::Variable::new();
    graph.block_mut(alloc_bb).operations.push(SpaceOperation {
        result: Some(ctx.clone()),
        kind: OpKind::Input {
            name: "n".to_string(),
            ty: ValueType::Int,
            class_root: None,
            param: None,
        },
    });
    graph.block_mut(alloc_bb).operations.push(SpaceOperation {
        result: None,
        kind: OpKind::FieldWrite {
            base: tuple.clone(),
            field: FieldDescriptor::new("__pos_0", Some("Tuple".to_string())),
            value: LinkArg::Value(ctx.clone()),
            ty: ValueType::Int,
        },
    });
    let arg_ref = crate::flowspace::model::Variable::new();
    graph.block_mut(alloc_bb).operations.push(SpaceOperation {
        result: Some(arg_ref.clone()),
        kind: OpKind::FieldRead {
            base: tuple,
            field: FieldDescriptor::new("__pos_0", Some("Tuple".to_string())),
            ty: ValueType::Int,
            pure: false,
        },
    });
    let spilled = push_function_scope_fmt_arg_spill(&mut graph, alloc_bb, arg_ref.clone());

    let ok_h = crate::flowspace::model::Variable::new();
    graph.block_mut(ok_bb).inputargs = vec![ok_h.clone()];
    let err_h = crate::flowspace::model::Variable::new();
    graph.block_mut(err_bb).inputargs = vec![err_h.clone()];
    let join_h = crate::flowspace::model::Variable::new();
    graph.block_mut(join_bb).inputargs = vec![join_h.clone()];
    let drop_h = crate::flowspace::model::Variable::new();
    graph.block_mut(drop_bb).inputargs = vec![drop_h.clone()];

    graph.block_mut(alloc_bb).exits = vec![
        Link::from_variables(&graph, vec![spilled.clone()], ok_bb, None).with_prevblock(alloc_bb),
        Link::from_variables(&graph, vec![spilled.clone()], err_bb, None).with_prevblock(alloc_bb),
    ];
    graph.block_mut(ok_bb).exits =
        vec![Link::from_variables(&graph, vec![ok_h.clone()], join_bb, None).with_prevblock(ok_bb)];
    graph.block_mut(err_bb).exits = vec![
        Link::from_variables(&graph, vec![err_h.clone()], join_bb, None).with_prevblock(err_bb),
    ];
    graph.block_mut(join_bb).exits = vec![
        Link::from_variables(&graph, vec![join_h.clone()], drop_bb, None).with_prevblock(join_bb),
    ];
    graph.block_mut(join_bb).operations.push(SpaceOperation {
        result: None,
        kind: OpKind::Call {
            target: CallTarget::FunctionPath {
                segments: ["fmt", "rt", "Argument", "new_display"]
                    .iter()
                    .map(|s| s.to_string())
                    .collect(),
                resolved_path: None,
                fun_decl_id: None,
                generic_rust_args: Vec::new(),
                specialization: crate::parse::GraphSpecialization::Regular,
                is_closure_body: false,
            },
            args: crate::model::call_args(vec![join_h.clone()]),
            result_ty: ValueType::Ref(None),
        },
    });
    graph.block_mut(drop_bb).operations.push(SpaceOperation {
        result: None,
        kind: OpKind::RawFree { ptr: drop_h },
    });

    assert_eq!(resolve_to_producer_op(&graph, &join_h), None);
    let (field_read, extra_dead) = peel_call_scoped_fmt_arg_spill(&graph, &join_h)
        .expect("join-phi extra slot names the function-scope Char-varsize cell");
    assert_eq!(field_read.id(), arg_ref.id());
    assert!(
        extra_dead.contains(&spilled.id()),
        "peel marks the malloc pointer dead"
    );
}

#[test]
fn peel_call_scoped_fmt_arg_spill_sees_loop_carried_cell() {
    use super::{peel_call_scoped_fmt_arg_spill, resolve_to_producer_op};
    use crate::model::{
        CallTarget, FieldDescriptor, FunctionGraph, Link, LinkArg, OpKind, SpaceOperation,
        ValueType,
    };

    let mut graph = FunctionGraph::new("fmt_loop_cell");
    let latch_bb = graph.create_block();
    let alloc_bb = graph.create_block();
    let header_bb = graph.create_block();
    let drop_bb = graph.create_block();

    let tuple = crate::flowspace::model::Variable::new();
    graph.block_mut(alloc_bb).operations.push(SpaceOperation {
        result: Some(tuple.clone()),
        kind: OpKind::Call {
            target: CallTarget::synthetic_transparent_ctor("Tuple"),
            args: crate::model::call_args(vec![]),
            result_ty: ValueType::Ref(Some("Tuple".to_string())),
        },
    });
    let ctx = crate::flowspace::model::Variable::new();
    graph.block_mut(alloc_bb).operations.push(SpaceOperation {
        result: Some(ctx.clone()),
        kind: OpKind::Input {
            name: "n".to_string(),
            ty: ValueType::Int,
            class_root: None,
            param: None,
        },
    });
    graph.block_mut(alloc_bb).operations.push(SpaceOperation {
        result: None,
        kind: OpKind::FieldWrite {
            base: tuple.clone(),
            field: FieldDescriptor::new("__pos_0", Some("Tuple".to_string())),
            ty: ValueType::Int,
            value: LinkArg::Value(ctx.clone()),
        },
    });
    let arg_ref = crate::flowspace::model::Variable::new();
    graph.block_mut(alloc_bb).operations.push(SpaceOperation {
        result: Some(arg_ref.clone()),
        kind: OpKind::FieldRead {
            base: tuple,
            field: FieldDescriptor::new("__pos_0", Some("Tuple".to_string())),
            ty: ValueType::Int,
            pure: false,
        },
    });
    let spilled = push_function_scope_fmt_arg_spill(&mut graph, alloc_bb, arg_ref.clone());

    let carried = crate::flowspace::model::Variable::new();
    graph.block_mut(header_bb).inputargs = vec![carried.clone()];
    let latch_h = crate::flowspace::model::Variable::new();
    graph.block_mut(latch_bb).inputargs = vec![latch_h.clone()];
    let drop_h = crate::flowspace::model::Variable::new();
    graph.block_mut(drop_bb).inputargs = vec![drop_h.clone()];

    graph.block_mut(latch_bb).exits = vec![
        Link::from_variables(&graph, vec![latch_h.clone()], header_bb, None)
            .with_prevblock(latch_bb),
    ];
    graph.block_mut(alloc_bb).exits = vec![
        Link::from_variables(&graph, vec![spilled.clone()], header_bb, None)
            .with_prevblock(alloc_bb),
    ];
    graph.block_mut(header_bb).exits = vec![
        Link::from_variables(&graph, vec![carried.clone()], latch_bb, None)
            .with_prevblock(header_bb),
        Link::from_variables(&graph, vec![carried.clone()], drop_bb, None)
            .with_prevblock(header_bb),
    ];
    graph.block_mut(header_bb).operations.push(SpaceOperation {
        result: None,
        kind: OpKind::Call {
            target: CallTarget::FunctionPath {
                segments: ["fmt", "rt", "Argument", "new_display"]
                    .iter()
                    .map(|s| s.to_string())
                    .collect(),
                resolved_path: None,
                fun_decl_id: None,
                generic_rust_args: Vec::new(),
                specialization: crate::parse::GraphSpecialization::Regular,
                is_closure_body: false,
            },
            args: crate::model::call_args(vec![carried.clone()]),
            result_ty: ValueType::Ref(None),
        },
    });
    graph.block_mut(drop_bb).operations.push(SpaceOperation {
        result: None,
        kind: OpKind::RawFree { ptr: drop_h },
    });

    assert_eq!(resolve_to_producer_op(&graph, &carried), None);
    let (field_read, extra_dead) = peel_call_scoped_fmt_arg_spill(&graph, &carried)
        .expect("loop-carried extra slot names the function-scope Char-varsize cell");
    assert_eq!(field_read.id(), arg_ref.id());
    assert!(
        extra_dead.contains(&spilled.id()),
        "peel marks the malloc pointer dead"
    );
}

#[test]
fn collapse_fmt_chains_sees_through_function_scope_char_cell() {
    use super::collapse_fmt_chains;

    let (mut graph, _, _, _, _, _, _, _) = single_arg_display_fmt_fixture_spill(None, true);
    assert!(
        graph_has_raw_cell_ops(&graph),
        "fixture must install the function-scope cell"
    );
    collapse_fmt_chains(&mut graph);
    assert!(
        !graph_has_fmt_format(&graph),
        "alloc::fmt::format must be consumed through the Char-varsize cell"
    );
    assert!(
        !graph_has_raw_cell_ops(&graph),
        "collapsed chain must delete the now-dead RawMalloc/RawStore/RawFree"
    );
}

#[test]
fn collapse_fmt_chains_keeps_spill_when_chain_does_not_collapse() {
    use super::collapse_fmt_chains;
    use crate::model::OpKind;

    // Non-default `{:4x}`: navigate peels the spill, both collapsers decline,
    // residual `&T` keeps the cell.
    let mut graph = single_arg_lower_hex_fmt_fixture(&[0xC2, 4, 0, 0], true);
    assert!(
        graph_has_raw_cell_ops(&graph),
        "fixture must install the call-scoped spill"
    );
    collapse_fmt_chains(&mut graph);
    assert!(
        graph_has_fmt_format(&graph),
        "non-default placeholder must stay residual"
    );
    assert!(
        graph_has_raw_cell_ops(&graph),
        "residual Argument::new_lower_hex must keep its call-scoped cell"
    );
    assert!(
        graph.blocks.iter().any(|block| {
            block.operations.iter().any(|op| {
                matches!(
                    &op.kind,
                    OpKind::RawMalloc { owner, .. } if owner == super::super::RAW_SCALAR_SPILL_OWNER
                )
            })
        }),
        "spill owner Tuple<i64> must remain"
    );
}

#[test]
fn collapse_fmt_chains_masks_signed_i8_hex_to_width() {
    use super::collapse_fmt_chains;
    use crate::flowspace::model::Variable;
    use crate::model::{
        CallTarget, FieldDescriptor, FunctionGraph, Link, LinkArg, OpKind, SpaceOperation,
        ValueType,
    };

    // `format!("{:x}", n: i8)` — signed interpolant is r_uint then
    // `and 0xff` (`int_to_int_cast` And) before `'%x' %`.
    let mut graph = FunctionGraph::new("fmt_hex_collapse_i8");
    let b0 = graph.create_block();
    let bp = graph.create_block();
    let bf = graph.create_block();
    let bret = graph.create_block();

    let ctx = Variable::new();
    graph.block_mut(b0).operations.push(SpaceOperation {
        result: Some(ctx.clone()),
        kind: OpKind::Input {
            name: "n".into(),
            ty: ValueType::Int,
            class_root: None,
            param: None,
        },
    });
    let tuple = Variable::new();
    graph.block_mut(b0).operations.push(SpaceOperation {
        result: Some(tuple.clone()),
        kind: OpKind::Call {
            target: CallTarget::synthetic_transparent_ctor("Tuple<i8>"),
            args: crate::model::call_args(vec![]),
            result_ty: ValueType::Ref(Some("Tuple<i8>".to_string())),
        },
    });
    graph.block_mut(b0).operations.push(SpaceOperation {
        result: None,
        kind: OpKind::FieldWrite {
            base: tuple.clone(),
            field: FieldDescriptor::new("__pos_0", Some("Tuple<i8>".to_string())),
            value: LinkArg::Value(ctx.clone()),
            ty: ValueType::Int,
        },
    });
    let arg_ref = Variable::new();
    graph.block_mut(b0).operations.push(SpaceOperation {
        result: Some(arg_ref.clone()),
        kind: OpKind::FieldRead {
            base: tuple,
            field: FieldDescriptor::new("__pos_0", Some("Tuple<i8>".to_string())),
            ty: ValueType::Int,
            pure: false,
        },
    });
    let new_lower_hex = Variable::new();
    graph.block_mut(b0).operations.push(SpaceOperation {
        result: Some(new_lower_hex.clone()),
        kind: OpKind::Call {
            target: CallTarget::FunctionPath {
                segments: ["fmt", "rt", "Argument", "new_lower_hex"]
                    .iter()
                    .map(|s| s.to_string())
                    .collect(),
                resolved_path: None,
                fun_decl_id: None,
                generic_rust_args: Vec::new(),
                specialization: crate::parse::GraphSpecialization::Regular,
                is_closure_body: false,
            },
            args: crate::model::call_args(vec![arg_ref]),
            result_ty: ValueType::Ref(None),
        },
    });
    let arg_in = Variable::new();
    graph.block_mut(bp).inputargs = vec![arg_in.clone()];
    graph.block_mut(b0).exits =
        vec![Link::from_variables(&graph, vec![new_lower_hex], bp, None).with_prevblock(b0)];

    let args_arr = Variable::new();
    graph.block_mut(bp).operations.push(SpaceOperation {
        result: Some(args_arr.clone()),
        kind: OpKind::Call {
            target: CallTarget::synthetic_transparent_ctor("Array"),
            args: crate::model::call_args(vec![]),
            result_ty: ValueType::Ref(Some("Array".to_string())),
        },
    });
    graph.block_mut(bp).operations.push(SpaceOperation {
        result: None,
        kind: OpKind::FieldWrite {
            base: args_arr.clone(),
            field: FieldDescriptor::new("__pos_0", Some("Array".to_string())),
            value: LinkArg::Value(arg_in.clone()),
            ty: ValueType::Ref(None),
        },
    });
    let pieces_arr = Variable::new();
    graph.block_mut(bp).operations.push(SpaceOperation {
        result: Some(pieces_arr.clone()),
        kind: OpKind::Call {
            target: CallTarget::synthetic_transparent_ctor("Array"),
            args: crate::model::call_args(vec![]),
            result_ty: ValueType::Ref(Some("Array".to_string())),
        },
    });
    for (i, byte) in [2i64, b'0' as i64, b'x' as i64, 0xC0, 0].iter().enumerate() {
        let v = Variable::new();
        graph.block_mut(bp).operations.push(SpaceOperation {
            result: Some(v.clone()),
            kind: OpKind::ConstInt(*byte),
        });
        graph.block_mut(bp).operations.push(SpaceOperation {
            result: None,
            kind: OpKind::FieldWrite {
                base: pieces_arr.clone(),
                field: FieldDescriptor::new(format!("__pos_{i}"), Some("Array".to_string())),
                value: LinkArg::Value(v),
                ty: ValueType::Int,
            },
        });
    }
    let fmt_args = Variable::new();
    graph.block_mut(bp).operations.push(SpaceOperation {
        result: Some(fmt_args.clone()),
        kind: OpKind::Call {
            target: CallTarget::FunctionPath {
                segments: ["fmt", "Arguments", "new"]
                    .iter()
                    .map(|s| s.to_string())
                    .collect(),
                resolved_path: None,
                fun_decl_id: None,
                generic_rust_args: Vec::new(),
                specialization: crate::parse::GraphSpecialization::Regular,
                is_closure_body: false,
            },
            args: crate::model::call_args(vec![pieces_arr, args_arr]),
            result_ty: ValueType::Ref(None),
        },
    });
    let fmt_args_in = Variable::new();
    graph.block_mut(bf).inputargs = vec![fmt_args_in.clone()];
    graph.block_mut(bp).exits =
        vec![Link::from_variables(&graph, vec![fmt_args], bf, None).with_prevblock(bp)];

    let formatted = Variable::new();
    graph.block_mut(bf).operations.push(SpaceOperation {
        result: Some(formatted.clone()),
        kind: OpKind::Call {
            target: CallTarget::FunctionPath {
                segments: ["alloc", "fmt", "format"]
                    .iter()
                    .map(|s| s.to_string())
                    .collect(),
                resolved_path: None,
                fun_decl_id: None,
                generic_rust_args: Vec::new(),
                specialization: crate::parse::GraphSpecialization::Regular,
                is_closure_body: false,
            },
            args: crate::model::call_args(vec![fmt_args_in.clone()]),
            result_ty: ValueType::Ref(None),
        },
    });
    let ret = Variable::new();
    graph.block_mut(bret).inputargs = vec![ret];
    graph.block_mut(bf).exits =
        vec![Link::from_variables(&graph, vec![formatted.clone()], bret, None).with_prevblock(bf)];

    collapse_fmt_chains(&mut graph);

    let bf_block = graph.blocks.iter().find(|b| b.id == bf).unwrap();
    let r_uint = bf_block.operations.iter().find(|op| {
        matches!(
            &op.kind,
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } if segments.last().map(String::as_str) == Some("r_uint")
        )
    });
    let Some(r_uint_var) = r_uint.and_then(|op| op.result.clone()) else {
        panic!("i8 interpolant is r_uint-cast: {:?}", bf_block.operations);
    };
    let mask = bf_block
        .operations
        .iter()
        .find(|op| matches!(&op.kind, OpKind::ConstUInt(0xff)));
    let Some(mask_var) = mask.and_then(|op| op.result.clone()) else {
        panic!(
            "i8 width mask is ConstUInt(0xff): {:?}",
            bf_block.operations
        );
    };
    let and_op = bf_block.operations.iter().find(|op| {
        matches!(
            &op.kind,
            OpKind::BinOp {
                op,
                result_ty: ValueType::Unsigned,
                ..
            } if op == "and"
        )
    });
    let Some(OpKind::BinOp { lhs, rhs, .. }) = and_op.map(|op| &op.kind) else {
        panic!("i8 interpolant is and-masked: {:?}", bf_block.operations);
    };
    assert_eq!(lhs.id(), r_uint_var.id(), "and lhs is r_uint");
    assert_eq!(rhs.id(), mask_var.id(), "and rhs is 0xff");
    let and_var = and_op
        .and_then(|op| op.result.clone())
        .expect("and has a result");
    let mod_op = bf_block
        .operations
        .iter()
        .find(|op| matches!(&op.kind, OpKind::BinOp { op, .. } if op == "mod"));
    let Some(OpKind::BinOp { rhs, .. }) = mod_op.map(|op| &op.kind) else {
        panic!("hex placeholder is BinOp mod: {:?}", bf_block.operations);
    };
    assert_eq!(rhs.id(), and_var.id(), "mod rhs is the width-masked r_uint");
}

#[test]
fn collapse_fmt_chains_takes_tuple_ctor_type_as_integer_proof() {
    use super::{collapse_fmt_chains, fmt_path_ends_with};
    use crate::flowspace::model::Variable;
    use crate::model::{
        CallTarget, FieldDescriptor, FunctionGraph, Link, LinkArg, OpKind, SpaceOperation,
        ValueType,
    };

    // `format!("0x{:x}", flags: i64)` — interpolant is a block input
    // with no producer op (loop-carried phi). `Tuple<i64>` ctor is the
    // integer proof `fmt_value_is_integer_hex` cannot supply.
    let mut graph = FunctionGraph::new("fmt_hex_collapse_i64_phi");
    let b0 = graph.create_block();
    let bp = graph.create_block();
    let bf = graph.create_block();
    let bret = graph.create_block();

    let ctx = Variable::new();
    graph.block_mut(b0).inputargs = vec![ctx.clone()];
    let tuple = Variable::new();
    graph.block_mut(b0).operations.push(SpaceOperation {
        result: Some(tuple.clone()),
        kind: OpKind::Call {
            target: CallTarget::synthetic_transparent_ctor("Tuple<i64>"),
            args: crate::model::call_args(vec![]),
            result_ty: ValueType::Ref(Some("Tuple<i64>".to_string())),
        },
    });
    graph.block_mut(b0).operations.push(SpaceOperation {
        result: None,
        kind: OpKind::FieldWrite {
            base: tuple.clone(),
            field: FieldDescriptor::new("__pos_0", Some("Tuple<i64>".to_string())),
            value: LinkArg::Value(ctx.clone()),
            ty: ValueType::Int,
        },
    });
    let arg_ref = Variable::new();
    graph.block_mut(b0).operations.push(SpaceOperation {
        result: Some(arg_ref.clone()),
        kind: OpKind::FieldRead {
            base: tuple,
            field: FieldDescriptor::new("__pos_0", Some("Tuple<i64>".to_string())),
            ty: ValueType::Int,
            pure: false,
        },
    });
    let new_lower_hex = Variable::new();
    graph.block_mut(b0).operations.push(SpaceOperation {
        result: Some(new_lower_hex.clone()),
        kind: OpKind::Call {
            target: CallTarget::FunctionPath {
                segments: ["fmt", "rt", "Argument", "new_lower_hex"]
                    .iter()
                    .map(|s| s.to_string())
                    .collect(),
                resolved_path: None,
                fun_decl_id: None,
                generic_rust_args: Vec::new(),
                specialization: crate::parse::GraphSpecialization::Regular,
                is_closure_body: false,
            },
            args: crate::model::call_args(vec![arg_ref]),
            result_ty: ValueType::Ref(None),
        },
    });
    let arg_in = Variable::new();
    graph.block_mut(bp).inputargs = vec![arg_in.clone()];
    graph.block_mut(b0).exits =
        vec![Link::from_variables(&graph, vec![new_lower_hex], bp, None).with_prevblock(b0)];

    let args_arr = Variable::new();
    graph.block_mut(bp).operations.push(SpaceOperation {
        result: Some(args_arr.clone()),
        kind: OpKind::Call {
            target: CallTarget::synthetic_transparent_ctor("Array"),
            args: crate::model::call_args(vec![]),
            result_ty: ValueType::Ref(Some("Array".to_string())),
        },
    });
    graph.block_mut(bp).operations.push(SpaceOperation {
        result: None,
        kind: OpKind::FieldWrite {
            base: args_arr.clone(),
            field: FieldDescriptor::new("__pos_0", Some("Array".to_string())),
            value: LinkArg::Value(arg_in.clone()),
            ty: ValueType::Ref(None),
        },
    });
    let pieces_arr = Variable::new();
    graph.block_mut(bp).operations.push(SpaceOperation {
        result: Some(pieces_arr.clone()),
        kind: OpKind::Call {
            target: CallTarget::synthetic_transparent_ctor("Array"),
            args: crate::model::call_args(vec![]),
            result_ty: ValueType::Ref(Some("Array".to_string())),
        },
    });
    for (i, byte) in [2i64, b'0' as i64, b'x' as i64, 0xC0, 0].iter().enumerate() {
        let v = Variable::new();
        graph.block_mut(bp).operations.push(SpaceOperation {
            result: Some(v.clone()),
            kind: OpKind::ConstInt(*byte),
        });
        graph.block_mut(bp).operations.push(SpaceOperation {
            result: None,
            kind: OpKind::FieldWrite {
                base: pieces_arr.clone(),
                field: FieldDescriptor::new(format!("__pos_{i}"), Some("Array".to_string())),
                value: LinkArg::Value(v),
                ty: ValueType::Int,
            },
        });
    }
    let fmt_args = Variable::new();
    graph.block_mut(bp).operations.push(SpaceOperation {
        result: Some(fmt_args.clone()),
        kind: OpKind::Call {
            target: CallTarget::FunctionPath {
                segments: ["fmt", "Arguments", "new"]
                    .iter()
                    .map(|s| s.to_string())
                    .collect(),
                resolved_path: None,
                fun_decl_id: None,
                generic_rust_args: Vec::new(),
                specialization: crate::parse::GraphSpecialization::Regular,
                is_closure_body: false,
            },
            args: crate::model::call_args(vec![pieces_arr, args_arr]),
            result_ty: ValueType::Ref(None),
        },
    });
    let fmt_args_in = Variable::new();
    graph.block_mut(bf).inputargs = vec![fmt_args_in.clone()];
    graph.block_mut(bp).exits =
        vec![Link::from_variables(&graph, vec![fmt_args], bf, None).with_prevblock(bp)];

    let formatted = Variable::new();
    graph.block_mut(bf).operations.push(SpaceOperation {
        result: Some(formatted.clone()),
        kind: OpKind::Call {
            target: CallTarget::FunctionPath {
                segments: ["alloc", "fmt", "format"]
                    .iter()
                    .map(|s| s.to_string())
                    .collect(),
                resolved_path: None,
                fun_decl_id: None,
                generic_rust_args: Vec::new(),
                specialization: crate::parse::GraphSpecialization::Regular,
                is_closure_body: false,
            },
            args: crate::model::call_args(vec![fmt_args_in.clone()]),
            result_ty: ValueType::Ref(None),
        },
    });
    let ret = Variable::new();
    graph.block_mut(bret).inputargs = vec![ret];
    graph.block_mut(bf).exits =
        vec![Link::from_variables(&graph, vec![formatted.clone()], bret, None).with_prevblock(bf)];

    collapse_fmt_chains(&mut graph);

    let bf_block = graph.blocks.iter().find(|b| b.id == bf).unwrap();
    let kinds: Vec<&OpKind> = bf_block.operations.iter().map(|op| &op.kind).collect();
    assert!(
        kinds.iter().any(|kind| matches!(
            kind,
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } if segments.last().map(String::as_str) == Some("r_uint")
        )),
        "signed interpolant is r_uint-cast: {kinds:?}"
    );
    let mod_op = kinds
        .iter()
        .find(|kind| matches!(kind, OpKind::BinOp { op, .. } if op == "mod"));
    let Some(OpKind::BinOp { lhs, .. }) = mod_op else {
        panic!("hex placeholder is BinOp mod: {kinds:?}");
    };
    let lhs_op = bf_block
        .operations
        .iter()
        .find(|op| op.result.as_ref().map(|r| r.id()) == Some(lhs.id()));
    assert!(
        matches!(
            lhs_op.map(|op| &op.kind),
            Some(OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            }) if segments == &vec!["__str_const".to_string(), "%x".to_string()]
        ),
        "mod lhs is __str_const(\"%x\"): {lhs_op:?}"
    );
    assert!(
        !bf_block.operations.iter().any(|op| matches!(
            &op.kind,
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } if fmt_path_ends_with(segments, &["fmt", "format"])
        )),
        "alloc::fmt::format must be consumed"
    );
}

#[test]
fn collapse_fmt_chains_accepts_crate_stripped_string_root() {
    use super::collapse_fmt_chains;
    use crate::model::{CallTarget, OpKind};

    let (mut graph, b0, bp, bf, ctx, arg_in, fmt_args_in, formatted) =
        single_arg_display_fmt_fixture(Some("string::String"));
    collapse_fmt_chains(&mut graph);

    let bf_block = graph.blocks.iter().find(|b| b.id == bf).unwrap();
    assert_eq!(
        bf_block.operations.len(),
        3,
        "crate-stripped string::String interpolant must collapse format!; graph={}",
        graph.dump()
    );
    match &bf_block.operations[0].kind {
        OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            ..
        } => {
            assert_eq!(segments, &vec!["__str_const".to_string(), "hi".to_string()]);
        }
        other => panic!("Bf op[0] not a __str_const: {other:?}"),
    }
    match &bf_block.operations[1].kind {
        OpKind::UnaryOp { op, operand, .. } => {
            assert_eq!(op, "str");
            assert_eq!(operand.id(), fmt_args_in.id());
        }
        other => panic!("Bf op[1] not a str UnaryOp: {other:?}"),
    }
    match &bf_block.operations[2].kind {
        OpKind::BinOp { op, .. } => assert_eq!(op, "add"),
        other => panic!("Bf op[2] not an add BinOp: {other:?}"),
    }
    assert_eq!(
        bf_block.operations[2].result.as_ref().unwrap().id(),
        formatted.id()
    );
    let b0_block = graph.blocks.iter().find(|b| b.id == b0).unwrap();
    assert!(
        b0_block
            .operations
            .iter()
            .all(|op| matches!(&op.kind, OpKind::Input { .. })),
        "B0 chain ops not deleted; ops={:?}",
        b0_block.operations
    );
    let bp_block = graph.blocks.iter().find(|b| b.id == bp).unwrap();
    assert!(bp_block.operations.is_empty(), "Bp chain ops not deleted");
    let b0_exit = &b0_block.exits[0];
    assert_eq!(b0_exit.args[0].as_variable().unwrap().id(), ctx.id());
    let bp_exit = &bp_block.exits[0];
    assert_eq!(bp_exit.args[0].as_variable().unwrap().id(), arg_in.id());
}

#[test]
fn wtf8_from_str_trait_impl_is_string_identity() {
    assert!(super::wtf8_string_identity_segments(&[
        "Wtf8Buf".to_string(),
        "<impl core::convert::From<rustpython_wtf8::Wtf8Buf,&str>>".to_string(),
        "from".to_string(),
    ]));
    assert!(super::wtf8_string_identity_segments(&[
        "rustpython_wtf8".to_string(),
        "Wtf8Buf".to_string(),
        "<impl core::convert::From<rustpython_wtf8::Wtf8Buf,&str>>".to_string(),
        "from".to_string(),
    ]));
    assert!(super::wtf8_string_identity_segments(&[
        "Wtf8Buf".to_string(),
        "from_string".to_string(),
    ]));
    assert!(super::wtf8_string_identity_segments(&[
        "Wtf8".to_string(),
        "new".to_string(),
    ]));
    assert!(!super::wtf8_string_identity_segments(&[
        "Wtf8Buf".to_string(),
        "<impl core::convert::From<rustpython_wtf8::Wtf8Buf,i32>>".to_string(),
        "from".to_string(),
    ]));
    assert!(
        !super::wtf8_string_identity_segments(&[
            "other".to_string(),
            "Wtf8".to_string(),
            "new".to_string(),
        ]),
        "an unrelated Wtf8::new is not the rustpython_wtf8 identity wrap"
    );
    assert!(!super::wtf8_string_identity_segments(&[
        "other".to_string(),
        "Wtf8Buf".to_string(),
        "from_string".to_string(),
    ]));
}

#[test]
fn class_identity_spelling_of_string_family_and_object_roots() {
    let empty = std::collections::HashSet::new();
    assert_eq!(
        super::class_identity_spelling("pyre_object::pyobject::PyObject", &empty),
        super::W_ROOT_CLASS_ROOT
    );
    assert_eq!(
        super::class_identity_spelling("pyre_object::unicodeobject::Utf8Str", &empty),
        "unicodeobject::Utf8Str"
    );
    assert_eq!(
        super::class_identity_spelling("pyre_object::unicodeobject::UnicodeValueStorage", &empty),
        "unicodeobject::UnicodeValueStorage"
    );
    assert_eq!(
        super::class_identity_spelling("pyre_object::bytesobject::BytesBlock", &empty),
        "bytesobject::BytesBlock"
    );
    assert_eq!(
        super::class_identity_spelling(
            "pyre_object::lowlevel_string::LowlevelStringHeader",
            &empty
        ),
        "lowlevel_string::LowlevelStringHeader"
    );
    assert_eq!(
        super::class_identity_spelling("pyre_object::dictmultiobject::BytesKey", &empty),
        "dictmultiobject::BytesKey"
    );
    assert_eq!(
        super::class_identity_spelling("pyre_object::celldict::StrKey", &empty),
        "celldict::StrKey"
    );
    assert_eq!(
        super::class_identity_spelling("rustpython_wtf8::Wtf8", &empty),
        "Wtf8"
    );
    assert_eq!(
        super::class_identity_spelling("rustpython_wtf8::Wtf8Buf", &empty),
        "Wtf8Buf"
    );
}

/// `ObjectKey` is `repr(transparent)` over the object pointer
/// (`rordereddict.py` `get_ll_dict` DICTKEY = OBJECTPTR). Harvest records
/// that inner; there is no class-root recast onto the wrapper.
#[test]
fn object_key_transparent_inner_field_is_the_pointer() {
    let raw_object = serde_json::json!({"RawPtr": [adt_node(0), "Mut"]});
    let llbc = llbc_with_types(
        "pyre_object",
        vec![
            type_decl_struct(0, &["pyre_object", "pyobject", "PyObject"], vec![]),
            interior_struct(
                1,
                &["pyre_object", "dictmultiobject", "ObjectKey"],
                &[("__pos_0", raw_object)],
                8,
                &[0],
                true,
            ),
        ],
        vec![],
    );
    let (_, _, fields, _, _, _, _, _) = super::derive_program_metadata(
        &llbc,
        &super::harvest_declared_gc_facts(&llbc).gc_struct_ids(),
        super::no_immutable_fields(),
        &std::collections::HashSet::new(),
        &[],
    );
    let inner = fields
        .transparent_inner_field("dictmultiobject::ObjectKey")
        .or_else(|| fields.transparent_inner_field("ObjectKey"))
        .expect("ObjectKey records its transparent inner");
    assert!(
        crate::front::typestr::peel_pointer_prefix(&inner)
            .is_some_and(|pointee| pointee.contains("PyObject")),
        "ObjectKey inner is the object pointer, got {inner}"
    );
}

#[test]
fn str_family_class_roots_reject_lookalikes() {
    for root in super::STR_FAMILY_CLASS_ROOTS {
        assert!(
            super::is_str_family_class_root(root),
            "{root} is a declared string-family class root"
        );
    }
    assert!(super::is_str_family_class_root("string::String"));
    assert!(super::is_str_family_class_root("str"));
    assert!(super::is_str_family_class_root("path::PathBuf"));
    assert!(super::is_str_family_class_root("ffi::OsString"));
    assert!(!super::is_str_family_class_root("other::PathBuf"));
    assert!(super::is_str_family_class_root(
        "pyre_object::unicodeobject::Utf8Str"
    ));
    assert!(super::is_str_family_class_root(
        "pyre_object::bytesobject::BytesBlock"
    ));
    assert!(!super::is_str_family_class_root("other::Utf8Str"));
    assert!(!super::is_str_family_class_root("other::Wtf8Buf"));
    assert!(!super::is_str_family_class_root("other::BytesBlock"));
    assert!(!super::is_str_family_class_root(
        "other::LowlevelStringHeader"
    ));
    assert!(!super::is_str_family_class_root(
        "lowlevel_string::LowlevelStringHeader"
    ));
    assert!(!super::is_str_length_field_class_root("other::Utf8Str"));
    assert!(super::is_str_length_field_class_root(
        "unicodeobject::Utf8Str"
    ));
    assert!(super::is_str_length_field_class_root(
        "lowlevel_string::LowlevelStringHeader"
    ));
    assert!(!super::is_str_oopspec_class_root("other::Utf8Str"));
    assert!(super::is_str_oopspec_class_root("unicodeobject::Utf8Str"));
    assert!(super::is_str_oopspec_class_root("bytesobject::BytesBlock"));
}

#[test]
fn collapse_fmt_chains_quotes_debug_of_str() {
    use super::collapse_fmt_chains;
    use crate::flowspace::model::Variable;
    use crate::model::{
        CallTarget, FieldDescriptor, FunctionGraph, Link, LinkArg, OpKind, SpaceOperation,
        ValueType,
    };

    // `format!("hi{:?}", name)` — Debug of a string-family value is
    // Display plus quotes (`Debug for str`).
    let mut graph = FunctionGraph::new("fmt_collapse_debug_str");
    let b0 = graph.create_block();
    let bp = graph.create_block();
    let bf = graph.create_block();
    let bret = graph.create_block();

    let ctx = Variable::new();
    graph.block_mut(b0).inputargs = vec![ctx.clone()];
    graph.block_mut(b0).operations.push(SpaceOperation {
        result: Some(ctx.clone()),
        kind: OpKind::Input {
            name: "ctx".into(),
            ty: ValueType::Str,
            class_root: None,
            param: None,
        },
    });
    let tuple = Variable::new();
    graph.block_mut(b0).operations.push(SpaceOperation {
        result: Some(tuple.clone()),
        kind: OpKind::Call {
            target: CallTarget::synthetic_transparent_ctor("Tuple"),
            args: crate::model::call_args(vec![]),
            result_ty: ValueType::Ref(Some("Tuple".to_string())),
        },
    });
    graph.block_mut(b0).operations.push(SpaceOperation {
        result: None,
        kind: OpKind::FieldWrite {
            base: tuple.clone(),
            field: FieldDescriptor::new("__pos_0", Some("Tuple".to_string())),
            value: LinkArg::Value(ctx.clone()),
            ty: ValueType::Ref(None),
        },
    });
    let arg_ref = Variable::new();
    graph.block_mut(b0).operations.push(SpaceOperation {
        result: Some(arg_ref.clone()),
        kind: OpKind::FieldRead {
            base: tuple,
            field: FieldDescriptor::new("__pos_0", Some("Tuple".to_string())),
            ty: ValueType::Ref(None),
            pure: false,
        },
    });
    let new_debug = Variable::new();
    graph.block_mut(b0).operations.push(SpaceOperation {
        result: Some(new_debug.clone()),
        kind: OpKind::Call {
            target: CallTarget::FunctionPath {
                segments: ["fmt", "rt", "Argument", "new_debug"]
                    .iter()
                    .map(|s| s.to_string())
                    .collect(),
                resolved_path: None,
                fun_decl_id: None,
                generic_rust_args: Vec::new(),
                specialization: crate::parse::GraphSpecialization::Regular,
                is_closure_body: false,
            },
            args: crate::model::call_args(vec![arg_ref]),
            result_ty: ValueType::Ref(None),
        },
    });
    let arg_in = Variable::new();
    graph.block_mut(bp).inputargs = vec![arg_in.clone()];
    graph.block_mut(b0).exits =
        vec![Link::from_variables(&graph, vec![new_debug], bp, None).with_prevblock(b0)];

    let args_arr = Variable::new();
    graph.block_mut(bp).operations.push(SpaceOperation {
        result: Some(args_arr.clone()),
        kind: OpKind::Call {
            target: CallTarget::synthetic_transparent_ctor("Array"),
            args: crate::model::call_args(vec![]),
            result_ty: ValueType::Ref(Some("Array".to_string())),
        },
    });
    graph.block_mut(bp).operations.push(SpaceOperation {
        result: None,
        kind: OpKind::FieldWrite {
            base: args_arr.clone(),
            field: FieldDescriptor::new("__pos_0", Some("Array".to_string())),
            value: LinkArg::Value(arg_in.clone()),
            ty: ValueType::Ref(None),
        },
    });
    let pieces_arr = Variable::new();
    graph.block_mut(bp).operations.push(SpaceOperation {
        result: Some(pieces_arr.clone()),
        kind: OpKind::Call {
            target: CallTarget::synthetic_transparent_ctor("Array"),
            args: crate::model::call_args(vec![]),
            result_ty: ValueType::Ref(Some("Array".to_string())),
        },
    });
    for (i, byte) in [2i64, 104, 105, 0xC0, 0].iter().enumerate() {
        let v = Variable::new();
        graph.block_mut(bp).operations.push(SpaceOperation {
            result: Some(v.clone()),
            kind: OpKind::ConstInt(*byte),
        });
        graph.block_mut(bp).operations.push(SpaceOperation {
            result: None,
            kind: OpKind::FieldWrite {
                base: pieces_arr.clone(),
                field: FieldDescriptor::new(format!("__pos_{i}"), Some("Array".to_string())),
                value: LinkArg::Value(v),
                ty: ValueType::Int,
            },
        });
    }
    let fmt_args = Variable::new();
    graph.block_mut(bp).operations.push(SpaceOperation {
        result: Some(fmt_args.clone()),
        kind: OpKind::Call {
            target: CallTarget::FunctionPath {
                segments: ["fmt", "Arguments", "new"]
                    .iter()
                    .map(|s| s.to_string())
                    .collect(),
                resolved_path: None,
                fun_decl_id: None,
                generic_rust_args: Vec::new(),
                specialization: crate::parse::GraphSpecialization::Regular,
                is_closure_body: false,
            },
            args: crate::model::call_args(vec![pieces_arr, args_arr]),
            result_ty: ValueType::Ref(None),
        },
    });
    let fmt_args_in = Variable::new();
    graph.block_mut(bf).inputargs = vec![fmt_args_in.clone()];
    graph.block_mut(bp).exits =
        vec![Link::from_variables(&graph, vec![fmt_args], bf, None).with_prevblock(bp)];

    let formatted = Variable::new();
    graph.block_mut(bf).operations.push(SpaceOperation {
        result: Some(formatted.clone()),
        kind: OpKind::Call {
            target: CallTarget::FunctionPath {
                segments: ["alloc", "fmt", "format"]
                    .iter()
                    .map(|s| s.to_string())
                    .collect(),
                resolved_path: None,
                fun_decl_id: None,
                generic_rust_args: Vec::new(),
                specialization: crate::parse::GraphSpecialization::Regular,
                is_closure_body: false,
            },
            args: crate::model::call_args(vec![fmt_args_in.clone()]),
            result_ty: ValueType::Ref(None),
        },
    });
    let ret = Variable::new();
    graph.block_mut(bret).inputargs = vec![ret];
    graph.block_mut(bf).exits =
        vec![Link::from_variables(&graph, vec![formatted.clone()], bret, None).with_prevblock(bf)];

    collapse_fmt_chains(&mut graph);

    let bf_block = graph.blocks.iter().find(|b| b.id == bf).unwrap();
    assert_eq!(bf_block.operations.len(), 5);
    match &bf_block.operations[0].kind {
        OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            ..
        } => {
            assert_eq!(
                segments,
                &vec!["__str_const".to_string(), "hi\"".to_string()]
            );
        }
        other => panic!("Bf op[0] not a quoted prefix __str_const: {other:?}"),
    }
    match &bf_block.operations[1].kind {
        OpKind::UnaryOp { op, .. } => assert_eq!(op, "str"),
        other => panic!("Bf op[1] not a str UnaryOp: {other:?}"),
    }
    match &bf_block.operations[2].kind {
        OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            ..
        } => {
            assert_eq!(segments, &vec!["__str_const".to_string(), "\"".to_string()]);
        }
        other => panic!("Bf op[2] not a quote __str_const: {other:?}"),
    }
    match &bf_block.operations[3].kind {
        OpKind::BinOp { op, .. } => assert_eq!(op, "add"),
        other => panic!("Bf op[3] not an add BinOp: {other:?}"),
    }
    match &bf_block.operations[4].kind {
        OpKind::BinOp { op, .. } => assert_eq!(op, "add"),
        other => panic!("Bf op[4] not an add BinOp: {other:?}"),
    }
    assert_eq!(
        bf_block.operations[4].result.as_ref().unwrap().id(),
        formatted.id()
    );
}

/// The rewrite is fail-safe: a site whose recorded format-result var has
/// no producer op (a stale / mismatched site) leaves the graph untouched.
#[test]
fn rewrite_debug_enum_fmt_site_declines_when_result_has_no_producer() {
    use super::{DebugEnumFmtCollapse, rewrite_debug_enum_fmt_site};
    use crate::flowspace::model::Variable;
    use crate::model::FunctionGraph;

    let mut graph = FunctionGraph::new("debug_enum_fmt_decline");
    let bf = graph.startblock;
    let func = graph
        .push_op_var(bf, crate::model::OpKind::ConstInt(0), true)
        .unwrap();
    graph.set_return(bf, None);
    let ops_before = graph.blocks[bf.0].operations.len();

    let site = DebugEnumFmtCollapse {
        // A var never produced by any op — no format block to split.
        format_result: Variable::new(),
        enum_value: func,
        pieces: vec!["a".to_string(), "b".to_string()],
        by_discr: vec![(0, "Invalid".to_string())],
        link_rewrites: Vec::new(),
        dead_results: Vec::new(),
        dead_bases: Vec::new(),
    };
    assert!(!rewrite_debug_enum_fmt_site(&mut graph, &site));
    assert_eq!(
        graph.blocks[bf.0].operations.len(),
        ops_before,
        "graph left untouched on decline"
    );
}

#[test]
fn collapse_fmt_chains_multi_expands_two_arg_chain() {
    use super::{collapse_fmt_chains_multi, fmt_path_ends_with, is_arguments_new_path};
    use crate::flowspace::model::Variable;
    use crate::model::{
        CallTarget, FieldDescriptor, FunctionGraph, Link, LinkArg, OpKind, SpaceOperation,
        ValueType,
    };

    // Reconstruct the `f(format!("a{}b{}c", x, y))` shape charon lowers:
    // B0 builds the 2-field arg Tuple + `new_display(&x)`, B1 reads the
    // 2nd field off a *threaded copy* of the tuple ref + `new_display(&y)`
    // (exercising the cross-block `unwrap_fmt_arg_tuple_ref` match), Bp
    // builds the args/pieces arrays + `Arguments::new`, Bf calls
    // `alloc::fmt::format`.
    let mut graph = FunctionGraph::new("fmt_collapse_multi");
    let b0 = graph.create_block();
    let b1 = graph.create_block();
    let bp = graph.create_block();
    let bf = graph.create_block();
    let bret = graph.create_block();

    let fpath = |segs: &[&str]| CallTarget::FunctionPath {
        segments: segs.iter().map(|s| s.to_string()).collect(),
        resolved_path: None,
        fun_decl_id: None,
        generic_rust_args: Vec::new(),
        specialization: crate::parse::GraphSpecialization::Regular,
        is_closure_body: false,
    };

    // ── B0: Tuple{x, y} + FieldRead __pos_0 + new_display(&x) ──
    let x = Variable::new();
    let y = Variable::new();
    graph.block_mut(b0).inputargs = vec![x.clone(), y.clone()];
    let tuple = Variable::new();
    graph.block_mut(b0).operations.push(SpaceOperation {
        result: Some(tuple.clone()),
        kind: OpKind::Call {
            target: CallTarget::synthetic_transparent_ctor("Tuple"),
            args: crate::model::call_args(vec![]),
            result_ty: ValueType::Ref(Some("Tuple".to_string())),
        },
    });
    for (i, v) in [&x, &y].iter().enumerate() {
        graph.block_mut(b0).operations.push(SpaceOperation {
            result: None,
            kind: OpKind::FieldWrite {
                base: tuple.clone(),
                field: FieldDescriptor::new(format!("__pos_{i}"), Some("Tuple".to_string())),
                value: LinkArg::Value((*v).clone()),
                ty: ValueType::Ref(None),
            },
        });
    }
    let ar0 = Variable::new();
    graph.block_mut(b0).operations.push(SpaceOperation {
        result: Some(ar0.clone()),
        kind: OpKind::FieldRead {
            base: tuple.clone(),
            field: FieldDescriptor::new("__pos_0", Some("Tuple".to_string())),
            ty: ValueType::Ref(None),
            pure: false,
        },
    });
    let nd0 = Variable::new();
    graph.block_mut(b0).operations.push(SpaceOperation {
        result: Some(nd0.clone()),
        kind: OpKind::Call {
            target: fpath(&["fmt", "rt", "Argument", "new_display"]),
            args: crate::model::call_args(vec![ar0.clone()]),
            result_ty: ValueType::Ref(None),
        },
    });
    // B0 → B1 forwards the tuple ref and the first new_display.
    let tuple_in = Variable::new();
    let nd0_in = Variable::new();
    graph.block_mut(b1).inputargs = vec![tuple_in.clone(), nd0_in.clone()];
    graph.block_mut(b0).exits =
        vec![Link::from_variables(&graph, vec![tuple.clone(), nd0], b1, None).with_prevblock(b0)];

    // ── B1: FieldRead __pos_1 (off the threaded tuple copy) + new_display(&y) ──
    let ar1 = Variable::new();
    graph.block_mut(b1).operations.push(SpaceOperation {
        result: Some(ar1.clone()),
        kind: OpKind::FieldRead {
            base: tuple_in.clone(),
            field: FieldDescriptor::new("__pos_1", Some("Tuple".to_string())),
            ty: ValueType::Ref(None),
            pure: false,
        },
    });
    let nd1 = Variable::new();
    graph.block_mut(b1).operations.push(SpaceOperation {
        result: Some(nd1.clone()),
        kind: OpKind::Call {
            target: fpath(&["fmt", "rt", "Argument", "new_display"]),
            args: crate::model::call_args(vec![ar1.clone()]),
            result_ty: ValueType::Ref(None),
        },
    });
    let nd0_p = Variable::new();
    let nd1_p = Variable::new();
    graph.block_mut(bp).inputargs = vec![nd0_p.clone(), nd1_p.clone()];
    graph.block_mut(b1).exits =
        vec![Link::from_variables(&graph, vec![nd0_in, nd1], bp, None).with_prevblock(b1)];

    // ── Bp: args array, pieces array, Arguments::new ──
    let args_arr = Variable::new();
    graph.block_mut(bp).operations.push(SpaceOperation {
        result: Some(args_arr.clone()),
        kind: OpKind::Call {
            target: CallTarget::synthetic_transparent_ctor("Array"),
            args: crate::model::call_args(vec![]),
            result_ty: ValueType::Ref(Some("Array".to_string())),
        },
    });
    for (i, v) in [&nd0_p, &nd1_p].iter().enumerate() {
        graph.block_mut(bp).operations.push(SpaceOperation {
            result: None,
            kind: OpKind::FieldWrite {
                base: args_arr.clone(),
                field: FieldDescriptor::new(format!("__pos_{i}"), Some("Array".to_string())),
                value: LinkArg::Value((*v).clone()),
                ty: ValueType::Ref(None),
            },
        });
    }
    let pieces_arr = Variable::new();
    graph.block_mut(bp).operations.push(SpaceOperation {
        result: Some(pieces_arr.clone()),
        kind: OpKind::Call {
            target: CallTarget::synthetic_transparent_ctor("Array"),
            args: crate::model::call_args(vec![]),
            result_ty: ValueType::Ref(Some("Array".to_string())),
        },
    });
    // Template for "a{}b{}c": 'a', ph, 'b', ph, 'c', term.
    for (i, byte) in [1i64, 97, 0xC0, 1, 98, 0xC0, 1, 99, 0].iter().enumerate() {
        let v = Variable::new();
        graph.block_mut(bp).operations.push(SpaceOperation {
            result: Some(v.clone()),
            kind: OpKind::ConstInt(*byte),
        });
        graph.block_mut(bp).operations.push(SpaceOperation {
            result: None,
            kind: OpKind::FieldWrite {
                base: pieces_arr.clone(),
                field: FieldDescriptor::new(format!("__pos_{i}"), Some("Array".to_string())),
                value: LinkArg::Value(v),
                ty: ValueType::Int,
            },
        });
    }
    let fmt_args = Variable::new();
    graph.block_mut(bp).operations.push(SpaceOperation {
        result: Some(fmt_args.clone()),
        kind: OpKind::Call {
            target: fpath(&["fmt", "Arguments", "new"]),
            args: crate::model::call_args(vec![pieces_arr, args_arr]),
            result_ty: ValueType::Ref(None),
        },
    });
    let fmt_args_in = Variable::new();
    graph.block_mut(bf).inputargs = vec![fmt_args_in.clone()];
    graph.block_mut(bp).exits =
        vec![Link::from_variables(&graph, vec![fmt_args.clone()], bf, None).with_prevblock(bp)];

    // ── Bf: alloc::fmt::format(args) → String ──
    let formatted = Variable::new();
    graph.block_mut(bf).operations.push(SpaceOperation {
        result: Some(formatted.clone()),
        kind: OpKind::Call {
            target: fpath(&["alloc", "fmt", "format"]),
            args: crate::model::call_args(vec![fmt_args_in.clone()]),
            result_ty: ValueType::Ref(None),
        },
    });
    let ret = Variable::new();
    graph.block_mut(bret).inputargs = vec![ret];
    graph.block_mut(bf).exits =
        vec![Link::from_variables(&graph, vec![formatted.clone()], bret, None).with_prevblock(bf)];

    collapse_fmt_chains_multi(&mut graph);

    // Both `new_display` ctors are rendered in place to `str`.
    let find_str = |bid| {
        graph
            .blocks
            .iter()
            .find(|b| b.id == bid)
            .unwrap()
            .operations
            .iter()
            .find_map(|op| match &op.kind {
                OpKind::UnaryOp { op: o, operand, .. } if o == "str" => Some(operand.id()),
                _ => None,
            })
    };
    // The argument-Tuple round-trip is eliminated: the local placeholder
    // reads its value `x` directly; the threaded placeholder reads the
    // rebound carrier (`tuple_in`, now forwarding `y`), not the Tuple
    // field.
    assert_eq!(find_str(b0), Some(x.id()), "B0 new_display→str(x)");
    assert_eq!(
        find_str(b1),
        Some(tuple_in.id()),
        "B1 new_display→str(rebound carrier)"
    );

    // No `fmt` externs survive anywhere in the graph.
    for b in &graph.blocks {
        for op in &b.operations {
            if let OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } = &op.kind
            {
                let bad = fmt_path_ends_with(segments, &["Argument", "new_display"])
                    || is_arguments_new_path(segments)
                    || fmt_path_ends_with(segments, &["fmt", "format"]);
                assert!(!bad, "residual fmt extern survived: {segments:?}");
            }
        }
    }

    // The Tuple ctor, its `__pos_N` writes, and the field read-backs are
    // all deleted — no StringRepr→PyObject-erased-field setattr survives.
    for b in &graph.blocks {
        for op in &b.operations {
            if let Some(r) = &op.result {
                assert_ne!(r.id(), tuple.id(), "Tuple ctor survived");
                assert_ne!(r.id(), ar0.id(), "__pos_0 FieldRead survived");
                assert_ne!(r.id(), ar1.id(), "__pos_1 FieldRead survived");
            }
            if let OpKind::FieldWrite { base, .. } = &op.kind {
                assert_ne!(base.id(), tuple.id(), "Tuple __pos_N FieldWrite survived");
            }
        }
    }
    // The B0→B1 link slot that forwarded the Tuple ref now forwards `y`.
    let b0_block = graph.blocks.iter().find(|b| b.id == b0).unwrap();
    assert_eq!(
        b0_block.exits[0].args[0].as_variable().map(|v| v.id()),
        Some(y.id()),
        "B0→B1 Tuple slot rebound to y"
    );

    // Bf's format result is `fmt_args_in`. The copy is not a new variable.
    let bf_block = graph.blocks.iter().find(|b| b.id == bf).unwrap();
    assert!(
        bf_block
            .operations
            .iter()
            .all(|op| { !matches!(&op.kind, OpKind::UnaryOp { op, .. } if op == "same_as") })
    );
    assert_eq!(
        bf_block.exits[0].args[0].as_variable().map(|v| v.id()),
        Some(fmt_args_in.id())
    );

    // Bp now folds the rendered values with the pieces (str_const + add)
    // and forwards the folded String where it forwarded `Arguments`.
    let bp_block = graph.blocks.iter().find(|b| b.id == bp).unwrap();
    let add_count = bp_block
        .operations
        .iter()
        .filter(|op| matches!(&op.kind, OpKind::BinOp { op, .. } if op == "add"))
        .count();
    assert!(
        add_count >= 2,
        "Bp must fold both rendered args, got {add_count} adds"
    );
    let bp_exit_val = bp_block.exits[0].args[0].as_variable().unwrap().id();
    assert_ne!(
        bp_exit_val,
        fmt_args.id(),
        "Bp must forward the folded String, not Arguments"
    );
}

#[test]
fn collapse_fmt_chains_multi_eliminates_cross_block_local_tuple() {
    use super::{collapse_fmt_chains_multi, fmt_path_ends_with, is_arguments_new_path};
    use crate::flowspace::model::Variable;
    use crate::model::{
        CallTarget, FieldDescriptor, FunctionGraph, Link, LinkArg, OpKind, SpaceOperation,
        ValueType,
    };

    // The `index_type_error` shape: `format!` splits the two placeholder
    // field reads across a straight-line block boundary, but B1 reads the
    // 2nd field off the *same* Tuple ref id (referenced cross-block by
    // dominance), not a threaded inputarg copy.  Both placeholders are
    // Local; the cross-block reader is admitted because B0 dominates B1
    // and every Tuple write lives in B0.
    let mut graph = FunctionGraph::new("fmt_collapse_cross_block_local");
    let b0 = graph.create_block();
    let b1 = graph.create_block();
    let bp = graph.create_block();
    let bf = graph.create_block();
    let bret = graph.create_block();
    // B0 is the entry so `block_dominates(b0, b1)` holds (b1 reachable
    // only through b0), mirroring the real `index_type_error` CFG.
    graph.startblock = b0;

    let fpath = |segs: &[&str]| CallTarget::FunctionPath {
        segments: segs.iter().map(|s| s.to_string()).collect(),
        resolved_path: None,
        fun_decl_id: None,
        generic_rust_args: Vec::new(),
        specialization: crate::parse::GraphSpecialization::Regular,
        is_closure_body: false,
    };

    // ── B0: Tuple{x, y} + both FieldWrites + FieldRead __pos_0 + new_display ──
    let x = Variable::new();
    let y = Variable::new();
    graph.block_mut(b0).inputargs = vec![x.clone(), y.clone()];
    let tuple = Variable::new();
    graph.block_mut(b0).operations.push(SpaceOperation {
        result: Some(tuple.clone()),
        kind: OpKind::Call {
            target: CallTarget::synthetic_transparent_ctor("Tuple"),
            args: crate::model::call_args(vec![]),
            result_ty: ValueType::Ref(Some("Tuple".to_string())),
        },
    });
    for (i, v) in [&x, &y].iter().enumerate() {
        graph.block_mut(b0).operations.push(SpaceOperation {
            result: None,
            kind: OpKind::FieldWrite {
                base: tuple.clone(),
                field: FieldDescriptor::new(format!("__pos_{i}"), Some("Tuple".to_string())),
                value: LinkArg::Value((*v).clone()),
                ty: ValueType::Ref(None),
            },
        });
    }
    let ar0 = Variable::new();
    graph.block_mut(b0).operations.push(SpaceOperation {
        result: Some(ar0.clone()),
        kind: OpKind::FieldRead {
            base: tuple.clone(),
            field: FieldDescriptor::new("__pos_0", Some("Tuple".to_string())),
            ty: ValueType::Ref(None),
            pure: false,
        },
    });
    let nd0 = Variable::new();
    graph.block_mut(b0).operations.push(SpaceOperation {
        result: Some(nd0.clone()),
        kind: OpKind::Call {
            target: fpath(&["fmt", "rt", "Argument", "new_display"]),
            args: crate::model::call_args(vec![ar0.clone()]),
            result_ty: ValueType::Ref(None),
        },
    });
    // B0 → B1 forwards only the first new_display; the Tuple ref is NOT a
    // link arg — B1 references it directly by id (dominance carry).
    let nd0_in = Variable::new();
    graph.block_mut(b1).inputargs = vec![nd0_in.clone()];
    graph.block_mut(b0).exits =
        vec![Link::from_variables(&graph, vec![nd0], b1, None).with_prevblock(b0)];

    // ── B1: FieldRead __pos_1 off the *same* tuple id + new_display(&y) ──
    let ar1 = Variable::new();
    graph.block_mut(b1).operations.push(SpaceOperation {
        result: Some(ar1.clone()),
        kind: OpKind::FieldRead {
            base: tuple.clone(),
            field: FieldDescriptor::new("__pos_1", Some("Tuple".to_string())),
            ty: ValueType::Ref(None),
            pure: false,
        },
    });
    let nd1 = Variable::new();
    graph.block_mut(b1).operations.push(SpaceOperation {
        result: Some(nd1.clone()),
        kind: OpKind::Call {
            target: fpath(&["fmt", "rt", "Argument", "new_display"]),
            args: crate::model::call_args(vec![ar1.clone()]),
            result_ty: ValueType::Ref(None),
        },
    });
    let nd0_p = Variable::new();
    let nd1_p = Variable::new();
    graph.block_mut(bp).inputargs = vec![nd0_p.clone(), nd1_p.clone()];
    graph.block_mut(b1).exits =
        vec![Link::from_variables(&graph, vec![nd0_in, nd1], bp, None).with_prevblock(b1)];

    // ── Bp: args array, pieces array, Arguments::new ──
    let args_arr = Variable::new();
    graph.block_mut(bp).operations.push(SpaceOperation {
        result: Some(args_arr.clone()),
        kind: OpKind::Call {
            target: CallTarget::synthetic_transparent_ctor("Array"),
            args: crate::model::call_args(vec![]),
            result_ty: ValueType::Ref(Some("Array".to_string())),
        },
    });
    for (i, v) in [&nd0_p, &nd1_p].iter().enumerate() {
        graph.block_mut(bp).operations.push(SpaceOperation {
            result: None,
            kind: OpKind::FieldWrite {
                base: args_arr.clone(),
                field: FieldDescriptor::new(format!("__pos_{i}"), Some("Array".to_string())),
                value: LinkArg::Value((*v).clone()),
                ty: ValueType::Ref(None),
            },
        });
    }
    let pieces_arr = Variable::new();
    graph.block_mut(bp).operations.push(SpaceOperation {
        result: Some(pieces_arr.clone()),
        kind: OpKind::Call {
            target: CallTarget::synthetic_transparent_ctor("Array"),
            args: crate::model::call_args(vec![]),
            result_ty: ValueType::Ref(Some("Array".to_string())),
        },
    });
    for (i, byte) in [1i64, 97, 0xC0, 1, 98, 0xC0, 1, 99, 0].iter().enumerate() {
        let v = Variable::new();
        graph.block_mut(bp).operations.push(SpaceOperation {
            result: Some(v.clone()),
            kind: OpKind::ConstInt(*byte),
        });
        graph.block_mut(bp).operations.push(SpaceOperation {
            result: None,
            kind: OpKind::FieldWrite {
                base: pieces_arr.clone(),
                field: FieldDescriptor::new(format!("__pos_{i}"), Some("Array".to_string())),
                value: LinkArg::Value(v),
                ty: ValueType::Int,
            },
        });
    }
    let fmt_args = Variable::new();
    graph.block_mut(bp).operations.push(SpaceOperation {
        result: Some(fmt_args.clone()),
        kind: OpKind::Call {
            target: fpath(&["fmt", "Arguments", "new"]),
            args: crate::model::call_args(vec![pieces_arr, args_arr]),
            result_ty: ValueType::Ref(None),
        },
    });
    let fmt_args_in = Variable::new();
    graph.block_mut(bf).inputargs = vec![fmt_args_in.clone()];
    graph.block_mut(bp).exits =
        vec![Link::from_variables(&graph, vec![fmt_args.clone()], bf, None).with_prevblock(bp)];

    // ── Bf: alloc::fmt::format(args) → String ──
    let formatted = Variable::new();
    graph.block_mut(bf).operations.push(SpaceOperation {
        result: Some(formatted.clone()),
        kind: OpKind::Call {
            target: fpath(&["alloc", "fmt", "format"]),
            args: crate::model::call_args(vec![fmt_args_in.clone()]),
            result_ty: ValueType::Ref(None),
        },
    });
    let ret = Variable::new();
    graph.block_mut(bret).inputargs = vec![ret];
    graph.block_mut(bf).exits =
        vec![Link::from_variables(&graph, vec![formatted.clone()], bret, None).with_prevblock(bf)];

    collapse_fmt_chains_multi(&mut graph);

    let find_str = |bid| {
        graph
            .blocks
            .iter()
            .find(|b| b.id == bid)
            .unwrap()
            .operations
            .iter()
            .find_map(|op| match &op.kind {
                OpKind::UnaryOp { op: o, operand, .. } if o == "str" => Some(operand.id()),
                _ => None,
            })
    };
    // Both placeholders are Local and read their values directly — the
    // cross-block reader in B1 reads `y`, not a Tuple field.
    assert_eq!(find_str(b0), Some(x.id()), "B0 new_display→str(x)");
    assert_eq!(
        find_str(b1),
        Some(y.id()),
        "B1 cross-block new_display→str(y)"
    );

    // No `fmt` externs survive.
    for b in &graph.blocks {
        for op in &b.operations {
            if let OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } = &op.kind
            {
                let bad = fmt_path_ends_with(segments, &["Argument", "new_display"])
                    || is_arguments_new_path(segments)
                    || fmt_path_ends_with(segments, &["fmt", "format"]);
                assert!(!bad, "residual fmt extern survived: {segments:?}");
            }
        }
    }

    // Tuple ctor, both writes, and both field read-backs are gone.
    for b in &graph.blocks {
        for op in &b.operations {
            if let Some(r) = &op.result {
                assert_ne!(r.id(), tuple.id(), "Tuple ctor survived");
                assert_ne!(r.id(), ar0.id(), "__pos_0 FieldRead survived");
                assert_ne!(r.id(), ar1.id(), "__pos_1 FieldRead survived");
            }
            if let OpKind::FieldWrite { base, .. } = &op.kind {
                assert_ne!(base.id(), tuple.id(), "Tuple __pos_N FieldWrite survived");
            }
        }
    }
}

#[test]
fn dict_strategy_ref_imp_layout_is_dyn_fat() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../target/llbc/pyre-object.ullbc"
    );
    let llbc = crate::test_support::load_ullbc(path);
    let (_, _, fields, _, _, attrs, _, _) = super::derive_program_metadata(
        llbc,
        &super::harvest_declared_gc_facts(llbc).gc_struct_ids(),
        super::no_immutable_fields(),
        &crate::front::llbc_hints::harvest_alloc_flavor_raw_from_llbcs(std::slice::from_ref(llbc)),
        &[],
    );
    let spelling = ["dictmultiobject::DictStrategyRef", "DictStrategyRef"]
        .iter()
        .find_map(|owner| fields.field_type(owner, "imp"))
        .expect("DictStrategyRef.imp layout row");
    assert!(
        crate::fat_ptr_layout::spelling_is_dyn_fat_ptr(spelling),
        "DictStrategyRef.imp must be two_word_fat_struct, got {spelling:?}"
    );
    let attr_rows = attrs
        .get("dictmultiobject::DictStrategyRef")
        .expect("DictStrategyRef FORCE attrs");
    assert!(
        attr_rows.iter().any(|(name, _)| name == "imp"),
        "FORCE attrs include imp: {attr_rows:?}"
    );
}

#[test]
fn cast_pointer_marker_carries_root_in_path_and_result_type() {
    use crate::model::{CallTarget, OpKind, ValueType};
    let arg = crate::flowspace::model::Variable::new();
    let op = cast_pointer_marker_op("W_CastTarget".to_string(), arg.clone());
    let OpKind::Call {
        target, result_ty, ..
    } = &op
    else {
        panic!("marker must be an OpKind::Call");
    };
    assert_eq!(target, &CallTarget::function_path(["__cast_pointer"]),);
    assert_eq!(crate::model::cast_pointer_root(&op), Some("W_CastTarget"));
    assert_eq!(result_ty, &ValueType::Ref(Some("W_CastTarget".to_string())));
}

/// The real `RangeBounds::contains` body is the caller of the two
/// comparisons (`start <= x && x < end` via `le`/`lt`). `int_between` is
/// not emitted: RPython only has that llop because source calls
/// `rarithmetic.int_between` (`rint.py`). Ignored by default (loads
/// the real LLBC); run with `cargo test -p majit-translate --lib
/// range_contains_real_body -- --ignored --nocapture`.
#[test]
#[ignore]
fn range_contains_real_body_carries_le_lt() {
    use crate::model::{CallTarget, OpKind};

    let path = crate::runtime_names::artifacts::INTERPRETER_ULLBC;
    let llbc = crate::test_support::load_ullbc(path);
    crate::test_support::with_lowering(llbc, |ctx| {
        let mut bounds_contains = None;
        let mut range_contains = None;
        for fd in llbc.iter_fun_decls() {
            if !fd.has_unstructured_body() {
                continue;
            }
            let p = fd.item_meta.name_path_str();
            if !p.ends_with("::contains") || !p.contains("ops::range") {
                continue;
            }
            if p.contains("RangeBounds") {
                bounds_contains = Some(fd);
            } else if p.contains("RangeInclusive") {
                continue;
            } else if p.contains("Range") {
                range_contains = Some(fd);
            }
        }
        let bounds_fd = bounds_contains.expect("RangeBounds::contains FunDecl with a body");
        let bounds_graph = super::lower_fun_decl(ctx, bounds_fd)
            .unwrap_or_else(|e| panic!("lower RangeBounds::contains: {e:?}"));

        let mut leaves: Vec<String> = Vec::new();
        let mut binops: Vec<String> = Vec::new();
        let mut int_between = 0usize;
        for op in bounds_graph.blocks.iter().flat_map(|b| b.operations.iter()) {
            match &op.kind {
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                } => {
                    if let Some(leaf) = segments.last() {
                        leaves.push(leaf.clone());
                    }
                }
                OpKind::Call {
                    target: CallTarget::Method { name, .. },
                    ..
                } => leaves.push(name.clone()),
                OpKind::BinOp { op, .. } => binops.push(op.clone()),
                OpKind::LoweredBlackholeOp { opname, .. } if opname == "int_between" => {
                    int_between += 1;
                }
                _ => {}
            }
        }
        eprintln!(
            "RangeBounds::contains path={} leaves={leaves:?} binops={binops:?} int_between={int_between}",
            bounds_fd.item_meta.name_path_str()
        );
        assert_eq!(int_between, 0, "body must not emit int_between");
        let has = |name: &str| leaves.iter().any(|l| l == name) || binops.iter().any(|b| b == name);
        assert!(has("start_bound"), "missing start_bound: {leaves:?}");
        assert!(has("end_bound"), "missing end_bound: {leaves:?}");
        assert!(has("le"), "missing le: leaves={leaves:?} binops={binops:?}");
        assert!(has("lt"), "missing lt: leaves={leaves:?} binops={binops:?}");

        if let Some(range_fd) = range_contains {
            let range_graph = super::lower_fun_decl(ctx, range_fd)
                .unwrap_or_else(|e| panic!("lower Range::contains: {e:?}"));
            let mut range_leaves: Vec<String> = Vec::new();
            let mut range_between = 0usize;
            for op in range_graph.blocks.iter().flat_map(|b| b.operations.iter()) {
                match &op.kind {
                    OpKind::Call {
                        target: CallTarget::FunctionPath { segments, .. },
                        ..
                    } => {
                        if let Some(leaf) = segments.last() {
                            range_leaves.push(leaf.clone());
                        }
                    }
                    OpKind::Call {
                        target: CallTarget::Method { name, .. },
                        ..
                    } => range_leaves.push(name.clone()),
                    OpKind::LoweredBlackholeOp { opname, .. } if opname == "int_between" => {
                        range_between += 1;
                    }
                    _ => {}
                }
            }
            eprintln!(
                "Range::contains path={} leaves={range_leaves:?} int_between={range_between}",
                range_fd.item_meta.name_path_str()
            );
            assert_eq!(range_between, 0);
        }
    });
}

#[test]
fn map_err_drop_detection_requires_resolved_trait_metadata() {
    use super::{Lowering, Unstructured};
    let span = serde_json::json!({"data": {
        "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
    }});
    let meta = |path: &[&str]| {
        serde_json::json!({
            "name": path.iter().map(|s| serde_json::json!({"Ident": [s, 0]})).collect::<Vec<_>>(),
            "span": span.clone(), "source_text": null,
            "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
            "is_local": true
        })
    };
    for (trait_name, dropless) in [(Some("Drop"), false), (None, false), (Some("Copy"), true)] {
        let traits = trait_name
            .map(|name| {
                vec![serde_json::json!({
                    "def_id": 0, "item_meta": meta(&["core", "ops", "drop", name])
                })]
            })
            .unwrap_or_default();
        let file = serde_json::json!({
            "charon_version": "0.1.201", "has_errors": false,
            "translated": {
                "crate_name": "fixture",
                "type_decls": [{"def_id": 0, "item_meta": meta(&["fixture", "Capture"]), "kind": {"Struct": []}}],
                "fun_decls": [], "global_decls": [], "trait_decls": traits,
                "trait_impls": [{"impl_trait": {"id": 0, "generics": {"types": [
                    {"Value": [1, {"Adt": {"id": 0, "generics": {"regions": [], "types": [], "const_generics": [], "trait_refs": []}}}]}
                ]}}}]
            }
        });
        let llbc = Llbc::from_slice(file.to_string().as_bytes()).unwrap();
        let body: Unstructured = serde_json::from_value(serde_json::json!({
            "locals": {"arg_count": 0, "locals": []}, "body": [], "span": span.clone()
        }))
        .unwrap();
        let dont_look_inside = std::collections::HashSet::new();
        let accum = super::AccumulatorFacts::build(&llbc, &body);
        let tombstoned_leaves = std::collections::HashSet::new();
        let gc_struct_ids_llbc = super::harvest_declared_gc_facts(&llbc).gc_struct_ids();
        let lowering = Lowering::new(
            &llbc,
            "fixture".into(),
            &body,
            crate::HostStaticAddrs::default(),
            &[],
            None,
            &dont_look_inside,
            crate::front::mir::empty_hint_set(),
            &tombstoned_leaves,
            &gc_struct_ids_llbc,
            super::no_immutable_fields(),
            &std::collections::HashSet::<String>::new(),
            &accum,
            &super::RootStackAnalyzer::new(&llbc, &super::RootStackState::new(&llbc)),
            false,
            false,
        )
        .unwrap();
        assert_eq!(
            lowering.type_decl_is_trivially_dropless(llbc.type_by_id(0).unwrap(), 0),
            dropless,
            "{trait_name:?}"
        );
        assert!(
            !super::super::desugar::enum_site::type_decl_has_explicit_drop(&llbc, 99),
            "an unrelated owner must not be rejected"
        );
    }
}

/// Empty-array Unsize and a STR-view `as_bytes` join a window local:
/// both data words are `CCHARP` (`cast_int_to_ptr` / GET_RAW_ADDRESS).
#[test]
fn window_join_empty_array_unsize_and_str_view_is_ccharp() {
    let shared = window_shared_slice();
    let str_ty = serde_json::json!({"Ref": ["Erased", {"Adt": {"builtin": "Str"}}, "Shared"]});
    let bool_ty = serde_json::json!({"Scalar": "Bool"});
    let usize_zero = serde_json::json!([
        {"Integer": {"Unsigned": ["Usize", "0"]}},
        {"Scalar": {"Integer": {"Unsigned": "Usize"}}}
    ]);
    let array_ty = serde_json::json!({"Array": [window_u8(), usize_zero, null]});
    let array_ref = serde_json::json!({"Ref": ["Erased", array_ty, "Shared"]});
    let usize_lit = serde_json::json!({
        "Const": [
            {"Integer": {"Unsigned": ["Usize", "0"]}},
            {"Scalar": {"Integer": {"Unsigned": "Usize"}}}
        ]
    });
    let (unwind, ret) = window_unwind_and_return_blocks();
    let as_bytes = window_opaque_fun(
        1,
        &["core", "str", "<Impl>", "as_bytes"],
        vec![str_ty.clone()],
        shared.clone(),
    );
    let caller = serde_json::json!({
        "def_id": 0,
        "item_meta": window_meta(&["pyre_object", "bytesobject", "w_bytes_empty"], true),
        "signature": {"is_unsafe": true, "inputs": [bool_ty, array_ref, str_ty], "output": shared},
        "body": {"Unstructured": {
            "span": window_span(),
            "locals": {"arg_count": 3, "locals": [
                window_local(0, &shared),
                window_local(1, &bool_ty),
                window_local(2, &array_ref),
                window_local(3, &str_ty)
            ]},
            "body": [
                {
                    "statements": [],
                    "kind": "Regular",
                    "terminator": {"span": window_span(), "kind": {"Switch": {
                        "discr": {"Read": window_place(serde_json::json!({"Local": 1}), &bool_ty)},
                        "targets": {"If": [2, 3]}
                    }}}
                },
                unwind,
                {
                    "statements": [{
                        "span": window_span(),
                        "kind": {"Assign": [
                            window_place(serde_json::json!({"Local": 0}), &shared),
                            {"UnaryOp": [
                                {"Cast": {"Unsize": [
                                    array_ref.clone(),
                                    shared.clone(),
                                    {"Length": usize_lit}
                                ]}},
                                {"Move": window_place(serde_json::json!({"Local": 2}), &array_ref)}
                            ]}
                        ]}
                    }],
                    "terminator": {"span": window_span(), "kind": {"Goto": {"target": 4}}}
                },
                {
                    "statements": [],
                    "kind": "Regular",
                    "terminator": {"span": window_span(), "kind": {"Call": {"call": {
                        "func": {"Regular": {
                            "kind": {"Fun": 1},
                            "generics": window_empty_generics()
                        }},
                        "args": [{"Read": window_place(serde_json::json!({"Local": 3}), &str_ty)}]}, "dest": window_place(serde_json::json!({"Local": 0}), &shared), "target": 4, "on_unwind": 1}}}
                },
                ret
            ]
        }}
    });
    let llbc = window_llbc(Vec::new(), vec![caller, as_bytes]);
    let graph = crate::test_support::lower_function(&llbc, "w_bytes_empty")
        .expect("lower empty-array unsize join STR view");
    let leafs = window_call_leafs(&graph);
    assert!(
        leafs.iter().any(|leaf| leaf == "cast_int_to_ptr"),
        "empty-array unsize data word is cast_int_to_ptr(CCHARP); leafs={leafs:?} graph={}",
        graph.dump()
    );
    assert!(
        leafs
            .iter()
            .any(|leaf| { leaf == crate::runtime_names::shims::GET_RAW_ADDRESS_OF_STRING }),
        "STR-view arm data word is GET_RAW_ADDRESS_OF_STRING; leafs={leafs:?} graph={}",
        graph.dump()
    );
}

/// Unsize of an `&[u8; 0]` *argument* keeps the source address:
/// `cast_ptr_to_int` of the live reference, like a non-empty array.
#[test]
fn empty_u8_array_argument_unsize_keeps_its_address() {
    let shared = window_shared_slice();
    let usize_zero = serde_json::json!([
        {"Integer": {"Unsigned": ["Usize", "0"]}},
        {"Scalar": {"Integer": {"Unsigned": "Usize"}}}
    ]);
    let array_ty = serde_json::json!({"Array": [window_u8(), usize_zero, null]});
    let array_ref = serde_json::json!({"Ref": ["Erased", array_ty, "Shared"]});
    let usize_lit = serde_json::json!({
        "Const": [
            {"Integer": {"Unsigned": ["Usize", "0"]}},
            {"Scalar": {"Integer": {"Unsigned": "Usize"}}}
        ]
    });
    let (unwind, ret) = window_unwind_and_return_blocks();
    let caller = serde_json::json!({
        "def_id": 0,
        "item_meta": window_meta(&["fixture", "empty_u8_array_argument_unsize"], true),
        "signature": {"is_unsafe": false, "inputs": [array_ref.clone()], "output": shared.clone()},
        "body": {"Unstructured": {
            "span": window_span(),
            "locals": {"arg_count": 1, "locals": [
                window_local(0, &shared),
                window_local(1, &array_ref)
            ]},
            "body": [
                {
                    "statements": [{
                        "span": window_span(),
                        "kind": {"Assign": [
                            window_place(serde_json::json!({"Local": 0}), &shared),
                            {"UnaryOp": [
                                {"Cast": {"Unsize": [
                                    array_ref.clone(),
                                    shared.clone(),
                                    {"Length": usize_lit}
                                ]}},
                                {"Move": window_place(serde_json::json!({"Local": 1}), &array_ref)}
                            ]}
                        ]}
                    }],
                    "kind": "Regular",
                    "terminator": {"span": window_span(), "kind": {"Goto": {"target": 2}}}
                },
                unwind,
                ret
            ]
        }}
    });
    let llbc = window_llbc(Vec::new(), vec![caller]);
    let graph = crate::test_support::lower_function(&llbc, "empty_u8_array_argument_unsize")
        .expect("lower [u8; 0] argument unsize to &[u8]");
    let leafs = window_call_leafs(&graph);
    assert!(
        leafs.iter().any(|leaf| leaf == "cast_ptr_to_int"),
        "empty [u8; 0] argument unsize keeps its address via cast_ptr_to_int; leafs={leafs:?} graph={}",
        graph.dump()
    );
    assert!(
        graph_ops(&graph).iter().any(|op| matches!(
            &op.kind,
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } if segments.last().map(String::as_str) == Some("cast_ptr_to_int")
        )),
        "empty [u8; 0] argument unsize keeps its address via cast_ptr_to_int; graph={}",
        graph.dump()
    );
}

/// Unsize of a fresh empty array aggregate `[]` must not emit
/// `cast_ptr_to_int`. `jtransform.py rewrite_op_cast_ptr_to_int` /
/// `NonNull::dangling`.
#[test]
fn empty_u8_array_aggregate_unsize_has_no_cast_ptr_to_int() {
    let shared = window_shared_slice();
    let usize_zero = serde_json::json!([
        {"Integer": {"Unsigned": ["Usize", "0"]}},
        {"Scalar": {"Integer": {"Unsigned": "Usize"}}}
    ]);
    let array_ty = serde_json::json!({"Array": [window_u8(), usize_zero, null]});
    let usize_lit = serde_json::json!({
        "Const": [
            {"Integer": {"Unsigned": ["Usize", "0"]}},
            {"Scalar": {"Integer": {"Unsigned": "Usize"}}}
        ]
    });
    let empty_array = serde_json::json!({
        "Aggregate": [{"Array": [window_u8(), usize_lit.clone()]}, []]
    });
    let (unwind, ret) = window_unwind_and_return_blocks();
    let caller = serde_json::json!({
        "def_id": 0,
        "item_meta": window_meta(&["fixture", "empty_u8_array_aggregate_unsize"], true),
        "signature": {"is_unsafe": false, "inputs": [], "output": shared.clone()},
        "body": {"Unstructured": {
            "span": window_span(),
            "locals": {"arg_count": 0, "locals": [
                window_local(0, &shared),
                window_local(1, &array_ty)
            ]},
            "body": [
                {
                    "statements": [
                        {
                            "span": window_span(),
                            "kind": {"Assign": [
                                window_place(serde_json::json!({"Local": 1}), &array_ty),
                                empty_array
                            ]}
                        },
                        {
                            "span": window_span(),
                            "kind": {"Assign": [
                                window_place(serde_json::json!({"Local": 0}), &shared),
                                {"UnaryOp": [
                                    {"Cast": {"Unsize": [
                                        array_ty.clone(),
                                        shared.clone(),
                                        {"Length": usize_lit}
                                    ]}},
                                    {"Move": window_place(serde_json::json!({"Local": 1}), &array_ty)}
                                ]}
                            ]}
                        }
                    ],
                    "kind": "Regular",
                    "terminator": {"span": window_span(), "kind": {"Goto": {"target": 2}}}
                },
                unwind,
                ret
            ]
        }}
    });
    let llbc = window_llbc(Vec::new(), vec![caller]);
    let graph = crate::test_support::lower_function(&llbc, "empty_u8_array_aggregate_unsize")
        .expect("lower empty [u8; 0] aggregate unsize to &[u8]");
    let leafs = window_call_leafs(&graph);
    assert!(
        !leafs.iter().any(|leaf| leaf == "cast_ptr_to_int"),
        "empty [u8; 0] aggregate unsize must not emit cast_ptr_to_int; leafs={leafs:?} graph={}",
        graph.dump()
    );
    assert!(
        !graph_ops(&graph).iter().any(|op| matches!(
            &op.kind,
            OpKind::UnaryOp { op, .. } if op == "cast_ptr_to_int"
        )),
        "empty [u8; 0] aggregate unsize must not emit cast_ptr_to_int unop; graph={}",
        graph.dump()
    );
}

/// Unsize of a constant `&[u8; 0]` reference keeps the source address:
/// `cast_ptr_to_int` of that reference, like a live argument.
#[test]
fn empty_u8_array_constant_reference_unsize_keeps_its_address() {
    let shared = window_shared_slice();
    let usize_zero = serde_json::json!([
        {"Integer": {"Unsigned": ["Usize", "0"]}},
        {"Scalar": {"Integer": {"Unsigned": "Usize"}}}
    ]);
    let array_ty = serde_json::json!({"Array": [window_u8(), usize_zero, null]});
    let array_ref = serde_json::json!({"Ref": ["Erased", array_ty, "Shared"]});
    let usize_lit = serde_json::json!({
        "Const": [
            {"Integer": {"Unsigned": ["Usize", "0"]}},
            {"Scalar": {"Integer": {"Unsigned": "Usize"}}}
        ]
    });
    let array_const = serde_json::json!({
        "Const": [
            {"Integer": {"Unsigned": ["Usize", "0"]}},
            array_ref.clone()
        ]
    });
    let (unwind, ret) = window_unwind_and_return_blocks();
    let caller = serde_json::json!({
        "def_id": 0,
        "item_meta": window_meta(&["fixture", "empty_u8_array_constant_reference_unsize"], true),
        "signature": {"is_unsafe": false, "inputs": [], "output": shared.clone()},
        "body": {"Unstructured": {
            "span": window_span(),
            "locals": {"arg_count": 0, "locals": [
                window_local(0, &shared),
                window_local(1, &array_ref)
            ]},
            "body": [
                {
                    "statements": [
                        {
                            "span": window_span(),
                            "kind": {"Assign": [
                                window_place(serde_json::json!({"Local": 1}), &array_ref),
                                {"Use": [array_const, "No"]}
                            ]}
                        },
                        {
                            "span": window_span(),
                            "kind": {"Assign": [
                                window_place(serde_json::json!({"Local": 0}), &shared),
                                {"UnaryOp": [
                                    {"Cast": {"Unsize": [
                                        array_ref.clone(),
                                        shared.clone(),
                                        {"Length": usize_lit}
                                    ]}},
                                    {"Move": window_place(serde_json::json!({"Local": 1}), &array_ref)}
                                ]}
                            ]}
                        }
                    ],
                    "kind": "Regular",
                    "terminator": {"span": window_span(), "kind": {"Goto": {"target": 2}}}
                },
                unwind,
                ret
            ]
        }}
    });
    let llbc = window_llbc(Vec::new(), vec![caller]);
    let graph =
        crate::test_support::lower_function(&llbc, "empty_u8_array_constant_reference_unsize")
            .expect("lower constant [u8; 0] reference unsize to &[u8]");
    let leafs = window_call_leafs(&graph);
    assert!(
        leafs.iter().any(|leaf| leaf == "cast_ptr_to_int"),
        "constant [u8; 0] reference unsize keeps its address via cast_ptr_to_int; leafs={leafs:?} graph={}",
        graph.dump()
    );
    assert!(
        graph_ops(&graph).iter().any(|op| matches!(
            &op.kind,
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } if segments.last().map(String::as_str) == Some("cast_ptr_to_int")
        )),
        "constant [u8; 0] reference unsize keeps its address via cast_ptr_to_int; graph={}",
        graph.dump()
    );
}

/// A shared `&[u8]` reborrow of `&Box<[u8]>` stays the list: `len` /
/// index are `__len` / `ArrayRead`, never the resizable-list raw ptr.
#[test]
fn list_view_box_u8_slice_len_index_stays_the_list() {
    use crate::model::{OpKind, VecFieldPart};

    let u8_ty = window_u8();
    let n = window_usize();
    let bool_ty = serde_json::json!({"Scalar": "Bool"});
    let shared = window_shared_slice();
    let box_ty = serde_json::json!({
        "Adt": {
            "id": 0,
            "builtin": "Box",
            "generics": {
                "regions": [],
                "types": [window_slice()],
                "const_generics": [],
                "trait_refs": []
            }
        }
    });
    let box_ref = serde_json::json!({"Ref": ["Erased", box_ty, "Shared"]});
    let (unwind, ret) = window_unwind_and_return_blocks();
    let deref = window_opaque_fun(
        1,
        &["core", "ops", "deref", "<Impl>", "deref"],
        vec![box_ref.clone()],
        shared.clone(),
    );
    let len = window_opaque_fun(
        2,
        &["core", "slice", "<Impl>", "len"],
        vec![shared.clone()],
        n.clone(),
    );
    let generic_slice = serde_json::json!({
        "Ref": ["Erased", {"Slice": [{"TypeVar": {"Bound": [0, 0]}}, null]}, "Shared"]
    });
    let index = window_opaque_fun(
        3,
        &["core", "slice", "index", "<Impl>", "index"],
        vec![generic_slice, n.clone()],
        u8_ty.clone(),
    );
    let caller = serde_json::json!({
        "def_id": 0,
        "item_meta": window_meta(&["fixture", "list_view_box_u8"], true),
        "signature": {"is_unsafe": false, "inputs": [box_ref, n], "output": bool_ty},
        "body": {"Unstructured": {
            "span": window_span(),
            "locals": {"arg_count": 2, "locals": [
                window_local(0, &bool_ty),
                window_local(1, &box_ref),
                window_local(2, &n),
                window_local(3, &shared),
                window_local(4, &n),
                window_local(5, &u8_ty)
            ]},
            "body": [
                {
                    "statements": [],
                    "kind": "Regular",
                    "terminator": {"span": window_span(), "kind": {"Call": {"call": {
                        "func": {"Regular": {
                            "kind": {"Fun": 1},
                            "generics": window_empty_generics()
                        }},
                        "args": [{"Read": window_place(serde_json::json!({"Local": 1}), &box_ref)}]}, "dest": window_place(serde_json::json!({"Local": 3}), &shared), "target": 2, "on_unwind": 1}}}
                },
                unwind,
                {
                    "statements": [],
                    "kind": "Regular",
                    "terminator": {"span": window_span(), "kind": {"Call": {"call": {
                        "func": {"Regular": {
                            "kind": {"Fun": 2},
                            "generics": window_empty_generics()
                        }},
                        "args": [{"Read": window_place(serde_json::json!({"Local": 3}), &shared)}]}, "dest": window_place(serde_json::json!({"Local": 4}), &n), "target": 3, "on_unwind": 1}}}
                },
                {
                    "statements": [],
                    "kind": "Regular",
                    "terminator": {"span": window_span(), "kind": {"Call": {"call": {
                        "func": {"Regular": {
                            "kind": {"Fun": 3},
                            "generics": window_empty_generics()
                        }},
                        "args": [
                            {"Read": window_place(serde_json::json!({"Local": 3}), &shared)},
                            {"Read": window_place(serde_json::json!({"Local": 2}), &n)}
                        ]}, "dest": window_place(serde_json::json!({"Local": 5}), &u8_ty), "target": 4, "on_unwind": 1}}}
                },
                {
                    "statements": [{
                        "span": window_span(),
                        "kind": {"Assign": [
                            window_place(serde_json::json!({"Local": 0}), &bool_ty),
                            {"BinaryOp": [
                                "Lt",
                                {"Read": window_place(serde_json::json!({"Local": 5}), &u8_ty)},
                                {"Read": window_place(serde_json::json!({"Local": 4}), &n)}
                            ]}
                        ]}
                    }],
                    "kind": "Regular",
                    "terminator": {"span": window_span(), "kind": "Return"}
                },
                ret
            ]
        }}
    });
    let llbc = window_llbc(Vec::new(), vec![caller, deref, len, index]);
    let graph = crate::test_support::lower_function(&llbc, "list_view_box_u8")
        .expect("lower &Box<[u8]> list-view len/index");
    let leafs = window_call_leafs(&graph);
    assert!(
        !leafs.iter().any(|leaf| {
            leaf == crate::runtime_names::shims::NONMOVING_RAW_PTR_FOR_RESIZABLE_LIST
                || leaf == "cast_int_to_ptr"
        }),
        "Box<[u8]> list view must not take a raw ptr; leafs={leafs:?} graph={}",
        graph.dump()
    );
    assert!(
        leafs.iter().any(|leaf| leaf == "__len"),
        "Box<[u8]> list view len is __len; leafs={leafs:?} graph={}",
        graph.dump()
    );
    let getitem = window_graph_ops(&graph).iter().any(|op| {
        matches!(&op.kind, OpKind::ArrayRead { .. })
            || matches!(
                &op.kind,
                OpKind::Call {
                    target: crate::model::CallTarget::FunctionPath { segments, .. },
                    ..
                } if segments.last().is_some_and(|leaf| {
                    leaf == "ll_getitem_nonneg" || leaf == "__getitem__"
                })
            )
    });
    assert!(
        getitem,
        "Box<[u8]> list view index is list getitem; leafs={leafs:?} graph={}",
        graph.dump()
    );

    // `fn f(s: &S) -> usize { s.kinds.len() }` with `S { kinds: Box<[u8]> }`.
    // The Box is a struct field read in `fat_box_vars`, so `<[T]>::len` is
    // FatLen of `kinds`, not a residual `__len`.
    let holder_adt = serde_json::json!({
        "Adt": {"id": 0, "builtin": null, "generics": window_empty_generics()}
    });
    let holder_ref = serde_json::json!({"Ref": ["Erased", holder_adt, "Shared"]});
    let field_box_ty = serde_json::json!({
        "Adt": {
            "id": 1,
            "builtin": "Box",
            "generics": {
                "regions": [],
                "types": [window_slice()],
                "const_generics": [],
                "trait_refs": []
            }
        }
    });
    let usize_ty = window_usize();
    let holder = serde_json::json!({
        "def_id": 0,
        "item_meta": window_meta(&["fixture", "S"], true),
        "kind": {"Struct": [{
            "name": "kinds",
            "ty": field_box_ty,
            "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true}
        }]}
    });
    let kinds_place = window_place(
        serde_json::json!({"Projection": [
            window_place(serde_json::json!({"Projection": [
                window_place(serde_json::json!({"Local": 1}), &holder_ref),
                "Deref"
            ]}), &holder_adt),
            {"Field": [null, 0]}
        ]}),
        &field_box_ty,
    );
    let field_len = window_opaque_fun(
        1,
        &["core", "slice", "<Impl>", "len"],
        vec![field_box_ty.clone()],
        usize_ty.clone(),
    );
    let (field_unwind, field_ret) = window_unwind_and_return_blocks();
    let field_caller = serde_json::json!({
        "def_id": 0,
        "item_meta": window_meta(&["fixture", "kinds_len"], true),
        "signature": {"is_unsafe": false, "inputs": [holder_ref], "output": usize_ty},
        "body": {"Unstructured": {
            "span": window_span(),
            "locals": {"arg_count": 1, "locals": [
                window_local(0, &usize_ty),
                window_local(1, &holder_ref),
                window_local(2, &field_box_ty)
            ]},
            "body": [
                {
                    "statements": [{
                        "span": window_span(),
                        "kind": {"Assign": [
                            window_place(serde_json::json!({"Local": 2}), &field_box_ty),
                            {"Use": [{"Read": kinds_place}, "No"]}
                        ]}
                    }],
                    "kind": "Regular",
                    "terminator": {"span": window_span(), "kind": {"Call": {"call": {
                        "func": {"Regular": {
                            "kind": {"Fun": 1},
                            "generics": window_empty_generics()
                        }},
                        "args": [{"Read": window_place(serde_json::json!({"Local": 2}), &field_box_ty)}]}, "dest": window_place(serde_json::json!({"Local": 0}), &usize_ty), "target": 2, "on_unwind": 1}}}
                },
                field_unwind,
                {
                    "statements": [],
                    "kind": "Regular",
                    "terminator": {"span": window_span(), "kind": "Return"}
                },
                field_ret
            ]
        }}
    });
    let field_llbc = window_llbc(vec![holder], vec![field_caller, field_len]);
    let field_graph =
        crate::test_support::lower_function(&field_llbc, "kinds_len").expect("lower S.kinds.len()");
    let field_ops = window_graph_ops(&field_graph);
    let field_leafs = window_call_leafs(&field_graph);
    let kinds_fat_len = field_ops.iter().any(|op| {
        matches!(
            &op.kind,
            OpKind::FieldRead { field, .. }
                if field.name == "kinds" && field.vec_part == Some(VecFieldPart::FatLen)
        )
    });
    assert!(
        kinds_fat_len,
        "Box<[u8]> field len is FatLen of kinds; leafs={field_leafs:?} graph={}",
        field_graph.dump()
    );
    assert!(
        !field_leafs.iter().any(|leaf| leaf == "__len"),
        "Box<[u8]> field len must not residualize __len; leafs={field_leafs:?} graph={}",
        field_graph.dump()
    );
}

/// A window local joined from a STR view and `from_raw_parts` of an
/// integer address has a CCHARP data word on both links.
#[test]
fn window_join_str_view_and_from_raw_parts_is_ccharp() {
    use crate::model::LinkArg;

    let shared = window_shared_slice();
    let str_ty = serde_json::json!({"Ref": ["Erased", {"Adt": {"builtin": "Str"}}, "Shared"]});
    let bool_ty = serde_json::json!({"Scalar": "Bool"});
    let n = window_usize();
    let (unwind, ret) = window_unwind_and_return_blocks();
    let as_bytes = window_opaque_fun(
        1,
        &["core", "str", "<Impl>", "as_bytes"],
        vec![str_ty.clone()],
        shared.clone(),
    );
    let from_raw = window_opaque_fun(
        2,
        &["core", "slice", "raw", "from_raw_parts"],
        vec![n.clone(), n.clone()],
        shared.clone(),
    );
    let caller = serde_json::json!({
        "def_id": 0,
        "item_meta": window_meta(&["fixture", "window_join_from_raw_parts"], true),
        "signature": {"is_unsafe": true, "inputs": [bool_ty, n, n, str_ty], "output": shared},
        "body": {"Unstructured": {
            "span": window_span(),
            "locals": {"arg_count": 4, "locals": [
                window_local(0, &shared),
                window_local(1, &bool_ty),
                window_local(2, &n),
                window_local(3, &n),
                window_local(4, &str_ty)
            ]},
            "body": [
                {
                    "statements": [],
                    "kind": "Regular",
                    "terminator": {"span": window_span(), "kind": {"Switch": {
                        "discr": {"Read": window_place(serde_json::json!({"Local": 1}), &bool_ty)},
                        "targets": {"If": [2, 3]}
                    }}}
                },
                unwind,
                {
                    "statements": [],
                    "kind": "Regular",
                    "terminator": {"span": window_span(), "kind": {"Call": {"call": {
                        "func": {"Regular": {
                            "kind": {"Fun": 2},
                            "generics": window_empty_generics()
                        }},
                        "args": [
                            {"Read": window_place(serde_json::json!({"Local": 2}), &n)},
                            {"Read": window_place(serde_json::json!({"Local": 3}), &n)}
                        ]}, "dest": window_place(serde_json::json!({"Local": 0}), &shared), "target": 4, "on_unwind": 1}}}
                },
                {
                    "statements": [],
                    "kind": "Regular",
                    "terminator": {"span": window_span(), "kind": {"Call": {"call": {
                        "func": {"Regular": {
                            "kind": {"Fun": 1},
                            "generics": window_empty_generics()
                        }},
                        "args": [{"Read": window_place(serde_json::json!({"Local": 4}), &str_ty)}]}, "dest": window_place(serde_json::json!({"Local": 0}), &shared), "target": 4, "on_unwind": 1}}}
                },
                ret
            ]
        }}
    });
    let llbc = window_llbc(Vec::new(), vec![caller, as_bytes, from_raw]);
    let graph = crate::test_support::lower_function(&llbc, "window_join_from_raw_parts")
        .expect("lower STR-view join from_raw_parts");
    let mut by_target: Vec<(crate::model::BlockId, Vec<&crate::model::Link>)> = Vec::new();
    for block in &graph.blocks {
        for link in &block.exits {
            if link.target == graph.returnblock || link.target == graph.exceptblock {
                continue;
            }
            if let Some((_, links)) = by_target.iter_mut().find(|(id, _)| *id == link.target) {
                links.push(link);
            } else {
                by_target.push((link.target, vec![link]));
            }
        }
    }
    let join_links = by_target
        .into_iter()
        .find(|(_, links)| links.len() == 2)
        .map(|(_, links)| links)
        .expect("window local has a two-predecessor join");
    for link in &join_links {
        let has_ccharp = link.args.iter().any(|arg| {
            LinkArg::as_variable(arg).is_some_and(|var| {
                var.concretetype()
                    .as_ref()
                    .is_some_and(super::lltype_is_ccharp)
            })
        });
        assert!(
            has_ccharp,
            "join link data word is CCHARP; args={:?} graph={}",
            link.args,
            graph.dump()
        );
    }
}

#[test]
fn unify_receiver_ty_bound_var_equals_actual_without_recursing() {
    // A bound TypeVar is compared with `actual` after
    // `strip_ty_indirections`. Recursing through subst on a
    // self-binding (`subst[0] = TypeVar(0)`) would loop.
    let llbc = empty_llbc();
    let tv0 = serde_json::json!({"TypeVar": {"Bound": [0, 0]}});
    let i64_ty = serde_json::json!({"Scalar": {"Integer": {"Signed": "I64"}}});
    let f64_ty = serde_json::json!({"Scalar": {"Float": "F64"}});
    let mut subst = vec![Some(tv0.clone())];
    let mut const_subst = Vec::new();
    assert!(!super::unify_receiver_ty(
        &tv0,
        &i64_ty,
        &mut subst,
        &mut const_subst,
        &llbc
    ));
    let mut subst = vec![Some(i64_ty.clone())];
    let mut const_subst = Vec::new();
    assert!(super::unify_receiver_ty(
        &tv0,
        &i64_ty,
        &mut subst,
        &mut const_subst,
        &llbc
    ));
    let mut subst = vec![Some(i64_ty.clone())];
    let mut const_subst = Vec::new();
    assert!(!super::unify_receiver_ty(
        &tv0,
        &f64_ty,
        &mut subst,
        &mut const_subst,
        &llbc
    ));
}

#[test]
fn unify_receiver_ty_distinguishes_adt_const_generics() {
    // `Buffer<4>` must not match `Buffer<8>`. Declaration parameters
    // bind by position (`FunctionDesc.cachedgraph`).
    let llbc = empty_llbc();
    let cg = |n: &str| {
        serde_json::json!([
            {"Integer": {"Unsigned": ["Usize", n]}},
            {"Scalar": {"Integer": {"Unsigned": "Usize"}}}
        ])
    };
    let buf = |n: &str| {
        serde_json::json!({
            "Adt": {
                "id": 0,
                "generics": {"types": [], "const_generics": [cg(n)]}
            }
        })
    };
    let buf_var = serde_json::json!({
        "Adt": {
            "id": 0,
            "generics": {"types": [], "const_generics": [{"Var": 0}]}
        }
    });
    let buf4 = buf("4");
    let buf8 = buf("8");
    let mut subst = Vec::new();
    let mut const_subst = Vec::new();
    assert!(super::unify_receiver_ty(
        &buf4,
        &buf4,
        &mut subst,
        &mut const_subst,
        &llbc
    ));
    let mut subst = Vec::new();
    let mut const_subst = Vec::new();
    assert!(!super::unify_receiver_ty(
        &buf4,
        &buf8,
        &mut subst,
        &mut const_subst,
        &llbc
    ));
    let mut subst = Vec::new();
    let mut const_subst = Vec::new();
    assert!(super::unify_receiver_ty(
        &buf_var,
        &buf4,
        &mut subst,
        &mut const_subst,
        &llbc
    ));
    let lens = majit_charon_reader::ImplGenericsLens {
        types_len: None,
        const_generics_len: Some(1),
        trait_refs: Some(serde_json::json!([])),
        trait_clauses: None,
    };
    let got = super::reconstructed_impl_generics(&subst, &const_subst, Some(&lens), &llbc)
        .expect("const N bound from Buffer<4>");
    assert_eq!(got["const_generics"], serde_json::json!([cg("4")]));
}

#[test]
fn reconstructed_impl_generics_binds_swapped_const_params() {
    // `impl<const N, const M> Trait for Pair<M, N>` with `Pair<2, 3>`
    // binds N=3, M=2 (`FunctionDesc.cachedgraph`).
    let llbc = empty_llbc();
    let cg = |n: &str| {
        serde_json::json!([
            {"Integer": {"Unsigned": ["Usize", n]}},
            {"Scalar": {"Integer": {"Unsigned": "Usize"}}}
        ])
    };
    let pair_pattern = serde_json::json!({
        "Adt": {
            "id": 0,
            "generics": {
                "types": [],
                "const_generics": [{"Var": 1}, {"Var": 0}]
            }
        }
    });
    let pair_actual = serde_json::json!({
        "Adt": {
            "id": 0,
            "generics": {
                "types": [],
                "const_generics": [cg("2"), cg("3")]
            }
        }
    });
    let mut subst = Vec::new();
    let mut const_subst = Vec::new();
    assert!(super::unify_receiver_ty(
        &pair_pattern,
        &pair_actual,
        &mut subst,
        &mut const_subst,
        &llbc
    ));
    let lens = majit_charon_reader::ImplGenericsLens {
        types_len: None,
        const_generics_len: Some(2),
        trait_refs: Some(serde_json::json!([])),
        trait_clauses: None,
    };
    let got = super::reconstructed_impl_generics(&subst, &const_subst, Some(&lens), &llbc)
        .expect("N and M bound");
    assert_eq!(got["const_generics"], serde_json::json!([cg("3"), cg("2")]));
    let mut subst = Vec::new();
    let mut const_subst = Vec::new();
    let pair_repeat = serde_json::json!({
        "Adt": {
            "id": 0,
            "generics": {
                "types": [],
                "const_generics": [{"Var": 0}, {"Var": 0}]
            }
        }
    });
    assert!(!super::unify_receiver_ty(
        &pair_repeat,
        &pair_actual,
        &mut subst,
        &mut const_subst,
        &llbc
    ));
}

/// Residual `w_module_dict_get_strategy` returns `*mut ModuleDictStrategy`.
/// Intern the Call dest so getattr `getitem_str` sees the classdef
/// (`celldict.py` `getdictvalue_no_unwrapping`).
#[test]
fn w_module_dict_get_strategy_call_result_is_interned() {
    use crate::model::{CallTarget, OpKind};

    let path = crate::runtime_names::artifacts::OBJECT_ULLBC;
    let llbc = crate::test_support::load_ullbc(path);
    let fd = llbc
        .iter_local_fns()
        .find(|fd| {
            fd.item_meta
                .name_path()
                .ends_with("::w_module_dict_getitem_str")
        })
        .expect("w_module_dict_getitem_str in pyre-object LLBC");
    crate::test_support::with_lowering(llbc, |context| {
        let graph = super::lower_fun_decl(context, fd).expect("lower w_module_dict_getitem_str");
        let ops = graph_ops(&graph);
        let dest = ops.iter().find_map(|op| {
            let OpKind::Call { target, .. } = &op.kind else {
                return None;
            };
            let is_get_strategy = match target {
                CallTarget::FunctionPath { segments, .. } => {
                    segments.last().map(String::as_str) == Some("w_module_dict_get_strategy")
                }
                CallTarget::Method { name, .. } => name == "w_module_dict_get_strategy",
                _ => false,
            };
            is_get_strategy.then(|| op.result.clone()).flatten()
        });
        let Some(dest) = dest else {
            panic!(
                "getitem_str must call get_strategy; ops={:?}",
                ops.iter()
                    .filter_map(|op| match &op.kind {
                        OpKind::Call { target, .. } => Some(target.clone()),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
            );
        };
        assert!(
            ops.iter().any(|op| {
                crate::model::cast_instance_of(&op.kind, &dest)
                    .is_some_and(|root| root.rsplit("::").next() == Some("ModuleDictStrategy"))
            }),
            "residual get_strategy dest intern's ModuleDictStrategy; graph={}",
            graph.dump()
        );
    });
}

/// Residual `Vec::from_raw_parts` in `rffi.mallocfn` (`rstr.mallocstr`)
/// dest intern's as the `Vec<u8>` list so setattr `__pos_0` of
/// `Result<Vec<u8>, MemoryError>::Ok` unions (`rlist.py`).
#[test]
fn mallocfn_from_raw_parts_dest_is_interned_as_list() {
    use crate::model::{CallTarget, OpKind};

    let path = crate::runtime_names::artifacts::MAJIT_RLIB_ULLBC;
    let llbc = crate::test_support::load_ullbc(path);
    let fd = llbc
        .iter_local_fns()
        .find(|fd| fd.item_meta.name_path().ends_with("::mallocfn"))
        .expect("mallocfn in majit-rlib LLBC");
    crate::test_support::with_lowering(llbc, |context| {
        let graph = super::lower_fun_decl(context, fd).expect("lower mallocfn");
        let ops = graph_ops(&graph);
        let dest = ops.iter().find_map(|op| {
            let OpKind::Call { target, args, .. } = &op.kind else {
                return None;
            };
            if args.len() != 3 {
                return None;
            }
            let is_from_raw_parts = match target {
                CallTarget::FunctionPath { segments, .. } => segments.last().is_some_and(|leaf| {
                    crate::front::clause_spec::template_callable_leaf(leaf) == "from_raw_parts"
                }),
                CallTarget::Method { name, .. } => {
                    crate::front::clause_spec::template_callable_leaf(name) == "from_raw_parts"
                }
                _ => false,
            };
            is_from_raw_parts.then(|| op.result.clone()).flatten()
        });
        let Some(dest) = dest else {
            panic!(
                "mallocfn must residual 3-arg from_raw_parts; ops={:?}",
                ops.iter()
                    .filter_map(|op| match &op.kind {
                        OpKind::Call { target, .. } => Some(target.clone()),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
            );
        };
        assert!(
            ops.iter().any(|op| {
                crate::model::cast_instance_of(&op.kind, &dest)
                    .is_some_and(majit_ir::descr::is_list_container_spelling)
            }),
            "residual from_raw_parts dest intern's as list; graph={}",
            graph.dump()
        );
    });
}

/// Production `w_module_dict_setitem_str_internal` names the inherent
/// `ModuleDictStrategy::setitem_str` FunDecl, not the trait trampoline.
#[test]
fn w_module_dict_setitem_str_internal_calls_inherent_setitem_str() {
    use crate::model::{CallTarget, OpKind};

    let path = crate::runtime_names::artifacts::OBJECT_ULLBC;
    let llbc = crate::test_support::load_ullbc(path);
    let fd = llbc
        .iter_local_fns()
        .find(|fd| {
            fd.item_meta
                .name_path_str()
                .ends_with("::w_module_dict_setitem_str_internal")
        })
        .expect("w_module_dict_setitem_str_internal in pyre-object LLBC");
    crate::test_support::with_lowering(llbc, |context| {
        let graph =
            super::lower_fun_decl(context, fd).expect("lower w_module_dict_setitem_str_internal");
        let collect_setitem_str = |graph: &crate::model::FunctionGraph| {
            let mut bindings = Vec::new();
            for op in graph_ops(graph) {
                let OpKind::Call { target, .. } = &op.kind else {
                    continue;
                };
                match target {
                    CallTarget::Method {
                        name,
                        resolved_path,
                        fun_decl_id,
                        ..
                    } if name == "setitem_str" => bindings.push((
                        fun_decl_id.as_ref().map(|decl| decl.id),
                        resolved_path
                            .as_ref()
                            .map(|p| p.segments.clone())
                            .unwrap_or_default(),
                    )),
                    CallTarget::FunctionPath {
                        segments,
                        resolved_path,
                        fun_decl_id,
                        ..
                    } if segments.last().map(String::as_str) == Some("setitem_str") => bindings
                        .push((
                            fun_decl_id.as_ref().map(|decl| decl.id),
                            resolved_path
                                .as_ref()
                                .map(|p| p.segments.clone())
                                .unwrap_or_else(|| segments.clone()),
                        )),
                    _ => {}
                }
            }
            bindings
        };
        let mut bindings = collect_setitem_str(&graph);
        // The module arm is a same-crate helper so the object-strategy arm
        // stays the only collecting path. Follow that helper when rustc
        // leaves it as a call.
        if bindings.is_empty() {
            let helper_id = graph_ops(&graph).iter().find_map(|op| match &op.kind {
                OpKind::Call {
                    target:
                        CallTarget::FunctionPath {
                            segments,
                            fun_decl_id,
                            ..
                        },
                    ..
                } if segments.last().map(String::as_str)
                    == Some("w_module_dict_setitem_str_module_strategy") =>
                {
                    fun_decl_id.as_ref().map(|decl| decl.id)
                }
                _ => None,
            });
            let helper_id = helper_id
                .expect("module-dict store must call setitem_str or the module-strategy helper");
            let helper = llbc
                .fn_by_id(helper_id)
                .expect("w_module_dict_setitem_str_module_strategy FunDecl");
            let helper_graph = super::lower_fun_decl(context, helper)
                .expect("lower w_module_dict_setitem_str_module_strategy");
            bindings = collect_setitem_str(&helper_graph);
        }
        assert!(
            !bindings.is_empty(),
            "module-dict store must call setitem_str; ops={:?}",
            graph_ops(&graph)
                .iter()
                .filter_map(|op| match &op.kind {
                    OpKind::Call { target, .. } => Some(target.clone()),
                    _ => None,
                })
                .collect::<Vec<_>>()
        );
        for (fun_decl_id, bound) in bindings {
            let id = fun_decl_id.expect("setitem_str call carries a FunDeclId");
            let callee = llbc.fn_by_id(id).expect("setitem_str FunDecl");
            assert_eq!(
                super::trait_impl_id_for_fundecl(callee),
                None,
                "module arm must name the inherent setitem_str, bound={bound:?} path={}",
                callee.item_meta.name_path_str()
            );
            assert_eq!(
                bound,
                super::harvest_path_for_fun_decl(llbc, callee).segments
            );
            assert!(
                !bound.iter().any(|s| s.starts_with("<impl ")),
                "inherent path must not be a trait-impl identity: {bound:?}"
            );
        }
    });
}

/// `celldict::<Impl>::getitem_str` getattr's `getdictvalue_no_unwrapping`
/// on `self`. The Input must name `ModuleDictStrategy` so
/// `derive_subject_inputcells` intern's a ClassDef.
#[test]
fn module_dict_strategy_getitem_str_self_names_class_root() {
    use crate::annotator::bookkeeper::Bookkeeper;
    use crate::annotator::model::SomeValue;
    use crate::model::OpKind;
    use std::rc::Rc;

    let path = crate::runtime_names::artifacts::OBJECT_ULLBC;
    let Some(llbc) = crate::test_support::load_ullbc_if_present(path) else {
        return;
    };
    let fds: Vec<_> = llbc
        .iter_local_fns()
        .filter(|fd| {
            let p = fd.item_meta.name_path();
            p.contains("celldict") && p.ends_with("getitem_str")
        })
        .collect();
    assert!(
        !fds.is_empty(),
        "celldict getitem_str FunDecls in pyre-object LLBC"
    );
    let context = super::LowerContext::new(&llbc);
    let registry = context.struct_field_registry();
    let keys: Vec<_> = registry
        .fields
        .keys()
        .filter(|k| k.contains("ModuleDict"))
        .cloned()
        .collect();
    eprintln!("ModuleDict registry keys={keys:?}");
    assert!(
        registry.struct_root_rows_known("celldict::ModuleDictStrategy")
            || keys.iter().any(|k| k.contains("ModuleDictStrategy")),
        "harvest must register ModuleDictStrategy, keys={keys:?}"
    );
    let bk = Rc::new(Bookkeeper::new());
    bk.set_struct_fields(Rc::new(registry));
    for fd in fds {
        let path = fd.item_meta.name_path();
        let graph =
            super::lower_fun_decl(&context, fd).unwrap_or_else(|err| panic!("lower {path}: {err}"));
        let inputs: Vec<_> = graph
            .blocks
            .iter()
            .find(|b| b.id == graph.startblock)
            .expect("startblock")
            .operations
            .iter()
            .filter_map(|op| match &op.kind {
                OpKind::Input {
                    name,
                    ty,
                    class_root,
                    ..
                } => Some((name.clone(), ty.clone(), class_root.clone())),
                _ => None,
            })
            .collect();
        eprintln!("getitem_str path={path} inputs={inputs:?}");
        let self_root = inputs.first().and_then(|(_, _, root)| root.as_deref());
        assert!(
            self_root.is_some_and(|root| root.contains("ModuleDictStrategy")),
            "self Input of {path} must name ModuleDictStrategy, got {inputs:?}"
        );
        let cells = crate::translator::rtyper::flowspace_adapter::derive_subject_inputcells(
            &graph,
            Some(&bk),
        )
        .unwrap_or_else(|err| panic!("derive {path}: {err}"));
        let SomeValue::Instance(inst) = &cells[0] else {
            panic!(
                "getitem_str self must seed SomeInstance, got {:?}",
                cells[0]
            );
        };
        assert!(
            inst.classdef.is_some(),
            "getitem_str self of {path} must intern ModuleDictStrategy, got {inst:?}"
        );
    }
}

/// `w_module_dict_get_strategy` returns `*mut ModuleDictStrategy`.
/// `bind_classed_ref_return_annotation` intern's that classdef so
/// `w_module_dict_getitem_str`'s `getattr("getitem_str")` resolves.
#[test]
fn w_module_dict_get_strategy_names_return_class_root() {
    let path = crate::runtime_names::artifacts::OBJECT_ULLBC;
    let Some(llbc) = crate::test_support::load_ullbc_if_present(path) else {
        return;
    };
    let fds: Vec<_> = llbc
        .iter_local_fns()
        .filter(|fd| {
            fd.item_meta
                .name_path()
                .ends_with("w_module_dict_get_strategy")
        })
        .collect();
    assert!(
        !fds.is_empty(),
        "w_module_dict_get_strategy FunDecl in pyre-object LLBC"
    );
    let context = super::LowerContext::new(&llbc);
    for fd in fds {
        let path = fd.item_meta.name_path();
        let graph =
            super::lower_fun_decl(&context, fd).unwrap_or_else(|err| panic!("lower {path}: {err}"));
        eprintln!(
            "get_strategy path={path} return_type={:?} return_class_root={:?} return_can_be_none={}",
            graph.return_type, graph.return_class_root, graph.return_can_be_none
        );
        assert!(
            graph
                .return_class_root
                .as_deref()
                .is_some_and(|root| root.contains("ModuleDictStrategy")),
            "get_strategy must advertise ModuleDictStrategy, got return_type={:?} return_class_root={:?}",
            graph.return_type,
            graph.return_class_root
        );
        assert!(
            graph.return_can_be_none,
            "get_strategy can return a null strategy"
        );
    }
}

/// `ExecutionContext::clone_for_thread` stores `root_stack_slot` with
/// `Cell::set`. That write is the field's `setfield`, not a residual
/// `set` graph shared with `Cell<bool>::set`.
#[test]
fn executioncontext_clone_for_thread_cell_set_is_field_write() {
    let path = crate::runtime_names::artifacts::INTERPRETER_ULLBC;
    let Some(llbc) = crate::test_support::load_ullbc_if_present(path) else {
        return;
    };
    let graph = crate::front::mir::lower_function(
        llbc,
        "pyre_interpreter::executioncontext::<Impl>::clone_for_thread",
    )
    .expect("lower ExecutionContext::clone_for_thread");
    let writes_slot = graph.blocks.iter().any(|block| {
        block.operations.iter().any(|op| {
            matches!(
                &op.kind,
                OpKind::FieldWrite { field, .. } if field.name == "root_stack_slot"
            )
        })
    });
    assert!(
        writes_slot,
        "clone_for_thread must setfield root_stack_slot, ops={:?}",
        graph_ops(&graph)
    );
    assert!(
        !calls_leaf(&graph, "set"),
        "clone_for_thread must not residualize Cell::set, ops={:?}",
        graph_call_leaves(&graph)
    );
}

/// `CellFamily::set_ever_mutated` writes `ever_mutated`, not the
/// `UnsafeCell` payload name `ever_mutated.value` (`fielddescrof`).
#[test]
fn cellfamily_set_ever_mutated_writes_the_cell_field() {
    let path = crate::runtime_names::artifacts::OBJECT_ULLBC;
    let Some(llbc) = crate::test_support::load_ullbc_if_present(path) else {
        return;
    };
    let graph = crate::front::mir::lower_function(
        llbc,
        "pyre_object::nestedscope::<Impl>::set_ever_mutated",
    )
    .expect("lower CellFamily::set_ever_mutated");
    let writes = graph.blocks.iter().any(|block| {
        block.operations.iter().any(|op| {
            matches!(
                &op.kind,
                OpKind::FieldWrite { field, .. } if field.name == "ever_mutated"
            )
        })
    });
    assert!(
        writes,
        "set_ever_mutated must setfield ever_mutated, ops={:?}",
        graph_ops(&graph)
    );
    let writes_inner = graph.blocks.iter().any(|block| {
        block.operations.iter().any(|op| {
            matches!(
                &op.kind,
                OpKind::FieldWrite { field, .. } if field.name.ends_with(".value")
            )
        })
    });
    assert!(
        !writes_inner,
        "Cell::set must not setfield *.value, ops={:?}",
        graph_ops(&graph)
    );
}

/// `descroperation::add` / `::sub` of two `PyObjectRef` is Python add
/// (`annotator/binaryop.py`), not `lltype.direct_ptradd`
/// (`rbuiltin.py` `rtype_direct_ptradd`). The callee is not the core
/// pointer method.
#[test]
fn binary_value_from_tag_inner_add_is_not_direct_ptradd() {
    let path = crate::runtime_names::artifacts::INTERPRETER_ULLBC;
    let Some(llbc) = crate::test_support::load_ullbc_if_present(path) else {
        return;
    };
    let graph = crate::front::mir::lower_function(
        llbc,
        "pyre_interpreter::opcode_ops::binary_value_from_tag_inner",
    )
    .expect("lower binary_value_from_tag_inner");
    let calls_descrop = |leaf: &str| {
        graph.blocks.iter().any(|block| {
            block.operations.iter().any(|op| match &op.kind {
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                } => {
                    segments.last().map(String::as_str) == Some(leaf)
                        && segments.iter().any(|seg| seg.as_str() == "descroperation")
                }
                _ => false,
            })
        })
    };
    assert!(
        calls_descrop("add") && calls_descrop("sub"),
        "add/sub arms must stay descroperation, ops={:?}",
        graph_call_leaves(&graph)
    );
    let has_direct_ptradd = graph.blocks.iter().any(|block| {
        block.operations.iter().any(|op| match &op.kind {
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } => segments.last().map(String::as_str) == Some("direct_ptradd"),
            _ => false,
        })
    });
    assert!(
        !has_direct_ptradd,
        "Python add must not lower as direct_ptradd, ops={:?}",
        graph_call_leaves(&graph)
    );
    crate::translator::rtyper::legacy_annotator::annotate(&graph);
}

/// `LiveIter::entry_at` is `entries_item_ptr(*self.entries).add(i)` then
/// `e.f_valid` / `&e.key` / `&e.value`. `ARRAY.OF` is a Struct
/// (`rptr.py` `pairtype(PtrRepr, IntegerRepr).rtype_getitem`), so the
/// add is `getitem` of the Entry ARRAY (an InteriorPtr) and field uses
/// are `getinteriorfield` (`InteriorPtrRepr.rtype_getattr`).
#[test]
fn liveiter_entry_at_lowers_ptr_add_as_interior_ptr() {
    let path = crate::runtime_names::artifacts::OBJECT_ULLBC;
    let Some(llbc) = crate::test_support::load_ullbc_if_present(path) else {
        return;
    };
    let fds: Vec<_> = llbc
        .iter_local_fns()
        .filter(|fd| {
            let p = fd.item_meta.name_path();
            p.contains("rordereddict") && p.contains("entry_at")
        })
        .collect();
    assert!(
        !fds.is_empty(),
        "rordereddict entry_at FunDecls in pyre-object LLBC"
    );
    let context = super::LowerContext::new(&llbc);
    let mut saw_f_valid = false;
    let mut saw_key = false;
    let mut saw_value = false;
    let mut saw_getitem = false;
    let mut reports = Vec::new();
    for fd in fds {
        let path = fd.item_meta.name_path();
        let graph =
            super::lower_fun_decl(&context, fd).unwrap_or_else(|err| panic!("lower {path}: {err}"));
        let ops: Vec<_> = graph.blocks.iter().flat_map(|b| &b.operations).collect();
        // `getitem(entries, i)` of the struct ARRAY: the annotator's
        // `SomeInteriorPtr` (`rtype_getitem` mallocs `{ptr, index}`).
        let has_interior_getitem = ops.iter().any(|op| match &op.kind {
            OpKind::ArrayRead {
                array_type_id: Some(id),
                ..
            } => id.contains("Entry"),
            _ => false,
        });
        // A body that only reads fields through the alias leaves the
        // getitem dead; the one returning `&Entry` keeps it.
        saw_getitem |= has_interior_getitem;
        assert!(
            !calls_leaf(&graph, "add"),
            "entry_at {path} must not residualize host add, ops={:?}",
            graph_call_leaves(&graph)
        );
        let interior_fields: Vec<&str> = ops
            .iter()
            .filter_map(|op| match &op.kind {
                OpKind::InteriorFieldRead { field, .. } => Some(field.name.as_str()),
                _ => None,
            })
            .collect();
        for name in ["f_valid", "key", "value"] {
            let ordinary = ops.iter().any(|op| match &op.kind {
                OpKind::FieldRead { field, .. } => field.name == name,
                _ => false,
            });
            assert!(
                !ordinary,
                "entry_at {path} {name} must be getinteriorfield, ops={ops:?}"
            );
        }
        saw_f_valid |= interior_fields.iter().any(|n| *n == "f_valid");
        saw_key |= interior_fields.iter().any(|n| *n == "key");
        saw_value |= interior_fields.iter().any(|n| *n == "value");
        reports.push(format!("{path} interior={interior_fields:?}"));
    }
    assert!(
        saw_f_valid && saw_key && saw_value,
        "LiveIter::entry_at must getinteriorfield f_valid/key/value; {reports:?}"
    );
    assert!(
        saw_getitem,
        "RDict::entry_at returns the Entry ARRAY getitem (InteriorPtr); {reports:?}"
    );
}

#[test]
fn spec_segments_adt_owned_trait_impl_keeps_identity_not_owner_leaf() {
    // rustc method-call: inherent `OwnerFlags::bits` owns owner-leaf;
    // `impl Flags for OwnerFlags` is the identity path even though
    // `Self` is an ADT (`CallControl.graphs_from`).
    let span = serde_json::json!({"data": {
        "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 10}
    }});
    let ident = |s: &str| serde_json::json!({"Ident": [s, 0]});
    let meta = |name: Vec<serde_json::Value>| {
        serde_json::json!({
            "name": name,
            "span": span.clone(),
            "source_text": null,
            "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
            "is_local": false
        })
    };
    let owner_adt = serde_json::json!({
        "Adt": {"id": 0, "builtin": null, "generics": {"types": [], "const_generics": []}}
    });
    let owner_value = serde_json::json!({"Value": [0, owner_adt.clone()]});
    let inherent_impl = serde_json::json!({"Impl": {"Ty": {
        "skip_binder": owner_value.clone(),
        "kind": "InherentImplBlock"
    }}});
    // `Ty` so `impl_method_owner_for_fundecl` resolves the ADT; `Trait`
    // so `trait_impl_id_for_fundecl` still sees the impl id.
    let trait_impl_seg = serde_json::json!({"Impl": {
        "Ty": {"skip_binder": owner_value.clone(), "kind": "TraitImpl"},
        "Trait": 0
    }});
    let bits_fd = |def_id: u64, impl_seg: serde_json::Value| {
        serde_json::json!({
            "def_id": def_id,
            "item_meta": meta(vec![
                ident("gateway"),
                impl_seg,
                ident("bits"),
            ]),
            "signature": {
                "is_unsafe": false,
                "inputs": [{"Ref": [null, owner_adt.clone(), "Shared"]}],
                "output": {"Scalar": {"Integer": {"Unsigned": "U32"}}}
            },
            "body": {"Unstructured": {
                "span": span.clone(),
                "locals": {"arg_count": 1, "locals": []},
                "body": []
            }}
        })
    };
    let file = serde_json::json!({
        "charon_version": "0.1.201",
        "has_errors": false,
        "translated": {
            "crate_name": "fixture",
            "type_decls": [{
                "def_id": 0,
                "item_meta": meta(vec![ident("gateway"), ident("OwnerFlags")]),
                "kind": {"Struct": []}
            }],
            "fun_decls": [null, bits_fd(1, inherent_impl), bits_fd(2, trait_impl_seg)],
            "global_decls": [],
            "trait_decls": [{
                "def_id": 0,
                "item_meta": meta(vec![ident("bitflags"), ident("Flags")]),
                "methods": [{"skip_binder": {"name": "bits"}}]
            }],
            "trait_impls": [{
                "impl_trait": {
                    "id": 0,
                    "generics": {"types": [owner_adt.clone()], "const_generics": []}
                },
                "methods": []
            }]
        }
    });
    let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture Llbc parses");
    let inherent = llbc.fn_by_id(1).expect("inherent bits");
    let trait_impl = llbc.fn_by_id(2).expect("trait-impl bits");
    assert!(super::trait_impl_id_for_fundecl(inherent).is_none());
    assert_eq!(super::trait_impl_id_for_fundecl(trait_impl), Some(0));
    let inherent_owner =
        super::impl_method_owner_for_fundecl(&llbc, inherent).expect("inherent has an ADT owner");
    let trait_owner = super::impl_method_owner_for_fundecl(&llbc, trait_impl)
        .expect("trait impl has an ADT owner");
    assert_eq!(inherent_owner.0, trait_owner.0);
    let owner_leaf = crate::parse::CallPath::for_impl_method(&inherent_owner.0, "bits").segments;
    let inherent_path = super::spec_segments(&llbc, inherent, "bits");
    let trait_path = super::spec_segments(&llbc, trait_impl, "bits");
    let identity = crate::front::clause_spec::render_trait_impl(&llbc, 0).expect("Flags identity");
    assert_eq!(inherent_path, owner_leaf);
    assert_eq!(
        trait_path,
        super::trait_impl_identity_path(&trait_owner.0, &identity, "bits")
    );
    assert_ne!(inherent_path, trait_path);
    // registered_path_for_fun_decl is the FunDecl identity (identity_segments); spec_segments stays the harvest spelling.
    assert_eq!(
        super::registered_path_for_fun_decl(&llbc, inherent).segments,
        super::identity_segments(&llbc, inherent, "bits")
    );
    assert_eq!(
        super::registered_path_for_fun_decl(&llbc, trait_impl).segments,
        super::identity_segments(&llbc, trait_impl, "bits")
    );
    assert_ne!(
        super::registered_path_for_fun_decl(&llbc, inherent).segments,
        super::registered_path_for_fun_decl(&llbc, trait_impl).segments
    );
    assert_eq!(
        super::fundecl_fn_item_segments(&llbc, inherent),
        inherent_path
    );
    assert_eq!(
        super::fundecl_fn_item_segments(&llbc, trait_impl),
        trait_path
    );
}

#[test]
fn direct_ptradd_pointer_reuses_array_only_when_element_matches() {
    use crate::translator::rtyper::lltypesystem::lltype::{Array, LowLevelType, Ptr, PtrTarget};
    let byte = LowLevelType::Char;
    let wide = LowLevelType::Signed;
    let existing = LowLevelType::Ptr(Box::new(Ptr {
        TO: PtrTarget::Array(Array::new(byte.clone())),
    }));
    let same = super::lltype_for_direct_ptradd_pointer(Some(existing.clone()), &byte);
    assert_eq!(same, existing);
    let rebuilt = super::lltype_for_direct_ptradd_pointer(Some(existing), &wide);
    match &rebuilt {
        LowLevelType::Ptr(ptr) => match &ptr.TO {
            PtrTarget::Array(arr) => assert_eq!(arr.OF, wide),
            other => panic!("expected an array pointer, got {other:?}"),
        },
        other => panic!("expected a pointer, got {other:?}"),
    }
}

#[test]
fn atomic_field_layout_string_is_the_inner_scalar() {
    let atomic_decl = |def_id: u64, size: u64| {
        serde_json::json!({
            "def_id": def_id,
            "item_meta": {
                "name": [
                    {"Ident": ["core", 0]},
                    {"Ident": ["sync", 0]},
                    {"Ident": ["atomic", 0]},
                    {"Ident": ["Atomic", 0]}
                ],
                "span": {"data": {
                    "file_id": 0,
                    "beg": {"line": 1, "col": 0},
                    "end": {"line": 1, "col": 8}
                }},
                "source_text": "pub struct Atomic;",
                "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
                "is_local": false
            },
            // Opaque: the scalar spelling comes from the `Atomic<T>`
            // type argument, not from reading its storage payload,
            // which a dependency artefact does not carry.
            "kind": "Opaque",
            "layout": [{
                "key": "x86_64-unknown-linux-gnu",
                "value": {
                    "size": size,
                    "align": size,
                    "variant_layouts": [{"field_offsets": [0]}],
                    "repr": {"repr_algo": "Rust", "transparent": false}
                }
            }]
        })
    };
    let file = serde_json::json!({
        "charon_version": "0.1.201",
        "has_errors": false,
        "translated": {
            "crate_name": "fixture",
            "type_decls": [
                null,
                atomic_decl(1, 8)
            ],
            "fun_decls": [],
            "global_decls": [],
            "trait_decls": [],
            "trait_impls": []
        }
    });
    let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture Llbc parses");
    let gc_struct_ids = super::harvest_declared_gc_facts(&llbc).gc_struct_ids();
    let adt_ty = |def_id: u64, args: serde_json::Value| {
        serde_json::from_value::<super::TyRef>(serde_json::json!({
            "Value": [8, {
                "Adt": {"id": def_id, "generics": {"types": args}}
            }]
        }))
        .expect("fixture TyRef parses")
    };

    // An integer atomic spells as the scalar it is layout-transparent
    // over, so the string-keyed field tables land on the same `Int` the
    // runtime publishes rather than their unknown-name `Ref` wildcard.
    // `AtomicUsize` is the alias `Atomic<usize>`.
    let usize_ty = adt_ty(
        1,
        serde_json::json!([{"Scalar": {"Integer": {"Unsigned": "Usize"}}}]),
    );
    assert_eq!(
        super::tyref_to_field_layout_string(
            &usize_ty,
            &llbc,
            &gc_struct_ids,
            &std::collections::HashSet::<String>::new(),
            None
        ),
        "usize"
    );
    assert_eq!(
        crate::codewriter::call::get_type_flag("usize", &std::collections::HashSet::new()).1,
        majit_ir::value::Type::Int
    );

    // `AtomicPtr<T>` (`Atomic<*mut T>`) is a pointer word. Spell it as
    // the actual `*mut T` so fielddescrof does not treat the wrapper as
    // a nested struct, and so a non-GC pointee is not erased to
    // `PyObject`.
    let ptr_ty = adt_ty(
        1,
        serde_json::json!([{"RawPtr": [{"Scalar": {"Integer": {"Unsigned": "U8"}}}, "Mut"]}]),
    );
    let ptr_str = super::tyref_to_field_layout_string(
        &ptr_ty,
        &llbc,
        &gc_struct_ids,
        &std::collections::HashSet::<String>::new(),
        None,
    );
    assert_eq!(ptr_str, "*mut u8");
    assert_eq!(
        crate::codewriter::call::get_type_flag(&ptr_str, &std::collections::HashSet::new()).1,
        majit_ir::value::Type::Ref
    );
}

#[test]
fn fieldless_enum_field_layout_is_its_discriminant_scalar() {
    let type_decl = serde_json::json!({
        "def_id": 1,
        "item_meta": {
            "name": [{"Ident": ["fixture", 0]}, {"Ident": ["AccessMode", 0]}],
            "span": {"data": {
                "file_id": 0,
                "beg": {"line": 1, "col": 0},
                "end": {"line": 1, "col": 32}
            }},
            "source_text": "enum AccessMode { ReadWrite, ReadOnly }",
            "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
            "is_local": true
        },
        "kind": {"Enum": [
            {"name": "ReadWrite", "fields": [], "discriminant": 0, "attr_info": null},
            {"name": "ReadOnly", "fields": [], "discriminant": 1, "attr_info": null}
        ]},
        "layout": [{
            "key": "x86_64-unknown-linux-gnu",
            "value": {
                "size": 1,
                "align": 1,
                "discriminator": {"Branch": {
                    "offset": 0,
                    "int_ty": {"Unsigned": "U8"}
                }},
                "variant_layouts": [
                    {"field_offsets": []},
                    {"field_offsets": []}
                ],
                "repr": {"repr_algo": "Rust", "transparent": false}
            }
        }]
    });
    let file = serde_json::json!({
        "charon_version": "0.1.201",
        "has_errors": false,
        "translated": {
            "crate_name": "fixture",
            "type_decls": [null, type_decl],
            "fun_decls": [],
            "global_decls": [],
            "trait_decls": [],
            "trait_impls": []
        }
    });
    let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture Llbc parses");
    let enum_ty = serde_json::from_value::<super::TyRef>(serde_json::json!({
        "Value": [8, {
            "Adt": {"id": 1, "generics": {"types": []}}
        }]
    }))
    .expect("fixture TyRef parses");
    let gc_struct_ids = super::harvest_declared_gc_facts(&llbc).gc_struct_ids();

    assert_eq!(
        super::tyref_to_field_layout_string(
            &enum_ty,
            &llbc,
            &gc_struct_ids,
            &std::collections::HashSet::<String>::new(),
            None
        ),
        "u8"
    );
    assert_eq!(
        crate::codewriter::call::get_type_flag("u8", &std::collections::HashSet::new()),
        (
            majit_ir::descr::ArrayFlag::Unsigned,
            majit_ir::value::Type::Int,
            1,
        )
    );
}

/// A closure env whose capture is a fieldless enum (by shared
/// borrow, the rustc capture of a `Copy` tag) keeps that word as
/// the discriminant integer. `typed_ref_field_narrow_root` must
/// not emit `__cast_instance_intrinsic` against the enum class
/// (`rclass.py` `pairtype(InstanceRepr, InstanceRepr).convert_from_to`
/// has no integer operand), and the lowered graph must annotate.
#[test]
fn closure_capturing_fieldless_enum_annotates() {
    use crate::annotator::annrpython::RPythonAnnotator;
    use crate::annotator::model::{SomeInteger, SomeValue};
    use crate::translator::rtyper::call_registry::CallRegistry;
    use crate::translator::rtyper::flowspace_adapter::function_graph_to_flowspace;
    use std::rc::Rc;

    let span = serde_json::json!({"data": {
        "file_id": 0,
        "beg": {"line": 1, "col": 0},
        "end": {"line": 1, "col": 32}
    }});
    let generics = serde_json::json!({
        "regions": [], "types": [], "const_generics": [], "trait_refs": []
    });
    let enum_adt = serde_json::json!({"Adt": {"id": 1, "generics": generics}});
    let borrowed_enum = serde_json::json!({"Ref": ["_", enum_adt.clone(), "Shared"]});
    let closure_adt = serde_json::json!({"Adt": {"id": 2, "generics": generics}});
    let u8_ty = serde_json::json!({"Scalar": {"Integer": {"Unsigned": "U8"}}});
    let place =
        |id: u64, ty: &serde_json::Value| serde_json::json!({"kind": {"Local": id}, "ty": ty});
    // rustc `call_once` of a capturing closure reads the tag as
    // `Discriminant(*&E)`. The place type after Deref is the enum;
    // the inner is the captured borrow.
    let deref_enum = serde_json::json!({
        "kind": {"Projection": [place(1, &borrowed_enum), "Deref"]},
        "ty": enum_adt
    });
    let file = serde_json::json!({
        "charon_version": "0.1.201",
        "has_errors": false,
        "translated": {
            "crate_name": "fixture",
            "type_decls": [
                null,
                {
                    "def_id": 1,
                    "item_meta": {
                        "name": [{"Ident": ["fixture", 0]}, {"Ident": ["AccessMode", 0]}],
                        "span": span, "source_text": "enum AccessMode { ReadWrite, ReadOnly }",
                        "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
                        "is_local": true
                    },
                    "kind": {"Enum": [
                        {"name": "ReadWrite", "fields": [], "discriminant": 0, "attr_info": null},
                        {"name": "ReadOnly", "fields": [], "discriminant": 1, "attr_info": null}
                    ]},
                    "layout": [{
                        "key": "x86_64-unknown-linux-gnu",
                        "value": {
                            "size": 1, "align": 1,
                            "discriminator": {"Branch": {
                                "offset": 0,
                                "int_ty": {"Unsigned": "U8"}
                            }},
                            "variant_layouts": [
                                {"field_offsets": []},
                                {"field_offsets": []}
                            ],
                            "repr": {"repr_algo": "Rust", "transparent": false}
                        }
                    }]
                },
                {
                    "def_id": 2,
                    "item_meta": {
                        "name": [
                            {"Ident": ["fixture", 0]},
                            {"Ident": ["capture", 0]},
                            {"Ident": ["closure", 0]}
                        ],
                        "span": span, "source_text": null,
                        "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
                        "is_local": true
                    },
                    "kind": {"Struct": [{
                        "name": null,
                        "ty": borrowed_enum.clone(),
                        "attr_info": {"attributes": [], "inline": null, "rename": null, "public": false}
                    }]},
                    "layout": [{
                        "key": "x86_64-unknown-linux-gnu",
                        "value": {
                            "size": 1, "align": 1,
                            "variant_layouts": [{"field_offsets": [0]}],
                            "repr": {"repr_algo": "Rust", "transparent": false}
                        }
                    }],
                    "src": {"Closure": {"info": {"kind": "FnOnce"}}}
                }
            ],
            "fun_decls": [{
                "def_id": 0,
                "item_meta": {
                    "name": [{"Ident": ["fixture", 0]}, {"Ident": ["capture", 0]}],
                    "span": span, "source_text": null,
                    "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
                    "is_local": true
                },
                "signature": {
                    "is_unsafe": false,
                    "inputs": [borrowed_enum.clone()],
                    "output": closure_adt.clone()
                },
                "body": {"Unstructured": {
                    "span": span,
                    "locals": {"arg_count": 1, "locals": [
                        {"index": 0, "name": null, "span": span, "ty": closure_adt.clone()},
                        {"index": 1, "name": "op", "span": span, "ty": borrowed_enum.clone()}
                    ]},
                    "body": [
                        {"statements": [{
                            "span": span,
                            "kind": {"Assign": [
                                place(0, &closure_adt),
                                {"Aggregate": [
                                    {"Adt": [2, null, null, generics.clone()]},
                                    [{"Read": place(1, &borrowed_enum)}]
                                ]}
                            ]}
                        }],
                        "kind": "Regular",
                        "terminator": {"span": span, "kind": "Return"}},
                        {"statements": [],
                         "kind": "Regular",
                         "terminator": {"span": span, "kind": "UnwindResume"}}
                    ]
                }}
            }, {
                "def_id": 1,
                "item_meta": {
                    "name": [{"Ident": ["fixture", 0]}, {"Ident": ["tag", 0]}],
                    "span": span, "source_text": null,
                    "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
                    "is_local": true
                },
                "signature": {
                    "is_unsafe": false,
                    "inputs": [borrowed_enum.clone()],
                    "output": u8_ty.clone()
                },
                "body": {"Unstructured": {
                    "span": span,
                    "locals": {"arg_count": 1, "locals": [
                        {"index": 0, "name": null, "span": span, "ty": u8_ty.clone()},
                        {"index": 1, "name": "op", "span": span, "ty": borrowed_enum.clone()}
                    ]},
                    "body": [
                        {"statements": [{
                            "span": span,
                            "kind": {"Assign": [
                                place(0, &u8_ty),
                                {"Discriminant": deref_enum}
                            ]}
                        }],
                        "kind": "Regular",
                        "terminator": {"span": span, "kind": "Return"}},
                        {"statements": [],
                         "kind": "Regular",
                         "terminator": {"span": span, "kind": "UnwindResume"}}
                    ]
                }}
            }],
            "global_decls": [], "trait_decls": [], "trait_impls": []
        }
    });
    let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture Llbc parses");
    let borrowed_ty = serde_json::from_value::<super::TyRef>(borrowed_enum.clone())
        .expect("borrowed fieldless TyRef parses");
    let gc_struct_ids = super::harvest_declared_gc_facts(&llbc).gc_struct_ids();
    let env = llbc.type_by_id(2).expect("closure env");

    assert!(
        !super::ty_is_raw_address(
            &borrowed_ty,
            &llbc,
            &gc_struct_ids,
            &std::collections::HashSet::<String>::new()
        ),
        "a borrow of a fieldless enum is the tag integer, not a raw address"
    );
    assert_eq!(
        super::tyref_to_field_layout_string(
            &borrowed_ty,
            &llbc,
            &gc_struct_ids,
            &std::collections::HashSet::<String>::new(),
            None
        ),
        "u8",
        "a borrow of a fieldless enum is the discriminant scalar"
    );
    assert_eq!(
        tyref_to_attr_value_type(&borrowed_ty, &llbc),
        ValueType::Int,
        "FORCE must seed Integer for a captured &E tag"
    );
    assert_eq!(
        tyref_to_attr_value_type_for_struct_field(
            &borrowed_ty,
            env,
            &llbc,
            &gc_struct_ids,
            &std::collections::HashSet::<String>::new(),
            None
        ),
        ValueType::Int,
        "closure-env FORCE rows match the Int-banked capture"
    );

    let graph = crate::test_support::lower_function(&llbc, "capture").expect("lower capture");
    let cast_roots: Vec<&str> = graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter_map(|op| crate::model::cast_instance_root(&op.kind))
        .collect();
    assert!(
        cast_roots.is_empty(),
        "fieldless-enum capture must not emit __cast_instance_intrinsic; roots={cast_roots:?}"
    );

    let tag_graph = crate::test_support::lower_function(&llbc, "tag").expect("lower tag");
    let tag_ops: Vec<&crate::model::OpKind> = tag_graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .map(|op| &op.kind)
        .collect();
    assert!(
        tag_ops
            .iter()
            .all(|kind| !matches!(kind, crate::model::OpKind::RawLoad { .. })),
        "Discriminant(*&E) of a fieldless enum is the tag, not a raw_load; ops={tag_ops:?}"
    );
    assert!(
        tag_ops.iter().all(|kind| {
            !matches!(
                kind,
                crate::model::OpKind::BinOp { op, .. } if op == "and_" || op == "&" || op == "and"
            )
        }),
        "fieldless Discriminant must not mask a loaded tag; ops={tag_ops:?}"
    );
    let tag_cast_roots: Vec<&str> = tag_ops
        .iter()
        .filter_map(|kind| crate::model::cast_instance_root(kind))
        .collect();
    assert!(
        tag_cast_roots.is_empty(),
        "fieldless Discriminant must not emit __cast_instance_intrinsic; roots={tag_cast_roots:?}"
    );

    let (_, _, fields, _, _, attrs, _, _) = super::derive_program_metadata(
        &llbc,
        &gc_struct_ids,
        super::no_immutable_fields(),
        &crate::front::llbc_hints::harvest_alloc_flavor_raw_from_llbcs(std::slice::from_ref(&llbc)),
        &[],
    );
    let closure_key = "fixture::capture::closure";
    let attr_rows = attrs
        .get("capture::closure")
        .or_else(|| attrs.get(closure_key))
        .expect("closure FORCE rows");
    let layout_rows = fields
        .fields
        .get(closure_key)
        .or_else(|| fields.fields.get("capture::closure"))
        .cloned()
        .expect("closure layout rows");
    let layout_pairs: Vec<(String, String)> = layout_rows
        .iter()
        .map(|row| (row.name.clone(), row.ty.clone()))
        .collect();
    assert!(
        fields.fields.contains_key(closure_key),
        "intern keys the full closure path; keys={:?}",
        fields.fields.keys().collect::<Vec<_>>()
    );
    crate::annotator::classdesc::register_struct_fields_with_layout(
        closure_key,
        attr_rows,
        Some(layout_pairs.as_slice()),
    );
    crate::annotator::classdesc::register_struct_fields_with_layout(
        "capture::closure",
        attr_rows,
        Some(layout_pairs.as_slice()),
    );

    let ann = RPythonAnnotator::new(None, None, None, false);
    let bk = &ann.bookkeeper;
    bk.set_struct_fields(Rc::new(fields));
    let registry = CallRegistry::new(bk.clone());
    let lifted = function_graph_to_flowspace(&graph, &registry).expect("lift capture");
    crate::translator::simplify::simplify_graph(&lifted.graph.borrow(), None);
    let start = lifted.graph.borrow().startblock.clone();
    let n_inputs = start.borrow().inputargs.len();
    let cells: Vec<Option<SomeValue>> = (0..n_inputs)
        .map(|_| Some(SomeValue::Integer(SomeInteger::new(true, false))))
        .collect();
    ann.addpendingblock(&lifted.graph, &start, &cells);
    ann.complete_pending_blocks()
        .expect("a closure capturing a fieldless-enum tag annotates");

    let tag_ann = RPythonAnnotator::new(None, None, None, false);
    let tag_bk = &tag_ann.bookkeeper;
    tag_bk.set_struct_fields(Rc::new(
        super::derive_program_metadata(
            &llbc,
            &gc_struct_ids,
            super::no_immutable_fields(),
            &crate::front::llbc_hints::harvest_alloc_flavor_raw_from_llbcs(std::slice::from_ref(
                &llbc,
            )),
            &[],
        )
        .2,
    ));
    let tag_registry = CallRegistry::new(tag_bk.clone());
    let tag_lifted = function_graph_to_flowspace(&tag_graph, &tag_registry).expect("lift tag");
    crate::translator::simplify::simplify_graph(&tag_lifted.graph.borrow(), None);
    let tag_start = tag_lifted.graph.borrow().startblock.clone();
    let tag_n = tag_start.borrow().inputargs.len();
    let tag_cells: Vec<Option<SomeValue>> = (0..tag_n)
        .map(|_| Some(SomeValue::Integer(SomeInteger::new(true, false))))
        .collect();
    tag_ann.addpendingblock(&tag_lifted.graph, &tag_start, &tag_cells);
    tag_ann
        .complete_pending_blocks()
        .expect("Discriminant of a borrowed fieldless-enum tag annotates");
}

/// A closure env that captures a local and another closure, called through
/// FunctionPath of the body, annotates its upvar FieldRead. Harvest already
/// registers the env as an ordinary struct (`derive_program_metadata`);
/// `Input.class_root` must name that intern key so `getattr("__pos_0")` is
/// not a classdef-less SomeInstance. RPython has no closures: a known
/// function's free variables are explicit arguments / a frozen PBC
/// (`description.py` `FunctionDesc`, `rpbc.py`).
#[test]
fn closure_env_upvar_read_annotates_through_function_path() {
    use crate::annotator::annrpython::RPythonAnnotator;
    use crate::annotator::model::SomeValue;
    use crate::translator::rtyper::call_registry::CallRegistry;
    use crate::translator::rtyper::flowspace_adapter::{
        derive_subject_inputcells, function_graph_to_flowspace,
    };
    use std::rc::Rc;

    let span = serde_json::json!({"data": {
        "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
    }});
    let meta = |path: Vec<serde_json::Value>| {
        serde_json::json!({
            "name": path,
            "span": span, "source_text": null, "is_local": true,
            "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true}
        })
    };
    let ident = |name: &str| serde_json::json!({"Ident": [name, 0]});
    let builtin_closure = |n: u64| serde_json::json!({"Builtin": ["Closure", n]});
    let generics =
        serde_json::json!({"regions": [], "types": [], "const_generics": [], "trait_refs": []});
    let adt = |id| serde_json::json!({"Adt": {"id": id, "generics": generics}});
    let word = serde_json::json!({"Scalar": {"Integer": {"Unsigned": "Usize"}}});
    let inner_ty = adt(1);
    let outer_ty = adt(2);
    let borrowed_inner = serde_json::json!({"Ref": ["_", inner_ty.clone(), "Shared"]});
    let borrowed_outer = serde_json::json!({"Ref": ["_", outer_ty.clone(), "Shared"]});
    let field = |ty: &serde_json::Value| serde_json::json!({"name": null, "ty": ty, "attr_info": {"attributes": [], "inline": null, "rename": null, "public": false}});
    let place = |id, ty: &serde_json::Value| serde_json::json!({"kind": {"Local": id}, "ty": ty});
    // Trait impl of Fn::call, matching `getattr_surrogate::{'Impl': {'Trait': N}}::call`.
    let outer_impl = serde_json::json!({"Impl": {"Trait": 0}});
    let layout = |size, offsets: Vec<u64>, transparent: bool| {
        serde_json::json!([{
            "key": "x86_64-unknown-linux-gnu",
            "value": {
                "size": size, "align": 8,
                "variant_layouts": [{"field_offsets": offsets}],
                "repr": {"repr_algo": "Rust", "transparent": transparent}
            }
        }])
    };
    let field_place = serde_json::json!({
        "kind": {"Projection": [
            {"kind": {"Projection": [place(1, &borrowed_outer), "Deref"]},
             "ty": outer_ty.clone()},
            {"Field": [null, 0]}
        ]},
        "ty": borrowed_inner.clone()
    });
    let file = serde_json::json!({"charon_version": "0.1.201", "has_errors": false,
        "translated": {"crate_name": "fixture",
            "type_decls": [
                null,
                {"def_id": 1, "item_meta": meta(vec![
                    ident("fixture"), ident("getattr_surrogate"), builtin_closure(1)
                ]),
                 "kind": {"Struct": [field(&word)]},
                 "layout": layout(8, vec![0], true),
                 "src": {"Closure": {"info": {"kind": "Fn"}}}},
                {"def_id": 2, "item_meta": meta(vec![
                    ident("fixture"), ident("getattr_surrogate"), builtin_closure(2)
                ]),
                 "kind": {"Struct": [field(&borrowed_inner)]},
                 "layout": layout(8, vec![0], true),
                 "src": {"Closure": {"info": {"kind": "Fn"}}}},
                {"def_id": 3, "item_meta": meta(vec![
                    ident("fixture"), ident("sibling"), builtin_closure(2)
                ]),
                 "kind": {"Struct": [field(&word), field(&word)]},
                 "layout": layout(16, vec![0, 8], false),
                 "src": {"Closure": {"info": {"kind": "Fn"}}}}
            ],
            "fun_decls": [
                {"def_id": 0, "item_meta": meta(vec![ident("fixture"), ident("outer_calls_captured")]),
                 "signature": {"is_unsafe": false, "inputs": [borrowed_outer.clone()], "output": borrowed_inner.clone()},
                 "body": {"Unstructured": {"span": span,
                    "locals": {"arg_count": 1, "locals": [
                        {"index": 0, "name": null, "span": span, "ty": borrowed_inner.clone()},
                        {"index": 1, "name": "env", "span": span, "ty": borrowed_outer.clone()}
                    ]},
                    "body": [
                        {"statements": [], "kind": "Regular",
                         "terminator": {"span": span, "kind": {"Call": {
                            "call": {"func": {"Regular": {"kind": {"Fun": 1}, "generics": generics}},
                                "args": [{"Move": place(1, &borrowed_outer)}]},
                            "dest": place(0, &borrowed_inner),
                            "target": 1, "on_unwind": 2
                        }}}},
                        {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}},
                        {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "UnwindResume"}}
                    ]
                 }}},
                {"def_id": 1, "item_meta": meta(vec![
                    ident("fixture"), ident("getattr_surrogate"), builtin_closure(2),
                    outer_impl, ident("call")
                ]),
                 "signature": {"is_unsafe": false, "inputs": [borrowed_outer.clone()], "output": borrowed_inner.clone()},
                 "body": {"Unstructured": {"span": span,
                    "locals": {"arg_count": 1, "locals": [
                        {"index": 0, "name": null, "span": span, "ty": borrowed_inner.clone()},
                        {"index": 1, "name": "self", "span": span, "ty": borrowed_outer.clone()}
                    ]},
                    "body": [
                        {"statements": [{"span": span, "kind": {"Assign": [
                            place(0, &borrowed_inner),
                            {"Use": [{"Read": field_place}, "No"]}
                        ]}}],
                         "kind": "Regular",
                         "terminator": {"span": span, "kind": "Return"}}
                    ]
                 }}}
            ],
            "global_decls": [], "trait_decls": [], "trait_impls": []
        }
    });
    let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture parses");
    let context = super::LowerContext::new(&llbc);
    let registry = context.struct_field_registry();
    let closure_keys: Vec<_> = registry
        .fields
        .keys()
        .filter(|k| k.contains("closure"))
        .cloned()
        .collect();
    assert!(
        registry.struct_root_rows_known("getattr_surrogate::closure#2")
            || registry.fields.contains_key("getattr_surrogate::closure#2")
            || registry
                .fields
                .contains_key("fixture::getattr_surrogate::closure#2"),
        "harvest must register the outer env as an ordinary struct, keys={closure_keys:?}"
    );

    let borrowed_ty = serde_json::from_value::<TyRef>(borrowed_outer.clone()).expect("ref TyRef");
    assert!(
        super::tyref_is_closure_env(&borrowed_ty, &llbc),
        "src Closure identifies the outer env"
    );
    let peeled =
        super::tyref_class_root_with(&borrowed_ty, &llbc, super::tombstoned_leaves_of(&llbc));
    let input_root = super::tyref_input_class_root(
        &borrowed_ty,
        &llbc,
        super::tombstoned_leaves_of(&llbc),
        None,
    );
    assert!(
        input_root.as_deref().is_some_and(|root| {
            root.contains("getattr_surrogate") && root.contains("closure#2")
        }),
        "Input class_root of a known closure env must be the outer harvest intern key, got {input_root:?} (peeled {peeled:?})"
    );

    let fd = llbc
        .iter_local_fns()
        .find(|fd| {
            let p = fd.item_meta.name_path();
            p.contains("closure#2") && p.ends_with("call")
        })
        .expect("outer closure call FunDecl");
    let graph = super::lower_fun_decl(&context, fd).expect("lower outer call");

    let inputs: Vec<_> = graph
        .blocks
        .iter()
        .find(|b| b.id == graph.startblock)
        .expect("startblock")
        .operations
        .iter()
        .filter_map(|op| match &op.kind {
            crate::model::OpKind::Input {
                name,
                ty,
                class_root,
                ..
            } => Some((name.clone(), ty.clone(), class_root.clone())),
            _ => None,
        })
        .collect();
    let self_root = inputs.first().and_then(|(_, _, root)| root.as_deref());
    assert!(
        self_root
            .is_some_and(|root| root.contains("getattr_surrogate") && root.contains("closure#2")),
        "self Input of the call body must name the outer env intern key, got {inputs:?}"
    );

    let ops: Vec<_> = graph.blocks.iter().flat_map(|b| &b.operations).collect();
    let field_owner = ops.iter().find_map(|op| match &op.kind {
        crate::model::OpKind::FieldRead { field, .. } if field.name == "__pos_0" => {
            field.owner_root.clone()
        }
        _ => None,
    });
    assert!(
        field_owner.is_some(),
        "call body must FieldRead __pos_0; graph={}",
        graph.dump()
    );
    assert_eq!(
        field_owner.as_deref(),
        self_root,
        "FieldRead owner_root must be the Input intern key"
    );

    let driver =
        crate::test_support::lower_function(&llbc, "outer_calls_captured").expect("driver lowers");
    let mut method_call = Vec::new();
    let mut direct = Vec::new();
    for block in &driver.blocks {
        for op in &block.operations {
            let crate::model::OpKind::Call { target, args, .. } = &op.kind else {
                continue;
            };
            match target {
                crate::model::CallTarget::Method { name, .. } if name == "call" => {
                    method_call.push(format!("{target:?}"));
                }
                crate::model::CallTarget::FunctionPath { segments, .. }
                    if segments.last().map(String::as_str) == Some("call") =>
                {
                    assert!(!args.is_empty(), "env as arg[0]; args={args:?}");
                    direct.push(segments.clone());
                }
                _ => {}
            }
        }
    }
    assert!(
        method_call.is_empty(),
        "must not getattr \"call\": {method_call:?}"
    );
    assert_eq!(
        direct.len(),
        1,
        "one FunctionPath of the body; got {direct:?}"
    );

    let bk = Rc::new(crate::annotator::bookkeeper::Bookkeeper::new());
    bk.set_struct_fields(Rc::new(registry));
    let cells = derive_subject_inputcells(&graph, Some(&bk)).expect("typed Input ops must project");
    let SomeValue::Instance(inst) = &cells[0] else {
        panic!("env Input must seed SomeInstance, got {:?}", cells[0]);
    };
    assert!(
        inst.classdef.is_some(),
        "env Input must intern the known struct ClassDef, got {inst:?}"
    );

    let ann = RPythonAnnotator::new(None, None, None, false);
    ann.bookkeeper
        .set_struct_fields(bk.struct_fields.borrow().clone().expect("fields"));
    let registry = CallRegistry::new(ann.bookkeeper.clone());
    let lifted = function_graph_to_flowspace(&graph, &registry).expect("lift call body");
    crate::translator::simplify::simplify_graph(&lifted.graph.borrow(), None);
    let start = lifted.graph.borrow().startblock.clone();
    let opt_cells: Vec<Option<SomeValue>> = cells.into_iter().map(Some).collect();
    ann.addpendingblock(&lifted.graph, &start, &opt_cells);
    ann.complete_pending_blocks()
        .expect("upvar getattr of a known closure env must annotate");
}

/// A rustc closure env that captures `&TransparentWrapper` of a scalar
/// must annotate: the stored word is Integer and the env field must be
/// that same Integer (`rclass.py` field reprs; `annotator/model.py` `unionof`).
#[test]
fn closure_capturing_borrowed_transparent_scalar_annotates() {
    use crate::annotator::annrpython::RPythonAnnotator;
    use crate::annotator::model::{SomeInteger, SomeValue};
    use crate::translator::rtyper::call_registry::CallRegistry;
    use crate::translator::rtyper::flowspace_adapter::function_graph_to_flowspace;
    use std::rc::Rc;

    let span = serde_json::json!({"data": {
        "file_id": 0,
        "beg": {"line": 1, "col": 0},
        "end": {"line": 1, "col": 32}
    }});
    let generics = serde_json::json!({
        "regions": [], "types": [], "const_generics": [], "trait_refs": []
    });
    let usize_ty = serde_json::json!({"Scalar": {"Integer": {"Unsigned": "Usize"}}});
    let phantom_adt = serde_json::json!({"Adt": {"id": 1, "generics": generics}});
    let anchor_adt = serde_json::json!({"Adt": {"id": 2, "generics": generics}});
    let borrowed_anchor = serde_json::json!({"Ref": ["_", anchor_adt.clone(), "Shared"]});
    let closure_adt = serde_json::json!({"Adt": {"id": 3, "generics": generics}});
    let place =
        |id: u64, ty: &serde_json::Value| serde_json::json!({"kind": {"Local": id}, "ty": ty});
    let file = serde_json::json!({
        "charon_version": "0.1.201",
        "has_errors": false,
        "translated": {
            "crate_name": "fixture",
            "type_decls": [
                null,
                {
                    "def_id": 1,
                    "item_meta": {
                        "name": [{"Ident": ["core", 0]}, {"Ident": ["marker", 0]}, {"Ident": ["PhantomData", 0]}],
                        "span": span, "source_text": null,
                        "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
                        "is_local": true
                    },
                    "kind": {"Struct": []},
                    "layout": [{
                        "key": "x86_64-unknown-linux-gnu",
                        "value": {
                            "size": 0, "align": 1,
                            "variant_layouts": [{"field_offsets": []}],
                            "repr": {"repr_algo": "Rust", "transparent": false}
                        }
                    }]
                },
                {
                    "def_id": 2,
                    "item_meta": {
                        "name": [{"Ident": ["eval", 0]}, {"Ident": ["ScalarWrapper", 0]}],
                        "span": span,
                        "source_text": "pub struct ScalarWrapper { depth: usize, _not_send: PhantomData<*const ()> }",
                        "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
                        "is_local": true
                    },
                    "kind": {"Struct": [
                        {
                            "name": "depth",
                            "ty": usize_ty,
                            "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true}
                        },
                        {
                            "name": "_not_send",
                            "ty": phantom_adt,
                            "attr_info": {"attributes": [], "inline": null, "rename": null, "public": false}
                        }
                    ]},
                    "layout": [{
                        "key": "x86_64-unknown-linux-gnu",
                        "value": {
                            "size": 8, "align": 8,
                            "variant_layouts": [{"field_offsets": [0, 8]}],
                            "repr": {"repr_algo": "Rust", "transparent": true}
                        }
                    }]
                },
                {
                    "def_id": 3,
                    "item_meta": {
                        "name": [
                            {"Ident": ["fixture", 0]},
                            {"Ident": ["capture_anchor", 0]},
                            {"Ident": ["closure", 0]}
                        ],
                        "span": span, "source_text": null,
                        "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
                        "is_local": true
                    },
                    "kind": {"Struct": [{
                        "name": null,
                        "ty": borrowed_anchor.clone(),
                        "attr_info": {"attributes": [], "inline": null, "rename": null, "public": false}
                    }]},
                    "layout": [{
                        "key": "x86_64-unknown-linux-gnu",
                        "value": {
                            "size": 8, "align": 8,
                            "variant_layouts": [{"field_offsets": [0]}],
                            "repr": {"repr_algo": "Rust", "transparent": false}
                        }
                    }],
                    "src": {"Closure": {"info": {"kind": "FnOnce"}}}
                }
            ],
            "fun_decls": [{
                "def_id": 0,
                "item_meta": {
                    "name": [{"Ident": ["fixture", 0]}, {"Ident": ["capture_anchor", 0]}],
                    "span": span, "source_text": null,
                    "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
                    "is_local": true
                },
                "signature": {
                    "is_unsafe": false,
                    "inputs": [borrowed_anchor.clone()],
                    "output": closure_adt.clone()
                },
                "body": {"Unstructured": {
                    "span": span,
                    "locals": {"arg_count": 1, "locals": [
                        {"index": 0, "name": null, "span": span, "ty": closure_adt.clone()},
                        {"index": 1, "name": "frame_anchor", "span": span, "ty": borrowed_anchor.clone()}
                    ]},
                    "body": [
                        {"statements": [{
                            "span": span,
                            "kind": {"Assign": [
                                place(0, &closure_adt),
                                {"Aggregate": [
                                    {"Adt": [3, null, null, generics.clone()]},
                                    [{"Read": place(1, &borrowed_anchor)}]
                                ]}
                            ]}
                        }],
                        "kind": "Regular",
                        "terminator": {"span": span, "kind": "Return"}},
                        {"statements": [],
                         "kind": "Regular",
                         "terminator": {"span": span, "kind": "UnwindResume"}}
                    ]
                }}
            }],
            "global_decls": [], "trait_decls": [], "trait_impls": []
        }
    });
    let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture Llbc parses");
    let borrowed_ty = serde_json::from_value::<super::TyRef>(borrowed_anchor.clone())
        .expect("borrowed wrapper TyRef parses");
    let gc_struct_ids = super::harvest_declared_gc_facts(&llbc).gc_struct_ids();
    let env = llbc.type_by_id(3).expect("closure env");

    assert_eq!(
        super::tyref_to_field_layout_string(
            &borrowed_ty,
            &llbc,
            &gc_struct_ids,
            &std::collections::HashSet::<String>::new(),
            None
        ),
        "usize",
        "a borrow of a transparent scalar wrapper is the inner word"
    );
    assert_eq!(
        tyref_to_attr_value_type(&borrowed_ty, &llbc),
        ValueType::Unsigned,
        "FORCE must seed Integer for a captured &Wrapper"
    );
    assert_eq!(
        tyref_to_attr_value_type_for_struct_field(
            &borrowed_ty,
            env,
            &llbc,
            &gc_struct_ids,
            &std::collections::HashSet::<String>::new(),
            None
        ),
        ValueType::Unsigned,
        "closure-env FORCE rows match the Int-banked capture"
    );

    let graph =
        crate::test_support::lower_function(&llbc, "capture_anchor").expect("lower capture_anchor");
    let cast_roots: Vec<&str> = graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter_map(|op| crate::model::cast_instance_root(&op.kind))
        .collect();
    assert!(
        cast_roots.is_empty(),
        "transparent-scalar capture must not emit __cast_instance_intrinsic; roots={cast_roots:?}"
    );

    let (_, _, fields, _, _, attrs, _, _) = super::derive_program_metadata(
        &llbc,
        &gc_struct_ids,
        super::no_immutable_fields(),
        &crate::front::llbc_hints::harvest_alloc_flavor_raw_from_llbcs(std::slice::from_ref(&llbc)),
        &[],
    );
    let closure_key = "fixture::capture_anchor::closure";
    let attr_rows = attrs
        .get("capture_anchor::closure")
        .or_else(|| attrs.get(closure_key))
        .expect("closure FORCE rows");
    let layout_rows = fields
        .fields
        .get(closure_key)
        .or_else(|| fields.fields.get("capture_anchor::closure"))
        .cloned()
        .expect("closure layout rows");
    let layout_pairs: Vec<(String, String)> = layout_rows
        .iter()
        .map(|row| (row.name.clone(), row.ty.clone()))
        .collect();
    assert_eq!(
        layout_pairs[0].1, "usize",
        "published closure-env capture layout is the inner scalar; got {layout_pairs:?}"
    );
    crate::annotator::classdesc::register_struct_fields_with_layout(
        closure_key,
        attr_rows,
        Some(layout_pairs.as_slice()),
    );
    crate::annotator::classdesc::register_struct_fields_with_layout(
        "capture_anchor::closure",
        attr_rows,
        Some(layout_pairs.as_slice()),
    );

    let ann = RPythonAnnotator::new(None, None, None, false);
    let bk = &ann.bookkeeper;
    bk.set_struct_fields(Rc::new(fields));
    let registry = CallRegistry::new(bk.clone());
    let lifted = function_graph_to_flowspace(&graph, &registry).expect("lift capture_anchor");
    crate::translator::simplify::simplify_graph(&lifted.graph.borrow(), None);
    let start = lifted.graph.borrow().startblock.clone();
    let n_inputs = start.borrow().inputargs.len();
    let cells: Vec<Option<SomeValue>> = (0..n_inputs)
        .map(|_| Some(SomeValue::Integer(SomeInteger::new(false, true))))
        .collect();
    ann.addpendingblock(&lifted.graph, &start, &cells);
    ann.complete_pending_blocks()
        .expect("a closure capturing a borrowed transparent scalar annotates");
}

/// `match *self` on a GC-ref data-carrying niche enum loads the host
/// tag word and decodes it to the variant index `SwitchInt` lists.
/// A plain `__discriminant` FieldRead would leave the niche word
/// (`0x8000…` for a tagged variant) against keys `0..n`.
#[test]
fn gc_ref_niche_discriminant_decodes_to_switch_targets() {
    use crate::front::host_layout::host_variant_index;
    use crate::model::OpKind;
    use majit_charon_reader::ullbc::TagLayout;

    let span = || {
        serde_json::json!({
            "data": {
                "file_id": 0,
                "beg": {"line": 1, "col": 0},
                "end": {"line": 1, "col": 1}
            }
        })
    };
    let u8_ty = serde_json::json!({"Scalar": {"Integer": {"Unsigned": "U8"}}});
    let i64_ty = serde_json::json!({"Scalar": {"Integer": {"Signed": "I64"}}});
    let enum_ty = serde_json::json!({
        "Adt": {
            "id": 1,
            "generics": {
                "regions": [],
                "types": [],
                "const_generics": [],
                "trait_refs": []
            }
        }
    });
    let ref_ty = serde_json::json!({"Ref": ["Erased", enum_ty, "Shared"]});
    let place = |kind: serde_json::Value, ty: &serde_json::Value| serde_json::json!({"kind": kind, "ty": ty});
    let local = |index: u64, ty: &serde_json::Value| place(serde_json::json!({"Local": index}), ty);
    let arg = local(1, &ref_ty);
    let deref = place(serde_json::json!({"Projection": [arg, "Deref"]}), &enum_ty);
    let assign = |dest: serde_json::Value, rvalue: serde_json::Value| serde_json::json!({"span": span(), "kind": {"Assign": [dest, rvalue]}});
    let ret = || {
        serde_json::json!({
            "statements": [],
            "kind": "Regular",
            "terminator": {"span": span(), "kind": "Return"}
        })
    };
    let scalar = |text: &str| serde_json::json!({"Scalar": {"Unsigned": ["U8", text]}});
    let item_meta = |path: &[&str]| {
        serde_json::json!({
            "name": path.iter().map(|seg| serde_json::json!({"Ident": [seg, 0]})).collect::<Vec<_>>(),
            "span": span(),
            "source_text": null,
            "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
            "is_local": true
        })
    };
    let file = serde_json::json!({
        "charon_version": "0.1.201",
        "has_errors": false,
        "translated": {
            "crate_name": "gcniche",
            "type_decls": [null, {
                "def_id": 1,
                "item_meta": item_meta(&["gcniche", "E"]),
                "kind": {"Enum": [
                    {"name": "A", "fields": []},
                    {"name": "Pay", "fields": [
                        {"name": null, "is_positional": true, "ty": u8_ty}
                    ]},
                    {"name": "B", "fields": []}
                ]},
                "src": "Normal",
                "layout": [{
                    "key": "host",
                    "value": {
                        "size": 1,
                        "align": 1,
                        "discriminator": {"Branch": {
                            "offset": {"chosen": 0},
                            "int_ty": {"Unsigned": "U8"},
                            "children": [
                                [{"start": {"Unsigned": ["U8", "10"]}, "end": {"Unsigned": ["U8", "10"]}}, {"Known": 0}],
                                [{"start": {"Unsigned": ["U8", "12"]}, "end": {"Unsigned": ["U8", "12"]}}, {"Known": 2}]
                            ],
                            "fallback": {"Known": 1}
                        }},
                        "variant_layouts": [
                            {"field_offsets": []},
                            {"field_offsets": [0]},
                            {"field_offsets": []}
                        ],
                        "repr": {"transparent": false}
                    }
                }]
            }],
            "fun_decls": [{
                "def_id": 0,
                "item_meta": item_meta(&["gcniche", "classify"]),
                "signature": {
                    "is_unsafe": false,
                    "inputs": [ref_ty],
                    "output": i64_ty
                },
                "src": "Normal",
                "body": {
                    "Unstructured": {
                        "span": span(),
                        "locals": {
                            "arg_count": 1,
                            "locals": [
                                {"index": 0, "name": null, "span": span(), "ty": i64_ty},
                                {"index": 1, "name": "p", "span": span(), "ty": ref_ty},
                                {"index": 2, "name": "tag", "span": span(), "ty": i64_ty}
                            ]
                        },
                        "body": [
                            {
                                "statements": [
                                    assign(
                                        local(0, &i64_ty),
                                        serde_json::json!({"Use": [
                                            {"Const": [
                                                {"Integer": {"Signed": ["I64", "0"]}},
                                                i64_ty
                                            ]},
                                            "No"
                                        ]})
                                    ),
                                    assign(
                                        local(2, &i64_ty),
                                        serde_json::json!({"Discriminant": deref})
                                    )
                                ],
                                "terminator": {
                                    "span": span(),
                                    "kind": {"Switch": {
                                        "discr": {"Read": local(2, &i64_ty)},
                                        "targets": {"SwitchInt": [
                                            null,
                                            [[scalar("0"), 1], [scalar("1"), 2], [scalar("2"), 3]],
                                            4
                                        ]}
                                    }}
                                }
                            },
                            ret(),
                            ret(),
                            ret(),
                            ret()
                        ]
                    }
                }
            }],
            "global_decls": [],
            "trait_decls": [{
                "def_id": 0,
                "item_meta": item_meta(&["majit_gc", "header", "GcType"])
            }],
            "trait_impls": [{
                "impl_trait": {
                    "id": 0,
                    "generics": {"types": [{"Value": [1, enum_ty]}]}
                }
            }]
        }
    });
    let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("gc-ref niche fixture parses");
    let td = llbc.type_by_id(1).expect("E");
    let facts = super::harvest_declared_gc_facts(&llbc);
    assert!(
        facts
            .gc_struct_ids()
            .contains(&super::struct_id_for_type_decl(td)),
        "GcType impl must seed E as a GC-ref enum"
    );
    let graph = crate::test_support::lower_function(&llbc, "classify").expect("lower classify");

    let tag: TagLayout = td
        .layout_for_target(&llbc, &std::env::var("TARGET").unwrap_or_default())
        .expect("host layout")
        .expect("host layout present")
        .tag()
        .expect("host tag");
    let (discr, mut cases) = gc_disc_switch_int_cases(&graph);
    cases.sort_unstable();
    assert_eq!(
        cases,
        vec![0, 1, 2],
        "SwitchInt targets are the variant indices"
    );
    let producers = gc_disc_op_by_result(&graph);
    assert!(
        producers.values().any(|kind| {
            matches!(
                kind,
                OpKind::FieldRead { field, .. } if field.name == "__discriminant"
            )
        }),
        "a GC-ref niche tag loads __discriminant"
    );
    assert!(
        producers
            .values()
            .all(|kind| !matches!(kind, OpKind::RawLoad { .. })),
        "a GC-ref tag is getfield, not raw_load"
    );
    for raw in [0u128, 10, 11, 12, 13, 255] {
        let decoded = gc_disc_eval_int(&producers, &discr, raw as i64);
        let expect = host_variant_index(&tag, raw) as i64;
        assert_eq!(decoded, expect, "raw tag {raw} decodes to variant {expect}");
        assert!(
            cases.contains(&decoded),
            "decoded variant {decoded} is not a SwitchInt target {cases:?}"
        );
    }
}

fn gc_disc_switch_int_cases(
    graph: &crate::model::FunctionGraph,
) -> (crate::flowspace::model::Variable, Vec<i64>) {
    let mut found = None;
    for block in &graph.blocks {
        let Some(crate::model::ExitSwitch::Value(var)) = &block.exitswitch else {
            continue;
        };
        let mut cases = Vec::new();
        for link in &block.exits {
            if let Some(crate::model::ExitCase::Const(cv)) = &link.exitcase {
                match cv {
                    crate::flowspace::model::ConstValue::Int(n) => cases.push(*n),
                    crate::flowspace::model::ConstValue::UInt(n) => cases.push(*n as i64),
                    _ => {}
                }
            }
        }
        if !cases.is_empty() {
            found = Some((var.clone(), cases));
        }
    }
    found.expect("SwitchInt on the decoded discriminant")
}

fn gc_disc_op_by_result(
    graph: &crate::model::FunctionGraph,
) -> std::collections::HashMap<u64, crate::model::OpKind> {
    let mut ops = std::collections::HashMap::new();
    for block in &graph.blocks {
        for op in &block.operations {
            if let Some(result) = &op.result {
                ops.insert(result.id(), op.kind.clone());
            }
        }
    }
    ops
}

fn gc_disc_eval_int(
    ops: &std::collections::HashMap<u64, crate::model::OpKind>,
    var: &crate::flowspace::model::Variable,
    raw_tag: i64,
) -> i64 {
    fn rec(
        ops: &std::collections::HashMap<u64, crate::model::OpKind>,
        id: u64,
        raw_tag: i64,
        seen: &mut Vec<u64>,
    ) -> i64 {
        if seen.contains(&id) {
            panic!("cycle in discriminant decode at {id}");
        }
        seen.push(id);
        let kind = ops.get(&id).unwrap_or_else(|| {
            panic!("discriminant decode reads undefined var {id}");
        });
        let value = match kind {
            crate::model::OpKind::ConstInt(n) => *n,
            crate::model::OpKind::FieldRead { field, .. } if field.name == "__discriminant" => {
                raw_tag
            }
            crate::model::OpKind::BinOp { op, lhs, rhs, .. } => {
                let a = rec(ops, lhs.id(), raw_tag, seen);
                let b = rec(ops, rhs.id(), raw_tag, seen);
                match op.as_str() {
                    "sub" => a.wrapping_sub(b),
                    "add" => a.wrapping_add(b),
                    "mul" => a.wrapping_mul(b),
                    "and" => a & b,
                    "eq" => i64::from((a as u64) == (b as u64)),
                    "uint_le" => i64::from((a as u64) <= (b as u64)),
                    other => panic!("unexpected decode op {other}"),
                }
            }
            other => panic!("unexpected decode producer {other:?}"),
        };
        seen.pop();
        value
    }
    rec(ops, var.id(), raw_tag, &mut Vec::new())
}

/// Each receiver that reaches a `Vec` — an inline field, a `&mut Vec`
/// local, and a pointer loaded out of `Box<Vec<_>>` — becomes a getfield
/// of the buffer word. A declared virtualizable array is not a receiver
/// this helper is given: the caller keeps the vable array op.
#[test]
fn vec_index_retargets_each_receiver_shape() {
    use crate::model::{FieldDescriptor, FunctionGraph, OpKind, ValueType, VecFieldPart};

    fn input(graph: &mut FunctionGraph, name: &str) -> crate::flowspace::model::Variable {
        graph
            .push_op_var(
                graph.startblock,
                OpKind::Input {
                    name: name.into(),
                    ty: ValueType::Ref(None),
                    class_root: None,
                    param: None,
                },
                true,
            )
            .expect("input")
    }

    fn field_part(graph: &FunctionGraph, var: &crate::flowspace::model::Variable) -> VecFieldPart {
        graph
            .blocks
            .iter()
            .flat_map(|block| block.operations.iter())
            .find_map(|op| match &op.kind {
                OpKind::FieldRead { field, .. } if op.result.as_ref() == Some(var) => {
                    field.vec_part
                }
                _ => None,
            })
            .expect("vec part")
    }

    let mut inline = FunctionGraph::new("inline_vec_field");
    let frame = input(&mut inline, "frame");
    let stack = inline
        .push_op_var(
            inline.startblock,
            OpKind::FieldRead {
                base: frame,
                field: FieldDescriptor::new("stack", Some("Vm".into())).with_inline_vec(true),
                ty: ValueType::Ref(None),
                pure: false,
            },
            true,
        )
        .expect("stack field");
    let bb = inline.startblock;
    let buf = super::retarget_vec_operand(&mut inline, bb, &stack, VecFieldPart::Buf);
    assert_ne!(buf, stack, "inline field keeps the original read");
    assert!(
        inline
            .blocks
            .iter()
            .flat_map(|block| block.operations.iter())
            .any(|op| {
                matches!(
                    &op.kind,
                    OpKind::FieldRead { field, .. }
                        if op.result.as_ref() == Some(&stack)
                            && field.inline_vec
                            && field.vec_part.is_none()
                )
            }),
        "the shared field read stays the whole Vec"
    );
    assert_eq!(field_part(&inline, &buf), VecFieldPart::Buf);

    let mut local = FunctionGraph::new("vec_local");
    let arg = input(&mut local, "v");
    let bb = local.startblock;
    let buf = super::retarget_vec_operand(&mut local, bb, &arg, VecFieldPart::Buf);
    assert_ne!(buf, arg);
    match &local.blocks[0].operations.last().unwrap().kind {
        OpKind::FieldRead { base, field, .. } => {
            assert_eq!(base, &arg, "&mut Vec local");
            assert_eq!(field.owner_root.as_deref(), Some("alloc::vec::Vec"));
            assert_eq!(field.vec_part, Some(VecFieldPart::Buf));
        }
        other => panic!("local receiver must getfield the buffer, got {other:?}"),
    }

    let mut boxed = FunctionGraph::new("box_vec");
    let frame = input(&mut boxed, "frame");
    let words = boxed
        .push_op_var(
            boxed.startblock,
            OpKind::FieldRead {
                base: frame,
                field: FieldDescriptor::new("operand_words", Some("GrainFrame".into())),
                ty: ValueType::Ref(None),
                pure: false,
            },
            true,
        )
        .expect("box pointer");
    let bb = boxed.startblock;
    let buf = super::retarget_vec_operand(&mut boxed, bb, &words, VecFieldPart::Len);
    assert_ne!(buf, words);
    match &boxed.blocks[0].operations.last().unwrap().kind {
        OpKind::FieldRead { base, field, .. } => {
            assert_eq!(base, &words, "Box<Vec> pointer");
            assert_eq!(field.vec_part, Some(VecFieldPart::Len));
            assert_eq!(field.name, "len");
        }
        other => panic!("box receiver must getfield the length word, got {other:?}"),
    }
}

/// `Vec::set_len` is `l.length = n`. An inline field keeps the owner;
/// a standalone receiver names `alloc::vec::Vec.len` so fielddescrof
/// can attach the Vec SizeDescr (`descr.py` `parent_descr`).
#[test]
fn vec_set_len_write_keeps_the_struct_owner() {
    use crate::model::{FieldDescriptor, FunctionGraph, OpKind, ValueType, VecFieldPart};

    let mut inline = FunctionGraph::new("inline_vec_set_len");
    let frame = inline
        .push_op_var(
            inline.startblock,
            OpKind::Input {
                name: "frame".into(),
                ty: ValueType::Ref(None),
                class_root: None,
                param: None,
            },
            true,
        )
        .expect("frame");
    let stack = inline
        .push_op_var(
            inline.startblock,
            OpKind::FieldRead {
                base: frame.clone(),
                field: FieldDescriptor::new("stack", Some("Vm".into())).with_inline_vec(true),
                ty: ValueType::Ref(None),
                pure: false,
            },
            true,
        )
        .expect("stack");
    let n = inline
        .push_op_var(inline.startblock, OpKind::ConstInt(0), true)
        .expect("n");
    match super::vec_set_len_write(&inline, &stack, n.clone()) {
        Some(OpKind::FieldWrite { base, field, .. }) => {
            assert_eq!(base, frame);
            assert_eq!(field.owner_root.as_deref(), Some("Vm"));
            assert_eq!(field.name, "stack");
            assert_eq!(field.vec_part, Some(VecFieldPart::Len));
        }
        other => panic!("inline set_len must write the owner field, got {other:?}"),
    }

    let mut local = FunctionGraph::new("vec_local_set_len");
    let arg = local
        .push_op_var(
            local.startblock,
            OpKind::Input {
                name: "v".into(),
                ty: ValueType::Ref(None),
                class_root: None,
                param: None,
            },
            true,
        )
        .expect("v");
    assert!(
        super::vec_set_len_write(&local, &arg, n).is_none(),
        "standalone Vec::set_len is not ll_set_length"
    )
}

/// `let v = &mut frame.items; let n = v.len(); v[0]` binds the inline
/// field once. Each use gets its own component read; neither read is
/// stacked on the other.
#[test]
fn shared_inline_vec_len_and_index_keep_the_field_read() {
    use crate::model::{FieldDescriptor, FunctionGraph, OpKind, ValueType, VecFieldPart};

    let mut graph = FunctionGraph::new("shared_inline_vec");
    let frame = graph
        .push_op_var(
            graph.startblock,
            OpKind::Input {
                name: "frame".into(),
                ty: ValueType::Ref(None),
                class_root: None,
                param: None,
            },
            true,
        )
        .expect("frame");
    let v = graph
        .push_op_var(
            graph.startblock,
            OpKind::FieldRead {
                base: frame.clone(),
                field: FieldDescriptor::new("items", Some("Frame".into())).with_inline_vec(true),
                ty: ValueType::Ref(None),
                pure: false,
            },
            true,
        )
        .expect("items");
    let bb = graph.startblock;
    let len = super::retarget_vec_operand(&mut graph, bb, &v, VecFieldPart::Len);
    let elem = super::retarget_vec_operand(&mut graph, bb, &v, VecFieldPart::Buf);
    assert_ne!(len, v);
    assert_ne!(elem, v);
    assert_ne!(len, elem);
    let mut component_bases = Vec::new();
    let mut original_intact = false;
    for op in graph
        .blocks
        .iter()
        .flat_map(|block| block.operations.iter())
    {
        match &op.kind {
            OpKind::FieldRead {
                base, field, ty, ..
            } if op.result.as_ref() == Some(&v) => {
                original_intact = field.inline_vec
                    && field.vec_part.is_none()
                    && field.name == "items"
                    && base == &frame;
                let _ = ty;
            }
            OpKind::FieldRead {
                base, field, ty, ..
            } if op.result.as_ref() == Some(&len) || op.result.as_ref() == Some(&elem) => {
                assert_eq!(
                    base, &frame,
                    "component read uses the struct, not a Vec word"
                );
                assert_eq!(field.name, "items");
                assert!(field.inline_vec);
                assert_ne!(base, &len);
                assert_ne!(base, &elem);
                component_bases.push((field.vec_part, ty.clone()));
            }
            _ => {}
        }
    }
    assert!(
        original_intact,
        "original field read must survive both uses"
    );
    assert_eq!(
        component_bases,
        vec![
            (Some(VecFieldPart::Len), ValueType::Int),
            (Some(VecFieldPart::Buf), ValueType::Int),
        ]
    );
}

#[test]
fn gcref_field_cast_to_tuple_graph_annotates_sometuple_and_pos0_list() {
    // Synthetic graph, not LLBC-backed: Input(GCREF) then unerase
    // marker then `__pos_0` FieldRead (`rtuple.py` `rtype_getitem`).
    use crate::annotator::annrpython::RPythonAnnotator;
    use crate::annotator::model::SomeValue;
    use crate::model::{FieldDescriptor, FunctionGraph, OpKind, ValueType};
    use crate::translator::rtyper::call_registry::CallRegistry;
    use crate::translator::rtyper::flowspace_adapter::function_graph_to_flowspace;

    // Multi-word Vec items project to SomeList. Production kwargs
    // `Vec<*mut PyObject>` is one-word and projects to SomeRustVec
    // (`rust_vec_item_kind_for_spelling`); the lowering tests above
    // keep that spelling.
    let tuple_root = "Tuple<Vec<String>,Vec<String>>";
    let mut graph = FunctionGraph::new("kwargs_unerase");
    let entry = graph.startblock;
    let dstorage = graph
        .push_op_var(
            entry,
            OpKind::Input {
                name: "dstorage".to_string(),
                ty: ValueType::Ref(None),
                class_root: Some("GCREF".to_string()),
                param: None,
            },
            true,
        )
        .expect("input");
    graph.push_inputarg_var(entry, dstorage.clone());
    let unerased = graph
        .push_op_var(
            entry,
            crate::model::cast_instance_call(tuple_root, dstorage),
            true,
        )
        .expect("cast");
    let item0 = graph
        .push_op_var(
            entry,
            OpKind::FieldRead {
                base: unerased,
                field: FieldDescriptor::new("__pos_0", Some(tuple_root.to_string())),
                ty: ValueType::Ref(None),
                pure: false,
            },
            true,
        )
        .expect("pos_0");
    graph.set_return(entry, Some(item0));

    let marker = graph_ops(&graph)
        .iter()
        .find_map(|op| crate::model::cast_instance_root(&op.kind));
    assert_eq!(marker, Some(tuple_root));

    let ann = RPythonAnnotator::new(None, None, None, false);
    let registry = CallRegistry::new(ann.bookkeeper.clone());
    let lifted = function_graph_to_flowspace(&graph, &registry).expect("lift unerase graph");
    crate::translator::simplify::simplify_graph(&lifted.graph.borrow(), None);
    let start = lifted.graph.borrow().startblock.clone();
    let n_inputs = start.borrow().inputargs.len();
    let gcref = crate::translator::rtyper::llannotation::lltype_to_annotation(
        crate::translator::rtyper::lltypesystem::lltype::GCREF.clone(),
    );
    let cells: Vec<Option<SomeValue>> = (0..n_inputs).map(|_| Some(gcref.clone())).collect();
    ann.addpendingblock(&lifted.graph, &start, &cells);
    ann.complete_pending_blocks()
        .expect("GCREF unerase then getitem(0) must annotate");
    let ret = lifted.graph.borrow().getreturnvar();
    let s_ret = ann.binding(&ret);
    assert!(
        matches!(s_ret, SomeValue::List(_)),
        "__pos_0 of the unerase tuple must annotate SomeList, got {s_ret:?}"
    );
}

#[test]
fn resolve_adt_field_keys_a_closure_capture_by_its_full_path() {
    use super::Lowering;
    use majit_charon_reader::ullbc::Unstructured;
    let span = serde_json::json!({"data": {
        "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
    }});
    let file = serde_json::json!({
        "charon_version": "0.1.201", "has_errors": false,
        "translated": {
            "crate_name": "fixture",
            "type_decls": [{
                "def_id": 0,
                "item_meta": {
                    "name": [
                        {"Ident": ["fixture", 0]},
                        {"Ident": ["try_dispatch_binary_special", 0]},
                        {"Ident": ["closure", 0]}
                    ],
                    "span": span, "source_text": null,
                    "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
                    "is_local": true
                },
                "kind": {"Struct": [{
                    "name": null,
                    "ty": {"Scalar": {"Integer": {"Unsigned": "Usize"}}},
                    "attr_info": {"attributes": [], "inline": null, "rename": null, "public": false}
                }]}
            }],
            "fun_decls": [], "global_decls": [], "trait_decls": [], "trait_impls": []
        }
    });
    let llbc = Llbc::from_slice(file.to_string().as_bytes()).unwrap();
    let body: Unstructured = serde_json::from_value(serde_json::json!({
        "locals": {"arg_count": 0, "locals": []}, "body": [], "span": span
    }))
    .unwrap();
    let dont_look_inside = std::collections::HashSet::new();
    let accum = super::AccumulatorFacts::build(&llbc, &body);
    let tombstoned_leaves = std::collections::HashSet::new();
    let gc_struct_ids_llbc = super::harvest_declared_gc_facts(&llbc).gc_struct_ids();
    let lowering = Lowering::new(
        &llbc,
        "fixture".into(),
        &body,
        crate::HostStaticAddrs::default(),
        &[],
        None,
        &dont_look_inside,
        crate::front::mir::empty_hint_set(),
        &tombstoned_leaves,
        &gc_struct_ids_llbc,
        super::no_immutable_fields(),
        &std::collections::HashSet::<String>::new(),
        &accum,
        &super::RootStackAnalyzer::new(&llbc, &super::RootStackState::new(&llbc)),
        false,
        false,
    )
    .unwrap();
    let base = TyRef::Other(serde_json::json!({"Adt": {"id": 0, "builtin": null}}).into());
    let payload = serde_json::json!([null, 0]);
    let (owner_root, field_name, _, _, _) = lowering
        .resolve_adt_field(&base, &payload)
        .expect("closure field projection must resolve")
        .expect("closure field projection must resolve");
    assert_eq!(field_name, "__pos_0");
    assert_eq!(
        owner_root, "try_dispatch_binary_special::closure",
        "the shared leaf `closure` is withdrawn; the field keys the full path"
    );
}

/// A raw-pointer dest whose pointee holds a GC pointer that is not in
/// `_immutable_fields_` is not an overlay. `rewrite_op_getfield` raises
/// for a non-pure `getfield_raw_r`; `ann_cast_int_to_ptr` keeps that
/// dest off `SomePtr`.
#[test]
fn dest_overlay_rejects_raw_struct_with_mutable_gc_pointer_field() {
    use super::Lowering;
    use majit_charon_reader::ullbc::Unstructured;
    let span = serde_json::json!({"data": {
        "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
    }});
    let meta = |path: &[&str]| {
        serde_json::json!({
            "name": path.iter().map(|s| serde_json::json!({"Ident": [s, 0]})).collect::<Vec<_>>(),
            "span": span.clone(),
            "source_text": null,
            "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
            "is_local": true
        })
    };
    let gc_header = serde_json::json!({
        "def_id": 0,
        "item_meta": meta(&["fixture", "pyobject", "PyObject"]),
        "kind": {"Struct": [{
            "name": "ob_refcnt",
            "ty": {"Scalar": {"Integer": {"Unsigned": "Usize"}}},
            "attr_info": null
        }]}
    });
    let holder = serde_json::json!({
        "def_id": 1,
        "item_meta": meta(&["fixture", "MutableGcHolder"]),
        "kind": {"Struct": [
            {
                "name": "_discriminant",
                "ty": {"Scalar": {"Integer": {"Signed": "Isize"}}},
                "attr_info": null
            },
            {
                "name": "w_obj",
                "ty": {"RawPtr": [adt_node(0), "Mut"]},
                "attr_info": null
            }
        ]}
    });
    let llbc = llbc_with_types("fixture", vec![gc_header, holder], vec![]);
    let body: Unstructured = serde_json::from_value(serde_json::json!({
        "locals": {"arg_count": 0, "locals": []}, "body": [], "span": span
    }))
    .unwrap();
    let dont_look_inside = std::collections::HashSet::new();
    let accum = super::AccumulatorFacts::build(&llbc, &body);
    let tombstoned_leaves = std::collections::HashSet::new();
    let gc_struct_ids = super::harvest_declared_gc_facts(&llbc).gc_struct_ids();
    let lowering = Lowering::new(
        &llbc,
        "fixture".into(),
        &body,
        crate::HostStaticAddrs::default(),
        &[],
        None,
        &dont_look_inside,
        crate::front::mir::empty_hint_set(),
        &tombstoned_leaves,
        &gc_struct_ids,
        super::no_immutable_fields(),
        &std::collections::HashSet::<String>::new(),
        &accum,
        &super::RootStackAnalyzer::new(&llbc, &super::RootStackState::new(&llbc)),
        false,
        false,
    )
    .unwrap();
    let dest = TyRef::Other(serde_json::json!({"RawPtr": [adt_node(1), "Const"]}).into());
    assert!(
        lowering
            .dest_overlay_ptr_lltype(
                &dest,
                crate::translator::rtyper::lltypesystem::lltype::GcKind::Raw,
            )
            .is_none(),
        "a mutable GC pointer field must not become SomePtr overlay"
    );
}

/// `LowlevelStringHeader` is the rstr `STR` `{hash, len}` view
/// (`rstr.py` `STR` / `LLHelpers.ll_strlen`). Dest overlay must not
/// recast it as a raw `SomePtr`; the 2-arg `cast_int_to_ptr` would
/// survive as CallMayForce inside a transparent helper.
#[test]
fn dest_overlay_rejects_lowlevel_string_header() {
    use super::Lowering;
    use majit_charon_reader::ullbc::Unstructured;
    let span = serde_json::json!({"data": {
        "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
    }});
    let meta = |path: &[&str]| {
        serde_json::json!({
            "name": path.iter().map(|s| serde_json::json!({"Ident": [s, 0]})).collect::<Vec<_>>(),
            "span": span.clone(),
            "source_text": null,
            "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
            "is_local": true
        })
    };
    let header = serde_json::json!({
        "def_id": 0,
        "item_meta": meta(&["pyre_object", "lowlevel_string", "LowlevelStringHeader"]),
        "kind": {"Struct": [
            {
                "name": "hash",
                "ty": {"Scalar": {"Integer": {"Signed": "Isize"}}},
                "attr_info": null
            },
            {
                "name": "length",
                "ty": {"Scalar": {"Integer": {"Unsigned": "Usize"}}},
                "attr_info": null
            }
        ]}
    });
    let llbc = llbc_with_types("fixture", vec![header], vec![]);
    let body: Unstructured = serde_json::from_value(serde_json::json!({
        "locals": {"arg_count": 0, "locals": []}, "body": [], "span": span
    }))
    .unwrap();
    let dont_look_inside = std::collections::HashSet::new();
    let accum = super::AccumulatorFacts::build(&llbc, &body);
    let tombstoned_leaves = std::collections::HashSet::new();
    let gc_struct_ids = super::harvest_declared_gc_facts(&llbc).gc_struct_ids();
    let lowering = Lowering::new(
        &llbc,
        "fixture".into(),
        &body,
        crate::HostStaticAddrs::default(),
        &[],
        None,
        &dont_look_inside,
        crate::front::mir::empty_hint_set(),
        &tombstoned_leaves,
        &gc_struct_ids,
        super::no_immutable_fields(),
        &std::collections::HashSet::<String>::new(),
        &accum,
        &super::RootStackAnalyzer::new(&llbc, &super::RootStackState::new(&llbc)),
        false,
        false,
    )
    .unwrap();
    let dest = TyRef::Other(serde_json::json!({"RawPtr": [adt_node(0), "Const"]}).into());
    assert!(
        lowering
            .dest_overlay_ptr_lltype(
                &dest,
                crate::translator::rtyper::lltypesystem::lltype::GcKind::Raw,
            )
            .is_none(),
        "LowlevelStringHeader is Ptr(STR), not a raw overlay SomePtr"
    );
}

/// `*mut ffi_cif` is a raw overlay even when `arg_types` is `*mut *mut
/// ffi_type` (`rffi.py` `VOIDPP` / `clibffi.py` `FFI_CIFP`). Nested C
/// pointers are one address word; they must not drop the dest off
/// `ann_cast_int_to_ptr`.
#[test]
fn dest_overlay_accepts_c_struct_with_nested_raw_pointers() {
    use super::Lowering;
    use crate::translator::rtyper::lltypesystem::lltype::{GcKind, LowLevelType, PtrTarget};
    use majit_charon_reader::ullbc::Unstructured;
    let span = serde_json::json!({"data": {
        "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
    }});
    let meta = |path: &[&str]| {
        serde_json::json!({
            "name": path.iter().map(|s| serde_json::json!({"Ident": [s, 0]})).collect::<Vec<_>>(),
            "span": span.clone(),
            "source_text": null,
            "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
            "is_local": true
        })
    };
    let mut ffi_type = serde_json::json!({
        "def_id": 1,
        "item_meta": meta(&["libffi_sys", "ffi_type"]),
        "kind": {"Struct": [{
            "name": "size",
            "ty": {"Scalar": {"Integer": {"Unsigned": "Usize"}}},
            "attr_info": null
        }]}
    });
    ffi_type["layout"] = c_layout();
    let mut cif = serde_json::json!({
        "def_id": 0,
        "item_meta": meta(&["libffi_sys", "ffi_cif"]),
        "kind": {"Struct": [
            {
                "name": "abi",
                "ty": {"Scalar": {"Integer": {"Signed": "I64"}}},
                "attr_info": null
            },
            {
                "name": "arg_types",
                "ty": {"RawPtr": [{"RawPtr": [adt_node(1), "Mut"]}, "Mut"]},
                "attr_info": null
            },
            {
                "name": "rtype",
                "ty": {"RawPtr": [adt_node(1), "Mut"]},
                "attr_info": null
            }
        ]}
    });
    cif["layout"] = c_layout();
    let llbc = llbc_with_types("fixture", vec![cif, ffi_type], vec![]);
    let body: Unstructured = serde_json::from_value(serde_json::json!({
        "locals": {"arg_count": 0, "locals": []}, "body": [], "span": span
    }))
    .unwrap();
    let dont_look_inside = std::collections::HashSet::new();
    let accum = super::AccumulatorFacts::build(&llbc, &body);
    let tombstoned_leaves = std::collections::HashSet::new();
    let gc_struct_ids = super::harvest_declared_gc_facts(&llbc).gc_struct_ids();
    let lowering = Lowering::new(
        &llbc,
        "fixture".into(),
        &body,
        crate::HostStaticAddrs::default(),
        &[],
        None,
        &dont_look_inside,
        crate::front::mir::empty_hint_set(),
        &tombstoned_leaves,
        &gc_struct_ids,
        super::no_immutable_fields(),
        &std::collections::HashSet::<String>::new(),
        &accum,
        &super::RootStackAnalyzer::new(&llbc, &super::RootStackState::new(&llbc)),
        false,
        false,
    )
    .unwrap();
    let dest = TyRef::Other(serde_json::json!({"RawPtr": [adt_node(0), "Mut"]}).into());
    let ptr_ty = lowering
        .dest_overlay_ptr_lltype(&dest, GcKind::Raw)
        .expect("ffi_cif dest is a raw overlay");
    let LowLevelType::Ptr(ptr) = ptr_ty else {
        panic!("overlay is Ptr(Struct), got {ptr_ty:?}");
    };
    let PtrTarget::Struct(st) = &ptr.TO else {
        panic!("overlay TO is Struct, got {:?}", ptr.TO);
    };
    assert_eq!(st._gckind, GcKind::Raw);
}

#[test]
fn push_direct_ptradd_emits_the_lltype_helper() {
    let mut graph = FunctionGraph::new("test");
    let entry = graph.startblock;
    let ptr = graph
        .push_op_var(entry, OpKind::ConstRefAddr(0x1000), true)
        .expect("pointer value");
    FunctionGraph::set_concretetype_of_inline(&ptr, crate::model::ConcreteType::Signed);
    let before = ptr.concretetype();
    let count = graph
        .push_op_var(entry, OpKind::ConstInt(8), true)
        .expect("count");
    let result = push_direct_ptradd(
        &mut graph,
        entry,
        ptr.clone(),
        count.clone(),
        &crate::translator::rtyper::lltypesystem::lltype::LowLevelType::Char,
    );
    assert_eq!(
        FunctionGraph::concretetype_of(&result),
        crate::model::ConcreteType::Signed,
        "direct_ptradd result is a raw pointer (int kind)"
    );
    match &graph.block(entry).operations.last().unwrap().kind {
        OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            args,
            result_ty: ValueType::Int,
        } if segments.last().map(String::as_str) == Some("direct_ptradd") => {
            assert_eq!(ptr.concretetype(), before, "caller concretetype stays put");
            let crate::model::LinkArg::Value(got) = &args[0] else {
                panic!("pointer operand must be a variable, got {:?}", args[0]);
            };
            assert_ne!(got, &ptr, "a different item type needs a fresh variable");
            assert_eq!(args[1], crate::model::LinkArg::Value(count));
        }
        other => panic!("expected direct_ptradd call, got {other:?}"),
    }
}

/// A GC / classdef-less pointer fed to `direct_ptradd` is `rffi.cast`
/// onto `CArrayPtr` (`cast_ptr_to_int` then `cast_int_to_ptr`) so
/// `ann_direct_ptradd` sees `SomePtr`. `cast_ptr_to_int` alone would
/// make the operand `Integer`.
#[test]
fn push_direct_ptradd_rffi_casts_a_gc_pointer_operand() {
    let mut graph = FunctionGraph::new("test");
    let entry = graph.startblock;
    let ptr = graph
        .push_op_var(entry, OpKind::ConstRefAddr(0x1000), true)
        .expect("gc pointer");
    let count = graph
        .push_op_var(entry, OpKind::ConstInt(8), true)
        .expect("count");
    let result = push_direct_ptradd(
        &mut graph,
        entry,
        ptr.clone(),
        count,
        &crate::translator::rtyper::lltypesystem::lltype::LowLevelType::Signed,
    );
    let ops = &graph.block(entry).operations;
    let leaves: Vec<&str> = ops
        .iter()
        .filter_map(|op| match &op.kind {
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } => segments.last().map(String::as_str),
            _ => None,
        })
        .collect();
    assert!(
        leaves.contains(&"cast_ptr_to_int"),
        "rffi.cast starts at cast_ptr_to_int, got {leaves:?}"
    );
    assert!(
        leaves.contains(&"cast_int_to_ptr"),
        "rffi.cast ends at cast_int_to_ptr, got {leaves:?}"
    );
    let raw = ops
        .iter()
        .find_map(|op| match &op.kind {
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                args,
                ..
            } if segments.last().map(String::as_str) == Some("cast_int_to_ptr") => {
                assert_eq!(
                    args.len(),
                    2,
                    "rffi.cast emits cast_int_to_ptr(PTRTYPE, int)"
                );
                assert!(
                    matches!(
                        &args[0],
                        crate::model::LinkArg::Const(c)
                            if matches!(
                                c.value,
                                crate::flowspace::model::ConstValue::LowLevelType(_)
                            )
                    ),
                    "PtrT is the CArrayPtr constant, got {:?}",
                    args[0]
                );
                op.result.clone()
            }
            _ => None,
        })
        .expect("cast_int_to_ptr result");
    let call = ops.last().unwrap();
    match &call.kind {
        OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            args,
            result_ty: ValueType::Int,
        } if segments.last().map(String::as_str) == Some("direct_ptradd") => {
            assert_eq!(args[0], crate::model::LinkArg::Value(raw));
            assert_ne!(args[0], crate::model::LinkArg::Value(ptr));
            assert_eq!(call.result.as_ref(), Some(&result));
        }
        other => panic!("expected pointer direct_ptradd, got {other:?}"),
    }
}

#[test]
fn unused_push_cast_ptr_to_int_is_dropped() {
    let mut graph = FunctionGraph::new("test");
    let entry = graph.startblock;
    let ptr = graph
        .push_op_var(entry, OpKind::ConstRefAddr(0x1000), true)
        .expect("pointer value");
    let _signed = push_cast_ptr_to_int(&mut graph, entry, ptr);
    crate::model::prune_dead_phis(&mut graph);
    let leftover = leftover_cast_ptr_to_int_summaries(&graph);
    assert!(
        leftover.is_empty(),
        "unread cast_ptr_to_int is CanRemove, leftover={leftover:?}"
    );
}

#[test]
fn push_cast_ptr_to_int_emits_the_lltype_helper() {
    let mut graph = FunctionGraph::new("test");
    let entry = graph.startblock;
    let ptr = graph
        .push_op_var(entry, OpKind::ConstRefAddr(0x1000), true)
        .expect("pointer value");
    let signed = push_cast_ptr_to_int(&mut graph, entry, ptr.clone());
    assert_eq!(
        FunctionGraph::concretetype_of(&signed),
        crate::model::ConcreteType::Signed,
        "rbuiltin.py rtype_cast_ptr_to_int resulttype is Signed"
    );
    match &graph.block(entry).operations.last().unwrap().kind {
        OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            args,
            result_ty: ValueType::Int,
        } if segments.last().map(String::as_str) == Some("cast_ptr_to_int") => {
            assert_eq!(args, &vec![ptr]);
        }
        other => panic!("expected cast_ptr_to_int call, got {other:?}"),
    }
    assert_eq!(
        graph
            .block(entry)
            .operations
            .last()
            .unwrap()
            .result
            .as_ref(),
        Some(&signed)
    );
}

/// `*mut UnicodeValueStorage as i64` (`w_str_from_storage`) is Str→Int,
/// not Ref→Int. `rbuiltin.py gen_cast` Ptr→Signed is `cast_ptr_to_int`
/// for the whole `'ref'` bank (`Ref` / `Str` / `StringBuilder`).
#[test]
fn gc_ptr_to_signed_covers_str_and_stringbuilder() {
    assert_eq!(
        tuple_field_value_type("UnicodeValueStorage"),
        ValueType::Str
    );
    assert_eq!(tuple_field_value_type("Utf8Str"), ValueType::Str);
    for src in [
        ValueType::Ref(None),
        ValueType::Ref(Some("PyObject".into())),
        ValueType::Str,
        ValueType::StringBuilder,
    ] {
        assert!(value_type_is_gc_ptr(&src), "{src:?}");
        assert!(
            gc_ptr_to_signed(Some(&src), &ValueType::Int),
            "{src:?} → Int"
        );
        assert!(
            !gc_ptr_to_signed(Some(&src), &ValueType::Unsigned),
            "{src:?} → Unsigned is ptr→Unsigned, not ptr2int"
        );
    }
    for src in [
        ValueType::Int,
        ValueType::Unsigned,
        ValueType::Float,
        ValueType::Bool,
    ] {
        assert!(!value_type_is_gc_ptr(&src), "{src:?}");
        assert!(!gc_ptr_to_signed(Some(&src), &ValueType::Int), "{src:?}");
    }
    assert!(!gc_ptr_to_signed(None, &ValueType::Int));
    let mut graph = FunctionGraph::new("str_as_i64");
    let entry = graph.startblock;
    let ptr = graph
        .push_op_var(entry, OpKind::ConstRefAddr(0x2000), true)
        .expect("string pointer");
    assert!(gc_ptr_to_signed(Some(&ValueType::Str), &ValueType::Int));
    let signed = push_cast_ptr_to_int(&mut graph, entry, ptr.clone());
    match &graph.block(entry).operations.last().unwrap().kind {
        OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            args,
            result_ty: ValueType::Int,
        } if segments.last().map(String::as_str) == Some("cast_ptr_to_int") => {
            assert_eq!(args, &vec![ptr]);
            assert_eq!(segments[segments.len() - 2], "lltype");
        }
        other => panic!("Str→Int must emit lltype.cast_ptr_to_int, got {other:?}"),
    }
    assert_eq!(
        FunctionGraph::concretetype_of(&signed),
        crate::model::ConcreteType::Signed
    );
}

#[test]
fn pointer_to_usize_cast_keeps_rpython_signed_then_unsigned_sequence() {
    let mut graph = FunctionGraph::new("test");
    let entry = graph.startblock;
    let ptr = graph
        .push_op_var(entry, OpKind::ConstRefAddr(0x1000), true)
        .expect("pointer value");

    let (retype, result) = push_ptr_to_unsigned_cast(&mut graph, entry, ptr.clone());
    graph
        .block_mut(entry)
        .operations
        .push(crate::model::SpaceOperation {
            result: Some(result.clone()),
            kind: retype,
        });

    let ops = &graph.block(entry).operations;
    let (signed, signed_arg) = match &ops[1] {
        crate::model::SpaceOperation {
            result: Some(signed),
            kind:
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    args,
                    result_ty: ValueType::Int,
                },
        } if segments.last().map(String::as_str) == Some("cast_ptr_to_int") => (signed, &args[0]),
        other => panic!("first cast must be Signed cast_ptr_to_int: {other:?}"),
    };
    assert_eq!(signed_arg, &ptr);
    match &ops[2] {
        crate::model::SpaceOperation {
            result: Some(actual_result),
            kind:
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    args,
                    result_ty: ValueType::Unsigned,
                },
        } if segments.last().map(String::as_str) == Some("r_uint") => {
            assert_eq!(actual_result, &result);
            assert_eq!(&args[0], signed);
        }
        other => panic!("second cast must retype to Unsigned with r_uint: {other:?}"),
    }
}

/// `look_inside_iff` (`rlib/jit.py`) emits a `dont_look_inside` trampoline
/// that returns the same `Vec` as the original. Lowering records the
/// `*mut Vec<…>` container root `project_rust_vec` reads. The `i64`
/// FUNC.RESULT token is stamped later by `SemanticFunctionHeader` (`getkind`
/// of the raw header is `int`); the marker set is what makes that stamp
/// unconditional.
#[test]
fn look_inside_iff_vec_trampoline_records_rust_vec_root() {
    let path = crate::runtime_names::artifacts::MAJIT_RLIB_ULLBC;
    let llbc = crate::test_support::load_ullbc(path);
    crate::test_support::with_lowering(llbc, |context| {
        let opaque = super::dont_look_inside_set_of(llbc);
        for (name, root) in [
            (
                "majit_rlib::lltypesystem::rvec::ll_vec_alloc_and_set_nonnull_r_trampoline",
                "*mut Vec<GCREF>",
            ),
            (
                "majit_rlib::lltypesystem::rvec::ll_vec_alloc_and_set_nonnull_i_trampoline",
                "*mut Vec<usize>",
            ),
            (
                "majit_rlib::lltypesystem::rvec::ll_vec_alloc_and_set_nonnull_f_trampoline",
                "*mut Vec<f64>",
            ),
        ] {
            let fd = llbc
                .iter_local_fns()
                .find(|fd| fd.item_meta.name_path_str() == name)
                .unwrap_or_else(|| panic!("{name} in majit-rlib LLBC"));
            let policy = super::strip_crate_prefix(name);
            assert!(
                opaque.contains(&policy),
                "{policy} is the dont_look_inside trampoline"
            );
            let graph =
                super::lower_fun_decl(context, fd).unwrap_or_else(|e| panic!("lower {name}: {e}"));
            assert_eq!(graph.return_container_root.as_deref(), Some(root), "{name}");
        }
    });
}

#[test]
fn harden_withdraws_shape_divergent_bare_alias_and_tombstones_origin() {
    let mut reg = crate::front::semantic::StructFieldRegistry::default();
    let a = rows(&[("handlerposition", "usize")]);
    let b = rows(&[
        ("valuestackdepth", "usize"),
        ("previous", "*mut FrameBlock"),
    ]);
    reg.fields.insert(
        "pyre_interpreter::pyopcode::FrameBlock".to_string(),
        a.clone(),
    );
    reg.fields
        .insert("pyre_interpreter::pyframe::FrameBlock".to_string(), b);
    // last-decl-wins bare alias as the dual-publish would leave it
    reg.fields.insert("FrameBlock".to_string(), a);
    let mut origins = std::collections::HashMap::new();
    // first-decl-wins origin as `or_insert` would leave it
    origins.insert("FrameBlock".to_string(), "pyopcode".to_string());
    let mut enums = std::collections::HashMap::new();

    harden_duplicate_leaf_metadata(&mut reg, &mut origins, &mut enums, None);

    assert!(
        !reg.fields.contains_key("FrameBlock"),
        "shape-divergent duplicate leaf must lose its bare alias"
    );
    assert!(
        reg.fields
            .contains_key("pyre_interpreter::pyopcode::FrameBlock")
    );
    assert!(
        reg.fields
            .contains_key("pyre_interpreter::pyframe::FrameBlock")
    );
    assert_eq!(
        origins.get("FrameBlock").map(String::as_str),
        Some(""),
        "module-divergent duplicate leaf origin must be tombstoned"
    );
}

#[test]
fn harden_keeps_alias_for_equal_shape_same_module_duplicates() {
    let mut reg = crate::front::semantic::StructFieldRegistry::default();
    let shape = rows(&[("x", "i64")]);
    reg.fields
        .insert("pyre_object::eval::Point".to_string(), shape.clone());
    reg.fields
        .insert("jit_artifact::eval::Point".to_string(), shape.clone());
    reg.fields.insert("Point".to_string(), shape.clone());
    let mut origins = std::collections::HashMap::new();
    origins.insert("Point".to_string(), "eval".to_string());
    let mut enums = std::collections::HashMap::new();

    harden_duplicate_leaf_metadata(&mut reg, &mut origins, &mut enums, None);

    assert_eq!(reg.fields.get("Point"), Some(&shape));
    assert_eq!(origins.get("Point").map(String::as_str), Some("eval"));
}

#[test]
fn harden_deduplicates_full_and_canonical_aliases_by_struct_identity() {
    let mut reg = crate::front::semantic::StructFieldRegistry::default();
    let shape = rows(&[("ob_header", "PyObject"), ("value", "*mut Wtf8Buf")]);
    let full = "pyre_object::unicodeobject::W_UnicodeObject";
    let canonical = "unicodeobject::W_UnicodeObject";
    reg.fields.insert(full.to_string(), shape.clone());
    reg.fields.insert(canonical.to_string(), shape.clone());
    reg.fields
        .insert("W_UnicodeObject".to_string(), shape.clone());
    let mut origins = std::collections::HashMap::new();
    origins.insert("W_UnicodeObject".to_string(), "unicodeobject".to_string());
    let mut enums = std::collections::HashMap::new();
    let sid = majit_ir::descr::StructId::from_canonical(canonical);
    let ids = std::collections::HashMap::from([
        (full.to_string(), Some(sid)),
        (canonical.to_string(), Some(sid)),
        ("W_UnicodeObject".to_string(), Some(sid)),
    ]);

    harden_duplicate_leaf_metadata(&mut reg, &mut origins, &mut enums, Some(&ids));

    assert_eq!(reg.fields.get("W_UnicodeObject"), Some(&shape));
    assert_eq!(
        origins.get("W_UnicodeObject").map(String::as_str),
        Some("unicodeobject"),
        "two spellings of one StructId must not tombstone its origin"
    );
}

#[test]
fn harden_withdraws_discriminant_divergent_bare_enum_alias() {
    let mut reg = crate::front::semantic::StructFieldRegistry::default();
    let mut origins = std::collections::HashMap::new();
    let map_a: std::collections::HashMap<i64, String> =
        [(0, "Continue".to_string()), (1, "Break".to_string())].into();
    let map_b: std::collections::HashMap<i64, String> = [(0, "Return".to_string())].into();
    let same_as_a = map_a.clone();
    let mut enums = std::collections::HashMap::new();
    enums.insert("pyre_interpreter::eval::StepResult".to_string(), map_a);
    enums.insert("jit_artifact::eval::StepResult".to_string(), map_b);
    // silent-winner bare alias as the dual-publish would leave it
    enums.insert("StepResult".to_string(), same_as_a.clone());
    enums.insert("pyre_object::flow::Verdict".to_string(), same_as_a.clone());
    enums.insert("jit_artifact::flow::Verdict".to_string(), same_as_a.clone());
    enums.insert("Verdict".to_string(), same_as_a.clone());
    // The `__discriminant`-only base rows as the enum arm registers
    // them — shape-identical across enums, so only the discriminant
    // divergence above can adjudicate the bare alias.
    let disc = rows(&[("__discriminant", "i64")]);
    reg.fields.insert("StepResult".to_string(), disc.clone());
    reg.fields.insert("Verdict".to_string(), disc.clone());

    harden_duplicate_leaf_metadata(&mut reg, &mut origins, &mut enums, None);

    assert!(
        !enums.contains_key("StepResult"),
        "discriminant-divergent duplicate leaf must lose its bare alias"
    );
    assert!(enums.contains_key("pyre_interpreter::eval::StepResult"));
    assert!(enums.contains_key("jit_artifact::eval::StepResult"));
    assert_eq!(
        enums.get("Verdict"),
        Some(&same_as_a),
        "equal-map duplicates keep the alias"
    );
    // The bare enum-base row follows the discriminant signal: dropped
    // for the divergent leaf, kept for the equal-map one.
    assert!(
        !reg.fields.contains_key("StepResult"),
        "divergent enum base must lose its bare alias so it is not pre-minted as one merged class"
    );
    assert_eq!(
        reg.fields.get("Verdict"),
        Some(&disc),
        "equal-map enum base keeps its bare alias"
    );
}

#[test]
fn harden_leaves_unique_leaves_untouched() {
    let mut reg = crate::front::semantic::StructFieldRegistry::default();
    let shape = rows(&[("ob_value", "i64")]);
    reg.fields.insert(
        "pyre_object::intobject::W_IntObject".to_string(),
        shape.clone(),
    );
    reg.fields.insert("W_IntObject".to_string(), shape.clone());
    let mut origins = std::collections::HashMap::new();
    origins.insert("W_IntObject".to_string(), "intobject".to_string());
    let mut enums = std::collections::HashMap::new();

    harden_duplicate_leaf_metadata(&mut reg, &mut origins, &mut enums, None);

    assert_eq!(reg.fields.get("W_IntObject"), Some(&shape));
    assert_eq!(
        origins.get("W_IntObject").map(String::as_str),
        Some("intobject")
    );
}

#[test]
fn resolve_aggregate_adt_uses_dest_ty_generics_when_head_is_bare_id() {
    let llbc = llbc_with_types("fixture", vec![option_enum(0)], vec![]);
    let span = serde_json::json!({"data": {
        "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
    }});
    let body: super::Unstructured = serde_json::from_value(serde_json::json!({
        "locals": {"arg_count": 0, "locals": []}, "body": [], "span": span
    }))
    .unwrap();
    let dont_look_inside = std::collections::HashSet::new();
    let accum = super::AccumulatorFacts::build(&llbc, &body);
    let tombstoned = std::collections::HashSet::new();
    let gc_struct_ids_llbc = super::harvest_declared_gc_facts(&llbc).gc_struct_ids();
    let lowering = super::Lowering::new(
        &llbc,
        "fixture".into(),
        &body,
        crate::HostStaticAddrs::default(),
        &[],
        None,
        &dont_look_inside,
        crate::front::mir::empty_hint_set(),
        &tombstoned,
        &gc_struct_ids_llbc,
        super::no_immutable_fields(),
        &std::collections::HashSet::<String>::new(),
        &accum,
        &super::RootStackAnalyzer::new(&llbc, &super::RootStackState::new(&llbc)),
        false,
        false,
    )
    .unwrap();
    let kind = serde_json::json!({"Adt": [0, 1]});
    let dest = |signed: bool| {
        TyRef::Other(
            serde_json::json!({
                "Value": [7, option_adt_node(0, option_int_arg(signed))]
            })
            .into(),
        )
    };
    let owner_tail = |signed: bool| {
        let (path, leaf, _, _, _, _) = lowering
            .resolve_aggregate_adt(&kind, Some(&dest(signed)))
            .expect("Some constructor")
            .expect("Some constructor");
        assert_eq!(leaf, "Some");
        path.last().cloned().unwrap_or_default()
    };
    let usize_owner = owner_tail(false);
    let i64_owner = owner_tail(true);
    assert_eq!(usize_owner, "option::Option<usize>");
    assert_eq!(i64_owner, "option::Option<i64>");
    assert_ne!(
        usize_owner, i64_owner,
        "a bare type_id head must not intern both instantiations as Option"
    );
    let (bare_path, _, _, _, _, _) = lowering
        .resolve_aggregate_adt(&kind, None)
        .expect("presence check without dest_ty still resolves the ADT")
        .expect("presence check without dest_ty still resolves the ADT");
    assert_eq!(
        bare_path.last().map(String::as_str),
        Some("option::Option"),
        "without a dest_ty the presence check may keep the unsuffixed leaf"
    );
}

/// Try residual dest_ty spells uninhabited ok as a non-object payload
/// (`charon_type_value_to_ast_string` → `??scalar`). dest_adt with that
/// ok is still the instantiation so intern of `Result::Err` is
/// `Result<??scalar,E>::Err` (`intern_enum_variant_host` peels to the
/// carrier). A rejected dest_adt interned the bare template and
/// setattr of Break.__pos_0 was `Result::Err ∪ PyError`.
#[test]
fn resolve_aggregate_adt_result_err_dest_ty_scalar_keeps_suffix() {
    let llbc = llbc_with_types("fixture", vec![result_enum(0)], vec![]);
    let span = serde_json::json!({"data": {
        "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
    }});
    let body: super::Unstructured = serde_json::from_value(serde_json::json!({
        "locals": {"arg_count": 0, "locals": []}, "body": [], "span": span
    }))
    .unwrap();
    let dont_look_inside = std::collections::HashSet::new();
    let accum = super::AccumulatorFacts::build(&llbc, &body);
    let tombstoned = std::collections::HashSet::new();
    let gc_struct_ids_llbc = super::harvest_declared_gc_facts(&llbc).gc_struct_ids();
    let lowering = super::Lowering::new(
        &llbc,
        "fixture".into(),
        &body,
        crate::HostStaticAddrs::default(),
        &[],
        None,
        &dont_look_inside,
        crate::front::mir::empty_hint_set(),
        &tombstoned,
        &gc_struct_ids_llbc,
        super::no_immutable_fields(),
        &std::collections::HashSet::<String>::new(),
        &accum,
        &super::RootStackAnalyzer::new(&llbc, &super::RootStackState::new(&llbc)),
        false,
        false,
    )
    .unwrap();
    let kind = serde_json::json!({"Adt": [0, 1]});
    let dest = TyRef::Other(
        serde_json::json!({
            "Value": [7, result_adt_node(
                0,
                serde_json::json!(null),
                serde_json::json!({"Scalar": {"Integer": {"Signed": "I64"}}}),
            )]
        })
        .into(),
    );
    let (path, leaf, _, _, _, _) = lowering
        .resolve_aggregate_adt(&kind, Some(&dest))
        .expect("Err constructor")
        .expect("Err constructor");
    assert_eq!(leaf, "Err");
    assert_eq!(
        path.last().map(String::as_str),
        Some("result::Result<??scalar,i64>"),
        "dest_adt with residual ??scalar must intern the instantiation"
    );
    let (bare_path, _, _, _, _, _) = lowering
        .resolve_aggregate_adt(&kind, None)
        .expect("presence check without dest_ty still resolves the ADT")
        .expect("presence check without dest_ty still resolves the ADT");
    assert_eq!(
        bare_path.last().map(String::as_str),
        Some("result::Result"),
        "without a dest_ty the presence check may keep the unsuffixed leaf"
    );
}

/// Recast dest (`resolve_aggregate_adt`) and field intern
/// (`class_identity_spelling` plus suffix) spell one intern key.
#[test]
fn resolve_aggregate_adt_control_flow_continue_matches_field_intern_identity() {
    let llbc = llbc_with_types(
        "fixture",
        vec![control_flow_enum(0), option_enum(1)],
        vec![],
    );
    let span = serde_json::json!({"data": {
        "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
    }});
    let body: super::Unstructured = serde_json::from_value(serde_json::json!({
        "locals": {"arg_count": 0, "locals": []}, "body": [], "span": span
    }))
    .unwrap();
    let dont_look_inside = std::collections::HashSet::new();
    let accum = super::AccumulatorFacts::build(&llbc, &body);
    let tombstoned = std::collections::HashSet::new();
    let gc_struct_ids_llbc = super::harvest_declared_gc_facts(&llbc).gc_struct_ids();
    let lowering = super::Lowering::new(
        &llbc,
        "fixture".into(),
        &body,
        crate::HostStaticAddrs::default(),
        &[],
        None,
        &dont_look_inside,
        crate::front::mir::empty_hint_set(),
        &tombstoned,
        &gc_struct_ids_llbc,
        super::no_immutable_fields(),
        &std::collections::HashSet::<String>::new(),
        &accum,
        &super::RootStackAnalyzer::new(&llbc, &super::RootStackState::new(&llbc)),
        false,
        false,
    )
    .unwrap();
    let kind = serde_json::json!({"Adt": [0, 0]});
    let dest = TyRef::Other(
        serde_json::json!({
            "Value": [7, {
                "Adt": {
                    "id": 0,
                    "generics": {
                        "regions": [],
                        "types": [
                            option_adt_node(1, serde_json::json!({"Value": [0, "Never"]})),
                            serde_json::json!({"Scalar": {"Integer": {"Unsigned": "U8"}}})
                        ],
                        "const_generics": [],
                        "trait_refs": []
                    }
                }
            }]
        })
        .into(),
    );
    let (path, ctor, _, _, _, _) = lowering
        .resolve_aggregate_adt(&kind, Some(&dest))
        .expect("Continue constructor")
        .expect("Continue constructor");
    let recast = if path.is_empty() {
        ctor.clone()
    } else {
        format!("{}::{ctor}", path.join("::"))
    };
    let name_path = "core::ops::control_flow::ControlFlow";
    let suffix = "<Option<Never>,u8>";
    let field = format!(
        "{}{suffix}::{ctor}",
        crate::front::mir::class_identity_spelling(name_path, &tombstoned)
    );
    assert_eq!(recast, field);
    assert_eq!(
        recast,
        "ops::control_flow::ControlFlow<Option<Never>,u8>::Continue"
    );
}

fn option_unit_arg() -> serde_json::Value {
    serde_json::json!({"Adt": {
        "id": 0,
        "builtin": "Tuple",
        "generics": {"regions": [], "types": [], "const_generics": [], "trait_refs": []}
    }})
}

#[test]
fn resolve_aggregate_adt_option_unit_some_payload_is_void() {
    let llbc = llbc_with_types("fixture", vec![option_enum(0)], vec![]);
    let span = serde_json::json!({"data": {
        "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
    }});
    let body: super::Unstructured = serde_json::from_value(serde_json::json!({
        "locals": {"arg_count": 0, "locals": []}, "body": [], "span": span
    }))
    .unwrap();
    let dont_look_inside = std::collections::HashSet::new();
    let accum = super::AccumulatorFacts::build(&llbc, &body);
    let tombstoned = std::collections::HashSet::new();
    let gc_struct_ids_llbc = super::harvest_declared_gc_facts(&llbc).gc_struct_ids();
    let lowering = super::Lowering::new(
        &llbc,
        "fixture".into(),
        &body,
        crate::HostStaticAddrs::default(),
        &[],
        None,
        &dont_look_inside,
        crate::front::mir::empty_hint_set(),
        &tombstoned,
        &gc_struct_ids_llbc,
        super::no_immutable_fields(),
        &std::collections::HashSet::<String>::new(),
        &accum,
        &super::RootStackAnalyzer::new(&llbc, &super::RootStackState::new(&llbc)),
        false,
        false,
    )
    .unwrap();
    let kind = serde_json::json!({"Adt": [0, 1]});
    let dest = TyRef::Other(
        serde_json::json!({
            "Value": [7, option_adt_node(0, option_unit_arg())]
        })
        .into(),
    );
    let (_path, leaf, fields, _, _, _) = lowering
        .resolve_aggregate_adt(&kind, Some(&dest))
        .expect("Some constructor")
        .expect("Some constructor");
    assert_eq!(leaf, "Some");
    assert_eq!(
        fields
            .iter()
            .map(|(_, ty, _)| ty.as_str())
            .collect::<Vec<_>>(),
        vec!["()"],
        "Option<()> Some payload is the unit, so _names_without_voids drops it"
    );
    let shape = lowering
        .aggregate_shape(&kind, &dest, 1)
        .expect("Some(()) shape");
    match shape {
        super::AggregateShape::Ctor(ctor) => {
            assert_eq!(ctor.fields.len(), 1);
            assert!(
                ctor.fields[0].void,
                "unit payload occupies no slot and gets no FieldWrite"
            );
        }
        other => panic!("expected Ctor, got {other:?}"),
    }
}

/// `RDict.hash_builder: S` instantiated at `BuildHasherDefault<H>` is
/// Void (`lltype.py` `Struct._names_without_voids`; RPython `RDict`
/// has no hasher field). Identity uses the substituted TyRef, not
/// the type-var spelling.
#[test]
fn resolve_aggregate_adt_rdict_hasher_field_is_void() {
    let llbc = llbc_with_types(
        "fixture",
        vec![
            type_decl_struct(
                0,
                &["rordereddict", "RDict"],
                vec![
                    serde_json::json!({
                        "name": "num_live_items",
                        "ty": {"Scalar": {"Integer": {"Unsigned": "Usize"}}},
                        "attr_info": null
                    }),
                    serde_json::json!({
                        "name": "hash_builder",
                        "ty": {"TypeVar": {"Bound": [0, 2]}},
                        "attr_info": null
                    }),
                ],
            ),
            type_decl_struct(1, &["dictmultiobject", "BytesKey"], vec![]),
            type_decl_struct(2, &["pyobject", "PyObject"], vec![]),
            type_decl_struct(3, &["core", "hash", "BuildHasherDefault"], vec![]),
            type_decl_struct(4, &["dictmultiobject", "ObjectKeyHasher"], vec![]),
        ],
        vec![],
    );
    let span = serde_json::json!({"data": {
        "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
    }});
    let body: super::Unstructured = serde_json::from_value(serde_json::json!({
        "locals": {"arg_count": 0, "locals": []}, "body": [], "span": span
    }))
    .unwrap();
    let dont_look_inside = std::collections::HashSet::new();
    let accum = super::AccumulatorFacts::build(&llbc, &body);
    let tombstoned = std::collections::HashSet::new();
    let gc_struct_ids_llbc = super::harvest_declared_gc_facts(&llbc).gc_struct_ids();
    let lowering = super::Lowering::new(
        &llbc,
        "fixture".into(),
        &body,
        crate::HostStaticAddrs::default(),
        &[],
        None,
        &dont_look_inside,
        crate::front::mir::empty_hint_set(),
        &tombstoned,
        &gc_struct_ids_llbc,
        super::no_immutable_fields(),
        &std::collections::HashSet::<String>::new(),
        &accum,
        &super::RootStackAnalyzer::new(&llbc, &super::RootStackState::new(&llbc)),
        false,
        false,
    )
    .unwrap();
    let kind = serde_json::json!({"Adt": [0]});
    let dest = TyRef::Other(
        named_adt(
            0,
            vec![adt_node(1), adt_node(2), named_adt(3, vec![adt_node(4)])],
        )
        .into(),
    );
    let (_path, _leaf, fields, _, _, _) = lowering
        .resolve_aggregate_adt(&kind, Some(&dest))
        .expect("RDict constructor")
        .expect("RDict constructor");
    let hasher = fields
        .iter()
        .find(|(name, _, _)| name == "hash_builder")
        .expect("hash_builder field");
    assert!(
        hasher
            .2
            .as_ref()
            .is_some_and(|ty| super::tyref_is_void_zst(ty, &llbc)),
        "instantiated hasher TyRef is Void"
    );
    let shape = lowering
        .aggregate_shape(&kind, &dest, 2)
        .expect("RDict shape");
    match shape {
        super::AggregateShape::Ctor(ctor) => {
            assert_eq!(ctor.fields.len(), 2);
            assert!(!ctor.fields[0].void, "num_live_items stays stored");
            assert!(
                ctor.fields[1].void,
                "hash_builder occupies no slot (`_names_without_voids`)"
            );
        }
        other => panic!("expected Ctor, got {other:?}"),
    }
}

/// `aggregate_shape` of `Ok(Zst)` / `Ok(())` stamps `payload_void` and
/// marks `__pos_0` void (`lltype.py` `Struct._names_without_voids`);
/// `Ok(5i64)` does not.
#[test]
fn aggregate_shape_result_ok_stamps_payload_void_for_unit_and_zst() {
    let mut zst = struct_decl(
        1,
        ident_path(&["fixture", "Zst"]),
        serde_json::json!([]),
        false,
    );
    zst["layout"] = serde_json::json!([{
        "key": "fixture-target",
        "value": {
            "size": 0,
            "align": 1,
            "variant_layouts": [{"field_offsets": []}],
            "repr": {"transparent": false}
        }
    }]);
    let llbc = llbc_with_types("fixture", vec![result_enum(0), zst], vec![]);
    let span = serde_json::json!({"data": {
        "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
    }});
    let body: super::Unstructured = serde_json::from_value(serde_json::json!({
        "locals": {"arg_count": 0, "locals": []}, "body": [], "span": span
    }))
    .unwrap();
    let dont_look_inside = std::collections::HashSet::new();
    let accum = super::AccumulatorFacts::build(&llbc, &body);
    let tombstoned = std::collections::HashSet::new();
    let gc_struct_ids_llbc = super::harvest_declared_gc_facts(&llbc).gc_struct_ids();
    let lowering = super::Lowering::new(
        &llbc,
        "fixture".into(),
        &body,
        crate::HostStaticAddrs::default(),
        &[],
        None,
        &dont_look_inside,
        crate::front::mir::empty_hint_set(),
        &tombstoned,
        &gc_struct_ids_llbc,
        super::no_immutable_fields(),
        &std::collections::HashSet::<String>::new(),
        &accum,
        &super::RootStackAnalyzer::new(&llbc, &super::RootStackState::new(&llbc)),
        false,
        false,
    )
    .unwrap();
    let kind = serde_json::json!({"Adt": [0, 0]});
    let dest = |ok: serde_json::Value| {
        TyRef::Other(
            serde_json::json!({
                "Value": [7, result_adt_node(0, ok, option_int_arg(true))]
            })
            .into(),
        )
    };
    let zst_arg = serde_json::json!({"Adt": {
        "id": 1,
        "generics": {"regions": [], "types": [], "const_generics": [], "trait_refs": []}
    }});
    let check = |payload: serde_json::Value, expect_void: bool, label: &str| {
        let dest_ty = dest(payload);
        let shape = lowering.aggregate_shape(&kind, &dest_ty, 1).expect(label);
        match shape {
            super::AggregateShape::Ctor(ctor) => {
                let CallTarget::SyntheticTransparentCtor {
                    name, payload_void, ..
                } = &ctor.target
                else {
                    panic!(
                        "{label}: expected SyntheticTransparentCtor, got {:?}",
                        ctor.target
                    );
                };
                assert_eq!(name, "Ok", "{label}");
                assert_eq!(*payload_void, expect_void, "{label}: payload_void");
                assert_eq!(ctor.fields.len(), 1, "{label}");
                assert_eq!(ctor.fields[0].name, "__pos_0", "{label}");
                assert_eq!(ctor.fields[0].void, expect_void, "{label}: field.void");
            }
            other => panic!("{label}: expected Ctor, got {other:?}"),
        }
    };
    check(zst_arg, true, "Ok(Zst)");
    check(option_unit_arg(), true, "Ok(())");
    check(option_int_arg(true), false, "Ok(5i64)");
}

fn option_enum_with_layout(def_id: u64, size: u64) -> serde_json::Value {
    let mut decl = option_enum(def_id);
    decl["layout"] = serde_json::json!([{
        "key": "fixture-target",
        "value": {
            "size": size,
            "align": 8,
            "variant_layouts": [
                {"field_offsets": []},
                {"field_offsets": [0]}
            ],
            "repr": {"transparent": false}
        }
    }]);
    decl
}

fn classify_option_ptr_none(option_decl: serde_json::Value) -> (bool, bool, super::AggregateShape) {
    let object_decl = code_struct(1, &["pyre_object", "pyobject", "PyObject"]);
    let llbc = llbc_with_types("fixture", vec![option_decl, object_decl], vec![]);
    let span = serde_json::json!({"data": {
        "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
    }});
    let body: super::Unstructured = serde_json::from_value(serde_json::json!({
        "locals": {"arg_count": 0, "locals": []}, "body": [], "span": span
    }))
    .unwrap();
    let dont_look_inside = std::collections::HashSet::new();
    let accum = super::AccumulatorFacts::build(&llbc, &body);
    let tombstoned = std::collections::HashSet::new();
    let gc_struct_ids_llbc = super::harvest_declared_gc_facts(&llbc).gc_struct_ids();
    let lowering = super::Lowering::new(
        &llbc,
        "fixture".into(),
        &body,
        crate::HostStaticAddrs::default(),
        &[],
        None,
        &dont_look_inside,
        crate::front::mir::empty_hint_set(),
        &tombstoned,
        &gc_struct_ids_llbc,
        super::no_immutable_fields(),
        &std::collections::HashSet::<String>::new(),
        &accum,
        &super::RootStackAnalyzer::new(&llbc, &super::RootStackState::new(&llbc)),
        false,
        false,
    )
    .unwrap();
    let dest = TyRef::Other(
        option_adt_node(0, serde_json::json!({"RawPtr": [adt_node(1), "Mut"]})).into(),
    );
    let kind = serde_json::json!({"Adt": [0, 0]});
    let void = super::tyref_is_void_zst(&dest, &llbc);
    let niche = lowering.tyref_is_niche_option_ptr(&dest);
    let shape = lowering
        .aggregate_shape(&kind, &dest, 0)
        .expect("Option None aggregate_shape");
    (void, niche, shape)
}

fn cow_enum_decl(def_id: u64) -> serde_json::Value {
    let span = serde_json::json!({"data": {
        "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
    }});
    serde_json::json!({
        "def_id": def_id,
        "item_meta": {
            "name": [
                {"Ident": ["alloc", 0]},
                {"Ident": ["borrow", 0]},
                {"Ident": ["Cow", 0]}
            ],
            "span": span,
            "source_text": null,
            "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
            "is_local": false
        },
        "kind": {"Enum": [
            {
                "name": "Borrowed",
                "fields": [{"name": null, "ty": {"TypeVar": {"Bound": [0, 0]}}, "attr_info": null}],
                "discriminant": {"Scalar": {"Signed": ["Isize", "0"]}}
            },
            {
                "name": "Owned",
                "fields": [{"name": null, "ty": {"TypeVar": {"Bound": [0, 0]}}, "attr_info": null}],
                "discriminant": {"Scalar": {"Signed": ["Isize", "1"]}}
            }
        ]}
    })
}

fn cow_aggregate_shape(payload: serde_json::Value, n_operands: usize) -> super::AggregateShape {
    let llbc = llbc_with_types("fixture", vec![cow_enum_decl(0)], vec![]);
    let span = serde_json::json!({"data": {
        "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
    }});
    let body: super::Unstructured = serde_json::from_value(serde_json::json!({
        "locals": {"arg_count": 0, "locals": []}, "body": [], "span": span
    }))
    .unwrap();
    let dont_look_inside = std::collections::HashSet::new();
    let accum = super::AccumulatorFacts::build(&llbc, &body);
    let tombstoned = std::collections::HashSet::new();
    let gc_struct_ids_llbc = super::harvest_declared_gc_facts(&llbc).gc_struct_ids();
    let lowering = super::Lowering::new(
        &llbc,
        "fixture".into(),
        &body,
        crate::HostStaticAddrs::default(),
        &[],
        None,
        &dont_look_inside,
        crate::front::mir::empty_hint_set(),
        &tombstoned,
        &gc_struct_ids_llbc,
        super::no_immutable_fields(),
        &std::collections::HashSet::<String>::new(),
        &accum,
        &super::RootStackAnalyzer::new(&llbc, &super::RootStackState::new(&llbc)),
        false,
        false,
    )
    .unwrap();
    let dest = TyRef::Other(named_adt(0, vec![payload]).into());
    let kind = serde_json::json!({"Adt": [0, 0]});
    lowering
        .aggregate_shape(&kind, &dest, n_operands)
        .expect("Cow aggregate_shape")
}

/// `Cow::Borrowed` / `Cow::Owned` of a string-family payload is the
/// payload itself (`unicodehelper.py str_decode_utf8`). `Cow<[u8]>`
/// keeps the enum constructor.
#[test]
fn cow_str_aggregate_is_transparent_payload_cow_bytes_is_ctor() {
    let str_payload =
        serde_json::json!({"Adt": {"builtin": "Str", "generics": window_empty_generics()}});
    let str_shape = cow_aggregate_shape(str_payload, 1);
    assert!(
        matches!(
            str_shape,
            super::AggregateShape::Operand {
                index: 0,
                transparent: true
            }
        ),
        "Cow<str> aggregate is the payload, got {str_shape:?}"
    );
    let u8_ty = serde_json::json!({"Scalar": {"Integer": {"Unsigned": "U8"}}});
    let bytes_payload =
        serde_json::json!({"Adt": {"builtin": "Slice", "generics": {"types": [u8_ty]}}});
    let bytes_shape = cow_aggregate_shape(bytes_payload, 1);
    assert!(
        matches!(bytes_shape, super::AggregateShape::Ctor(_)),
        "Cow<[u8]> aggregate stays a ctor, got {bytes_shape:?}"
    );
}

/// `Option<*mut PyObject>::None` is a pointer-niche Option. `tyref_is_void_zst`
/// must not win over `tyref_is_niche_option_ptr` even when Charon records a
/// size-0 layout on the generic Option decl (the empty `None` variant).
/// `bookkeeper.py` `immutablevalue(None)` is `s_None`; `rnone.py` `NoneRepr`
/// (Void) is only for a variable that is only None.
#[test]
fn option_object_ptr_none_aggregate_is_niche_null_not_void() {
    for (label, option_decl) in [
        ("no_layout", option_enum(0)),
        ("size_8", option_enum_with_layout(0, 8)),
        ("size_0", option_enum_with_layout(0, 0)),
    ] {
        let (void, niche, shape) = classify_option_ptr_none(option_decl);
        assert!(
            niche,
            "{label}: Option<*mut PyObject> is tyref_is_niche_option_ptr (void_zst={void})"
        );
        assert!(
            matches!(shape, super::AggregateShape::NicheNull),
            "{label}: Option<*mut PyObject>::None is NicheNull, got {shape:?} void_zst={void}"
        );
    }
}

/// `Option<Vec<PyObjectRef>>` is the FLAG_UNSIGNED overlay word
/// (`rrustvec.rs rust_vec_lltype`): None is integer 0, Some is the Vec
/// header. A tagged Option instance would make `as_deref`'s `ne(header, 0)`
/// treat the GC object as a live header.
fn classify_option_of_rust_vec(n_operands: usize, variant: u64) -> super::AggregateShape {
    let objptr = serde_json::json!({"RawPtr": [adt_node(2), "Mut"]});
    let vec_ty = serde_json::json!({
        "Adt": {
            "id": 1,
            "generics": {
                "regions": [],
                "types": [objptr],
                "const_generics": [],
                "trait_refs": []
            }
        }
    });
    let vec_decl = serde_json::json!({
        "def_id": 1,
        "item_meta": fixture_item_meta(ident_path(&["alloc", "vec", "Vec"])),
        "kind": {"Struct": []}
    });
    let object_decl = code_struct(2, &["pyre_object", "pyobject", "PyObject"]);
    let llbc = llbc_with_types(
        "fixture",
        vec![option_enum(0), vec_decl, object_decl],
        vec![],
    );
    let span = serde_json::json!({"data": {
        "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
    }});
    let body: super::Unstructured = serde_json::from_value(serde_json::json!({
        "locals": {"arg_count": 0, "locals": []}, "body": [], "span": span
    }))
    .unwrap();
    let dont_look_inside = std::collections::HashSet::new();
    let accum = super::AccumulatorFacts::build(&llbc, &body);
    let tombstoned = std::collections::HashSet::new();
    let gc_struct_ids_llbc = super::harvest_declared_gc_facts(&llbc).gc_struct_ids();
    let lowering = super::Lowering::new(
        &llbc,
        "fixture".into(),
        &body,
        crate::HostStaticAddrs::default(),
        &[],
        None,
        &dont_look_inside,
        crate::front::mir::empty_hint_set(),
        &tombstoned,
        &gc_struct_ids_llbc,
        super::no_immutable_fields(),
        &std::collections::HashSet::<String>::new(),
        &accum,
        &super::RootStackAnalyzer::new(&llbc, &super::RootStackState::new(&llbc)),
        false,
        false,
    )
    .unwrap();
    let dest = TyRef::Other(option_adt_node(0, vec_ty).into());
    let kind = serde_json::json!({"Adt": [0, variant]});
    lowering
        .aggregate_shape(&kind, &dest, n_operands)
        .expect("Option<Vec> aggregate_shape")
}

#[test]
fn option_of_rust_vec_none_is_int_zero_some_is_header() {
    let none = classify_option_of_rust_vec(0, 0);
    assert!(
        matches!(none, super::AggregateShape::Discriminant(0)),
        "Option<Vec>::None is ConstInt(0), got {none:?}"
    );
    let some = classify_option_of_rust_vec(1, 1);
    assert!(
        matches!(
            some,
            super::AggregateShape::Operand {
                index: 0,
                transparent: false
            }
        ),
        "Option<Vec>::Some is the Vec header operand, got {some:?}"
    );
}

/// Proven-`Some` payload of `Option<Vec<i64>>` annotates `SomeRustVec`;
/// the wrapper overlay stays Integer (`option_rust_vec_store_operand`).
#[test]
fn option_rust_vec_some_payload_annotates_as_rust_vec() {
    use crate::annotator::annrpython::RPythonAnnotator;
    use crate::annotator::model::SomeValue;
    use crate::translator::rtyper::call_registry::CallRegistry;
    use crate::translator::rtyper::flowspace_adapter::function_graph_to_flowspace;

    let payload_ty = serde_json::json!({
        "Adt": {
            "id": 1,
            "generics": {
                "regions": [],
                "types": [interior_i64()],
                "const_generics": [],
                "trait_refs": []
            }
        }
    });
    let opt_ty = option_adt_node(0, payload_ty.clone());
    let vec_decl = serde_json::json!({
        "def_id": 1,
        "item_meta": fixture_item_meta(ident_path(&["alloc", "vec", "Vec"])),
        "kind": {"Struct": []}
    });
    let self_place = interior_place(1, &opt_ty);
    let payload_place = serde_json::json!({
        "kind": {
            "Projection": [self_place, {"Field": [1, 0]}]
        },
        "ty": payload_ty
    });
    let take = interior_caller(
        "take_payload",
        1,
        vec![opt_ty.clone()],
        payload_ty.clone(),
        vec![
            interior_local(0, None, &payload_ty),
            interior_local(1, Some("opt"), &opt_ty),
        ],
        vec![interior_bb(
            vec![interior_assign(
                interior_place(0, &payload_ty),
                interior_use(payload_place),
            )],
            interior_return(),
        )],
    );
    let llbc = llbc_with_types("fixture", vec![option_enum(0), vec_decl], vec![take]);
    let graph = crate::test_support::lower_function(&llbc, "take_payload")
        .expect("lower Option<Vec> Some.__pos_0");

    let ann = RPythonAnnotator::new(None, None, None, false);
    let registry = CallRegistry::new(ann.bookkeeper.clone());
    let lifted = function_graph_to_flowspace(&graph, &registry).expect("lift take_payload");
    crate::translator::simplify::simplify_graph(&lifted.graph.borrow(), None);
    let start = lifted.graph.borrow().startblock.clone();
    let n_inputs = start.borrow().inputargs.len();
    assert!(
        n_inputs >= 1,
        "Option<Vec> wrapper is the function input; n_inputs={n_inputs}"
    );
    let cells: Vec<Option<SomeValue>> = (0..n_inputs)
        .map(|_| Some(crate::annotator::model::s_int()))
        .collect();
    ann.addpendingblock(&lifted.graph, &start, &cells);
    ann.complete_pending_blocks()
        .expect("proven-Some Option<Vec> payload must annotate");
    let args = lifted.graph.borrow().getargs();
    let s_wrapper = ann.binding(&args[0]);
    assert!(
        matches!(s_wrapper, SomeValue::Integer(_)),
        "Option<Vec> wrapper stays Integer, got {s_wrapper:?}"
    );
    let s_ret = ann.binding(&lifted.graph.borrow().getreturnvar());
    assert!(
        matches!(s_ret, SomeValue::RustVec(_)),
        "Some.__pos_0 payload annotates SomeRustVec, got {s_ret:?}"
    );
}

/// `match opt { Some(v) => v.len(), None => 0 }` over
/// `Option<Vec<PyObjectRef>>`: the Some payload is the header word
/// (`rnone.py rtype_is_None` / `rclass.py InstanceRepr.null_instance`),
/// not a tagged `Option::Some.__pos_0` field load at host offset 8.
#[test]
fn option_of_rust_vec_some_payload_is_the_header_word() {
    let objptr = serde_json::json!({"RawPtr": [adt_node(2), "Mut"]});
    let vec_ty = serde_json::json!({
        "Adt": {
            "id": 1,
            "generics": {
                "regions": [],
                "types": [objptr],
                "const_generics": [],
                "trait_refs": []
            }
        }
    });
    let option_ty = option_adt_node(0, vec_ty.clone());
    let n = window_usize();
    let disc_ty = serde_json::json!({"Scalar": {"Integer": {"Signed": "Isize"}}});
    let opt_place = window_place(serde_json::json!({"Local": 1}), &option_ty);
    let ret_place = window_place(serde_json::json!({"Local": 0}), &n);
    let disc_place = window_place(serde_json::json!({"Local": 2}), &disc_ty);
    let v_place = window_place(serde_json::json!({"Local": 3}), &vec_ty);
    let some_payload = window_place(
        serde_json::json!({"Projection": [
            window_place(
                serde_json::json!({"Projection": [opt_place.clone(), {"Downcast": 1}]}),
                &option_ty
            ),
            {"Field": [1, 0]}
        ]}),
        &vec_ty,
    );
    let vec_decl = serde_json::json!({
        "def_id": 1,
        "item_meta": fixture_item_meta(ident_path(&["alloc", "vec", "Vec"])),
        "kind": {"Struct": []}
    });
    let object_decl = code_struct(2, &["pyre_object", "pyobject", "PyObject"]);
    let (unwind, ret) = window_unwind_and_return_blocks();
    let vec_len = window_opaque_fun(
        1,
        &["alloc", "vec", "<Impl>", "len"],
        vec![vec_ty.clone()],
        n.clone(),
    );
    let caller = serde_json::json!({
        "def_id": 0,
        "item_meta": window_meta(&["fixture", "option_of_rust_vec_some_payload"], true),
        "signature": {
            "is_unsafe": false,
            "inputs": [option_ty.clone()],
            "output": n.clone()
        },
        "body": {"Unstructured": {
            "span": window_span(),
            "locals": {"arg_count": 1, "locals": [
                window_local(0, &n),
                window_local(1, &option_ty),
                window_local(2, &disc_ty),
                window_local(3, &vec_ty)
            ]},
            "body": [
                {
                    "statements": [{
                        "span": window_span(),
                        "kind": {"Assign": [
                            disc_place.clone(),
                            {"Discriminant": opt_place.clone()}
                        ]}
                    }],
                    "kind": "Regular",
                    "terminator": {"span": window_span(), "kind": {"Switch": {
                        "discr": {"Read": disc_place.clone()},
                        "targets": {"SwitchInt": [
                            null,
                            [
                                [{"Scalar": {"Signed": ["Isize", "1"]}}, 1],
                                [{"Scalar": {"Signed": ["Isize", "0"]}}, 2]
                            ],
                            2
                        ]}
                    }}}
                },
                {
                    "statements": [{
                        "span": window_span(),
                        "kind": {"Assign": [
                            v_place.clone(),
                            {"Use": [{"Read": some_payload}, "No"]}
                        ]}
                    }],
                    "kind": "Regular",
                    "terminator": {"span": window_span(), "kind": {"Call": {"call": {
                        "func": {"Regular": {
                            "kind": {"Fun": 1},
                            "generics": window_empty_generics()
                        }},
                        "args": [{"Read": v_place}]},
                        "dest": ret_place.clone(),
                        "target": 4,
                        "on_unwind": 3
                    }}}
                },
                {
                    "statements": [{
                        "span": window_span(),
                        "kind": {"Assign": [
                            ret_place.clone(),
                            {"Use": [{"Const": [
                                {"Integer": {"Unsigned": ["Usize", "0"]}},
                                n.clone()
                            ]}, "No"]}
                        ]}
                    }],
                    "kind": "Regular",
                    "terminator": {"span": window_span(), "kind": "Return"}
                },
                unwind,
                ret
            ]
        }}
    });
    let llbc = window_llbc(
        vec![option_enum(0), vec_decl, object_decl],
        vec![caller, vec_len],
    );
    let graph = crate::test_support::lower_function(&llbc, "option_of_rust_vec_some_payload")
        .unwrap_or_else(|err| panic!("lower Option<Vec> Some payload: {err}"));
    let pos0 =
        graph.blocks.iter().flat_map(|block| &block.operations).any(
            |op| matches!(&op.kind, OpKind::FieldRead { field, .. } if field.name == "__pos_0"),
        );
    assert!(
        !pos0,
        "Some arm must not getattr \"__pos_0\"; graph={}",
        graph.dump()
    );
}

/// Real `()` still folds to Void `ConstNone` (`emit_unit` / `NoneRepr`).
#[test]
fn unit_aggregate_is_still_void_const_none() {
    let llbc = llbc_with_types("fixture", vec![], vec![]);
    let span = serde_json::json!({"data": {
        "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
    }});
    let body: super::Unstructured = serde_json::from_value(serde_json::json!({
        "locals": {"arg_count": 0, "locals": []}, "body": [], "span": span
    }))
    .unwrap();
    let dont_look_inside = std::collections::HashSet::new();
    let accum = super::AccumulatorFacts::build(&llbc, &body);
    let tombstoned = std::collections::HashSet::new();
    let gc_struct_ids_llbc = super::harvest_declared_gc_facts(&llbc).gc_struct_ids();
    let lowering = super::Lowering::new(
        &llbc,
        "fixture".into(),
        &body,
        crate::HostStaticAddrs::default(),
        &[],
        None,
        &dont_look_inside,
        crate::front::mir::empty_hint_set(),
        &tombstoned,
        &gc_struct_ids_llbc,
        super::no_immutable_fields(),
        &std::collections::HashSet::<String>::new(),
        &accum,
        &super::RootStackAnalyzer::new(&llbc, &super::RootStackState::new(&llbc)),
        false,
        false,
    )
    .unwrap();
    let dest = TyRef::Other(option_unit_arg().into());
    assert!(
        super::tyref_is_void_zst(&dest, &llbc),
        "() is tyref_is_void_zst"
    );
    let kind = serde_json::json!({"Adt": [{"builtin": "Tuple"}, null]});
    let shape = lowering
        .aggregate_shape(&kind, &dest, 0)
        .expect("() aggregate_shape");
    assert!(
        matches!(shape, super::AggregateShape::Void),
        "() stays AggregateShape::Void, got {shape:?}"
    );
}

fn range_inclusive_struct(def_id: u64) -> serde_json::Value {
    let span = serde_json::json!({"data": {
        "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
    }});
    serde_json::json!({
        "def_id": def_id,
        "item_meta": {
            "name": [
                {"Ident": ["core", 0]},
                {"Ident": ["ops", 0]},
                {"Ident": ["range", 0]},
                {"Ident": ["RangeInclusive", 0]}
            ],
            "span": span,
            "source_text": null,
            "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
            "is_local": false
        },
        "kind": {"Struct": [
            {"name": "start", "ty": {"TypeVar": {"Bound": [0, 0]}}, "attr_info": null},
            {"name": "end", "ty": {"TypeVar": {"Bound": [0, 0]}}, "attr_info": null},
            {"name": "exhausted", "ty": {"Scalar": "Bool"}, "attr_info": null}
        ]}
    })
}

#[test]
fn resolve_aggregate_adt_range_inclusive_uses_dest_ty_when_head_is_bare_id() {
    let llbc = llbc_with_types("fixture", vec![range_inclusive_struct(0)], vec![]);
    let span = serde_json::json!({"data": {
        "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
    }});
    let body: super::Unstructured = serde_json::from_value(serde_json::json!({
        "locals": {"arg_count": 0, "locals": []}, "body": [], "span": span
    }))
    .unwrap();
    let dont_look_inside = std::collections::HashSet::new();
    let accum = super::AccumulatorFacts::build(&llbc, &body);
    let tombstoned = std::collections::HashSet::new();
    let gc_struct_ids_llbc = super::harvest_declared_gc_facts(&llbc).gc_struct_ids();
    let lowering = super::Lowering::new(
        &llbc,
        "fixture".into(),
        &body,
        crate::HostStaticAddrs::default(),
        &[],
        None,
        &dont_look_inside,
        crate::front::mir::empty_hint_set(),
        &tombstoned,
        &gc_struct_ids_llbc,
        super::no_immutable_fields(),
        &std::collections::HashSet::<String>::new(),
        &accum,
        &super::RootStackAnalyzer::new(&llbc, &super::RootStackState::new(&llbc)),
        false,
        false,
    )
    .unwrap();
    let kind = serde_json::json!({"Adt": [0]});
    let dest = |ty: serde_json::Value| {
        TyRef::Other(
            serde_json::json!({
                "Value": [7, option_adt_node(0, ty)]
            })
            .into(),
        )
    };
    let leaf_of = |ty: serde_json::Value| {
        let (_, leaf, _, _, _, _) = lowering
            .resolve_aggregate_adt(&kind, Some(&dest(ty)))
            .expect("RangeInclusive constructor")
            .expect("RangeInclusive constructor");
        leaf
    };
    let i64_leaf = leaf_of(option_int_arg(true));
    let char_leaf = leaf_of(serde_json::json!({"Scalar": "Char"}));
    assert_eq!(i64_leaf, "ops::range::RangeInclusive<i64>");
    assert_eq!(char_leaf, "ops::range::RangeInclusive<char>");
    assert_ne!(
        i64_leaf, char_leaf,
        "a bare type_id head must not intern both instantiations as RangeInclusive"
    );
    let (_, bare_leaf, _, _, _, _) = lowering
        .resolve_aggregate_adt(&kind, None)
        .expect("presence check without dest_ty still resolves the ADT")
        .expect("presence check without dest_ty still resolves the ADT");
    assert_eq!(
        bare_leaf, "ops::range::RangeInclusive",
        "without a dest_ty the presence check may keep the unsuffixed identity"
    );
    // Product `new` spells the Aggregate head as a TypeDeclRef whose
    // `types` are still `TypeVar`. That is nonempty, so a "has any
    // type args" test interned `RangeInclusive<TypeVar#0>` for every
    // spec and unioned `start`. Prefer dest_ty when the head is not
    // concrete (`bookkeeper.py` `getuniqueclassdef`).
    let kind_tvar = serde_json::json!({"Adt": [{
                "id": 0,
                "generics": {
                    "regions": [],
                    "types": [{"TypeVar": {"Bound": [0, 0]}}],
                    "const_generics": [],
                    "trait_refs": []
                },
                "builtin": null
            }, null, null]});
    let leaf_tvar = |ty: serde_json::Value| {
        let (_, leaf, _, _, _, _) = lowering
            .resolve_aggregate_adt(&kind_tvar, Some(&dest(ty)))
            .expect("RangeInclusive constructor with TypeVar head")
            .expect("RangeInclusive constructor with TypeVar head");
        leaf
    };
    assert_eq!(
        leaf_tvar(option_int_arg(true)),
        "ops::range::RangeInclusive<i64>"
    );
    assert_eq!(
        leaf_tvar(serde_json::json!({"Scalar": "Char"})),
        "ops::range::RangeInclusive<char>"
    );
}

/// `Result::as_ref` stays a regular call to the extracted core body
/// `match *self { Ok(ref x) => Ok(x), Err(ref x) => Err(x) }`. The
/// tagged-sum Result repr is unchanged; only the caller rewrite is
/// gone (`guess_call_kind` regular).
#[test]
fn result_as_ref_keeps_regular_call_to_core_body() {
    use crate::model::{CallTarget, ExitSwitch, OpKind};
    let path = crate::runtime_names::artifacts::INTERPRETER_ULLBC;
    let llbc = crate::test_support::load_ullbc(path);
    let caller = crate::test_support::lower_function(llbc, "unicode_translate_error_str")
        .expect("lower unicode_translate_error_str");
    let as_ref_calls = caller
        .blocks
        .iter()
        .flat_map(|block| block.operations.iter())
        .filter(|op| match &op.kind {
            OpKind::Call {
                target: CallTarget::Method { name, .. },
                ..
            } => name == "as_ref",
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } => {
                segments.last().map(String::as_str) == Some("as_ref")
                    && segments.iter().any(|s| s == "result")
            }
            _ => false,
        })
        .count();
    assert_eq!(
        as_ref_calls, 1,
        "caller keeps one regular call to the core as_ref body, got {as_ref_calls}"
    );

    crate::test_support::with_lowering(llbc, |ctx| {
        let mut lowered_core_bodies = 0usize;
        for fd in llbc.iter_fun_decls() {
            if !fd.has_unstructured_body() {
                continue;
            }
            let name_path = fd.item_meta.name_path_str();
            if !name_path.ends_with("::result::<Impl>::as_ref") {
                continue;
            }
            let graph =
                super::lower_fun_decl(ctx, fd).unwrap_or_else(|e| panic!("lower {name_path}: {e}"));
            let has_disc = graph.blocks.iter().any(|block| {
                matches!(block.exitswitch, Some(ExitSwitch::Value(_)))
                    || block.operations.iter().any(|op| {
                        matches!(
                            &op.kind,
                            OpKind::FieldRead { field, .. } if field.name == "__discriminant"
                        )
                    })
            });
            assert!(has_disc, "{name_path}: core body matches on the Result tag");
            lowered_core_bodies += 1;
        }
        assert_eq!(
            lowered_core_bodies, 1,
            "extracted as_ref FunDecl bodies must lower, got {lowered_core_bodies}"
        );
    });
}

/// Tagged Option caller (`view_as_kwargs` pair). The caller keeps one
/// regular call of the extracted core body
/// `match self { Some(v) => v, None => <diverging Never call> }`.
/// That body lowers; its None arm is `RaiseImplicit` and
/// `remove_assertion_errors` prunes it (`guess_call_kind` regular).
#[test]
fn combine_starstarargs_keeps_regular_call_to_core_expect() {
    let path = crate::runtime_names::artifacts::INTERPRETER_ULLBC;
    let llbc = crate::test_support::load_ullbc(path);
    let caller = crate::test_support::lower_function(llbc, "combine_starstarargs_wrapped")
        .expect("lower combine_starstarargs_wrapped");
    assert_eq!(
        core_option_impl_expect_call_count(&caller),
        1,
        "caller keeps one regular call to the core expect body, got {}",
        core_option_impl_expect_call_count(&caller)
    );

    crate::test_support::with_lowering(llbc, |ctx| {
        let mut lowered_core_bodies = 0usize;
        for fd in llbc.iter_fun_decls() {
            if !fd.has_unstructured_body() {
                continue;
            }
            let name_path = fd.item_meta.name_path_str();
            if !name_path.ends_with("::option::<Impl>::expect") {
                continue;
            }
            let graph =
                super::lower_fun_decl(ctx, fd).unwrap_or_else(|e| panic!("lower {name_path}: {e}"));
            let leftover_divergent = graph
                .blocks
                .iter()
                .flat_map(|block| &block.operations)
                .any(call_leaf_is_diverging_panic);
            assert!(
                !leftover_divergent,
                "{name_path}: None arm must not residualize the Never abort callee; ops={:?}",
                graph
                    .blocks
                    .iter()
                    .flat_map(|block| &block.operations)
                    .map(|op| format!("{:?}", op.kind))
                    .collect::<Vec<_>>()
            );
            assert!(
                !graph_has_live_assertion_branch(&graph),
                "{name_path}: None arm is implicit AssertionError removed by remove_assertion_errors"
            );
            assert!(
                leftover_fmt_message_paths(&graph).is_empty(),
                "{name_path}: abort-message chain must melt; leftover={:?}",
                leftover_fmt_message_paths(&graph)
            );
            lowered_core_bodies += 1;
        }
        assert_eq!(
            lowered_core_bodies, 1,
            "extracted expect FunDecl bodies must lower, got {lowered_core_bodies}"
        );
    });
}

/// `unicode_translate_error_str` has two plain Result expects:
/// `start_slot.as_ref().expect(...)` and `try_from.expect`. They stay
/// regular calls of the extracted core body
/// `match self { Ok(t) => t, Err(_) => <diverging Never call> }`.
/// Carrier Result expect stays on `result_exc` and is not this site.
#[test]
fn unicode_translate_error_str_keeps_regular_call_to_core_result_expect() {
    let path = crate::runtime_names::artifacts::INTERPRETER_ULLBC;
    let llbc = crate::test_support::load_ullbc(path);
    let caller = crate::test_support::lower_function(llbc, "unicode_translate_error_str")
        .expect("lower unicode_translate_error_str");
    assert_eq!(
        core_impl_call_count(&caller, "expect", "result"),
        2,
        "caller keeps two regular calls to the core Result expect body, got {}",
        core_impl_call_count(&caller, "expect", "result")
    );
    let leftover_divergent = caller
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .any(call_leaf_is_diverging_panic);
    assert!(
        !leftover_divergent,
        "unicode_translate_error_str must not residualize the Never abort callee"
    );
    assert!(
        !graph_has_live_assertion_branch(&caller),
        "unicode_translate_error_str must not keep a live AssertionError raise after simplify"
    );
    assert_extracted_core_body_lowers(llbc, "::result::<Impl>::expect");
}

#[test]
fn builtin_function_pointer_return_keeps_none_and_live_word_kind() {
    let llbc = crate::test_support::load_ullbc(crate::runtime_names::artifacts::INTERPRETER_ULLBC);
    let graph = crate::test_support::lower_function(llbc, "builtin_fixed_arity_fn")
        .expect("lower borrowed function-pointer return");
    let bk = std::rc::Rc::new(crate::annotator::bookkeeper::Bookkeeper::new());
    crate::translator::rtyper::legacy_annotator::annotate_with_bookkeeper(&graph, Some(&bk));
    crate::translator::rtyper::legacy_resolve::resolve_types(&graph, &Default::default());
    let ret = &graph.block(graph.returnblock).inputargs[0];
    assert!(
        matches!(
            ret.annotation.borrow().as_deref(),
            Some(crate::annotator::model::SomeValue::Ptr(_))
        ),
        "{}",
        graph.dump()
    );
    assert_eq!(
        FunctionGraph::concretetype_of(ret),
        crate::model::ConcreteType::Signed
    );
}

/// `range_list_length` is `usize::try_from(...).unwrap()`. The caller
/// keeps one regular call of the extracted core body
/// `match self { Ok(t) => t, Err(_) => <diverging Never call> }`.
#[test]
fn range_list_length_keeps_regular_call_to_core_result_unwrap() {
    let path = crate::runtime_names::artifacts::OBJECT_ULLBC;
    let llbc = crate::test_support::load_ullbc(path);
    let caller = crate::test_support::lower_function(llbc, "range_list_length")
        .expect("lower range_list_length");
    assert_eq!(
        core_impl_call_count(&caller, "unwrap", "result"),
        1,
        "caller keeps one regular call to the core Result unwrap body, got {}",
        core_impl_call_count(&caller, "unwrap", "result")
    );
    let leftover_divergent = caller
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .any(call_leaf_is_diverging_panic);
    assert!(
        !leftover_divergent,
        "range_list_length must not residualize the Never abort callee"
    );
    assert!(
        !graph_has_live_assertion_branch(&caller),
        "range_list_length must not keep a live AssertionError raise after simplify"
    );
    assert_extracted_core_body_lowers(llbc, "::result::<Impl>::unwrap");
}

/// `range_list_length` is `usize::try_from(i64).unwrap()`. The opaque core
/// `TryFrom` shell must decompose (`try_lower_usize_try_from`) rather than
/// survive as leftover `TryFrom::try_from` unique look-inside residualizes.
#[test]
fn range_list_length_decomposes_core_try_from() {
    let path = crate::runtime_names::artifacts::OBJECT_ULLBC;
    let llbc = crate::test_support::load_ullbc(path);
    let caller = crate::test_support::lower_function(llbc, "range_list_length")
        .expect("lower range_list_length");
    let leftovers = leftover_core_try_from_paths(&caller);
    assert!(
        leftovers.is_empty(),
        "range_list_length leftover TryFrom: {leftovers:?}"
    );
}

/// `pyopcode.rs` `u32_as_usize` is `usize::try_from(u32).expect(...)`. Unique
/// look-inside of the portal residualizes an unbound `TryFrom::try_from`
/// (`arg classes "i"`) when the MIR front keeps the trait-method CallPath.
#[test]
fn u32_as_usize_decomposes_core_try_from() {
    let path = crate::runtime_names::artifacts::INTERPRETER_ULLBC;
    let llbc = crate::test_support::load_ullbc(path);
    let caller =
        crate::test_support::lower_function(llbc, "u32_as_usize").expect("lower u32_as_usize");
    let leftovers = leftover_core_try_from_paths(&caller);
    assert!(
        leftovers.is_empty(),
        "u32_as_usize leftover TryFrom: {leftovers:?}"
    );
}

/// `execute_opcode_step` is generic over `OpcodeStepExecutor`. Charon
/// leaves `usize::try_from(u32)` as `CallKind::Trait` (`TryFrom::try_from`)
/// inside that body; unique look-inside of the portal residualizes the
/// 2-segment path. Decompose it the same way the monomorph `u32_as_usize`
/// already does.
#[test]
fn execute_opcode_step_decomposes_core_try_from() {
    let path = crate::runtime_names::artifacts::INTERPRETER_ULLBC;
    let llbc = crate::test_support::load_ullbc(path);
    let caller = crate::test_support::lower_function(llbc, "execute_opcode_step")
        .expect("lower execute_opcode_step");
    let leftovers = leftover_core_try_from_paths(&caller);
    assert!(
        leftovers.is_empty(),
        "execute_opcode_step leftover TryFrom: {leftovers:?}"
    );
}

/// Unique look-inside residual of the split portal is leftover
/// `TryFrom::try_from` (`arg classes "i"`). The portal graph is
/// `eval_loop_jit` after `split_graph_and_record_jitdriver`.
#[test]
fn eval_loop_jit_decomposes_core_try_from() {
    let path = crate::runtime_names::artifacts::JIT_ULLBC;
    let llbc = crate::test_support::load_ullbc(path);
    let caller =
        crate::test_support::lower_function(llbc, "eval_loop_jit").expect("lower eval_loop_jit");
    let leftovers = leftover_core_try_from_paths(&caller);
    assert!(
        leftovers.is_empty(),
        "eval_loop_jit leftover TryFrom: {leftovers:?}"
    );
}

/// Census: every extracted body that names `TryFrom` in its MIR must
/// decompose the integer shell. Unique look-inside leftover
/// `TryFrom::try_from` (`arg classes "i"`) is a caller the isolated
/// `u32_as_usize` / `execute_opcode_step` / `eval_loop_jit` graphs do
/// not contain.
#[test]
fn extracted_try_from_callers_decompose_core_try_from() {
    let mut hits: Vec<(String, String, Vec<String>)> = Vec::new();
    for (label, path) in [
        ("object", crate::runtime_names::artifacts::OBJECT_ULLBC),
        (
            "interpreter",
            crate::runtime_names::artifacts::INTERPRETER_ULLBC,
        ),
        ("jit", crate::runtime_names::artifacts::JIT_ULLBC),
    ] {
        let llbc = crate::test_support::load_ullbc(path);
        crate::test_support::with_lowering(llbc, |ctx| {
            for fd in llbc.iter_fun_decls() {
                if !fd.has_unstructured_body() {
                    continue;
                }
                let name_path = fd.item_meta.name_path();
                if name_path.contains("ptr_try_from_impls")
                    || name_path.contains("convert::num")
                    || name_path.contains("convert::TryFrom")
                {
                    continue;
                }
                let Some(body) = fd.body.as_ref() else {
                    continue;
                };
                if !body.get().contains("TryFrom") {
                    continue;
                }
                let Ok(graph) = crate::front::mir::lower_fun_decl(ctx, fd) else {
                    continue;
                };
                let leftovers = leftover_core_try_from_paths(&graph);
                if !leftovers.is_empty() {
                    hits.push((label.to_string(), name_path, leftovers));
                }
            }
        });
    }
    assert!(
        hits.is_empty(),
        "leftover TryFrom after lowering: {hits:#?}"
    );
}

/// Unique look-inside of LOAD_ATTR walks the harvested
/// `execute_load_attr` graph into `Arg::<LoadAttr>::get`. Isolated
/// `lower_fun_decl` already aliases that call; harvest with the spec
/// queue is what unique look-inside residualizes.
#[test]
fn harvested_execute_load_attr_aliases_arg_get() {
    let path = crate::runtime_names::artifacts::INTERPRETER_ULLBC;
    let llbc = crate::test_support::load_ullbc(path);
    let program = crate::test_support::build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
        std::slice::from_ref(llbc),
        crate::HostStaticAddrs::default(),
        &[],
        &["execute_load_attr"],
    )
    .expect("harvest execute_load_attr");
    let harvested_leaves: Vec<&str> = program
        .functions
        .iter()
        .filter(|f| f.lazy_graph().get().is_some())
        .map(|f| f.name.rsplit("::").next().unwrap_or(f.name.as_str()))
        .collect();
    let mut hits: Vec<String> = Vec::new();
    let mut load_attr_found = 0usize;
    for f in &program.functions {
        let Some(graph) = f.lazy_graph().get() else {
            continue;
        };
        let leaf = f.name.rsplit("::").next().unwrap_or(f.name.as_str());
        let base = crate::front::clause_spec::unspecialized_leaf(leaf);
        let get_leftovers = leftover_oparg_get_paths(graph);
        // The blanket TryFrom body is a harvested callee; only an unresolved target is a leftover.
        let try_from_leftovers: Vec<String> = leftover_core_try_from_paths(graph)
            .into_iter()
            .filter(|path| {
                let path_leaf = path.rsplit("::").next().unwrap_or(path.as_str());
                !harvested_leaves.iter().any(|h| *h == path_leaf)
            })
            .collect();
        if base == "execute_load_attr" {
            load_attr_found += 1;
        }
        if !get_leftovers.is_empty() || !try_from_leftovers.is_empty() {
            hits.push(format!(
                "{} get={get_leftovers:?} try_from={try_from_leftovers:?}",
                f.name
            ));
        }
    }
    assert!(
        load_attr_found >= 1,
        "harvested execute_load_attr, functions={}",
        program.functions.len()
    );
    assert!(
        hits.is_empty(),
        "harvest leftover Arg::get/TryFrom: {hits:#?}"
    );
}

/// Unique look-inside of `load_attr__AccessDirect_None` residualizes
/// leftover `pyre_object::gc_roots::push_roots` (`arg classes ""`).
/// PyPy `LOAD_ATTR` has no source bracket (`pyopcode.py LOAD_ATTR` is
/// `space.getattr`); `gctransform` inserts `push_roots` after
/// `make_jitcodes`. Isolated Regular `eval::<Impl>::load_attr` is the
/// origin `copygraph` clones into the AccessDirect copy.
#[test]
fn eval_load_attr_erases_push_roots() {
    let path = crate::runtime_names::artifacts::INTERPRETER_ULLBC;
    let llbc = crate::test_support::load_ullbc(path);
    let caller = crate::test_support::lower_function(llbc, "eval::<Impl>::load_attr")
        .expect("lower eval::<Impl>::load_attr");
    let leftovers = leftover_push_roots_paths(&caller);
    assert!(
        leftovers.is_empty(),
        "eval::<Impl>::load_attr leftover push_roots: {leftovers:?}"
    );
}

/// Harvest of `load_attr` is the unique-look-inside graph, including
/// spec copies. Isolated Regular must already erase; harvest keeps the
/// same leftover out of every copy unique look-inside can enter.
#[test]
fn harvested_load_attr_erases_push_roots() {
    let path = crate::runtime_names::artifacts::INTERPRETER_ULLBC;
    let llbc = crate::test_support::load_ullbc(path);
    let program = crate::test_support::build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
        std::slice::from_ref(llbc),
        crate::HostStaticAddrs::default(),
        &[],
        &["load_attr"],
    )
    .expect("harvest load_attr");
    let mut hits: Vec<String> = Vec::new();
    let mut load_attr_found = 0usize;
    for f in &program.functions {
        let Some(graph) = f.lazy_graph().get() else {
            continue;
        };
        let leaf = f.name.rsplit("::").next().unwrap_or(f.name.as_str());
        let base = crate::front::clause_spec::unspecialized_leaf(leaf);
        if base == "load_attr" {
            load_attr_found += 1;
        }
        let leftovers = leftover_push_roots_paths(graph);
        if !leftovers.is_empty() {
            hits.push(format!("{} leftover={leftovers:?}", f.name));
        }
    }
    assert!(
        load_attr_found >= 1,
        "harvested load_attr, functions={}",
        program.functions.len()
    );
    assert!(hits.is_empty(), "harvest leftover push_roots: {hits:#?}");
}

/// Unique look-inside of `getattr_str` residualizes leftover
/// `pyre_object::gc_roots::push_roots` (`arg classes ""`). PyPy
/// `DescrOperation.getattr` has no source bracket; `gctransform`
/// inserts `push_roots` after `make_jitcodes`. Isolated Regular
/// `getattr_str` is the unique-look-inside graph after load_attr
/// inlines (`jitcode=getattr_str` cursor leftover).
#[test]
fn eval_getattr_str_erases_push_roots() {
    let path = crate::runtime_names::artifacts::INTERPRETER_ULLBC;
    let llbc = crate::test_support::load_ullbc(path);
    let caller =
        crate::test_support::lower_function(llbc, "pyre_interpreter::baseobjspace::getattr_str")
            .expect("lower getattr_str");
    let leftovers = leftover_push_roots_paths(&caller);
    assert!(
        leftovers.is_empty(),
        "getattr_str leftover push_roots: {leftovers:?} calls={:?}",
        leftover_call_summaries(&caller)
    );
}

/// Harvest of `getattr_str` is the unique-look-inside graph, including
/// spec copies. Isolated Regular must already erase; harvest keeps the
/// same leftover out of every copy unique look-inside can enter.
#[test]
fn harvested_getattr_str_erases_push_roots() {
    let path = crate::runtime_names::artifacts::INTERPRETER_ULLBC;
    let llbc = crate::test_support::load_ullbc(path);
    let program = crate::test_support::build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
        std::slice::from_ref(llbc),
        crate::HostStaticAddrs::default(),
        &[],
        &["getattr_str"],
    )
    .expect("harvest getattr_str");
    let mut hits: Vec<String> = Vec::new();
    let mut getattr_str_found = 0usize;
    for f in &program.functions {
        let Some(graph) = f.lazy_graph().get() else {
            continue;
        };
        let leaf = f.name.rsplit("::").next().unwrap_or(f.name.as_str());
        let base = crate::front::clause_spec::unspecialized_leaf(leaf);
        if base == "getattr_str" {
            getattr_str_found += 1;
        }
        let leftovers = leftover_push_roots_paths(graph);
        if !leftovers.is_empty() {
            hits.push(format!(
                "{} leftover={leftovers:?} calls={:?}",
                f.name,
                leftover_call_summaries(graph)
            ));
        }
    }
    assert!(
        getattr_str_found >= 1,
        "harvested getattr_str, functions={}",
        program.functions.len()
    );
    assert!(hits.is_empty(), "harvest leftover push_roots: {hits:#?}");
}

/// Unique look-inside of erased `getattr_str` inlines into
/// `getattr_str_impl`, which residualizes leftover `push_roots`
/// (`jitcode=getattr_str_impl` cursor leftover). PyPy
/// `_handle_getattribute` has no source bracket; `gctransform`
/// inserts `push_roots` after `make_jitcodes`.
#[test]
fn eval_getattr_str_impl_erases_push_roots() {
    let path = crate::runtime_names::artifacts::INTERPRETER_ULLBC;
    let llbc = crate::test_support::load_ullbc(path);
    let caller = crate::test_support::lower_function(
        llbc,
        "pyre_interpreter::baseobjspace::getattr_str_impl",
    )
    .expect("lower getattr_str_impl");
    let leftovers = leftover_push_roots_paths(&caller);
    assert!(
        leftovers.is_empty(),
        "getattr_str_impl leftover push_roots: {leftovers:?} calls={:?}",
        leftover_call_summaries(&caller)
    );
}

/// Harvest of `getattr_str_impl` is the unique-look-inside graph,
/// including spec copies.
#[test]
fn harvested_getattr_str_impl_erases_push_roots() {
    let path = crate::runtime_names::artifacts::INTERPRETER_ULLBC;
    let llbc = crate::test_support::load_ullbc(path);
    let program = crate::test_support::build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
        std::slice::from_ref(llbc),
        crate::HostStaticAddrs::default(),
        &[],
        &["getattr_str_impl"],
    )
    .expect("harvest getattr_str_impl");
    let mut hits: Vec<String> = Vec::new();
    let mut found = 0usize;
    for f in &program.functions {
        let Some(graph) = f.lazy_graph().get() else {
            continue;
        };
        let leaf = f.name.rsplit("::").next().unwrap_or(f.name.as_str());
        let base = crate::front::clause_spec::unspecialized_leaf(leaf);
        if base == "getattr_str_impl" {
            found += 1;
        }
        let leftovers = leftover_push_roots_paths(graph);
        if !leftovers.is_empty() {
            hits.push(format!(
                "{} leftover={leftovers:?} calls={:?}",
                f.name,
                leftover_call_summaries(graph)
            ));
        }
    }
    assert!(
        found >= 1,
        "harvested getattr_str_impl, functions={}",
        program.functions.len()
    );
    assert!(hits.is_empty(), "harvest leftover push_roots: {hits:#?}");
}

fn assert_baseobjspace_fn_erases_push_roots(leaf: &str) {
    let path = crate::runtime_names::artifacts::INTERPRETER_ULLBC;
    let llbc = crate::test_support::load_ullbc(path);
    let full = format!("pyre_interpreter::baseobjspace::{leaf}");
    let caller =
        crate::test_support::lower_function(llbc, &full).unwrap_or_else(|_| panic!("lower {full}"));
    let leftovers = leftover_push_roots_paths(&caller);
    let status = crate::front::mir::shadow_stack_erase::erase_status(llbc, &full);
    assert!(
        leftovers.is_empty(),
        "{leaf} leftover count={} erase_status={status} calls={:?}",
        leftovers.len(),
        leftover_call_summaries(&caller)
    );
}

#[test]
fn eval_getattr_str_module_erases_push_roots() {
    assert_baseobjspace_fn_erases_push_roots("getattr_str_module");
}

#[test]
fn eval_getattr_str_module_lookup_erases_push_roots() {
    assert_baseobjspace_fn_erases_push_roots("getattr_str_module_lookup");
}

#[test]
fn eval_getattr_str_instance_erases_push_roots() {
    assert_baseobjspace_fn_erases_push_roots("getattr_str_instance");
}

#[test]
fn eval_getattr_str_instance_like_override_erases_push_roots() {
    assert_baseobjspace_fn_erases_push_roots("getattr_str_instance_like_override");
}

/// Nested wrap of `name` for `DescrOperation.get_and_call_function`
/// lives in this helper so `getattr_str_impl` stays one depth.
/// Unique look-inside residualizes leftover `push_roots` if the helper
/// Open is not erased.
#[test]
fn eval_get_and_call_attribute_erases_push_roots() {
    let path = crate::runtime_names::artifacts::INTERPRETER_ULLBC;
    let llbc = crate::test_support::load_ullbc(path);
    let caller = crate::test_support::lower_function(
        llbc,
        "pyre_interpreter::baseobjspace::get_and_call_attribute",
    )
    .expect("lower get_and_call_attribute");
    let leftovers = leftover_push_roots_paths(&caller);
    let helper_path = "pyre_interpreter::baseobjspace::get_and_call_attribute";
    let status = crate::front::mir::shadow_stack_erase::erase_status(llbc, helper_path);
    assert!(
        leftovers.is_empty(),
        "get_and_call_attribute leftover count={} erase_status={status} calls={:?}",
        leftovers.len(),
        leftover_call_summaries(&caller)
    );
}

/// Harvest of `get_and_call_attribute` is the unique-look-inside graph,
/// including spec copies.
#[test]
fn harvested_get_and_call_attribute_erases_push_roots() {
    let path = crate::runtime_names::artifacts::INTERPRETER_ULLBC;
    let llbc = crate::test_support::load_ullbc(path);
    let program = crate::test_support::build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
        std::slice::from_ref(llbc),
        crate::HostStaticAddrs::default(),
        &[],
        &["get_and_call_attribute"],
    )
    .expect("harvest get_and_call_attribute");
    let mut hits: Vec<String> = Vec::new();
    let mut found = 0usize;
    for f in &program.functions {
        let Some(graph) = f.lazy_graph().get() else {
            continue;
        };
        let leaf = f.name.rsplit("::").next().unwrap_or(f.name.as_str());
        let base = crate::front::clause_spec::unspecialized_leaf(leaf);
        if base == "get_and_call_attribute" {
            found += 1;
        }
        let leftovers = leftover_push_roots_paths(graph);
        if !leftovers.is_empty() {
            hits.push(format!(
                "{} leftover={leftovers:?} calls={:?}",
                f.name,
                leftover_call_summaries(graph)
            ));
        }
    }
    assert!(
        found >= 1,
        "harvested get_and_call_attribute, functions={}",
        program.functions.len()
    );
    assert!(hits.is_empty(), "harvest leftover push_roots: {hits:#?}");
}

/// Unique look-inside of `space.getattr` residualizes leftover
/// `push_roots` when the 2-element `pin_roots(&[obj, w_name])` run
/// is not erased. `DescrOperation.getattr` has no source bracket;
/// `gctransform` inserts `push_roots` after `make_jitcodes`. Isolated
/// Regular `getattr` is the unique-look-inside graph of jitted
/// `LOAD_ATTR` (`pyopcode.py LOAD_ATTR` `space.getattr`).
#[test]
fn eval_getattr_erases_push_roots() {
    assert_baseobjspace_fn_erases_push_roots("getattr");
}

/// Unique look-inside of `Function.funccall` (`funccall_result`) must
/// erase the `push_roots` bracket on its builtin `fastcall_N` arm so
/// tracing past `TraceTooLong` cannot unwind outer `RootScope`s below a
/// live bracket (`function.py Function.funccall`).
#[test]
fn eval_funccall_result_erases_push_roots() {
    let path = crate::runtime_names::artifacts::INTERPRETER_ULLBC;
    let llbc = crate::test_support::load_ullbc(path);
    let helper_path = "pyre_interpreter::function::funccall_result";
    let caller =
        crate::test_support::lower_function(llbc, helper_path).expect("lower funccall_result");
    let leftovers = leftover_push_roots_paths(&caller);
    let status = crate::front::mir::shadow_stack_erase::erase_status(llbc, helper_path);
    assert!(
        leftovers.is_empty(),
        "funccall_result leftover push_roots={leftovers:?} erase_status={status} calls={:?}",
        leftover_call_summaries(&caller)
    );
}

fn function_path_leaves(graph: &crate::model::FunctionGraph) -> Vec<String> {
    leftover_call_summaries(graph)
        .iter()
        .filter_map(|summary| {
            if let Some(path) = summary.strip_prefix("FunctionPath(") {
                let path = path.trim_end_matches(')');
                let leaf = path.rsplit("::").next().unwrap_or(path);
                return Some(crate::front::clause_spec::unspecialized_leaf(leaf).to_string());
            }
            let rest = summary.strip_prefix("Method(")?;
            let name = rest.split(',').next()?.trim();
            Some(crate::front::clause_spec::unspecialized_leaf(name).to_string())
        })
        .collect()
}

/// Jitted `LOAD_ATTR` is `getname_w` plus `space.getattr` plus
/// `pushvalue` (`pyopcode.py LOAD_ATTR`). Unique look-inside of
/// `getattr_str` with a rust `&str` identity-aliases
/// `prebuilt_wtf8_storage` and residual-calls `_pure_lookup_where_with_method_cache`
/// with a non-STR pointer. The jitted arm keeps `self` as the GCREF
/// local; `FrameAnchor` is the native cache arm only. A tracing-time
/// shadow-stack index in the compiled loop `pop_to`s that depth in BH
/// (`shadowstack.py` `pop_roots` uses the live top, not a recorded index).
fn load_attr_cached_frame_anchor_leftovers(graph: &crate::model::FunctionGraph) -> Vec<String> {
    leftover_call_summaries(graph)
        .into_iter()
        .filter(|summary| {
            summary.contains("FrameAnchor")
                || summary.contains("frame_anchor")
                || summary.contains("push_anchored")
        })
        .collect()
}

#[test]
fn eval_to_bool_jitted_has_no_frame_anchor() {
    let path = crate::runtime_names::artifacts::INTERPRETER_ULLBC;
    let llbc = crate::test_support::load_ullbc(path);
    let caller = crate::test_support::lower_function(llbc, "eval::<Impl>::to_bool")
        .expect("lower eval::<Impl>::to_bool");
    let calls = leftover_call_summaries(&caller);
    let anchors = load_attr_cached_frame_anchor_leftovers(&caller);
    assert!(
        anchors.is_empty(),
        "jitted TO_BOOL must not residualize FrameAnchor: {anchors:?} calls={calls:?}"
    );
}

#[test]
fn harvested_to_bool_jitted_has_no_frame_anchor() {
    let path = crate::runtime_names::artifacts::INTERPRETER_ULLBC;
    let llbc = crate::test_support::load_ullbc(path);
    let program = crate::test_support::build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
        std::slice::from_ref(llbc),
        crate::HostStaticAddrs::default(),
        &[],
        &["to_bool"],
    )
    .expect("harvest to_bool");
    let mut hits: Vec<String> = Vec::new();
    let mut found = 0usize;
    for f in &program.functions {
        let Some(graph) = f.lazy_graph().get() else {
            continue;
        };
        let leaf = f.name.rsplit("::").next().unwrap_or(f.name.as_str());
        let base = crate::front::clause_spec::unspecialized_leaf(leaf);
        if base != "to_bool" {
            continue;
        }
        found += 1;
        let anchors = load_attr_cached_frame_anchor_leftovers(graph);
        if !anchors.is_empty() {
            hits.push(format!(
                "{} anchors={anchors:?} calls={:?}",
                f.name,
                leftover_call_summaries(graph)
            ));
        }
    }
    assert!(
        found >= 1,
        "harvested to_bool, functions={}",
        program.functions.len()
    );
    assert!(hits.is_empty(), "harvested TO_BOOL FrameAnchor: {hits:#?}");
}

#[test]
fn eval_load_attr_cached_jitted_uses_wrapped_getattr() {
    let path = crate::runtime_names::artifacts::INTERPRETER_ULLBC;
    let llbc = crate::test_support::load_ullbc(path);
    let caller = crate::test_support::lower_function(llbc, "eval::<Impl>::load_attr_cached")
        .expect("lower eval::<Impl>::load_attr_cached");
    let leftovers = leftover_push_roots_paths(&caller);
    let leaves = function_path_leaves(&caller);
    let calls = leftover_call_summaries(&caller);
    let anchors = load_attr_cached_frame_anchor_leftovers(&caller);
    assert!(
        leftovers.is_empty(),
        "load_attr_cached leftover push_roots: {leftovers:?} calls={calls:?}"
    );
    assert!(
        anchors.is_empty(),
        "jitted LOAD_ATTR must not residualize FrameAnchor: {anchors:?} calls={calls:?}"
    );
    assert!(
        leaves
            .iter()
            .any(|leaf| leaf == "getattr" || leaf == "load_attr_getattr"),
        "jitted LOAD_ATTR should call getattr / load_attr_getattr: leaves={leaves:?} calls={calls:?}"
    );
    assert!(
        leaves.iter().all(|leaf| leaf != "getattr_str"),
        "jitted LOAD_ATTR must not call getattr_str with a rust &str: leaves={leaves:?} calls={calls:?}"
    );
}

/// Value path of jitted `LOAD_ATTR` (`pyopcode.py LOAD_ATTR`
/// `space.getattr`). Own Open so `FrameAnchor` in `load_attr_cached`
/// does not refuse erase. The helper does not take `&mut PyFrame`.
#[test]
fn eval_load_attr_getattr_erases_push_roots() {
    let path = crate::runtime_names::artifacts::INTERPRETER_ULLBC;
    let llbc = crate::test_support::load_ullbc(path);
    let caller =
        crate::test_support::lower_function(llbc, "pyre_interpreter::eval::load_attr_getattr")
            .unwrap_or_else(|err| panic!("lower load_attr_getattr: {err}"));
    let leftovers = leftover_push_roots_paths(&caller);
    let leaves = function_path_leaves(&caller);
    let calls = leftover_call_summaries(&caller);
    let status = crate::front::mir::shadow_stack_erase::erase_status(
        llbc,
        "pyre_interpreter::eval::load_attr_getattr",
    );
    assert!(
        leftovers.is_empty(),
        "load_attr_getattr leftover count={} erase_status={status} calls={calls:?}",
        leftovers.len()
    );
    assert!(
        leaves.iter().any(|leaf| leaf == "getattr"),
        "load_attr_getattr should call getattr: leaves={leaves:?} calls={calls:?}"
    );
    assert!(
        leaves.iter().all(|leaf| leaf != "getattr_str"),
        "load_attr_getattr must not call getattr_str: leaves={leaves:?} calls={calls:?}"
    );
}

/// Harvest of `getattr` is the unique-look-inside graph of jitted
/// `LOAD_ATTR` (`pyopcode.py LOAD_ATTR` `space.getattr`), including
/// spec copies.
#[test]
fn harvested_getattr_erases_push_roots() {
    let path = crate::runtime_names::artifacts::INTERPRETER_ULLBC;
    let llbc = crate::test_support::load_ullbc(path);
    let program = crate::test_support::build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
        std::slice::from_ref(llbc),
        crate::HostStaticAddrs::default(),
        &[],
        &["getattr"],
    )
    .expect("harvest getattr");
    let mut hits: Vec<String> = Vec::new();
    let mut found = 0usize;
    for f in &program.functions {
        let Some(graph) = f.lazy_graph().get() else {
            continue;
        };
        let leaf = f.name.rsplit("::").next().unwrap_or(f.name.as_str());
        let base = crate::front::clause_spec::unspecialized_leaf(leaf);
        if base == "getattr" {
            found += 1;
        }
        let leftovers = leftover_push_roots_paths(graph);
        if !leftovers.is_empty() {
            hits.push(format!(
                "{} leftover={leftovers:?} calls={:?}",
                f.name,
                leftover_call_summaries(graph)
            ));
        }
    }
    assert!(
        found >= 1,
        "harvested getattr, functions={}",
        program.functions.len()
    );
    assert!(hits.is_empty(), "harvest leftover push_roots: {hits:#?}");
}

/// Harvest of `load_attr_cached` is the unique-look-inside graph of
/// jitted `LOAD_ATTR`. Isolated Regular already asserts getattr not
/// getattr_str; harvest includes spec copies.
#[test]
fn harvested_load_attr_cached_jitted_uses_wrapped_getattr() {
    let path = crate::runtime_names::artifacts::INTERPRETER_ULLBC;
    let llbc = crate::test_support::load_ullbc(path);
    let program = crate::test_support::build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
        std::slice::from_ref(llbc),
        crate::HostStaticAddrs::default(),
        &[],
        &["load_attr_cached"],
    )
    .expect("harvest load_attr_cached");
    let mut hits: Vec<String> = Vec::new();
    let mut found = 0usize;
    let mut getattr_hits = 0usize;
    let mut getattr_str_hits = 0usize;
    for f in &program.functions {
        let Some(graph) = f.lazy_graph().get() else {
            continue;
        };
        let leaf = f.name.rsplit("::").next().unwrap_or(f.name.as_str());
        let base = crate::front::clause_spec::unspecialized_leaf(leaf);
        if base != "load_attr_cached" {
            continue;
        }
        found += 1;
        let leftovers = leftover_push_roots_paths(graph);
        let leaves = function_path_leaves(graph);
        let anchors = load_attr_cached_frame_anchor_leftovers(graph);
        if leaves
            .iter()
            .any(|leaf| leaf == "getattr" || leaf == "load_attr_getattr")
        {
            getattr_hits += 1;
        }
        if leaves.iter().any(|leaf| leaf == "getattr_str") {
            getattr_str_hits += 1;
        }
        if !leftovers.is_empty()
            || !anchors.is_empty()
            || leaves.iter().any(|leaf| leaf == "getattr_str")
        {
            hits.push(format!(
                "{} leftover={leftovers:?} anchors={anchors:?} leaves={leaves:?} calls={:?}",
                f.name,
                leftover_call_summaries(graph)
            ));
        }
    }
    assert!(
        found >= 1,
        "harvested load_attr_cached, functions={}",
        program.functions.len()
    );
    assert!(
        getattr_hits >= 1,
        "harvested load_attr_cached should call getattr / load_attr_getattr: hits={hits:#?}"
    );
    assert_eq!(
        getattr_str_hits, 0,
        "harvested load_attr_cached must not call getattr_str: hits={hits:#?}"
    );
    assert!(hits.is_empty(), "harvest leftover push_roots: {hits:#?}");
}

fn local_fun_paths_ending(llbc: &Llbc, suffix: &str) -> Vec<String> {
    llbc.iter_local_fns()
        .filter_map(|fd| {
            let path = fd.item_meta.name_path();
            path.ends_with(suffix).then(|| path.to_string())
        })
        .collect()
}

/// Unique look-inside of `getcode` / `co_flags` from a novable sortkey
/// loop records `cast_int_to_ptr/i>r` of the flavor-raw `*const
/// CodeObject` `w_code_get_ptr` returns. BH then panics
/// `bhimpl_cast_int_to_ptr: not an odd int` (`blackhole.py`
/// `bhimpl_cast_int_to_ptr` is GCREF tagged-int). Isolated Regular
/// `PyFrame::getcode` is the origin `copygraph` clones into
/// `getcode__AccessDirect_None`. `rewrite_op_force_cast` /
/// `_int_to_int_cast` identity-folds int → raw Ptr.
#[test]
fn eval_getcode_cast_int_to_ptr_of_codeobject_is_int_identity() {
    let path = crate::runtime_names::artifacts::INTERPRETER_ULLBC;
    let llbc = crate::test_support::load_ullbc(path);
    let paths = local_fun_paths_ending(llbc, "::getcode");
    assert!(!paths.is_empty(), "no local FunDecl ending ::getcode");
    let mut hits: Vec<String> = Vec::new();
    crate::test_support::with_lowering(llbc, |ctx| {
        for fd in llbc.iter_local_fns() {
            if !fd.has_unstructured_body() {
                continue;
            }
            let name_path = fd.item_meta.name_path();
            if !name_path.ends_with("::getcode") {
                continue;
            }
            let graph =
                super::lower_fun_decl(ctx, fd).unwrap_or_else(|e| panic!("lower {name_path}: {e}"));
            let leftover = leftover_cast_int_to_ptr_summaries(&graph);
            if !leftover.is_empty() {
                hits.push(format!(
                    "{name_path} leftover={leftover:?} ops={:?}",
                    dump_graph_ops(&graph)
                ));
            }
        }
    });
    assert!(
        hits.is_empty(),
        "getcode leftover cast_int_to_ptr: {hits:#?} paths={paths:?}"
    );
}

/// Isolated Regular `PyFrame::co_flags` reads `getcode().flags.bits()`.
/// The raw `CodeObject` pointer stays int-kind; flags is GETFIELD_RAW,
/// not CAST_INT_TO_PTR of the even heap address.
#[test]
fn eval_co_flags_cast_int_to_ptr_of_codeobject_is_int_identity() {
    let path = crate::runtime_names::artifacts::INTERPRETER_ULLBC;
    let llbc = crate::test_support::load_ullbc(path);
    let paths = local_fun_paths_ending(llbc, "::co_flags");
    assert!(!paths.is_empty(), "no local FunDecl ending ::co_flags");
    let mut hits: Vec<String> = Vec::new();
    crate::test_support::with_lowering(llbc, |ctx| {
        for fd in llbc.iter_local_fns() {
            if !fd.has_unstructured_body() {
                continue;
            }
            let name_path = fd.item_meta.name_path();
            if !name_path.ends_with("::co_flags") {
                continue;
            }
            let graph =
                super::lower_fun_decl(ctx, fd).unwrap_or_else(|e| panic!("lower {name_path}: {e}"));
            let leftover = leftover_cast_int_to_ptr_summaries(&graph);
            if !leftover.is_empty() {
                hits.push(format!(
                    "{name_path} leftover={leftover:?} ops={:?}",
                    dump_graph_ops(&graph)
                ));
            }
        }
    });
    assert!(
        hits.is_empty(),
        "co_flags leftover cast_int_to_ptr: {hits:#?} paths={paths:?}"
    );
}

/// Harvest of `getcode` / `co_flags` is the unique-look-inside graph,
/// including AccessDirect copies after jtransform. Isolated Regular
/// must already keep the raw pointer int-kind; harvest + jtransform
/// with production `raw_alloc_flavor_structs` must not emit
/// `cast_int_to_ptr/i>r`.
#[test]
fn harvested_getcode_cast_int_to_ptr_of_codeobject_is_int_identity() {
    let path = crate::runtime_names::artifacts::INTERPRETER_ULLBC;
    let llbc = crate::test_support::load_ullbc(path);
    let program = crate::test_support::build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
        std::slice::from_ref(llbc),
        crate::HostStaticAddrs::default(),
        &[],
        &["getcode", "co_flags", "w_code_get_ptr"],
    )
    .expect("harvest getcode/co_flags/w_code_get_ptr");
    let _origins =
        crate::test_support::register_struct_origins_serialized(program.struct_origins.clone());
    let mut cc = crate::codewriter::call::CallControl::new();
    cc.raw_alloc_flavor_structs = program.raw_alloc_flavor_structs.clone();
    cc.set_known_struct_names(program.known_struct_names.clone());
    cc.set_struct_fields(program.struct_fields.clone());
    for func in &program.functions {
        let path = if func.module_path.is_empty() {
            crate::CallPath::from_segments([func.name.as_str()])
        } else {
            crate::CallPath::from_segments([func.module_path.as_str(), func.name.as_str()])
        };
        if let Some(graph) = func.lazy_graph().get() {
            cc.register_function_graph(path, graph.clone());
        }
    }
    let config = crate::codewriter::jtransform::GraphTransformConfig::default();
    let mut hits: Vec<String> = Vec::new();
    let mut found = 0usize;
    for f in &program.functions {
        let Some(graph) = f.lazy_graph().get() else {
            continue;
        };
        let leaf = f.name.rsplit("::").next().unwrap_or(f.name.as_str());
        let base = crate::front::clause_spec::unspecialized_leaf(leaf);
        if base != "getcode" && base != "co_flags" {
            continue;
        }
        found += 1;
        let front_leftover = leftover_cast_int_to_ptr_summaries(graph);
        let out = crate::codewriter::jtransform::Transformer::new(&config)
            .with_callcontrol(&mut cc)
            .transform(graph);
        let mut xf = out.graph;
        crate::codewriter::type_state::promote_gc_field_bases(&mut xf, Some(&cc));
        let xf_leftover = leftover_cast_int_to_ptr_summaries(&xf);
        if !front_leftover.is_empty() || !xf_leftover.is_empty() {
            hits.push(format!(
                "{} front={front_leftover:?} xf={xf_leftover:?} ops={:?} xf_ops={:?}",
                f.name,
                dump_graph_ops(graph),
                dump_graph_ops(&xf)
            ));
        }
    }
    assert!(
        found >= 2,
        "harvested getcode and co_flags, functions={}",
        program.functions.len()
    );
    assert!(
        hits.is_empty(),
        "harvest leftover cast_int_to_ptr of CodeObject: {hits:#?}"
    );
}

/// `OwnerRootGuard::new(GcRef(ptr as usize))` is the GCREF word
/// (`owner_root_guard.rs`). `ptr as usize` of the NewWithVtable frame
/// must not survive as `cast_ptr_to_int/r>i`: BH
/// `bhimpl_cast_ptr_to_int` asserts a tagged immediate.
#[test]
fn harvested_new_malloc_typed_has_no_cast_ptr_to_int() {
    let rlib = crate::runtime_names::artifacts::MAJIT_RLIB_ULLBC;
    let object = crate::runtime_names::artifacts::OBJECT_ULLBC;
    let interpreter = crate::runtime_names::artifacts::INTERPRETER_ULLBC;
    let rlib = crate::test_support::load_ullbc(rlib);
    let object = crate::test_support::load_ullbc(object);
    let interpreter = crate::test_support::load_ullbc(interpreter);
    let program = crate::test_support::build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
        &[rlib, object, interpreter],
        crate::HostStaticAddrs::default(),
        &["pyframe"],
        &["new_malloc_typed"],
    )
    .expect("harvest new_malloc_typed");
    let _origins =
        crate::test_support::register_struct_origins_serialized(program.struct_origins.clone());
    let mut cc = crate::codewriter::call::CallControl::new();
    cc.raw_alloc_flavor_structs = program.raw_alloc_flavor_structs.clone();
    cc.set_known_struct_names(program.known_struct_names.clone());
    cc.set_struct_fields(program.struct_fields.clone());
    for func in &program.functions {
        let path = if func.module_path.is_empty() {
            crate::CallPath::from_segments([func.name.as_str()])
        } else {
            crate::CallPath::from_segments([func.module_path.as_str(), func.name.as_str()])
        };
        if let Some(graph) = func.lazy_graph().get() {
            cc.register_function_graph(path, graph.clone());
        }
    }
    let config = crate::codewriter::jtransform::GraphTransformConfig::default();
    let mut hits: Vec<String> = Vec::new();
    let mut found = 0usize;
    for f in &program.functions {
        let Some(graph) = f.lazy_graph().get() else {
            continue;
        };
        if !f.name.contains("new_malloc_typed") {
            continue;
        }
        found += 1;
        let front_leftover = leftover_cast_ptr_to_int_summaries(graph);
        let out = crate::codewriter::jtransform::Transformer::new(&config)
            .with_callcontrol(&mut cc)
            .transform(graph);
        let mut xf = out.graph;
        crate::codewriter::type_state::promote_gc_field_bases(&mut xf, Some(&cc));
        let xf_leftover = leftover_cast_ptr_to_int_summaries(&xf);
        if !front_leftover.is_empty() || !xf_leftover.is_empty() {
            hits.push(format!(
                "{} front={front_leftover:?} xf={xf_leftover:?} xf_ops={:?}",
                f.name,
                dump_graph_ops(&xf)
            ));
        }
    }
    assert!(
        found >= 1,
        "harvested new_malloc_typed, functions={}",
        program.functions.len()
    );
    assert!(
        hits.is_empty(),
        "harvest leftover cast_ptr_to_int of FrameBox: {hits:#?}"
    );
}

/// `enter_recursive_frame` does `frame as usize` of a heap PyFrame and
/// `getexecutioncontext() as RecursionHome`. Both are GCREF→Int
/// `cast_ptr_to_int/r>i`. `blackhole.py bhimpl_cast_ptr_to_int` asserts
/// a tagged immediate, so unique look-inside of this jitcode panics on
/// the even heap pointer. `rstack.py stack_check` stays out of jitcodes
/// (`driver.py stackcheckinsertion_lltype` after `make_jitcodes`); this
/// function is that seam's Python-frame half and must be
/// `dont_look_inside` (graphless) the same way.
#[test]
fn harvested_enter_recursive_frame_is_dont_look_inside() {
    let rlib = crate::runtime_names::artifacts::MAJIT_RLIB_ULLBC;
    let object = crate::runtime_names::artifacts::OBJECT_ULLBC;
    let interpreter = crate::runtime_names::artifacts::INTERPRETER_ULLBC;
    let rlib = crate::test_support::load_ullbc(rlib);
    let object = crate::test_support::load_ullbc(object);
    let interpreter = crate::test_support::load_ullbc(interpreter);
    let program = crate::test_support::build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
        &[rlib, object, interpreter],
        crate::HostStaticAddrs::default(),
        &["call"],
        &["enter_recursive_frame"],
    )
    .expect("harvest enter_recursive_frame");
    let mut found_header = 0usize;
    let mut found_graph = 0usize;
    let mut hits: Vec<String> = Vec::new();
    let mut return_types: Vec<(String, Option<String>)> = Vec::new();
    let mut policy = crate::codewriter::policy::DefaultJitPolicy::new();
    for f in &program.functions {
        if !f.name.contains("enter_recursive_frame") {
            continue;
        }
        found_header += 1;
        return_types.push((f.name.clone(), f.return_type.clone()));
        let Some(graph) = f.lazy_graph().get() else {
            continue;
        };
        found_graph += 1;
        let look = crate::codewriter::policy::JitPolicy::look_inside_graph(&mut policy, graph);
        let leftover = leftover_cast_ptr_to_int_summaries(graph);
        hits.push(format!(
            "{} look={look} jit_look_inside={:?} hints={:?} leftover={leftover:?} ops={:?}",
            f.name,
            graph.func.jit_look_inside,
            graph.hints,
            dump_graph_ops(graph)
        ));
    }
    assert!(
        found_header >= 1,
        "harvested enter_recursive_frame header, functions={}",
        program.functions.len()
    );
    // Unique look-inside leftover is `r>i`: RecursionDepthGuard is
    // `repr(transparent)` over usize, so FUNC.RESULT is the int word.
    // A `"ref"` stamp puts the TLS stack-height token in the jitframe
    // gcmap and `walk_immortal_rec` loads it as a PyObject.
    assert!(
        return_types
            .iter()
            .any(|(_, ty)| { matches!(ty.as_deref(), Some("u64" | "i64" | "usize" | "uSize")) }),
        "enter_recursive_frame FUNC.RESULT must be the usize token, not a GCREF: {return_types:?}"
    );
    let looks_inside = hits.iter().any(|h| h.contains("look=true"));
    assert!(
        found_graph == 0 || !looks_inside,
        "dont_look_inside enter_recursive_frame must residualize native; CAST of a heap GCREF is bhimpl_cast_ptr_to_int: {hits:#?}"
    );
}

/// The traced `execute_frame` seam is the same `dont_look_inside` as
/// `enter_recursive_frame`, split into word-returning pieces so leftover
/// dest banks are `>i` (depth) and `>r` (claim). Looking inside would
/// emit `cast_ptr_to_int/r>i` of a heap PyFrame (`blackhole.py`
/// `bhimpl_cast_ptr_to_int`).
#[test]
fn harvested_traced_recursion_slot_helpers_are_dont_look_inside() {
    let rlib = crate::runtime_names::artifacts::MAJIT_RLIB_ULLBC;
    let object = crate::runtime_names::artifacts::OBJECT_ULLBC;
    let interpreter = crate::runtime_names::artifacts::INTERPRETER_ULLBC;
    let rlib = crate::test_support::load_ullbc(rlib);
    let object = crate::test_support::load_ullbc(object);
    let interpreter = crate::test_support::load_ullbc(interpreter);
    let program = crate::test_support::build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
        &[rlib, object, interpreter],
        crate::HostStaticAddrs::default(),
        &["call"],
        &[
            "recursion_saved_depth",
            "recursion_accounted_activation",
            "charge_recursive_frame",
            "restore_recursive_frame",
        ],
    )
    .expect("harvest traced recursion slot helpers");
    let mut found_header = 0usize;
    let mut found_graph = 0usize;
    let mut hits: Vec<String> = Vec::new();
    let mut depth_types: Vec<(String, Option<String>)> = Vec::new();
    let mut claim_types: Vec<(String, Option<String>)> = Vec::new();
    let mut policy = crate::codewriter::policy::DefaultJitPolicy::new();
    for f in &program.functions {
        let leaf = crate::front::clause_spec::unspecialized_leaf(
            f.name.rsplit("::").next().unwrap_or(f.name.as_str()),
        );
        match leaf {
            "recursion_saved_depth"
            | "recursion_accounted_activation"
            | "charge_recursive_frame"
            | "restore_recursive_frame" => {}
            _ => continue,
        }
        found_header += 1;
        if leaf == "recursion_saved_depth" {
            depth_types.push((f.name.clone(), f.return_type.clone()));
        }
        if leaf == "recursion_accounted_activation" {
            claim_types.push((f.name.clone(), f.return_type.clone()));
        }
        let Some(graph) = f.lazy_graph().get() else {
            continue;
        };
        found_graph += 1;
        let look = crate::codewriter::policy::JitPolicy::look_inside_graph(&mut policy, graph);
        let leftover = leftover_cast_ptr_to_int_summaries(graph);
        hits.push(format!(
            "{} look={look} jit_look_inside={:?} leftover={leftover:?} ops={:?}",
            f.name,
            graph.func.jit_look_inside,
            dump_graph_ops(graph)
        ));
    }
    assert!(
        found_header >= 4,
        "harvested traced recursion slot headers, functions={}",
        program.functions.len()
    );
    assert!(
        depth_types
            .iter()
            .any(|(_, ty)| { matches!(ty.as_deref(), Some("u64" | "i64" | "usize" | "uSize")) }),
        "recursion_saved_depth FUNC.RESULT must be the depth word: {depth_types:?}"
    );
    assert!(
        claim_types.iter().any(|(_, ty)| {
            ty.as_deref()
                .is_some_and(|s| s.contains("PyFrame") || s.contains("ref") || s.contains("Ref"))
        }),
        "recursion_accounted_activation FUNC.RESULT must be a GCREF frame pointer: {claim_types:?}"
    );
    let looks_inside = hits.iter().any(|h| h.contains("look=true"));
    assert!(
        found_graph == 0 || !looks_inside,
        "dont_look_inside traced recursion slot helpers must residualize native: {hits:#?}"
    );
}

/// `eval_frame_plain_with_resume` leftover-calls `enter_recursive_frame`
/// then InlineCall `dispatch_frame`. That body is `pyframe.py execute_frame`
/// after `ec.enter`; it is not `dont_look_inside`. A leftover residual of
/// the Call is an unbound `symbolic_fnaddr_for_path` and aborts the walk.
#[test]
fn harvested_eval_frame_plain_with_resume_inline_calls_dispatch_frame() {
    let rlib = crate::runtime_names::artifacts::MAJIT_RLIB_ULLBC;
    let object = crate::runtime_names::artifacts::OBJECT_ULLBC;
    let interpreter = crate::runtime_names::artifacts::INTERPRETER_ULLBC;
    let rlib = crate::test_support::load_ullbc(rlib);
    let object = crate::test_support::load_ullbc(object);
    let interpreter = crate::test_support::load_ullbc(interpreter);
    let program = crate::test_support::build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
        &[rlib, object, interpreter],
        crate::HostStaticAddrs::default(),
        &["eval", "pyframe"],
        &[
            "eval_frame_plain_with_resume",
            "dispatch_frame",
            "execute_frame",
        ],
    )
    .expect("harvest dispatch_frame");
    let _origins =
        crate::test_support::register_struct_origins_serialized(program.struct_origins.clone());
    let (resume_paths, after_paths, portal_paths, mut cc) =
        crate::local_crates::with_local_crate_root("pyre_interpreter", || {
            let mut cc = crate::codewriter::call::CallControl::new();
            cc.raw_alloc_flavor_structs = program.raw_alloc_flavor_structs.clone();
            cc.set_known_struct_names(program.known_struct_names.clone());
            cc.set_struct_fields(program.struct_fields.clone());
            let mut resume_paths = Vec::new();
            let mut after_paths = Vec::new();
            let mut portal_paths = Vec::new();
            for func in &program.functions {
                let leaf = crate::front::clause_spec::unspecialized_leaf(
                    func.name.rsplit("::").next().unwrap_or(func.name.as_str()),
                );
                let Some(g) = func.lazy_graph().get() else {
                    continue;
                };
                match func.self_ty_root.as_deref() {
                    Some(owner) => {
                        let path = crate::CallPath::for_impl_method(owner, &func.name);
                        if leaf == "execute_frame" {
                            portal_paths.push(path.clone());
                        }
                        cc.register_function_graph(path, g.clone());
                    }
                    None => {
                        for path in crate::free_function_alias_paths(
                            &func.name,
                            &func.module_path,
                            &program.struct_fields.foreign_callables,
                        ) {
                            if leaf == "eval_frame_plain_with_resume" {
                                resume_paths.push(path.clone());
                            }
                            if leaf == "dispatch_frame" {
                                after_paths.push(path.clone());
                            }
                            cc.register_function_graph(path, g.clone());
                        }
                    }
                }
            }
            let mut policy = crate::codewriter::policy::DefaultJitPolicy::new();
            if let Some(root) = portal_paths.first() {
                cc.find_helper_graphs(&mut policy, std::slice::from_ref(root));
            }
            (resume_paths, after_paths, portal_paths, cc)
        });
    let mut policy = crate::codewriter::policy::DefaultJitPolicy::new();
    let mut after_look = Vec::new();
    for f in &program.functions {
        let leaf = crate::front::clause_spec::unspecialized_leaf(
            f.name.rsplit("::").next().unwrap_or(f.name.as_str()),
        );
        if leaf != "dispatch_frame" {
            continue;
        }
        let Some(graph) = f.lazy_graph().get() else {
            continue;
        };
        let unsupported =
            crate::codewriter::policy::contains_unsupported_variable_type(graph, true, true, true);
        let look = crate::codewriter::policy::JitPolicy::look_inside_graph(&mut policy, graph);
        after_look.push(format!(
            "{} look={look} unsupported={unsupported} jit_look_inside={:?} elidable={} module={:?} hints={:?}",
            f.name,
            graph.func.jit_look_inside,
            graph.func.elidable,
            graph.func.module,
            graph.hints,
        ));
    }
    eprintln!(
        "after_paths={after_paths:?} after_candidates={:?} after_look={after_look:?}",
        after_paths
            .iter()
            .map(|p| (p.clone(), cc.is_candidate(p)))
            .collect::<Vec<_>>(),
    );
    let config = crate::codewriter::jtransform::GraphTransformConfig::default();
    let mut inline_after = 0usize;
    let mut residual_after = 0usize;
    let mut leftover_after = Vec::new();
    for f in &program.functions {
        let leaf = crate::front::clause_spec::unspecialized_leaf(
            f.name.rsplit("::").next().unwrap_or(f.name.as_str()),
        );
        if leaf != "eval_frame_plain_with_resume" {
            continue;
        }
        let Some(graph) = f.lazy_graph().get() else {
            continue;
        };
        leftover_after = leftover_call_summaries(graph)
            .into_iter()
            .filter(|s| s.contains("dispatch_frame"))
            .collect();
        let xf = crate::codewriter::jtransform::Transformer::new(&config)
            .with_callcontrol(&mut cc)
            .transform(graph)
            .graph;
        for op in xf.blocks.iter().flat_map(|b| b.operations.iter()) {
            match &op.kind {
                crate::model::OpKind::InlineCall { jitcode, .. }
                    if jitcode.name.contains("dispatch_frame") =>
                {
                    inline_after += 1;
                }
                crate::model::OpKind::CallResidual { funcptr, .. } => {
                    let residual = match funcptr {
                        crate::model::CallFuncPtr::Target(
                            crate::model::CallTarget::FunctionPath { segments, .. },
                        ) => segments.iter().any(|s| s.contains("dispatch_frame")),
                        crate::model::CallFuncPtr::Target(crate::model::CallTarget::Method {
                            name,
                            ..
                        }) => name.contains("dispatch_frame"),
                        _ => false,
                    };
                    if residual {
                        residual_after += 1;
                    }
                }
                crate::model::OpKind::Call {
                    target: crate::model::CallTarget::FunctionPath { segments, .. },
                    ..
                } if segments.iter().any(|s| s.contains("dispatch_frame")) => {
                    residual_after += 1;
                }
                _ => {}
            }
        }
    }
    eprintln!(
        "resume_paths={resume_paths:?} portal_paths={portal_paths:?} leftover_after={leftover_after:?} inline_after={inline_after} residual_after={residual_after}"
    );
    assert!(!after_paths.is_empty(), "harvested dispatch_frame");
    assert!(
        after_paths.iter().any(|path| cc.is_candidate(path)),
        "dispatch_frame must be a find_all_graphs candidate from execute_frame: look={after_look:?}"
    );
    assert!(
        inline_after >= 1,
        "eval_frame_plain_with_resume must InlineCall dispatch_frame; leftover={leftover_after:?} residual={residual_after} look={after_look:?}"
    );
    assert_eq!(
        residual_after, 0,
        "eval_frame_plain_with_resume must not residual-call dispatch_frame; look={after_look:?}"
    );
}

/// `executioncontext.py enter` stores the GCREF frame (`f_backref` /
/// `topframeref = jit.virtual_ref(frame)`). A `frame as usize` probe in
/// the look-inside-able body is `cast_ptr_to_int/r>i`; BH
/// `bhimpl_cast_ptr_to_int` asserts a tagged immediate and panics on the
/// even heap pointer. Keep the GCREF as GCREF.
#[test]
fn harvested_enter_has_no_cast_ptr_to_int() {
    let rlib = crate::runtime_names::artifacts::MAJIT_RLIB_ULLBC;
    let object = crate::runtime_names::artifacts::OBJECT_ULLBC;
    let interpreter = crate::runtime_names::artifacts::INTERPRETER_ULLBC;
    let rlib = crate::test_support::load_ullbc(rlib);
    let object = crate::test_support::load_ullbc(object);
    let interpreter = crate::test_support::load_ullbc(interpreter);
    let program = crate::test_support::build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
        &[rlib, object, interpreter],
        crate::HostStaticAddrs::default(),
        &["executioncontext"],
        &["enter"],
    )
    .expect("harvest ExecutionContext::enter");
    let mut hits: Vec<String> = Vec::new();
    let mut found = 0usize;
    for f in &program.functions {
        let Some(graph) = f.lazy_graph().get() else {
            continue;
        };
        // `cpyext::pyobject::enter` shares the leaf name; only
        // `ExecutionContext::enter` stores the GCREF frame.
        let in_executioncontext = f
            .module_path
            .split("::")
            .any(|seg| seg == "executioncontext");
        let is_enter = in_executioncontext && (f.name == "enter" || f.name.starts_with("enter__"));
        if !is_enter {
            continue;
        }
        found += 1;
        let front_leftover = leftover_cast_ptr_to_int_summaries(graph);
        if !front_leftover.is_empty() {
            hits.push(format!(
                "{} front={front_leftover:?} front_ops={:?}",
                f.name,
                dump_graph_ops(graph)
            ));
        }
    }
    assert!(
        found >= 1,
        "harvested ExecutionContext::enter, functions={}",
        program.functions.len()
    );
    assert!(
        hits.is_empty(),
        "harvest leftover cast_ptr_to_int of enter: {hits:#?}"
    );
}

/// Unique look-inside of the portal inlines `cached_root_raw`. The helper
/// is `gc_enter_roots_frame`'s cache word (`shadowstack.py`). The load
/// lives on `ExecutionContext` so looking inside is `getfield_gc_i` of
/// that usize, not `cast_ptr_to_int/r>i` of an Opaque `*const` from
/// pyre-jit LLBC. BH `bhimpl_cast_ptr_to_int` asserts a tagged immediate
/// and panics on the even heap pointer.
#[test]
fn cached_root_raw_has_no_cast_ptr_to_int() {
    let rlib = crate::runtime_names::artifacts::MAJIT_RLIB_ULLBC;
    let object = crate::runtime_names::artifacts::OBJECT_ULLBC;
    let interpreter = crate::runtime_names::artifacts::INTERPRETER_ULLBC;
    let rlib = crate::test_support::load_ullbc(rlib);
    let object = crate::test_support::load_ullbc(object);
    let interpreter = crate::test_support::load_ullbc(interpreter);
    let program = crate::test_support::build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
        &[rlib, object, interpreter],
        crate::HostStaticAddrs::default(),
        &["executioncontext"],
        &["cached_root_raw", "root_stack_slot_raw"],
    )
    .expect("harvest cached_root_raw");
    let _origins =
        crate::test_support::register_struct_origins_serialized(program.struct_origins.clone());
    let mut cc = crate::codewriter::call::CallControl::new();
    cc.raw_alloc_flavor_structs = program.raw_alloc_flavor_structs.clone();
    cc.set_known_struct_names(program.known_struct_names.clone());
    cc.set_struct_fields(program.struct_fields.clone());
    for func in &program.functions {
        let path = if func.module_path.is_empty() {
            crate::CallPath::from_segments([func.name.as_str()])
        } else {
            crate::CallPath::from_segments([func.module_path.as_str(), func.name.as_str()])
        };
        if let Some(g) = func.lazy_graph().get() {
            cc.register_function_graph(path, g.clone());
        }
    }
    let config = crate::codewriter::jtransform::GraphTransformConfig::default();
    let mut hits: Vec<String> = Vec::new();
    let mut found_cached = 0usize;
    let mut found_slot = 0usize;
    for f in &program.functions {
        let Some(graph) = f.lazy_graph().get() else {
            continue;
        };
        let leaf = crate::front::clause_spec::unspecialized_leaf(
            f.name.rsplit("::").next().unwrap_or(f.name.as_str()),
        );
        if leaf != "cached_root_raw" && leaf != "root_stack_slot_raw" {
            continue;
        }
        if leaf == "cached_root_raw" {
            found_cached += 1;
        } else {
            found_slot += 1;
        }
        let front = leftover_cast_ptr_to_int_summaries(graph);
        let out = crate::codewriter::jtransform::Transformer::new(&config)
            .with_callcontrol(&mut cc)
            .transform(graph);
        let mut xf = out.graph;
        crate::codewriter::type_state::promote_gc_field_bases(&mut xf, Some(&cc));
        let xf_leftover = leftover_cast_ptr_to_int_summaries(&xf);
        let slot_field = if leaf == "root_stack_slot_raw" {
            let has_field = xf.blocks.iter().flat_map(|b| b.operations.iter()).any(|op| {
                matches!(
                    &op.kind,
                    crate::model::OpKind::FieldRead { field, ty, .. }
                        if field.name == "root_stack_slot"
                            && !field.taken_by_address
                            && matches!(ty, crate::model::ValueType::Int | crate::model::ValueType::Unsigned)
                )
            });
            let has_raw = xf
                .blocks
                .iter()
                .flat_map(|b| b.operations.iter())
                .any(|op| matches!(&op.kind, crate::model::OpKind::RawLoad { .. }));
            has_field && !has_raw
        } else {
            true
        };
        if !front.is_empty() || !xf_leftover.is_empty() || !slot_field {
            hits.push(format!(
                "{} front={front:?} xf={xf_leftover:?} slot_field={slot_field} front_ops={:?} xf_ops={:?}",
                f.name,
                dump_graph_ops(graph),
                dump_graph_ops(&xf)
            ));
        }
    }
    assert!(
        found_cached >= 1 && found_slot >= 1,
        "harvested cached_root_raw and root_stack_slot_raw, cached={found_cached} slot={found_slot} functions={}",
        program.functions.len()
    );
    assert!(
        hits.is_empty(),
        "cached_root_raw leftover cast_ptr_to_int: {hits:#?}"
    );
    let gc = super::harvest_declared_gc_facts(interpreter).gc_struct_ids();
    let raw = std::collections::HashSet::<String>::new();
    let slot_ty = harvested_named_field_ty(
        interpreter,
        "pyre_interpreter::executioncontext::ExecutionContext",
        "root_stack_slot",
    );
    let slot_layout = super::tyref_to_field_layout_string(
        &slot_ty,
        interpreter,
        &gc,
        &raw,
        Some(&program.struct_fields),
    );
    assert_eq!(
        slot_layout, "usize",
        "root_stack_slot field layout is the usize payload, got {slot_layout}"
    );
}

fn harvested_named_field_ty(llbc: &Llbc, owner_path: &str, field_name: &str) -> TyRef {
    let td = llbc
        .iter_type_decls()
        .find(|td| td.item_meta.name_path_str() == owner_path)
        .unwrap_or_else(|| panic!("{owner_path} TypeDecl"));
    let fields = super::type_decl_struct_fields(td, llbc)
        .unwrap_or_else(|| panic!("{owner_path} struct fields"));
    fields
        .iter()
        .find(|field| field.name.as_deref() == Some(field_name))
        .unwrap_or_else(|| panic!("{owner_path}.{field_name}"))
        .ty
        .clone()
}

/// `Cell<bool>` and `Cell<*mut …>` fields spell as the payload: `bool`
/// and the pointer word (`Signed`/`Bool`/`Ptr`), not the `Cell` wrapper.
#[test]
fn cell_payload_field_layout_is_the_inner_type() {
    let object = crate::test_support::load_ullbc(crate::runtime_names::artifacts::OBJECT_ULLBC);
    let gc = super::harvest_declared_gc_facts(object).gc_struct_ids();
    let raw = std::collections::HashSet::<String>::new();
    let bool_ty = harvested_named_field_ty(
        object,
        "pyre_object::nestedscope::CellFamily",
        "ever_mutated",
    );
    let bool_layout = super::tyref_to_field_layout_string(&bool_ty, object, &gc, &raw, None);
    assert_eq!(
        bool_layout, "bool",
        "CellFamily.ever_mutated field layout is the bool payload, got {bool_layout}"
    );
    let ptr_ty = harvested_named_field_ty(object, "pyre_object::gc_roots::RootStack", "base");
    let ptr_layout = super::tyref_to_field_layout_string(&ptr_ty, object, &gc, &raw, None);
    assert!(
        (ptr_layout.starts_with("*mut ") || ptr_layout.starts_with("*const "))
            && !ptr_layout.contains("Cell"),
        "RootStack.base field layout is the pointer payload, got {ptr_layout}"
    );
}

/// Unique look-inside of LOAD_GLOBAL walks `_getdictvalue_no_unwrapping_pure`
/// (`celldict.py _getdictvalue_no_unwrapping_pure`) then leftover
/// `residual_call_r_r` of the look_inside_iff-declined probe
/// (`rordereddict.py ll_dict_lookup`). Native `&str` is fat; residual key
/// is rstr `Ptr(STR)`. The Call stays; `jit_trace_fnaddrs` binds the STR
/// trampoline.
#[test]
fn harvested_getdictvalue_no_unwrapping_pure_leftover_is_entries_get() {
    let path = crate::runtime_names::artifacts::OBJECT_ULLBC;
    let llbc = crate::test_support::load_ullbc(path);
    let program = crate::test_support::build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
        std::slice::from_ref(llbc),
        crate::HostStaticAddrs::default(),
        &["celldict"],
        &[
            "_getdictvalue_no_unwrapping_pure",
            "_orig__getdictvalue_no_unwrapping_pure_unlikely_name",
            "module_dict_entries_get",
        ],
    )
    .expect("harvest _getdictvalue_no_unwrapping_pure");
    let mut leftovers: Vec<(String, Vec<String>)> = Vec::new();
    let mut found = 0usize;
    for f in &program.functions {
        let Some(graph) = f.lazy_graph().get() else {
            continue;
        };
        let leaf = crate::front::clause_spec::unspecialized_leaf(
            f.name.rsplit("::").next().unwrap_or(f.name.as_str()),
        );
        if !leaf.contains("getdictvalue_no_unwrapping_pure") {
            continue;
        }
        found += 1;
        let calls = leftover_call_summaries(graph);
        leftovers.push((f.name.clone(), calls));
    }
    assert!(
        found >= 1,
        "harvested _getdictvalue_no_unwrapping_pure, functions={}",
        program.functions.len()
    );
    let probe = leftovers.iter().any(|(name, calls)| {
        name.contains("_orig__getdictvalue_no_unwrapping_pure")
            && calls.iter().any(|s| {
                s.contains("module_dict_entries_get")
                    || s.contains("ll_dict_lookup")
                    || s.contains("RDict")
                    || s.contains("entries_get")
            })
    });
    assert!(
        probe,
        "_getdictvalue_no_unwrapping_pure leftover probe: {leftovers:#?}"
    );
}

/// Unique look-inside of `load_global_value` (`pyopcode.py _load_global`)
/// under `we_are_jitted` uses `getname_u` (`text_w(getname_w)`), not
/// interned `code.names` `&str`. `getname_w` is `co_names_w[index]`; the
/// getter body is inlined, so the jitted graph is that field/index, not a
/// leftover `w_code_getname_w` Call.
#[test]
fn harvested_load_global_value_uses_getname_w() {
    use crate::model::{CallFuncPtr, CallTarget, OpKind};
    let path = crate::runtime_names::artifacts::INTERPRETER_ULLBC;
    let llbc = crate::test_support::load_ullbc(path);
    let program = crate::test_support::build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
        std::slice::from_ref(llbc),
        crate::HostStaticAddrs::default(),
        &["eval", "pyopcode", "pycode"],
        &["load_global_value", "getname_u", "w_code_getname_w", "text_w"],
    )
    .expect("harvest load_global_value");
    let _origins =
        crate::test_support::register_struct_origins_serialized(program.struct_origins.clone());
    let mut cc = crate::codewriter::call::CallControl::new();
    cc.raw_alloc_flavor_structs = program.raw_alloc_flavor_structs.clone();
    cc.set_known_struct_names(program.known_struct_names.clone());
    cc.set_struct_fields(program.struct_fields.clone());
    for func in &program.functions {
        let path = if func.module_path.is_empty() {
            crate::CallPath::from_segments([func.name.as_str()])
        } else {
            crate::CallPath::from_segments([func.module_path.as_str(), func.name.as_str()])
        };
        if let Some(graph) = func.lazy_graph().get() {
            cc.register_function_graph(path, graph.clone());
        }
    }
    let config = crate::codewriter::jtransform::GraphTransformConfig::default();
    let residual_paths = |ops: &[&crate::model::SpaceOperation]| -> Vec<String> {
        let mut addrs = Vec::new();
        for op in ops {
            if let OpKind::ConstFnAddr { path, .. } = &op.kind
                && let Some(result) = op.result.as_ref()
            {
                addrs.push((result.clone(), path.clone()));
            }
        }
        let mut out = Vec::new();
        for op in ops {
            match &op.kind {
                OpKind::CallResidual {
                    funcptr: CallFuncPtr::Value(v),
                    ..
                } => {
                    if let Some((_, path)) = addrs.iter().find(|(var, _)| var == v) {
                        out.push(path.clone());
                    }
                }
                OpKind::CallResidual {
                    funcptr: CallFuncPtr::Target(CallTarget::FunctionPath { segments, .. }),
                    ..
                }
                | OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                } => out.push(segments.join("::")),
                _ => {}
            }
        }
        out
    };
    let path_leaf = |path: &str| -> String { path.rsplit("::").next().unwrap_or(path).to_string() };
    let field_index = |graph: &crate::model::FunctionGraph| {
        let ops: Vec<&crate::model::SpaceOperation> = graph
            .blocks
            .iter()
            .flat_map(|block| block.operations.iter())
            .collect();
        let mut names_w = Vec::new();
        let mut index_inputs = Vec::new();
        let mut native_names = false;
        let mut pycode_owner = true;
        for op in &ops {
            match &op.kind {
                OpKind::FieldRead { field, .. } => {
                    if field.name == "co_names_w" {
                        let owner = field.owner_root.as_deref().unwrap_or("");
                        if owner.rsplit("::").next() != Some("PyCode") {
                            pycode_owner = false;
                        }
                        if let Some(result) = op.result.as_ref() {
                            names_w.push(result.clone());
                        }
                    } else if field.name == "names" {
                        native_names = true;
                    }
                }
                OpKind::Input { name, .. }
                    if matches!(name.as_str(), "nameindex" | "name_index" | "idx" | "index") =>
                {
                    if let Some(result) = op.result.as_ref() {
                        index_inputs.push(result.clone());
                    }
                }
                _ => {}
            }
        }
        let indexes_table = ops.iter().any(|op| {
            let (base, index) = match &op.kind {
                OpKind::ArrayRead { base, index, .. }
                | OpKind::GcLoadIndexed { base, index, .. }
                | OpKind::InteriorFieldRead { base, index, .. }
                | OpKind::VableArrayRead {
                    base,
                    elem_index: index,
                    ..
                } => (base, index),
                _ => return false,
            };
            names_w.iter().any(|table| table == base)
                && (index_inputs.iter().any(|idx| idx == index) || index_inputs.is_empty())
        });
        (names_w.len(), indexes_table, native_names, pycode_owner)
    };
    let mut hits: Vec<String> = Vec::new();
    let mut found = 0usize;
    for f in &program.functions {
        let leaf = crate::front::clause_spec::unspecialized_leaf(
            f.name.rsplit("::").next().unwrap_or(f.name.as_str()),
        );
        if leaf != "load_global_value" {
            continue;
        }
        let Some(graph) = f.lazy_graph().get() else {
            continue;
        };
        let xf = crate::codewriter::jtransform::Transformer::new(&config)
            .with_callcontrol(&mut cc)
            .transform(graph)
            .graph;
        let ops: Vec<&crate::model::SpaceOperation> = xf
            .blocks
            .iter()
            .flat_map(|block| block.operations.iter())
            .collect();
        let has_nameindex = ops.iter().any(|op| {
            matches!(&op.kind, OpKind::Input { name, .. } if name == "nameindex" || name == "name_index")
        });
        let uses_getname = residual_paths(&ops)
            .iter()
            .any(|path| matches!(path_leaf(path).as_str(), "getname_u" | "w_code_getname_w"));
        let (names_w, indexes_table, native_names, pycode_owner) = field_index(&xf);
        // NamespaceOpcodeHandler::load_global_value is a trampoline onto
        // load_name_value; the jitted getname_u path is PyFrame's body.
        if !has_nameindex || (!uses_getname && names_w == 0) {
            continue;
        }
        found += 1;
        let inlined = names_w > 0 && indexes_table && pycode_owner;
        if native_names || !(uses_getname || inlined) {
            hits.push(format!(
                "{} uses_getname={uses_getname} names_w={names_w} indexes={indexes_table} pycode_owner={pycode_owner} native_names={native_names} ops={:?}",
                f.name,
                dump_graph_ops(&xf)
            ));
        }
    }
    let mut getter_found = 0usize;
    for f in &program.functions {
        let leaf = crate::front::clause_spec::unspecialized_leaf(
            f.name.rsplit("::").next().unwrap_or(f.name.as_str()),
        );
        if leaf != "w_code_getname_w" {
            continue;
        }
        let Some(graph) = f.lazy_graph().get() else {
            continue;
        };
        getter_found += 1;
        let (names_w, indexes_table, native_names, pycode_owner) = field_index(graph);
        if names_w == 0 || !indexes_table || !pycode_owner || native_names {
            hits.push(format!(
                "{} getter names_w={names_w} indexes={indexes_table} pycode_owner={pycode_owner} native_names={native_names} ops={:?}",
                f.name,
                dump_graph_ops(graph)
            ));
        }
    }
    assert!(
        found >= 1,
        "harvested load_global_value, functions={} names={:?}",
        program.functions.len(),
        program
            .functions
            .iter()
            .map(|f| f.name.as_str())
            .collect::<Vec<_>>()
    );
    assert!(
        getter_found >= 1,
        "harvested w_code_getname_w, functions={}",
        program.functions.len()
    );
    assert!(
        hits.is_empty(),
        "load_global_value jitted graph reads PyCode.co_names_w and indexes that table: {hits:#?}"
    );
}

/// `set_topframeref` pins through [`FrameAnchor`] for the native barrier.
/// That pin is `dont_look_inside`; the look-inside-able body must not
/// contain `from_raw` / `frame_anchor_push` / `frame_anchor_live`. BH of
/// those ops `get`s a tracing-time shadow-stack index.
#[test]
fn harvested_set_topframeref_has_no_frame_anchor() {
    use crate::model::{CallTarget, OpKind};
    let rlib = crate::runtime_names::artifacts::MAJIT_RLIB_ULLBC;
    let object = crate::runtime_names::artifacts::OBJECT_ULLBC;
    let interpreter = crate::runtime_names::artifacts::INTERPRETER_ULLBC;
    let rlib = crate::test_support::load_ullbc(rlib);
    let object = crate::test_support::load_ullbc(object);
    let interpreter = crate::test_support::load_ullbc(interpreter);
    let program = crate::test_support::build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
        &[rlib, object, interpreter],
        crate::HostStaticAddrs::default(),
        &["executioncontext"],
        &["set_topframeref"],
    )
    .expect("harvest ExecutionContext::set_topframeref");
    let mut hits: Vec<String> = Vec::new();
    let mut found = 0usize;
    for f in &program.functions {
        let Some(graph) = f.lazy_graph().get() else {
            continue;
        };
        let is_set = f.name == "set_topframeref" || f.name.starts_with("set_topframeref__");
        if !is_set {
            continue;
        }
        found += 1;
        let forbidden: Vec<String> = graph
            .blocks
            .iter()
            .flat_map(|block| block.operations.iter())
            .filter_map(|op| match &op.kind {
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                } => {
                    let leaf = segments.last().map(String::as_str).unwrap_or("");
                    if matches!(
                        leaf,
                        "from_raw" | "frame_anchor_push" | "frame_anchor_live" | "new"
                    ) && segments
                        .iter()
                        .any(|s| s.contains("FrameAnchor") || s.contains("frame_anchor"))
                    {
                        Some(segments.join("::"))
                    } else if matches!(leaf, "from_raw" | "frame_anchor_push" | "frame_anchor_live")
                    {
                        Some(segments.join("::"))
                    } else {
                        None
                    }
                }
                OpKind::Call {
                    target: CallTarget::Method { name, .. },
                    ..
                } if matches!(name.as_str(), "from_raw" | "live" | "new") => Some(name.clone()),
                _ => None,
            })
            .collect();
        if !forbidden.is_empty() {
            hits.push(format!(
                "{} forbidden={forbidden:?} ops={:?}",
                f.name,
                dump_graph_ops(graph)
            ));
        }
    }
    assert!(
        found >= 1,
        "harvested ExecutionContext::set_topframeref, functions={}",
        program.functions.len()
    );
    assert!(
        hits.is_empty(),
        "harvest leftover FrameAnchor in set_topframeref: {hits:#?}"
    );
}

/// A plain Result dest stays a regular call of the extracted core body
/// `match self { Ok(t) => Ok(t), Err(e) => Err(op(e)) }`. The tagged-sum
/// Result repr is unchanged; only the caller value-diamond rewrite is
/// gone (`guess_call_kind` regular).
#[test]
fn result_map_err_keeps_regular_call_to_core_body() {
    use crate::model::{CallTarget, ExitSwitch, OpKind};
    let path = crate::runtime_names::artifacts::INTERPRETER_ULLBC;
    let llbc = crate::test_support::load_ullbc(path);
    let caller = crate::test_support::lower_function(llbc, "read_code_units")
        .expect("lower read_code_units");
    let map_err_calls = caller
        .blocks
        .iter()
        .flat_map(|block| block.operations.iter())
        .filter(|op| match &op.kind {
            OpKind::Call {
                target: CallTarget::Method { name, .. },
                ..
            } => name == "map_err",
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } => {
                segments.last().map(String::as_str) == Some("map_err")
                    && segments.iter().any(|s| s == "result")
            }
            _ => false,
        })
        .count();
    assert_eq!(
        map_err_calls, 1,
        "caller keeps one regular call to the core map_err body, got {map_err_calls}"
    );

    crate::test_support::with_lowering(llbc, |ctx| {
        let mut lowered_core_bodies = 0usize;
        for fd in llbc.iter_fun_decls() {
            if !fd.has_unstructured_body() {
                continue;
            }
            let name_path = fd.item_meta.name_path_str();
            if !name_path.ends_with("::result::<Impl>::map_err") {
                continue;
            }
            let graph =
                super::lower_fun_decl(ctx, fd).unwrap_or_else(|e| panic!("lower {name_path}: {e}"));
            let has_disc = graph.blocks.iter().any(|block| {
                matches!(block.exitswitch, Some(ExitSwitch::Value(_)))
                    || block.operations.iter().any(|op| {
                        matches!(
                            &op.kind,
                            OpKind::FieldRead { field, .. } if field.name == "__discriminant"
                        )
                    })
            });
            assert!(has_disc, "{name_path}: core body matches on the Result tag");
            let has_op = graph.blocks.iter().any(|block| {
                block.operations.iter().any(|op| match &op.kind {
                    OpKind::Call {
                        target: CallTarget::Method { name, .. },
                        ..
                    } => name == "call_once" || name == "call" || name == "call_mut",
                    OpKind::Call {
                        target: CallTarget::FunctionPath { segments, .. },
                        ..
                    } => {
                        let leaf = segments.last().map(String::as_str);
                        leaf == Some("call_once")
                            || leaf == Some("call")
                            || leaf == Some("call_mut")
                    }
                    _ => false,
                })
            });
            assert!(
                has_op,
                "{name_path}: core body calls op(e) as a regular call"
            );
            lowered_core_bodies += 1;
        }
        assert_eq!(
            lowered_core_bodies, 1,
            "extracted map_err FunDecl bodies must lower, got {lowered_core_bodies}"
        );
    });
}

/// `Result<(), PyError>` unit-Ok caller (`dict_store_checked`): unit Ok is
/// `Ok(t)` passthrough inside the extracted body. The caller keeps one
/// regular `map_err` call.
#[test]
fn result_map_err_unit_ok_caller_keeps_regular_call_to_core_body() {
    use crate::model::{CallTarget, OpKind};
    let path = crate::runtime_names::artifacts::INTERPRETER_ULLBC;
    let llbc = crate::test_support::load_ullbc(path);
    let caller = crate::test_support::lower_function(llbc, "dict_store_checked")
        .expect("lower dict_store_checked");
    let map_err_calls = caller
        .blocks
        .iter()
        .flat_map(|block| block.operations.iter())
        .filter(|op| match &op.kind {
            OpKind::Call {
                target: CallTarget::Method { name, .. },
                ..
            } => name == "map_err",
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } => {
                segments.last().map(String::as_str) == Some("map_err")
                    && segments.iter().any(|s| s == "result")
            }
            _ => false,
        })
        .count();
    assert_eq!(
        map_err_calls, 1,
        "unit-Ok caller keeps one regular call to the core map_err body, got {map_err_calls}"
    );
}

/// Two `Code` declarations in one LLBC. `fixture::Code` strips to the
/// leaf; `fixture::other::Code` strips to `other::Code`.
fn duplicate_code_llbc() -> Llbc {
    llbc_with_types(
        "fixture",
        vec![
            code_struct(0, &["fixture", "Code"]),
            code_struct(1, &["fixture", "other", "Code"]),
        ],
        vec![],
    )
}

#[test]
fn single_llbc_lowering_tombstones_a_duplicate_leaf() {
    let llbc = duplicate_code_llbc();
    let tombstoned = super::tombstoned_leaves_of(&llbc);
    assert!(
        tombstoned.contains("Code"),
        "two Code declarations in one LLBC withdraw the bare leaf"
    );
    crate::test_support::with_lowering(&llbc, |context| {
        assert!(
            context.tombstoned_leaves.contains("Code"),
            "LowerContext paints with the LLBC tombstone set, not an empty one"
        );
        assert_eq!(
            super::adt_node_class_root_with(&adt_node(1), &llbc, &tombstoned).as_deref(),
            Some("other::Code")
        );
    });
}

#[test]
fn crate_root_tombstoned_leaf_paints_the_full_declaration_path() {
    let llbc = duplicate_code_llbc();
    let tombstoned = super::tombstoned_leaves_of(&llbc);
    assert_eq!(
        super::adt_node_class_root_with(&adt_node(0), &llbc, &tombstoned).as_deref(),
        Some("fixture::Code"),
        "crate::Code strips to the withdrawn leaf, so the paint keeps the full path"
    );
    assert_eq!(
        super::adt_node_class_root_with(&adt_node(0), &llbc, super::no_tombstoned_leaves())
            .as_deref(),
        Some("Code"),
        "without a tombstone the crate-root decl still paints the bare leaf"
    );

    let span = serde_json::json!({"data": {
        "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
    }});
    let body: super::Unstructured = serde_json::from_value(serde_json::json!({
        "locals": {"arg_count": 0, "locals": []}, "body": [], "span": span
    }))
    .unwrap();
    let dont_look_inside = std::collections::HashSet::new();
    let accum = super::AccumulatorFacts::build(&llbc, &body);
    let gc_struct_ids_llbc = super::harvest_declared_gc_facts(&llbc).gc_struct_ids();
    let lowering = super::Lowering::new(
        &llbc,
        "fixture".into(),
        &body,
        crate::HostStaticAddrs::default(),
        &[],
        None,
        &dont_look_inside,
        crate::front::mir::empty_hint_set(),
        &tombstoned,
        &gc_struct_ids_llbc,
        super::no_immutable_fields(),
        &std::collections::HashSet::<String>::new(),
        &accum,
        &super::RootStackAnalyzer::new(&llbc, &super::RootStackState::new(&llbc)),
        false,
        false,
    )
    .unwrap();
    let base = TyRef::Other(serde_json::json!({"Adt": {"id": 0, "builtin": null}}).into());
    let payload = serde_json::json!([null, 0]);
    let (owner_root, field_name, _, _, _) = lowering
        .resolve_adt_field(&base, &payload)
        .expect("field projection")
        .expect("field projection");
    assert_eq!(field_name, "n");
    assert_eq!(
        owner_root, "fixture::Code",
        "the field owner uses the same full path as the class root"
    );
}

#[test]
fn tombstoned_module_leaf_field_owner_matches_the_class_root() {
    let llbc = duplicate_code_llbc();
    let tombstoned = super::tombstoned_leaves_of(&llbc);
    assert_eq!(
        super::adt_node_class_root_with(&adt_node(1), &llbc, &tombstoned).as_deref(),
        Some("other::Code")
    );
    let span = serde_json::json!({"data": {
        "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
    }});
    let body: super::Unstructured = serde_json::from_value(serde_json::json!({
        "locals": {"arg_count": 0, "locals": []}, "body": [], "span": span
    }))
    .unwrap();
    let dont_look_inside = std::collections::HashSet::new();
    let accum = super::AccumulatorFacts::build(&llbc, &body);
    let gc_struct_ids_llbc = super::harvest_declared_gc_facts(&llbc).gc_struct_ids();
    let lowering = super::Lowering::new(
        &llbc,
        "fixture".into(),
        &body,
        crate::HostStaticAddrs::default(),
        &[],
        None,
        &dont_look_inside,
        crate::front::mir::empty_hint_set(),
        &tombstoned,
        &gc_struct_ids_llbc,
        super::no_immutable_fields(),
        &std::collections::HashSet::<String>::new(),
        &accum,
        &super::RootStackAnalyzer::new(&llbc, &super::RootStackState::new(&llbc)),
        false,
        false,
    )
    .unwrap();
    let base = TyRef::Other(serde_json::json!({"Adt": {"id": 1, "builtin": null}}).into());
    let payload = serde_json::json!([null, 0]);
    let (owner_root, _, _, _, _) = lowering
        .resolve_adt_field(&base, &payload)
        .expect("field projection")
        .expect("field projection");
    assert_eq!(
        owner_root, "other::Code",
        "fixture::other::Code is tombstoned, so the field owner is the crate-stripped path"
    );
}

/// `a::same::Code` and `b::same::Code` strip to one key. The leaf is
/// tombstoned, and each declaration keeps its crate on the owner and
/// on the merged field row.
#[test]
fn cross_crate_same_module_leaf_keeps_distinct_rows() {
    fn code_with_field(def_id: u64, path: &[&str], field: &str, ty: &str) -> serde_json::Value {
        let mut decl = code_struct(def_id, path);
        decl["kind"]["Struct"][0]["name"] = serde_json::json!(field);
        decl["kind"]["Struct"][0]["ty"] =
            serde_json::json!({"Scalar": {"Integer": {"Unsigned": ty}}});
        decl
    }
    let a = llbc_with_types(
        "a",
        vec![code_with_field(0, &["a", "same", "Code"], "n", "U64")],
        vec![],
    );
    let b = llbc_with_types(
        "b",
        vec![code_with_field(0, &["b", "same", "Code"], "m", "U32")],
        vec![],
    );
    let mut facts = super::DuplicateLeafFacts::default();
    facts.absorb(super::DuplicateLeafFacts::discover(
        &a,
        &std::collections::HashSet::new(),
    ));
    facts.absorb(super::DuplicateLeafFacts::discover(
        &b,
        &std::collections::HashSet::new(),
    ));
    let cross = facts.tombstoned_leaves();
    assert!(cross.contains("Code"));
    assert!(
        cross.contains("same::Code"),
        "the colliding stripped path is recorded, not only the leaf"
    );
    assert_eq!(
        super::adt_node_class_root_with(&adt_node(0), &a, &cross).as_deref(),
        Some("a::same::Code")
    );
    assert_eq!(
        super::adt_node_class_root_with(&adt_node(0), &b, &cross).as_deref(),
        Some("b::same::Code")
    );

    let span = serde_json::json!({"data": {
        "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
    }});
    let body: super::Unstructured = serde_json::from_value(serde_json::json!({
        "locals": {"arg_count": 0, "locals": []}, "body": [], "span": span
    }))
    .unwrap();
    let dont_look_inside = std::collections::HashSet::new();
    let accum_a = super::AccumulatorFacts::build(&a, &body);
    let gc_struct_ids_a = super::harvest_declared_gc_facts(&a).gc_struct_ids();
    let lowering_a = super::Lowering::new(
        &a,
        "a".into(),
        &body,
        crate::HostStaticAddrs::default(),
        &[],
        None,
        &dont_look_inside,
        crate::front::mir::empty_hint_set(),
        &cross,
        &gc_struct_ids_a,
        super::no_immutable_fields(),
        &std::collections::HashSet::<String>::new(),
        &accum_a,
        &super::RootStackAnalyzer::new(&a, &super::RootStackState::new(&a)),
        false,
        false,
    )
    .unwrap();
    let base = TyRef::Other(serde_json::json!({"Adt": {"id": 0, "builtin": null}}).into());
    let payload = serde_json::json!([null, 0]);
    let (owner_a, field_a, _, id_a, _) = lowering_a
        .resolve_adt_field(&base, &payload)
        .expect("field projection")
        .expect("field projection");
    assert_eq!(owner_a, "a::same::Code");
    assert_eq!(field_a, "n");
    let kind = serde_json::json!({"Adt": [0, null]});
    let (ctor_path, ctor_leaf, _, ctor_id, _, _) = lowering_a
        .resolve_aggregate_adt(&kind, None)
        .expect("constructor")
        .expect("constructor");
    let ctor_owner = if ctor_path.is_empty() {
        ctor_leaf
    } else {
        format!("{}::{}", ctor_path.join("::"), ctor_leaf)
    };
    assert_eq!(ctor_owner, "a::same::Code");
    assert_eq!(
        id_a,
        Some(majit_ir::descr::StructId::from_canonical("a::same::Code"))
    );
    assert_eq!(
        ctor_id,
        majit_ir::descr::StructId::from_canonical("a::same::Code")
    );

    let accum_b = super::AccumulatorFacts::build(&b, &body);
    let gc_struct_ids_b = super::harvest_declared_gc_facts(&b).gc_struct_ids();
    let lowering_b = super::Lowering::new(
        &b,
        "b".into(),
        &body,
        crate::HostStaticAddrs::default(),
        &[],
        None,
        &dont_look_inside,
        crate::front::mir::empty_hint_set(),
        &cross,
        &gc_struct_ids_b,
        super::no_immutable_fields(),
        &std::collections::HashSet::<String>::new(),
        &accum_b,
        &super::RootStackAnalyzer::new(&b, &super::RootStackState::new(&b)),
        false,
        false,
    )
    .unwrap();
    let (owner_b, field_b, _, id_b, _) = lowering_b
        .resolve_adt_field(&base, &payload)
        .expect("field projection")
        .expect("field projection");
    assert_eq!(owner_b, "b::same::Code");
    assert_eq!(field_b, "m");
    assert_eq!(
        id_b,
        Some(majit_ir::descr::StructId::from_canonical("b::same::Code"))
    );
    assert_ne!(id_a, id_b);

    let prog =
        crate::test_support::build_semantic_program_from_llbcs(&[a, b]).expect("merged program");
    assert_eq!(
        prog.struct_fields
            .fields
            .get("a::same::Code")
            .map(|rows| rows[0].name.as_str()),
        Some("n")
    );
    assert_eq!(
        prog.struct_fields
            .fields
            .get("b::same::Code")
            .map(|rows| rows[0].name.as_str()),
        Some("m")
    );
    assert!(
        !prog.struct_fields.fields.contains_key("same::Code"),
        "the merged program must not keep one row for the shared stripped key"
    );
    assert_ne!(
        prog.struct_ids
            .get("a::same::Code")
            .and_then(|id| id.as_ref()),
        prog.struct_ids
            .get("b::same::Code")
            .and_then(|id| id.as_ref())
    );
}

#[test]
fn cast_dest_layout_owner_keeps_the_crate_of_a_withdrawn_stripped_path() {
    fn code_with_field(def_id: u64, path: &[&str], field: &str, ty: &str) -> serde_json::Value {
        let mut decl = code_struct(def_id, path);
        decl["kind"]["Struct"][0]["name"] = serde_json::json!(field);
        decl["kind"]["Struct"][0]["ty"] =
            serde_json::json!({"Scalar": {"Integer": {"Unsigned": ty}}});
        decl
    }
    let a = llbc_with_types(
        "a",
        vec![code_with_field(0, &["a", "same", "Code"], "n", "U64")],
        vec![],
    );
    let b = llbc_with_types(
        "b",
        vec![code_with_field(0, &["b", "same", "Code"], "m", "U32")],
        vec![],
    );
    let mut facts = super::DuplicateLeafFacts::default();
    facts.absorb(super::DuplicateLeafFacts::discover(
        &a,
        &std::collections::HashSet::new(),
    ));
    facts.absorb(super::DuplicateLeafFacts::discover(
        &b,
        &std::collections::HashSet::new(),
    ));
    let cross = facts.tombstoned_leaves();
    let span = serde_json::json!({"data": {
        "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
    }});
    let body: super::Unstructured = serde_json::from_value(serde_json::json!({
        "locals": {"arg_count": 0, "locals": []}, "body": [], "span": span
    }))
    .unwrap();
    let dont_look_inside = std::collections::HashSet::new();
    let accum_a = super::AccumulatorFacts::build(&a, &body);
    let gc_struct_ids_a = super::harvest_declared_gc_facts(&a).gc_struct_ids();
    let lowering_a = super::Lowering::new(
        &a,
        "a".into(),
        &body,
        crate::HostStaticAddrs::default(),
        &[],
        None,
        &dont_look_inside,
        crate::front::mir::empty_hint_set(),
        &cross,
        &gc_struct_ids_a,
        super::no_immutable_fields(),
        &std::collections::HashSet::<String>::new(),
        &accum_a,
        &super::RootStackAnalyzer::new(&a, &super::RootStackState::new(&a)),
        false,
        false,
    )
    .unwrap();
    let dest = TyRef::Other(serde_json::json!({"Adt": {"id": 0, "builtin": null}}).into());
    assert_eq!(
        lowering_a.cast_dest_layout_owner(&dest),
        Some("a::same::Code".to_string())
    );

    let lowering_stripped = super::Lowering::new(
        &a,
        "a".into(),
        &body,
        crate::HostStaticAddrs::default(),
        &[],
        None,
        &dont_look_inside,
        crate::front::mir::empty_hint_set(),
        super::no_tombstoned_leaves(),
        &gc_struct_ids_a,
        super::no_immutable_fields(),
        &std::collections::HashSet::<String>::new(),
        &accum_a,
        &super::RootStackAnalyzer::new(&a, &super::RootStackState::new(&a)),
        false,
        false,
    )
    .unwrap();
    assert_eq!(
        lowering_stripped.cast_dest_layout_owner(&dest),
        Some("same::Code".to_string())
    );
}

#[test]
fn harden_withdraws_shape_divergent_variant_leaf_alias() {
    let mut reg = crate::front::semantic::StructFieldRegistry::default();
    let shape_a = rows(&[("__pos_0", "i64")]);
    let shape_b = rows(&[("__pos_0", "*mut Foo"), ("__pos_1", "u32")]);
    // Two `Outcome` enums in different modules whose `Ok` variant rows
    // diverge — the bare `Outcome::Ok` alias is last-decl-wins (shape_b),
    // as the variant dual-publish leaves it.
    reg.fields
        .insert("crateX::moduleA::Outcome::Ok".to_string(), shape_a.clone());
    reg.fields
        .insert("moduleA::Outcome::Ok".to_string(), shape_a.clone());
    reg.fields
        .insert("crateY::moduleB::Outcome::Ok".to_string(), shape_b.clone());
    reg.fields
        .insert("moduleB::Outcome::Ok".to_string(), shape_b.clone());
    reg.fields.insert("Outcome::Ok".to_string(), shape_b);
    // A shape-identical `Status::Active` duplicate keeps its bare alias.
    let shape_s = rows(&[("__pos_0", "u8")]);
    reg.fields
        .insert("moduleC::Status::Active".to_string(), shape_s.clone());
    reg.fields
        .insert("moduleD::Status::Active".to_string(), shape_s.clone());
    reg.fields
        .insert("Status::Active".to_string(), shape_s.clone());

    let mut origins = std::collections::HashMap::new();
    let mut enums = std::collections::HashMap::new();

    harden_duplicate_leaf_metadata(&mut reg, &mut origins, &mut enums, None);

    assert!(
        !reg.fields.contains_key("Outcome::Ok"),
        "shape-divergent variant-leaf alias must be withdrawn (bare last-segment pass missed it)"
    );
    assert!(reg.fields.contains_key("moduleA::Outcome::Ok"));
    assert!(reg.fields.contains_key("moduleB::Outcome::Ok"));
    assert_eq!(
        reg.fields.get("Status::Active"),
        Some(&shape_s),
        "shape-identical variant duplicate keeps its bare alias"
    );
}

#[test]
fn harden_keeps_a_struct_leaf_that_only_a_variant_shares() {
    let mut reg = crate::front::semantic::StructFieldRegistry::default();
    let state = rows(&[("int_max_str_digits", "i32")]);
    reg.fields
        .insert("module::sys::state::SysState".to_string(), state.clone());
    reg.fields.insert("SysState".to_string(), state.clone());
    let base = rows(&[("__discriminant", "i64")]);
    reg.fields
        .insert("baseobjspace::SpaceCacheInstance".to_string(), base.clone());
    reg.fields.insert("SpaceCacheInstance".to_string(), base);
    let variant = rows(&[("__pos_0", "Arc<SysState>")]);
    reg.fields.insert(
        "baseobjspace::SpaceCacheInstance::SysState".to_string(),
        variant.clone(),
    );
    reg.fields
        .insert("SpaceCacheInstance::SysState".to_string(), variant);
    let mut origins = std::collections::HashMap::from([(
        "SysState".to_string(),
        "module::sys::state".to_string(),
    )]);
    let mut enums = std::collections::HashMap::new();

    let tombstoned = harden_duplicate_leaf_metadata(&mut reg, &mut origins, &mut enums, None);

    assert_eq!(
        reg.fields.get("SysState"),
        Some(&state),
        "a variant does not publish the bare leaf, so it cannot make the struct's alias ambiguous"
    );
    assert!(!tombstoned.contains("SysState"));
    assert_eq!(
        origins.get("SysState").map(String::as_str),
        Some("module::sys::state")
    );
}

#[test]
fn root_bracket_erasure_names_the_pin_a_shadow_stack_len_reads() {
    use majit_charon_reader::ullbc::{CallKind, FunId, RegularCall, Unstructured};
    // `dunder_import_inner` reads a slot with `shadow_stack_len()` and
    // then `shadow_stack_get` of that depth. The len names the pin that
    // runs after every pin already executed.
    let span = || {
        serde_json::json!({
            "data": {"file_id": 0, "beg": {"line": 0, "col": 0}, "end": {"line": 0, "col": 0}},
            "generated_from_span": null
        })
    };
    let ty = || serde_json::json!({"Deduplicated": 0});
    let place = |i: u64| serde_json::json!({"kind": {"Local": i}, "ty": ty()});
    let copy = |i: u64| serde_json::json!({"Read": place(i)});
    let usize_lit = |k: u64| serde_json::json!({"Const": [{"Integer": {"Unsigned": ["Usize", k.to_string()]}}, ty()]});
    let local = |i: u64| serde_json::json!({"index": i, "name": null, "span": span(), "ty": ty()});
    let stmt = |kind: serde_json::Value| serde_json::json!({"kind": kind, "comments_before": [], "span": span()});
    let assign = |dest: u64, rvalue: serde_json::Value| {
        stmt(serde_json::json!({"Assign": [place(dest), rvalue]}))
    };
    let borrow = |dest: u64, src: u64| {
        assign(
            dest,
            serde_json::json!({"Ref": {"place": place(src), "kind": "Shared", "ptr_metadata": null}}),
        )
    };
    let call = |id: u64, args: Vec<serde_json::Value>, dest: u64, target: u64| {
        serde_json::json!({"Call": {
            "call": {
                "func": {"Regular": {"kind": {"Fun": id}, "generics": null}},
                "args": args}, "dest": place(dest),
            "target": target,
            "on_unwind": 99
        }})
    };
    let drop_guard = |local: u64, target: u64| {
        serde_json::json!({"Drop": {
            "place": place(local),
            "fn_ptr": {"kind": {"Fun": 0}, "generics": {}},
            "target": target,
            "on_unwind": 99
        }})
    };
    let block = |statements: Vec<serde_json::Value>, terminator: serde_json::Value| serde_json::json!({"statements": statements, "terminator": {"kind": terminator}});
    let name_of = |reg: &RegularCall| -> Option<String> {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return None;
        };
        Some(
            match id {
                1 => "pyre_object::gc_roots::push_roots",
                6 => "pyre_object::gc_roots::pin_root",
                7 => "pyre_object::gc_roots::shadow_stack_get",
                8 => "pyre_object::gc_roots::shadow_stack_len",
                _ => "pyre_interpreter::misc::as_long",
            }
            .to_string(),
        )
    };
    // An unknown call keeps the bracket by naming the len, which is
    // watched. `pin_root` and `shadow_stack_len` are root API, so this
    // callback is not what admits them.
    let touches = |_: &RegularCall| false;
    let llbc = fixture_llbc();
    let assemble = |steps: Vec<(Vec<serde_json::Value>, serde_json::Value)>| -> Unstructured {
        let mut blocks = Vec::new();
        for (i, (stmts, mut term)) in steps.into_iter().enumerate() {
            let target = (i + 1) as u64;
            if let Some(call) = term.get_mut("Call") {
                call["target"] = serde_json::json!(target);
            }
            blocks.push(block(stmts, term));
        }
        let drop_at = blocks.len();
        blocks.push(block(vec![], drop_guard(3, (drop_at + 1) as u64)));
        blocks.push(block(vec![], serde_json::json!("Return")));
        serde_json::from_value(serde_json::json!({
            "span": span(),
            "locals": {"arg_count": 2, "locals": (0..=20).map(local).collect::<Vec<_>>()},
            "body": blocks,
        }))
        .expect("fixture Unstructured parses")
    };
    let plan_of = |body: &Unstructured| {
        super::analyze_root_brackets_with(
            &llbc,
            body,
            &super::MovedOutLocals::with_set(body, bit_set::BitSet::new()),
            name_of,
            touches,
        )
    };
    let push = || (vec![], call(1, vec![], 3, 0));
    let len = || (vec![], call(8, vec![], 4, 0));
    let pin = |value: u64, dest: u64| (vec![], call(6, vec![copy(value)], dest, 0));
    let get = |index: u64| (vec![], call(7, vec![copy(index)], 6, 0));

    // The only pin is after the len, so the len names slot 0: local `_1`.
    let happy = assemble(vec![push(), len(), pin(1, 5), get(4)]);
    let plan = plan_of(&happy);
    assert!(
        plan.scopes.contains(3),
        "shadow_stack_len names the pin that follows it"
    );
    assert_eq!(plan.pins.get(&3), Some(&vec![1]));
    assert_eq!(plan.get_sites, vec![(3usize, 1usize)]);
    // Callee 9 is `fixture::len_reload::call`, not a `gc_roots` leaf.
    // `lower_erased_root_bracket_call` answers that block through
    // `get_answer` so the skipped capture temps are never resolved.
    assert_eq!(plan.get_answer(3), Some(1usize));
    assert_eq!(plan.slot_temps.get(&4), Some(&3), "the len result");
    assert!(
        !plan.slot_temps.contains_key(&5),
        "pin_root's result is the value, not a depth"
    );
    assert!(!plan.base_results.contains_key(&4));
    for bb in [1usize, 2, 3] {
        assert_eq!(plan.free_sites.get(&bb), Some(&3), "free call in bb{bb}");
    }

    // `_7 = copy _4` is the same depth. Both temps bind nothing.
    let copied = assemble(vec![
        push(),
        len(),
        pin(1, 5),
        (
            vec![assign(7, serde_json::json!({"Use": [copy(4), "No"]}))],
            call(7, vec![copy(7)], 6, 0),
        ),
    ]);
    let plan = plan_of(&copied);
    assert!(
        plan.scopes.contains(3),
        "a copy of the len names the same pin"
    );
    assert_eq!(plan.get_sites, vec![(3usize, 1usize)]);
    assert_eq!(plan.slot_temps.get(&4), Some(&3));
    assert_eq!(plan.slot_temps.get(&7), Some(&3));

    // A pin already executed is not the one the len names. The get
    // answers with the second pin.
    let second = assemble(vec![push(), pin(1, 8), len(), pin(2, 9), get(4)]);
    let plan = plan_of(&second);
    assert!(
        plan.scopes.contains(3),
        "the len names the pin that runs after it"
    );
    assert_eq!(plan.pins.get(&3), Some(&vec![1, 2]));
    assert_eq!(plan.get_sites, vec![(4usize, 2usize)]);
    assert_eq!(plan.slot_temps.get(&4), Some(&3));
    assert!(!plan.slot_temps.contains_key(&8));
    assert!(!plan.slot_temps.contains_key(&9));

    // `len + 1` names the pin after the one the len names. A copy of
    // that sum is the argument temporary MIR builds for the get.
    let plus = assemble(vec![
        push(),
        len(),
        pin(1, 5),
        pin(2, 8),
        (
            vec![
                assign(
                    10,
                    serde_json::json!({"BinaryOp": ["Add", copy(4), usize_lit(1)]}),
                ),
                assign(11, serde_json::json!({"Use": [copy(10), "No"]})),
            ],
            call(7, vec![copy(11)], 6, 0),
        ),
    ]);
    let plan = plan_of(&plus);
    assert!(
        plan.scopes.contains(3),
        "len + 1 names the pin after the len's next pin"
    );
    assert_eq!(plan.pins.get(&3), Some(&vec![1, 2]));
    assert_eq!(plan.get_sites, vec![(4usize, 2usize)]);
    assert_eq!(plan.slot_temps.get(&10), Some(&3));
    assert_eq!(plan.slot_temps.get(&11), Some(&3));

    // A `(len + 0, len + 1, len + 2)` tuple whose fields feed the
    // gets names the same pins as the separate-local spelling.
    let field = |i: u64, f: u64| {
        serde_json::json!({"Read": {
            "kind": {"Projection": [place(i), {"Field": [null, f]}]},
            "ty": ty()
        }})
    };
    let add = |dest: u64, k: u64| {
        assign(
            dest,
            serde_json::json!({"BinaryOp": ["Add", copy(4), usize_lit(k)]}),
        )
    };
    let separate = assemble(vec![
        push(),
        len(),
        pin(1, 5),
        pin(2, 8),
        pin(7, 9),
        (vec![add(10, 0)], call(7, vec![copy(10)], 6, 0)),
        (vec![add(11, 1)], call(7, vec![copy(11)], 6, 0)),
        (vec![add(12, 2)], call(7, vec![copy(12)], 6, 0)),
    ]);
    let packed = assemble(vec![
        push(),
        len(),
        pin(1, 5),
        pin(2, 8),
        pin(7, 9),
        (
            vec![
                add(10, 0),
                add(11, 1),
                add(12, 2),
                assign(
                    13,
                    serde_json::json!({
                        "Aggregate": ["Tuple", [copy(10), copy(11), copy(12)]]
                    }),
                ),
                assign(14, serde_json::json!({"Use": [field(13, 0), "No"]})),
                assign(15, serde_json::json!({"Use": [field(13, 1), "No"]})),
                assign(16, serde_json::json!({"Use": [field(13, 2), "No"]})),
            ],
            call(7, vec![copy(14)], 6, 0),
        ),
        (vec![], call(7, vec![copy(15)], 6, 0)),
        (vec![], call(7, vec![copy(16)], 6, 0)),
    ]);
    let separate_plan = plan_of(&separate);
    let packed_plan = plan_of(&packed);
    assert!(
        separate_plan.scopes.contains(3),
        "separate len+k locals name the three pins"
    );
    assert_eq!(packed_plan.scopes, separate_plan.scopes);
    assert_eq!(packed_plan.get_sites, separate_plan.get_sites);

    let rejected = [
        (
            "a get before its pin",
            assemble(vec![push(), len(), get(4), pin(1, 5)]),
        ),
        (
            "the len passed to an unknown call",
            assemble(vec![
                push(),
                len(),
                pin(1, 5),
                get(4),
                (vec![], call(5, vec![copy(4)], 9, 0)),
            ]),
        ),
        (
            "a len after the only pin",
            assemble(vec![push(), pin(1, 5), len(), get(4)]),
        ),
        (
            "a statement that also writes the len",
            assemble(vec![
                push(),
                (
                    vec![assign(4, serde_json::json!({"Use": [copy(1), "No"]}))],
                    call(8, vec![], 4, 0),
                ),
                pin(1, 5),
                get(4),
            ]),
        ),
        (
            "a second len writing the same local",
            assemble(vec![push(), len(), len(), pin(1, 5), get(4)]),
        ),
        (
            "a pin value assigned inside the bracket",
            assemble(vec![
                push(),
                len(),
                (
                    vec![assign(1, serde_json::json!({"Use": [copy(2), "No"]}))],
                    call(6, vec![copy(1)], 5, 0),
                ),
                get(4),
            ]),
        ),
        (
            "a borrow of the pin value",
            assemble(vec![
                push(),
                len(),
                (vec![borrow(9, 1)], call(6, vec![copy(1)], 5, 0)),
                get(4),
            ]),
        ),
    ];
    for (why, body) in rejected {
        let plan = plan_of(&body);
        assert!(!plan.scopes.contains(3), "{why} keeps the bracket");
    }
}

#[test]
fn root_bracket_erasure_erases_free_pins_indexed_by_len_after_open() {
    use majit_charon_reader::ullbc::{CallKind, FunId, RegularCall, Unstructured};
    // `slice_unpack`: `push_roots`, `base = shadow_stack_len()` once
    // right after the open, three free `pin_root`s, then
    // `shadow_stack_get(base + k)`. Each pin is the k-th slot, the
    // same numbering `pin_roots` uses, and the scope's close rewinds
    // them.
    let span = || {
        serde_json::json!({
            "data": {"file_id": 0, "beg": {"line": 0, "col": 0}, "end": {"line": 0, "col": 0}},
            "generated_from_span": null
        })
    };
    let ty = || serde_json::json!({"Deduplicated": 0});
    let place = |i: u64| serde_json::json!({"kind": {"Local": i}, "ty": ty()});
    let copy = |i: u64| serde_json::json!({"Read": place(i)});
    let usize_lit = |k: u64| serde_json::json!({"Const": [{"Integer": {"Unsigned": ["Usize", k.to_string()]}}, ty()]});
    let local = |i: u64| serde_json::json!({"index": i, "name": null, "span": span(), "ty": ty()});
    let stmt = |kind: serde_json::Value| serde_json::json!({"kind": kind, "comments_before": [], "span": span()});
    let assign = |dest: u64, rvalue: serde_json::Value| {
        stmt(serde_json::json!({"Assign": [place(dest), rvalue]}))
    };
    let call = |id: u64, args: Vec<serde_json::Value>, dest: u64, target: u64| {
        serde_json::json!({"Call": {
            "call": {
                "func": {"Regular": {"kind": {"Fun": id}, "generics": null}},
                "args": args}, "dest": place(dest),
            "target": target,
            "on_unwind": 99
        }})
    };
    let drop_guard = |local: u64, target: u64| {
        serde_json::json!({"Drop": {
            "place": place(local),
            "fn_ptr": {"kind": {"Fun": 0}, "generics": {}},
            "target": target,
            "on_unwind": 99
        }})
    };
    let block = |statements: Vec<serde_json::Value>, terminator: serde_json::Value| serde_json::json!({"statements": statements, "terminator": {"kind": terminator}});
    let name_of = |reg: &RegularCall| -> Option<String> {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return None;
        };
        Some(
            match id {
                1 => "pyre_object::gc_roots::push_roots",
                6 => "pyre_object::gc_roots::pin_root",
                7 => "pyre_object::gc_roots::shadow_stack_get",
                8 => "pyre_object::gc_roots::shadow_stack_len",
                _ => "pyre_interpreter::sliceobject::eval_slice_index",
            }
            .to_string(),
        )
    };
    let touches = |_: &RegularCall| false;
    let assemble = |steps: Vec<(Vec<serde_json::Value>, serde_json::Value)>| -> Unstructured {
        let mut blocks = Vec::new();
        for (i, (stmts, mut term)) in steps.into_iter().enumerate() {
            let target = (i + 1) as u64;
            if let Some(call) = term.get_mut("Call") {
                call["target"] = serde_json::json!(target);
            }
            blocks.push(block(stmts, term));
        }
        let drop_at = blocks.len();
        blocks.push(block(vec![], drop_guard(3, (drop_at + 1) as u64)));
        blocks.push(block(vec![], serde_json::json!("Return")));
        serde_json::from_value(serde_json::json!({
            "span": span(),
            "locals": {"arg_count": 3, "locals": (0..=20).map(local).collect::<Vec<_>>()},
            "body": blocks,
        }))
        .expect("fixture Unstructured parses")
    };
    let add = |dest: u64, k: u64| {
        assign(
            dest,
            serde_json::json!({"BinaryOp": ["Add", copy(4), usize_lit(k)]}),
        )
    };
    let body = assemble(vec![
        (vec![], call(1, vec![], 3, 0)),
        (vec![], call(8, vec![], 4, 0)),
        (vec![], call(6, vec![copy(1)], 5, 0)),
        (vec![], call(6, vec![copy(2)], 8, 0)),
        (vec![], call(6, vec![copy(7)], 9, 0)),
        (vec![add(10, 0)], call(7, vec![copy(10)], 11, 0)),
        (vec![add(12, 1)], call(7, vec![copy(12)], 13, 0)),
        (vec![add(14, 2)], call(7, vec![copy(14)], 15, 0)),
    ]);
    let plan = super::analyze_root_brackets_with(
        &fixture_llbc(),
        &body,
        &super::MovedOutLocals::with_set(&body, bit_set::BitSet::new()),
        name_of,
        touches,
    );
    assert!(
        plan.scopes.contains(3),
        "len-after-open plus free pin_root x3 must erase"
    );
    assert_eq!(plan.pins.get(&3), Some(&vec![1, 2, 7]));
    assert_eq!(
        plan.get_sites,
        vec![(5usize, 1usize), (6usize, 2usize), (7usize, 7usize)]
    );
    assert_eq!(plan.slot_temps.get(&4), Some(&3), "the len result");
    for bb in [1usize, 2, 3, 4, 5, 6, 7] {
        assert_eq!(plan.free_sites.get(&bb), Some(&3), "free call in bb{bb}");
    }
}

/// Real-LLBC anchor for the unsigned `saturating_sub` wrapper itself.
/// In-lowering rewrite of `core::intrinsics::saturating_sub` replaced
/// the Call's goto with non-MIR diamond arms, so `lower_framestate`
/// `stub_dead_block`'d the Return continuation (`flowcontext.py`
/// `make_next_block`) and the wrapper became a raise-only stub. The
/// clamp rewrite now runs after the body lowers (`saturating_mul`);
/// the usize wrapper must keep the `lt`/`sub`
/// diamond and must not close startblock onto exceptblock.
/// `#[ignore]`d (loads the object LLBC); run with
/// `cargo test -p majit-translate --lib saturating_sub_wrapper_diamond_real
/// -- --ignored`.
#[test]
#[ignore]
fn saturating_sub_wrapper_diamond_real() {
    use crate::model::OpKind;
    let path = crate::runtime_names::artifacts::OBJECT_ULLBC;
    let llbc = crate::test_support::load_ullbc(path);
    crate::test_support::with_lowering(llbc, |context| {
        let mut saw = 0usize;
        for fd in llbc.iter_fun_decls() {
            if fd.item_meta.name_path_str() != "core::num::<Impl>::saturating_sub" {
                continue;
            }
            if !fd.has_unstructured_body() {
                continue;
            }
            let graph = super::lower_fun_decl(context, fd)
                .expect("lower core::num::<Impl>::saturating_sub");
            let start = &graph.blocks[graph.startblock.0];
            assert!(
                !(start.exits.len() == 1 && start.exits[0].target == graph.exceptblock),
                "{}: startblock is a raise-only stub (framestate stub_dead_block of the Return continuation)",
                graph.name
            );
            let lt_guards = graph
                .blocks
                .iter()
                .flat_map(|b| b.operations.iter())
                .filter(|op| matches!(&op.kind, OpKind::BinOp { op, .. } if op == "lt"))
                .count();
            let subs = graph
                .blocks
                .iter()
                .flat_map(|b| b.operations.iter())
                .filter(|op| matches!(&op.kind, OpKind::BinOp { op, .. } if op == "sub"))
                .count();
            assert!(
                lt_guards >= 1 && subs >= 1,
                "{}: expected the unsigned clamp diamond (lt={lt_guards}, sub={subs})",
                graph.name
            );
            saw += 1;
        }
        assert!(
            saw >= 1,
            "object LLBC: expected at least one unstructured core::num::<Impl>::saturating_sub"
        );
    });
}

/// `FrameAnchor` is the frame reference. `live`'s `&self` is that Ref.
///
/// The harvest does not record the host depth word as a transparent
/// scalar; the field and the value share the frame-pointer annotation
/// (`rclass.py` `InstanceRepr` field reprs).
#[test]
#[ignore]
fn frame_anchor_live_input_is_the_frame_ref() {
    let path = crate::runtime_names::artifacts::INTERPRETER_ULLBC;
    let llbc = crate::test_support::load_ullbc(path);
    crate::front::mir::link_transparent_scalar_types(std::slice::from_ref(&llbc));
    assert_eq!(
        llbc.transparent_scalar_kind("pyre_interpreter::eval::FrameAnchor"),
        None,
        "FrameAnchor is the frame reference, not a transparent scalar"
    );
    assert_eq!(
        llbc.transparent_scalar_kind("eval::FrameAnchor"),
        None,
        "interned class_root is not a harvested scalar kind"
    );
    let graph = crate::test_support::lower_function(&llbc, "pyre_interpreter::eval::<Impl>::live")
        .expect("lower eval::<Impl>::live");
    let input = graph
        .block(graph.startblock)
        .operations
        .iter()
        .find_map(|op| match &op.kind {
            OpKind::Input {
                name,
                ty,
                class_root,
                ..
            } if name == "self" => Some((ty.clone(), class_root.clone())),
            _ => None,
        })
        .expect("live has a self Input");
    assert!(
        matches!(input.0, crate::model::ValueType::Ref(_)),
        "live `&self` is the frame reference, got {:?}",
        input.0
    );
    assert!(
        graph.return_class_root.as_deref() != Some("eval::FrameAnchor"),
        "live returns *mut PyFrame, not the anchor wrapper"
    );
}

/// A translated opcode helper is a PyPy frame method, not a generic
/// classdef-less reference.  Its receiver is the per-frame red argument
/// that owns `pycode`, globals, and locals, so the front must retain the
/// concrete `PyFrame` root on the corresponding Input operation.
#[test]
#[ignore]
fn opcode_impl_receiver_keeps_pyframe_input_root() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../target/llbc/pyre-interpreter.ullbc"
    );
    let llbc = crate::test_support::load_ullbc(path);
    let graph =
        crate::test_support::lower_function(llbc, "pyre_interpreter::eval::<Impl>::pop_value")
            .expect("lower eval::<Impl>::pop_value");
    let receiver = graph
        .block(graph.startblock)
        .operations
        .iter()
        .find_map(|op| match &op.kind {
            OpKind::Input { class_root, .. }
                if op.result.as_ref() == graph.block(graph.startblock).inputargs.first() =>
            {
                class_root.as_deref()
            }
            _ => None,
        });
    assert_eq!(
        receiver,
        Some("PyFrame"),
        "opcode impl receiver must retain the concrete per-frame red identity"
    );

    let program = crate::test_support::build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
        &[llbc],
        crate::HostStaticAddrs::default(),
        &[],
        &["pop_value", "pop_top", "build_list", "opcode_build_list"],
    )
    .expect("build filtered opcode program");
    let pyframe_roots: Vec<_> = program
        .struct_fields
        .fields
        .keys()
        .filter(|root| root.rsplit("::").next() == Some("PyFrame"))
        .cloned()
        .collect();
    assert!(
        pyframe_roots.len() > 1,
        "fixture must exercise more than one lookup spelling"
    );
    let mut pyframe_ids: Vec<_> = pyframe_roots
        .iter()
        .map(|root| {
            program
                .struct_ids
                .get(root)
                .copied()
                .flatten()
                .expect("every qualified PyFrame alias has an identity")
        })
        .collect();
    pyframe_ids.sort();
    pyframe_ids.dedup();
    assert_eq!(
        pyframe_ids.len(),
        1,
        "all PyFrame lookup spellings must name one class identity"
    );

    let mut trait_impl_owners = crate::TraitImplOwners::new();
    for function in &program.functions {
        let (Some(trait_qualified), Some(owner)) =
            (&function.trait_qualified, &function.self_ty_root)
        else {
            continue;
        };
        trait_impl_owners
            .entry(trait_qualified.clone())
            .or_default()
            .insert(owner.clone());
    }
    let unique_impls = crate::unique_trait_impl_roots(&program, trait_impl_owners);
    let frame_owner = unique_impls
        .iter()
        .find(|(trait_name, _)| trait_name.ends_with("::OpcodeStepExecutor"))
        .map(|(_, owner)| owner)
        .expect("OpcodeStepExecutor has one concrete owner");
    assert!(
        frame_owner.ends_with("::PyFrame"),
        "the production unique-impl census must preserve the qualified frame owner: \
             {frame_owner:?}"
    );
    assert_eq!(
        program.struct_ids.get(frame_owner).copied().flatten(),
        Some(pyframe_ids[0]),
        "the retained owner spelling must resolve to the frame's StructId"
    );
}

/// `[OpcodeStepExecutor, to_bool]` on the real interpreter LLBC is the
/// `PyFrame` override.  The census printed in a failure names which
/// uniqueness miss is live: several owner strings of one StructId, a
/// missing override row, or a direct path that stayed the trait default.
#[test]
#[ignore]
fn opcode_step_executor_to_bool_direct_path_is_pyframe_override() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../target/llbc/pyre-interpreter.ullbc"
    );
    let llbc = crate::test_support::load_ullbc(path);
    let mut owners = std::collections::BTreeSet::new();
    let mut to_bool_override = false;
    let mut to_bool_default = false;
    for fd in llbc.iter_local_fns() {
        let name_path = fd.item_meta.name_path_str();
        let trait_path = super::trait_impl_trait_path_for_fundecl(llbc, fd);
        let trait_leaf = trait_path.as_deref().and_then(|p| p.rsplit("::").next());
        if trait_leaf == Some("OpcodeStepExecutor")
            && let Some((owner, method)) = super::impl_method_owner_for_fundecl(llbc, fd)
        {
            owners.insert(owner);
            if method == "to_bool" {
                to_bool_override = true;
            }
        }
        if name_path.ends_with("::OpcodeStepExecutor::to_bool") {
            to_bool_default = true;
        }
    }
    let program = crate::test_support::build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
        std::slice::from_ref(llbc),
        crate::HostStaticAddrs::default(),
        &[],
        &["to_bool"],
    )
    .expect("build filtered to_bool program");
    let mut ids = Vec::new();
    for owner in &owners {
        let id = program
            .struct_ids
            .get(owner)
            .copied()
            .flatten()
            .unwrap_or_else(|| majit_ir::descr::StructId::from_canonical(owner));
        if !ids.contains(&id) {
            ids.push(id);
        }
    }
    let leaf_identities = crate::distinct_struct_identities_by_leaf(&program);
    let mut call_control = crate::call::CallControl::new();
    crate::bind_trait_default_direct_paths(&program, &mut call_control, &leaf_identities);
    let graph = call_control
        .function_graphs()
        .get(&crate::CallPath::from_segments([
            "OpcodeStepExecutor",
            "to_bool",
        ]))
        .expect("direct path registered");
    assert!(
        to_bool_default && to_bool_override,
        "LLBC must contain both the trait default and the PyFrame override; \
             owners={owners:?} ids={}",
        ids.len()
    );
    assert_eq!(
        ids.len(),
        1,
        "OpcodeStepExecutor owners must be one struct identity; owners={owners:?}"
    );
    assert!(
        graph.name.contains("eval") && graph.name.contains("<Impl>"),
        "direct to_bool graph is {:?}; owners={owners:?} ({} strings, {} struct ids); \
             classified_override={to_bool_override}",
        graph.name,
        owners.len(),
        ids.len()
    );
    assert!(
        !graph.name.contains("OpcodeStepExecutor"),
        "raising default stayed on the direct path: {}",
        graph.name
    );
}

/// `Option<&[u8]>` None is a null window data word, not
/// `convert_const(None)` on `StringRepr`. `Option<&mut [u8]>` is a
/// list of unsigned.
#[test]
fn option_niche_null_cast_shared_u8_slice_is_window() {
    use crate::model::ValueType;

    let llbc = llbc_with_types("fixture", vec![option_enum(0)], vec![]);
    let span = serde_json::json!({"data": {
        "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
    }});
    let body: super::Unstructured = serde_json::from_value(serde_json::json!({
        "locals": {"arg_count": 0, "locals": []}, "body": [], "span": span
    }))
    .unwrap();
    let dont_look_inside = std::collections::HashSet::new();
    let accum = super::AccumulatorFacts::build(&llbc, &body);
    let tombstoned = std::collections::HashSet::new();
    let gc_struct_ids_llbc = super::harvest_declared_gc_facts(&llbc).gc_struct_ids();
    let lowering = super::Lowering::new(
        &llbc,
        "fixture".into(),
        &body,
        crate::HostStaticAddrs::default(),
        &[],
        None,
        &dont_look_inside,
        crate::front::mir::empty_hint_set(),
        &tombstoned,
        &gc_struct_ids_llbc,
        super::no_immutable_fields(),
        &std::collections::HashSet::<String>::new(),
        &accum,
        &super::RootStackAnalyzer::new(&llbc, &super::RootStackState::new(&llbc)),
        false,
        false,
    )
    .unwrap();
    let u8_ty = serde_json::json!({"Scalar": {"Integer": {"Unsigned": "U8"}}});
    let slice = serde_json::json!({"Slice": [u8_ty, null]});
    let option_shared = TyRef::Other(
        option_adt_node(
            0,
            serde_json::json!({"Ref": ["Erased", slice.clone(), "Shared"]}),
        )
        .into(),
    );
    let option_mut = TyRef::Other(
        option_adt_node(0, serde_json::json!({"Ref": ["Erased", slice, "Mut"]})).into(),
    );
    assert!(
        matches!(
            lowering.option_niche_null_cast(&option_shared),
            Some((root, ty)) if root == "&[u8]" && !matches!(ty, ValueType::Str)
        ),
        "Option<&[u8]> None is a null window data word"
    );
    assert!(
        matches!(
            lowering.option_niche_null_cast(&option_mut),
            Some((root, ValueType::Ref(Some(r))))
                if r == root && (root == "[u8]" || root.starts_with("Slice<"))
        ),
        "Option<&mut [u8]> None is convert_const(None) on ListRepr, got {:?}",
        lowering.option_niche_null_cast(&option_mut)
    );
}

/// `None` of pointer-niche `Option<&mut RawStruct>` is the null int-bank
/// `SomePtr` (`tyref_niche_option_payload_paint` /
/// `raw_struct_ptr_annotation`). Painting `Ref` left `Result::ok` to
/// union Instance with the Ok `Int`.
#[test]
fn option_niche_null_cast_of_ref_to_raw_struct_is_int() {
    use crate::model::ValueType;

    let mut raw = struct_decl(
        1,
        ident_path(&["fixture", "RawCell"]),
        serde_json::json!([{
            "name": "word",
            "ty": {"Scalar": {"Integer": {"Signed": "I32"}}},
            "attr_info": null
        }]),
        false,
    );
    raw["layout"] = c_layout();
    let llbc = llbc_with_types("fixture", vec![option_enum(0), raw], vec![]);
    let span = serde_json::json!({"data": {
        "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
    }});
    let body: super::Unstructured = serde_json::from_value(serde_json::json!({
        "locals": {"arg_count": 0, "locals": []}, "body": [], "span": span
    }))
    .unwrap();
    let dont_look_inside = std::collections::HashSet::new();
    let accum = super::AccumulatorFacts::build(&llbc, &body);
    let tombstoned = std::collections::HashSet::new();
    let gc_struct_ids_llbc = super::harvest_declared_gc_facts(&llbc).gc_struct_ids();
    let lowering = super::Lowering::new(
        &llbc,
        "fixture".into(),
        &body,
        crate::HostStaticAddrs::default(),
        &[],
        None,
        &dont_look_inside,
        crate::front::mir::empty_hint_set(),
        &tombstoned,
        &gc_struct_ids_llbc,
        super::no_immutable_fields(),
        &std::collections::HashSet::<String>::new(),
        &accum,
        &super::RootStackAnalyzer::new(&llbc, &super::RootStackState::new(&llbc)),
        false,
        false,
    )
    .unwrap();
    let option_mut = TyRef::Other(
        option_adt_node(
            0,
            serde_json::json!({"Ref": ["Erased", adt_node(1), "Mut"]}),
        )
        .into(),
    );
    let Some((root, ty)) = lowering.option_niche_null_cast(&option_mut) else {
        panic!(
            "Option<&mut RawStruct> None is the null SomePtr int word, got {:?}",
            lowering.option_niche_null_cast(&option_mut)
        );
    };
    assert!(
        matches!(ty, ValueType::Int) && root.contains("RawCell"),
        "Option<&mut RawStruct> None is the null SomePtr int word of RawCell, got ({root:?}, {ty:?})"
    );
}

/// A cell parameter's startblock input is the `MutRef<T>` class, not the
/// pointee. A `dont_look_inside` subject keeps the raw word.
#[test]
fn mut_ref_cell_param_input_names_the_cell_unless_residual() {
    use crate::model::OpKind;

    let llbc = fixture_llbc();
    let tomb = no_tombstoned_leaves();
    let gc_struct_ids = std::collections::HashSet::new();
    let span = serde_json::json!({"data": {
        "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
    }});
    let pointee = serde_json::json!({"RawPtr": [{"Adt": {"id": 7}}, "Mut"]});
    let mut_ref = serde_json::json!({"Ref": ["Erased", pointee, "Mut"]});
    let body: super::Unstructured = serde_json::from_value(serde_json::json!({
        "span": span,
        "locals": {
            "arg_count": 1,
            "locals": [
                {
                    "index": 0,
                    "name": null,
                    "span": span,
                    "ty": {"Scalar": {"Integer": {"Signed": "I64"}}}
                },
                {"index": 1, "name": "slot", "span": span, "ty": mut_ref}
            ]
        },
        "body": [{
            "statements": [],
            "kind": "Regular",
            "terminator": {"span": span, "kind": "Return"}
        }]
    }))
    .unwrap();
    let locals = &body.locals;
    let pointee_ty: TyRef = serde_json::from_value(pointee).unwrap();
    let root = super::mut_ref_cell_root_of(
        &pointee_ty,
        &llbc,
        tomb,
        &gc_struct_ids,
        &std::collections::HashSet::<String>::new(),
        None,
    )
    .expect("raw GC pointer behind &mut is a cell");
    let slot = |graph: &FunctionGraph| {
        graph
            .block(graph.startblock)
            .operations
            .iter()
            .find(|op| matches!(&op.kind, OpKind::Input { name, .. } if name == "slot"))
            .expect("slot input")
            .clone()
    };

    let cells = super::gc_mut_ref_param_locals(
        &body,
        &llbc,
        tomb,
        &gc_struct_ids,
        false,
        &std::collections::HashSet::<String>::new(),
        None,
        None,
    );
    assert!(cells.contains(&1));
    let mut graph = FunctionGraph::new("c::holder");
    super::pygraph_initial_block(
        &mut graph,
        &locals,
        &llbc,
        None,
        None,
        tomb,
        &cells,
        &std::collections::HashSet::<usize>::new(),
        &gc_struct_ids,
        false,
        &std::collections::HashSet::<String>::new(),
        &[],
        crate::ErrorCarrierSpec::default(),
        false,
        None,
        false,
    );
    let OpKind::Input { ty, class_root, .. } = &slot(&graph).kind else {
        panic!("slot op is an input");
    };
    assert_eq!(class_root.as_deref(), Some(root.as_str()));
    assert_eq!(ty, &ValueType::Ref(Some(root)));

    let residual = super::gc_mut_ref_param_locals(
        &body,
        &llbc,
        tomb,
        &gc_struct_ids,
        true,
        &std::collections::HashSet::<String>::new(),
        None,
        None,
    );
    assert!(residual.is_empty());
    let mut residual_graph = FunctionGraph::new("c::holder");
    super::pygraph_initial_block(
        &mut residual_graph,
        &locals,
        &llbc,
        None,
        None,
        tomb,
        &residual,
        &std::collections::HashSet::<usize>::new(),
        &gc_struct_ids,
        false,
        &std::collections::HashSet::<String>::new(),
        &[],
        crate::ErrorCarrierSpec::default(),
        true,
        None,
        true,
    );
    let OpKind::Input { class_root, .. } = &slot(&residual_graph).kind else {
        panic!("slot op is an input");
    };
    assert!(
        !class_root.as_deref().unwrap_or("").starts_with("MutRef<"),
        "a residual subject's parameter keeps the raw word"
    );
}

/// Residual tagged `Option<*mut T>` formals are two startblock Inputs
/// (disc then payload). Look-inside keeps one niched overlay word.
#[test]
fn residual_tagged_raw_option_param_is_two_input_words() {
    use crate::model::InputParam;

    let object_decl = code_struct(1, &["pyre_object", "pyobject", "PyObject"]);
    let option_decl = option_enum_with_layout(0, 16);
    let llbc = llbc_with_types("fixture", vec![option_decl, object_decl], vec![]);
    let span = serde_json::json!({"data": {
        "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
    }});
    let opt_ty = option_adt_node(0, serde_json::json!({"RawPtr": [adt_node(1), "Mut"]}));
    let locals: majit_charon_reader::ullbc::Locals = serde_json::from_value(serde_json::json!({
        "arg_count": 1,
        "locals": [
            {"index": 0, "name": null, "span": span, "ty": {"Tuple": []}},
            {"index": 1, "name": "w_stararg", "span": span, "ty": opt_ty}
        ]
    }))
    .unwrap();
    let empty_s: std::collections::HashSet<String> = std::collections::HashSet::new();
    let empty_u: std::collections::HashSet<usize> = std::collections::HashSet::new();
    let empty_gc = std::collections::HashSet::new();
    let inputs = |split: bool| {
        let mut graph = FunctionGraph::new("combine");
        super::pygraph_initial_block(
            &mut graph,
            &locals,
            &llbc,
            None,
            None,
            &empty_s,
            &empty_u,
            &empty_u,
            &empty_gc,
            false,
            &empty_s,
            &[],
            crate::ErrorCarrierSpec::default(),
            false,
            None,
            split,
        );
        graph
            .block(graph.startblock)
            .operations
            .iter()
            .filter_map(|op| match &op.kind {
                OpKind::Input {
                    name, ty, param, ..
                } => Some((name.clone(), ty.clone(), *param)),
                _ => None,
            })
            .collect::<Vec<_>>()
    };

    let look = inputs(false);
    assert_eq!(look.len(), 1, "{look:?}");
    assert_eq!(look[0].0, "w_stararg");
    assert_eq!(look[0].2, Some(InputParam::Whole(1)));

    let residual = inputs(true);
    assert_eq!(residual.len(), 2, "{residual:?}");
    assert_eq!(residual[0].0, "w_stararg__discriminant");
    assert_eq!(residual[0].1, ValueType::Int);
    assert_eq!(residual[0].2, Some(InputParam::TaggedOptionDisc(1)));
    assert_eq!(residual[1].0, "w_stararg");
    assert_eq!(residual[1].2, Some(InputParam::TaggedOptionPayload(1)));
}

/// rustc ABI is two words even when Charon records a pointer-niche layout.
#[test]
fn residual_tagged_raw_option_param_splits_when_charon_niches() {
    use crate::model::InputParam;

    let object_decl = code_struct(1, &["pyre_object", "pyobject", "PyObject"]);
    let option_decl = option_enum_with_layout(0, 8);
    let llbc = llbc_with_types("fixture", vec![option_decl, object_decl], vec![]);
    let span = serde_json::json!({"data": {
        "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
    }});
    let opt_ty = option_adt_node(0, serde_json::json!({"RawPtr": [adt_node(1), "Mut"]}));
    let locals: majit_charon_reader::ullbc::Locals = serde_json::from_value(serde_json::json!({
        "arg_count": 1,
        "locals": [
            {"index": 0, "name": null, "span": span, "ty": {"Tuple": []}},
            {"index": 1, "name": "w_stararg", "span": span, "ty": opt_ty}
        ]
    }))
    .unwrap();
    let empty_s: std::collections::HashSet<String> = std::collections::HashSet::new();
    let empty_u: std::collections::HashSet<usize> = std::collections::HashSet::new();
    let empty_gc = std::collections::HashSet::new();
    let mut graph = FunctionGraph::new("combine");
    super::pygraph_initial_block(
        &mut graph,
        &locals,
        &llbc,
        None,
        None,
        &empty_s,
        &empty_u,
        &empty_u,
        &empty_gc,
        false,
        &empty_s,
        &[],
        crate::ErrorCarrierSpec::default(),
        false,
        None,
        true,
    );
    let residual: Vec<_> = graph
        .block(graph.startblock)
        .operations
        .iter()
        .filter_map(|op| match &op.kind {
            OpKind::Input {
                name, ty, param, ..
            } => Some((name.clone(), ty.clone(), *param)),
            _ => None,
        })
        .collect();
    assert_eq!(residual.len(), 2, "{residual:?}");
    assert_eq!(residual[0].0, "w_stararg__discriminant");
    assert_eq!(residual[0].2, Some(InputParam::TaggedOptionDisc(1)));
    assert_eq!(residual[1].2, Some(InputParam::TaggedOptionPayload(1)));
}

/// Charon may collapse `Option<*mut T>` formals to `RawPtr`. The generated
/// trampoline `__majit_arg_{i}_payload` names recover the two-word ABI.
#[test]
fn residual_collapsed_rawptr_formals_split_from_trampoline_names() {
    use crate::model::InputParam;

    let span = serde_json::json!({"data": {
        "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
    }});
    let i64_ty = serde_json::json!("I64");
    let raw = serde_json::json!({"RawPtr": [{"Tuple": []}, "Mut"]});
    let impl_seg = serde_json::json!({"Impl": {"kind": "InherentImplBlock"}});
    let trampoline_name = serde_json::json!([
        {"Ident": ["fixture", 0]},
        impl_seg,
        {"Ident": ["__majit_call_target_f", 0]}
    ]);
    let named_local = |index: u64, name: Option<&str>, ty: &serde_json::Value| {
        serde_json::json!({
            "index": index,
            "name": name,
            "span": span,
            "ty": ty
        })
    };
    let trampoline = serde_json::json!({
        "def_id": 1,
        "item_meta": fixture_item_meta(trampoline_name),
        "signature": {
            "is_unsafe": false,
            "inputs": [
                i64_ty.clone(), i64_ty.clone(), i64_ty.clone(),
                i64_ty.clone(), i64_ty.clone(), i64_ty.clone()
            ],
            "output": {"Tuple": []}
        },
        "body": {"Unstructured": {
            "locals": {
                "arg_count": 6,
                "locals": [
                    named_local(0, None, &i64_ty),
                    named_local(1, Some("__majit_arg_0"), &i64_ty),
                    named_local(2, Some("__majit_arg_1"), &i64_ty),
                    named_local(3, Some("__majit_arg_1_payload"), &i64_ty),
                    named_local(4, Some("__majit_arg_2"), &i64_ty),
                    named_local(5, Some("__majit_arg_2_payload"), &i64_ty),
                    named_local(6, Some("__majit_arg_3"), &i64_ty)
                ]
            }
        }}
    });
    let llbc = llbc_with_types("fixture", vec![], vec![trampoline]);
    let locals: majit_charon_reader::ullbc::Locals = serde_json::from_value(serde_json::json!({
        "arg_count": 4,
        "locals": [
            {"index": 0, "name": null, "span": span, "ty": {"Tuple": []}},
            {"index": 1, "name": "self", "span": span, "ty": raw},
            {"index": 2, "name": "a", "span": span, "ty": raw},
            {"index": 3, "name": "b", "span": span, "ty": raw},
            {"index": 4, "name": "f", "span": span, "ty": raw}
        ]
    }))
    .unwrap();
    let empty_s: std::collections::HashSet<String> = std::collections::HashSet::new();
    let empty_u: std::collections::HashSet<usize> = std::collections::HashSet::new();
    let empty_gc = std::collections::HashSet::new();
    let mut graph = FunctionGraph::new("f");
    super::pygraph_initial_block(
        &mut graph,
        &locals,
        &llbc,
        None,
        None,
        &empty_s,
        &empty_u,
        &empty_u,
        &empty_gc,
        false,
        &empty_s,
        &[],
        crate::ErrorCarrierSpec::default(),
        false,
        None,
        true,
    );
    let residual: Vec<_> = graph
        .block(graph.startblock)
        .operations
        .iter()
        .filter_map(|op| match &op.kind {
            OpKind::Input { name, param, .. } => Some((name.clone(), *param)),
            _ => None,
        })
        .collect();
    assert_eq!(residual.len(), 6, "{residual:?}");
    assert_eq!(residual[0].0, "self");
    assert_eq!(residual[1].0, "a__discriminant");
    assert_eq!(residual[1].1, Some(InputParam::TaggedOptionDisc(2)));
    assert_eq!(residual[2].0, "a");
    assert_eq!(residual[2].1, Some(InputParam::TaggedOptionPayload(2)));
    assert_eq!(residual[3].0, "b__discriminant");
    assert_eq!(residual[4].0, "b");
    assert_eq!(residual[5].0, "f");
}

/// Residual `&T` of an integer copy word is the ADDRESS of that word
/// (`ResidualSlot` for `&T`; `history.py` `getkind` of a raw `Ptr`).
/// A handle of a GC pointer is the GCREF itself: `rordereddict.py`
/// `d.keyhash(key)` takes the lltype value, and a GCREF is not stored in
/// a raw cell. Header and spill both use [`residual_shared_ref_arg_kind`].
#[test]
fn residual_copy_word_ref_param_is_int_and_gc_handle_is_ref() {
    let handle = struct_decl(
        0,
        ident_path(&["fixture", "Handle"]),
        serde_json::json!([{
            "name": null,
            "ty": {"RawPtr": [adt_node(1), "Mut"]},
            "attr_info": null
        }]),
        true,
    );
    let payload = struct_decl(1, ident_path(&["fixture", "Payload"]), i64_field(), false);
    let word = struct_decl(2, ident_path(&["fixture", "Word"]), i64_field(), true);
    let llbc = llbc_with_types("fixture", vec![handle, payload, word], vec![]);
    let payload_sid =
        crate::front::mir::struct_id_for_type_decl(llbc.type_by_id(1).expect("Payload"));
    let mut gc_struct_ids = std::collections::HashSet::new();
    gc_struct_ids.insert(payload_sid);
    let span = serde_json::json!({"data": {
        "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
    }});
    let shared_ref = |id: u64| serde_json::json!({"Ref": ["Erased", adt_node(id), "Shared"]});
    let locals_of = |id: u64| -> majit_charon_reader::ullbc::Locals {
        serde_json::from_value(serde_json::json!({
            "arg_count": 1,
            "locals": [
                {"index": 0, "name": null, "span": span, "ty": {"Tuple": []}},
                {"index": 1, "name": "key", "span": span, "ty": shared_ref(id)}
            ]
        }))
        .unwrap()
    };
    let empty_s: std::collections::HashSet<String> = std::collections::HashSet::new();
    let empty_u: std::collections::HashSet<usize> = std::collections::HashSet::new();
    let arg_kind = |id: u64| {
        let declared: TyRef = serde_json::from_value(shared_ref(id)).unwrap();
        super::residual_shared_ref_arg_kind(&declared, &llbc, &gc_struct_ids)
    };
    assert_eq!(
        arg_kind(2),
        Some(ValueType::Int),
        "residual `&Word` is the address of the copy word"
    );
    assert_eq!(arg_kind(0), None, "residual `&Handle` is the GCREF");
    let inputs = |id: u64, residual: bool| {
        let locals = locals_of(id);
        let mut graph = FunctionGraph::new("lookup");
        super::pygraph_initial_block(
            &mut graph,
            &locals,
            &llbc,
            None,
            None,
            &empty_s,
            &empty_u,
            &empty_u,
            &gc_struct_ids,
            false,
            &empty_s,
            &[],
            crate::ErrorCarrierSpec::default(),
            residual,
            None,
            residual,
        );
        graph
            .block(graph.startblock)
            .operations
            .iter()
            .find_map(|op| match &op.kind {
                OpKind::Input { name, ty, .. } if name == "key" => Some(ty.clone()),
                _ => None,
            })
            .expect("key input")
    };
    for residual in [false, true] {
        assert!(
            matches!(inputs(0, residual), ValueType::Ref(_)),
            "`&Handle` Input is the wrapper GC Ref, got {:?}",
            inputs(0, residual)
        );
    }
    assert_eq!(
        inputs(2, true),
        ValueType::Int,
        "residual `&Word` Input is the address word"
    );
}

/// `Option<&mut T>` of a GC handle is an Option-cell source. Its Some
/// payload local and a reborrow of that local join `gc_mut_ref_params`.
/// `Option<&mut i64>` is not a source.
#[test]
fn gc_mut_ref_option_param_payload_and_reborrow_join_the_cell_set() {
    use majit_charon_reader::ullbc::{Place, Rvalue};

    let handle = struct_decl(
        1,
        ident_path(&["fixture", "Handle"]),
        serde_json::json!([{
            "name": null,
            "ty": {"RawPtr": [{"Adt": {"id": 2}}, "Mut"]},
            "attr_info": null
        }]),
        true,
    );
    let payload = struct_decl(
        2,
        ident_path(&["fixture", "Payload"]),
        serde_json::json!([]),
        false,
    );
    let llbc = llbc_with_types("fixture", vec![option_enum(0), handle, payload], vec![]);
    let tomb = no_tombstoned_leaves();
    let gc_struct_ids = super::harvest_declared_gc_facts(&llbc).gc_struct_ids();
    let raw_alloc = std::collections::HashSet::<String>::new();
    let span = serde_json::json!({"data": {
        "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
    }});
    let pointee = adt_node(1);
    let mut_ref = serde_json::json!({"Ref": ["Erased", pointee.clone(), "Mut"]});
    let option_ty = option_adt_node(0, mut_ref.clone());
    let i64_ty = serde_json::json!({"Scalar": {"Integer": {"Signed": "I64"}}});
    let mut_i64 = serde_json::json!({"Ref": ["Erased", i64_ty, "Mut"]});
    let option_i64 = option_adt_node(0, mut_i64);
    let unit = serde_json::json!({"Tuple": []});
    let local = |index: u64, name: Option<&str>, ty: &serde_json::Value| {
        serde_json::json!({
            "index": index,
            "name": name,
            "span": span,
            "ty": ty
        })
    };
    let gc_body: super::Unstructured = serde_json::from_value(serde_json::json!({
        "span": span,
        "locals": {
            "arg_count": 1,
            "locals": [
                local(0, None, &unit),
                local(1, Some("opt"), &option_ty),
                local(2, Some("p"), &mut_ref),
                local(3, Some("tmp"), &mut_ref)
            ]
        },
        "body": [{
            "statements": [],
            "kind": "Regular",
            "terminator": {"span": span, "kind": "Return"}
        }]
    }))
    .unwrap();
    let option_cells = super::gc_mut_ref_option_param_locals(
        &gc_body,
        &llbc,
        tomb,
        &gc_struct_ids,
        false,
        &raw_alloc,
        None,
        None,
    );
    assert!(
        option_cells.contains(&1),
        "Option<&mut GC-handle> is an Option-cell source"
    );
    let cells = super::gc_mut_ref_param_locals(
        &gc_body,
        &llbc,
        tomb,
        &gc_struct_ids,
        false,
        &raw_alloc,
        None,
        None,
    );
    assert!(
        !cells.contains(&1),
        "the Option parameter itself is not a cell"
    );

    let i64_body: super::Unstructured = serde_json::from_value(serde_json::json!({
        "span": span,
        "locals": {
            "arg_count": 1,
            "locals": [
                local(0, None, &unit),
                local(1, Some("opt"), &option_i64)
            ]
        },
        "body": [{
            "statements": [],
            "kind": "Regular",
            "terminator": {"span": span, "kind": "Return"}
        }]
    }))
    .unwrap();
    let i64_option_cells = super::gc_mut_ref_option_param_locals(
        &i64_body,
        &llbc,
        tomb,
        &gc_struct_ids,
        false,
        &raw_alloc,
        None,
        None,
    );
    assert!(
        i64_option_cells.is_empty(),
        "Option<&mut i64> is not a GC cell source"
    );
    let residual = super::gc_mut_ref_option_param_locals(
        &gc_body,
        &llbc,
        tomb,
        &gc_struct_ids,
        true,
        &raw_alloc,
        None,
        None,
    );
    assert!(residual.is_empty());

    let body: super::Unstructured = serde_json::from_value(serde_json::json!({
        "span": span,
        "locals": {
            "arg_count": 1,
            "locals": [
                local(0, None, &unit),
                local(1, Some("opt"), &option_ty),
                local(2, Some("p"), &mut_ref),
                local(3, Some("tmp"), &mut_ref)
            ]
        },
        "body": [{
            "statements": [],
            "kind": "Regular",
            "terminator": {"span": span, "kind": "Return"}
        }]
    }))
    .unwrap();
    let dont_look_inside = std::collections::HashSet::new();
    let accum = super::AccumulatorFacts::build(&llbc, &body);
    let mut lowering = super::Lowering::new(
        &llbc,
        "fixture::unwrap".into(),
        &body,
        crate::HostStaticAddrs::default(),
        &[],
        None,
        &dont_look_inside,
        crate::front::mir::empty_hint_set(),
        tomb,
        &gc_struct_ids,
        super::no_immutable_fields(),
        &raw_alloc,
        &accum,
        &super::RootStackAnalyzer::new(&llbc, &super::RootStackState::new(&llbc)),
        false,
        false,
    )
    .unwrap();
    assert!(lowering.gc_mut_ref_option_params.contains(&1));
    assert!(!lowering.gc_mut_ref_params.contains(&1));
    let opt_input = lowering
        .graph
        .block(lowering.graph.startblock)
        .operations
        .iter()
        .find(|op| matches!(&op.kind, OpKind::Input { name, .. } if name == "opt"))
        .expect("opt input");
    let OpKind::Input { ty, class_root, .. } = &opt_input.kind else {
        panic!("opt is an input");
    };
    let class_root = class_root
        .as_deref()
        .expect("Option<&mut T> Input carries a class_root");
    assert!(
        class_root.starts_with("Option<MutRef<"),
        "Option<&mut T> Input is nullable MutRef, got {class_root}"
    );
    match ty {
        ValueType::Ref(Some(root)) => assert!(
            root.starts_with("MutRef<"),
            "Option<&mut T> value root is MutRef, got {root}"
        ),
        other => panic!("Option<&mut T> Input is Ref(MutRef), got {other:?}"),
    }

    let opt_place = serde_json::json!({"kind": {"Local": 1}, "ty": option_ty});
    let mut_place = serde_json::json!({"kind": {"Local": 2}, "ty": mut_ref});
    let some_field = serde_json::json!({
        "kind": {"Projection": [opt_place, {"Field": [1, 0]}]},
        "ty": mut_ref
    });
    let p_dest: Place = serde_json::from_value(mut_place.clone()).unwrap();
    let payload: Rvalue = serde_json::from_value(serde_json::json!({
        "Use": [{"Read": some_field}, "No"]
    }))
    .unwrap();
    let _ = lowering.lower_assign(0, p_dest, payload);
    assert!(
        lowering.gc_mut_ref_params.contains(&2),
        "Some payload of an Option-cell param is a cell local"
    );

    let deref_p = serde_json::json!({
        "kind": {"Projection": [mut_place, "Deref"]},
        "ty": pointee
    });
    let tmp_dest: Place =
        serde_json::from_value(serde_json::json!({"kind": {"Local": 3}, "ty": mut_ref})).unwrap();
    let reborrow: Rvalue = serde_json::from_value(serde_json::json!({
        "Ref": {"place": deref_p, "kind": "TwoPhaseMut", "ptr_metadata": null}
    }))
    .unwrap();
    let _ = lowering.lower_assign(0, tmp_dest, reborrow);
    assert!(
        lowering.gc_mut_ref_params.contains(&3),
        "TwoPhaseMut reborrow of a cell local stays a cell"
    );
}

/// `if let (Some(err), Some(slot)) = (opt_mut, opt_slot)` reads `Some.0`
/// off a tuple field whose type is `Option<&mut T>`. The extracted local
/// already holds the `MutRef<T>` cell and joins `gc_mut_ref_params` so
/// passing `err` to a `&mut T` callee does not wrap it in a second cell.
#[test]
fn data_tuple_option_some_payload_joins_the_item_cell_repr() {
    use majit_charon_reader::ullbc::{Place, Rvalue};

    let handle = struct_decl(
        1,
        ident_path(&["fixture", "Handle"]),
        serde_json::json!([{
            "name": null,
            "ty": {"RawPtr": [{"Adt": {"id": 2}}, "Mut"]},
            "attr_info": null
        }]),
        true,
    );
    let payload = struct_decl(
        2,
        ident_path(&["fixture", "Payload"]),
        serde_json::json!([]),
        false,
    );
    let llbc = llbc_with_types("fixture", vec![option_enum(0), handle, payload], vec![]);
    let tomb = no_tombstoned_leaves();
    let gc_struct_ids = super::harvest_declared_gc_facts(&llbc).gc_struct_ids();
    let raw_alloc = std::collections::HashSet::<String>::new();
    let span = serde_json::json!({"data": {
        "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
    }});
    let pointee = adt_node(1);
    let mut_ref = serde_json::json!({"Ref": ["Erased", pointee, "Mut"]});
    let option_ty = option_adt_node(0, mut_ref.clone());
    let i64_ty = serde_json::json!({"Scalar": {"Integer": {"Signed": "I64"}}});
    let tuple_ty = serde_json::json!({
        "Adt": {"builtin": "Tuple", "generics": {"types": [option_ty, i64_ty]}}
    });
    let unit = serde_json::json!({"Tuple": []});
    let local = |index: u64, name: Option<&str>, ty: &serde_json::Value| {
        serde_json::json!({
            "index": index,
            "name": name,
            "span": span,
            "ty": ty
        })
    };
    let body: super::Unstructured = serde_json::from_value(serde_json::json!({
        "span": span,
        "locals": {
            "arg_count": 1,
            "locals": [
                local(0, None, &unit),
                local(1, Some("pair"), &tuple_ty),
                local(2, Some("err"), &mut_ref),
                local(3, Some("opt"), &option_ty)
            ]
        },
        "body": [{
            "statements": [],
            "kind": "Regular",
            "terminator": {"span": span, "kind": "Return"}
        }]
    }))
    .unwrap();
    let dont_look_inside = std::collections::HashSet::new();
    let accum = super::AccumulatorFacts::build(&llbc, &body);
    let mut lowering = super::Lowering::new(
        &llbc,
        "fixture::reload".into(),
        &body,
        crate::HostStaticAddrs::default(),
        &[],
        None,
        &dont_look_inside,
        crate::front::mir::empty_hint_set(),
        tomb,
        &gc_struct_ids,
        super::no_immutable_fields(),
        &raw_alloc,
        &accum,
        &super::RootStackAnalyzer::new(&llbc, &super::RootStackState::new(&llbc)),
        false,
        false,
    )
    .unwrap();

    let pair_place = serde_json::json!({"kind": {"Local": 1}, "ty": tuple_ty});
    let tuple_item = serde_json::json!({
        "kind": {"Projection": [pair_place, {"Field": [null, 0]}]},
        "ty": option_ty
    });
    let some_field = serde_json::json!({
        "kind": {"Projection": [tuple_item.clone(), {"Field": [1, 0]}]},
        "ty": mut_ref
    });
    let err_dest: Place =
        serde_json::from_value(serde_json::json!({"kind": {"Local": 2}, "ty": mut_ref})).unwrap();
    let payload_rv: Rvalue = serde_json::from_value(serde_json::json!({
        "Use": [{"Read": some_field}, "No"]
    }))
    .unwrap();
    lowering
        .lower_assign(0, err_dest, payload_rv)
        .expect("Some payload of tuple-item Option<&mut GC-handle> must lower");
    assert!(
        lowering.gc_mut_ref_params.contains(&2),
        "Some payload of a tuple-item Option<&mut GC-handle> must join gc_mut_ref_params"
    );

    let opt_dest: Place =
        serde_json::from_value(serde_json::json!({"kind": {"Local": 3}, "ty": option_ty})).unwrap();
    let item_rv: Rvalue = serde_json::from_value(serde_json::json!({
        "Use": [{"Read": tuple_item}, "No"]
    }))
    .unwrap();
    lowering
        .lower_assign(0, opt_dest, item_rv)
        .expect("tuple-item Option<&mut GC-handle> copy must lower");
    assert!(
        lowering.gc_mut_ref_option_params.contains(&3),
        "tuple-item Option<&mut GC-handle> copied to a local must join gc_mut_ref_option_params"
    );
}

/// Fn-family `tupled_args` is the remaining tuple that carries caller-installed
/// cells. Locals assigned from `tupled_args.N` join the cell sets.
#[test]
fn closure_args_tuple_items_join_the_cell_set() {
    use majit_charon_reader::ullbc::{Place, Rvalue};

    let handle = struct_decl(
        1,
        ident_path(&["fixture", "Handle"]),
        serde_json::json!([{
            "name": null,
            "ty": {"RawPtr": [{"Adt": {"id": 2}}, "Mut"]},
            "attr_info": null
        }]),
        true,
    );
    let payload = struct_decl(
        2,
        ident_path(&["fixture", "Payload"]),
        serde_json::json!([]),
        false,
    );
    let env = struct_decl(
        3,
        ident_path(&["fixture", "Env"]),
        serde_json::json!([]),
        false,
    );
    let fn_once = serde_json::json!({
        "def_id": 0,
        "item_meta": fixture_item_meta(ident_path(&["core", "ops", "function", "FnOnce"]))
    });
    let pointee = adt_node(1);
    let mut_ref = serde_json::json!({"Ref": ["Erased", pointee, "Mut"]});
    let option_ty = option_adt_node(0, mut_ref.clone());
    let tuple_ty = serde_json::json!({
        "Adt": {"builtin": "Tuple", "generics": {"types": [mut_ref, option_ty]}}
    });
    let env_ty = adt_node(3);
    let trait_impl = serde_json::json!({
        "def_id": 0,
        "impl_trait": {
            "id": 0,
            "generics": {"types": [env_ty.clone(), tuple_ty.clone()]}
        }
    });
    let llbc = llbc_with_types_traits(
        "fixture",
        vec![option_enum(0), handle, payload, env],
        vec![],
        vec![fn_once],
        vec![trait_impl],
    );
    let tomb = no_tombstoned_leaves();
    let gc_struct_ids = super::harvest_declared_gc_facts(&llbc).gc_struct_ids();
    let raw_alloc = std::collections::HashSet::<String>::new();
    let span = serde_json::json!({"data": {
        "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
    }});
    let unit = serde_json::json!({"Tuple": []});
    let typevar_args = serde_json::json!({"TypeVar": {"Bound": [0, 1]}});
    let local = |index: u64, name: Option<&str>, ty: &serde_json::Value| {
        serde_json::json!({
            "index": index,
            "name": name,
            "span": span,
            "ty": ty
        })
    };
    let tupled_place = serde_json::json!({"kind": {"Local": 2}, "ty": tuple_ty});
    let cell_item = serde_json::json!({
        "kind": {"Projection": [tupled_place.clone(), {"Field": [null, 0]}]},
        "ty": mut_ref
    });
    let option_item = serde_json::json!({
        "kind": {"Projection": [tupled_place, {"Field": [null, 1]}]},
        "ty": option_ty
    });
    let body: super::Unstructured = serde_json::from_value(serde_json::json!({
        "span": span,
        "locals": {
            "arg_count": 2,
            "locals": [
                local(0, None, &unit),
                local(1, Some("self"), &env_ty),
                local(2, Some("tupled_args"), &typevar_args),
                local(3, Some("err"), &mut_ref),
                local(4, Some("opt"), &option_ty)
            ]
        },
        "body": [{
            "statements": [{
                "span": span,
                "kind": {"Assign": [
                    {"kind": {"Local": 3}, "ty": mut_ref},
                    {"Use": [{"Read": cell_item.clone()}, "No"]}
                ]}
            }, {
                "span": span,
                "kind": {"Assign": [
                    {"kind": {"Local": 4}, "ty": option_ty},
                    {"Use": [{"Read": option_item.clone()}, "No"]}
                ]}
            }],
            "kind": "Regular",
            "terminator": {"span": span, "kind": "Return"}
        }]
    }))
    .unwrap();
    let seeded = super::gc_mut_ref_param_locals(
        &body,
        &llbc,
        tomb,
        &gc_struct_ids,
        false,
        &raw_alloc,
        None,
        Some(0),
    );
    let seeded_option = super::gc_mut_ref_option_param_locals(
        &body,
        &llbc,
        tomb,
        &gc_struct_ids,
        false,
        &raw_alloc,
        None,
        Some(0),
    );
    assert!(
        seeded.contains(&3),
        "tupled_args.0 of a Fn-family body must seed a cell local"
    );
    assert!(
        seeded_option.contains(&4),
        "tupled_args.1 of a Fn-family body must seed an Option-cell local"
    );

    let dont_look_inside = std::collections::HashSet::new();
    let accum = super::AccumulatorFacts::build(&llbc, &body);
    let program_oopspec = std::collections::HashSet::new();
    let mut lowering = super::Lowering::new_with_program_oopspec(
        &llbc,
        "fixture::call_once".into(),
        &body,
        crate::HostStaticAddrs::default(),
        &[],
        None,
        Some(0),
        &dont_look_inside,
        crate::front::mir::empty_hint_set(),
        tomb,
        &gc_struct_ids,
        super::no_immutable_fields(),
        &raw_alloc,
        &accum,
        &super::RootStackAnalyzer::new(&llbc, &super::RootStackState::new(&llbc)),
        false,
        false,
        &program_oopspec,
        None,
        None,
        crate::front::repr_binding::BindingKey::all_one(),
        None,
    )
    .unwrap();
    assert_eq!(lowering.closure_args_tuple_param, Some(2));

    let err_dest: Place =
        serde_json::from_value(serde_json::json!({"kind": {"Local": 3}, "ty": mut_ref})).unwrap();
    let payload_rv: Rvalue = serde_json::from_value(serde_json::json!({
        "Use": [{"Read": cell_item}, "No"]
    }))
    .unwrap();
    lowering
        .lower_assign(0, err_dest, payload_rv)
        .expect("Fn-family tupled_args.0 cell must lower");
    assert!(
        lowering.gc_mut_ref_params.contains(&3),
        "a validated closure Args field must join gc_mut_ref_params"
    );

    let opt_dest: Place =
        serde_json::from_value(serde_json::json!({"kind": {"Local": 4}, "ty": option_ty})).unwrap();
    let item_rv: Rvalue = serde_json::from_value(serde_json::json!({
        "Use": [{"Read": option_item}, "No"]
    }))
    .unwrap();
    lowering
        .lower_assign(0, opt_dest, item_rv)
        .expect("Fn-family tupled_args.1 Option-cell must lower");
    assert!(
        lowering.gc_mut_ref_option_params.contains(&4),
        "a validated closure Args Option field must join gc_mut_ref_option_params"
    );
}

/// A residual callee is not given a cell signature (the native ABI takes
/// the address of the word). That includes `dont_look_inside` and a
/// bodyless declaration from this artefact. A loaded sibling's Opaque
/// import is regular and still wraps so `FunctionDesc.pycall` sees the
/// cell (`expand_pop_roots`). A traced callee does the same.
#[test]
fn mut_ref_cell_signature_skips_a_residual_callee() {
    let span = serde_json::json!({"data": {
        "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
    }});
    let mut_ref = serde_json::json!({
        "Ref": ["Erased", {"RawPtr": [{"Adt": {"id": 7}}, "Mut"]}, "Mut"]
    });
    let item = |leaf: &str| {
        serde_json::json!({
            "name": [
                {"Ident": ["fixture", 0]},
                {"Ident": [leaf, 0]}
            ],
            "span": span.clone(),
            "source_text": null,
            "attr_info": {
                "attributes": [],
                "inline": null,
                "rename": null,
                "public": true
            },
            "is_local": true
        })
    };
    let signature = serde_json::json!({
        "is_unsafe": false,
        "inputs": [mut_ref],
        "output": {"Tuple": []}
    });
    let body = serde_json::json!({
        "Unstructured": {
            "locals": {"arg_count": 0, "locals": []},
            "body": [],
            "span": span.clone()
        }
    });
    let decl = |id: u64, leaf: &str, body: serde_json::Value| {
        serde_json::json!({
            "def_id": id,
            "item_meta": item(leaf),
            "signature": signature.clone(),
            "body": body
        })
    };
    let file = serde_json::json!({
        "charon_version": "0.1.201",
        "has_errors": false,
        "translated": {
            "crate_name": "fixture",
            "type_decls": [],
            "fun_decls": [
                decl(0, "traced", body.clone()),
                decl(1, "opaque", serde_json::Value::Null.into()),
                decl(2, "marked", body)
            ],
            "global_decls": [],
            "trait_decls": [],
            "trait_impls": []
        }
    });
    let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture parses");
    let mut dont_look_inside = std::collections::HashSet::new();
    dont_look_inside.insert("marked".to_string());
    assert!(!super::fun_decl_is_residual(
        &llbc,
        llbc.fn_by_id(0).unwrap(),
        &dont_look_inside,
        None,
    ));
    assert!(super::fun_decl_is_residual(
        &llbc,
        llbc.fn_by_id(1).unwrap(),
        &dont_look_inside,
        None,
    ));
    assert!(super::fun_decl_is_residual(
        &llbc,
        llbc.fn_by_id(2).unwrap(),
        &dont_look_inside,
        None,
    ));

    let subject: super::Unstructured = serde_json::from_value(serde_json::json!({
        "locals": {"arg_count": 0, "locals": []},
        "body": [],
        "span": span
    }))
    .unwrap();
    let accum = super::AccumulatorFacts::build(&llbc, &subject);
    let tombstoned_leaves = std::collections::HashSet::new();
    let gc_struct_ids = std::collections::HashSet::new();
    let lowering = super::Lowering::new(
        &llbc,
        "fixture::holder".into(),
        &subject,
        crate::HostStaticAddrs::default(),
        &[],
        None,
        &dont_look_inside,
        crate::front::mir::empty_hint_set(),
        &tombstoned_leaves,
        &gc_struct_ids,
        super::no_immutable_fields(),
        &std::collections::HashSet::<String>::new(),
        &accum,
        &super::RootStackAnalyzer::new(&llbc, &super::RootStackState::new(&llbc)),
        false,
        false,
    )
    .unwrap();
    let call = |id: u64| {
        serde_json::from_value::<super::CallFunc>(serde_json::json!({
            "Regular": {
                "kind": {"Fun": id},
                "generics": {
                    "regions": [],
                    "types": [],
                    "const_generics": [],
                    "trait_refs": []
                }
            }
        }))
        .unwrap()
    };
    let traced = lowering
        .gc_mut_ref_signature(&call(0), &[])
        .expect("a traced &mut GC pointer is a cell");
    assert_eq!(traced.0, Some(0));
    assert!(traced.1[0].1.starts_with("MutRef<"));
    assert!(lowering.gc_mut_ref_signature(&call(1), &[]).is_none());
    assert!(lowering.gc_mut_ref_signature(&call(2), &[]).is_none());
}

/// A `dont_look_inside` residual whose parameter is `*mut GCREF` wraps
/// that extra-root slot as a MutRef cell. `collect_and_reserve` traces
/// `*root`.
#[test]
fn dont_look_inside_gcref_slot_wraps_as_mut_ref_cell() {
    let span = serde_json::json!({"data": {
        "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
    }});
    let empty_g = serde_json::json!({
        "regions": [], "types": [], "const_generics": [], "trait_refs": []
    });
    let gcrefopaque = serde_json::json!({
        "Adt": {"id": 0, "builtin": null, "generics": empty_g.clone()}
    });
    let gcref_alias = serde_json::json!({
        "Adt": {"id": 1, "builtin": null, "generics": empty_g.clone()}
    });
    let gcref_slot = serde_json::json!({"RawPtr": [gcref_alias.clone(), "Mut"]});
    let item = |path: &[&str]| {
        serde_json::json!({
            "name": path.iter().map(|seg| serde_json::json!({"Ident": [seg, 0]})).collect::<Vec<_>>(),
            "span": span.clone(),
            "source_text": null,
            "attr_info": {
                "attributes": [],
                "inline": null,
                "rename": null,
                "public": true
            },
            "is_local": true
        })
    };
    let file = serde_json::json!({
        "charon_version": "0.1.201",
        "has_errors": false,
        "translated": {
            "crate_name": "fixture",
            "type_decls": [
                {
                    "def_id": 0,
                    "item_meta": item(&["majit_gc", "header", "GCREFOpaque"]),
                    "kind": "Opaque",
                    "layout": [],
                    "generics": empty_g.clone()
                },
                {
                    "def_id": 1,
                    "item_meta": item(&["majit_gc", "header", "GCREF"]),
                    "kind": {"Alias": {"aliased_ty": {"RawPtr": [gcrefopaque.clone(), "Mut"]}}},
                    "layout": [],
                    "generics": empty_g.clone()
                }
            ],
            "fun_decls": [{
                "def_id": 0,
                "item_meta": item(&["gc_hook", "residual_gcref_slot"]),
                "signature": {
                    "is_unsafe": true,
                    "inputs": [gcref_slot],
                    "output": gcref_alias
                },
                "body": {"Unstructured": {
                    "locals": {"arg_count": 0, "locals": []},
                    "body": [],
                    "span": span.clone()
                }}
            }],
            "global_decls": [],
            "trait_decls": [],
            "trait_impls": []
        }
    });
    let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture parses");
    let mut dont_look_inside = std::collections::HashSet::new();
    dont_look_inside.insert("residual_gcref_slot".to_string());
    let specialize_memo = std::collections::HashSet::new();
    let subject: super::Unstructured = serde_json::from_value(serde_json::json!({
        "span": span,
        "locals": {"arg_count": 0, "locals": []},
        "body": [],
    }))
    .unwrap();
    let accum = super::AccumulatorFacts::build(&llbc, &subject);
    let tombstoned_leaves = std::collections::HashSet::new();
    let gc_struct_ids = std::collections::HashSet::new();
    let lowering = super::Lowering::new(
        &llbc,
        "fixture::holder".into(),
        &subject,
        crate::HostStaticAddrs::default(),
        &[],
        None,
        &dont_look_inside,
        &specialize_memo,
        &tombstoned_leaves,
        &gc_struct_ids,
        super::no_immutable_fields(),
        &std::collections::HashSet::<String>::new(),
        &accum,
        &super::RootStackAnalyzer::new(&llbc, &super::RootStackState::new(&llbc)),
        false,
        false,
    )
    .unwrap();
    let call = serde_json::from_value::<super::CallFunc>(serde_json::json!({
        "Regular": {
            "kind": {"Fun": 0},
            "generics": {
                "regions": [],
                "types": [],
                "const_generics": [],
                "trait_refs": []
            }
        }
    }))
    .unwrap();
    let sig = lowering
        .gc_mut_ref_signature(&call, &[])
        .expect("dont_look_inside *mut GCREF is a MutRef cell");
    assert_eq!(sig.0, Some(0));
    assert_eq!(sig.1.len(), 1);
    assert_eq!(sig.1[0].0, 0);
    assert!(
        sig.1[0].1.starts_with("MutRef<"),
        "extra-root cell name, got {}",
        sig.1[0].1
    );
}

/// `Arguments::new` holds `Option<Vec<PyObjectRef>>`. A `Vec` of one-word
/// items is the address of its raw header, never null, so that `Option`
/// keeps its enum tag instead of a null test, and no ref-kinded null
/// `Vec` joins the int-kinded header. Loads the interpreter LLBC, so
/// ignored by default.
#[test]
#[ignore]
fn option_of_one_word_item_vec_keeps_the_enum_tag() {
    use crate::model::OpKind;
    let path = crate::runtime_names::artifacts::INTERPRETER_ULLBC;
    let llbc = crate::test_support::load_ullbc(path);
    crate::test_support::with_lowering(llbc, |context| {
        let fd = llbc
            .iter_local_fns()
            .find(|fd| {
                fd.item_meta.name_path_str() == "pyre_interpreter::argument::<Impl>::new"
                    && fd.signature.inputs.len() == 7
            })
            .expect("Arguments::new");
        let graph = super::lower_fun_decl(context, fd).expect("lower Arguments::new");
        let ops = || graph.blocks.iter().flat_map(|b| b.operations.iter());
        assert!(
            !ops().any(|op| matches!(&op.kind,
                    OpKind::Call { result_ty: ValueType::Ref(Some(root)), .. }
                        if root.starts_with("Vec<"))),
            "no null `Vec` pointer is cast for the Option<Vec<PyObjectRef>> test"
        );
        assert!(
            ops().any(|op| matches!(&op.kind,
                    OpKind::Call { target: CallTarget::FunctionPath { segments, .. }, .. }
                        if segments.last().is_some_and(|s| s == "ll_vec_length_r"))),
            "the keyword-name count reads the header through ll_vec_length_r"
        );
    });
}

#[test]
fn struct_ptr_write_copies_inlined_struct_field_leaves() {
    use crate::model::{CallTarget, OpKind};
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../target/llbc/pyre-interpreter.ullbc"
    );
    let llbc = crate::test_support::load_ullbc(path);
    let fd = llbc
        .iter_local_fns()
        .find(|fd| {
            fd.item_meta
                .source_text
                .as_deref()
                .is_some_and(|text| text.starts_with("fn new_placed(mut frame: PyFrame"))
        })
        .expect("FrameBox::new_placed");
    crate::test_support::with_lowering(llbc, |context| {
        let graph = super::lower_fun_decl(context, fd).expect("lower FrameBox::new_placed");
        assert!(
            !graph.blocks.iter().flat_map(|b| &b.operations).any(|op| {
                matches!(
                    &op.kind,
                    OpKind::Call {
                        target: CallTarget::FunctionPath { segments, .. },
                        ..
                    } if segments.iter().map(String::as_str).eq(["core", "ptr", "write"])
                )
            }),
            "FrameBox::new_placed still has core::ptr::write"
        );
        assert!(
            !graph.blocks.iter().flat_map(|b| &b.operations).any(|op| {
                matches!(
                    &op.kind,
                    OpKind::FieldWrite { field, .. } if field.name == "ob_header"
                )
            }),
            "FrameBox::new_placed must not store the inlined ob_header as one word"
        );
        let header_leaves: Vec<_> = graph
            .blocks
            .iter()
            .flat_map(|b| &b.operations)
            .filter_map(|op| match &op.kind {
                OpKind::FieldWrite { field, .. }
                    if matches!(field.name.as_str(), "ob_type" | "w_class")
                        && field
                            .owner_root
                            .as_deref()
                            .is_some_and(|owner| owner.ends_with("PyObject")) =>
                {
                    Some(field.name.as_str())
                }
                _ => None,
            })
            .collect();
        // The `ob_type` leaf copy is a class-word read feeding only a
        // `typeptr` store, which `prune_dead_boxing_remnants` sweeps
        // (`jtransform.py rewrite_op_setfield` `is_typeptr_getset`).
        assert!(
            header_leaves.contains(&"w_class") && !header_leaves.contains(&"ob_type"),
            "offset-0 header is the `super` chain: inner PyObject descriptors, got {header_leaves:?}"
        );
    });
}

/// Charon keeps a scope-end `Drop` of a by-value frame local after the
/// return-place `Move`. `rustc_mir_transform::elaborate_drops` removes
/// open drops of a definitely-uninitialised place; elaboration turns
/// those terminators into `Goto` so lowering does not emit the
/// destructor on the Ok path.
#[test]
fn finish_for_call_moved_out_frame_drop_is_elided() {
    use crate::model::{CallTarget, OpKind};
    let path = crate::runtime_names::artifacts::INTERPRETER_ULLBC;
    let llbc = crate::test_support::load_ullbc(path);
    let fd = llbc
        .iter_local_fns()
        .find(|fd| {
            fd.item_meta
                .name_path()
                .ends_with("finish_for_call_with_globals_obj")
        })
        .expect("finish_for_call_with_globals_obj");
    crate::test_support::with_lowering(llbc, |context| {
        let graph =
            super::lower_fun_decl(context, fd).expect("lower finish_for_call_with_globals_obj");
        let frame_drops: Vec<_> = graph
            .blocks
            .iter()
            .flat_map(|block| &block.operations)
            .filter_map(|op| match &op.kind {
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                } => {
                    let leaf = segments.last().map(String::as_str);
                    let is_drop = leaf == Some("drop") || leaf == Some("drop_in_place");
                    (is_drop && segments.iter().any(|segment| segment == "PyFrame"))
                        .then(|| segments.join("::"))
                }
                OpKind::Call {
                    target:
                        CallTarget::Method {
                            name,
                            receiver_root,
                            ..
                        },
                    ..
                } => {
                    let is_drop = name == "drop" || name == "drop_in_place";
                    (is_drop
                        && receiver_root
                            .as_deref()
                            .is_some_and(|root| root.ends_with("PyFrame")))
                    .then(|| format!("{receiver_root:?}::{name}"))
                }
                _ => None,
            })
            .collect();
        assert!(
            frame_drops.is_empty(),
            "moved-out frame Drop on the Ok path must not emit destructor glue, got {frame_drops:?}"
        );
    });
}

#[test]
fn traceback_struct_ptr_write_copies_inlined_struct_field_leaves() {
    use crate::model::{CallTarget, OpKind};
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../target/llbc/pyre-interpreter.ullbc"
    );
    let llbc = crate::test_support::load_ullbc(path);
    let fd = llbc
        .iter_local_fns()
        .find(|fd| fd.item_meta.name_path() == "pyre_interpreter::pytraceback::w_pytraceback_new")
        .expect("w_pytraceback_new");
    crate::test_support::with_lowering(llbc, |context| {
        let graph = super::lower_fun_decl(context, fd).expect("lower w_pytraceback_new");
        assert!(
            !graph.blocks.iter().flat_map(|b| &b.operations).any(|op| {
                matches!(
                    &op.kind,
                    OpKind::Call {
                        target: CallTarget::FunctionPath { segments, .. },
                        ..
                    } if segments.iter().map(String::as_str).eq(["core", "ptr", "write"])
                )
            }),
            "w_pytraceback_new still has core::ptr::write"
        );
        // The jitted arm's malloc-arg store is the boxing-fusion input (`model.rs` `fuse_boxing_alloc`).
        let malloc_args = crate::model::typed_malloc_arg_vars(&graph);
        assert!(
            !graph.blocks.iter().flat_map(|b| &b.operations).any(|op| {
                matches!(
                    &op.kind,
                    OpKind::FieldWrite { base, field, .. }
                        if field.name == "ob_header" && !malloc_args.contains(&base.id())
                )
            }),
            "w_pytraceback_new must not store the inlined ob_header as one word"
        );
        let header_leaves: Vec<_> = graph
            .blocks
            .iter()
            .flat_map(|b| &b.operations)
            .filter_map(|op| match &op.kind {
                OpKind::FieldWrite { field, .. }
                    if matches!(field.name.as_str(), "ob_type" | "w_class")
                        && field
                            .owner_root
                            .as_deref()
                            .is_some_and(|owner| owner.ends_with("PyObject")) =>
                {
                    Some(field.name.as_str())
                }
                _ => None,
            })
            .collect();
        // The `ob_type` leaf copy is a class-word read feeding only a
        // `typeptr` store, which `prune_dead_boxing_remnants` sweeps
        // (`jtransform.py rewrite_op_setfield` `is_typeptr_getset`).
        assert!(
            header_leaves.contains(&"w_class") && !header_leaves.contains(&"ob_type"),
            "offset-0 header is the `super` chain: inner PyObject descriptors, got {header_leaves:?}"
        );
    });
}

#[test]
fn snapshot_frame_ctor_stores_inlined_header_as_leaves() {
    use crate::model::OpKind;
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../target/llbc/pyre-interpreter.ullbc"
    );
    let llbc = crate::test_support::load_ullbc(path);
    let fd = llbc
        .iter_local_fns()
        .find(|fd| {
            fd.item_meta
                .source_text
                .as_deref()
                .is_some_and(|text| text.starts_with("fn build_snapshot_frame("))
        })
        .expect("build_snapshot_frame");
    crate::test_support::with_lowering(llbc, |context| {
        let graph = super::lower_fun_decl(context, fd).expect("lower build_snapshot_frame");
        assert!(
            !graph.blocks.iter().flat_map(|b| &b.operations).any(|op| {
                matches!(
                    &op.kind,
                    OpKind::FieldWrite { field, .. } if field.name == "ob_header"
                )
            }),
            "PyFrame ctor must not store the inlined header as one word"
        );
        let header_leaves: Vec<_> = graph
            .blocks
            .iter()
            .flat_map(|b| &b.operations)
            .filter_map(|op| match &op.kind {
                OpKind::FieldWrite { field, .. }
                    if matches!(field.name.as_str(), "ob_type" | "w_class")
                        && field
                            .owner_root
                            .as_deref()
                            .is_some_and(|owner| owner.ends_with("PyObject")) =>
                {
                    Some(field.name.as_str())
                }
                _ => None,
            })
            .collect();
        // The `ob_type` leaf copy is a class-word read feeding only a
        // `typeptr` store, which `prune_dead_boxing_remnants` sweeps
        // (`jtransform.py rewrite_op_setfield` `is_typeptr_getset`).
        assert!(
            header_leaves.contains(&"w_class") && !header_leaves.contains(&"ob_type"),
            "offset-0 header is the `super` chain: inner PyObject descriptors, got {header_leaves:?}"
        );
    });
}

/// Native constant slice bounds must retain their actual rtyper provenance
/// when simplification removes a forwarding block input.
#[test]
#[ignore]
fn slice_get_rangefrom_preserves_constant_bound_rtype() {
    use crate::translator::rtyper::call_registry::CallRegistry;
    use crate::translator::rtyper::cutover::{DualGateOutcome, dual_gate_check_with_registry};
    let llbc = crate::test_support::load_ullbc(crate::runtime_names::artifacts::MODULE_ULLBC);
    let graph = crate::test_support::lower_function(
        llbc,
        "pyre_module::module::unicodedata::interp_ucd::ucd_method_args",
    )
    .expect("lower actual RangeFrom get caller");
    let program = crate::test_support::build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
        &[llbc],
        crate::HostStaticAddrs::default(),
        &[],
        &["ucd_method_args"],
    )
    .expect("derive actual native registry metadata");
    let bk = std::rc::Rc::new(crate::annotator::bookkeeper::Bookkeeper::new());
    bk.set_struct_fields(std::rc::Rc::new(program.struct_fields));
    bk.set_enum_variant_by_discriminant(std::rc::Rc::new(program.enum_variant_by_discriminant));
    let registry = CallRegistry::new(bk);
    let result = dual_gate_check_with_registry(
        &graph,
        &registry,
        &crate::codewriter::call::GraphStore::default(),
    )
    .expect("dual gate must not error");
    let DualGateOutcome::Match { real_constants, .. } = result else {
        panic!("{result:?}");
    };
    let bound = graph
        .blocks
        .iter()
        .flat_map(|b| &b.operations)
        .find_map(|op| match &op.kind {
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                args,
                ..
            } if segments == &["__getslice_rangefrom"] => Some(args[1].clone()),
            _ => None,
        })
        .expect("actual live slice bound");
    use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
    assert_eq!(real_constants.get(&bound), Some(&LowLevelType::Unsigned));
    bound.set_concretetype(None);
    crate::codewriter::type_state::apply_from_flowspace_constants(&real_constants);
    assert_eq!(bound.concretetype(), Some(LowLevelType::Unsigned));
}

/// `bytearrayobject.py` `descr_repr` appends three values for a non-printable
/// byte — `'\\x'` and the two nibble characters.  The expansion consumed
/// the template's `\x` piece as a match condition only, so a JIT-compiled
/// repr rendered `bytearray(b'ff')` where CPython renders
/// `bytearray(b'\xff')`.  Assert the literal is emitted and folded first.
#[test]
fn lower_hex_byte_02_expansion_emits_the_backslash_x_literal() {
    use crate::model::{CallTarget, ConcreteType, FunctionGraph, OpKind};
    let mut graph = FunctionGraph::new("t");
    let value = graph.alloc_value_var_with_type(ConcreteType::Unknown);
    let result = graph.alloc_value_var_with_type(ConcreteType::Unknown);
    let pieces = vec!["\\x".to_string(), String::new()];
    let ops = super::emit_lower_hex_byte_02_ops(&mut graph, &pieces, &value, result.clone());

    let literal = ops
            .iter()
            .find(|op| {
                matches!(&op.kind, OpKind::Call { target: CallTarget::FunctionPath { segments, .. }, .. }
                    if segments.first().is_some_and(|s| s == "__str_const")
                        && segments.get(1).is_some_and(|s| s == "\\x"))
            })
            .expect("the template's leading `\\x` must be emitted, not only matched");
    let literal = literal.result.clone().expect("__str_const has a result");

    // `'\\x'` is upstream's FIRST buf.append, so it must be the left
    // operand of the first concat.
    let first_add = ops
        .iter()
        .find(|op| matches!(&op.kind, OpKind::BinOp { op, .. } if op == "add"))
        .expect("the parts fold through add");
    let OpKind::BinOp { lhs, .. } = &first_add.kind else {
        unreachable!("matched an add above")
    };
    assert_eq!(lhs.id(), literal.id(), "`\\x` must be concatenated first");

    assert_eq!(
        ops.last().and_then(|op| op.result.clone()).map(|v| v.id()),
        Some(result.id()),
        "the final op must reuse the displaced format result var"
    );
}

fn melt_abort_fixture_input(
    graph: &mut FunctionGraph,
    block: crate::model::BlockId,
    name: &str,
) -> crate::flowspace::model::Variable {
    let var = graph
        .push_op_var(
            block,
            OpKind::Input {
                name: name.into(),
                ty: ValueType::Ref(Some("Obj".into())),
                class_root: None,
                param: None,
            },
            true,
        )
        .unwrap();
    graph.push_inputarg_var(block, var.clone());
    var
}

fn melt_abort_field_write(
    graph: &mut FunctionGraph,
    block: crate::model::BlockId,
    base: crate::flowspace::model::Variable,
    field: &str,
    value: crate::flowspace::model::Variable,
) {
    graph.push_op_var(
        block,
        OpKind::FieldWrite {
            base,
            field: FieldDescriptor::new(field, Some("Obj".into())),
            value: LinkArg::Value(value),
            ty: ValueType::Int,
        },
        false,
    );
}

fn melt_abort_format_of(
    graph: &mut FunctionGraph,
    block: crate::model::BlockId,
    x: crate::flowspace::model::Variable,
) {
    let arg = graph
        .push_op_var(
            block,
            OpKind::Call {
                target: CallTarget::function_path(["fmt", "rt", "Argument", "new_display"]),
                args: crate::model::call_args(vec![x]),
                result_ty: ValueType::Ref(Some("Argument".into())),
            },
            true,
        )
        .unwrap();
    let args = graph
        .push_op_var(
            block,
            OpKind::Call {
                target: CallTarget::function_path(["fmt", "Arguments", "new"]),
                args: crate::model::call_args(vec![arg]),
                result_ty: ValueType::Ref(Some("Arguments".into())),
            },
            true,
        )
        .unwrap();
    graph.push_op_var(
        block,
        OpKind::Call {
            target: CallTarget::function_path(["alloc", "fmt", "format"]),
            args: crate::model::call_args(vec![args]),
            result_ty: ValueType::Str,
        },
        true,
    );
}

fn melt_abort_field_names(graph: &FunctionGraph) -> Vec<String> {
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter_map(|op| match &op.kind {
            OpKind::FieldWrite { field, .. } => Some(field.name.clone()),
            _ => None,
        })
        .collect()
}

/// `input obj; obj.field = v; panic!("{}", x)` — the store is a heap
/// side effect (`transform_dead_op_vars` never removes `setfield`).
#[test]
fn melt_keeps_field_write_into_input_object() {
    let mut graph = FunctionGraph::new("melt_input_store");
    let entry = graph.startblock;
    let obj = melt_abort_fixture_input(&mut graph, entry, "obj");
    let x = melt_abort_fixture_input(&mut graph, entry, "x");
    let v = graph.push_op_var(entry, OpKind::ConstInt(7), true).unwrap();
    melt_abort_field_write(&mut graph, entry, obj, "field", v);
    melt_abort_format_of(&mut graph, entry, x);
    graph.set_raise_implicit(entry, "AssertionError");

    super::melt_abort_message_chain(&mut graph, entry);

    assert!(
        melt_abort_field_names(&graph).iter().any(|n| n == "field"),
        "store into an Input object must survive: {graph:#?}"
    );
    assert!(
        leftover_fmt_message_paths(&graph).is_empty(),
        "panic! format operands must still melt: leftover={:?} graph={graph:#?}",
        leftover_fmt_message_paths(&graph)
    );
}

/// `let inner = obj.inner; inner.f = v; panic!` — the base is a
/// FieldRead, not a fresh malloc, so the store stays.
#[test]
fn melt_keeps_field_write_through_field_read_base() {
    let mut graph = FunctionGraph::new("melt_field_read_store");
    let entry = graph.startblock;
    let obj = melt_abort_fixture_input(&mut graph, entry, "obj");
    let v = graph.push_op_var(entry, OpKind::ConstInt(1), true).unwrap();
    let inner = graph
        .push_op_var(
            entry,
            OpKind::FieldRead {
                base: obj,
                field: FieldDescriptor::new("inner", Some("Obj".into())),
                ty: ValueType::Ref(Some("Inner".into())),
                pure: true,
            },
            true,
        )
        .unwrap();
    melt_abort_field_write(&mut graph, entry, inner, "f", v);
    graph.set_raise_implicit(entry, "AssertionError");

    super::melt_abort_message_chain(&mut graph, entry);

    let ops: Vec<_> = graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .collect();
    assert!(
        ops.iter().any(|op| matches!(
            &op.kind,
            OpKind::FieldRead { field, .. } if field.name == "inner"
        )),
        "FieldRead that feeds a live store must survive: {graph:#?}"
    );
    assert!(
        melt_abort_field_names(&graph).iter().any(|n| n == "f"),
        "store through a FieldRead base must survive: {graph:#?}"
    );
}

/// Pieces array constructed in a predecessor region block, filled,
/// then fed only to `Arguments::new` on the abort — melted
/// (`remove_simple_mallocs` of a fresh aggregate).
#[test]
fn melt_drops_field_writes_into_fresh_pieces_array() {
    let mut graph = FunctionGraph::new("melt_pieces_array");
    let pred = graph.startblock;
    let abort = graph.create_block();
    let byte = graph
        .push_op_var(pred, OpKind::ConstInt(b'x' as i64), true)
        .unwrap();
    let pieces = graph
        .push_op_var(
            pred,
            OpKind::Call {
                target: CallTarget::synthetic_transparent_ctor("Array"),
                args: crate::model::call_args(vec![]),
                result_ty: ValueType::Ref(Some("Array".into())),
            },
            true,
        )
        .unwrap();
    graph.push_op_var(
        pred,
        OpKind::FieldWrite {
            base: pieces.clone(),
            field: FieldDescriptor::new("__pos_0", Some("Array".into())),
            value: LinkArg::Value(byte),
            ty: ValueType::Int,
        },
        false,
    );
    let pieces_in = graph.alloc_value_var();
    graph.push_inputarg_var(abort, pieces_in.clone());
    graph.set_goto(pred, abort, vec![pieces]);
    graph
        .push_op_var(
            abort,
            OpKind::Call {
                target: CallTarget::function_path(["fmt", "Arguments", "new"]),
                args: crate::model::call_args(vec![pieces_in]),
                result_ty: ValueType::Ref(Some("Arguments".into())),
            },
            true,
        )
        .unwrap();
    graph.set_raise_implicit(abort, "AssertionError");

    super::melt_abort_message_chain(&mut graph, abort);

    let leftover = leftover_fmt_message_paths(&graph);
    assert!(
        leftover.is_empty(),
        "Arguments::new of a dead pieces array must melt: leftover={leftover:?} graph={graph:#?}"
    );
    assert!(
        melt_abort_field_names(&graph).is_empty(),
        "stores into the fresh pieces array must melt: {graph:#?}"
    );
    let has_array_ctor = graph.blocks.iter().flat_map(|b| &b.operations).any(|op| {
        matches!(
            &op.kind,
            OpKind::Call {
                target: CallTarget::SyntheticTransparentCtor { name, .. },
                ..
            } if name == "Array"
        )
    });
    assert!(
        !has_array_ctor,
        "dead pieces Array ctor must melt: {graph:#?}"
    );
}

/// A user method named `kind_name` whose result is unused before a
/// panic is not a `CanRemoveBuiltins` extern; the call stays.
#[test]
fn melt_keeps_user_method_named_kind_name() {
    let mut graph = FunctionGraph::new("melt_kind_name_method");
    let entry = graph.startblock;
    let obj = melt_abort_fixture_input(&mut graph, entry, "obj");
    graph.push_op_var(
        entry,
        OpKind::Call {
            target: CallTarget::method("kind_name", Some("Obj".into())),
            args: crate::model::call_args(vec![obj]),
            result_ty: ValueType::Str,
        },
        true,
    );
    graph.set_raise_implicit(entry, "AssertionError");

    super::melt_abort_message_chain(&mut graph, entry);

    let has_kind_name = graph.blocks.iter().flat_map(|b| &b.operations).any(|op| {
        matches!(
            &op.kind,
            OpKind::Call {
                target: CallTarget::Method { name, .. },
                ..
            } if name == "kind_name"
        )
    });
    assert!(
        has_kind_name,
        "user method kind_name must survive: {graph:#?}"
    );
}

/// The exception carrier's cached object is PyPy's `W_Root` field. Its
/// registry spelling must retain `PyObjectRef`; erasing it to a generic
/// reference makes `InstanceRepr._setup_repr` choose the root object
/// pointer while field reads expect the concrete PyObject repr.
#[test]
#[ignore]
fn pyerror_exc_object_registry_retains_instance_ref() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../target/llbc/pyre-interpreter.ullbc"
    );
    let llbc = crate::test_support::load_ullbc(path);
    let (_, _, fields, _, _, _, _, _) = super::derive_program_metadata(
        llbc,
        &super::harvest_declared_gc_facts(llbc).gc_struct_ids(),
        super::no_immutable_fields(),
        &crate::front::llbc_hints::harvest_alloc_flavor_raw_from_llbcs(std::slice::from_ref(llbc)),
        &[],
    );
    let (owner, ty) = fields
        .fields
        .iter()
        .filter(|(owner, _)| owner.ends_with("PyError"))
        .find_map(|(owner, rows)| {
            rows.iter()
                .find(|row| row.name == "exc_object")
                .map(|row| (owner.as_str(), row.ty.as_str()))
        })
        .map(|(owner, ty)| (owner.to_string(), ty.to_string()))
        .expect("PyError.exc_object registry row");
    assert!(
        ty == "PyObjectRef"
            || ty.ends_with("::PyObjectRef")
            || ty.ends_with("pyobject::PyObject")
            || ty == "*mut PyObject",
        "{owner}.exc_object must retain its concrete object-pointer spelling, got {ty}"
    );
    let bk = std::rc::Rc::new(crate::annotator::bookkeeper::Bookkeeper::new());
    bk.set_struct_fields(std::rc::Rc::new(fields));
    let crate::annotator::model::SomeValue::Instance(projected) = bk.project_struct_field_type(&ty)
    else {
        panic!("{owner}.exc_object field must project to an instance annotation")
    };
    assert!(
        projected.classdef.is_some(),
        "{owner}.exc_object field must project to the concrete PyObject class"
    );
}

/// `mini_buffer_params` constructs `Option<(*mut u8, usize)>`.  The Rust
/// payload is inline, but the translator gives the internal aggregate one
/// GC-managed `Tuple<...>` class identity; the per-instantiation `Some`
/// row must therefore be seeded with that same identity before any shared
/// `InstanceRepr` can cache the variant layout.
#[test]
#[ignore]
fn mini_buffer_params_preregisters_tuple_payload_row() {
    use crate::annotator::model::SomeValue;
    use crate::model::{CallTarget, OpKind};
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../target/llbc/pyre-interpreter.ullbc"
    );
    let llbc = crate::test_support::load_ullbc(path);
    let program = crate::test_support::build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
        std::slice::from_ref(llbc),
        crate::HostStaticAddrs::default(),
        &["module::_cffi_backend::cbuffer"],
        &["mini_buffer_params", "call_once"],
    )
    .expect("build mini_buffer_params semantic program");
    assert!(
        program
            .functions
            .iter()
            .any(|function| function.name == "mini_buffer_params"),
        "mini_buffer_params semantic function"
    );
    let tuple_owner = program
        .functions
        .iter()
        .flat_map(|function| &function.graph().blocks)
        .flat_map(|block| &block.operations)
        .find_map(|op| match &op.kind {
            OpKind::Call {
                target: CallTarget::SyntheticTransparentCtor { name, .. },
                ..
            } if name == "Tuple<*mut u8,usize>" => Some(name.clone()),
            _ => None,
        })
        .expect("concrete tuple aggregate class");

    let (variant_owner, rows) = program
        .struct_fields
        .fields
        .iter()
        .find(|(owner, _)| owner.ends_with("Option<(*mut u8,usize)>::Some"))
        .expect("concrete Option<tuple>::Some registry row");
    assert_eq!(
        rows,
        &vec![("__pos_0".to_string(), "(*mut u8,usize)".to_string())],
        "the concrete tuple payload must not fall back to the ??T template"
    );
    let variant_owner = variant_owner.clone();

    let bk = std::rc::Rc::new(crate::annotator::bookkeeper::Bookkeeper::new());
    bk.set_struct_fields(std::rc::Rc::new(program.struct_fields));
    bk.set_enum_variant_by_discriminant(std::rc::Rc::new(program.enum_variant_by_discriminant));
    for root in bk.struct_root_names() {
        bk.getuniqueclassdef_for_struct_root(&root)
            .expect("project struct root");
    }
    bk.pre_register_enum_variant_classes();

    let enum_root = variant_owner
        .strip_suffix("::Some")
        .expect("Some-qualified owner");
    let variant = bk
        .getuniqueclassdef_for_enum_variant(enum_root, "Some")
        .expect("resolve pre-registered Some classdef");
    let variant = variant.borrow();
    let Some(SomeValue::Instance(payload)) = variant.attrs.get("__pos_0").map(|attr| &attr.s_value)
    else {
        panic!(
            "Some.__pos_0 must carry the concrete tuple class, got {:?}",
            variant.attrs.get("__pos_0").map(|attr| &attr.s_value)
        )
    };
    assert_eq!(
        payload
            .classdef
            .as_ref()
            .expect("tuple payload classdef")
            .borrow()
            .name,
        tuple_owner,
        "the pre-registered payload and constructor must share one class"
    );
    assert!(
        !variant.attrs["__pos_0"].readonly,
        "the constructor payload must be an instance field before repr setup"
    );
}

/// Niche `Option<*mut T>::ok_or_else` is a null test. `Some` is that
/// pointer — not `__discriminant` / `__pos_0` of the object.
#[test]
fn niche_option_ok_or_else_is_a_null_test() {
    let mut graph = FunctionGraph::new("test_niche_ok_or_else");
    let a = graph.startblock;
    let recv = graph.push_op_var(a, OpKind::ConstInt(0), true).unwrap();
    let env = graph.push_op_var(a, OpKind::ConstInt(7), true).unwrap();
    let result = graph
        .push_op_var(
            a,
            OpKind::Call {
                target: CallTarget::method("ok_or_else", Some("Option".into())),
                args: crate::model::call_args(vec![recv, env]),
                result_ty: ValueType::Ref(None),
            },
            true,
        )
        .unwrap();
    let (b, _) = graph.create_block_with_arg_vars(1);
    graph.set_return(b, None);
    graph.set_goto(a, b, vec![result.clone()]);
    let mut site = option_ok_or_else_site(result);
    site.recv_niche = true;
    site.niche_null_cast = Some(("pyobject::PyObject".into(), ValueType::Ref(None)));
    let rewritten = super::rewire_disc_combinator_sites(
        &mut graph,
        &[site],
        crate::ErrorCarrierSpec::default(),
    );
    assert_eq!(rewritten, 1);
    assert_eq!(count_method_calls(&graph, "ok_or_else"), 0);
    assert_eq!(count_method_calls(&graph, "call_once"), 1);
    let mut saw_disc = false;
    let mut saw_pos0_on_option = false;
    let mut saw_is = false;
    for block in &graph.blocks {
        for op in &block.operations {
            match &op.kind {
                OpKind::FieldRead { field, .. } if field.name == "__discriminant" => {
                    saw_disc = true;
                }
                OpKind::FieldRead { field, .. }
                    if field.name == "__pos_0"
                        && field.owner_root.as_deref() == Some("core::option::Option::Some") =>
                {
                    saw_pos0_on_option = true;
                }
                OpKind::BinOp { op, .. } if op == "is_" => saw_is = true,
                _ => {}
            }
        }
    }
    assert!(!saw_disc, "niche ok_or_else read __discriminant");
    assert!(
        !saw_pos0_on_option,
        "niche ok_or_else read Option Some.__pos_0"
    );
    assert!(saw_is, "niche ok_or_else did not null-test the pointer");
}

#[test]
fn option_ok_or_else_fn_item_calls_the_named_function() {
    let mut graph = FunctionGraph::new("test_ok_or_else_fn_item");
    let a = graph.startblock;
    let recv = graph.push_op_var(a, OpKind::ConstInt(0), true).unwrap();
    let f = graph.push_op_var(a, OpKind::ConstInt(1), true).unwrap();
    let result = graph
        .push_op_var(
            a,
            OpKind::Call {
                target: CallTarget::method("ok_or_else", Some("Option".into())),
                args: crate::model::call_args(vec![recv, f]),
                result_ty: ValueType::Ref(None),
            },
            true,
        )
        .unwrap();
    let (b, _) = graph.create_block_with_arg_vars(1);
    graph.set_return(b, None);
    graph.set_goto(a, b, vec![result.clone()]);
    let mut site = option_ok_or_else_site(result);
    site.call_once_owner = String::new();
    site.fn_item_segments = Some(
        ["pyre_interpreter", "builtins", "reservation_failed"]
            .map(str::to_string)
            .to_vec(),
    );
    let rewritten = super::rewire_disc_combinator_sites(
        &mut graph,
        &[site],
        crate::ErrorCarrierSpec::default(),
    );
    assert_eq!(rewritten, 1);
    assert_eq!(count_method_calls(&graph, "ok_or_else"), 0);
    assert_eq!(count_method_calls(&graph, "call_once"), 0);
    let fn_calls = graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter(|op| {
            matches!(
                &op.kind,
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                } if segments.last().map(String::as_str) == Some("reservation_failed")
            )
        })
        .count();
    assert_eq!(fn_calls, 1);
}

fn some_ctor_site(result: Variable) -> super::DiscCombinatorSite {
    let mut site = disc_site(super::DiscCombinator::ResultMap, result);
    site.call_once_owner = String::new();
    site.fn_item_segments = Some(
        ["core", "option", "Option", "Some"]
            .map(str::to_string)
            .to_vec(),
    );
    site.fn_item_ctor = Some(some_ctor_shape());
    site.call_result_ty = ValueType::Ref(None);
    site.result_payload0_ty = ValueType::Ref(None);
    site
}

#[test]
fn result_map_of_a_constructor_builds_the_variant() {
    // `r.map(Some)`: the `Ok` arm builds `Some(x)` the way the
    // `Rvalue::Aggregate` for `Some(x)` does, with no call of the
    // constructor and no `call_once`.
    let mut graph = FunctionGraph::new("test_result_map_some");
    let a = graph.startblock;
    let recv = graph.push_op_var(a, OpKind::ConstInt(0), true).unwrap();
    let some = push_fn_const(&mut graph, a, &["core", "option", "Option", "Some"]);
    let result = graph
        .push_op_var(
            a,
            OpKind::Call {
                target: CallTarget::method("map", Some("Result".into())),
                args: crate::model::call_args(vec![recv, some]),
                result_ty: ValueType::Ref(None),
            },
            true,
        )
        .unwrap();
    let (b, _) = graph.create_block_with_arg_vars(1);
    graph.set_return(b, None);
    graph.set_goto(a, b, vec![result.clone()]);
    let rewritten = super::rewire_disc_combinator_sites(
        &mut graph,
        &[some_ctor_site(result)],
        crate::ErrorCarrierSpec::default(),
    );
    assert_eq!(rewritten, 1);
    assert_eq!(count_method_calls(&graph, "map"), 0);
    assert_eq!(count_method_calls(&graph, "call_once"), 0);
    assert_eq!(some_ctor_ops(&graph), (1, 0));
    let payload_owner_writes = graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter(|op| {
            matches!(&op.kind, OpKind::FieldWrite { field, .. }
                    if field.name == "__pos_0"
                        && field.owner_root.as_deref() == Some("option::Option<i64>::Some"))
        })
        .count();
    assert_eq!(payload_owner_writes, 1);
    // The function-item define is no longer read; the dead-op sweep
    // drops it like the constant it stands for.
    crate::model::prune_dead_phis(&mut graph);
    assert!(
        !graph
            .blocks
            .iter()
            .flat_map(|block| &block.operations)
            .any(|op| {
                matches!(&op.kind, OpKind::Call { target, .. }
                if crate::model::fn_const_segments(target).is_some())
            })
    );
}

#[test]
fn result_and_then_of_a_constructor_builds_the_variant() {
    // `r.and_then(Ok)`: the `Ok` arm builds `Ok(x)` as the aggregate
    // does.
    let mut graph = FunctionGraph::new("test_result_and_then_ok");
    let a = graph.startblock;
    let recv = graph.push_op_var(a, OpKind::ConstInt(0), true).unwrap();
    let ok = push_fn_const(&mut graph, a, &["core", "result", "Result", "Ok"]);
    let result = graph
        .push_op_var(
            a,
            OpKind::Call {
                target: CallTarget::method("and_then", Some("Result".into())),
                args: crate::model::call_args(vec![recv, ok]),
                result_ty: ValueType::Ref(None),
            },
            true,
        )
        .unwrap();
    let (b, _) = graph.create_block_with_arg_vars(1);
    graph.set_return(b, None);
    graph.set_goto(a, b, vec![result.clone()]);
    let mut site = disc_site(super::DiscCombinator::ResultAndThen, result);
    site.call_once_owner = String::new();
    site.fn_item_segments = Some(
        ["core", "result", "Result", "Ok"]
            .map(str::to_string)
            .to_vec(),
    );
    site.fn_item_ctor = Some(ok_ctor_shape());
    site.call_result_ty = ValueType::Ref(None);
    let rewritten = super::rewire_disc_combinator_sites(
        &mut graph,
        &[site],
        crate::ErrorCarrierSpec::default(),
    );
    assert_eq!(rewritten, 1);
    assert_eq!(count_method_calls(&graph, "and_then"), 0);
    assert_eq!(count_method_calls(&graph, "call_once"), 0);
    let built = graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter(|op| {
            matches!(&op.kind, OpKind::Call {
                    target: CallTarget::SyntheticTransparentCtor { name, variant_tag: Some(0), .. },
                    ..
                } if name == "Ok")
        })
        .count();
    assert_eq!(built, 1);
}

/// `od_malloc_i64_entries` returns `*mut GcEntries<i64, *mut PyObject>`
/// and a generic `Entry` local must not publish a type-variable row.
/// The bare `Entry` leaf keeps its type-variable `key`.
/// `interiorfielddescrof` does an exact `fields.get` of the ARRAY
/// element's class root, so the harvest registers the fully-qualified
/// path, the crate-stripped class root (`adt_node_class_root_with`),
/// and the leaf — one DICTENTRYARRAY per `get_ll_dict` instantiation.
#[test]
fn concrete_i64_entry_rows_publish_one_qualified_spelling() {
    let obj_ty = 0u64;
    let entry = 1u64;
    let gc_entries = 2u64;
    let i64_ty = interior_i64();
    let bool_ty = interior_bool();
    let u64_ty = serde_json::json!({"Scalar": {"Integer": {"Unsigned": "U64"}}});
    let typevar = |index: u64| serde_json::json!({"TypeVar": {"Bound": [0, index]}});
    let adt = |id: u64, types: Vec<serde_json::Value>| {
        serde_json::json!({
            "Adt": {
                "id": id,
                "generics": {
                    "regions": [],
                    "types": types,
                    "const_generics": [],
                    "trait_refs": []
                }
            }
        })
    };
    let field = |name: &str, ty: serde_json::Value| serde_json::json!({"name": name, "ty": ty, "attr_info": null});
    let struct_decl = |def_id: u64, path: &[&str], fields: Vec<serde_json::Value>| {
        serde_json::json!({
            "def_id": def_id,
            "item_meta": interior_meta(path, true),
            "kind": {"Struct": fields}
        })
    };
    let obj_ptr = interior_raw_mut(adt(obj_ty, vec![]));
    let concrete_gc = interior_raw_mut(adt(gc_entries, vec![i64_ty.clone(), obj_ptr.clone()]));
    let typevar_entry = interior_raw_mut(adt(entry, vec![typevar(0), typevar(1)]));
    let malloc = interior_opaque(
        10,
        &["pyre_object", "rordereddict", "od_malloc_i64_entries"],
        vec![interior_usize()],
        concrete_gc.clone(),
    );
    let generic = interior_caller(
        "generic_entry",
        0,
        vec![],
        bool_ty.clone(),
        vec![
            interior_local(0, None, &bool_ty),
            interior_local(1, Some("e"), &typevar_entry),
        ],
        vec![interior_bb(vec![], interior_return())],
    );
    let gctype_trait = serde_json::json!({
        "def_id": 0,
        "item_meta": interior_meta(&["majit_gc", "header", "GcType"], true)
    });
    let gctype_self = serde_json::json!({
        "Value": [gc_entries, {
            "Adt": {
                "id": gc_entries,
                "generics": {
                    "regions": [],
                    "types": [],
                    "const_generics": [],
                    "trait_refs": []
                }
            }
        }]
    });
    let gctype_impl = serde_json::json!({
        "impl_trait": {"id": 0, "generics": {"types": [gctype_self]}}
    });
    let llbc = llbc_with_types_and_traits(
        "pyre_object",
        vec![
            struct_decl(obj_ty, &["pyre_object", "pyobject", "PyObject"], vec![]),
            struct_decl(
                entry,
                &["pyre_object", "rordereddict_entries", "Entry"],
                vec![
                    field("key", typevar(0)),
                    field("f_valid", bool_ty.clone()),
                    field("value", typevar(1)),
                    field("f_hash", u64_ty),
                ],
            ),
            struct_decl(
                gc_entries,
                &["pyre_object", "rordereddict_entries", "GcEntries"],
                vec![
                    field("length", interior_usize()),
                    field(
                        "items",
                        serde_json::json!({
                            "Array": [
                                adt(entry, vec![i64_ty.clone(), obj_ptr.clone()]),
                                {"Value": {"Scalar": {"Unsigned": ["Usize", "0"]}}},
                                null
                            ]
                        }),
                    ),
                ],
            ),
        ],
        vec![malloc, generic],
        vec![gctype_trait],
        vec![gctype_impl],
    );
    use crate::model::ValueType;
    let gc = super::harvest_declared_gc_facts(&llbc).gc_struct_ids();
    let gc_ptr = serde_json::from_value::<super::TyRef>(serde_json::json!({
        "Value": [9100, concrete_gc.clone()]
    }))
    .expect("GcEntries ptr TyRef");
    assert!(
        !super::ty_is_raw_address(
            &gc_ptr,
            &llbc,
            &gc,
            &std::collections::HashSet::<String>::new()
        ),
        "*mut GcEntries is a GC ref"
    );
    assert!(
        matches!(
            super::tyref_to_value_type_with(
                &gc_ptr,
                &llbc,
                &std::collections::HashSet::new(),
                &gc,
                &std::collections::HashSet::<String>::new(),
                None
            ),
            ValueType::Ref(_)
        ),
        "*mut GcEntries lowers as Ref"
    );
    let state = super::CrateLoweringState::new(
        &llbc,
        &std::collections::HashSet::new(),
        std::collections::HashMap::new(),
        Default::default(),
        &gc,
        &std::collections::HashSet::new(),
        None,
        None,
        Default::default(),
        &[],
    );
    let program = state.finish(Vec::new());
    let qualified = "pyre_object::rordereddict_entries::Entry<i64,*mut PyObject>";
    assert_eq!(
        program.struct_fields.fields.get(qualified),
        Some(&vec![
            crate::front::semantic::FieldRow::named("key", "i64"),
            crate::front::semantic::FieldRow::named("f_valid", "bool"),
            crate::front::semantic::FieldRow::named("value", "*mut PyObject"),
            crate::front::semantic::FieldRow::named("f_hash", "u64"),
        ])
    );
    assert!(program.known_struct_names.contains(qualified));
    let bare_key = program
        .struct_fields
        .fields
        .get("Entry")
        .and_then(|rows| rows.iter().find(|row| row.name == "key"))
        .map(|row| row.ty.as_str());
    assert_eq!(bare_key, Some("??TypeVar#0"));
    let mut published: Vec<_> = program
        .struct_fields
        .fields
        .keys()
        .filter(|key| {
            key.split('<')
                .next()
                .and_then(|base| base.rsplit("::").next())
                == Some("Entry")
                && key.contains("i64")
                && key.contains("PyObject")
        })
        .cloned()
        .collect();
    published.sort();
    let intern = "rordereddict_entries::Entry<i64,*mut PyObject>";
    assert_eq!(published, vec![qualified.to_string(), intern.to_string()]);
    assert!(
        program
            .struct_fields
            .fields
            .keys()
            .all(|key| !key.contains("??"))
    );
}

/// `ObjectDictStorage` is `type T = RDict<ObjectKey, OBJECTPTR, S>`.
/// Charon names the alias at the `dict_entries_value_at` signature, so
/// the harvest peels it to the `RDict` arguments (`get_ll_dict`).
#[test]
fn concrete_object_key_entry_rows_from_storage_alias() {
    let obj_ty = 0u64;
    let object_key = 1u64;
    let entry = 2u64;
    let rdict = 3u64;
    let storage = 4u64;
    let i64_ty = interior_i64();
    let bool_ty = interior_bool();
    let u64_ty = serde_json::json!({"Scalar": {"Integer": {"Unsigned": "U64"}}});
    let typevar = |index: u64| serde_json::json!({"TypeVar": {"Bound": [0, index]}});
    let adt = |id: u64, types: Vec<serde_json::Value>| {
        serde_json::json!({
            "Adt": {
                "id": id,
                "generics": {
                    "regions": [],
                    "types": types,
                    "const_generics": [],
                    "trait_refs": []
                }
            }
        })
    };
    let field = |name: &str, ty: serde_json::Value| serde_json::json!({"name": name, "ty": ty, "attr_info": null});
    let struct_decl = |def_id: u64, path: &[&str], fields: Vec<serde_json::Value>| {
        serde_json::json!({
            "def_id": def_id,
            "item_meta": interior_meta(path, true),
            "kind": {"Struct": fields}
        })
    };
    let obj_ptr = interior_raw_mut(adt(obj_ty, vec![]));
    let object_key_adt = adt(object_key, vec![]);
    let rdict_object_key = adt(rdict, vec![object_key_adt.clone(), obj_ptr.clone()]);
    let storage_ref = interior_raw_mut(adt(storage, vec![]));
    let getter = interior_opaque(
        10,
        &["pyre_object", "dictmultiobject", "dict_entries_value_at"],
        vec![storage_ref.clone(), interior_usize()],
        obj_ptr.clone(),
    );
    let llbc = llbc_with_types(
        "pyre_object",
        vec![
            struct_decl(obj_ty, &["pyre_object", "pyobject", "PyObject"], vec![]),
            struct_decl(
                object_key,
                &["pyre_object", "dictmultiobject", "ObjectKey"],
                vec![field("hash", i64_ty.clone()), field("obj", obj_ptr.clone())],
            ),
            struct_decl(
                entry,
                &["pyre_object", "rordereddict_entries", "Entry"],
                vec![
                    field("key", typevar(0)),
                    field("f_valid", bool_ty.clone()),
                    field("value", typevar(1)),
                    field("f_hash", u64_ty),
                ],
            ),
            struct_decl(
                rdict,
                &["pyre_object", "rordereddict", "RDict"],
                vec![field("entries", typevar(0))],
            ),
            serde_json::json!({
                "def_id": storage,
                "item_meta": interior_meta(
                    &["pyre_object", "dictmultiobject", "ObjectDictStorage"],
                    true,
                ),
                "kind": {"Alias": {"aliased_ty": rdict_object_key}}
            }),
        ],
        vec![getter],
    );
    let gc = super::harvest_declared_gc_facts(&llbc).gc_struct_ids();
    let state = super::CrateLoweringState::new(
        &llbc,
        &std::collections::HashSet::new(),
        std::collections::HashMap::new(),
        Default::default(),
        &gc,
        &std::collections::HashSet::new(),
        None,
        None,
        Default::default(),
        &[],
    );
    let program = state.finish(Vec::new());
    let mut published: Vec<_> = program
        .struct_fields
        .fields
        .keys()
        .filter(|key| {
            key.split('<')
                .next()
                .and_then(|base| base.rsplit("::").next())
                == Some("Entry")
                && key.contains("ObjectKey")
        })
        .cloned()
        .collect();
    published.sort();
    assert!(
        !published.is_empty(),
        "Entry<ObjectKey,_> from ObjectDictStorage alias; Entry keys={:?}",
        program
            .struct_fields
            .fields
            .keys()
            .filter(|key| key.contains("Entry"))
            .collect::<Vec<_>>()
    );
    for key in &published {
        let rows = program.struct_fields.fields.get(key).expect("rows");
        let key_ty = rows
            .iter()
            .find(|row| row.name == "key")
            .map(|row| row.ty.as_str());
        assert!(
            key_ty.is_some_and(|ty| ty.contains("ObjectKey")),
            "{key} key ty={key_ty:?}"
        );
        assert!(
            program.known_struct_names.contains(key),
            "{key} must be a known struct"
        );
    }
}

fn interior_bool() -> serde_json::Value {
    serde_json::json!({"Scalar": "Bool"})
}

/// A merge phi inherits `concretetype` only when both predecessors agree
/// (`unionof` of equal lowleveltypes).
#[test]
fn merge_phi_concretetype_requires_predecessor_agreement() {
    let mut graph = FunctionGraph::new("merge_phi_ct_disagree");
    let v_ccharp = Variable::new();
    super::stamp_as_ccharp(&v_ccharp);
    let v_plain = Variable::new();
    let prev = FrameState {
        entries: vec![Some(v_ccharp.clone())],
        ..Default::default()
    };
    let ex = FrameState {
        entries: vec![Some(v_plain.clone())],
        ..Default::default()
    };
    let merged = prev
        .union(&ex, &mut graph)
        .expect("disagreeing-Variable union must succeed");
    super::copy_agreed_concretetypes(&prev, &ex, &merged);
    let phi = merged.entries[0]
        .as_ref()
        .expect("disagreement mints a fresh phi");
    assert!(
        phi.id() != v_ccharp.id() && phi.id() != v_plain.id(),
        "fresh phi is distinct from both predecessors"
    );
    assert!(
        phi.concretetype().is_none(),
        "disagreeing concretetypes leave the merge phi unset; ct={:?}",
        phi.concretetype()
    );

    let mut graph = FunctionGraph::new("merge_phi_ct_agree");
    let v_a = Variable::new();
    super::stamp_as_ccharp(&v_a);
    let v_b = Variable::new();
    super::stamp_as_ccharp(&v_b);
    let prev = FrameState {
        entries: vec![Some(v_a.clone())],
        ..Default::default()
    };
    let ex = FrameState {
        entries: vec![Some(v_b.clone())],
        ..Default::default()
    };
    let merged = prev
        .union(&ex, &mut graph)
        .expect("disagreeing-Variable union must succeed");
    super::copy_agreed_concretetypes(&prev, &ex, &merged);
    let phi = merged.entries[0]
        .as_ref()
        .expect("disagreement mints a fresh phi");
    assert!(
        phi.id() != v_a.id() && phi.id() != v_b.id(),
        "fresh phi is distinct from both predecessors"
    );
    assert!(
        phi.concretetype()
            .as_ref()
            .is_some_and(super::lltype_is_ccharp),
        "agreeing CCHARP stamps the merge phi; ct={:?}",
        phi.concretetype()
    );
}

/// Production `bytes_concat` residual `jit_ll_strconcat` args are `Ptr(STR)`.
/// `w_bytes_block` dest is `*const BytesBlock`; Charon spells the
/// `as *mut Utf8Str` as `UnaryOp` Cast. rtyper `StringRepr` sets
/// `op.result.concretetype = Ptr(STR)` (`rstr.py` `STR`).
#[test]
fn bytes_concat_ll_strconcat_args_are_strptr() {
    use crate::translator::rtyper::lltypesystem::rstr::STRPTR;

    let path = crate::runtime_names::artifacts::INTERPRETER_ULLBC;
    let llbc = crate::test_support::load_ullbc(path);
    let graph = crate::test_support::lower_function(
        llbc,
        "pyre_interpreter::objspace::descroperation::bytes_concat",
    )
    .expect("lower bytes_concat");
    let mut concat_args = Vec::new();
    for op in graph_ops(&graph) {
        let OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            args,
            ..
        } = &op.kind
        else {
            continue;
        };
        if segments.last().map(String::as_str) != Some("jit_ll_strconcat") {
            continue;
        }
        assert_eq!(
            args.len(),
            2,
            "ll_strconcat takes two STR pointers; graph={graph:#?}"
        );
        concat_args.push(args.clone());
    }
    assert!(
        !concat_args.is_empty(),
        "bytes_concat must residualize jit_ll_strconcat; graph={graph:#?}"
    );
    for args in &concat_args {
        for (i, arg) in args.iter().enumerate() {
            let var = arg
                .as_variable()
                .unwrap_or_else(|| panic!("ll_strconcat arg[{i}] is a Variable; graph={graph:#?}"));
            assert_eq!(
                var.concretetype(),
                Some(STRPTR.clone()),
                "ll_strconcat arg[{i}] is Ptr(STR); graph={graph:#?}"
            );
        }
    }
}

/// `lower_switch` SwitchInt: case arms first, then `'default'` last.
/// `flowspace/model.py Block.closeblock` keeps that order.
#[test]
fn lower_switch_emits_default_exit_last() {
    use crate::model::ExitCase;

    let i64_ty = serde_json::json!({"Scalar": {"Integer": {"Signed": "I64"}}});
    let span = window_span();
    let ret = serde_json::json!({
        "statements": [],
        "kind": "Regular",
        "terminator": {"span": span, "kind": "Return"}
    });
    let fun = serde_json::json!({
        "def_id": 0,
        "item_meta": window_meta(&["fixture", "switch_default_last"], true),
        "signature": {
            "is_unsafe": false,
            "inputs": [i64_ty],
            "output": i64_ty
        },
        "src": "Normal",
        "body": {"Unstructured": {
            "span": span,
            "locals": {
                "arg_count": 1,
                "locals": [
                    window_local(0, &i64_ty),
                    window_local(1, &i64_ty)
                ]
            },
            "body": [
                {
                    "statements": [{
                        "span": span,
                        "kind": {"Assign": [
                            window_place(serde_json::json!({"Local": 0}), &i64_ty),
                            {"Use": [
                                {"Const": [
                                    {"Integer": {"Signed": ["I64", "0"]}},
                                    i64_ty
                                ]},
                                "No"
                            ]}
                        ]}
                    }],
                    "kind": "Regular",
                    "terminator": {
                        "span": span,
                        "kind": {"Switch": {
                            "discr": {"Read": window_place(serde_json::json!({"Local": 1}), &i64_ty)},
                            "targets": {"SwitchInt": [
                                null,
                                [[{"Scalar": {"Signed": ["I64", "1"]}}, 1]],
                                2
                            ]}
                        }}
                    }
                },
                ret,
                ret
            ]
        }}
    });
    let llbc = window_llbc(Vec::new(), vec![fun]);
    let graph = crate::test_support::lower_function(&llbc, "switch_default_last")
        .expect("lower switch_default_last");
    let switch_block = graph
        .blocks
        .iter()
        .find(|b| b.exits.len() >= 2 && b.exitswitch.is_some())
        .expect("SwitchInt block");
    let last = switch_block.exits.last().expect("exits");
    assert!(
        matches!(
            &last.exitcase,
            Some(ExitCase::Const(v)) if v.string_eq("default")
        ),
        "lower_switch emits default last, exits={:?}",
        switch_block.exits
    );
    assert!(
        !matches!(
            &switch_block.exits[0].exitcase,
            Some(ExitCase::Const(v)) if v.string_eq("default")
        ),
        "first exit is a case arm, exits={:?}",
        switch_block.exits
    );
}

fn result_unwrap_or_else_gc_mut_ref_root_case(
    ok_is_mut_ref: bool,
    err_is_mut_ref: bool,
) -> Option<String> {
    let span = serde_json::json!({"data": {
        "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
    }});
    let generics = serde_json::json!({
        "regions": [],
        "types": [],
        "const_generics": [],
        "trait_refs": []
    });
    let result_decl = serde_json::json!({
        "def_id": 0,
        "item_meta": fixture_item_meta(ident_path(&["core", "result", "Result"])),
        "kind": {"Enum": [
            {
                "name": "Ok",
                "fields": [{"name": null, "ty": {"TypeVar": {"Bound": [0, 0]}}}],
                "discriminant": {"Scalar": {"Signed": ["Isize", "0"]}}
            },
            {
                "name": "Err",
                "fields": [{"name": null, "ty": {"TypeVar": {"Bound": [0, 1]}}}],
                "discriminant": {"Scalar": {"Signed": ["Isize", "1"]}}
            }
        ]},
        "layout": []
    });
    let handle = struct_decl(
        1,
        ident_path(&["fixture", "Handle"]),
        serde_json::json!([{
            "name": null,
            "ty": {"RawPtr": [{"Adt": {"id": 2}}, "Mut"]},
            "attr_info": null
        }]),
        true,
    );
    let payload = struct_decl(
        2,
        ident_path(&["fixture", "Payload"]),
        serde_json::json!([]),
        false,
    );
    let env = struct_decl(
        3,
        ident_path(&["fixture", "Env"]),
        serde_json::json!([]),
        false,
    );
    let pointee = adt_node(1);
    let mut_ref = serde_json::json!({"Ref": ["Erased", pointee, "Mut"]});
    let i64_ty = interior_i64();
    let ok_ty = if ok_is_mut_ref { &mut_ref } else { &i64_ty };
    let err_ty = if err_is_mut_ref { &mut_ref } else { &i64_ty };
    let env_ty = adt_node(3);
    let result_ty = serde_json::json!({
        "Adt": {
            "id": 0,
            "generics": {"regions": [], "types": [ok_ty, err_ty], "const_generics": [], "trait_refs": []}
        }
    });
    let err_tuple_ty = serde_json::json!({
        "Adt": {"builtin": "Tuple", "generics": {"types": [err_ty]}}
    });
    let local = |index: u64, name: Option<&str>, ty: &serde_json::Value| {
        serde_json::json!({
            "index": index,
            "name": name,
            "span": span,
            "ty": ty
        })
    };
    let caller = serde_json::json!({
        "def_id": 0,
        "item_meta": fixture_item_meta(ident_path(&["fixture", "caller"])),
        "signature": {
            "is_unsafe": false,
            "inputs": [result_ty.clone(), env_ty.clone()],
            "output": ok_ty.clone()
        },
        "body": {
            "Unstructured": {
                "span": span,
                "locals": {
                    "arg_count": 2,
                    "locals": [
                        local(0, None, ok_ty),
                        local(1, Some("res"), &result_ty),
                        local(2, Some("f"), &env_ty)
                    ]
                },
                "body": [
                    {
                        "statements": [],
                        "kind": "Regular",
                        "terminator": {
                            "span": span,
                            "kind": {
                                "Call": {
                                    "call": {
                                        "func": {
                                            "Regular": {
                                                "kind": {"Fun": 1},
                                                "generics": generics.clone()
                                            }
                                        },
                                        "args": [
                                            {"Move": {"kind": {"Local": 1}, "ty": result_ty}},
                                            {"Move": {"kind": {"Local": 2}, "ty": env_ty}}
                                        ]
                                    },
                                    "dest": {"kind": {"Local": 0}, "ty": ok_ty},
                                    "target": 1,
                                    "on_unwind": 1
                                }
                            }
                        }
                    },
                    {
                        "statements": [],
                        "kind": "Regular",
                        "terminator": {"span": span, "kind": "Return"}
                    }
                ]
            }
        }
    });
    let unwrap_or_else_decl = serde_json::json!({
        "def_id": 1,
        "item_meta": fixture_item_meta(ident_path(&["core", "result", "<Impl>", "unwrap_or_else"])),
        "signature": {
            "is_unsafe": false,
            "inputs": [
                {"Adt": {"id": 0, "generics": {"regions": [], "types": [{"TypeVar": {"Bound": [0, 0]}}, {"TypeVar": {"Bound": [0, 1]}}], "const_generics": [], "trait_refs": []}}},
                {"TypeVar": {"Bound": [0, 2]}}
            ],
            "output": {"TypeVar": {"Bound": [0, 0]}}
        },
        "body": null
    });
    let fn_once = serde_json::json!({
        "def_id": 0,
        "item_meta": fixture_item_meta(ident_path(&["core", "ops", "function", "FnOnce"]))
    });
    let trait_impl = serde_json::json!({
        "def_id": 0,
        "impl_trait": {
            "id": 0,
            "generics": {"types": [env_ty, err_tuple_ty]}
        }
    });
    let file = serde_json::json!({
        "charon_version": "0.1.201",
        "has_errors": false,
        "translated": {
            "crate_name": "fixture",
            "type_decls": [result_decl, handle, payload, env],
            "fun_decls": [caller, unwrap_or_else_decl],
            "global_decls": [],
            "trait_decls": [fn_once],
            "trait_impls": [trait_impl]
        }
    });
    let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("unwrap_or_else Llbc parses");
    let fd = llbc.fn_by_id(0).expect("caller FunDecl");
    let body = fd.unstructured().expect("caller body");
    let tomb = no_tombstoned_leaves();
    let gc_struct_ids = super::harvest_declared_gc_facts(&llbc).gc_struct_ids();
    let raw_alloc = std::collections::HashSet::<String>::new();
    let dont_look_inside = std::collections::HashSet::new();
    let accum = super::AccumulatorFacts::build(&llbc, &body);
    let root_state = super::RootStackState::new(&llbc);
    let root_stack = super::RootStackAnalyzer::new(&llbc, &root_state);
    let mut lowering = super::Lowering::new(
        &llbc,
        "fixture::caller".into(),
        &body,
        crate::HostStaticAddrs::default(),
        &[],
        None,
        &dont_look_inside,
        crate::front::mir::empty_hint_set(),
        tomb,
        &gc_struct_ids,
        super::no_immutable_fields(),
        &raw_alloc,
        &accum,
        &root_stack,
        false,
        false,
    )
    .unwrap();
    lowering
        .lower_block(0)
        .expect("caller unwrap_or_else block lowers");
    assert_eq!(
        lowering.disc_combinator_sites.len(),
        1,
        "unwrap_or_else must be recognized as a DiscCombinatorSite"
    );
    lowering.disc_combinator_sites[0].gc_mut_ref_root.clone()
}

#[test]
fn result_unwrap_or_else_ok_mut_ref_does_not_mark_scalar_err_as_cell() {
    let root = result_unwrap_or_else_gc_mut_ref_root_case(true, false);
    assert_eq!(
        root, None,
        "Result<&mut Handle, i64>::unwrap_or_else invokes the callback on Err(i64), not Ok(&mut Handle)"
    );
}

#[test]
fn result_unwrap_or_else_err_mut_ref_marks_err_arg_as_cell() {
    let root = result_unwrap_or_else_gc_mut_ref_root_case(false, true);
    assert!(
        root.as_deref()
            .is_some_and(|r| r.starts_with("MutRef<") && r.contains("Handle")),
        "Result<i64, &mut Handle>::unwrap_or_else invokes the callback on Err(&mut Handle), got {root:?}"
    );
}

#[test]
fn moved_closure_args_tuple_keeps_mut_ref_cell_projection() {
    use majit_charon_reader::ullbc::{Place, Rvalue};

    let handle = struct_decl(
        1,
        ident_path(&["fixture", "Handle"]),
        serde_json::json!([{
            "name": null,
            "ty": {"RawPtr": [{"Adt": {"id": 2}}, "Mut"]},
            "attr_info": null
        }]),
        true,
    );
    let payload = struct_decl(
        2,
        ident_path(&["fixture", "Payload"]),
        serde_json::json!([]),
        false,
    );
    let env = struct_decl(
        3,
        ident_path(&["fixture", "Env"]),
        serde_json::json!([]),
        false,
    );
    let fn_once = serde_json::json!({
        "def_id": 0,
        "item_meta": fixture_item_meta(ident_path(&["core", "ops", "function", "FnOnce"]))
    });
    let pointee = adt_node(1);
    let mut_ref = serde_json::json!({"Ref": ["Erased", pointee, "Mut"]});
    let tuple_ty = serde_json::json!({
        "Adt": {"builtin": "Tuple", "generics": {"types": [mut_ref]}}
    });
    let env_ty = adt_node(3);
    let trait_impl = serde_json::json!({
        "def_id": 0,
        "impl_trait": {
            "id": 0,
            "generics": {"types": [env_ty.clone(), tuple_ty.clone()]}
        }
    });
    let llbc = llbc_with_types_traits(
        "fixture",
        vec![option_enum(0), handle, payload, env],
        vec![],
        vec![fn_once],
        vec![trait_impl],
    );
    let tomb = no_tombstoned_leaves();
    let gc_struct_ids = super::harvest_declared_gc_facts(&llbc).gc_struct_ids();
    let raw_alloc = std::collections::HashSet::<String>::new();
    let span = serde_json::json!({"data": {
        "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
    }});
    let unit = serde_json::json!({"Tuple": []});
    let typevar_args = serde_json::json!({"TypeVar": {"Bound": [0, 1]}});
    let local = |index: u64, name: Option<&str>, ty: &serde_json::Value| {
        serde_json::json!({
            "index": index,
            "name": name,
            "span": span,
            "ty": ty
        })
    };
    let args2_place = serde_json::json!({"kind": {"Local": 3}, "ty": tuple_ty});
    let cell_item = serde_json::json!({
        "kind": {"Projection": [args2_place.clone(), {"Field": [null, 0]}]},
        "ty": mut_ref
    });
    let body: super::Unstructured = serde_json::from_value(serde_json::json!({
        "span": span,
        "locals": {
            "arg_count": 2,
            "locals": [
                local(0, None, &unit),
                local(1, Some("self"), &env_ty),
                local(2, Some("tupled_args"), &typevar_args),
                local(3, Some("args2"), &tuple_ty),
                local(4, Some("p"), &mut_ref)
            ]
        },
        "body": [{
            "statements": [],
            "kind": "Regular",
            "terminator": {"span": span, "kind": "Return"}
        }]
    }))
    .unwrap();
    let dont_look_inside = std::collections::HashSet::new();
    let accum = super::AccumulatorFacts::build(&llbc, &body);
    let program_oopspec = std::collections::HashSet::new();
    let mut lowering = super::Lowering::new_with_program_oopspec(
        &llbc,
        "fixture::call_once".into(),
        &body,
        crate::HostStaticAddrs::default(),
        &[],
        None,
        Some(0),
        &dont_look_inside,
        crate::front::mir::empty_hint_set(),
        tomb,
        &gc_struct_ids,
        super::no_immutable_fields(),
        &raw_alloc,
        &accum,
        &super::RootStackAnalyzer::new(&llbc, &super::RootStackState::new(&llbc)),
        false,
        false,
        &program_oopspec,
        None,
        None,
        crate::front::repr_binding::BindingKey::all_one(),
        None,
    )
    .unwrap();
    let move_dest: Place = serde_json::from_value(args2_place).unwrap();
    let move_rv: Rvalue = serde_json::from_value(serde_json::json!({
        "Use": [{"Move": {"kind": {"Local": 2}, "ty": typevar_args}}, "No"]
    }))
    .unwrap();
    lowering
        .lower_assign(0, move_dest, move_rv)
        .expect("args2 = move tupled_args must lower");
    assert!(lowering.tuple_local_cell_fields(3).contains(0));

    let p_dest: Place =
        serde_json::from_value(serde_json::json!({"kind": {"Local": 4}, "ty": mut_ref})).unwrap();
    let p_rv: Rvalue = serde_json::from_value(serde_json::json!({
        "Use": [{"Read": cell_item}, "No"]
    }))
    .unwrap();
    lowering
        .lower_assign(0, p_dest, p_rv)
        .expect("p = args2.0 must lower");
    assert!(
        lowering.gc_mut_ref_params.contains(&4),
        "p extracted from moved closure args tuple must stay a MutRef cell"
    );
    let mut_ref_ty: super::TyRef = serde_json::from_value(mut_ref).unwrap();
    let cell_root = super::tyref_gc_mut_ref_cell_root(
        &mut_ref_ty,
        &llbc,
        tomb,
        &gc_struct_ids,
        &raw_alloc,
        None,
    )
    .expect("Handle &mut root");
    assert!(cell_root.starts_with("MutRef<") && cell_root.contains("Handle"));
    let expected_owner = format!("Tuple<{cell_root}>");
    let read_matches = lowering
        .graph
        .blocks
        .iter()
        .flat_map(|b| &b.operations)
        .any(|op| {
            matches!(
                &op.kind,
                OpKind::FieldRead { field, ty, .. }
                    if field.name == "__pos_0"
                        && field.owner_root.as_deref() == Some(expected_owner.as_str())
                        && *ty == ValueType::Ref(Some(cell_root.clone()))
            )
        });
    assert!(
        read_matches,
        "moved closure args projection must emit FieldRead on {expected_owner}; ops={:?}",
        graph_ops(&lowering.graph)
    );
}

#[test]
fn data_tuple_storing_incoming_cell_param_keeps_mut_ref_repr_on_write_and_read() {
    use majit_charon_reader::ullbc::{Place, Rvalue};

    let handle = struct_decl(
        1,
        ident_path(&["fixture", "Handle"]),
        serde_json::json!([{
            "name": null,
            "ty": {"RawPtr": [{"Adt": {"id": 2}}, "Mut"]},
            "attr_info": null
        }]),
        true,
    );
    let payload = struct_decl(
        2,
        ident_path(&["fixture", "Payload"]),
        serde_json::json!([]),
        false,
    );
    let llbc = llbc_with_types("fixture", vec![option_enum(0), handle, payload], vec![]);
    let tomb = no_tombstoned_leaves();
    let gc_struct_ids = super::harvest_declared_gc_facts(&llbc).gc_struct_ids();
    let raw_alloc = std::collections::HashSet::<String>::new();
    let span = serde_json::json!({"data": {
        "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
    }});
    let pointee = adt_node(1);
    let mut_ref = serde_json::json!({"Ref": ["Erased", pointee, "Mut"]});
    let i64_ty = interior_i64();
    let tuple_ty = serde_json::json!({
        "Adt": {"builtin": "Tuple", "generics": {"types": [mut_ref.clone(), i64_ty.clone()]}}
    });
    let unit = serde_json::json!({"Tuple": []});
    let local = |index: u64, name: Option<&str>, ty: &serde_json::Value| {
        serde_json::json!({
            "index": index,
            "name": name,
            "span": span,
            "ty": ty
        })
    };
    let pair_place = serde_json::json!({"kind": {"Local": 2}, "ty": tuple_ty});
    let pair_item = serde_json::json!({
        "kind": {"Projection": [pair_place.clone(), {"Field": [null, 0]}]},
        "ty": mut_ref
    });
    let body: super::Unstructured = serde_json::from_value(serde_json::json!({
        "span": span,
        "locals": {
            "arg_count": 1,
            "locals": [
                local(0, None, &unit),
                local(1, Some("p"), &mut_ref),
                local(2, Some("pair"), &tuple_ty),
                local(3, Some("q"), &mut_ref)
            ]
        },
        "body": [{
            "statements": [],
            "kind": "Regular",
            "terminator": {"span": span, "kind": "Return"}
        }]
    }))
    .unwrap();
    let dont_look_inside = std::collections::HashSet::new();
    let accum = super::AccumulatorFacts::build(&llbc, &body);
    let mut lowering = super::Lowering::new(
        &llbc,
        "fixture::data_tuple_cell".into(),
        &body,
        crate::HostStaticAddrs::default(),
        &[],
        None,
        &dont_look_inside,
        crate::front::mir::empty_hint_set(),
        tomb,
        &gc_struct_ids,
        super::no_immutable_fields(),
        &raw_alloc,
        &accum,
        &super::RootStackAnalyzer::new(&llbc, &super::RootStackState::new(&llbc)),
        false,
        false,
    )
    .unwrap();
    assert!(lowering.gc_mut_ref_params.contains(&1));

    let pair_dest: Place = serde_json::from_value(pair_place).unwrap();
    let pair_rv: Rvalue = serde_json::from_value(serde_json::json!({
        "Aggregate": ["Tuple", [
            {"Move": {"kind": {"Local": 1}, "ty": mut_ref}},
            {"Const": [{"Integer": {"Signed": ["I64", "7"]}}, i64_ty]}
        ]]
    }))
    .unwrap();
    lowering
        .lower_assign(0, pair_dest, pair_rv)
        .expect("pair = (p, 7) must lower");
    assert!(lowering.tuple_local_cell_fields(2).contains(0));

    let q_dest: Place =
        serde_json::from_value(serde_json::json!({"kind": {"Local": 3}, "ty": mut_ref})).unwrap();
    let q_rv: Rvalue = serde_json::from_value(serde_json::json!({
        "Use": [{"Read": pair_item}, "No"]
    }))
    .unwrap();
    lowering
        .lower_assign(0, q_dest, q_rv)
        .expect("q = pair.0 must lower");
    assert!(
        lowering.gc_mut_ref_params.contains(&3),
        "q projected from data tuple storing a MutRef cell must stay in gc_mut_ref_params"
    );

    let mut_ref_ty: super::TyRef = serde_json::from_value(mut_ref).unwrap();
    let cell_root = super::tyref_gc_mut_ref_cell_root(
        &mut_ref_ty,
        &llbc,
        tomb,
        &gc_struct_ids,
        &raw_alloc,
        None,
    )
    .expect("Handle &mut root");
    assert!(cell_root.starts_with("MutRef<") && cell_root.contains("Handle"));
    let expected_owner = format!("Tuple<{cell_root},i64>");
    let expected_ty = ValueType::Ref(Some(cell_root));
    let has_write = lowering
        .graph
        .blocks
        .iter()
        .flat_map(|b| &b.operations)
        .any(|op| {
            matches!(
                &op.kind,
                OpKind::FieldWrite { field, ty, .. }
                    if field.name == "__pos_0"
                        && field.owner_root.as_deref() == Some(expected_owner.as_str())
                        && *ty == expected_ty
            )
        });
    let has_read = lowering
        .graph
        .blocks
        .iter()
        .flat_map(|b| &b.operations)
        .any(|op| {
            matches!(
                &op.kind,
                OpKind::FieldRead { field, ty, .. }
                    if field.name == "__pos_0"
                        && field.owner_root.as_deref() == Some(expected_owner.as_str())
                        && *ty == expected_ty
            )
        });
    let ops = graph_ops(&lowering.graph);
    assert!(
        has_write,
        "tuple __pos_0 FieldWrite must carry MutRef cell owner & ty ({expected_owner}); ops={ops:?}"
    );
    assert!(
        has_read,
        "tuple __pos_0 FieldRead must carry matching MutRef cell owner & ty ({expected_owner}); ops={ops:?}"
    );
}

#[test]
fn tuple_with_more_than_64_fields_preserves_mut_ref_cell_at_index_64() {
    use majit_charon_reader::ullbc::{Place, Rvalue};

    let handle = struct_decl(
        1,
        ident_path(&["fixture", "Handle"]),
        serde_json::json!([{
            "name": null,
            "ty": {"RawPtr": [{"Adt": {"id": 2}}, "Mut"]},
            "attr_info": null
        }]),
        true,
    );
    let payload = struct_decl(
        2,
        ident_path(&["fixture", "Payload"]),
        serde_json::json!([]),
        false,
    );
    let llbc = llbc_with_types("fixture", vec![option_enum(0), handle, payload], vec![]);
    let tomb = no_tombstoned_leaves();
    let gc_struct_ids = super::harvest_declared_gc_facts(&llbc).gc_struct_ids();
    let raw_alloc = std::collections::HashSet::<String>::new();
    let span = serde_json::json!({"data": {
        "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
    }});
    let pointee = adt_node(1);
    let mut_ref = serde_json::json!({"Ref": ["Erased", pointee, "Mut"]});
    let i64_ty = interior_i64();
    let mut field_types = vec![i64_ty.clone(); 64];
    field_types.push(mut_ref.clone());
    let tuple_ty = serde_json::json!({
        "Adt": {"builtin": "Tuple", "generics": {"types": field_types}}
    });
    let tuple_ty_ref: super::TyRef = serde_json::from_value(tuple_ty.clone()).unwrap();
    let mut_ref_ty: super::TyRef = serde_json::from_value(mut_ref.clone()).unwrap();
    let cell_root = super::tyref_gc_mut_ref_cell_root(
        &mut_ref_ty,
        &llbc,
        tomb,
        &gc_struct_ids,
        &raw_alloc,
        None,
    )
    .expect("Handle &mut root");

    let mut mask = super::TupleCellFields::Empty;
    mask.insert(64);
    assert!(mask.contains(64));
    assert!(!mask.contains(63));
    let masked_suffix = super::tyref_tuple_suffix_with_cell_mask(&tuple_ty_ref, &llbc, &mask);
    assert!(
        masked_suffix.ends_with(&format!(",{cell_root}>")),
        "65th field must get MutRef cell suffix; got {masked_suffix}"
    );
    let expected_owner = format!("Tuple{masked_suffix}");

    let unit = serde_json::json!({"Tuple": []});
    let local = |index: u64, name: Option<&str>, ty: &serde_json::Value| {
        serde_json::json!({
            "index": index,
            "name": name,
            "span": span,
            "ty": ty
        })
    };
    let tuple_place = serde_json::json!({"kind": {"Local": 2}, "ty": tuple_ty});
    let item64 = serde_json::json!({
        "kind": {"Projection": [tuple_place.clone(), {"Field": [null, 64]}]},
        "ty": mut_ref
    });
    let body: super::Unstructured = serde_json::from_value(serde_json::json!({
        "span": span,
        "locals": {
            "arg_count": 1,
            "locals": [
                local(0, None, &unit),
                local(1, Some("p"), &mut_ref),
                local(2, Some("wide"), &tuple_ty),
                local(3, Some("q"), &mut_ref)
            ]
        },
        "body": [{
            "statements": [],
            "kind": "Regular",
            "terminator": {"span": span, "kind": "Return"}
        }]
    }))
    .unwrap();
    let dont_look_inside = std::collections::HashSet::new();
    let accum = super::AccumulatorFacts::build(&llbc, &body);
    let mut lowering = super::Lowering::new(
        &llbc,
        "fixture::wide_tuple".into(),
        &body,
        crate::HostStaticAddrs::default(),
        &[],
        None,
        &dont_look_inside,
        crate::front::mir::empty_hint_set(),
        tomb,
        &gc_struct_ids,
        super::no_immutable_fields(),
        &raw_alloc,
        &accum,
        &super::RootStackAnalyzer::new(&llbc, &super::RootStackState::new(&llbc)),
        false,
        false,
    )
    .unwrap();
    let mut agg_operands: Vec<serde_json::Value> = (0..64)
        .map(|n| serde_json::json!({"Const": [{"Integer": {"Signed": ["I64", n.to_string()]}}, i64_ty]}))
        .collect();
    agg_operands.push(serde_json::json!({"Read": {"kind": {"Local": 1}, "ty": mut_ref}}));
    let wide_dest: Place = serde_json::from_value(tuple_place).unwrap();
    let wide_rv: Rvalue =
        serde_json::from_value(serde_json::json!({"Aggregate": ["Tuple", agg_operands]})).unwrap();
    lowering
        .lower_assign(0, wide_dest, wide_rv)
        .expect("65-field tuple construction must lower");
    assert!(lowering.tuple_local_cell_fields(2).contains(64));

    let q_dest: Place =
        serde_json::from_value(serde_json::json!({"kind": {"Local": 3}, "ty": mut_ref})).unwrap();
    let q_rv: Rvalue = serde_json::from_value(serde_json::json!({
        "Use": [{"Read": item64}, "No"]
    }))
    .unwrap();
    lowering
        .lower_assign(0, q_dest, q_rv)
        .expect("wide.64 projection must lower");
    assert!(lowering.gc_mut_ref_params.contains(&3));

    let expected_ty = ValueType::Ref(Some(cell_root));
    let ops = graph_ops(&lowering.graph);
    assert!(
        ops.iter().any(|op| matches!(
            &op.kind,
            OpKind::FieldWrite { field, ty, .. }
                if field.name == "__pos_64"
                    && field.owner_root.as_deref() == Some(expected_owner.as_str())
                    && *ty == expected_ty
        )),
        "__pos_64 FieldWrite must use {expected_owner}; ops={ops:?}"
    );
    assert!(
        ops.iter().any(|op| matches!(
            &op.kind,
            OpKind::FieldRead { field, ty, .. }
                if field.name == "__pos_64"
                    && field.owner_root.as_deref() == Some(expected_owner.as_str())
                    && *ty == expected_ty
        )),
        "__pos_64 FieldRead must use {expected_owner}; ops={ops:?}"
    );
}

#[test]
fn multi_assigned_tuple_join_preserves_matching_layout_and_refuses_conflict() {
    use majit_charon_reader::ullbc::{Place, Rvalue};

    let handle = struct_decl(
        1,
        ident_path(&["fixture", "Handle"]),
        serde_json::json!([{
            "name": null,
            "ty": {"RawPtr": [{"Adt": {"id": 2}}, "Mut"]},
            "attr_info": null
        }]),
        true,
    );
    let payload = struct_decl(
        2,
        ident_path(&["fixture", "Payload"]),
        serde_json::json!([]),
        false,
    );
    let llbc = llbc_with_types("fixture", vec![option_enum(0), handle, payload], vec![]);
    let tomb = no_tombstoned_leaves();
    let gc_struct_ids = super::harvest_declared_gc_facts(&llbc).gc_struct_ids();
    let raw_alloc = std::collections::HashSet::<String>::new();
    let span = serde_json::json!({"data": {
        "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
    }});
    let handle_ty = adt_node(1);
    let mut_ref = serde_json::json!({"Ref": ["Erased", handle_ty.clone(), "Mut"]});
    let i64_ty = interior_i64();
    let tuple_ty = serde_json::json!({
        "Adt": {"builtin": "Tuple", "generics": {"types": [mut_ref.clone(), i64_ty.clone()]}}
    });
    let unit = serde_json::json!({"Tuple": []});
    let local = |index: u64, name: Option<&str>, ty: &serde_json::Value| {
        serde_json::json!({
            "index": index,
            "name": name,
            "span": span,
            "ty": ty
        })
    };
    let pair_place = serde_json::json!({"kind": {"Local": 4}, "ty": tuple_ty});
    let make_pair = |local_idx: u64, num: &str| -> Rvalue {
        serde_json::from_value(serde_json::json!({
            "Aggregate": ["Tuple", [
                {"Read": {"kind": {"Local": local_idx}, "ty": mut_ref}},
                {"Const": [{"Integer": {"Signed": ["I64", num]}}, i64_ty]}
            ]]
        }))
        .unwrap()
    };
    // Body where local 4 is assigned twice (so `multi_assigned_locals.contains(&4)`).
    let body: super::Unstructured = serde_json::from_value(serde_json::json!({
        "span": span,
        "locals": {
            "arg_count": 3,
            "locals": [
                local(0, None, &unit),
                local(1, Some("p"), &mut_ref),
                local(2, Some("q"), &mut_ref),
                local(3, Some("h"), &handle_ty),
                local(4, Some("joined"), &tuple_ty),
                local(5, Some("h_ref"), &mut_ref),
                local(6, Some("extracted"), &mut_ref)
            ]
        },
        "body": [
            {
                "statements": [
                    {"span": span, "kind": {"Assign": [pair_place.clone(), {"Aggregate": ["Tuple", [{"Read": {"kind": {"Local": 1}, "ty": mut_ref}}, {"Const": [{"Integer": {"Signed": ["I64", "1"]}}, i64_ty]}]]}]}},
                    {"span": span, "kind": {"Assign": [pair_place.clone(), {"Aggregate": ["Tuple", [{"Read": {"kind": {"Local": 2}, "ty": mut_ref}}, {"Const": [{"Integer": {"Signed": ["I64", "2"]}}, i64_ty]}]]}]}}
                ],
                "kind": "Regular",
                "terminator": {"span": span, "kind": "Return"}
            }
        ]
    }))
    .unwrap();
    let dont_look_inside = std::collections::HashSet::new();
    let accum = super::AccumulatorFacts::build(&llbc, &body);
    let mut lowering = super::Lowering::new(
        &llbc,
        "fixture::tuple_join".into(),
        &body,
        crate::HostStaticAddrs::default(),
        &[],
        None,
        &dont_look_inside,
        crate::front::mir::empty_hint_set(),
        tomb,
        &gc_struct_ids,
        super::no_immutable_fields(),
        &raw_alloc,
        &accum,
        &super::RootStackAnalyzer::new(&llbc, &super::RootStackState::new(&llbc)),
        false,
        false,
    )
    .unwrap();
    assert!(lowering.multi_assigned_locals.contains(&4));

    let pair_dest: Place = serde_json::from_value(pair_place.clone()).unwrap();
    lowering
        .lower_assign(0, pair_dest.clone(), make_pair(1, "1"))
        .expect("first branch of cell-tuple join must lower");
    lowering
        .lower_assign(0, pair_dest.clone(), make_pair(2, "2"))
        .expect("matching second branch of cell-tuple join must lower");
    assert!(lowering.tuple_local_cell_fields(4).contains(0));

    let extracted_dest: Place =
        serde_json::from_value(serde_json::json!({"kind": {"Local": 6}, "ty": mut_ref})).unwrap();
    let extracted_rv: Rvalue = serde_json::from_value(serde_json::json!({
        "Use": [{"Read": {"kind": {"Projection": [pair_place, {"Field": [null, 0]}]}, "ty": mut_ref}}, "No"]
    }))
    .unwrap();
    lowering
        .lower_assign(0, extracted_dest, extracted_rv)
        .expect("reading from matching joined cell-tuple must lower");
    assert!(lowering.gc_mut_ref_params.contains(&6));

    // Now assign local 5 = &mut h (non-cell) and assign (h_ref, 3) into local 4 -> must conflict.
    let h_ref_dest: Place =
        serde_json::from_value(serde_json::json!({"kind": {"Local": 5}, "ty": mut_ref})).unwrap();
    let h_ref_rv: Rvalue = serde_json::from_value(serde_json::json!({
        "Ref": {"place": {"kind": {"Local": 3}, "ty": handle_ty}, "kind": "Mut", "ptr_metadata": null}
    }))
    .unwrap();
    lowering
        .lower_assign(0, h_ref_dest, h_ref_rv)
        .expect("h_ref = &mut h");
    let err = lowering
        .lower_assign(0, pair_dest, make_pair(5, "3"))
        .expect_err("conflicting tuple cell layout join must fail closed");
    match err {
        super::LowerError::Unsupported(msg) => {
            assert!(
                msg.contains("conflicting MutRef cell layouts"),
                "unexpected conflict message: {msg}"
            );
        }
        other => panic!("expected LowerError::Unsupported, got {other:?}"),
    }
}

#[test]
fn borrowed_tuple_deref_and_escape_guards() {
    use majit_charon_reader::ullbc::{Place, Rvalue};

    let handle = struct_decl(
        1,
        ident_path(&["fixture", "Handle"]),
        serde_json::json!([{
            "name": null,
            "ty": {"RawPtr": [{"Adt": {"id": 2}}, "Mut"]},
            "attr_info": null
        }]),
        true,
    );
    let payload = struct_decl(
        2,
        ident_path(&["fixture", "Payload"]),
        serde_json::json!([]),
        false,
    );
    let llbc = llbc_with_types("fixture", vec![option_enum(0), handle, payload], vec![]);
    let tomb = no_tombstoned_leaves();
    let gc_struct_ids = super::harvest_declared_gc_facts(&llbc).gc_struct_ids();
    let raw_alloc = std::collections::HashSet::<String>::new();
    let span = serde_json::json!({"data": {
        "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
    }});
    let pointee = adt_node(1);
    let mut_ref = serde_json::json!({"Ref": ["Erased", pointee, "Mut"]});
    let i64_ty = interior_i64();
    let tuple_ty = serde_json::json!({
        "Adt": {"builtin": "Tuple", "generics": {"types": [mut_ref.clone(), i64_ty.clone()]}}
    });
    let ref_tuple_ty = serde_json::json!({"Ref": ["Erased", tuple_ty.clone(), "Shared"]});
    let outer_tuple_ty = serde_json::json!({
        "Adt": {"builtin": "Tuple", "generics": {"types": [tuple_ty.clone(), i64_ty.clone()]}}
    });
    let local = |index: u64, name: Option<&str>, ty: &serde_json::Value| {
        serde_json::json!({
            "index": index,
            "name": name,
            "span": span,
            "ty": ty
        })
    };
    let pair_place = serde_json::json!({"kind": {"Local": 2}, "ty": tuple_ty});
    let r_place = serde_json::json!({"kind": {"Local": 3}, "ty": ref_tuple_ty});
    let deref_r_field0 = serde_json::json!({
        "kind": {
            "Projection": [
                {"kind": {"Projection": [r_place.clone(), "Deref"]}, "ty": tuple_ty},
                {"Field": [null, 0]}
            ]
        },
        "ty": mut_ref
    });
    let body: super::Unstructured = serde_json::from_value(serde_json::json!({
        "span": span,
        "locals": {
            "arg_count": 1,
            "locals": [
                local(0, None, &tuple_ty),
                local(1, Some("p"), &mut_ref),
                local(2, Some("pair"), &tuple_ty),
                local(3, Some("r"), &ref_tuple_ty),
                local(4, Some("q"), &mut_ref),
                local(5, Some("outer"), &outer_tuple_ty)
            ]
        },
        "body": [{
            "statements": [],
            "kind": "Regular",
            "terminator": {"span": span, "kind": "Return"}
        }]
    }))
    .unwrap();
    let dont_look_inside = std::collections::HashSet::new();
    let accum = super::AccumulatorFacts::build(&llbc, &body);
    let mut lowering = super::Lowering::new(
        &llbc,
        "fixture::deref_and_escape".into(),
        &body,
        crate::HostStaticAddrs::default(),
        &[],
        None,
        &dont_look_inside,
        crate::front::mir::empty_hint_set(),
        tomb,
        &gc_struct_ids,
        super::no_immutable_fields(),
        &raw_alloc,
        &accum,
        &super::RootStackAnalyzer::new(&llbc, &super::RootStackState::new(&llbc)),
        false,
        false,
    )
    .unwrap();

    // 1. Build pair = (p, 1)
    let pair_dest: Place = serde_json::from_value(pair_place.clone()).unwrap();
    let pair_rv: Rvalue = serde_json::from_value(serde_json::json!({
        "Aggregate": ["Tuple", [
            {"Read": {"kind": {"Local": 1}, "ty": mut_ref}},
            {"Const": [{"Integer": {"Signed": ["I64", "1"]}}, i64_ty]}
        ]]
    }))
    .unwrap();
    lowering
        .lower_assign(0, pair_dest, pair_rv)
        .expect("pair = (p, 1)");

    // 2. Borrow r = &pair; q = (*r).0
    let r_dest: Place = serde_json::from_value(r_place).unwrap();
    let r_rv: Rvalue = serde_json::from_value(serde_json::json!({
        "Ref": {"place": pair_place, "kind": "Shared", "ptr_metadata": null}
    }))
    .unwrap();
    lowering.lower_assign(0, r_dest, r_rv).expect("r = &pair");

    let q_dest: Place =
        serde_json::from_value(serde_json::json!({"kind": {"Local": 4}, "ty": mut_ref})).unwrap();
    let q_rv: Rvalue = serde_json::from_value(serde_json::json!({
        "Use": [{"Read": deref_r_field0}, "No"]
    }))
    .unwrap();
    lowering.lower_assign(0, q_dest, q_rv).expect("q = (*r).0");
    assert!(
        lowering.gc_mut_ref_params.contains(&4),
        "(*r).0 must keep cell representation for q"
    );
    let mut_ref_ty: super::TyRef = serde_json::from_value(mut_ref).unwrap();
    let cell_root = super::tyref_gc_mut_ref_cell_root(
        &mut_ref_ty,
        &llbc,
        tomb,
        &gc_struct_ids,
        &raw_alloc,
        None,
    )
    .expect("Handle &mut root");
    let expected_owner = format!("Tuple<{cell_root},i64>");
    let expected_ty = ValueType::Ref(Some(cell_root));
    assert!(
        graph_ops(&lowering.graph).iter().any(|op| matches!(
            &op.kind,
            OpKind::FieldRead { field, ty, .. }
                if field.name == "__pos_0"
                    && field.owner_root.as_deref() == Some(expected_owner.as_str())
                    && *ty == expected_ty
        )),
        "(*r).0 must emit FieldRead on {expected_owner}"
    );

    // 3. Escape guard: nesting pair inside an outer tuple fails closed.
    let outer_dest: Place =
        serde_json::from_value(serde_json::json!({"kind": {"Local": 5}, "ty": outer_tuple_ty}))
            .unwrap();
    let outer_rv: Rvalue = serde_json::from_value(serde_json::json!({
        "Aggregate": ["Tuple", [
            {"Read": pair_place},
            {"Const": [{"Integer": {"Signed": ["I64", "2"]}}, i64_ty]}
        ]]
    }))
    .unwrap();
    let nest_err = lowering
        .lower_assign(0, outer_dest, outer_rv)
        .expect_err("nesting cell-bearing tuple in aggregate must fail closed");
    assert!(
        matches!(nest_err, super::LowerError::Unsupported(ref msg) if msg.contains("nesting a tuple with GC MutRef cell fields")),
        "unexpected nesting error: {nest_err:?}"
    );

    // 4. Escape guard: returning a cell-bearing tuple via _0 fails closed.
    let ret_dest: Place =
        serde_json::from_value(serde_json::json!({"kind": {"Local": 0}, "ty": tuple_ty})).unwrap();
    let ret_rv: Rvalue = serde_json::from_value(serde_json::json!({
        "Use": [{"Read": {"kind": {"Local": 2}, "ty": tuple_ty}}, "No"]
    }))
    .unwrap();
    let ret_err = lowering
        .lower_assign(0, ret_dest, ret_rv)
        .expect_err("returning cell-bearing tuple via _0 must fail closed");
    assert!(
        matches!(ret_err, super::LowerError::Unsupported(ref msg) if msg.contains("returning a tuple with GC MutRef cell fields")),
        "unexpected return error: {ret_err:?}"
    );
}

#[test]
fn moved_generic_closure_args_tuple_keeps_mut_ref_cell_projection() {
    use majit_charon_reader::ullbc::{Place, Rvalue};

    let handle = struct_decl(
        1,
        ident_path(&["fixture", "Handle"]),
        serde_json::json!([{
            "name": null,
            "ty": {"RawPtr": [{"Adt": {"id": 2}}, "Mut"]},
            "attr_info": null
        }]),
        true,
    );
    let payload = struct_decl(
        2,
        ident_path(&["fixture", "Payload"]),
        serde_json::json!([]),
        false,
    );
    let env = struct_decl(
        3,
        ident_path(&["fixture", "Env"]),
        serde_json::json!([]),
        false,
    );
    let fn_once = serde_json::json!({
        "def_id": 0,
        "item_meta": fixture_item_meta(ident_path(&["core", "ops", "function", "FnOnce"]))
    });
    let pointee = adt_node(1);
    let mut_ref = serde_json::json!({"Ref": ["Erased", pointee, "Mut"]});
    let tuple_ty = serde_json::json!({
        "Adt": {"builtin": "Tuple", "generics": {"types": [mut_ref]}}
    });
    let env_ty = adt_node(3);
    let trait_impl = serde_json::json!({
        "def_id": 0,
        "impl_trait": {
            "id": 0,
            "generics": {"types": [env_ty.clone(), tuple_ty.clone()]}
        }
    });
    let llbc = llbc_with_types_traits(
        "fixture",
        vec![option_enum(0), handle, payload, env],
        vec![],
        vec![fn_once],
        vec![trait_impl],
    );
    let tomb = no_tombstoned_leaves();
    let gc_struct_ids = super::harvest_declared_gc_facts(&llbc).gc_struct_ids();
    let raw_alloc = std::collections::HashSet::<String>::new();
    let span = serde_json::json!({"data": {
        "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
    }});
    let unit = serde_json::json!({"Tuple": []});
    let typevar_args = serde_json::json!({"TypeVar": {"Bound": [0, 1]}});
    let local = |index: u64, name: Option<&str>, ty: &serde_json::Value| {
        serde_json::json!({
            "index": index,
            "name": name,
            "span": span,
            "ty": ty
        })
    };
    let generic_args2_place = serde_json::json!({"kind": {"Local": 3}, "ty": typevar_args});
    let resolved_args2_place = serde_json::json!({"kind": {"Local": 3}, "ty": tuple_ty});
    let cell_item = serde_json::json!({
        "kind": {"Projection": [resolved_args2_place, {"Field": [null, 0]}]},
        "ty": mut_ref
    });
    let body: super::Unstructured = serde_json::from_value(serde_json::json!({
        "span": span,
        "locals": {
            "arg_count": 2,
            "locals": [
                local(0, None, &unit),
                local(1, Some("self"), &env_ty),
                local(2, Some("tupled_args"), &typevar_args),
                local(3, Some("args2"), &typevar_args),
                local(4, Some("p"), &mut_ref)
            ]
        },
        "body": [{
            "statements": [],
            "kind": "Regular",
            "terminator": {"span": span, "kind": "Return"}
        }]
    }))
    .unwrap();
    let dont_look_inside = std::collections::HashSet::new();
    let accum = super::AccumulatorFacts::build(&llbc, &body);
    let program_oopspec = std::collections::HashSet::new();
    let mut lowering = super::Lowering::new_with_program_oopspec(
        &llbc,
        "fixture::call_once".into(),
        &body,
        crate::HostStaticAddrs::default(),
        &[],
        None,
        Some(0),
        &dont_look_inside,
        crate::front::mir::empty_hint_set(),
        tomb,
        &gc_struct_ids,
        super::no_immutable_fields(),
        &raw_alloc,
        &accum,
        &super::RootStackAnalyzer::new(&llbc, &super::RootStackState::new(&llbc)),
        false,
        false,
        &program_oopspec,
        None,
        None,
        crate::front::repr_binding::BindingKey::all_one(),
        None,
    )
    .unwrap();
    let move_dest: Place = serde_json::from_value(generic_args2_place).unwrap();
    let move_rv: Rvalue = serde_json::from_value(serde_json::json!({
        "Use": [{"Move": {"kind": {"Local": 2}, "ty": typevar_args}}, "No"]
    }))
    .unwrap();
    lowering
        .lower_assign(0, move_dest, move_rv)
        .expect("args2: TypeVar(Args) = move tupled_args must lower");
    assert!(
        lowering.tuple_local_cell_fields(3).contains(0),
        "generic Args alias must preserve source tuple cell layout"
    );

    let p_dest: Place =
        serde_json::from_value(serde_json::json!({"kind": {"Local": 4}, "ty": mut_ref})).unwrap();
    let p_rv: Rvalue = serde_json::from_value(serde_json::json!({
        "Use": [{"Read": cell_item}, "No"]
    }))
    .unwrap();
    lowering
        .lower_assign(0, p_dest, p_rv)
        .expect("p = args2.0 must lower");
    assert!(
        lowering.gc_mut_ref_params.contains(&4),
        "p extracted from generic Args alias must stay a MutRef cell"
    );
    let mut_ref_ty: super::TyRef = serde_json::from_value(mut_ref).unwrap();
    let cell_root = super::tyref_gc_mut_ref_cell_root(
        &mut_ref_ty,
        &llbc,
        tomb,
        &gc_struct_ids,
        &raw_alloc,
        None,
    )
    .expect("Handle &mut root");
    let expected_owner = format!("Tuple<{cell_root}>");
    assert!(
        graph_ops(&lowering.graph).iter().any(|op| matches!(
            &op.kind,
            OpKind::FieldRead { field, ty, .. }
                if field.name == "__pos_0"
                    && field.owner_root.as_deref() == Some(expected_owner.as_str())
                    && *ty == ValueType::Ref(Some(cell_root.clone()))
        )),
        "p = args2.0 must emit FieldRead on {expected_owner}"
    );
}

#[test]
fn unconditional_replacement_of_unused_tuple_param_succeeds() {
    use majit_charon_reader::ullbc::{Place, Rvalue};

    let handle = struct_decl(
        1,
        ident_path(&["fixture", "Handle"]),
        serde_json::json!([{
            "name": null,
            "ty": {"RawPtr": [{"Adt": {"id": 2}}, "Mut"]},
            "attr_info": null
        }]),
        true,
    );
    let payload = struct_decl(
        2,
        ident_path(&["fixture", "Payload"]),
        serde_json::json!([]),
        false,
    );
    let llbc = llbc_with_types("fixture", vec![option_enum(0), handle, payload], vec![]);
    let tomb = no_tombstoned_leaves();
    let gc_struct_ids = super::harvest_declared_gc_facts(&llbc).gc_struct_ids();
    let raw_alloc = std::collections::HashSet::<String>::new();
    let span = serde_json::json!({"data": {
        "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
    }});
    let pointee = adt_node(1);
    let mut_ref = serde_json::json!({"Ref": ["Erased", pointee, "Mut"]});
    let i64_ty = interior_i64();
    let tuple_ty = serde_json::json!({
        "Adt": {"builtin": "Tuple", "generics": {"types": [mut_ref.clone(), i64_ty.clone()]}}
    });
    let unit = serde_json::json!({"Tuple": []});
    let local = |index: u64, name: Option<&str>, ty: &serde_json::Value| {
        serde_json::json!({
            "index": index,
            "name": name,
            "span": span,
            "ty": ty
        })
    };
    let pair_place = serde_json::json!({"kind": {"Local": 1}, "ty": tuple_ty});
    let body: super::Unstructured = serde_json::from_value(serde_json::json!({
        "span": span,
        "locals": {
            "arg_count": 2,
            "locals": [
                local(0, None, &unit),
                local(1, Some("pair"), &tuple_ty),
                local(2, Some("p"), &mut_ref)
            ]
        },
        "body": [{
            "statements": [{"span": span, "kind": {"Assign": [pair_place.clone(), {"Aggregate": ["Tuple", [{"Read": {"kind": {"Local": 2}, "ty": mut_ref}}, {"Const": [{"Integer": {"Signed": ["I64", "2"]}}, i64_ty]}]]}]}}],
            "kind": "Regular",
            "terminator": {"span": span, "kind": "Return"}
        }]
    }))
    .unwrap();
    let dont_look_inside = std::collections::HashSet::new();
    let accum = super::AccumulatorFacts::build(&llbc, &body);
    let mut lowering = super::Lowering::new(
        &llbc,
        "fixture::unconditional_tuple_param_replace".into(),
        &body,
        crate::HostStaticAddrs::default(),
        &[],
        None,
        &dont_look_inside,
        crate::front::mir::empty_hint_set(),
        tomb,
        &gc_struct_ids,
        super::no_immutable_fields(),
        &raw_alloc,
        &accum,
        &super::RootStackAnalyzer::new(&llbc, &super::RootStackState::new(&llbc)),
        false,
        false,
    )
    .unwrap();
    let pair_dest: Place = serde_json::from_value(pair_place).unwrap();
    let pair_rv: Rvalue = serde_json::from_value(serde_json::json!({
        "Aggregate": ["Tuple", [
            {"Read": {"kind": {"Local": 2}, "ty": mut_ref}},
            {"Const": [{"Integer": {"Signed": ["I64", "2"]}}, i64_ty]}
        ]]
    }))
    .unwrap();
    lowering
        .lower_assign(0, pair_dest, pair_rv)
        .expect("unconditionally replacing an unused ordinary tuple parameter must succeed");
    assert!(
        lowering.tuple_local_cell_fields(1).contains(0),
        "replaced tuple parameter must record field 0 cell provenance"
    );
}

#[test]
fn partial_reassignment_of_ordinary_tuple_param_conflicts_with_cell_layout() {
    use majit_charon_reader::ullbc::{Place, Rvalue};

    let handle = struct_decl(
        1,
        ident_path(&["fixture", "Handle"]),
        serde_json::json!([{
            "name": null,
            "ty": {"RawPtr": [{"Adt": {"id": 2}}, "Mut"]},
            "attr_info": null
        }]),
        true,
    );
    let payload = struct_decl(
        2,
        ident_path(&["fixture", "Payload"]),
        serde_json::json!([]),
        false,
    );
    let llbc = llbc_with_types("fixture", vec![option_enum(0), handle, payload], vec![]);
    let tomb = no_tombstoned_leaves();
    let gc_struct_ids = super::harvest_declared_gc_facts(&llbc).gc_struct_ids();
    let raw_alloc = std::collections::HashSet::<String>::new();
    let span = serde_json::json!({"data": {
        "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
    }});
    let pointee = adt_node(1);
    let mut_ref = serde_json::json!({"Ref": ["Erased", pointee.clone(), "Mut"]});
    let i64_ty = interior_i64();
    let bool_ty = serde_json::json!({"Scalar": "Bool"});
    let tuple_ty = serde_json::json!({
        "Adt": {"builtin": "Tuple", "generics": {"types": [mut_ref.clone(), i64_ty.clone()]}}
    });
    let unit = serde_json::json!({"Tuple": []});
    let local = |index: u64, name: Option<&str>, ty: &serde_json::Value| {
        serde_json::json!({
            "index": index,
            "name": name,
            "span": span,
            "ty": ty
        })
    };
    let pair_place = serde_json::json!({"kind": {"Local": 1}, "ty": tuple_ty});
    let pair0_deref = serde_json::json!({
        "kind": {
            "Projection": [
                {"kind": {"Projection": [pair_place.clone(), {"Field": [null, 0]}]}, "ty": mut_ref},
                "Deref"
            ]
        },
        "ty": pointee
    });
    // bb0: if cond { bb1 } else { bb2 }
    // bb1: pair = (p, 2); goto bb2
    // bb2: _4 = copy (*pair.0); return
    let body: super::Unstructured = serde_json::from_value(serde_json::json!({
        "span": span,
        "locals": {
            "arg_count": 3,
            "locals": [
                local(0, None, &unit),
                local(1, Some("pair"), &tuple_ty),
                local(2, Some("p"), &mut_ref),
                local(3, Some("cond"), &bool_ty),
                local(4, Some("out"), &pointee)
            ]
        },
        "body": [
            {
                "statements": [{
                    "span": span,
                    "kind": {"Assign": [
                        {"kind": {"Local": 0}, "ty": unit},
                        {"Aggregate": ["Tuple", []]}
                    ]}
                }],
                "kind": "Regular",
                "terminator": {
                    "span": span,
                    "kind": {"Switch": {
                        "discr": {"Read": {"kind": {"Local": 3}, "ty": bool_ty}},
                        "targets": {"If": [1, 2]}
                    }}
                }
            },
            {
                "statements": [{
                    "span": span,
                    "kind": {"Assign": [pair_place.clone(), {"Aggregate": ["Tuple", [
                        {"Read": {"kind": {"Local": 2}, "ty": mut_ref}},
                        {"Const": [{"Integer": {"Signed": ["I64", "2"]}}, i64_ty]}
                    ]]}]}
                }],
                "kind": "Regular",
                "terminator": {"span": span, "kind": {"Goto": {"target": 2}}}
            },
            {
                "statements": [{
                    "span": span,
                    "kind": {"Assign": [
                        {"kind": {"Local": 4}, "ty": pointee},
                        {"Use": [{"Read": pair0_deref}, "No"]}
                    ]}
                }],
                "kind": "Regular",
                "terminator": {"span": span, "kind": "Return"}
            }
        ]
    }))
    .unwrap();
    let dont_look_inside = std::collections::HashSet::new();
    let accum = super::AccumulatorFacts::build(&llbc, &body);
    let root_stack_state = super::RootStackState::new(&llbc);
    let root_stack = super::RootStackAnalyzer::new(&llbc, &root_stack_state);

    let mut fs_lowering = super::Lowering::new(
        &llbc,
        "fixture::partial_reassigned_tuple_param_fs".into(),
        &body,
        crate::HostStaticAddrs::default(),
        &[],
        None,
        &dont_look_inside,
        crate::front::mir::empty_hint_set(),
        tomb,
        &gc_struct_ids,
        super::no_immutable_fields(),
        &raw_alloc,
        &accum,
        &root_stack,
        false,
        false,
    )
    .unwrap();
    let fs_err = fs_lowering
        .lower_framestate(&[false, false, false])
        .expect_err("partial reassignment of ordinary tuple param in framestate must conflict");
    assert!(
        matches!(fs_err, super::LowerError::Unsupported(ref msg) if msg.contains("conflicting MutRef cell layouts")),
        "expected conflicting MutRef cell layouts error from framestate, got {fs_err:?}"
    );

    let mut mono_lowering = super::Lowering::new(
        &llbc,
        "fixture::partial_reassigned_tuple_param_mono".into(),
        &body,
        crate::HostStaticAddrs::default(),
        &[],
        None,
        &dont_look_inside,
        crate::front::mir::empty_hint_set(),
        tomb,
        &gc_struct_ids,
        super::no_immutable_fields(),
        &raw_alloc,
        &accum,
        &root_stack,
        false,
        false,
    )
    .unwrap();
    let pair_dest: Place = serde_json::from_value(pair_place).unwrap();
    let pair_rv: Rvalue = serde_json::from_value(serde_json::json!({
        "Aggregate": ["Tuple", [
            {"Read": {"kind": {"Local": 2}, "ty": mut_ref}},
            {"Const": [{"Integer": {"Signed": ["I64", "2"]}}, i64_ty]}
        ]]
    }))
    .unwrap();
    let mono_err = mono_lowering.lower_assign(1, pair_dest, pair_rv).expect_err(
        "reassigning a live-in ordinary tuple parameter to a cell-bearing tuple must fail closed",
    );
    assert!(
        matches!(mono_err, super::LowerError::Unsupported(ref msg) if msg.contains("conflicting MutRef cell layouts")),
        "expected conflicting MutRef cell layouts error from monotonic assign, got {mono_err:?}"
    );
}

#[test]
fn borrowed_cell_tuple_ref_return_and_nest_fail_closed() {
    use majit_charon_reader::ullbc::{Place, Rvalue};

    let handle = struct_decl(
        1,
        ident_path(&["fixture", "Handle"]),
        serde_json::json!([{
            "name": null,
            "ty": {"RawPtr": [{"Adt": {"id": 2}}, "Mut"]},
            "attr_info": null
        }]),
        true,
    );
    let payload = struct_decl(
        2,
        ident_path(&["fixture", "Payload"]),
        serde_json::json!([]),
        false,
    );
    let llbc = llbc_with_types("fixture", vec![option_enum(0), handle, payload], vec![]);
    let tomb = no_tombstoned_leaves();
    let gc_struct_ids = super::harvest_declared_gc_facts(&llbc).gc_struct_ids();
    let raw_alloc = std::collections::HashSet::<String>::new();
    let span = serde_json::json!({"data": {
        "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
    }});
    let pointee = adt_node(1);
    let mut_ref = serde_json::json!({"Ref": ["Erased", pointee, "Mut"]});
    let i64_ty = interior_i64();
    let tuple_ty = serde_json::json!({
        "Adt": {"builtin": "Tuple", "generics": {"types": [mut_ref.clone(), i64_ty.clone()]}}
    });
    let ref_tuple_ty = serde_json::json!({"Ref": ["Erased", tuple_ty.clone(), "Shared"]});
    let outer_tuple_ty = serde_json::json!({
        "Adt": {"builtin": "Tuple", "generics": {"types": [ref_tuple_ty.clone(), i64_ty.clone()]}}
    });
    let local = |index: u64, name: Option<&str>, ty: &serde_json::Value| {
        serde_json::json!({
            "index": index,
            "name": name,
            "span": span,
            "ty": ty
        })
    };
    let pair_place = serde_json::json!({"kind": {"Local": 2}, "ty": tuple_ty});
    let r_place = serde_json::json!({"kind": {"Local": 3}, "ty": ref_tuple_ty});
    let body: super::Unstructured = serde_json::from_value(serde_json::json!({
        "span": span,
        "locals": {
            "arg_count": 1,
            "locals": [
                local(0, None, &ref_tuple_ty),
                local(1, Some("p"), &mut_ref),
                local(2, Some("pair"), &tuple_ty),
                local(3, Some("r"), &ref_tuple_ty),
                local(4, Some("outer"), &outer_tuple_ty)
            ]
        },
        "body": [{
            "statements": [],
            "kind": "Regular",
            "terminator": {"span": span, "kind": "Return"}
        }]
    }))
    .unwrap();
    let dont_look_inside = std::collections::HashSet::new();
    let accum = super::AccumulatorFacts::build(&llbc, &body);
    let mut lowering = super::Lowering::new(
        &llbc,
        "fixture::borrowed_escape".into(),
        &body,
        crate::HostStaticAddrs::default(),
        &[],
        None,
        &dont_look_inside,
        crate::front::mir::empty_hint_set(),
        tomb,
        &gc_struct_ids,
        super::no_immutable_fields(),
        &raw_alloc,
        &accum,
        &super::RootStackAnalyzer::new(&llbc, &super::RootStackState::new(&llbc)),
        false,
        false,
    )
    .unwrap();
    let pair_dest: Place = serde_json::from_value(pair_place.clone()).unwrap();
    let pair_rv: Rvalue = serde_json::from_value(serde_json::json!({
        "Aggregate": ["Tuple", [
            {"Read": {"kind": {"Local": 1}, "ty": mut_ref}},
            {"Const": [{"Integer": {"Signed": ["I64", "1"]}}, i64_ty]}
        ]]
    }))
    .unwrap();
    lowering
        .lower_assign(0, pair_dest, pair_rv)
        .expect("pair = (p, 1)");
    let r_dest: Place = serde_json::from_value(r_place.clone()).unwrap();
    let r_rv: Rvalue = serde_json::from_value(serde_json::json!({
        "Ref": {"place": pair_place.clone(), "kind": "Shared", "ptr_metadata": null}
    }))
    .unwrap();
    lowering.lower_assign(0, r_dest, r_rv).expect("r = &pair");

    let outer_dest: Place =
        serde_json::from_value(serde_json::json!({"kind": {"Local": 4}, "ty": outer_tuple_ty}))
            .unwrap();
    let outer_rv: Rvalue = serde_json::from_value(serde_json::json!({
        "Aggregate": ["Tuple", [
            {"Read": r_place.clone()},
            {"Const": [{"Integer": {"Signed": ["I64", "2"]}}, i64_ty]}
        ]]
    }))
    .unwrap();
    let nest_err = lowering
        .lower_assign(0, outer_dest, outer_rv)
        .expect_err("nesting &pair inside an aggregate must fail closed");
    assert!(
        matches!(nest_err, super::LowerError::Unsupported(ref msg) if msg.contains("nesting a tuple with GC MutRef cell fields")),
        "unexpected borrowed nest error: {nest_err:?}"
    );

    let ret_dest: Place =
        serde_json::from_value(serde_json::json!({"kind": {"Local": 0}, "ty": ref_tuple_ty}))
            .unwrap();
    let ret_ref_rv: Rvalue = serde_json::from_value(serde_json::json!({
        "Ref": {"place": pair_place, "kind": "Shared", "ptr_metadata": null}
    }))
    .unwrap();
    let ret_err1 = lowering
        .lower_assign(0, ret_dest.clone(), ret_ref_rv)
        .expect_err("_0 = &pair must fail closed");
    assert!(
        matches!(ret_err1, super::LowerError::Unsupported(ref msg) if msg.contains("returning a reference to a tuple with GC MutRef cell fields")),
        "unexpected _0 = &pair error: {ret_err1:?}"
    );

    let ret_move_rv: Rvalue = serde_json::from_value(serde_json::json!({
        "Use": [{"Move": r_place}, "No"]
    }))
    .unwrap();
    let ret_err2 = lowering
        .lower_assign(0, ret_dest, ret_move_rv)
        .expect_err("_0 = move r must fail closed");
    assert!(
        matches!(ret_err2, super::LowerError::Unsupported(ref msg) if msg.contains("returning a reference to a tuple with GC MutRef cell fields")),
        "unexpected _0 = move r error: {ret_err2:?}"
    );
}

#[test]
fn copied_borrow_of_cell_tuple_keeps_deref_cell_and_blocks_escapes() {
    use majit_charon_reader::ullbc::{Place, Rvalue};

    let handle = struct_decl(
        1,
        ident_path(&["fixture", "Handle"]),
        serde_json::json!([{
            "name": null,
            "ty": {"RawPtr": [{"Adt": {"id": 2}}, "Mut"]},
            "attr_info": null
        }]),
        true,
    );
    let payload = struct_decl(
        2,
        ident_path(&["fixture", "Payload"]),
        serde_json::json!([]),
        false,
    );
    let llbc = llbc_with_types("fixture", vec![option_enum(0), handle, payload], vec![]);
    let tomb = no_tombstoned_leaves();
    let gc_struct_ids = super::harvest_declared_gc_facts(&llbc).gc_struct_ids();
    let raw_alloc = std::collections::HashSet::<String>::new();
    let span = serde_json::json!({"data": {
        "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
    }});
    let pointee = adt_node(1);
    let mut_ref = serde_json::json!({"Ref": ["Erased", pointee, "Mut"]});
    let i64_ty = interior_i64();
    let tuple_ty = serde_json::json!({
        "Adt": {"builtin": "Tuple", "generics": {"types": [mut_ref.clone(), i64_ty.clone()]}}
    });
    let ref_tuple_ty = serde_json::json!({"Ref": ["Erased", tuple_ty.clone(), "Shared"]});
    let outer_tuple_ty = serde_json::json!({
        "Adt": {"builtin": "Tuple", "generics": {"types": [ref_tuple_ty.clone(), i64_ty.clone()]}}
    });
    let local = |index: u64, name: Option<&str>, ty: &serde_json::Value| {
        serde_json::json!({
            "index": index,
            "name": name,
            "span": span,
            "ty": ty
        })
    };
    let pair_place = serde_json::json!({"kind": {"Local": 2}, "ty": tuple_ty});
    let r_place = serde_json::json!({"kind": {"Local": 3}, "ty": ref_tuple_ty});
    let r2_place = serde_json::json!({"kind": {"Local": 4}, "ty": ref_tuple_ty});
    let body: super::Unstructured = serde_json::from_value(serde_json::json!({
        "span": span,
        "locals": {
            "arg_count": 1,
            "locals": [
                local(0, None, &ref_tuple_ty),
                local(1, Some("p"), &mut_ref),
                local(2, Some("pair"), &tuple_ty),
                local(3, Some("r"), &ref_tuple_ty),
                local(4, Some("r2"), &ref_tuple_ty),
                local(5, Some("outer"), &outer_tuple_ty)
            ]
        },
        "body": [{
            "statements": [],
            "kind": "Regular",
            "terminator": {"span": span, "kind": "Return"}
        }]
    }))
    .unwrap();
    let dont_look_inside = std::collections::HashSet::new();
    let accum = super::AccumulatorFacts::build(&llbc, &body);
    let mut lowering = super::Lowering::new(
        &llbc,
        "fixture::copied_borrow_escape".into(),
        &body,
        crate::HostStaticAddrs::default(),
        &[],
        None,
        &dont_look_inside,
        crate::front::mir::empty_hint_set(),
        tomb,
        &gc_struct_ids,
        super::no_immutable_fields(),
        &raw_alloc,
        &accum,
        &super::RootStackAnalyzer::new(&llbc, &super::RootStackState::new(&llbc)),
        false,
        false,
    )
    .unwrap();
    let pair_dest: Place = serde_json::from_value(pair_place.clone()).unwrap();
    let pair_rv: Rvalue = serde_json::from_value(serde_json::json!({
        "Aggregate": ["Tuple", [
            {"Read": {"kind": {"Local": 1}, "ty": mut_ref}},
            {"Const": [{"Integer": {"Signed": ["I64", "1"]}}, i64_ty]}
        ]]
    }))
    .unwrap();
    lowering
        .lower_assign(0, pair_dest, pair_rv)
        .expect("pair = (p, 1)");
    let r_dest: Place = serde_json::from_value(r_place.clone()).unwrap();
    let r_rv: Rvalue = serde_json::from_value(serde_json::json!({
        "Ref": {"place": pair_place, "kind": "Shared", "ptr_metadata": null}
    }))
    .unwrap();
    lowering.lower_assign(0, r_dest, r_rv).expect("r = &pair");
    let r2_dest: Place = serde_json::from_value(r2_place.clone()).unwrap();
    let r2_rv: Rvalue = serde_json::from_value(serde_json::json!({
        "Use": [{"Read": r_place}, "No"]
    }))
    .unwrap();
    lowering
        .lower_assign(0, r2_dest, r2_rv)
        .expect("r2 = copy r");

    let deref_r2: Place = serde_json::from_value(serde_json::json!({
        "kind": {"Projection": [r2_place.clone(), "Deref"]},
        "ty": tuple_ty
    }))
    .unwrap();
    assert!(
        lowering.tuple_place_cell_fields(&deref_r2).contains(0),
        "*r2 must preserve MutRef cell field 0 provenance across r2 = copy r"
    );

    let ret_dest: Place =
        serde_json::from_value(serde_json::json!({"kind": {"Local": 0}, "ty": ref_tuple_ty}))
            .unwrap();
    let ret_copy_rv: Rvalue = serde_json::from_value(serde_json::json!({
        "Use": [{"Read": r2_place.clone()}, "No"]
    }))
    .unwrap();
    let ret_err = lowering
        .lower_assign(0, ret_dest, ret_copy_rv)
        .expect_err("_0 = copy r2 must fail closed");
    assert!(
        matches!(ret_err, super::LowerError::Unsupported(ref msg) if msg.contains("returning a reference to a tuple with GC MutRef cell fields")),
        "unexpected _0 = copy r2 error: {ret_err:?}"
    );

    let outer_dest: Place =
        serde_json::from_value(serde_json::json!({"kind": {"Local": 5}, "ty": outer_tuple_ty}))
            .unwrap();
    let outer_rv: Rvalue = serde_json::from_value(serde_json::json!({
        "Aggregate": ["Tuple", [
            {"Read": r2_place},
            {"Const": [{"Integer": {"Signed": ["I64", "2"]}}, i64_ty]}
        ]]
    }))
    .unwrap();
    let nest_err = lowering
        .lower_assign(0, outer_dest, outer_rv)
        .expect_err("nesting copy r2 inside an aggregate must fail closed");
    assert!(
        matches!(nest_err, super::LowerError::Unsupported(ref msg) if msg.contains("nesting a tuple with GC MutRef cell fields")),
        "unexpected copied-borrow nest error: {nest_err:?}"
    );
}

fn harvested_value_type_kind(ty: &ValueType) -> char {
    match ty {
        ValueType::Int
        | ValueType::Unsigned
        | ValueType::Bool
        | ValueType::SingleFloat
        | ValueType::Int128
        | ValueType::UInt128 => 'i',
        ValueType::Float => 'f',
        ValueType::Void => 'v',
        ValueType::Ref(_) | ValueType::Str | ValueType::StringBuilder => 'r',
        ValueType::Unknown | ValueType::State => '?',
    }
}

fn harvested_var_kind(graph: &FunctionGraph, var: &Variable) -> char {
    harvested_var_kind_depth(graph, var, 0)
}

fn harvested_var_kind_depth(graph: &FunctionGraph, var: &Variable, depth: u32) -> char {
    match FunctionGraph::concretetype_of(var) {
        crate::codewriter::type_state::ConcreteType::Signed => return 'i',
        crate::codewriter::type_state::ConcreteType::GcRef => return 'r',
        crate::codewriter::type_state::ConcreteType::Float => return 'f',
        crate::codewriter::type_state::ConcreteType::Void => return 'v',
        crate::codewriter::type_state::ConcreteType::Unknown => {}
    }
    for block in &graph.blocks {
        for op in &block.operations {
            if op.result.as_ref() != Some(var) {
                continue;
            }
            return match &op.kind {
                OpKind::Input { ty, .. }
                | OpKind::Call { result_ty: ty, .. }
                | OpKind::FieldRead { ty, .. } => harvested_value_type_kind(ty),
                OpKind::New { .. } => 'r',
                OpKind::ConstInt(_) | OpKind::ConstUInt(_) | OpKind::ConstBool(_) => 'i',
                OpKind::ConstFloat(_) => 'f',
                _ => '?',
            };
        }
    }
    if depth >= 8 {
        return '?';
    }
    for block in &graph.blocks {
        let Some(slot) = block.inputargs.iter().position(|a| a == var) else {
            continue;
        };
        let mut incoming: Option<char> = None;
        let mut saw = false;
        for pred in &graph.blocks {
            for exit in &pred.exits {
                if exit.target != block.id {
                    continue;
                }
                let Some(arg) = exit.args.get(slot) else {
                    continue;
                };
                let k = match arg {
                    LinkArg::Value(src) => harvested_var_kind_depth(graph, src, depth + 1),
                    LinkArg::Const(_) => '?',
                };
                saw = true;
                match incoming {
                    None => incoming = Some(k),
                    Some(prev) if prev == k => {}
                    Some(_) => return '?',
                }
            }
        }
        if saw {
            return incoming.unwrap_or('?');
        }
    }
    '?'
}

fn harvested_link_arg_kind(graph: &FunctionGraph, arg: &LinkArg) -> char {
    match arg {
        LinkArg::Value(var) => harvested_var_kind(graph, var),
        LinkArg::Const(_) => '?',
    }
}

fn harvested_call_target_is_index_of(target: &CallTarget) -> bool {
    match target {
        CallTarget::FunctionPath { segments, .. } => {
            segments.iter().any(|seg| seg.contains("index_of"))
        }
        CallTarget::Method { name, .. } => name.contains("index_of"),
        _ => false,
    }
}

/// `w_dict_delitem_object_strategy_checked` leftover `index_of` keeps the
/// `ObjectKey` pointer (`backendopt/malloc.py`: a malloc whose pointer is
/// a call argument is not removed). Callee inputargs are entries + key.
#[test]
fn harvested_w_dict_delitem_index_of_keeps_object_key_pointer() {
    let path = crate::runtime_names::artifacts::OBJECT_ULLBC;
    let llbc = crate::test_support::load_ullbc(path);
    let program = crate::test_support::build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
        std::slice::from_ref(llbc),
        crate::HostStaticAddrs::default(),
        &["dictmultiobject"],
        &[
            "w_dict_delitem_object_strategy_checked",
            "index_of",
            "object_key_for_checked",
        ],
    )
    .expect("harvest w_dict_delitem_object_strategy_checked");
    let mut callee_kinds: Option<Vec<char>> = None;
    let mut caller_calls: Vec<(String, Vec<char>)> = Vec::new();
    for f in &program.functions {
        let Some(graph) = f.lazy_graph().get() else {
            continue;
        };
        let leaf = crate::front::clause_spec::unspecialized_leaf(
            f.name.rsplit("::").next().unwrap_or(f.name.as_str()),
        );
        if leaf.contains("index_of") {
            let kinds: Vec<char> = graph
                .blocks
                .first()
                .map(|block| {
                    block
                        .inputargs
                        .iter()
                        .map(|arg| harvested_var_kind(graph, arg))
                        .collect()
                })
                .unwrap_or_default();
            if graph.name.contains("ObjectKey") || callee_kinds.is_none() {
                callee_kinds = Some(kinds);
            }
        }
        if leaf.contains("object_key_for_checked") {
            for op in graph.blocks.iter().flat_map(|block| &block.operations) {
                if let OpKind::FieldWrite { field, .. } = &op.kind {
                    assert!(
                        !field.name.contains("__pos_0.hash") && !field.name.contains("__pos_0.obj"),
                        "{} must not inline ObjectKey into Result (`lltype.GcStruct` / `backendopt/malloc.py`); field={}",
                        f.name,
                        field.name
                    );
                }
            }
            assert!(
                !graph.blocks.iter().flat_map(|block| &block.operations).any(
                    |op| matches!(&op.kind, OpKind::New { owner, .. } if owner.ends_with("ObjectKey"))
                ),
                "ObjectKey is a pointer wrapper and has no allocation"
            );
        }
        if !leaf.contains("w_dict_delitem_object_strategy_checked") {
            continue;
        }
        for op in graph.blocks.iter().flat_map(|block| &block.operations) {
            let OpKind::Call { target, args, .. } = &op.kind else {
                continue;
            };
            if !harvested_call_target_is_index_of(target) {
                continue;
            }
            let kinds: Vec<char> = args
                .iter()
                .map(|arg| harvested_link_arg_kind(graph, arg))
                .collect();
            caller_calls.push((f.name.clone(), kinds));
        }
    }
    let callee_kinds = callee_kinds.expect("harvested index_of inputargs");
    assert!(
        !caller_calls.is_empty(),
        "harvested index_of call in w_dict_delitem_object_strategy_checked, functions={}",
        program.functions.len()
    );
    for (name, kinds) in &caller_calls {
        assert_eq!(
            kinds, &callee_kinds,
            "{name} index_of args {kinds:?} must match callee inputargs {callee_kinds:?}"
        );
    }
}

/// `W_ListObject.int_items` is the inlined `IntArray` STRUCT (`rlist.py`
/// LIST length / items). A Result payload is a `Ptr`
/// (`register_ref_enum_instantiation_rows`); a nested field still
/// inlines so `fielddescrof` can `getattr` `int_items.len`.
#[test]
fn harvested_w_list_int_items_is_inlined_int_array() {
    let path = crate::runtime_names::artifacts::OBJECT_ULLBC;
    let llbc = crate::test_support::load_ullbc(path);
    let program =
        crate::test_support::build_semantic_program_from_llbcs_with_static_addrs_and_module_paths(
            std::slice::from_ref(llbc),
            crate::HostStaticAddrs::default(),
            &["listobject", "int_array"],
        )
        .expect("harvest W_ListObject / IntArray");
    let ty = ["listobject::W_ListObject", "W_ListObject"]
        .into_iter()
        .find_map(|owner| program.struct_fields.field_type(owner, "int_items"))
        .expect("W_ListObject.int_items is harvested");
    assert!(
        !ty.starts_with('*') && !ty.starts_with('&'),
        "int_items is an inlined IntArray, not a malloc Ptr; ty={ty}"
    );
    let leaf = ty.rsplit("::").next().unwrap_or(ty);
    assert_eq!(
        leaf, "IntArray",
        "int_items field type is IntArray, got {ty}"
    );
}
