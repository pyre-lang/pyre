use super::FieldInteriorDictKey;
use crate::front::mir::tests::fixture_llbc;

/// `pairtype(InteriorPtrRepr, InteriorPtrRepr).convert_from_to` compares
/// the full Repr (`InteriorPtrRepr.__init__`: `_ptrtype`, `parentptrtype`,
/// `resulttype`, offsets). `owner_id` is the concrete layout
/// (`resolve_adt_field`); class root + name alone is not the key.
#[test]
fn field_interior_dict_key_uses_owner_id_field_and_type() {
    let i64_id = majit_ir::descr::StructId::from_canonical_spelling("fixture::Holder<i64>");
    let f64_id = majit_ir::descr::StructId::from_canonical_spelling("fixture::Holder<f64>");
    assert_ne!(
        i64_id, f64_id,
        "Holder<i64> and Holder<f64> must mint distinct layout ids"
    );
    let key = |owner_id: Option<majit_ir::descr::StructId>| FieldInteriorDictKey {
        owner_id,
        owner_fallback: "fixture::Holder".to_string(),
        owner_def_id: None,
        owner_generics: crate::front::repr_binding::empty_generic_args(),
        field_name: "field".to_string(),
        field_ty: "i64".to_string(),
    };
    let same_layout = key(Some(i64_id));
    assert_eq!(same_layout, key(Some(i64_id)));
    assert_ne!(
        key(Some(i64_id)),
        key(Some(f64_id)),
        "same root + field name + field type, different owner_id"
    );
    assert_ne!(
        key(Some(i64_id)),
        key(None),
        "a concrete layout is not the opaque fallback"
    );
    assert_eq!(key(None), key(None));
    let other_ty = FieldInteriorDictKey {
        owner_id: Some(i64_id),
        owner_fallback: "fixture::Holder".to_string(),
        owner_def_id: None,
        owner_generics: crate::front::repr_binding::empty_generic_args(),
        field_name: "field".to_string(),
        field_ty: "f64".to_string(),
    };
    assert_ne!(key(Some(i64_id)), other_ty);
    fn hash_of(k: &FieldInteriorDictKey) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        k.hash(&mut hasher);
        hasher.finish()
    }
    assert_eq!(hash_of(&same_layout), hash_of(&key(Some(i64_id))));
    assert_eq!(hash_of(&key(None)), hash_of(&key(None)));
}

#[test]
fn liveness_marks_loop_carried_index_local_as_live_in() {
    use majit_charon_reader::ullbc::Unstructured;
    // A self-loop whose only read of the loop-carried local `_2` is
    // as an `Index` offset (`_3 = _1[_2]`); `_2` is redefined on the
    // back edge from `_3`, so it is never read as a plain operand.
    // The index offset lives in the projection element, not in the
    // projected place's `inner`, so a liveness pass that descends
    // only into `inner` misses it: `_2` is not marked live-in at the
    // loop block, the monotonic lowering mints no block inputarg for
    // it, and the loop-header read fails loud as an uninitialised
    // local (#176).  `mark_projection_index_offset_use` closes the
    // gap — assert `_2` is live-in at bb1.
    let span = || {
        serde_json::json!({
            "data": {
                "file_id": 0,
                "beg": {"line": 0, "col": 0},
                "end": {"line": 0, "col": 0}
            },
            "generated_from_span": null
        })
    };
    let ty = || serde_json::json!({"Deduplicated": 0});
    let place_local = |i: u64| serde_json::json!({"kind": {"Local": i}, "ty": ty()});
    let copy_local = |i: u64| serde_json::json!({"Read": place_local(i)});
    let local = |i: u64| serde_json::json!({"index": i, "name": null, "span": span(), "ty": ty()});
    let stmt = |kind: serde_json::Value| serde_json::json!({"kind": kind, "comments_before": [], "span": span()});
    // bb0:  _2 = const 0;  goto bb1
    let bb0 = serde_json::json!({
        "statements": [stmt(serde_json::json!({
            "Assign": [place_local(2), {"Use": [{"Const": null}, "No"]}]
        }))],
        "kind": "Regular",
        "terminator": {"kind": {"Goto": {"target": 1}}}
    });
    // bb1:  _3 = _1[_2];  _2 = _3;  goto bb1   (self-loop)
    let read_index = stmt(serde_json::json!({
        "Assign": [
            place_local(3),
            {"Use": [{"Read": {
                "kind": {"Projection": [
                    place_local(1),
                    {"Index": {"offset": copy_local(2), "from_end": false}}
                ]},
                "ty": ty()
            }}, "No"]}
        ]
    }));
    let carry = stmt(serde_json::json!({
        "Assign": [place_local(2), {"Use": [copy_local(3), "No"]}]
    }));
    let bb1 = serde_json::json!({
        "statements": [read_index, carry],
        "kind": "Regular",
        "terminator": {"kind": {"Goto": {"target": 1}}}
    });
    let body_json = serde_json::json!({
        "span": span(),
        "locals": {
            "arg_count": 1,
            "locals": [local(0), local(1), local(2), local(3)]
        },
        "body": [bb0, bb1]
    });
    let body: Unstructured =
        serde_json::from_value(body_json).expect("fixture Unstructured parses");
    // Base dataflow only: this case is closed by
    // `mark_projection_index_offset_use` in the statement scan, not by
    // the index-write `extra_live` set, so pass an empty extra_live.
    let no_cells = bit_set::BitSet::new();
    let live = super::compute_mir_liveness(
        &fixture_llbc(),
        &body,
        &[],
        &bit_set::BitSet::new(),
        &no_cells,
    );
    assert!(
        live[1].contains(2),
        "loop-carried index local _2 must be live-in at the loop block bb1"
    );
    // Sanity: the array base _1 (read as the projection inner) is
    // also live-in, and the throwaway temp _3 (defined before its
    // only use within bb1) is not.
    assert!(live[1].contains(1), "array base _1 must be live-in at bb1");
    assert!(
        !live[1].contains(3),
        "temp _3 is block-local, not live-in at bb1"
    );
}

#[test]
fn liveness_marks_offset_bytes_local_as_live_in() {
    use majit_charon_reader::ullbc::Unstructured;
    // `_2` is defined in bb0 and read only as `Offset.bytes` in bb1
    // (`_3 = (*_1).offset(_2)`).  The byte count lives in the
    // projection element, not in `inner`, so a liveness pass that
    // only walks `Index.offset` misses it: `_2` is not a live-in of
    // bb1 and lowering mints no block inputarg.  Upstream
    // `_compute_liveness_must_continue` marks every register
    // argument alive.  `mark_projection_index_offset_use` must
    // treat `Offset.bytes` like `Index.offset`.
    let span = || {
        serde_json::json!({
            "data": {
                "file_id": 0,
                "beg": {"line": 0, "col": 0},
                "end": {"line": 0, "col": 0}
            },
            "generated_from_span": null
        })
    };
    let ty = || serde_json::json!({"Deduplicated": 0});
    let place_local = |i: u64| serde_json::json!({"kind": {"Local": i}, "ty": ty()});
    let copy_local = |i: u64| serde_json::json!({"Read": place_local(i)});
    let local = |i: u64| serde_json::json!({"index": i, "name": null, "span": span(), "ty": ty()});
    let stmt = |kind: serde_json::Value| serde_json::json!({"kind": kind, "comments_before": [], "span": span()});
    let bb0 = serde_json::json!({
        "statements": [stmt(serde_json::json!({
            "Assign": [place_local(2), {"Use": [{"Const": null}, "No"]}]
        }))],
        "kind": "Regular",
        "terminator": {"kind": {"Goto": {"target": 1}}}
    });
    let read_offset = stmt(serde_json::json!({
        "Assign": [
            place_local(3),
            {"Use": [{"Read": {
                "kind": {"Projection": [
                    place_local(1),
                    {"Offset": {"bytes": copy_local(2), "in_bounds": true, "ty_is_sized": true}}
                ]},
                "ty": ty()
            }}, "No"]}
        ]
    }));
    let bb1 = serde_json::json!({
        "statements": [read_offset],
        "kind": "Regular",
        "terminator": {"kind": "Return"}
    });
    let body_json = serde_json::json!({
        "span": span(),
        "locals": {
            "arg_count": 1,
            "locals": [local(0), local(1), local(2), local(3)]
        },
        "body": [bb0, bb1]
    });
    let body: Unstructured =
        serde_json::from_value(body_json).expect("fixture Unstructured parses");
    let no_cells = bit_set::BitSet::new();
    let live = super::compute_mir_liveness(
        &fixture_llbc(),
        &body,
        &[],
        &bit_set::BitSet::new(),
        &no_cells,
    );
    assert!(
        live[1].contains(2),
        "Offset.bytes local _2 must be live-in at bb1"
    );
    assert!(
        live[1].contains(1),
        "pointer base _1 must be live-in at bb1"
    );
    assert!(
        !live[1].contains(3),
        "temp _3 is block-local, not live-in at bb1"
    );
}

/// Loop-header `merge_reprs_from` only considers slots in the header
/// entry state (`FrameState.union` kills undefined locals). A dead
/// temporary present only on the latch is not `NonInterior`.
#[test]
fn loop_repr_merge_kills_absent_header_slots() {
    use super::{LocalValue, PackedFrameState};
    use crate::flowspace::model::Variable;
    use crate::model::FrameState;

    let header_live = Variable::new();
    let pred_word = Variable::new();
    let latch_word = Variable::new();
    let dead_addr = Variable::new();

    let mut header = PackedFrameState::pack_seed(FrameState {
        entries: vec![Some(header_live), None, None],
        ..Default::default()
    });
    let pred = PackedFrameState::pack_exit(
        FrameState {
            entries: vec![Some(pred_word.clone()), None, None],
            ..Default::default()
        },
        &[Some(LocalValue::One(pred_word)), None, None],
    );
    header
        .merge_reprs_from(&pred, &std::cell::Cell::new(false))
        .expect("first complete predecessor of the live header slot");

    let latch = PackedFrameState::pack_exit(
        FrameState {
            entries: vec![Some(latch_word.clone()), None, Some(dead_addr.clone())],
            ..Default::default()
        },
        &[
            Some(LocalValue::One(latch_word)),
            None,
            Some(LocalValue::ScalarAddress(
                dead_addr,
                super::ScalarAddressKind::Raw,
            )),
        ],
    );
    header
        .merge_reprs_from(&latch, &std::cell::Cell::new(false))
        .expect("absent header slot is killed, not NonInterior vs ScalarAddress");
}

#[test]
fn impossible_one_is_the_provisional_word() {
    // `s_ImpossibleValue` is the identity of union. Whole-function
    // `BlockedInference` at a consume deadlocks mutual recursion
    // (`processblock` / `blocked_blocks` keep the base-case flowing).
    // Per-block `reflowfromposition` is Codex §3.2; until that lands the
    // word stays so a provisional graph can finish (`LocalValue::one`).
    let var = crate::flowspace::model::Variable::named("x");
    let slot = super::LocalValue::Impossible(var.clone());
    assert_eq!(slot.one().expect("provisional word").id(), var.id());
    assert_eq!(slot.link_word().id(), var.id());
}

fn extra_live_for(llbc: &majit_charon_reader::Llbc, name: &str) -> Vec<Vec<usize>> {
    let fd = llbc
        .local_fn(name)
        .unwrap_or_else(|| panic!("missing {name}"));
    let body = fd
        .unstructured_shared()
        .unwrap_or_else(|| panic!("{name} body"));
    let gc_struct_ids = crate::front::mir::harvest_declared_gc_facts(llbc).gc_struct_ids();
    super::compute_index_write_extra_live(&body, llbc, &gc_struct_ids, None)
}

#[test]
fn array_index_mut_captured_operands_do_not_keep_source_locals_live() {
    for (llbc, name) in [
        (
            crate::front::mir::tests::builtin_array_index_mut_stable_llbc(),
            "array_index_mut_stable",
        ),
        (
            crate::front::mir::tests::builtin_array_index_mut_reassigned_index_llbc(),
            "array_index_mut_reassign_index",
        ),
    ] {
        let extra = extra_live_for(&llbc, name);
        for (bb, locals) in extra.iter().enumerate() {
            assert!(
                locals.is_empty(),
                "{name} bb{bb} must not keep source base/index locals extra-live; extra={locals:?}"
            );
        }
    }
}

#[test]
fn packed_framestate_tuple_cells_union_and_loop_merge() {
    use super::{LocalValue, PackedFrameState};
    use crate::flowspace::model::Variable;
    use crate::front::mir::lltype::{TupleCellFields, TupleCellProvenance};
    use crate::model::FrameState;

    let mut cell0 = TupleCellFields::Empty;
    cell0.insert(0);
    let cell_prov = TupleCellProvenance::direct(cell0);

    let v1 = Variable::new();
    let v2 = Variable::new();
    let v3 = Variable::new();

    let fs_cell = PackedFrameState::pack_exit_with_tuple_cells(
        FrameState {
            entries: vec![Some(v1.clone()), None],
            ..Default::default()
        },
        &[Some(LocalValue::One(v1)), None],
        &[Some(cell_prov.clone()), None],
    );
    let fs_cell_same = PackedFrameState::pack_exit_with_tuple_cells(
        FrameState {
            entries: vec![Some(v2.clone()), None],
            ..Default::default()
        },
        &[Some(LocalValue::One(v2)), None],
        &[Some(cell_prov.clone()), None],
    );
    let fs_plain = PackedFrameState::pack_exit_with_tuple_cells(
        FrameState {
            entries: vec![Some(v3.clone()), None],
            ..Default::default()
        },
        &[Some(LocalValue::One(v3.clone())), None],
        &[None, None],
    );

    let merged_entries = vec![Some(Variable::new()), None];
    let agreed = fs_cell
        .union_tuple_cells_for_entries(&fs_cell_same, &merged_entries)
        .expect("matching tuple cell provenance merges cleanly");
    assert_eq!(agreed, vec![(0, cell_prov.clone())]);

    let conflict = fs_plain
        .union_tuple_cells_for_entries(&fs_cell, &merged_entries)
        .expect_err("plain vs cell-bearing tuple provenance must conflict");
    assert_eq!(conflict.0, 0);

    let mut loop_header = PackedFrameState::pack_seed(FrameState {
        entries: vec![Some(v3), None],
        ..Default::default()
    });
    loop_header
        .merge_tuple_cells_from(&fs_plain)
        .expect("forward plain edge establishes plain layout");
    let loop_conflict = loop_header
        .merge_tuple_cells_from(&fs_cell)
        .expect_err("cell-bearing latch against plain forward edge must conflict");
    assert_eq!(loop_conflict.0, 0);
}

fn dummy_interior() -> super::InteriorMerge {
    use majit_charon_reader::ullbc::{Place, PlaceKind, TyRef};
    super::InteriorMerge::Interior(std::rc::Rc::new(super::FieldInteriorRepr {
        dict_key: FieldInteriorDictKey {
            owner_id: None,
            owner_fallback: "T".to_string(),
            owner_def_id: None,
            owner_generics: crate::front::repr_binding::empty_generic_args(),
            field_name: "f".to_string(),
            field_ty: "i64".to_string(),
        },
        place: Place {
            kind: PlaceKind::Local(0),
            ty: TyRef::Other(serde_json::json!("i64").into()),
        },
    }))
}

#[test]
fn interior_union_absorbs_impossible_truth_table() {
    use super::{InteriorMerge, ScalarAddressKind, interior_union_absorbs_impossible};
    let interior = dummy_interior();
    let raw = InteriorMerge::ScalarAddress(ScalarAddressKind::Raw);
    let exposed = InteriorMerge::ScalarAddress(ScalarAddressKind::Interior);
    let pairs: &[(&InteriorMerge, &InteriorMerge, bool)] = &[
        (&InteriorMerge::Impossible, &InteriorMerge::Unseen, false),
        (
            &InteriorMerge::Impossible,
            &InteriorMerge::Impossible,
            false,
        ),
        (
            &InteriorMerge::Impossible,
            &InteriorMerge::NonInterior,
            false,
        ),
        (&InteriorMerge::Impossible, &interior, true),
        (&InteriorMerge::Impossible, &raw, true),
        (&InteriorMerge::Impossible, &exposed, true),
        (&InteriorMerge::Unseen, &interior, false),
        (&InteriorMerge::NonInterior, &raw, false),
        (&interior, &raw, false),
        (&raw, &exposed, false),
        (&InteriorMerge::Unseen, &InteriorMerge::Unseen, false),
    ];
    for (i, (a, b, want)) in pairs.iter().enumerate() {
        assert_eq!(
            interior_union_absorbs_impossible(a, b),
            *want,
            "interior pair {i}"
        );
        assert_eq!(
            interior_union_absorbs_impossible(b, a),
            *want,
            "interior pair {i} swapped"
        );
    }
}
