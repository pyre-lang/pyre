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
        container: false,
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
        container: false,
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
        &bit_set::BitSet::new(),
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
        &bit_set::BitSet::new(),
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

/// The scope exit of a window local is a use only where some path has
/// assigned it: bb2 is the arm that leaves the scope before the assignment,
/// bb3 follows the assignment, and bb4 joins both arms of a second switch.
#[test]
fn storage_dead_of_an_unassigned_window_is_not_a_use() {
    use majit_charon_reader::ullbc::Unstructured;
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
    let local = |i: u64| serde_json::json!({"index": i, "name": null, "span": span(), "ty": ty()});
    let stmt = |kind: serde_json::Value| serde_json::json!({"kind": kind, "comments_before": [], "span": span()});
    let assign = |i: u64| {
        stmt(serde_json::json!({
            "Assign": [place_local(i), {"Use": [{"Const": null}, "No"]}]
        }))
    };
    let dead = |i: u64| stmt(serde_json::json!({"StorageDead": i}));
    let switch = |a: u64, b: u64| {
        serde_json::json!({"Switch": {
            "discr": {"Read": place_local(1)},
            "targets": {"If": [a, b]}
        }})
    };
    let goto = |target: u64| serde_json::json!({"Goto": {"target": target}});
    let bb = |statements: Vec<serde_json::Value>, terminator: serde_json::Value| {
        serde_json::json!({
            "statements": statements,
            "kind": "Regular",
            "terminator": {"kind": terminator}
        })
    };
    let body: Unstructured = serde_json::from_value(serde_json::json!({
        "span": span(),
        "locals": {
            "arg_count": 1,
            "locals": [local(0), local(1), local(2), local(3)]
        },
        "body": [
            bb(vec![], switch(1, 2)),
            bb(vec![assign(2)], switch(3, 5)),
            bb(vec![dead(2)], serde_json::json!("Return")),
            bb(vec![dead(2), dead(2)], serde_json::json!("Return")),
            bb(vec![dead(3)], serde_json::json!("Return")),
            bb(vec![dead(2)], switch(6, 4)),
            bb(vec![assign(3)], goto(4)),
        ]
    }))
    .expect("fixture Unstructured parses");
    let owner_shadow = [None, Some(4), Some(5), Some(6)];
    let extra = super::window_owner_storage_dead_extra_live(&fixture_llbc(), &body, &owner_shadow);
    assert!(
        extra[2].is_empty(),
        "bb2 never sees a value of _2: {extra:?}"
    );
    assert_eq!(extra[3], [2], "one scope exit ends the value of _2");
    assert_eq!(extra[5], [2]);
    assert_eq!(
        extra[4],
        [3],
        "a path that assigned _3 still owes its owner a keepalive at the join"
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
    let pred = PackedFrameState::pack_exit_with_tuple_cells(
        FrameState {
            entries: vec![Some(pred_word.clone()), None, None],
            ..Default::default()
        },
        &[Some(LocalValue::One(pred_word)), None, None],
        &[],
    );
    header
        .merge_reprs_from(&pred, &std::cell::Cell::new(false))
        .expect("first complete predecessor of the live header slot");

    let latch = PackedFrameState::pack_exit_with_tuple_cells(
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
        &[],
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
        .merge_tuple_cells_from(&fs_plain, false)
        .expect("forward plain edge establishes plain layout");
    let loop_conflict = loop_header
        .merge_tuple_cells_from(&fs_cell, true)
        .expect_err("cell-bearing latch against plain forward edge must conflict");
    assert_eq!(loop_conflict.0, 0);
}

/// A one-slot exit state whose local 0 is a tuple with one cell.
fn tuple_exit(copy_outs: super::FnFamilyArgsCopyOuts) -> super::PackedFrameState {
    let mut fields = super::TupleCellFields::Empty;
    fields.insert(0);
    let word = crate::flowspace::model::Variable::new();
    super::PackedFrameState::pack_exit_with_tuple_cells(
        crate::model::FrameState {
            entries: vec![Some(word.clone())],
            ..Default::default()
        },
        &[Some(super::LocalValue::One(word))],
        &[Some(super::TupleCellProvenance {
            copy_outs,
            ..super::TupleCellProvenance::direct(fields)
        })],
    )
}

fn built_copy_outs(local: usize) -> super::FnFamilyArgsCopyOuts {
    super::FnFamilyArgsCopyOuts::Built(std::rc::Rc::from(vec![super::FnFamilyArgsCapture {
        index: 0,
        root: "MutRef<Handle>".to_string(),
        target: super::FnFamilyArgsCopyTarget::Local(local),
    }]))
}

#[test]
fn packed_framestate_tuple_copy_outs_keep_equal_items() {
    use super::FnFamilyArgsCopyOuts::{Conflict, None as Existing};

    let entries = vec![Some(crate::flowspace::model::Variable::new())];
    let built = built_copy_outs(1);
    // The same item, wrapped by another construction.
    let rebuilt = built_copy_outs(1);
    let other = built_copy_outs(2);
    for (left, right, expected) in [
        (built.clone(), built.clone(), built.clone()),
        (built.clone(), rebuilt.clone(), built.clone()),
        (built.clone(), other.clone(), Conflict),
        (built.clone(), Existing, Conflict),
        (Conflict, built.clone(), Conflict),
        (Existing, Existing, Existing),
    ] {
        let merged = tuple_exit(left)
            .union_tuple_cells_for_entries(&tuple_exit(right), &entries)
            .expect("the layouts agree");
        assert_eq!(merged[0].1.copy_outs, expected);
    }

    let mut header = tuple_exit(built.clone());
    header
        .merge_tuple_cells_from(&tuple_exit(rebuilt), true)
        .expect("a latch that wraps the same item changes nothing");
    header
        .merge_tuple_cells_from(&tuple_exit(other.clone()), true)
        .expect_err("the lowered body copied out to the first item's place");
    header
        .merge_tuple_cells_from(&tuple_exit(other), false)
        .expect("a forward edge merges before the body is lowered");
    assert_eq!(header.tuple_cells[0].1.copy_outs, Conflict);
}

/// A one-slot exit state whose local 0 borrows `referent`.
fn borrow_exit(referent: Option<super::BorrowReferent>) -> super::PackedFrameState {
    let word = crate::flowspace::model::Variable::new();
    super::PackedFrameState::pack_exit_with_tuple_cells(
        crate::model::FrameState {
            entries: vec![Some(word.clone())],
            ..Default::default()
        },
        &[Some(super::LocalValue::One(word))],
        &[],
    )
    .with_borrow_referents(&[referent])
}

fn borrow_seed() -> super::PackedFrameState {
    super::PackedFrameState::pack_seed(crate::model::FrameState {
        entries: vec![Some(crate::flowspace::model::Variable::new())],
        ..Default::default()
    })
}

/// `&mut <local>`, or `&mut (*<local>).0` with the captured value of `local`.
fn borrow_of(
    local: u64,
    captured: Option<&crate::flowspace::model::Variable>,
) -> Option<super::BorrowReferent> {
    let ty = serde_json::json!({"Scalar": "Bool"});
    let whole = serde_json::json!({"kind": {"Local": local}, "ty": ty});
    let place = if captured.is_some() {
        serde_json::json!({
            "kind": {"Projection": [
                {"kind": {"Projection": [whole, "Deref"]}, "ty": ty},
                {"Field": [null, 0]}
            ]},
            "ty": ty
        })
    } else {
        whole
    };
    Some(super::BorrowReferent::Place {
        place: serde_json::from_value(place).unwrap(),
        locals: captured
            .map(|var| super::CapturedLocal {
                local: local as usize,
                value: super::LocalValue::One(var.clone()),
                referent: None,
            })
            .into_iter()
            .collect(),
    })
}

fn borrow_name(state: &super::PackedFrameState) -> &'static str {
    match state.borrow_referent_merge(0) {
        None => "unseen",
        Some(super::BorrowReferent::SelfWord) => "word",
        Some(super::BorrowReferent::Cell) => "cell",
        Some(super::BorrowReferent::Place { .. }) => "place",
        Some(super::BorrowReferent::Conflict) => "conflict",
    }
}

#[test]
fn borrow_referent_union_keeps_equal_places_and_marks_unequal_ones() {
    use super::BorrowReferent::{Cell, Conflict, SelfWord};
    let (p, q) = (
        crate::flowspace::model::Variable::new(),
        crate::flowspace::model::Variable::new(),
    );
    let union = |left, right, live: bool| {
        let left = borrow_exit(left);
        let merged = vec![Some(crate::flowspace::model::Variable::new())];
        left.union_borrow_referents_for_entries(&borrow_exit(right), &merged, |_| live)
            .map(|column| {
                let mut state = borrow_exit(None);
                state.borrow_referents = column;
                borrow_name(&state)
            })
    };
    let one = |local| borrow_of(local, None);
    assert_eq!(union(one(1), one(1), true), Ok("place"));
    assert_eq!(union(one(1), one(2), true), Ok("conflict"));
    assert_eq!(union(one(1), None, true), Ok("conflict"));
    assert_eq!(union(Some(SelfWord), None, true), Ok("word"));
    assert_eq!(union(Some(Conflict), one(1), true), Ok("conflict"));
    // The same spelling through two values of `p` is two places.
    let through = |var| borrow_of(1, Some(var));
    assert_eq!(union(through(&p), through(&p), true), Ok("place"));
    assert_eq!(union(through(&p), through(&q), true), Ok("conflict"));
    // Two fields of one owner are one word but two places.
    let through_field = |field| {
        let super::InteriorMerge::Interior(repr) = interior_of_field(field) else {
            panic!("interior_of_field makes an interior");
        };
        let Some(super::BorrowReferent::Place { place, .. }) = through(&p) else {
            panic!("borrow_of makes a place");
        };
        Some(super::BorrowReferent::Place {
            place,
            locals: vec![super::CapturedLocal {
                local: 1,
                value: super::LocalValue::FieldInterior(p.clone(), repr),
                referent: None,
            }],
        })
    };
    assert_eq!(
        union(through_field("f"), through_field("f"), true),
        Ok("place")
    );
    assert_eq!(
        union(through_field("f"), through_field("g"), true),
        Ok("conflict")
    );
    // A cell and a reference word are two kinds of word.
    assert_eq!(union(Some(Cell), Some(Cell), true), Ok("cell"));
    assert_eq!(union(Some(Cell), one(1), true), Err(0));
    assert_eq!(union(None, Some(Cell), true), Err(0));
    assert_eq!(union(Some(Cell), one(1), false), Ok("conflict"));
    // A slot one predecessor does not define has no referent.
    let killed = borrow_exit(one(1))
        .union_borrow_referents_for_entries(&borrow_exit(one(2)), &[None], |_| true)
        .expect("an undefined slot does not merge");
    assert!(killed.is_empty());
}

#[test]
fn borrow_referent_loop_header_takes_forward_edges_and_refuses_a_late_latch() {
    let one = |local| borrow_of(local, None);

    let mut header = borrow_seed();
    assert_eq!(borrow_name(&header), "unseen");
    header
        .merge_borrow_referents_from(&borrow_exit(one(1)), false)
        .expect("the first forward edge fills an unseen slot");
    assert_eq!(borrow_name(&header), "place");
    header
        .merge_borrow_referents_from(&borrow_exit(one(1)), true)
        .expect("a latch that borrows the same place agrees");
    assert_eq!(borrow_name(&header), "place");
    assert_eq!(
        header.merge_borrow_referents_from(&borrow_exit(one(2)), true),
        Err(super::HeaderBorrowMismatch::Changed(0)),
        "the body was lowered against the first place"
    );

    let mut header = borrow_seed();
    for local in [1, 2] {
        header
            .merge_borrow_referents_from(&borrow_exit(one(local)), false)
            .expect("two forward edges merge before the body is lowered");
    }
    assert_eq!(borrow_name(&header), "conflict");
    header
        .merge_borrow_referents_from(&borrow_exit(one(3)), true)
        .expect("the body already treats the slot as a conflict");

    let mut header = borrow_seed();
    header
        .merge_borrow_referents_from(&borrow_exit(None), false)
        .expect("a call result is a seen word");
    assert_eq!(borrow_name(&header), "word");
    assert_eq!(
        header.merge_borrow_referents_from(&borrow_exit(one(1)), true),
        Err(super::HeaderBorrowMismatch::Changed(0))
    );
}

/// A lowered header names the two mismatches; a `Conflict` seed absorbs any
/// place and still refuses a cell.
#[test]
fn merge_borrow_referents_from_on_a_lowered_header_names_the_mismatch() {
    use super::HeaderBorrowMismatch::{CellAndWord, Changed};
    let one = |local| borrow_of(local, None);

    let mut header = borrow_seed();
    header
        .merge_borrow_referents_from(&borrow_exit(one(1)), false)
        .expect("the first forward edge fills an unseen slot");
    assert_eq!(
        header.merge_borrow_referents_from(&borrow_exit(one(2)), true),
        Err(Changed(0))
    );

    let mut header = borrow_seed();
    header
        .merge_borrow_referents_from(&borrow_exit(one(1)), false)
        .expect("the first forward edge fills an unseen slot");
    assert_eq!(
        header.merge_borrow_referents_from(&borrow_exit(Some(super::BorrowReferent::Cell)), true),
        Err(CellAndWord(0))
    );

    let mut header = borrow_seed();
    header.borrow_referents = vec![(0, super::BorrowReferent::Conflict)];
    header
        .merge_borrow_referents_from(&borrow_exit(one(1)), true)
        .expect("a Conflict seed absorbs any place");
    assert_eq!(borrow_name(&header), "conflict");
    header
        .merge_borrow_referents_from(&borrow_exit(one(2)), true)
        .expect("a later place is still a Conflict");
    assert_eq!(
        header.merge_borrow_referents_from(&borrow_exit(Some(super::BorrowReferent::Cell)), true),
        Err(CellAndWord(0)),
        "Conflict against a cell is still two kinds of word"
    );
}

/// A header seed binds only the locals live into it. A slot that is dead
/// there may hold a cell on one edge and a plain borrow on another.
#[test]
fn borrow_referent_loop_header_ignores_a_slot_dead_in_the_header() {
    let mut header = super::PackedFrameState::pack_seed(crate::model::FrameState {
        entries: vec![None],
        ..Default::default()
    });
    for (referent, lowered) in [
        (Some(super::BorrowReferent::Cell), false),
        (borrow_of(1, None), false),
        (borrow_of(2, None), true),
    ] {
        header
            .merge_borrow_referents_from(&borrow_exit(referent), lowered)
            .expect("a dead slot does not merge");
        assert!(header.borrow_referents.is_empty());
    }
}

fn dummy_interior() -> super::InteriorMerge {
    interior_of_field("f")
}

fn interior_of_field(field_name: &str) -> super::InteriorMerge {
    use majit_charon_reader::ullbc::{Place, PlaceKind, TyRef};
    super::InteriorMerge::Interior(std::rc::Rc::new(super::FieldInteriorRepr {
        dict_key: FieldInteriorDictKey {
            owner_id: None,
            owner_fallback: "T".to_string(),
            owner_def_id: None,
            owner_generics: crate::front::repr_binding::empty_generic_args(),
            field_name: field_name.to_string(),
            field_ty: "i64".to_string(),
            container: false,
        },
        place: Some(Place {
            kind: PlaceKind::Local(0),
            ty: TyRef::Other(serde_json::json!("i64").into()),
        }),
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

#[test]
fn packed_framestate_getvariables_and_try_getoutputargs_match_dense() {
    use super::PackedFrameState;
    use crate::flowspace::framestate::StackElem;
    use crate::flowspace::model::{ConstValue, Constant, FSException, Hlvalue, Variable};
    use crate::model::{FrameState, FunctionGraph};

    let graph = FunctionGraph::new("packed_fs_parity");
    let v0 = Variable::new();
    let v1 = Variable::new();
    let v2 = Variable::new();
    let sv_tgt = Variable::new();
    let sv_src = Variable::new();
    let ev_tgt = Variable::new();
    let ev_src = Variable::new();
    let c7 = Hlvalue::Constant(Constant::new(ConstValue::Int(7)));

    // (1) Matching entries and locals_w (pack_parts clears locals_w).
    let fs_match_tgt = FrameState {
        entries: vec![Some(v0.clone()), None, Some(v2.clone())],
        locals_w: vec![
            Some(Hlvalue::Variable(v0.clone())),
            None,
            Some(Hlvalue::Variable(v2.clone())),
        ],
        stack: vec![StackElem::Value(Hlvalue::Variable(sv_tgt.clone()))],
        last_exception: Some(FSException {
            w_type: Hlvalue::Variable(ev_tgt.clone()),
            w_value: c7.clone(),
        }),
        ..Default::default()
    };
    let s0 = Variable::new();
    let s2 = Variable::new();
    let fs_match_src = FrameState {
        entries: vec![Some(s0.clone()), Some(v1.clone()), Some(s2.clone())],
        locals_w: vec![
            Some(Hlvalue::Variable(s0.clone())),
            Some(Hlvalue::Variable(v1.clone())),
            Some(Hlvalue::Variable(s2.clone())),
        ],
        stack: vec![StackElem::Value(Hlvalue::Variable(sv_src.clone()))],
        last_exception: Some(FSException {
            w_type: Hlvalue::Variable(ev_src.clone()),
            w_value: c7.clone(),
        }),
        ..Default::default()
    };
    let p_tgt = PackedFrameState::pack(fs_match_tgt);
    let p_src = PackedFrameState::pack(fs_match_src);
    assert_eq!(p_tgt.getvariables(), p_tgt.unpack().getvariables(&graph));
    assert_eq!(
        p_src.try_getoutputargs(&p_tgt),
        p_src.unpack().try_getoutputargs(&p_tgt.unpack(), &graph)
    );

    // (2) Distinct locals_w containing a Constant slot in src.
    let fs_const_tgt = FrameState {
        entries: vec![Some(v0.clone()), Some(v1.clone())],
        locals_w: vec![Some(Hlvalue::Variable(v0.clone())), Some(c7.clone())],
        ..Default::default()
    };
    let fs_const_src = FrameState {
        entries: vec![Some(s0.clone()), Some(v1.clone())],
        locals_w: vec![Some(c7.clone()), Some(Hlvalue::Variable(v1.clone()))],
        ..Default::default()
    };
    let p_ctgt = PackedFrameState::pack(fs_const_tgt);
    let p_csrc = PackedFrameState::pack(fs_const_src);
    assert_eq!(p_ctgt.getvariables(), p_ctgt.unpack().getvariables(&graph));
    assert_eq!(
        p_csrc.try_getoutputargs(&p_ctgt),
        p_csrc.unpack().try_getoutputargs(&p_ctgt.unpack(), &graph)
    );

    // (3) Missing / phantom slot in src returns None in both paths.
    let fs_missing_src = FrameState {
        entries: vec![None, None, Some(s2)],
        locals_w: vec![None, None, Some(Hlvalue::Variable(v2))],
        ..Default::default()
    };
    let p_msrc = PackedFrameState::pack(fs_missing_src);
    assert_eq!(p_msrc.try_getoutputargs(&p_tgt), None);
    assert_eq!(
        p_msrc.unpack().try_getoutputargs(&p_tgt.unpack(), &graph),
        None
    );

    // (4) Seed target (empty locals_w) matches dense fallback.
    let p_seed = PackedFrameState::pack_seed(FrameState {
        entries: vec![Some(v0), None, None],
        ..Default::default()
    });
    assert_eq!(p_seed.getvariables(), p_seed.unpack().getvariables(&graph));
    assert_eq!(
        p_src.try_getoutputargs(&p_seed),
        p_src.unpack().try_getoutputargs(&p_seed.unpack(), &graph)
    );
}
