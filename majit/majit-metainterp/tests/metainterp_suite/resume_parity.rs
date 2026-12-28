use majit_ir::Const;
use majit_metainterp::resume::{
    FrameInfo, FrameSlotSource, ReconstructedValue, ResumeData, ResumeDataExt, VirtualFieldSource,
    VirtualInfo,
};

const TAG_CONST: i64 = 0;
const TAG_INT: i64 = 1;
const TAG_BOX: i64 = 2;
const TAG_VIRTUAL: i64 = 3;
const ENCODED_UNINITIALIZED: i64 = -2;
const ENCODED_UNAVAILABLE: i64 = -3;

fn untag(word: i64) -> (i64, i64) {
    (word >> 2, word & 0b11)
}

#[test]
fn resume_py_public_encoding_uses_tagged_numbering() {
    let _gil = (!majit_gc::rgil::am_i_holding_the_gil()).then(majit_gc::rgil::GilGuard::acquire);
    let large_const = (1_i64 << 62) + 9;
    let rd = ResumeData {
        vable_array: Vec::new(),
        vref_array: Vec::new(),
        frames: vec![FrameInfo {
            jitcode_index: 0,
            pc: 123,
            slot_map: vec![
                FrameSlotSource::FailArg(0),
                FrameSlotSource::Constant(Const::Int(7)),
                FrameSlotSource::Constant(Const::Int(large_const)),
                FrameSlotSource::Virtual(0),
                FrameSlotSource::Uninitialized,
                FrameSlotSource::Unavailable,
            ],
        }],
        virtuals: vec![VirtualInfo::VArray {
            arraydescr: std::sync::Arc::new(majit_ir::descr::SimpleArrayDescr::new(
                0,
                16,
                8,
                0,
                majit_ir::Type::Int,
            )),
            clear: false,
            items: vec![VirtualFieldSource::Constant(Const::Int(large_const))],
        }],
        pending_fields: Vec::new(),
    };

    let encoded = rd.encode();
    assert_eq!(encoded.rd_numb[0] as usize, encoded.rd_numb.len());
    assert_eq!(encoded.rd_consts, vec![Const::Int(large_const)]);
    // Header layout (resume.py ResumeDataLoopMemo.number):
    // [size, count, vable_array_len, vref_array_len, jitcode_index, pc, ...slots]
    // rd_numb[1] = count: 1 livebox (FailArg(0) in frame slot)
    assert_eq!(encoded.rd_numb[1], 1);
    assert_eq!(encoded.rd_numb[4], 0); // jitcode_index
    assert_eq!(encoded.rd_numb[5], 123); // pc
    let slot_words = &encoded.rd_numb[6..12];
    assert_eq!(untag(slot_words[0]), (0, TAG_BOX));
    assert_eq!(untag(slot_words[1]), (7, TAG_INT));
    assert_eq!(untag(slot_words[2]), (0, TAG_CONST));
    assert_eq!(untag(slot_words[3]), (0, TAG_VIRTUAL));
    assert_eq!(untag(slot_words[4]), (ENCODED_UNINITIALIZED, TAG_CONST));
    assert_eq!(untag(slot_words[5]), (ENCODED_UNAVAILABLE, TAG_CONST));
    assert_eq!(encoded.decode().frames[0].pc, 123);
}

#[test]
fn resume_py_public_roundtrip_recovers_virtualized_state() {
    let _gil = (!majit_gc::rgil::am_i_holding_the_gil()).then(majit_gc::rgil::GilGuard::acquire);
    let expected_descr: majit_ir::DescrRef =
        std::sync::Arc::new(majit_ir::descr::SimpleSizeDescr::new(3, 0, 0));
    let rd = ResumeData {
        vable_array: Vec::new(),
        vref_array: Vec::new(),
        frames: vec![FrameInfo {
            jitcode_index: 0,
            pc: 77,
            slot_map: vec![
                FrameSlotSource::FailArg(0),
                FrameSlotSource::Constant(Const::Int(42)),
                FrameSlotSource::Virtual(0),
                FrameSlotSource::Unavailable,
            ],
        }],
        virtuals: vec![VirtualInfo::VirtualObj {
            descr: expected_descr.clone(),
            type_id: 1,
            known_class: None,
            fields: vec![
                (0, VirtualFieldSource::FailArg(1)),
                (1, VirtualFieldSource::Constant(Const::Int(99))),
            ],
            fielddescrs: vec![],
            descr_size: 0,
        }],
        pending_fields: vec![majit_metainterp::resume::PendingFieldInfo {
            descr: None,
            target: FrameSlotSource::FailArg(0),
            value: FrameSlotSource::Constant(Const::Int(123)),
            item_index: Some(2),
        }],
    };

    let state = rd.reconstruct_state(&[7, 88]);
    assert_eq!(state.frames.len(), 1);
    assert_eq!(
        state.frames[0].values,
        vec![
            ReconstructedValue::Value(7),
            ReconstructedValue::Value(42),
            ReconstructedValue::Virtual(0),
            ReconstructedValue::Unavailable,
        ]
    );
    assert_eq!(state.virtuals.len(), 1);
    assert_eq!(
        state.pending_fields,
        vec![majit_metainterp::resume::ResolvedPendingFieldWrite {
            descr: None,
            target: majit_metainterp::resume::MaterializedValue::Value(7),
            value: majit_metainterp::resume::MaterializedValue::Value(123),
            item_index: Some(2),
        }]
    );
    match &state.virtuals[0] {
        majit_metainterp::resume::MaterializedVirtual::Obj {
            descr,
            type_id,
            fields,
        } => {
            assert_eq!(*type_id, 1);
            // `history.py:125 id(descr)` parity — Arc identity, not just
            // a numeric `index()` (which can collide if reconstruction
            // fabricates a different descr with the same index).
            assert!(matches!(
                descr.as_ref(),
                Some(actual) if std::sync::Arc::ptr_eq(actual, &expected_descr)
            ));
            assert_eq!(
                fields,
                &vec![
                    (0, majit_metainterp::resume::MaterializedValue::Value(88)),
                    (1, majit_metainterp::resume::MaterializedValue::Value(99)),
                ]
            );
        }
        other => panic!("expected Obj, got {:?}", other),
    }
}

/// resume.py _number_boxes: count includes ALL liveboxes
/// (frame slots + virtual fields + pending fields).
#[test]
fn resume_py_count_includes_virtual_and_pending_field_failargs() {
    let _gil = (!majit_gc::rgil::am_i_holding_the_gil()).then(majit_gc::rgil::GilGuard::acquire);
    // FailArg(0) in frame slot, FailArg(1) only in virtual field,
    // FailArg(2) only in pending field — count must be 3.
    let rd = ResumeData {
        vable_array: Vec::new(),
        vref_array: Vec::new(),
        frames: vec![FrameInfo {
            jitcode_index: 0,
            pc: 10,
            slot_map: vec![
                FrameSlotSource::FailArg(0),
                FrameSlotSource::Constant(Const::Int(42)),
            ],
        }],
        virtuals: vec![VirtualInfo::VirtualObj {
            descr: std::sync::Arc::new(majit_ir::descr::SimpleSizeDescr::new(1, 0, 0)),
            type_id: 1,
            known_class: None,
            fields: vec![(0, VirtualFieldSource::FailArg(1))],
            fielddescrs: vec![],
            descr_size: 0,
        }],
        pending_fields: vec![majit_metainterp::resume::PendingFieldInfo {
            descr: None,
            target: FrameSlotSource::FailArg(0),
            value: FrameSlotSource::FailArg(2),
            item_index: None,
        }],
    };

    let encoded = rd.encode();
    // rd_numb[1] = count: 3 liveboxes (0 from frame, 1 from virtual, 2 from pending)
    assert_eq!(encoded.rd_numb[1], 3);
}

/// Frame-only FailArgs: count = max(frame FailArg indices) + 1.
#[test]
fn resume_py_count_frame_only() {
    let _gil = (!majit_gc::rgil::am_i_holding_the_gil()).then(majit_gc::rgil::GilGuard::acquire);
    let rd = ResumeData {
        vable_array: Vec::new(),
        vref_array: Vec::new(),
        frames: vec![FrameInfo {
            jitcode_index: 0,
            pc: 10,
            slot_map: vec![
                FrameSlotSource::FailArg(0),
                FrameSlotSource::FailArg(1),
                FrameSlotSource::FailArg(2),
            ],
        }],
        virtuals: vec![],
        pending_fields: vec![],
    };
    let encoded = rd.encode();
    // rd_numb[1] = count: 3 liveboxes
    assert_eq!(encoded.rd_numb[1], 3);
}

/// resume.py _number_boxes: compact numbering assigns sequential
/// indices. Sparse FailArg indices are renumbered: {0,7} → {0,1}, count=2.
#[test]
fn resume_py_compact_liveboxes_numbering() {
    let _gil = (!majit_gc::rgil::am_i_holding_the_gil()).then(majit_gc::rgil::GilGuard::acquire);
    let rd = ResumeData {
        vable_array: Vec::new(),
        vref_array: Vec::new(),
        frames: vec![FrameInfo {
            jitcode_index: 0,
            pc: 10,
            slot_map: vec![
                FrameSlotSource::FailArg(0),
                FrameSlotSource::FailArg(7),
                FrameSlotSource::Constant(Const::Int(42)),
            ],
        }],
        virtuals: vec![],
        pending_fields: vec![],
    };
    let encoded = rd.encode();
    // count = 2 (two unique liveboxes, not 8)
    assert_eq!(encoded.rd_numb[1], 2);
    // liveboxes[0] = 0, liveboxes[1] = 7
    assert_eq!(encoded.liveboxes, vec![0, 7]);
    // TAGBOX(0) for FailArg(0), TAGBOX(1) for FailArg(7)
    // Slots start after jitcode_index and pc (`ResumeDataLoopMemo.number`).
    let slot_words = &encoded.rd_numb[6..9];
    assert_eq!(untag(slot_words[0]), (0, TAG_BOX));
    assert_eq!(untag(slot_words[1]), (1, TAG_BOX));
    assert_eq!(untag(slot_words[2]), (42, TAG_INT));

    // Roundtrip: decode recovers original indices.
    let decoded = encoded.decode();
    assert_eq!(decoded.frames[0].slot_map[0], FrameSlotSource::FailArg(0));
    assert_eq!(decoded.frames[0].slot_map[1], FrameSlotSource::FailArg(7));
}

/// Same box appearing in multiple slots gets the same compact number.
#[test]
fn resume_py_dedup_same_box_same_number() {
    let _gil = (!majit_gc::rgil::am_i_holding_the_gil()).then(majit_gc::rgil::GilGuard::acquire);
    let rd = ResumeData {
        vable_array: Vec::new(),
        vref_array: Vec::new(),
        frames: vec![FrameInfo {
            jitcode_index: 0,
            pc: 10,
            slot_map: vec![
                FrameSlotSource::FailArg(5),
                FrameSlotSource::FailArg(5),
                FrameSlotSource::FailArg(3),
            ],
        }],
        virtuals: vec![],
        pending_fields: vec![],
    };
    let encoded = rd.encode();
    // count = 2 (two unique: 5 and 3)
    assert_eq!(encoded.rd_numb[1], 2);
    assert_eq!(encoded.liveboxes, vec![5, 3]);
    // Both FailArg(5) slots get TAGBOX(0), FailArg(3) gets TAGBOX(1)
    // Slots start after jitcode_index and pc (`ResumeDataLoopMemo.number`).
    let slot_words = &encoded.rd_numb[6..9];
    assert_eq!(untag(slot_words[0]), (0, TAG_BOX));
    assert_eq!(untag(slot_words[1]), (0, TAG_BOX));
    assert_eq!(untag(slot_words[2]), (1, TAG_BOX));

    // Roundtrip
    let decoded = encoded.decode();
    assert_eq!(decoded.frames[0].slot_map[0], FrameSlotSource::FailArg(5));
    assert_eq!(decoded.frames[0].slot_map[1], FrameSlotSource::FailArg(5));
    assert_eq!(decoded.frames[0].slot_map[2], FrameSlotSource::FailArg(3));
}
