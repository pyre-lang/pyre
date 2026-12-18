use super::{
    cast_call_segments, cast_kind_is_raw_ptr, cast_kind_is_scalar, instance_roots_match,
    int_binop_needs_ptr_to_int, item_lltype_for_size, same_width_signedness_cast_label,
};

use crate::model::{CallTarget, FunctionGraph, OpKind, ValueType};

#[test]
fn int_cast_action_narrows_inside_the_64_bit_int_box() {
    // `int_or_float_decode_int`: `value as u32 as i32 as i64`. With a
    // 32-bit `usize` (wasm32) the first two steps still narrow inside
    // the Int box.
    assert_eq!(
        super::int_cast_action(64, false, 32, true),
        Some(super::IntCastAction::And(0xffff_ffff))
    );
    assert_eq!(
        super::int_cast_action(32, true, 32, false),
        Some(super::IntCastAction::SignExt(4))
    );
    assert_eq!(
        super::int_cast_action(32, false, 64, false),
        Some(super::IntCastAction::Alias)
    );
    assert_eq!(
        super::int_cast_action(32, true, 64, false),
        Some(super::IntCastAction::IntMask)
    );
    assert_eq!(
        super::int_cast_action(64, false, 64, true),
        Some(super::IntCastAction::RUint)
    );
    assert_eq!(super::int_cast_action(128, false, 64, false), None);
}

#[test]
fn instance_roots_match_equates_leaf_and_qualified_spellings() {
    assert!(instance_roots_match("pyframe::PyFrame", "pyframe::PyFrame"));
    assert!(instance_roots_match("pyframe::PyFrame", "PyFrame"));
    assert!(!instance_roots_match(
        "pyframe::PyFrame",
        "pyobject::PyObject"
    ));
    assert!(!instance_roots_match("a::Foo", "b::Foo"));
    assert!(!instance_roots_match("a::Foo<i64>", "b::Foo<i64>"));
    assert!(instance_roots_match("*mut GcStorage", "GcStorage"));
    assert!(instance_roots_match(
        "*mut pyobject::PyObject",
        "pyobject::PyObject"
    ));
    assert!(instance_roots_match("PyObjectRef", "pyobject::PyObject"));
    assert!(instance_roots_match(
        "*const fixture::GcStorage",
        "GcStorage"
    ));
}

#[test]
fn numeric_bank_crossing_casts_preserve_the_builtin_owner() {
    assert_eq!(
        cast_call_segments(&ValueType::Int, &ValueType::Float),
        Some(vec!["__builtin__".into(), "float".into()])
    );
    assert_eq!(
        cast_call_segments(&ValueType::Float, &ValueType::Int),
        Some(vec!["__builtin__".into(), "int".into()])
    );
}

/// A `Shl` folded at the 64-bit carrier can be wider than the local it is
/// assigned to — Rust does not treat shifted-out bits as an overflow, so
/// `200u8 << 1` is a legal const equal to 144, not 400.  rustc truncates
/// to the destination type and so must the fold.
/// `test_flatten.py test_force_cast_ints` on a 64-bit word.
#[test]
fn int_to_int_cast_follows_the_force_cast_table() {
    use super::{IntToIntCast, int_to_int_cast};
    const SCHAR: (u64, bool) = (1, false);
    const UCHAR: (u64, bool) = (1, true);
    const SHORT: (u64, bool) = (2, false);
    const USHORT: (u64, bool) = (2, true);
    const LONG: (u64, bool) = (8, false);
    const ULONG: (u64, bool) = (8, true);
    let noop = Some(IntToIntCast::Noop);
    let and = |m| Some(IntToIntCast::And(m));
    let signext = |n| Some(IntToIntCast::Signext(n));
    for (from, to, expected) in [
        (SCHAR, SCHAR, noop.clone()),
        (SCHAR, UCHAR, and(255)),
        (SCHAR, SHORT, noop.clone()),
        (SCHAR, USHORT, and(65535)),
        (SCHAR, LONG, noop.clone()),
        (SCHAR, ULONG, noop.clone()),
        (UCHAR, SCHAR, signext(1)),
        (UCHAR, UCHAR, noop.clone()),
        (UCHAR, SHORT, noop.clone()),
        (UCHAR, USHORT, noop.clone()),
        (UCHAR, LONG, noop.clone()),
        (UCHAR, ULONG, noop.clone()),
        (SHORT, SCHAR, signext(1)),
        (SHORT, UCHAR, and(255)),
        (SHORT, SHORT, noop.clone()),
        (SHORT, USHORT, and(65535)),
        (SHORT, LONG, noop.clone()),
        (SHORT, ULONG, noop.clone()),
        (USHORT, SCHAR, signext(1)),
        (USHORT, UCHAR, and(255)),
        (USHORT, SHORT, signext(2)),
        (USHORT, USHORT, noop.clone()),
        (USHORT, LONG, noop.clone()),
        (USHORT, ULONG, noop.clone()),
        (LONG, SCHAR, signext(1)),
        (LONG, UCHAR, and(255)),
        (LONG, SHORT, signext(2)),
        (LONG, USHORT, and(65535)),
        (LONG, LONG, noop.clone()),
        (LONG, ULONG, noop.clone()),
        (ULONG, SCHAR, signext(1)),
        (ULONG, UCHAR, and(255)),
        (ULONG, SHORT, signext(2)),
        (ULONG, USHORT, and(65535)),
        (ULONG, LONG, noop.clone()),
        (ULONG, ULONG, noop.clone()),
        // 32-bit halves: `i64 as u32` masks, `i64 as i32` re-extends.
        (LONG, (4, true), and(0xffff_ffff)),
        (LONG, (4, false), signext(4)),
        ((4, false), (4, true), and(0xffff_ffff)),
    ] {
        assert_eq!(int_to_int_cast(from, to, 8), expected, "{from:?} -> {to:?}");
    }
    // A 128-bit operand is the longlong leg, not covered here.
    assert_eq!(int_to_int_cast((16, false), UCHAR, 8), None);
}

#[test]
fn item_lltype_for_signed_size_is_signed() {
    use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
    assert_eq!(
        item_lltype_for_size(crate::layout::target_signed_size() as i64),
        LowLevelType::Signed
    );
    // wasm32 Signed is 8; pointer 4 is UniChar (`sizeof` wchar).
    if crate::layout::target_signed_size() == 8 {
        assert_eq!(item_lltype_for_size(8), LowLevelType::Signed);
        assert_eq!(item_lltype_for_size(4), LowLevelType::UniChar);
    }
}

#[test]
fn cast_kind_raw_ptr_recognizes_atom_and_object_forms() {
    assert!(cast_kind_is_raw_ptr(&serde_json::json!("RawPtr")));
    assert!(cast_kind_is_raw_ptr(
        &serde_json::json!({"RawPtr": {"Deduplicated": 0}})
    ));
    assert!(!cast_kind_is_raw_ptr(&serde_json::json!("Unsize")));
    assert!(!cast_kind_is_raw_ptr(&serde_json::json!({"Scalar": []})));
}

#[test]
fn cast_kind_scalar_recognizes_dest_only_and_payload_forms() {
    assert!(cast_kind_is_scalar(&serde_json::json!({
        "Cast": {"Scalar": {"Integer": {"Unsigned": "Usize"}}}
    })));
    assert!(cast_kind_is_scalar(&serde_json::json!({
        "Cast": {"Scalar": [
            {"Scalar": {"Integer": {"Signed": "I64"}}},
            {"Scalar": {"Integer": {"Unsigned": "Usize"}}}
        ]}
    })));
    assert!(cast_kind_is_scalar(
        &serde_json::json!({"Scalar": {"Integer": {"Signed": "I64"}}})
    ));
    assert!(!cast_kind_is_scalar(
        &serde_json::json!({"Cast": {"Unsize": null}})
    ));
    assert!(!cast_kind_is_scalar(
        &serde_json::json!({"Cast": {"RawPtr": []}})
    ));
}

#[test]
fn same_width_signedness_cast_label_picks_convert_from_to_ops() {
    assert_eq!(
        same_width_signedness_cast_label(false, true),
        Some("cast_int_to_uint")
    );
    assert_eq!(
        same_width_signedness_cast_label(true, false),
        Some("cast_uint_to_int")
    );
    assert_eq!(same_width_signedness_cast_label(false, false), None);
    assert_eq!(same_width_signedness_cast_label(true, true), None);
}

#[test]
fn int_binop_needs_ptr_to_int_only_for_int_ops_with_a_ref() {
    let ptr = ValueType::Ref(None);
    let int = ValueType::Int;
    assert!(int_binop_needs_ptr_to_int("lt", Some(&ptr), Some(&ptr)));
    assert!(int_binop_needs_ptr_to_int("le", Some(&ptr), Some(&int)));
    assert!(int_binop_needs_ptr_to_int("gt", Some(&int), Some(&ptr)));
    assert!(int_binop_needs_ptr_to_int("ge", Some(&ptr), None));
    assert!(int_binop_needs_ptr_to_int("mod", Some(&ptr), Some(&int)));
    assert!(int_binop_needs_ptr_to_int(
        "floordiv",
        Some(&int),
        Some(&ptr)
    ));
    assert!(int_binop_needs_ptr_to_int("div", Some(&ptr), Some(&ptr)));
    assert!(!int_binop_needs_ptr_to_int("eq", Some(&ptr), Some(&ptr)));
    assert!(!int_binop_needs_ptr_to_int("ne", Some(&ptr), Some(&ptr)));
    assert!(!int_binop_needs_ptr_to_int("lt", Some(&int), Some(&int)));
    assert!(!int_binop_needs_ptr_to_int("mod", Some(&int), Some(&int)));
    assert!(!int_binop_needs_ptr_to_int("add", Some(&ptr), Some(&ptr)));
}

/// Byte `direct_ptradd` stamps `CCHARP`; `rffi.cast` recasts the
/// result to the entry Ptr (`ForceCastEntry` → `force_cast`).
#[test]
fn restore_offset_pointer_type_recasts_ccharp_to_entry_ptr() {
    use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
    let mut graph = FunctionGraph::new("test");
    let bb = graph.startblock;
    let ptr = graph
        .push_op_var(bb, OpKind::ConstRefAddr(0x1000), true)
        .expect("pointer value");
    let entry_ty = super::lltype_for_direct_ptradd_pointer(None, &LowLevelType::Signed);
    ptr.set_concretetype(Some(entry_ty.clone()));
    let count = graph
        .push_op_var(bb, OpKind::ConstInt(8), true)
        .expect("count");
    let ptradd =
        super::push_direct_ptradd(&mut graph, bb, ptr, count, &super::item_lltype_for_size(1));
    let restored =
        super::restore_offset_pointer_type(&mut graph, bb, Some(entry_ty.clone()), ptradd.clone());
    let ccharp = super::lltype_for_direct_ptradd_pointer(None, &LowLevelType::Char);
    let ptradd_op = graph
        .block(bb)
        .operations
        .iter()
        .find(|op| match &op.kind {
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } => segments.last().map(String::as_str) == Some("direct_ptradd"),
            _ => false,
        })
        .expect("direct_ptradd");
    match &ptradd_op.kind {
        OpKind::Call { args, .. } => {
            let crate::model::LinkArg::Value(operand) = &args[0] else {
                panic!("pointer operand must be a variable, got {:?}", args[0]);
            };
            assert_eq!(
                operand.concretetype().as_ref(),
                Some(&ccharp),
                "direct_ptradd operand is CCHARP"
            );
        }
        other => panic!("expected direct_ptradd call, got {other:?}"),
    }
    assert_eq!(
        ptradd_op.result.as_ref(),
        Some(&ptradd),
        "direct_ptradd result variable"
    );
    assert_eq!(
        ptradd.concretetype().as_ref(),
        Some(&ccharp),
        "direct_ptradd result is CCHARP"
    );
    assert_eq!(
        restored.concretetype().as_ref(),
        Some(&entry_ty),
        "restored result is the entry CArrayPtr(Signed)"
    );
    let ptradd_idx = graph
        .block(bb)
        .operations
        .iter()
        .position(|op| match &op.kind {
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } => segments.last().map(String::as_str) == Some("direct_ptradd"),
            _ => false,
        })
        .expect("direct_ptradd index");
    let after = &graph.block(bb).operations[ptradd_idx + 1..];
    assert_eq!(
        after.len(),
        1,
        "one recast after direct_ptradd, got {after:?}"
    );
    match &after[0].kind {
        OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            args,
            ..
        } if segments.last().map(String::as_str) == Some("cast")
            && segments.iter().any(|s| s == "rffi") =>
        {
            assert_eq!(after[0].result.as_ref(), Some(&restored));
            assert_eq!(
                restored.concretetype().as_ref(),
                Some(&entry_ty),
                "rffi.cast result is the entry CArrayPtr(Signed)"
            );
            assert_eq!(args.len(), 2, "rffi.cast(PTRTYPE, ptr), got {args:?}");
            assert!(
                matches!(
                    &args[0],
                    crate::model::LinkArg::Const(c)
                        if matches!(
                            c.value,
                            crate::flowspace::model::ConstValue::LowLevelType(_)
                        )
                ),
                "PTRTYPE is the entry LowLevelType, got {:?}",
                args[0]
            );
            assert_eq!(args[1], crate::model::LinkArg::Value(ptradd));
        }
        other => panic!("expected rffi.cast after direct_ptradd, got {other:?}"),
    }
    let following: Vec<&str> = after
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
        !following.iter().any(|name| *name == "cast_pointer"
            || *name == "cast_ptr_to_int"
            || *name == "cast_int_to_ptr"),
        "no cast_pointer / int-cast recast after ptradd, got {following:?}"
    );
}

fn emit_cast_int_to_strptr_graph(
    dest_root: Option<&str>,
) -> (
    FunctionGraph,
    crate::model::BlockId,
    crate::flowspace::model::Variable,
    crate::flowspace::model::Variable,
) {
    let mut graph = FunctionGraph::new("test");
    let bb = graph.startblock;
    let addr = graph
        .push_op_var(bb, OpKind::ConstInt(0x1000), true)
        .expect("address word");
    let result = super::emit_cast_int_to_strptr(&mut graph, bb, addr.clone(), dest_root);
    (graph, bb, addr, result)
}

fn two_arg_strptr_raw<'a>(
    ops: &'a [crate::model::SpaceOperation],
    addr: &crate::flowspace::model::Variable,
) -> &'a crate::flowspace::model::Variable {
    use crate::translator::rtyper::lltypesystem::rstr::STRPTR;
    let op = ops
        .iter()
        .find(|op| match &op.kind {
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } => segments.last().map(String::as_str) == Some("cast_int_to_ptr"),
            _ => false,
        })
        .expect("cast_int_to_ptr");
    let raw = op
        .result
        .as_ref()
        .expect("cast_int_to_ptr produces a result");
    assert_eq!(
        raw.concretetype().as_ref(),
        Some(&*STRPTR),
        "cast_int_to_ptr result is Ptr(STR)"
    );
    match &op.kind {
        OpKind::Call {
            args, result_ty, ..
        } => {
            assert_eq!(*result_ty, ValueType::Str);
            assert_eq!(
                args.len(),
                2,
                "cast_int_to_ptr(Ptr(STR), int), got {args:?}"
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
                "PTRTYPE is Ptr(STR), got {:?}",
                args[0]
            );
            assert_eq!(args[1], crate::model::LinkArg::Value(addr.clone()));
        }
        other => panic!("expected cast_int_to_ptr call, got {other:?}"),
    }
    raw
}

#[test]
fn emit_cast_int_to_strptr_is_two_arg_strptr() {
    let dest_root = "unicodeobject::Utf8Str";
    let (graph, bb, addr, restored) = emit_cast_int_to_strptr_graph(Some(dest_root));
    let ops = &graph.block(bb).operations;
    let raw = two_arg_strptr_raw(ops, &addr);
    let recast = ops
        .iter()
        .find(|op| crate::model::cast_instance_of(&op.kind, raw).is_some())
        .unwrap_or_else(|| panic!("dest-Str restore after cast_int_to_ptr; ops={ops:?}"));
    assert_eq!(recast.result.as_ref(), Some(&restored));
    match &recast.kind {
        OpKind::Call { result_ty, .. } => {
            assert_eq!(*result_ty, ValueType::Str);
        }
        other => panic!("dest-Str restore is a Call, got {other:?}"),
    }
    assert_eq!(
        crate::model::cast_instance_root(&recast.kind),
        Some(dest_root),
        "dest-Str restore root is the destination rstr layout"
    );
}

#[test]
fn emit_cast_int_to_strptr_restores_non_utf8str_rstr_root() {
    for dest_root in [
        "bytesobject::BytesBlock",
        "unicodeobject::UnicodeValueStorage",
        "lowlevel_string::LowlevelStringHeader",
    ] {
        let (graph, bb, addr, restored) = emit_cast_int_to_strptr_graph(Some(dest_root));
        let ops = &graph.block(bb).operations;
        let raw = two_arg_strptr_raw(ops, &addr);
        let recast = ops
            .iter()
            .find(|op| crate::model::cast_instance_of(&op.kind, raw).is_some())
            .unwrap_or_else(|| {
                panic!("dest-Str restore after cast_int_to_ptr for {dest_root}; ops={ops:?}")
            });
        assert_eq!(recast.result.as_ref(), Some(&restored));
        assert_eq!(
            crate::model::cast_instance_root(&recast.kind),
            Some(dest_root),
            "non-Utf8Str rstr dest keeps its own restore root"
        );
    }
}

#[test]
fn emit_cast_int_to_strptr_skips_restore_without_rstr_root() {
    for dest_root in [None, Some("pyobject::PyObject")] {
        let (graph, bb, addr, result) = emit_cast_int_to_strptr_graph(dest_root);
        let ops = &graph.block(bb).operations;
        let raw = two_arg_strptr_raw(ops, &addr);
        assert_eq!(
            &result, raw,
            "plain cast_int_to_ptr result when dest has no rstr layout"
        );
        assert!(
            ops.iter()
                .all(|op| crate::model::cast_instance_of(&op.kind, raw).is_none()),
            "no dest-Str restore without an rstr dest root; ops={ops:?}"
        );
    }
}

#[test]
fn restore_offset_pointer_type_keeps_ptradd_when_entry_is_signed() {
    use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
    let mut graph = FunctionGraph::new("test");
    let bb = graph.startblock;
    let ptr = graph
        .push_op_var(bb, OpKind::ConstRefAddr(0x1000), true)
        .expect("pointer value");
    ptr.set_concretetype(Some(LowLevelType::Signed));
    let count = graph
        .push_op_var(bb, OpKind::ConstInt(8), true)
        .expect("count");
    let ptradd =
        super::push_direct_ptradd(&mut graph, bb, ptr, count, &super::item_lltype_for_size(1));
    let restored = super::restore_offset_pointer_type(
        &mut graph,
        bb,
        Some(LowLevelType::Signed),
        ptradd.clone(),
    );
    assert_eq!(restored, ptradd, "no pointer annotation to restore");
}

/// `rordereddict.py` `DICTENTRY` is `lltype.Struct` (`GcKind::Raw`)
/// inlined in a `GcArray`. Byte `direct_ptradd` stamps `CCHARP`;
/// `restore_offset_pointer_type` recasts with `rffi.cast`
/// (`ll2ctypes.py` `ForceCastEntry`), not `cast_int_to_ptr` of the
/// still-Ptr blob (`lltype.py` `ann_cast_int_to_ptr` expects Integer).
#[test]
fn restore_offset_pointer_type_recasts_ccharp_to_raw_struct_ptr() {
    use crate::translator::rtyper::lltypesystem::lltype::{LowLevelType, Ptr, PtrTarget, Struct};
    let mut graph = FunctionGraph::new("test");
    let bb = graph.startblock;
    let ptr = graph
        .push_op_var(bb, OpKind::ConstRefAddr(0x1000), true)
        .expect("pointer value");
    let entry_ty = LowLevelType::Ptr(Box::new(Ptr {
        TO: PtrTarget::Struct(Struct::new(
            "Entry",
            vec![
                ("key".into(), LowLevelType::Signed),
                ("f_valid".into(), LowLevelType::Bool),
            ],
        )),
    }));
    ptr.set_concretetype(Some(entry_ty.clone()));
    let count = graph
        .push_op_var(bb, OpKind::ConstInt(8), true)
        .expect("count");
    let ptradd =
        super::push_direct_ptradd(&mut graph, bb, ptr, count, &super::item_lltype_for_size(40));
    let restored =
        super::restore_offset_pointer_type(&mut graph, bb, Some(entry_ty.clone()), ptradd.clone());
    assert_eq!(
        restored.concretetype().as_ref(),
        Some(&entry_ty),
        "restored dest is Ptr(Struct Entry)"
    );
    let recast = graph
        .block(bb)
        .operations
        .iter()
        .find(|op| match &op.kind {
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } => {
                segments.last().map(String::as_str) == Some("cast")
                    && segments.iter().any(|s| s == "rffi")
            }
            _ => false,
        })
        .expect("rffi.cast recast of Raw DICTENTRY");
    assert_eq!(recast.result.as_ref(), Some(&restored));
    let recast_int_to_entry = graph.block(bb).operations.iter().any(|op| {
        let OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            args,
            ..
        } = &op.kind
        else {
            return false;
        };
        if segments.last().map(String::as_str) != Some("cast_int_to_ptr") {
            return false;
        }
        match args.first() {
            Some(crate::model::LinkArg::Const(c)) => match &c.value {
                crate::flowspace::model::ConstValue::LowLevelType(ty) => matches!(
                    ty.as_ref(),
                    LowLevelType::Ptr(p)
                        if matches!(&p.TO, PtrTarget::Struct(st) if st._name.contains("Entry"))
                ),
                _ => false,
            },
            _ => false,
        }
    });
    assert!(
        !recast_int_to_entry,
        "Raw DICTENTRY dest is rffi.cast, not cast_int_to_ptr of Ptr(Struct Entry)"
    );
}

#[test]
fn restore_offset_pointer_type_keeps_ccharp_for_gc_entry() {
    use crate::translator::rtyper::lltypesystem::lltype::{LowLevelType, Ptr, PtrTarget, Struct};
    let mut graph = FunctionGraph::new("test");
    let bb = graph.startblock;
    let ptr = graph
        .push_op_var(bb, OpKind::ConstRefAddr(0x1000), true)
        .expect("pointer value");
    let entry_ty = LowLevelType::Ptr(Box::new(Ptr {
        TO: PtrTarget::Struct(Struct::gc("S", vec![("x".into(), LowLevelType::Signed)])),
    }));
    ptr.set_concretetype(Some(entry_ty.clone()));
    let count = graph
        .push_op_var(bb, OpKind::ConstInt(8), true)
        .expect("count");
    let ptradd =
        super::push_direct_ptradd(&mut graph, bb, ptr, count, &super::item_lltype_for_size(1));
    let restored =
        super::restore_offset_pointer_type(&mut graph, bb, Some(entry_ty), ptradd.clone());
    let ccharp = super::lltype_for_direct_ptradd_pointer(None, &LowLevelType::Char);
    assert_eq!(restored, ptradd, "GC entry plus byte offset stays CCHARP");
    assert_eq!(
        restored.concretetype().as_ref(),
        Some(&ccharp),
        "result remains CCHARP"
    );
}

/// `<*mut DICTENTRY>::add` (`rordereddict.py` `get_ll_dict` /
/// `lltype.py` `direct_ptradd`) stamps `CArrayPtr` of the named ITEM
/// STRUCT so `SomePtr.getattr` sees `key` / `f_valid` / `value` /
/// `f_hash`. A struct that is not that ITEM keeps the size-based item.
#[test]
fn ptradd_over_gcarray_item_struct_keeps_the_named_item() {
    use std::cell::RefCell;
    use std::rc::Rc;

    use crate::codewriter::call::{StructLayout, StructLayoutTable};
    use crate::front::StructFieldRegistry;
    use crate::translator::rtyper::lltypesystem::lltype::{GcKind, LowLevelType, PtrTarget};

    let mut reg = StructFieldRegistry::default();
    reg.fields.insert(
        "rordereddict_entries::GcEntries".to_string(),
        vec![
            ("length".to_string(), "usize".to_string()),
            (
                "items".to_string(),
                "[rordereddict_entries::Entry<??TypeVar#0,??TypeVar#1>;0]".to_string(),
            ),
        ],
    );
    reg.fields.insert(
        "rordereddict_entries::Entry".to_string(),
        vec![
            ("key".to_string(), "??TypeVar#0".to_string()),
            ("f_valid".to_string(), "bool".to_string()),
            ("value".to_string(), "??TypeVar#1".to_string()),
            ("f_hash".to_string(), "u64".to_string()),
        ],
    );
    reg.fields.insert(
        "storage::Meta".to_string(),
        vec![("n".to_string(), "i64".to_string())],
    );
    reg.note_declared_gc_name("rordereddict_entries::GcEntries");

    let spelling = "rordereddict_entries::Entry<i64,*mut u8>";
    let item = crate::front::mir::gcarray_item_struct_lltype(&reg, spelling)
        .expect("GcArray-item Entry is a named STRUCT");
    let LowLevelType::Struct(st) = &item else {
        panic!("item is Struct, got {item:?}");
    };
    assert_eq!(st._name, spelling);
    assert!(
        st._flds.get("f_hash").is_some()
            && st._flds.get("key").is_some()
            && st._flds.get("value").is_some()
            && st._flds.get("f_valid").is_some(),
        "DICTENTRY fields, got {:?}",
        st._flds
            .iter()
            .map(|(name, _)| name.as_str())
            .collect::<Vec<_>>()
    );

    let pointee_size = 32;
    let layouts: StructLayoutTable = StructLayoutTable::default();
    // Harvest keys `Entry<K,V>` by `from_canonical_spelling` before
    // `register_struct_ids` (`register_ordereddict_entry_rows`).
    let sid = majit_ir::descr::StructId::from_canonical_spelling(&st._name);
    layouts.borrow_mut().insert(
        sid,
        Rc::new(StructLayout {
            size: pointee_size as usize,
            align: 8,
            gckind: GcKind::Raw,
            repr_transparent: false,
            fields: vec![],
            host: None,
            ll_struct: RefCell::new(None),
            ll_struct_by_args: RefCell::new(std::collections::HashMap::new()),
        }),
    );

    let named = crate::front::mir::ptradd_item_lltype(
        Some(&reg),
        spelling,
        spelling,
        pointee_size,
        &layouts,
    );
    match &named {
        LowLevelType::Struct(named_st) => assert_eq!(named_st._name, spelling),
        other => panic!("GcArray-item ptradd item is the named STRUCT, got {other:?}"),
    }

    let size_based = super::item_lltype_for_size(pointee_size);
    let non_item = crate::front::mir::ptradd_item_lltype(
        Some(&reg),
        "storage::Meta",
        "storage::Meta",
        pointee_size,
        &layouts,
    );
    assert_eq!(
        non_item, size_based,
        "a non-item struct keeps the size-based item"
    );

    let mut graph = FunctionGraph::new("test");
    let bb = graph.startblock;
    let ptr = graph
        .push_op_var(bb, OpKind::ConstRefAddr(0x1000), true)
        .expect("pointer value");
    let count = graph
        .push_op_var(bb, OpKind::ConstInt(1), true)
        .expect("count");
    let ptradd = super::push_direct_ptradd(&mut graph, bb, ptr, count, &named);
    let expected = super::lltype_for_direct_ptradd_pointer(None, &named);
    assert_eq!(
        ptradd.concretetype().as_ref(),
        Some(&expected),
        "direct_ptradd of a STRUCT item is CArrayPtr(Struct)"
    );
    match ptradd.concretetype().as_ref() {
        Some(LowLevelType::Ptr(p)) => match &p.TO {
            PtrTarget::Array(arr) => match &arr.OF {
                LowLevelType::Struct(of) => assert_eq!(of._name, spelling),
                other => panic!("CArrayPtr item is Struct, got {other:?}"),
            },
            other => panic!("direct_ptradd result is Ptr(Array), got {other:?}"),
        },
        other => panic!("direct_ptradd result is a pointer, got {other:?}"),
    }
}

fn two_arg_cast_int_to_ptr_type(
    graph: &FunctionGraph,
) -> crate::translator::rtyper::lltypesystem::lltype::LowLevelType {
    for op in graph.blocks.iter().flat_map(|block| &block.operations) {
        let OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            args,
            ..
        } = &op.kind
        else {
            continue;
        };
        if segments.last().map(String::as_str) != Some("cast_int_to_ptr") || args.len() != 2 {
            continue;
        }
        let crate::model::LinkArg::Const(c) = &args[0] else {
            panic!("cast_int_to_ptr PtrT is a Constant, got {:?}", args[0]);
        };
        let crate::flowspace::model::ConstValue::LowLevelType(ptr_ty) = &c.value else {
            panic!("cast_int_to_ptr PtrT is a LowLevelType, got {:?}", c.value);
        };
        return (**ptr_ty).clone();
    }
    panic!("expected 2-arg cast_int_to_ptr, ops={:?}", graph.dump());
}

/// `cast_int_to_ptr(VOIDP, int)` (`rffi.py` `VOIDP` / `lltype.py`
/// `ann_cast_int_to_ptr`).
#[test]
fn emit_cast_int_to_voidp_is_two_arg_voidp() {
    use crate::translator::rtyper::lltypesystem::rffi::VOIDP;
    let mut graph = FunctionGraph::new("test");
    let bb = graph.startblock;
    let addr = graph
        .push_op_var(bb, OpKind::ConstInt(8), true)
        .expect("addr");
    let raw = super::emit_cast_int_to_voidp(&mut graph, bb, addr);
    assert_eq!(two_arg_cast_int_to_ptr_type(&graph), *VOIDP);
    assert_eq!(raw.concretetype().as_ref(), Some(&*VOIDP));
}

/// `cast_int_to_ptr(VOIDPP, int)` (`rffi.py` `VOIDPP`).
#[test]
fn emit_cast_int_to_voidpp_is_two_arg_voidpp() {
    use crate::translator::rtyper::lltypesystem::rffi::VOIDPP;
    let mut graph = FunctionGraph::new("test");
    let bb = graph.startblock;
    let addr = graph
        .push_op_var(bb, OpKind::ConstInt(8), true)
        .expect("addr");
    let raw = super::emit_cast_int_to_voidpp(&mut graph, bb, addr);
    assert_eq!(two_arg_cast_int_to_ptr_type(&graph), *VOIDPP);
    assert_eq!(raw.concretetype().as_ref(), Some(&*VOIDPP));
}

/// VOIDP is `Ptr(Array(Char))` with `render_as_void`, so
/// `lltype_is_ccharp` matches the shape. Alias in `try_emit_int_to_c_ptr`
/// is exact `CCHARP` (`rffi.py` `CCHARP` vs `VOIDP`).
#[test]
fn voidp_matches_ccharp_shape_not_identity() {
    use crate::translator::rtyper::lltypesystem::rffi::{CCHARP, VOIDP};
    assert!(
        super::lltype_is_ccharp(&*VOIDP),
        "VOIDP OF is Char, the CCHARP shape"
    );
    assert_ne!(
        *VOIDP, *CCHARP,
        "VOIDP hints (`render_as_void`) differ from CCHARP"
    );
}

/// `interior_header_base` stamps `Ptr(ARRAY)` on both the recovered
/// Local header and the synthetic `entries` FieldRead
/// (`jtransform.py` `rewrite_op_getinteriorfield`; `rordereddict.py`
/// `get_ll_dict`).
#[test]
fn interior_header_base_stamps_concrete_array_on_local_and_entries() {
    use super::{
        AccumulatorFacts, InteriorFieldAlias, InteriorHeader, Lowering, RootStackAnalyzer,
        RootStackState, harvest_declared_gc_facts, no_immutable_fields,
    };
    use crate::model::{FieldDescriptor, ValueType};
    use crate::translator::rtyper::lltypesystem::lltype::{
        Array, GCREF, LowLevelType, Ptr, PtrTarget, Struct,
    };
    use majit_charon_reader::ullbc::Unstructured;

    let entry = Struct::new(
        "Entry<ObjectKey, PyObjectRef>",
        vec![
            ("key".into(), GCREF.clone()),
            ("f_valid".into(), LowLevelType::Bool),
            ("value".into(), GCREF.clone()),
            ("f_hash".into(), LowLevelType::Signed),
        ],
    );
    let concrete = Array::gc(LowLevelType::Struct(Box::new(entry)));
    let expected = LowLevelType::Ptr(Box::new(Ptr {
        TO: PtrTarget::Array(concrete.clone()),
    }));

    let llbc = crate::front::mir::tests::empty_llbc();
    let span = serde_json::json!({"data": {
        "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
    }});
    let body: Unstructured = serde_json::from_value(serde_json::json!({
        "locals": {"arg_count": 0, "locals": []}, "body": [], "span": span
    }))
    .unwrap();
    let dont_look_inside = std::collections::HashSet::new();
    let accum = AccumulatorFacts::build(&llbc, &body);
    let tombstoned = std::collections::HashSet::new();
    let gc_struct_ids_llbc = harvest_declared_gc_facts(&llbc).gc_struct_ids();
    let raw_alloc = std::collections::HashSet::<String>::new();
    let root_state = RootStackState::new(&llbc);
    let root_stack = RootStackAnalyzer::new(&llbc, &root_state);
    let mut lowering = Lowering::new(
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
        no_immutable_fields(),
        &raw_alloc,
        &accum,
        &root_stack,
        false,
        false,
    )
    .unwrap();

    let local_var = crate::flowspace::model::Variable::new();
    let local_alias = InteriorFieldAlias {
        header: InteriorHeader::Local {
            local: 0,
            var: local_var.clone(),
        },
        index_local: 1,
        index_var: crate::flowspace::model::Variable::new(),
        array_type_id: "GcArray<Entry<ObjectKey, PyObjectRef>>".into(),
    };
    let local_base = lowering
        .interior_header_base(lowering.graph.startblock, &local_alias, Some(&concrete))
        .expect("Local header");
    assert_eq!(local_base.concretetype().as_ref(), Some(&expected));
    assert_eq!(local_var.concretetype().as_ref(), Some(&expected));

    let recv_var = crate::flowspace::model::Variable::new();
    let entries_alias = InteriorFieldAlias {
        header: InteriorHeader::Entries {
            recv_local: 0,
            recv_var,
            field: FieldDescriptor::new("entries", Some("RDict".into())),
            ty: ValueType::Ref(None),
        },
        index_local: 1,
        index_var: crate::flowspace::model::Variable::new(),
        array_type_id: "GcArray<Entry<ObjectKey, PyObjectRef>>".into(),
    };
    let entries_base = lowering
        .interior_header_base(lowering.graph.startblock, &entries_alias, Some(&concrete))
        .expect("Entries header");
    assert_eq!(entries_base.concretetype().as_ref(), Some(&expected));
    let field_read = lowering
        .graph
        .blocks
        .iter()
        .flat_map(|block| block.operations.iter())
        .find(|op| {
            matches!(
                &op.kind,
                crate::model::OpKind::FieldRead { field, .. } if field.name == "entries"
            )
        })
        .expect("Entries emits FieldRead entries");
    assert_eq!(field_read.result.as_ref(), Some(&entries_base));
    assert_eq!(
        field_read.result.as_ref().and_then(|v| v.concretetype()),
        Some(expected)
    );
}

/// Field-0 inlined parent of a GC class instance is the instance-pointer
/// upcast (`lltype.py` `Struct._first_struct` / `rclass.py`
/// `InstanceRepr.upcast`), not a FieldRead of the prefix.
#[test]
fn gc_class_instance_field0_parent_read_emits_cast_instance() {
    use crate::model::OpKind;
    let path = crate::runtime_names::artifacts::OBJECT_ULLBC;
    let llbc = crate::test_support::load_ullbc(path);
    let graph = crate::test_support::with_shared_lowering(llbc, |context| {
        let fd = llbc
            .iter_local_fns()
            .find(|fd| {
                fd.item_meta.name_path_str().contains("mapdict")
                    && fd
                        .item_meta
                        .source_text
                        .as_deref()
                        .is_some_and(|text| text.contains("fn storage_needed("))
            })
            .expect("mapdict storage_needed in pyre-object LLBC");
        crate::front::mir::lower_fun_decl(context, fd)
            .unwrap_or_else(|err| panic!("lower storage_needed: {err:?}"))
    });
    let ops: Vec<_> = graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .collect();
    let parent_upcast = ops.iter().find(|op| {
        crate::model::cast_instance_root(&op.kind)
            .is_some_and(|root| root.rsplit("::").next() == Some("PlainAttribute"))
    });
    assert!(
        parent_upcast.is_some(),
        "field-0 parent read must be cast_instance of the parent class; graph={}",
        graph.dump()
    );
    assert!(
        ops.iter().all(|op| {
            !matches!(
                &op.kind,
                OpKind::FieldRead { field, .. } if field.name == "base"
            )
        }),
        "field-0 parent must not FieldRead the inlined prefix; graph={}",
        graph.dump()
    );
}

/// Nested field-0 inlined parents of a GC class instance are each an
/// upcast (`lltype.py` `Struct._first_struct` / `rclass.py`
/// `InstanceRepr.upcast`). `(*p).base.base` is two `cast_pointer`
/// steps of the same address, not a FieldRead of either prefix.
#[test]
fn gc_class_instance_nested_field0_parent_read_emits_two_upcasts() {
    use crate::model::OpKind;
    let path = crate::runtime_names::artifacts::OBJECT_ULLBC;
    let llbc = crate::test_support::load_ullbc(path);
    let graph = crate::test_support::with_shared_lowering(llbc, |context| {
        let fd =
            llbc.iter_local_fns()
                .find(|fd| {
                    fd.item_meta.name_path_str().contains("mapdict")
                        && fd.item_meta.source_text.as_deref().is_some_and(|text| {
                            text.contains("fn unboxed_plain_attribute_destructor(")
                        })
                })
                .expect("mapdict unboxed_plain_attribute_destructor in pyre-object LLBC");
        crate::front::mir::lower_fun_decl(context, fd)
            .unwrap_or_else(|err| panic!("lower unboxed_plain_attribute_destructor: {err:?}"))
    });
    let ops: Vec<_> = graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .collect();
    let parent_upcast = |leaf: &str| {
        ops.iter().any(|op| {
            crate::model::cast_instance_root(&op.kind)
                .is_some_and(|root| root.rsplit("::").next() == Some(leaf))
        })
    };
    assert!(
        parent_upcast("PlainAttribute"),
        "first field-0 parent must be cast_instance of PlainAttribute; graph={}",
        graph.dump()
    );
    assert!(
        parent_upcast("AbstractAttribute"),
        "second field-0 parent must be cast_instance of AbstractAttribute; graph={}",
        graph.dump()
    );
    assert!(
        ops.iter().all(|op| {
            !matches!(
                &op.kind,
                OpKind::FieldRead { field, .. } if field.name == "base"
            )
        }),
        "nested field-0 parents must not FieldRead the inlined prefix; graph={}",
        graph.dump()
    );
}

/// Copy/Move of a `FnDef`-typed local is the function constant a `FnDef`
/// Const operand already emits (`bookkeeper.py` `immutablevalue` of a
/// function, `description.py` `FunctionDesc`). rustc MIR can Move the
/// zero-sized item without an assignment.
fn fn_item_move_vs_const_llbc() -> majit_charon_reader::Llbc {
    use crate::front::mir::tests::{
        empty_generics, interior_assign, interior_bb, interior_caller, interior_local,
        interior_opaque, interior_place, interior_return, llbc_with_types,
    };
    let unit = serde_json::json!({
        "Adt": {"id": 0, "builtin": "Tuple", "generics": {"types": []}}
    });
    let fn_ty = serde_json::json!({
        "FnDef": {
            "kind": {"Fun": 1},
            "generics": empty_generics()
        }
    });
    let item = interior_opaque(1, &["fixture", "item"], vec![], unit.clone());
    let from_const = interior_caller(
        "from_const",
        0,
        vec![],
        fn_ty.clone(),
        vec![interior_local(0, None, &fn_ty)],
        vec![interior_bb(
            vec![interior_assign(
                interior_place(0, &fn_ty),
                serde_json::json!({"Use": [{"Const": [{
                    "FnDef": {
                        "kind": {"Fun": 1},
                        "generics": empty_generics()
                    }
                }, fn_ty.clone()]}, "No"]}),
            )],
            interior_return(),
        )],
    );
    let mut from_move = interior_caller(
        "from_move",
        0,
        vec![],
        fn_ty.clone(),
        vec![
            interior_local(0, None, &fn_ty),
            interior_local(1, Some("item"), &fn_ty),
        ],
        vec![interior_bb(
            vec![interior_assign(
                interior_place(0, &fn_ty),
                serde_json::json!({"Use": [
                    {"Move": interior_place(1, &fn_ty)},
                    "No"
                ]}),
            )],
            interior_return(),
        )],
    );
    from_move["def_id"] = serde_json::json!(3);
    llbc_with_types("fixture", vec![], vec![from_const, item, from_move])
}

fn fn_const_define(graph: &FunctionGraph) -> (Vec<String>, Option<crate::parse::CallPath>) {
    let found: Vec<_> = graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter_map(|op| match &op.kind {
            OpKind::Call { target, .. } => crate::model::fn_const_segments(target)
                .map(|segs| (segs.to_vec(), crate::model::fn_const_resolved_path(target))),
            _ => None,
        })
        .collect();
    assert_eq!(
        found.len(),
        1,
        "expected one __fn_const, graph={}",
        graph.dump()
    );
    found.into_iter().next().expect("one __fn_const")
}

#[test]
fn fn_item_move_of_unassigned_local_emits_the_same_fn_const_as_const_operand() {
    let llbc = fn_item_move_vs_const_llbc();
    let from_const = crate::test_support::lower_function(&llbc, "from_const")
        .expect("lower from_const FnDef Const");
    let from_move = crate::test_support::lower_function(&llbc, "from_move")
        .expect("lower Move of unassigned FnDef local");
    let (const_segs, const_resolved) = fn_const_define(&from_const);
    let (move_segs, move_resolved) = fn_const_define(&from_move);
    assert_eq!(
        move_segs, const_segs,
        "Move of a FnDef local must name the same function as Const"
    );
    assert_eq!(
        move_resolved, const_resolved,
        "Move of a FnDef local must resolve to the same FunDecl as Const"
    );
    assert!(
        const_segs.iter().any(|s| s == "item"),
        "fn-item constant must keep the FunDecl leaf; segments={const_segs:?}"
    );
}

/// Combinator capture accepts a Const whose type is a function item
/// (`operand_fn_item_call` dummy-kind arm; `bookkeeper.py`
/// `immutablevalue`).
#[test]
fn combinator_accepts_dummy_kind_fn_item_const() {
    use crate::front::mir::tests::{
        empty_generics, graph_ops, interior_bb, interior_caller, interior_i64, interior_local,
        interior_opaque, interior_place, interior_return, llbc_with_types, result_adt_node,
        result_enum,
    };
    use crate::model::FN_CONST_HEAD;
    let i64_ty = interior_i64();
    let result_ty = result_adt_node(0, i64_ty.clone(), i64_ty.clone());
    let fn_ty = serde_json::json!({
        "FnDef": {
            "kind": {"Fun": 2},
            "generics": empty_generics()
        }
    });
    let map = interior_opaque(
        1,
        &["core", "result", "Result", "map"],
        vec![result_ty.clone(), fn_ty.clone()],
        result_ty.clone(),
    );
    let item = interior_opaque(
        2,
        &["fixture", "item"],
        vec![i64_ty.clone()],
        i64_ty.clone(),
    );
    let mut unwind = interior_return();
    unwind["kind"] = serde_json::json!("UnwindResume");
    let caller = interior_caller(
        "map_fn_item",
        1,
        vec![result_ty.clone()],
        result_ty.clone(),
        vec![
            interior_local(0, None, &result_ty),
            interior_local(1, Some("recv"), &result_ty),
        ],
        vec![
            interior_bb(
                vec![],
                serde_json::json!({
                    "span": interior_return()["span"],
                    "kind": {
                        "Call": {
                            "call": {
                                "func": {
                                    "Regular": {
                                        "kind": {"Fun": 1},
                                        "generics": empty_generics()
                                    }
                                },
                                "args": [
                                    {"Read": interior_place(1, &result_ty)},
                                    {"Const": ["ZeroSized", fn_ty]}
                                ]
                            },
                            "dest": interior_place(0, &result_ty),
                            "target": 2,
                            "on_unwind": 1
                        }
                    }
                }),
            ),
            interior_bb(vec![], unwind),
            interior_bb(vec![], interior_return()),
        ],
    );
    let llbc = llbc_with_types("fixture", vec![result_enum(0)], vec![caller, map, item]);
    let graph = crate::test_support::lower_function(&llbc, "map_fn_item")
        .expect("lower Result::map of a dummy-kind function-item Const");
    let ops = graph_ops(&graph);
    let residual_map = ops.iter().any(|op| match &op.kind {
        OpKind::Call {
            target: CallTarget::Method { name, .. },
            ..
        } => name == "map",
        OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            ..
        } => segments.last().map(String::as_str) == Some("map"),
        _ => false,
    });
    assert!(
        !residual_map,
        "combinator must fold Result::map; graph={}",
        graph.dump()
    );
    let item_call = ops.iter().any(|op| match &op.kind {
        OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            ..
        } => {
            segments.last().map(String::as_str) == Some("item")
                && segments.first().map(String::as_str) != Some(FN_CONST_HEAD)
        }
        _ => false,
    });
    assert!(
        item_call,
        "Ok arm must call the function item; graph={}",
        graph.dump()
    );
}
