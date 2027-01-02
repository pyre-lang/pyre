use super::{
    ConstLit, DecodedConst, bitflags_trait_empty_const, co_fast_flags_const, decode_literal,
    is_class_pytype_assoc_const, primitive_float_const, scalar_to_const_value, static_key_segments,
};
use crate::test_support::mir_json;

use crate::flowspace::model::ConstValue;

use crate::model::{CallTarget, LinkArg, OpKind, PrebuiltConst, PrebuiltGlobalKey};

use majit_charon_reader::{
    Llbc,
    ullbc::{CallFunc, CallKind, FunId, NameSeg, TermKind, TyRef},
};

use crate::front::mir::tests::{
    bool_ty, const_artifact, empty_generics, empty_llbc, fixture_llbc, gctype_impl_row,
    gctype_trait_decl, i32_ty, init_fun, interior_adt, interior_meta, item_meta_json,
    llbc_with_types, llbc_with_types_funs_globals, llbc_with_types_funs_globals_traits,
    llbc_with_types_impls, named_const_global, nullary_calls_ending, option_enum, reader_fun,
    scalar_ty, span_json, u32_ty, u64_ty, unit_fn_ptr, usize_ty,
};

/// `Isize`/`Usize` truncate to the target word (`lltype.py` `cast_primitive`).
#[test]
fn const_cast_int_with_word_truncates_isize_usize_to_target_width() {
    let usize_ty = serde_json::json!({"Integer": {"Unsigned": "Usize"}});
    let isize_ty = serde_json::json!({"Integer": {"Signed": "Isize"}});
    assert_eq!(
        super::const_cast_int_with_word(0x1_0000_0001, &usize_ty, 8),
        Some(0x1_0000_0001)
    );
    assert_eq!(
        super::const_cast_int_with_word(0xffff_ffff, &isize_ty, 8),
        Some(0xffff_ffff)
    );
    assert_eq!(
        super::const_cast_int_with_word(0x1_0000_0001, &usize_ty, 4),
        Some(1)
    );
    assert_eq!(
        super::const_cast_int_with_word(0xffff_ffff, &isize_ty, 4),
        Some(-1)
    );
}

#[test]
fn pytype_identity_lane_selects_the_trait_item_before_the_impl_owner() {
    let trait_path = "pyre_object::lltype::PyreClassPyTypeOf";
    assert!(is_class_pytype_assoc_const(
        "pyre_object::functional::<Impl>::PYTYPE",
        trait_path,
    ));
    assert!(!is_class_pytype_assoc_const(
        "pyre_object::functional::<Impl>::DESCRIPTOR",
        trait_path,
    ));
    assert!(!is_class_pytype_assoc_const(
        "pyre_object::functional::<Impl>::PYNAME",
        trait_path,
    ));
    assert!(!is_class_pytype_assoc_const(
        "other_crate::<Impl>::PYTYPE",
        "other_crate::lltype::PyreClassPyTypeOf",
    ));
}

#[test]
fn decode_char_literal_is_its_int_code_point() {
    let llbc = empty_llbc();
    for (lit, code) in [(">", 0x3e_u32), ("\u{0}", 0), ("\u{10ffff}", 0x10ffff)] {
        let json = serde_json::json!({ "Char": lit });
        assert!(
            matches!(decode_literal(&json), Ok(DecodedConst::UniChar(n)) if n == code),
            "char literal {lit:?} decodes to UniChar({code})",
        );
        // SwitchInt arms rtype through `AbstractUniCharRepr.convert_const`.
        assert!(
            matches!(
                scalar_to_const_value(&json, &llbc),
                Some(ConstValue::UniStr(ref s)) if s == lit
            ),
            "char SwitchInt arm {lit:?} is a length-1 UniStr",
        );
        let scalar = serde_json::json!({ "Scalar": { "Char": ["Char", code.to_string()] } });
        assert!(
            matches!(
                scalar_to_const_value(&scalar, &llbc),
                Some(ConstValue::UniStr(ref s)) if s == lit
            ),
            "Scalar Char code point {code} is a length-1 UniStr",
        );
    }
    assert!(
        decode_literal(&serde_json::json!({ "Str": ">" }))
            .is_ok_and(|c| matches!(c, DecodedConst::Str(ref s) if s == ">"))
    );
}

#[test]
fn decode_scalar_i128_and_u128_preserves_full_width() {
    let signed = serde_json::json!({
        "Scalar": {
            "Signed": ["I128", i128::MIN.to_string()]
        }
    });
    assert!(matches!(
        decode_literal(&signed).expect("decode I128"),
        DecodedConst::Int128(value) if value == i128::MIN
    ));

    let unsigned = serde_json::json!({
        "Scalar": {
            "Unsigned": ["U128", u128::MAX.to_string()]
        }
    });
    assert!(matches!(
        decode_literal(&unsigned).expect("decode U128"),
        DecodedConst::UInt128(value) if value == u128::MAX
    ));

    let word = serde_json::json!({
        "Scalar": {
            "Unsigned": ["Usize", "624"]
        }
    });
    assert!(matches!(
        decode_literal(&word).expect("decode usize"),
        DecodedConst::UInt(624)
    ));
}

#[test]
fn named_const_harvest_scopes_defining_crate_folds() {
    use super::OpKind;
    let mut folds = std::collections::HashMap::new();
    folds.insert(
        "pyre_object::intobject::W_INT_USER_GC_TYPE_ID".to_string(),
        Some(OpKind::ConstUInt(185)),
    );
    let _guard = super::push_named_const_folds(folds);
    assert!(matches!(
        super::named_const_fold_for_path("pyre_object::intobject::W_INT_USER_GC_TYPE_ID"),
        Some(OpKind::ConstUInt(185))
    ));
    assert!(super::named_const_fold_for_path("missing::CONST").is_none());
    drop(_guard);
    assert!(
        super::named_const_fold_for_path("pyre_object::intobject::W_INT_USER_GC_TYPE_ID").is_none()
    );
}

#[test]
fn named_const_merge_restarts_when_a_crate_repeats() {
    use super::OpKind;
    let one = |path: &str, v: u64| {
        let mut m = std::collections::HashMap::new();
        m.insert(path.to_string(), Some(OpKind::ConstUInt(v)));
        m
    };
    // A fresh table for this test, restored when the guard drops.
    let _guard = super::push_named_const_folds(std::collections::HashMap::new());
    super::merge_named_const_folds("pyre_object", one("pyre_object::A", 1));
    super::merge_named_const_folds("pyre_interpreter", one("pyre_interpreter::B", 2));
    assert!(super::named_const_fold_for_path("pyre_object::A").is_some());
    assert!(super::named_const_fold_for_path("pyre_interpreter::B").is_some());
    // `pyre_object` again means a second invocation started: the
    // earlier invocation's entries must not survive into it.
    super::merge_named_const_folds("pyre_object", one("pyre_object::A", 1));
    assert!(super::named_const_fold_for_path("pyre_object::A").is_some());
    assert!(super::named_const_fold_for_path("pyre_interpreter::B").is_none());
}

#[test]
fn harvest_named_const_folds_included_foreign_literal() {
    let path = ["foreign", "THREADLOCAL_WORDS"];
    let llbc = const_artifact(
        "caller",
        serde_json::json!([null, init_fun(1, &path, literal_init_body("33"))]),
        serde_json::json!([
            null,
            named_const_global(
                1,
                &path,
                "pub const THREADLOCAL_WORDS: u32 = 33;",
                false,
                "NamedConst",
                1
            )
        ]),
    );
    let harvested = super::harvest_named_const_folds(&llbc);
    assert_eq!(
        harvested.get("foreign::THREADLOCAL_WORDS"),
        Some(&Some(OpKind::ConstUInt(33))),
        "an --include'd foreign NamedConst with a translated literal init must harvest: {harvested:?}"
    );
}

#[test]
fn harvest_named_const_folds_drops_ambiguous_normalized_path() {
    let path = ["fixture", "shared", "CONST"];
    let llbc = const_artifact(
        "fixture",
        serde_json::json!([
            null,
            init_fun(1, &path, literal_init_body("1")),
            init_fun(2, &path, literal_init_body("2")),
        ]),
        serde_json::json!([
            null,
            named_const_global(1, &path, "pub const CONST: u32 = 1;", true, "NamedConst", 1),
            named_const_global(2, &path, "pub const CONST: u32 = 2;", true, "NamedConst", 2),
        ]),
    );
    let harvested = super::harvest_named_const_folds(&llbc);
    assert_eq!(
        harvested.get("fixture::shared::CONST"),
        Some(&None),
        "distinct values under one name_path must harvest as ambiguous: {harvested:?}"
    );
}

#[test]
fn harvest_named_const_folds_poisons_mixed_opacity_path() {
    let path = ["fixture", "shared", "CONST"];
    let llbc = const_artifact(
        "fixture",
        serde_json::json!([null, init_fun(1, &path, literal_init_body("1"))]),
        serde_json::json!([
            null,
            named_const_global(1, &path, "pub const CONST: u32 = 1;", true, "NamedConst", 1),
            {
                "def_id": 2,
                "item_meta": item_meta_json(&path, "pub const CONST: u32;", true),
                "global_kind": "NamedConst",
                "ty": u32_ty(),
                "value": "Opaque"
            }
        ]),
    );
    let harvested = super::harvest_named_const_folds(&llbc);
    assert_eq!(
        harvested.get("fixture::shared::CONST"),
        Some(&None),
        "mixed foldable and opaque decls at one name_path must poison: {harvested:?}"
    );
}

#[test]
fn harvest_named_const_folds_keeps_single_opaque_decl_absent() {
    let path = ["fixture", "shared", "CONST"];
    let llbc = const_artifact(
        "fixture",
        serde_json::json!([null]),
        serde_json::json!([
            null,
            {
                "def_id": 1,
                "item_meta": item_meta_json(&path, "pub const CONST: u32;", true),
                "global_kind": "NamedConst",
                "ty": u32_ty(),
                "value": "Opaque"
            }
        ]),
    );
    let harvested = super::harvest_named_const_folds(&llbc);
    assert!(
        !harvested.contains_key("fixture::shared::CONST"),
        "a single opaque decl must not harvest: {harvested:?}"
    );
}

#[test]
fn merge_named_const_folds_poisons_cross_artefact_ambiguity() {
    use super::OpKind;
    let some = |path: &str, v: u64| {
        let mut m = std::collections::HashMap::new();
        m.insert(path.to_string(), Some(OpKind::ConstUInt(v)));
        m
    };
    let none = |path: &str| {
        let mut m = std::collections::HashMap::new();
        m.insert(path.to_string(), None);
        m
    };
    let _guard = super::push_named_const_folds(std::collections::HashMap::new());
    super::merge_named_const_folds("crate_a", some("shared::P", 1));
    super::merge_named_const_folds("crate_b", none("shared::P"));
    assert!(super::named_const_fold_for_path("shared::P").is_none());
    super::merge_named_const_folds("crate_c", some("shared::Q", 1));
    super::merge_named_const_folds("crate_d", some("shared::Q", 2));
    assert!(super::named_const_fold_for_path("shared::Q").is_none());
    super::merge_named_const_folds("crate_e", some("shared::R", 1));
    super::merge_named_const_folds("crate_f", some("shared::R", 1));
    assert!(matches!(
        super::named_const_fold_for_path("shared::R"),
        Some(OpKind::ConstUInt(1))
    ));
}

#[test]
fn const_eval_overflow_intrinsic_folds_mul_with_overflow() {
    let llbc = const_artifact(
        "core",
        serde_json::json!([
            null,
            {
                "def_id": 1,
                "item_meta": item_meta_json(
                    &["core", "intrinsics", "mul_with_overflow"],
                    "",
                    false
                ),
                "signature": mir_json::signature(
                    serde_json::json!([usize_ty(), usize_ty()]),
                    usize_ty(),
                ),
                "body": "Opaque",
            },
        ]),
        serde_json::json!([null]),
    );
    assert!(matches!(
        super::const_eval_overflow_intrinsic(&llbc, 1, &[ConstLit::UInt(25), ConstLit::UInt(8)]),
        Some(ConstLit::CheckedUInt(200, false))
    ));
    assert!(super::const_eval_overflow_intrinsic(&llbc, 1, &[ConstLit::UInt(25)]).is_none());
}

#[test]
fn harvest_named_const_folds_included_foreign_overflow_init() {
    let ty = usize_ty();
    let init_path = ["foreign", "TLFIELD_OFS"];
    let pair_local = serde_json::json!({"kind": {"Local": 1}, "ty": ty});
    let init_body = mir_json::unstructured(
        span_json(),
        0,
        serde_json::json!([
            {"index": 0, "name": null, "span": span_json(), "ty": ty},
            {"index": 1, "name": null, "span": span_json(), "ty": ty}
        ]),
        serde_json::json!([
            mir_json::block(
                span_json(),
                serde_json::json!([]),
                mir_json::call(
                    mir_json::fun(
                        1,
                        serde_json::json!({
                            "regions": [],
                            "types": [ty],
                            "const_generics": [],
                            "trait_refs": []
                        }),
                    ),
                    serde_json::json!([
                        {"Const": unsigned_usize_const("25")},
                        {"Const": unsigned_usize_const("8")}
                    ]),
                    serde_json::json!({"kind": {"Local": 1}, "ty": ty}),
                    2,
                    1,
                ),
            ),
            mir_json::block(span_json(), serde_json::json!([]), "UnwindResume"),
            mir_json::block(
                span_json(),
                serde_json::json!([{
                    "span": span_json(),
                    "kind": {"Assign": [
                        {"kind": {"Local": 0}, "ty": ty},
                        {"Use": [{"Read": {
                            "kind": {"Projection": [pair_local, {"Field": [null, 0]}]},
                            "ty": ty
                        }}, "No"]}
                    ]}
                }]),
                "Return",
            ),
        ]),
    );
    let llbc = const_artifact(
        "caller",
        serde_json::json!([
            null,
            {
                "def_id": 1,
                "item_meta": item_meta_json(
                    &["core", "intrinsics", "mul_with_overflow"],
                    "",
                    false
                ),
                "signature": mir_json::signature(serde_json::json!([ty, ty]), &ty),
                "body": "Opaque",
            },
            init_usize_fun(2, &init_path, init_body),
        ]),
        serde_json::json!([
            null,
            named_usize_const_global(
                1,
                &init_path,
                "pub const TLFIELD_OFS: usize = 25 * 8;",
                false,
                2
            )
        ]),
    );
    let harvested = super::harvest_named_const_folds(&llbc);
    assert_eq!(
        harvested.get("foreign::TLFIELD_OFS"),
        Some(&Some(OpKind::ConstUInt(200))),
        "an --include'd foreign NamedConst whose init is mul_with_overflow must harvest: {harvested:?}"
    );
}

/// `u64::BITS` and `u16::BITS` are both declared `u32` and share the
/// rendered path `core::num::<Impl>::BITS`; the impl's `Self` type is what
/// tells them apart.
#[test]
fn core_num_bits_folds_to_the_width_of_the_impl_self_type() {
    let bits_global = |def_id: u64, width: &str| {
        let mut global = named_const_global(
            def_id,
            &["core", "num", "BITS"],
            "",
            false,
            "NamedConst",
            def_id,
        );
        let owner = serde_json::json!({"Scalar": {"Integer": {"Unsigned": width}}});
        global["item_meta"]["name"] = serde_json::json!([
            {"Ident": ["core", 0]},
            {"Ident": ["num", 0]},
            {"Impl": {"Ty": {"params": empty_generics(), "skip_binder": owner, "kind": "InherentImplBlock"}}},
            {"Ident": ["BITS", 0]},
        ]);
        global
    };
    let llbc = const_artifact(
        "caller",
        serde_json::json!([
            null,
            init_fun(1, &["core", "num", "BITS"], serde_json::json!("Opaque")),
            init_fun(2, &["core", "num", "BITS"], serde_json::json!("Opaque")),
        ]),
        serde_json::json!([null, bits_global(1, "U64"), bits_global(2, "U16")]),
    );
    assert!(matches!(
        super::eval_global_const_lit(&llbc, 1, 0),
        Some(ConstLit::UInt(64))
    ));
    assert!(matches!(
        super::eval_global_const_lit(&llbc, 2, 0),
        Some(ConstLit::UInt(16))
    ));
}

#[test]
fn const_eval_binop_declines_width_and_sign_ambiguous_folds() {
    use super::{ConstLit, const_eval_binop};
    use serde_json::json;

    // Wrapping Add/Sub/Mul: the i64 carrier has no operand width, so
    // `255u8 + 1` (wraps to 0, not 256) must residualize.
    assert!(
        const_eval_binop(
            &json!({ "Add": "Wrap" }),
            ConstLit::Int(255),
            ConstLit::Int(1)
        )
        .is_none()
    );
    assert!(
        const_eval_binop(
            &json!({ "Sub": "Wrap" }),
            ConstLit::Int(0),
            ConstLit::Int(1)
        )
        .is_none()
    );
    assert!(
        const_eval_binop(
            &json!({ "Mul": "Wrap" }),
            ConstLit::Int(16),
            ConstLit::Int(16)
        )
        .is_none()
    );
    // Non-wrapping (panic-checked) forms still fold: a valid const
    // initializer never overflows, so checked_* is exact.
    assert!(matches!(
        const_eval_binop(
            &json!({ "Add": "Panic" }),
            ConstLit::Int(255),
            ConstLit::Int(1)
        ),
        Some(ConstLit::Int(256))
    ));

    // Right shift with a negative carrier is signedness-ambiguous
    // (`u64::MAX >> 1` collapsed to `-1 >> 1`) — decline.
    assert!(
        const_eval_binop(
            &json!({ "Shr": "Wrap" }),
            ConstLit::Int(-1),
            ConstLit::Int(1)
        )
        .is_none()
    );
    // A non-negative left operand shifts identically signed/unsigned.
    assert!(matches!(
        const_eval_binop(
            &json!({ "Shr": "Wrap" }),
            ConstLit::Int(0x7fff_ffff),
            ConstLit::Int(1)
        ),
        Some(ConstLit::Int(0x3fff_ffff))
    ));

    // Census fold targets survive: SMALL_MAX = `(1i64<<62)-1` builds
    // from a Shl and a SubChecked; SMALL_MIN negates the same Shl.
    assert!(matches!(
        const_eval_binop(&json!({ "Shl": "Panic" }), ConstLit::Int(1), ConstLit::Int(62)),
        Some(ConstLit::Int(v)) if v == 1i64 << 62
    ));
    assert!(matches!(
        const_eval_binop(&json!("SubChecked"), ConstLit::Int(1i64 << 62), ConstLit::Int(1)),
        Some(ConstLit::Checked(v, false)) if v == (1i64 << 62) - 1
    ));
    assert!(matches!(
        const_eval_binop(&json!("AddChecked"), ConstLit::Int(1i64 << 62), ConstLit::Int(1)),
        Some(ConstLit::Checked(v, false)) if v == (1i64 << 62) + 1
    ));
}

/// `pub const MEMBER_DIRECT_FLAG: u32 = 1 << 31` (typedef.rs) records a
/// mixed-signedness pair, because an unsuffixed shift amount defaults to
/// `i32` while the shifted value is `u32`.  Charon plants the
/// shift-overflow assert (`31i32 as u32 < 32u32`) ahead of it, which is a
/// mixed pair too, so both halves have to fold or the const falls through
/// to a residual accessor call no registry can bind.
#[test]
fn const_eval_binop_folds_mixed_signedness_shifts_and_comparisons() {
    use super::{ConstLit, const_eval_binop};
    use serde_json::json;

    // The shift itself: `1u32 << 31i32`.
    assert!(matches!(
        const_eval_binop(
            &json!({ "Shl": "Wrap" }),
            ConstLit::UInt(1),
            ConstLit::Int(31)
        ),
        Some(ConstLit::UInt(v)) if v == 1u64 << 31
    ));
    // The overflow assert's comparison: `31u32 < 32u32` reached with the
    // cast's signedness dropped into the `Int` carrier.
    assert!(matches!(
        const_eval_binop(&json!("Lt"), ConstLit::Int(31), ConstLit::UInt(32)),
        Some(ConstLit::Bool(true))
    ));
    assert!(matches!(
        const_eval_binop(&json!("Ge"), ConstLit::UInt(32), ConstLit::Int(31)),
        Some(ConstLit::Bool(true))
    ));

    // A negative signed side makes the two carriers disagree on the
    // value — stay declined, as the `Shr` sign guard already does.
    assert!(
        const_eval_binop(
            &json!({ "Shl": "Wrap" }),
            ConstLit::UInt(1),
            ConstLit::Int(-1)
        )
        .is_none()
    );
    assert!(const_eval_binop(&json!("Lt"), ConstLit::Int(-1), ConstLit::UInt(0)).is_none());

    // Mixed arithmetic stays declined: the pair leaves the result *type*
    // undetermined, and Rust needs an explicit cast to write it at all.
    assert!(
        const_eval_binop(
            &json!({ "Add": "Panic" }),
            ConstLit::UInt(1),
            ConstLit::Int(1)
        )
        .is_none()
    );
}

#[test]
fn const_eval_binop_folds_float_overflow_to_infinity() {
    use super::{ConstLit, const_eval_binop, const_eval_unop};
    use serde_json::json;

    let product = const_eval_binop(
        &json!({ "Mul": "Wrap" }),
        ConstLit::Float((1e200_f64).to_bits()),
        ConstLit::Float((1e200_f64).to_bits()),
    );
    match product {
        Some(ConstLit::Float(bits)) => {
            assert!(f64::from_bits(bits).is_infinite(), "1e200*1e200 is inf")
        }
        other => panic!("expected inf, got {other:?}"),
    }
    let f32_product = const_eval_binop(
        &json!({ "Mul": "Wrap" }),
        ConstLit::SingleFloat((1e20_f32).to_bits()),
        ConstLit::SingleFloat((1e20_f32).to_bits()),
    );
    match f32_product {
        Some(ConstLit::SingleFloat(bits)) => {
            assert!(f32::from_bits(bits).is_infinite(), "1e20*1e20 f32 is inf")
        }
        other => panic!("expected f32 inf, got {other:?}"),
    }
    assert!(matches!(
        const_eval_unop(&json!("Neg"), ConstLit::Float(1.0f64.to_bits())),
        Some(ConstLit::Float(bits)) if f64::from_bits(bits) == -1.0
    ));
    assert!(matches!(
        const_eval_unop(&json!("Neg"), ConstLit::SingleFloat(1.0f32.to_bits())),
        Some(ConstLit::SingleFloat(bits)) if f32::from_bits(bits) == -1.0
    ));
}

#[test]
fn const_eval_binop_folds_float_inf_div_inf_to_nan() {
    use super::{ConstLit, const_eval_binop};
    use serde_json::json;

    let inf = ConstLit::Float(f64::INFINITY.to_bits());
    match const_eval_binop(&json!({ "Div": "UB" }), inf.clone(), inf) {
        Some(ConstLit::Float(bits)) => {
            assert!(f64::from_bits(bits).is_nan(), "inf/inf is NaN")
        }
        other => panic!("expected NaN, got {other:?}"),
    }
}

#[test]
fn const_eval_binop_folds_float_comparison() {
    use super::{ConstLit, const_eval_binop};
    use serde_json::json;

    assert!(matches!(
        const_eval_binop(
            &json!("Lt"),
            ConstLit::Float(1.0f64.to_bits()),
            ConstLit::Float(2.0f64.to_bits())
        ),
        Some(ConstLit::Bool(true))
    ));
    assert!(matches!(
        const_eval_binop(
            &json!("Eq"),
            ConstLit::Float(f64::NAN.to_bits()),
            ConstLit::Float(f64::NAN.to_bits())
        ),
        Some(ConstLit::Bool(false))
    ));
    assert!(matches!(
        const_eval_binop(
            &json!("Lt"),
            ConstLit::SingleFloat(1.0f32.to_bits()),
            ConstLit::SingleFloat(2.0f32.to_bits())
        ),
        Some(ConstLit::Bool(true))
    ));
}

fn f64_ty() -> serde_json::Value {
    serde_json::json!({"Scalar": {"Float": "F64"}})
}

fn float_const(text: &str) -> serde_json::Value {
    serde_json::json!([{"Float": {"value": text, "ty": "F64"}}, f64_ty()])
}

fn named_f64_const_global(
    def_id: u64,
    path: &[&str],
    source_text: &str,
    is_local: bool,
    init: u64,
) -> serde_json::Value {
    let mut global = named_const_global(def_id, path, source_text, is_local, "NamedConst", init);
    let ty = f64_ty();
    global["ty"] = ty.clone();
    global["value"]["Value"][1][1] = ty;
    global
}

fn init_f64_fun(def_id: u64, path: &[&str], body: serde_json::Value) -> serde_json::Value {
    let mut fun = init_fun(def_id, path, body);
    fun["signature"]["output"] = f64_ty();
    fun
}

/// `P14 = 0.25 * std::f64::consts::PI`: the initializer reads a core
/// float constant whose body is Opaque.
fn mul_core_pi_init_body(pi_id: u64) -> serde_json::Value {
    let ty = f64_ty();
    serde_json::json!({"Unstructured": {
        "span": span_json(),
        "locals": {"arg_count": 0, "locals": [
            {"index": 0, "name": null, "span": span_json(), "ty": ty}
        ]},
        "body": [{
            "statements": [{
                "span": span_json(),
                "kind": {"Assign": [
                    {"kind": {"Local": 0}, "ty": ty},
                    {"BinaryOp": [
                        {"Mul": "Wrap"},
                        {"Const": float_const("0.25")},
                        {"Read": {"kind": {"Global": {
                            "generics": empty_generics(),
                            "id": pi_id
                        }}, "ty": ty}}
                    ]}
                ]}
            }],
            "kind": "Regular",
            "terminator": {"span": span_json(), "kind": "Return"}
        }]
    }})
}

#[test]
fn eval_global_const_lit_folds_init_from_core_float_const() {
    let pi_path = ["core", "f64", "consts", "PI"];
    let p14_path = ["fixture", "P14"];
    let llbc = const_artifact(
        "fixture",
        serde_json::json!([
            null,
            init_f64_fun(1, &pi_path, serde_json::json!("Opaque")),
            init_f64_fun(2, &p14_path, mul_core_pi_init_body(1)),
        ]),
        serde_json::json!([
            null,
            named_f64_const_global(1, &pi_path, "pub const PI: f64;", false, 1),
            named_f64_const_global(
                2,
                &p14_path,
                "const P14: f64 = 0.25 * std::f64::consts::PI;",
                true,
                2
            ),
        ]),
    );
    match super::eval_global_const_lit(&llbc, 2, 0) {
        Some(ConstLit::Float(bits)) => {
            assert_eq!(bits, (0.25 * std::f64::consts::PI).to_bits())
        }
        other => panic!("P14 must fold from core PI, got {other:?}"),
    }
}

fn from_bits_init_body(fun_id: u64, bits: u64) -> serde_json::Value {
    let ty = f64_ty();
    mir_json::unstructured(
        span_json(),
        0,
        serde_json::json!([
            {"index": 0, "name": null, "span": span_json(), "ty": ty}
        ]),
        serde_json::json!([
            mir_json::block(
                span_json(),
                serde_json::json!([]),
                mir_json::call(
                    mir_json::fun(fun_id, empty_generics()),
                    serde_json::json!([{"Const": [
                        {"Integer": {"Unsigned": ["U64", bits.to_string()]}},
                        u64_ty()
                    ]}]),
                    serde_json::json!({"kind": {"Local": 0}, "ty": ty}),
                    1,
                    2,
                ),
            ),
            mir_json::block(span_json(), serde_json::json!([]), "Return"),
            mir_json::block(span_json(), serde_json::json!([]), "UnwindResume"),
        ]),
    )
}

#[test]
fn const_eval_init_body_folds_f64_from_bits() {
    let bits = 0x5fdfffffffffffff_u64;
    let path = ["fixture", "CM_SQRT_LARGE_DOUBLE"];
    let from_bits = serde_json::json!({
        "def_id": 2,
        "item_meta": item_meta_json(&["core", "f64", "<Impl>", "from_bits"], "", false),
        "signature": mir_json::signature(serde_json::json!([u64_ty()]), f64_ty()),
        "body": "Opaque",
    });
    let llbc = const_artifact(
        "fixture",
        serde_json::json!([
            null,
            init_f64_fun(1, &path, from_bits_init_body(2, bits)),
            from_bits,
        ]),
        serde_json::json!([null]),
    );
    let init = llbc
        .fn_by_id(1)
        .and_then(|fd| fd.unstructured())
        .expect("from_bits init body");
    let op = super::const_eval_init_body(&llbc, &init).expect("from_bits folds");
    assert!(
        matches!(op, OpKind::ConstFloat(got) if got == bits),
        "from_bits({bits:#x}) is ConstFloat, got {op:?}"
    );
    let transmute = const_eval_unop_transmute_from_bits(bits);
    assert!(
        matches!(transmute, Some(ConstLit::Float(got)) if got == bits),
        "equal-width transmute is from_bits, got {transmute:?}"
    );
}

fn const_eval_unop_transmute_from_bits(bits: u64) -> Option<ConstLit> {
    super::const_eval_unop(
        &serde_json::json!({ "Cast": "Transmute" }),
        ConstLit::UInt(bits),
    )
}

/// `rcomplex` / `special_value` float module globals must reach the graph
/// as `Constant` (`flowcontext.py` `find_global`), not as a nullary call
/// of the constant's own path.
#[test]
fn rcomplex_float_module_consts_are_not_residual_calls() {
    let path = crate::runtime_names::artifacts::MAJIT_RLIB_ULLBC;
    let Some(llbc) = crate::test_support::load_ullbc_if_present(path) else {
        return;
    };
    for name in [
        "rcomplex::c_abs",
        "rcomplex::c_sqrt",
        "rcomplex::c_exp",
        "rcomplex::c_phase",
    ] {
        let graph = crate::test_support::lower_function(llbc, name)
            .unwrap_or_else(|e| panic!("{name}: {e:?}"));
        for op in graph.blocks.iter().flat_map(|block| &block.operations) {
            let OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } = &op.kind
            else {
                continue;
            };
            for pair in segments.windows(2) {
                let owner = pair[0].as_str();
                let leaf = pair[1].as_str();
                if matches!(owner, "special_value" | "rcomplex")
                    && leaf.chars().all(|c| c.is_ascii_uppercase() || c == '_')
                    && leaf.chars().any(|c| c.is_ascii_alphabetic())
                {
                    panic!("{name} residual call {segments:?}\n{}", graph.dump());
                }
            }
        }
    }
}

#[test]
fn const_narrow_to_target_truncates_to_the_destination_width() {
    use super::{ConstLit, const_narrow_to_target};
    use serde_json::json;

    let u8_ty = json!({ "Integer": { "Unsigned": "U8" } });
    assert!(matches!(
        const_narrow_to_target(Some(&u8_ty), ConstLit::UInt(400)),
        ConstLit::UInt(144)
    ));
    // A signed destination re-extends rather than masking.
    let i8_ty = json!({ "Integer": { "Signed": "I8" } });
    assert!(matches!(
        const_narrow_to_target(Some(&i8_ty), ConstLit::UInt(200)),
        ConstLit::Int(-56)
    ));
    // The u32 flag itself is already in range and must survive intact.
    let u32_ty = json!({ "Integer": { "Unsigned": "U32" } });
    assert!(matches!(
        const_narrow_to_target(Some(&u32_ty), ConstLit::UInt(1 << 31)),
        ConstLit::UInt(v) if v == 1u64 << 31
    ));
    // Non-integer and absent destinations pass the value through.
    assert!(matches!(
        const_narrow_to_target(None, ConstLit::Int(7)),
        ConstLit::Int(7)
    ));
    let bool_ty = json!({ "Bool": [] });
    assert!(matches!(
        const_narrow_to_target(Some(&bool_ty), ConstLit::Bool(true)),
        ConstLit::Bool(true)
    ));
}

fn const_expr_integer(signed: bool, width: &str, text: &str) -> serde_json::Value {
    let int = if signed {
        serde_json::json!({"Signed": [width, text]})
    } else {
        serde_json::json!({"Unsigned": [width, text]})
    };
    let ty_int = if signed {
        serde_json::json!({"Signed": width})
    } else {
        serde_json::json!({"Unsigned": width})
    };
    serde_json::json!([
        {"Integer": int},
        {"Scalar": {"Integer": ty_int}}
    ])
}

fn const_expr_cast(
    inner: serde_json::Value,
    cast_kind: serde_json::Value,
    dest_ty: serde_json::Value,
) -> serde_json::Value {
    serde_json::json!([{"Cast": [inner, cast_kind]}, dest_ty])
}

#[test]
fn decode_constant_cast_narrows_integer_and_rejects_lossy() {
    use super::{DecodedConst, LowerError, decode_constant};

    let llbc = fixture_llbc();
    let u8_ty = serde_json::json!({"Scalar": {"Integer": {"Unsigned": "U8"}}});
    let narrowed = decode_constant(
        &llbc,
        &const_expr_cast(
            const_expr_integer(true, "I32", "300"),
            serde_json::json!({"Scalar": {"Integer": {"Unsigned": "U8"}}}),
            u8_ty,
        ),
    );
    assert!(
        matches!(narrowed, Ok(DecodedConst::UInt(44))),
        "300 as u8 is 44"
    );

    let u32_ty = serde_json::json!({"Scalar": {"Integer": {"Unsigned": "U32"}}});
    let sign = decode_constant(
        &llbc,
        &const_expr_cast(
            const_expr_integer(true, "I64", "-1"),
            serde_json::json!({"Scalar": {"Integer": {"Unsigned": "U32"}}}),
            u32_ty,
        ),
    );
    assert!(
        matches!(sign, Ok(DecodedConst::UInt(4_294_967_295))),
        "-1 i64 as u32 is 4294967295"
    );

    let f64_ty = serde_json::json!({"Scalar": {"Float": "F64"}});
    let int_to_float = decode_constant(
        &llbc,
        &const_expr_cast(
            const_expr_integer(true, "I32", "300"),
            serde_json::json!({"Scalar": {"Float": "F64"}}),
            f64_ty,
        ),
    );
    assert!(
        matches!(
            int_to_float,
            Err(LowerError::Unsupported(ref msg)) if msg.contains("Cast constant not folded")
        ),
        "int→float Cast must not identity-fold"
    );

    let raw_ptr = decode_constant(
        &llbc,
        &const_expr_cast(
            const_expr_integer(true, "I64", "0"),
            serde_json::json!({"RawPtr": {"Deduplicated": 0}}),
            serde_json::json!({"RawPtr": {"Deduplicated": 0}}),
        ),
    );
    assert!(
        matches!(
            raw_ptr,
            Err(LowerError::Unsupported(ref msg)) if msg.contains("Cast constant not folded")
        ),
        "RawPtr Cast must not identity-fold"
    );
}

#[test]
fn decode_constant_ptr_is_not_the_pointee_and_ref_matches_10_04() {
    use super::{LowerError, decode_constant};

    let llbc = fixture_llbc();
    let seven = const_expr_integer(false, "U8", "7");
    let ptr = serde_json::json!([
        {"Ptr": [{"kind": {"Value": seven.clone()}}]},
        {"RawPtr": ["Erased", {"Scalar": {"Integer": {"Unsigned": "U8"}}}, "Const"]}
    ]);
    let ptr_decoded = decode_constant(&llbc, &ptr);
    assert!(
        matches!(
            ptr_decoded,
            Err(LowerError::Unsupported(ref msg)) if msg.contains("raw pointer constant")
        ),
        "Ptr must stay a pointer (`PtrRepr.convert_const`)"
    );

    let shared = serde_json::json!([
        {"Ref": [{"kind": {"Value": seven}}]},
        {"Ref": ["Erased", {"Scalar": {"Integer": {"Unsigned": "U8"}}}, "Shared"]}
    ]);
    let ref_decoded = decode_constant(&llbc, &shared);
    assert!(
        matches!(
            ref_decoded,
            Err(LowerError::Unsupported(ref msg)) if msg.contains("reference constant")
        ),
        "10.04 decode_constant had no Ref peel"
    );
}

#[test]
fn decode_constant_opaque_typeid_pointer_is_the_opaque_path() {
    use super::{DecodedConst, decode_constant};

    let llbc = fixture_llbc();
    let expr = serde_json::json!([
        {"Opaque": "pointer into a `TypeId`"},
        {"RawPtr": ["Erased", {"Scalar": {"Integer": {"Unsigned": "U8"}}}, "Const"]}
    ]);
    match decode_constant(&llbc, &expr) {
        Ok(DecodedConst::Str(s)) => {
            assert_eq!(s, "opaque:pointer into a `TypeId`")
        }
        Ok(_) => panic!("Opaque TypeId must take the Opaque path, got a non-Str constant"),
        Err(err) => panic!("Opaque TypeId must take the Opaque path, got {err}"),
    }
}

/// A fieldless-enum discriminant is the by-value constant
/// (`tyref_to_value_type` Int / `AggregateShape::Discriminant` ConstInt).
#[test]
fn const_lit_to_op_fieldless_enum_disc_is_constint() {
    use crate::model::OpKind;
    assert!(matches!(
        super::const_lit_to_op(super::ConstLit::EnumDisc(2)),
        Some(OpKind::ConstInt(2))
    ));
}

fn unsigned_const(width: &str, text: &str) -> serde_json::Value {
    serde_json::json!([{"Integer": {"Unsigned": [width, text]}}, u32_ty()])
}

fn literal_init_body(value: &str) -> serde_json::Value {
    let ty = u32_ty();
    serde_json::json!({"Unstructured": {
        "span": span_json(),
        "locals": {"arg_count": 0, "locals": [
            {"index": 0, "name": null, "span": span_json(), "ty": ty}
        ]},
        "body": [{
            "statements": [{
                "span": span_json(),
                "kind": {"Assign": [
                    {"kind": {"Local": 0}, "ty": ty},
                    {"Use": [{"Const": unsigned_const("U32", value)}, "No"]}
                ]}
            }],
            "kind": "Regular",
            "terminator": {"span": span_json(), "kind": "Return"}
        }]
    }})
}

fn char_as_u32_init_body(ch: &str) -> serde_json::Value {
    let ty = u32_ty();
    serde_json::json!({"Unstructured": {
        "span": span_json(),
        "locals": {"arg_count": 0, "locals": [
            {"index": 0, "name": null, "span": span_json(), "ty": ty}
        ]},
        "body": [{
            "statements": [{
                "span": span_json(),
                "kind": {"Assign": [
                    {"kind": {"Local": 0}, "ty": ty},
                    {"UnaryOp": [
                        {"Cast": {"Scalar": {"Integer": {"Unsigned": "U32"}}}},
                        {"Const": [{"Char": ch}, {"Scalar": "Char"}]}
                    ]}
                ]}
            }],
            "kind": "Regular",
            "terminator": {"span": span_json(), "kind": "Return"}
        }]
    }})
}

fn add_init_body(lhs: &str, rhs: &str) -> serde_json::Value {
    let ty = u32_ty();
    serde_json::json!({"Unstructured": {
        "span": span_json(),
        "locals": {"arg_count": 0, "locals": [
            {"index": 0, "name": null, "span": span_json(), "ty": ty}
        ]},
        "body": [{
            "statements": [{
                "span": span_json(),
                "kind": {"Assign": [
                    {"kind": {"Local": 0}, "ty": ty},
                    {"BinaryOp": [
                        "Add",
                        {"Const": unsigned_const("U32", lhs)},
                        {"Const": unsigned_const("U32", rhs)}
                    ]}
                ]}
            }],
            "kind": "Regular",
            "terminator": {"span": span_json(), "kind": "Return"}
        }]
    }})
}

fn call_init_body() -> serde_json::Value {
    let ty = u32_ty();
    mir_json::unstructured(
        span_json(),
        0,
        serde_json::json!([
            {"index": 0, "name": null, "span": span_json(), "ty": ty}
        ]),
        serde_json::json!([
            mir_json::block(
                span_json(),
                serde_json::json!([]),
                mir_json::call(
                    mir_json::fun(2, empty_generics()),
                    serde_json::json!([]),
                    serde_json::json!({"kind": {"Local": 0}, "ty": ty}),
                    1,
                    1,
                ),
            ),
            mir_json::block(span_json(), serde_json::json!([]), "Return"),
        ]),
    )
}

fn unsigned_usize_const(text: &str) -> serde_json::Value {
    serde_json::json!([{"Integer": {"Unsigned": ["Usize", text]}}, usize_ty()])
}

fn size_of_fun(def_id: u64) -> serde_json::Value {
    serde_json::json!({
        "def_id": def_id,
        "item_meta": item_meta_json(&["core", "mem", "size_of"], "", false),
        "signature": mir_json::signature(serde_json::json!([]), usize_ty()),
        "body": "Opaque",
    })
}

fn init_usize_fun(def_id: u64, path: &[&str], body: serde_json::Value) -> serde_json::Value {
    serde_json::json!({
        "def_id": def_id,
        "item_meta": item_meta_json(path, "", true),
        "signature": mir_json::signature(serde_json::json!([]), usize_ty()),
        "src": {"GlobalInitializer": {"id": def_id}},
        "body": body,
    })
}

fn named_usize_const_global(
    def_id: u64,
    path: &[&str],
    source_text: &str,
    is_local: bool,
    init: u64,
) -> serde_json::Value {
    serde_json::json!({
        "def_id": def_id,
        "item_meta": item_meta_json(path, source_text, is_local),
        "global_kind": "NamedConst",
        "ty": usize_ty(),
        "value": {"Value": [0, [{"Call": [{"kind": {"Fun": init}, "generics": {"regions": [], "types": [], "const_generics": [], "trait_refs": []}}, []]}, usize_ty()]]}
    })
}

fn size_of_init_body(size_of_id: u64, arg_ty: serde_json::Value) -> serde_json::Value {
    let dest_ty = usize_ty();
    mir_json::unstructured(
        span_json(),
        0,
        serde_json::json!([
            {"index": 0, "name": null, "span": span_json(), "ty": dest_ty}
        ]),
        serde_json::json!([
            mir_json::block(
                span_json(),
                serde_json::json!([]),
                mir_json::call(
                    mir_json::fun(
                        &size_of_id,
                        serde_json::json!({
                            "regions": [],
                            "types": [arg_ty],
                            "const_generics": [],
                            "trait_refs": []
                        }),
                    ),
                    serde_json::json!([]),
                    serde_json::json!({"kind": {"Local": 0}, "ty": dest_ty}),
                    2,
                    1,
                ),
            ),
            mir_json::block(span_json(), serde_json::json!([]), "UnwindResume"),
            mir_json::block(span_json(), serde_json::json!([]), "Return"),
        ]),
    )
}

fn size_of_usize_init_body(size_of_id: u64) -> serde_json::Value {
    size_of_init_body(size_of_id, usize_ty())
}

fn size_of_call_fun(
    def_id: u64,
    path: &[&str],
    size_of_id: u64,
    arg_ty: serde_json::Value,
) -> serde_json::Value {
    serde_json::json!({
        "def_id": def_id,
        "item_meta": item_meta_json(path, "", true),
        "signature": mir_json::signature(serde_json::json!([]), usize_ty()),
        "body": size_of_init_body(size_of_id, arg_ty),
    })
}

fn nominal_adt_type_decl(def_id: u64, path: &[&str], ptr_metadata: &str) -> serde_json::Value {
    serde_json::json!({
        "def_id": def_id,
        "item_meta": item_meta_json(path, "", true),
        "kind": {"Struct": []},
        "ptr_metadata": ptr_metadata
    })
}

fn raw_ptr_to_nominal_adt(id: u64) -> serde_json::Value {
    serde_json::json!({
        "RawPtr": [{
            "Adt": {
                "id": id,
                "generics": empty_generics(),
                "builtin": null
            }
        }, "Mut"]
    })
}

fn two_times_size_of_usize_init_body(size_of_id: u64) -> serde_json::Value {
    let ty = usize_ty();
    serde_json::json!({"Unstructured": {
        "span": span_json(),
        "locals": {"arg_count": 0, "locals": [
            {"index": 0, "name": null, "span": span_json(), "ty": ty},
            {"index": 1, "name": null, "span": span_json(), "ty": ty}
        ]},
        "body": [{
            "statements": [],
            "kind": "Regular",
            "terminator": {"span": span_json(), "kind": {"Call": {
                "call": {
                    "func": {"Regular": {
                        "kind": {"Fun": size_of_id},
                        "generics": {
                            "regions": [],
                            "types": [ty],
                            "const_generics": [],
                            "trait_refs": []
                        }
                    }},
                    "args": []}, "dest": {"kind": {"Local": 1}, "ty": ty},
                "target": 1,
                "on_unwind": 1
            }}}
        }, {
            "statements": [{
                "span": span_json(),
                "kind": {"Assign": [
                    {"kind": {"Local": 0}, "ty": ty},
                    {"BinaryOp": [
                        "Mul",
                        {"Const": unsigned_usize_const("2")},
                        {"Read": {"kind": {"Local": 1}, "ty": ty}}
                    ]}
                ]}
            }],
            "kind": "Regular",
            "terminator": {"span": span_json(), "kind": "Return"}
        }]
    }})
}

fn add_named_const_init_body(global_id: u64, rhs: &str) -> serde_json::Value {
    let ty = usize_ty();
    serde_json::json!({"Unstructured": {
        "span": span_json(),
        "locals": {"arg_count": 0, "locals": [
            {"index": 0, "name": null, "span": span_json(), "ty": ty}
        ]},
        "body": [{
            "statements": [{
                "span": span_json(),
                "kind": {"Assign": [
                    {"kind": {"Local": 0}, "ty": ty},
                    {"BinaryOp": [
                        "Add",
                        {"Read": {"kind": {"Global": {
                            "generics": empty_generics(),
                            "id": global_id
                        }}, "ty": ty}},
                        {"Const": unsigned_usize_const(rhs)}
                    ]}
                ]}
            }],
            "terminator": {"span": span_json(), "kind": "Return"}
        }]
    }})
}

fn reader_usize_fun(path: &[&str], global_id: u64) -> serde_json::Value {
    let ty = usize_ty();
    serde_json::json!({
        "def_id": 0,
        "item_meta": item_meta_json(path, "", true),
        "signature": {"is_unsafe": false, "inputs": [], "output": ty},
        "body": {"Unstructured": {
            "span": span_json(),
            "locals": {"arg_count": 0, "locals": [
                {"index": 0, "name": null, "span": span_json(), "ty": ty}
            ]},
            "body": [{
                "statements": [{
                    "span": span_json(),
                    "kind": {"Assign": [
                        {"kind": {"Local": 0}, "ty": ty},
                        {"Use": [{"Read": {
                            "kind": {"Global": {"generics": empty_generics(), "id": global_id}},
                            "ty": ty
                        }}, "No"]}
                    ]}
                }],
                "kind": "Regular",
                "terminator": {"span": span_json(), "kind": "Return"}
            }]
        }}
    })
}

fn folded_uints(graph: &crate::model::FunctionGraph) -> Vec<u64> {
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter_map(|op| match op.kind {
            OpKind::ConstUInt(n) => Some(n),
            _ => None,
        })
        .collect()
}

#[test]
fn discover_foldable_const_lits_harvests_named_const_literal() {
    let path = ["pyre_object", "intobject", "W_INT_USER_GC_TYPE_ID"];
    let defining = const_artifact(
        "pyre_object",
        serde_json::json!([null, init_fun(1, &path, literal_init_body("185"))]),
        serde_json::json!([
            null,
            named_const_global(
                1,
                &path,
                "pub const W_INT_USER_GC_TYPE_ID: u32 = 185;",
                true,
                "NamedConst",
                1
            )
        ]),
    );
    assert_eq!(
        super::discover_foldable_const_lits(&defining),
        vec![(
            "pyre_object::intobject::W_INT_USER_GC_TYPE_ID".into(),
            OpKind::ConstUInt(185)
        )]
    );
}

#[test]
fn encode_decode_foldable_prebuilt_const_round_trip() {
    let op = OpKind::ConstPrebuilt {
        key: PrebuiltGlobalKey {
            crate_name: "clock".into(),
            def_id: 7,
        },
        value: std::sync::Arc::new(PrebuiltConst::Variant {
            enum_root: "option::Option<i32>".into(),
            variant: "Some".into(),
            tag: 1,
            fields: vec![("__pos_0".into(), PrebuiltConst::Int(6))],
        }),
    };
    let encoded = super::encode_foldable_op(&op).expect("encodes");
    assert_eq!(super::decode_foldable_op(&encoded), Some(op));
}

#[test]
fn encode_decode_foldable_str_const_round_trip() {
    let text = "ihello::world\nrest";
    let op = super::str_const_op(text);
    let encoded = super::encode_foldable_op(&op).expect("string const encodes");
    assert_eq!(encoded, format!("t{text}"));
    assert_eq!(super::decode_foldable_op(&encoded), Some(op));
}

#[test]
fn encode_decode_foldable_option_const_global() {
    let llbc = optional_constants();
    for id in [0, 1] {
        let op = super::named_const_prebuilt_op(&llbc, id).unwrap();
        let encoded = super::encode_foldable_op(&op).unwrap();
        assert_eq!(super::decode_foldable_op(&encoded), Some(op));
    }
}

#[test]
fn discover_foldable_const_lits_folds_bitflag_from_element_bits() {
    let path = ["rustpython_compiler_core", "bytecode", "CO_FAST_CELL"];
    let u8_ty = serde_json::json!({"Scalar": {"Integer": {"Unsigned": "U8"}}});
    let flag_names = ["ArgPos", "ArgKw", "ArgVar", "Hidden", "Local", "Cell"];
    let variants: Vec<_> = flag_names
        .iter()
        .enumerate()
        .map(|(index, name)| {
            serde_json::json!({
                "name": name,
                "fields": [],
                "discriminant": {"Unsigned": ["U8", (index + 1).to_string()]},
            })
        })
        .collect();
    let enum_decl = serde_json::json!({
        "def_id": 1,
        "item_meta": item_meta_json(
            &["rustpython_compiler_core", "bytecode", "CoFastFlag"],
            "",
            false
        ),
        "kind": {"Enum": variants},
    });
    let opaque = |def_id: u64, leaf: &str| {
        serde_json::json!({
            "def_id": def_id,
            "item_meta": item_meta_json(
                &["rustpython_compiler_core", "bytecode", "<Impl>", leaf],
                "",
                false
            ),
            "signature": mir_json::signature(serde_json::json!([]), &u8_ty),
            "body": "Opaque",
        })
    };
    let generics = empty_generics();
    let adt = serde_json::json!({
        "id": 1,
        "generics": generics,
        "builtin": null
    });
    let body = serde_json::json!({"Unstructured": {
        "span": span_json(),
        "locals": {"arg_count": 0, "locals": [
            {"index": 0, "name": null, "span": span_json(), "ty": u8_ty},
            {"index": 1, "name": null, "span": span_json(), "ty": u8_ty},
            {"index": 2, "name": null, "span": span_json(), "ty": u8_ty},
            {"index": 3, "name": null, "span": span_json(), "ty": u8_ty},
            {"index": 4, "name": null, "span": span_json(), "ty": u8_ty}
        ]},
        "body": [{
            "statements": [{
                "span": span_json(),
                "kind": {"Assign": [
                    {"kind": {"Local": 1}, "ty": u8_ty},
                    {"Aggregate": [{"Adt": [adt, 5, null]}, []]}
                ]}
            }],
            "kind": "Regular",
            "terminator": {"span": span_json(), "kind": {"Call": {
                "call": {
                    "func": {"Regular": {"kind": {"Fun": 2}, "generics": generics}},
                    "args": [{"Move": {"kind": {"Local": 1}, "ty": u8_ty}}]}, "dest": {"kind": {"Local": 2}, "ty": u8_ty},
                "target": 1,
                "on_unwind": 3
            }}}
        }, {
            "statements": [{
                "span": span_json(),
                "kind": {"Assign": [
                    {"kind": {"Local": 3}, "ty": u8_ty},
                    {"Ref": {
                        "place": {"kind": {"Local": 2}, "ty": u8_ty},
                        "kind": "Shared",
                        "ptr_metadata": null
                    }}
                ]}
            }, {
                "span": span_json(),
                "kind": {"Assign": [
                    {"kind": {"Local": 4}, "ty": u8_ty},
                    {"Ref": {
                        "place": {"kind": {"Projection": [
                            {"kind": {"Local": 3}, "ty": u8_ty},
                            "Deref"
                        ]}, "ty": u8_ty},
                        "kind": "Shared",
                        "ptr_metadata": null
                    }}
                ]}
            }],
            "terminator": {"span": span_json(), "kind": {"Call": {
                "call": {
                    "func": {"Regular": {"kind": {"Fun": 3}, "generics": generics}},
                    "args": [{"Move": {"kind": {"Local": 4}, "ty": u8_ty}}]}, "dest": {"kind": {"Local": 0}, "ty": u8_ty},
                "target": 2,
                "on_unwind": 3
            }}}
        }, {
            "statements": [],
            "kind": "Regular",
            "terminator": {"span": span_json(), "kind": "Return"}
        }, {
            "statements": [],
            "kind": "Regular",
            "terminator": {"span": span_json(), "kind": "UnwindResume"}
        }]
    }});
    let file = mir_json::krate(
        "rustpython_compiler_core",
        serde_json::json!({
            "type_decls": [null, enum_decl],
            "fun_decls": [
                null,
                init_fun(1, &path, body),
                opaque(2, "from_element"),
                opaque(3, "bits")
            ],
            "global_decls": [null, named_const_global(
                1,
                &path,
                "pub const CO_FAST_CELL: u8 = CoFastFlags::from_element(CoFastFlag::Cell).bits();",
                false,
                "NamedConst",
                1
            )],
        }),
    );
    let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("bitflag const llbc");
    // Variant index 5 is Cell. Its discriminant is 6, so the mask is
    // 1 << 6. Shifting by the index would yield 32.
    assert_eq!(
        super::discover_foldable_const_lits(&llbc),
        vec![(path.join("::"), OpKind::ConstUInt(64))]
    );
}

#[test]
fn discover_foldable_const_lits_skips_thread_local_static_mut_and_call() {
    let tl = const_artifact(
        "fixture",
        serde_json::json!([
            null,
            init_fun(1, &["fixture", "TLS"], literal_init_body("1"))
        ]),
        serde_json::json!([
            null,
            named_const_global(
                1,
                &["fixture", "TLS"],
                "thread_local!",
                true,
                "ThreadLocal",
                1
            )
        ]),
    );
    let static_mut = const_artifact(
        "fixture",
        serde_json::json!([
            null,
            init_fun(1, &["fixture", "COUNTER"], literal_init_body("0"))
        ]),
        serde_json::json!([
            null,
            named_const_global(
                1,
                &["fixture", "COUNTER"],
                "pub static mut COUNTER: u32 = 0;",
                true,
                "Static",
                1
            )
        ]),
    );
    let call = const_artifact(
        "fixture",
        serde_json::json!([
            null,
            init_fun(1, &["fixture", "COMPUTED"], call_init_body())
        ]),
        serde_json::json!([
            null,
            named_const_global(
                1,
                &["fixture", "COMPUTED"],
                "pub const COMPUTED: u32 = f();",
                true,
                "NamedConst",
                1
            )
        ]),
    );
    assert!(super::discover_foldable_const_lits(&tl).is_empty());
    assert!(super::discover_foldable_const_lits(&static_mut).is_empty());
    assert!(super::discover_foldable_const_lits(&call).is_empty());
}

fn transparent_bitflag_initializer_fixture(transparent: bool) -> Llbc {
    use serde_json::{Value, json};
    let word = json!({"Scalar": {"Integer": {"Unsigned": "U8"}}});
    let boolean = json!({"Scalar": "Bool"});
    let adt = |id| json!({"Adt": {"id": id, "builtin": null, "generics": empty_generics()}});
    let flag = adt(0);
    let flags = adt(1);
    let flags_ref = json!({"Ref": ["Erased", flags.clone(), "Shared"]});
    let place = |i, ty: &Value| json!({"kind": {"Local": i}, "ty": ty});
    let read = |i, ty: &Value| json!({"Read": place(i, ty)});
    let literal = |n: &str| json!({"Const": [{"Integer": {"Unsigned": ["U8", n]}}, word.clone()]});
    let assign = |i, ty: &Value, value: Value| json!({"span": span_json(), "kind": {"Assign": [place(i, ty), value]}});
    let block =
        |statements: Vec<Value>, term: Value| mir_json::block(span_json(), &statements, &term);
    let call = |id, args: Vec<Value>, dest, ty: &Value, target| {
        json!({"Call": {
            "call": {"func": {"Regular": {"kind": {"Fun": id}, "generics": empty_generics()}},
                "args": args}, "dest": place(dest, ty), "target": target, "on_unwind": target
        }})
    };
    let body = |args, tys: Vec<Value>, blocks: Vec<Value>| {
        json!({"Unstructured": {
            "span": span_json(), "locals": {"arg_count": args, "locals": tys.iter().enumerate().map(|(i, ty)|
                json!({"index": i, "name": null, "span": span_json(), "ty": ty})).collect::<Vec<_>>()}, "body": blocks
        }})
    };
    let function = |id, name, inputs: Vec<Value>, output: Value, mir: Value| {
        json!({
            "def_id": id, "item_meta": item_meta_json(&["fixture", name], "", true),
            "signature": {"is_unsafe": false, "inputs": inputs, "output": output}, "body": mir
        })
    };
    let init = function(
        0,
        "MASK",
        vec![],
        word.clone(),
        body(
            0,
            vec![word.clone(), flag.clone(), flags.clone(), flags_ref.clone()],
            vec![
                block(
                    vec![assign(
                        1,
                        &flag,
                        json!({"Aggregate": [{"Adt": [{"id": 0}, 0, null]}, []]}),
                    )],
                    call(1, vec![read(1, &flag)], 2, &flags, 1),
                ),
                block(
                    vec![assign(
                        3,
                        &flags_ref,
                        json!({"Ref": {"place": place(2, &flags), "kind": "Shared", "ptr_metadata": null}}),
                    )],
                    call(2, vec![read(3, &flags_ref)], 0, &word, 2),
                ),
                block(vec![], json!("Return")),
            ],
        ),
    );
    let from_element = function(
        1,
        "from_element",
        vec![flag.clone()],
        flags.clone(),
        body(
            1,
            vec![
                flags.clone(),
                flag.clone(),
                word.clone(),
                boolean.clone(),
                word.clone(),
            ],
            vec![
                block(
                    vec![
                        assign(2, &word, json!({"Discriminant": place(1, &flag)})),
                        assign(
                            3,
                            &boolean,
                            json!({"BinaryOp": ["Lt", read(2, &word), literal("8")]}),
                        ),
                    ],
                    json!({"Switch": {"discr": read(3, &boolean), "targets": {"If": [1, 2]}}}),
                ),
                block(
                    vec![
                        assign(
                            4,
                            &word,
                            json!({"BinaryOp": [{"Shl": "Wrap"}, literal("1"), read(2, &word)]}),
                        ),
                        assign(
                            0,
                            &flags,
                            json!({"Aggregate": [{"Adt": [{"id": 1}, null, null]}, [read(4, &word)]]}),
                        ),
                    ],
                    json!("Return"),
                ),
                block(vec![], json!("UnwindResume")),
            ],
        ),
    );
    let pointee =
        json!({"kind": {"Projection": [place(1, &flags_ref), "Deref"]}, "ty": flags.clone()});
    let bits = function(
        2,
        "bits",
        vec![flags_ref.clone()],
        word.clone(),
        body(
            1,
            vec![word.clone(), flags_ref.clone()],
            vec![block(
                vec![assign(
                    0,
                    &word,
                    json!({"Use": [{"Read": {
            "kind": {"Projection": [pointee, {"Field": [null, 0]}]}, "ty": word.clone()
        }}, "Yes"]}),
                )],
                json!("Return"),
            )],
        ),
    );
    let types = vec![
        json!({"def_id": 0, "item_meta": item_meta_json(&["fixture", "Flag"], "", true),
        "kind": {"Enum": [{"name": "Cell", "fields": [], "discriminant": {"Unsigned": ["U8", "6"]}}]}}),
        json!({"def_id": 1, "item_meta": item_meta_json(&["fixture", "Flags"], "", true),
            "layout": [{"key": "fixture", "value": {"repr": {
                "repr_algo": "Rust", "align_modif": null, "transparent": transparent
            }, "variant_layouts": []}}],
            "kind": {"Struct": [{"name": null, "ty": word.clone(), "attr_info": null}]}}),
    ];
    let global = named_const_global(0, &["fixture", "MASK"], "", true, "NamedConst", 0);
    let file = json!({"charon_version": "0.1.301", "has_errors": false, "translated": {
        "crate_name": "fixture", "type_decls": types, "fun_decls": [init, from_element, bits],
        "global_decls": [global], "trait_decls": [], "trait_impls": []
    }});
    Llbc::from_slice(file.to_string().as_bytes()).unwrap()
}

#[test]
fn transparent_bitflag_initializer_folds_its_body() {
    let llbc = transparent_bitflag_initializer_fixture(true);
    assert_eq!(
        super::discover_foldable_const_lits(&llbc),
        vec![("fixture::MASK".to_string(), OpKind::ConstUInt(64))]
    );
}

#[test]
fn nontransparent_bitflag_initializer_is_not_peeled() {
    let llbc = transparent_bitflag_initializer_fixture(false);
    assert!(super::discover_foldable_const_lits(&llbc).is_empty());
}

#[test]
fn discover_foldable_const_lits_skips_non_unique_name_path() {
    let path = ["fixture", "<Impl>", "CPYTHON_IMMUTABLETYPE"];
    let shared = const_artifact(
        "fixture",
        serde_json::json!([
            null,
            init_fun(1, &path, literal_init_body("1")),
            init_fun(2, &path, literal_init_body("0"))
        ]),
        serde_json::json!([
            null,
            named_const_global(
                1,
                &path,
                "const CPYTHON_IMMUTABLETYPE: bool = true;",
                true,
                "NamedConst",
                1
            ),
            named_const_global(
                2,
                &path,
                "const CPYTHON_IMMUTABLETYPE: bool = false;",
                true,
                "NamedConst",
                2
            )
        ]),
    );
    assert!(super::discover_foldable_const_lits(&shared).is_empty());
    super::register_ambiguous_impl_foldable_const_lits(&shared);
    let first = shared.foldable_const_lit(1);
    let second = shared.foldable_const_lit(2);
    assert!(
        first.is_some() && second.is_some() && first != second,
        "each impl const keeps its own literal, got {first:?} {second:?}"
    );
}

fn immutable_static_kind() -> serde_json::Value {
    serde_json::json!({
        "Static": {"is_mut": false, "is_safe": true, "is_thread_local": false}
    })
}

fn prebuilt_fn_ptr_ty() -> serde_json::Value {
    serde_json::json!({"FnPtr": {"inputs": [], "output": {"Tuple": []}}})
}

fn prebuilt_unit_ty() -> serde_json::Value {
    serde_json::json!({"Tuple": []})
}

fn prebuilt_adt_ty(id: u64) -> serde_json::Value {
    serde_json::json!({"Adt": {"id": id, "generics": empty_generics()}})
}

fn prebuilt_fn_def_const(fun_id: u64, ty: &serde_json::Value) -> serde_json::Value {
    serde_json::json!([{"FnDef": {"kind": {"Fun": fun_id}, "generics": empty_generics()}}, ty])
}

fn u8_field_struct(def_id: u64, path: &[&str], field: &str) -> serde_json::Value {
    let field_attr = serde_json::json!({
        "attributes": [], "inline": null, "rename": null, "public": true
    });
    serde_json::json!({
        "def_id": def_id,
        "item_meta": item_meta_json(path, "", true),
        "kind": {"Struct": [{
            "name": field,
            "ty": {"Scalar": {"Integer": {"Unsigned": "U8"}}},
            "attr_info": field_attr
        }]}
    })
}

fn types_only_llbc(type_decls: Vec<serde_json::Value>) -> Llbc {
    let file = mir_json::krate("fixture", serde_json::json!({"type_decls": type_decls}));
    Llbc::from_slice(file.to_string().as_bytes()).expect("type fixture")
}

fn scalar_struct_static_llbc(
    type_path: &[&str],
    static_path: &[&str],
    reader_path: &[&str],
) -> Llbc {
    let adt = prebuilt_adt_ty(0);
    let reader = serde_json::json!({
        "def_id": 0,
        "item_meta": item_meta_json(reader_path, "", true),
        "signature": {"is_unsafe": false, "inputs": [], "output": adt},
        "body": {"Unstructured": {
            "span": span_json(),
            "locals": {"arg_count": 0, "locals": [
                {"index": 0, "name": null, "span": span_json(), "ty": adt}
            ]},
            "body": [{
                "statements": [{
                    "span": span_json(),
                    "kind": {"Assign": [
                        {"kind": {"Local": 0}, "ty": adt},
                        {"Use": [{"Read": {
                            "kind": {"Global": {"generics": empty_generics(), "id": 1}},
                            "ty": adt
                        }}, "No"]}
                    ]}
                }],
                "terminator": {"span": span_json(), "kind": "Return"}
            }]
        }}
    });
    let file = mir_json::krate(
        "fixture",
        serde_json::json!({
            "type_decls": [u8_field_struct(0, type_path, "bits")],
            "fun_decls": [reader],
            "global_decls": [
                null,
                {
                    "def_id": 1,
                    "item_meta": item_meta_json(static_path, "", true),
                    "global_kind": immutable_static_kind(),
                    "ty": adt
                }
            ],
        }),
    );
    Llbc::from_slice(file.to_string().as_bytes()).expect("scalar static fixture")
}

fn leaf_fun(def_id: u64, path: &[&str]) -> serde_json::Value {
    let ty = prebuilt_unit_ty();
    serde_json::json!({
        "def_id": def_id,
        "item_meta": item_meta_json(path, "", true),
        "signature": {"is_unsafe": false, "inputs": [], "output": ty},
        "body": {"Unstructured": {
            "span": span_json(),
            "locals": {"arg_count": 0, "locals": [
                {"index": 0, "name": null, "span": span_json(), "ty": ty}
            ]},
            "body": [{"statements": [], "terminator": {"span": span_json(), "kind": "Return"}}]
        }}
    })
}

fn vtable_static_init(
    def_id: u64,
    path: &[&str],
    leaf_id: u64,
    vtable_ty: &serde_json::Value,
) -> serde_json::Value {
    let fn_ty = prebuilt_fn_ptr_ty();
    serde_json::json!({
        "def_id": def_id,
        "item_meta": item_meta_json(path, "", true),
        "signature": {"is_unsafe": false, "inputs": [], "output": vtable_ty},
        "src": {"GlobalInitializer": {"id": def_id}},
        "body": {"Unstructured": {
            "span": span_json(),
            "locals": {"arg_count": 0, "locals": [
                {"index": 0, "name": null, "span": span_json(), "ty": vtable_ty},
                {"index": 1, "name": null, "span": span_json(), "ty": fn_ty}
            ]},
            "body": [{
                "statements": [
                    {"span": span_json(), "kind": {"Assign": [
                        {"kind": {"Local": 1}, "ty": fn_ty},
                        {"Use": [{"Const": prebuilt_fn_def_const(leaf_id, &fn_ty)}, "No"]}
                    ]}},
                    {"span": span_json(), "kind": {"Assign": [
                        {"kind": {"Local": 0}, "ty": vtable_ty},
                        {"Aggregate": [
                            {"Adt": [0, null]},
                            [{"Move": {"kind": {"Local": 1}, "ty": fn_ty}}]
                        ]}
                    ]}}
                ],
                "terminator": {"span": span_json(), "kind": "Return"}
            }]
        }}
    })
}

fn immutable_vtable_global(
    def_id: u64,
    path: &[&str],
    init: u64,
    vtable_ty: &serde_json::Value,
) -> serde_json::Value {
    serde_json::json!({
        "def_id": def_id,
        "item_meta": item_meta_json(path, "pub static TABLE: Vtable = Vtable { slot: leaf };", true),
        "global_kind": immutable_static_kind(),
        "ty": vtable_ty,
        "value": {"Value": [0, [{"Call": [{"kind": {"Fun": init}, "generics": {"regions": [], "types": [], "const_generics": [], "trait_refs": []}}, []]}, vtable_ty]]}
    })
}

fn vtable_fixture() -> Llbc {
    let vtable_ty = prebuilt_adt_ty(0);
    let fn_ty = prebuilt_fn_ptr_ty();
    let unit = prebuilt_unit_ty();
    let vtable_ref = serde_json::json!({"Ref": ["Erased", vtable_ty.clone(), "Shared"]});
    let field_attr = serde_json::json!({
        "attributes": [], "inline": null, "rename": null, "public": true
    });
    let vtable = serde_json::json!({
        "def_id": 0,
        "item_meta": item_meta_json(&["fixture", "Vtable"], "", true),
        "kind": {"Struct": [{
            "name": "slot",
            "ty": fn_ty,
            "attr_info": field_attr
        }]}
    });
    let place = |kind: serde_json::Value, ty: &serde_json::Value| serde_json::json!({"kind": kind, "ty": ty});
    let local = |i: u64, ty: &serde_json::Value| serde_json::json!({"index": i, "name": null, "span": span_json(), "ty": ty});
    let slot_place = place(
        serde_json::json!({"Projection": [
            place(serde_json::json!({"Projection": [
                place(serde_json::json!({"Local": 1}), &vtable_ref),
                "Deref"
            ]}), &vtable_ty),
            {"Field": [null, 0]}
        ]}),
        &fn_ty,
    );
    let reader = reader_fun(&["fixture", "read_table"], 1);
    let field_reader = serde_json::json!({
        "def_id": 7,
        "item_meta": item_meta_json(&["fixture", "read_slot"], "", true),
        "signature": {"is_unsafe": false, "inputs": [], "output": fn_ty},
        "body": {"Unstructured": {
            "span": span_json(),
            "locals": {"arg_count": 0, "locals": [
                local(0, &fn_ty)
            ]},
            "body": [{
                "statements": [{
                    "span": span_json(),
                    "kind": {"Assign": [
                        place(serde_json::json!({"Local": 0}), &fn_ty),
                        {"Use": [{"Read": place(
                            serde_json::json!({"Projection": [
                                place(serde_json::json!({"Projection": [
                                    place(serde_json::json!({"Global": {"generics": empty_generics(), "id": 1}}), &vtable_ty),
                                    "Deref"
                                ]}), &vtable_ty),
                                {"Field": [null, 0]}
                            ]}),
                            &fn_ty
                        )}, "No"]}
                    ]}
                }],
                "terminator": {"span": span_json(), "kind": "Return"}
            }]
        }}
    });
    let caller = serde_json::json!({
        "def_id": 8,
        "item_meta": item_meta_json(&["fixture", "call_slot"], "", true),
        "signature": {"is_unsafe": false, "inputs": [vtable_ref.clone()], "output": unit},
        "body": {"Unstructured": {
            "span": span_json(),
            "locals": {"arg_count": 1, "locals": [
                local(0, &unit),
                local(1, &vtable_ref),
                local(2, &fn_ty)
            ]},
            "body": [
                {
                    "statements": [{
                        "span": span_json(),
                        "kind": {"Assign": [
                            place(serde_json::json!({"Local": 2}), &fn_ty),
                            {"Use": [{"Read": slot_place}, "No"]}
                        ]}
                    }],
                    "terminator": {"span": span_json(), "kind": {"Call": {
                        "call": {
                            "func": {"Dynamic": [{"Read": place(
                                serde_json::json!({"Local": 2}),
                                &fn_ty
                            )}, {"regions": []}]},
                            "args": []}, "dest": place(serde_json::json!({"Local": 0}), &unit),
                        "target": 1,
                        "on_unwind": 2
                    }}}
                },
                {"statements": [], "terminator": {"span": span_json(), "kind": "Return"}},
                {"statements": [], "terminator": {"span": span_json(), "kind": "UnwindResume"}}
            ]
        }}
    });
    let file = mir_json::krate(
        "fixture",
        serde_json::json!({
            "type_decls": [vtable],
            "fun_decls": [
                reader,
                null,
                null,
                vtable_static_init(3, &["fixture", "TABLE_A", "init"], 4, &vtable_ty),
                leaf_fun(4, &["fixture", "leaf_a"]),
                vtable_static_init(5, &["fixture", "TABLE_B", "init"], 6, &vtable_ty),
                leaf_fun(6, &["fixture", "leaf_b"]),
                field_reader,
                caller
            ],
            "global_decls": [
                null,
                immutable_vtable_global(1, &["fixture", "TABLE_A"], 3, &vtable_ty),
                immutable_vtable_global(2, &["fixture", "TABLE_B"], 5, &vtable_ty)
            ],
        }),
    );
    Llbc::from_slice(file.to_string().as_bytes()).expect("vtable fixture parses")
}

fn op_kinds(graph: &crate::model::FunctionGraph) -> Vec<&OpKind> {
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .map(|op| &op.kind)
        .collect()
}

/// An immutable `static` Place::Global is the prebuilt constant
/// (`bookkeeper.py immutablevalue`), not a residual call to the
/// static's symbolic path.
#[test]
fn immutable_static_global_lowers_to_const_ref_addr() {
    let llbc = vtable_fixture();
    let graph = super::lower_function(&llbc, "read_table").expect("lower read_table");
    let addrs: Vec<i64> = op_kinds(&graph)
        .into_iter()
        .filter_map(|kind| match kind {
            OpKind::ConstRefAddr(addr) => Some(*addr),
            _ => None,
        })
        .collect();
    assert_eq!(addrs, vec![super::immutable_static_sentinel_addr(1)]);
    assert_eq!(
        nullary_calls_ending(&graph, "TABLE_A"),
        0,
        "immutable static must not residualize as FunctionPath: {graph:?}"
    );
}

/// A field of that static folds to the initializer's `FnDef`
/// (`decoded_const_to_op` `__fn_const`).
#[test]
fn immutable_static_fnptr_field_folds_to_fn_const() {
    let llbc = vtable_fixture();
    let graph = super::lower_function(&llbc, "read_slot").expect("lower read_slot");
    let fn_consts: Vec<&[String]> = op_kinds(&graph)
        .into_iter()
        .filter_map(|kind| match kind {
            OpKind::Call { target, .. } => crate::model::fn_const_segments(target),
            _ => None,
        })
        .collect();
    assert!(
        fn_consts
            .iter()
            .any(|segments| segments.last().map(String::as_str) == Some("leaf_a")),
        "expected __fn_const of leaf_a, got {graph:?}"
    );
}

/// A call through a field of a type that only exists as immutable
/// statics is `indirect_call` keyed by the struct field family
/// (`FunctionReprBase.call`).
#[test]
fn immutable_static_fnptr_call_carries_field_family() {
    let llbc = vtable_fixture();
    let graph = super::lower_function(&llbc, "call_slot").expect("lower call_slot");
    let families: Vec<&crate::model::IndirectFamilyKey> = op_kinds(&graph)
        .into_iter()
        .filter_map(|kind| match kind {
            OpKind::IndirectCall {
                family_key: Some(key),
                graphs: None,
                ..
            } => Some(key),
            _ => None,
        })
        .collect();
    assert_eq!(families.len(), 1, "one IndirectCall family: {graph:?}");
    assert_eq!(
        families[0],
        &crate::model::IndirectFamilyKey::fnptr_field("Vtable", "slot")
    );
}

/// A Const `FnDef` dynamic call is `direct_call`
/// (`jtransform.py handle_regular_indirect_call` when the funcbox
/// is Const).
#[test]
fn const_fndef_dynamic_call_is_direct() {
    let fn_ty = prebuilt_fn_ptr_ty();
    let unit = prebuilt_unit_ty();
    let place = |kind: serde_json::Value, ty: &serde_json::Value| serde_json::json!({"kind": kind, "ty": ty});
    let local = |i: u64, ty: &serde_json::Value| serde_json::json!({"index": i, "name": null, "span": span_json(), "ty": ty});
    let caller = serde_json::json!({
        "def_id": 0,
        "item_meta": item_meta_json(&["fixture", "call_const"], "", true),
        "signature": {"is_unsafe": false, "inputs": [], "output": unit},
        "body": {"Unstructured": {
            "span": span_json(),
            "locals": {"arg_count": 0, "locals": [local(0, &unit)]},
            "body": [
                {
                    "statements": [],
                    "terminator": {"span": span_json(), "kind": {"Call": {
                        "call": {
                            "func": {"Dynamic": [{"Const": prebuilt_fn_def_const(1, &fn_ty)}, {"regions": []}]},
                            "args": []}, "dest": place(serde_json::json!({"Local": 0}), &unit),
                        "target": 1,
                        "on_unwind": 2
                    }}}
                },
                {"statements": [], "terminator": {"span": span_json(), "kind": "Return"}},
                {"statements": [], "terminator": {"span": span_json(), "kind": "UnwindResume"}}
            ]
        }}
    });
    let file = mir_json::krate(
        "fixture",
        serde_json::json!({"fun_decls": [caller, leaf_fun(1, &["fixture", "leaf_direct"])]}),
    );
    let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("const FnDef fixture");
    let graph = super::lower_function(&llbc, "call_const").expect("lower call_const");
    let directs: Vec<_> = op_kinds(&graph)
        .into_iter()
        .filter_map(|kind| match kind {
            OpKind::Call {
                target:
                    CallTarget::FunctionPath {
                        segments,
                        fun_decl_id,
                        ..
                    },
                ..
            } if segments.last().map(String::as_str) == Some("leaf_direct") => {
                Some(fun_decl_id.as_ref().map(|decl| decl.id))
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        directs,
        vec![Some(1)],
        "direct Call of the Const FnDef: {graph:?}"
    );
    assert_eq!(
        op_kinds(&graph)
            .iter()
            .filter(|kind| matches!(
                kind,
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                } if segments.last().map(String::as_str) == Some("__dyn_call")
            ))
            .count(),
        0,
        "Const FnDef must not residualize as __dyn_call: {graph:?}"
    );
}

/// Interior mutability is a fact of the declared type tree
/// (`UnsafeCell` / `Cell` / `sync::atomic`), not of the static's
/// binding name. A struct of one integer with no cell in the tree
/// is a prebuilt table; the same layout under an atomic/cell path
/// is not.
#[test]
fn type_tree_interior_mutability_is_a_declared_fact() {
    let atomic = types_only_llbc(vec![u8_field_struct(
        0,
        &["core", "sync", "atomic", "AtomicBool"],
        "v",
    )]);
    assert!(super::type_has_interior_mutability(&atomic, 0));
    assert!(!super::type_is_prebuilt_table(&atomic, 0));

    let cell = types_only_llbc(vec![u8_field_struct(0, &["core", "cell", "Cell"], "value")]);
    assert!(super::type_has_interior_mutability(&cell, 0));
    assert!(!super::type_is_prebuilt_table(&cell, 0));

    let unsafecell = u8_field_struct(0, &["core", "cell", "UnsafeCell"], "value");
    let field_attr = serde_json::json!({
        "attributes": [], "inline": null, "rename": null, "public": true
    });
    let flag = serde_json::json!({
        "def_id": 1,
        "item_meta": item_meta_json(&["fixture", "Flag"], "", true),
        "kind": {"Struct": [{
            "name": "v",
            "ty": prebuilt_adt_ty(0),
            "attr_info": field_attr
        }]}
    });
    let nested = types_only_llbc(vec![unsafecell, flag]);
    assert!(super::type_has_interior_mutability(&nested, 1));
    assert!(!super::type_is_prebuilt_table(&nested, 1));

    let mask = types_only_llbc(vec![u8_field_struct(0, &["fixture", "Mask"], "bits")]);
    assert!(!super::type_has_interior_mutability(&mask, 0));
    assert!(super::type_is_prebuilt_table(&mask, 0));
}

/// `static TABLE: AtomicBool` is not a prebuilt constant value, but
/// the binding still has an address to load through. A residual
/// FunctionPath of the static's symbolic path is not that address.
#[test]
fn atomic_static_named_table_is_read_through_its_address() {
    let llbc = scalar_struct_static_llbc(
        &["core", "sync", "atomic", "AtomicBool"],
        &["fixture", "TABLE"],
        &["fixture", "read_table"],
    );
    let graph = super::lower_function(&llbc, "read_table").expect("lower read_table");
    let addrs: Vec<i64> = op_kinds(&graph)
        .into_iter()
        .filter_map(|kind| match kind {
            OpKind::ConstRefAddr(addr) => Some(*addr),
            _ => None,
        })
        .collect();
    assert_eq!(addrs, vec![super::immutable_static_sentinel_addr(1)]);
    assert_eq!(
        nullary_calls_ending(&graph, "TABLE"),
        0,
        "interior-mut static must not residualize as FunctionPath: {graph:?}"
    );
}

/// `static SYS_DEV_MODE: Mask` with no cell in the type tree is the
/// prebuilt integer table. The binding name is the one that panicked
/// when `AtomicBool` was folded; the type tree is what decides.
#[test]
fn integer_table_named_dev_mode_lowers_to_const_ref_addr() {
    let llbc = scalar_struct_static_llbc(
        &["fixture", "Mask"],
        &["fixture", "SYS_DEV_MODE"],
        &["fixture", "read_flag"],
    );
    let graph = super::lower_function(&llbc, "read_flag").expect("lower read_flag");
    let addrs: Vec<i64> = op_kinds(&graph)
        .into_iter()
        .filter_map(|kind| match kind {
            OpKind::ConstRefAddr(addr) => Some(*addr),
            _ => None,
        })
        .collect();
    assert_eq!(addrs, vec![super::immutable_static_sentinel_addr(1)]);
    assert_eq!(
        nullary_calls_ending(&graph, "SYS_DEV_MODE"),
        0,
        "prebuilt integer table must not residualize: {graph:?}"
    );
}

#[test]
fn discover_foldable_const_lits_harvests_size_of_usize() {
    let path = ["fixture", "LOWLEVEL_STRING_LEN_OFFSET"];
    let defining = const_artifact(
        "fixture",
        serde_json::json!([
            null,
            init_usize_fun(1, &path, size_of_usize_init_body(2)),
            size_of_fun(2)
        ]),
        serde_json::json!([
            null,
            named_usize_const_global(
                1,
                &path,
                "pub const LOWLEVEL_STRING_LEN_OFFSET: usize = size_of::<usize>();",
                true,
                1
            )
        ]),
    );
    let word = crate::layout::target_word_size() as u64;
    assert_eq!(
        super::discover_foldable_const_lits(&defining),
        vec![(
            "fixture::LOWLEVEL_STRING_LEN_OFFSET".into(),
            OpKind::ConstUInt(word)
        )]
    );

    // Charon spells a nominal ADT as `"builtin": null`. The inline
    // `size_of` fold shares `size_align_const_uint` with
    // `fold_size_const_global`; `nominal_adt_pointee` folds only when
    // that ADT's declaration has `ptr_metadata: "None"` (a thin
    // `lltype.Ptr`, one word). `size_of::<*mut Adt>()` must not
    // residualize as a `size_of` Call.
    let inline = llbc_with_types(
        "fixture",
        vec![nominal_adt_type_decl(0, &["fixture", "Adt"], "None")],
        vec![
            size_of_call_fun(0, &["fixture", "ptr_size"], 1, raw_ptr_to_nominal_adt(0)),
            size_of_fun(1),
        ],
    );
    let graph = crate::test_support::lower_function(&inline, "ptr_size")
        .expect("lower size_of of *mut nominal ADT");
    let word = crate::layout::target_word_size() as u64;
    assert!(
        graph
            .blocks
            .iter()
            .flat_map(|block| &block.operations)
            .any(|op| matches!(op.kind, OpKind::ConstUInt(n) if n == word)),
        "size_of of a raw pointer to a nominal ADT with ptr_metadata None folds to the target word as ConstUInt: {graph:#?}"
    );
    assert_eq!(
        nullary_calls_ending(&graph, "size_of"),
        0,
        "the folded size_of must not remain a residual Call: {graph:#?}"
    );

    let fat = llbc_with_types(
        "fixture",
        vec![nominal_adt_type_decl(0, &["fixture", "FatAdt"], "Length")],
        vec![
            size_of_call_fun(
                0,
                &["fixture", "fat_ptr_size"],
                1,
                raw_ptr_to_nominal_adt(0),
            ),
            size_of_fun(1),
        ],
    );
    let graph = crate::test_support::lower_function(&fat, "fat_ptr_size")
        .expect("lower size_of of *mut Length ADT");
    assert_eq!(
        nullary_calls_ending(&graph, "size_of"),
        1,
        "size_of of a raw pointer to a Length-metadata ADT must stay a Call: {graph:#?}"
    );
}

fn size_align_probe_llbc(type_decls: serde_json::Value) -> Llbc {
    let doc = serde_json::json!({
        "charon_version": "t",
        "has_errors": false,
        "translated": {
            "crate_name": "c",
            "fun_decls": [],
            "type_decls": type_decls,
            "global_decls": [],
            "trait_decls": [],
            "trait_impls": []
        }
    });
    Llbc::from_slice(doc.to_string().as_bytes()).expect("size-align fixture parses")
}

fn size_align_item_meta(leaf: &str) -> serde_json::Value {
    mir_json::item_meta(span_json(), serde_json::json!([{"Ident": [leaf, 0]}]), true)
}

#[test]
fn size_align_of_thin_pointer_is_the_word() {
    let llbc = size_align_probe_llbc(serde_json::json!([]));
    let ty = serde_json::json!({"RawPtr": [usize_ty(), "Const"]});
    let word = crate::layout::target_word_size() as u64;
    assert_eq!(super::size_align_of_tyexpr(&llbc, false, &ty), Some(word));
    assert_eq!(super::size_align_of_tyexpr(&llbc, true, &ty), Some(word));
}

#[test]
fn size_align_of_pointer_to_tuple_is_the_word() {
    // The previous pointer lane required `builtin` to be absent, so a
    // pointer to a tuple declined. A thin pointer is one word
    // (`llmemory.sizeof`).
    let tuple = serde_json::json!({"Adt": {
        "id": 0,
        "builtin": "Tuple",
        "generics": {"types": [usize_ty(), usize_ty()]}
    }});
    let llbc = size_align_probe_llbc(serde_json::json!([]));
    let ty = serde_json::json!({"RawPtr": [tuple, "Const"]});
    let word = crate::layout::target_word_size() as u64;
    assert_eq!(super::size_align_of_tyexpr(&llbc, false, &ty), Some(word));
    assert_eq!(super::size_align_of_tyexpr(&llbc, true, &ty), Some(word));
}

#[test]
fn align_of_tuple_is_max_of_field_aligns() {
    let llbc = size_align_probe_llbc(serde_json::json!([{
        "def_id": 0,
        "item_meta": size_align_item_meta("Tuple"),
        "kind": {"Struct": [
            {"name": null, "is_positional": true, "ty": usize_ty()},
            {"name": null, "is_positional": true, "ty": u32_ty()}
        ]}
    }]));
    let ty = serde_json::json!({"Adt": {
        "id": 0,
        "builtin": "Tuple",
        "generics": {"types": [usize_ty(), u32_ty()]}
    }});
    let word = crate::layout::target_word_size() as u64;
    assert_eq!(super::size_align_of_tyexpr(&llbc, true, &ty), Some(word));
    assert_eq!(
        super::size_align_of_tyexpr(&llbc, false, &ty),
        Some(word * 2)
    );
}

#[test]
fn align_of_unresolved_struct_of_pointers_is_the_word() {
    // Charon records no chosen layout. Alignment is still the max of
    // the field types: a pointer is one word (`llmemory.sizeof`).
    let ptr = serde_json::json!({"RawPtr": [u32_ty(), "Mut"]});
    let llbc = size_align_probe_llbc(serde_json::json!([{
        "def_id": 0,
        "item_meta": size_align_item_meta("Foreign"),
        "kind": {"Struct": [
            {"name": "p", "ty": ptr}
        ]}
    }]));
    let ty = serde_json::json!({"Adt": {"id": 0, "builtin": null, "generics": {"types": []}}});
    let word = crate::layout::target_word_size() as u64;
    assert_eq!(super::size_align_of_tyexpr(&llbc, true, &ty), Some(word));
    assert_eq!(super::size_align_of_tyexpr(&llbc, false, &ty), Some(word));
}

#[test]
fn align_of_generic_struct_instantiated_at_pointer_is_the_word() {
    // `GcEntries<K, V>` is a generic decl; `align_of::<GcEntries<P, P>>()`
    // names that decl with use-site args. Alignment is the max of the
    // substituted fields (`llmemory.sizeof`).
    let ptr = serde_json::json!({"RawPtr": [u32_ty(), "Mut"]});
    let tvar = |index: u64| serde_json::json!({"TypeVar": {"Bound": [0, index]}});
    let llbc = size_align_probe_llbc(serde_json::json!([{
        "def_id": 0,
        "item_meta": size_align_item_meta("GcEntries"),
        "kind": {"Struct": [
            {"name": "length", "ty": usize_ty()},
            {"name": "key", "ty": tvar(0)},
            {"name": "value", "ty": tvar(1)}
        ]}
    }]));
    let ty = serde_json::json!({"Adt": {
        "id": 0,
        "builtin": null,
        "generics": {
            "types": [ptr.clone(), ptr],
            "regions": [],
            "const_generics": [],
            "trait_refs": []
        }
    }});
    let word = crate::layout::target_word_size() as u64;
    assert_eq!(super::size_align_of_tyexpr(&llbc, true, &ty), Some(word));
}

#[test]
fn align_of_generic_struct_with_zst_array_field_is_the_word() {
    // `GcEntries<K, V> { length, items: [Entry<K, V>; 0] }`. The array
    // length is a const, not a type; alignment is still the element
    // alignment after substituting `K`/`V`.
    let ptr = serde_json::json!({"RawPtr": [u32_ty(), "Mut"]});
    let tvar = |index: u64| serde_json::json!({"TypeVar": {"Bound": [0, index]}});
    let entry = serde_json::json!({"Adt": {
        "id": 1,
        "builtin": null,
        "generics": {
            "types": [tvar(0), tvar(1)],
            "regions": [],
            "const_generics": [],
            "trait_refs": []
        }
    }});
    let zst_array = serde_json::json!({"Array": [
        entry,
        [{"Integer": {"Unsigned": ["Usize", "0"]}}, usize_ty()],
        null
    ]});
    let llbc = size_align_probe_llbc(serde_json::json!([
        {
            "def_id": 0,
            "item_meta": size_align_item_meta("GcEntries"),
            "kind": {"Struct": [
                {"name": "length", "ty": usize_ty()},
                {"name": "items", "ty": zst_array}
            ]}
        },
        {
            "def_id": 1,
            "item_meta": size_align_item_meta("Entry"),
            "kind": {"Struct": [
                {"name": "key", "ty": tvar(0)},
                {"name": "value", "ty": tvar(1)}
            ]}
        }
    ]));
    let ty = serde_json::json!({"Adt": {
        "id": 0,
        "builtin": null,
        "generics": {
            "types": [ptr.clone(), ptr],
            "regions": [],
            "const_generics": [],
            "trait_refs": []
        }
    }});
    let word = crate::layout::target_word_size() as u64;
    assert_eq!(super::size_align_of_tyexpr(&llbc, true, &ty), Some(word));
}

#[test]
fn align_of_instantiated_pointer_folds_to_the_word() {
    use crate::model::{CallTarget, OpKind};
    // A monomorphized `align_of::<T>()` stores `T` on the FunDecl
    // Instantiated segment (`ItemMeta::instantiation`); the call
    // site generics are empty.
    let ptr = serde_json::json!({"RawPtr": [u32_ty(), "Const"]});
    let align_of = serde_json::json!({
        "def_id": 1,
        "item_meta": mir_json::item_meta(
            span_json(),
            serde_json::json!([
                {"Ident": ["core", 0]},
                {"Ident": ["mem", 0]},
                {"Ident": ["align_of", 0]},
                {"Instantiated": {
                    "params": [],
                    "skip_binder": {
                        "regions": [],
                        "types": [ptr],
                        "const_generics": [],
                        "trait_refs": []
                    }
                }}
            ]),
            false,
        ),
        "signature": mir_json::signature(serde_json::json!([]), usize_ty()),
        "body": "Opaque",
    });
    let caller = serde_json::json!({
        "def_id": 0,
        "item_meta": item_meta_json(&["fixture", "read_align"], "", true),
        "signature": {"is_unsafe": false, "inputs": [], "output": usize_ty()},
        "body": {"Unstructured": {
            "span": span_json(),
            "locals": {"arg_count": 0, "locals": [
                {"index": 0, "name": null, "span": span_json(), "ty": usize_ty()}
            ]},
            "body": [{
                "statements": [],
                "terminator": {"span": span_json(), "kind": {"Call": {
                    "call": {
                        "func": {"Regular": {
                            "kind": {"Fun": 1},
                            "generics": empty_generics()
                        }},
                        "args": []}, "dest": {"kind": {"Local": 0}, "ty": usize_ty()},
                    "target": 2,
                    "on_unwind": 1
                }}}
            }, {
                "statements": [],
                "terminator": {"span": span_json(), "kind": "UnwindResume"}
            }, {
                "statements": [],
                "terminator": {"span": span_json(), "kind": "Return"}
            }]
        }}
    });
    let doc = serde_json::json!({
        "charon_version": "t",
        "has_errors": false,
        "translated": {
            "crate_name": "fixture",
            "fun_decls": [caller, align_of],
            "type_decls": [],
            "global_decls": [],
            "trait_decls": [],
            "trait_impls": []
        }
    });
    let llbc = Llbc::from_slice(doc.to_string().as_bytes()).expect("fixture parses");
    let graph = super::lower_function(&llbc, "read_align").expect("lower read_align");
    let word = crate::layout::target_word_size() as u64;
    let ops: Vec<_> = graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .collect();
    assert!(
        ops.iter()
            .any(|op| matches!(&op.kind, OpKind::ConstUInt(n) if *n == word)),
        "instantiated align_of of a pointer must fold to the word, ops={ops:?}"
    );
    assert!(
        !ops.iter().any(|op| matches!(
            &op.kind,
            OpKind::Call { target: CallTarget::FunctionPath { segments, .. }, .. }
                if segments.last().is_some_and(|s| s == "align_of")
        )),
        "align_of must not residualize, ops={ops:?}"
    );
}

#[test]
fn spec_body_align_of_generic_struct_folds_from_instantiation() {
    use crate::front::clause_spec::substituted_unstructured;
    use crate::model::{CallTarget, OpKind};
    // `alloc_entries<K, V>` calls `align_of::<GcEntries<K, V>>()`. A
    // `cachedgraph` copy (`specialize.py`) is a separate graph whose
    // types are concrete; the leftover TypeVars in that call must fold
    // through `size_align_const_from_tyexpr`.
    let ptr = serde_json::json!({"RawPtr": [u32_ty(), "Mut"]});
    let tvar0 = serde_json::json!({"TypeVar": {"Bound": [0, 0]}});
    let wrapper_ty = serde_json::json!({"Adt": {
        "id": 0,
        "builtin": null,
        "generics": {
            "regions": [],
            "types": [tvar0],
            "const_generics": [],
            "trait_refs": []
        }
    }});
    let align_of = serde_json::json!({
        "def_id": 1,
        "item_meta": item_meta_json(&["core", "mem", "align_of"], "", false),
        "signature": mir_json::signature(serde_json::json!([]), usize_ty()),
        "body": "Opaque",
    });
    let read_align = serde_json::json!({
        "def_id": 0,
        "item_meta": item_meta_json(&["fixture", "read_align"], "", true),
        "generics": {
            "regions": [],
            "types": [{"index": 0, "name": "T", "variance": "Invariant"}],
            "const_generics": [],
            "trait_clauses": []
        },
        "signature": {"is_unsafe": false, "inputs": [], "output": usize_ty()},
        "body": {"Unstructured": {
            "span": span_json(),
            "locals": {"arg_count": 0, "locals": [
                {"index": 0, "name": null, "span": span_json(), "ty": usize_ty()}
            ]},
            "body": [{
                "statements": [],
                "terminator": {"span": span_json(), "kind": {"Call": {
                    "call": {
                        "func": {"Regular": {
                            "kind": {"Fun": 1},
                            "generics": {
                                "regions": [],
                                "types": [wrapper_ty],
                                "const_generics": [],
                                "trait_refs": []
                            }
                        }},
                        "args": []}, "dest": {"kind": {"Local": 0}, "ty": usize_ty()},
                    "target": 2,
                    "on_unwind": 1
                }}}
            }, {
                "statements": [],
                "terminator": {"span": span_json(), "kind": "UnwindResume"}
            }, {
                "statements": [],
                "terminator": {"span": span_json(), "kind": "Return"}
            }]
        }}
    });
    let doc = serde_json::json!({
        "charon_version": "t",
        "has_errors": false,
        "translated": {
            "crate_name": "fixture",
            "fun_decls": [read_align, align_of],
            "type_decls": [{
                "def_id": 0,
                "item_meta": size_align_item_meta("GcEntries"),
                "kind": {"Struct": [
                    {"name": "length", "ty": usize_ty()},
                    {"name": "key", "ty": {"TypeVar": {"Bound": [0, 0]}}}
                ]}
            }],
            "global_decls": [],
            "trait_decls": [],
            "trait_impls": []
        }
    });
    let llbc = Llbc::from_slice(doc.to_string().as_bytes()).expect("fixture parses");
    let fd = llbc.fn_by_id(0).expect("read_align");
    let types = [ptr];
    let body = substituted_unstructured(fd, &llbc, &[], &types, &[])
        .expect("substituted unstructured body");
    let graph = lower_fixture_body(
        &llbc,
        fd,
        &body,
        None,
        None,
        Some((types.as_slice(), [].as_slice())),
    );
    let word = crate::layout::target_word_size() as u64;
    let ops: Vec<_> = graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .collect();
    assert!(
        ops.iter()
            .any(|op| matches!(&op.kind, OpKind::ConstUInt(n) if *n == word)),
        "spec-body align_of::<GcEntries<ptr>>() must fold to the word, ops={ops:?}"
    );
    assert!(
        !ops.iter().any(|op| matches!(
            &op.kind,
            OpKind::Call { target: CallTarget::FunctionPath { segments, .. }, .. }
                if segments.last().is_some_and(|s| s == "align_of")
        )),
        "align_of must not residualize from a spec body, ops={ops:?}"
    );
}

#[test]
fn align_of_codeobject_uses_the_layout_probe() {
    // `w_code_const` calls `align_of::<UnverifiedCodeObject<ConstantData>>()`.
    // Charon leaves that struct's `chosen` layout null and a field
    // is `C::Name` (`TraitType`). The probe is `llmemory.sizeof`.
    let llbc = size_align_probe_llbc(serde_json::json!([{
        "def_id": 0,
        "item_meta": item_meta_json(
            &["rustpython_compiler_core", "bytecode", "UnverifiedCodeObject"],
            "",
            false
        ),
        "kind": {"Struct": [
            {"name": "source_path", "ty": {"TraitType": [
                {
                    "kind": {"Clause": {"Bound": [0, 0]}},
                    "trait_decl_ref": {
                        "regions": [],
                        "skip_binder": {"id": 0, "generics": empty_generics()}
                    }
                },
                0,
                empty_generics()
            ]}}
        ]}
    }]));
    let ty = serde_json::json!({"Adt": {
        "id": 0,
        "builtin": null,
        "generics": empty_generics()
    }});
    let expected = crate::codeobject_layout::exact_layout_for("bytecode::UnverifiedCodeObject")
        .and_then(|layout| layout.align)
        .expect("host UnverifiedCodeObject layout");
    assert_eq!(
        super::size_align_of_tyexpr(&llbc, true, &ty),
        Some(expected)
    );
    assert!(
        super::size_align_of_tyexpr(&llbc, false, &ty).is_some(),
        "size_of::<UnverifiedCodeObject>() must fold"
    );
}

#[test]
fn size_of_empty_struct_is_zero() {
    // `gc_alloc_storage_box::<Global>()`: `alloc::alloc::Global` is a
    // ZST. Alignment 1, size 0 (`llmemory.sizeof`).
    let llbc = size_align_probe_llbc(serde_json::json!([{
        "def_id": 0,
        "item_meta": size_align_item_meta("Global"),
        "kind": {"Struct": []}
    }]));
    let ty = serde_json::json!({"Adt": {
        "id": 0,
        "builtin": null,
        "generics": empty_generics()
    }});
    assert_eq!(super::size_align_of_tyexpr(&llbc, false, &ty), Some(0));
    assert_eq!(super::size_align_of_tyexpr(&llbc, true, &ty), Some(1));
}

#[test]
fn w_code_const_align_of_codeobject_does_not_residualize() {
    use crate::model::{CallTarget, OpKind};
    // Real `w_code_const` shape: `align_of::<UnverifiedCodeObject<ConstantData>>()`,
    // FunDecl still `core::mem::align_of`, T on the call generics.
    let codeobject = serde_json::json!({"Adt": {
        "id": 0,
        "builtin": null,
        "generics": {
            "regions": [],
            "types": [{"Adt": {
                "id": 1,
                "builtin": null,
                "generics": empty_generics()
            }}],
            "const_generics": [],
            "trait_refs": []
        }
    }});
    let align_of = serde_json::json!({
        "def_id": 1,
        "item_meta": item_meta_json(&["core", "mem", "align_of"], "", false),
        "signature": mir_json::signature(serde_json::json!([]), usize_ty()),
        "body": "Opaque",
    });
    let caller = serde_json::json!({
        "def_id": 0,
        "item_meta": item_meta_json(&["fixture", "w_code_const"], "", true),
        "signature": {"is_unsafe": false, "inputs": [], "output": usize_ty()},
        "body": {"Unstructured": {
            "span": span_json(),
            "locals": {"arg_count": 0, "locals": [
                {"index": 0, "name": null, "span": span_json(), "ty": usize_ty()}
            ]},
            "body": [{
                "statements": [],
                "terminator": {"span": span_json(), "kind": {"Call": {
                    "call": {
                        "func": {"Regular": {
                            "kind": {"Fun": 1},
                            "generics": {
                                "regions": [],
                                "types": [codeobject],
                                "const_generics": [],
                                "trait_refs": []
                            }
                        }},
                        "args": []}, "dest": {"kind": {"Local": 0}, "ty": usize_ty()},
                    "target": 2,
                    "on_unwind": 1
                }}}
            }, {
                "statements": [],
                "terminator": {"span": span_json(), "kind": "UnwindResume"}
            }, {
                "statements": [],
                "terminator": {"span": span_json(), "kind": "Return"}
            }]
        }}
    });
    let doc = serde_json::json!({
        "charon_version": "t",
        "has_errors": false,
        "translated": {
            "crate_name": "fixture",
            "fun_decls": [caller, align_of],
            "type_decls": [
                {
                    "def_id": 0,
                    "item_meta": item_meta_json(
                        &["rustpython_compiler_core", "bytecode", "UnverifiedCodeObject"],
                        "",
                        false
                    ),
                    "kind": {"Struct": [
                        {"name": "flags", "ty": usize_ty()}
                    ]}
                },
                {
                    "def_id": 1,
                    "item_meta": item_meta_json(
                        &["rustpython_compiler_core", "bytecode", "ConstantData"],
                        "",
                        false
                    ),
                    "kind": {"Enum": []}
                }
            ],
            "global_decls": [],
            "trait_decls": [],
            "trait_impls": []
        }
    });
    let llbc = Llbc::from_slice(doc.to_string().as_bytes()).expect("fixture parses");
    let graph = super::lower_function(&llbc, "w_code_const").expect("lower w_code_const");
    let expected = crate::codeobject_layout::exact_layout_for("bytecode::UnverifiedCodeObject")
        .and_then(|layout| layout.align)
        .expect("host UnverifiedCodeObject layout") as u64;
    let ops: Vec<_> = graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .collect();
    assert!(
        ops.iter()
            .any(|op| matches!(&op.kind, OpKind::ConstUInt(n) if *n == expected)),
        "w_code_const align_of::<UnverifiedCodeObject<_>>() must fold, ops={ops:?}"
    );
    assert!(
        !ops.iter().any(|op| matches!(
            &op.kind,
            OpKind::Call { target: CallTarget::FunctionPath { segments, .. }, .. }
                if segments.last().is_some_and(|s| s == "align_of")
        )),
        "align_of must not residualize from w_code_const, ops={ops:?}"
    );
}

#[test]
fn size_align_of_struct_with_free_typevar_field_uses_owner_generics() {
    // Charon type_decls spell a struct parameter as `TypeVar::Free`
    // as well as `Bound[0, i]`. `llmemory.sizeof` of the instantiated
    // Adt must still read `generics.types[i]`.
    let ptr = serde_json::json!({"RawPtr": [u32_ty(), "Mut"]});
    let ty = serde_json::json!({"Adt": {
        "id": 0,
        "builtin": null,
        "generics": {
            "regions": [],
            "types": [ptr],
            "const_generics": [],
            "trait_refs": []
        }
    }});
    let llbc = size_align_probe_llbc(serde_json::json!([{
        "def_id": 0,
        "item_meta": size_align_item_meta("GcEntries"),
        "kind": {"Struct": [
            {"name": "length", "ty": usize_ty()},
            {"name": "key", "ty": {"TypeVar": {"Free": 0}}}
        ]}
    }]));
    let word = crate::layout::target_word_size() as u64;
    assert_eq!(
        super::size_align_of_tyexpr(&llbc, true, &ty),
        Some(word),
        "align_of::<GcEntries<ptr>>() with Free typevar must be the word"
    );
}

/// Lower one fixture body with no hint set. `spec` holds the type and const
/// arguments when `body` is a substituted copy.
fn lower_fixture_body(
    llbc: &Llbc,
    fd: &majit_charon_reader::ullbc::FunDecl,
    body: &super::Unstructured,
    queue: Option<&std::cell::RefCell<crate::front::clause_spec::SpecQueue>>,
    cross: Option<&dyn crate::front::clause_spec::CrossCrateLookup>,
    spec: Option<(&[serde_json::Value], &[serde_json::Value])>,
) -> crate::model::FunctionGraph {
    let accum = super::AccumulatorFacts::build(llbc, body);
    super::lower_unstructured_with_static_addrs_and_attrs(
        llbc,
        fd,
        body,
        crate::HostStaticAddrs::default(),
        &[],
        &Default::default(),
        &crate::front::semantic::StructFieldRegistry::default(),
        Default::default(),
        super::empty_hint_set(),
        super::empty_hint_set(),
        super::empty_hint_set(),
        super::empty_hint_set(),
        &Default::default(),
        super::no_immutable_fields(),
        super::empty_hint_set(),
        &[],
        accum.has_builder,
        &accum,
        &super::RootStackAnalyzer::new(llbc, &super::RootStackState::new(llbc)),
        queue,
        spec.is_some(),
        None,
        None,
        None,
        cross,
        None,
        &Default::default(),
        crate::front::repr_binding::BindingKey::all_one(),
        None,
        String::new(),
        spec,
    )
    .expect("the fixture body lowers")
}

/// Lower the `caller` a fixture declares as function 0.
fn lower_caller(
    llbc: &Llbc,
    queue: &std::cell::RefCell<crate::front::clause_spec::SpecQueue>,
    cross: Option<&dyn crate::front::clause_spec::CrossCrateLookup>,
) -> crate::model::FunctionGraph {
    let fd = llbc.fn_by_id(0).expect("caller");
    let body = fd.unstructured().expect("caller unstructured");
    lower_fixture_body(llbc, fd, &body, Some(queue), cross, None)
}

/// The last path segment of every `FunctionPath` call in `graph`.
fn called_leaves(graph: &crate::model::FunctionGraph) -> Vec<String> {
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter_map(|op| match &op.kind {
            crate::model::OpKind::Call {
                target: crate::model::CallTarget::FunctionPath { segments, .. },
                ..
            } => segments.last().cloned(),
            _ => None,
        })
        .collect()
}

/// `queue` holds the `cachedgraph` copy of `leaf`, and `graph` calls that
/// copy and not the unspecialized `leaf`.
fn assert_only_the_spec_copy_is_called(
    graph: &crate::model::FunctionGraph,
    queue: &std::cell::RefCell<crate::front::clause_spec::SpecQueue>,
    leaf: &str,
) {
    let spec = format!("{leaf}__spec_");
    let req = queue.borrow_mut().pop().expect("cachedgraph enqueued");
    assert!(req.leaf.starts_with(&spec), "spec leaf, got {}", req.leaf);
    let leaves = called_leaves(graph);
    assert!(
        leaves.iter().any(|called| called.starts_with(&spec)),
        "the call site must name the cachedgraph copy, calls={leaves:?}"
    );
    assert!(
        !leaves.iter().any(|called| called == leaf),
        "the unspecialized callee must not remain, calls={leaves:?}"
    );
}

/// `alloc_like<T>() -> usize`, declared as function `def_id` of `krate`.
fn alloc_like_decl(def_id: u64, krate: &str, body: serde_json::Value) -> serde_json::Value {
    serde_json::json!({
        "def_id": def_id,
        "item_meta": item_meta_json(&[krate, "alloc_like"], "", true),
        "generics": {
            "regions": [],
            "types": [{"index": 0, "name": "T", "variance": "Invariant"}],
            "const_generics": [],
            "trait_clauses": []
        },
        "signature": mir_json::signature(serde_json::json!([]), usize_ty()),
        "body": body,
    })
}

/// A `usize`-returning body with the return local alone and `blocks`.
fn usize_body(blocks: serde_json::Value) -> serde_json::Value {
    serde_json::json!({"Unstructured": {
        "span": span_json(),
        "locals": {"arg_count": 0, "locals": [
            {"index": 0, "name": null, "span": span_json(), "ty": usize_ty()}
        ]},
        "body": blocks,
    }})
}

fn return_block() -> serde_json::Value {
    serde_json::json!({
        "statements": [],
        "terminator": {"span": span_json(), "kind": "Return"}
    })
}

/// `caller() -> usize { alloc_like::<*mut u32>() }`, with `trait_refs` in the
/// call's generic arguments.
fn alloc_like_caller_llbc(alloc_like: serde_json::Value, trait_refs: serde_json::Value) -> Llbc {
    let caller = serde_json::json!({
        "def_id": 0,
        "item_meta": item_meta_json(&["fixture", "caller"], "", true),
        "signature": mir_json::signature(serde_json::json!([]), usize_ty()),
        "body": usize_body(serde_json::json!([{
            "statements": [],
            "terminator": {"span": span_json(), "kind": {"Call": {
                "call": {
                    "func": {"Regular": {
                        "kind": {"Fun": 1},
                        "generics": {
                            "regions": [],
                            "types": [{"RawPtr": [u32_ty(), "Mut"]}],
                            "const_generics": [],
                            "trait_refs": trait_refs
                        }
                    }},
                    "args": []}, "dest": {"kind": {"Local": 0}, "ty": usize_ty()},
                "target": 2,
                "on_unwind": 1
            }}}
        }, {
            "statements": [],
            "terminator": {"span": span_json(), "kind": "UnwindResume"}
        }, return_block()])),
    });
    fun_decls_llbc("fixture", serde_json::json!([caller, alloc_like]))
}

fn fun_decls_llbc(crate_name: &str, fun_decls: serde_json::Value) -> Llbc {
    let doc = mir_json::krate(crate_name, serde_json::json!({"fun_decls": fun_decls}));
    Llbc::from_slice(doc.to_string().as_bytes()).expect("fixture parses")
}

/// The generic arguments a call site carries besides its concrete types:
/// none, and the leftover `Clause` Charon keeps for MetaSized / Pointee
/// (`loop_unrolling_heuristic<T: ?Sized>`).
fn no_trait_ref_and_leftover_clause() -> [serde_json::Value; 2] {
    [
        serde_json::json!([]),
        serde_json::json!([{"kind": {"Clause": {"Bound": [0, 0]}}}]),
    ]
}

#[test]
fn nonspec_call_with_concrete_types_enqueues_cachedgraph() {
    // `dict_grow::<ObjectKey, …>` is an inherent generic with concrete
    // type arguments. `default_specialize` still builds
    // `FunctionDesc.cachedgraph`, so the call site names the spec copy
    // and the generic body (with `align_of::<GcEntries<K,V>>`) is not
    // the Regular candidate (`rlib/jit.py` `specialize.call_location`).
    use crate::front::clause_spec::SpecQueue;
    for trait_refs in no_trait_ref_and_leftover_clause() {
        let alloc_like = alloc_like_decl(
            1,
            "fixture",
            usize_body(serde_json::json!([return_block()])),
        );
        let llbc = alloc_like_caller_llbc(alloc_like, trait_refs);
        let queue = std::cell::RefCell::new(SpecQueue::new());
        let graph = lower_caller(&llbc, &queue, None);
        assert_only_the_spec_copy_is_called(&graph, &queue, "alloc_like");
    }
}

/// Loaded artefacts of one program, the same shape `GraphBodyProvider`'s
/// `CrossCrateSpec` feeds `enqueue_cross_crate_spec`. Tests that name an
/// Opaque import share the caller's `SpecQueue` with the defining crate
/// (`CrateView.spec`), so a pop of that queue is the defining crate's
/// `cachedgraph` enqueue.
struct TestCross<'a> {
    crates: Vec<crate::front::clause_spec::CrateView<'a>>,
}

impl crate::front::clause_spec::CrossCrateLookup for TestCross<'_> {
    fn with_crates(&self, f: &mut dyn FnMut(&[crate::front::clause_spec::CrateView<'_>])) {
        f(&self.crates);
    }
}

/// Defining-crate LLBC for `owner::alloc_like`: a local `Unstructured`
/// body `unique_local_unstructured` can name. The caller fixture keeps
/// the Opaque import of the same `name_path`.
fn owner_alloc_like_defining_llbc() -> Llbc {
    let body = usize_body(serde_json::json!([return_block()]));
    fun_decls_llbc(
        "owner",
        serde_json::json!([alloc_like_decl(0, "owner", body)]),
    )
}

fn owner_cross<'a>(
    caller: &'a Llbc,
    owner: &'a Llbc,
    queue: &'a std::cell::RefCell<crate::front::clause_spec::SpecQueue>,
    binding_graphs: &'a std::cell::RefCell<crate::front::repr_binding::BindingGraphCache>,
) -> TestCross<'a> {
    TestCross {
        crates: vec![
            crate::front::clause_spec::CrateView {
                id: 0,
                llbc: caller,
                spec: queue,
                binding_graphs,
                dont_look_inside: crate::front::mir::empty_hint_set(),
            },
            crate::front::clause_spec::CrateView {
                id: 1,
                llbc: owner,
                spec: queue,
                binding_graphs,
                dont_look_inside: crate::front::mir::empty_hint_set(),
            },
        ],
    }
}

#[test]
fn opaque_local_crate_generic_call_names_the_cachedgraph() {
    // `eval_loop_jit` calls `execute_opcode_step` as an opaque FunDecl
    // in the jit crate. `instance_leaf` is None there, and `enqueue_spec`
    // still names the spec path, so `graphs_from` finds the copy the
    // interpreter crate extracted.
    use crate::front::clause_spec::SpecQueue;
    let owner = owner_alloc_like_defining_llbc();
    let alloc_like = alloc_like_decl(1, "owner", serde_json::json!("Opaque"));
    let caller_llbc = |trait_refs| alloc_like_caller_llbc(alloc_like.clone(), trait_refs);

    let foreign = std::cell::RefCell::new(SpecQueue::new());
    let graph = lower_caller(&caller_llbc(serde_json::json!([])), &foreign, None);
    assert!(
        foreign.borrow_mut().pop().is_none(),
        "a foreign opaque generic stays the template path"
    );
    let leaves = called_leaves(&graph);
    assert!(
        leaves.iter().any(|called| called == "alloc_like"),
        "foreign opaque must keep the template callee, calls={leaves:?}"
    );

    for trait_refs in no_trait_ref_and_leftover_clause() {
        let llbc = caller_llbc(trait_refs);
        crate::local_crates::with_local_crate_root("owner", || {
            let queue = std::cell::RefCell::new(SpecQueue::new());
            let binding_graphs =
                std::cell::RefCell::new(crate::front::repr_binding::BindingGraphCache::new());
            let cross = owner_cross(&llbc, &owner, &queue, &binding_graphs);
            let graph = lower_caller(&llbc, &queue, Some(&cross));
            assert_only_the_spec_copy_is_called(&graph, &queue, "alloc_like");
        });
    }
}

#[test]
fn nonspec_trait_call_with_concrete_impl_enqueues_cachedgraph() {
    // `unwrapped_add` is a Trait method whose impl is generic in K, V.
    // A non-spec body that `CallKind::Trait`s a resolved `TraitImpl`
    // must still `cachedgraph` (`default_specialize`), or BFS compiles
    // the trait-declaration default body and residualizes
    // `align_of::<GcEntries<K, V>>()`.
    use crate::front::clause_spec::SpecQueue;
    let ptr = serde_json::json!({"RawPtr": [u32_ty(), "Mut"]});
    let insert = serde_json::json!({
        "def_id": 1,
        "item_meta": item_meta_json(&["fixture", "insert"], "", true),
        "generics": {
            "regions": [],
            "types": [
                {"index": 0, "name": "K", "variance": "Invariant"},
                {"index": 1, "name": "V", "variance": "Invariant"}
            ],
            "const_generics": [],
            "trait_clauses": []
        },
        "signature": {"is_unsafe": false, "inputs": [], "output": usize_ty()},
        "body": {"Unstructured": {
            "span": span_json(),
            "locals": {"arg_count": 0, "locals": [
                {"index": 0, "name": null, "span": span_json(), "ty": usize_ty()}
            ]},
            "body": [{
                "statements": [],
                "terminator": {"span": span_json(), "kind": "Return"}
            }]
        }}
    });
    let impl_ref = serde_json::json!({
        "kind": {"TraitImpl": {"id": 0, "generics": {
            "regions": [],
            "types": [ptr.clone(), ptr.clone()],
            "const_generics": [],
            "trait_refs": []
        }}}
    });
    let caller = serde_json::json!({
        "def_id": 0,
        "item_meta": item_meta_json(&["fixture", "caller"], "", true),
        "signature": {"is_unsafe": false, "inputs": [], "output": usize_ty()},
        "body": {"Unstructured": {
            "span": span_json(),
            "locals": {"arg_count": 0, "locals": [
                {"index": 0, "name": null, "span": span_json(), "ty": usize_ty()}
            ]},
            "body": [{
                "statements": [],
                "terminator": {"span": span_json(), "kind": {"Call": {
                    "call": {
                        "func": {"Regular": {
                            "kind": {"Trait": [impl_ref, 0, 1]},
                            "generics": {
                                "regions": [],
                                "types": [],
                                "const_generics": [],
                                "trait_refs": []
                            }
                        }},
                        "args": []}, "dest": {"kind": {"Local": 0}, "ty": usize_ty()},
                    "target": 2,
                    "on_unwind": 1
                }}}
            }, {
                "statements": [],
                "terminator": {"span": span_json(), "kind": "UnwindResume"}
            }, {
                "statements": [],
                "terminator": {"span": span_json(), "kind": "Return"}
            }]
        }}
    });
    let doc = serde_json::json!({
        "charon_version": "t",
        "has_errors": false,
        "translated": {
            "crate_name": "fixture",
            "fun_decls": [caller, insert],
            "type_decls": [],
            "global_decls": [],
            "trait_decls": [{
                "def_id": 0,
                "item_meta": item_meta_json(&["fixture", "Set"], "", true),
                "methods": [{"name": "insert"}]
            }],
            "trait_impls": [{
                "methods": [{"kind": {"TraitMethod": [0, 0]}, "skip_binder": {"id": 1}}],
                "impl_trait": {"id": 0, "generics": {
                    "regions": [],
                    "types": [{"RawPtr": [u32_ty(), "Mut"]}, {"RawPtr": [u32_ty(), "Mut"]}],
                    "const_generics": [],
                    "trait_refs": []
                }},
                "implied_trait_refs": []
            }]
        }
    });
    let llbc = Llbc::from_slice(doc.to_string().as_bytes()).expect("fixture parses");
    let queue = std::cell::RefCell::new(SpecQueue::new());
    let graph = lower_caller(&llbc, &queue, None);
    assert_only_the_spec_copy_is_called(&graph, &queue, "insert");
}

#[test]
fn nonspec_trait_call_without_override_enqueues_default_cachedgraph() {
    // `OpcodeStepExecutor::build_list` is a provided default; `impl for
    // PyFrame` does not override it. `default_specialize` still
    // `FunctionDesc.cachedgraph`s that default at `Self = PyFrame`, or
    // the call stays `[OpcodeStepExecutor, build_list]` and the inner
    // `opcode_build_list::<H>` residualizes with a symbolic fnaddr.
    use crate::front::clause_spec::SpecQueue;
    let ptr = serde_json::json!({"RawPtr": [u32_ty(), "Mut"]});
    let provided = serde_json::json!({
        "def_id": 1,
        "item_meta": item_meta_json(&["fixture", "provided"], "", true),
        "generics": {
            "regions": [],
            "types": [{"index": 0, "name": "Self", "variance": "Unknown"}],
            "const_generics": [],
            "trait_clauses": [{
                "clause_id": 0,
                "span": span_json(),
                "origin": "TraitSelf",
                "trait_": {"regions": [], "skip_binder": {"id": 0, "generics": {
                    "regions": [],
                    "types": [{"TypeVar": {"Bound": [0, 0]}}],
                    "const_generics": [],
                    "trait_refs": []
                }}}
            }]
        },
        "signature": {"is_unsafe": false, "inputs": [], "output": usize_ty()},
        "src": {"TraitDefault": {"trait_ref": {"id": 0}, "item_id": 0}},
        "body": {"Unstructured": {
            "span": span_json(),
            "locals": {"arg_count": 0, "locals": [
                {"index": 0, "name": null, "span": span_json(), "ty": usize_ty()}
            ]},
            "body": [{
                "statements": [],
                "terminator": {"span": span_json(), "kind": "Return"}
            }]
        }}
    });
    let impl_ref = serde_json::json!({
        "kind": {"TraitImpl": {"id": 0, "generics": mir_json::no_generics()}},
        "trait_decl_ref": {"regions": [], "skip_binder": {"id": 0, "generics": {
            "regions": [],
            "types": [ptr.clone()],
            "const_generics": [],
            "trait_refs": []
        }}},
    });
    let caller = serde_json::json!({
        "def_id": 0,
        "item_meta": item_meta_json(&["fixture", "caller"], "", true),
        "signature": {"is_unsafe": false, "inputs": [], "output": usize_ty()},
        "body": {"Unstructured": {
            "span": span_json(),
            "locals": {"arg_count": 0, "locals": [
                {"index": 0, "name": null, "span": span_json(), "ty": usize_ty()}
            ]},
            "body": [{
                "statements": [],
                "terminator": {"span": span_json(), "kind": {"Call": {
                    "call": {
                        "func": {"Regular": {
                            "kind": {"Trait": [impl_ref, 0]},
                            "generics": {
                                "regions": [],
                                "types": [],
                                "const_generics": [],
                                "trait_refs": []
                            }
                        }},
                        "args": []}, "dest": {"kind": {"Local": 0}, "ty": usize_ty()},
                    "target": 2,
                    "on_unwind": 1
                }}}
            }, {
                "statements": [],
                "terminator": {"span": span_json(), "kind": "UnwindResume"}
            }, {
                "statements": [],
                "terminator": {"span": span_json(), "kind": "Return"}
            }]
        }}
    });
    let doc = serde_json::json!({
        "charon_version": "t",
        "has_errors": false,
        "translated": {
            "crate_name": "fixture",
            "fun_decls": [caller, provided],
            "type_decls": [],
            "global_decls": [],
            "trait_decls": [{
                "def_id": 0,
                "item_meta": item_meta_json(&["fixture", "Set"], "", true),
                "methods": [{
                    "params": {
                        "regions": [],
                        "types": [],
                        "const_generics": [],
                        "trait_clauses": []
                    },
                    "skip_binder": {
                        "name": "provided",
                        "default": {"id": 1, "generics": mir_json::no_generics()},
                    },
                    "kind": {"TraitMethod": [0, 0]},
                }],
            }],
            "trait_impls": [{
                "def_id": 0,
                "methods": [],
                "impl_trait": {"id": 0, "generics": {
                    "regions": [],
                    "types": [ptr],
                    "const_generics": [],
                    "trait_refs": []
                }},
                "implied_trait_refs": []
            }],
        },
    });
    let llbc = Llbc::from_slice(doc.to_string().as_bytes()).expect("fixture parses");
    let queue = std::cell::RefCell::new(SpecQueue::new());
    let graph = lower_caller(&llbc, &queue, None);
    assert_only_the_spec_copy_is_called(&graph, &queue, "provided");
}

#[test]
fn discover_foldable_const_lits_harvests_composed_size_of_arith() {
    let chars_path = ["fixture", "LOWLEVEL_STRING_CHARS_OFFSET"];
    let base_path = ["fixture", "LOWLEVEL_STR_BASE_SIZE"];
    let defining = const_artifact(
        "fixture",
        serde_json::json!([
            null,
            null,
            size_of_fun(2),
            init_usize_fun(3, &chars_path, two_times_size_of_usize_init_body(2)),
            init_usize_fun(4, &base_path, add_named_const_init_body(1, "1"))
        ]),
        serde_json::json!([
            null,
            named_usize_const_global(
                1,
                &chars_path,
                "pub const LOWLEVEL_STRING_CHARS_OFFSET: usize = 2 * size_of::<usize>();",
                true,
                3
            ),
            named_usize_const_global(
                2,
                &base_path,
                "pub const LOWLEVEL_STR_BASE_SIZE: usize = LOWLEVEL_STRING_CHARS_OFFSET + 1;",
                true,
                4
            )
        ]),
    );
    let word = crate::layout::target_word_size() as u64;
    let harvested = super::discover_foldable_const_lits(&defining);
    assert_eq!(
        harvested,
        vec![
            (
                "fixture::LOWLEVEL_STRING_CHARS_OFFSET".into(),
                OpKind::ConstUInt(word * 2)
            ),
            (
                "fixture::LOWLEVEL_STR_BASE_SIZE".into(),
                OpKind::ConstUInt(word * 2 + 1)
            ),
        ]
    );
}

#[test]
fn linked_foldable_const_lit_folds_foreign_composed_size_of() {
    let chars_path = ["fixture", "LOWLEVEL_STRING_CHARS_OFFSET"];
    let base_path = ["fixture", "LOWLEVEL_STR_BASE_SIZE"];
    let defining = const_artifact(
        "fixture",
        serde_json::json!([
            null,
            null,
            size_of_fun(2),
            init_usize_fun(3, &chars_path, two_times_size_of_usize_init_body(2)),
            init_usize_fun(4, &base_path, add_named_const_init_body(1, "1"))
        ]),
        serde_json::json!([
            null,
            named_usize_const_global(
                1,
                &chars_path,
                "pub const LOWLEVEL_STRING_CHARS_OFFSET: usize = 2 * size_of::<usize>();",
                true,
                3
            ),
            named_usize_const_global(
                2,
                &base_path,
                "pub const LOWLEVEL_STR_BASE_SIZE: usize = LOWLEVEL_STRING_CHARS_OFFSET + 1;",
                true,
                4
            )
        ]),
    );
    let mut opaque_init = init_usize_fun(1, &base_path, serde_json::json!("Opaque"));
    opaque_init["item_meta"]["is_local"] = serde_json::json!(false);
    let dependent = const_artifact(
        "dependent",
        serde_json::json!([
            reader_usize_fun(&["dependent", "read_base"], 1),
            opaque_init
        ]),
        serde_json::json!([
            null,
            named_usize_const_global(
                1,
                &base_path,
                "pub const LOWLEVEL_STR_BASE_SIZE: usize = LOWLEVEL_STRING_CHARS_OFFSET + 1;",
                false,
                1
            )
        ]),
    );
    let llbcs = [defining, dependent];
    super::register_foldable_const_lits(Vec::new());
    let unlinked =
        crate::test_support::lower_function(&llbcs[1], "read_base").expect("unlinked lowers");
    assert!(
        folded_uints(&unlinked).is_empty(),
        "a Foreign size_of-arith const without a harvest must not fold: {unlinked:?}"
    );
    assert_eq!(
        nullary_calls_ending(&unlinked, "LOWLEVEL_STR_BASE_SIZE"),
        1,
        "the unlinked read stays a nullary call on the const path"
    );

    super::link_transparent_scalar_types(&llbcs);
    let graph = crate::test_support::lower_function(&llbcs[1], "read_base").expect("linked lowers");
    let word = crate::layout::target_word_size() as u64;
    assert_eq!(folded_uints(&graph), vec![word * 2 + 1]);
    assert_eq!(
        nullary_calls_ending(&graph, "LOWLEVEL_STR_BASE_SIZE"),
        0,
        "the linked composed size_of read must not remain a nullary call: {graph:?}"
    );
}

/// `Option<payload>` of type declaration 0.
fn option_of(payload: serde_json::Value) -> serde_json::Value {
    let mut generics = empty_generics();
    generics["types"] = serde_json::json!([payload]);
    serde_json::json!({"Adt": {"id": 0, "generics": generics}})
}

/// A body of `blocks`, each its assignments and its terminator, whose local
/// `i` has the type `locals[i]`.
fn assigning_body(
    locals: &[serde_json::Value],
    blocks: Vec<(Vec<serde_json::Value>, serde_json::Value)>,
) -> serde_json::Value {
    let locals: Vec<_> = locals
        .iter()
        .enumerate()
        .map(|(i, ty)| serde_json::json!({"index": i, "name": null, "span": span_json(), "ty": ty}))
        .collect();
    let blocks: Vec<_> = blocks
        .into_iter()
        .map(|(assigns, terminator)| {
            let statements: Vec<_> = assigns
                .into_iter()
                .map(|assign| serde_json::json!({"span": span_json(), "kind": {"Assign": assign}}))
                .collect();
            serde_json::json!({
                "statements": statements,
                "kind": "Regular",
                "terminator": {"span": span_json(), "kind": terminator}
            })
        })
        .collect();
    serde_json::json!({"Unstructured": {
        "span": span_json(),
        "locals": {"arg_count": 0, "locals": locals},
        "body": blocks
    }})
}

fn global_read(id: u64, ty: &serde_json::Value) -> serde_json::Value {
    let kind = serde_json::json!({"Global": {"generics": empty_generics(), "id": id}});
    serde_json::json!({"Use": [{"Read": {"kind": kind, "ty": ty}}, "No"]})
}

/// `Some(payload)` or `None` of an `Option<ty>`.
fn option_body(ty: &serde_json::Value, payload: Option<serde_json::Value>) -> serde_json::Value {
    let option = option_of(ty.clone());
    let head = option["Adt"].clone();
    let variant = u64::from(payload.is_some());
    let operands: Vec<_> = payload
        .into_iter()
        .map(|value| serde_json::json!({"Const": value}))
        .collect();
    let assign = serde_json::json!([
        {"kind": {"Local": 0}, "ty": option},
        {"Aggregate": [{"Adt": [head, variant, null]}, operands]}
    ]);
    assigning_body(&[option], vec![(vec![assign], serde_json::json!("Return"))])
}

/// `match GLOBAL { Some(v) => v, None => 0 }`.
fn option_match_body(global: u64) -> serde_json::Value {
    let option = option_of(i32_ty());
    let isize_ty = serde_json::json!({"Scalar": {"Integer": {"Signed": "Isize"}}});
    let local =
        |i: u64, ty: &serde_json::Value| serde_json::json!({"kind": {"Local": i}, "ty": ty});
    let payload = serde_json::json!({
        "kind": {"Projection": [local(1, &option), {"Field": [1, 0]}]},
        "ty": i32_ty()
    });
    let scalar = |tag: &str| serde_json::json!({"Scalar": {"Signed": ["Isize", tag]}});
    let switch = serde_json::json!({"Switch": {
        "discr": {"Read": local(2, &isize_ty)},
        "targets": {"SwitchInt": [null, [[scalar("0"), 1], [scalar("1"), 2]], 1]}
    }});
    let entry = vec![
        serde_json::json!([local(1, &option), global_read(global, &option)]),
        serde_json::json!([local(2, &isize_ty), {"Discriminant": local(1, &option)}]),
    ];
    let zero = const_expr_integer(true, "I32", "0");
    let none = vec![serde_json::json!([local(0, &i32_ty()), {"Use": [{"Const": zero}, "No"]}])];
    let some = vec![serde_json::json!([local(0, &i32_ty()), {"Use": [{"Read": payload}, "No"]}])];
    let ret = serde_json::json!("Return");
    assigning_body(
        &[i32_ty(), option.clone(), isize_ty.clone()],
        vec![(entry, switch), (none, ret.clone()), (some, ret)],
    )
}

fn const_fun(
    def_id: u64,
    path: &[&str],
    ty: &serde_json::Value,
    body: serde_json::Value,
) -> serde_json::Value {
    let mut fun = init_usize_fun(def_id, path, body);
    fun["signature"]["output"] = ty.clone();
    fun
}

fn const_global(
    def_id: u64,
    path: &[&str],
    ty: &serde_json::Value,
    init: u64,
) -> serde_json::Value {
    let mut global = named_usize_const_global(def_id, path, "", true, init);
    global["ty"] = ty.clone();
    global["value"]["Value"][1][1] = ty.clone();
    global
}

/// `clock`: `MONOTONIC = Some(6)`, `COARSE = None`, `ALIAS = MONOTONIC`,
/// `NUMBER = match ALIAS { .. }` and `LETTER = Some('a')`.
fn optional_constants() -> Llbc {
    let int = option_of(i32_ty());
    let char_ty = serde_json::json!({"Scalar": "Char"});
    let six = const_expr_integer(true, "I32", "6");
    let letter = serde_json::json!([{"Char": "a"}, char_ty]);
    let copy = assigning_body(
        &[int.clone()],
        vec![(
            vec![serde_json::json!([{"kind": {"Local": 0}, "ty": int}, global_read(0, &int)])],
            serde_json::json!("Return"),
        )],
    );
    let consts = [
        ("MONOTONIC", int.clone(), option_body(&i32_ty(), Some(six))),
        ("COARSE", int.clone(), option_body(&i32_ty(), None)),
        ("ALIAS", int, copy),
        ("NUMBER", i32_ty(), option_match_body(2)),
        (
            "LETTER",
            option_of(char_ty.clone()),
            option_body(&char_ty, Some(letter)),
        ),
    ];
    let mut funs = Vec::new();
    let mut globals = Vec::new();
    for (id, (name, ty, body)) in (0..).zip(consts) {
        funs.push(const_fun(id, &["clock", name], &ty, body));
        globals.push(const_global(id, &["clock", name], &ty, id));
    }
    llbc_with_types_funs_globals("clock", vec![option_enum(0)], funs, globals)
}

#[test]
fn an_optional_number_is_an_instance_of_its_variant() {
    let llbc = optional_constants();
    let value = |id| super::eval_named_const_prebuilt_on_llbc(&llbc, id);
    let variant = |name: &str, tag, fields| PrebuiltConst::Variant {
        enum_root: "option::Option<i32>".into(),
        variant: name.into(),
        tag,
        fields,
    };
    let some = variant("Some", 1, vec![("__pos_0".into(), PrebuiltConst::Int(6))]);
    assert_eq!(value(0).as_deref(), Some(&some));
    assert_eq!(value(1).as_deref(), Some(&variant("None", 0, vec![])));
    assert_eq!(value(2).as_deref(), Some(&some));
    // The number of a `char` does not tell its type.
    assert_eq!(value(4), None);
}

fn gapped_enum_ty() -> serde_json::Value {
    serde_json::json!({"Adt": {"id": 1, "generics": empty_generics()}})
}

fn gapped_enum_decl() -> serde_json::Value {
    let variant = |name: &str, disc: u8| {
        serde_json::json!({
            "name": name,
            "fields": [],
            "discriminant": {"Scalar": {"Unsigned": ["U8", disc.to_string()]}}
        })
    };
    serde_json::json!({
        "def_id": 1,
        "item_meta": interior_meta(&["fixture", "E"], true),
        "kind": {"Enum": [variant("A", 0), variant("B", 5), variant("C", 9)]},
    })
}

fn enum_aggregate(
    ty: &serde_json::Value,
    variant: u64,
    operands: Vec<serde_json::Value>,
) -> serde_json::Value {
    let head = ty.get("Adt").cloned().expect("Adt type");
    serde_json::json!({"Aggregate": [{"Adt": [head, variant, null]}, operands]})
}

/// `TABLE = [Some(A), Some(B), Some(C)]` of `Option<E>` and `KIND = E::B`,
/// where `E` is fieldless with discriminants 0, 5, 9.
fn gapped_enum_constants() -> Llbc {
    let e = gapped_enum_ty();
    let option = option_of(e.clone());
    let array = serde_json::json!({"Array": [option.clone(), 3, null]});
    let local =
        |i: u64, ty: &serde_json::Value| serde_json::json!({"kind": {"Local": i}, "ty": ty});
    let e_agg =
        |dest, variant| serde_json::json!([local(dest, &e), enum_aggregate(&e, variant, vec![])]);
    let some = |dest, src| {
        serde_json::json!([
            local(dest, &option),
            enum_aggregate(
                &option,
                1,
                vec![serde_json::json!({"Move": local(src, &e)})]
            )
        ])
    };
    let table = assigning_body(
        &[
            array.clone(),
            e.clone(),
            option.clone(),
            e.clone(),
            option.clone(),
            e.clone(),
            option.clone(),
        ],
        vec![(
            vec![
                e_agg(1, 0),
                some(2, 1),
                e_agg(3, 1),
                some(4, 3),
                e_agg(5, 2),
                some(6, 5),
                serde_json::json!([
                    local(0, &array),
                    {"Aggregate": [
                        {"Array": [option.clone(), 3, null]},
                        [
                            {"Move": local(2, &option)},
                            {"Move": local(4, &option)},
                            {"Move": local(6, &option)}
                        ]
                    ]}
                ]),
            ],
            serde_json::json!("Return"),
        )],
    );
    let kind = assigning_body(
        &[e.clone()],
        vec![(
            vec![serde_json::json!([
                local(0, &e),
                enum_aggregate(&e, 1, vec![])
            ])],
            serde_json::json!("Return"),
        )],
    );
    llbc_with_types_funs_globals(
        "fixture",
        vec![option_enum(0), gapped_enum_decl()],
        vec![
            const_fun(0, &["fixture", "TABLE"], &array, table),
            const_fun(1, &["fixture", "KIND"], &e, kind),
        ],
        vec![
            const_global(0, &["fixture", "TABLE"], &array, 0),
            const_global(1, &["fixture", "KIND"], &e, 1),
        ],
    )
}

#[test]
fn an_optional_fieldless_enum_array_is_a_list_of_variant_instances() {
    let llbc = gapped_enum_constants();
    let value =
        super::eval_named_const_prebuilt_on_llbc(&llbc, 0).expect("Option<E> array evaluates");
    let PrebuiltConst::List(items) = value.as_ref() else {
        panic!("expected List, got {value:?}");
    };
    assert_eq!(items.len(), 3, "three Option<E> entries: {items:?}");
    let payload = |item: &PrebuiltConst, expected: i64| {
        let PrebuiltConst::Variant {
            enum_root,
            variant,
            tag,
            fields,
        } = item
        else {
            panic!("expected Variant, got {item:?}");
        };
        assert_eq!(enum_root, "option::Option<E>");
        assert_eq!(variant, "Some");
        assert_eq!(*tag, 1);
        assert_eq!(
            fields.as_slice(),
            &[("__pos_0".into(), PrebuiltConst::Int(expected))]
        );
    };
    payload(&items[0], 0);
    payload(&items[1], 5);
    payload(&items[2], 9);
}

#[test]
fn a_fieldless_enum_constant_is_its_discriminant_integer() {
    let llbc = gapped_enum_constants();
    let value = super::eval_named_const_prebuilt_on_llbc(&llbc, 1);
    assert_eq!(value.as_deref(), Some(&PrebuiltConst::Int(5)));
}

/// A crate that has no initializer for the constants reads the values, and a
/// `match` on one keeps the arm it takes.
#[test]
fn a_foreign_optional_constant_folds_its_match() {
    let int = option_of(i32_ty());
    let mut globals = Vec::new();
    let mut funs = Vec::new();
    for (id, (name, ty)) in
        (0..).zip([("MONOTONIC", &int), ("COARSE", &int), ("NUMBER", &i32_ty())])
    {
        let mut init = const_fun(id, &["clock", name], ty, serde_json::json!("Opaque"));
        init["item_meta"]["is_local"] = serde_json::json!(false);
        funs.push(init);
        globals.push(const_global(id, &["clock", name], ty, id));
    }
    let number = assigning_body(
        &[i32_ty()],
        vec![(
            vec![serde_json::json!([
                {"kind": {"Local": 0}, "ty": i32_ty()},
                global_read(2, &i32_ty())
            ])],
            serde_json::json!("Return"),
        )],
    );
    for (id, name, body) in [
        (3, "monotonic", option_match_body(0)),
        (4, "coarse", option_match_body(1)),
        (5, "number", number),
    ] {
        let mut reader = const_fun(id, &["dependent", name], &i32_ty(), body);
        reader["src"] = serde_json::json!("TopLevel");
        funs.push(reader);
    }
    let dependent = llbc_with_types_funs_globals("dependent", vec![option_enum(0)], funs, globals);
    let llbcs = [optional_constants(), dependent];
    super::register_foldable_const_lits(Vec::new());
    super::link_transparent_scalar_types(&llbcs);
    for (name, expected) in [("monotonic", 6), ("coarse", 0), ("number", 6)] {
        let graph = crate::test_support::lower_function(&llbcs[1], name).expect("lowers");
        let ops = op_kinds(&graph);
        let on_link = graph
            .blocks
            .iter()
            .flat_map(|block| &block.exits)
            .filter(|link| link.target == graph.returnblock)
            .any(|link| {
                matches!(&link.args[..], [LinkArg::Const(c)] if c.value == ConstValue::Int(expected))
            });
        let on_op = ops
            .iter()
            .any(|op| matches!(op, OpKind::ConstInt(n) if *n == expected));
        assert!(on_link || on_op, "{name}: {graph:?}");
        assert!(
            !ops.iter()
                .any(|op| matches!(op, OpKind::Call { .. } | OpKind::FieldRead { .. })),
            "{name}: {graph:?}"
        );
        assert!(
            graph.blocks.iter().all(|block| block.exitswitch.is_none()),
            "{name}: {graph:?}"
        );
    }
}

/// A body that changes its copy of a constant does not read the one object.
#[test]
fn a_changed_copy_of_a_constant_is_not_the_constant() {
    let int = option_of(i32_ty());
    let place =
        |i: u64, ty: &serde_json::Value| serde_json::json!({"kind": {"Local": i}, "ty": ty});
    let payload = serde_json::json!({
        "kind": {"Projection": [place(1, &int), {"Field": [1, 0]}]},
        "ty": i32_ty()
    });
    let mut_ref = serde_json::json!({"Ref": ["Erased", i32_ty(), "Mut"]});
    let two = const_expr_integer(true, "I32", "2");
    let copy = serde_json::json!([place(1, &int), global_read(0, &int)]);
    let assign = serde_json::json!([payload, {"Use": [{"Const": two}, "No"]}]);
    let borrow = serde_json::json!([
        place(2, &mut_ref),
        {"Ref": {"place": payload, "kind": "Mut", "ptr_metadata": null}}
    ]);
    for (statements, is_shared) in [
        (vec![copy.clone()], true),
        (vec![copy.clone(), assign], false),
        (vec![copy, borrow], false),
    ] {
        let body = assigning_body(
            &[i32_ty(), int.clone(), mut_ref.clone()],
            vec![(statements, serde_json::json!("Return"))],
        );
        let llbc = llbc_with_types_funs_globals(
            "clock",
            vec![option_enum(0)],
            vec![
                const_fun(
                    0,
                    &["clock", "MONOTONIC"],
                    &int,
                    option_body(&i32_ty(), Some(const_expr_integer(true, "I32", "6"))),
                ),
                const_fun(1, &["clock", "read"], &i32_ty(), body),
            ],
            vec![const_global(0, &["clock", "MONOTONIC"], &int, 0)],
        );
        let body = llbc.fn_by_id(1).unwrap().unstructured().unwrap();
        let ty = &body.locals.locals[1].ty;
        assert_eq!(!super::writes_into_type(&llbc, &body, ty), is_shared);
    }
}

/// The literal of another artefact has the type its constant declares.
#[test]
fn an_attached_literal_has_the_declared_type() {
    let char_ty = serde_json::json!({"Scalar": "Char"});
    let mut funs = Vec::new();
    let mut globals = Vec::new();
    for (id, (name, ty)) in (0..).zip([("A", char_ty), ("B", i32_ty()), ("C", bool_ty())]) {
        funs.push(const_fun(
            id,
            &["lib", name],
            &ty,
            serde_json::json!("Opaque"),
        ));
        globals.push(const_global(id, &["lib", name], &ty, id));
    }
    let llbc = llbc_with_types_funs_globals("dependent", vec![], funs, globals);
    let lits = [
        ("lib::A", OpKind::ConstInt(97)),
        ("lib::B", OpKind::ConstInt(97)),
        ("lib::C", OpKind::ConstBool(true)),
    ];
    let lits = lits.map(|(path, op)| (path.to_string(), op)).to_vec();
    super::attach_foldable_const_lits(&llbc, &super::register_foldable_const_lits(lits));
    let lit = |id| super::eval_global_const_lit(&llbc, id, 0);
    assert!(matches!(lit(0), Some(ConstLit::Char(97))));
    assert!(matches!(lit(1), Some(ConstLit::Int(97))));
    assert!(matches!(lit(2), Some(ConstLit::Bool(true))));
}

#[test]
fn linked_foldable_const_lit_folds_foreign_global_to_literal() {
    let path = ["pyre_object", "intobject", "W_INT_USER_GC_TYPE_ID"];
    let defining = const_artifact(
        "pyre_object",
        serde_json::json!([null, init_fun(1, &path, literal_init_body("185"))]),
        serde_json::json!([
            null,
            named_const_global(
                1,
                &path,
                "pub const W_INT_USER_GC_TYPE_ID: u32 = 185;",
                true,
                "NamedConst",
                1
            )
        ]),
    );
    let mut opaque_init = init_fun(1, &path, serde_json::json!("Opaque"));
    opaque_init["item_meta"]["is_local"] = serde_json::json!(false);
    let dependent = const_artifact(
        "pyre_interpreter",
        serde_json::json!([reader_fun(&["pyre_interpreter", "read_id"], 1), opaque_init]),
        serde_json::json!([
            null,
            named_const_global(
                1,
                &path,
                "pub const W_INT_USER_GC_TYPE_ID: u32 = 185;",
                false,
                "NamedConst",
                1
            )
        ]),
    );
    let llbcs = [defining, dependent];
    super::register_foldable_const_lits(Vec::new());
    let unlinked =
        crate::test_support::lower_function(&llbcs[1], "read_id").expect("unlinked lowers");
    assert!(
        folded_uints(&unlinked).is_empty(),
        "a Foreign const without a harvest must not fold: {unlinked:?}"
    );
    assert_eq!(
        nullary_calls_ending(&unlinked, "W_INT_USER_GC_TYPE_ID"),
        1,
        "the unlinked read stays a nullary call on the const path"
    );

    super::link_transparent_scalar_types(&llbcs);
    let graph = crate::test_support::lower_function(&llbcs[1], "read_id").expect("linked lowers");
    assert_eq!(folded_uints(&graph), vec![185]);
    assert_eq!(
        nullary_calls_ending(&graph, "W_INT_USER_GC_TYPE_ID"),
        0,
        "the linked read must not remain a nullary call: {graph:?}"
    );
}

#[test]
fn linked_foldable_const_lit_folds_foreign_str_const() {
    let path = ["fixture", "NAME"];
    let text = "hello::world";
    let defining = const_artifact(
        "fixture",
        serde_json::json!([null, str_init_fun(1, &path, str_literal_init_body(text))]),
        serde_json::json!([
            null,
            named_str_const_global(
                1,
                &path,
                "pub const NAME: &str = \"hello::world\";",
                true,
                1
            )
        ]),
    );
    assert_eq!(
        super::discover_foldable_const_lits(&defining),
        vec![("fixture::NAME".into(), super::str_const_op(text))]
    );

    let mut opaque_init = str_init_fun(1, &path, serde_json::json!("Opaque"));
    opaque_init["item_meta"]["is_local"] = serde_json::json!(false);
    let dependent = const_artifact(
        "pyre_interpreter",
        serde_json::json!([
            str_reader_fun(&["pyre_interpreter", "read_name"], 1),
            opaque_init
        ]),
        serde_json::json!([
            null,
            named_str_const_global(
                1,
                &path,
                "pub const NAME: &str = \"hello::world\";",
                false,
                1
            )
        ]),
    );
    let llbcs = [defining, dependent];
    super::register_foldable_const_lits(Vec::new());
    let unlinked =
        crate::test_support::lower_function(&llbcs[1], "read_name").expect("unlinked lowers");
    assert!(
        graph_str_consts(&unlinked).is_empty(),
        "a Foreign &str without a harvest must not fold: {unlinked:?}"
    );
    assert_eq!(
        nullary_calls_ending(&unlinked, "NAME"),
        1,
        "the unlinked read stays a nullary call on the const path"
    );

    super::link_transparent_scalar_types(&llbcs);
    let graph = crate::test_support::lower_function(&llbcs[1], "read_name").expect("linked lowers");
    assert_eq!(graph_str_consts(&graph), vec![text.to_string()]);
    assert_eq!(
        nullary_calls_ending(&graph, "NAME"),
        0,
        "the linked read must not remain a nullary call: {graph:?}"
    );
}

#[test]
fn linked_foldable_const_lit_keys_the_full_name_path() {
    let a = const_artifact(
        "crate_a",
        serde_json::json!([
            null,
            init_fun(1, &["crate_a", "SIZE"], literal_init_body("4"))
        ]),
        serde_json::json!([
            null,
            named_const_global(
                1,
                &["crate_a", "SIZE"],
                "pub const SIZE: u32 = 4;",
                true,
                "NamedConst",
                1
            )
        ]),
    );
    let b = const_artifact(
        "crate_b",
        serde_json::json!([
            null,
            init_fun(1, &["crate_b", "SIZE"], literal_init_body("8"))
        ]),
        serde_json::json!([
            null,
            named_const_global(
                1,
                &["crate_b", "SIZE"],
                "pub const SIZE: u32 = 8;",
                true,
                "NamedConst",
                1
            )
        ]),
    );
    let llbcs = [a, b];
    super::link_transparent_scalar_types(&llbcs);
    assert_eq!(
        super::attached_foldable_lit(&llbcs[0], 1),
        Some(OpKind::ConstUInt(4))
    );
    assert_eq!(
        super::attached_foldable_lit(&llbcs[1], 1),
        Some(OpKind::ConstUInt(8))
    );
    assert!(super::attached_foldable_lit(&llbcs[0], 0).is_none());
}

#[test]
fn linked_foldable_const_lit_local_body_wins_over_linked() {
    let path = ["fixture", "VALUE"];
    let local = const_artifact(
        "fixture",
        serde_json::json!([
            reader_fun(&["fixture", "read_value"], 1),
            init_fun(1, &path, add_init_body("90", "9"))
        ]),
        serde_json::json!([
            null,
            named_const_global(
                1,
                &path,
                "pub const VALUE: u32 = 90 + 9;",
                true,
                "NamedConst",
                1
            )
        ]),
    );
    super::attach_foldable_const_lits(&local, &[("fixture::VALUE".into(), OpKind::ConstUInt(185))]);
    let graph =
        crate::test_support::lower_function(&local, "read_value").expect("local body lowers");
    assert_eq!(folded_uints(&graph), vec![99]);
    assert_eq!(nullary_calls_ending(&graph, "VALUE"), 0);
}

#[test]
#[should_panic(expected = "inconsistent linked definitions")]
fn register_foldable_const_lits_asserts_inconsistent_values() {
    super::register_foldable_const_lits([
        ("crate::SIZE".into(), OpKind::ConstUInt(4)),
        ("crate::SIZE".into(), OpKind::ConstUInt(8)),
    ]);
}

#[test]
fn impl_associated_const_literal_is_not_shared_across_decl_ids() {
    let path = ["fixture", "<Impl>", "EMPTY"];
    let a = const_artifact(
        "crate_a",
        serde_json::json!([
            reader_fun(&["crate_a", "read_a"], 1),
            init_fun(1, &path, literal_init_body("1"))
        ]),
        serde_json::json!([
            null,
            named_const_global(1, &path, "const EMPTY: u32 = 1;", true, "NamedConst", 1)
        ]),
    );
    let b = const_artifact(
        "crate_b",
        serde_json::json!([
            reader_fun(&["crate_b", "read_b"], 1),
            init_fun(1, &path, literal_init_body("7"))
        ]),
        serde_json::json!([
            null,
            named_const_global(1, &path, "const EMPTY: u32 = 7;", true, "NamedConst", 1)
        ]),
    );
    let llbcs = [a, b];
    super::link_transparent_scalar_types(&llbcs);
    let ga = crate::test_support::lower_function(&llbcs[0], "read_a").expect("a lowers");
    let gb = crate::test_support::lower_function(&llbcs[1], "read_b").expect("b lowers");
    assert_eq!(folded_uints(&ga), vec![1]);
    assert_eq!(folded_uints(&gb), vec![7]);
}

fn trait_assoc_const_artifact(init_body: serde_json::Value, is_local: bool) -> Llbc {
    let path = ["fixture", "<Impl>", "N"];
    let ty = u32_ty();
    let tref = serde_json::json!({
        "kind": {
            "TraitImpl": {
                "id": 0,
                "generics": empty_generics()
            }
        }
    });
    let reader = serde_json::json!({
        "def_id": 0,
        "item_meta": item_meta_json(&["fixture", "read_n"], "", true),
        "signature": {"is_unsafe": false, "inputs": [], "output": ty},
        "body": {"Unstructured": {
            "span": span_json(),
            "locals": {"arg_count": 0, "locals": [
                {"index": 0, "name": null, "span": span_json(), "ty": ty}
            ]},
            "body": [{
                "statements": [{
                    "span": span_json(),
                    "kind": {"Assign": [
                        {"kind": {"Local": 0}, "ty": ty},
                        {"Use": [{"Const": [
                            {"TraitConst": [tref, 0]},
                            ty
                        ]}, "No"]}
                    ]}
                }],
                "kind": "Regular",
                "terminator": {"span": span_json(), "kind": "Return"}
            }]
        }}
    });
    let mut init = init_fun(1, &path, init_body);
    init["item_meta"]["is_local"] = serde_json::json!(is_local);
    let file = mir_json::krate(
        "fixture",
        serde_json::json!({
            "fun_decls": [reader, init],
            "global_decls": [
                null,
                named_const_global(1, &path, "const N: u32 = 7;", is_local, "NamedConst", 1)
            ],
            "trait_impls": [{
                "def_id": 0,
                "impl_trait": {
                    "id": 0,
                    "generics": {
                        "regions": [],
                        "types": [ty],
                        "const_generics": [],
                        "trait_refs": []
                    }
                },
                "consts": [{"id": 1}]
            }],
        }),
    );
    Llbc::from_slice(file.to_string().as_bytes()).expect("trait-assoc-const fixture parses")
}

fn graph_calls_trait_const_sentinel(graph: &crate::model::FunctionGraph) -> bool {
    graph.blocks.iter().any(|block| {
        block.operations.iter().any(|op| {
            matches!(
                &op.kind,
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                } if segments.len() == 2
                    && segments[0] == "__str_const"
                    && segments[1] == "__trait_const"
            )
        })
    })
}

#[test]
fn trait_assoc_const_literal_init_folds_via_impl_global() {
    let llbc = trait_assoc_const_artifact(literal_init_body("7"), true);
    let graph = crate::test_support::lower_function(&llbc, "read_n").expect("literal init lowers");
    assert_eq!(folded_uints(&graph), vec![7]);
    assert!(
        !graph_calls_trait_const_sentinel(&graph),
        "selected impl initializer must fold, got {graph:?}"
    );
}

#[test]
fn trait_assoc_const_opaque_init_stays_residual() {
    let llbc = trait_assoc_const_artifact(serde_json::json!("Opaque"), false);
    let graph = crate::test_support::lower_function(&llbc, "read_n").expect("opaque init lowers");
    assert!(
        folded_uints(&graph).is_empty(),
        "opaque initializer must not invent a literal, got {graph:?}"
    );
    assert!(
        graph_calls_trait_const_sentinel(&graph),
        "opaque initializer stays the unresolved TraitConst residual: {graph:?}"
    );
}

fn usize_slice_ty() -> serde_json::Value {
    serde_json::json!({"Ref": ["Erased", {"Slice": [usize_ty(), null]}, "Shared"]})
}

fn array_unsize_init_body(items: &[i64]) -> serde_json::Value {
    let n = items.len();
    let elem = usize_ty();
    let array_ty = serde_json::json!({"Array": [elem.clone(), n, null]});
    let array_ref_ty = serde_json::json!({"Ref": ["Erased", array_ty.clone(), "Shared"]});
    let slice_ty = usize_slice_ty();
    let consts: Vec<serde_json::Value> = items
        .iter()
        .map(|v| {
            serde_json::json!({"Const": [
                {"Integer": {"Unsigned": ["Usize", v.to_string()]}},
                elem.clone()
            ]})
        })
        .collect();
    let local = |index: u64, ty: &serde_json::Value| {
        serde_json::json!({
            "index": index,
            "name": null,
            "span": span_json(),
            "ty": ty
        })
    };
    let assign = |dest: u64, dest_ty: &serde_json::Value, rvalue: serde_json::Value| {
        serde_json::json!({
            "span": span_json(),
            "kind": {"Assign": [
                {"kind": {"Local": dest}, "ty": dest_ty},
                rvalue
            ]}
        })
    };
    serde_json::json!({"Unstructured": {
        "span": span_json(),
        "locals": {"arg_count": 0, "locals": [
            local(0, &slice_ty),
            local(1, &array_ref_ty),
            local(2, &array_ref_ty),
            local(3, &array_ref_ty),
            local(6, &array_ty)
        ]},
        "body": [{
            "statements": [
                assign(6, &array_ty, serde_json::json!({
                    "Aggregate": [{"Array": [elem, n, null]}, consts]
                })),
                assign(3, &array_ref_ty, serde_json::json!({
                    "Ref": {
                        "place": {"kind": {"Local": 6}, "ty": array_ty},
                        "kind": "Shared",
                        "ptr_metadata": "None"
                    }
                })),
                assign(2, &array_ref_ty, serde_json::json!({
                    "Ref": {
                        "place": {
                            "kind": {"Projection": [
                                {"kind": {"Local": 3}, "ty": array_ref_ty},
                                "Deref"
                            ]},
                            "ty": array_ty
                        },
                        "kind": "Shared",
                        "ptr_metadata": "None"
                    }
                })),
                assign(1, &array_ref_ty, serde_json::json!({
                    "Ref": {
                        "place": {
                            "kind": {"Projection": [
                                {"kind": {"Local": 2}, "ty": array_ref_ty},
                                "Deref"
                            ]},
                            "ty": array_ty
                        },
                        "kind": "Shared",
                        "ptr_metadata": "None"
                    }
                })),
                assign(0, &slice_ty, serde_json::json!({
                    "UnaryOp": [
                        {"Cast": {"Unsize": [slice_ty, {"Length": n}, []]}},
                        {"Move": {"kind": {"Local": 1}, "ty": array_ref_ty}}
                    ]
                }))
            ],
            "kind": "Regular",
            "terminator": {"span": span_json(), "kind": "Return"}
        }]
    }})
}

fn eval_named_const_int_array_fixture(items: &[i64]) -> Option<Vec<i64>> {
    let path = ["fixture", "<Impl>", "OFFSETS"];
    let llbc = const_artifact(
        "fixture",
        serde_json::json!([null, init_fun(1, &path, array_unsize_init_body(items))]),
        serde_json::json!([
            null,
            named_const_global(1, &path, "", true, "NamedConst", 1)
        ]),
    );
    let body = llbc
        .fn_by_id(1)
        .expect("init fun")
        .unstructured()
        .expect("init body");
    super::eval_const_int_array(&llbc, &body, 0)
}

#[test]
fn eval_const_int_array_unsize_of_array_aggregate_is_the_items() {
    assert_eq!(
        eval_named_const_int_array_fixture(&[0]),
        Some(vec![0]),
        "Aggregate Array [0] then Unsize through Deref reborrows is [0]"
    );
}

#[test]
fn eval_const_int_array_empty_array_unsize_is_empty() {
    assert_eq!(
        eval_named_const_int_array_fixture(&[]),
        Some(Vec::<i64>::new()),
        "Aggregate Array N=0 then Unsize is the empty item list"
    );
}

/// `rgc.py` `copy_struct_item` over a two-field item: one
/// `if !<impl>::OFFSETS.is_empty() { barrier() }` per field, each through
/// the reborrow rustc emits (`_t = OFFSETS; _r = &*_t; is_empty(_r)`).
fn copy_two_fields_artifact(key: &[i64], value: &[i64]) -> Llbc {
    let slice_ty = usize_slice_ty();
    let bool_ty = serde_json::json!({"Scalar": "Bool"});
    let unit_ty = serde_json::json!({"Adt": {"builtin": "Tuple", "generics": {"types": []}}});
    let place = |local: u64, ty: &serde_json::Value| serde_json::json!({"kind": {"Local": local}, "ty": ty});
    let block = |statements: Vec<serde_json::Value>, terminator: serde_json::Value| {
        mir_json::block(span_json(), &statements, &terminator)
    };
    let assign = |dest: u64, rvalue: serde_json::Value| {
        serde_json::json!({
            "span": span_json(),
            "kind": {"Assign": [place(dest, &slice_ty), rvalue]}
        })
    };
    let call = |fun: u64, args: Vec<serde_json::Value>, dest: serde_json::Value, target: u64| {
        mir_json::call(
            mir_json::fun(&fun, empty_generics()),
            &args,
            &dest,
            &target,
            7,
        )
    };
    // `[is_empty(OFFSETS of impl), switch, barrier]` starting at `at`.
    let field = |at: u64, impl_id: u64, barrier: u64| {
        let tref = serde_json::json!({
            "kind": {"TraitImpl": {"id": impl_id, "generics": empty_generics()}}
        });
        [
            block(
                vec![
                    assign(
                        1,
                        serde_json::json!({"Use": [
                            {"Const": [{"TraitConst": [tref, 0]}, slice_ty]}, "No"
                        ]}),
                    ),
                    assign(
                        2,
                        serde_json::json!({"Ref": {
                            "place": {
                                "kind": {"Projection": [place(1, &slice_ty), "Deref"]},
                                "ty": {"Slice": [usize_ty(), null]}
                            },
                            "kind": "Shared",
                            "ptr_metadata": "None"
                        }}),
                    ),
                ],
                call(
                    3,
                    vec![serde_json::json!({"Move": place(2, &slice_ty)})],
                    place(3, &bool_ty),
                    at + 1,
                ),
            ),
            block(
                vec![],
                serde_json::json!({"Switch": {
                    "discr": {"Move": place(3, &bool_ty)},
                    "targets": {"If": [at + 3, at + 2]}
                }}),
            ),
            block(vec![], call(barrier, vec![], place(4, &unit_ty), at + 3)),
        ]
    };
    let mut body = Vec::new();
    body.extend(field(0, 0, 4));
    body.extend(field(3, 1, 5));
    body.push(block(
        vec![serde_json::json!({
            "span": span_json(),
            "kind": {"Assign": [place(0, &unit_ty), {"Aggregate": ["Tuple", []]}]}
        })],
        serde_json::json!("Return"),
    ));
    body.push(block(vec![], serde_json::json!("UnwindResume")));
    let reader = serde_json::json!({
        "def_id": 0,
        "item_meta": item_meta_json(&["fixture", "copy_two_fields"], "", true),
        "signature": {"is_unsafe": false, "inputs": [], "output": unit_ty},
        "body": {"Unstructured": {
            "span": span_json(),
            "locals": {"arg_count": 0, "locals": [
                {"index": 0, "name": null, "span": span_json(), "ty": unit_ty},
                {"index": 1, "name": null, "span": span_json(), "ty": slice_ty},
                {"index": 2, "name": null, "span": span_json(), "ty": slice_ty},
                {"index": 3, "name": null, "span": span_json(), "ty": bool_ty},
                {"index": 4, "name": null, "span": span_json(), "ty": unit_ty}
            ]},
            "body": body
        }}
    });
    let opaque =
        |def_id: u64, path: &[&str], inputs: serde_json::Value, output: &serde_json::Value| {
            serde_json::json!({
                "def_id": def_id,
                "item_meta": item_meta_json(path, "", false),
                "signature": mir_json::signature(&inputs, &output),
                "body": "Opaque",
            })
        };
    let is_empty = opaque(
        3,
        &["core", "slice", "<Impl>", "is_empty"],
        serde_json::json!([slice_ty]),
        &bool_ty,
    );
    let offsets = |def_id: u64, owner: &str, items: &[i64]| {
        let path = ["fixture", owner, "OFFSETS"];
        let mut init = init_fun(def_id, &path, array_unsize_init_body(items));
        init["signature"]["output"] = slice_ty.clone();
        let mut global = named_const_global(def_id, &path, "", true, "NamedConst", def_id);
        global["ty"] = slice_ty.clone();
        (init, global)
    };
    let (key_init, key_global) = offsets(1, "Key", key);
    let (value_init, value_global) = offsets(2, "Value", value);
    let trait_impl = |def_id: u64, global: u64| {
        serde_json::json!({
            "def_id": def_id,
            "impl_trait": {"id": 0, "generics": {
                "regions": [], "types": [slice_ty], "const_generics": [], "trait_refs": []
            }},
            "consts": [{"id": global}]
        })
    };
    let file = mir_json::krate(
        "fixture",
        serde_json::json!({
            "fun_decls": [
                reader,
                key_init,
                value_init,
                is_empty,
                opaque(4, &["fixture", "key_barrier"], serde_json::json!([]), &unit_ty),
                opaque(5, &["fixture", "value_barrier"], serde_json::json!([]), &unit_ty)
            ],
            "global_decls": [null, key_global, value_global],
            "trait_impls": [trait_impl(0, 1), trait_impl(1, 2)],
        }),
    );
    Llbc::from_slice(file.to_string().as_bytes()).expect("copy_two_fields fixture parses")
}

/// The field types are known at specialisation (`rgc.py`
/// `copy_struct_item` is `@specialize.ll`), so each `is_empty` is a
/// constant and its branch folds: only a field with offsets keeps its
/// barrier, with no length read and no switch.
#[test]
fn trait_const_offsets_is_empty_folds_the_barrier_branch() {
    for (key, value, kept) in [
        (&[0][..], &[][..], "key_barrier"),
        (&[][..], &[0][..], "value_barrier"),
    ] {
        let llbc = copy_two_fields_artifact(key, value);
        let graph = crate::test_support::lower_function(&llbc, "copy_two_fields")
            .expect("copy_two_fields lowers");
        let calls: Vec<&str> = graph
            .blocks
            .iter()
            .flat_map(|block| &block.operations)
            .filter_map(|op| match &op.kind {
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                } => segments.last().map(String::as_str),
                _ => None,
            })
            .collect();
        assert_eq!(calls, [kept], "one barrier, got {graph:?}");
        assert!(
            graph.blocks.iter().all(|block| block.exitswitch.is_none()),
            "both branches fold, got {graph:?}"
        );
    }
}

#[test]
fn primitive_float_const_folds_infinity_and_f64_named_consts() {
    match primitive_float_const(&[
        "core".into(),
        "f64".into(),
        "<Impl>".into(),
        "INFINITY".into(),
    ]) {
        Some(OpKind::ConstFloat(bits)) => assert_eq!(bits, f64::INFINITY.to_bits()),
        other => panic!("expected ConstFloat(INFINITY), got {other:?}"),
    }
    match primitive_float_const(&["core".into(), "f64".into(), "<Impl>".into(), "NAN".into()]) {
        Some(OpKind::ConstFloat(bits)) => assert_eq!(bits, f64::NAN.to_bits()),
        other => panic!("expected ConstFloat(NAN), got {other:?}"),
    }
    match primitive_float_const(&[
        "std".into(),
        "f64".into(),
        "<Impl>".into(),
        "NEG_INFINITY".into(),
    ]) {
        Some(OpKind::ConstFloat(bits)) => assert_eq!(bits, f64::NEG_INFINITY.to_bits()),
        other => panic!("expected ConstFloat(NEG_INFINITY), got {other:?}"),
    }
    match primitive_float_const(&["std".into(), "f64".into(), "consts".into(), "PI".into()]) {
        Some(OpKind::ConstFloat(bits)) => {
            assert_eq!(bits, std::f64::consts::PI.to_bits())
        }
        other => panic!("expected ConstFloat(PI), got {other:?}"),
    }
    match primitive_float_const(&["core".into(), "f64".into(), "consts".into(), "E".into()]) {
        Some(OpKind::ConstFloat(bits)) => assert_eq!(bits, std::f64::consts::E.to_bits()),
        other => panic!("expected ConstFloat(E), got {other:?}"),
    }
    assert!(
        primitive_float_const(&[
            "core".into(),
            "f64".into(),
            "consts".into(),
            "NO_SUCH".into()
        ])
        .is_none()
    );
    assert!(
        primitive_float_const(&["core".into(), "f64".into(), "<Impl>".into(), "RADIX".into()])
            .is_none()
    );
    assert!(primitive_float_const(&["unrelated".into()]).is_none());
}

#[test]
fn bitflags_trait_empty_const_folds_zero_and_rejects_all() {
    assert!(
        bitflags_trait_empty_const(&[
            "bitflags".into(),
            "traits".into(),
            "<Impl>".into(),
            "EMPTY".into(),
        ])
        .is_none(),
        "EMPTY is not a leaf fold; it comes from the impl initializer"
    );
    assert!(
        bitflags_trait_empty_const(&[
            "bitflags".into(),
            "traits".into(),
            "<Impl>".into(),
            "ALL".into()
        ])
        .is_none(),
        "Bits::ALL is width-specific under the same non-injective path"
    );
    assert!(
        bitflags_trait_empty_const(&[
            "core".into(),
            "traits".into(),
            "<Impl>".into(),
            "EMPTY".into()
        ])
        .is_none()
    );
    assert!(bitflags_trait_empty_const(&["unrelated".into()]).is_none());
}

#[test]
fn co_fast_flags_const_folds_cell_and_siblings() {
    let path = |leaf: &str| {
        [
            "rustpython_compiler_core".into(),
            "bytecode".into(),
            leaf.into(),
        ]
    };
    assert_eq!(
        co_fast_flags_const(&path("CO_FAST_CELL")),
        Some(OpKind::ConstUInt(0x40))
    );
    assert_eq!(
        co_fast_flags_const(&path("CO_FAST_LOCAL")),
        Some(OpKind::ConstUInt(0x20))
    );
    assert_eq!(
        co_fast_flags_const(&path("CO_FAST_FREE")),
        Some(OpKind::ConstUInt(0x80))
    );
    assert_eq!(
        co_fast_flags_const(&path("CO_FAST_ARG")),
        Some(OpKind::ConstUInt(0x0E))
    );
    assert!(co_fast_flags_const(&path("CO_FAST_UNKNOWN")).is_none());
    assert!(
        co_fast_flags_const(&[
            "rustpython_compiler_core".into(),
            "bytecode".into(),
            "<Impl>".into(),
            "CO_FAST_CELL".into(),
        ])
        .is_none()
    );
}

#[test]
fn opaque_f64_nan_global_read_folds_to_const_float() {
    super::register_foldable_const_lits(Vec::new());
    let path = ["core", "f64", "<Impl>", "NAN"];
    let mut opaque_init = init_fun(1, &path, serde_json::json!("Opaque"));
    opaque_init["item_meta"]["is_local"] = serde_json::json!(false);
    let artifact = const_artifact(
        "fixture",
        serde_json::json!([reader_fun(&["fixture", "read_nan"], 1), opaque_init]),
        serde_json::json!([
            null,
            named_const_global(1, &path, "", false, "NamedConst", 1)
        ]),
    );
    let graph = crate::test_support::lower_function(&artifact, "read_nan").expect("lower");
    let bits: Vec<u64> = graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter_map(|op| match op.kind {
            OpKind::ConstFloat(bits) => Some(bits),
            _ => None,
        })
        .collect();
    assert_eq!(bits, vec![f64::NAN.to_bits()]);
    assert_eq!(
        nullary_calls_ending(&graph, "NAN"),
        0,
        "the Opaque f64::NAN read must not remain a nullary call: {graph:?}"
    );
}

/// Charon records a function-local static as
/// `Ident [leaf, n]` under the enclosing function. The Global-place key
/// keeps `n` as `leaf#n` for `n > 0`, so two `OWNER` statics inside
/// `method_owner` are two keys.
#[test]
fn function_local_static_key_keeps_ident_disambiguator() {
    let owner = |n: u64| {
        static_key_segments(&[
            NameSeg::Ident {
                ident: ("pyre_interpreter".into(), 0),
            },
            NameSeg::Ident {
                ident: ("typedef".into(), 0),
            },
            NameSeg::Ident {
                ident: ("method_owner".into(), 0),
            },
            NameSeg::Ident {
                ident: ("OWNER".into(), n),
            },
        ])
    };
    assert_eq!(
        owner(0).join("::"),
        "pyre_interpreter::typedef::method_owner::OWNER"
    );
    assert_eq!(
        owner(1).join("::"),
        "pyre_interpreter::typedef::method_owner::OWNER#1"
    );
    assert_eq!(
        owner(56).join("::"),
        "pyre_interpreter::typedef::method_owner::OWNER#56"
    );
    assert_ne!(owner(0), owner(1));
    // Trait-impl Other segments still render as a label, matching
    // `name_path`, so existing `f64::<Impl>::NAN` keys keep matching.
    let impl_seg = NameSeg::Impl {
        trait_id: Some(1),
        skip_binder: None,
    };
    assert_eq!(
        static_key_segments(&[
            NameSeg::Ident {
                ident: ("core".into(), 0),
            },
            NameSeg::Ident {
                ident: ("f64".into(), 0),
            },
            impl_seg,
            NameSeg::Ident {
                ident: ("NAN".into(), 0),
            },
        ]),
        ["core", "f64", "<Impl>", "NAN"]
    );
    // `closure#N` has the spelling of `name_path`.
    assert_eq!(
        static_key_segments(&[NameSeg::Ident {
            ident: ("closure".into(), 3),
        }]),
        ["closure#3"]
    );
}

/// Two function-local statics that share a leaf bind distinct
/// `HostStaticAddrs` rows once the Ident disambiguator is part of
/// the key. Suffix matching is segment-exact, so `OWNER#1` does
/// not bind the un-numbered `OWNER` row.
#[test]
fn function_local_static_globals_resolve_through_disambiguated_keys() {
    super::register_foldable_const_lits(Vec::new());
    let owner = |n: u64| {
        [
            ("fixture", 0u64),
            ("typedef", 0),
            ("method_owner", 0),
            ("OWNER", n),
        ]
    };
    let artifact = const_artifact(
        "fixture",
        serde_json::json!([
            reader_fun_at(0, &["fixture", "read_owner_0"], 1),
            reader_fun_at(1, &["fixture", "read_owner_1"], 2),
        ]),
        serde_json::json!([
            null,
            static_global_with_idents(1, &owner(0)),
            static_global_with_idents(2, &owner(1)),
        ]),
    );
    let refs = [
        ("typedef::method_owner::OWNER", 0x1111i64),
        ("typedef::method_owner::OWNER#1", 0x2222i64),
    ];
    let addrs = crate::HostStaticAddrs {
        refs: &refs,
        ..Default::default()
    };
    let graph0 =
        crate::test_support::lower_function_with_static_addrs(&artifact, "read_owner_0", addrs)
            .expect("lower OWNER");
    let graph1 =
        crate::test_support::lower_function_with_static_addrs(&artifact, "read_owner_1", addrs)
            .expect("lower OWNER#1");
    let addrs0: Vec<i64> = graph0
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter_map(|op| match op.kind {
            OpKind::ConstRefAddr(addr) => Some(addr),
            _ => None,
        })
        .collect();
    let addrs1: Vec<i64> = graph1
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter_map(|op| match op.kind {
            OpKind::ConstRefAddr(addr) => Some(addr),
            _ => None,
        })
        .collect();
    assert_eq!(addrs0, vec![0x1111]);
    assert_eq!(addrs1, vec![0x2222]);
    assert_eq!(
        nullary_calls_ending(&graph0, "OWNER")
            + nullary_calls_ending(&graph1, "OWNER")
            + nullary_calls_ending(&graph1, "OWNER#1"),
        0,
        "disambiguated statics must not remain residual calls: {graph0:?} {graph1:?}"
    );
}

fn fnptrcell_type_decl(kind: serde_json::Value) -> serde_json::Value {
    serde_json::json!({
        "def_id": 0,
        "item_meta": item_meta_json(&["majit_gc", "hook_cell", "FnPtrCell"], "", true),
        "kind": kind
    })
}

fn fnptrcell_global_llbc(kind: serde_json::Value) -> majit_charon_reader::Llbc {
    let cell_ty = serde_json::json!({
        "Adt": {"id": 0, "generics": empty_generics()}
    });
    let funs = vec![serde_json::json!({
        "def_id": 0,
        "item_meta": item_meta_json(&["fixture", "read_cell"], "", true),
        "signature": {"is_unsafe": false, "inputs": [], "output": cell_ty},
        "body": {"Unstructured": {
            "span": span_json(),
            "locals": {"arg_count": 0, "locals": [
                {"index": 0, "name": null, "span": span_json(), "ty": cell_ty}
            ]},
            "body": [{
                "statements": [{
                    "span": span_json(),
                    "kind": {"Assign": [
                        {"kind": {"Local": 0}, "ty": cell_ty},
                        {"Use": [{"Read": {
                            "kind": {"Global": {"generics": empty_generics(), "id": 1}},
                            "ty": cell_ty
                        }}, "No"]}
                    ]}
                }],
                "kind": "Regular",
                "terminator": {"span": span_json(), "kind": "Return"}
            }]
        }}
    })];
    let globals = vec![
        serde_json::Value::Null,
        serde_json::json!({
            "def_id": 1,
            "item_meta": item_meta_json(&["fixture", "CELL"], "", true),
            "global_kind": "Static",
            "ty": cell_ty
        }),
    ];
    llbc_with_types_funs_globals("fixture", vec![fnptrcell_type_decl(kind)], funs, globals)
}

fn fnptrcell_refs() -> crate::HostStaticAddrs<'static> {
    crate::HostStaticAddrs {
        refs: &[("fixture::CELL", 0x1111)],
        ..Default::default()
    }
}

fn fnptrcell_identity() -> crate::HostStaticAddrs<'static> {
    crate::HostStaticAddrs {
        refs: &[("fixture::CELL", 0xA0)],
        ref_kinds: &[("fixture::CELL", crate::StaticRefKind::Identity)],
        ..Default::default()
    }
}

fn fnptrcell_memo() -> crate::HostStaticAddrs<'static> {
    crate::HostStaticAddrs {
        refs: &[("fixture::CELL", 0xA0)],
        ref_kinds: &[("fixture::CELL", crate::StaticRefKind::Identity)],
        memo: &[(
            "get",
            "fixture::CELL",
            &[crate::MemoArg::Str("utf-8")],
            0x1111,
            "c3:get|fixture::CELL(s5:utf-8)",
        )],
        ..Default::default()
    }
}

fn fnptrcell_memo_two_rows() -> crate::HostStaticAddrs<'static> {
    crate::HostStaticAddrs {
        refs: &[("fixture::CELL", 0xA0)],
        ref_kinds: &[("fixture::CELL", crate::StaticRefKind::Identity)],
        memo: &[
            (
                "get",
                "fixture::CELL",
                &[crate::MemoArg::Str("utf-8")],
                0x1111,
                "c3:get|fixture::CELL(s5:utf-8)",
            ),
            (
                "get",
                "fixture::CELL",
                &[crate::MemoArg::Str("latin-1")],
                0x2222,
                "c3:get|fixture::CELL(s7:latin-1)",
            ),
        ],
        ..Default::default()
    }
}

fn four_row_memo() -> crate::HostStaticAddrs<'static> {
    crate::HostStaticAddrs {
        refs: &[("fixture::A", 0xA0), ("fixture::B", 0xB0)],
        ref_kinds: &[
            ("fixture::A", crate::StaticRefKind::Identity),
            ("fixture::B", crate::StaticRefKind::Identity),
        ],
        memo: &[
            (
                "get",
                "fixture::A",
                &[crate::MemoArg::Str("x")],
                0x1111,
                "c3:get|fixture::A(s1:x)",
            ),
            (
                "get",
                "fixture::A",
                &[crate::MemoArg::Str("y")],
                0x2222,
                "c3:get|fixture::A(s1:y)",
            ),
            (
                "get",
                "fixture::B",
                &[crate::MemoArg::Str("x")],
                0x1111,
                "c3:get|fixture::B(s1:x)",
            ),
            (
                "get",
                "fixture::B",
                &[crate::MemoArg::Str("y")],
                0x3333,
                "c3:get|fixture::B(s1:y)",
            ),
        ],
        ..Default::default()
    }
}

fn two_callee_memo() -> crate::HostStaticAddrs<'static> {
    crate::HostStaticAddrs {
        refs: &[("fixture::CELL", 0xA0)],
        ref_kinds: &[("fixture::CELL", crate::StaticRefKind::Identity)],
        memo: &[
            (
                "get",
                "fixture::CELL",
                &[crate::MemoArg::Str("utf-8")],
                0x1111,
                "c3:get|fixture::CELL(s5:utf-8)",
            ),
            (
                "other",
                "fixture::CELL",
                &[crate::MemoArg::Str("utf-8")],
                0x4444,
                "c5:other|fixture::CELL(s5:utf-8)",
            ),
        ],
        ..Default::default()
    }
}

fn const_ref_addrs(graph: &crate::model::FunctionGraph) -> Vec<i64> {
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter_map(|op| match op.kind {
            OpKind::ConstRefAddr(addr) => Some(addr),
            _ => None,
        })
        .collect()
}

fn const_ref_addr_dest(graph: &crate::model::FunctionGraph) -> crate::flowspace::model::Variable {
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .find_map(|op| match op.kind {
            OpKind::ConstRefAddr(_) => op.result.clone(),
            _ => None,
        })
        .expect("ConstRefAddr dest")
}

fn call_paths_in(graph: &crate::model::FunctionGraph) -> Vec<Vec<String>> {
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter_map(|op| match &op.kind {
            OpKind::Call {
                target: crate::model::CallTarget::FunctionPath { segments, .. },
                ..
            } => Some(segments.clone()),
            _ => None,
        })
        .collect()
}

/// An Opaque Global with a `refs` row is the cell's address, not a
/// 0-arg Call to the static path.
fn check_opaque_global_emits_bare_const_ref_addr(name: &str, llbc: majit_charon_reader::Llbc) {
    super::register_foldable_const_lits(Vec::new());
    let graph = super::lower_function_with_static_addrs(&llbc, "read_cell", fnptrcell_refs())
        .unwrap_or_else(|err| panic!("{name} Global lowers: {err:?}"));
    assert_eq!(const_ref_addrs(&graph), vec![0x1111], "{name}");
    let cell = graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .find_map(|op| match op.kind {
            OpKind::ConstRefAddr(_) => op.result.clone(),
            _ => None,
        })
        .unwrap_or_else(|| panic!("{name}: ConstRefAddr dest"));
    assert_eq!(
        crate::model::FunctionGraph::concretetype_of(&cell),
        crate::model::ConcreteType::Signed,
        "{name}: llmemory.Address getkind is int"
    );
    assert!(
        matches!(
            cell.concretetype(),
            Some(crate::translator::rtyper::lltypesystem::lltype::LowLevelType::Address)
        ),
        "{name}: address is Address, got {:?}",
        cell.concretetype()
    );
    assert_eq!(
        nullary_calls_ending(&graph, "CELL"),
        0,
        "{name}: Global must not residualize: {graph:?}"
    );
    assert!(
        call_paths_in(&graph).iter().all(
            |segments| segments.last().map(String::as_str) != Some("__cast_instance_intrinsic")
        ),
        "{name}: Opaque Global must not wrap ConstRefAddr: {graph:?}"
    );
}

#[test]
fn opaque_global_emits_bare_const_ref_addr() {
    check_opaque_global_emits_bare_const_ref_addr(
        "FnPtrCell",
        fnptrcell_global_llbc(serde_json::json!("Opaque")),
    );
    check_opaque_global_emits_bare_const_ref_addr(
        "OnceLock<fn>",
        oncelock_fn_global_llbc(serde_json::json!("Opaque"), None),
    );
}

/// A Struct-kind `FnPtrCell` still emits a bare ConstRefAddr: the type
/// lane runs before `refs_static_struct_root` would wrap the address as
/// `SomeInstance(FnPtrCell)`.
#[test]
fn fnptrcell_struct_global_does_not_cast_instance() {
    super::register_foldable_const_lits(Vec::new());
    let kind = serde_json::json!({"Struct": [{
        "name": "ptr",
        "ty": {"RawPtr": [{"Tuple": []}, "Mut"]},
        "attr_info": null
    }]});
    let llbc = fnptrcell_global_llbc(kind);
    let graph = super::lower_function_with_static_addrs(&llbc, "read_cell", fnptrcell_refs())
        .expect("Struct FnPtrCell Global lowers");
    assert_eq!(const_ref_addrs(&graph), vec![0x1111]);
    assert!(
        call_paths_in(&graph).iter().all(
            |segments| segments.last().map(String::as_str) != Some("__cast_instance_intrinsic")
        ),
        "FnPtrCell must not wrap ConstRefAddr as an instance: {graph:?}"
    );
}

fn raw_flavor_struct_global_llbc() -> majit_charon_reader::Llbc {
    let cell_ty = serde_json::json!({
        "Adt": {"id": 0, "generics": empty_generics()}
    });
    let type_decl = serde_json::json!({
        "def_id": 0,
        "item_meta": item_meta_json(&["fixture", "RawFlavorStruct"], "", true),
        "kind": {"Struct": [{
            "name": "word",
            "ty": {"Scalar": {"Integer": {"Signed": "I64"}}},
            "attr_info": null
        }]}
    });
    let funs = vec![serde_json::json!({
        "def_id": 0,
        "item_meta": item_meta_json(&["fixture", "read_cell"], "", true),
        "signature": {"is_unsafe": false, "inputs": [], "output": cell_ty},
        "body": {"Unstructured": {
            "span": span_json(),
            "locals": {"arg_count": 0, "locals": [
                {"index": 0, "name": null, "span": span_json(), "ty": cell_ty}
            ]},
            "body": [{
                "statements": [{
                    "span": span_json(),
                    "kind": {"Assign": [
                        {"kind": {"Local": 0}, "ty": cell_ty},
                        {"Use": [{"Read": {
                            "kind": {"Global": {"generics": empty_generics(), "id": 1}},
                            "ty": cell_ty
                        }}, "No"]}
                    ]}
                }],
                "kind": "Regular",
                "terminator": {"span": span_json(), "kind": "Return"}
            }]
        }}
    })];
    let globals = vec![
        serde_json::Value::Null,
        serde_json::json!({
            "def_id": 1,
            "item_meta": item_meta_json(&["fixture", "CELL"], "", true),
            "global_kind": "Static",
            "ty": cell_ty
        }),
        serde_json::json!({
            "def_id": 2,
            "item_meta": item_meta_json(&["fixture", "_alloc_flavor_RawFlavorStruct"], "", true),
            "global_kind": "NamedConst",
            "value": {"Value": [1, [{"Str": "raw"}, {"Ref": [
                "Erased",
                {"Scalar": {"Integer": {"Unsigned": "U8"}}},
                "Shared"
            ]}]]}
        }),
    ];
    llbc_with_types_funs_globals("fixture", vec![type_decl], funs, globals)
}

/// A harvested `_alloc_flavor_ = "raw"` Struct Global emits an
/// Address-stamped ConstRefAddr then `__cast_instance_intrinsic` onto
/// the class root (`bookkeeper.immutablevalue`). `gil.py
/// GILThreadLocals.gil_ready` is this shape.
#[test]
fn raw_alloc_flavor_struct_global_casts_to_int_instance() {
    super::register_foldable_const_lits(Vec::new());
    let llbc = raw_flavor_struct_global_llbc();
    let harvested =
        crate::front::llbc_hints::harvest_alloc_flavor_raw_from_llbcs(std::slice::from_ref(&llbc));
    assert!(
        harvested.iter().any(|s| s.contains("RawFlavorStruct")),
        "harvested flavor set: {harvested:?}"
    );
    let graph = super::lower_function_with_static_addrs(&llbc, "read_cell", fnptrcell_refs())
        .expect("raw-flavor Struct Global lowers");
    assert_eq!(const_ref_addrs(&graph), vec![0x1111]);
    let cell = graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .find_map(|op| match op.kind {
            OpKind::ConstRefAddr(_) => op.result.clone(),
            _ => None,
        })
        .expect("ConstRefAddr dest");
    assert_eq!(
        crate::model::FunctionGraph::concretetype_of(&cell),
        crate::model::ConcreteType::Signed,
        "llmemory.Address getkind is int"
    );
    assert!(
        matches!(
            cell.concretetype(),
            Some(crate::translator::rtyper::lltypesystem::lltype::LowLevelType::Address)
        ),
        "raw-flavor static address is Address, got {:?}",
        cell.concretetype()
    );
    let casts: Vec<_> = graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter_map(|op| match &op.kind {
            OpKind::Call {
                target: crate::model::CallTarget::FunctionPath { segments, .. },
                result_ty,
                ..
            } if segments.last().map(String::as_str) == Some("__cast_instance_intrinsic") => {
                Some((
                    op.result
                        .as_ref()
                        .map(crate::model::FunctionGraph::concretetype_of),
                    result_ty.clone(),
                ))
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        casts,
        vec![(
            Some(crate::model::ConcreteType::Signed),
            crate::model::ValueType::Int
        )],
        "raw-flavor STRUCT wraps as an int-kinded instance: {graph:?}"
    );
}

fn fnptrcell_get_llbc() -> majit_charon_reader::Llbc {
    let cell = serde_json::json!({
        "Adt": {"id": 0, "generics": empty_generics()}
    });
    let cell_ref = serde_json::json!({"Ref": ["Erased", cell, "Shared"]});
    let option_fn = serde_json::json!({
        "Adt": {
            "id": 1,
            "generics": {
                "regions": [],
                "types": [unit_fn_ptr()],
                "const_generics": [],
                "trait_refs": []
            }
        }
    });
    let generics = empty_generics();
    let funs = vec![
        serde_json::json!({
            "def_id": 0,
            "item_meta": item_meta_json(&["fixture", "call_get"], "", true),
            "signature": {"is_unsafe": false, "inputs": [cell_ref], "output": option_fn},
            "body": {"Unstructured": {
                "span": span_json(),
                "locals": {"arg_count": 1, "locals": [
                    {"index": 0, "name": null, "span": span_json(), "ty": option_fn},
                    {"index": 1, "name": "cell", "span": span_json(), "ty": cell_ref}
                ]},
                "body": [
                    {"statements": [], "kind": "Regular", "terminator": {"span": span_json(), "kind": {"Call": {
                        "call": {
                            "func": {"Regular": {"kind": {"Fun": 1}, "generics": generics}},
                            "args": [{"Read": {"kind": {"Local": 1}, "ty": cell_ref}}]}, "dest": {"kind": {"Local": 0}, "ty": option_fn},
                        "target": 1,
                        "on_unwind": 2
                    }}}},
                    {"statements": [], "kind": "Regular", "terminator": {"span": span_json(), "kind": "Return"}},
                    {"statements": [], "kind": "Regular", "terminator": {"span": span_json(), "kind": "UnwindResume"}}
                ]
            }}
        }),
        serde_json::json!({
            "def_id": 1,
            "item_meta": item_meta_json(&["majit_gc", "hook_cell", "<Impl>", "get"], "", false),
            "signature": mir_json::signature(serde_json::json!([cell_ref]), &option_fn),
            "body": "Opaque",
        }),
    ];
    llbc_with_types(
        "fixture",
        vec![
            fnptrcell_type_decl(serde_json::json!("Opaque")),
            option_enum(1),
        ],
        funs,
    )
}

/// `FnPtrCell::get` is a signed word `raw_load` of `Ptr(FuncType)`
/// (`NicheIntNull::FnPtr`, `history.getkind` `'int'`).
#[test]
fn fnptrcell_get_lowers_to_signed_raw_load_of_func_ptr() {
    super::register_foldable_const_lits(Vec::new());
    let llbc = fnptrcell_get_llbc();
    let graph = super::lower_function(&llbc, "call_get").expect("FnPtrCell::get lowers");
    let loads: Vec<_> = graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter(|op| matches!(op.kind, OpKind::RawLoad { .. }))
        .collect();
    assert_eq!(loads.len(), 1, "exactly one RawLoad: {graph:?}");
    match &loads[0].kind {
        OpKind::RawLoad {
            item_ty,
            itemsize,
            is_item_signed,
            ..
        } => {
            assert_eq!(*item_ty, crate::model::ValueType::Int);
            assert_eq!(*itemsize, crate::layout::target_word_size());
            assert!(*is_item_signed, "fn-ptr load is signed kind 'i'");
        }
        other => panic!("expected RawLoad, got {other:?}"),
    }
    let dest = loads[0].result.as_ref().expect("RawLoad dest");
    match dest.concretetype() {
        Some(crate::translator::rtyper::lltypesystem::lltype::LowLevelType::Ptr(p))
            if matches!(
                p.TO,
                crate::translator::rtyper::lltypesystem::lltype::PtrTarget::Func(_)
            ) => {}
        other => panic!("load dest must be Ptr(FuncType), got {other:?}"),
    }
    assert_eq!(
        crate::model::FunctionGraph::concretetype_of(dest),
        crate::model::ConcreteType::Signed,
        "history.getkind of Ptr(FuncType) is int"
    );
    assert_eq!(
        nullary_calls_ending(&graph, "get"),
        0,
        "FnPtrCell::get must not residualize: {graph:?}"
    );
}

fn i64_fn_ptr() -> serde_json::Value {
    serde_json::json!({"FnPtr": {
        "skip_binder": mir_json::signature(
            serde_json::json!([]),
            serde_json::json!({"Scalar": {"Integer": {"Signed": "I64"}}}),
        ),
    }})
}

fn oncelock_fn_generics() -> serde_json::Value {
    serde_json::json!({
        "regions": [],
        "types": [i64_fn_ptr()],
        "const_generics": [],
        "trait_refs": []
    })
}

fn oncelock_fn_type_decl(
    kind: serde_json::Value,
    layout: Option<serde_json::Value>,
) -> serde_json::Value {
    let mut td = serde_json::json!({
        "def_id": 0,
        "item_meta": item_meta_json(&["std", "sync", "once_lock", "OnceLock"], "", false),
        "kind": kind
    });
    if let Some(layout) = layout {
        td["layout"] = layout;
    }
    td
}

fn oncelock_fn_adt() -> serde_json::Value {
    serde_json::json!({
        "Adt": {"id": 0, "generics": oncelock_fn_generics()}
    })
}

fn oncelock_fn_global_llbc(
    kind: serde_json::Value,
    layout: Option<serde_json::Value>,
) -> majit_charon_reader::Llbc {
    let cell_ty = oncelock_fn_adt();
    let funs = vec![serde_json::json!({
        "def_id": 0,
        "item_meta": item_meta_json(&["fixture", "read_cell"], "", true),
        "signature": {"is_unsafe": false, "inputs": [], "output": cell_ty},
        "body": {"Unstructured": {
            "span": span_json(),
            "locals": {"arg_count": 0, "locals": [
                {"index": 0, "name": null, "span": span_json(), "ty": cell_ty}
            ]},
            "body": [{
                "statements": [{
                    "span": span_json(),
                    "kind": {"Assign": [
                        {"kind": {"Local": 0}, "ty": cell_ty},
                        {"Use": [{"Read": {
                            "kind": {"Global": {"generics": empty_generics(), "id": 1}},
                            "ty": cell_ty
                        }}, "No"]}
                    ]}
                }],
                "kind": "Regular",
                "terminator": {"span": span_json(), "kind": "Return"}
            }]
        }}
    })];
    let globals = vec![
        serde_json::Value::Null,
        serde_json::json!({
            "def_id": 1,
            "item_meta": item_meta_json(&["fixture", "CELL"], "", true),
            "global_kind": "Static",
            "ty": cell_ty
        }),
    ];
    llbc_with_types_funs_globals(
        "fixture",
        vec![oncelock_fn_type_decl(kind, layout)],
        funs,
        globals,
    )
}

fn oncelock_fn_value_layout() -> serde_json::Value {
    serde_json::json!([{
        "key": "fixture-target",
        "value": {
            "size": 16,
            "align": 8,
            "variant_layouts": [{"field_offsets": [0, 8]}],
            "repr": {"transparent": false}
        }
    }])
}

fn oncelock_fn_struct_kind() -> serde_json::Value {
    serde_json::json!({"Struct": [
        {"name": "once", "ty": {"Scalar": {"Integer": {"Unsigned": "Usize"}}}, "attr_info": null},
        {"name": "value", "ty": i64_fn_ptr(), "attr_info": null}
    ]})
}

/// A refs-row `OnceLock<fn>` static stays `llmemory.Address`
/// (`oncelock_fn_static!`, `raw_load` of `Ptr(FuncType)`).
#[test]
fn oncelock_fn_static_stays_an_address() {
    super::register_foldable_const_lits(Vec::new());
    let llbc = oncelock_fn_global_llbc(serde_json::json!("Opaque"), None);
    let graph = super::lower_function_with_static_addrs(&llbc, "read_cell", fnptrcell_refs())
        .expect("OnceLock<fn> Global lowers");
    assert_eq!(const_ref_addrs(&graph), vec![0x1111]);
    let cell = const_ref_addr_dest(&graph);
    assert_eq!(
        crate::model::FunctionGraph::concretetype_of(&cell),
        crate::model::ConcreteType::Signed,
        "llmemory.Address getkind is int"
    );
    assert!(
        matches!(
            cell.concretetype(),
            Some(crate::translator::rtyper::lltypesystem::lltype::LowLevelType::Address)
        ),
        "OnceLock<fn> address is Address, got {:?}",
        cell.concretetype()
    );
}

/// A Struct-kind `OnceLock<fn>` still emits a bare ConstRefAddr: the type
/// lane runs before `refs_static_struct_root` would wrap the address as
/// `SomeInstance(OnceLock)`.
#[test]
fn oncelock_fn_struct_global_does_not_cast_instance() {
    super::register_foldable_const_lits(Vec::new());
    let llbc = oncelock_fn_global_llbc(oncelock_fn_struct_kind(), Some(oncelock_fn_value_layout()));
    let graph = super::lower_function_with_static_addrs(&llbc, "read_cell", fnptrcell_refs())
        .expect("Struct OnceLock<fn> Global lowers");
    assert_eq!(const_ref_addrs(&graph), vec![0x1111]);
    assert!(
        call_paths_in(&graph).iter().all(
            |segments| segments.last().map(String::as_str) != Some("__cast_instance_intrinsic")
        ),
        "OnceLock<fn> must not wrap ConstRefAddr as an instance: {graph:?}"
    );
}

fn usize_scalar() -> serde_json::Value {
    serde_json::json!({"Scalar": {"Integer": {"Unsigned": "Usize"}}})
}

fn oncelock_usize_global_llbc() -> majit_charon_reader::Llbc {
    let generics = serde_json::json!({
        "regions": [],
        "types": [usize_scalar()],
        "const_generics": [],
        "trait_refs": []
    });
    let cell_ty = serde_json::json!({"Adt": {"id": 0, "generics": generics}});
    let kind = serde_json::json!({"Struct": [
        {"name": "once", "ty": {"Tuple": []}, "attr_info": null},
        {"name": "value", "ty": usize_scalar(), "attr_info": null}
    ]});
    let funs = vec![serde_json::json!({
        "def_id": 0,
        "item_meta": item_meta_json(&["fixture", "read_cell"], "", true),
        "signature": {"is_unsafe": false, "inputs": [], "output": cell_ty},
        "body": {"Unstructured": {
            "span": span_json(),
            "locals": {"arg_count": 0, "locals": [
                {"index": 0, "name": null, "span": span_json(), "ty": cell_ty}
            ]},
            "body": [{
                "statements": [{
                    "span": span_json(),
                    "kind": {"Assign": [
                        {"kind": {"Local": 0}, "ty": cell_ty},
                        {"Use": [{"Read": {
                            "kind": {"Global": {"generics": empty_generics(), "id": 1}},
                            "ty": cell_ty
                        }}, "No"]}
                    ]}
                }],
                "kind": "Regular",
                "terminator": {"span": span_json(), "kind": "Return"}
            }]
        }}
    })];
    let globals = vec![
        serde_json::Value::Null,
        serde_json::json!({
            "def_id": 1,
            "item_meta": item_meta_json(&["fixture", "CELL"], "", true),
            "global_kind": immutable_static_kind(),
            "ty": cell_ty
        }),
    ];
    llbc_with_types_funs_globals(
        "fixture",
        vec![oncelock_fn_type_decl(
            kind,
            Some(oncelock_fn_value_layout()),
        )],
        funs,
        globals,
    )
}

/// A Struct `OnceLock<usize>` singleton Global's refs row is the
/// initialized Python object (`bookkeeper.immutablevalue`), not the
/// container. `refs_static_struct_root` must not wrap it as
/// `SomeInstance(OnceLock)` or `get_or_init` loses its ConstRefAddr
/// receiver.
#[test]
fn oncelock_usize_struct_global_does_not_cast_instance() {
    super::register_foldable_const_lits(Vec::new());
    let graph = super::lower_function_with_static_addrs(
        &oncelock_usize_global_llbc(),
        "read_cell",
        fnptrcell_refs(),
    )
    .expect("Struct OnceLock<usize> Global lowers");
    assert_eq!(const_ref_addrs(&graph), vec![0x1111]);
    assert!(
        call_paths_in(&graph).iter().all(|segments| {
            segments.last().map(String::as_str) != Some("__cast_instance_intrinsic")
        }),
        "OnceLock<usize> must not wrap ConstRefAddr as an instance: {graph:?}"
    );
}

/// A Struct `OnceLock<usize>` Global with no refs row is the immutable
/// static's sentinel address, not a residual `FunctionPath` of the
/// static (`bookkeeper.py immutablevalue`).
#[test]
fn oncelock_usize_struct_global_without_refs_does_not_cast_instance() {
    super::register_foldable_const_lits(Vec::new());
    let graph = super::lower_function(&oncelock_usize_global_llbc(), "read_cell")
        .expect("Struct OnceLock<usize> Global lowers without refs");
    assert!(
        !const_ref_addrs(&graph).is_empty(),
        "OnceLock Global without refs is ConstRefAddr: {graph:?}"
    );
    assert!(
        call_paths_in(&graph).iter().all(|segments| {
            segments.last().map(String::as_str) != Some("__cast_instance_intrinsic")
        }),
        "OnceLock<usize> without refs must not wrap ConstRefAddr: {graph:?}"
    );
}

/// A refs-row `OnceLock<usize>` singleton is the prebuilt GC object
/// (`baseobjspace.py fromcache` / `cache.py Cache.getorbuild`,
/// `rclass.py InstanceRepr.convert_const`). The ConstRefAddr is the
/// ordinary refs-row GCREF shape, not `llmemory.Address`.
#[test]
fn oncelock_usize_singleton_static_is_a_gc_reference_constant() {
    super::register_foldable_const_lits(Vec::new());
    let graph = super::lower_function_with_static_addrs(
        &oncelock_usize_global_llbc(),
        "read_cell",
        fnptrcell_refs(),
    )
    .expect("Struct OnceLock<usize> Global lowers");
    assert_eq!(const_ref_addrs(&graph), vec![0x1111]);
    let cell = const_ref_addr_dest(&graph);
    assert_eq!(
        crate::model::FunctionGraph::concretetype_of(&cell),
        crate::model::ConcreteType::Unknown,
        "non-fn refs-row ConstRefAddr is Unknown; adapter last arm is GCREF"
    );
    assert!(
        !matches!(
            cell.concretetype(),
            Some(crate::translator::rtyper::lltypesystem::lltype::LowLevelType::Address)
        ),
        "refs-row OnceLock<usize> must not be stamped Address, got {:?}",
        cell.concretetype()
    );
}

fn std_once_lock_unstructured_get_or_init(def_id: u64) -> serde_json::Value {
    serde_json::json!({
        "def_id": def_id,
        "item_meta": item_meta_json(
            &["std", "sync", "once_lock", "<Impl>", "get_or_init"],
            "",
            false
        ),
        "signature": mir_json::signature(serde_json::json!([]), serde_json::json!({"Tuple": []})),
        "body": mir_json::unstructured(
            span_json(),
            0,
            serde_json::json!([
                {"index": 0, "name": null, "span": span_json(), "ty": {"Tuple": []}}
            ]),
            serde_json::json!([mir_json::block(span_json(), serde_json::json!([]), "Return")]),
        ),
    })
}

fn oncelock_usize_harvested_std_global_llbc() -> majit_charon_reader::Llbc {
    let generics = serde_json::json!({
        "regions": [],
        "types": [usize_scalar()],
        "const_generics": [],
        "trait_refs": []
    });
    let cell_ty = serde_json::json!({"Adt": {"id": 0, "generics": generics}});
    let funs = vec![
        serde_json::json!({
            "def_id": 0,
            "item_meta": item_meta_json(&["fixture", "read_cell"], "", true),
            "signature": {"is_unsafe": false, "inputs": [], "output": cell_ty},
            "body": {"Unstructured": {
                "span": span_json(),
                "locals": {"arg_count": 0, "locals": [
                    {"index": 0, "name": null, "span": span_json(), "ty": cell_ty}
                ]},
                "body": [{
                    "statements": [{
                        "span": span_json(),
                        "kind": {"Assign": [
                            {"kind": {"Local": 0}, "ty": cell_ty},
                            {"Use": [{"Read": {
                                "kind": {"Global": {"generics": empty_generics(), "id": 1}},
                                "ty": cell_ty
                            }}, "No"]}
                        ]}
                    }],
                    "kind": "Regular",
                    "terminator": {"span": span_json(), "kind": "Return"}
                }]
            }}
        }),
        std_once_lock_unstructured_get_or_init(1),
    ];
    let globals = vec![
        serde_json::Value::Null,
        serde_json::json!({
            "def_id": 1,
            "item_meta": item_meta_json(&["fixture", "CELL"], "", true),
            "global_kind": "Static",
            "ty": cell_ty
        }),
    ];
    llbc_with_types_funs_globals(
        "fixture",
        vec![oncelock_fn_type_decl(
            serde_json::json!({"Struct": [
                {"name": "once", "ty": {"Tuple": []}, "attr_info": null},
                {"name": "value", "ty": usize_scalar(), "attr_info": null}
            ]}),
            Some(oncelock_fn_value_layout()),
        )],
        funs,
        globals,
    )
}

/// Harvested `std` FunDecl bodies make `OnceLock<usize>` a foreign
/// generic struct (`foreign_body_generic_struct`), so
/// `tyref_class_root_with` would wrap the refs address as
/// `SomeInstance(OnceLock)`. The OnceLock Global lane must emit the
/// bare `ConstRefAddr` first (`bookkeeper.py Bookkeeper.immutablevalue`).
#[test]
fn oncelock_usize_harvested_std_global_does_not_cast_instance() {
    super::register_foldable_const_lits(Vec::new());
    let llbc = oncelock_usize_harvested_std_global_llbc();
    assert!(
        llbc.has_body_under_crate_root("std"),
        "fixture must harvest a std unstructured body"
    );
    let graph = super::lower_function_with_static_addrs(&llbc, "read_cell", fnptrcell_refs())
        .expect("harvested-std OnceLock<usize> Global lowers");
    assert_eq!(const_ref_addrs(&graph), vec![0x1111]);
    assert!(
        call_paths_in(&graph).iter().all(|segments| {
            segments.last().map(String::as_str) != Some("__cast_instance_intrinsic")
        }),
        "harvested std OnceLock<usize> must not wrap ConstRefAddr: {graph:?}"
    );
}

fn oncelock_usize_get_or_init_llbc() -> majit_charon_reader::Llbc {
    let generics = serde_json::json!({
        "regions": [],
        "types": [usize_scalar()],
        "const_generics": [],
        "trait_refs": []
    });
    let cell_ty = serde_json::json!({"Adt": {"id": 0, "generics": generics}});
    let cell_ref = serde_json::json!({"Ref": ["Erased", cell_ty, "Shared"]});
    let usize_ref = serde_json::json!({"Ref": ["Erased", usize_scalar(), "Shared"]});
    let init_ty = unit_fn_ptr();
    let empty = empty_generics();
    let funs = vec![
        serde_json::json!({
            "def_id": 0,
            "item_meta": item_meta_json(&["fixture", "read_cell"], "", true),
            "signature": {"is_unsafe": false, "inputs": [init_ty], "output": usize_ref},
            "body": {"Unstructured": {
                "span": span_json(),
                "locals": {"arg_count": 1, "locals": [
                    {"index": 0, "name": null, "span": span_json(), "ty": usize_ref},
                    {"index": 1, "name": "init", "span": span_json(), "ty": init_ty},
                    {"index": 2, "name": "cell", "span": span_json(), "ty": cell_ty}
                ]},
                "body": [
                    {"statements": [{
                        "span": span_json(),
                        "kind": {"Assign": [
                            {"kind": {"Local": 2}, "ty": cell_ty},
                            {"Use": [{"Read": {
                                "kind": {"Global": {"generics": empty.clone(), "id": 1}},
                                "ty": cell_ty
                            }}, "No"]}
                        ]}
                    }],
                    "kind": "Regular",
                    "terminator": {"span": span_json(), "kind": {"Call": {
                        "call": {
                            "func": {"Regular": {"kind": {"Fun": 1}, "generics": empty}},
                            "args": [
                                {"Read": {"kind": {"Local": 2}, "ty": cell_ref}},
                                {"Read": {"kind": {"Local": 1}, "ty": init_ty}}
                            ]}, "dest": {"kind": {"Local": 0}, "ty": usize_ref},
                        "target": 1,
                        "on_unwind": 2
                    }}}},
                    {"statements": [], "kind": "Regular", "terminator": {"span": span_json(), "kind": "Return"}},
                    {"statements": [], "kind": "Regular", "terminator": {"span": span_json(), "kind": "UnwindResume"}}
                ]
            }}
        }),
        {
            let mut get_or_init = std_once_lock_unstructured_get_or_init(1);
            get_or_init["signature"] =
                mir_json::signature(serde_json::json!([cell_ref, init_ty]), &usize_ref);
            get_or_init
        },
    ];
    let globals = vec![
        serde_json::Value::Null,
        serde_json::json!({
            "def_id": 1,
            "item_meta": item_meta_json(&["fixture", "CELL"], "", true),
            "global_kind": immutable_static_kind(),
            "ty": cell_ty
        }),
    ];
    llbc_with_types_funs_globals(
        "fixture",
        vec![oncelock_fn_type_decl(
            serde_json::json!({"Struct": [
                {"name": "once", "ty": {"Tuple": []}, "attr_info": null},
                {"name": "value", "ty": usize_scalar(), "attr_info": null}
            ]}),
            Some(oncelock_fn_value_layout()),
        )],
        funs,
        globals,
    )
}

/// `ONCE.get_or_init(f)` on a refs-keyed `OnceLock<usize>` is
/// `Bookkeeper.immutablevalue` of the registered object
/// (`cache.py Cache.getorbuild`). The harvested-std wrap must not
/// hide the ConstRefAddr receiver from the fold.
#[test]
fn oncelock_usize_get_or_init_folds_to_prebuilt() {
    super::register_foldable_const_lits(Vec::new());
    let llbc = oncelock_usize_get_or_init_llbc();
    assert!(llbc.has_body_under_crate_root("std"));
    let graph = super::lower_function_with_static_addrs(&llbc, "read_cell", fnptrcell_refs())
        .expect("OnceLock<usize>::get_or_init lowers");
    assert_eq!(const_ref_addrs(&graph), vec![0x1111]);
    assert!(
        call_paths_in(&graph)
            .iter()
            .all(|segments| !segments.iter().any(|s| s == "get_or_init")),
        "get_or_init must fold to the refs row: {graph:?}"
    );
    assert!(
        call_paths_in(&graph).iter().all(|segments| {
            segments.last().map(String::as_str) != Some("__cast_instance_intrinsic")
        }),
        "get_or_init receiver must stay a bare ConstRefAddr: {graph:?}"
    );
}

fn oncelock_usize_adt() -> serde_json::Value {
    serde_json::json!({"Adt": {"id": 0, "generics": {
        "regions": [],
        "types": [usize_scalar()],
        "const_generics": [],
        "trait_refs": []
    }}})
}

fn holder_adt() -> serde_json::Value {
    serde_json::json!({"Adt": {"id": 1, "generics": empty_generics()}})
}

fn twofield_adt() -> serde_json::Value {
    serde_json::json!({"Adt": {"id": 2, "generics": empty_generics()}})
}

fn oncelock_newtype_types() -> Vec<serde_json::Value> {
    vec![
        oncelock_fn_type_decl(
            serde_json::json!({"Struct": [
                {"name": "once", "ty": {"Tuple": []}, "attr_info": null},
                {"name": "value", "ty": usize_scalar(), "attr_info": null}
            ]}),
            Some(oncelock_fn_value_layout()),
        ),
        serde_json::json!({
            "def_id": 1,
            "item_meta": item_meta_json(&["fixture", "Holder"], "", true),
            "kind": {"Struct": [
                {"name": "0", "ty": oncelock_usize_adt(), "attr_info": null}
            ]}
        }),
        serde_json::json!({
            "def_id": 2,
            "item_meta": item_meta_json(&["fixture", "TwoField"], "", true),
            "kind": {"Struct": [
                {"name": "lock", "ty": oncelock_usize_adt(), "attr_info": null},
                {"name": "extra", "ty": usize_scalar(), "attr_info": null}
            ]}
        }),
    ]
}

fn usize_ref_ty() -> serde_json::Value {
    serde_json::json!({"Ref": ["Erased", usize_scalar(), "Shared"]})
}

fn memo_twofield_ptr_ty() -> serde_json::Value {
    serde_json::json!({"RawPtr": [twofield_adt(), "Mut"]})
}

fn oncelock_newtype_memo_accessor_llbc() -> majit_charon_reader::Llbc {
    oncelock_newtype_memo_accessor_llbc_for(usize_ref_ty(), oncelock_newtype_types(), Some("utf-8"))
}

fn oncelock_newtype_memo_accessor_ptr_struct_llbc() -> majit_charon_reader::Llbc {
    oncelock_newtype_memo_accessor_llbc_for(
        memo_twofield_ptr_ty(),
        oncelock_newtype_types(),
        Some("utf-8"),
    )
}

fn oncelock_newtype_memo_accessor_param_llbc() -> majit_charon_reader::Llbc {
    oncelock_newtype_memo_accessor_llbc_for(usize_ref_ty(), oncelock_newtype_types(), None)
}

fn oncelock_newtype_memo_accessor_llbc_for(
    output: serde_json::Value,
    types: Vec<serde_json::Value>,
    const_key: Option<&str>,
) -> majit_charon_reader::Llbc {
    oncelock_newtype_memo_accessor_llbc_named(output, types, const_key, "CELL", "get")
}

fn oncelock_newtype_memo_accessor_llbc_named(
    output: serde_json::Value,
    types: Vec<serde_json::Value>,
    const_key: Option<&str>,
    static_leaf: &str,
    callee_leaf: &str,
) -> majit_charon_reader::Llbc {
    let cell_ty = holder_adt();
    let cell_ref = serde_json::json!({"Ref": ["Erased", cell_ty, "Shared"]});
    let key_ty = str_ref_ty();
    let empty = empty_generics();
    let (arg_count, locals, key_operand, read_inputs) = if let Some(text) = const_key {
        (
            0u64,
            serde_json::json!([
                {"index": 0, "name": null, "span": span_json(), "ty": output},
                {"index": 1, "name": "cell", "span": span_json(), "ty": cell_ty}
            ]),
            serde_json::json!({"Const": [{"Str": text}, key_ty]}),
            serde_json::json!([]),
        )
    } else {
        (
            1u64,
            serde_json::json!([
                {"index": 0, "name": null, "span": span_json(), "ty": output},
                {"index": 1, "name": "key", "span": span_json(), "ty": key_ty},
                {"index": 2, "name": "cell", "span": span_json(), "ty": cell_ty}
            ]),
            serde_json::json!({"Read": {"kind": {"Local": 1}, "ty": key_ty}}),
            serde_json::json!([key_ty]),
        )
    };
    let cell_local = if const_key.is_some() { 1u64 } else { 2u64 };
    let memo_marker = format!("_annspecialcase_memo_{callee_leaf}");
    let funs = vec![
        serde_json::json!({
            "def_id": 0,
            "item_meta": item_meta_json(&["fixture", "read_cell"], "", true),
            "signature": {"is_unsafe": false, "inputs": read_inputs, "output": output},
            "body": {"Unstructured": {
                "span": span_json(),
                "locals": {"arg_count": arg_count, "locals": locals},
                "body": [
                    {"statements": [{
                        "span": span_json(),
                        "kind": {"Assign": [
                            {"kind": {"Local": cell_local}, "ty": cell_ty},
                            {"Use": [{"Read": {
                                "kind": {"Global": {"generics": empty.clone(), "id": 1}},
                                "ty": cell_ty
                            }}, "No"]}
                        ]}
                    }],
                    "kind": "Regular",
                    "terminator": {"span": span_json(), "kind": {"Call": {
                        "call": {
                            "func": {"Regular": {"kind": {"Fun": 1}, "generics": empty}},
                            "args": [
                                {"Read": {"kind": {"Local": cell_local}, "ty": cell_ref}},
                                key_operand
                            ]}, "dest": {"kind": {"Local": 0}, "ty": output},
                        "target": 1,
                        "on_unwind": 2
                    }}}},
                    {"statements": [], "kind": "Regular", "terminator": {"span": span_json(), "kind": "Return"}},
                    {"statements": [], "kind": "Regular", "terminator": {"span": span_json(), "kind": "UnwindResume"}}
                ]
            }}
        }),
        serde_json::json!({
            "def_id": 1,
            "item_meta": item_meta_json(&["fixture", callee_leaf], "", true),
            "signature": mir_json::signature(serde_json::json!([cell_ref, key_ty]), &output),
            "body": "Opaque",
        }),
    ];
    let globals = vec![
        serde_json::Value::Null,
        serde_json::json!({
            "def_id": 1,
            "item_meta": item_meta_json(&["fixture", static_leaf], "", true),
            "global_kind": "Static",
            "ty": cell_ty
        }),
        serde_json::json!({
            "def_id": 2,
            "item_meta": item_meta_json(&["fixture", memo_marker.as_str()], "", true),
            "global_kind": "NamedConst",
            "ty": {"Tuple": []}
        }),
    ];
    llbc_with_types_funs_globals("fixture", types, funs, globals)
}

fn oncelock_twofield_global_llbc() -> majit_charon_reader::Llbc {
    let cell_ty = twofield_adt();
    let funs = vec![serde_json::json!({
        "def_id": 0,
        "item_meta": item_meta_json(&["fixture", "read_cell"], "", true),
        "signature": {"is_unsafe": false, "inputs": [], "output": cell_ty},
        "body": {"Unstructured": {
            "span": span_json(),
            "locals": {"arg_count": 0, "locals": [
                {"index": 0, "name": null, "span": span_json(), "ty": cell_ty}
            ]},
            "body": [{
                "statements": [{
                    "span": span_json(),
                    "kind": {"Assign": [
                        {"kind": {"Local": 0}, "ty": cell_ty},
                        {"Use": [{"Read": {
                            "kind": {"Global": {"generics": empty_generics(), "id": 1}},
                            "ty": cell_ty
                        }}, "No"]}
                    ]}
                }],
                "kind": "Regular",
                "terminator": {"span": span_json(), "kind": "Return"}
            }]
        }}
    })];
    let globals = vec![
        serde_json::Value::Null,
        serde_json::json!({
            "def_id": 1,
            "item_meta": item_meta_json(&["fixture", "CELL"], "", true),
            "global_kind": "Static",
            "ty": cell_ty
        }),
    ];
    llbc_with_types_funs_globals("fixture", oncelock_newtype_types(), funs, globals)
}

/// A MemoTable-registered one-field newtype over `OnceLock<usize>` read
/// through a `specialize:memo` accessor is the registered payload
/// (`objectmodel.py specialize.memo`, `specialize.py` `memo`).
#[test]
fn oncelock_newtype_memo_accessor_folds_to_prebuilt() {
    super::register_foldable_const_lits(Vec::new());
    let llbc = oncelock_newtype_memo_accessor_llbc();
    let hints = crate::front::llbc_hints::harvest_hints_from_llbcs(std::slice::from_ref(&llbc));
    assert!(
        hints
            .get("get")
            .is_some_and(|hs| hs.iter().any(|h| h == "specialize:memo")),
        "memo marker must harvest onto get: {hints:?}"
    );
    let locals = llbc
        .local_fn("read_cell")
        .and_then(|fd| fd.unstructured_locals())
        .expect("read_cell locals");
    let cell_ty = &locals.locals.last().expect("cell local").ty;
    assert!(
        super::super::lltype::tyref_is_oncelock_newtype(cell_ty, &llbc),
        "Holder is a one-field OnceLock newtype"
    );
    assert!(
        !super::super::lltype::tyref_is_oncelock(cell_ty, &llbc),
        "Holder itself is not OnceLock"
    );
    let graph = super::lower_function_with_static_addrs(&llbc, "read_cell", fnptrcell_memo())
        .expect("newtype memo accessor lowers");
    // Identity ConstRefAddr(0xA0) is dead after the fold
    // (`transform_dead_op_vars`); the live constant is the payload.
    assert_eq!(const_ref_addrs(&graph), vec![0x1111]);
    assert!(
        call_paths_in(&graph)
            .iter()
            .all(|segments| !segments.iter().any(|s| s == "get")),
        "memo accessor must fold to the MemoTable row: {graph:?}"
    );
    assert!(
        call_paths_in(&graph).iter().all(|segments| {
            segments.last().map(String::as_str) != Some("__cast_instance_intrinsic")
        }),
        "newtype payload must stay a bare ConstRefAddr: {graph:?}"
    );
    assert_eq!(
        nullary_calls_ending(&graph, "CELL"),
        0,
        "newtype Global must not residualize as FunctionPath: {graph:?}"
    );
}

/// A memo accessor declared to return `*mut STRUCT` is
/// `Bookkeeper.immutablevalue` of that class: dest is
/// `__cast_instance_intrinsic[<root>]` of the MemoTable `ConstRefAddr`.
#[test]
fn oncelock_newtype_memo_accessor_ptr_struct_folds_to_cast_instance() {
    super::register_foldable_const_lits(Vec::new());
    let llbc = oncelock_newtype_memo_accessor_ptr_struct_llbc();
    let hints = crate::front::llbc_hints::harvest_hints_from_llbcs(std::slice::from_ref(&llbc));
    assert!(
        hints
            .get("get")
            .is_some_and(|hs| hs.iter().any(|h| h == "specialize:memo")),
        "memo marker must harvest onto get: {hints:?}"
    );
    let get = llbc.local_fn("get").expect("get FunDecl");
    assert_eq!(
        super::super::lltype::tyref_class_root_with(
            &get.signature.output,
            &llbc,
            super::super::lltype::no_tombstoned_leaves(),
        )
        .as_deref(),
        Some("TwoField"),
        "declared output *mut TwoField has class root TwoField"
    );
    let graph = super::lower_function_with_static_addrs(&llbc, "read_cell", fnptrcell_memo())
        .expect("newtype memo *mut STRUCT accessor lowers");
    assert_eq!(const_ref_addrs(&graph), vec![0x1111]);
    assert!(
        call_paths_in(&graph)
            .iter()
            .all(|segments| !segments.iter().any(|s| s == "get")),
        "memo accessor must fold to the MemoTable row: {graph:?}"
    );
    assert_eq!(
        cast_instance_roots(&graph),
        vec!["TwoField".to_string()],
        "declared *mut TwoField dest is __cast_instance_intrinsic[TwoField]: {graph:?}"
    );
    let addr = graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .find_map(|op| match op.kind {
            OpKind::ConstRefAddr(0x1111) => op.result.clone(),
            _ => None,
        })
        .expect("MemoTable result ConstRefAddr");
    let (cast_dest, operand) = graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .find_map(|op| {
            if crate::model::cast_instance_root(&op.kind) != Some("TwoField") {
                return None;
            }
            let OpKind::Call { args, .. } = &op.kind else {
                return None;
            };
            Some((
                op.result.clone().expect("cast dest"),
                args.first()?.as_variable()?.clone(),
            ))
        })
        .expect("TwoField wrap of ConstRefAddr");
    assert_eq!(
        operand, addr,
        "cast operand is the MemoTable ConstRefAddr: {graph:?}"
    );
    let returned = graph
        .blocks
        .iter()
        .flat_map(|block| &block.exits)
        .filter(|link| link.target == graph.returnblock)
        .flat_map(|link| &link.args)
        .filter_map(|arg| arg.as_variable())
        .any(|v| *v == cast_dest);
    assert!(
        returned,
        "function dest is the TwoField wrap of ConstRefAddr: {graph:?}"
    );
    assert_eq!(
        nullary_calls_ending(&graph, "CELL"),
        0,
        "newtype Global must not residualize as FunctionPath: {graph:?}"
    );
}

/// A non-constant memo key is `specialize.py` `all_values`: the subject
/// fails rather than residualizing or lifting the accessor.
#[test]
fn oncelock_newtype_memo_accessor_nonconst_key_is_annotator_error() {
    super::register_foldable_const_lits(Vec::new());
    let err = super::lower_function_with_static_addrs(
        &oncelock_newtype_memo_accessor_param_llbc(),
        "read_cell",
        fnptrcell_memo(),
    )
    .expect_err("non-constant memo key must fail lowering");
    let super::LowerError::Unsupported(msg) = err else {
        panic!("expected Unsupported annotator error, got {err:?}");
    };
    assert!(
        msg.contains("memo call: argument must be a class or a frozen PBC, got"),
        "all_values message: {msg}"
    );
    assert!(
        msg.contains("at bb"),
        "all_values message names the block: {msg}"
    );
    assert!(
        !msg.contains("::get") && !msg.to_lowercase().contains("lift"),
        "must not lift the accessor body: {msg}"
    );
}

/// Two MemoTable rows for one receiver fold each call to that row's result.
#[test]
fn two_memo_rows_same_receiver_fold_to_own_result_addrs() {
    super::register_foldable_const_lits(Vec::new());
    let addrs = fnptrcell_memo_two_rows();
    let graph_utf8 = super::lower_function_with_static_addrs(
        &oncelock_newtype_memo_accessor_llbc(),
        "read_cell",
        addrs,
    )
    .expect("utf-8 memo row lowers");
    assert_eq!(const_ref_addrs(&graph_utf8), vec![0x1111]);
    assert!(
        call_paths_in(&graph_utf8)
            .iter()
            .all(|segments| !segments.iter().any(|s| s == "get")),
        "utf-8 memo accessor must fold: {graph_utf8:?}"
    );
    let llbc_latin = oncelock_newtype_memo_accessor_llbc_for(
        usize_ref_ty(),
        oncelock_newtype_types(),
        Some("latin-1"),
    );
    let graph_latin = super::lower_function_with_static_addrs(&llbc_latin, "read_cell", addrs)
        .expect("latin-1 memo row lowers");
    assert!(
        const_ref_addrs(&graph_latin).contains(&0x2222),
        "latin-1 memo accessor must fold to its own result: {graph_latin:?}"
    );
    assert!(
        call_paths_in(&graph_latin)
            .iter()
            .all(|segments| !segments.iter().any(|s| s == "get")),
        "latin-1 memo accessor must fold: {graph_latin:?}"
    );
}

/// A constant key that is not in the MemoTable is an annotator error.
#[test]
fn oncelock_newtype_memo_accessor_unknown_key_is_memotable_miss() {
    super::register_foldable_const_lits(Vec::new());
    let llbc = oncelock_newtype_memo_accessor_llbc_for(
        usize_ref_ty(),
        oncelock_newtype_types(),
        Some("latin-1"),
    );
    let err = super::lower_function_with_static_addrs(&llbc, "read_cell", fnptrcell_memo())
        .expect_err("unknown memo key must fail lowering");
    let super::LowerError::Unsupported(msg) = err else {
        panic!("expected Unsupported annotator error, got {err:?}");
    };
    assert!(
        msg.contains("memo call: no MemoTable entry for"),
        "MemoTable miss message: {msg}"
    );
    assert!(
        msg.contains("fixture::CELL") && msg.contains("latin-1"),
        "miss names the receiver and args: {msg}"
    );
    assert!(
        msg.contains("at bb"),
        "MemoTable miss names the block: {msg}"
    );
}

/// A refs-row receiver of a `specialize:memo` callee with no MemoTable
/// row is an annotator error (`specialize.py` `memo`).
#[test]
fn oncelock_newtype_memo_accessor_refs_row_without_memo_row_is_memotable_miss() {
    super::register_foldable_const_lits(Vec::new());
    let err = super::lower_function_with_static_addrs(
        &oncelock_newtype_memo_accessor_llbc(),
        "read_cell",
        fnptrcell_identity(),
    )
    .expect_err("Identity-row memo callee with no MemoTable row must fail lowering");
    let super::LowerError::Unsupported(msg) = err else {
        panic!("expected Unsupported annotator error, got {err:?}");
    };
    assert!(
        msg.contains("memo call: no MemoTable entry for"),
        "MemoTable miss message: {msg}"
    );
    assert!(
        msg.contains("fixture::CELL") && msg.contains("utf-8"),
        "miss names the receiver and args: {msg}"
    );
    assert!(
        msg.contains("at bb"),
        "MemoTable miss names the block: {msg}"
    );
    assert!(
        !msg.contains("::get") && !msg.to_lowercase().contains("lift"),
        "must not lift the accessor body: {msg}"
    );
}

/// Codex four-row case: A("x")→P, A("y")→Q, B("x")→P, B("y")→R.
/// B("y") folds to R and A("y") to Q (receiver identity, not result).
#[test]
fn four_memo_rows_shared_result_keeps_receiver_identity() {
    super::register_foldable_const_lits(Vec::new());
    let addrs = four_row_memo();
    let graph_ay = super::lower_function_with_static_addrs(
        &oncelock_newtype_memo_accessor_llbc_named(
            usize_ref_ty(),
            oncelock_newtype_types(),
            Some("y"),
            "A",
            "get",
        ),
        "read_cell",
        addrs,
    )
    .expect("A(\"y\") lowers");
    assert!(
        const_ref_addrs(&graph_ay).contains(&0x2222),
        "A(\"y\") folds to Q: {graph_ay:?}"
    );
    assert!(
        !const_ref_addrs(&graph_ay).contains(&0x3333),
        "A(\"y\") must not fold to R: {graph_ay:?}"
    );
    let graph_by = super::lower_function_with_static_addrs(
        &oncelock_newtype_memo_accessor_llbc_named(
            usize_ref_ty(),
            oncelock_newtype_types(),
            Some("y"),
            "B",
            "get",
        ),
        "read_cell",
        addrs,
    )
    .expect("B(\"y\") lowers");
    assert!(
        const_ref_addrs(&graph_by).contains(&0x3333),
        "B(\"y\") folds to R: {graph_by:?}"
    );
    assert!(
        !const_ref_addrs(&graph_by).contains(&0x2222),
        "B(\"y\") must not fold to Q: {graph_by:?}"
    );
}

/// Two memo callees on one receiver with equal args fold to their own results.
#[test]
fn two_memo_callees_same_receiver_and_args_fold_to_own_results() {
    super::register_foldable_const_lits(Vec::new());
    let addrs = two_callee_memo();
    let graph_get = super::lower_function_with_static_addrs(
        &oncelock_newtype_memo_accessor_llbc_named(
            usize_ref_ty(),
            oncelock_newtype_types(),
            Some("utf-8"),
            "CELL",
            "get",
        ),
        "read_cell",
        addrs,
    )
    .expect("get lowers");
    assert!(
        const_ref_addrs(&graph_get).contains(&0x1111),
        "get folds to its result: {graph_get:?}"
    );
    assert!(
        call_paths_in(&graph_get)
            .iter()
            .all(|segments| !segments.iter().any(|s| s == "get")),
        "get must fold: {graph_get:?}"
    );
    let graph_other = super::lower_function_with_static_addrs(
        &oncelock_newtype_memo_accessor_llbc_named(
            usize_ref_ty(),
            oncelock_newtype_types(),
            Some("utf-8"),
            "CELL",
            "other",
        ),
        "read_cell",
        addrs,
    )
    .expect("other lowers");
    assert!(
        const_ref_addrs(&graph_other).contains(&0x4444),
        "other folds to its result: {graph_other:?}"
    );
    assert!(
        call_paths_in(&graph_other)
            .iter()
            .all(|segments| !segments.iter().any(|s| s == "other")),
        "other must fold: {graph_other:?}"
    );
}

/// An Identity refs row is never a `get_or_init` payload alias.
#[test]
fn identity_refs_row_is_not_a_get_or_init_payload() {
    super::register_foldable_const_lits(Vec::new());
    let llbc = oncelock_usize_get_or_init_llbc();
    let graph = super::lower_function_with_static_addrs(&llbc, "read_cell", fnptrcell_identity())
        .expect("Identity OnceLock still lowers");
    assert!(
        const_ref_addrs(&graph).contains(&0xA0),
        "Identity row is the cell address: {graph:?}"
    );
    assert!(
        call_paths_in(&graph)
            .iter()
            .any(|segments| segments.iter().any(|s| s == "get_or_init")),
        "get_or_init must not fold an Identity row: {graph:?}"
    );
}

/// An Identity raw static used outside a fold is the raw-allocation
/// Address / int-kinded instance, never a GCREF ConstRefAddr.
#[test]
fn identity_raw_static_keeps_address_flavor() {
    super::register_foldable_const_lits(Vec::new());
    let llbc = raw_flavor_struct_global_llbc();
    let harvested =
        crate::front::llbc_hints::harvest_alloc_flavor_raw_from_llbcs(std::slice::from_ref(&llbc));
    assert!(
        harvested.iter().any(|s| s.contains("RawFlavorStruct")),
        "harvested flavor set: {harvested:?}"
    );
    let graph = super::lower_function_with_static_addrs(&llbc, "read_cell", fnptrcell_identity())
        .expect("Identity raw-flavor Struct Global lowers");
    assert_eq!(const_ref_addrs(&graph), vec![0xA0]);
    let cell = const_ref_addr_dest(&graph);
    assert_eq!(
        crate::model::FunctionGraph::concretetype_of(&cell),
        crate::model::ConcreteType::Signed,
        "Identity raw static address is int-kinded, got {:?}",
        crate::model::FunctionGraph::concretetype_of(&cell)
    );
    assert!(
        matches!(
            cell.concretetype(),
            Some(crate::translator::rtyper::lltypesystem::lltype::LowLevelType::Address)
        ),
        "Identity raw static is Address, not GCREF, got {:?}",
        cell.concretetype()
    );
    let casts: Vec<_> = graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter_map(|op| match &op.kind {
            OpKind::Call {
                target: crate::model::CallTarget::FunctionPath { segments, .. },
                result_ty,
                ..
            } if segments.last().map(String::as_str) == Some("__cast_instance_intrinsic") => {
                Some((
                    op.result
                        .as_ref()
                        .map(crate::model::FunctionGraph::concretetype_of),
                    result_ty.clone(),
                ))
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        casts,
        vec![(
            Some(crate::model::ConcreteType::Signed),
            crate::model::ValueType::Int
        )],
        "Identity raw STRUCT wraps as an int-kinded instance: {graph:?}"
    );
}

/// An Identity GC prebuilt used outside a fold keeps its instance class.
#[test]
fn identity_gc_prebuilt_keeps_instance_class() {
    super::register_foldable_const_lits(Vec::new());
    let llbc = oncelock_twofield_global_llbc();
    let graph = super::lower_function_with_static_addrs(&llbc, "read_cell", fnptrcell_identity())
        .expect("Identity two-field Global lowers");
    assert_eq!(const_ref_addrs(&graph), vec![0xA0]);
    let cell = const_ref_addr_dest(&graph);
    assert!(
        !matches!(
            cell.concretetype(),
            Some(crate::translator::rtyper::lltypesystem::lltype::LowLevelType::Address)
        ),
        "Identity GC prebuilt is not Address, got {:?}",
        cell.concretetype()
    );
    assert_eq!(
        cast_instance_roots(&graph),
        vec!["TwoField".to_string()],
        "Identity GC prebuilt keeps its instance wrap: {graph:?}"
    );
}

fn i64_scalar() -> serde_json::Value {
    serde_json::json!({"Scalar": {"Integer": {"Signed": "I64"}}})
}

fn bool_scalar() -> serde_json::Value {
    serde_json::json!({"Scalar": "Bool"})
}

fn oncelock_newtype_memo_accessor_llbc_typed_key(
    key_ty: serde_json::Value,
    key_operand: serde_json::Value,
) -> majit_charon_reader::Llbc {
    let output = usize_ref_ty();
    let types = oncelock_newtype_types();
    let cell_ty = holder_adt();
    let cell_ref = serde_json::json!({"Ref": ["Erased", cell_ty, "Shared"]});
    let empty = empty_generics();
    let funs = vec![
        serde_json::json!({
            "def_id": 0,
            "item_meta": item_meta_json(&["fixture", "read_cell"], "", true),
            "signature": {"is_unsafe": false, "inputs": [], "output": output},
            "body": {"Unstructured": {
                "span": span_json(),
                "locals": {"arg_count": 0, "locals": [
                    {"index": 0, "name": null, "span": span_json(), "ty": output},
                    {"index": 1, "name": "cell", "span": span_json(), "ty": cell_ty}
                ]},
                "body": [
                    {"statements": [{
                        "span": span_json(),
                        "kind": {"Assign": [
                            {"kind": {"Local": 1}, "ty": cell_ty},
                            {"Use": [{"Read": {
                                "kind": {"Global": {"generics": empty.clone(), "id": 1}},
                                "ty": cell_ty
                            }}, "No"]}
                        ]}
                    }],
                    "kind": "Regular",
                    "terminator": {"span": span_json(), "kind": {"Call": {
                        "call": {
                            "func": {"Regular": {"kind": {"Fun": 1}, "generics": empty}},
                            "args": [
                                {"Read": {"kind": {"Local": 1}, "ty": cell_ref}},
                                key_operand
                            ]}, "dest": {"kind": {"Local": 0}, "ty": output},
                        "target": 1,
                        "on_unwind": 2
                    }}}},
                    {"statements": [], "kind": "Regular", "terminator": {"span": span_json(), "kind": "Return"}},
                    {"statements": [], "kind": "Regular", "terminator": {"span": span_json(), "kind": "UnwindResume"}}
                ]
            }}
        }),
        serde_json::json!({
            "def_id": 1,
            "item_meta": item_meta_json(&["fixture", "get"], "", true),
            "signature": mir_json::signature(serde_json::json!([cell_ref, key_ty]), &output),
            "body": "Opaque",
        }),
    ];
    let globals = vec![
        serde_json::Value::Null,
        serde_json::json!({
            "def_id": 1,
            "item_meta": item_meta_json(&["fixture", "CELL"], "", true),
            "global_kind": "Static",
            "ty": cell_ty
        }),
        serde_json::json!({
            "def_id": 2,
            "item_meta": item_meta_json(&["fixture", "_annspecialcase_memo_get"], "", true),
            "global_kind": "NamedConst",
            "ty": {"Tuple": []}
        }),
    ];
    llbc_with_types_funs_globals("fixture", types, funs, globals)
}

fn int_bool_memo() -> crate::HostStaticAddrs<'static> {
    crate::HostStaticAddrs {
        refs: &[("fixture::CELL", 0xA0)],
        ref_kinds: &[("fixture::CELL", crate::StaticRefKind::Identity)],
        memo: &[
            (
                "get",
                "fixture::CELL",
                &[crate::MemoArg::Int(1)],
                0x5555,
                "c3:get|fixture::CELL(i1)",
            ),
            (
                "get",
                "fixture::CELL",
                &[crate::MemoArg::Bool(true)],
                0x6666,
                "c3:get|fixture::CELL(b1)",
            ),
        ],
        ..Default::default()
    }
}

/// Constant int and bool memo keys fold to their own rows.
#[test]
fn memo_int_and_bool_keys_fold_to_own_results() {
    super::register_foldable_const_lits(Vec::new());
    let addrs = int_bool_memo();
    let int_ty = i64_scalar();
    let graph_int = super::lower_function_with_static_addrs(
        &oncelock_newtype_memo_accessor_llbc_typed_key(
            int_ty.clone(),
            serde_json::json!({"Const": [{"Integer": {"Signed": ["I64", "1"]}}, int_ty]}),
        ),
        "read_cell",
        addrs,
    )
    .expect("int key lowers");
    assert!(
        const_ref_addrs(&graph_int).contains(&0x5555),
        "Int(1) folds to its result: {graph_int:?}"
    );
    let bool_ty = bool_scalar();
    let graph_bool = super::lower_function_with_static_addrs(
        &oncelock_newtype_memo_accessor_llbc_typed_key(
            bool_ty.clone(),
            serde_json::json!({"Const": [{"Bool": true}, bool_ty]}),
        ),
        "read_cell",
        addrs,
    )
    .expect("bool key lowers");
    assert!(
        const_ref_addrs(&graph_bool).contains(&0x6666),
        "Bool(true) folds to its result: {graph_bool:?}"
    );
}

fn u64_scalar() -> serde_json::Value {
    serde_json::json!({"Scalar": {"Integer": {"Unsigned": "U64"}}})
}

fn wide_int_memo() -> crate::HostStaticAddrs<'static> {
    crate::HostStaticAddrs {
        refs: &[("fixture::CELL", 0xA0)],
        ref_kinds: &[("fixture::CELL", crate::StaticRefKind::Identity)],
        memo: &[
            (
                "get",
                "fixture::CELL",
                &[crate::MemoArg::Int(u64::MAX as i128)],
                0x7777,
                "c3:get|fixture::CELL(i18446744073709551615)",
            ),
            (
                "get",
                "fixture::CELL",
                &[crate::MemoArg::Int(-1)],
                0x8888,
                "c3:get|fixture::CELL(i-1)",
            ),
        ],
        ..Default::default()
    }
}

/// `u64::MAX` and `-1` are different memo keys: they do not wrap onto
/// each other, and each folds to its own row.
#[test]
fn memo_u64_max_and_minus_one_are_different_keys() {
    super::register_foldable_const_lits(Vec::new());
    let addrs = wide_int_memo();
    let umax_ty = u64_scalar();
    let graph_umax = super::lower_function_with_static_addrs(
        &oncelock_newtype_memo_accessor_llbc_typed_key(
            umax_ty.clone(),
            serde_json::json!({
                "Const": [
                    {"Integer": {"Unsigned": ["U64", "18446744073709551615"]}},
                    umax_ty
                ]
            }),
        ),
        "read_cell",
        addrs,
    )
    .expect("u64::MAX key lowers");
    assert!(
        const_ref_addrs(&graph_umax).contains(&0x7777),
        "u64::MAX folds to its own row: {graph_umax:?}"
    );
    assert!(
        !const_ref_addrs(&graph_umax).contains(&0x8888),
        "u64::MAX must not select the -1 row: {graph_umax:?}"
    );
    let neg_ty = i64_scalar();
    let graph_neg = super::lower_function_with_static_addrs(
        &oncelock_newtype_memo_accessor_llbc_typed_key(
            neg_ty.clone(),
            serde_json::json!({"Const": [{"Integer": {"Signed": ["I64", "-1"]}}, neg_ty]}),
        ),
        "read_cell",
        addrs,
    )
    .expect("-1 key lowers");
    assert!(
        const_ref_addrs(&graph_neg).contains(&0x8888),
        "-1 folds to its own row: {graph_neg:?}"
    );
    assert!(
        !const_ref_addrs(&graph_neg).contains(&0x7777),
        "-1 must not select the u64::MAX row: {graph_neg:?}"
    );
}

fn oncelock_newtype_memo_accessor_multi_assigned_dest_llbc() -> majit_charon_reader::Llbc {
    let output = usize_ref_ty();
    let types = oncelock_newtype_types();
    let cell_ty = holder_adt();
    let cell_ref = serde_json::json!({"Ref": ["Erased", cell_ty, "Shared"]});
    let key_ty = str_ref_ty();
    let i64_ty = serde_json::json!({"Scalar": {"Integer": {"Signed": "I64"}}});
    let empty = empty_generics();
    let cell_assign = serde_json::json!({
        "span": span_json(),
        "kind": {"Assign": [
            {"kind": {"Local": 2}, "ty": cell_ty},
            {"Use": [{"Read": {
                "kind": {"Global": {"generics": empty.clone(), "id": 1}},
                "ty": cell_ty
            }}, "No"]}
        ]}
    });
    let funs = vec![
        serde_json::json!({
            "def_id": 0,
            "item_meta": item_meta_json(&["fixture", "read_cell"], "", true),
            "signature": {"is_unsafe": false, "inputs": [i64_ty], "output": output},
            "body": {"Unstructured": {
                "span": span_json(),
                "locals": {"arg_count": 1, "locals": [
                    {"index": 0, "name": null, "span": span_json(), "ty": output},
                    {"index": 1, "name": "flag", "span": span_json(), "ty": i64_ty},
                    {"index": 2, "name": "cell", "span": span_json(), "ty": cell_ty}
                ]},
                "body": [
                    {"statements": [],
                    "kind": "Regular",
                    "terminator": {"span": span_json(), "kind": {"Switch": {
                        "discr": {"Read": {"kind": {"Local": 1}, "ty": i64_ty}},
                        "targets": {"SwitchInt": [
                            null,
                            [[{"Scalar": {"Signed": ["I64", "0"]}}, 1]],
                            2
                        ]}
                    }}}},
                    {"statements": [cell_assign.clone()],
                    "kind": "Regular",
                    "terminator": {"span": span_json(), "kind": {"Call": {
                        "call": {
                            "func": {"Regular": {"kind": {"Fun": 1}, "generics": empty}},
                            "args": [
                                {"Read": {"kind": {"Local": 2}, "ty": cell_ref}},
                                {"Const": [{"Str": "utf-8"}, key_ty]}
                            ]}, "dest": {"kind": {"Local": 0}, "ty": output},
                        "target": 3,
                        "on_unwind": 4
                    }}}},
                    {"statements": [cell_assign],
                    "kind": "Regular",
                    "terminator": {"span": span_json(), "kind": {"Call": {
                        "call": {
                            "func": {"Regular": {"kind": {"Fun": 1}, "generics": empty}},
                            "args": [
                                {"Read": {"kind": {"Local": 2}, "ty": cell_ref}},
                                {"Const": [{"Str": "latin-1"}, key_ty]}
                            ]}, "dest": {"kind": {"Local": 0}, "ty": output},
                        "target": 3,
                        "on_unwind": 4
                    }}}},
                    {"statements": [], "kind": "Regular", "terminator": {"span": span_json(), "kind": "Return"}},
                    {"statements": [], "kind": "Regular", "terminator": {"span": span_json(), "kind": "UnwindResume"}}
                ]
            }}
        }),
        serde_json::json!({
            "def_id": 1,
            "item_meta": item_meta_json(&["fixture", "get"], "", true),
            "signature": mir_json::signature(serde_json::json!([cell_ref, key_ty]), &output),
            "body": "Opaque",
        }),
    ];
    let globals = vec![
        serde_json::Value::Null,
        serde_json::json!({
            "def_id": 1,
            "item_meta": item_meta_json(&["fixture", "CELL"], "", true),
            "global_kind": "Static",
            "ty": cell_ty
        }),
        serde_json::json!({
            "def_id": 2,
            "item_meta": item_meta_json(&["fixture", "_annspecialcase_memo_get"], "", true),
            "global_kind": "NamedConst",
            "ty": {"Tuple": []}
        }),
    ];
    llbc_with_types_funs_globals("fixture", types, funs, globals)
}

/// A memo call whose dest local is assigned in two blocks folds; it
/// never lifts the callee body.
#[test]
fn memo_call_multi_assigned_dest_folds_and_does_not_lift() {
    super::register_foldable_const_lits(Vec::new());
    let llbc = oncelock_newtype_memo_accessor_multi_assigned_dest_llbc();
    let body = llbc
        .local_fn("read_cell")
        .and_then(|fd| fd.unstructured_shared())
        .expect("read_cell body");
    let multi = super::super::desugar::compute_multi_assigned_locals(&llbc, body.as_ref());
    assert!(
        multi.contains(&0),
        "dest local 0 is assigned in two blocks: {multi:?}"
    );
    let graph =
        super::lower_function_with_static_addrs(&llbc, "read_cell", fnptrcell_memo_two_rows())
            .expect("multi-assigned dest memo calls lower");
    assert!(
        call_paths_in(&graph)
            .iter()
            .all(|segments| !segments.iter().any(|s| s == "get")),
        "memo accessor must fold, not lift get: {graph:?}"
    );
    let addrs = const_ref_addrs(&graph);
    assert!(
        addrs.contains(&0x1111) && addrs.contains(&0x2222),
        "both memo rows fold to their results: {graph:?}"
    );
}

/// Native-prepass measurement: memo-hinted callee + multi-assigned dest.
#[test]
fn memo_hinted_multi_assigned_dest_sites_in_interpreter_ullbc() {
    use crate::front::llbc_hints::{fun_decl_has_harvested_hint, harvest_hints_from_llbcs};
    use majit_charon_reader::ullbc::{CallFunc, CallKind, FunId, PlaceKind, TermKind};

    let paths = [
        crate::runtime_names::artifacts::INTERPRETER_ULLBC,
        crate::runtime_names::artifacts::OBJECT_ULLBC,
        crate::runtime_names::artifacts::MODULE_ULLBC,
        crate::runtime_names::artifacts::JIT_ULLBC,
    ];
    let mut sites: Vec<(String, String, String, usize, u64)> = Vec::new();
    for path in paths {
        if !crate::test_support::artifacts_present(&[path]) {
            continue;
        }
        let llbc = crate::test_support::load_ullbc(path);
        let hints = harvest_hints_from_llbcs(std::slice::from_ref(llbc));
        let memo: std::collections::HashSet<String> = hints
            .into_iter()
            .filter(|(_, hs)| hs.iter().any(|h| h == "specialize:memo"))
            .map(|(k, _)| k)
            .collect();
        for fd in llbc.iter_fun_decls() {
            let Some(body) = fd.unstructured_shared() else {
                continue;
            };
            let multi = super::super::desugar::compute_multi_assigned_locals(llbc, body.as_ref());
            if multi.is_empty() {
                continue;
            }
            for (bb_idx, bb) in body.body().iter().enumerate() {
                let Ok(TermKind::Call { call, .. }) = bb.term_ref(llbc) else {
                    continue;
                };
                let CallFunc::Regular(reg) = &call.func else {
                    continue;
                };
                let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
                    continue;
                };
                let Some(callee) = llbc.fn_by_id(*id) else {
                    continue;
                };
                if !fun_decl_has_harvested_hint(llbc, callee, &memo) {
                    continue;
                }
                let PlaceKind::Local(dest) = call.dest.kind else {
                    continue;
                };
                if multi.contains(&(dest as usize)) {
                    sites.push((
                        path.rsplit('/').next().unwrap_or(path).to_string(),
                        fd.item_meta.name_path(),
                        callee.item_meta.name_path(),
                        bb_idx,
                        dest,
                    ));
                }
            }
        }
    }
    assert!(
        sites.is_empty(),
        "memo-hinted callee + multi-assigned dest sites: {sites:#?}"
    );
}

/// The same newtype without a refs row declines: no ConstRefAddr.
#[test]
fn oncelock_newtype_without_refs_declines() {
    super::register_foldable_const_lits(Vec::new());
    let graph = super::lower_function_with_static_addrs(
        &oncelock_newtype_memo_accessor_llbc(),
        "read_cell",
        crate::HostStaticAddrs::default(),
    )
    .expect("newtype without refs still lowers");
    assert!(
        const_ref_addrs(&graph).is_empty(),
        "no refs row means no ConstRefAddr: {graph:?}"
    );
}

/// A two-field struct holding a OnceLock is not the newtype lane: a
/// refs row wraps the instance, it does not emit a bare payload.
#[test]
fn twofield_oncelock_struct_is_not_the_newtype() {
    super::register_foldable_const_lits(Vec::new());
    let llbc = oncelock_twofield_global_llbc();
    let locals = llbc
        .local_fn("read_cell")
        .and_then(|fd| fd.unstructured_locals())
        .expect("read_cell locals");
    assert!(
        !super::super::lltype::tyref_is_oncelock_newtype(&locals.locals[0].ty, &llbc),
        "two non-ZST fields are not a OnceLock newtype"
    );
    let graph = super::lower_function_with_static_addrs(&llbc, "read_cell", fnptrcell_refs())
        .expect("two-field Global lowers");
    assert_eq!(const_ref_addrs(&graph), vec![0x1111]);
    assert_eq!(
        cast_instance_roots(&graph),
        vec!["TwoField".to_string()],
        "two-field owner keeps its instance wrap: {graph:?}"
    );
}

fn oncelock_usize_get_llbc() -> majit_charon_reader::Llbc {
    oncelock_usize_get_llbc_with_layout(Some(oncelock_fn_value_layout()))
}

fn oncelock_usize_get_option_ref_dest() -> (serde_json::Value, Vec<serde_json::Value>) {
    let usize_ref = serde_json::json!({"Ref": ["Erased", usize_scalar(), "Shared"]});
    let dest = serde_json::json!({"Adt": {"id": 2, "generics": {
        "regions": [],
        "types": [usize_ref],
        "const_generics": [],
        "trait_refs": []
    }}});
    (dest, vec![option_enum(2)])
}

fn oncelock_usize_get_llbc_with_layout(
    layout: Option<serde_json::Value>,
) -> majit_charon_reader::Llbc {
    oncelock_usize_get_llbc_with_layout_dest(layout, usize_scalar(), Vec::new())
}

fn oncelock_usize_get_llbc_with_layout_dest(
    layout: Option<serde_json::Value>,
    dest_ty: serde_json::Value,
    extra_types: Vec<serde_json::Value>,
) -> majit_charon_reader::Llbc {
    let generics = serde_json::json!({
        "regions": [],
        "types": [usize_scalar()],
        "const_generics": [],
        "trait_refs": []
    });
    let cell_ty = serde_json::json!({"Adt": {"id": 0, "generics": generics}});
    let cell_ref = serde_json::json!({"Ref": ["Erased", cell_ty, "Shared"]});
    let empty = empty_generics();
    let funs = vec![
        serde_json::json!({
            "def_id": 0,
            "item_meta": item_meta_json(&["fixture", "read_cell"], "", true),
            "signature": {"is_unsafe": false, "inputs": [], "output": dest_ty.clone()},
            "body": {"Unstructured": {
                "span": span_json(),
                "locals": {"arg_count": 0, "locals": [
                    {"index": 0, "name": null, "span": span_json(), "ty": dest_ty.clone()},
                    {"index": 1, "name": "cell", "span": span_json(), "ty": cell_ty}
                ]},
                "body": [
                    {"statements": [{
                        "span": span_json(),
                        "kind": {"Assign": [
                            {"kind": {"Local": 1}, "ty": cell_ty},
                            {"Use": [{"Read": {
                                "kind": {"Global": {"generics": empty.clone(), "id": 1}},
                                "ty": cell_ty
                            }}, "No"]}
                        ]}
                    }],
                    "kind": "Regular",
                    "terminator": {"span": span_json(), "kind": {"Call": {
                        "call": {
                            "func": {"Regular": {"kind": {"Fun": 1}, "generics": empty}},
                            "args": [
                                {"Read": {"kind": {"Local": 1}, "ty": cell_ref}}
                            ]}, "dest": {"kind": {"Local": 0}, "ty": dest_ty.clone()},
                        "target": 1,
                        "on_unwind": 2
                    }}}},
                    {"statements": [], "kind": "Regular", "terminator": {"span": span_json(), "kind": "Return"}},
                    {"statements": [], "kind": "Regular", "terminator": {"span": span_json(), "kind": "UnwindResume"}}
                ]
            }}
        }),
        serde_json::json!({
            "def_id": 1,
            "item_meta": item_meta_json(
                &["std", "sync", "once_lock", "<Impl>", "get"],
                "",
                false
            ),
            "signature": mir_json::signature(serde_json::json!([cell_ref]), &dest_ty),
            "body": "Opaque",
        }),
    ];
    let globals = vec![
        serde_json::Value::Null,
        serde_json::json!({
            "def_id": 1,
            "item_meta": item_meta_json(&["fixture", "CELL"], "", true),
            "global_kind": "Static",
            "ty": cell_ty
        }),
    ];
    let mut types = vec![oncelock_fn_type_decl(
        serde_json::json!({"Struct": [
            {"name": "once", "ty": {"Tuple": []}, "attr_info": null},
            {"name": "value", "ty": usize_scalar(), "attr_info": null}
        ]}),
        layout,
    )];
    types.extend(extra_types);
    llbc_with_types_funs_globals("fixture", types, funs, globals)
}

fn assert_oncelock_usize_get_leaves_the_call(graph: &crate::model::FunctionGraph) {
    assert_eq!(const_ref_addrs(graph), vec![0x1111]);
    let loads: Vec<_> = graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter(|op| matches!(op.kind, OpKind::RawLoad { .. }))
        .collect();
    assert_eq!(
        loads.len(),
        0,
        "OnceLock<usize>::get must stay a Call: {graph:?}"
    );
    assert!(
        call_paths_in(graph).iter().any(|segments| {
            segments.last().is_some_and(|leaf| {
                crate::front::clause_spec::template_callable_leaf(leaf) == "get"
            })
        }),
        "OnceLock::get Call must stay: {graph:?}"
    );
}

/// `usize` has no niche, so `OnceLock<usize>::get` must stay the Call
/// even when Charon chose a `value` offset. Folding would load
/// uninitialized storage / yield a non-null `Some` of an empty cell.
#[test]
fn oncelock_usize_get_stays_the_call() {
    super::register_foldable_const_lits(Vec::new());
    let llbc = oncelock_usize_get_llbc();
    let graph = super::lower_function_with_static_addrs(&llbc, "read_cell", fnptrcell_refs())
        .expect("OnceLock<usize>::get residualizes");
    assert_eq!(
        nullary_calls_ending(&graph, "CELL"),
        0,
        "OnceLock<usize> Global must not residualize: {graph:?}"
    );
    assert_oncelock_usize_get_leaves_the_call(&graph);
}

/// Generic `OnceLock` leaves Charon `field_offsets` `chosen: null`.
/// `OnceLock<usize>::get` stays the Call.
#[test]
fn oncelock_usize_get_without_chosen_field_offsets_leaves_the_call() {
    super::register_foldable_const_lits(Vec::new());
    let llbc = oncelock_usize_get_llbc_with_layout(None);
    let graph = super::lower_function_with_static_addrs(&llbc, "read_cell", fnptrcell_refs())
        .expect("OnceLock<usize>::get residualizes when value offset is unchosen");
    assert_oncelock_usize_get_leaves_the_call(&graph);
}

/// Std dest `Option<&usize>` also leaves `OnceLock<usize>::get` as the
/// Call: `usize` has no niche, so the address of an empty cell is not
/// `None`.
#[test]
fn oncelock_usize_get_option_ref_dest_leaves_the_call() {
    super::register_foldable_const_lits(Vec::new());
    let (dest, extra) = oncelock_usize_get_option_ref_dest();
    let llbc =
        oncelock_usize_get_llbc_with_layout_dest(Some(oncelock_fn_value_layout()), dest, extra);
    let graph = super::lower_function_with_static_addrs(&llbc, "read_cell", fnptrcell_refs())
        .expect("OnceLock<usize>::get Option<&usize> dest residualizes");
    assert_oncelock_usize_get_leaves_the_call(&graph);
}

/// Unchosen Charon `field_offsets` leave `OnceLock::get` as the Call
/// (`Option<&usize>` dest: no raw_load and no payload-slot address).
#[test]
fn oncelock_usize_get_option_ref_dest_without_chosen_offsets_leaves_the_call() {
    super::register_foldable_const_lits(Vec::new());
    let (dest, extra) = oncelock_usize_get_option_ref_dest();
    let llbc = oncelock_usize_get_llbc_with_layout_dest(None, dest, extra);
    let graph = super::lower_function_with_static_addrs(&llbc, "read_cell", fnptrcell_refs())
        .expect(
            "OnceLock<usize>::get Option<&usize> dest residualizes when value offset is unchosen",
        );
    assert_oncelock_usize_get_leaves_the_call(&graph);
}

/// Production `app_hooks_ptr` `OnceLock<usize>::get` has no chosen
/// Charon `value` offset (generic OnceLock). Layout missing leaves
/// the Call so the miss names `OnceLock::get`.
pub(crate) fn check_app_hooks_ptr_once_lock_get_leaves_the_call_without_chosen_layout(
    graph: &crate::model::FunctionGraph,
) {
    let addrs = const_ref_addrs(graph);
    assert!(
        addrs.contains(&0x1111),
        "cell ConstRefAddr stays at refs row: {graph:?}"
    );
    let loads: Vec<_> = graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter(|op| matches!(op.kind, OpKind::RawLoad { .. }))
        .collect();
    assert_eq!(
        loads.len(),
        0,
        "must not fold without chosen offsets: {graph:?}"
    );
    assert!(
        call_paths_in(&graph).iter().any(|segments| {
            segments.last().is_some_and(|leaf| {
                crate::front::clause_spec::template_callable_leaf(leaf) == "get"
            })
        }),
        "OnceLock::get Call must stay: {graph:?}"
    );
}

fn payload_struct_ty() -> serde_json::Value {
    serde_json::json!({"Adt": {"id": 1, "generics": empty_generics()}})
}

fn payload_struct_type_decl() -> serde_json::Value {
    serde_json::json!({
        "def_id": 1,
        "item_meta": item_meta_json(&["fixture", "Payload"], "", true),
        "kind": {"Struct": [
            {"name": "0", "ty": usize_scalar(), "attr_info": null}
        ]}
    })
}

fn oncelock_struct_payload_generics() -> serde_json::Value {
    serde_json::json!({
        "regions": [],
        "types": [payload_struct_ty()],
        "const_generics": [],
        "trait_refs": []
    })
}

fn oncelock_struct_payload_global_llbc() -> majit_charon_reader::Llbc {
    let generics = oncelock_struct_payload_generics();
    let cell_ty = serde_json::json!({"Adt": {"id": 0, "generics": generics}});
    let funs = vec![serde_json::json!({
        "def_id": 0,
        "item_meta": item_meta_json(&["fixture", "read_cell"], "", true),
        "signature": {"is_unsafe": false, "inputs": [], "output": cell_ty},
        "body": {"Unstructured": {
            "span": span_json(),
            "locals": {"arg_count": 0, "locals": [
                {"index": 0, "name": null, "span": span_json(), "ty": cell_ty}
            ]},
            "body": [{
                "statements": [{
                    "span": span_json(),
                    "kind": {"Assign": [
                        {"kind": {"Local": 0}, "ty": cell_ty},
                        {"Use": [{"Read": {
                            "kind": {"Global": {"generics": empty_generics(), "id": 1}},
                            "ty": cell_ty
                        }}, "No"]}
                    ]}
                }],
                "kind": "Regular",
                "terminator": {"span": span_json(), "kind": "Return"}
            }]
        }}
    })];
    let globals = vec![
        serde_json::Value::Null,
        serde_json::json!({
            "def_id": 1,
            "item_meta": item_meta_json(&["fixture", "CELL"], "", true),
            "global_kind": "Static",
            "ty": cell_ty
        }),
    ];
    llbc_with_types_funs_globals(
        "fixture",
        vec![
            oncelock_fn_type_decl(
                serde_json::json!({"Struct": [
                    {"name": "once", "ty": {"Tuple": []}, "attr_info": null},
                    {"name": "value", "ty": payload_struct_ty(), "attr_info": null}
                ]}),
                Some(oncelock_fn_value_layout()),
            ),
            payload_struct_type_decl(),
        ],
        funs,
        globals,
    )
}

fn cast_instance_roots(graph: &crate::model::FunctionGraph) -> Vec<String> {
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter_map(|op| crate::model::cast_instance_root(&op.kind).map(str::to_string))
        .collect()
}

/// A refs-keyed `OnceLock<STRUCT>` Global is the initialized payload
/// (`cache.py Cache.getorbuild` / `bookkeeper.py immutablevalue`
/// `SomeInstance`). The pytypes lane shape: `ConstRefAddr` +
/// `__cast_instance_intrinsic[<T>]`, never `SomeInstance(OnceLock)`.
#[test]
fn oncelock_struct_payload_global_emits_const_ref_addr_and_cast_instance() {
    super::register_foldable_const_lits(Vec::new());
    let graph = super::lower_function_with_static_addrs(
        &oncelock_struct_payload_global_llbc(),
        "read_cell",
        fnptrcell_refs(),
    )
    .expect("OnceLock<STRUCT> Global lowers");
    assert_eq!(const_ref_addrs(&graph), vec![0x1111]);
    assert_eq!(
        cast_instance_roots(&graph),
        vec!["Payload".to_string()],
        "payload STRUCT is SomeInstance(T), not OnceLock: {graph:?}"
    );
    assert_eq!(
        nullary_calls_ending(&graph, "CELL"),
        0,
        "OnceLock<STRUCT> Global must not residualize: {graph:?}"
    );
}

fn oncelock_struct_payload_get_or_init_llbc() -> majit_charon_reader::Llbc {
    let generics = oncelock_struct_payload_generics();
    let cell_ty = serde_json::json!({"Adt": {"id": 0, "generics": generics}});
    let cell_ref = serde_json::json!({"Ref": ["Erased", cell_ty, "Shared"]});
    let payload = payload_struct_ty();
    let payload_ref = serde_json::json!({"Ref": ["Erased", payload, "Shared"]});
    let init_ty = unit_fn_ptr();
    let empty = empty_generics();
    let funs = vec![
        serde_json::json!({
            "def_id": 0,
            "item_meta": item_meta_json(&["fixture", "read_cell"], "", true),
            "signature": {"is_unsafe": false, "inputs": [init_ty], "output": payload_ref},
            "body": {"Unstructured": {
                "span": span_json(),
                "locals": {"arg_count": 1, "locals": [
                    {"index": 0, "name": null, "span": span_json(), "ty": payload_ref},
                    {"index": 1, "name": "init", "span": span_json(), "ty": init_ty},
                    {"index": 2, "name": "cell", "span": span_json(), "ty": cell_ty}
                ]},
                "body": [
                    {"statements": [{
                        "span": span_json(),
                        "kind": {"Assign": [
                            {"kind": {"Local": 2}, "ty": cell_ty},
                            {"Use": [{"Read": {
                                "kind": {"Global": {"generics": empty.clone(), "id": 1}},
                                "ty": cell_ty
                            }}, "No"]}
                        ]}
                    }],
                    "kind": "Regular",
                    "terminator": {"span": span_json(), "kind": {"Call": {
                        "call": {
                            "func": {"Regular": {"kind": {"Fun": 1}, "generics": empty}},
                            "args": [
                                {"Read": {"kind": {"Local": 2}, "ty": cell_ref}},
                                {"Read": {"kind": {"Local": 1}, "ty": init_ty}}
                            ]}, "dest": {"kind": {"Local": 0}, "ty": payload_ref},
                        "target": 1,
                        "on_unwind": 2
                    }}}},
                    {"statements": [], "kind": "Regular", "terminator": {"span": span_json(), "kind": "Return"}},
                    {"statements": [], "kind": "Regular", "terminator": {"span": span_json(), "kind": "UnwindResume"}}
                ]
            }}
        }),
        {
            let mut get_or_init = std_once_lock_unstructured_get_or_init(1);
            get_or_init["signature"] =
                mir_json::signature(serde_json::json!([cell_ref, init_ty]), &payload_ref);
            get_or_init
        },
    ];
    let globals = vec![
        serde_json::Value::Null,
        serde_json::json!({
            "def_id": 1,
            "item_meta": item_meta_json(&["fixture", "CELL"], "", true),
            "global_kind": "Static",
            "ty": cell_ty
        }),
    ];
    llbc_with_types_funs_globals(
        "fixture",
        vec![
            oncelock_fn_type_decl(
                serde_json::json!({"Struct": [
                    {"name": "once", "ty": {"Tuple": []}, "attr_info": null},
                    {"name": "value", "ty": payload_struct_ty(), "attr_info": null}
                ]}),
                Some(oncelock_fn_value_layout()),
            ),
            payload_struct_type_decl(),
        ],
        funs,
        globals,
    )
}

/// `ONCE.get_or_init(f)` on a refs-keyed `OnceLock<STRUCT>` aliases to
/// the payload instance (`cache.py Cache.getorbuild`). The cast dest
/// is still a refs-row receiver.
#[test]
fn oncelock_struct_payload_get_or_init_folds_to_prebuilt_instance() {
    super::register_foldable_const_lits(Vec::new());
    let llbc = oncelock_struct_payload_get_or_init_llbc();
    assert!(llbc.has_body_under_crate_root("std"));
    let graph = super::lower_function_with_static_addrs(&llbc, "read_cell", fnptrcell_refs())
        .expect("OnceLock<STRUCT>::get_or_init lowers");
    assert_eq!(const_ref_addrs(&graph), vec![0x1111]);
    assert_eq!(
        cast_instance_roots(&graph),
        vec!["Payload".to_string()],
        "get_or_init receiver is SomeInstance(T): {graph:?}"
    );
    assert!(
        call_paths_in(&graph)
            .iter()
            .all(|segments| !segments.iter().any(|s| s == "get_or_init")),
        "get_or_init must fold to the refs row: {graph:?}"
    );
}

fn payload_ptr_ty() -> serde_json::Value {
    serde_json::json!({"RawPtr": [payload_struct_ty(), "Const"]})
}

fn oncelock_usize_get_or_init_cast_to_struct_ptr_llbc(
    rvalue_cast: bool,
) -> majit_charon_reader::Llbc {
    let generics = serde_json::json!({
        "regions": [],
        "types": [usize_scalar()],
        "const_generics": [],
        "trait_refs": []
    });
    let cell_ty = serde_json::json!({"Adt": {"id": 0, "generics": generics}});
    let cell_ref = serde_json::json!({"Ref": ["Erased", cell_ty, "Shared"]});
    let usize_ref = serde_json::json!({"Ref": ["Erased", usize_scalar(), "Shared"]});
    let dest_ty = payload_ptr_ty();
    let init_ty = unit_fn_ptr();
    let empty = empty_generics();
    let usize_place = serde_json::json!({
        "kind": {"Projection": [
            {"kind": {"Local": 3}, "ty": usize_ref},
            "Deref"
        ]},
        "ty": usize_scalar()
    });
    let cast_rvalue = if rvalue_cast {
        serde_json::json!({"Cast": [
            "RawPtr",
            {"Read": usize_place},
            dest_ty.clone()
        ]})
    } else {
        serde_json::json!({"UnaryOp": [
            {"Cast": {"RawPtr": [usize_scalar(), dest_ty.clone()]}},
            {"Read": usize_place}
        ]})
    };
    let funs = vec![
        serde_json::json!({
            "def_id": 0,
            "item_meta": item_meta_json(&["fixture", "read_cell"], "", true),
            "signature": {"is_unsafe": false, "inputs": [init_ty], "output": dest_ty.clone()},
            "body": {"Unstructured": {
                "span": span_json(),
                "locals": {"arg_count": 1, "locals": [
                    {"index": 0, "name": null, "span": span_json(), "ty": dest_ty.clone()},
                    {"index": 1, "name": "init", "span": span_json(), "ty": init_ty},
                    {"index": 2, "name": "cell", "span": span_json(), "ty": cell_ty},
                    {"index": 3, "name": "word", "span": span_json(), "ty": usize_ref.clone()}
                ]},
                "body": [
                    {"statements": [{
                        "span": span_json(),
                        "kind": {"Assign": [
                            {"kind": {"Local": 2}, "ty": cell_ty},
                            {"Use": [{"Read": {
                                "kind": {"Global": {"generics": empty.clone(), "id": 1}},
                                "ty": cell_ty
                            }}, "No"]}
                        ]}
                    }],
                    "kind": "Regular",
                    "terminator": {"span": span_json(), "kind": {"Call": {
                        "call": {
                            "func": {"Regular": {"kind": {"Fun": 1}, "generics": empty}},
                            "args": [
                                {"Read": {"kind": {"Local": 2}, "ty": cell_ref}},
                                {"Read": {"kind": {"Local": 1}, "ty": init_ty}}
                            ]}, "dest": {"kind": {"Local": 3}, "ty": usize_ref},
                        "target": 1,
                        "on_unwind": 2
                    }}}},
                    {"statements": [{
                        "span": span_json(),
                        "kind": {"Assign": [
                            {"kind": {"Local": 0}, "ty": dest_ty},
                            cast_rvalue
                        ]}
                    }], "kind": "Regular", "terminator": {"span": span_json(), "kind": "Return"}},
                    {"statements": [], "kind": "Regular", "terminator": {"span": span_json(), "kind": "UnwindResume"}}
                ]
            }}
        }),
        {
            let mut get_or_init = std_once_lock_unstructured_get_or_init(1);
            get_or_init["signature"] =
                mir_json::signature(serde_json::json!([cell_ref, init_ty]), &usize_ref);
            get_or_init
        },
    ];
    let globals = vec![
        serde_json::Value::Null,
        serde_json::json!({
            "def_id": 1,
            "item_meta": item_meta_json(&["fixture", "CELL"], "", true),
            "global_kind": "Static",
            "ty": cell_ty
        }),
    ];
    llbc_with_types_funs_globals_traits(
        "fixture",
        vec![
            oncelock_fn_type_decl(
                serde_json::json!({"Struct": [
                    {"name": "once", "ty": {"Tuple": []}, "attr_info": null},
                    {"name": "value", "ty": usize_scalar(), "attr_info": null}
                ]}),
                Some(oncelock_fn_value_layout()),
            ),
            payload_struct_type_decl(),
        ],
        funs,
        globals,
        vec![gctype_trait_decl()],
        vec![gctype_impl_row(1)],
    )
}

/// A refs-keyed `OnceLock<usize>` payload is the prebuilt GC object
/// (`cache.py Cache.getorbuild` / `baseobjspace.py fromcache`).
/// `*ONCE.get_or_init(f) as *const STRUCT` is `ptr_cast_marker` →
/// `__cast_instance_intrinsic[<T>]` (`rclass.py InstanceRepr.convert_const`).
fn assert_oncelock_usize_cast_to_struct_ptr_is_instance(rvalue_cast: bool) {
    super::register_foldable_const_lits(Vec::new());
    let llbc = oncelock_usize_get_or_init_cast_to_struct_ptr_llbc(rvalue_cast);
    assert!(llbc.has_body_under_crate_root("std"));
    let graph = super::lower_function_with_static_addrs(&llbc, "read_cell", fnptrcell_refs())
        .expect("OnceLock<usize> as *const STRUCT lowers");
    assert_eq!(const_ref_addrs(&graph), vec![0x1111]);
    assert_eq!(
        cast_instance_roots(&graph),
        vec!["Payload".to_string()],
        "prebuilt OnceLock<usize> as *const STRUCT is SomeInstance(T): {graph:?}"
    );
    assert!(
        call_paths_in(&graph)
            .iter()
            .all(|segments| !segments.iter().any(|s| s == "get_or_init")),
        "get_or_init must fold to the refs row: {graph:?}"
    );
    assert!(
        call_paths_in(&graph)
            .iter()
            .all(|segments| segments.last().map(String::as_str) != Some("cast_int_to_ptr")),
        "as *const STRUCT is ptr_cast_marker / convert_const, not cast_int_to_ptr: {graph:?}"
    );
}

#[test]
fn oncelock_usize_unary_cast_to_struct_ptr_is_prebuilt_instance() {
    assert_oncelock_usize_cast_to_struct_ptr_is_instance(false);
}

#[test]
fn oncelock_usize_rvalue_cast_to_struct_ptr_is_prebuilt_instance() {
    assert_oncelock_usize_cast_to_struct_ptr_is_instance(true);
}

fn generic_cell_payload_ty() -> serde_json::Value {
    serde_json::json!({"Adt": {"id": 2, "generics": empty_generics()}})
}

fn generic_refcell_ty() -> serde_json::Value {
    serde_json::json!({"Adt": {
        "id": 1,
        "generics": {
            "regions": [],
            "types": [generic_cell_payload_ty()],
            "const_generics": [],
            "trait_refs": []
        }
    }})
}

fn generic_refcell_type_decl() -> serde_json::Value {
    serde_json::json!({
        "def_id": 1,
        "item_meta": item_meta_json(&["core", "cell", "RefCell"], "", false),
        "kind": {"Struct": [
            {"name": "borrow", "ty": usize_scalar(), "attr_info": null},
            {"name": "value", "ty": generic_cell_payload_ty(), "attr_info": null}
        ]}
    })
}

fn generic_cell_payload_type_decl() -> serde_json::Value {
    serde_json::json!({
        "def_id": 2,
        "item_meta": item_meta_json(&["fixture", "Payload"], "", true),
        "kind": {"Struct": [
            {"name": "0", "ty": usize_scalar(), "attr_info": null}
        ]}
    })
}

fn oncelock_generic_struct_payload_generics() -> serde_json::Value {
    serde_json::json!({
        "regions": [],
        "types": [generic_refcell_ty()],
        "const_generics": [],
        "trait_refs": []
    })
}

fn oncelock_generic_struct_payload_global_llbc() -> majit_charon_reader::Llbc {
    let generics = oncelock_generic_struct_payload_generics();
    let cell_ty = serde_json::json!({"Adt": {"id": 0, "generics": generics}});
    let funs = vec![serde_json::json!({
        "def_id": 0,
        "item_meta": item_meta_json(&["fixture", "read_cell"], "", true),
        "signature": {"is_unsafe": false, "inputs": [], "output": cell_ty},
        "body": {"Unstructured": {
            "span": span_json(),
            "locals": {"arg_count": 0, "locals": [
                {"index": 0, "name": null, "span": span_json(), "ty": cell_ty}
            ]},
            "body": [{
                "statements": [{
                    "span": span_json(),
                    "kind": {"Assign": [
                        {"kind": {"Local": 0}, "ty": cell_ty},
                        {"Use": [{"Read": {
                            "kind": {"Global": {"generics": empty_generics(), "id": 1}},
                            "ty": cell_ty
                        }}, "No"]}
                    ]}
                }],
                "kind": "Regular",
                "terminator": {"span": span_json(), "kind": "Return"}
            }]
        }}
    })];
    let globals = vec![
        serde_json::Value::Null,
        serde_json::json!({
            "def_id": 1,
            "item_meta": item_meta_json(&["fixture", "CELL"], "", true),
            "global_kind": "Static",
            "ty": cell_ty
        }),
    ];
    llbc_with_types_funs_globals(
        "fixture",
        vec![
            oncelock_fn_type_decl(
                serde_json::json!({"Struct": [
                    {"name": "once", "ty": {"Tuple": []}, "attr_info": null},
                    {"name": "value", "ty": generic_refcell_ty(), "attr_info": null}
                ]}),
                Some(oncelock_fn_value_layout()),
            ),
            generic_refcell_type_decl(),
            generic_cell_payload_type_decl(),
        ],
        funs,
        globals,
    )
}

/// A refs-keyed `OnceLock<RefCell<Payload>>` Global casts to the
/// instantiated cell class ordinary value/input lowering uses
/// (`tyref_std_cell_class_root`), not the bare `cell::RefCell`
/// template (`rclass.py` `InstanceRepr.convert_const`).
#[test]
fn oncelock_generic_struct_payload_global_emits_instantiated_cast_root() {
    super::register_foldable_const_lits(Vec::new());
    let graph = super::lower_function_with_static_addrs(
        &oncelock_generic_struct_payload_global_llbc(),
        "read_cell",
        fnptrcell_refs(),
    )
    .expect("OnceLock<RefCell<Payload>> Global lowers");
    assert_eq!(const_ref_addrs(&graph), vec![0x1111]);
    let roots = cast_instance_roots(&graph);
    assert_eq!(
        roots.len(),
        1,
        "one payload STRUCT cast, got {roots:?}: {graph:?}"
    );
    assert!(
        roots[0].starts_with("cell::RefCell<") && roots[0].contains("Payload"),
        "generic payload uses the instantiated root, got {roots:?}"
    );
    assert_eq!(
        nullary_calls_ending(&graph, "CELL"),
        0,
        "OnceLock<RefCell<Payload>> Global must not residualize: {graph:?}"
    );
}

/// `ONCE.get_or_init(f)` of a ConstRefAddr cell with no refs row is
/// still `Bookkeeper.immutablevalue`: dest is `&T`, not a residual
/// `OnceLock::get_or_init` (`cache.py Cache.getorbuild`).
#[test]
fn oncelock_usize_get_or_init_without_refs_folds_to_const_ref_addr() {
    super::register_foldable_const_lits(Vec::new());
    let llbc = oncelock_usize_get_or_init_llbc();
    let graph = super::lower_function(&llbc, "read_cell")
        .expect("OnceLock<usize>::get_or_init without refs lowers");
    assert!(
        !const_ref_addrs(&graph).is_empty(),
        "OnceLock Global without refs is ConstRefAddr: {graph:?}"
    );
    assert!(
        call_paths_in(&graph)
            .iter()
            .all(|segments| !segments.iter().any(|s| s == "get_or_init")),
        "get_or_init must fold to the ConstRefAddr cell: {graph:?}"
    );
}

fn oncelock_fn_get_llbc() -> majit_charon_reader::Llbc {
    oncelock_fn_get_llbc_with_layout(Some(oncelock_fn_value_layout()))
}

fn oncelock_fn_get_llbc_with_layout(
    layout: Option<serde_json::Value>,
) -> majit_charon_reader::Llbc {
    let cell = oncelock_fn_adt();
    let cell_ref = serde_json::json!({"Ref": ["Erased", cell, "Shared"]});
    let option_fn = serde_json::json!({
        "Adt": {
            "id": 1,
            "generics": {
                "regions": [],
                "types": [i64_fn_ptr()],
                "const_generics": [],
                "trait_refs": []
            }
        }
    });
    let generics = empty_generics();
    let funs = vec![
        serde_json::json!({
            "def_id": 0,
            "item_meta": item_meta_json(&["fixture", "call_get"], "", true),
            "signature": {"is_unsafe": false, "inputs": [cell_ref], "output": option_fn},
            "body": {"Unstructured": {
                "span": span_json(),
                "locals": {"arg_count": 1, "locals": [
                    {"index": 0, "name": null, "span": span_json(), "ty": option_fn},
                    {"index": 1, "name": "cell", "span": span_json(), "ty": cell_ref}
                ]},
                "body": [
                    {"statements": [], "kind": "Regular", "terminator": {"span": span_json(), "kind": {"Call": {
                        "call": {
                            "func": {"Regular": {"kind": {"Fun": 1}, "generics": generics}},
                            "args": [{"Read": {"kind": {"Local": 1}, "ty": cell_ref}}]}, "dest": {"kind": {"Local": 0}, "ty": option_fn},
                        "target": 1,
                        "on_unwind": 2
                    }}}},
                    {"statements": [], "kind": "Regular", "terminator": {"span": span_json(), "kind": "Return"}},
                    {"statements": [], "kind": "Regular", "terminator": {"span": span_json(), "kind": "UnwindResume"}}
                ]
            }}
        }),
        serde_json::json!({
            "def_id": 1,
            "item_meta": item_meta_json(&["std", "sync", "once_lock", "<Impl>", "get"], "", false),
            "signature": mir_json::signature(serde_json::json!([cell_ref]), &option_fn),
            "body": "Opaque",
        }),
    ];
    llbc_with_types(
        "fixture",
        vec![
            oncelock_fn_type_decl(oncelock_fn_struct_kind(), layout),
            option_enum(1),
        ],
        funs,
    )
}

/// `OnceLock<fn>::get` is a signed word `raw_load` of `Ptr(FuncType)` at
/// the LLBC `value` field offset (`NicheIntNull::FnPtr`,
/// `history.getkind` `'int'`).
#[test]
fn oncelock_fn_get_lowers_to_signed_raw_load_of_func_ptr_at_value_offset() {
    super::register_foldable_const_lits(Vec::new());
    let llbc = oncelock_fn_get_llbc();
    let graph = super::lower_function(&llbc, "call_get").expect("OnceLock::get lowers");
    let loads: Vec<_> = graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter(|op| matches!(op.kind, OpKind::RawLoad { .. }))
        .collect();
    assert_eq!(loads.len(), 1, "exactly one RawLoad: {graph:?}");
    match &loads[0].kind {
        OpKind::RawLoad {
            offset,
            item_ty,
            itemsize,
            is_item_signed,
            ..
        } => {
            assert_eq!(*item_ty, crate::model::ValueType::Int);
            assert_eq!(*itemsize, crate::layout::target_word_size());
            assert!(*is_item_signed, "fn-ptr load is signed kind 'i'");
            let offset_consts: Vec<_> = graph
                .blocks
                .iter()
                .flat_map(|block| &block.operations)
                .filter_map(|op| match (&op.kind, op.result.as_ref()) {
                    (OpKind::ConstInt(n), Some(v)) if v.id() == offset.id() => Some(*n),
                    _ => None,
                })
                .collect();
            assert_eq!(
                offset_consts,
                vec![8],
                "value field offset from LLBC layout"
            );
        }
        other => panic!("expected RawLoad, got {other:?}"),
    }
    let dest = loads[0].result.as_ref().expect("RawLoad dest");
    match dest.concretetype() {
        Some(crate::translator::rtyper::lltypesystem::lltype::LowLevelType::Ptr(p))
            if matches!(
                p.TO,
                crate::translator::rtyper::lltypesystem::lltype::PtrTarget::Func(_)
            ) => {}
        other => panic!("load dest must be Ptr(FuncType), got {other:?}"),
    }
    assert_eq!(
        crate::model::FunctionGraph::concretetype_of(dest),
        crate::model::ConcreteType::Signed,
        "history.getkind of Ptr(FuncType) is int"
    );
    assert_eq!(
        nullary_calls_ending(&graph, "get"),
        0,
        "OnceLock::get must not residualize: {graph:?}"
    );
}

/// Generic `OnceLock` leaves Charon `field_offsets` `chosen: null`.
/// `OnceLock` is `repr(Rust)` with a platform-dependent layout, so the
/// fold requires Charon's chosen `value` offset and leaves the Call.
#[test]
fn oncelock_fn_get_value_offset_without_chosen_field_offsets() {
    super::register_foldable_const_lits(Vec::new());
    let llbc = oncelock_fn_get_llbc_with_layout(None);
    let graph = super::lower_function(&llbc, "call_get")
        .expect("OnceLock::get residualizes when value offset is unchosen");
    let loads: Vec<_> = graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter(|op| matches!(op.kind, OpKind::RawLoad { .. }))
        .collect();
    assert_eq!(
        loads.len(),
        0,
        "must not fold without chosen offsets: {graph:?}"
    );
    assert!(
        call_paths_in(&graph).iter().any(|segments| {
            segments.last().is_some_and(|leaf| {
                crate::front::clause_spec::template_callable_leaf(leaf) == "get"
            })
        }),
        "OnceLock::get Call must stay: {graph:?}"
    );
}

fn reader_fun_at(def_id: u64, path: &[&str], global_id: u64) -> serde_json::Value {
    let mut fun = reader_fun(path, global_id);
    fun["def_id"] = serde_json::json!(def_id);
    fun
}

fn static_global_with_idents(def_id: u64, idents: &[(&str, u64)]) -> serde_json::Value {
    serde_json::json!({
        "def_id": def_id,
        "item_meta": {
            "name": idents.iter().map(|(s, d)| serde_json::json!({"Ident": [s, d]})).collect::<Vec<_>>(),
            "span": span_json(),
            "source_text": "",
            "attr_info": {"attributes": [], "inline": null, "rename": null, "public": false},
            "is_local": true
        },
        "global_kind": "Static",
        "ty": u32_ty()
    })
}

fn charon_layout_key() -> String {
    let target = super::layout_target();
    if target.is_empty() {
        "fixture-one-target".to_string()
    } else {
        target.to_string()
    }
}

/// A triple that is never `layout_target()` in this process.
fn layout_triple_other_than_target() -> String {
    match super::layout_target() {
        "wasm32-unknown-unknown" => "aarch64-apple-darwin".to_string(),
        _ => "wasm32-unknown-unknown".to_string(),
    }
}

fn layout_struct_llbc(
    fields: &[(&str, serde_json::Value)],
    repr: serde_json::Value,
    size: Option<u64>,
    align: Option<u64>,
    field_offsets: Option<&[u64]>,
) -> Llbc {
    layout_struct_llbc_with_key(
        &charon_layout_key(),
        fields,
        repr,
        size,
        align,
        field_offsets,
    )
}

fn layout_struct_llbc_with_key(
    key: &str,
    fields: &[(&str, serde_json::Value)],
    repr: serde_json::Value,
    size: Option<u64>,
    align: Option<u64>,
    field_offsets: Option<&[u64]>,
) -> Llbc {
    let field_json: Vec<_> = fields
        .iter()
        .map(|(name, ty)| serde_json::json!({"name": name, "ty": ty, "attr_info": null}))
        .collect();
    let mut value = serde_json::json!({
        "repr": repr,
        "variant_layouts": []
    });
    if let Some(size) = size {
        value["size"] = serde_json::json!(size);
    }
    if let Some(align) = align {
        value["align"] = serde_json::json!(align);
    }
    if let Some(offsets) = field_offsets {
        value["variant_layouts"] = serde_json::json!([{"field_offsets": offsets}]);
    }
    let decl = serde_json::json!({
        "def_id": 0,
        "item_meta": item_meta_json(&["fixture", "Pair"], "", true),
        "kind": {"Struct": field_json},
        "layout": [{"key": key, "value": value}]
    });
    llbc_with_types("fixture", vec![decl], vec![])
}

/// TypeDecl layout keyed by a triple other than `layout_target()`.
/// Empty TARGET matches any layout JSON (`layout_json_has_target`);
/// unresolved offsets then make `layout_for_target` decline while the
/// sole entry still names `repr` (`decl_repr_c_field_offsets`).
fn layout_struct_llbc_foreign_to_target(
    fields: &[(&str, serde_json::Value)],
    repr: serde_json::Value,
    size: Option<u64>,
    align: Option<u64>,
    field_offsets: Option<&[u64]>,
) -> Llbc {
    let target = super::layout_target();
    let foreign = layout_triple_other_than_target();
    if target.is_empty() {
        let field_json: Vec<_> = fields
            .iter()
            .map(|(name, ty)| serde_json::json!({"name": name, "ty": ty, "attr_info": null}))
            .collect();
        let n = fields.len();
        let mut value = serde_json::json!({
            "repr": repr,
            "variant_layouts": [{
                "field_offsets": vec![serde_json::json!({"chosen": null}); n]
            }]
        });
        if let Some(size) = size {
            value["size"] = serde_json::json!(size);
        }
        if let Some(align) = align {
            value["align"] = serde_json::json!(align);
        }
        let decl = serde_json::json!({
            "def_id": 0,
            "item_meta": item_meta_json(&["fixture", "Pair"], "", true),
            "kind": {"Struct": field_json},
            "layout": [{"key": foreign, "value": value}]
        });
        llbc_with_types("fixture", vec![decl], vec![])
    } else {
        layout_struct_llbc_with_key(&foreign, fields, repr, size, align, field_offsets)
    }
}

fn adt0() -> serde_json::Value {
    serde_json::json!({"Adt": {"id": 0}})
}

#[test]
fn declaration_order_layout_requires_fixed_repr() {
    let u8_ty = scalar_ty("U8");
    let u64_ty = scalar_ty("U64");
    let rust_repr =
        serde_json::json!({"repr_algo": "Rust", "align_modif": null, "transparent": false});
    let c_repr = serde_json::json!({"repr_algo": "C", "align_modif": null, "transparent": false});

    let concrete = layout_struct_llbc(
        &[("a", u8_ty.clone()), ("b", u64_ty.clone())],
        rust_repr.clone(),
        Some(24),
        Some(8),
        Some(&[0, 8]),
    );
    assert_eq!(
        super::mem_size_align(&concrete, &adt0(), &[], 0),
        Some((24, 8)),
        "a concrete rustc layout wins for repr(Rust)"
    );

    let symbolic_rust = layout_struct_llbc(
        &[("a", u8_ty.clone()), ("b", u64_ty.clone())],
        rust_repr.clone(),
        None,
        None,
        None,
    );
    assert_eq!(super::mem_size_align(&symbolic_rust, &adt0(), &[], 0), None);
    assert_eq!(
        super::eval_offset_of(&symbolic_rust, &serde_json::json!([{"id": 0}, 0, 1])),
        None
    );

    let symbolic_c = layout_struct_llbc(
        &[("a", u8_ty.clone()), ("b", u64_ty.clone())],
        c_repr,
        None,
        None,
        None,
    );
    assert_eq!(
        super::mem_size_align(&symbolic_c, &adt0(), &[], 0),
        Some((16, 8))
    );
    assert_eq!(
        super::eval_offset_of(&symbolic_c, &serde_json::json!([{"id": 0}, 0, 0])),
        Some(0)
    );
    assert_eq!(
        super::eval_offset_of(&symbolic_c, &serde_json::json!([{"id": 0}, 0, 1])),
        Some(8)
    );

    let transparent = layout_struct_llbc(
        &[("inner", u64_ty.clone())],
        serde_json::json!({"repr_algo": "Rust", "align_modif": null, "transparent": true}),
        None,
        None,
        None,
    );
    assert_eq!(
        super::mem_size_align(&transparent, &adt0(), &[], 0),
        Some((8, 8))
    );

    let packed = layout_struct_llbc(
        &[("a", u8_ty), ("b", u64_ty)],
        serde_json::json!({"repr_algo": "C", "align_modif": {"Pack": 1}, "transparent": false}),
        None,
        None,
        None,
    );
    assert_eq!(super::mem_size_align(&packed, &adt0(), &[], 0), None);

    let rustc_offset = layout_struct_llbc(
        &[("a", scalar_ty("U8")), ("b", scalar_ty("U32"))],
        rust_repr,
        None,
        None,
        Some(&[0, 4]),
    );
    assert_eq!(
        super::eval_offset_of(&rustc_offset, &serde_json::json!([{"id": 0}, 0, 1])),
        Some(4),
        "a recorded field offset is used before the declaration-order walk"
    );
    assert_eq!(super::mem_size_align(&rustc_offset, &adt0(), &[], 0), None);
}

fn dummy_instantiation_subst() -> Vec<serde_json::Value> {
    vec![scalar_ty("U8")]
}

/// `layout_for_target` refuses unresolved `{chosen: null}` offsets, so
/// size falls through to `decl_repr_c_field_offsets`.
fn layout_struct_unresolved_offsets(
    fields: &[(&str, serde_json::Value)],
    repr: serde_json::Value,
) -> Llbc {
    let field_json: Vec<_> = fields
        .iter()
        .map(|(name, ty)| serde_json::json!({"name": name, "ty": ty, "attr_info": null}))
        .collect();
    let n = fields.len();
    let decl = serde_json::json!({
        "def_id": 0,
        "item_meta": item_meta_json(&["fixture", "Pair"], "", true),
        "kind": {"Struct": field_json},
        "layout": [{
            "key": charon_layout_key(),
            "value": {
                "repr": repr,
                "variant_layouts": [{
                    "field_offsets": vec![serde_json::json!({"chosen": null}); n]
                }]
            }
        }]
    });
    llbc_with_types("fixture", vec![decl], vec![])
}

/// Charon's `TypeLayout.size`/`align` when `layout_for_target` resolves;
/// declaration-order packing only for `repr(C)` (`decl_repr_c_field_offsets`);
/// otherwise unpublished (`llmemory.sizeof` of that STRUCT).
#[test]
fn foreign_instantiation_exact_layout_size_from_charon_or_repr_c() {
    let u8_ty = scalar_ty("U8");
    let u64_ty = scalar_ty("U64");
    let rust_repr =
        serde_json::json!({"repr_algo": "Rust", "align_modif": null, "transparent": false});
    let c_repr = serde_json::json!({"repr_algo": "C", "align_modif": null, "transparent": false});
    let subst = dummy_instantiation_subst();

    let charon = layout_struct_llbc(
        &[("a", u8_ty.clone()), ("b", u64_ty.clone())],
        rust_repr.clone(),
        Some(24),
        Some(8),
        Some(&[0, 8]),
    );
    let td = charon.type_by_id(0).expect("Pair");
    let exact = super::super::foreign_instantiation_exact_layout(&charon, td, &subst, &[])
        .expect("Charon layout publishes exact");
    assert_eq!(
        exact.size,
        Some(24),
        "TypeLayout.size, not declaration-order 16"
    );
    assert_eq!(exact.align, Some(8));
    assert_eq!(exact.field_offsets.get("a").copied(), Some(0));
    assert_eq!(exact.field_offsets.get("b").copied(), Some(8));

    let repr_c =
        layout_struct_unresolved_offsets(&[("a", u8_ty.clone()), ("b", u64_ty.clone())], c_repr);
    let td = repr_c.type_by_id(0).expect("Pair");
    assert!(
        super::super::harvest_layout_for_target(td, &repr_c, &super::layout_target()).is_none(),
        "unresolved offsets must decline layout_for_target"
    );
    let exact = super::super::foreign_instantiation_exact_layout(&repr_c, td, &subst, &[])
        .expect("repr(C) walks declaration order");
    assert_eq!(exact.size, Some(16), "repr(C) declaration-order size");
    assert_eq!(exact.align, Some(8));
    assert_eq!(exact.field_offsets.get("a").copied(), Some(0));
    assert_eq!(exact.field_offsets.get("b").copied(), Some(8));

    let no_layout = llbc_with_types(
        "fixture",
        vec![serde_json::json!({
            "def_id": 0,
            "item_meta": item_meta_json(&["fixture", "Pair"], "", true),
            "kind": {"Struct": [
                {"name": "a", "ty": u8_ty, "attr_info": null},
                {"name": "b", "ty": u64_ty, "attr_info": null}
            ]}
        })],
        vec![],
    );
    let td = no_layout.type_by_id(0).expect("Pair");
    let exact = super::super::foreign_instantiation_exact_layout(&no_layout, td, &subst, &[]);
    assert!(
        exact.is_none(),
        "non-repr(C) without a target layout entry must not publish, got {exact:?}"
    );
}

/// A slice field publishes pointer and length offsets
/// (`exact_layout_from_charon`; `descr.py` `get_field_descr`).
#[test]
fn foreign_instantiation_exact_layout_slice_field_has_length_offset() {
    let slice_ty = serde_json::json!({
        "Ref": ["Erased", {"Slice": [usize_ty(), null]}, "Shared"]
    });
    let rust_repr =
        serde_json::json!({"repr_algo": "Rust", "align_modif": null, "transparent": false});
    let word = crate::layout::target_word_size() as u64;
    let llbc = layout_struct_llbc(
        &[("items", slice_ty)],
        rust_repr,
        Some(2 * word),
        Some(word),
        Some(&[0]),
    );
    let td = llbc.type_by_id(0).expect("Pair");
    let exact = super::super::foreign_instantiation_exact_layout(
        &llbc,
        td,
        &dummy_instantiation_subst(),
        &[],
    )
    .expect("Charon layout of a slice field");
    let words = crate::vec_layout::slice_probe();
    assert_eq!(
        exact.field_offsets.get("items").copied(),
        Some(words.ptr_offset as u64)
    );
    assert_eq!(
        exact
            .field_offsets
            .get(&super::super::pair_len_field_name("items"))
            .copied(),
        Some(words.len_offset as u64)
    );
}

/// Charon-entry `P<T> { items: &[T] }` specialized with `u64` records
/// `items.len` (`exact_layout_from_charon` substitutes before
/// `record_exact_field_offset`; `descr.py` `get_field_descr`;
/// `views.rs` `tyref_pair_field_kind`).
#[test]
fn foreign_instantiation_exact_layout_typevar_slice_has_length_offset() {
    let tvar = serde_json::json!({"TypeVar": {"Bound": [0, 0]}});
    let slice_ty = serde_json::json!({
        "Ref": ["Erased", {"Slice": [tvar, null]}, "Shared"]
    });
    let rust_repr =
        serde_json::json!({"repr_algo": "Rust", "align_modif": null, "transparent": false});
    let word = crate::layout::target_word_size() as u64;
    let llbc = layout_struct_llbc(
        &[("items", slice_ty)],
        rust_repr,
        Some(2 * word),
        Some(word),
        Some(&[0]),
    );
    let td = llbc.type_by_id(0).expect("Pair");
    let exact =
        super::super::foreign_instantiation_exact_layout(&llbc, td, &[scalar_ty("U64")], &[])
            .expect("Charon layout of a TypeVar slice field");
    let words = crate::vec_layout::slice_probe();
    assert_eq!(
        exact.field_offsets.get("items").copied(),
        Some(words.ptr_offset as u64)
    );
    assert_eq!(
        exact
            .field_offsets
            .get(&super::super::pair_len_field_name("items"))
            .copied(),
        Some(words.len_offset as u64),
        "substituted &[u64] publishes items.len"
    );
}

/// `repr(C) S<T> { view: &'a &'a [T], next: usize }` with `T = u64`.
/// `&&[T]` is one pointer word (`tyref_is_fat_pointer_storage` tests the
/// field's own type; `json_ty_pointee_is_unsized`); `next` follows it.
/// Neither declaration-order nor Charon `record_exact_field_offset`
/// publishes `view.len` (`symbolic.py` `get_field_token`; `views.rs`
/// `tyref_pair_field_kind`).
#[test]
fn foreign_instantiation_repr_c_nested_slice_ref_is_one_word() {
    let tvar = serde_json::json!({"TypeVar": {"Bound": [0, 0]}});
    let nested = serde_json::json!({
        "Ref": ["Erased", {"Ref": ["Erased", {"Slice": [tvar, null]}, "Shared"]}, "Shared"]
    });
    let c_repr = serde_json::json!({"repr_algo": "C", "align_modif": null, "transparent": false});
    let word = crate::layout::target_word_size() as u64;
    let assert_one_word = |exact: &crate::front::semantic::ExactLayout, via: &str| {
        assert_eq!(exact.field_offsets.get("view").copied(), Some(0), "{via}");
        assert_eq!(
            exact.field_offsets.get("next").copied(),
            Some(word),
            "&&[u64] is one pointer word so next follows it ({via})"
        );
        assert!(
            !exact
                .field_offsets
                .contains_key(&super::super::pair_len_field_name("view")),
            "&&[T] is one pointer word; view.len is not a field token ({via}), got {:?}",
            exact.field_offsets.keys().collect::<Vec<_>>()
        );
        assert_eq!(exact.size, Some(2 * word), "{via}");
        if word == 8 {
            assert_eq!(exact.field_offsets.get("next").copied(), Some(8), "{via}");
            assert_eq!(exact.size, Some(16), "{via}");
        }
    };

    let llbc = layout_struct_unresolved_offsets(
        &[("view", nested.clone()), ("next", usize_ty())],
        c_repr.clone(),
    );
    let td = llbc.type_by_id(0).expect("Pair");
    let exact =
        super::super::foreign_instantiation_exact_layout(&llbc, td, &[scalar_ty("U64")], &[])
            .expect("repr(C) nested slice ref walks declaration order");
    assert_one_word(&exact, "declaration-order");

    let resolved = layout_struct_llbc(
        &[("view", nested), ("next", usize_ty())],
        c_repr,
        Some(2 * word),
        Some(word),
        Some(&[0, word]),
    );
    let td = resolved.type_by_id(0).expect("Pair");
    let exact =
        super::super::foreign_instantiation_exact_layout(&resolved, td, &[scalar_ty("U64")], &[])
            .expect("Charon layout of nested slice ref");
    assert_one_word(&exact, "record_exact_field_offset");
}

/// `#[repr(C)] S<T> { view: *const Bytes, tail: T }` where `Bytes` is a
/// nominal DST ADT (`ptr_metadata = "Length"`) lays `view` out as two words
/// so `tail` lands at `2 * word` (`symbolic.py` `get_size`; `llmemory.sizeof`).
/// Outer references `&&Bytes` and `*const *const Bytes` remain one word.
#[test]
fn foreign_instantiation_repr_c_nominal_dst_rawptr_is_two_words() {
    let tvar = serde_json::json!({"TypeVar": {"Bound": [0, 0]}});
    let c_repr = serde_json::json!({"repr_algo": "C", "align_modif": null, "transparent": false});
    let word = crate::layout::target_word_size() as u64;
    let bytes_adt = serde_json::json!({
        "Adt": {"id": 1, "builtin": null, "generics": empty_generics()}
    });
    let bytes_alias_adt = serde_json::json!({
        "Adt": {"id": 2, "builtin": null, "generics": empty_generics()}
    });
    let vtable_adt = serde_json::json!({
        "Adt": {"id": 3, "builtin": null, "generics": empty_generics()}
    });
    let bytes_decl = serde_json::json!({
        "def_id": 1,
        "item_meta": item_meta_json(&["fixture", "Bytes"], "", true),
        "kind": "Opaque",
        "ptr_metadata": "Length"
    });
    let alias_decl = serde_json::json!({
        "def_id": 2,
        "item_meta": item_meta_json(&["fixture", "BytesAlias"], "", true),
        "kind": {"Alias": bytes_adt},
        "ptr_metadata": "None"
    });
    let vtable_decl = serde_json::json!({
        "def_id": 3,
        "item_meta": item_meta_json(&["fixture", "VTableDst"], "", true),
        "kind": "Opaque",
        "ptr_metadata": {"VTable": {"id": 99, "builtin": null, "generics": empty_generics()}}
    });
    let make_llbc = |view_ty: serde_json::Value| {
        let pair_decl = serde_json::json!({
            "def_id": 0,
            "item_meta": item_meta_json(&["fixture", "Pair"], "", true),
            "kind": {"Struct": [
                {"name": "view", "ty": view_ty, "attr_info": null},
                {"name": "tail", "ty": tvar, "attr_info": null}
            ]},
            "layout": [{
                "key": charon_layout_key(),
                "value": {
                    "repr": c_repr,
                    "variant_layouts": [{
                        "field_offsets": [
                            {"chosen": null},
                            {"chosen": null}
                        ]
                    }]
                }
            }]
        });
        llbc_with_types(
            "fixture",
            vec![
                pair_decl,
                bytes_decl.clone(),
                alias_decl.clone(),
                vtable_decl.clone(),
            ],
            vec![],
        )
    };

    for (label, pointee) in [
        ("*const Bytes", bytes_adt.clone()),
        ("*const BytesAlias", bytes_alias_adt),
        ("*const VTableDst", vtable_adt),
    ] {
        let raw_ptr = serde_json::json!({"RawPtr": [pointee, "Shared"]});
        let llbc = make_llbc(raw_ptr.clone());
        let td = llbc.type_by_id(0).expect("Pair");
        let exact = super::super::foreign_instantiation_exact_layout(&llbc, td, &[usize_ty()], &[])
            .expect("repr(C) nominal DST raw pointer walks declaration order");
        assert_eq!(exact.field_offsets.get("view").copied(), Some(0), "{label}");
        assert_eq!(
            exact.field_offsets.type_size("view"),
            Some(2 * word),
            "{label} occupies two pointer words"
        );
        assert_eq!(
            exact.field_offsets.get("tail").copied(),
            Some(2 * word),
            "{label}: tail follows two-word fat pointer"
        );
        assert_eq!(exact.size, Some(3 * word), "{label}: total size");
        assert_eq!(exact.align, Some(word), "{label}: align");
        if word == 8 {
            assert_eq!(
                exact.field_offsets.get("tail").copied(),
                Some(16),
                "{label}"
            );
            assert_eq!(exact.size, Some(24), "{label}");
        }
        assert_eq!(
            super::mem_size_align(&llbc, &raw_ptr, &[], 0),
            None,
            "{label}: mem_size_align declines guessing one word for a fat pointer"
        );
    }

    for (label, outer_ptr) in [
        (
            "&&Bytes",
            serde_json::json!({
                "Ref": ["Erased", {"Ref": ["Erased", bytes_adt.clone(), "Shared"]}, "Shared"]
            }),
        ),
        (
            "*const *const Bytes",
            serde_json::json!({
                "RawPtr": [{"RawPtr": [bytes_adt, "Shared"]}, "Shared"]
            }),
        ),
    ] {
        let llbc = make_llbc(outer_ptr.clone());
        let td = llbc.type_by_id(0).expect("Pair");
        let exact = super::super::foreign_instantiation_exact_layout(&llbc, td, &[usize_ty()], &[])
            .expect("repr(C) outer pointer to fat pointer walks declaration order");
        assert_eq!(exact.field_offsets.get("view").copied(), Some(0), "{label}");
        assert_eq!(
            exact.field_offsets.get("tail").copied(),
            Some(word),
            "{label}: outer pointer to fat pointer is one word"
        );
        assert_eq!(exact.size, Some(2 * word), "{label}: total size");
        assert_eq!(
            super::mem_size_align(&llbc, &outer_ptr, &[], 0),
            Some((word, word)),
            "{label}: thin pointer is one target word"
        );
    }
}

/// `InheritFrom` pointer metadata (used by `Cell<T>`, `Mutex<R, T>`, tuples)
/// resolves through the ADT's substituted generic arguments so `*const Wrap<usize>`
/// stays one word while `*const Wrap<[u8]>`, `*const Wrap<Bytes>`, and `Box<Bytes>`
/// classify as fat pointers (`llmemory.sizeof`; `symbolic.py` `get_size`).
#[test]
fn json_ty_pointee_is_unsized_resolves_inherit_from_and_box() {
    let tvar0 = serde_json::json!({"TypeVar": {"Bound": [0, 0]}});
    let word = crate::layout::target_word_size() as u64;
    let bytes_decl = serde_json::json!({
        "def_id": 0,
        "item_meta": item_meta_json(&["fixture", "Bytes"], "", true),
        "kind": "Opaque",
        "ptr_metadata": "Length"
    });
    let wrap_decl = serde_json::json!({
        "def_id": 1,
        "item_meta": item_meta_json(&["fixture", "Wrap"], "", true),
        "kind": "Opaque",
        "ptr_metadata": {"InheritFrom": tvar0}
    });
    let llbc = llbc_with_types("fixture", vec![bytes_decl, wrap_decl], vec![]);

    let bytes_adt = serde_json::json!({
        "Adt": {"id": 0, "builtin": null, "generics": empty_generics()}
    });
    let slice_ty = serde_json::json!({"Slice": [scalar_ty("U8"), null]});
    let wrap_of = |inner: serde_json::Value| {
        serde_json::json!({
            "Adt": {
                "id": 1,
                "builtin": null,
                "generics": {"regions": [], "types": [inner], "const_generics": [], "trait_refs": []}
            }
        })
    };
    let raw_ptr = |pointee: serde_json::Value| serde_json::json!({"RawPtr": [pointee, "Shared"]});
    let box_of = |pointee: serde_json::Value| {
        serde_json::json!({
            "Adt": {
                "id": null,
                "builtin": "Box",
                "generics": {"regions": [], "types": [pointee], "const_generics": [], "trait_refs": []}
            }
        })
    };

    let thin_wrap = raw_ptr(wrap_of(usize_ty()));
    assert!(!super::tyref_is_fat_pointer_storage(
        &TyRef::Other(thin_wrap.clone().into()),
        &llbc
    ));
    assert_eq!(
        super::mem_size_align(&llbc, &thin_wrap, &[], 0),
        Some((word, word))
    );

    for fat_ty in [
        raw_ptr(wrap_of(slice_ty.clone())),
        raw_ptr(wrap_of(bytes_adt.clone())),
        raw_ptr(wrap_of(wrap_of(bytes_adt.clone()))),
        box_of(bytes_adt.clone()),
        box_of(wrap_of(slice_ty.clone())),
    ] {
        assert!(
            super::tyref_is_fat_pointer_storage(&TyRef::Other(fat_ty.clone().into()), &llbc),
            "expected fat pointer storage for {fat_ty}"
        );
    }
    assert!(!super::tyref_is_fat_pointer_storage(
        &TyRef::Other(box_of(wrap_of(usize_ty())).into()),
        &llbc
    ));

    // Nested generic substitution through `mem_size_align`: `*const Wrap<Wrap<T>>`.
    let nested_generic_ptr = raw_ptr(wrap_of(wrap_of(tvar0)));
    assert_eq!(
        super::mem_size_align(&llbc, &nested_generic_ptr, &[usize_ty()], 0),
        Some((word, word)),
        "T = usize keeps *const Wrap<Wrap<T>> one word"
    );
    assert_eq!(
        super::mem_size_align(&llbc, &nested_generic_ptr, &[bytes_adt], 0),
        None,
        "T = Bytes makes *const Wrap<Wrap<T>> a fat pointer"
    );

    // Builtin Tuple without a TypeDecl inherits unsizedness from its last element.
    let tuple_of = |elems: Vec<serde_json::Value>| {
        serde_json::json!({
            "Adt": {
                "id": null,
                "builtin": "Tuple",
                "generics": {"regions": [], "types": elems, "const_generics": [], "trait_refs": []}
            }
        })
    };
    assert!(!super::tyref_is_fat_pointer_storage(
        &TyRef::Other(raw_ptr(tuple_of(vec![scalar_ty("U64"), scalar_ty("U64")])).into()),
        &llbc
    ));
    assert!(super::tyref_is_fat_pointer_storage(
        &TyRef::Other(raw_ptr(tuple_of(vec![scalar_ty("U64"), slice_ty])).into()),
        &llbc
    ));
}

/// `#[repr(C, align(32))]` with one `u64` is size 32 align 32
/// (`instantiated_field_size_align`; `llmemory.sizeof`).
#[test]
fn foreign_instantiation_exact_layout_repr_c_align32() {
    let u64_ty = scalar_ty("U64");
    let c_repr = serde_json::json!({
        "repr_algo": "C",
        "align_modif": {"Align": 32},
        "transparent": false
    });
    let llbc = layout_struct_unresolved_offsets(&[("a", u64_ty)], c_repr);
    let td = llbc.type_by_id(0).expect("Pair");
    assert!(
        super::super::harvest_layout_for_target(td, &llbc, &super::layout_target()).is_none(),
        "unresolved offsets must decline layout_for_target"
    );
    let exact = super::super::foreign_instantiation_exact_layout(
        &llbc,
        td,
        &dummy_instantiation_subst(),
        &[],
    )
    .expect("repr(C, align(32)) walks declaration order");
    assert_eq!(exact.size, Some(32));
    assert_eq!(exact.align, Some(32));
    assert_eq!(exact.field_offsets.get("a").copied(), Some(0));
}

/// A sole foreign-triple layout row is not `llmemory.offsetof` of this
/// STRUCT (`has_layout_entry_for`; `register_alias_instantiation_layouts`).
#[test]
fn foreign_instantiation_exact_layout_ignores_foreign_triple_only() {
    let u64_ty = scalar_ty("U64");
    let rust_repr =
        serde_json::json!({"repr_algo": "Rust", "align_modif": null, "transparent": false});
    let llbc = layout_struct_llbc_foreign_to_target(
        &[("a", u64_ty)],
        rust_repr,
        Some(8),
        Some(8),
        Some(&[0]),
    );
    let td = llbc.type_by_id(0).expect("Pair");
    let target = super::layout_target();
    let foreign = layout_triple_other_than_target();
    assert_ne!(
        target,
        foreign.as_str(),
        "fixture layout key must differ from layout_target()"
    );
    if target.is_empty() {
        assert!(
            super::super::harvest_layout_for_target(td, &llbc, &target).is_none(),
            "empty TARGET: unresolved foreign offsets decline layout_for_target"
        );
    } else {
        assert!(
            super::super::harvest_layout_for_target(td, &llbc, &target).is_none(),
            "sole foreign-triple entry must not feed harvest_layout_for_target"
        );
        assert!(
            !td.has_layout_entry_for(&target),
            "foreign triple is not the target STRUCT"
        );
    }
    let exact = super::super::foreign_instantiation_exact_layout(
        &llbc,
        td,
        &dummy_instantiation_subst(),
        &[],
    );
    assert!(
        exact.is_none(),
        "foreign-triple-only entry must not publish, got {exact:?}"
    );
    if !target.is_empty() {
        let adt_ty = serde_json::json!({
            "Adt": {"id": 0, "builtin": null, "generics": empty_generics()}
        });
        assert_eq!(
            super::mem_size_align(&llbc, &adt_ty, &[], 0),
            None,
            "mem_size_align must not leak a sole foreign-triple layout"
        );
        assert_eq!(
            super::instantiated_field_size_align(&llbc, &adt_ty, &[], &[], 0),
            None,
            "instantiated_field_size_align must not leak a sole foreign-triple layout"
        );
    }
}

/// `repr(C) S<T> { a: T, b: u64 }` with `T` an 8-byte word records field
/// `a`'s own width (`symbolic.py` `get_field_token`), not the span to `b`.
#[test]
fn foreign_instantiation_repr_c_typevar_field_has_substituted_width() {
    let tvar = serde_json::json!({"TypeVar": {"Bound": [0, 0]}});
    let u64_ty = scalar_ty("U64");
    let c_repr = serde_json::json!({"repr_algo": "C", "align_modif": null, "transparent": false});
    let llbc = layout_struct_unresolved_offsets(&[("a", tvar), ("b", u64_ty.clone())], c_repr);
    let td = llbc.type_by_id(0).expect("Pair");
    let exact = super::super::foreign_instantiation_exact_layout(&llbc, td, &[u64_ty], &[])
        .expect("repr(C) TypeVar field walks declaration order");
    assert_eq!(
        exact.field_offsets.type_size("a"),
        Some(8),
        "substituted T = u64 is 8 bytes, not a type-variable unknown"
    );
    assert_eq!(exact.field_offsets.get("a").copied(), Some(0));
    assert_eq!(exact.field_offsets.get("b").copied(), Some(8));
}

/// `repr(C) S<T: Trait> { a: T::Assoc }` with `Assoc = u64`.
/// Declaration-order packing uses the instantiation's `trait_refs`
/// (`instantiated_field_size_align` `clauses`; `rclass.py`
/// `InstanceRepr._setup_repr`). Empty clauses leave the projection
/// unresolved (`llmemory.sizeof`).
#[test]
fn foreign_instantiation_repr_c_clause_assoc_has_exact_layout() {
    let u64_ty = scalar_ty("U64");
    let bool_ty = serde_json::json!({"Scalar": "Bool"});
    let assoc_ty = serde_json::json!({"TraitType": [
        {
                "kind": {"Clause": {"Bound": [0, 0]}},
                "trait_decl_ref": {"skip_binder": {"id": 0}}
            },
        0,
        mir_json::no_generics(),
    ]});
    let c_repr = serde_json::json!({"repr_algo": "C", "align_modif": null, "transparent": false});
    let binding = |ty: &serde_json::Value| {
        serde_json::json!({
            "kind": {"TraitType": [0, 0]},
            "skip_binder": {"value": ty}
        })
    };
    let impl_row = |ty: &serde_json::Value| {
        serde_json::json!({
            "impl_trait": {"id": 0, "generics": {"types": []}},
            "types": [binding(ty)],
            "implied_trait_refs": []
        })
    };
    let decl = serde_json::json!({
        "def_id": 0,
        "item_meta": item_meta_json(&["fixture", "Pair"], "", true),
        "kind": {"Struct": [{"name": "a", "ty": assoc_ty, "attr_info": null}]},
        "layout": [{
            "key": charon_layout_key(),
            "value": {
                "repr": c_repr,
                "variant_layouts": [{"field_offsets": [serde_json::json!({"chosen": null})]}]
            }
        }]
    });
    let llbc = llbc_with_types_impls(
        "fixture",
        vec![decl],
        vec![],
        vec![impl_row(&u64_ty), impl_row(&bool_ty)],
    );
    let td = llbc.type_by_id(0).expect("Pair");
    let subst = dummy_instantiation_subst();
    assert!(
        super::super::harvest_layout_for_target(td, &llbc, &super::layout_target()).is_none(),
        "unresolved offsets must decline layout_for_target"
    );
    assert!(
        super::super::foreign_instantiation_exact_layout(&llbc, td, &subst, &[]).is_none(),
        "empty trait_refs leave the clause projection unresolved"
    );
    let trait_refs = [serde_json::json!({
        "kind": {"TraitImpl": {"id": 0, "generics": mir_json::no_generics()}},
        "trait_decl_ref": {"skip_binder": {"id": 0}},
    })];
    let exact = super::super::foreign_instantiation_exact_layout(&llbc, td, &subst, &trait_refs)
        .expect("clause-bound Assoc = u64 walks declaration order");
    assert_eq!(exact.size, Some(8));
    assert_eq!(exact.align, Some(8));
    assert_eq!(exact.field_offsets.get("a").copied(), Some(0));
}

/// `#[repr(C, align(16))] S<T> { a: usize, b: usize, c: T }` with `T = u32`
/// and only a foreign-triple layout entry takes size/align from the
/// declaration walk, never the foreign TypeLayout (`llmemory.sizeof`).
#[test]
fn foreign_instantiation_repr_c_align16_size_from_declaration_walk() {
    let tvar = serde_json::json!({"TypeVar": {"Bound": [0, 0]}});
    let usize = usize_ty();
    let c_repr = serde_json::json!({
        "repr_algo": "C",
        "align_modif": {"Align": 16},
        "transparent": false
    });
    let llbc = layout_struct_llbc_foreign_to_target(
        &[("a", usize.clone()), ("b", usize), ("c", tvar)],
        c_repr,
        Some(48),
        Some(8),
        Some(&[0, 8, 16]),
    );
    let td = llbc.type_by_id(0).expect("Pair");
    let target = super::layout_target();
    let foreign = layout_triple_other_than_target();
    assert_ne!(
        target,
        foreign.as_str(),
        "fixture layout key must differ from layout_target()"
    );
    if !target.is_empty() {
        assert!(
            !td.has_layout_entry_for(&target),
            "foreign triple is not the target STRUCT"
        );
    }
    let exact =
        super::super::foreign_instantiation_exact_layout(&llbc, td, &[scalar_ty("U32")], &[])
            .expect("repr(C, align(16)) walks declaration order");
    let word = crate::layout::target_word_size() as u64;
    let end = 2 * word + 4;
    let expected_align = 16u64;
    let expected_size = (end + expected_align - 1) & !(expected_align - 1);
    assert_eq!(exact.align, Some(expected_align));
    assert_eq!(
        exact.size,
        Some(expected_size),
        "declaration-walk size (16 on 4-byte usize, 32 on 8-byte), not foreign 48"
    );
    assert_ne!(
        exact.size,
        Some(48),
        "must not take the foreign-triple size"
    );
    assert_eq!(exact.field_offsets.get("a").copied(), Some(0));
    assert_eq!(exact.field_offsets.get("b").copied(), Some(word));
    assert_eq!(exact.field_offsets.get("c").copied(), Some(2 * word));
}

/// `fold_op_list` keeps any operation it cannot prove safe. Fold a
/// const-struct local only when every use is a field read.
#[test]
fn const_struct_fold_requires_field_reads_only() {
    use majit_charon_reader::ullbc::Unstructured;
    let span = || {
        serde_json::json!({
            "data": {"file_id": 0, "beg": {"line": 0, "col": 0}, "end": {"line": 0, "col": 0}},
            "generated_from_span": null
        })
    };
    let ty = || serde_json::json!({"Deduplicated": 0});
    let place_local = |i: u64| serde_json::json!({"kind": {"Local": i}, "ty": ty()});
    let field_place = |i: u64, idx: u64| {
        serde_json::json!({
            "kind": {"Projection": [place_local(i), {"Field": [null, idx]}]},
            "ty": ty()
        })
    };
    let local = |i: u64| serde_json::json!({"index": i, "name": null, "span": span(), "ty": ty()});
    let stmt = |kind: serde_json::Value| serde_json::json!({"kind": kind, "comments_before": [], "span": span()});
    let body_of = |extra: Vec<serde_json::Value>| -> Unstructured {
        let mut statements = vec![stmt(serde_json::json!({
            "Assign": [place_local(1), {"Use": [{"Const": null}, "No"]}]
        }))];
        statements.extend(extra);
        let body_json = serde_json::json!({
            "span": span(),
            "locals": {"arg_count": 0, "locals": [local(0), local(1), local(2)]},
            "body": [{
                "statements": statements,
                "terminator": {"kind": "Return"}
            }]
        });
        serde_json::from_value(body_json).expect("fixture Unstructured parses")
    };
    let llbc = fixture_llbc();
    let accepts = |body: &Unstructured, dest: usize| {
        super::const_struct_uses_are_field_reads(&llbc, body, dest)
    };

    let reads = body_of(vec![stmt(serde_json::json!({
        "Assign": [place_local(2), {"Use": [{"Read": field_place(1, 0)}, "No"]}]
    }))]);
    assert!(accepts(&reads, 1), "field reads only");

    let store = body_of(vec![stmt(serde_json::json!({
        "Assign": [field_place(1, 0), {"Use": [{"Read": place_local(2)}, "No"]}]
    }))]);
    assert!(!accepts(&store, 1), "projected store");

    let address = body_of(vec![stmt(serde_json::json!({
        "Assign": [place_local(2), {
            "Ref": {"place": place_local(1), "kind": "Shared", "ptr_metadata": null}
        }]
    }))]);
    assert!(!accepts(&address, 1), "address-taking");

    let whole = body_of(vec![stmt(serde_json::json!({
        "Assign": [place_local(2), {"Discriminant": place_local(1)}]
    }))]);
    assert!(!accepts(&whole, 1), "whole-value consumer");

    let copy_then_field = body_of(vec![
        stmt(serde_json::json!({
            "Assign": [place_local(2), {"Use": [{"Read": place_local(1)}, "No"]}]
        })),
        stmt(serde_json::json!({
            "Assign": [place_local(0), {"Use": [{"Read": field_place(2, 0)}, "No"]}]
        })),
    ]);
    assert!(
        accepts(&copy_then_field, 1),
        "single-assignment copy then field read"
    );

    let copy_to_ret = body_of(vec![stmt(serde_json::json!({
        "Assign": [place_local(0), {"Use": [{"Read": place_local(1)}, "No"]}]
    }))]);
    assert!(
        !accepts(&copy_to_ret, 1),
        "copy to the return place is a whole-value consumer"
    );

    assert!(
        !accepts(&reads, 0),
        "return place is a whole-value consumer"
    );
}

fn graph_str_consts(graph: &crate::model::FunctionGraph) -> Vec<String> {
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter_map(|op| match &op.kind {
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } if segments.first().map(String::as_str) == Some("__str_const") => {
                segments.get(1).cloned()
            }
            _ => None,
        })
        .collect()
}

fn str_ref_ty() -> serde_json::Value {
    serde_json::json!({"Ref": ["Erased", {"Adt": {"builtin": "Str", "generics": empty_generics()}}, "Shared"]})
}

fn str_literal_init_body(text: &str) -> serde_json::Value {
    let ty = str_ref_ty();
    serde_json::json!({"Unstructured": {
        "span": span_json(),
        "locals": {"arg_count": 0, "locals": [
            {"index": 0, "name": null, "span": span_json(), "ty": ty}
        ]},
        "body": [{
            "statements": [{
                "span": span_json(),
                "kind": {"Assign": [
                    {"kind": {"Local": 0}, "ty": ty},
                    {"Use": [{"Const": [{"Str": text}, ty]}, "No"]}
                ]}
            }],
            "kind": "Regular",
            "terminator": {"span": span_json(), "kind": "Return"}
        }]
    }})
}

fn str_init_fun(def_id: u64, path: &[&str], body: serde_json::Value) -> serde_json::Value {
    let ty = str_ref_ty();
    serde_json::json!({
        "def_id": def_id,
        "item_meta": item_meta_json(path, "", true),
        "signature": mir_json::signature(serde_json::json!([]), &ty),
        "src": {"GlobalInitializer": {"id": def_id}},
        "body": body,
    })
}

fn named_str_const_global(
    def_id: u64,
    path: &[&str],
    source_text: &str,
    is_local: bool,
    init: u64,
) -> serde_json::Value {
    let ty = str_ref_ty();
    serde_json::json!({
        "def_id": def_id,
        "item_meta": item_meta_json(path, source_text, is_local),
        "global_kind": "NamedConst",
        "ty": ty,
        "value": {"Value": [0, [{"Call": [{"kind": {"Fun": init}, "generics": empty_generics()}, []]}, ty]]}
    })
}

fn str_reader_fun(path: &[&str], global_id: u64) -> serde_json::Value {
    let ty = str_ref_ty();
    serde_json::json!({
        "def_id": 0,
        "item_meta": item_meta_json(path, "", true),
        "signature": {"is_unsafe": false, "inputs": [], "output": ty},
        "body": {"Unstructured": {
            "span": span_json(),
            "locals": {"arg_count": 0, "locals": [
                {"index": 0, "name": null, "span": span_json(), "ty": ty}
            ]},
            "body": [{
                "statements": [{
                    "span": span_json(),
                    "kind": {"Assign": [
                        {"kind": {"Local": 0}, "ty": ty},
                        {"Use": [{"Read": {
                            "kind": {"Global": {"generics": empty_generics(), "id": global_id}},
                            "ty": ty
                        }}, "No"]}
                    ]}
                }],
                "kind": "Regular",
                "terminator": {"span": span_json(), "kind": "Return"}
            }]
        }}
    })
}

fn bool_scalar_ty() -> serde_json::Value {
    serde_json::json!({"Scalar": "Bool"})
}

fn anon_str_global(def_id: u64, leaf: &str, text: &str) -> serde_json::Value {
    let ty = str_ref_ty();
    serde_json::json!({
        "def_id": def_id,
        "item_meta": item_meta_json(&["fixture", leaf], "", true),
        "global_kind": "AnonConst",
        "ty": ty,
        "value": {"Value": [1, [{"Str": text}, ty]]}
    })
}

fn cfg_if_str_const_llbc(windows: bool) -> majit_charon_reader::Llbc {
    let str_ty = str_ref_ty();
    let bool_ty = bool_scalar_ty();
    let empty = empty_generics();
    let place =
        |i: u64, ty: &serde_json::Value| serde_json::json!({"kind": {"Local": i}, "ty": ty});
    let global_place = |id: u64| {
        serde_json::json!({
            "kind": {"Global": {"generics": empty, "id": id}},
            "ty": str_ty
        })
    };
    let init = serde_json::json!({
        "def_id": 1,
        "item_meta": item_meta_json(&["fixture", "FS"], "", true),
        "signature": {"is_unsafe": false, "inputs": [], "output": str_ty},
        "src": {"GlobalInitializer": {"id": 1}},
        "body": {"Unstructured": {
            "span": span_json(),
            "locals": {"arg_count": 0, "locals": [
                {"index": 0, "name": null, "span": span_json(), "ty": str_ty},
                {"index": 1, "name": null, "span": span_json(), "ty": bool_ty}
            ]},
            "body": [
                {
                    "statements": [{
                        "span": span_json(),
                        "kind": {"Assign": [
                            place(1, &bool_ty),
                            {"Use": [{"Const": [{"Bool": windows}, bool_ty]}, "No"]}
                        ]}
                    }],
                    "kind": "Regular",
                    "terminator": {"span": span_json(), "kind": {"Switch": {
                        "discr": {"Read": place(1, &bool_ty)},
                        "targets": {"If": [1, 2]}
                    }}}
                },
                {
                    "statements": [{
                        "span": span_json(),
                        "kind": {"Assign": [
                            place(0, &str_ty),
                            {"Ref": {"place": global_place(2), "kind": "Shared", "ptr_metadata": null}}
                        ]}
                    }],
                    "kind": "Regular",
                    "terminator": {"span": span_json(), "kind": "Return"}
                },
                {
                    "statements": [{
                        "span": span_json(),
                        "kind": {"Assign": [
                            place(0, &str_ty),
                            {"Ref": {"place": global_place(3), "kind": "Shared", "ptr_metadata": null}}
                        ]}
                    }],
                    "kind": "Regular",
                    "terminator": {"span": span_json(), "kind": "Return"}
                }
            ]
        }}
    });
    let reader = serde_json::json!({
        "def_id": 0,
        "item_meta": item_meta_json(&["fixture", "read_fs"], "", true),
        "signature": {"is_unsafe": false, "inputs": [], "output": str_ty},
        "body": {"Unstructured": {
            "span": span_json(),
            "locals": {"arg_count": 0, "locals": [
                {"index": 0, "name": null, "span": span_json(), "ty": str_ty}
            ]},
            "body": [{
                "statements": [{
                    "span": span_json(),
                    "kind": {"Assign": [
                        {"kind": {"Local": 0}, "ty": str_ty},
                        {"Use": [{"Read": {
                            "kind": {"Global": {"generics": empty_generics(), "id": 1}},
                            "ty": str_ty
                        }}, "No"]}
                    ]}
                }],
                "kind": "Regular",
                "terminator": {"span": span_json(), "kind": "Return"}
            }]
        }}
    });
    let named = serde_json::json!({
        "def_id": 1,
        "item_meta": item_meta_json(
            &["fixture", "FS"],
            "pub(crate) const FS: &str = if cfg!(windows) { \"surrogatepass\" } else { \"surrogateescape\" };",
            true
        ),
        "global_kind": "NamedConst",
        "ty": str_ty,
        "value": {"Value": [0, [{"Call": [{"kind": {"Fun": 1}, "generics": empty_generics()}, []]}, str_ty]]}
    });
    llbc_with_types_funs_globals(
        "fixture",
        vec![],
        vec![reader, init],
        vec![
            serde_json::Value::Null,
            named,
            anon_str_global(2, "promoted_pass", "surrogatepass"),
            anon_str_global(3, "promoted_escape", "surrogateescape"),
        ],
    )
}

/// A `const NAME: &str = if cfg!(..) { a } else { b }` initializer is
/// a Switch on a bool plus `&Global` of an AnonConst string. The value
/// is in the LLBC init body (`const_eval_init_body`).
#[test]
fn named_const_cfg_if_str_folds_false_branch() {
    super::register_foldable_const_lits(Vec::new());
    let llbc = cfg_if_str_const_llbc(false);
    let init = llbc
        .fn_by_id(1)
        .and_then(|fd| fd.unstructured())
        .expect("init body");
    let op = super::const_eval_init_body(&llbc, &init).expect("cfg-if &str folds");
    match op {
        OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            ..
        } => assert_eq!(
            segments,
            vec!["__str_const".to_string(), "surrogateescape".to_string()]
        ),
        other => panic!("expected __str_const, got {other:?}"),
    }
    let graph = super::lower_function(&llbc, "read_fs").expect("cfg-if &str lowers");
    assert_eq!(
        graph_str_consts(&graph),
        vec!["surrogateescape".to_string()]
    );
    assert_eq!(
        nullary_calls_ending(&graph, "FS"),
        0,
        "cfg-if &str must not residualize: {graph:?}"
    );
}

#[test]
fn named_const_cfg_if_str_folds_true_branch() {
    super::register_foldable_const_lits(Vec::new());
    let llbc = cfg_if_str_const_llbc(true);
    let graph = super::lower_function(&llbc, "read_fs").expect("cfg-if &str lowers");
    assert_eq!(graph_str_consts(&graph), vec!["surrogatepass".to_string()]);
    assert_eq!(nullary_calls_ending(&graph, "FS"), 0);
}

fn bitflags_adt(id: u64) -> serde_json::Value {
    serde_json::json!({
        "Adt": {
            "id": id,
            "builtin": null,
            "generics": empty_generics()
        }
    })
}

fn bitflags_tuple_field(ty: serde_json::Value) -> serde_json::Value {
    serde_json::json!({
        "name": "_0",
        "is_positional": true,
        "ty": ty,
        "attr_info": null
    })
}

fn bitflags_layout(transparent: bool) -> serde_json::Value {
    serde_json::json!([{
        "key": "fixture-target",
        "value": {
            "repr": {
                "repr_algo": "Rust",
                "align_modif": null,
                "transparent": transparent
            },
            "variant_layouts": [{"field_offsets": [{"chosen": 0}]}]
        }
    }])
}

fn bitflags_struct(
    def_id: u64,
    path: &[&str],
    field_ty: serde_json::Value,
    transparent: bool,
) -> serde_json::Value {
    serde_json::json!({
        "def_id": def_id,
        "item_meta": item_meta_json(path, "", false),
        "kind": {"Struct": [bitflags_tuple_field(field_ty)]},
        "layout": bitflags_layout(transparent)
    })
}

fn bitflags_from_bits_retain_fun(
    def_id: u64,
    path: &[&str],
    bits_ty: &serde_json::Value,
    self_ty: &serde_json::Value,
    self_adt_id: u64,
    inner_call: Option<(u64, serde_json::Value)>,
) -> serde_json::Value {
    let return_bb = if inner_call.is_some() { 1u64 } else { 0 };
    let unwind_bb = if inner_call.is_some() { 2u64 } else { 1 };
    let mut locals = vec![
        serde_json::json!({"index": 0, "name": null, "span": span_json(), "ty": self_ty, "mutable": true}),
        serde_json::json!({"index": 1, "name": "bits", "span": span_json(), "ty": bits_ty, "mutable": false}),
    ];
    let mut entry_stmts =
        vec![serde_json::json!({"span": span_json(), "kind": {"StorageLive": 0}})];
    let mut body = Vec::new();
    if let Some((inner_id, inner_ty)) = inner_call {
        locals.push(serde_json::json!({
            "index": 2, "name": null, "span": span_json(), "ty": inner_ty, "mutable": true
        }));
        entry_stmts.push(serde_json::json!({"span": span_json(), "kind": {"StorageLive": 2}}));
        body.push(mir_json::block(
            span_json(),
            &entry_stmts,
            serde_json::json!({"Call": {
                "call": {
                    "func": mir_json::fun(&inner_id, empty_generics()),
                    "args": [{"Read": {"kind": {"Local": 1}, "ty": bits_ty}}],
                    "safety": "Inherit",
                },
                "dest": {"kind": {"Local": 2}, "ty": inner_ty},
                "target": return_bb,
                "on_unwind": unwind_bb,
            }}),
        ));
        body.push(mir_json::block(
            span_json(),
            serde_json::json!([{
                "span": span_json(),
                "kind": {"Assign": [
                    {"kind": {"Local": 0}, "ty": self_ty},
                    {"Aggregate": [
                        {"Adt": [self_adt_id, null, null]},
                        [{"Move": {"kind": {"Local": 2}, "ty": inner_ty}}]
                    ]}
                ]}
            }]),
            "Return",
        ));
        body.push(serde_json::json!({
            "statements": [],
            "kind": "Cleanup",
            "terminator": {"span": span_json(), "kind": "UnwindResume"}
        }));
    } else {
        entry_stmts.push(serde_json::json!({
            "span": span_json(),
            "kind": {"Assign": [
                {"kind": {"Local": 0}, "ty": self_ty},
                {"Aggregate": [
                    {"Adt": [self_adt_id, null, null]},
                    [{"Read": {"kind": {"Local": 1}, "ty": bits_ty}}]
                ]}
            ]}
        }));
        body.push(mir_json::block(span_json(), &entry_stmts, "Return"));
    }
    serde_json::json!({
        "def_id": def_id,
        "item_meta": item_meta_json(path, "", false),
        "signature": mir_json::signature(serde_json::json!([bits_ty]), &self_ty),
        "src": {"InherentImpl": {"self_ty": self_ty}},
        "body": mir_json::unstructured(span_json(), 1, &locals, &body),
    })
}

/// `bitflags!` associated const: init `Call`s `from_bits_retain(1)`,
/// which Aggregates a `repr(transparent)` bits carrier and then a
/// public wrapper whose layout records `transparent: false`.
fn bitflags_from_bits_retain_llbc() -> Llbc {
    let bits_ty = u32_ty();
    let inner_ty = bitflags_adt(0);
    let flags_ty = bitflags_adt(1);
    let inner = bitflags_struct(
        0,
        &["fixture", "flags", "InternalBitFlags"],
        bits_ty.clone(),
        true,
    );
    let flags = bitflags_struct(1, &["fixture", "flags", "Flags"], inner_ty.clone(), false);
    let inner_fbr = bitflags_from_bits_retain_fun(
        1,
        &["fixture", "flags", "InternalBitFlags", "from_bits_retain"],
        &bits_ty,
        &inner_ty,
        0,
        None,
    );
    let flags_fbr = bitflags_from_bits_retain_fun(
        2,
        &["fixture", "flags", "<Impl>", "from_bits_retain"],
        &bits_ty,
        &flags_ty,
        1,
        Some((1, inner_ty)),
    );
    let prefix_init = serde_json::json!({
        "def_id": 3,
        "item_meta": item_meta_json(
            &["fixture", "flags", "<Impl>", "PREFIX"],
            "",
            false
        ),
        "signature": mir_json::signature(serde_json::json!([]), &flags_ty),
        "src": {"GlobalInitializer": {"id": 1}},
        "body": mir_json::unstructured(
            span_json(),
            0,
            serde_json::json!([
                {"index": 0, "name": null, "span": span_json(), "ty": flags_ty, "mutable": true}
            ]),
            serde_json::json!([
                mir_json::block(
                    span_json(),
                    serde_json::json!([
                    {"span": span_json(), "kind": {"StorageLive": 0}}
                ]),
                    serde_json::json!({"Call": {
                        "call": {
                            "func": mir_json::fun(2, empty_generics()),
                            "args": [{"Const": unsigned_const("U32", "1")}],
                            "safety": "Inherit",
                        },
                        "dest": {"kind": {"Local": 0}, "ty": flags_ty},
                        "target": 1,
                        "on_unwind": 2,
                    }}),
                ),
                mir_json::block(span_json(), serde_json::json!([]), "Return"),
                {
                "statements": [],
                "kind": "Cleanup",
                "terminator": {"span": span_json(), "kind": "UnwindResume"}
            },
            ]),
        ),
    });
    let reader = serde_json::json!({
        "def_id": 0,
        "item_meta": item_meta_json(&["fixture", "read_prefix"], "", true),
        "signature": {"is_unsafe": false, "inputs": [], "output": flags_ty},
        "body": {"Unstructured": {
            "span": span_json(),
            "locals": {"arg_count": 0, "locals": [
                {"index": 0, "name": null, "span": span_json(), "ty": flags_ty}
            ]},
            "body": [{
                "statements": [{
                    "span": span_json(),
                    "kind": {"Assign": [
                        {"kind": {"Local": 0}, "ty": flags_ty},
                        {"Use": [{"Read": {
                            "kind": {"Global": {"generics": empty_generics(), "id": 1}},
                            "ty": flags_ty
                        }}, "No"]}
                    ]}
                }],
                "kind": "Regular",
                "terminator": {"span": span_json(), "kind": "Return"}
            }]
        }}
    });
    let named = serde_json::json!({
        "def_id": 1,
        "item_meta": item_meta_json(
            &["fixture", "flags", "<Impl>", "PREFIX"],
            "const PREFIX: Self = Self::from_bits_retain(1);",
            false
        ),
        "global_kind": "NamedConst",
        "ty": flags_ty,
        "value": {"Value": [0, [{"Call": [{"kind": {"Fun": 3}, "generics": empty_generics()}, []]}, flags_ty]]}
    });
    llbc_with_types_funs_globals(
        "fixture",
        vec![inner, flags],
        vec![reader, inner_fbr, flags_fbr, prefix_init],
        vec![serde_json::Value::Null, named],
    )
}

#[test]
fn const_eval_init_body_folds_bitflags_from_bits_retain_newtype() {
    super::register_foldable_const_lits(Vec::new());
    let llbc = bitflags_from_bits_retain_llbc();
    let init = llbc
        .fn_by_id(3)
        .and_then(|fd| fd.unstructured())
        .expect("PREFIX init body");
    let op = super::const_eval_init_body(&llbc, &init)
        .expect("from_bits_retain newtype Aggregate folds");
    assert!(
        matches!(op, OpKind::ConstUInt(1)),
        "PREFIX is bits 1, got {op:?}"
    );
    let harvested = super::harvest_named_const_folds(&llbc);
    assert_eq!(
        harvested.get("fixture::flags::<Impl>::PREFIX"),
        Some(&Some(OpKind::ConstUInt(1))),
        "harvest must see the folded PREFIX: {harvested:?}"
    );
    let graph = super::lower_function(&llbc, "read_prefix").expect("PREFIX global read lowers");
    assert!(
        matches!(
            graph
                .blocks
                .iter()
                .flat_map(|block| &block.operations)
                .find(|op| matches!(op.kind, OpKind::ConstUInt(1))),
            Some(_)
        ),
        "the global-place lane must emit ConstUInt(1); graph={graph:?}"
    );
    assert_eq!(
        nullary_calls_ending(&graph, "PREFIX"),
        0,
        "PREFIX must not residualize: {graph:?}"
    );
}

/// `const UNDERSCORE: u32 = '_' as u32` is `_0 = UnaryOp(Cast(Scalar(U32)),
/// Const(Char('_'))); Return`. The Char operand folds to its code point
/// before the dest-only cast + destination narrowing.
#[test]
fn const_eval_init_body_folds_char_underscore_as_u32() {
    let path = ["fixture", "UNDERSCORE"];
    let llbc = const_artifact(
        "fixture",
        serde_json::json!([null, init_fun(1, &path, char_as_u32_init_body("_"))]),
        serde_json::json!([null]),
    );
    let init = llbc
        .fn_by_id(1)
        .and_then(|fd| fd.unstructured())
        .expect("init body");
    let op = super::const_eval_init_body(&llbc, &init).expect("'_' as u32 folds");
    assert!(
        matches!(op, OpKind::ConstUInt(95)),
        "'_' as u32 is 95, got {op:?}"
    );
}

#[test]
fn const_eval_init_body_refuses_char_field_aggregate() {
    let char_ty = serde_json::json!({"Scalar": "Char"});
    let holder_ty = bitflags_adt(0);
    let holder = bitflags_struct(0, &["fixture", "Holder"], char_ty.clone(), false);
    let init_fun = serde_json::json!({
        "def_id": 1,
        "item_meta": item_meta_json(&["fixture", "H"], "", true),
        "signature": {"is_unsafe": false, "inputs": [], "output": holder_ty},
        "src": {"GlobalInitializer": {"id": 1}},
        "body": {"Unstructured": {
            "span": span_json(),
            "locals": {"arg_count": 0, "locals": [
                {"index": 0, "name": null, "span": span_json(), "ty": holder_ty}
            ]},
            "body": [{
                "statements": [{
                    "span": span_json(),
                    "kind": {"Assign": [
                        {"kind": {"Local": 0}, "ty": holder_ty},
                        {"Aggregate": [
                            {"Adt": [0, null, null]},
                            [{"Const": [{"Char": "_"}, char_ty]}]
                        ]}
                    ]}
                }],
                "kind": "Regular",
                "terminator": {"span": span_json(), "kind": "Return"}
            }]
        }}
    });
    let llbc = llbc_with_types_funs_globals(
        "fixture",
        vec![holder],
        vec![serde_json::Value::Null, init_fun],
        vec![],
    );
    let init = llbc
        .fn_by_id(1)
        .and_then(|fd| fd.unstructured())
        .expect("init body");
    assert!(super::const_eval_init_body(&llbc, &init).is_none());
}

#[test]
fn decode_const_lit_str() {
    let llbc = empty_llbc();
    let str_expr = serde_json::json!([{"Str": "utf-8"}, str_ref_ty()]);
    assert!(matches!(
        super::decode_const_lit(&llbc, &str_expr),
        Some(ConstLit::Str(s)) if s == "utf-8"
    ));
}

fn unresolved_repr_c_layout(align_modif: serde_json::Value) -> serde_json::Value {
    serde_json::json!([{
        "key": "fixture-target",
        "value": {
            "repr": {
                "repr_algo": "C",
                "align_modif": align_modif,
                "transparent": false
            },
            "variant_layouts": []
        }
    }])
}

fn generic_repr_c_adt_node(id: u64, type_args: Vec<serde_json::Value>) -> serde_json::Value {
    serde_json::json!({
        "Adt": {
            "id": id,
            "generics": {
                "regions": [],
                "types": type_args,
                "const_generics": [],
                "trait_refs": []
            }
        }
    })
}

/// Unresolved `repr(C)` `{ tag: u8, ptr: *const [T] }` with sized `T`.
/// A one-word RawPtr would size as (16, 8) on lp64; the fat pointee
/// must decline (`llmemory.sizeof`) or report the two-word C size.
#[test]
fn generic_repr_c_unsized_pointer_field_is_not_thin() {
    let typevar = serde_json::json!({"TypeVar": {"Bound": [0, 0]}});
    let u8_ty = scalar_ty("U8");
    let slice_ptr = serde_json::json!({
        "RawPtr": [{"Slice": [typevar, null]}, "Const"]
    });
    let decl = serde_json::json!({
        "def_id": 0,
        "item_meta": interior_meta(&["fixture", "FatPair"], true),
        "kind": {"Struct": [
            {"name": "tag", "ty": u8_ty.clone(), "attr_info": null},
            {"name": "ptr", "ty": slice_ptr, "attr_info": null}
        ]},
        "layout": unresolved_repr_c_layout(serde_json::Value::Null)
    });
    let llbc = llbc_with_types("fixture", vec![decl], vec![]);
    let node = generic_repr_c_adt_node(0, vec![u8_ty]);
    let sized = super::instantiated_field_size_align(&llbc, &node, &[], &[], 0);
    assert_ne!(
        sized,
        Some((16, 8)),
        "a *const [T] field must not size as a thin pointer: {sized:?}"
    );
    if crate::layout::target_word_size() == 8 {
        assert!(
            sized.is_none() || sized == Some((24, 8)),
            "lp64 fat-pointer field is residual or (24, 8), got {sized:?}"
        );
    }
}

/// Unresolved `repr(C, align(64))` `{ value: T }` with `T = u8`.
/// Field offsets ignore Align; the C size / stride is 64.
#[test]
fn generic_repr_c_align_64_u8_is_64() {
    let typevar = serde_json::json!({"TypeVar": {"Bound": [0, 0]}});
    let u8_ty = scalar_ty("U8");
    let decl = serde_json::json!({
        "def_id": 0,
        "item_meta": interior_meta(&["fixture", "Aligned"], true),
        "kind": {"Struct": [
            {"name": "value", "ty": typevar, "attr_info": null}
        ]},
        "layout": unresolved_repr_c_layout(serde_json::json!({"Align": 64}))
    });
    let llbc = llbc_with_types("fixture", vec![decl], vec![]);
    let node = generic_repr_c_adt_node(0, vec![u8_ty]);
    assert_eq!(
        super::instantiated_field_size_align(&llbc, &node, &[], &[], 0),
        Some((64, 64))
    );
}

/// Generic `{u64, u64, T}` `repr(C)` whose layout offsets are unresolved.
/// `Align` does not change field offsets (`llmemory.offsetof`).
#[test]
fn generic_repr_c_index_pair_field_offset() {
    let u64_ty = scalar_ty("U64");
    let typevar = serde_json::json!({"TypeVar": {"Bound": [0, 0]}});
    let inner = serde_json::json!({
        "def_id": 0,
        "item_meta": interior_meta(&["alloc", "sync", "Inner"], true),
        "kind": {"Struct": [
            {"name": "a", "ty": u64_ty.clone(), "attr_info": null},
            {"name": "b", "ty": u64_ty.clone(), "attr_info": null},
            {"name": "payload", "ty": typevar, "attr_info": null}
        ]},
        "layout": unresolved_repr_c_layout(serde_json::json!({"Align": 2}))
    });
    let wide = serde_json::json!({
        "def_id": 1,
        "item_meta": interior_meta(&["fixture", "Wide"], true),
        "kind": {"Struct": [
            {"name": "pad", "ty": u64_ty.clone(), "attr_info": null}
        ]},
        "layout": [{
            "key": "fixture-target",
            "value": {
                "size": 32,
                "align": 32,
                "variant_layouts": [{"field_offsets": [0]}],
                "repr": {"repr_algo": "C", "align_modif": null, "transparent": false}
            }
        }]
    });
    let llbc = llbc_with_types("fixture", vec![inner, wide], vec![]);
    let decl = llbc.type_by_id(0).expect("Inner decl");
    assert_eq!(
        super::repr_c_struct_field_offset(&llbc, decl, &[u64_ty], 2),
        Some(16)
    );
    assert_eq!(
        super::repr_c_struct_field_offset(&llbc, decl, &[interior_adt(1)], 2),
        Some(32)
    );
}

fn item_meta_idents(segs: &[(&str, u64)], source_text: &str, is_local: bool) -> serde_json::Value {
    serde_json::json!({
        "name": segs.iter().map(|(ident, n)| serde_json::json!({"Ident": [ident, n]})).collect::<Vec<_>>(),
        "span": span_json(),
        "source_text": source_text,
        "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
        "is_local": is_local
    })
}

fn named_field(name: &str, ty: serde_json::Value) -> serde_json::Value {
    serde_json::json!({
        "name": name,
        "is_positional": false,
        "ty": ty,
        "attr_info": null
    })
}

fn pair_adt(id: u64) -> serde_json::Value {
    serde_json::json!({
        "Adt": {
            "id": id,
            "builtin": null,
            "generics": empty_generics()
        }
    })
}

fn pair_slice_ty(pair_ty: &serde_json::Value) -> serde_json::Value {
    serde_json::json!({"Ref": ["Erased", {"Slice": [pair_ty, null]}, "Shared"]})
}

fn pair_new_fun(
    def_id: u64,
    pair_ty: &serde_json::Value,
    bits_ty: &serde_json::Value,
    bits_adt_id: u64,
    pair_adt_id: u64,
    with_body: bool,
) -> serde_json::Value {
    let name_ty = str_ref_ty();
    let bits_word = u32_ty();
    let body = if with_body {
        serde_json::json!({"Unstructured": {
            "span": span_json(),
            "locals": {"arg_count": 2, "locals": [
                {"index": 0, "name": null, "span": span_json(), "ty": pair_ty, "mutable": true},
                {"index": 1, "name": "name", "span": span_json(), "ty": name_ty, "mutable": false},
                {"index": 2, "name": "value", "span": span_json(), "ty": bits_word, "mutable": false},
                {"index": 3, "name": null, "span": span_json(), "ty": bits_ty, "mutable": true}
            ]},
            "body": [{
                "statements": [
                    {"span": span_json(), "kind": {"StorageLive": 0}},
                    {"span": span_json(), "kind": {"StorageLive": 3}},
                    {"span": span_json(), "kind": {"Assign": [
                        {"kind": {"Local": 3}, "ty": bits_ty},
                        {"Aggregate": [
                            {"Adt": [bits_adt_id, null, null]},
                            [{"Read": {"kind": {"Local": 2}, "ty": bits_word}}]
                        ]}
                    ]}},
                    {"span": span_json(), "kind": {"Assign": [
                        {"kind": {"Local": 0}, "ty": pair_ty},
                        {"Aggregate": [
                            {"Adt": [pair_adt_id, null, null]},
                            [
                                {"Read": {"kind": {"Local": 1}, "ty": name_ty}},
                                {"Move": {"kind": {"Local": 3}, "ty": bits_ty}}
                            ]
                        ]}
                    ]}}
                ],
                "kind": "Regular",
                "terminator": {"span": span_json(), "kind": "Return"}
            }]
        }})
    } else {
        serde_json::json!("Opaque")
    };
    serde_json::json!({
        "def_id": def_id,
        "item_meta": item_meta_json(&["fixture", "pair", "Pair", "new"], "", false),
        "signature": mir_json::signature(serde_json::json!([name_ty, bits_word]), &pair_ty),
        "src": {"InherentImpl": {"self_ty": pair_ty}},
        "body": body,
    })
}

fn pair_slice_init_fun(
    def_id: u64,
    pair_ty: &serde_json::Value,
    slice_ty: &serde_json::Value,
    new_id: u64,
) -> serde_json::Value {
    let array_ty = serde_json::json!({"Array": [pair_ty, 3, null]});
    let array_ref_ty = serde_json::json!({"Ref": ["Erased", array_ty.clone(), "Shared"]});
    let name_ty = str_ref_ty();
    let call_new = |name: &str, bits: &str, dest: u64, target: u64| {
        mir_json::block(
            span_json(),
            serde_json::json!([{"span": span_json(), "kind": {"StorageLive": dest}}]),
            serde_json::json!({"Call": {
                "call": {
                    "func": mir_json::fun(&new_id, empty_generics()),
                    "args": [
                        {"Const": [{"Str": name}, name_ty.clone()]},
                        {"Const": unsigned_const("U32", bits)}
                    ],
                    "safety": "Inherit",
                },
                "dest": {"kind": {"Local": dest}, "ty": pair_ty},
                "target": target,
                "on_unwind": 4,
            }}),
        )
    };
    serde_json::json!({
        "def_id": def_id,
        "item_meta": item_meta_json(&["fixture", "pair", "<Impl>", "PAIRS"], "", false),
        "signature": {"is_unsafe": false, "inputs": [], "output": slice_ty},
        "src": {"GlobalInitializer": {"id": 1}},
        "body": {"Unstructured": {
            "span": span_json(),
            "locals": {"arg_count": 0, "locals": [
                {"index": 0, "name": null, "span": span_json(), "ty": slice_ty, "mutable": true},
                {"index": 1, "name": null, "span": span_json(), "ty": pair_ty, "mutable": true},
                {"index": 2, "name": null, "span": span_json(), "ty": pair_ty, "mutable": true},
                {"index": 3, "name": null, "span": span_json(), "ty": pair_ty, "mutable": true},
                {"index": 4, "name": null, "span": span_json(), "ty": array_ty, "mutable": true},
                {"index": 5, "name": null, "span": span_json(), "ty": array_ref_ty, "mutable": true}
            ]},
            "body": [
                call_new("a", "1", 1, 1),
                call_new("b", "2", 2, 2),
                call_new("c", "4", 3, 3),
                {
                    "statements": [
                        {"span": span_json(), "kind": {"Assign": [
                            {"kind": {"Local": 4}, "ty": array_ty},
                            {"Aggregate": [
                                {"Array": [pair_ty, 3, null]},
                                [
                                    {"Move": {"kind": {"Local": 1}, "ty": pair_ty}},
                                    {"Move": {"kind": {"Local": 2}, "ty": pair_ty}},
                                    {"Move": {"kind": {"Local": 3}, "ty": pair_ty}}
                                ]
                            ]}
                        ]}},
                        {"span": span_json(), "kind": {"Assign": [
                            {"kind": {"Local": 5}, "ty": array_ref_ty},
                            {"Ref": {
                                "place": {"kind": {"Local": 4}, "ty": array_ty},
                                "kind": "Shared",
                                "ptr_metadata": "None"
                            }}
                        ]}},
                        {"span": span_json(), "kind": {"Assign": [
                            {"kind": {"Local": 0}, "ty": slice_ty},
                            {"UnaryOp": [
                                {"Cast": {"Unsize": [slice_ty, {"Length": 3}, []]}},
                                {"Move": {"kind": {"Local": 5}, "ty": array_ref_ty}}
                            ]}
                        ]}}
                    ],
                    "kind": "Regular",
                    "terminator": {"span": span_json(), "kind": "Return"}
                },
                {
                    "statements": [],
                    "kind": "Cleanup",
                    "terminator": {"span": span_json(), "kind": "UnwindResume"}
                }
            ]
        }}
    })
}

fn pair_slice_reader_fun(slice_ty: &serde_json::Value, sink_id: u64) -> serde_json::Value {
    serde_json::json!({
        "def_id": 0,
        "item_meta": item_meta_json(&["fixture", "read_pairs"], "", true),
        "signature": mir_json::signature(serde_json::json!([]), &slice_ty),
        "body": mir_json::unstructured(
            span_json(),
            0,
            serde_json::json!([
                {"index": 0, "name": null, "span": span_json(), "ty": slice_ty},
                {"index": 1, "name": null, "span": span_json(), "ty": slice_ty},
                {"index": 2, "name": null, "span": span_json(), "ty": slice_ty}
            ]),
            serde_json::json!([
                mir_json::block(
                    span_json(),
                    serde_json::json!([
                    {"span": span_json(), "kind": {"Assign": [
                        {"kind": {"Local": 1}, "ty": slice_ty},
                        {"Use": [{"Read": {
                            "kind": {"Global": {"generics": empty_generics(), "id": 1}},
                            "ty": slice_ty
                        }}, "No"]}
                    ]}},
                    {"span": span_json(), "kind": {"Assign": [
                        {"kind": {"Local": 2}, "ty": slice_ty},
                        {"Use": [{"Read": {
                            "kind": {"Global": {"generics": empty_generics(), "id": 1}},
                            "ty": slice_ty
                        }}, "No"]}
                    ]}}
                ]),
                    serde_json::json!({"Call": {
                        "call": {
                            "func": mir_json::fun(&sink_id, empty_generics()),
                            "args": [
                            {"Move": {"kind": {"Local": 1}, "ty": slice_ty}},
                            {"Move": {"kind": {"Local": 2}, "ty": slice_ty}}
                        ],
                            "safety": "Inherit",
                        },
                        "dest": {"kind": {"Local": 0}, "ty": slice_ty},
                        "target": 1,
                        "on_unwind": 2,
                    }}),
                ),
                mir_json::block(span_json(), serde_json::json!([]), "Return"),
                {
                "statements": [],
                "kind": "Cleanup",
                "terminator": {"span": span_json(), "kind": "UnwindResume"}
            },
            ]),
        ),
    })
}

fn pair_slice_sink_fun(slice_ty: &serde_json::Value) -> serde_json::Value {
    serde_json::json!({
        "def_id": 3,
        "item_meta": item_meta_json(&["fixture", "take_two"], "", true),
        "signature": mir_json::signature(serde_json::json!([slice_ty, slice_ty]), &slice_ty),
        "body": "Opaque",
    })
}

fn pair_slice_global(kind: serde_json::Value, slice_ty: &serde_json::Value) -> serde_json::Value {
    serde_json::json!({
        "def_id": 1,
        "item_meta": item_meta_idents(
            &[("fixture", 0), ("_", 1), ("<Impl>", 0), ("PAIRS", 0)],
            "",
            false
        ),
        "global_kind": kind,
        "ty": slice_ty,
        "value": {"Value": [0, [{"Call": [{"kind": {"Fun": 2}, "generics": empty_generics()}, []]}, slice_ty]]}
    })
}

fn pair_slice_llbc(global_kind: serde_json::Value, new_has_body: bool) -> Llbc {
    let bits_ty = pair_adt(0);
    let pair_ty = pair_adt(1);
    let slice_ty = pair_slice_ty(&pair_ty);
    let bits = bitflags_struct(0, &["fixture", "pair", "Bits"], u32_ty(), true);
    let pair = serde_json::json!({
        "def_id": 1,
        "item_meta": item_meta_json(&["fixture", "pair", "Pair"], "", false),
        "kind": {"Struct": [
            named_field("name", str_ref_ty()),
            named_field("value", bits_ty.clone())
        ]},
        "layout": bitflags_layout(false)
    });
    let reader = pair_slice_reader_fun(&slice_ty, 3);
    let pair_new = pair_new_fun(1, &pair_ty, &bits_ty, 0, 1, new_has_body);
    let init = pair_slice_init_fun(2, &pair_ty, &slice_ty, 1);
    let sink = pair_slice_sink_fun(&slice_ty);
    let named = pair_slice_global(global_kind, &slice_ty);
    llbc_with_types_funs_globals(
        "fixture",
        vec![bits, pair],
        vec![reader, pair_new, init, sink],
        vec![serde_json::Value::Null, named],
    )
}

fn prebuilt_pair_fields(value: &PrebuiltConst) -> Option<(&str, u64)> {
    let PrebuiltConst::Struct { fields, .. } = value else {
        return None;
    };
    let mut name = None;
    let mut bits = None;
    for (field, inner) in fields {
        match (field.as_str(), inner) {
            ("name", PrebuiltConst::ByteStr(bytes)) => {
                name = std::str::from_utf8(bytes).ok();
            }
            ("value", PrebuiltConst::UInt(n)) => bits = Some(*n),
            _ => return None,
        }
    }
    Some((name?, bits?))
}

#[test]
fn named_const_struct_slice_evaluates_prebuilt_list() {
    let llbc = pair_slice_llbc(serde_json::json!("NamedConst"), true);
    let value = super::eval_named_const_prebuilt_on_llbc(&llbc, 1)
        .expect("NamedConst slice of Pair evaluates");
    let PrebuiltConst::List(items) = value.as_ref() else {
        panic!("expected List, got {value:?}");
    };
    assert_eq!(items.len(), 3, "three Pair entries: {items:?}");
    assert_eq!(prebuilt_pair_fields(&items[0]), Some(("a", 1)));
    assert_eq!(prebuilt_pair_fields(&items[1]), Some(("b", 2)));
    assert_eq!(prebuilt_pair_fields(&items[2]), Some(("c", 4)));
    for item in items {
        let PrebuiltConst::Struct { class_root, fields } = item else {
            panic!("expected Struct, got {item:?}");
        };
        assert!(
            !class_root.is_empty(),
            "class_root from tyref_class_root_with"
        );
        assert_eq!(fields.len(), 2, "name and value: {fields:?}");
    }
}

#[test]
fn prebuilt_global_reads_share_one_key() {
    let llbc = pair_slice_llbc(serde_json::json!("NamedConst"), true);
    let gd = llbc.global_by_id(1).expect("PAIRS global");
    let segs = super::static_key_segments(&gd.item_meta.name);
    assert!(
        segs.iter().any(|seg| seg == "_#1"),
        "_#1 segment is kept: {segs:?}"
    );
    let graph = super::lower_function(&llbc, "read_pairs").expect("two global reads lower");
    let keys: Vec<&PrebuiltGlobalKey> = graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter_map(|op| match &op.kind {
            OpKind::ConstPrebuilt { key, .. } => Some(key),
            _ => None,
        })
        .collect();
    assert_eq!(keys.len(), 2, "two ConstPrebuilt defines: {graph:?}");
    assert_eq!(keys[0], keys[1], "reads share one key: {keys:?}");
    assert_eq!(keys[0].crate_name, "fixture");
    assert_eq!(keys[0].def_id, 1);
    assert_eq!(
        nullary_calls_ending(&graph, "PAIRS"),
        0,
        "no FunctionPath fallback on the global name: {graph:?}"
    );
}

#[test]
fn static_global_is_not_prebuilt() {
    let llbc = pair_slice_llbc(
        serde_json::json!({"Static": {
            "is_mut": false,
            "is_safe": true,
            "is_thread_local": false
        }}),
        true,
    );
    assert!(
        super::eval_named_const_prebuilt_on_llbc(&llbc, 1).is_none(),
        "Static must not become a prebuilt constant"
    );
    let graph = super::lower_function(&llbc, "read_pairs").expect("Static global still lowers");
    let prebuilt = graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .any(|op| matches!(op.kind, OpKind::ConstPrebuilt { .. }));
    assert!(!prebuilt, "Static must not emit ConstPrebuilt: {graph:?}");
}

#[test]
fn named_const_calling_bodiless_fn_is_not_prebuilt() {
    let llbc = pair_slice_llbc(serde_json::json!("NamedConst"), false);
    assert!(
        super::eval_named_const_prebuilt_on_llbc(&llbc, 1).is_none(),
        "a bodiless callee must fail closed"
    );
    let graph = super::lower_function(&llbc, "read_pairs").expect("bodiless init still lowers");
    let prebuilt = graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .any(|op| matches!(op.kind, OpKind::ConstPrebuilt { .. }));
    assert!(
        !prebuilt,
        "bodiless constructor must not emit ConstPrebuilt: {graph:?}"
    );
}

fn sre_info_flags_global(llbc: &Llbc) -> Option<&majit_charon_reader::ullbc::GlobalDecl> {
    llbc.iter_global_decls().find(|gd| {
        static_key_segments(&gd.item_meta.name)
            .join("::")
            .ends_with("constants::_#1::<Impl>::FLAGS")
    })
}

fn sre_info_all_fun(llbc: &Llbc) -> Option<&majit_charon_reader::FunDecl> {
    llbc.iter_fun_decls().find(|fd| {
        static_key_segments(&fd.item_meta.name)
            .join("::")
            .ends_with("constants::_#1::<Impl>::all")
    })
}

fn count_flag_new_calls(llbc: &Llbc, init_id: u64) -> usize {
    let Some(body) = llbc.fn_by_id(init_id).and_then(|fd| fd.unstructured()) else {
        return 0;
    };
    let mut n = 0usize;
    for block in body.body() {
        if let Ok(TermKind::Call { call, .. }) = block.term_ref(llbc)
            && let CallFunc::Regular(reg) = &call.func
            && let CallKind::Fun(FunId::Regular { id }) = &reg.kind
            && let Some(fd) = llbc.fn_by_id(*id)
            && fd.item_meta.name_path_str().ends_with("::new")
        {
            n += 1;
        }
    }
    n
}

fn graph_has_function_path_leaf(graph: &crate::model::FunctionGraph, leaf: &str) -> bool {
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .any(|op| {
            matches!(
                &op.kind,
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                } if segments.last().map(String::as_str) == Some(leaf)
            )
        })
}

/// `Flag<B>` associated const `FLAGS: &[Flag<SreInfo>]`. The TypeDecl
/// stores `value: B` as `TypeVar`; the use-site Adt supplies `SreInfo`.
#[test]
fn sre_flags_named_const_evaluates_to_prebuilt_list() {
    let Some(llbc) = crate::test_support::load_ullbc_if_present(
        crate::runtime_names::artifacts::INTERPRETER_ULLBC,
    ) else {
        return;
    };
    let Some(gd) = sre_info_flags_global(llbc) else {
        panic!("no constants::_#1::<Impl>::FLAGS global in interpreter artefact");
    };
    let value = super::eval_named_const_prebuilt_on_llbc(llbc, gd.def_id).unwrap_or_else(|| {
        panic!(
            "eval_named_const_prebuilt_on_llbc returned None for {}",
            static_key_segments(&gd.item_meta.name).join("::")
        )
    });
    let PrebuiltConst::List(items) = value.as_ref() else {
        panic!("expected List, got {value:?}");
    };
    let expected = gd
        .init_fun_id()
        .map(|id| count_flag_new_calls(llbc, id))
        .unwrap_or(0);
    assert!(
        expected > 0,
        "FLAGS initializer must call Flag::new: {items:?}"
    );
    assert_eq!(
        items.len(),
        expected,
        "one list item per Flag::new: {items:?}"
    );
    for item in items {
        let PrebuiltConst::Struct { fields, .. } = item else {
            panic!("expected Struct, got {item:?}");
        };
        let has_name = fields
            .iter()
            .any(|(name, value)| name == "name" && matches!(value, PrebuiltConst::ByteStr(_)));
        let has_int = fields.iter().any(|(name, value)| {
            name == "value" && matches!(value, PrebuiltConst::Int(_) | PrebuiltConst::UInt(_))
        });
        assert!(
            has_name && has_int,
            "Flag fields name:ByteStr and an integer value, got {fields:?}"
        );
    }
}

/// `constants::_::<Impl>::all` reads FLAGS as `Place::Global`; the
/// prebuilt list must be a `ConstPrebuilt` define, not a residual
/// FunctionPath on that associated const.
#[test]
fn sre_info_all_lowers_flags_named_const_to_const_prebuilt() {
    let Some(llbc) = crate::test_support::load_ullbc_if_present(
        crate::runtime_names::artifacts::INTERPRETER_ULLBC,
    ) else {
        return;
    };
    let Some(fd) = sre_info_all_fun(llbc) else {
        panic!("no constants::_#1::<Impl>::all in interpreter artefact");
    };
    let graph = crate::test_support::lower_fun_decl_id_with_static_addrs(
        llbc,
        fd.def_id,
        crate::HostStaticAddrs::default(),
    )
    .unwrap_or_else(|err| panic!("lower constants::_::<Impl>::all: {err}"));
    let prebuilt = graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .any(|op| matches!(op.kind, OpKind::ConstPrebuilt { .. }));
    assert!(prebuilt, "all must emit ConstPrebuilt for FLAGS: {graph:?}");
    assert!(
        !graph_has_function_path_leaf(&graph, "FLAGS"),
        "all must not residualize FLAGS as FunctionPath: {graph:?}"
    );
}

/// A `repr(C)` struct whose field is a transparent word another artefact
/// declares is raw storage: the field's type is `Opaque` in this artefact,
/// so its kind has to be linked before the struct is judged.
#[test]
fn linked_transparent_field_keeps_a_repr_c_struct_raw() {
    let type_decl = |def_id: u64, path: [&str; 2], kind: serde_json::Value, repr, offsets| {
        serde_json::json!({
            "def_id": def_id,
            "item_meta": {
                "name": [{"Ident": [path[0], 0]}, {"Ident": [path[1], 0]}],
                "span": {"data": {
                    "file_id": 0,
                    "beg": {"line": 1, "col": 0},
                    "end": {"line": 1, "col": 16}
                }},
                "source_text": "",
                "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
                "is_local": true
            },
            "kind": kind,
            "layout": [{
                "key": "aarch64-apple-darwin",
                "value": {
                    "size": 8,
                    "align": 8,
                    "variant_layouts": [{"field_offsets": offsets}],
                    "repr": repr
                }
            }]
        })
    };
    let word_ty = serde_json::json!({
        "Value": [7, {"Scalar": {"Integer": {"Unsigned": "Usize"}}}]
    });
    let field = |name: serde_json::Value, ty: serde_json::Value| serde_json::json!({"name": name, "ty": ty, "attr_info": null});
    let flags = |kind| {
        type_decl(
            1,
            ["shared", "Flags"],
            kind,
            serde_json::json!({"repr_algo": "Rust", "align_modif": null, "transparent": true}),
            serde_json::json!([0]),
        )
    };
    let artifact = |crate_name: &str, type_decls: serde_json::Value| {
        let file = serde_json::json!({
            "charon_version": "0.1.201",
            "has_errors": false,
            "translated": {
                "crate_name": crate_name,
                "type_decls": type_decls,
                "fun_decls": [],
                "global_decls": [],
                "trait_decls": [],
                "trait_impls": []
            }
        });
        Llbc::from_slice(file.to_string().as_bytes()).expect("fixture Llbc parses")
    };
    let defining = artifact(
        "shared",
        serde_json::json!([
            null,
            flags(serde_json::json!({"Struct": [field(serde_json::Value::Null, word_ty.clone())]}))
        ]),
    );
    let block = type_decl(
        2,
        ["dependent", "Block"],
        serde_json::json!({"Struct": [
            field(serde_json::json!("size"), word_ty.clone()),
            field(
                serde_json::json!("flags"),
                serde_json::json!({"Value": [8, {"Adt": {"id": 1, "generics": {"types": []}}}]})
            )
        ]}),
        serde_json::json!({"repr_algo": "C", "align_modif": null, "transparent": false}),
        serde_json::json!([0, 8]),
    );
    // An enum by value is its tag or its payload. A pointer to it is an
    // address word in every artefact.
    let slot = type_decl(
        4,
        ["dependent", "Slot"],
        serde_json::json!({"Enum": [
            {"name": "Empty", "fields": []},
            {"name": "Word", "fields": [field(serde_json::Value::Null, word_ty.clone())]}
        ]}),
        serde_json::json!({"repr_algo": "C", "align_modif": null, "transparent": false}),
        serde_json::json!([]),
    );
    // rstr `STR` has scalar words only, but it is a `GcStruct`.
    let string = type_decl(
        3,
        ["unicodeobject", "Utf8Str"],
        serde_json::json!({"Struct": [
            field(serde_json::json!("hash"), word_ty.clone()),
            field(serde_json::json!("length"), word_ty.clone())
        ]}),
        serde_json::json!({"repr_algo": "C", "align_modif": null, "transparent": false}),
        serde_json::json!([0, 8]),
    );
    let dependent = artifact(
        "dependent",
        serde_json::json!([
            null,
            flags(serde_json::json!("Opaque")),
            block,
            string,
            slot
        ]),
    );
    let llbcs = [defining, dependent];
    let unlinked = super::discover_raw_struct_paths(
        &llbcs[1],
        &std::collections::HashSet::new(),
        &super::ImmutableFieldsTable::new(),
        &std::collections::HashSet::new(),
    );
    assert!(unlinked.is_empty(), "unlinked={unlinked:?}");
    super::link_transparent_scalar_types(&llbcs);
    assert!(llbcs[1].is_raw_struct_path("dependent::Block"));
    assert!(!llbcs[1].is_raw_struct_path("unicodeobject::Utf8Str"));
    assert!(!llbcs[0].is_raw_struct_path("dependent::Slot"));
    for llbc in &llbcs {
        assert!(llbc.is_raw_pointee_path("dependent::Block"));
        assert!(llbc.is_raw_pointee_path("dependent::Slot"));
        assert!(!llbc.is_raw_pointee_path("unicodeobject::Utf8Str"));
        assert!(!llbc.is_raw_pointee_path("shared::Flags"));
    }
}

#[test]
fn prebuilt_variant_table_loads_an_instance_reference() {
    let Some(llbc) = crate::test_support::load_ullbc_if_present(
        crate::runtime_names::artifacts::INTERPRETER_ULLBC,
    ) else {
        return;
    };
    let graph = crate::test_support::lower_function(
        llbc,
        "rustpython_compiler_core::bytecode::opcode_metadata::<Impl>::deopt",
    )
    .unwrap();
    assert!(
        graph
            .blocks
            .iter()
            .flat_map(|b| &b.operations)
            .any(|op| matches!(
                &op.kind,
                OpKind::ArrayRead {
                    gckind: crate::model::ArrayGcKind::Gc,
                    taken_by_address: false,
                    nolength: false,
                    ..
                }
            ))
    );
}

fn option_i32_ty(type_id: u64) -> serde_json::Value {
    serde_json::json!({
        "Adt": {
            "id": type_id,
            "generics": {
                "regions": [],
                "types": [i32_ty()],
                "const_generics": [],
                "trait_refs": []
            }
        }
    })
}

fn option_scalar_init_body(
    option_ty: &serde_json::Value,
    type_id: u64,
    value: Option<i32>,
) -> serde_json::Value {
    let aggregate = match value {
        None => serde_json::json!([{"Adt": [type_id, 0, null]}, []]),
        Some(n) => serde_json::json!([
            {"Adt": [type_id, 1, null]},
            [{"Const": [{"Integer": {"Signed": ["I32", n.to_string()]}}, i32_ty()]}]
        ]),
    };
    serde_json::json!({"Unstructured": {
        "span": span_json(),
        "locals": {"arg_count": 0, "locals": [
            {"index": 0, "name": null, "span": span_json(), "ty": option_ty}
        ]},
        "body": [{
            "statements": [{
                "span": span_json(),
                "kind": {"Assign": [
                    {"kind": {"Local": 0}, "ty": option_ty},
                    {"Aggregate": aggregate}
                ]}
            }],
            "kind": "Regular",
            "terminator": {"span": span_json(), "kind": "Return"}
        }]
    }})
}

fn option_scalar_init_fun(
    def_id: u64,
    path: &[&str],
    option_ty: &serde_json::Value,
    type_id: u64,
    value: Option<i32>,
) -> serde_json::Value {
    serde_json::json!({
        "def_id": def_id,
        "item_meta": item_meta_json(path, "", true),
        "signature": mir_json::signature(serde_json::json!([]), option_ty),
        "src": {"GlobalInitializer": {"id": def_id}},
        "body": option_scalar_init_body(option_ty, type_id, value),
    })
}

fn named_option_const_global(
    def_id: u64,
    path: &[&str],
    source_text: &str,
    is_local: bool,
    init: u64,
    option_ty: &serde_json::Value,
) -> serde_json::Value {
    serde_json::json!({
        "def_id": def_id,
        "item_meta": item_meta_json(path, source_text, is_local),
        "global_kind": "NamedConst",
        "ty": option_ty,
        "value": {"Value": [0, [{"Call": [{"kind": {"Fun": init}, "generics": empty_generics()}, []]}, option_ty]]}
    })
}

fn option_reader_fun(
    path: &[&str],
    global_id: u64,
    option_ty: &serde_json::Value,
) -> serde_json::Value {
    serde_json::json!({
        "def_id": 0,
        "item_meta": item_meta_json(path, "", true),
        "signature": {"is_unsafe": false, "inputs": [], "output": option_ty},
        "body": {"Unstructured": {
            "span": span_json(),
            "locals": {"arg_count": 0, "locals": [
                {"index": 0, "name": null, "span": span_json(), "ty": option_ty}
            ]},
            "body": [{
                "statements": [{
                    "span": span_json(),
                    "kind": {"Assign": [
                        {"kind": {"Local": 0}, "ty": option_ty},
                        {"Use": [{"Read": {
                            "kind": {"Global": {"generics": empty_generics(), "id": global_id}},
                            "ty": option_ty
                        }}, "No"]}
                    ]}
                }],
                "kind": "Regular",
                "terminator": {"span": span_json(), "kind": "Return"}
            }]
        }}
    })
}

fn option_scalar_defining_llbc(path: &[&str], value: Option<i32>) -> Llbc {
    let option_ty = option_i32_ty(0);
    llbc_with_types_funs_globals(
        "majit_rlib",
        vec![option_enum(0)],
        vec![
            serde_json::Value::Null,
            option_scalar_init_fun(1, path, &option_ty, 0, value),
        ],
        vec![
            serde_json::Value::Null,
            named_option_const_global(
                1,
                path,
                "pub const CLOCK_MONOTONIC: Option<i32> = Some(6);",
                true,
                1,
                &option_ty,
            ),
        ],
    )
}

/// `Option::Some(6)` in an initializer is a prebuilt Constant, not a
/// residual accessor (`flowcontext.py` `LOAD_GLOBAL`).
#[test]
fn harvest_named_const_folds_option_some_global_const() {
    let path = ["majit_rlib", "rtime", "CLOCK_MONOTONIC"];
    let llbc = option_scalar_defining_llbc(&path, Some(6));
    let harvested = super::harvest_named_const_folds(&llbc);
    let Some(Some(OpKind::ConstPrebuilt { value, .. })) =
        harvested.get("majit_rlib::rtime::CLOCK_MONOTONIC")
    else {
        panic!("expected a prebuilt variant: {harvested:?}");
    };
    assert!(
        matches!(value.as_ref(), PrebuiltConst::Variant { variant, tag: 1, .. } if variant == "Some")
    );
}

#[test]
fn harvest_named_const_folds_option_none_global_const() {
    let path = ["majit_rlib", "rtime", "CLOCK_PROF"];
    let option_ty = option_i32_ty(0);
    let llbc = llbc_with_types_funs_globals(
        "majit_rlib",
        vec![option_enum(0)],
        vec![
            serde_json::Value::Null,
            option_scalar_init_fun(1, &path, &option_ty, 0, None),
        ],
        vec![
            serde_json::Value::Null,
            named_option_const_global(
                1,
                &path,
                "pub const CLOCK_PROF: Option<i32> = None;",
                true,
                1,
                &option_ty,
            ),
        ],
    );
    let harvested = super::harvest_named_const_folds(&llbc);
    let Some(Some(OpKind::ConstPrebuilt { value, .. })) =
        harvested.get("majit_rlib::rtime::CLOCK_PROF")
    else {
        panic!("expected a prebuilt variant: {harvested:?}");
    };
    assert!(
        matches!(value.as_ref(), PrebuiltConst::Variant { variant, tag: 0, .. } if variant == "None")
    );
}

#[test]
fn linked_foldable_const_lit_folds_foreign_const_option() {
    let path = ["majit_rlib", "rtime", "CLOCK_MONOTONIC"];
    let option_ty = option_i32_ty(0);
    let defining = option_scalar_defining_llbc(&path, Some(6));
    let mut opaque_init = option_scalar_init_fun(1, &path, &option_ty, 0, Some(6));
    opaque_init["body"] = serde_json::json!("Opaque");
    opaque_init["item_meta"]["is_local"] = serde_json::json!(false);
    let dependent = llbc_with_types_funs_globals(
        "pyre_interpreter",
        vec![option_enum(0)],
        vec![
            option_reader_fun(&["pyre_interpreter", "read_clock"], 1, &option_ty),
            opaque_init,
        ],
        vec![
            serde_json::Value::Null,
            named_option_const_global(
                1,
                &path,
                "pub const CLOCK_MONOTONIC: Option<i32> = Some(6);",
                false,
                1,
                &option_ty,
            ),
        ],
    );
    let llbcs = [defining, dependent];
    super::register_foldable_const_lits(Vec::new());
    let unlinked =
        crate::test_support::lower_function(&llbcs[1], "read_clock").expect("unlinked lowers");
    assert_eq!(
        nullary_calls_ending(&unlinked, "CLOCK_MONOTONIC"),
        1,
        "a Foreign Option const without a harvest stays a nullary call: {unlinked:?}"
    );

    super::link_transparent_scalar_types(&llbcs);
    let graph =
        crate::test_support::lower_function(&llbcs[1], "read_clock").expect("linked lowers");
    assert_eq!(
        nullary_calls_ending(&graph, "CLOCK_MONOTONIC"),
        0,
        "the linked Option const must not remain a nullary call: {graph:?}"
    );
}

/// `monotonic_nanos` reads `majit_rlib::rtime::CLOCK_MONOTONIC`. After the
/// defining crate's initializer is harvested, that NamedConst is a
/// prebuilt Constant (`flowcontext.py` `LOAD_GLOBAL`).
#[test]
fn clock_monotonic_nanos_lowers_without_const_path() {
    use crate::runtime_names::artifacts;
    let Some(rlib) = crate::test_support::load_ullbc_if_present(artifacts::MAJIT_RLIB_ULLBC) else {
        return;
    };
    let Some(interp) = crate::test_support::load_ullbc_if_present(artifacts::INTERPRETER_ULLBC)
    else {
        return;
    };
    let folds = super::harvest_named_const_folds(rlib);
    assert!(
        folds
            .iter()
            .any(|(path, value)| { path.ends_with("::CLOCK_MONOTONIC") && value.is_some() }),
        "rlib must harvest CLOCK_MONOTONIC: {:?}",
        folds
            .keys()
            .filter(|path| path.contains("CLOCK"))
            .collect::<Vec<_>>()
    );
    let _guard = super::push_named_const_folds(folds);
    let graph = crate::test_support::lower_function(interp, "monotonic_nanos")
        .expect("monotonic_nanos lowers");
    assert_eq!(
        nullary_calls_ending(&graph, "CLOCK_MONOTONIC"),
        0,
        "CLOCK_MONOTONIC must not remain a nullary call: {graph:?}"
    );
}
