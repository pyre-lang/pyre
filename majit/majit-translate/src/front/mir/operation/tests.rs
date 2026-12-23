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

/// Runs `test` in a child process per target whose pointer is 4 bytes, and
/// says whether this process is such a child. The target is read once per
/// process, so the test binary itself cannot switch. `lltype.Signed` is 4
/// bytes on x86 and 8 on wasm32 (`signed_size_for`), and an `isize as usize`
/// is lowered by a different arm on each.
fn at_word_size_4(test: &str) -> bool {
    if crate::layout::target_word_size() == 4 {
        return true;
    }
    for arch in ["x86", "wasm32"] {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                &format!("front::mir::operation::tests::{test}"),
                "--nocapture",
            ])
            .env("CARGO_CFG_TARGET_POINTER_WIDTH", "32")
            .env("CARGO_CFG_TARGET_ARCH", arch)
            .output()
            .expect("run the test at word size 4");
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && stdout.contains("1 passed"),
            "{test} on {arch} failed:\n{stdout}{}",
            String::from_utf8_lossy(&output.stderr),
        );
    }
    false
}

/// Bodies of `fn(i: src, j: src, c: bool, arr: &mut [src]) -> usize` around
/// `i as usize`. rustc copies every operand into a temporary first:
/// `compared = copy i; cond = compared < 0; switch cond` and
/// `cast = copy i; _0 = cast as usize`.
struct CastBody {
    src: serde_json::Value,
}

const I: u64 = 1;
const J: u64 = 2;
const C: u64 = 3;
const ARR: u64 = 4;
const COND: u64 = 5;
const COMPARED: u64 = 6;
const CAST: u64 = 7;
const BORROW: u64 = 8;

impl CastBody {
    fn ty(&self, local: u64) -> serde_json::Value {
        use crate::front::mir::tests::{interior_bool, interior_raw_mut, usize_ty};
        match local {
            0 => usize_ty(),
            C | COND => interior_bool(),
            BORROW => interior_raw_mut(self.src.clone()),
            ARR => serde_json::json!({
                "Ref": ["Erased", {"Slice": [self.src, null]}, "Mut"]
            }),
            _ => self.src.clone(),
        }
    }

    fn place(&self, local: u64) -> serde_json::Value {
        crate::front::mir::tests::interior_place(local, &self.ty(local))
    }

    fn assign(&self, dest: u64, rvalue: serde_json::Value) -> serde_json::Value {
        crate::front::mir::tests::interior_assign(self.place(dest), rvalue)
    }

    fn copy(&self, dest: u64, src: u64) -> serde_json::Value {
        self.assign(
            dest,
            crate::front::mir::tests::interior_use(self.place(src)),
        )
    }

    fn literal(&self, ty: &serde_json::Value, value: &str) -> serde_json::Value {
        let mut literal = ty["Scalar"].clone();
        for sign in ["Signed", "Unsigned"] {
            if let Some(atom) = literal["Integer"].get(sign).cloned() {
                literal["Integer"][sign] = serde_json::json!([atom, value]);
            }
        }
        serde_json::json!({"Const": [literal, ty]})
    }

    /// `cond = i <op> literal`.
    fn compare_with(&self, op: &str, literal: serde_json::Value) -> Vec<serde_json::Value> {
        let tested = serde_json::json!({"Move": self.place(COMPARED)});
        vec![
            self.copy(COMPARED, I),
            self.assign(COND, serde_json::json!({"BinaryOp": [op, tested, literal]})),
        ]
    }

    /// `cond = i <op> 0`.
    fn compare(&self, op: &str) -> Vec<serde_json::Value> {
        self.compare_with(op, self.literal(&self.src, "0"))
    }

    /// `cond = 0 <op> i`.
    fn compare_mirrored(&self, op: &str) -> Vec<serde_json::Value> {
        let tested = serde_json::json!({"Move": self.place(COMPARED)});
        let zero = self.literal(&self.src, "0");
        vec![
            self.copy(COMPARED, I),
            self.assign(COND, serde_json::json!({"BinaryOp": [op, zero, tested]})),
        ]
    }

    /// `(*arr)[i] = j`.
    fn store_item(&self) -> serde_json::Value {
        let slice = serde_json::json!({"Slice": [self.src, null]});
        let place = serde_json::json!({
            "kind": {"Projection": [
                {"kind": {"Projection": [self.place(ARR), "Deref"]}, "ty": slice},
                {"Index": {"offset": {"Read": self.place(I)}, "from_end": false}}
            ]},
            "ty": self.src
        });
        crate::front::mir::tests::interior_assign(
            place,
            crate::front::mir::tests::interior_use(self.place(J)),
        )
    }

    /// `_0 = i as usize`.
    fn cast(&self) -> Vec<serde_json::Value> {
        vec![
            self.copy(CAST, I),
            self.assign(
                0,
                serde_json::json!({"UnaryOp": [
                    {"Cast": {"Scalar": {"Integer": {"Unsigned": "Usize"}}}},
                    {"Move": self.place(CAST)}
                ]}),
            ),
        ]
    }

    /// `_0 = 0`.
    fn return_zero(&self) -> Vec<serde_json::Value> {
        vec![self.set(0, "0")]
    }

    /// `dest = <value>`.
    fn set(&self, dest: u64, value: &str) -> serde_json::Value {
        let literal = self.literal(&self.ty(dest), value);
        self.assign(dest, serde_json::json!({"Use": [literal, "No"]}))
    }

    fn switch(&self, cond: u64, then_bb: u64, else_bb: u64) -> serde_json::Value {
        crate::front::mir::tests::interior_switch_if(
            serde_json::json!({"Move": self.place(cond)}),
            then_bb,
            else_bb,
        )
    }

    /// `head; if cond { then_arm } else { else_arm }`.
    fn lower_if(
        &self,
        head: Vec<serde_json::Value>,
        then_arm: Vec<serde_json::Value>,
        else_arm: Vec<serde_json::Value>,
    ) -> FunctionGraph {
        use crate::front::mir::tests::{interior_bb, interior_goto, interior_trailing_return};
        self.lower(vec![
            interior_bb(head, self.switch(COND, 1, 2)),
            interior_bb(then_arm, interior_goto(3)),
            interior_bb(else_arm, interior_goto(3)),
            interior_trailing_return(),
        ])
    }

    fn lower(&self, blocks: Vec<serde_json::Value>) -> FunctionGraph {
        use crate::front::mir::tests::{
            interior_caller, interior_local, interior_opaque, llbc_with_types,
        };
        let names = [
            None,
            Some("i"),
            Some("j"),
            Some("c"),
            Some("arr"),
            None,
            None,
            None,
            None,
        ];
        let locals = (0u64..)
            .zip(names)
            .map(|(index, name)| interior_local(index, name, &self.ty(index)))
            .collect();
        let fun = interior_caller(
            "cast_it",
            4,
            vec![self.ty(I), self.ty(J), self.ty(C), self.ty(ARR)],
            self.ty(0),
            locals,
            blocks,
        );
        let next = interior_opaque(1, &["fixture", "next"], vec![], self.src.clone());
        let llbc = llbc_with_types("fixture", vec![], vec![fun, next]);
        crate::test_support::lower_function(&llbc, "cast_it").expect("lower cast_it")
    }
}

/// `(int_and count, cast_int_to_uint count)`. Every `int_and` has to be the
/// 32-bit mask.
fn count_casts(graph: &FunctionGraph) -> (usize, usize) {
    let ops = || graph.blocks.iter().flat_map(|block| &block.operations);
    let masks: Vec<_> = ops()
        .filter_map(|op| match &op.kind {
            OpKind::BinOp { op, rhs, .. } if op == "and" => Some(rhs),
            _ => None,
        })
        .collect();
    for rhs in &masks {
        assert!(
            ops().any(|op| op.result.as_ref() == Some(*rhs)
                && matches!(op.kind, OpKind::ConstUInt(0xffff_ffff))),
            "the mask is 0xffff_ffff; graph={}",
            graph.dump()
        );
    }
    let retypes = ops()
        .filter(|op| matches!(&op.kind, OpKind::UnaryOp { op, .. } if op == "cast_int_to_uint"))
        .count();
    (masks.len(), retypes)
}

const MASKED: (usize, usize) = (1, 0);
const RETYPED: (usize, usize) = (0, 1);

/// `if i < 0 { .. } else { i as usize }` and the other comparisons with 0
/// that `_compare_helper` (`binaryop.py`) derives `nonneg` from.
#[test]
fn nonneg_branch_drops_the_same_width_cast_mask() {
    if !at_word_size_4("nonneg_branch_drops_the_same_width_cast_mask") {
        return;
    }
    let body = CastBody {
        src: crate::front::mir::tests::isize_ty(),
    };
    for (op, holds_when) in [
        ("Lt", false),
        ("Le", false),
        ("Ne", false),
        ("Ge", true),
        ("Gt", true),
        ("Eq", true),
    ] {
        let mirrored = match op {
            "Lt" => "Gt",
            "Le" => "Ge",
            "Gt" => "Lt",
            "Ge" => "Le",
            _ => op,
        };
        for head in [body.compare(op), body.compare_mirrored(mirrored)] {
            for cast_when in [true, false] {
                let (then_arm, else_arm) = if cast_when {
                    (body.cast(), body.return_zero())
                } else {
                    (body.return_zero(), body.cast())
                };
                let graph = body.lower_if(head.clone(), then_arm, else_arm);
                let expected = if cast_when == holds_when {
                    RETYPED
                } else {
                    MASKED
                };
                assert_eq!(
                    count_casts(&graph),
                    expected,
                    "i {op} 0, cast when {cast_when}; graph={}",
                    graph.dump()
                );
            }
        }
    }
}

/// `RDict::lookup`: `let i = next(); if i < 0 { None } else { Some(i as usize) }`,
/// and the same body with the arms swapped.
#[test]
fn nonneg_branch_drops_the_mask_of_an_option_payload_cast() {
    use crate::front::mir::tests::{
        interior_assign, interior_bb, interior_bool, interior_call_with_types, interior_caller,
        interior_goto, interior_local, interior_opaque, interior_place, interior_return,
        interior_switch_if, interior_unwind, interior_use, isize_ty, llbc_with_types,
        option_adt_node, option_enum, usize_ty,
    };
    if !at_word_size_4("nonneg_branch_drops_the_mask_of_an_option_payload_cast") {
        return;
    }
    let option = option_adt_node(0, usize_ty());
    let [i, cond, compared, cast, payload] = [1, 2, 3, 4, 5];
    let tys = [
        option.clone(),
        isize_ty(),
        interior_bool(),
        isize_ty(),
        isize_ty(),
        usize_ty(),
    ];
    let place = |local: u64| interior_place(local, &tys[local as usize]);
    let zero = serde_json::json!({"Const": [
        {"Integer": {"Signed": ["Isize", "0"]}}, isize_ty()
    ]});
    for (none_bb, some_bb, expected) in [(2, 3, RETYPED), (3, 2, MASKED)] {
        let mut blocks = vec![
            interior_bb(
                vec![],
                interior_call_with_types(1, vec![], place(i), 1, 5, vec![]),
            ),
            interior_bb(
                vec![
                    interior_assign(place(compared), interior_use(place(i))),
                    interior_assign(
                        place(cond),
                        serde_json::json!({"BinaryOp": ["Lt", {"Move": place(compared)}, zero]}),
                    ),
                ],
                interior_switch_if(serde_json::json!({"Move": place(cond)}), 2, 3),
            ),
        ];
        let none = interior_bb(
            vec![interior_assign(
                place(0),
                serde_json::json!({"Aggregate": [{"Adt": [0, 0, null]}, []]}),
            )],
            interior_goto(4),
        );
        let some = interior_bb(
            vec![
                interior_assign(place(cast), interior_use(place(i))),
                interior_assign(
                    place(payload),
                    serde_json::json!({"UnaryOp": [
                        {"Cast": {"Scalar": {"Integer": {"Unsigned": "Usize"}}}},
                        {"Move": place(cast)}
                    ]}),
                ),
                interior_assign(
                    place(0),
                    serde_json::json!({"Aggregate": [
                        {"Adt": [0, 1, null]}, [{"Move": place(payload)}]
                    ]}),
                ),
            ],
            interior_goto(4),
        );
        blocks.extend(if none_bb < some_bb {
            [none, some]
        } else {
            [some, none]
        });
        blocks.push(interior_bb(vec![], interior_return()));
        blocks.push(interior_bb(vec![], interior_unwind()));
        let locals = (0u64..)
            .zip(&tys)
            .map(|(index, ty)| interior_local(index, (index == i).then_some("i"), ty))
            .collect();
        let fun = interior_caller("lookup", 0, vec![], option.clone(), locals, blocks);
        let next = interior_opaque(1, &["fixture", "next"], vec![], isize_ty());
        let llbc = llbc_with_types("fixture", vec![option_enum(0)], vec![fun, next]);
        let graph = crate::test_support::lower_function(&llbc, "lookup").expect("lower lookup");
        assert_eq!(count_casts(&graph), expected, "graph={}", graph.dump());
    }
}

#[test]
fn unproven_same_width_cast_keeps_the_mask() {
    use crate::front::mir::tests::{
        interior_bb, interior_call_with_types, interior_goto, interior_return,
        interior_trailing_return, interior_unwind, isize_ty,
    };
    if !at_word_size_4("unproven_same_width_cast_keeps_the_mask") {
        return;
    }
    let body = CastBody { src: isize_ty() };
    let masked = |graph: FunctionGraph, what: &str| {
        assert_eq!(
            count_casts(&graph),
            MASKED,
            "{what}; graph={}",
            graph.dump()
        );
    };

    masked(
        body.lower(vec![interior_bb(body.cast(), interior_return())]),
        "no branch",
    );

    // `i` is rebound between the branch and the cast.
    let mut rebound = vec![body.copy(I, J)];
    rebound.extend(body.cast());
    masked(
        body.lower_if(body.compare("Lt"), body.return_zero(), rebound),
        "rebound in the cast block",
    );
    let mut rebound = vec![body.set(I, "-1")];
    rebound.extend(body.cast());
    masked(
        body.lower_if(body.compare("Lt"), body.return_zero(), rebound),
        "set to -1 in the cast block",
    );

    // `if i < 0 { return 0 } i = next(); i as usize`.
    masked(
        body.lower(vec![
            interior_bb(body.compare("Lt"), body.switch(COND, 1, 2)),
            interior_bb(body.return_zero(), interior_goto(4)),
            interior_bb(
                vec![],
                interior_call_with_types(1, vec![], body.place(I), 3, 5, vec![]),
            ),
            interior_bb(body.cast(), interior_goto(4)),
            interior_trailing_return(),
            interior_bb(vec![], interior_unwind()),
        ]),
        "rebound by a call",
    );

    // `i` is rebound between the comparison and the switch on it.
    let mut stale = body.compare("Lt");
    stale.push(body.copy(I, J));
    masked(
        body.lower_if(stale, body.return_zero(), body.cast()),
        "rebound after the comparison",
    );

    // `i < -1` is false for -1.
    masked(
        body.lower_if(
            body.compare_with("Lt", body.literal(&body.src, "-1")),
            body.return_zero(),
            body.cast(),
        ),
        "negative constant",
    );

    // The comparison is of another local.
    let mut other = body.compare("Lt");
    other[0] = body.copy(COMPARED, J);
    masked(
        body.lower_if(other, body.return_zero(), body.cast()),
        "another local compared",
    );

    // `i` can be written through a pointer.
    let mut borrowed = body.compare("Lt");
    borrowed.insert(
        0,
        body.assign(
            BORROW,
            serde_json::json!({"RawPtr": {
                "place": body.place(I), "kind": "Mut", "ptr_metadata": null
            }}),
        ),
    );
    masked(
        body.lower_if(borrowed, body.return_zero(), body.cast()),
        "address taken",
    );

    // `if c { if i < 0 { return 0 } } i as usize`.
    masked(
        body.lower(vec![
            interior_bb(vec![], body.switch(C, 1, 3)),
            interior_bb(body.compare("Lt"), body.switch(COND, 2, 3)),
            interior_bb(body.return_zero(), interior_goto(4)),
            interior_bb(body.cast(), interior_goto(4)),
            interior_trailing_return(),
        ]),
        "the cast block has a second predecessor",
    );

    // `do { arr[i] = j; cond = c; _0 = i as usize } while i >= 0`: the
    // caller enters block 0 without the test. The loop reads every
    // parameter, so each is live on the back edge.
    let mut entry = vec![body.store_item(), body.copy(COND, C)];
    entry.extend(body.cast());
    masked(
        body.lower(vec![
            interior_bb(entry, interior_goto(1)),
            interior_bb(body.compare("Ge"), body.switch(COND, 0, 2)),
            interior_trailing_return(),
        ]),
        "the entry block",
    );
}

/// `(*arr)[i] = j` reads `i` and writes neither `i` nor `j`: the proof is
/// still the one of `i`, and a branch on `j` gives none.
#[test]
fn item_store_between_the_branch_and_the_cast_keeps_the_proof() {
    if !at_word_size_4("item_store_between_the_branch_and_the_cast_keeps_the_proof") {
        return;
    }
    let body = CastBody {
        src: crate::front::mir::tests::isize_ty(),
    };
    let mut cast = vec![body.store_item()];
    cast.extend(body.cast());
    let mut other = body.compare("Lt");
    other[0] = body.copy(COMPARED, J);
    for (head, expected) in [(body.compare("Lt"), RETYPED), (other, MASKED)] {
        let graph = body.lower_if(head, body.return_zero(), cast.clone());
        assert_eq!(count_casts(&graph), expected, "graph={}", graph.dump());
    }
}

/// An edge both outcomes take says nothing about the condition.
#[test]
fn bool_switch_outcome_needs_distinct_targets() {
    use majit_charon_reader::ullbc::SwitchTargets;
    let outcome = |then_bb, else_bb, succ| {
        super::bool_switch_outcome(&SwitchTargets::If(then_bb, else_bb), succ)
    };
    assert_eq!(outcome(1, 2, 1), Some(true));
    assert_eq!(outcome(1, 2, 2), Some(false));
    assert_eq!(outcome(1, 2, 3), None);
    assert_eq!(outcome(1, 1, 1), None);
}

/// An `i64` does not fit a 4-byte `usize`: the mask truncates a non-negative
/// source too.
#[test]
fn nonneg_branch_keeps_the_mask_of_a_truncating_cast() {
    if !at_word_size_4("nonneg_branch_keeps_the_mask_of_a_truncating_cast") {
        return;
    }
    let body = CastBody {
        src: crate::front::mir::tests::i64_ty(),
    };
    let graph = body.lower_if(body.compare("Lt"), body.return_zero(), body.cast());
    assert_eq!(count_casts(&graph), MASKED, "graph={}", graph.dump());
}

/// A word that fills the Int box has no mask, with or without a branch.
#[test]
fn word_sized_cast_is_a_retype_at_word_size_8() {
    use crate::front::mir::tests::{i64_ty, interior_bb, interior_return, isize_ty};
    if crate::layout::target_word_size() != 8 {
        return;
    }
    for src in [isize_ty(), i64_ty()] {
        let body = CastBody { src };
        for graph in [
            body.lower(vec![interior_bb(body.cast(), interior_return())]),
            body.lower_if(body.compare("Lt"), body.return_zero(), body.cast()),
            body.lower_if(body.compare("Lt"), body.cast(), body.return_zero()),
        ] {
            assert_eq!(count_casts(&graph), RETYPED, "graph={}", graph.dump());
        }
    }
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

/// `p as *mut c_void` of a CCHARP `p` (`msync(start.add(offset))`):
/// `rbuiltin.py` `gen_cast` emits `cast_ptr_to_int`, then
/// `cast_int_to_ptr(VOIDP, int)`.
#[test]
fn ccharp_to_voidp_goes_through_cast_ptr_to_int() {
    let mut graph = FunctionGraph::new("test");
    let bb = graph.startblock;
    let addr = graph
        .push_op_var(bb, OpKind::ConstInt(8), true)
        .expect("addr");
    let ccharp = super::emit_cast_int_to_ccharp(&mut graph, bb, addr);
    super::emit_cast_int_to_voidp(&mut graph, bb, ccharp.clone());
    let calls: Vec<_> = graph.blocks[bb.0]
        .operations
        .iter()
        .filter_map(|op| match &op.kind {
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                args,
                ..
            } => Some((
                segments.last().expect("leaf").as_str(),
                args.last().and_then(|arg| arg.as_variable()).cloned(),
                op.result.clone(),
            )),
            _ => None,
        })
        .collect();
    let leaves: Vec<_> = calls.iter().map(|(leaf, ..)| *leaf).collect();
    assert_eq!(
        leaves,
        ["cast_int_to_ptr", "cast_ptr_to_int", "cast_int_to_ptr"]
    );
    assert_eq!(calls[1].1, Some(ccharp));
    assert_eq!(calls[2].1, calls[1].2);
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

#[test]
fn signedness_retype_op_stamps_signed_concretetype() {
    use crate::codewriter::type_state::ConcreteType;

    let mut graph = FunctionGraph::new("signedness_retype_concretetype");
    let arg = graph.alloc_value_var_with_type(ConcreteType::Signed);
    let (_op_signed, res_signed) = super::signedness_retype_op(&mut graph, arg.clone(), true);
    let (_op_unsigned, res_unsigned) = super::signedness_retype_op(&mut graph, arg, false);
    assert_eq!(
        FunctionGraph::concretetype_of(&res_signed),
        ConcreteType::Signed
    );
    assert_eq!(
        FunctionGraph::concretetype_of(&res_unsigned),
        ConcreteType::Signed
    );
}

#[test]
fn raw_struct_ptr_lltype_keeps_quasi_rank_by_value() {
    use crate::model::ImmutableRank;
    use crate::translator::rtyper::lltypesystem::lltype::{GcKind, LowLevelType, Struct};
    use crate::translator::rtyper::rclass::{IR_QUASIIMMUTABLE, stamp_immutable_fields_by_value};

    let ranks = [("value".into(), ImmutableRank::QuasiImmutable)];
    let fields = vec![("value".into(), LowLevelType::Signed)];
    let mut a = Struct::registry_fields("Overlay", fields.clone(), GcKind::Raw);
    let mut b = Struct::registry_fields("Overlay", fields, GcKind::Raw);
    stamp_immutable_fields_by_value(&mut a, &ranks);
    stamp_immutable_fields_by_value(&mut b, &ranks);
    assert_eq!(a, b);
    assert_eq!(
        LowLevelType::Struct(Box::new(a.clone())),
        LowLevelType::Struct(Box::new(b))
    );
    let answer = a._immutable_field("value");
    assert_eq!(answer.ranking(), Some(IR_QUASIIMMUTABLE));
    assert!(!answer.is_truthy());
    assert!(answer.is_declared());
}
