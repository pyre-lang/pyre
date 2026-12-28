use super::{
    cast_call_segments, cast_kind_is_raw_ptr, cast_kind_is_scalar, instance_roots_match,
    int_binop_needs_ptr_to_int, item_lltype_for_size, same_width_signedness_cast_label,
};
use crate::test_support::mir_json;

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

/// Runs `test` once per target word model. The model is read once per process,
/// so the two whose pointer is 4 bytes run in child processes: x86, where
/// `lltype.Signed` is 4 bytes, and wasm32, where it is 8 (`signed_size_for`).
/// The caller goes on with the model of its own process.
fn at_every_word_model(test: &str) {
    if crate::layout::target_word_size() == 4 {
        return;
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
}

fn int_ty(sign: &str, atom: &str) -> serde_json::Value {
    serde_json::json!({"Scalar": {"Integer": {sign: atom}}})
}

/// Bodies of `fn(i: Src, j: Src, c: bool) -> Dst` around `i as Dst`. rustc
/// copies every operand into a temporary first:
/// `compared = copy i; cond = compared < 0; switch cond` and
/// `cast = copy i; _0 = cast as Dst`.
struct CastBody {
    src: serde_json::Value,
    dst: serde_json::Value,
    /// `Rvalue::Cast` instead of `Rvalue::UnaryOp(Cast)`: the two spellings
    /// have an arm each.
    rvalue_cast: bool,
}

const I: u64 = 1;
const J: u64 = 2;
const C: u64 = 3;
const COND: u64 = 4;
const COMPARED: u64 = 5;
const CAST: u64 = 6;

impl CastBody {
    fn new(src: &str, dst: &str) -> Self {
        CastBody {
            src: int_ty("Signed", src),
            dst: int_ty("Unsigned", dst),
            rvalue_cast: false,
        }
    }

    fn ty(&self, local: u64) -> serde_json::Value {
        match local {
            0 => self.dst.clone(),
            C | COND => crate::front::mir::tests::interior_bool(),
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

    /// `cond = local <op> value`, or `cond = value <op> local` when `mirrored`.
    fn compare(&self, local: u64, op: &str, value: &str, mirrored: bool) -> Vec<serde_json::Value> {
        let tested = serde_json::json!({"Move": self.place(COMPARED)});
        let value = self.literal(&self.src, value);
        let operands = if mirrored {
            serde_json::json!([op, value, tested])
        } else {
            serde_json::json!([op, tested, value])
        };
        vec![
            self.copy(COMPARED, local),
            self.assign(COND, serde_json::json!({"BinaryOp": operands})),
        ]
    }

    /// `_0 = i as Dst`.
    fn cast(&self) -> Vec<serde_json::Value> {
        let kind = serde_json::json!({"Scalar": self.dst["Scalar"]});
        let operand = serde_json::json!({"Move": self.place(CAST)});
        let rvalue = if self.rvalue_cast {
            serde_json::json!({"Cast": [kind, operand, self.dst]})
        } else {
            serde_json::json!({"UnaryOp": [{"Cast": kind}, operand]})
        };
        vec![self.copy(CAST, I), self.assign(0, rvalue)]
    }

    /// `_0 = 0`.
    fn return_zero(&self) -> Vec<serde_json::Value> {
        let zero = self.literal(&self.dst, "0");
        vec![self.assign(0, serde_json::json!({"Use": [zero, "No"]}))]
    }

    fn switch(&self, cond: u64, then_bb: u64, else_bb: u64) -> serde_json::Value {
        crate::front::mir::tests::interior_switch_if(
            serde_json::json!({"Move": self.place(cond)}),
            then_bb,
            else_bb,
        )
    }

    /// `head; if cond { 0 } else { i as Dst }`, or with the arms swapped when
    /// the cast is on the true side.
    fn lower_if(&self, head: Vec<serde_json::Value>, cast_when: bool) -> FunctionGraph {
        use crate::front::mir::tests::{interior_bb, interior_goto, interior_trailing_return};
        let (then_arm, else_arm) = if cast_when {
            (self.cast(), self.return_zero())
        } else {
            (self.return_zero(), self.cast())
        };
        self.lower(vec![
            interior_bb(head, self.switch(COND, 1, 2)),
            interior_bb(then_arm, interior_goto(3)),
            interior_bb(else_arm, interior_goto(3)),
            interior_trailing_return(),
        ])
    }

    /// `if i < 0 { 0 } else { i as Dst }`.
    fn proven(&self) -> FunctionGraph {
        self.lower_if(self.compare(I, "Lt", "0", false), false)
    }

    /// `i as Dst`.
    fn unproven(&self) -> FunctionGraph {
        use crate::front::mir::tests::{interior_bb, interior_return};
        self.lower(vec![interior_bb(self.cast(), interior_return())])
    }

    fn lower(&self, blocks: Vec<serde_json::Value>) -> FunctionGraph {
        use crate::front::mir::tests::{interior_caller, interior_local, llbc_with_types};
        let names = [None, Some("i"), Some("j"), Some("c"), None, None, None];
        let locals = (0u64..)
            .zip(names)
            .map(|(index, name)| interior_local(index, name, &self.ty(index)))
            .collect();
        let fun = interior_caller(
            "cast_it",
            3,
            vec![self.ty(I), self.ty(J), self.ty(C)],
            self.ty(0),
            locals,
            blocks,
        );
        let llbc = llbc_with_types("fixture", vec![], vec![fun]);
        crate::test_support::lower_function(&llbc, "cast_it").expect("lower cast_it")
    }
}

/// The `(SRC, DST, x)` arguments of every marker in `graph`.
fn cast_markers(graph: &mut FunctionGraph) -> Vec<&mut Vec<crate::model::LinkArg>> {
    graph
        .blocks
        .iter_mut()
        .flat_map(|block| &mut block.operations)
        .filter_map(|op| match &mut op.kind {
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                args,
                ..
            } if crate::codewriter::jtransform::is_cast_signed_to_unsigned_path(segments) => {
                Some(args)
            }
            _ => None,
        })
        .collect()
}

/// The JitCode of `graph` off the rtyped graph (Spine B) and off the graph the
/// front end built (Spine A).
struct Jitcodes {
    rtyped: std::sync::Arc<crate::jitcode::JitCode>,
    front: std::sync::Arc<crate::jitcode::JitCode>,
}

fn assemble(graph: &FunctionGraph) -> Jitcodes {
    let _lock = crate::translator::rtyper::cutover::specialize_test_lock();
    let config = crate::codewriter::jtransform::GraphTransformConfig::default();
    let path = crate::parse::CallPath::from_segments(["fixture", "cast_it"]);
    let mut callcontrol = crate::codewriter::call::CallControl::new();
    callcontrol.register_function_graph(path.clone(), graph.clone());
    callcontrol.find_all_graphs_for_tests();
    let mut codewriter = crate::codewriter::codewriter::CodeWriter::new();
    codewriter.run_two_phase_prepass(&callcontrol);
    let rtyped = codewriter
        .opname_spine_jitcode_for_two_phase_subject(&path, &mut callcontrol, &config, 0)
        .unwrap_or_else(|| panic!("cast_it is not rtyped; graph={}", graph.dump()));
    let front = std::sync::Arc::new(crate::jitcode::JitCode::new("cast_it"));
    codewriter.transform_graph_to_jitcode(
        graph,
        &path,
        &mut callcontrol,
        &config,
        &front,
        false,
        0,
    );
    Jitcodes { rtyped, front }
}

/// How often `jitcode` masks with the low `size` bytes. The bodies here have
/// no other binary operation.
fn count_masks(jitcode: &crate::jitcode::JitCode, size: u32) -> usize {
    let dump = jitcode.dump();
    let mask = format!("${} ->", (1u64 << (8 * size)) - 1);
    let masks = dump.lines().filter(|line| line.contains(&mask)).count();
    let binops = dump.lines().filter(|line| line.contains(" binop ")).count();
    assert_eq!(masks, binops, "every binop is a mask; dump:\n{dump}");
    masks
}

/// Same-width casts, with their size on this target.
fn same_width_casts() -> Vec<(CastBody, u32)> {
    vec![
        (
            CastBody::new("Isize", "Usize"),
            crate::layout::target_word_size() as u32,
        ),
        (CastBody::new("I32", "U32"), 4),
        (CastBody::new("I16", "U16"), 2),
        (CastBody::new("I8", "U8"), 1),
    ]
}

/// The front end does not look at ranges: each signed to unsigned cast of
/// equal width below `Signed` is one marker, from both cast arms and on both
/// sides of a branch. A cast as wide as `Signed` has none.
#[test]
fn same_width_cast_below_signed_is_a_marker() {
    use crate::flowspace::model::ConstValue;
    use crate::translator::rtyper::lltypesystem::rffi::size_and_sign;
    at_every_word_model("same_width_cast_below_signed_is_a_marker");
    let signed = crate::layout::target_signed_size() as u32;
    for (mut body, size) in same_width_casts() {
        for rvalue_cast in [false, true] {
            body.rvalue_cast = rvalue_cast;
            for mut graph in [body.proven(), body.unproven()] {
                let dump = graph.dump();
                let types: Vec<Vec<_>> = cast_markers(&mut graph)
                    .into_iter()
                    .map(|args| {
                        args[..2]
                            .iter()
                            .map(|arg| match arg {
                                crate::model::LinkArg::Const(c) => match &c.value {
                                    ConstValue::LowLevelType(ty) => size_and_sign(ty).unwrap(),
                                    other => panic!("{other:?} is not a type"),
                                },
                                other => panic!("{other:?} is not a Constant"),
                            })
                            .collect()
                    })
                    .collect();
                let expected = if size < signed {
                    vec![vec![(size as usize, false), (size as usize, true)]]
                } else {
                    vec![]
                };
                assert_eq!(types, expected, "{} bytes; graph={dump}", size);
            }
        }
    }
}

/// `_compare_helper` (`binaryop.py`) makes `i` nonneg on one side of every
/// comparison with 0. The cast there has no mask, and the same cast on the
/// other side has one.
#[test]
fn a_branch_that_proves_nonneg_drops_the_mask() {
    at_every_word_model("a_branch_that_proves_nonneg_drops_the_mask");
    let signed = crate::layout::target_signed_size() as u32;
    for (body, size) in same_width_casts() {
        if size >= signed {
            continue;
        }
        for (op, mirrored_op, holds_when) in [
            ("Lt", "Gt", false),
            ("Le", "Ge", false),
            ("Ne", "Ne", false),
            ("Ge", "Le", true),
            ("Gt", "Lt", true),
            ("Eq", "Eq", true),
        ] {
            for (op, mirrored) in [(op, false), (mirrored_op, true)] {
                for cast_when in [true, false] {
                    let graph = body.lower_if(body.compare(I, op, "0", mirrored), cast_when);
                    let jitcodes = assemble(&graph);
                    assert_eq!(
                        count_masks(&jitcodes.rtyped, size),
                        usize::from(cast_when != holds_when),
                        "{size} bytes, {op} 0, mirrored {mirrored}, cast when {cast_when}; dump:\n{}",
                        jitcodes.rtyped.dump()
                    );
                }
            }
        }
    }
}

#[test]
fn an_unproven_same_width_cast_keeps_the_mask() {
    use crate::front::mir::tests::{interior_bb, interior_goto, interior_trailing_return};
    at_every_word_model("an_unproven_same_width_cast_keeps_the_mask");
    let signed = crate::layout::target_signed_size() as u32;
    for (body, size) in same_width_casts() {
        if size >= signed {
            continue;
        }
        let masked = |graph: FunctionGraph, what: &str| {
            let jitcodes = assemble(&graph);
            assert_eq!(
                count_masks(&jitcodes.rtyped, size),
                1,
                "{size} bytes, {what}; dump:\n{}",
                jitcodes.rtyped.dump()
            );
        };
        masked(body.unproven(), "no branch");
        masked(
            body.lower_if(body.compare(I, "Lt", "0", false), true),
            "the negative side",
        );
        // `i < -1` is false for -1.
        masked(
            body.lower_if(body.compare(I, "Lt", "-1", false), false),
            "compared with -1",
        );
        masked(
            body.lower_if(body.compare(J, "Lt", "0", false), false),
            "another value compared",
        );
        // `if c { if i < 0 { return 0 } } i as Dst`.
        masked(
            body.lower(vec![
                interior_bb(vec![], body.switch(C, 1, 3)),
                interior_bb(body.compare(I, "Lt", "0", false), body.switch(COND, 2, 3)),
                interior_bb(body.return_zero(), interior_goto(4)),
                interior_bb(body.cast(), interior_goto(4)),
                interior_trailing_return(),
            ]),
            "a proven and an unproven path merge",
        );
    }
}

/// `if c || i < 0 { 0 } else { i as Dst }`, the shape around the cast in
/// `ll_dict_setitem_lookup_done_orig`: only the second test proves anything,
/// and every path to the cast goes through it.
#[test]
fn a_branch_after_another_test_drops_the_mask() {
    use crate::front::mir::tests::{interior_bb, interior_goto, interior_trailing_return};
    at_every_word_model("a_branch_after_another_test_drops_the_mask");
    let signed = crate::layout::target_signed_size() as u32;
    for (body, size) in same_width_casts() {
        if size >= signed {
            continue;
        }
        let graph = body.lower(vec![
            interior_bb(vec![], body.switch(C, 2, 1)),
            interior_bb(body.compare(I, "Lt", "0", false), body.switch(COND, 2, 3)),
            interior_bb(body.return_zero(), interior_goto(4)),
            interior_bb(body.cast(), interior_goto(4)),
            interior_trailing_return(),
        ]);
        let jitcodes = assemble(&graph);
        assert_eq!(
            count_masks(&jitcodes.rtyped, size),
            0,
            "{size} bytes; dump:\n{}",
            jitcodes.rtyped.dump()
        );
    }
}

/// An unsigned annotation is always nonneg. It is not a proof about the signed
/// value the word holds.
#[test]
fn an_unsigned_operand_keeps_the_mask() {
    let mut graph = CastBody::new("I32", "U32").unproven();
    for op in graph
        .blocks
        .iter_mut()
        .flat_map(|block| &mut block.operations)
    {
        if let OpKind::Input { name, ty, .. } = &mut op.kind
            && name == "i"
        {
            *ty = ValueType::Unsigned;
        }
    }
    let jitcodes = assemble(&graph);
    assert_eq!(
        count_masks(&jitcodes.rtyped, 4),
        1,
        "dump:\n{}",
        jitcodes.rtyped.dump()
    );
}

/// An `i64` does not fit the 4-byte `usize` of wasm32: the mask truncates a
/// non-negative source too.
#[test]
fn a_truncating_cast_keeps_the_mask_of_a_nonneg_source() {
    at_every_word_model("a_truncating_cast_keeps_the_mask_of_a_nonneg_source");
    if crate::layout::target_word_size() >= crate::layout::target_signed_size() {
        return;
    }
    let body = CastBody::new("I64", "Usize");
    for mut graph in [body.proven(), body.unproven()] {
        assert!(cast_markers(&mut graph).is_empty(), "{}", graph.dump());
        let jitcodes = assemble(&graph);
        for jitcode in [&jitcodes.rtyped, &jitcodes.front] {
            assert_eq!(count_masks(jitcode, 4), 1, "dump:\n{}", jitcode.dump());
        }
    }
}

/// A graph the rtyper skipped goes to the codewriter as the front end built
/// it. Nothing there proves the operand non-negative, and the width of the
/// mask does not depend on what the result was stamped with.
#[test]
fn a_front_graph_keeps_the_mask_whatever_the_stamp() {
    use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
    at_every_word_model("a_front_graph_keeps_the_mask_whatever_the_stamp");
    let signed = crate::layout::target_signed_size() as u32;
    for (body, size) in same_width_casts() {
        if size >= signed {
            continue;
        }
        for graph in [body.proven(), body.unproven()] {
            for stamp in [
                None,
                Some(LowLevelType::Signed),
                Some(LowLevelType::Unsigned),
            ] {
                for op in graph.blocks.iter().flat_map(|block| &block.operations) {
                    if let OpKind::Call { .. } = &op.kind {
                        op.result
                            .as_ref()
                            .expect("the marker has a result")
                            .set_concretetype(stamp.clone());
                    }
                }
                let jitcodes = assemble(&graph);
                assert_eq!(
                    count_masks(&jitcodes.front, size),
                    1,
                    "{size} bytes, stamped {stamp:?}; dump:\n{}",
                    jitcodes.front.dump()
                );
            }
        }
    }
}

/// The marker names both types so the rtyper can refuse a pair it does not
/// mean anything for.
#[test]
fn a_marker_with_other_widths_is_a_typer_error() {
    use crate::flowspace::model::ConstValue;
    use crate::translator::rtyper::cutover::{specialize_legacy_graph, specialize_test_lock};
    use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
    use crate::translator::rtyper::lltypesystem::rffi;
    let _lock = specialize_test_lock();
    let body = CastBody::new("I32", "U32");
    let rtype = |src: &LowLevelType, dst: &LowLevelType| {
        let mut graph = body.unproven();
        let constant = |ty: &LowLevelType| {
            crate::model::LinkArg::from(ConstValue::LowLevelType(Box::new(ty.clone())))
        };
        for args in cast_markers(&mut graph) {
            args[0] = constant(src);
            args[1] = constant(dst);
        }
        specialize_legacy_graph(&graph).map(|_| ())
    };
    rtype(&rffi::INT, &rffi::UINT).expect("INT -> UINT is the cast the marker is for");
    for (src, dst) in [
        (&*rffi::SHORT, &*rffi::UINT),
        (&*rffi::INT, &*rffi::USHORT),
        (&*rffi::UINT, &*rffi::UINT),
        (&*rffi::INT, &*rffi::INT),
        (&LowLevelType::Signed, &LowLevelType::Unsigned),
    ] {
        let err = rtype(src, dst).expect_err("not a same-width cast below Signed");
        assert!(
            err.to_string()
                .contains("is not a same-width signed to unsigned cast"),
            "{src:?} -> {dst:?}: {err}"
        );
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

/// A raw byte pointer is a `Ptr`, not the integer `rtype_cast_int_to_ptr`
/// takes, so its address word comes from `cast_ptr_to_int`.
#[test]
fn emit_cast_int_to_strptr_of_a_byte_pointer_takes_its_address_word() {
    use crate::translator::rtyper::lltypesystem::rffi::CCHARP;
    let mut graph = FunctionGraph::new("test");
    let bb = graph.startblock;
    let ptr = graph.alloc_value_var_with_type(crate::model::ConcreteType::Signed);
    ptr.set_concretetype(Some((*CCHARP).clone()));
    super::emit_cast_int_to_strptr(&mut graph, bb, ptr.clone(), Some("unicodeobject::Utf8Str"));
    let ops = &graph.block(bb).operations;
    let word = match &ops[0].kind {
        OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            args,
            result_ty: ValueType::Int,
        } if segments.last().map(String::as_str) == Some("cast_ptr_to_int") => {
            assert_eq!(args[..], [crate::model::LinkArg::Value(ptr)]);
            ops[0].result.as_ref().expect("cast_ptr_to_int result")
        }
        other => panic!("expected cast_ptr_to_int, got {other:?}"),
    };
    two_arg_strptr_raw(ops, word);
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

/// `rffi.py` `VOIDP` and `CONST_CCHARP` have the item of `CCHARP` and other
/// hints: raw char arrays, but not `CCHARP`.
#[test]
fn only_ccharp_itself_is_ccharp() {
    use crate::translator::rtyper::lltypesystem::rffi::{CCHARP, CONST_CCHARP, VOIDP};
    for (ty, is_ccharp) in [(&*CCHARP, true), (&*CONST_CCHARP, false), (&*VOIDP, false)] {
        assert_eq!(super::lltype_is_ccharp(ty), is_ccharp, "{ty:?}");
        assert!(super::lltype_is_raw_char_array_ptr(ty), "{ty:?}");
    }
}

/// `lltype.py` `GcArray(Char)` has the item of `Array(Char)` and is a GC
/// object.
#[test]
fn pointer_to_a_gc_array_is_not_a_raw_array_pointer() {
    use crate::translator::rtyper::lltypesystem::lltype::{Array, LowLevelType, Ptr, PtrTarget};
    let gc = LowLevelType::Ptr(Box::new(Ptr {
        TO: PtrTarget::Array(Array::gc(LowLevelType::Char)),
    }));
    assert_eq!(super::raw_array_ptr_item(&gc), None);
    assert!(!super::lltype_is_raw_char_array_ptr(&gc));
}

/// `interior_header_base` stamps `Ptr(ARRAY)` on both the recovered
/// Local header and the synthetic `entries` FieldRead
/// (`jtransform.py` `rewrite_op_getinteriorfield`; `rordereddict.py`
/// `get_ll_dict`).
#[test]
fn interior_header_base_stamps_concrete_array_on_local_and_entries() {
    use super::{InteriorFieldAlias, InteriorHeader};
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
    let inputs = crate::front::mir::tests::LoweringInputs::new(&llbc);
    let mut lowering = inputs.lowering(&llbc, &body, "fixture");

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
                    "kind": mir_json::call(
                        mir_json::fun(1, empty_generics()),
                        serde_json::json!([
                                    {"Read": interior_place(1, &result_ty)},
                                    {"Const": ["ZeroSized", fn_ty]}
                                ]),
                        interior_place(0, &result_ty),
                        2,
                        1,
                    ),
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

/// A block that returns `returned` on one exit of `is_(p, nullptr(STR))`
/// and a live string on the other, after the return pass.
/// `returned` builds the value out of `p`.
fn return_behind_null_test(
    returned: impl FnOnce(
        &mut FunctionGraph,
        crate::model::BlockId,
        &crate::flowspace::model::Variable,
    ) -> crate::model::LinkArg,
    exitcase: bool,
) -> (usize, crate::model::LinkArg, crate::model::LinkArg) {
    let mut graph = FunctionGraph::new("null_test_return");
    graph.return_is_str = true;
    let (block, args) = graph.create_block_with_arg_vars(2);
    let null = super::intern_dest_typed_nullptr(&mut graph, block, "str");
    let is_none = graph
        .push_op_var(
            block,
            OpKind::BinOp {
                op: "is_".to_string(),
                lhs: args[0].clone(),
                rhs: null,
                result_ty: ValueType::Int,
            },
            true,
        )
        .unwrap();
    let before = returned(&mut graph, block, &args[0]);
    let returnblock = graph.returnblock;
    graph.set_branch(
        block,
        is_none,
        returnblock,
        vec![args[1].clone()],
        returnblock,
        vec![args[1].clone()],
    );
    let index = graph
        .block(block)
        .exits
        .iter()
        .position(|link| link.exitcase == Some(crate::model::ExitCase::Bool(exitcase)))
        .expect("exit");
    graph.block_mut(block).exits[index].args[0] = before.clone();
    let rewrites = super::intern_constant_null_returns(&mut graph);
    let after = graph.block(block).exits[index].args[0].clone();
    let other = graph.block(block).exits[1 - index].args[0].clone();
    assert_eq!(other, crate::model::LinkArg::Value(args[1].clone()));
    if rewrites > 0 {
        let var = after.as_variable().expect("interned null");
        assert!(super::graph_var_is_constant_null(&graph, var));
        assert_eq!(
            var.concretetype().as_ref(),
            Some(&*crate::translator::rtyper::lltypesystem::rstr::STRPTR)
        );
    }
    (rewrites, before, after)
}

/// A null that both arms of a diamond forward, and one that a loop carries
/// round its back edge, are the constant. A phi with one other incoming is not.
#[test]
fn a_null_forwarded_over_several_paths_is_the_constant() {
    let mut graph = FunctionGraph::new("null_paths");
    let (entry, args) = graph.create_block_with_arg_vars(2);
    let (cond, other) = (args[0].clone(), args[1].clone());
    let null = super::intern_dest_typed_nullptr(&mut graph, entry, "str");
    let (left, left_args) = graph.create_block_with_arg_vars(2);
    let (right, right_args) = graph.create_block_with_arg_vars(2);
    let (join, joined) = graph.create_block_with_arg_vars(3);
    graph.set_branch(
        entry,
        cond.clone(),
        left,
        vec![null.clone(), cond.clone()],
        right,
        vec![null, cond],
    );
    graph.set_goto(
        left,
        join,
        vec![
            left_args[0].clone(),
            left_args[0].clone(),
            left_args[1].clone(),
        ],
    );
    graph.set_goto(
        right,
        join,
        vec![right_args[0].clone(), other, right_args[1].clone()],
    );
    let returnblock = graph.returnblock;
    graph.set_branch(
        join,
        joined[2].clone(),
        join,
        joined.clone(),
        returnblock,
        vec![joined[0].clone()],
    );
    assert!(super::graph_var_is_constant_null(&graph, &joined[0]));
    assert!(!super::graph_var_is_constant_null(&graph, &joined[1]));
}

/// The tested string is returned as it is, also through a pointer cast.
/// On the False exit it is the payload of the Some arm.
#[test]
fn string_return_behind_a_null_test_is_not_interned() {
    for exitcase in [false, true] {
        let (rewrites, before, after) =
            return_behind_null_test(|_, _, p| crate::model::LinkArg::Value(p.clone()), exitcase);
        assert_eq!((rewrites, &after), (0, &before), "exit {exitcase}");
        let (rewrites, before, after) = return_behind_null_test(
            |graph, block, p| {
                let cast = crate::model::cast_instance_call("GCREF", p.clone());
                crate::model::LinkArg::Value(graph.push_op_var(block, cast, true).unwrap())
            },
            exitcase,
        );
        assert_eq!((rewrites, &after), (0, &before), "cast, exit {exitcase}");
    }
}

/// A constant null, as a variable or as the link's own constant, is
/// interned as `nullptr(STR)`.
#[test]
fn constant_null_return_is_interned() {
    for exitcase in [false, true] {
        let (rewrites, before, after) = return_behind_null_test(
            |graph, block, _| {
                crate::model::LinkArg::Value(
                    graph
                        .push_op_var(block, OpKind::ConstRefNull, true)
                        .unwrap(),
                )
            },
            exitcase,
        );
        assert_eq!(rewrites, 1);
        assert_ne!(after, before);
        let (rewrites, before, after) = return_behind_null_test(
            |_, _, _| {
                crate::model::LinkArg::Const(crate::flowspace::model::Constant::new(
                    crate::flowspace::model::ConstValue::None,
                ))
            },
            exitcase,
        );
        assert_eq!(rewrites, 1);
        assert_ne!(after, before);
    }
}
