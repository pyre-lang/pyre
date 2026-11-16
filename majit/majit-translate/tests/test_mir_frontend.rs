//! End-to-end smoke tests for the MIR-driven flowspace driver.
//!
//! The corpus snapshot at `majit/charon-corpus/corpus.ullbc` is the
//! input and the regression fixture for the production MIR frontend.

mod common;

use common::{
    CORPUS_LLBC, INTERPRETER_LLBC, JIT_LLBC, MODULE_LLBC, OBJECT_LLBC, RLIB_LLBC,
    build_semantic_program_from_llbcs_with_static_addrs_and_function_names, load_llbc,
    load_llbc_if_present, lower_named, with_shared_lowering,
};
use common::{build_semantic_program_from_llbc, lower_function};
use majit_charon_reader::ullbc::{CallFunc, CallKind, FunId, NameSeg, TermKind};
use majit_charon_reader::{FunDecl, Llbc};
use majit_translate::front::mir::{
    LowerError, harvest_path_for_fun_decl, lower_fun_decl, registered_path_for_fun_decl,
    scope_owner_identity,
};
use majit_translate::model::{CallTarget, OpKind};

/// Load `corpus.ullbc` once and share it across every test.
fn load_corpus() -> &'static Llbc {
    load_llbc(CORPUS_LLBC)
}

/// BFS the set of blocks reachable from the graph's startblock. Count
/// assertions walk this set so leftover merge blocks after a combinator
/// body is extracted do not inflate the totals.
fn reachable_blocks(
    graph: &majit_translate::model::FunctionGraph,
) -> std::collections::HashSet<majit_translate::model::BlockId> {
    let mut seen = std::collections::HashSet::new();
    let mut stack = vec![graph.startblock];
    while let Some(id) = stack.pop() {
        if !seen.insert(id) {
            continue;
        }
        for l in &graph.block(id).exits {
            stack.push(l.target);
        }
    }
    seen
}

/// Charon's `source_text` for an item includes leading `#[...]` attributes
/// and `//` / `///` comment lines. Matchers that pin a FunDecl by the
/// function signature skip those so they stay anchored at `fn` / `pub fn`.
///
/// `FrameBox::new` is `source_text: null` (long DocComments plus
/// `#[majit_macros::unroll_safe]`); [`fun_source_starts_with`] recovers
/// that one from the first argument name.
fn source_after_leading_attrs_and_comments(text: &str) -> &str {
    let mut rest = text;
    loop {
        rest = rest.trim_start();
        if rest.starts_with("#[") {
            let bytes = rest.as_bytes();
            let mut depth = 0usize;
            let mut i = 0usize;
            while i < bytes.len() {
                match bytes[i] {
                    b'[' => depth += 1,
                    b']' => {
                        depth = depth.saturating_sub(1);
                        if depth == 0 {
                            i += 1;
                            break;
                        }
                    }
                    _ => {}
                }
                i += 1;
            }
            rest = &rest[i..];
        } else if rest.starts_with("//") {
            rest = match rest.find('\n') {
                Some(n) => &rest[n + 1..],
                None => "",
            };
        } else {
            return rest;
        }
    }
}

fn fun_source_starts_with(fd: &majit_charon_reader::FunDecl, prefix: &str) -> bool {
    if let Some(text) = fd.item_meta.source_text.as_deref() {
        return source_after_leading_attrs_and_comments(text).starts_with(prefix);
    }
    prefix == "pub fn new(frame: PyFrame)"
        && fd.item_meta.name_path_str().contains("pyframe")
        && fd.item_meta.name_path_str().ends_with("::new")
        && fd.first_arg_local_name().as_deref() == Some("frame")
}

#[test]
fn lowers_straight_line_add() {
    let llbc = load_corpus();
    let graph = lower_function(llbc, "straight_line_add").expect("lowering");
    // FunctionGraph.name keeps the full Charon-qualified path
    // because it identifies the LLBC source — only the
    // SemanticFunction.name has the crate-prefix stripping applied
    // at SemanticProgram build time.
    assert_eq!(graph.name, "charon_corpus::straight_line_add");

    let startblock = graph.block(graph.startblock);
    assert_eq!(
        startblock.inputargs.len(),
        3,
        "straight_line_add takes three i64 args"
    );
    // Charon emits 11 MIR BBs: three overflow Call/Assert pairs, a Return,
    // and cleanup UnwindResume/UndefinedBehavior blocks. The reader
    // rewrites each overflow Call into Assign+Assert on the call block.
    // `FlowContext.build_flow` records a block only when `pendingblocks`
    // reaches it, and the lowering never follows `on_unwind`, so cleanup
    // and the emptied Assert targets are not recorded. bb0 maps onto
    // startblock; returnblock and exceptblock are the other sentinels.
    // 4 reachable MIR blocks + those two sentinels = 6.
    assert_eq!(
        graph.blocks.len(),
        6,
        "4 reachable MIR bbs + returnblock + exceptblock"
    );

    // At least one of the MIR blocks should carry a BinOp operation
    // (the AddChecked / MulChecked / AddChecked sequence collapses to
    // three BinOp ops once the overflow asserts are stripped).
    use majit_translate::model::OpKind;
    let mut binop_count = 0usize;
    for b in &graph.blocks {
        for op in &b.operations {
            if matches!(op.kind, OpKind::BinOp { .. }) {
                binop_count += 1;
            }
        }
    }
    assert_eq!(
        binop_count, 3,
        "expected 3 BinOps for the a + b * 2 + c chain"
    );
}

#[test]
fn lowers_branch_loop_sum_with_calls_and_discriminant() {
    // `branch_loop_sum` exercises three surfaces together: `Call`
    // terminators (`slice.iter()` / `Iterator::next`), `Drop`
    // terminators, and `Rvalue::Discriminant` on the iterator's
    // `Option<&i64>` step result.
    let llbc = load_corpus();
    let graph = lower_function(llbc, "branch_loop_sum").expect("lowering");
    assert_eq!(graph.name, "charon_corpus::branch_loop_sum");

    use majit_translate::model::{CallTarget, OpKind};
    let mut call_count = 0usize;
    let mut discr_count = 0usize;
    for b in &graph.blocks {
        for op in &b.operations {
            match &op.kind {
                // An Abort terminator lowers the `exc_from_raise` op
                // pair (`simple_call(const(exc_class))` + `type(evalue)`)
                // into its block; exclude those raise-machinery ops so
                // the count characterizes the body's own calls.
                // `keepalive_until_here` is `objectmodel.keepalive_until_here`.
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                } if matches!(
                    segments.first().map(String::as_str),
                    Some("simple_call" | "type")
                ) || segments.iter().any(|s| s == "keepalive_until_here") => {}
                OpKind::Call { .. } => call_count += 1,
                OpKind::FieldRead { field, .. } if field.name == "__discriminant" => {
                    discr_count += 1
                }
                _ => {}
            }
        }
    }
    // `branch_loop_sum` iterates the `(items, length)` pair of its `&[i64]`:
    // `range(0, intmask(length))` and its `iter` op, `Iterator::next` lifted
    // to the `[__iter_next]` op, the item read `ll_slice_getitem_fast_i`
    // at `r_uint(index)`, and `intmask` of that `usize` helper result
    // (`cast_uint_to_int`) so the signed item stays Signed.
    assert_eq!(
        call_count, 7,
        "expected 7 body Call ops (intmask, range, iter, next, r_uint, getitem, intmask)"
    );
    // The `next`-diamond rewrite (`front::iter_next`) replaces the
    // `Option` step's `__discriminant` switch with the `next` op's
    // StopIteration exception edge, so the discriminant read is consumed
    // and its (now-unreachable) block dropped.
    assert_eq!(
        discr_count, 0,
        "the Option __discriminant read is consumed by the next rewrite"
    );
}

#[test]
fn lowers_strategy_len_with_discriminant_switch() {
    let llbc = load_corpus();
    let graph = lower_function(llbc, "strategy_len").expect("lowering");
    assert_eq!(graph.name, "charon_corpus::strategy_len");
    // bb0 Discriminant + Switch, bb1/bb2/bb3 arm bodies + Return.
    // bb4 is the Abort default of that switch, outside the edges the
    // lowering emits, so it is not recorded. 4 reachable MIR bbs +
    // returnblock + exceptblock = 6.
    assert_eq!(graph.blocks.len(), 6);
}

/// Charon `TerminatorKind::Panic` lowers the same implicit
/// `AssertionError` raise as the older `Abort` terminator.
#[test]
fn a_panic_terminator_raises_implicitly_like_abort() {
    use majit_charon_reader::ullbc::TermKind;
    use majit_translate::front::mir::{LowerContext, lower_fun_decl};
    use majit_translate::model::LinkArg;

    let span = serde_json::json!({
        "data": {"file_id": 0, "beg": {"line": 0, "col": 0}, "end": {"line": 0, "col": 0}},
        "generated_from_span": null
    });
    let unit = serde_json::json!({"Tuple": []});
    let local = serde_json::json!({
        "index": 0,
        "name": null,
        "span": span,
        "ty": unit
    });
    let panic_name = serde_json::json!([
        {"Ident": ["core", 0]},
        {"Ident": ["panicking", 0]},
        {"Ident": ["panic_fmt", 0]}
    ]);
    let fun = |id: u64, leaf: &str, term: serde_json::Value| {
        serde_json::json!({
            "def_id": id,
            "item_meta": {
                "name": [{"Ident": ["probe", 0]}, {"Ident": [leaf, 0]}],
                "span": span,
                "source_text": null,
                "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
                "is_local": true
            },
            "signature": {"is_unsafe": false, "inputs": [], "output": unit},
            "body": {"Unstructured": {
                "span": span,
                "locals": {"arg_count": 0, "locals": [local]},
                "body": [{
                    "statements": [],
                    "terminator": {"span": span, "kind": term},
                    "kind": "Regular"
                }]
            }}
        })
    };
    let file = serde_json::json!({
        "charon_version": "0.1.281",
        "has_errors": false,
        "translated": {
            "crate_name": "probe",
            "type_decls": [],
            "fun_decls": [
                fun(0, "abort_raise", serde_json::json!({"Abort": {"Panic": panic_name.clone()}})),
                fun(1, "panic_raise", serde_json::json!({
                    "Panic": {"name": panic_name, "on_unwind": 0}
                })),
                fun(2, "panic_call_raise", serde_json::json!({
                    "Panic": {"call": {
                        "func": {"Regular": {"kind": {"Fun": 0}, "generics": {}}},
                        "args": [], "safety": "Inherit"
                    }, "on_unwind": 0}
                }))
            ],
            "global_decls": [],
            "trait_decls": [],
            "trait_impls": []
        }
    });
    let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture parses");
    let panic_body = llbc
        .fn_by_id(1)
        .and_then(|fd| fd.unstructured())
        .expect("panic body");
    assert!(
        matches!(panic_body.body()[0].term(&llbc), Ok(TermKind::Panic { .. })),
        "the Panic JSON shape must decode as TermKind::Panic"
    );

    let context = LowerContext::new(&llbc);
    let abort_graph =
        lower_fun_decl(&context, llbc.fn_by_id(0).expect("abort_raise")).expect("lower abort");
    let panic_graph =
        lower_fun_decl(&context, llbc.fn_by_id(1).expect("panic_raise")).expect("lower panic");

    let implicit_raises = |graph: &majit_translate::model::FunctionGraph| {
        graph
            .blocks
            .iter()
            .filter(|b| {
                b.exits.iter().any(|l| {
                    l.target == graph.exceptblock
                        && l.args.len() == 2
                        && matches!(l.args[0], LinkArg::Const(_))
                        && matches!(l.args[1], LinkArg::Const(_))
                })
            })
            .count()
    };
    assert_eq!(implicit_raises(&abort_graph), 1);
    assert_eq!(implicit_raises(&panic_graph), 1);
    // Charon's reconstruct_panic_calls::Transform now retains the Call.
    // This is still the same implicit exception edge, not a residual call.
    let panic_call_graph = lower_fun_decl(&context, llbc.fn_by_id(2).expect("panic_call_raise"))
        .expect("lower current Panic Call");
    assert_eq!(implicit_raises(&panic_call_graph), 1);
}

/// A generic two-variant enum `SwitchInt` with one 0 arm and a panic-abort
/// default is niche-shaped for the mask, so the panic block is recorded.
/// Lowering still routes on `niche_disc_vars`, so the generic path filters
/// the panic default link and the extra block has no incoming edge.
#[test]
fn generic_one_arm_switchint_panic_default_lowers() {
    use majit_translate::front::mir::{LowerContext, lower_fun_decl};
    use majit_translate::model::ExitSwitch;

    let span = serde_json::json!({
        "data": {"file_id": 0, "beg": {"line": 0, "col": 0}, "end": {"line": 0, "col": 0}},
        "generated_from_span": null
    });
    let unit = serde_json::json!({"Tuple": []});
    let i64_ty = serde_json::json!({"Scalar": {"Integer": {"Signed": "I64"}}});
    let enum_ty = serde_json::json!({
        "Adt": {
            "id": 0,
            "generics": {
                "regions": [],
                "types": [],
                "const_generics": [],
                "trait_refs": []
            }
        }
    });
    let item_meta = |path: &[&str]| {
        serde_json::json!({
            "name": path.iter().map(|seg| serde_json::json!({"Ident": [seg, 0]})).collect::<Vec<_>>(),
            "span": span,
            "source_text": null,
            "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
            "is_local": true
        })
    };
    let local = |index: u64, ty: &serde_json::Value| {
        serde_json::json!({
            "index": index,
            "name": null,
            "span": span,
            "ty": ty
        })
    };
    let place = |index: u64, ty: &serde_json::Value| serde_json::json!({"kind": {"Local": index}, "ty": ty});
    let variant = |name: &str, disc: u64| {
        serde_json::json!({
            "name": name,
            "fields": [{"name": null, "ty": i64_ty}],
            "discriminant": {"Scalar": {"Unsigned": ["U8", disc.to_string()]}}
        })
    };
    let file = serde_json::json!({
        "charon_version": "0.1.281",
        "has_errors": false,
        "translated": {
            "crate_name": "probe",
            "type_decls": [{
                "def_id": 0,
                "item_meta": item_meta(&["probe", "AB"]),
                "kind": {"Enum": [variant("A", 0), variant("B", 1)]}
            }],
            "fun_decls": [{
                "def_id": 0,
                "item_meta": item_meta(&["probe", "switch_ab"]),
                "signature": {"is_unsafe": false, "inputs": [enum_ty], "output": unit},
                "body": {"Unstructured": {
                    "span": span,
                    "locals": {
                        "arg_count": 1,
                        "locals": [
                            local(0, &unit),
                            local(1, &enum_ty),
                            local(2, &i64_ty)
                        ]
                    },
                    "body": [
                        {
                            "statements": [{
                                "span": span,
                                "kind": {"Assign": [
                                    place(2, &i64_ty),
                                    {"Discriminant": place(1, &enum_ty)}
                                ]}
                            }],
                            "kind": "Regular",
                            "terminator": {"span": span, "kind": {"Switch": {
                                "discr": {"Read": place(2, &i64_ty)},
                                "targets": {"SwitchInt": [
                                    null,
                                    [[{"Scalar": {"Unsigned": ["U8", "0"]}}, 1]],
                                    2
                                ]}
                            }}},
                            "kind": "Regular"
                        },
                        {
                            "statements": [{
                                "span": span,
                                "kind": {"Assign": [
                                    place(0, &unit),
                                    {"Aggregate": ["Tuple", []]}
                                ]}
                            }],
                            "terminator": {"span": span, "kind": "Return"},
                            "kind": "Regular"
                        },
                        {
                            "statements": [],
                            "terminator": {"span": span, "kind": {"Abort": "UndefinedBehavior"}},
                            "kind": "Regular"
                        }
                    ]
                }}
            }],
            "global_decls": [],
            "trait_decls": [],
            "trait_impls": []
        }
    });
    let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture parses");
    let context = LowerContext::new(&llbc);
    let graph = lower_fun_decl(&context, llbc.fn_by_id(0).expect("switch_ab"))
        .expect("generic one-arm SwitchInt with panic default lowers");

    let reached = reachable_blocks(&graph);
    assert!(
        reached.contains(&graph.startblock),
        "startblock stays reachable"
    );
    assert!(
        reached.contains(&graph.returnblock),
        "returnblock stays reachable"
    );
    for b in &graph.blocks {
        if !reached.contains(&b.id) {
            continue;
        }
        if b.id == graph.returnblock || b.id == graph.exceptblock {
            continue;
        }
        assert!(b.is_closed(), "reachable block {:?} must be closed", b.id);
        assert!(
            b.exitswitch != Some(ExitSwitch::LastException),
            "block {:?} carries a LastException exitswitch",
            b.id
        );
    }
}

#[test]
fn lowers_desugar_mix_with_aggregate_and_question_mark() {
    // `desugar_mix` exercises every surface the corpus carries: `?`
    // desugaring (Call + Match + Discriminant on `Result`), enum
    // construction (`Rvalue::Aggregate` for `PyResult::Ok`), iterator
    // calls, and `break`.
    let llbc = load_corpus();
    let graph = lower_function(llbc, "desugar_mix").expect("lowering");
    assert_eq!(graph.name, "charon_corpus::desugar_mix");

    use majit_translate::model::{CallTarget, OpKind};
    let mut ctor_count = 0usize;
    for b in &graph.blocks {
        for op in &b.operations {
            if let OpKind::Call {
                target: CallTarget::SyntheticTransparentCtor { .. },
                ..
            } = &op.kind
            {
                ctor_count += 1;
            }
        }
    }
    assert!(
        ctor_count >= 1,
        "expected at least one SyntheticTransparentCtor for PyResult::Ok"
    );
}

#[test]
fn lowers_tuple_roundtrip_with_symmetric_positional_field_reads() {
    // `tuple_roundtrip` constructs a real tuple `(a + b, a - b)` and
    // reads both `.0` / `.1` in the same function.  The lowering must
    // emit a `FieldRead __pos_<idx>` for those reads — symmetric with
    // the construction-side `FieldWrite __pos_<idx>` chain and carrying
    // the *same* `owner_root` — rather than collapsing every `.N` to
    // the synthetic-ctor base Variable.
    //
    // The same function also exercises the case that MUST still
    // collapse: each `a + b` / `a - b` / `pair.0 * pair.1` lowers
    // through a `*Checked` `(value, bool)` `BinaryOp`, whose `.0` reads
    // are `Field` projections of a `(i64, bool)` local.  Those locals
    // are bound by `Rvalue::BinaryOp`, never an `Aggregate`, so they
    // are absent from `positional_aggregate_locals` and their `.0`
    // reads fall through.  Asserting the FieldRead count is exactly the
    // two genuine tuple reads (not five) pins that boundary.
    use majit_translate::model::{CallTarget, OpKind};

    let llbc = load_corpus();
    let graph = lower_function(llbc, "tuple_roundtrip").expect("lowering");
    assert_eq!(graph.name, "charon_corpus::tuple_roundtrip");

    let mut field_reads: Vec<(String, Option<String>)> = Vec::new();
    let mut field_writes: Vec<(String, Option<String>)> = Vec::new();
    let mut field_write_tys: Vec<majit_translate::model::ValueType> = Vec::new();
    let mut ctor_count = 0usize;
    for b in &graph.blocks {
        for op in &b.operations {
            match &op.kind {
                OpKind::FieldRead { field, .. } => {
                    field_reads.push((field.name.clone(), field.owner_root.clone()));
                }
                OpKind::FieldWrite { field, ty, .. } => {
                    field_writes.push((field.name.clone(), field.owner_root.clone()));
                    field_write_tys.push(ty.clone());
                }
                OpKind::Call {
                    target: CallTarget::SyntheticTransparentCtor { .. },
                    ..
                } => ctor_count += 1,
                _ => {}
            }
        }
    }

    // Exactly one synthetic ctor (the genuine tuple) and its two-field
    // `__pos_0` / `__pos_1` construction chain.  The per-shape tuple classdef
    // (default-ON) keys the owner on the tuple's element types, so the owner is
    // the suffixed `Tuple<i64,i64>` — the construction and projection sides must
    // agree on that exact spelling (the symmetry asserted below).
    assert_eq!(ctor_count, 1, "expected one tuple SyntheticTransparentCtor");
    field_writes.sort();
    assert_eq!(
        field_writes,
        vec![
            ("__pos_0".to_string(), Some("Tuple<i64,i64>".to_string())),
            ("__pos_1".to_string(), Some("Tuple<i64,i64>".to_string())),
        ],
        "tuple construction must emit a __pos_0 / __pos_1 FieldWrite chain"
    );
    assert_eq!(
        field_write_tys,
        vec![
            majit_translate::model::ValueType::Int,
            majit_translate::model::ValueType::Int
        ],
        "tuple i64 items are Signed (`history.py` getkind), not the empty-spelling Ref fallback"
    );

    // Exactly the two genuine tuple reads become FieldReads. The three
    // `*Checked` `.0` reads collapse, so a count of 2 (not 5) proves the
    // boundary holds.
    field_reads.sort();
    assert_eq!(
        field_reads,
        vec![
            ("__pos_0".to_string(), Some("Tuple<i64,i64>".to_string())),
            ("__pos_1".to_string(), Some("Tuple<i64,i64>".to_string())),
        ],
        "tuple reads must emit __pos_0 / __pos_1 FieldReads (owner_root \
         matching the FieldWrite chain) and *Checked .0 reads must collapse"
    );

    // Symmetry: every FieldRead pairs with an identically-keyed
    // FieldWrite (same name AND owner_root), so the read resolves the
    // value the construction stored.
    assert_eq!(
        field_reads, field_writes,
        "FieldRead keys must match the FieldWrite chain exactly"
    );
}

#[test]
fn unknown_function_name_errors() {
    let llbc = load_corpus();
    let err = lower_function(llbc, "no_such_function_anywhere").unwrap_err();
    assert!(matches!(err, LowerError::FunctionNotFound(_)));
}

#[test]
fn semantic_program_builder_lowers_every_corpus_function() {
    // Building a SemanticProgram from the corpus.ullbc should succeed
    // and surface every local function as a SemanticFunction with a
    // populated FunctionGraph.
    let llbc = load_corpus();
    let program = build_semantic_program_from_llbc(llbc).expect("builder");
    assert!(
        program.functions.len() >= 4,
        "expected at least the 4 corpus shapes, got {}",
        program.functions.len()
    );
    let names: std::collections::HashSet<_> =
        program.functions.iter().map(|f| f.name.as_str()).collect();
    // Names are crate-prefix-stripped (lib.rs
    // register_function_graph_alias walks bare leaf + crate aliases
    // off this shape).
    for required in [
        "straight_line_add",
        "branch_loop_sum",
        "strategy_len",
        "desugar_mix",
    ] {
        assert!(names.contains(required), "missing {required}");
    }
    // The corpus declares one struct-shaped enum (Strategy + Token),
    // one type alias (PyResult), so we expect Strategy/Token and their
    // variant paths plus the leaf names.
    assert!(
        program.known_struct_names.contains("Strategy"),
        "expected Strategy in known_struct_names, got {:?}",
        program.known_struct_names
    );
    assert!(
        program
            .known_struct_names
            .contains("charon_corpus::Strategy::IntKeyed")
    );
    assert!(program.known_struct_names.contains("Token"));
}

#[test]
fn enum_variant_by_discriminant_round_trips_against_variant_paths() {
    // The discriminant→variant-name map must parse Charon's
    // `{"Scalar":{"Signed"|"Unsigned":[w,"K"]}}` discriminants and key
    // each enum under both its qualified path and bare leaf. Validate
    // against the corpus' Strategy enum without hard-coding variant
    // counts: every name the map produced must have a matching
    // `Strategy::<name>` variant path in known_struct_names, and the
    // leaf key must mirror the qualified key.
    let llbc = load_corpus();
    let program = build_semantic_program_from_llbc(llbc).expect("builder");

    let by_leaf = program
        .enum_variant_by_discriminant
        .get("Strategy")
        .expect("Strategy discriminant map present under bare leaf");
    assert!(!by_leaf.is_empty(), "Strategy must carry discriminants");

    // Discriminant 0 .. N-1 are distinct (HashMap keys) and every value
    // names a real Strategy variant.
    for name in by_leaf.values() {
        let path = format!("charon_corpus::Strategy::{name}");
        assert!(
            program.known_struct_names.contains(&path),
            "discriminant map produced {name:?} with no matching variant path {path:?}"
        );
    }
    // At least the variant the sibling test pins must round-trip.
    assert!(
        by_leaf.values().any(|n| n == "IntKeyed"),
        "expected IntKeyed among Strategy discriminants, got {by_leaf:?}"
    );

    // Qualified-path key mirrors the bare-leaf key.
    let by_qualified = program
        .enum_variant_by_discriminant
        .get("charon_corpus::Strategy")
        .expect("Strategy discriminant map present under qualified path");
    assert_eq!(by_leaf, by_qualified, "leaf and qualified maps must match");
}

#[test]
fn front_graph_carries_no_synthesized_exception_edges() {
    // The MIR driver drops every Call / Assert / Drop `on_unwind`
    // successor (a Rust panic-cleanup path) and routes only to the
    // success continuation, because Python exceptions ride the
    // `Result<_, PyError>` Switch/Return edges as ordinary control flow —
    // never a Rust unwind. Lock that structurally on the FRONT flow graph
    // (NOT the jitcode, where can-raise is re-derived op-locally as
    // guard_no_exception and is orthogonally correct):
    //
    //   A. No lowered block carries a `LastException` exitswitch — the
    //      driver never synthesizes a typed try/except handler dispatch.
    //   B. Every edge into the canonical exceptblock is a raise the
    //      lowering emits for a non-`on_unwind` source (`UnwindResume` /
    //      `Abort` -> set_raise, a failed `Assert` terminator). The
    //      count of blocks linking to the exceptblock never exceeds the
    //      count of those MIR terminators. A Call / Assert / Drop
    //      success continuation contributes zero such edges.
    use majit_charon_reader::ullbc::{TermKind, Unstructured};
    use majit_translate::front::mir::lower_fun_decl;
    use majit_translate::model::{CallTarget, ExitSwitch, OpKind};

    let llbc = load_corpus();
    let mut checked = 0usize;
    let mut skipped_gcref_raw_local = false;
    common::with_lowering(llbc, |context| {
        for fd in llbc.iter_local_fns() {
            let Some(body): Option<Unstructured> = fd.unstructured() else {
                continue;
            };
            let graph = match lower_fun_decl(context, fd) {
                Ok(graph) => graph,
                Err(LowerError::Unsupported(ref msg))
                    if fd.item_meta.name_path_str()
                        == "charon_corpus::gcref_raw_local_to_callback"
                        && msg.contains(
                            "raw address of a bare GCREF local has no traced cell storage",
                        ) =>
                {
                    assert!(
                        !skipped_gcref_raw_local,
                        "gcref_raw_local_to_callback skip must happen exactly once"
                    );
                    skipped_gcref_raw_local = true;
                    continue;
                }
                Err(e) => panic!("{} failed to lower: {e}", fd.item_meta.name_path_str()),
            };

            // Invariant A.  The iterator `next`-diamond rewrite
            // (`front::iter_next`) is the one sanctioned synthesized
            // exception edge: a `for x in it` loop's `StopIteration` catch
            // (the RPython `next` op raising at exhaustion).  Its block — the
            // one carrying the `[__iter_next]` op — legitimately closes with
            // `LastException`; every other block must still drop on_unwind
            // rather than lower a try/except.
            for b in &graph.blocks {
                let is_next_handler = b.operations.iter().any(|op| {
                    matches!(
                        &op.kind,
                        OpKind::Call {
                            target: CallTarget::FunctionPath { segments, .. },
                            ..
                        } if segments.len() == 1 && segments[0] == "__iter_next"
                    )
                });
                if is_next_handler {
                    continue;
                }
                assert!(
                    b.exitswitch != Some(ExitSwitch::LastException),
                    "{}: block {:?} carries a LastException exitswitch — a typed \
                     exception-handler edge was synthesized; the MIR driver must \
                     drop on_unwind, not lower it as try/except",
                    graph.name,
                    b.id,
                );
            }

            // Invariant B: no Call/Assert/Drop on_unwind edge leaks into the
            // front graph, i.e. every live edge into the exceptblock is a
            // raise the lowering emits for a non-`on_unwind` source
            // (`UnwindResume` / `Abort` -> set_raise, a failed `Assert`
            // terminator). The live count never EXCEEDS the MIR's raise
            // terminators.  It
            // may be fewer: a graph that runs `clear_unreachable_blocks` (the
            // iterator `next`-diamond and `?` rewrites do) prunes the dead
            // panic-cleanup blocks the driver leaves unreachable — those
            // pruned blocks were already dead exceptblock edges, never live
            // control flow.  A leak, by contrast, sits in a REACHABLE success
            // block and would push the live count above the raise count.
            let raises_in_mir = body
                .body()
                .iter()
                .filter(|blk| {
                    matches!(
                        blk.term(llbc),
                        Ok(TermKind::UnwindResume)
                            | Ok(TermKind::UnwindTerminate)
                            | Ok(TermKind::Abort(_))
                            | Ok(TermKind::UndefinedBehavior)
                            | Ok(TermKind::Assert { .. })
                    )
                })
                .count();
            let edges_into_exceptblock = graph
                .blocks
                .iter()
                .filter(|b| b.exits.iter().any(|l| l.target == graph.exceptblock))
                .count();
            assert!(
                edges_into_exceptblock <= raises_in_mir,
                "{}: {} block(s) link to the exceptblock but the MIR has only {} \
                 UnwindResume/Abort terminator(s) — a Call/Assert/Drop on_unwind \
                 edge leaked into the front graph",
                graph.name,
                edges_into_exceptblock,
                raises_in_mir,
            );
            checked += 1;
        }
        assert!(
            checked >= 4,
            "expected to lower at least the 4 corpus shapes, got {checked}",
        );
        assert!(
            skipped_gcref_raw_local,
            "charon_corpus::gcref_raw_local_to_callback must be skipped as Unsupported"
        );
    });
}

/// `branch_loop_sum` iterates `&[i64]`, so the element `[__iter_next]`
/// yields is an `i64` — the list's item repr, the way
/// `rlist.py ll_listnext` hands one back.
///
/// This is the corpus half of the element-type fix.  The fold used to
/// answer `Ref` for every container that was not `front::range_iter`'s
/// `range()` builtin, because the `iter` op carries the iterator and not
/// the container's item type — so this graph typed a raw `i64` into the
/// ref register bank.  `resolve_call_result` reads `op.result.concretetype`
/// first (`jtransform.py rewrite_call` `reskind = getkind(op.result.concretetype)[0]`);
/// `result_ty` is the pre-rtyper-cell path when that cell is still
/// `Unknown`. `authoritative_result_types` stamps the rewritten
/// `result_kind` back over it.
#[test]
fn branch_loop_sum_next_yields_an_int_element() {
    use majit_translate::model::{CallTarget, OpKind, ValueType};
    let llbc = load_corpus();
    let graph = lower_function(llbc, "branch_loop_sum").expect("lowering");

    let element_types: Vec<ValueType> = graph
        .blocks
        .iter()
        .flat_map(|b| &b.operations)
        .filter_map(|op| match &op.kind {
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                result_ty,
                ..
            } if segments.len() == 1 && segments[0] == "__iter_next" => Some(result_ty.clone()),
            _ => None,
        })
        .collect();

    assert_eq!(
        element_types,
        vec![ValueType::Int],
        "the `&[i64]` element must keep its own kind, not be typed as a GC reference",
    );
}

/// `for &v in slice: &[i64]`: `ll_slice_getitem_fast_i` returns `usize`
/// (`rvec.rs` `VecItemKind::Int`). The item is Signed, so the front end
/// must `intmask` (`cast_uint_to_int`) the helper result the way indexed
/// `items[i]` already does (`assert_exchange_pair_item`). Without that
/// cast the annotator unions the signed `i64` argument of
/// `int_or_float_encode_int` with the unsigned helper result.
#[test]
fn pair_slice_iter_getitem_intmasks_a_signed_item() {
    use majit_translate::model::{CallTarget, OpKind, ValueType};
    let graph = lower_function(load_corpus(), "branch_loop_sum").expect("lowering");
    let leaf = |op: &majit_translate::model::SpaceOperation| match &op.kind {
        OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            args,
            result_ty,
            ..
        } => segments
            .last()
            .map(|leaf| (leaf.clone(), args.clone(), result_ty.clone())),
        _ => None,
    };
    let ops: Vec<_> = graph.blocks.iter().flat_map(|b| &b.operations).collect();
    let getitem_at = ops
        .iter()
        .position(|op| leaf(op).is_some_and(|(l, _, _)| l == "ll_slice_getitem_fast_i"))
        .expect("branch_loop_sum reads the slice item");
    let getitem_result = ops[getitem_at]
        .result
        .as_ref()
        .expect("getitem has a result");
    assert!(
        leaf(ops[getitem_at]).is_some_and(|(_, _, ty)| ty == ValueType::Unsigned),
        "ll_slice_getitem_fast_i returns usize"
    );
    let intmasked = ops.iter().any(|op| {
        leaf(op).is_some_and(|(l, args, result_ty)| {
            l == "intmask"
                && args.first().and_then(|a| a.as_variable()) == Some(getitem_result)
                && result_ty == ValueType::Int
        })
    });
    assert!(
        intmasked,
        "signed pair-slice iter item must intmask the usize helper result"
    );
}

/// The element `[__iter_next]` yields is a `&i64` for both of these, and the
/// two get there differently: `slice_of_refs_sum` iterates `&[&i64]`, whose
/// `core::slice::iter::Iter` yields `Option<&&i64>` — one reference the
/// iterator added over one the element owns — while `array_of_refs_sum`
/// iterates `[&i64; 3]` by value, whose `core::array::iter::IntoIter` yields
/// `Option<&i64>` with no reference of its own.
///
/// So neither a blanket peel nor a blanket keep answers both: peeling every
/// reference types the first element `Int`, and peeling one unconditionally
/// types the second `Int`.  Either way a pointer lands in the integer
/// register bank, which is why the decision reads the receiver's iterator
/// ADT rather than the payload's shape alone.
#[test]
fn a_reference_element_stays_a_reference_through_either_iterator() {
    use majit_translate::model::{CallTarget, OpKind, ValueType};
    let llbc = load_corpus();

    for name in ["slice_of_refs_sum", "array_of_refs_sum"] {
        let graph = lower_function(llbc, name).expect("lowering");
        let element_types: Vec<ValueType> = graph
            .blocks
            .iter()
            .flat_map(|b| &b.operations)
            .filter_map(|op| match &op.kind {
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    result_ty,
                    ..
                } if segments.len() == 1 && segments[0] == "__iter_next" => Some(result_ty.clone()),
                _ => None,
            })
            .collect();

        assert_eq!(
            element_types,
            vec![ValueType::Ref(None)],
            "{name}: a `&i64` element is a pointer and must keep the ref bank",
        );
    }
}

/// `branch_loop_sum`'s `for &v in slice` lifts to the native `iter` +
/// `[__iter_next]` ops: Layer 3 of the iterator vertical replaces the
/// residual `Iterator::next()` call (an unregistered callee that would
/// make the rtyper census Skip) with the `next` op + a `LastException`
/// block, the way `front::iter_next` rewrites the `Option` match diamond.
#[test]
fn branch_loop_sum_lifts_next_to_iter_next_op() {
    use majit_translate::model::{CallTarget, ExitSwitch, OpKind};
    let llbc = load_corpus();
    let graph = lower_function(llbc, "branch_loop_sum").expect("lowering");

    let mut iter_next_blocks = Vec::new();
    let mut residual_next = 0usize;
    for (i, b) in graph.blocks.iter().enumerate() {
        for op in &b.operations {
            match &op.kind {
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                } if segments.len() == 1 && segments[0] == "__iter_next" => {
                    iter_next_blocks.push(i);
                }
                OpKind::Call {
                    target: CallTarget::Method { name, .. },
                    ..
                } if name == "next" => residual_next += 1,
                _ => {}
            }
        }
    }

    assert_eq!(
        iter_next_blocks.len(),
        1,
        "expected exactly one `[__iter_next]` op after the rewrite",
    );
    assert_eq!(
        residual_next, 0,
        "the residual `Iterator::next()` call must be replaced",
    );

    // The `[__iter_next]` block is a `canraise` block: `LastException`
    // exitswitch with a normal (Some) exit and a StopIteration (break)
    // exit.  No catch-all propagation edge — list `next` raises only
    // StopIteration.
    let a = iter_next_blocks[0];
    assert!(
        matches!(graph.blocks[a].exitswitch, Some(ExitSwitch::LastException)),
        "the next block must close with LastException exits",
    );
    assert_eq!(
        graph.blocks[a].exits.len(),
        2,
        "normal -> Some, StopIteration -> break",
    );
    // Exactly one exit (the normal/Some arm) carries no exitcase.
    let normal = graph.blocks[a]
        .exits
        .iter()
        .filter(|l| l.exitcase.is_none())
        .count();
    assert_eq!(normal, 1, "exactly one non-exception (Some) exit");
    // The exceptblock gains no edge from the rewrite.
    assert!(
        !graph.blocks[a]
            .exits
            .iter()
            .any(|l| l.target == graph.exceptblock),
        "the next rewrite must not link to the exceptblock",
    );
}

/// `bool::then` stays an ordinary call of the extracted core body
/// (`if self { Some(f()) } else { None }`); `FnOnce::call_once` and the
/// Some/None diamond live in that graph, not in the caller.
/// `bool::then_some` is the Opaque-core diamond (`if self { Some(t) }
/// else { None }`) synthesized at the caller, the same shape
/// `<[T]>::get` uses when Charon cannot extract the leaf.
#[test]
fn bool_then_keeps_regular_call_to_core_body() {
    use majit_translate::front::mir::lower_fun_decl;
    use majit_translate::model::{CallTarget, ExitSwitch, FunctionGraph, OpKind};

    fn is_call_once(target: &CallTarget) -> bool {
        match target {
            CallTarget::Method { name, .. } => name == "call_once",
            CallTarget::FunctionPath { segments, .. } => {
                segments.last().map(String::as_str) == Some("call_once")
            }
            _ => false,
        }
    }

    fn diamond_counts(graph: &FunctionGraph) -> (usize, usize, usize, usize) {
        let reachable = reachable_blocks(graph);
        let mut call_once = 0usize;
        let mut bool_branches = 0usize;
        let mut some_ctor = 0usize;
        let mut none_ctor = 0usize;
        for b in &graph.blocks {
            if !reachable.contains(&b.id) {
                continue;
            }
            if matches!(b.exitswitch, Some(ExitSwitch::Value(_))) {
                bool_branches += 1;
            }
            for op in &b.operations {
                match &op.kind {
                    OpKind::Call { target, .. } if is_call_once(target) => call_once += 1,
                    OpKind::Call {
                        target: CallTarget::SyntheticTransparentCtor { name, .. },
                        ..
                    } if name == "Some" => some_ctor += 1,
                    OpKind::Call {
                        target: CallTarget::SyntheticTransparentCtor { name, .. },
                        ..
                    } if name == "None" => none_ctor += 1,
                    _ => {}
                }
            }
        }
        (call_once, bool_branches, some_ctor, none_ctor)
    }

    fn residual_bool_calls(graph: &FunctionGraph, leaf: &str) -> usize {
        let reachable = reachable_blocks(graph);
        let mut residual = 0usize;
        for b in &graph.blocks {
            if !reachable.contains(&b.id) {
                continue;
            }
            for op in &b.operations {
                if let OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                } = &op.kind
                    && segments.last().map(String::as_str) == Some(leaf)
                    && segments.iter().any(|s| s == "bool")
                {
                    residual += 1;
                }
            }
        }
        residual
    }

    let llbc = load_corpus();

    let then_graph = lower_function(llbc, "bool_then_closure").expect("lowering");
    let (call_once, bool_branches, some_ctor, none_ctor) = diamond_counts(&then_graph);
    assert_eq!(
        residual_bool_calls(&then_graph, "then"),
        1,
        "then: caller keeps a regular call to the core body"
    );
    assert_eq!(
        call_once, 0,
        "then: call_once lives in the core body, not the caller (call_once={call_once})"
    );
    assert_eq!(
        bool_branches, 0,
        "then: the caller does not host the Some/None diamond (branches={bool_branches})"
    );
    assert_eq!(some_ctor, 0, "then: Some is built in the core body");
    assert_eq!(none_ctor, 0, "then: None is built in the core body");

    let some_graph = lower_function(llbc, "bool_then_some").expect("lowering");
    let (call_once, bool_branches, some_ctor, none_ctor) = diamond_counts(&some_graph);
    assert_eq!(
        residual_bool_calls(&some_graph, "then_some"),
        0,
        "then_some: Opaque core leaf is the Some/None diamond"
    );
    assert_eq!(call_once, 0, "then_some: wraps the value, no call_once");
    assert!(
        bool_branches >= 1,
        "then_some: caller hosts the Some/None diamond (branches={bool_branches})"
    );
    assert!(
        some_ctor >= 1,
        "then_some: then arm builds Some (some={some_ctor})"
    );
    assert!(
        none_ctor >= 1,
        "then_some: else arm builds None (none={none_ctor})"
    );

    let interpreter = load_llbc(INTERPRETER_LLBC);
    common::with_lowering(interpreter, |ctx| {
        let mut lowered_then = 0usize;
        let mut lowered_then_some = 0usize;
        for fd in interpreter.iter_fun_decls() {
            if !fd.has_unstructured_body() {
                continue;
            }
            let path = fd.item_meta.name_path_str();
            let is_then = path.ends_with("::bool::<Impl>::then");
            let is_then_some = path.ends_with("::bool::<Impl>::then_some");
            if !is_then && !is_then_some {
                continue;
            }
            let graph = lower_fun_decl(ctx, fd).unwrap_or_else(|e| panic!("lower {path}: {e}"));
            let (call_once, bool_branches, some_ctor, none_ctor) = diamond_counts(&graph);
            assert!(
                bool_branches >= 1,
                "{path}: core body branches on self (call_once={call_once}, \
                 branches={bool_branches}, some={some_ctor}, none={none_ctor})"
            );
            assert!(
                some_ctor >= 1,
                "{path}: then arm builds Some (call_once={call_once}, \
                 branches={bool_branches}, some={some_ctor}, none={none_ctor})"
            );
            assert!(
                none_ctor >= 1,
                "{path}: else arm builds None (call_once={call_once}, \
                 branches={bool_branches}, some={some_ctor}, none={none_ctor})"
            );
            if is_then {
                assert!(
                    call_once >= 1,
                    "{path}: then arm invokes f() as call_once (call_once={call_once}, \
                     branches={bool_branches}, some={some_ctor}, none={none_ctor})"
                );
                lowered_then += 1;
            } else {
                assert_eq!(
                    call_once, 0,
                    "{path}: then_some wraps the value, no call_once"
                );
                lowered_then_some += 1;
            }
        }
        assert_eq!(
            lowered_then, 1,
            "extracted then FunDecl bodies must lower, got {lowered_then}"
        );
        assert_eq!(
            lowered_then_some, 1,
            "extracted then_some FunDecl bodies must lower, got {lowered_then_some}"
        );
    })
}

/// `option_question_mark`'s `let v = opt?` is a regular call of
/// `core::option::<Impl>::branch`, a switch on the ControlFlow
/// discriminant, and a regular `from_residual` on the Break arm.
/// The caller-side rewrite that used to consume residual `branch`
/// (Method count 0, one Option disc switch, a None ctor) is gone:
/// those counts move into the extracted helper graphs.
#[test]
fn option_question_mark_lifts_to_direct_option_switch() {
    use majit_translate::model::{CallTarget, ExitSwitch, FieldDescriptor, OpKind};
    let llbc = load_corpus();
    let graph = lower_function(llbc, "option_question_mark").expect("lowering");

    let reachable = reachable_blocks(&graph);
    let mut branch_calls = 0usize;
    let mut from_residual_calls = 0usize;
    let mut cf_disc_switches = 0usize;
    for b in &graph.blocks {
        if !reachable.contains(&b.id) {
            continue;
        }
        for op in &b.operations {
            match &op.kind {
                OpKind::Call {
                    target:
                        CallTarget::Method {
                            name,
                            receiver_root,
                            ..
                        },
                    ..
                } if name == "branch"
                    && receiver_root.as_deref().is_some_and(|root| {
                        majit_ir::descr::strip_instantiation_suffix(
                            majit_ir::descr::class_root_leaf(root),
                        ) == "Option"
                    }) =>
                {
                    branch_calls += 1;
                }
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                } if segments.last().map(String::as_str) == Some("branch")
                    && segments.iter().any(|s| s == "option") =>
                {
                    branch_calls += 1;
                }
                OpKind::Call {
                    target:
                        CallTarget::Method {
                            name,
                            receiver_root,
                            ..
                        },
                    ..
                } if name == "from_residual"
                    && receiver_root.as_deref().is_some_and(|root| {
                        majit_ir::descr::strip_instantiation_suffix(
                            majit_ir::descr::class_root_leaf(root),
                        ) == "Option"
                    }) =>
                {
                    from_residual_calls += 1;
                }
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                } if segments.last().map(String::as_str) == Some("from_residual")
                    && segments.iter().any(|s| s == "option") =>
                {
                    from_residual_calls += 1;
                }
                _ => {}
            }
        }
        if let Some(ExitSwitch::Value(sw)) = &b.exitswitch {
            let on_cf = b.operations.iter().any(|op| {
                op.result.as_ref() == Some(sw)
                    && matches!(
                        &op.kind,
                        OpKind::FieldRead {
                            field: FieldDescriptor { name, owner_root, .. },
                            ..
                        } if name == "__discriminant"
                            && owner_root
                                .as_deref()
                                .is_some_and(|o| o.contains("ControlFlow"))
                    )
            });
            if on_cf {
                cf_disc_switches += 1;
            }
        }
    }

    assert_eq!(
        branch_calls, 1,
        "caller keeps one regular call of the extracted Option branch body; was 0 while the rewrite consumed residual Method branch"
    );
    assert_eq!(
        cf_disc_switches, 1,
        "caller switches on the ControlFlow discriminant; the rewrite used to leave one Option disc switch instead"
    );
    assert_eq!(
        from_residual_calls, 1,
        "Break arm is a regular from_residual call; the rewrite inlined a None ctor instead"
    );
}

/// A field read through a raw object pointer retains the pointee's declared
/// type. The frontend represents the narrowing explicitly so descriptor
/// lookup does not receive a classless instance.
#[test]
fn header_read_narrows_to_a_typed_field_read() {
    use majit_translate::model::{CallTarget, OpKind};
    let llbc = load_corpus();
    let graph = lower_function(llbc, "w_object_type").expect("lowering");
    assert_eq!(graph.name, "charon_corpus::w_object_type");

    let mut narrows = 0usize;
    let mut typed_header_reads = 0usize;
    let mut untyped_field_reads = 0usize;
    for b in &graph.blocks {
        for op in &b.operations {
            match &op.kind {
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                } if majit_translate::model::cast_instance_root(&op.kind)
                    == Some("ObjectHeader") =>
                {
                    narrows += 1
                }
                OpKind::FieldRead { field, .. } if field.name == "ob_type" => {
                    if field.owner_root.as_deref() == Some("ObjectHeader")
                        && field.owner_id.is_some()
                    {
                        typed_header_reads += 1;
                    } else {
                        untyped_field_reads += 1;
                    }
                }
                _ => {}
            }
        }
    }
    assert_eq!(narrows, 1, "the deref base is narrowed exactly once");
    assert_eq!(typed_header_reads, 1, "ob_type reads as a typed FieldRead");
    assert_eq!(
        untyped_field_reads, 0,
        "no classdef-less header read survives the narrow",
    );
}

/// A boxing allocation becomes `NewWithVtable` once its class-static
/// address is a constant. An immutable static is that constant
/// (`bookkeeper.py immutablevalue`); a residual FunctionPath of the
/// static's name was the deviation this branch deleted.
#[test]
fn boxing_cluster_fuses_once_the_class_address_resolves() {
    use majit_translate::model::{CallTarget, OpKind};

    const CLASS_ADDR: i64 = 0x00C0_FFEE;

    let llbc = load_corpus();

    // `bookkeeper.py immutablevalue`: an immutable class static is a
    // ConstRefAddr of the declaration itself, never a residual
    // FunctionPath of the static's name. Lowering fuses from that
    // identity; the host-registered address is the sibling
    // `boxing_cluster_fuses_from_the_host_supplied_class_address`.
    let graph = lower_function(llbc, "w_new_int").expect("lowering");
    let mut fused = Vec::new();
    let mut payload_stores = 0usize;
    let mut residual_mallocs = 0usize;
    let mut residual_class_reads = 0usize;
    for b in &graph.blocks {
        for op in &b.operations {
            match &op.kind {
                OpKind::NewWithVtable { owner, vtable } => fused.push((owner.clone(), *vtable)),
                OpKind::FieldWrite { field, .. } if field.name == "intval" => payload_stores += 1,
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                } => match segments.last().map(String::as_str) {
                    Some("malloc_typed") => residual_mallocs += 1,
                    Some("INT_CLASS") => residual_class_reads += 1,
                    _ => {}
                },
                _ => {}
            }
        }
    }
    assert_eq!(
        residual_class_reads, 0,
        "INT_CLASS is a ConstRefAddr, not a residual call",
    );
    assert_eq!(
        residual_mallocs, 0,
        "the malloc_typed call is consumed, not left residual",
    );
    assert_eq!(
        fused.len(),
        1,
        "the cluster fuses from the immutable static"
    );
    assert_eq!(
        fused[0].0, "W_IntObject",
        "one NewWithVtable carrying the class static"
    );
    assert_ne!(
        fused[0].1, 0,
        "vtable is the static's identity, not a null placeholder"
    );
    assert_ne!(
        fused[0].1, CLASS_ADDR,
        "without HostStaticAddrs the vtable is the declaration sentinel"
    );
    // Whole-graph lowering runs `remove_dead_aggregates` after the fuse.
    assert_eq!(payload_stores, 1, "the intval payload store is re-emitted");
}

/// The production lowering receives class-static addresses through
/// `HostStaticAddrs`. It must both fuse the allocation and preserve the
/// static's declared `ClassObject` root for pointer-identity comparisons.
#[test]
fn boxing_cluster_fuses_from_the_host_supplied_class_address() {
    use majit_translate::front::mir::lower_fun_decl_with_static_addrs;
    use majit_translate::model::{CallTarget, OpKind, ValueType};

    const CLASS_ADDR: i64 = 0x00C0_FFEE;
    let llbc = load_corpus();
    let static_addrs = majit_translate::HostStaticAddrs {
        pytypes: &[("INT_CLASS", CLASS_ADDR)],
        ..Default::default()
    };

    let fd = llbc.local_fn("w_new_int").expect("w_new_int in corpus");
    common::with_lowering(llbc, |context| {
        let graph = lower_fun_decl_with_static_addrs(context, fd, static_addrs).expect("lowering");

        let mut fused = Vec::new();
        let mut payload_stores = 0usize;
        let mut residual_mallocs = 0usize;
        let mut residual_class_reads = 0usize;
        for b in &graph.blocks {
            for op in &b.operations {
                match &op.kind {
                    OpKind::NewWithVtable { owner, vtable } => fused.push((owner.clone(), *vtable)),
                    OpKind::FieldWrite { field, .. } if field.name == "intval" => {
                        payload_stores += 1
                    }
                    OpKind::Call {
                        target: CallTarget::FunctionPath { segments, .. },
                        ..
                    } => match segments.last().map(String::as_str) {
                        Some("malloc_typed") => residual_mallocs += 1,
                        Some("INT_CLASS") => residual_class_reads += 1,
                        _ => {}
                    },
                    _ => {}
                }
            }
        }
        assert_eq!(
            fused,
            vec![("W_IntObject".to_string(), CLASS_ADDR)],
            "the real lowering fuses to one NewWithVtable carrying the class pointer",
        );
        assert_eq!(
            residual_mallocs, 0,
            "no residual lltype::malloc_typed survives",
        );
        assert_eq!(
            residual_class_reads, 0,
            "the class-static read resolved to the host address, not a residual call",
        );
        // One, not the two the hand-substituted sibling sees: the whole-graph
        // lowering runs `remove_dead_aggregates` after the fuse, so the
        // orphaned aggregate store is already swept here.
        assert_eq!(payload_stores, 1, "the intval payload store is re-emitted");

        // `w_number_add` keeps the class-static narrowing live after lowering.
        // Collect every narrowing so an incorrectly stamped root is reported as
        // its own entry rather than disappearing from an expected-root search.
        let add = llbc
            .local_fn("w_number_add")
            .expect("w_number_add in corpus");
        let add_graph =
            lower_fun_decl_with_static_addrs(context, add, static_addrs).expect("lowering");
        let mut narrow_roots = std::collections::BTreeMap::new();
        let mut class_addr_narrowed = 0usize;
        for b in &add_graph.blocks {
            for op in &b.operations {
                let OpKind::Call {
                    args, result_ty, ..
                } = &op.kind
                else {
                    continue;
                };
                let Some(root) = majit_translate::model::cast_instance_root(&op.kind) else {
                    continue;
                };
                let root = root.to_string();
                *narrow_roots.entry(root.clone()).or_insert(0usize) += 1;
                assert_eq!(
                    result_ty,
                    &ValueType::Ref(Some(root.clone())),
                    "a narrow's result type is its own root",
                );
                // The narrow whose operand is the host-supplied class address
                // is the one this test is about.
                let narrows_class_addr =
                    add_graph
                        .blocks
                        .iter()
                        .flat_map(|b| &b.operations)
                        .any(|p| {
                            p.result.as_ref()
                                == args
                                    .first()
                                    .and_then(majit_translate::model::LinkArg::as_variable)
                                && matches!(p.kind, OpKind::ConstRefAddr(a) if a == CLASS_ADDR)
                        });
                if narrows_class_addr {
                    class_addr_narrowed += 1;
                    assert_eq!(
                        root, "ClassObject",
                        "the class-static address narrows to the corpus's own class root",
                    );
                }
            }
        }
        assert_eq!(
            class_addr_narrowed, 1,
            "the host-supplied class address is narrowed exactly once",
        );
        assert_eq!(
            narrow_roots,
            std::collections::BTreeMap::from([
                ("ClassObject".to_string(), 1usize),
                ("ObjectHeader".to_string(), 2),
                ("W_IntObject".to_string(), 2),
            ]),
            "every narrow in the corpus carries a root the corpus itself declares",
        );
    });
}

/// A header matching RPython's root object layout has a type pointer but no
/// per-instance class word. Lower it through the production metadata path so
/// both layout registration and allocation fusion are covered.
#[test]
fn boxing_cluster_fuses_where_the_header_declares_no_class_word() {
    use majit_translate::front::mir::lower_fun_decl_with_static_addrs;
    use majit_translate::model::{CallTarget, OpKind};

    const CLASS_ADDR: i64 = 0x00C0_FFEE;
    let llbc = load_corpus();
    let static_addrs = majit_translate::HostStaticAddrs {
        pytypes: &[("INT_CLASS", CLASS_ADDR)],
        ..Default::default()
    };

    let fd = llbc
        .local_fn("w_new_type_only_int")
        .expect("w_new_type_only_int in corpus");
    common::with_lowering(llbc, |context| {
        let graph = lower_fun_decl_with_static_addrs(context, fd, static_addrs).expect("lowering");

        let mut fused = Vec::new();
        let mut payload_stores = 0usize;
        let mut class_word_stores = 0usize;
        let mut residual_mallocs = 0usize;
        for b in &graph.blocks {
            for op in &b.operations {
                match &op.kind {
                    OpKind::NewWithVtable { owner, vtable } => fused.push((owner.clone(), *vtable)),
                    OpKind::FieldWrite { field, .. } => match field.name.as_str() {
                        "intval" => payload_stores += 1,
                        "w_class" => class_word_stores += 1,
                        _ => {}
                    },
                    OpKind::Call {
                        target: CallTarget::FunctionPath { segments, .. },
                        ..
                    } if segments.last().map(String::as_str) == Some("malloc_typed") => {
                        residual_mallocs += 1
                    }
                    _ => {}
                }
            }
        }
        // The premise the arm rests on, asserted rather than assumed: nothing in
        // this cluster writes a class word, so a fuse here can only have come
        // through the no-class-word arm.
        assert_eq!(
            class_word_stores, 0,
            "the one-word header's cluster stores no class word",
        );
        assert_eq!(
            fused,
            vec![("W_TypeOnlyIntObject".to_string(), CLASS_ADDR)],
            "the one-word header's cluster fuses to one NewWithVtable",
        );
        assert_eq!(
            residual_mallocs, 0,
            "no residual lltype::malloc_typed survives",
        );
        assert_eq!(payload_stores, 1, "the intval payload store is re-emitted");
    });
}

/// A pointer-identity type dispatch keeps its concrete arm as a direct call,
/// allowing graph discovery and inlining to continue through it.
#[test]
fn narrowing_chain_arm_lowers_to_a_direct_call() {
    use majit_translate::model::{CallTarget, OpKind};
    let llbc = load_corpus();
    let graph = lower_function(llbc, "w_number_add").expect("lowering");

    let mut direct_arm_calls = 0usize;
    let mut dyn_calls = 0usize;
    let mut header_reads = 0usize;
    let mut identity_tests = 0usize;
    let mut value_eqs = 0usize;
    for b in &graph.blocks {
        for op in &b.operations {
            match &op.kind {
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                } => match segments.last().map(String::as_str) {
                    Some("w_int_add") => direct_arm_calls += 1,
                    Some("__dyn_call") => dyn_calls += 1,
                    _ => {}
                },
                OpKind::FieldRead { field, .. } if field.name == "ob_type" => header_reads += 1,
                OpKind::BinOp { op, .. } if op == "is_" => identity_tests += 1,
                OpKind::BinOp { op, .. } if op == "eq" => value_eqs += 1,
                _ => {}
            }
        }
    }
    assert_eq!(direct_arm_calls, 1, "the taken arm is a direct call");
    assert_eq!(
        dyn_calls, 0,
        "no arm degrades to the __dyn_call placeholder"
    );
    assert_eq!(header_reads, 2, "both receivers' class words are read");
    assert_eq!(
        identity_tests, 2,
        "type(a) is type(b), then the per-class shortcut",
    );
    assert_eq!(
        value_eqs, 0,
        "a class-word compare is `is_`, not a value `eq`"
    );
}

/// Counts of the three lowerings a scalar `v[i]` can end in — the eager
/// `ArrayRead` `front::mir`'s `is_vec_index_call` emits, a residual
/// `Index::index` where that arm's width proof declined, or a residual
/// `<[T]>::get` — plus the element-bank and classdef facts that say whether
/// the projections off the element resolved.
///
/// `array_descr_keys` is parallel to `array_reads`: the `(array_type_id,
/// nolength)` pair the same `ArrayRead` carries. Together with the item bank
/// that pair is the whole descr key `codewriter::assembler`'s `ArrayRead` arm
/// hands to `arraydescrof`, so recording it lets a test mint the very descr
/// the bytecode emit would.
///
/// `residual_indexes` separates "declined" from "never reached the arm":
/// both leave no `ArrayRead`, and only the surviving call says which.
struct SlotReadShape {
    array_reads: Vec<majit_translate::model::ValueType>,
    array_descr_keys: Vec<(Option<String>, bool)>,
    residual_gets: usize,
    residual_indexes: usize,
    typed_discriminant_reads: usize,
    classdefless_discriminant_reads: usize,
    vec_helper_getitems: usize,
    residual_derefs: usize,
    slice_get_addrs: usize,
}

fn slot_read_shape(name: &str) -> SlotReadShape {
    use majit_translate::model::{CallTarget, OpKind};
    let graph = lower_function(load_corpus(), name).expect("lowering");
    let mut shape = SlotReadShape {
        array_reads: Vec::new(),
        array_descr_keys: Vec::new(),
        residual_gets: 0,
        residual_indexes: 0,
        typed_discriminant_reads: 0,
        classdefless_discriminant_reads: 0,
        vec_helper_getitems: 0,
        residual_derefs: 0,
        slice_get_addrs: 0,
    };
    for b in &graph.blocks {
        for op in &b.operations {
            match &op.kind {
                OpKind::ArrayRead {
                    item_ty,
                    array_type_id,
                    array: _,
                    nolength,
                    ..
                } => {
                    shape.array_reads.push(item_ty.clone());
                    shape
                        .array_descr_keys
                        .push((array_type_id.clone(), *nolength));
                }
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                } if segments.last().map(String::as_str) == Some("get") => shape.residual_gets += 1,
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                } if segments
                    .last()
                    .is_some_and(|leaf| leaf.starts_with("ll_vec_getitem_fast_")) =>
                {
                    shape.vec_helper_getitems += 1
                }
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                } if segments.last().map(String::as_str) == Some("deref") => {
                    shape.residual_derefs += 1
                }
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                } if segments
                    .last()
                    .is_some_and(|leaf| leaf.starts_with("ll_slice_get_addr_")) =>
                {
                    shape.slice_get_addrs += 1
                }
                OpKind::Call {
                    target: CallTarget::Method { name, .. },
                    ..
                } if name == "get" => shape.residual_gets += 1,
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                } if matches!(
                    segments.last().map(String::as_str),
                    Some("index" | "index_mut")
                ) =>
                {
                    shape.residual_indexes += 1
                }
                OpKind::Call {
                    target: CallTarget::Method { name, .. },
                    ..
                } if name == "index" || name == "index_mut" => shape.residual_indexes += 1,
                OpKind::FieldRead { field, .. } if field.name == "__discriminant" => {
                    if field.owner_root.is_some() && field.owner_id.is_some() {
                        shape.typed_discriminant_reads += 1;
                    } else {
                        shape.classdefless_discriminant_reads += 1;
                    }
                }
                _ => {}
            }
        }
    }
    shape
}

/// `&v[i]` on a `Vec<T>` whose `T` is a multi-word by-value ADT stored inline
/// declines rather than lowering to an `ArrayRead`. An `ArrayRead` here would
/// carry a descr that strides by **one word**: every index > 0 would address
/// the wrong element, and even index 0 would load the element's first word —
/// whichever of the tag or a payload field `repr(Rust)` puts there — and bank
/// it as a GC reference.
///
/// `front::mir`'s index arm admits only an element whose true width reaches the
/// descr, by one of two proofs: an ARRAY identity minted from the receiver
/// spelling (`narrow_item_array_type_id`, the narrow-int case), or an
/// addressable element — a scalar naming its own spelling, or a thin pointer,
/// which IS the one target word the identity-less descr assumes. A multi-word
/// ADT answers neither, so the call stays residual and real Rust computes the
/// element address at the real `size_of::<SlotValue>()` stride.
///
/// The descr behind the declined shape is minted below, from the key the leg
/// would have carried, and asserted to be one word wide. That width is the
/// whole reason the decline is required, so asserting it keeps the two facts
/// tied together.
///
/// `aggregate_slot_get` is the control. Both spellings are residual, so the
/// pair separates *which* call survives rather than a lowered read from a
/// residual one; the sibling
/// `a_one_word_vec_element_reads_through_the_vec_helper` supplies the positive
/// case where the index arm does lower the item read.
#[test]
fn an_aggregate_element_index_declines_instead_of_striding_by_one_word() {
    use majit_translate::model::ValueType;

    // `charon_corpus` declares its own `[workspace]` table and is not a
    // dependency of this crate, so `size_of::<SlotValue>()` is not callable
    // here. This mirrors the corpus declaration field for field — an `i64`
    // variant, a thin raw-pointer variant and a two-`i64` variant, none of
    // which leaves a niche free — so the `Pair` payload alone is two words
    // before any tag. The load-bearing claim is only "wider than one word",
    // which holds under any `repr(Rust)` layout choice.
    #[expect(dead_code)] // a layout witness; only its size is read
    enum SlotValueLayout {
        Int(i64),
        Object(*const u8),
        Pair { lhs: i64, rhs: i64 },
    }
    let elem_size = std::mem::size_of::<SlotValueLayout>();
    let word = majit_translate::layout::target_word_size();
    assert!(
        elem_size > word,
        "the fixture element must be wider than one word for the decline to \
         be the load-bearing outcome, got {elem_size} vs {word}",
    );

    let indexed = slot_read_shape("aggregate_slot_index");
    // The width proof declines, so no `ArrayRead` is emitted at all — and the
    // surviving `Vec::index` call says the arm was *reached* and refused,
    // rather than never matched.
    assert!(
        indexed.array_reads.is_empty(),
        "the aggregate element reaches no ArrayRead, got {:?}",
        indexed.array_reads,
    );
    assert_eq!(
        indexed.residual_indexes, 1,
        "the declined element leaves its `Index::index` call residual",
    );
    assert_eq!(
        indexed.residual_gets, 0,
        "the index spelling reaches no `get`",
    );
    // The discriminant read downstream of the element still resolves against
    // `SlotValue`'s own classdef rather than arriving as a bare pointer: the
    // decline costs the eager read, not the typing.
    assert_eq!(
        indexed.typed_discriminant_reads, 1,
        "the match reads __discriminant once, against a resolved owner",
    );
    assert_eq!(
        indexed.classdefless_discriminant_reads, 0,
        "no classdef-less discriminant read survives the residual call",
    );

    // The descr the leg would have carried, minted directly. `codewriter::
    // assembler`'s `ArrayRead` arm calls the module-level
    // `arraydescrof(item_ty, array_type_id, len_offset, callcontrol)` with
    // `len_offset = None` when `nolength` and `Some(0)` otherwise, and that
    // routes straight through `CallControl::arraydescrof_for_type`. The
    // `ir_type` it passes comes from the private
    // `value_type_to_ir_type_for_descr`, whose wildcard arm answers
    // `Type::Ref` for `ValueType::Ref(_)`.
    //
    // With `array_type_id: None`, `arraydescrof_concrete` never consults
    // `is_known_struct`, so no registered struct layout can reach this descr's
    // item size and the else arm sets `item_size = target_word_size()`. Both
    // assertions below still hold; they are why the arm above has to decline
    // rather than emit.
    let callcontrol = majit_translate::codewriter::call::CallControl::new();
    let descr = callcontrol.arraydescrof_for_type(
        &ValueType::Ref(None),
        &None,
        majit_ir::value::Type::Ref,
        Some(0),
    );
    let array_descr = descr
        .as_array_descr()
        .expect("arraydescrof_for_type must answer an ArrayDescr");
    assert_eq!(
        array_descr.item_size(),
        word,
        "an identity-less descr still strides by one word ({word}) while the \
         element is {elem_size} bytes wide — which is why no ArrayRead may \
         carry it over this element",
    );
    assert_eq!(
        array_descr.item_type(),
        majit_ir::value::Type::Ref,
        "and the single word it would load is banked as a GC reference, so \
         even at index 0 the backend would hand a non-pointer word to the \
         ref bank",
    );

    // The control: an aggregate-reference payload has no scalar bank or
    // element-layout descriptor, so the `get` spelling must stay residual too.
    let got = slot_read_shape("aggregate_slot_get");
    assert_eq!(
        got.residual_gets, 1,
        "the `get` spelling leaves its call residual, so real Rust computes \
         the element address at the real stride",
    );
    assert!(
        got.array_reads.is_empty(),
        "the `get` spelling emits no ArrayRead, got {:?}",
        got.array_reads,
    );
}

/// `v[1]` over a `Vec<char>` reaches the index arm and lowers to an
/// int-banked `ArrayRead` whose descr strides by the 4-byte `char`. Left
/// residual, the call returned a `&char` reference and the following `*`
/// collapsed onto it, so the `match` switched on a Ref and `flatten`
/// rejected the switch.
#[test]
fn a_char_element_indexes_to_an_int_banked_array_read() {
    use majit_translate::model::ValueType;

    let indexed = slot_read_shape("char_slot_index");
    assert_eq!(
        indexed.residual_indexes, 0,
        "the char element leaves no residual `Index::index` call",
    );
    assert_eq!(
        indexed.array_reads,
        vec![ValueType::Int],
        "the char element reads as one ArrayRead in the int bank",
    );
    let (array_type_id, _) = indexed.array_descr_keys[0].clone();
    let callcontrol = majit_translate::codewriter::call::CallControl::new();
    let descr = callcontrol.arraydescrof_for_type(
        &ValueType::Int,
        &array_type_id,
        majit_ir::value::Type::Int,
        None,
    );
    let array_descr = descr
        .as_array_descr()
        .expect("arraydescrof_for_type must answer an ArrayDescr");
    assert_eq!(
        array_descr.item_size(),
        4,
        "the char descr ({array_type_id:?}) strides by 4 bytes",
    );
}

/// `align.unwrap_or('>')` over an `Option<char>`. A `char` is an int-kind
/// scalar, so the `'>'` default is the integer code point plus `unichr`
/// (`bookkeeper.py` `immutablevalue` `SomeUnicodeCodePoint`), int-kind, and the
/// call result stays in the Int bank. The join of that default with the `Some`
/// payload lives in the core `unwrap_or` body; the caller keeps one residual
/// call to that body. A literal lowered as a `__str_const` string would put
/// a Ref on the default argument and an Int on the payload, which `flatten`
/// cannot rename into one register.
#[test]
fn a_char_literal_default_joins_an_option_char_payload_in_the_int_bank() {
    use majit_translate::flowspace::model::Variable;
    use majit_translate::front::mir::lower_fun_decl;
    use majit_translate::model::{Block, CallTarget, FunctionGraph, LinkArg, OpKind, ValueType};

    fn unwrap_or_leaf(leaf: &str) -> bool {
        leaf == "unwrap_or" || leaf.starts_with("unwrap_or__spec")
    }

    fn names_core_unwrap_or(target: &CallTarget) -> bool {
        match target {
            CallTarget::FunctionPath { segments, .. } => {
                segments.last().is_some_and(|leaf| unwrap_or_leaf(leaf))
            }
            CallTarget::Method {
                name,
                resolved_path: Some(path),
                ..
            } => {
                unwrap_or_leaf(name)
                    && path
                        .segments
                        .last()
                        .is_some_and(|leaf| unwrap_or_leaf(leaf))
            }
            CallTarget::Method { name, .. } => unwrap_or_leaf(name),
            _ => false,
        }
    }

    fn is_same_block_copy(kind: &OpKind) -> Option<&Variable> {
        match kind {
            OpKind::UnaryOp { op, operand, .. }
                if matches!(op.as_str(), "same_as" | "int_copy" | "int_same_as") =>
            {
                Some(operand)
            }
            _ => None,
        }
    }

    fn producer_in<'a>(
        graph: &'a FunctionGraph,
        var: &Variable,
    ) -> Option<(&'a Block, &'a OpKind)> {
        graph.blocks.iter().find_map(|block| {
            block
                .operations
                .iter()
                .find(|op| op.result.as_ref() == Some(var))
                .map(|op| (block, &op.kind))
        })
    }

    fn arg_from_const_int(
        graph: &FunctionGraph,
        call_block: &Block,
        var: &Variable,
        lit: i64,
    ) -> bool {
        let mut cur = var.clone();
        loop {
            let Some((block, kind)) = producer_in(graph, &cur) else {
                return false;
            };
            match kind {
                OpKind::ConstInt(x) if *x == lit => return true,
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    args,
                    ..
                } if segments.first().map(String::as_str) == Some("__majit_unichr") => {
                    let Some(src) = args.first().and_then(|arg| arg.as_variable()) else {
                        return false;
                    };
                    cur = src.clone();
                }
                _ if block.id == call_block.id => {
                    let Some(src) = is_same_block_copy(kind) else {
                        return false;
                    };
                    cur = src.clone();
                }
                _ => return false,
            }
        }
    }

    let llbc = load_corpus();
    let graph = lower_function(llbc, "char_unwrap_or_join").expect("lowering");
    assert!(
        !graph
            .blocks
            .iter()
            .flat_map(|b| b.operations.iter())
            .any(|op| matches!(
                &op.kind,
                OpKind::Call { target: CallTarget::FunctionPath { segments, .. }, .. }
                    if segments.first().map(String::as_str) == Some("__str_const")
            )),
        "a char literal lowers to no __str_const",
    );
    let is_unichr =
        |segments: &[String]| segments.first().map(String::as_str) == Some("__majit_unichr");
    assert!(
        graph
            .blocks
            .iter()
            .flat_map(|b| b.operations.iter())
            .any(|op| {
                let OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    args,
                    ..
                } = &op.kind
                else {
                    return false;
                };
                is_unichr(segments)
                    && args.iter().any(|arg| match arg {
                        LinkArg::Value(v) => {
                            matches!(
                                producer_in(&graph, v).map(|(_, kind)| kind),
                                Some(OpKind::ConstInt(0x3e))
                            )
                        }
                        LinkArg::Const(_) => false,
                    })
            }),
        "the '>' default is the Int code point 0x3e passed to __majit_unichr",
    );

    let mut unwrap_or_calls = Vec::new();
    for block in &graph.blocks {
        for op in &block.operations {
            if let OpKind::Call {
                target,
                args,
                result_ty,
            } = &op.kind
                && names_core_unwrap_or(target)
            {
                unwrap_or_calls.push((block, args, result_ty));
            }
        }
    }
    assert_eq!(
        unwrap_or_calls.len(),
        1,
        "the caller graph has one core unwrap_or call, got {}",
        unwrap_or_calls.len()
    );
    let (call_block, args, result_ty) = unwrap_or_calls[0];
    assert_eq!(
        *result_ty,
        ValueType::Int,
        "unwrap_or of Option<char> returns Int"
    );
    assert!(
        args.iter().any(|arg| arg
            .as_variable()
            .is_some_and(|v| arg_from_const_int(&graph, call_block, v, 0x3e))),
        "one unwrap_or argument is the unichr(0x3e) default"
    );

    if let Some(fd) = llbc.iter_fun_decls().find(|fd| {
        if !fd.has_unstructured_body() {
            return false;
        }
        let path = fd.item_meta.name_path_str();
        let leaf = path.rsplit("::").next().unwrap_or(path);
        if !unwrap_or_leaf(leaf) || !path.contains("option") {
            return false;
        }
        let inst = fd
            .item_meta
            .instantiation()
            .map(|v| v.to_string())
            .unwrap_or_default();
        let blob = format!("{path}{inst}");
        blob.contains("char") || blob.contains("Char")
    }) {
        common::with_lowering(llbc, |context| {
            let body =
                lower_fun_decl(context, fd).unwrap_or_else(|e| panic!("lower core unwrap_or: {e}"));
            let producer = |var: &Variable| -> Option<&OpKind> {
                body.blocks
                    .iter()
                    .flat_map(|b| b.operations.iter())
                    .find(|op| op.result.as_ref() == Some(var))
                    .map(|op| &op.kind)
            };
            let mut joins = 0;
            for target in &body.blocks {
                for (slot, _) in target.inputargs.iter().enumerate() {
                    let mut kinds = Vec::new();
                    for block in &body.blocks {
                        for link in block.exits.iter().filter(|l| l.target == target.id) {
                            let Some(LinkArg::Value(v)) = link.args.get(slot) else {
                                continue;
                            };
                            match producer(v) {
                                Some(OpKind::Input { ty, .. }) => {
                                    kinds.push(("default", ty.clone()))
                                }
                                Some(OpKind::FieldRead { field, ty, .. })
                                    if field.name == "__pos_0" =>
                                {
                                    kinds.push(("payload", ty.clone()))
                                }
                                _ => {}
                            }
                        }
                    }
                    if kinds.iter().any(|(k, _)| *k == "default")
                        && kinds.iter().any(|(k, _)| *k == "payload")
                    {
                        joins += 1;
                        assert!(
                            kinds.iter().all(|(_, ty)| *ty == ValueType::Int),
                            "both links into the unwrap_or join are int-kind, got {kinds:?}",
                        );
                    }
                }
            }
            assert_eq!(
                joins, 1,
                "one block input joins the payload and the default parameter"
            );
        });
    }
}

/// The same pair over `Vec<i64>`, whose one-word items make the receiver the
/// address of a raw `{ptr, len, cap}` header. The index spelling reads the
/// item through `ll_vec_getitem_fast_i`, not an `ArrayRead` on the header.
/// The `get` spelling goes through the `Vec` deref to the `(items, length)`
/// slice pair and reads the item address with `ll_slice_get_addr_i`; neither
/// the deref nor the `get` stays a residual call.
#[test]
fn a_one_word_vec_element_reads_through_the_vec_helper() {
    let indexed = slot_read_shape("scalar_slot_index");
    assert_eq!(
        indexed.vec_helper_getitems, 1,
        "an i64 element reads through one `ll_vec_getitem_fast_i` call",
    );
    assert!(
        indexed.array_reads.is_empty(),
        "no ArrayRead addresses the Vec header, got {:?}",
        indexed.array_reads,
    );
    assert_eq!(indexed.residual_gets, 0, "the index spelling has no `get`");

    let got = slot_read_shape("scalar_slot_get");
    assert_eq!(
        got.residual_derefs, 0,
        "the `Vec` deref behind the scalar `get` spelling is the slice pair",
    );
    assert_eq!(got.residual_gets, 0, "`get` over the pair is lowered");
    assert_eq!(got.slice_get_addrs, 1);
    assert_eq!(got.vec_helper_getitems, 0);
}

/// A borrowed primitive banks by its container, not by its own type.
///
/// `charon-corpus` §10's three shapes each put a shared borrow of a primitive
/// in a payload position, and all three serialize that borrow identically, so
/// no predicate over the payload's own type separates them:
///
/// | shape                        | payload         | reached through            |
/// |------------------------------|-----------------|----------------------------|
/// | `slice_get_tag_dispatch`     | `Option<&u8>`   | `<[T]>::get` then `?`      |
/// | `range_start_index`          | `Bound<&usize>` | `RangeBounds::start_bound` |
/// | `borrowed_byte_fields_alias` | `&u8`           | a struct field             |
///
/// The first two are enum-variant payloads, reached by matching on them, so
/// the borrow belongs to the match rather than to the program — and a sibling
/// arm supplying the merged value by value (`Bound::Unbounded => 0`) forces
/// one bank across the merge.  The third is a reference the program declared
/// and stores, which `ptr::eq` compares by address, so it keeps the ref bank.
///
/// Each shape falls to a different wrong answer, which is why all three are
/// asserted together: never peeling types the first `Ref`; peeling only the
/// `?`-desugaring shells types the second `Ref`, because `Bound` is not one;
/// peeling every borrowed primitive types the third `Unsigned`.
/// `jtransform.py rewrite_op_cast_bool_to_int` deletes every cast between integer primitives —
/// `rewrite_op_cast_char_to_int`, `cast_int_to_uint`, `cast_uint_to_int` and
/// the rest are each `pass` — because the two share one register kind. A
/// numeric `From` reaches the same conversion through a call, and `core`
/// carries no graph body, so left alone it stays residual.
///
/// The float sibling is asserted in the same test because it is the only thing
/// stopping the rule from being read as "numeric `From` is always identity":
/// `f64::from(i32)` moves banks and has to keep its call.
#[test]
fn an_integer_widening_from_aliases_but_a_float_one_does_not() {
    use majit_translate::{CallTarget, OpKind};
    let llbc = load_corpus();

    let numeric_from_calls = |name: &str| -> usize {
        let graph = lower_function(llbc, name).unwrap_or_else(|e| panic!("{name}: {e}"));
        graph
            .blocks
            .iter()
            .flat_map(|b| &b.operations)
            .filter(|op| match &op.kind {
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                } => {
                    segments.iter().any(|s| s == "num")
                        && segments.last().map(String::as_str) == Some("from")
                }
                _ => false,
            })
            .count()
    };

    assert_eq!(
        numeric_from_calls("widening_int_from"),
        0,
        "`u32::from(u16)` is a no-op in the Int bank and keeps no call",
    );
    assert_eq!(
        numeric_from_calls("widening_float_from"),
        1,
        "`f64::from(i32)` crosses banks, so it is a conversion and keeps its call",
    );

    // The alias has to bind the destination to the argument, not drop it: a
    // lowering that discarded the operand would also report zero calls.
    let graph = lower_function(llbc, "widening_int_from").expect("lowering");
    let adds = graph
        .blocks
        .iter()
        .flat_map(|b| &b.operations)
        .filter(|op| matches!(&op.kind, OpKind::BinOp { op, .. } if op.contains("add")))
        .count();
    assert_eq!(adds, 1, "the widened value still reaches the `+ 1`");
}

#[test]
fn a_borrowed_primitive_banks_by_its_container() {
    use majit_translate::model::{OpKind, ValueType};
    let llbc = load_corpus();

    // `__discriminant` is the tag read the match itself needs, not a payload.
    let payloads = |name: &str| -> Vec<(String, ValueType)> {
        let graph = lower_function(llbc, name).unwrap_or_else(|e| panic!("{name}: {e}"));
        graph
            .blocks
            .iter()
            .flat_map(|b| &b.operations)
            .filter_map(|op| match &op.kind {
                OpKind::FieldRead { field, ty, .. } if field.name != "__discriminant" => {
                    Some((field.owner_root.clone().unwrap_or_default(), ty.clone()))
                }
                _ => None,
            })
            .collect()
    };

    let slice_graph =
        lower_function(llbc, "slice_get_tag_dispatch").expect("slice_get_tag_dispatch lowering");
    let field_reads: Vec<(String, String)> = slice_graph
        .blocks
        .iter()
        .flat_map(|b| &b.operations)
        .filter_map(|op| match &op.kind {
            OpKind::FieldRead { field, .. } => Some((
                field.owner_root.clone().unwrap_or_default(),
                field.name.clone(),
            )),
            _ => None,
        })
        .collect();
    assert!(
        field_reads
            .iter()
            .all(|(owner, name)| !(name == "__pos_0" && owner.contains("::Break"))),
        "Option<Never> residual is lltype.Void (`_names_without_voids`): Break.__pos_0 is not a FieldRead; got {field_reads:?}"
    );
    assert!(
        field_reads.iter().all(|(owner, name)| {
            let option_never_owner =
                owner.ends_with("Option<Never>") && !owner.contains("ControlFlow");
            !(name == "__discriminant" && option_never_owner)
        }),
        "Option<Never> residual is lltype.Void: Option<Never>.__discriminant is not a FieldRead; got {field_reads:?}"
    );
    assert_eq!(
        payloads("slice_get_tag_dispatch"),
        vec![(
            "ops::control_flow::ControlFlow<Option<Never>,&u8>::Continue".to_string(),
            ValueType::Unsigned
        ),],
        "Option<&u8> `?` is ControlFlow: Continue payload is the byte (Unsigned); Break's Option<Never> residual is lltype.Void so the Break arm has no payload FieldRead",
    );

    // Codewriter `get_type_flag`: Option of an uninhabited atom is Void;
    // Option of a pointer or generic container is not.
    {
        use majit_ir::descr::ArrayFlag;
        use majit_ir::value::Type;
        use majit_translate::StructLayout;
        use std::collections::{HashMap, HashSet};
        let empty_set = HashSet::new();
        let empty_sizes = HashMap::new();
        let empty_ranks = HashMap::new();
        let field = |ty: &str| {
            let layout = StructLayout::from_type_strings(
                &[("f".into(), ty.into())],
                &empty_set,
                &empty_sizes,
                &empty_sizes,
                &empty_ranks,
                &empty_set,
                &HashMap::new(),
            );
            (
                layout.fields[0].flag,
                layout.fields[0].field_type,
                layout.fields[0].size,
            )
        };
        let void = (ArrayFlag::Void, Type::Void, 0);
        for spelling in [
            "Option<!>",
            "Option<Never>",
            "Option<core::convert::Infallible>",
            "core::option::Option<Infallible>",
        ] {
            assert_eq!(field(spelling), void, "{spelling}");
        }
        for spelling in [
            "core::option::Option<*const core::convert::Infallible>",
            "Option<*const Infallible>",
            "Option<Vec<Infallible>>",
            "Option<PhantomData<Infallible>>",
        ] {
            let (flag, ty, _) = field(spelling);
            assert_ne!(flag, ArrayFlag::Void, "{spelling}");
            assert_ne!(ty, Type::Void, "{spelling}");
        }
        assert_eq!(field("PhantomData<Infallible>"), void);
    }
    assert_eq!(
        payloads("range_start_index"),
        vec![
            (
                "ops::range::Bound<&usize>::Included".to_string(),
                ValueType::Unsigned,
            ),
            (
                "ops::range::Bound<&usize>::Excluded".to_string(),
                ValueType::Unsigned,
            ),
        ],
        "a `Bound` payload is an enum variant's too, though no `?` produces it",
    );
    assert_eq!(
        payloads("borrowed_byte_fields_alias"),
        vec![
            ("BorrowedByte".to_string(), ValueType::Ref(None)),
            ("BorrowedByte".to_string(), ValueType::Ref(None)),
        ],
        "a struct's `&u8` field is a pointer the program stores and compares",
    );
}

/// `stored` is `new_arg`, or an SSI copy a later block binds through
/// `Link.args` (`ssa.py` `SSA_to_SSI`, `Variable.copy`). Slice replace
/// splits across several blocks; each target mints its own copy.
fn operand_is_new_argument(
    graph: &majit_translate::model::FunctionGraph,
    new_arg: &majit_translate::flowspace::model::Variable,
    stored: &majit_translate::flowspace::model::Variable,
) -> bool {
    if stored == new_arg {
        return true;
    }
    let mut seen = std::collections::HashSet::new();
    let mut stack = vec![new_arg.clone()];
    while let Some(cur) = stack.pop() {
        if !seen.insert(cur.id()) {
            continue;
        }
        for block in &graph.blocks {
            for link in &block.exits {
                let target = graph.block(link.target);
                for (arg, input) in link.args.iter().zip(target.inputargs.iter()) {
                    if arg.as_variable() == Some(&cur) {
                        if input == stored {
                            return true;
                        }
                        stack.push(input.clone());
                    }
                }
            }
        }
    }
    false
}

/// `mem::replace(&mut place, new)` is a read of `place` then a store of `new`.
/// The read's variable is what the function returns; the store's value is the
/// new argument.
#[test]
fn mem_replace_field_and_slice_element_read_then_store() {
    use majit_translate::model::OpKind;
    let llbc = load_corpus();

    let assert_exchange = |name: &str, read_is_field: bool| {
        let graph = lower_function(llbc, name).unwrap_or_else(|e| panic!("{name}: {e}"));
        let mut read_at = None;
        let mut write_at = None;
        let mut read_result = None;
        let mut write_value = None;
        let mut replace_calls = 0usize;
        let mut step = 0usize;
        for block in &graph.blocks {
            for op in &block.operations {
                match &op.kind {
                    OpKind::FieldRead { .. } if read_is_field => {
                        read_at = Some(step);
                        read_result = op.result.clone();
                    }
                    OpKind::ArrayRead { .. } if !read_is_field => {
                        read_at = Some(step);
                        read_result = op.result.clone();
                    }
                    OpKind::FieldWrite { value, .. } if read_is_field => {
                        write_at = Some(step);
                        write_value = Some(value.clone());
                    }
                    OpKind::ArrayWrite { value, .. } if !read_is_field => {
                        write_at = Some(step);
                        write_value = Some(value.clone());
                    }
                    OpKind::Call { target, .. } if format!("{target:?}").contains("replace") => {
                        replace_calls += 1;
                    }
                    _ => {}
                }
                step += 1;
            }
        }
        assert_eq!(replace_calls, 0, "{name} still calls mem::replace");
        let kinds: Vec<String> = graph
            .blocks
            .iter()
            .flat_map(|b| &b.operations)
            .map(|op| format!("{:?}", op.kind).chars().take(80).collect())
            .collect();
        let read_at = read_at.unwrap_or_else(|| panic!("{name} no read: {kinds:?}"));
        let write_at = write_at.unwrap_or_else(|| panic!("{name} no store: {kinds:?}"));
        assert!(
            read_at < write_at,
            "{name} store at {write_at} precedes read at {read_at}: {kinds:?}"
        );
        let read_result = read_result.unwrap_or_else(|| panic!("{name} no read: {kinds:?}"));
        let write_value = write_value.unwrap_or_else(|| panic!("{name} no store: {kinds:?}"));
        // `new` is the last parameter. A later block may take it as its own
        // input; the store must be that parameter, not some other operand.
        let new_arg = graph
            .block(graph.startblock)
            .inputargs
            .last()
            .cloned()
            .unwrap_or_else(|| panic!("{name} has no new argument"));
        let stored = write_value
            .as_variable()
            .unwrap_or_else(|| panic!("{name} store is not a variable: {kinds:?}"));
        assert!(
            operand_is_new_argument(&graph, &new_arg, stored),
            "{name} store operand is not the new argument: {kinds:?}"
        );
        assert_ne!(
            write_value.as_variable(),
            Some(&read_result),
            "{name} stores the old value back"
        );
        let returned = graph.blocks.iter().flat_map(|b| &b.exits).any(|link| {
            link.target == graph.returnblock
                && link
                    .args
                    .iter()
                    .any(|arg| arg.as_variable() == Some(&read_result))
        });
        assert!(returned, "{name} does not return the old value");
    };

    assert_exchange("replace_field", true);
    assert_exchange_pair_item("replace_elem");
}

/// `mem::replace(&mut items[i], new)` over a `&mut [i64]` pair: the old item
/// is read with `ll_slice_getitem_fast_i` before `new` is stored with
/// `ll_slice_setitem_fast_i`, and the old item is returned.  Both words pass
/// through the `usize` the helpers take: `intmask` on the way out, `r_uint` on
/// the way in.
fn assert_exchange_pair_item(name: &str) {
    use majit_translate::model::{CallTarget, OpKind};
    let graph = lower_function(load_corpus(), name).unwrap_or_else(|e| panic!("{name}: {e}"));
    let leaf = |op: &majit_translate::model::SpaceOperation| match &op.kind {
        OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            args,
            ..
        } => segments.last().map(|leaf| (leaf.clone(), args.clone())),
        _ => None,
    };
    let ops: Vec<_> = graph.blocks.iter().flat_map(|b| &b.operations).collect();
    let write_at = ops
        .iter()
        .position(|op| leaf(op).is_some_and(|(l, _)| l == "ll_slice_setitem_fast_i"))
        .unwrap_or_else(|| panic!("{name} no item store"));
    // The exchange's read is the last item read before the store; the
    // borrow `&mut items[i]` may read the item once more before it.
    let read_at = ops[..write_at]
        .iter()
        .rposition(|op| leaf(op).is_some_and(|(l, _)| l == "ll_slice_getitem_fast_i"))
        .unwrap_or_else(|| panic!("{name} no item read before the store"));
    assert!(read_at < write_at, "{name} stores before it reads");
    let producer = |v: &majit_translate::flowspace::model::Variable| {
        ops.iter()
            .find(|op| op.result.as_ref() == Some(v))
            .and_then(|op| leaf(op))
    };
    let new_arg = graph
        .block(graph.startblock)
        .inputargs
        .last()
        .cloned()
        .unwrap_or_else(|| panic!("{name} has no new argument"));
    let (_, write_args) = leaf(ops[write_at]).expect("store is a call");
    let stored = write_args[2]
        .as_variable()
        .expect("stored word is a variable");
    let (retype, retype_args) = producer(stored).expect("stored word is retyped");
    assert_eq!(retype, "r_uint");
    assert!(
        operand_is_new_argument(&graph, &new_arg, retype_args[0].as_variable().unwrap()),
        "{name} store operand is not the new argument"
    );
    let read_result = ops[read_at].result.clone().expect("read has a result");
    let returned = graph.blocks.iter().flat_map(|b| &b.exits).any(|link| {
        link.target == graph.returnblock
            && link.args.iter().any(|arg| {
                arg.as_variable().and_then(producer).is_some_and(|(l, a)| {
                    l == "intmask" && a[0].as_variable() == Some(&read_result)
                })
            })
    });
    assert!(returned, "{name} does not return the old item");
}

/// `let r = &mut slot; mem::replace(&mut *r, new); *r` returns `new`.
/// The reborrow's read follows the local the replace wrote.
#[test]
fn mem_replace_reborrow_then_read_returns_new() {
    let llbc = load_corpus();
    let graph =
        lower_function(llbc, "replace_reborrow_then_read").unwrap_or_else(|e| panic!("{e}"));
    let new_arg = graph
        .block(graph.startblock)
        .inputargs
        .last()
        .cloned()
        .expect("new argument");
    let returned = graph.blocks.iter().flat_map(|b| &b.exits).any(|link| {
        link.target == graph.returnblock
            && link
                .args
                .iter()
                .any(|arg| arg.as_variable() == Some(&new_arg))
    });
    let kinds: Vec<String> = graph
        .blocks
        .iter()
        .flat_map(|b| &b.operations)
        .map(|op| format!("{:?}", op.kind).chars().take(80).collect())
        .collect();
    assert!(returned, "reborrow read did not return new: {kinds:?}");
    let replace_calls = kinds.iter().filter(|k| k.contains("replace")).count();
    assert_eq!(replace_calls, 0, "still calls mem::replace: {kinds:?}");
}

/// A multi-word value moves one field at a time. `TwoWords` is two `i64`
/// fields (`getfield` / `setfield`). `WordUnion` is a 16-byte enum: the tag
/// and each non-overlapping payload field are `getfield` / `setfield`.
#[test]
fn mem_replace_of_a_multi_word_value_is_field_wise() {
    use majit_translate::model::OpKind;
    let llbc = load_corpus();

    let field_names = |name: &str, want_read: bool| -> Vec<String> {
        let graph = lower_function(llbc, name).unwrap_or_else(|e| panic!("{name}: {e}"));
        let mut names = Vec::new();
        let mut replace_calls = 0usize;
        for block in &graph.blocks {
            for op in &block.operations {
                match &op.kind {
                    OpKind::FieldRead { field, .. } if want_read => names.push(field.name.clone()),
                    OpKind::FieldWrite { field, .. } if !want_read => {
                        names.push(field.name.clone())
                    }
                    OpKind::Call { target, .. }
                        if format!("{target:?}").contains("replace")
                            || format!("{target:?}").contains("swap")
                            || format!("{target:?}").contains("take") =>
                    {
                        replace_calls += 1;
                    }
                    _ => {}
                }
            }
        }
        assert_eq!(
            replace_calls, 0,
            "{name} still calls mem::replace/swap/take"
        );
        names.sort();
        names
    };

    assert_eq!(
        field_names("replace_two_words", true),
        vec![
            "hi".to_string(),
            "hi".to_string(),
            "lo".to_string(),
            "lo".to_string()
        ],
        "replace reads each field of the slot and of the new value"
    );
    assert_eq!(
        field_names("replace_two_words", false),
        vec![
            "hi".to_string(),
            "hi".to_string(),
            "lo".to_string(),
            "lo".to_string()
        ],
        "replace writes each field of the slot and of the saved value"
    );
    assert_eq!(
        field_names("swap_two_words", true),
        vec![
            "hi".to_string(),
            "hi".to_string(),
            "lo".to_string(),
            "lo".to_string()
        ],
    );
    assert_eq!(
        field_names("take_two_words", true),
        vec![
            "hi".to_string(),
            "hi".to_string(),
            "lo".to_string(),
            "lo".to_string()
        ],
        "take reads the slot and the Default value"
    );

    let odd = lower_function(llbc, "take_odd_default").unwrap_or_else(|e| panic!("{e}"));
    let mut called_default = false;
    let mut wrote = Vec::new();
    for block in &odd.blocks {
        for op in &block.operations {
            match &op.kind {
                OpKind::Call { target, .. } => {
                    let rendered = format!("{target:?}");
                    assert!(
                        !rendered.contains("take"),
                        "take_odd_default still calls take: {rendered}"
                    );
                    if rendered.contains("default") {
                        called_default = true;
                    }
                }
                OpKind::FieldWrite { field, .. } => wrote.push(field.name.clone()),
                _ => {}
            }
        }
    }
    assert!(
        called_default,
        "take_odd_default did not call Default::default"
    );
    wrote.sort();
    assert!(
        wrote.iter().filter(|name| name.as_str() == "lo").count() >= 1
            && wrote.iter().filter(|name| name.as_str() == "hi").count() >= 1,
        "take_odd_default did not store the default fields: {wrote:?}"
    );

    let names = field_names("replace_word_union", true);
    assert!(
        names.iter().any(|name| name == "__discriminant"),
        "enum exchange reads the tag, got {names:?}"
    );
    assert!(
        names.iter().any(|name| name == "__pos_0"),
        "enum exchange reads a payload field, got {names:?}"
    );

    let wide = lower_function(llbc, "replace_wide_payload").unwrap_or_else(|e| panic!("{e}"));
    let wide_calls: Vec<String> = wide
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter_map(|op| match &op.kind {
            OpKind::Call { target, .. } => Some(format!("{target:?}")),
            _ => None,
        })
        .collect();
    assert!(
        wide_calls.iter().any(|call| call.contains("replace")),
        "a u128 variant field makes move_plan None, so replace stays: {wide_calls:?}"
    );
}

/// `mem::replace` of a `Dynamic`-like enum reached through `Box::as_mut`.
/// The stores are the variant fields (`store_enum_variant`). The caller's
/// write set names `__discriminant` and the payload. No `mem::replace` call
/// remains.
#[test]
fn mem_replace_through_box_deref_names_enum_fields() {
    use majit_ir::descr::OopSpecIndex;
    use majit_ir::effectinfo::DescrSetMember;
    use majit_ir::value::Type;
    use majit_translate::CallPath;
    use majit_translate::call::{AnalysisCache, CallControl};
    use majit_translate::model::{CallTarget, OpKind, SpaceOperation, ValueType};

    let llbc = load_corpus();
    let program = build_semantic_program_from_llbc(llbc).expect("builder");

    let assert_lowered = |name: &str| {
        let func = program
            .functions
            .iter()
            .find(|f| f.name == name || f.name.ends_with(&format!("::{name}")))
            .unwrap_or_else(|| panic!("missing {name}"));
        let mut replace_calls = 0usize;
        let mut writes = Vec::new();
        for block in &func.graph().blocks {
            for op in &block.operations {
                match &op.kind {
                    OpKind::FieldWrite { field, .. } => writes.push(field.name.clone()),
                    OpKind::Call { target, .. } if format!("{target:?}").contains("replace") => {
                        replace_calls += 1;
                    }
                    _ => {}
                }
            }
        }
        assert_eq!(replace_calls, 0, "{name} still calls mem::replace");
        assert!(
            writes.iter().any(|n| n == "__discriminant"),
            "{name} writes no tag: {writes:?}"
        );
        assert!(
            writes.iter().any(|n| n.starts_with("__pos_")),
            "{name} writes no payload: {writes:?}"
        );

        let mut cc = CallControl::new();
        cc.set_struct_fields(program.struct_fields.clone());
        let path = CallPath::from_segments([name]);
        cc.register_function_graph(path.clone(), func.graph().clone());
        cc.add_candidate_graph(path);
        let mut cache = AnalysisCache::default();
        let op = SpaceOperation {
            result: None,
            kind: OpKind::Call {
                target: CallTarget::function_path([name]),
                args: Vec::new(),
                result_ty: ValueType::Void,
            },
        };
        // `getcalldescr` compares these actual kinds with `FUNC.ARGS`.
        // `index: usize` is `int` (`getkind`); the pointer args stay `ref`.
        let start = func.graph().block(func.graph().startblock);
        let arg_types: Vec<Type> = start
            .inputargs
            .iter()
            .map(|arg| {
                let ty = start.operations.iter().find_map(|op| match &op.kind {
                    OpKind::Input { ty, .. } if op.result.as_ref() == Some(arg) => Some(ty),
                    _ => None,
                });
                match ty {
                    Some(
                        ValueType::Int
                        | ValueType::Unsigned
                        | ValueType::Bool
                        | ValueType::SingleFloat,
                    ) => Type::Int,
                    Some(ValueType::Float) => Type::Float,
                    _ => Type::Ref,
                }
            })
            .collect();
        let descriptor = cc.getcalldescr(
            &op,
            arg_types,
            Type::Ref,
            OopSpecIndex::None,
            None,
            &mut cache,
            None,
            None,
        );
        let named: Vec<String> = descriptor
            .extra_info
            .descr_set_keys
            .iter()
            .flat_map(|keys| keys.write_fields.iter())
            .filter_map(|member| match member {
                DescrSetMember::Field { field_name, .. } => Some(field_name.clone()),
                _ => None,
            })
            .collect();
        assert!(
            named.iter().any(|n| n.contains("__discriminant")),
            "{name} write set {named:?}"
        );
        assert!(
            named.iter().any(|n| n.contains("__pos_")),
            "{name} write set {named:?}"
        );
    };

    assert_lowered("replace_boxed_held");
    assert_lowered("replace_boxed_held_call");
    assert_lowered("replace_indexed_box");
    assert_lowered("replace_indexed_box_call");
    assert_lowered("replace_boxed_dynlike");
}

/// `*held = i64` through `&mut HeldUnion` is `setfield` of
/// `HeldUnion::Int.__pos_0`. The SSA dump of that graph carries no
/// `__deref_write` symbol for the assembler to resolve.
#[test]
fn store_through_union_int_is_setfield_not_deref_write() {
    use majit_translate::model::OpKind;
    let llbc = load_corpus();
    let graph = lower_function(llbc, "store_held_int").unwrap_or_else(|e| panic!("{e}"));
    let mut ssa_dump = String::new();
    let mut writes = Vec::new();
    for block in &graph.blocks {
        for op in &block.operations {
            ssa_dump.push_str(&format!("{:?}\n", op.kind));
            if let OpKind::FieldWrite { field, .. } = &op.kind {
                writes.push((field.name.clone(), field.owner_root.clone()));
            }
        }
    }
    assert!(
        !ssa_dump.contains("__deref_write"),
        "deref-write symbol reached the SSA dump:\n{ssa_dump}"
    );
    assert!(
        writes.iter().any(|(name, owner)| {
            name == "__pos_0"
                && owner
                    .as_deref()
                    .is_some_and(|owner| owner.contains("HeldUnion::Int"))
        }),
        "expected HeldUnion::Int.__pos_0 setfield, writes={writes:?}\n{ssa_dump}"
    );
}

/// `slot.0 = HeldUnion::Int(value)` moves the enum into the inline field.
/// The field is not a pointer, so the graph has no `HeldCell.__pos_0` store
/// of the temporary's address.
#[test]
fn store_inline_enum_field_moves_the_variant() {
    use majit_translate::model::{ExitSwitch, OpKind};
    let llbc = load_corpus();
    let graph = lower_function(llbc, "store_held_cell").unwrap_or_else(|e| panic!("{e}"));
    let mut writes = Vec::new();
    let mut switches = 0usize;
    for block in &graph.blocks {
        if matches!(block.exitswitch, Some(ExitSwitch::Value(_))) {
            switches += 1;
        }
        for op in &block.operations {
            if let OpKind::FieldWrite { field, .. } = &op.kind {
                writes.push((
                    field.name.clone(),
                    field.owner_root.clone().unwrap_or_default(),
                ));
            }
        }
    }
    assert!(
        switches >= 1,
        "inline enum move has no discriminant switch, writes={writes:?}"
    );
    assert!(
        writes.iter().all(|(_, owner)| !owner.contains("HeldCell")),
        "inline enum field stored as one HeldCell word: {writes:?}"
    );
    assert!(
        writes
            .iter()
            .any(|(name, owner)| name == "__discriminant" && owner.contains("HeldUnion")),
        "missing discriminant move, writes={writes:?}"
    );
    assert!(
        writes
            .iter()
            .any(|(name, owner)| name == "__pos_0" && owner.contains("HeldUnion::Int")),
        "missing Int payload move, writes={writes:?}"
    );
}

/// A whole `HeldUnion` move switches on `__discriminant`. The `Ref`
/// payload is read only in its own arm, so an `Int` value is never
/// loaded as a reference.
#[test]
fn whole_enum_move_switches_per_variant() {
    use majit_translate::model::{ExitSwitch, OpKind};
    let llbc = load_corpus();
    let graph = lower_function(llbc, "replace_held_union").unwrap_or_else(|e| panic!("{e}"));
    let mut switch_blocks = Vec::new();
    let mut ref_blocks = Vec::new();
    let mut int_blocks = Vec::new();
    for block in &graph.blocks {
        if matches!(block.exitswitch, Some(ExitSwitch::Value(_))) {
            switch_blocks.push(block.id);
        }
        for op in &block.operations {
            if let OpKind::FieldRead { field, ty, .. } = &op.kind {
                if field.name != "__pos_0" {
                    continue;
                }
                let owner = field.owner_root.clone().unwrap_or_default();
                if owner.contains("HeldUnion::Ref") {
                    assert!(
                        matches!(ty, majit_translate::model::ValueType::Ref(_)),
                        "Ref payload read as {ty:?}"
                    );
                    ref_blocks.push(block.id);
                }
                if owner.contains("HeldUnion::Int") {
                    assert!(
                        matches!(
                            ty,
                            majit_translate::model::ValueType::Int
                                | majit_translate::model::ValueType::Unsigned
                        ),
                        "Int payload read as {ty:?}"
                    );
                    int_blocks.push(block.id);
                }
            }
        }
    }
    assert!(
        !switch_blocks.is_empty(),
        "whole-enum move has no discriminant switch"
    );
    assert!(!ref_blocks.is_empty(), "no HeldUnion::Ref.__pos_0 read");
    assert!(!int_blocks.is_empty(), "no HeldUnion::Int.__pos_0 read");
    assert!(
        ref_blocks
            .iter()
            .all(|block| !switch_blocks.contains(block)),
        "Ref payload read sits on the switch block: ref={ref_blocks:?} switch={switch_blocks:?}"
    );
    assert!(
        ref_blocks.iter().all(|block| !int_blocks.contains(block)),
        "Ref and Int payloads are read in one block: ref={ref_blocks:?} int={int_blocks:?}"
    );
}

/// `clear_inline_tag` borrows an inline `Vec<u8>` after a word field.
/// The index operand is that field, retargeted to the buffer word
/// (`vec_part = Buf`) or marked as the field's address. It is not a
/// load of the Vec's first word used as a pointer.
#[test]
fn clear_inline_tag_indexes_the_buffer_not_the_capacity_word() {
    use majit_translate::model::{OpKind, VecFieldPart};

    let llbc = load_corpus();
    let graph = lower_function(llbc, "clear_inline_tag").expect("lowering");
    let ops: Vec<_> = graph
        .blocks
        .iter()
        .flat_map(|block| block.operations.iter())
        .collect();
    let tags_reads: Vec<_> = ops
        .iter()
        .filter(|op| {
            matches!(
                &op.kind,
                OpKind::FieldRead { field, .. } if field.name == "tags"
            )
        })
        .collect();
    assert!(
        !tags_reads.is_empty(),
        "expected a tags field read; ops={ops:?}"
    );
    assert!(
        tags_reads.iter().all(|op| match &op.kind {
            OpKind::FieldRead { field, .. } => {
                field.vec_part == Some(VecFieldPart::Buf) || field.taken_by_address
            }
            _ => false,
        }),
        "tags must be the buffer word or its address, not word 0; reads={tags_reads:?}"
    );
    for op in &ops {
        let OpKind::FieldRead { base, field, .. } = &op.kind else {
            continue;
        };
        if field.name != "buf" {
            continue;
        }
        let producer = ops.iter().find(|src| src.result.as_ref() == Some(base));
        if let Some(src) = producer
            && let OpKind::FieldRead { field: tags, .. } = &src.kind
            && tags.name == "tags"
        {
            assert!(
                tags.vec_part == Some(VecFieldPart::Buf) || tags.taken_by_address,
                "buf read off a capacity-word copy of tags"
            );
        }
    }
}

/// A flag const built the way `bitflags!` builds one — an associated const
/// initialised through a `const fn` constructor of a `repr(transparent)`
/// wrapper around a `repr(transparent)` wrapper around a `u16` — reads as the
/// prebuilt integer, not as a nullary call to the const's path that no host
/// symbol backs.
#[test]
fn a_transparent_flag_const_folds_to_its_integer() {
    use majit_translate::model::{CallTarget, OpKind};

    let graph = lower_function(load_corpus(), "code_flags_bits_or").expect("lowering");
    let ops: Vec<_> = graph
        .blocks
        .iter()
        .flat_map(|b| b.operations.iter())
        .collect();
    assert!(
        !ops.iter().any(|op| matches!(
            &op.kind,
            OpKind::Call { target: CallTarget::FunctionPath { segments, .. }, .. }
                if segments.last().map(String::as_str) == Some("FLAT")
        )),
        "the flag const lowers to no accessor call",
    );
    assert!(
        ops.iter()
            .any(|op| matches!(op.kind, OpKind::ConstUInt(0x100) | OpKind::ConstInt(0x100))),
        "the flag const is the integer 0x100",
    );
}

/// An array literal whose borrow reaches a slice argument through a copied
/// reference is a raw buffer: allocated, filled item by item, passed as
/// `(buffer, 2)` and freed at the return.
#[test]
fn an_array_borrowed_through_a_copied_reference_is_a_raw_buffer() {
    let calls = corpus_call_leaves("sum_of_array_literal");
    let count = |leaf: &str| calls.iter().filter(|(l, _)| l == leaf).count();
    assert_eq!(count("ll_slice_buffer_new_i"), 1, "{calls:?}");
    assert_eq!(count("ll_slice_setitem_fast_i"), 2, "{calls:?}");
    assert_eq!(count("ll_slice_buffer_free"), 1, "{calls:?}");
    assert!(
        calls.iter().any(|(l, n)| l == "sum_two_items" && *n == 2),
        "the slice argument is the (buffer, length) pair: {calls:?}"
    );
}

/// The leaf names and argument counts of `name`'s `FunctionPath` calls.
fn corpus_call_leaves(name: &str) -> Vec<(String, usize)> {
    use majit_translate::model::{CallTarget, OpKind};
    let graph = lower_function(load_corpus(), name).unwrap_or_else(|e| panic!("{name}: {e}"));
    graph
        .blocks
        .iter()
        .flat_map(|b| &b.operations)
        .filter_map(|op| match &op.kind {
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                args,
                ..
            } => segments.last().map(|leaf| (leaf.clone(), args.len())),
            _ => None,
        })
        .collect()
}

/// A slice of pointer items is a pair of the reference kind: `reverse` and
/// the item read go through the `_r` helpers.
#[test]
fn a_pointer_item_slice_uses_the_reference_helpers() {
    let calls = corpus_call_leaves("reverse_then_first_ref");
    let has = |leaf: &str| calls.iter().any(|(l, _)| l == leaf);
    assert!(has("ll_slice_reverse_r"), "{calls:?}");
    assert!(has("ll_slice_getitem_fast_r"), "{calls:?}");
}

/// `v.extend_from_slice(s)` over a pair is `ll_extend` from `(items, length)`.
#[test]
fn a_vec_extends_from_a_pair_slice_through_the_vec_helper() {
    let calls = corpus_call_leaves("extend_vec_from_slice");
    assert!(
        calls
            .iter()
            .any(|(l, n)| l == "ll_vec_extend_from_slice_i" && *n == 3),
        "{calls:?}"
    );
    assert!(
        !calls.iter().any(|(l, _)| l == "extend_from_slice"),
        "{calls:?}"
    );
}

/// `s.get(1..).unwrap_or(&[]).len()` lowers the tail as a pair. Neither
/// `get` nor `unwrap_or` remains as a call.
#[test]
fn a_range_get_unwrap_or_lowers_to_the_pair() {
    let calls = corpus_call_leaves("tail_len");
    assert!(
        !calls
            .iter()
            .any(|(leaf, _)| leaf == "get" || leaf == "unwrap_or"),
        "{calls:?}"
    );
}

/// `&buf[..n]` over a pointer array local is a subslice of its raw buffer:
/// `(buffer, n)` reaches the callee.
#[test]
fn a_range_index_of_an_array_local_is_a_subslice_of_its_buffer() {
    let calls = corpus_call_leaves("first_of_array_prefix");
    let count = |leaf: &str| calls.iter().filter(|(l, _)| l == leaf).count();
    assert_eq!(count("ll_slice_buffer_new_r"), 1, "{calls:?}");
    assert_eq!(count("ll_slice_setitem_fast_r"), 2, "{calls:?}");
    assert_eq!(count("ll_slice_buffer_free"), 1, "{calls:?}");
    assert!(
        calls.iter().any(|(l, n)| l == "first_ref" && *n == 2),
        "{calls:?}"
    );
}

/// The attribute names `name`'s `FieldWrite`s and `FieldRead`s name.
fn corpus_field_names(name: &str) -> (Vec<String>, Vec<String>) {
    use majit_translate::model::OpKind;
    let graph = lower_function(load_corpus(), name).unwrap_or_else(|e| panic!("{name}: {e}"));
    let mut writes = Vec::new();
    let mut reads = Vec::new();
    for op in graph.blocks.iter().flat_map(|b| &b.operations) {
        match &op.kind {
            OpKind::FieldWrite { field, .. } => writes.push(field.name.clone()),
            OpKind::FieldRead { field, .. } => reads.push(field.name.clone()),
            _ => {}
        }
    }
    (writes, reads)
}

/// A pair slice item of a tuple is stored as its two words, the length
/// beside the pointer.
#[test]
fn a_tuple_stores_a_pair_slice_item_as_two_words() {
    let (writes, _) = corpus_field_names("tuple_a_slice");
    for name in ["__pos_0", "__pos_0.len", "__pos_1"] {
        assert!(writes.iter().any(|w| w == name), "{name}: {writes:?}");
    }
}

/// Reading the pair slice item back out of a tuple reads both words.
#[test]
fn a_pair_slice_tuple_item_reads_back_both_words() {
    let (_, reads) = corpus_field_names("item_of_tupled_slice");
    for name in ["__pos_0", "__pos_0.len"] {
        assert!(reads.iter().any(|r| r == name), "{name}: {reads:?}");
    }
    let calls = corpus_call_leaves("item_of_tupled_slice");
    assert!(
        calls.iter().any(|(l, _)| l == "ll_slice_getitem_fast_r"),
        "{calls:?}"
    );
}

/// A closure capturing a slice by reference stores the slice's two words,
/// since a reference aliases its referent.
#[test]
fn a_closure_capturing_a_slice_stores_both_words() {
    let (writes, _) = corpus_field_names("slice_through_a_closure");
    assert!(
        writes.iter().any(|w| writes.contains(&format!("{w}.len"))),
        "{writes:?}"
    );
}

/// The shaped tuple of a pair slice item registers the length word as a
/// field of its own. Shaped tuples are not stored ahead of the first
/// lookup; `FieldRows::get` derives the rows from the spelling the
/// lowering actually wrote.
#[test]
fn a_pair_slice_tuple_shape_registers_the_length_word() {
    use majit_translate::model::OpKind;
    let llbc = load_corpus();
    let program = build_semantic_program_from_llbc(llbc).expect("builder");
    let graph = lower_function(llbc, "tuple_a_slice").expect("tuple_a_slice");
    let shape = graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .find_map(|op| match &op.kind {
            OpKind::FieldWrite { field, .. } | OpKind::FieldRead { field, .. }
                if field.name == "__pos_0.len" =>
            {
                field.owner_root.clone()
            }
            _ => None,
        })
        .expect("tuple_a_slice names the length word");
    let rows = program
        .struct_fields
        .fields
        .get(&shape)
        .unwrap_or_else(|| panic!("no rows for {shape}"))
        .clone();
    assert_eq!(rows[0], ("__pos_0".to_string(), "usize".to_string()));
    assert_eq!(rows[1], ("__pos_0.len".to_string(), "usize".to_string()));
}

/// `Option<&T>` of a pointer item passed as a value is the item, or null
/// for `None`: `ll_slice_load_or_r` of the item address.
#[test]
fn a_pointer_item_reference_passed_as_a_value_is_the_item_or_null() {
    let calls = corpus_call_leaves("get_item_or_null");
    let has = |leaf: &str| calls.iter().any(|(l, _)| l == leaf);
    assert!(has("ll_slice_get_addr_r"), "{calls:?}");
    assert!(has("ll_slice_load_or_r"), "{calls:?}");
}

/// A closure body indexing the slice it captured reads the item through
/// the captured pair's item pointer.
#[test]
fn a_closure_indexes_its_captured_slice_through_the_pair() {
    use majit_translate::model::{CallTarget, OpKind};
    let llbc = load_corpus();
    let fd = llbc
        .iter_local_fns()
        .find(|fd| {
            fd.item_meta
                .name_path_str()
                .ends_with("index_through_a_closure::<Impl>::call")
        })
        .expect("closure body");
    common::with_lowering(llbc, |context| {
        let graph = majit_translate::front::mir::lower_fun_decl(context, fd).expect("lowering");
        let ops: Vec<_> = graph.blocks.iter().flat_map(|b| &b.operations).collect();
        assert!(
            ops.iter().any(|op| matches!(
                &op.kind,
                OpKind::Call { target: CallTarget::FunctionPath { segments, .. }, .. }
                    if segments.last().map(String::as_str) == Some("ll_slice_getitem_fast_r")
            )),
            "{ops:?}"
        );
        assert!(
            !ops.iter()
                .any(|op| matches!(op.kind, OpKind::ArrayRead { .. })),
            "{ops:?}"
        );
    });
}

fn path_skips_impl_segments(segments: &[String]) -> Vec<&str> {
    segments
        .iter()
        .map(String::as_str)
        .filter(|s| !(s.starts_with("<impl ") && s.ends_with('>')))
        .collect()
}

fn path_ends_with_code_flags_method(segments: &[String], leaf: &str) -> bool {
    let segs = path_skips_impl_segments(segments);
    let n = segs.len();
    n >= 2 && segs[n - 2] == "CodeFlags" && segs[n - 1] == leaf
}

fn path_ends_with_internal_bitflags_contains(segments: &[String]) -> bool {
    let segs = path_skips_impl_segments(segments);
    let n = segs.len();
    n >= 2 && segs[n - 2] == "InternalBitFlags" && segs[n - 1] == "contains"
}

fn method_names_code_flags(receiver_root: Option<&str>, resolved_path: Option<&[String]>) -> bool {
    receiver_root.is_some_and(|root| root.ends_with("CodeFlags"))
        || resolved_path.is_some_and(|segs| segs.iter().any(|s| s == "CodeFlags"))
}

/// Interpreter callers of `CodeFlags::{contains,intersects,bitor,bits}`
/// lower to `FunctionPath` calls whose `fun_decl_id` names a translated
/// compiler-core body. `contains` reads the flag word and
/// `InternalBitFlags::contains` does the `bitand`.
#[test]
fn code_flags_methods_call_translated_bodies() {
    use majit_translate::front::mir::lower_fun_decl;
    use majit_translate::model::{CallTarget, OpKind};

    let llbc = load_llbc(INTERPRETER_LLBC);
    let leaves: &[&str] = &["contains", "intersects", "bitor", "bits"];
    let mut contains_fun_decl_id = None;
    for name in [
        "fill_user_function_args",
        "pyre_interpreter::pyframe::code_flags_make_generator",
        "fast2locals",
    ] {
        let graph = lower_named(llbc, name).unwrap_or_else(|e| panic!("lower {name}: {e}"));
        for op in graph
            .blocks
            .iter()
            .flat_map(|block| block.operations.iter())
        {
            let OpKind::Call { target, .. } = &op.kind else {
                continue;
            };
            match target {
                CallTarget::Method {
                    name: method,
                    receiver_root,
                    resolved_path,
                    ..
                } => {
                    if leaves.contains(&method.as_str())
                        && method_names_code_flags(
                            receiver_root.as_deref(),
                            resolved_path.as_ref().map(|path| path.segments.as_slice()),
                        )
                    {
                        panic!("{name}: CodeFlags::{method} lowered as Method, got {target:?}");
                    }
                }
                CallTarget::FunctionPath {
                    segments,
                    fun_decl_id,
                    ..
                } => {
                    let Some(leaf) = leaves
                        .iter()
                        .copied()
                        .find(|leaf| path_ends_with_code_flags_method(segments, leaf))
                    else {
                        continue;
                    };
                    let id = fun_decl_id.as_ref().map(|decl| decl.id).unwrap_or_else(|| {
                        panic!("{name}: CodeFlags::{leaf} FunctionPath has no fun_decl_id, segs={segments:?}")
                    });
                    let fd = llbc.fn_by_id(id).unwrap_or_else(|| {
                        panic!("{name}: CodeFlags::{leaf} fun_decl_id={id} missing")
                    });
                    assert!(
                        fd.has_unstructured_body(),
                        "{name}: CodeFlags::{leaf} FunDecl {} is Opaque",
                        fd.item_meta.name_path_str()
                    );
                    if leaf == "contains" {
                        contains_fun_decl_id = Some(id);
                    }
                }
                _ => {}
            }
        }
        // The `*self` word is an integer, not the address of the flags field.
        let ops: Vec<_> = graph
            .blocks
            .iter()
            .flat_map(|block| block.operations.iter())
            .collect();
        for op in &ops {
            let OpKind::BinOp {
                op: label,
                lhs,
                rhs,
                ..
            } = &op.kind
            else {
                continue;
            };
            if label != "bitand" {
                continue;
            }
            for operand in [lhs, rhs] {
                let producer = ops.iter().find(|p| p.result.as_ref() == Some(operand));
                if let Some(OpKind::FieldRead { ty, field, .. }) = producer.map(|p| &p.kind) {
                    assert!(
                        matches!(ty, majit_translate::model::ValueType::Unsigned)
                            && !field.taken_by_address,
                        "{name}: bitand operand {field:?} reads {ty:?}"
                    );
                }
            }
        }
    }

    let contains_id = contains_fun_decl_id
        .expect("fill_user_function_args must call CodeFlags::contains with a fun_decl_id");
    let contains_fd = llbc
        .iter_fun_decls()
        .find(|fd| {
            fd.def_id == contains_id
                && fd.has_unstructured_body()
                && fd.item_meta.name_path_str().ends_with("::<Impl>::contains")
                && fd
                    .item_meta
                    .name_path_str()
                    .contains("rustpython_compiler_core::bytecode")
        })
        .unwrap_or_else(|| {
            panic!(
                "CodeFlags impl contains FunDecl {contains_id} ({})",
                llbc.fn_by_id(contains_id)
                    .map(|fd| fd.item_meta.name_path())
                    .unwrap_or_else(|| "<missing>".to_string())
            )
        });
    common::with_shared_lowering(llbc, |context| {
        let contains_graph = lower_fun_decl(context, contains_fd)
            .unwrap_or_else(|e| panic!("lower CodeFlags::contains: {e}"));
        let contains_ops: Vec<_> = contains_graph
            .blocks
            .iter()
            .flat_map(|block| block.operations.iter())
            .collect();
        fn graph_has_bitand(ops: &[&majit_translate::model::SpaceOperation]) -> bool {
            ops.iter()
                .any(|op| matches!(&op.kind, OpKind::BinOp { op: label, .. } if label == "bitand"))
        }
        fn assert_no_residual_bits(ops: &[&majit_translate::model::SpaceOperation], who: &str) {
            for op in ops {
                let OpKind::Call {
                    target:
                        CallTarget::FunctionPath {
                            segments,
                            fun_decl_id,
                            ..
                        },
                    ..
                } = &op.kind
                else {
                    continue;
                };
                if path_skips_impl_segments(segments).last() != Some(&"bits") {
                    continue;
                }
                assert!(
                    fun_decl_id.is_some(),
                    "{who} bits call lacks fun_decl_id, segs={segments:?}"
                );
            }
        }
        assert_no_residual_bits(&contains_ops, "CodeFlags::contains");
        if !graph_has_bitand(&contains_ops) {
            assert!(
                contains_ops.iter().any(|op| matches!(
                    &op.kind,
                    OpKind::Call {
                        target: CallTarget::FunctionPath { segments, .. },
                        ..
                    } if path_ends_with_internal_bitflags_contains(segments)
                )),
                "CodeFlags::contains must bitand or call InternalBitFlags::contains, got {}",
                contains_graph.dump()
            );
            let inner_fd = llbc
                .iter_fun_decls()
                .find(|fd| {
                    fd.has_unstructured_body()
                        && fd.def_id != contains_id
                        && fd.item_meta.name_path_str().ends_with("::<Impl>::contains")
                        && fd.item_meta.name_path_str().contains(
                            // Charon `Ident` disambiguator: `_` or `_#N`
                            // (`consteval.rs` `static_key_segment`) so two
                            // `bitflags!` `InternalBitFlags` carriers in
                            // `bytecode` stay distinct.
                            "rustpython_compiler_core::bytecode::_",
                        )
                })
                .expect("InternalBitFlags impl contains");
            let inner_graph = lower_fun_decl(context, inner_fd)
                .unwrap_or_else(|e| panic!("lower InternalBitFlags::contains: {e}"));
            let inner_ops: Vec<_> = inner_graph
                .blocks
                .iter()
                .flat_map(|block| block.operations.iter())
                .collect();
            assert!(
                inner_ops.iter().any(|op| matches!(
                    &op.kind,
                    OpKind::Input { class_root: Some(root), .. }
                        if root.contains("InternalBitFlags")
                )) || inner_ops.iter().any(|op| matches!(
                    &op.kind,
                    OpKind::Input {
                        ty: majit_translate::model::ValueType::Unsigned
                            | majit_translate::model::ValueType::Int,
                        ..
                    }
                )),
                "sibling contains FunDecl must be InternalBitFlags or its IntegerRepr word, got {}",
                inner_graph.dump()
            );
            assert!(
                graph_has_bitand(&inner_ops),
                "InternalBitFlags::contains must contain a bitand, got {}",
                inner_graph.dump()
            );
            assert_no_residual_bits(&inner_ops, "InternalBitFlags::contains");
        }
    });
}

/// `PyFrame.co_flags` is `pyframe.py` `self.getcode().co_flags`. Two
/// lowered shapes are accepted: `self.getcode().flags.bits()` — the
/// `bits()` unwrap of the linked `CodeFlags` word is identity
/// (`is_transparent_scalar_word_identity`), so the graph reads the
/// `flags` field or residualizes a `getcode` call — and a `getcode_w`
/// call followed by a `FieldRead` of `PyCode.co_flags` that is the
/// word (not `taken_by_address`). Neither residualizes a compiler-core
/// `bits` call.
#[test]
fn co_flags_peels_bits_as_the_flag_word() {
    use majit_translate::model::{CallTarget, OpKind};

    let llbc = load_llbc(INTERPRETER_LLBC);
    let graph = lower_named(llbc, "co_flags").unwrap_or_else(|e| panic!("lower co_flags: {e}"));
    for op in graph
        .blocks
        .iter()
        .flat_map(|block| block.operations.iter())
    {
        let OpKind::Call { target, .. } = &op.kind else {
            continue;
        };
        match target {
            CallTarget::FunctionPath { segments, .. }
                if path_ends_with_code_flags_method(segments, "bits") =>
            {
                panic!(
                    "co_flags still calls CodeFlags::bits: {target:?}\n{}",
                    graph.dump()
                );
            }
            CallTarget::Method { name, .. } if name == "bits" => {
                panic!(
                    "co_flags bits lowered as Method: {target:?}\n{}",
                    graph.dump()
                );
            }
            _ => {}
        }
    }
    assert!(
        graph
            .blocks
            .iter()
            .flat_map(|block| block.operations.iter())
            .all(|op| !matches!(op.kind, OpKind::Abort { .. })),
        "co_flags must not abort a CodeFlags borrow, got {}",
        graph.dump()
    );
    let mut saw_flags_word = false;
    let mut saw_co_flags_word = false;
    for op in graph
        .blocks
        .iter()
        .flat_map(|block| block.operations.iter())
    {
        let OpKind::FieldRead { field, .. } = &op.kind else {
            continue;
        };
        if field.name != "flags" && field.name != "co_flags" {
            continue;
        }
        assert!(
            !field.taken_by_address,
            "CodeFlags borrow is the word, got {}",
            graph.dump()
        );
        if field.name == "flags" {
            saw_flags_word = true;
        } else if field
            .owner_root
            .as_deref()
            .is_some_and(|owner| owner.contains("PyCode"))
        {
            saw_co_flags_word = true;
        }
    }
    assert!(
        saw_flags_word
            || saw_co_flags_word
            || graph
                .blocks
                .iter()
                .flat_map(|block| block.operations.iter())
                .any(|op| {
                    matches!(
                        &op.kind,
                        OpKind::Call {
                            target: CallTarget::FunctionPath { segments, .. },
                            ..
                        } if segments.last().map(String::as_str) == Some("getcode")
                    )
                }),
        "co_flags should read getcode/flags or PyCode.co_flags, got {}",
        graph.dump()
    );
}

/// Jitted `FrameBox::new` is `new_malloc_typed` (`floatobject.rs newfloat`):
/// `malloc_typed_young_nonmoving(PyFrame { .. })` with constant `FRAME_TYPE`.
/// `fuse_boxing_alloc` (`jtransform.py rewrite_op_malloc`) turns that into
/// `NewWithVtable` plus one payload store per field; the header rides the
/// vtable.
///
/// Production harvest order is majit-rlib, pyre-object, pyre-interpreter
/// (`lib.rs` `build_semantic_program_via_active_frontend`): `PyObject`
/// lives on the object crate, so an interpreter-only `LowerContext` leaves
/// `resolve_header_plan` with an unregistered header layout.
#[test]
fn frame_box_new_ptr_write_lowers_to_field_stores() {
    use majit_translate::HostStaticAddrs;
    use majit_translate::model::{CallTarget, OpKind};

    const FRAME_TYPE_ADDR: i64 = 0x00C0_FFEE;
    if !std::path::Path::new(RLIB_LLBC).is_file()
        || !std::path::Path::new(OBJECT_LLBC).is_file()
        || !std::path::Path::new(INTERPRETER_LLBC).is_file()
    {
        return;
    }
    let rlib = load_llbc(RLIB_LLBC);
    let object = load_llbc(OBJECT_LLBC);
    let interpreter = load_llbc(INTERPRETER_LLBC);
    let program = build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
        &[rlib, object, interpreter],
        HostStaticAddrs {
            pytypes: &[("pyframe::FRAME_TYPE", FRAME_TYPE_ADDR)],
            ..Default::default()
        },
        &["pyframe"],
        &["new_malloc_typed"],
    )
    .expect("lower FrameBox::new_malloc_typed");
    assert!(
        program
            .struct_field_attrs
            .contains_key("pyobject::PyObject"),
        "PyObject layout must come from the object crate harvest"
    );
    assert!(
        program.struct_field_attrs.contains_key("pyframe::PyFrame"),
        "PyFrame layout must come from the interpreter harvest"
    );
    let function = program
        .functions
        .iter()
        .find(|f| f.name == "new_malloc_typed" && f.module_path.contains("pyframe"))
        .expect("new_malloc_typed graph");
    let graph = function.graph();
    assert!(
        !graph
            .blocks
            .iter()
            .flat_map(|block| &block.operations)
            .any(|op| {
                matches!(
                    &op.kind,
                    OpKind::Call {
                        target: CallTarget::FunctionPath { segments, .. },
                        ..
                    } if segments.iter().map(String::as_str).eq(["core", "ptr", "write"])
                )
            }),
        "new_malloc_typed still has core::ptr::write"
    );
    let mut fused = Vec::new();
    let mut fused_ids = std::collections::HashSet::new();
    let mut residual_mallocs = 0usize;
    for block in &graph.blocks {
        for op in &block.operations {
            match &op.kind {
                OpKind::NewWithVtable { owner, vtable } => {
                    fused.push((owner.clone(), *vtable));
                    if let Some(var) = op.result.as_ref() {
                        fused_ids.insert(var.id());
                    }
                }
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                } if segments.last().is_some_and(|s| s.contains("malloc_typed")) => {
                    residual_mallocs += 1;
                }
                _ => {}
            }
        }
    }
    assert_eq!(
        fused.len(),
        1,
        "one NewWithVtable for the jitted frame malloc, got {fused:?}; residual_mallocs={residual_mallocs}; pyobject_layout={} pyframe_layout={}",
        program
            .struct_field_attrs
            .contains_key("pyobject::PyObject"),
        program.struct_field_attrs.contains_key("pyframe::PyFrame"),
    );
    assert!(
        fused[0].0.ends_with("PyFrame"),
        "NewWithVtable owner is the frame, got {}",
        fused[0].0
    );
    assert_eq!(
        fused[0].1, FRAME_TYPE_ADDR,
        "vtable is the host FRAME_TYPE address"
    );
    assert_eq!(
        residual_mallocs, 0,
        "malloc_typed_young_nonmoving is consumed, not left residual"
    );
    assert!(
        graph
            .blocks
            .iter()
            .flat_map(|block| &block.operations)
            .any(|op| {
                matches!(
                    &op.kind,
                    OpKind::FieldWrite { base, field, .. }
                        if fused_ids.contains(&base.id()) && field.name == "pycode"
                )
            }),
        "the fused malloc must store pycode into the NewWithVtable destination"
    );
    assert!(
        !graph
            .blocks
            .iter()
            .flat_map(|block| &block.operations)
            .any(|op| {
                matches!(
                    &op.kind,
                    OpKind::FieldWrite { field, .. } if field.name == "ob_header"
                )
            }),
        "new_malloc_typed must not store the inlined ob_header as one word"
    );
}

fn op_is_cast_ptr_to_int(op: &majit_translate::model::SpaceOperation) -> bool {
    use majit_translate::model::{CallTarget, OpKind};
    match &op.kind {
        OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            ..
        } => segments.last().map(String::as_str) == Some("cast_ptr_to_int"),
        OpKind::UnaryOp { op, .. } => op == "cast_ptr_to_int",
        _ => false,
    }
}

fn used_variable_ids(
    graph: &majit_translate::model::FunctionGraph,
) -> std::collections::HashSet<u64> {
    use majit_translate::inline::op_variable_refs;
    use majit_translate::model::ExitSwitch;
    let mut used = std::collections::HashSet::new();
    for block in &graph.blocks {
        for op in &block.operations {
            used.extend(op_variable_refs(&op.kind).into_iter().map(|var| var.id()));
        }
        match &block.exitswitch {
            Some(ExitSwitch::Value(var)) => {
                used.insert(var.id());
            }
            Some(ExitSwitch::Fused { args, .. }) => {
                used.extend(args.iter().map(|var| var.id()));
            }
            Some(ExitSwitch::LastException) | None => {}
        }
        for link in &block.exits {
            for arg in &link.args {
                if let Some(var) = arg.as_variable() {
                    used.insert(var.id());
                }
            }
        }
    }
    used
}

/// After rtyping, unused `p as usize` must not remain as `cast_ptr_to_int`.
/// `GcRef` retypes the source pointer; a surviving `CastPtrToInt` forces
/// the virtual `NewWithVtable`. Casts with a user (the raw spill buffer of
/// the allocation out-params) stay.
#[test]
fn frame_box_new_unused_cast_ptr_to_int_dies_after_rtype() {
    use majit_translate::front::mir::lower_fun_decl;
    use majit_translate::{GraphTransformConfig, transform_graph};

    let llbc = load_llbc(INTERPRETER_LLBC);
    let fd = llbc
        .iter_local_fns()
        .find(|fd| {
            fd.item_meta
                .source_text
                .as_deref()
                .is_some_and(|text| text.starts_with("fn new_placed(mut frame: PyFrame"))
        })
        .expect("FrameBox::new_placed");
    common::with_shared_lowering(llbc, |context| {
        let graph = lower_fun_decl(context, fd).expect("lower FrameBox::new_placed");
        let transformed = transform_graph(&graph, &GraphTransformConfig::default());
        let used = used_variable_ids(&transformed.graph);
        let unused: Vec<u64> = transformed
            .graph
            .blocks
            .iter()
            .flat_map(|block| &block.operations)
            .filter(|op| op_is_cast_ptr_to_int(op))
            .filter_map(|op| op.result.as_ref().map(|var| var.id()))
            .filter(|id| !used.contains(id))
            .collect();
        assert!(
            unused.is_empty(),
            "unused rtyped cast_ptr_to_int must die after transform_graph: unused={unused:?} {}",
            transformed.graph.dump()
        );
    });
}

/// `FrameBox` is the GC `PyFrame` word (`baseobjspace.py createframe`
/// returns the malloc'd `W_Root`; `function.py Function.funccall` does
/// `return new_frame.run`). `frame_ptr` returns `self`. `deref_mut`
/// still calls `frame_ptr`. `FrameBox::new`'s GC return is the malloc
/// GCREF: the handle has no `ptr` / `owner_root` field stores.
#[test]
fn frame_box_owner_root_word_roundtrips() {
    use majit_translate::front::mir::{LowerContext, lower_fun_decl};
    use majit_translate::model::{FunctionGraph, LinkArg, OpKind, SpaceOperation};

    let llbc = load_llbc(INTERPRETER_LLBC);
    common::with_shared_lowering(llbc, |context| {
        fn value_id(arg: &LinkArg) -> Option<u64> {
            match arg {
                LinkArg::Value(var) => Some(var.id()),
                LinkArg::Const(_) => None,
            }
        }

        fn op_result(graph: &FunctionGraph, id: u64) -> Option<&SpaceOperation> {
            graph.blocks.iter().find_map(|block| {
                block
                    .operations
                    .iter()
                    .find(|op| op.result.as_ref().is_some_and(|var| var.id() == id))
            })
        }

        fn phi_sources(graph: &FunctionGraph, id: u64) -> Vec<u64> {
            let Some(block) = graph
                .blocks
                .iter()
                .find(|block| block.inputargs.iter().any(|var| var.id() == id))
            else {
                return Vec::new();
            };
            let pos = block
                .inputargs
                .iter()
                .position(|var| var.id() == id)
                .expect("input position");
            graph
                .blocks
                .iter()
                .flat_map(|pred| pred.exits.iter())
                .filter(|link| link.target == block.id)
                .filter_map(|link| link.args.get(pos).and_then(value_id))
                .collect()
        }

        /// `self` reached only by forwarding, `same_as`, and at most one
        /// `__cast_instance_intrinsic` onto `PyFrame`. A FieldRead of
        /// `ptr` / `owner_root` would apply FrameBox offsets to the
        /// PyFrame object.
        fn traces_to_self_word(
            graph: &FunctionGraph,
            id: u64,
            seen: &mut Vec<u64>,
            through_instance: &mut bool,
        ) {
            assert!(!seen.contains(&id), "cycle at v{id}");
            seen.push(id);
            if let Some(op) = op_result(graph, id) {
                match &op.kind {
                    OpKind::Input {
                        name, class_root, ..
                    } if name == "self" && class_root.as_deref() == Some("pyframe::PyFrame") => {}
                    OpKind::UnaryOp { op, operand, .. }
                        if matches!(op.as_str(), "same_as" | "int_copy" | "int_same_as") =>
                    {
                        traces_to_self_word(graph, operand.id(), seen, through_instance)
                    }
                    OpKind::Call {
                        target,
                        args,
                        result_ty,
                    } if call_target_text(target) == "__cast_instance_intrinsic" => {
                        assert!(
                            !*through_instance,
                            "v{id} is a second __cast_instance_intrinsic, result_ty={result_ty:?}"
                        );
                        *through_instance = true;
                        let operand = args.first().and_then(value_id).unwrap_or_else(|| {
                            panic!("__cast_instance_intrinsic has no operand: {args:?}")
                        });
                        traces_to_self_word(graph, operand, seen, through_instance)
                    }
                    other => panic!("v{id} is {other:?}, not the FrameBox self word"),
                }
            } else {
                let srcs = phi_sources(graph, id);
                assert_eq!(srcs.len(), 1, "v{id} is not a forward of self: {srcs:?}");
                traces_to_self_word(graph, srcs[0], seen, through_instance)
            }
        }

        fn owner_is_frame_box(owner: Option<&str>) -> bool {
            owner.is_some_and(|path| {
                path.rsplit_once("::").is_some_and(|(parent, leaf)| {
                    leaf == "FrameBox" && parent.rsplit("::").next() == Some("pyframe")
                })
            })
        }

        fn defining_op(graph: &FunctionGraph, start: u64) -> &SpaceOperation {
            let mut id = start;
            let mut seen = Vec::new();
            loop {
                assert!(!seen.contains(&id), "cycle at v{id}");
                seen.push(id);
                if let Some(op) = op_result(graph, id) {
                    return op;
                }
                let srcs = phi_sources(graph, id);
                assert_eq!(srcs.len(), 1, "v{id} has no single producer: {srcs:?}");
                id = srcs[0];
            }
        }

        fn lower_pyframe(llbc: &Llbc, context: &LowerContext<'_>, source: &str) -> FunctionGraph {
            let fd = llbc
                .iter_local_fns()
                .find(|fd| {
                    fd.item_meta.name_path_str().contains("pyframe")
                        && fun_source_starts_with(fd, source)
                })
                .unwrap_or_else(|| panic!("missing {source}"));
            lower_fun_decl(context, fd).unwrap_or_else(|err| panic!("lower {source}: {err}"))
        }

        fn calls_cast_int_to_ptr(graph: &FunctionGraph) -> bool {
            graph
                .blocks
                .iter()
                .flat_map(|block| &block.operations)
                .any(|op| match &op.kind {
                    OpKind::Call { target, .. } => {
                        call_target_text(target).ends_with("cast_int_to_ptr")
                    }
                    OpKind::UnaryOp { op, .. } => op == "cast_int_to_ptr",
                    _ => false,
                })
        }

        let frame_ptr = lower_pyframe(llbc, context, "fn frame_ptr(&self)");
        let live = reachable_blocks(&frame_ptr);
        let mut returns = 0;
        for block in &frame_ptr.blocks {
            if !live.contains(&block.id) {
                continue;
            }
            for link in &block.exits {
                if link.target != frame_ptr.returnblock {
                    continue;
                }
                let arg = link
                    .args
                    .first()
                    .and_then(value_id)
                    .unwrap_or_else(|| panic!("frame_ptr return link has no value"));
                let mut seen = Vec::new();
                let mut through_instance = false;
                traces_to_self_word(&frame_ptr, arg, &mut seen, &mut through_instance);
                returns += 1;
            }
        }
        assert!(
            returns >= 1,
            "frame_ptr has no live return of the FrameBox word"
        );
        assert!(
            !frame_ptr
                .blocks
                .iter()
                .flat_map(|block| &block.operations)
                .any(|op| matches!(
                    &op.kind,
                    OpKind::FieldRead { field, .. }
                        if field.name == "owner_root"
                            || (field.name == "ptr" && owner_is_frame_box(field.owner_root.as_deref()))
                )),
            "frame_ptr still projects ptr / owner_root off the handle"
        );
        assert!(
            !calls_cast_int_to_ptr(&frame_ptr),
            "frame_ptr still casts the guard word through the integer bank"
        );

        let deref_mut = lower_pyframe(llbc, context, "fn deref_mut(&mut self)");
        let live = reachable_blocks(&deref_mut);
        let mut deref_returns = Vec::new();
        for block in &deref_mut.blocks {
            if !live.contains(&block.id) {
                continue;
            }
            for link in &block.exits {
                if link.target == deref_mut.returnblock {
                    deref_returns.push(
                        link.args
                            .first()
                            .and_then(value_id)
                            .unwrap_or_else(|| panic!("deref_mut return link has no value")),
                    );
                }
            }
        }
        assert_eq!(
            deref_returns.len(),
            1,
            "deref_mut returns: {deref_returns:?}"
        );
        let ret_op = defining_op(&deref_mut, deref_returns[0]);
        // `deref_mut` is an identity accessor of the erased FrameBox word.
        match &ret_op.kind {
            OpKind::Input {
                name, class_root, ..
            } if name == "self" && class_root.as_deref() == Some("pyframe::PyFrame") => {}
            OpKind::UnaryOp { op, .. }
                if matches!(op.as_str(), "same_as" | "int_copy" | "int_same_as") =>
            {
                let mut seen = Vec::new();
                let mut through_instance = false;
                traces_to_self_word(
                    &deref_mut,
                    deref_returns[0],
                    &mut seen,
                    &mut through_instance,
                );
            }
            other => panic!("deref_mut must alias self as the PyFrame instance, got {other:?}"),
        }
        assert!(
            !calls_cast_int_to_ptr(&deref_mut),
            "deref_mut casts the frame pointer through the integer bank"
        );

        let new_graph = lower_pyframe(llbc, context, "fn new_placed(mut frame: PyFrame");
        let handle_news: Vec<&str> = new_graph
            .blocks
            .iter()
            .flat_map(|block| &block.operations)
            .filter_map(|op| match &op.kind {
                OpKind::New { owner, .. } | OpKind::NewWithVtable { owner, .. }
                    if owner_is_frame_box(Some(owner.as_str())) =>
                {
                    Some(owner.as_str())
                }
                _ => None,
            })
            .collect();
        assert!(
            handle_news.is_empty(),
            "FrameBox::new_placed still mallocs the handle: {handle_news:?}"
        );
        let handle_stores: Vec<&str> = new_graph
            .blocks
            .iter()
            .flat_map(|block| &block.operations)
            .filter_map(|op| match &op.kind {
                OpKind::FieldWrite { field, .. }
                    if field.name == "owner_root"
                        || (field.name == "ptr"
                            && owner_is_frame_box(field.owner_root.as_deref())) =>
                {
                    Some(field.name.as_str())
                }
                _ => None,
            })
            .collect();
        assert!(
            handle_stores.is_empty(),
            "FrameBox::new_placed still stores ptr / owner_root on the handle: {handle_stores:?}"
        );
        let live = reachable_blocks(&new_graph);
        let mut gc_returns = 0;
        for block in &new_graph.blocks {
            if !live.contains(&block.id) {
                continue;
            }
            for link in &block.exits {
                if link.target != new_graph.returnblock {
                    continue;
                }
                match link.args.first() {
                    Some(LinkArg::Value(_)) => gc_returns += 1,
                    Some(LinkArg::Const(_)) => {}
                    None => panic!("FrameBox::new return link has no value"),
                }
            }
        }
        assert!(
            gc_returns >= 1,
            "FrameBox::new_placed GC arm must return the malloc GCREF"
        );
    });
}

/// `function_get_qualname_obj` force receiver is the CAST of the
/// reloaded `PyObjectRef` onto `Function` (`rclass.py`
/// `getinstancerepr(classdef)`). `Transformer::hook_setfield` mints
/// the force ahead of the `FieldWrite` to the quasi-immutable
/// `w_qualname` field, so that store's base is the force's receiver.
/// The CAST dest carries that root.
#[test]
fn function_get_qualname_obj_force_receiver_is_function_cast() {
    use majit_translate::model::{CallTarget, LinkArg, OpKind, ValueType};

    let llbc = load_llbc(INTERPRETER_LLBC);
    let graph = lower_named(llbc, "function_get_qualname_obj").expect("lower");

    fn defining_op(
        graph: &majit_translate::model::FunctionGraph,
        id: u64,
    ) -> Option<&majit_translate::model::SpaceOperation> {
        graph.blocks.iter().find_map(|block| {
            block
                .operations
                .iter()
                .find(|op| op.result.as_ref().is_some_and(|var| var.id() == id))
        })
    }

    fn call_leaf(target: &CallTarget) -> String {
        match target {
            CallTarget::FunctionPath { segments, .. } => {
                segments.last().cloned().unwrap_or_default()
            }
            CallTarget::Method { name, .. } => name.clone(),
            other => format!("{other:?}"),
        }
    }

    let mut dump = Vec::new();
    for block in &graph.blocks {
        for op in &block.operations {
            match &op.kind {
                OpKind::Input {
                    name,
                    ty,
                    class_root,
                    ..
                } => dump.push(format!("Input {name} ty={ty:?} class_root={class_root:?}")),
                OpKind::Call {
                    target,
                    result_ty,
                    args,
                } => {
                    let leaf = call_leaf(target);
                    if matches!(
                        leaf.as_str(),
                        "shadow_stack_get"
                            | "pin_root"
                            | "jit_force_quasi_immutable"
                            | "__cast_instance_intrinsic"
                    ) || majit_translate::model::cast_instance_root(&op.kind).is_some()
                    {
                        dump.push(format!(
                            "Call {leaf} result_ty={result_ty:?} root={:?} args={args:?} dest={:?}",
                            majit_translate::model::cast_instance_root(&op.kind),
                            op.result.as_ref().map(|v| v.id())
                        ));
                    }
                }
                OpKind::FieldWrite {
                    base,
                    field,
                    value,
                    ty,
                } => {
                    let value = match value {
                        LinkArg::Value(var) => format!("v{}", var.id()),
                        LinkArg::Const(c) => format!("const({c:?})"),
                    };
                    dump.push(format!(
                        "FieldWrite {}.{} owner={:?} base=v{} value={value} ty={ty:?}",
                        field.owner_root.as_deref().unwrap_or("<?>"),
                        field.name,
                        field.owner_root,
                        base.id()
                    ));
                }
                OpKind::InteriorFieldWrite { field, base, .. } => dump.push(format!(
                    "InteriorFieldWrite {}.{} owner={:?} base=v{}",
                    field.owner_root.as_deref().unwrap_or("<?>"),
                    field.name,
                    field.owner_root,
                    base.id()
                )),
                _ => {}
            }
        }
    }

    let store = graph.blocks.iter().find_map(|block| {
        block.operations.iter().find(|op| {
            matches!(
                &op.kind,
                OpKind::FieldWrite { field, .. }
                    if field.name == "w_qualname"
                        && field.owner_root.as_deref() == Some("function::Function")
            )
        })
    });
    let store = store.unwrap_or_else(|| panic!("no w_qualname FieldWrite: {dump:?}"));
    let OpKind::FieldWrite { base, .. } = &store.kind else {
        panic!("store is not a FieldWrite: {dump:?}");
    };
    let recv = base.id();
    let producer = defining_op(&graph, recv)
        .unwrap_or_else(|| panic!("store base v{recv} has no defining op: {dump:?}"));
    let root = majit_translate::model::cast_instance_root(&producer.kind);
    assert_eq!(
        root,
        Some("function::Function"),
        "store base must be CAST onto Function; producer={:?} dump={dump:?}",
        producer.kind
    );
    match &producer.kind {
        OpKind::Call {
            result_ty: ValueType::Ref(Some(name)),
            ..
        } => assert!(
            name == "Function" || name == "function::Function",
            "CAST dest result_ty is the intern leaf or the layout owner, got {name}"
        ),
        other => panic!("CAST dest result_ty must be a named Ref, got {other:?}"),
    }
}

/// `FrameBox` on the fib path roots the frame with `OwnerRootGuard`. The
/// lowered graph keeps the reference and does not call the guard.
#[test]
fn frame_box_owner_root_guard_lowers_without_guard_calls() {
    use majit_translate::front::mir::lower_fun_decl;
    use majit_translate::model::OpKind;

    let llbc = load_llbc(INTERPRETER_LLBC);
    let sources = [
        "fn new_placed(mut frame: PyFrame",
        "fn frame_ptr(&self)",
        "pub fn is_gc_owned(&self)",
        "pub fn into_raw(mut self)",
        "pub unsafe fn from_raw(ptr: *mut PyFrame)",
    ];
    common::with_shared_lowering(llbc, |context| {
        for source in sources {
            let fd = llbc
                .iter_local_fns()
                .find(|fd| {
                    fd.item_meta.name_path_str().contains("pyframe")
                        && fun_source_starts_with(fd, source)
                })
                .unwrap_or_else(|| panic!("missing {source}"));
            let graph = lower_fun_decl(context, fd)
                .unwrap_or_else(|err| panic!("lower {}: {err}", fd.item_meta.name_path_str()));
            let calls: Vec<String> = graph
                .blocks
                .iter()
                .flat_map(|block| &block.operations)
                .filter_map(|op| match &op.kind {
                    OpKind::Call { target, .. } => Some(call_target_text(target)),
                    _ => None,
                })
                .collect();
            assert!(
                !calls.iter().any(|call| call_names_owner_root_guard(call)),
                "{source} still calls the guard: {calls:?}"
            );
            assert!(
                !calls.iter().any(|call| {
                    call.ends_with("::take")
                        || call.ends_with("::drop")
                        || call.contains("DropGlue")
                }),
                "{source} still calls take/drop of the guard: {calls:?}"
            );
        }
    });
}

/// `from_type_and_value` does `unwrap_or(PyErrorKind::RuntimeError)`.
/// `PyErrorKind` is a fieldless enum (Int). Recasting the tag onto the
/// enum class (`rclass.py` `cast_instance`) is the non-pointer operand
/// the annotator rejects, and dual-gate Skip then hydrates a Ref first
/// arg for residual `make_pyerror` (FUNC.ARGS Int).
#[test]
fn from_type_and_value_does_not_cast_fieldless_kind() {
    let llbc = load_llbc(INTERPRETER_LLBC);
    let graph = lower_named(llbc, "from_type_and_value")
        .unwrap_or_else(|e| panic!("lower from_type_and_value: {e}"));
    let kind_casts: Vec<&str> = graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter_map(|op| majit_translate::model::cast_instance_root(&op.kind))
        .filter(|root| *root == "PyErrorKind")
        .collect();
    assert!(
        kind_casts.is_empty(),
        "PyErrorKind is a fieldless enum; must not __cast_instance_intrinsic the tag; roots={kind_casts:?}"
    );
}

/// Graphs that pass a guard-containing pointer to a residual callee are
/// declined. The interpreter corpus has none. `pyre-jit` used to resume a
/// native `FailArgSource` (it holds the guard) through residual `llmodel`
/// methods; `blackhole.py` `resume_in_blackhole` / `compile.py` `handle_fail`
/// drop the deadframe root after the last TAGBOX read, before `bh.run()`,
/// so those graphs no longer escape either.
#[test]
#[cfg_attr(
    debug_assertions,
    ignore = "release-only census over whole artefacts; run with `cargo test --release -p majit-translate --test test_mir_frontend`"
)]
fn owner_root_guard_pointer_does_not_reach_a_residual_callee() {
    use majit_translate::front::mir::{
        residual_frame_anchor_escapes, residual_owner_root_guard_escapes,
    };

    for (artefact, path) in [
        ("pyre-interpreter.ullbc", INTERPRETER_LLBC),
        ("pyre-object.ullbc", OBJECT_LLBC),
        ("majit-rlib.ullbc", RLIB_LLBC),
        ("pyre-jit.ullbc", JIT_LLBC),
    ] {
        let llbc = load_llbc(path);
        let mut escapes = residual_owner_root_guard_escapes(llbc);
        escapes.sort();
        escapes.dedup();
        assert!(
            escapes.is_empty(),
            "{artefact} residual OwnerRootGuard pointer escapes: {escapes:?}"
        );
        let mut anchor_escapes = residual_frame_anchor_escapes(llbc);
        anchor_escapes.sort();
        anchor_escapes.dedup();
        assert!(
            anchor_escapes.is_empty(),
            "{artefact} residual FrameAnchor pointer escapes: {anchor_escapes:?}"
        );
    }
}

fn call_target_text(target: &majit_translate::model::CallTarget) -> String {
    use majit_translate::model::CallTarget;
    match target {
        CallTarget::FunctionPath { segments, .. } => segments.join("::"),
        CallTarget::Method {
            name,
            receiver_root,
            resolved_path,
            ..
        } => {
            let mut text = receiver_root.clone().unwrap_or_default();
            if let Some(path) = resolved_path {
                text = path.segments.join("::");
            }
            if text.is_empty() {
                name.clone()
            } else {
                format!("{text}::{name}")
            }
        }
        other => format!("{other:?}"),
    }
}

fn call_names_owner_root_guard(call: &str) -> bool {
    call.contains("OwnerRootGuard")
        || call.contains("shadow_stack::<Impl>::new")
        || call.contains("shadow_stack::<Impl>::get")
        || call.contains("shadow_stack::<Impl>::set")
        || call.contains("shadow_stack::<Impl>::drop")
}

fn call_names_rbigint_gc_root(call: &str) -> bool {
    call.contains("RBigIntGcRoot")
        || call.contains("rbigint::gc::<Impl>::new")
        || call.contains("rbigint::gc::<Impl>::set")
        || call.contains("rbigint::gc::<Impl>::normalize")
        || call.contains("rbigint::gc::<Impl>::drop")
}

fn rbigint_gc_root_graph_calls(graph: &majit_translate::model::FunctionGraph) -> Vec<String> {
    use majit_translate::model::OpKind;
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter_map(|op| match &op.kind {
            OpKind::Call { target, .. } => Some(call_target_text(target)),
            _ => None,
        })
        .collect()
}

/// `live_rbigint` clones `&RBigInt` and passes the clone to
/// `RBigIntGcRoot::new`. The handle is that clone.
#[test]
fn rbigint_gc_root_new_is_the_value() {
    use majit_translate::front::mir::lower_fun_decl;

    let llbc = load_llbc(RLIB_LLBC);
    let fd = llbc
        .iter_local_fns()
        .find(|fd| fd.item_meta.name_path_str() == "majit_rlib::rbigint::gc::live_rbigint")
        .expect("live_rbigint in majit-rlib LLBC");
    common::with_shared_lowering(llbc, |context| {
        let graph = lower_fun_decl(context, fd).expect("lower live_rbigint");
        let calls = rbigint_gc_root_graph_calls(&graph);
        assert!(
            !calls.iter().any(|call| call_names_rbigint_gc_root(call)),
            "live_rbigint still calls the handle: {calls:?}"
        );
    });
}

/// `_help_mult` derefs rooted handles to call `RBigInt` methods. The
/// lowered graph keeps the `RBigInt` and does not call `Deref`.
#[test]
fn rbigint_gc_root_deref_is_the_value() {
    use majit_translate::front::mir::lower_fun_decl;

    let llbc = load_llbc(RLIB_LLBC);
    let fd = llbc
        .iter_local_fns()
        .find(|fd| fd.item_meta.name_path_str() == "majit_rlib::rbigint::_help_mult")
        .expect("_help_mult in majit-rlib LLBC");
    common::with_shared_lowering(llbc, |context| {
        let graph = lower_fun_decl(context, fd).expect("lower _help_mult");
        let calls = rbigint_gc_root_graph_calls(&graph);
        assert!(
            !calls.iter().any(|call| call_names_rbigint_gc_root(call)
                || ((call.contains("::deref") || call.contains("::deref_mut"))
                    && call.contains("RBigIntGcRoot"))),
            "_help_mult still calls Deref or the handle: {calls:?}"
        );
    });
}

/// `_help_mult` drops the rooted handles it creates. Drop of the handle
/// is nothing.
#[test]
fn rbigint_gc_root_drop_is_nothing() {
    use majit_translate::front::mir::lower_fun_decl;

    let llbc = load_llbc(RLIB_LLBC);
    let fd = llbc
        .iter_local_fns()
        .find(|fd| fd.item_meta.name_path_str() == "majit_rlib::rbigint::_help_mult")
        .expect("_help_mult in majit-rlib LLBC");
    common::with_shared_lowering(llbc, |context| {
        let graph = lower_fun_decl(context, fd).expect("lower _help_mult");
        let calls = rbigint_gc_root_graph_calls(&graph);
        assert!(
            !calls.iter().any(|call| {
                call_names_rbigint_gc_root(call)
                    || ((call.ends_with("::drop")
                        || call.contains("DropGlue")
                        || call.contains("drop_in_place"))
                        && call.contains("RBigIntGcRoot"))
            }),
            "_help_mult still drops the handle: {calls:?}"
        );
    });
}

fn class_root_probe_span() -> serde_json::Value {
    serde_json::json!({
        "data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}
    })
}

fn class_root_probe_meta(path: &[&str]) -> serde_json::Value {
    serde_json::json!({
        "name": path.iter().map(|seg| serde_json::json!({"Ident": [seg, 0]})).collect::<Vec<_>>(),
        "span": class_root_probe_span(),
        "source_text": null,
        "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
        "is_local": true
    })
}

fn class_root_probe_place(id: u64, ty: &serde_json::Value) -> serde_json::Value {
    serde_json::json!({"kind": {"Local": id}, "ty": ty})
}

fn class_root_probe_local(
    index: u64,
    name: Option<&str>,
    ty: &serde_json::Value,
) -> serde_json::Value {
    serde_json::json!({
        "index": index,
        "name": name,
        "span": class_root_probe_span(),
        "ty": ty
    })
}

/// `PY_NULL` copies of `*mut PyObject` must keep the W_Root class boundary.
#[test]
fn py_null_global_narrows_to_w_root_class() {
    use majit_translate::model::{CallTarget, OpKind};

    let span = class_root_probe_span();
    let empty_g = serde_json::json!({
        "regions": [], "types": [], "const_generics": [], "trait_refs": []
    });
    let w_root_adt = serde_json::json!({"Adt": {"id": 0, "generics": empty_g}});
    let w_root_ptr = serde_json::json!({"RawPtr": [w_root_adt.clone(), "Mut"]});
    let w_root = serde_json::json!({
        "def_id": 0,
        "item_meta": class_root_probe_meta(&["pyre_object", "pyobject", "PyObject"]),
        "kind": {"Struct": [
            {"name": "ob_type", "ty": w_root_ptr, "attr_info": null},
            {"name": "w_class", "ty": w_root_ptr, "attr_info": null}
        ]}
    });
    let py_null = serde_json::json!({
        "def_id": 0,
        "item_meta": class_root_probe_meta(&["pyre_object", "pyobject", "PY_NULL"]),
        "global_kind": "Static",
        "ty": w_root_ptr
    });
    let load_null = serde_json::json!({
        "def_id": 0,
        "item_meta": class_root_probe_meta(&["fixture", "load_null"]),
        "signature": {"is_unsafe": false, "inputs": [], "output": w_root_ptr},
        "body": {"Unstructured": {
            "span": span,
            "locals": {"arg_count": 0, "locals": [
                class_root_probe_local(0, None, &w_root_ptr)
            ]},
            "body": [{
                "statements": [{
                    "span": span,
                    "kind": {"Assign": [
                        class_root_probe_place(0, &w_root_ptr),
                        {"Use": [{"Read": {
                            "kind": {"Global": {"generics": empty_g, "id": 0}},
                            "ty": w_root_ptr
                        }}, "No"]}
                    ]}
                }],
                "kind": "Regular",
                "terminator": {"span": span, "kind": "Return"}
            }]
        }}
    });
    let file = serde_json::json!({
        "charon_version": "0.1.201",
        "has_errors": false,
        "translated": {
            "crate_name": "fixture",
            "type_decls": [w_root],
            "fun_decls": [load_null],
            "global_decls": [py_null],
            "trait_decls": [],
            "trait_impls": []
        }
    });
    let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("PY_NULL fixture parses");
    let graph = lower_function(&llbc, "load_null").expect("load_null lowers");
    let has_nullable_instance = graph.blocks.iter().any(|block| {
        block.operations.windows(2).any(|ops| {
            matches!(
                &ops[0].kind,
                OpKind::Call { target, .. }
                    if matches!(target, CallTarget::FunctionPath { segments, .. }
                        if segments.as_slice() == ["core", "ptr", "null_mut"])
            ) && majit_translate::model::cast_instance_root(&ops[1].kind)
                == Some("pyobject::PyObject")
        })
    });
    assert!(
        has_nullable_instance,
        "PY_NULL must lower as null_mut plus a pyobject::PyObject narrow; graph={}",
        graph.dump()
    );
}

/// `&ObjectKey` field reads project `__pos_0` without a class-root recast.
///
/// `ObjectKey` is `repr(transparent)` over `PyObjectRef` (`rordereddict.py
/// get_ll_dict` DICTKEY = OBJECTPTR). The digest lives in `Entry.f_hash`
/// (`ll_hash_from_cache`), not on the key.
#[test]
fn object_key_pos0_is_field_read_without_class_narrow() {
    use majit_translate::model::OpKind;

    let span = class_root_probe_span();
    let empty_g = serde_json::json!({
        "regions": [], "types": [], "const_generics": [], "trait_refs": []
    });
    let ptr_ty = serde_json::json!({"RawPtr": [
        {"Scalar": {"Integer": {"Unsigned": "U8"}}},
        "Mut"
    ]});
    let key_adt = serde_json::json!({"Adt": {"id": 0, "generics": empty_g}});
    let key_ref = serde_json::json!({"Ref": ["Erased", key_adt.clone(), "Shared"]});
    let object_key = serde_json::json!({
        "def_id": 0,
        "item_meta": class_root_probe_meta(&["pyre_object", "dictmultiobject", "ObjectKey"]),
        "kind": {"Struct": [
            {"name": "__pos_0", "ty": ptr_ty, "attr_info": null}
        ]}
    });
    let pos0_place = serde_json::json!({
        "kind": {"Projection": [
            {
                "kind": {"Projection": [
                    class_root_probe_place(1, &key_ref),
                    "Deref"
                ]},
                "ty": key_adt
            },
            {"Field": [null, 0]}
        ]},
        "ty": ptr_ty
    });
    let read_pos0 = serde_json::json!({
        "def_id": 0,
        "item_meta": class_root_probe_meta(&["fixture", "read_pos0"]),
        "signature": {"is_unsafe": false, "inputs": [key_ref], "output": ptr_ty},
        "body": {"Unstructured": {
            "span": span,
            "locals": {"arg_count": 1, "locals": [
                class_root_probe_local(0, None, &ptr_ty),
                class_root_probe_local(1, Some("k"), &key_ref)
            ]},
            "body": [{
                "statements": [{
                    "span": span,
                    "kind": {"Assign": [
                        class_root_probe_place(0, &ptr_ty),
                        {"Use": [{"Read": pos0_place}, "No"]}
                    ]}
                }],
                "kind": "Regular",
                "terminator": {"span": span, "kind": "Return"}
            }]
        }}
    });
    let file = serde_json::json!({
        "charon_version": "0.1.201",
        "has_errors": false,
        "translated": {
            "crate_name": "fixture",
            "type_decls": [object_key],
            "fun_decls": [read_pos0],
            "global_decls": [],
            "trait_decls": [],
            "trait_impls": []
        }
    });
    let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("ObjectKey fixture parses");
    let graph = lower_function(&llbc, "read_pos0").expect("read_pos0 lowers");
    let has_object_key_cast = graph.blocks.iter().any(|block| {
        block.operations.iter().any(|op| {
            majit_translate::model::cast_instance_root(&op.kind)
                == Some("dictmultiobject::ObjectKey")
        })
    });
    assert!(
        !has_object_key_cast,
        "ObjectKey must not recast onto dictmultiobject::ObjectKey; graph={}",
        graph.dump()
    );
    let has_pos0 = graph.blocks.iter().any(|block| {
        block.operations.iter().any(|op| {
            matches!(
                &op.kind,
                OpKind::FieldRead { field, .. } if field.name == "__pos_0"
            )
        })
    });
    assert!(
        has_pos0,
        "ObjectKey.__pos_0 must remain a field read; graph={}",
        graph.dump()
    );
}

/// The `_flat_pycall` frame comes from `deref_mut`'s lowered body, not a `__cast_pointer` of the `FrameBox` onto `PyFrame`.
#[test]
fn flat_pycall_frame_comes_from_deref_mut() {
    use majit_translate::front::mir::lower_fun_decl;
    use majit_translate::model::{CallTarget, FunctionGraph, LinkArg, OpKind, SpaceOperation};
    use std::collections::HashSet;

    let llbc = load_llbc(INTERPRETER_LLBC);
    let graph = with_shared_lowering(llbc, |context| {
        let fd = llbc
            .iter_local_fns()
            .find(|fd| fd.item_meta.name_path() == "pyre_interpreter::function::_flat_pycall")
            .unwrap_or_else(|| {
                let hits: Vec<_> = llbc
                    .iter_local_fns()
                    .filter(|fd| fd.item_meta.name_path().contains("_flat_pycall"))
                    .map(|fd| fd.item_meta.name_path())
                    .collect();
                panic!("missing pyre_interpreter::function::_flat_pycall, hits: {hits:?}");
            });
        lower_fun_decl(context, fd).unwrap_or_else(|err| panic!("lower _flat_pycall: {err}"))
    });
    let live = reachable_blocks(&graph);

    fn value_id(arg: &LinkArg) -> Option<u64> {
        match arg {
            LinkArg::Value(var) => Some(var.id()),
            LinkArg::Const(_) => None,
        }
    }

    fn call_leaf(target: &CallTarget) -> &str {
        match target {
            CallTarget::Method { name, .. } => name,
            CallTarget::FunctionPath { segments, .. } => {
                segments.last().map(String::as_str).unwrap_or("")
            }
            _ => "",
        }
    }

    fn op_result<'a>(graph: &'a FunctionGraph, id: u64) -> Option<&'a SpaceOperation> {
        graph.blocks.iter().find_map(|block| {
            block
                .operations
                .iter()
                .find(|op| op.result.as_ref().is_some_and(|var| var.id() == id))
        })
    }

    fn phi_sources(
        graph: &FunctionGraph,
        id: u64,
        live: &HashSet<majit_translate::model::BlockId>,
    ) -> Vec<u64> {
        let Some(block) = graph
            .blocks
            .iter()
            .find(|block| block.inputargs.iter().any(|var| var.id() == id))
        else {
            return Vec::new();
        };
        let pos = block
            .inputargs
            .iter()
            .position(|var| var.id() == id)
            .expect("input position");
        graph
            .blocks
            .iter()
            .filter(|pred| live.contains(&pred.id))
            .flat_map(|pred| pred.exits.iter())
            .filter(|link| link.target == block.id)
            .filter_map(|link| link.args.get(pos).and_then(value_id))
            .collect()
    }

    fn is_frame_box_new(llbc: &Llbc, kind: &OpKind) -> bool {
        let OpKind::Call { target, .. } = kind else {
            return false;
        };
        let Some(id) = target.fun_decl_id() else {
            return false;
        };
        llbc.fn_by_id(id).is_some_and(|fd| {
            fd.item_meta
                .source_text
                .as_deref()
                .is_some_and(|text| text.starts_with("pub fn new(frame: PyFrame)"))
        })
    }

    fn receiver_id(kind: &OpKind) -> Option<u64> {
        let OpKind::Call { args, .. } = kind else {
            return None;
        };
        args.first().and_then(value_id)
    }

    let mut frame_boxes = HashSet::new();
    for block in &graph.blocks {
        if !live.contains(&block.id) {
            continue;
        }
        for op in &block.operations {
            if is_frame_box_new(&llbc, &op.kind)
                && let Some(var) = &op.result
            {
                frame_boxes.insert(var.id());
            }
        }
    }
    assert!(
        !frame_boxes.is_empty(),
        "no FrameBox::new result in _flat_pycall"
    );
    // A loop-carried block argument is the same handle when every source
    // reaches `FrameBox::new` and none reaches a different value. A source
    // that only cycles counts once some other source is grounded.
    fn frame_box_verdict(
        graph: &FunctionGraph,
        id: u64,
        live: &HashSet<majit_translate::model::BlockId>,
        known: &HashSet<u64>,
        stack: &mut HashSet<u64>,
    ) -> u8 {
        if known.contains(&id) {
            return 2;
        }
        if !stack.insert(id) {
            return 1;
        }
        let verdict = if let Some(op) = op_result(graph, id) {
            match &op.kind {
                OpKind::UnaryOp { op, operand, .. } if op == "same_as" => {
                    frame_box_verdict(graph, operand.id(), live, known, stack)
                }
                OpKind::Call { .. }
                    if majit_translate::model::cast_instance_root(&op.kind).is_some() =>
                {
                    receiver_id(&op.kind)
                        .map(|id| frame_box_verdict(graph, id, live, known, stack))
                        .unwrap_or(0)
                }
                _ => 0,
            }
        } else {
            let srcs = phi_sources(graph, id, live);
            if srcs.is_empty() {
                0
            } else {
                let mut any_yes = false;
                let mut any_no = false;
                for src in srcs {
                    match frame_box_verdict(graph, src, live, known, stack) {
                        2 => any_yes = true,
                        0 => any_no = true,
                        _ => {}
                    }
                }
                if any_no {
                    0
                } else if any_yes {
                    2
                } else {
                    1
                }
            }
        };
        stack.remove(&id);
        verdict
    }
    let mut candidates = Vec::new();
    for block in &graph.blocks {
        if !live.contains(&block.id) {
            continue;
        }
        candidates.extend(block.inputargs.iter().map(|var| var.id()));
        for op in &block.operations {
            let OpKind::UnaryOp { op: name, .. } = &op.kind else {
                continue;
            };
            if name == "same_as"
                && let Some(var) = &op.result
            {
                candidates.push(var.id());
            }
        }
    }
    loop {
        let before = frame_boxes.len();
        for id in &candidates {
            if frame_boxes.contains(id) {
                continue;
            }
            let mut stack = HashSet::new();
            if frame_box_verdict(&graph, *id, &live, &frame_boxes, &mut stack) == 2 {
                frame_boxes.insert(*id);
            }
        }
        if frame_boxes.len() == before {
            break;
        }
    }

    fn is_frame_box_pyframe_cast(kind: &OpKind, frame_boxes: &HashSet<u64>) -> bool {
        majit_translate::model::cast_pointer_root(kind) == Some("PyFrame")
            && receiver_id(kind).is_some_and(|id| frame_boxes.contains(&id))
    }

    let mut cast_ops = Vec::new();
    for block in &graph.blocks {
        if !live.contains(&block.id) {
            continue;
        }
        for op in &block.operations {
            if is_frame_box_pyframe_cast(&op.kind, &frame_boxes) {
                cast_ops.push(format!("{:?}", op.kind));
            }
        }
    }
    assert!(
        cast_ops.is_empty(),
        "__cast_pointer(PyFrame) of the FrameBox value: {cast_ops:?}"
    );

    fn forward_id(kind: &OpKind) -> Option<u64> {
        match kind {
            OpKind::UnaryOp { op, operand, .. } if op == "same_as" => Some(operand.id()),
            OpKind::Call { .. } if majit_translate::model::cast_instance_root(kind).is_some() => {
                receiver_id(kind)
            }
            _ => None,
        }
    }

    /// 0 = no, 1 = cycle, 2 = yes. A loop-carried join of the inlined
    /// `frame_ptr` body is yes when some source is grounded and none is a
    /// different value (`frame_box_verdict`).
    fn from_deref_mut_or_body(
        graph: &FunctionGraph,
        id: u64,
        frame_boxes: &HashSet<u64>,
        live: &HashSet<majit_translate::model::BlockId>,
        seen: &mut HashSet<u64>,
    ) -> u8 {
        if frame_boxes.contains(&id) {
            return 0;
        }
        if !seen.insert(id) {
            return 1;
        }
        let verdict = if let Some(op) = op_result(graph, id) {
            if is_frame_box_pyframe_cast(&op.kind, frame_boxes) {
                0
            } else if let OpKind::Call { target, .. } = &op.kind
                && matches!(call_leaf(target), "deref_mut" | "frame_ptr")
                && (target
                    .receiver_root()
                    .is_some_and(|root| root.ends_with("FrameBox"))
                    || receiver_id(&op.kind).is_some_and(|recv| frame_boxes.contains(&recv)))
            {
                2
            } else if let OpKind::FieldRead { field, base, .. } = &op.kind
                && matches!(field.name.as_str(), "owner_root" | "ptr")
                && frame_boxes.contains(&base.id())
            {
                2
            } else if let OpKind::FieldRead {
                field, base, ty, ..
            } = &op.kind
                && field.name == "__pos_0"
                && matches!(ty, majit_translate::model::ValueType::Ref(Some(root)) if root == "pyframe::PyFrame")
                && field
                    .owner_root
                    .as_deref()
                    .is_some_and(|root| root.ends_with("Result<FrameBox,PyError>::Ok"))
                && frame_box_verdict(graph, base.id(), live, frame_boxes, &mut HashSet::new()) == 2
            {
                // `FrameBox::new` is fallible. Its Ok payload is already the
                // GC PyFrame word, so the erased `deref_mut` body is identity
                // (`ObjSpace.createframe` / `Function._flat_pycall`). The
                // Result wrapper itself is still rejected above.
                2
            } else if let OpKind::FieldRead { base, .. } = &op.kind {
                from_deref_mut_or_body(graph, base.id(), frame_boxes, live, seen)
            } else if let OpKind::Call { target, .. } = &op.kind
                && matches!(
                    call_leaf(target),
                    "get" | "unwrap" | "unwrap_unchecked" | "expect" | "as_ref" | "as_mut"
                )
                && let Some(recv) = receiver_id(&op.kind)
            {
                from_deref_mut_or_body(graph, recv, frame_boxes, live, seen)
            } else if let Some(next) = forward_id(&op.kind) {
                from_deref_mut_or_body(graph, next, frame_boxes, live, seen)
            } else {
                0
            }
        } else {
            let srcs = phi_sources(graph, id, live);
            if srcs.is_empty() {
                0
            } else {
                let mut any_yes = false;
                let mut any_no = false;
                for src in srcs {
                    match from_deref_mut_or_body(graph, src, frame_boxes, live, seen) {
                        2 => any_yes = true,
                        0 => any_no = true,
                        _ => {}
                    }
                }
                if any_no {
                    0
                } else if any_yes {
                    2
                } else {
                    1
                }
            }
        };
        seen.remove(&id);
        verdict
    }

    let mut eval_args = Vec::new();
    for block in &graph.blocks {
        if !live.contains(&block.id) {
            continue;
        }
        for op in &block.operations {
            let OpKind::Call { target, args, .. } = &op.kind else {
                continue;
            };
            if call_leaf(target) != "run" {
                continue;
            }
            let arg = args
                .first()
                .and_then(value_id)
                .unwrap_or_else(|| panic!("run has no value argument"));
            eval_args.push(arg);
        }
    }
    assert!(!eval_args.is_empty(), "no run call in _flat_pycall");
    for arg in eval_args {
        let mut seen = HashSet::new();
        let producer = op_result(&graph, arg).map(|op| format!("{:?}", op.kind));
        let srcs = phi_sources(&graph, arg, &live);
        let src_dump: Vec<_> = srcs
            .iter()
            .map(|src| {
                (
                    *src,
                    op_result(&graph, *src).map(|op| format!("{:?}", op.kind)),
                )
            })
            .collect();
        assert_eq!(
            from_deref_mut_or_body(&graph, arg, &frame_boxes, &live, &mut seen),
            2,
            "run argument v{arg} is not the deref_mut result or its lowered body; producer={producer:?} phi={src_dump:?}"
        );
    }
}

fn last_ident<'a>(fd: &'a FunDecl) -> Option<(&'a str, u64)> {
    fd.item_meta
        .template_name()
        .rev()
        .find_map(|seg| match seg {
            NameSeg::Ident {
                ident: (name, disambiguator),
            } => Some((name.as_str(), *disambiguator)),
            _ => None,
        })
}

fn ident_disambiguator(fd: &FunDecl, name: &str) -> Option<u64> {
    fd.item_meta.template_name().find_map(|seg| match seg {
        NameSeg::Ident {
            ident: (ident, disambiguator),
        } if ident == name => Some(*disambiguator),
        _ => None,
    })
}

fn name_path_contains(fd: &FunDecl, needle: &str) -> bool {
    fd.item_meta.name_path().contains(needle)
}

fn assert_unique_call_paths(llbc: &Llbc, members: &[&FunDecl], label: &str) {
    assert!(
        members.len() >= 2,
        "{label}: expected a colliding group, got {}",
        members.len()
    );
    let mut by_path: std::collections::HashMap<Vec<String>, Vec<u64>> =
        std::collections::HashMap::new();
    let mut by_scope: std::collections::HashMap<String, Vec<u64>> =
        std::collections::HashMap::new();
    for fd in members {
        let path = registered_path_for_fun_decl(llbc, fd).segments;
        by_path.entry(path).or_default().push(fd.def_id);
        by_scope
            .entry(scope_owner_identity(llbc, fd))
            .or_default()
            .push(fd.def_id);
    }
    let path_collisions: Vec<_> = by_path.iter().filter(|(_, ids)| ids.len() > 1).collect();
    assert!(
        path_collisions.is_empty(),
        "{label}: CallPath still shared by distinct FunDecls: {path_collisions:?}"
    );
    let scope_collisions: Vec<_> = by_scope.iter().filter(|(_, ids)| ids.len() > 1).collect();
    assert!(
        scope_collisions.is_empty(),
        "{label}: scope_owner_identity shared by distinct FunDecls: {scope_collisions:?}"
    );
}

fn assert_distinct_graph_keys(llbc: &'static Llbc, members: &[&FunDecl], label: &str) {
    let pair: Vec<&FunDecl> = members.iter().copied().take(2).collect();
    if pair.len() < 2 {
        return;
    }
    let keys: Vec<_> = with_shared_lowering(llbc, |ctx| {
        pair.iter()
            .map(|fd| {
                lower_fun_decl(ctx, fd)
                    .unwrap_or_else(|err| {
                        panic!("{label}: lower FunDecl {} failed: {err}", fd.def_id)
                    })
                    .graph_key()
            })
            .collect()
    });
    assert_ne!(
        keys[0], keys[1],
        "{label}: first two FunDecls share a GraphKey"
    );
}

/// Distinct FunDecls in the OWNER#k, destructor#k, and `_ast::convert`
/// closure groups occupy distinct graphs; a Call from OWNER#2::call_mut
/// names OWNER#2::call.
///
/// rustc used to number the ObjectConverter vs Converter pair
/// `stmt::closure#8::call_mut`. Current interpreter LLBC renders that
/// pair as a shared `expr::closure::call_once` name_path (`closure#8` is
/// a singleton `call_once`). Group by name_path and take a size ≥ 2 set.
#[test]
fn colliding_fundecl_groups_occupy_distinct_graphs() {
    let Some(interpreter) = load_llbc_if_present(INTERPRETER_LLBC) else {
        return;
    };
    let Some(module) = load_llbc_if_present(MODULE_LLBC) else {
        return;
    };

    let owner_calls: Vec<&FunDecl> = interpreter
        .iter_local_fns()
        .filter(|fd| {
            name_path_contains(fd, "method_owner")
                && ident_disambiguator(fd, "OWNER").is_some()
                && last_ident(fd).is_some_and(|(name, _)| name == "call")
        })
        .collect();
    assert_unique_call_paths(interpreter, &owner_calls, "OWNER#k call");
    assert_distinct_graph_keys(interpreter, &owner_calls, "OWNER#k call");

    let owner_call_muts: Vec<&FunDecl> = interpreter
        .iter_local_fns()
        .filter(|fd| {
            name_path_contains(fd, "method_owner")
                && ident_disambiguator(fd, "OWNER").is_some()
                && last_ident(fd).is_some_and(|(name, _)| name == "call_mut")
        })
        .collect();
    assert_unique_call_paths(interpreter, &owner_call_muts, "OWNER#k call_mut");
    assert_distinct_graph_keys(interpreter, &owner_call_muts, "OWNER#k call_mut");

    let destructors: Vec<&FunDecl> = module
        .iter_local_fns()
        .filter(|fd| {
            name_path_contains(fd, "gc_types")
                && last_ident(fd).is_some_and(|(name, _)| name == "destructor")
        })
        .collect();
    assert_unique_call_paths(module, &destructors, "gc_types::destructor#k");
    assert_distinct_graph_keys(module, &destructors, "gc_types::destructor#k");

    let convert_closures: Vec<&FunDecl> = {
        let mut by_path: std::collections::BTreeMap<String, Vec<&FunDecl>> =
            std::collections::BTreeMap::new();
        for fd in interpreter.iter_local_fns().filter(|fd| {
            name_path_contains(fd, "_ast")
                && name_path_contains(fd, "convert")
                && name_path_contains(fd, "closure")
        }) {
            by_path
                .entry(fd.item_meta.name_path())
                .or_default()
                .push(fd);
        }
        by_path
            .into_values()
            .find(|group| group.len() >= 2)
            .unwrap_or_default()
    };
    assert_unique_call_paths(
        interpreter,
        &convert_closures,
        "_ast::convert colliding closures",
    );
    assert_distinct_graph_keys(
        interpreter,
        &convert_closures,
        "_ast::convert colliding closures",
    );

    let owner2_call = owner_calls
        .iter()
        .copied()
        .find(|fd| ident_disambiguator(fd, "OWNER") == Some(2))
        .expect("OWNER#2::call");
    let owner2_call_mut = owner_call_muts
        .iter()
        .copied()
        .find(|fd| ident_disambiguator(fd, "OWNER") == Some(2))
        .expect("OWNER#2::call_mut");
    let owner2_call_path = registered_path_for_fun_decl(interpreter, owner2_call);
    let owner2_call_harvest = harvest_path_for_fun_decl(interpreter, owner2_call);
    assert!(
        owner2_call_path.segments.iter().any(|seg| seg == "OWNER#2"),
        "OWNER#2::call path must carry Ident #2: {:?}",
        owner2_call_path.segments
    );

    let call_mut_graph = with_shared_lowering(interpreter, |ctx| {
        lower_fun_decl(ctx, owner2_call_mut).expect("lower OWNER#2::call_mut")
    });
    let resolved: Vec<(bool, Vec<String>)> = call_mut_graph
        .blocks
        .iter()
        .flat_map(|block| block.operations.iter())
        .filter_map(|op| match &op.kind {
            OpKind::Call {
                target:
                    CallTarget::FunctionPath {
                        segments,
                        resolved_path,
                        fun_decl_id: Some(decl),
                        ..
                    },
                ..
            } if decl.id == owner2_call.def_id => Some((
                true,
                resolved_path
                    .as_ref()
                    .map(|path| path.segments.clone())
                    .unwrap_or_else(|| segments.clone()),
            )),
            OpKind::Call {
                target:
                    CallTarget::Method {
                        resolved_path: Some(path),
                        fun_decl_id: Some(decl),
                        ..
                    },
                ..
            } if decl.id == owner2_call.def_id => Some((false, path.segments.clone())),
            _ => None,
        })
        .collect();
    if resolved.is_empty() {
        let body = owner2_call_mut
            .unstructured()
            .expect("OWNER#2::call_mut has a body");
        let callee_ids: Vec<u64> = body
            .body()
            .iter()
            .filter_map(|bb| {
                let Ok(TermKind::Call { call, .. }) = bb.term_ref(interpreter) else {
                    return None;
                };
                match &call.func {
                    CallFunc::Regular(reg) => match &reg.kind {
                        CallKind::Fun(FunId::Regular { id }) => Some(*id),
                        _ => None,
                    },
                    _ => None,
                }
            })
            .collect();
        assert!(
            callee_ids.contains(&owner2_call.def_id),
            "OWNER#2::call_mut MIR must name OWNER#2::call FunDecl {}; callees={callee_ids:?}",
            owner2_call.def_id
        );
        panic!(
            "OWNER#2::call_mut lowered without a Call to OWNER#2::call {}",
            owner2_call.def_id
        );
    }
    for (is_function_path, segments) in &resolved {
        if *is_function_path {
            assert_eq!(
                segments, &owner2_call_path.segments,
                "OWNER#2::call_mut FunctionPath identity must be OWNER#2::call"
            );
        } else {
            assert_eq!(
                segments, &owner2_call_harvest.segments,
                "OWNER#2::call_mut Method harvest must be OWNER#2::call"
            );
        }
    }
}

/// Distinct `scope_owner_identity` values never share a
/// [`registered_path_for_fun_decl`] CallPath. Occupancy keys on the
/// identity (`Bookkeeper.getdesc`); the CallPath is the FunDecl name
/// walk, so two identities on one path would be a renderer collapse.
#[test]
fn distinct_scope_owners_never_share_a_registered_call_path() {
    let artifacts: &[(&str, &str)] = &[
        ("pyre-object.ullbc", OBJECT_LLBC),
        ("pyre-interpreter.ullbc", INTERPRETER_LLBC),
        ("pyre-module.ullbc", MODULE_LLBC),
        ("pyre-jit.ullbc", JIT_LLBC),
    ];
    let mut total_collisions = 0usize;
    let mut total_span = 0usize;
    let mut admitted = 0usize;
    for (label, path) in artifacts {
        let Some(llbc) = load_llbc_if_present(path) else {
            continue;
        };
        let mut by_path: std::collections::BTreeMap<String, std::collections::BTreeSet<String>> =
            std::collections::BTreeMap::new();
        let mut span = 0usize;
        for fd in llbc.iter_fun_decls() {
            admitted += 1;
            let call = registered_path_for_fun_decl(llbc, fd);
            if call
                .segments
                .iter()
                .any(|s| s.contains("@span") || s.starts_with('@'))
            {
                span += 1;
            }
            by_path
                .entry(call.canonical_key())
                .or_default()
                .insert(scope_owner_identity(llbc, fd));
        }
        let collisions: Vec<_> = by_path
            .iter()
            .filter(|(_, ids)| ids.len() > 1)
            .map(|(key, ids)| (key.clone(), ids.len()))
            .collect();
        total_collisions += collisions.len();
        total_span += span;
        if !collisions.is_empty() {
            let mut samples = Vec::new();
            for fd in llbc.iter_fun_decls() {
                let call = registered_path_for_fun_decl(llbc, fd);
                let key = call.canonical_key();
                if collisions.iter().any(|(k, _)| k == &key) && samples.len() < 12 {
                    samples.push((key, call.segments.clone(), scope_owner_identity(llbc, fd)));
                }
            }
            panic!(
                "{label}: distinct scope_owner_identity sharing CallPath ({n}): {sample:?}\nidentities: {samples:#?}",
                n = collisions.len(),
                sample = collisions.iter().take(8).collect::<Vec<_>>(),
            );
        }
        assert_eq!(span, 0, "{label}: CallPath contains @span");
    }
    eprintln!(
        "call-path census: admitted={admitted} collisions={total_collisions} @span={total_span}"
    );
    assert_eq!(total_collisions, 0);
    assert_eq!(total_span, 0);
}
