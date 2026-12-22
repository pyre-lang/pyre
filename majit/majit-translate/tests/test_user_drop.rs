//! A MIR `Drop` of a local type with a user `Drop` impl lowers as the
//! drop-glue call Charon named. That is the finally body
//! `flowspace/flowcontext.py` `FinallyBlock.handle` / `SETUP_FINALLY` /
//! `END_FINALLY` records on every modelled exit.

use majit_charon_reader::Llbc;
use majit_translate::codewriter::policy::{DefaultJitPolicy, JitPolicy};
use majit_translate::decline::UNLOWERED_USER_DROP;
use majit_translate::front::mir::lower_function;
use majit_translate::model::{CallTarget, FunctionGraph, OpKind};
use serde_json::{Value, json};

fn span() -> Value {
    json!({"data": {"file_id": 0,
        "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}})
}

fn meta(path: Vec<Value>, is_local: bool) -> Value {
    json!({
        "name": path,
        "span": span(),
        "source_text": null,
        "is_local": is_local,
        "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true}
    })
}

fn ident(name: &str) -> Value {
    json!({"Ident": [name, 0]})
}

fn generics() -> Value {
    json!({"regions": [], "types": [], "const_generics": [], "trait_refs": []})
}

fn unit() -> Value {
    json!({"Adt": {"id": 0, "builtin": "Tuple", "generics": generics()}})
}

fn u64_ty() -> Value {
    json!({"Scalar": {"Integer": {"Unsigned": "U64"}}})
}

fn bool_ty() -> Value {
    json!({"Scalar": "Bool"})
}

fn flag_ty() -> Value {
    json!({"Adt": {"id": 0, "builtin": null, "generics": generics()}})
}

fn place(id: u64, ty: &Value) -> Value {
    json!({"kind": {"Local": id}, "ty": ty})
}

fn local(id: u64, ty: &Value) -> Value {
    json!({"index": id, "name": null, "span": span(), "ty": ty})
}

fn bb(statements: Vec<Value>, kind: Value) -> Value {
    json!({
        "statements": statements,
        "kind": "Regular",
        "terminator": {"span": span(), "kind": kind}
    })
}

fn drop_term(local: u64, ty: &Value, glue: u64, target: u64, on_unwind: u64) -> Value {
    json!({"Drop": {
        "place": place(local, ty),
        "fn_ptr": {"kind": {"Fun": glue}, "generics": generics()},
        "target": target,
        "on_unwind": on_unwind
    }})
}

fn raw_ptr_ty(pointee: &Value) -> Value {
    json!({"RawPtr": [pointee, "Mut"]})
}

fn deref_drop_term(
    ptr_local: u64,
    ptr_ty: &Value,
    pointee: &Value,
    glue: u64,
    target: u64,
    on_unwind: u64,
) -> Value {
    json!({"Drop": {
        "place": {
            "kind": {"Projection": [place(ptr_local, ptr_ty), "Deref"]},
            "ty": pointee
        },
        "fn_ptr": {"kind": {"Fun": glue}, "generics": generics()},
        "target": target,
        "on_unwind": on_unwind
    }})
}

fn assign_zero(dest: u64) -> Value {
    let ty = u64_ty();
    json!({"span": span(), "kind": {"Assign": [
        place(dest, &ty),
        {"Use": [{"Const": [{"Integer": {"Unsigned": ["U64", "0"]}}, ty]}, "No"]}
    ]}})
}

fn empty_unstructured(arg_count: u64, locals: Vec<Value>, body: Vec<Value>) -> Value {
    json!({"Unstructured": {
        "span": span(),
        "locals": {"arg_count": arg_count, "locals": locals},
        "body": body
    }})
}

fn flag_decl() -> Value {
    json!({
        "def_id": 0,
        "item_meta": meta(vec![ident("fixture"), ident("Flag")], true),
        "kind": {"Struct": [{
            "name": "live",
            "ty": u64_ty(),
            "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true}
        }]},
        "layout": [{
            "key": "fixture-target",
            "value": {
                "size": 8,
                "align": 8,
                "variant_layouts": [{"field_offsets": [0]}],
                "repr": {"transparent": false}
            }
        }]
    })
}

fn drop_trait_decl() -> Value {
    json!({
        "def_id": 0,
        "item_meta": meta(
            vec![ident("core"), ident("ops"), ident("drop"), ident("Drop")],
            false
        )
    })
}

fn drop_trait_impl() -> Value {
    json!({
        "def_id": 0,
        "impl_trait": {
            "id": 0,
            "generics": {
                "types": [{"Value": [1, flag_ty()]}]
            }
        }
    })
}

fn drop_method(body: Value) -> Value {
    let flag = flag_ty();
    let recv = json!({"Ref": ["Erased", flag, "Mut"]});
    json!({
        "def_id": 3,
        "item_meta": meta(
            vec![
                ident("fixture"),
                ident("flag"),
                json!({"Impl": {"Trait": 0}}),
                ident("drop")
            ],
            true
        ),
        "signature": {"is_unsafe": false, "inputs": [recv.clone()], "output": unit()},
        "body": body
    })
}

fn glue_fun(body: Value, is_local: bool) -> Value {
    let flag = flag_ty();
    let recv = json!({"Ref": ["Erased", flag, "Mut"]});
    json!({
        "def_id": 4,
        "item_meta": meta(
            vec![ident("fixture"), ident("Flag"), ident("drop_in_place")],
            is_local
        ),
        "signature": {"is_unsafe": false, "inputs": [recv], "output": unit()},
        "body": body
    })
}

fn empty_drop_body() -> Value {
    let flag = flag_ty();
    let recv = json!({"Ref": ["Erased", flag, "Mut"]});
    empty_unstructured(
        1,
        vec![local(0, &unit()), local(1, &recv)],
        vec![bb(vec![], json!("Return"))],
    )
}

fn fixture(callers: Vec<Value>, drop_body: Value, glue_body: Value, glue_local: bool) -> Llbc {
    let mut fun_decls = callers;
    fun_decls.push(drop_method(drop_body));
    fun_decls.push(glue_fun(glue_body, glue_local));
    let file = json!({
        "charon_version": "0.1.201",
        "has_errors": false,
        "translated": {
            "crate_name": "fixture",
            "type_decls": [flag_decl()],
            "fun_decls": fun_decls,
            "global_decls": [],
            "trait_decls": [drop_trait_decl()],
            "trait_impls": [drop_trait_impl()]
        }
    });
    Llbc::from_slice(file.to_string().as_bytes()).expect("user-drop fixture parses")
}

fn caller(def_id: u64, name: &str, arg_count: u64, locals: Vec<Value>, body: Vec<Value>) -> Value {
    let output = locals[0]["ty"].clone();
    let inputs: Vec<Value> = locals
        .iter()
        .skip(1)
        .take(arg_count as usize)
        .map(|l| l["ty"].clone())
        .collect();
    json!({
        "def_id": def_id,
        "item_meta": meta(vec![ident("fixture"), ident(name)], true),
        "signature": {"is_unsafe": false, "inputs": inputs, "output": output},
        "body": empty_unstructured(arg_count, locals, body)
    })
}

fn scope_end_caller() -> Value {
    let flag = flag_ty();
    let word = u64_ty();
    caller(
        0,
        "drop_at_scope_end",
        1,
        vec![local(0, &word), local(1, &flag)],
        vec![
            bb(vec![assign_zero(0)], drop_term(1, &flag, 4, 1, 2)),
            bb(vec![], json!("Return")),
            bb(vec![], json!("UnwindResume")),
        ],
    )
}

fn try_err_caller() -> Value {
    let flag = flag_ty();
    let fail = bool_ty();
    let word = u64_ty();
    caller(
        1,
        "drop_on_try_err",
        2,
        vec![local(0, &word), local(1, &flag), local(2, &fail)],
        vec![
            bb(
                vec![assign_zero(0)],
                json!({"Switch": {
                    "discr": {"Read": place(2, &fail)},
                    "targets": {"If": [1, 2]}
                }}),
            ),
            bb(vec![], drop_term(1, &flag, 4, 3, 4)),
            bb(vec![], drop_term(1, &flag, 4, 3, 4)),
            bb(vec![], json!("Return")),
            bb(vec![], json!("UnwindResume")),
        ],
    )
}

fn moved_out_caller() -> Value {
    let flag = flag_ty();
    caller(
        2,
        "drop_moved_out",
        1,
        vec![local(0, &flag), local(1, &flag)],
        vec![bb(
            vec![json!({"span": span(), "kind": {"Assign": [
                place(0, &flag),
                {"Use": [{"Move": place(1, &flag)}, "No"]}
            ]}})],
            json!("Return"),
        )],
    )
}

fn move_then_drop_caller() -> Value {
    let flag = flag_ty();
    caller(
        6,
        "drop_after_move_out",
        1,
        vec![local(0, &flag), local(1, &flag), local(2, &flag)],
        vec![
            bb(
                vec![
                    json!({"span": span(), "kind": {"Assign": [
                        place(2, &flag),
                        {"Use": [{"Move": place(1, &flag)}, "No"]}
                    ]}}),
                    json!({"span": span(), "kind": {"Assign": [
                        place(0, &flag),
                        {"Use": [{"Move": place(2, &flag)}, "No"]}
                    ]}}),
                ],
                drop_term(1, &flag, 4, 1, 3),
            ),
            bb(vec![], drop_term(2, &flag, 4, 2, 3)),
            bb(vec![], json!("Return")),
            bb(vec![], json!("UnwindResume")),
        ],
    )
}

fn live_vable_deref_caller() -> Value {
    let flag = flag_ty();
    let ptr = raw_ptr_ty(&flag);
    let word = u64_ty();
    caller(
        5,
        "drop_live_vable_deref",
        1,
        vec![local(0, &word), local(1, &ptr)],
        vec![
            bb(
                vec![assign_zero(0)],
                deref_drop_term(1, &ptr, &flag, 4, 1, 2),
            ),
            bb(vec![], json!("Return")),
            bb(vec![], json!("UnwindResume")),
        ],
    )
}

struct ClearVable;
impl Drop for ClearVable {
    fn drop(&mut self) {
        majit_translate::virtualizable_decl::register_virtualizable_declarations(
            std::iter::empty::<(String, Vec<String>)>(),
        );
    }
}

fn with_flag_virtualizable_root() -> ClearVable {
    majit_translate::virtualizable_decl::register_virtualizable_declarations([(
        "Flag".to_string(),
        vec!["live".to_string()],
    )]);
    ClearVable
}

fn lower_ok(llbc: &Llbc, name: &str) -> FunctionGraph {
    lower_function(llbc, name).unwrap_or_else(|e| panic!("lower {name}: {e}"))
}

fn user_drop_call_count(graph: &FunctionGraph) -> usize {
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter(|op| is_user_drop_call(&op.kind))
        .count()
}

fn is_user_drop_call(kind: &OpKind) -> bool {
    match kind {
        OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            ..
        } => matches!(
            segments.last().map(String::as_str),
            Some("drop" | "drop_in_place")
        ),
        OpKind::Call {
            target: CallTarget::Method { name, .. },
            ..
        } => name == "drop" || name == "drop_in_place",
        _ => false,
    }
}

fn glue_and_method_bodies() -> (Value, Value) {
    (empty_drop_body(), empty_drop_body())
}

#[test]
fn drop_at_scope_end_emits_the_destructor_call() {
    let (drop_body, glue_body) = glue_and_method_bodies();
    let llbc = fixture(
        vec![scope_end_caller(), try_err_caller(), moved_out_caller()],
        drop_body,
        glue_body,
        true,
    );
    let graph = lower_ok(&llbc, "drop_at_scope_end");
    assert!(
        user_drop_call_count(&graph) >= 1,
        "scope-end Drop of Flag must be the destructor call, got {graph:?}"
    );
}

#[test]
fn drop_on_try_err_runs_on_both_normal_successors() {
    let (drop_body, glue_body) = glue_and_method_bodies();
    let llbc = fixture(
        vec![scope_end_caller(), try_err_caller(), moved_out_caller()],
        drop_body,
        glue_body,
        true,
    );
    let graph = lower_ok(&llbc, "drop_on_try_err");
    assert!(
        user_drop_call_count(&graph) >= 2,
        "`?` Err rides Drop.target on the normal CFG; both successors emit the destructor, got {graph:?}"
    );
}

#[test]
fn drop_moved_out_does_not_emit_the_destructor() {
    let (drop_body, glue_body) = glue_and_method_bodies();
    let llbc = fixture(
        vec![scope_end_caller(), try_err_caller(), moved_out_caller()],
        drop_body,
        glue_body,
        true,
    );
    let graph = lower_ok(&llbc, "drop_moved_out");
    assert_eq!(
        user_drop_call_count(&graph),
        0,
        "a moved-out Flag is not dropped, got {graph:?}"
    );
}

#[test]
fn opaque_glue_rewrites_to_the_local_drop_method() {
    let llbc = fixture(
        vec![scope_end_caller(), try_err_caller(), moved_out_caller()],
        empty_drop_body(),
        json!("Opaque"),
        false,
    );
    let graph = lower_ok(&llbc, "drop_at_scope_end");
    assert!(
        user_drop_call_count(&graph) >= 1,
        "Opaque drop-glue must rewrite to local Drop::drop, got {graph:?}"
    );
}

#[test]
fn unlowered_user_drop_stamps_the_look_inside_note() {
    let llbc = fixture(
        vec![scope_end_caller(), try_err_caller(), moved_out_caller()],
        json!("Opaque"),
        json!("Opaque"),
        false,
    );
    let graph = lower_ok(&llbc, "drop_at_scope_end");
    assert_eq!(
        user_drop_call_count(&graph),
        0,
        "Opaque Drop::drop cannot be emitted as a call"
    );
    assert!(
        graph.notes.iter().any(|note| note == UNLOWERED_USER_DROP),
        "look_inside_graph must refuse a body that skipped the destructor, notes={:?}",
        graph.notes
    );
}

#[test]
fn dropless_scalar_drop_stays_goto() {
    let word = u64_ty();
    let caller = json!({
        "def_id": 0,
        "item_meta": meta(vec![ident("fixture"), ident("drop_word")], true),
        "signature": {"is_unsafe": false, "inputs": [word.clone()], "output": word.clone()},
        "body": empty_unstructured(
            1,
            vec![local(0, &word), local(1, &word)],
            vec![
                bb(vec![assign_zero(0)], drop_term(1, &word, 1, 1, 2)),
                bb(vec![], json!("Return")),
                bb(vec![], json!("UnwindResume")),
            ]
        )
    });
    let glue = json!({
        "def_id": 1,
        "item_meta": meta(vec![ident("core"), ident("ptr"), ident("drop_in_place")], false),
        "signature": {"is_unsafe": false, "inputs": [word.clone()], "output": unit()},
        "body": "Opaque"
    });
    let file = json!({
        "charon_version": "0.1.201",
        "has_errors": false,
        "translated": {
            "crate_name": "fixture",
            "type_decls": [],
            "fun_decls": [caller, glue],
            "global_decls": [],
            "trait_decls": [],
            "trait_impls": []
        }
    });
    let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("dropless fixture parses");
    let graph = lower_ok(&llbc, "drop_word");
    assert_eq!(
        user_drop_call_count(&graph),
        0,
        "a type with no drop glue stays Goto, got {graph:?}"
    );
    assert!(
        !graph.notes.iter().any(|note| note == UNLOWERED_USER_DROP),
        "dropless Goto is not an unlowered user Drop"
    );
}

#[test]
fn local_drop_method_graph_follows_ordinary_look_inside() {
    // Empty Flag `Drop::drop`: no loop, no `_jit_look_inside_`.
    // `policy.py` `JitPolicy.look_inside_graph` records it inline
    // (`flowspace/flowcontext.py` `FinallyBlock.handle`).
    let (drop_body, glue_body) = glue_and_method_bodies();
    let llbc = fixture(
        vec![scope_end_caller(), try_err_caller(), moved_out_caller()],
        drop_body,
        glue_body,
        true,
    );
    let graph = lower_ok(&llbc, "drop");
    assert!(
        !graph.notes.iter().any(|note| note == UNLOWERED_USER_DROP),
        "the method graph itself is not an unlowered Drop, notes={:?}",
        graph.notes
    );
    assert_eq!(
        graph.func.jit_look_inside, None,
        "Drop::drop does not stamp `_jit_look_inside_ = False`"
    );
    let mut policy = DefaultJitPolicy::new();
    assert!(
        policy.look_inside_graph(&graph),
        "find_all_graphs enters Drop::drop by the ordinary policy"
    );
}

#[test]
fn local_drop_in_place_graph_follows_ordinary_look_inside() {
    let (drop_body, glue_body) = glue_and_method_bodies();
    let llbc = fixture(
        vec![scope_end_caller(), try_err_caller(), moved_out_caller()],
        drop_body,
        glue_body,
        true,
    );
    let graph = lower_ok(&llbc, "drop_in_place");
    assert!(
        !graph.notes.iter().any(|note| note == UNLOWERED_USER_DROP),
        "drop-glue itself is not an unlowered Drop, notes={:?}",
        graph.notes
    );
    assert_eq!(
        graph.func.jit_look_inside, None,
        "drop_in_place does not stamp `_jit_look_inside_ = False`"
    );
    let mut policy = DefaultJitPolicy::new();
    assert!(
        policy.look_inside_graph(&graph),
        "find_all_graphs enters drop_in_place by the ordinary policy"
    );
}

#[test]
fn local_virtualizable_root_drop_emits_the_destructor() {
    // A `PlaceKind::Local` of the `_virtualizable_` root is a constructor
    // aggregate (`jtransform.py is_virtualizable_getset` /
    // `FieldDescriptor::base_is_local_aggregate`), never the portal red.
    let _clear = with_flag_virtualizable_root();
    let (drop_body, glue_body) = glue_and_method_bodies();
    let llbc = fixture(
        vec![scope_end_caller(), try_err_caller(), moved_out_caller()],
        drop_body,
        glue_body,
        true,
    );
    let graph = lower_ok(&llbc, "drop_at_scope_end");
    assert!(
        user_drop_call_count(&graph) >= 1,
        "local-aggregate Drop of the virtualizable root is the destructor call, got {graph:?}"
    );
    assert!(
        !graph.notes.iter().any(|note| note == UNLOWERED_USER_DROP),
        "lowered virtualizable-root Drop is not unlowered, notes={:?}",
        graph.notes
    );
}

#[test]
fn live_virtualizable_deref_drop_stays_goto() {
    // Deref of a pointer to the hierarchy root is the portal red
    // virtualizable. `pyframe.py` `PyFrame` has no `__del__`;
    // `executioncontext.py` `ExecutionContext.leave` is teardown.
    let _clear = with_flag_virtualizable_root();
    let (drop_body, glue_body) = glue_and_method_bodies();
    let llbc = fixture(
        vec![
            scope_end_caller(),
            try_err_caller(),
            moved_out_caller(),
            live_vable_deref_caller(),
        ],
        drop_body,
        glue_body,
        true,
    );
    let graph = lower_ok(&llbc, "drop_live_vable_deref");
    assert_eq!(
        user_drop_call_count(&graph),
        0,
        "Deref of the live virtualizable stays Goto, got {graph:?}"
    );
    assert!(
        !graph.notes.iter().any(|note| note == UNLOWERED_USER_DROP),
        "documented live-vable Goto is not an unlowered user Drop, notes={:?}",
        graph.notes
    );
}

#[test]
fn vable_root_drop_graph_stamps_fresh_virtualizable() {
    // `rlib/jit.py` hint `fresh_virtualizable=True` sets both flags so
    // `jtransform.py is_virtualizable_getset` does not treat destructor
    // field access as a live vable array. The flags live on the
    // receiver lists (`annrpython.py bindinputargs`); look-inside stays
    // ordinary (`policy.py` `JitPolicy.look_inside_graph`).
    let _clear = with_flag_virtualizable_root();
    let (drop_body, glue_body) = glue_and_method_bodies();
    let llbc = fixture(
        vec![scope_end_caller(), try_err_caller(), moved_out_caller()],
        drop_body,
        glue_body,
        true,
    );
    let graph = lower_ok(&llbc, "drop");
    let recv = graph
        .block(graph.startblock)
        .inputargs
        .first()
        .expect("Drop::drop has a receiver")
        .id();
    assert_eq!(
        graph.access_directly_inputs.as_deref(),
        Some([recv].as_slice()),
        "vable-root Drop receiver is access_directly"
    );
    assert_eq!(
        graph.fresh_virtualizable_inputs.as_deref(),
        Some([recv].as_slice()),
        "vable-root Drop receiver is fresh_virtualizable"
    );
    assert_eq!(
        graph.func.jit_look_inside, None,
        "vable-root Drop does not stamp `_jit_look_inside_ = False`"
    );
    let mut policy = DefaultJitPolicy::new();
    assert!(
        policy.look_inside_graph(&graph),
        "find_all_graphs enters vable-root Drop by the ordinary policy"
    );
}

#[test]
fn unlowered_local_virtualizable_root_drop_stamps_the_note() {
    // A Local user Drop that cannot become a Call still declines look-inside
    // when the type is the virtualizable root. Silent Goto is only the
    // live-vable Deref place.
    let _clear = with_flag_virtualizable_root();
    let llbc = fixture(
        vec![scope_end_caller(), try_err_caller(), moved_out_caller()],
        json!("Opaque"),
        json!("Opaque"),
        false,
    );
    let graph = lower_ok(&llbc, "drop_at_scope_end");
    assert_eq!(
        user_drop_call_count(&graph),
        0,
        "Opaque Drop::drop cannot be emitted as a call"
    );
    assert!(
        graph.notes.iter().any(|note| note == UNLOWERED_USER_DROP),
        "unlowered local-aggregate Drop of the virtualizable root must decline look-inside, notes={:?}",
        graph.notes
    );
}

#[test]
fn vable_root_drop_in_place_graph_stamps_fresh_virtualizable() {
    let _clear = with_flag_virtualizable_root();
    let (drop_body, glue_body) = glue_and_method_bodies();
    let llbc = fixture(
        vec![scope_end_caller(), try_err_caller(), moved_out_caller()],
        drop_body,
        glue_body,
        true,
    );
    let graph = lower_ok(&llbc, "drop_in_place");
    let recv = graph
        .block(graph.startblock)
        .inputargs
        .first()
        .expect("drop_in_place has a receiver")
        .id();
    assert_eq!(
        graph.fresh_virtualizable_inputs.as_deref(),
        Some([recv].as_slice()),
        "vable-root drop_in_place receiver is fresh_virtualizable"
    );
    assert_eq!(
        graph.func.jit_look_inside, None,
        "vable-root drop_in_place does not stamp `_jit_look_inside_ = False`"
    );
}

#[test]
fn drop_after_move_out_is_elided() {
    let (drop_body, glue_body) = glue_and_method_bodies();
    let llbc = fixture(vec![move_then_drop_caller()], drop_body, glue_body, true);
    let graph = lower_ok(&llbc, "drop_after_move_out");
    assert_eq!(
        user_drop_call_count(&graph),
        0,
        "Charon-kept Drop of a Flag moved out on every path must be Goto, got {graph:?}"
    );
}
