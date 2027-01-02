use super::{
    FnPtrFamily, collect_fnptr_family_inputs, discover_fnptr_field_families, fn_ptr_family_for,
    fnptr_stored_field_target, fnptr_struct_field_target, operand_is_fnptrcell_hook_read,
    operand_place, operand_reads_family_field, profilefunc_graphs_for_call,
    publish_fnptr_field_families_across, resolve_fnptr_field_families,
};
use crate::test_support::mir_json;

use majit_charon_reader::Llbc;
use majit_charon_reader::ullbc::{
    CallFunc, CallPayload, Operand, Place, RegularCall, TermKind, Unstructured,
};

use serde_json::json;

use crate::front::mir::tests::{
    adt_node, assign_stmt, bb, call_leafs, call_term, const_artifact, deref_place, empty_generics,
    fixture_llbc, fmt_arguments_adt, fmt_arguments_decl, fmt_format_decl,
    format_as_bytes_window_llbc, graph_ops, hint_must_use_decl, i64_ty, item_meta_json,
    llbc_with_trait_impls, llbc_with_types, llbc_with_types_impls, local_of, move_op, opaque_decl,
    option_adt_node, option_enum, place_of, ptr_ty, ref_rvalue, ref_string, scalar_ty, span_json,
    string_adt, string_as_bytes_decl, string_decl, subject_decl, type_decl_alias, type_decl_meta,
    type_decl_struct, unit_fn_ptr, unit_ty, window_shared_slice, window_slice,
};
use crate::model::OpKind;

fn span() -> serde_json::Value {
    serde_json::json!({
        "data": {"file_id": 0, "beg": {"line": 0, "col": 0}, "end": {"line": 0, "col": 0}},
        "generated_from_span": null
    })
}

/// Every row of the fn-pointer family decision, including the two the
/// fixture corpus structurally cannot reach: it declares one fn-pointer
/// alias (`HostCallback`) and that alias is safe, so no corpus-driven
/// test distinguishes `is_safe` either way.
///
/// The load-bearing row is `(unsafe, builtin shape) -> None`. Its
/// positive control is the row above it: drop the safety gate and
/// `(safe, builtin shape)` still passes while that row flips to
/// `Some(BuiltinWrapper)`, so the pair fails in exactly one direction.
#[test]
fn fn_ptr_family_names_the_wrapper_set_only_for_a_safe_pointer() {
    // (is_safe, is_builtin_shape, fnptr_indirect) -> family
    let rows = [
        (true, true, false, Some(FnPtrFamily::BuiltinWrapper)),
        (true, true, true, Some(FnPtrFamily::BuiltinWrapper)),
        (false, true, false, None),
        (false, true, true, None),
        (true, false, true, Some(FnPtrFamily::Unknown)),
        // An `unsafe fn` outside the wrapper shape keeps the unknown
        // family: `None` graphs claims nothing about the callee.
        (false, false, true, Some(FnPtrFamily::Unknown)),
        (true, false, false, None),
        (false, false, false, None),
    ];
    for (is_safe, is_builtin_shape, fnptr_indirect, expected) in rows {
        assert_eq!(
            fn_ptr_family_for(is_safe, is_builtin_shape, fnptr_indirect),
            expected,
            "is_safe={is_safe} is_builtin_shape={is_builtin_shape} \
                 fnptr_indirect={fnptr_indirect}"
        );
    }
}

fn fnptr_ty() -> serde_json::Value {
    unit_fn_ptr()
}

fn adt_ty(id: u64) -> serde_json::Value {
    serde_json::json!({
        "Adt": {
            "id": id,
            "generics": empty_generics()
        }
    })
}

fn fn_def_const(fun_id: u64) -> serde_json::Value {
    serde_json::json!({"Const": [{
        "FnDef": {
            "kind": {"Fun": fun_id},
            "generics": empty_generics()
        }
    }, fnptr_ty()]})
}

fn fn_def_to_fn_ptr(operand: serde_json::Value) -> serde_json::Value {
    serde_json::json!({"UnaryOp": [{"Cast": "FnDefToFnPtr"}, operand]})
}

fn local_ty(index: u64, ty: &serde_json::Value) -> serde_json::Value {
    serde_json::json!({
        "index": index,
        "name": null,
        "span": span_json(),
        "ty": ty
    })
}

fn typed_local(index: u64, ty: &serde_json::Value) -> serde_json::Value {
    serde_json::json!({"kind": {"Local": index}, "ty": ty})
}

fn move_local(index: u64, ty: &serde_json::Value) -> serde_json::Value {
    serde_json::json!({"Move": typed_local(index, ty)})
}

fn copy_local(index: u64, ty: &serde_json::Value) -> serde_json::Value {
    serde_json::json!({"Read": typed_local(index, ty)})
}

fn assign_local(
    index: u64,
    ty: &serde_json::Value,
    rvalue: serde_json::Value,
) -> serde_json::Value {
    serde_json::json!({
        "span": span_json(),
        "kind": {"Assign": [typed_local(index, ty), rvalue]}
    })
}

fn unit_fun(def_id: u64, path: &[&str]) -> serde_json::Value {
    serde_json::json!({
        "def_id": def_id,
        "item_meta": item_meta_json(path, "", true),
        "signature": mir_json::signature(serde_json::json!([]), unit_ty()),
        "src": "Normal",
        "body": mir_json::unstructured(
            span_json(),
            0,
            serde_json::json!([local_ty(0, &unit_ty())]),
            serde_json::json!([mir_json::block(span_json(), serde_json::json!([]), "Return")]),
        ),
    })
}

fn opaque_table_type(def_id: u64, path: &[&str]) -> serde_json::Value {
    serde_json::json!({
        "def_id": def_id,
        "item_meta": item_meta_json(path, "", true),
        "kind": "Opaque"
    })
}

fn table_type(def_id: u64, path: &[&str], fields: &[&str]) -> serde_json::Value {
    let field_decls: Vec<serde_json::Value> = fields
        .iter()
        .map(|name| {
            serde_json::json!({
                "name": name,
                "ty": fnptr_ty(),
                "attr_info": null
            })
        })
        .collect();
    serde_json::json!({
        "def_id": def_id,
        "item_meta": item_meta_json(path, "", true),
        "kind": {"Struct": field_decls}
    })
}

fn table_static(def_id: u64, path: &[&str], type_id: u64, init_fun: u64) -> serde_json::Value {
    serde_json::json!({
        "def_id": def_id,
        "item_meta": item_meta_json(path, "", true),
        "global_kind": "Static",
        "ty": adt_ty(type_id),
        "value": {"Value": [0, [{"Call": [{"kind": {"Fun": init_fun}, "generics": empty_generics()}, []]}, adt_ty(type_id)]]}
    })
}

fn table_initializer(
    def_id: u64,
    path: &[&str],
    global_id: u64,
    type_id: u64,
    field_rvalues: Vec<serde_json::Value>,
) -> serde_json::Value {
    table_aggregate_fun(
        def_id,
        path,
        serde_json::json!({"GlobalInitializer": {"id": global_id}}),
        type_id,
        field_rvalues,
    )
}

fn table_runtime_constructor(
    def_id: u64,
    path: &[&str],
    type_id: u64,
    field_rvalues: Vec<serde_json::Value>,
) -> serde_json::Value {
    table_aggregate_fun(
        def_id,
        path,
        serde_json::json!("Normal"),
        type_id,
        field_rvalues,
    )
}

fn table_aggregate_fun(
    def_id: u64,
    path: &[&str],
    src: serde_json::Value,
    type_id: u64,
    field_rvalues: Vec<serde_json::Value>,
) -> serde_json::Value {
    let struct_ty = adt_ty(type_id);
    let n_fields = field_rvalues.len() as u64;
    let mut locals = vec![local_ty(0, &struct_ty)];
    for i in 1..=n_fields {
        locals.push(local_ty(i, &fnptr_ty()));
    }
    let mut statements = Vec::new();
    for (i, rvalue) in field_rvalues.into_iter().enumerate() {
        statements.push(assign_local(i as u64 + 1, &fnptr_ty(), rvalue));
    }
    let operands: Vec<serde_json::Value> =
        (1..=n_fields).map(|i| move_local(i, &fnptr_ty())).collect();
    statements.push(assign_local(
        0,
        &struct_ty,
        serde_json::json!({"Aggregate": [{"Adt": [type_id, null]}, operands]}),
    ));
    serde_json::json!({
        "def_id": def_id,
        "item_meta": item_meta_json(path, "", true),
        "signature": mir_json::signature(serde_json::json!([]), &struct_ty),
        "src": src,
        "body": mir_json::unstructured(
            span_json(),
            0,
            &locals,
            serde_json::json!([mir_json::block(span_json(), &statements, "Return")]),
        ),
    })
}

/// Charon indexes `*_decls` by `def_id` (`fn_by_id` / `type_by_id` /
/// `global_by_id` are O(1) array lookups). Pad unused slots with `null`.
fn pad_by_def_id(decls: Vec<serde_json::Value>) -> Vec<serde_json::Value> {
    let max_id = decls
        .iter()
        .filter_map(|decl| decl.get("def_id")?.as_u64())
        .max()
        .unwrap_or(0);
    let mut out = vec![serde_json::Value::Null; max_id as usize + 1];
    for decl in decls {
        let id = decl
            .get("def_id")
            .and_then(serde_json::Value::as_u64)
            .expect("decl def_id") as usize;
        out[id] = decl;
    }
    out
}

fn fnptr_family_llbc(
    types: Vec<serde_json::Value>,
    funs: Vec<serde_json::Value>,
    globals: Vec<serde_json::Value>,
) -> Llbc {
    let file = mir_json::krate(
        "c",
        serde_json::json!({
            "type_decls": pad_by_def_id(types),
            "fun_decls": pad_by_def_id(funs),
            "global_decls": pad_by_def_id(globals),
        }),
    );
    Llbc::from_slice(file.to_string().as_bytes()).expect("fnptr family fixture parses")
}

fn family_members<'a>(
    rows: &'a [(String, String, String)],
    struct_path: &str,
    field: &str,
) -> Vec<&'a str> {
    rows.iter()
        .filter(|(path, name, _)| path == struct_path && name == field)
        .map(|(_, _, callpath)| callpath.as_str())
        .collect()
}

/// Families follow the FunDecl stored in the field (`row_of_graphs`), not
/// a FunDecl whose last path segment equals the field name.
#[test]
fn fnptr_field_family_follows_stored_functions_not_field_names() {
    let llbc = fnptr_family_llbc(
        vec![table_type(0, &["c", "mod", "Table"], &["left", "right"])],
        vec![
            unit_fun(1, &["c", "mod", "TABLE", "foo"]),
            unit_fun(2, &["c", "mod", "bar"]),
            unit_fun(3, &["c", "mod", "TABLE", "left"]),
            table_initializer(
                20,
                &["c", "mod", "TABLE"],
                10,
                0,
                vec![
                    fn_def_to_fn_ptr(fn_def_const(1)),
                    fn_def_to_fn_ptr(fn_def_const(2)),
                ],
            ),
        ],
        vec![table_static(10, &["c", "mod", "TABLE"], 0, 20)],
    );
    let rows = discover_fnptr_field_families(&llbc);
    // Members are registered_path_for_fun_decl: the FunDecl identity keeps the crate Ident.
    assert_eq!(
        family_members(&rows, "mod::Table", "left"),
        ["c::mod::TABLE::foo"],
        "left stores nested foo, not a FunDecl named left: {rows:?}"
    );
    assert_eq!(
        family_members(&rows, "mod::Table", "right"),
        ["c::mod::bar"],
        "right stores top-level bar: {rows:?}"
    );
    assert!(
        !rows.iter().any(|(_, _, path)| path == "mod::TABLE::left"),
        "a FunDecl named left that is not stored is not a family member: {rows:?}"
    );
}

/// Swapping the initializer operands swaps the families. The left slot
/// peels `Use` of an `FnDef` then `FnDefToFnPtr` of that copy.
#[test]
fn fnptr_field_family_follows_swapped_initializer() {
    let llbc = swapped_use_peel_llbc();
    let rows = discover_fnptr_field_families(&llbc);
    assert_eq!(
        family_members(&rows, "mod::Table", "left"),
        ["c::mod::bar"],
        "swapped left stores bar: {rows:?}"
    );
    assert_eq!(
        family_members(&rows, "mod::Table", "right"),
        ["c::mod::foo"],
        "swapped right stores foo: {rows:?}"
    );
}

fn swapped_use_peel_llbc() -> Llbc {
    let struct_ty = adt_ty(0);
    let fn_ty = fnptr_ty();
    let statements = vec![
        assign_local(
            3,
            &fn_ty,
            serde_json::json!({"Use": [fn_def_const(2), "No"]}),
        ),
        assign_local(1, &fn_ty, fn_def_to_fn_ptr(copy_local(3, &fn_ty))),
        assign_local(2, &fn_ty, fn_def_to_fn_ptr(fn_def_const(1))),
        assign_local(
            0,
            &struct_ty,
            serde_json::json!({"Aggregate": [{"Adt": [0, null]}, [
                move_local(1, &fn_ty),
                move_local(2, &fn_ty)
            ]]}),
        ),
    ];
    let init = serde_json::json!({
        "def_id": 20,
        "item_meta": item_meta_json(&["c", "mod", "TABLE"], "", true),
        "signature": mir_json::signature(serde_json::json!([]), &struct_ty),
        "src": {"GlobalInitializer": {"id": 10}},
        "body": mir_json::unstructured(
            span_json(),
            0,
            serde_json::json!([
                local_ty(0, &struct_ty),
                local_ty(1, &fn_ty),
                local_ty(2, &fn_ty),
                local_ty(3, &fn_ty)
            ]),
            serde_json::json!([mir_json::block(span_json(), &statements, "Return")]),
        ),
    });
    fnptr_family_llbc(
        vec![table_type(0, &["c", "mod", "Table"], &["left", "right"])],
        vec![
            unit_fun(1, &["c", "mod", "foo"]),
            unit_fun(2, &["c", "mod", "bar"]),
            init,
        ],
        vec![table_static(10, &["c", "mod", "TABLE"], 0, 20)],
    )
}

/// Two types that share a leaf name keep distinct family keys.
#[test]
fn fnptr_field_family_keys_use_full_defining_type_path() {
    let llbc = fnptr_family_llbc(
        vec![
            table_type(0, &["c", "a", "Table"], &["slot"]),
            table_type(1, &["c", "b", "Table"], &["slot"]),
        ],
        vec![
            unit_fun(1, &["c", "a", "foo"]),
            unit_fun(2, &["c", "b", "bar"]),
            table_initializer(
                20,
                &["c", "a", "A"],
                10,
                0,
                vec![fn_def_to_fn_ptr(fn_def_const(1))],
            ),
            table_initializer(
                21,
                &["c", "b", "B"],
                11,
                1,
                vec![fn_def_to_fn_ptr(fn_def_const(2))],
            ),
        ],
        vec![
            table_static(10, &["c", "a", "A"], 0, 20),
            table_static(11, &["c", "b", "B"], 1, 21),
        ],
    );
    let rows = discover_fnptr_field_families(&llbc);
    assert_eq!(
        family_members(&rows, "a::Table", "slot"),
        ["c::a::foo"],
        "a::Table.slot family: {rows:?}"
    );
    assert_eq!(
        family_members(&rows, "b::Table", "slot"),
        ["c::b::bar"],
        "b::Table.slot family: {rows:?}"
    );
    assert!(
        !rows.iter().any(|(path, _, _)| path == "Table"),
        "family key keeps the defining type path, not the leaf: {rows:?}"
    );
    assert!(
        super::fnptr_field_family_contains(&llbc, "a::Table", "slot"),
        "lookup uses the full key"
    );
    assert!(
        !super::fnptr_field_family_contains(&llbc, "Table", "slot"),
        "the leaf alone is not a family key"
    );
}

/// A static that stores `f` plus a runtime constructor that stores `g`
/// closes the family over both (`s_pbc.descriptions` is the union).
#[test]
fn fnptr_field_family_unions_static_and_runtime_stores() {
    let llbc = fnptr_family_llbc(
        vec![table_type(0, &["c", "mod", "Table"], &["slot"])],
        vec![
            unit_fun(1, &["c", "mod", "f"]),
            unit_fun(2, &["c", "mod", "g"]),
            table_initializer(
                20,
                &["c", "mod", "TABLE"],
                10,
                0,
                vec![fn_def_to_fn_ptr(fn_def_const(1))],
            ),
            table_runtime_constructor(
                21,
                &["c", "mod", "make"],
                0,
                vec![fn_def_to_fn_ptr(fn_def_const(2))],
            ),
        ],
        vec![table_static(10, &["c", "mod", "TABLE"], 0, 20)],
    );
    let rows = discover_fnptr_field_families(&llbc);
    assert_eq!(
        family_members(&rows, "mod::Table", "slot"),
        ["c::mod::f", "c::mod::g"],
        "static f and runtime g: {rows:?}"
    );
}

/// A runtime store of a parameter with no Regular call site is not a
/// recoverable FunDecl, so the family is unpublished even when a static
/// also stores `f`.
#[test]
fn fnptr_field_family_unpublished_when_a_store_is_not_a_fndef() {
    let table = adt_ty(0);
    let table_ptr = serde_json::json!({"RawPtr": [table.clone(), "Mut"]});
    let fn_ty = fnptr_ty();
    let field_place = serde_json::json!({
        "kind": {"Projection": [
            {"kind": {"Projection": [
                {"kind": {"Local": 1}, "ty": table_ptr.clone()},
                "Deref"
            ]}, "ty": table.clone()},
            {"Field": [null, 0]}
        ]},
        "ty": fn_ty.clone()
    });
    let poison = serde_json::json!({
        "def_id": 21,
        "item_meta": item_meta_json(&["c", "mod", "install"], "", true),
        "signature": mir_json::signature(
            serde_json::json!([table_ptr.clone(), fn_ty.clone()]),
            unit_ty(),
        ),
        "src": "Normal",
        "body": mir_json::unstructured(
            span_json(),
            2,
            serde_json::json!([
                local_ty(0, &unit_ty()),
                local_ty(1, &table_ptr),
                local_ty(2, &fn_ty)
            ]),
            serde_json::json!([mir_json::block(
                span_json(),
                serde_json::json!([serde_json::json!({
                    "span": span_json(),
                    "kind": {"Assign": [field_place, serde_json::json!({"Use": [move_local(2, &fn_ty), "No"]})]}
                })]),
                "Return",
            )]),
        ),
    });
    let llbc = fnptr_family_llbc(
        vec![table_type(0, &["c", "mod", "Table"], &["slot"])],
        vec![
            unit_fun(1, &["c", "mod", "f"]),
            table_initializer(
                20,
                &["c", "mod", "TABLE"],
                10,
                0,
                vec![fn_def_to_fn_ptr(fn_def_const(1))],
            ),
            poison,
        ],
        vec![table_static(10, &["c", "mod", "TABLE"], 0, 20)],
    );
    let rows = discover_fnptr_field_families(&llbc);
    assert!(
        family_members(&rows, "mod::Table", "slot").is_empty(),
        "a parameter store unpublishes the family: {rows:?}"
    );
    assert!(
        !super::fnptr_field_family_contains(&llbc, "mod::Table", "slot"),
        "fnptr_struct_field_target must not name an unknown family"
    );
    let body = llbc
        .fn_by_id(21)
        .and_then(|fd| fd.unstructured_shared())
        .expect("install body");
    let place: Place = serde_json::from_value(field_place).expect("field place");
    assert_eq!(fnptr_struct_field_target(&llbc, &body, &place), None);
    assert_eq!(
        fnptr_stored_field_target(&llbc, &body, &place),
        Some(("mod::Table".to_string(), "slot".to_string()))
    );
}

fn fnptr_field_place(
    local: u64,
    ptr_ty: &serde_json::Value,
    struct_ty: serde_json::Value,
) -> serde_json::Value {
    serde_json::json!({
        "kind": {"Projection": [
            {"kind": {"Projection": [
                {"kind": {"Local": local}, "ty": ptr_ty.clone()},
                "Deref"
            ]}, "ty": struct_ty},
            {"Field": [null, 0]}
        ]},
        "ty": fnptr_ty()
    })
}

/// Assigning another struct's FnPtr field is that field's FunDecl set
/// (`FunctionReprBase.call` unions `s_pbc.descriptions`), not an unknown
/// store.
#[test]
fn fnptr_field_family_unions_copy_of_another_struct_fnptr_field() {
    let src = adt_ty(0);
    let dest = adt_ty(1);
    let src_ptr = serde_json::json!({"RawPtr": [src.clone(), "Const"]});
    let dest_ptr = serde_json::json!({"RawPtr": [dest.clone(), "Mut"]});
    let copy = serde_json::json!({
        "def_id": 21,
        "item_meta": item_meta_json(&["c", "mod", "copy_slot"], "", true),
        "signature": mir_json::signature(
            serde_json::json!([src_ptr.clone(), dest_ptr.clone()]),
            unit_ty(),
        ),
        "src": "Normal",
        "body": mir_json::unstructured(
            span_json(),
            2,
            serde_json::json!([
                local_ty(0, &unit_ty()),
                local_ty(1, &src_ptr),
                local_ty(2, &dest_ptr)
            ]),
            serde_json::json!([mir_json::block(
                span_json(),
                serde_json::json!([serde_json::json!({
                    "span": span_json(),
                    "kind": {"Assign": [
                        fnptr_field_place(2, &dest_ptr, dest),
                        serde_json::json!({"Use": [
                            {"Read": fnptr_field_place(1, &src_ptr, src)},
                            "No"
                        ]})
                    ]}
                })]),
                "Return",
            )]),
        ),
    });
    let llbc = fnptr_family_llbc(
        vec![
            table_type(0, &["c", "mod", "Src"], &["slot"]),
            table_type(1, &["c", "mod", "Dest"], &["slot"]),
        ],
        vec![
            unit_fun(1, &["c", "mod", "f"]),
            table_initializer(
                20,
                &["c", "mod", "SRC"],
                10,
                0,
                vec![fn_def_to_fn_ptr(fn_def_const(1))],
            ),
            copy,
        ],
        vec![table_static(10, &["c", "mod", "SRC"], 0, 20)],
    );
    let rows = discover_fnptr_field_families(&llbc);
    assert_eq!(
        family_members(&rows, "mod::Src", "slot"),
        ["c::mod::f"],
        "source family stays the stored FunDecl: {rows:?}"
    );
    assert_eq!(
        family_members(&rows, "mod::Dest", "slot"),
        ["c::mod::f"],
        "dest family unions the source field's FunDecls: {rows:?}"
    );
}

/// A copy of a field that itself has an unknown store is unknown
/// (`graphanalyze.py` `graphs is None`).
#[test]
fn fnptr_field_family_unpublished_when_copied_source_is_unknown() {
    let src = adt_ty(0);
    let dest = adt_ty(1);
    let src_ptr = serde_json::json!({"RawPtr": [src.clone(), "Mut"]});
    let dest_ptr = serde_json::json!({"RawPtr": [dest.clone(), "Mut"]});
    let fn_ty = fnptr_ty();
    let poison = serde_json::json!({
        "def_id": 21,
        "item_meta": item_meta_json(&["c", "mod", "install"], "", true),
        "signature": mir_json::signature(
            serde_json::json!([src_ptr.clone(), fn_ty.clone()]),
            unit_ty(),
        ),
        "src": "Normal",
        "body": mir_json::unstructured(
            span_json(),
            2,
            serde_json::json!([
                local_ty(0, &unit_ty()),
                local_ty(1, &src_ptr),
                local_ty(2, &fn_ty)
            ]),
            serde_json::json!([mir_json::block(
                span_json(),
                serde_json::json!([serde_json::json!({
                    "span": span_json(),
                    "kind": {"Assign": [
                        fnptr_field_place(1, &src_ptr, src.clone()),
                        serde_json::json!({"Use": [move_local(2, &fn_ty), "No"]})
                    ]}
                })]),
                "Return",
            )]),
        ),
    });
    let copy = serde_json::json!({
        "def_id": 22,
        "item_meta": item_meta_json(&["c", "mod", "copy_slot"], "", true),
        "signature": mir_json::signature(
            serde_json::json!([src_ptr.clone(), dest_ptr.clone()]),
            unit_ty(),
        ),
        "src": "Normal",
        "body": mir_json::unstructured(
            span_json(),
            2,
            serde_json::json!([
                local_ty(0, &unit_ty()),
                local_ty(1, &src_ptr),
                local_ty(2, &dest_ptr)
            ]),
            serde_json::json!([mir_json::block(
                span_json(),
                serde_json::json!([serde_json::json!({
                    "span": span_json(),
                    "kind": {"Assign": [
                        fnptr_field_place(2, &dest_ptr, dest),
                        serde_json::json!({"Use": [
                            {"Read": fnptr_field_place(1, &src_ptr, src)},
                            "No"
                        ]})
                    ]}
                })]),
                "Return",
            )]),
        ),
    });
    let llbc = fnptr_family_llbc(
        vec![
            table_type(0, &["c", "mod", "Src"], &["slot"]),
            table_type(1, &["c", "mod", "Dest"], &["slot"]),
        ],
        vec![
            unit_fun(1, &["c", "mod", "f"]),
            table_initializer(
                20,
                &["c", "mod", "SRC"],
                10,
                0,
                vec![fn_def_to_fn_ptr(fn_def_const(1))],
            ),
            poison,
            copy,
        ],
        vec![table_static(10, &["c", "mod", "SRC"], 0, 20)],
    );
    let rows = discover_fnptr_field_families(&llbc);
    assert!(
        family_members(&rows, "mod::Src", "slot").is_empty(),
        "unknown parameter store unpublishes the source: {rows:?}"
    );
    assert!(
        family_members(&rows, "mod::Dest", "slot").is_empty(),
        "copy of an unknown source unpublishes the dest: {rows:?}"
    );
}

/// A diamond that assigns `f` / `g` to one local then Aggregates that
/// local publishes the union. Last-write-wins in physical block order
/// would keep only `g`.
#[test]
fn fnptr_field_family_unions_diamond_local_assigns() {
    let struct_ty = adt_ty(0);
    let fn_ty = fnptr_ty();
    let bool_ty = serde_json::json!({"Scalar": "Bool"});
    let diamond = serde_json::json!({
        "def_id": 20,
        "item_meta": item_meta_json(&["c", "mod", "make"], "", true),
        "signature": mir_json::signature(serde_json::json!([bool_ty.clone()]), struct_ty.clone()),
        "src": "Normal",
        "body": mir_json::unstructured(
            span_json(),
            1,
            serde_json::json!([
                local_ty(0, &struct_ty),
                local_ty(1, &bool_ty),
                local_ty(2, &fn_ty)
            ]),
            serde_json::json!([
                mir_json::block(
                    span_json(),
                    serde_json::json!([]),
                    serde_json::json!({"Switch": {
                        "discr": {"Read": typed_local(1, &bool_ty)},
                        "targets": {"If": [1, 2]}
                    }}),
                ),
                mir_json::block(
                    span_json(),
                    serde_json::json!([assign_local(2, &fn_ty, fn_def_to_fn_ptr(fn_def_const(1)))]),
                    serde_json::json!({"Goto": {"target": 3}}),
                ),
                mir_json::block(
                    span_json(),
                    serde_json::json!([assign_local(2, &fn_ty, fn_def_to_fn_ptr(fn_def_const(2)))]),
                    serde_json::json!({"Goto": {"target": 3}}),
                ),
                mir_json::block(
                    span_json(),
                    serde_json::json!([assign_local(
                        0,
                        &struct_ty,
                        serde_json::json!({"Aggregate": [{"Adt": [0, null]}, [
                            move_local(2, &fn_ty)
                        ]]})
                    )]),
                    "Return",
                ),
            ]),
        ),
    });
    let llbc = fnptr_family_llbc(
        vec![table_type(0, &["c", "mod", "Table"], &["slot"])],
        vec![
            unit_fun(1, &["c", "mod", "f"]),
            unit_fun(2, &["c", "mod", "g"]),
            diamond,
        ],
        vec![],
    );
    let rows = discover_fnptr_field_families(&llbc);
    assert_eq!(
        family_members(&rows, "mod::Table", "slot"),
        ["c::mod::f", "c::mod::g"],
        "diamond union of f and g: {rows:?}"
    );
}

fn table_param_constructor(def_id: u64, path: &[&str], type_id: u64) -> serde_json::Value {
    let struct_ty = adt_ty(type_id);
    let fn_ty = fnptr_ty();
    serde_json::json!({
        "def_id": def_id,
        "item_meta": item_meta_json(path, "", true),
        "signature": mir_json::signature(serde_json::json!([fn_ty.clone()]), struct_ty.clone()),
        "src": "Normal",
        "body": mir_json::unstructured(
            span_json(),
            1,
            serde_json::json!([
                local_ty(0, &struct_ty),
                local_ty(1, &fn_ty)
            ]),
            serde_json::json!([mir_json::block(
                span_json(),
                serde_json::json!([assign_local(
                    0,
                    &struct_ty,
                    serde_json::json!({"Aggregate": [{"Adt": [type_id, null]}, [
                        move_local(1, &fn_ty)
                    ]]})
                )]),
                "Return",
            )]),
        ),
    })
}

fn call_ctor_with_fn(
    def_id: u64,
    path: &[&str],
    ctor_id: u64,
    stored_fun: u64,
    type_id: u64,
) -> serde_json::Value {
    let struct_ty = adt_ty(type_id);
    let fn_ty = fnptr_ty();
    serde_json::json!({
        "def_id": def_id,
        "item_meta": item_meta_json(path, "", true),
        "signature": mir_json::signature(serde_json::json!([]), unit_ty()),
        "src": "Normal",
        "body": mir_json::unstructured(
            span_json(),
            0,
            serde_json::json!([
                local_ty(0, &unit_ty()),
                local_ty(1, &fn_ty),
                local_ty(2, &struct_ty)
            ]),
            serde_json::json!([
                mir_json::block(
                    span_json(),
                    serde_json::json!([assign_local(
                        1,
                        &fn_ty,
                        fn_def_to_fn_ptr(fn_def_const(stored_fun))
                    )]),
                    mir_json::call(
                        mir_json::fun(&ctor_id, empty_generics()),
                        serde_json::json!([move_local(1, &fn_ty)]),
                        typed_local(2, &struct_ty),
                        1,
                        1,
                    ),
                ),
                mir_json::block(span_json(), serde_json::json!([]), "Return"),
            ]),
        ),
    })
}

/// A constructor that stores its fn-pointer parameter closes the family
/// over FunDecls passed at Regular call sites (`FunctionDesc.pycall`
/// unions arguments over call sites). A Dynamic read+call through the
/// field follows both members (`FunctionReprBase.call` `c_graphs`).
#[test]
fn fnptr_field_family_unions_constructor_parameter_call_sites() {
    let table = adt_ty(0);
    let table_ptr = serde_json::json!({"RawPtr": [table.clone(), "Const"]});
    let fn_ty = fnptr_ty();
    let field_place = serde_json::json!({
        "kind": {"Projection": [
            {"kind": {"Projection": [
                {"kind": {"Local": 1}, "ty": table_ptr.clone()},
                "Deref"
            ]}, "ty": table},
            {"Field": [null, 0]}
        ]},
        "ty": fn_ty.clone()
    });
    let harvested = dynamic_call_fun(
        30,
        &["c", "mod", "harvested_caller"],
        vec![assign_local(
            2,
            &fn_ty,
            serde_json::json!({"Use": [{"Read": field_place}, "No"]}),
        )],
        copy_local(2, &fn_ty),
        vec![
            local_ty(0, &unit_ty()),
            local_ty(1, &table_ptr),
            local_ty(2, &fn_ty),
        ],
        1,
        vec![table_ptr],
    );
    let llbc = fnptr_family_llbc(
        vec![table_type(0, &["c", "mod", "Table"], &["slot"])],
        vec![
            unit_fun(1, &["c", "mod", "f"]),
            unit_fun(2, &["c", "mod", "g"]),
            table_param_constructor(21, &["c", "mod", "make"], 0),
            call_ctor_with_fn(22, &["c", "mod", "call_f"], 21, 1, 0),
            call_ctor_with_fn(23, &["c", "mod", "call_g"], 21, 2, 0),
            harvested,
        ],
        vec![],
    );
    let rows = discover_fnptr_field_families(&llbc);
    assert_eq!(
        family_members(&rows, "mod::Table", "slot"),
        ["c::mod::f", "c::mod::g"],
        "constructor parameter call sites union f and g: {rows:?}"
    );
    let cg = crate::memory::gctransform::framework::build(&llbc);
    let harvested_callees = cg.callees.get(&30).expect("harvested caller");
    assert!(
        harvested_callees.contains(&1) && harvested_callees.contains(&2),
        "read+call through the field follows both members: {harvested_callees:?}"
    );
    assert!(
        !cg.indirect.contains(&30),
        "harvested Dynamic is analyze_indirect_call, not top_result"
    );
}

fn option_fn_table_type(
    def_id: u64,
    option_id: u64,
    path: &[&str],
    field: &str,
) -> serde_json::Value {
    serde_json::json!({
        "def_id": def_id,
        "item_meta": item_meta_json(path, "", true),
        "kind": {"Struct": [{
            "name": field,
            "ty": option_adt_node(option_id, fnptr_ty()),
            "attr_info": null
        }]}
    })
}

fn option_fn_field_setter(
    def_id: u64,
    path: &[&str],
    type_id: u64,
    option_id: u64,
) -> serde_json::Value {
    let struct_ty = adt_ty(type_id);
    let struct_ptr = serde_json::json!({"RawPtr": [struct_ty.clone(), "Mut"]});
    let fn_ty = fnptr_ty();
    let option_ty = option_adt_node(option_id, fn_ty.clone());
    let field_place = serde_json::json!({
        "kind": {"Projection": [
            {"kind": {"Projection": [
                {"kind": {"Local": 1}, "ty": struct_ptr.clone()},
                "Deref"
            ]}, "ty": struct_ty},
            {"Field": [null, 0]}
        ]},
        "ty": option_ty.clone()
    });
    serde_json::json!({
        "def_id": def_id,
        "item_meta": item_meta_json(path, "", true),
        "signature": mir_json::signature(
            serde_json::json!([struct_ptr.clone(), fn_ty.clone()]),
            unit_ty(),
        ),
        "src": "Normal",
        "body": mir_json::unstructured(
            span_json(),
            2,
            serde_json::json!([
                local_ty(0, &unit_ty()),
                local_ty(1, &struct_ptr),
                local_ty(2, &fn_ty)
            ]),
            serde_json::json!([mir_json::block(
                span_json(),
                serde_json::json!([{
                    "span": span_json(),
                    "kind": {"Assign": [field_place, {
                        "Aggregate": [{"Adt": [option_id, 1]}, [
                            move_local(2, &fn_ty)
                        ]]
                    }]}
                }]),
                "Return",
            )]),
        ),
    })
}

fn option_fn_none_init(
    def_id: u64,
    path: &[&str],
    type_id: u64,
    option_id: u64,
) -> serde_json::Value {
    let struct_ty = adt_ty(type_id);
    let option_ty = option_adt_node(option_id, fnptr_ty());
    let none = serde_json::json!({"Const": [{"Adt": [0]}, option_ty]});
    serde_json::json!({
        "def_id": def_id,
        "item_meta": item_meta_json(path, "", true),
        "signature": {"is_unsafe": false, "inputs": [], "output": struct_ty.clone()},
        "src": "Normal",
        "body": {"Unstructured": {
            "span": span_json(),
            "locals": {"arg_count": 0, "locals": [local_ty(0, &struct_ty)]},
            "body": [{
                "statements": [assign_local(
                    0,
                    &struct_ty,
                    serde_json::json!({"Aggregate": [{"Adt": [type_id, null]}, [none]]})
                )],
                "kind": "Regular",
                "terminator": {"span": span_json(), "kind": "Return"}
            }]
        }}
    })
}

fn call_option_fn_setter(
    def_id: u64,
    path: &[&str],
    setter_id: u64,
    stored_fun: u64,
    type_id: u64,
) -> serde_json::Value {
    let struct_ty = adt_ty(type_id);
    let struct_ptr = serde_json::json!({"RawPtr": [struct_ty.clone(), "Mut"]});
    let fn_ty = fnptr_ty();
    serde_json::json!({
        "def_id": def_id,
        "item_meta": item_meta_json(path, "", true),
        "signature": mir_json::signature(serde_json::json!([]), unit_ty()),
        "src": "Normal",
        "body": mir_json::unstructured(
            span_json(),
            0,
            serde_json::json!([
                local_ty(0, &unit_ty()),
                local_ty(1, &fn_ty),
                local_ty(2, &struct_ty),
                local_ty(3, &struct_ptr)
            ]),
            serde_json::json!([
                mir_json::block(
                    span_json(),
                    serde_json::json!([
                        assign_local(
                            1,
                            &fn_ty,
                            fn_def_to_fn_ptr(fn_def_const(stored_fun))
                        ),
                        assign_local(
                            3,
                            &struct_ptr,
                            serde_json::json!({"RawPtr": {
                                "place": typed_local(2, &struct_ty),
                                "kind": "Mut",
                                "ptr_metadata": null
                            }})
                        )
                    ]),
                    mir_json::call(
                        mir_json::fun(&setter_id, empty_generics()),
                        serde_json::json!([
                            move_local(3, &struct_ptr),
                            move_local(1, &fn_ty)
                        ]),
                        typed_local(0, &unit_ty()),
                        1,
                        1,
                    ),
                ),
                mir_json::block(span_json(), serde_json::json!([]), "Return"),
            ]),
        ),
    })
}

/// `Option<fn-ptr>` field: `Some(param)` stores union call sites;
/// `None` is `can_be_None` and does not Unknown-poison the family.
#[test]
fn fnptr_field_family_option_fn_some_and_none_do_not_poison() {
    let table = adt_ty(1);
    let table_ptr = serde_json::json!({"RawPtr": [table.clone(), "Const"]});
    let fn_ty = fnptr_ty();
    let option_ty = option_adt_node(0, fn_ty.clone());
    let option_field = serde_json::json!({
        "kind": {"Projection": [
            {"kind": {"Projection": [
                {"kind": {"Local": 1}, "ty": table_ptr.clone()},
                "Deref"
            ]}, "ty": table},
            {"Field": [null, 0]}
        ]},
        "ty": option_ty.clone()
    });
    let payload_place = serde_json::json!({
        "kind": {"Projection": [
            {"kind": {"Local": 2}, "ty": option_ty.clone()},
            {"Field": [1, 0]}
        ]},
        "ty": fn_ty.clone()
    });
    let harvested = dynamic_call_fun(
        30,
        &["c", "mod", "harvested_caller"],
        vec![
            assign_local(
                2,
                &option_ty,
                serde_json::json!({"Use": [{"Read": option_field}, "No"]}),
            ),
            assign_local(
                3,
                &fn_ty,
                serde_json::json!({"Use": [{"Read": payload_place}, "No"]}),
            ),
        ],
        copy_local(3, &fn_ty),
        vec![
            local_ty(0, &unit_ty()),
            local_ty(1, &table_ptr),
            local_ty(2, &option_ty),
            local_ty(3, &fn_ty),
        ],
        1,
        vec![table_ptr],
    );
    let llbc = fnptr_family_llbc(
        vec![
            option_enum(0),
            option_fn_table_type(1, 0, &["c", "mod", "Table"], "slot"),
        ],
        vec![
            unit_fun(1, &["c", "mod", "f"]),
            unit_fun(2, &["c", "mod", "g"]),
            option_fn_field_setter(21, &["c", "mod", "set_slot"], 1, 0),
            call_option_fn_setter(22, &["c", "mod", "call_f"], 21, 1, 1),
            call_option_fn_setter(23, &["c", "mod", "call_g"], 21, 2, 1),
            option_fn_none_init(24, &["c", "mod", "none_init"], 1, 0),
            harvested,
        ],
        vec![],
    );
    let mut inputs = collect_fnptr_family_inputs(&llbc);
    let (rows, nullable) = super::resolve_fnptr_field_sources(&inputs);
    let key = ("mod::Table".to_owned(), "slot".to_owned());
    assert!(nullable.contains(&key));
    // Local 2 copies the entire slot. Local 3 extracts its Some payload.
    // Both carry the same call targets, but only local 2 may carry None.
    let body = llbc.fn_by_id(30).unwrap().unstructured_transient().unwrap();
    let assigns = super::collect_local_assigns(&llbc, &body);
    for (local, ty, expected) in [(2, &option_ty, true), (3, &fn_ty, false)] {
        let mut copied = inputs.clone();
        let operand: Operand = serde_json::from_value(copy_local(local, ty)).unwrap();
        let source = super::FnPtrStoreCx::new(&llbc, 2, "dest")
            .with_body(body.clone())
            .of_operand(30, 1, &assigns, &operand);
        super::record_fnptr_store(
            &llbc,
            "mod::Other",
            "dest",
            source,
            &mut copied.stores,
            &mut Default::default(),
        );
        let (targets, may_be_none) = super::resolve_fnptr_field_sources(&copied);
        assert_eq!(
            family_members(&targets, "mod::Other", "dest"),
            ["c::mod::f", "c::mod::g"]
        );
        assert_eq!(
            may_be_none.contains(&("mod::Other".into(), "dest".into())),
            expected
        );
    }
    inputs
        .stores
        .retain(|store| !matches!(store, super::FieldStore::Absent { .. }));
    let (present_rows, present_nullable) = super::resolve_fnptr_field_sources(&inputs);
    assert_eq!(present_rows, rows);
    assert!(!present_nullable.contains(&key));
    assert_eq!(
        family_members(&rows, "mod::Table", "slot"),
        ["c::mod::f", "c::mod::g"],
        "Some(param) call sites union f and g; None does not poison: {rows:?}"
    );
    let cg = crate::memory::gctransform::framework::build(&llbc);
    let harvested_callees = cg.callees.get(&30).expect("harvested caller");
    assert!(
        harvested_callees.contains(&1) && harvested_callees.contains(&2),
        "Option unwrap + call follows both members: {harvested_callees:?}"
    );
}

/// Copy of a FnPtr field into another struct (a closure env capture)
/// aliases the source family; it does not Unknown-poison the dest.
#[test]
fn fnptr_field_family_alias_copy_does_not_poison() {
    let table = adt_ty(0);
    let env = adt_ty(1);
    let table_ptr = serde_json::json!({"RawPtr": [table.clone(), "Const"]});
    let env_ptr = serde_json::json!({"RawPtr": [env.clone(), "Mut"]});
    let fn_ty = fnptr_ty();
    let src_field = serde_json::json!({
        "kind": {"Projection": [
            {"kind": {"Projection": [
                {"kind": {"Local": 1}, "ty": table_ptr.clone()},
                "Deref"
            ]}, "ty": table},
            {"Field": [null, 0]}
        ]},
        "ty": fn_ty.clone()
    });
    let dest_field = serde_json::json!({
        "kind": {"Projection": [
            {"kind": {"Projection": [
                {"kind": {"Local": 2}, "ty": env_ptr.clone()},
                "Deref"
            ]}, "ty": env},
            {"Field": [null, 0]}
        ]},
        "ty": fn_ty.clone()
    });
    let copier = serde_json::json!({
        "def_id": 22,
        "item_meta": item_meta_json(&["c", "mod", "capture"], "", true),
        "signature": mir_json::signature(
            serde_json::json!([table_ptr.clone(), env_ptr.clone()]),
            unit_ty(),
        ),
        "src": "Normal",
        "body": mir_json::unstructured(
            span_json(),
            2,
            serde_json::json!([
                local_ty(0, &unit_ty()),
                local_ty(1, &table_ptr),
                local_ty(2, &env_ptr)
            ]),
            serde_json::json!([mir_json::block(
                span_json(),
                serde_json::json!([{
                    "span": span_json(),
                    "kind": {"Assign": [dest_field, {"Use": [{"Read": src_field}, "No"]}]}
                }]),
                "Return",
            )]),
        ),
    });
    let env_type = serde_json::json!({
        "def_id": 1,
        "item_meta": item_meta_json(&["c", "mod", "Env"], "", true),
        "kind": {"Struct": [{
            "name": "_0",
            "is_positional": true,
            "ty": fn_ty,
            "attr_info": null
        }]}
    });
    let llbc = fnptr_family_llbc(
        vec![table_type(0, &["c", "mod", "Table"], &["slot"]), env_type],
        vec![
            unit_fun(2, &["c", "mod", "f"]),
            unit_fun(3, &["c", "mod", "g"]),
            table_initializer(
                20,
                &["c", "mod", "TABLE"],
                10,
                0,
                vec![fn_def_to_fn_ptr(fn_def_const(2))],
            ),
            table_runtime_constructor(
                21,
                &["c", "mod", "make"],
                0,
                vec![fn_def_to_fn_ptr(fn_def_const(3))],
            ),
            copier,
        ],
        vec![table_static(10, &["c", "mod", "TABLE"], 0, 20)],
    );
    let rows = discover_fnptr_field_families(&llbc);
    assert_eq!(
        family_members(&rows, "mod::Table", "slot"),
        ["c::mod::f", "c::mod::g"],
        "source slot family: {rows:?}"
    );
    assert_eq!(
        family_members(&rows, "mod::Env", "__pos_0"),
        ["c::mod::f", "c::mod::g"],
        "capture aliases the source slot: {rows:?}"
    );
}

/// A Dynamic call through a tuple/closure Aggregate of a harvested slot
/// names the source field (`FunctionReprBase.call` `s_pbc.descriptions`).
#[test]
fn fnptr_field_under_use_walks_capture_aggregate_to_source_slot() {
    let table = adt_ty(0);
    let env = adt_ty(1);
    let table_ptr = serde_json::json!({"RawPtr": [table.clone(), "Const"]});
    let fn_ty = fnptr_ty();
    let src_field = serde_json::json!({
        "kind": {"Projection": [
            {"kind": {"Projection": [
                {"kind": {"Local": 1}, "ty": table_ptr.clone()},
                "Deref"
            ]}, "ty": table},
            {"Field": [null, 0]}
        ]},
        "ty": fn_ty.clone()
    });
    let env_field = serde_json::json!({
        "kind": {"Projection": [
            {"kind": {"Local": 3}, "ty": env.clone()},
            {"Field": [null, 0]}
        ]},
        "ty": fn_ty.clone()
    });
    let harvested = dynamic_call_fun(
        30,
        &["c", "mod", "captured_caller"],
        vec![
            assign_local(
                2,
                &fn_ty,
                serde_json::json!({"Use": [{"Read": src_field}, "No"]}),
            ),
            assign_local(
                3,
                &env,
                serde_json::json!({"Aggregate": [{"Adt": [1, null]}, [
                    copy_local(2, &fn_ty)
                ]]}),
            ),
            assign_local(
                4,
                &fn_ty,
                serde_json::json!({"Use": [{"Read": env_field}, "No"]}),
            ),
        ],
        copy_local(4, &fn_ty),
        vec![
            local_ty(0, &unit_ty()),
            local_ty(1, &table_ptr),
            local_ty(2, &fn_ty),
            local_ty(3, &env),
            local_ty(4, &fn_ty),
        ],
        1,
        vec![table_ptr],
    );
    let env_type = serde_json::json!({
        "def_id": 1,
        "item_meta": item_meta_json(&["c", "mod", "Env"], "", true),
        "src": {"Closure": {
            "kind": "FnOnce",
            "closure_body_id": null,
            "fn_mut_impl_id": null
        }},
        "kind": {"Struct": [{
            "name": null,
            "ty": fn_ty,
            "attr_info": null
        }]}
    });
    let llbc = fnptr_family_llbc(
        vec![table_type(0, &["c", "mod", "Table"], &["slot"]), env_type],
        vec![
            unit_fun(2, &["c", "mod", "f"]),
            unit_fun(3, &["c", "mod", "g"]),
            table_initializer(
                20,
                &["c", "mod", "TABLE"],
                10,
                0,
                vec![fn_def_to_fn_ptr(fn_def_const(2))],
            ),
            table_runtime_constructor(
                21,
                &["c", "mod", "make"],
                0,
                vec![fn_def_to_fn_ptr(fn_def_const(3))],
            ),
            harvested,
        ],
        vec![table_static(10, &["c", "mod", "TABLE"], 0, 20)],
    );
    let fd = llbc.fn_by_id(30).expect("captured caller");
    let body = fd.unstructured_shared().expect("body");
    let call = unique_dynamic_call(&llbc, &body).expect("dynamic call");
    let CallFunc::Dynamic(op, _) = &call.func else {
        panic!("expected Dynamic, got {:?}", call.func);
    };
    let target = fnptr_struct_field_target(&llbc, &body, operand_place(op).expect("place"));
    assert_eq!(
        target
            .as_ref()
            .map(|(path, field)| (path.as_str(), field.as_str())),
        Some(("mod::Table", "slot")),
        "capture Dynamic names the source slot, not the env field: {target:?}"
    );
}

/// Closure env of a `Ref` of an `Option<fn>` payload aliases the source
/// field (`FunctionDesc` of that PBC).
#[test]
fn fnptr_field_family_follows_ref_of_option_payload_into_closure_env() {
    let table = adt_ty(1);
    let env = adt_ty(2);
    let table_ptr = serde_json::json!({"RawPtr": [table.clone(), "Const"]});
    let fn_ty = fnptr_ty();
    let fn_ref = serde_json::json!({"Ref": ["Erased", fn_ty.clone(), "Shared"]});
    let option_ty = option_adt_node(0, fn_ty.clone());
    let option_field = serde_json::json!({
        "kind": {"Projection": [
            {"kind": {"Projection": [
                {"kind": {"Local": 1}, "ty": table_ptr.clone()},
                "Deref"
            ]}, "ty": table},
            {"Field": [null, 0]}
        ]},
        "ty": option_ty.clone()
    });
    let payload_place = serde_json::json!({
        "kind": {"Projection": [
            {"kind": {"Local": 2}, "ty": option_ty.clone()},
            {"Field": [1, 0]}
        ]},
        "ty": fn_ty.clone()
    });
    let capture = serde_json::json!({
        "def_id": 30,
        "item_meta": item_meta_json(&["c", "mod", "capture_ref"], "", true),
        "signature": mir_json::signature(serde_json::json!([table_ptr.clone()]), unit_ty()),
        "src": "Normal",
        "body": mir_json::unstructured(
            span_json(),
            1,
            serde_json::json!([
                local_ty(0, &unit_ty()),
                local_ty(1, &table_ptr),
                local_ty(2, &option_ty),
                local_ty(3, &fn_ty),
                local_ty(4, &fn_ref),
                local_ty(5, &env)
            ]),
            serde_json::json!([mir_json::block(
                span_json(),
                serde_json::json!([
                    assign_local(
                        2,
                        &option_ty,
                        serde_json::json!({"Use": [{"Read": option_field}, "No"]}),
                    ),
                    assign_local(
                        3,
                        &fn_ty,
                        serde_json::json!({"Use": [{"Read": payload_place}, "No"]}),
                    ),
                    assign_local(4, &fn_ref, ref_rvalue(typed_local(3, &fn_ty), "Shared")),
                    assign_local(
                        5,
                        &env,
                        serde_json::json!({"Aggregate": [{"Adt": [2, null]}, [
                            move_local(4, &fn_ref)
                        ]]}),
                    )
                ]),
                "Return",
            )]),
        ),
    });
    let llbc = fnptr_family_llbc(
        vec![
            option_enum(0),
            option_fn_table_type(1, 0, &["c", "mod", "Table"], "slot"),
            closure_env_type(2, &["c", "mod", "Env"], 99, &fn_ref),
        ],
        vec![
            unit_fun(3, &["c", "mod", "f"]),
            unit_fun(4, &["c", "mod", "g"]),
            option_fn_field_setter(21, &["c", "mod", "set_slot"], 1, 0),
            call_option_fn_setter(22, &["c", "mod", "call_f"], 21, 3, 1),
            call_option_fn_setter(23, &["c", "mod", "call_g"], 21, 4, 1),
            option_fn_none_init(24, &["c", "mod", "none_init"], 1, 0),
            capture,
        ],
        vec![],
    );
    let rows = discover_fnptr_field_families(&llbc);
    assert_eq!(
        family_members(&rows, "mod::Table", "slot"),
        ["c::mod::f", "c::mod::g"],
        "source Option slot family: {rows:?}"
    );
    assert_eq!(
        family_members(&rows, "mod::Env", "__pos_0"),
        ["c::mod::f", "c::mod::g"],
        "Ref of Option payload aliases the source slot: {rows:?}"
    );
}

/// Closure env of a builtin-Tuple payload aliases the source field
/// (`FunctionReprBase.call` `s_pbc.descriptions`).
#[test]
fn fnptr_field_family_follows_tuple_payload_into_closure_env() {
    let table = adt_ty(0);
    let env = adt_ty(1);
    let table_ptr = serde_json::json!({"RawPtr": [table.clone(), "Const"]});
    let fn_ty = fnptr_ty();
    let tuple_ty = serde_json::json!({"Adt": {
        "builtin": "Tuple",
        "generics": {
            "regions": [],
            "types": [fn_ty.clone()],
            "const_generics": [],
            "trait_refs": []
        }
    }});
    let src_field = serde_json::json!({
        "kind": {"Projection": [
            {"kind": {"Projection": [
                {"kind": {"Local": 1}, "ty": table_ptr.clone()},
                "Deref"
            ]}, "ty": table},
            {"Field": [null, 0]}
        ]},
        "ty": fn_ty.clone()
    });
    let tuple_payload = serde_json::json!({
        "kind": {"Projection": [
            {"kind": {"Local": 3}, "ty": tuple_ty.clone()},
            {"Field": [null, 0]}
        ]},
        "ty": fn_ty.clone()
    });
    let capture = serde_json::json!({
        "def_id": 30,
        "item_meta": item_meta_json(&["c", "mod", "capture_tuple"], "", true),
        "signature": mir_json::signature(serde_json::json!([table_ptr.clone()]), unit_ty()),
        "src": "Normal",
        "body": mir_json::unstructured(
            span_json(),
            1,
            serde_json::json!([
                local_ty(0, &unit_ty()),
                local_ty(1, &table_ptr),
                local_ty(2, &fn_ty),
                local_ty(3, &tuple_ty),
                local_ty(4, &fn_ty),
                local_ty(5, &env)
            ]),
            serde_json::json!([mir_json::block(
                span_json(),
                serde_json::json!([
                    assign_local(
                        2,
                        &fn_ty,
                        serde_json::json!({"Use": [{"Read": src_field}, "No"]}),
                    ),
                    assign_local(
                        3,
                        &tuple_ty,
                        serde_json::json!({"Aggregate": [
                            {"Adt": {"builtin": "Tuple", "generics": {
                                "regions": [],
                                "types": [fn_ty.clone()],
                                "const_generics": [],
                                "trait_refs": []
                            }}},
                            [move_local(2, &fn_ty)]
                        ]}),
                    ),
                    assign_local(
                        4,
                        &fn_ty,
                        serde_json::json!({"Use": [{"Read": tuple_payload}, "No"]}),
                    ),
                    assign_local(
                        5,
                        &env,
                        serde_json::json!({"Aggregate": [{"Adt": [1, null]}, [
                            move_local(4, &fn_ty)
                        ]]}),
                    )
                ]),
                "Return",
            )]),
        ),
    });
    let llbc = fnptr_family_llbc(
        vec![
            table_type(0, &["c", "mod", "Table"], &["slot"]),
            closure_env_type(1, &["c", "mod", "Env"], 99, &fn_ty),
        ],
        vec![
            unit_fun(2, &["c", "mod", "f"]),
            unit_fun(3, &["c", "mod", "g"]),
            table_initializer(
                20,
                &["c", "mod", "TABLE"],
                10,
                0,
                vec![fn_def_to_fn_ptr(fn_def_const(2))],
            ),
            table_runtime_constructor(
                21,
                &["c", "mod", "make"],
                0,
                vec![fn_def_to_fn_ptr(fn_def_const(3))],
            ),
            capture,
        ],
        vec![table_static(10, &["c", "mod", "TABLE"], 0, 20)],
    );
    let rows = discover_fnptr_field_families(&llbc);
    assert_eq!(
        family_members(&rows, "mod::Table", "slot"),
        ["c::mod::f", "c::mod::g"],
        "source slot family: {rows:?}"
    );
    assert_eq!(
        family_members(&rows, "mod::Env", "__pos_0"),
        ["c::mod::f", "c::mod::g"],
        "tuple payload aliases the source slot: {rows:?}"
    );
}

/// A closure body that calls a constructor with an env capture of the
/// enclosing function's Option<fn-ptr> parameter. `FlowContext.init_closure`
/// / `LOAD_DEREF` cells; `FunctionDesc.pycall` unions the enclosing sites.
/// `None` does not Unknown-poison (it contributes only nullability).
#[test]
fn fnptr_field_family_unions_closure_env_capture_of_enclosing_param() {
    let env = adt_ty(2);
    let fn_ty = fnptr_ty();
    let option_ty = option_adt_node(0, fn_ty.clone());
    let env_field = serde_json::json!({
        "kind": {"Projection": [
            {"kind": {"Local": 1}, "ty": env.clone()},
            {"Field": [null, 0]}
        ]},
        "ty": option_ty.clone()
    });
    let payload_place = serde_json::json!({
        "kind": {"Projection": [
            {"kind": {"Local": 2}, "ty": option_ty.clone()},
            {"Field": [1, 0]}
        ]},
        "ty": fn_ty.clone()
    });
    let closure_body = serde_json::json!({
        "def_id": 30,
        "item_meta": item_meta_json(&["c", "mod", "closure_body"], "", true),
        "signature": {
            "is_unsafe": false,
            "inputs": [env.clone()],
            "output": unit_ty()
        },
        "src": "Normal",
        "body": {"Unstructured": {
            "span": span_json(),
            "locals": {"arg_count": 1, "locals": [
                local_ty(0, &unit_ty()),
                local_ty(1, &env),
                local_ty(2, &option_ty),
                local_ty(3, &fn_ty),
                local_ty(4, &adt_ty(1))
            ]},
            "body": [
                {
                    "statements": [
                        assign_local(
                            2,
                            &option_ty,
                            serde_json::json!({"Use": [{"Read": env_field}, "No"]}),
                        ),
                        assign_local(
                            3,
                            &fn_ty,
                            serde_json::json!({"Use": [{"Read": payload_place}, "No"]}),
                        )
                    ],
                    "kind": "Regular",
                    "terminator": {"span": span_json(), "kind": {"Call": {
                        "call": {
                            "func": {"Regular": {
                                "kind": {"Fun": 21},
                                "generics": empty_generics()
                            }},
                            "args": [move_local(3, &fn_ty)]
                        },
                        "dest": typed_local(4, &adt_ty(1)),
                        "target": 1,
                        "on_unwind": 1
                    }}}
                },
                {
                    "statements": [],
                    "kind": "Regular",
                    "terminator": {"span": span_json(), "kind": "Return"}
                }
            ]
        }}
    });
    let enclosing = serde_json::json!({
        "def_id": 31,
        "item_meta": item_meta_json(&["c", "mod", "build"], "", true),
        "signature": {
            "is_unsafe": false,
            "inputs": [option_ty.clone()],
            "output": unit_ty()
        },
        "src": "Normal",
        "body": {"Unstructured": {
            "span": span_json(),
            "locals": {"arg_count": 1, "locals": [
                local_ty(0, &unit_ty()),
                local_ty(1, &option_ty),
                local_ty(2, &env)
            ]},
            "body": [{
                "statements": [assign_local(
                    2,
                    &env,
                    serde_json::json!({"Aggregate": [{"Adt": [2, null]}, [
                        move_local(1, &option_ty)
                    ]]}),
                )],
                "kind": "Regular",
                "terminator": {"span": span_json(), "kind": "Return"}
            }]
        }}
    });
    let llbc = fnptr_family_llbc(
        vec![
            option_enum(0),
            table_type(1, &["c", "mod", "Table"], &["slot"]),
            closure_env_type(2, &["c", "mod", "Env"], 30, &option_ty),
        ],
        vec![
            unit_fun(1, &["c", "mod", "f"]),
            unit_fun(2, &["c", "mod", "g"]),
            table_param_constructor(21, &["c", "mod", "make"], 1),
            call_ctor_with_fn(22, &["c", "mod", "call_g"], 21, 2, 1),
            closure_body,
            enclosing,
            call_option_fn_arg(32, &["c", "mod", "call_f"], 31, Some(1), 0),
            call_option_fn_arg(33, &["c", "mod", "call_none"], 31, None, 0),
        ],
        vec![],
    );
    let rows = discover_fnptr_field_families(&llbc);
    assert_eq!(
        family_members(&rows, "mod::Table", "slot"),
        ["c::mod::f", "c::mod::g"],
        "closure capture of enclosing Option param unions f; direct make unions g; None does not poison: {rows:?}"
    );
}

fn call_option_fn_arg(
    def_id: u64,
    path: &[&str],
    callee_id: u64,
    stored_fun: Option<u64>,
    option_id: u64,
) -> serde_json::Value {
    let fn_ty = fnptr_ty();
    let option_ty = option_adt_node(option_id, fn_ty.clone());
    let (prep, arg, extra_local) = match stored_fun {
        Some(fun) => (
            vec![
                assign_local(1, &fn_ty, fn_def_to_fn_ptr(fn_def_const(fun))),
                assign_local(
                    2,
                    &option_ty,
                    serde_json::json!({"Aggregate": [{"Adt": [option_id, 1]}, [
                        move_local(1, &fn_ty)
                    ]]}),
                ),
            ],
            move_local(2, &option_ty),
            Some(local_ty(2, &option_ty)),
        ),
        None => (
            vec![assign_local(
                1,
                &option_ty,
                serde_json::json!({"Aggregate": [{"Adt": [option_id, 0]}, []]}),
            )],
            move_local(1, &option_ty),
            None,
        ),
    };
    let mut locals = vec![local_ty(0, &unit_ty()), local_ty(1, &fn_ty)];
    if stored_fun.is_none() {
        locals[1] = local_ty(1, &option_ty);
    }
    if let Some(extra) = extra_local {
        locals.push(extra);
    }
    serde_json::json!({
        "def_id": def_id,
        "item_meta": item_meta_json(path, "", true),
        "signature": {
            "is_unsafe": false,
            "inputs": [],
            "output": unit_ty()
        },
        "src": "Normal",
        "body": {"Unstructured": {
            "span": span_json(),
            "locals": {"arg_count": 0, "locals": locals},
            "body": [
                {
                    "statements": prep,
                    "kind": "Regular",
                    "terminator": {"span": span_json(), "kind": {"Call": {
                        "call": {
                            "func": {"Regular": {
                                "kind": {"Fun": callee_id},
                                "generics": empty_generics()
                            }},
                            "args": [arg]
                        },
                        "dest": typed_local(0, &unit_ty()),
                        "target": 1,
                        "on_unwind": 1
                    }}}
                },
                {
                    "statements": [],
                    "kind": "Regular",
                    "terminator": {"span": span_json(), "kind": "Return"}
                }
            ]
        }}
    })
}

fn opaque_fun(
    def_id: u64,
    path: &[&str],
    inputs: Vec<serde_json::Value>,
    output: serde_json::Value,
) -> serde_json::Value {
    serde_json::json!({
        "def_id": def_id,
        "item_meta": item_meta_json(path, "", true),
        "signature": mir_json::signature(&inputs, &output),
        "src": "Normal",
        "body": "Opaque",
    })
}

/// Constructor stores live in one artefact and Regular call sites in
/// another (`FunctionDesc.pycall` unions arguments over the program).
#[test]
fn fnptr_field_family_unions_constructor_parameter_across_artefacts() {
    let ctor = fnptr_family_llbc(
        vec![table_type(0, &["c", "mod", "Table"], &["slot"])],
        vec![table_param_constructor(21, &["c", "mod", "make"], 0)],
        vec![],
    );
    let callers = fnptr_family_llbc(
        vec![table_type(0, &["c", "mod", "Table"], &["slot"])],
        vec![
            unit_fun(1, &["c", "mod", "f"]),
            unit_fun(2, &["c", "mod", "g"]),
            opaque_fun(21, &["c", "mod", "make"], vec![fnptr_ty()], adt_ty(0)),
            call_ctor_with_fn(22, &["c", "mod", "call_f"], 21, 1, 0),
            call_ctor_with_fn(23, &["c", "mod", "call_g"], 21, 2, 0),
        ],
        vec![],
    );
    let ctor_only = discover_fnptr_field_families(&ctor);
    assert!(
        family_members(&ctor_only, "mod::Table", "slot").is_empty(),
        "constructor artefact has no Regular call sites: {ctor_only:?}"
    );
    let mut inputs = collect_fnptr_family_inputs(&ctor);
    inputs.merge(collect_fnptr_family_inputs(&callers));
    let rows = resolve_fnptr_field_families(&inputs);
    assert_eq!(
        family_members(&rows, "mod::Table", "slot"),
        ["c::mod::f", "c::mod::g"],
        "call sites in the other artefact union f and g: {rows:?}"
    );
    let published = publish_fnptr_field_families_across(&[&ctor, &callers]);
    assert_eq!(
        family_members(&published, "mod::Table", "slot"),
        ["c::mod::f", "c::mod::g"]
    );
    assert_eq!(
        family_members(
            &discover_fnptr_field_families(&callers),
            "mod::Table",
            "slot"
        ),
        ["c::mod::f", "c::mod::g"],
        "seeded artefact sees the program-wide family"
    );
}

/// An Opaque TypeDecl in the importing artefact is the defining
/// artefact's Struct (`apply_published_structs`). A store of `f` into
/// `BuiltinActivation.run` there joins the program-wide family
/// (`CallControl.graphs_from` / `FunctionDesc` `s_PBC`).
#[test]
fn fnptr_field_family_unions_opaque_foreign_struct_store_across_artefacts() {
    let definer = fnptr_family_llbc(
        vec![table_type(
            0,
            &["c", "gateway", "BuiltinActivation"],
            &["run"],
        )],
        vec![],
        vec![],
    );
    let importer = fnptr_family_llbc(
        vec![opaque_table_type(0, &["c", "gateway", "BuiltinActivation"])],
        vec![
            unit_fun(1, &["c", "mod", "__run_put"]),
            table_initializer(
                20,
                &["c", "mod", "__pyre_activation_put"],
                10,
                0,
                vec![fn_def_to_fn_ptr(fn_def_const(1))],
            ),
        ],
        vec![table_static(
            10,
            &["c", "mod", "__pyre_activation_put"],
            0,
            20,
        )],
    );
    let importer_only = resolve_fnptr_field_families(&collect_fnptr_family_inputs(&importer));
    assert!(
        family_members(&importer_only, "gateway::BuiltinActivation", "run").is_empty(),
        "importing artefact has no Struct layout: {importer_only:?}"
    );
    let definer_only = resolve_fnptr_field_families(&collect_fnptr_family_inputs(&definer));
    assert!(
        family_members(&definer_only, "gateway::BuiltinActivation", "run").is_empty(),
        "defining artefact has no store: {definer_only:?}"
    );
    let published = publish_fnptr_field_families_across(&[&importer, &definer]);
    assert_eq!(
        family_members(&published, "gateway::BuiltinActivation", "run"),
        ["c::mod::__run_put"],
        "Opaque store plus defining layout unions __run_put: {published:?}"
    );
    let published_rev = publish_fnptr_field_families_across(&[&definer, &importer]);
    assert_eq!(
        family_members(&published_rev, "gateway::BuiltinActivation", "run"),
        ["c::mod::__run_put"],
        "family is order-independent: {published_rev:?}"
    );
    assert_eq!(
        family_members(
            &discover_fnptr_field_families(&importer),
            "gateway::BuiltinActivation",
            "run"
        ),
        ["c::mod::__run_put"],
        "seeded importer sees the program-wide family"
    );
}

fn dynamic_call_ctor_with_fn(
    def_id: u64,
    path: &[&str],
    ctor_id: u64,
    stored_fun: u64,
    type_id: u64,
) -> serde_json::Value {
    let struct_ty = adt_ty(type_id);
    let fn_ty = fnptr_ty();
    serde_json::json!({
        "def_id": def_id,
        "item_meta": item_meta_json(path, "", true),
        "signature": mir_json::signature(serde_json::json!([]), unit_ty()),
        "src": "Normal",
        "body": mir_json::unstructured(
            span_json(),
            0,
            serde_json::json!([
                local_ty(0, &unit_ty()),
                local_ty(1, &fn_ty),
                local_ty(2, &fn_ty),
                local_ty(3, &struct_ty)
            ]),
            serde_json::json!([
                mir_json::block(
                    span_json(),
                    serde_json::json!([
                        assign_local(1, &fn_ty, fn_def_to_fn_ptr(fn_def_const(ctor_id))),
                        assign_local(2, &fn_ty, fn_def_to_fn_ptr(fn_def_const(stored_fun)))
                    ]),
                    mir_json::call(
                        serde_json::json!({"Dynamic": [move_local(1, &fn_ty), {"regions": []}]}),
                        serde_json::json!([move_local(2, &fn_ty)]),
                        typed_local(3, &struct_ty),
                        1,
                        1,
                    ),
                ),
                mir_json::block(span_json(), serde_json::json!([]), "Return"),
            ]),
        ),
    })
}

/// Direct `make(f)` plus a Dynamic call of `make` through a closed fn
/// pointer with `g` unions both members (`FunctionDesc.pycall` /
/// `Bookkeeper.consider_call_site` of that `SomePBC`).
#[test]
fn fnptr_field_family_unions_resolvable_dynamic_call_of_constructor() {
    let llbc = fnptr_family_llbc(
        vec![table_type(0, &["c", "mod", "Table"], &["slot"])],
        vec![
            unit_fun(1, &["c", "mod", "f"]),
            unit_fun(2, &["c", "mod", "g"]),
            table_param_constructor(21, &["c", "mod", "make"], 0),
            call_ctor_with_fn(22, &["c", "mod", "call_f"], 21, 1, 0),
            dynamic_call_ctor_with_fn(23, &["c", "mod", "call_g_dyn"], 21, 2, 0),
        ],
        vec![],
    );
    let rows = discover_fnptr_field_families(&llbc);
    assert_eq!(
        family_members(&rows, "mod::Table", "slot"),
        ["c::mod::f", "c::mod::g"],
        "Regular make(f) and Dynamic make(g) union: {rows:?}"
    );
}

fn unresolvable_dynamic_taking_ctor_address(
    def_id: u64,
    path: &[&str],
    ctor_id: u64,
    stored_fun: u64,
    type_id: u64,
) -> serde_json::Value {
    let struct_ty = adt_ty(type_id);
    let fn_ty = fnptr_ty();
    serde_json::json!({
        "def_id": def_id,
        "item_meta": item_meta_json(path, "", true),
        "signature": mir_json::signature(serde_json::json!([fn_ty.clone()]), unit_ty()),
        "src": "Normal",
        "body": mir_json::unstructured(
            span_json(),
            1,
            serde_json::json!([
                local_ty(0, &unit_ty()),
                local_ty(1, &fn_ty),
                local_ty(2, &fn_ty),
                local_ty(3, &fn_ty),
                local_ty(4, &struct_ty)
            ]),
            serde_json::json!([
                mir_json::block(
                    span_json(),
                    serde_json::json!([
                        assign_local(2, &fn_ty, fn_def_to_fn_ptr(fn_def_const(ctor_id))),
                        assign_local(3, &fn_ty, fn_def_to_fn_ptr(fn_def_const(stored_fun)))
                    ]),
                    mir_json::call(
                        serde_json::json!({"Dynamic": [move_local(1, &fn_ty), {"regions": []}]}),
                        serde_json::json!([move_local(3, &fn_ty)]),
                        typed_local(4, &struct_ty),
                        1,
                        1,
                    ),
                ),
                mir_json::block(span_json(), serde_json::json!([]), "Return"),
            ]),
        ),
    })
}

/// Direct `make(f)` plus an unresolvable Dynamic call, with `make`
/// used as a value, cannot close over `f` (`SomePBC` of every
/// address-taken FunDecl).
#[test]
fn fnptr_field_family_unknown_when_unresolvable_dynamic_can_call_constructor() {
    let llbc = fnptr_family_llbc(
        vec![table_type(0, &["c", "mod", "Table"], &["slot"])],
        vec![
            unit_fun(1, &["c", "mod", "f"]),
            unit_fun(2, &["c", "mod", "g"]),
            table_param_constructor(21, &["c", "mod", "make"], 0),
            call_ctor_with_fn(22, &["c", "mod", "call_f"], 21, 1, 0),
            unresolvable_dynamic_taking_ctor_address(23, &["c", "mod", "poison"], 21, 2, 0),
        ],
        vec![],
    );
    let rows = discover_fnptr_field_families(&llbc);
    assert!(
        family_members(&rows, "mod::Table", "slot").is_empty(),
        "unresolvable Dynamic while make is a value unpublishes: {rows:?}"
    );
    assert!(
        !super::fnptr_field_family_contains(&llbc, "mod::Table", "slot"),
        "an incomplete input must not publish a smaller closed family"
    );
}

fn wrapper_reassign_then_ctor(
    def_id: u64,
    path: &[&str],
    ctor_id: u64,
    reassigned_fun: u64,
    type_id: u64,
) -> serde_json::Value {
    let struct_ty = adt_ty(type_id);
    let fn_ty = fnptr_ty();
    let bool_ty = serde_json::json!({"Scalar": "Bool"});
    serde_json::json!({
        "def_id": def_id,
        "item_meta": item_meta_json(path, "", true),
        "signature": mir_json::signature(
            serde_json::json!([bool_ty.clone(), fn_ty.clone()]),
            unit_ty(),
        ),
        "src": "Normal",
        "body": mir_json::unstructured(
            span_json(),
            2,
            serde_json::json!([
                local_ty(0, &unit_ty()),
                local_ty(1, &bool_ty),
                local_ty(2, &fn_ty),
                local_ty(3, &struct_ty)
            ]),
            serde_json::json!([
                mir_json::block(
                    span_json(),
                    serde_json::json!([]),
                    serde_json::json!({"Switch": {
                        "discr": {"Read": typed_local(1, &bool_ty)},
                        "targets": {"If": [1, 2]}
                    }}),
                ),
                mir_json::block(
                    span_json(),
                    serde_json::json!([assign_local(
                        2,
                        &fn_ty,
                        fn_def_to_fn_ptr(fn_def_const(reassigned_fun))
                    )]),
                    serde_json::json!({"Goto": {"target": 3}}),
                ),
                mir_json::block(
                    span_json(),
                    serde_json::json!([]),
                    serde_json::json!({"Goto": {"target": 3}}),
                ),
                mir_json::block(
                    span_json(),
                    serde_json::json!([]),
                    mir_json::call(
                        mir_json::fun(&ctor_id, empty_generics()),
                        serde_json::json!([move_local(2, &fn_ty)]),
                        typed_local(3, &struct_ty),
                        4,
                        4,
                    ),
                ),
                mir_json::block(span_json(), serde_json::json!([]), "Return"),
            ]),
        ),
    })
}

fn call_wrapper_with_fn(
    def_id: u64,
    path: &[&str],
    wrapper_id: u64,
    stored_fun: u64,
) -> serde_json::Value {
    let fn_ty = fnptr_ty();
    let bool_ty = serde_json::json!({"Scalar": "Bool"});
    serde_json::json!({
        "def_id": def_id,
        "item_meta": item_meta_json(path, "", true),
        "signature": mir_json::signature(serde_json::json!([]), unit_ty()),
        "src": "Normal",
        "body": mir_json::unstructured(
            span_json(),
            0,
            serde_json::json!([
                local_ty(0, &unit_ty()),
                local_ty(1, &fn_ty)
            ]),
            serde_json::json!([
                mir_json::block(
                    span_json(),
                    serde_json::json!([assign_local(
                        1,
                        &fn_ty,
                        fn_def_to_fn_ptr(fn_def_const(stored_fun))
                    )]),
                    mir_json::call(
                        mir_json::fun(&wrapper_id, empty_generics()),
                        serde_json::json!([
                                {"Const": [{"Bool": true}, bool_ty]},
                                move_local(1, &fn_ty)
                            ]),
                        typed_local(0, &unit_ty()),
                        1,
                        1,
                    ),
                ),
                mir_json::block(span_json(), serde_json::json!([]), "Return"),
            ]),
        ),
    })
}

/// A wrapper that receives `f`, conditionally does `f = g`, then calls
/// `make(f)` unions the incoming argument with the reassignment
/// (`RPythonAnnotator.mergeinputargs`).
#[test]
fn fnptr_field_family_unions_parameter_with_conditional_reassignment() {
    let llbc = fnptr_family_llbc(
        vec![table_type(0, &["c", "mod", "Table"], &["slot"])],
        vec![
            unit_fun(1, &["c", "mod", "f"]),
            unit_fun(2, &["c", "mod", "g"]),
            table_param_constructor(21, &["c", "mod", "make"], 0),
            wrapper_reassign_then_ctor(22, &["c", "mod", "wrapper"], 21, 2, 0),
            call_wrapper_with_fn(23, &["c", "mod", "call_wrapper"], 22, 1),
        ],
        vec![],
    );
    let rows = discover_fnptr_field_families(&llbc);
    assert_eq!(
        family_members(&rows, "mod::Table", "slot"),
        ["c::mod::f", "c::mod::g"],
        "incoming f and reassigned g: {rows:?}"
    );
}

fn forward_param_to_callees(
    def_id: u64,
    path: &[&str],
    callee_ids: &[u64],
    callee_output: &serde_json::Value,
) -> serde_json::Value {
    let fn_ty = fnptr_ty();
    let mut locals = vec![local_ty(0, &unit_ty()), local_ty(1, &fn_ty)];
    for i in 0..callee_ids.len() as u64 {
        locals.push(local_ty(2 + i, callee_output));
    }
    let mut blocks = Vec::new();
    for (i, callee_id) in callee_ids.iter().enumerate() {
        let i = i as u64;
        blocks.push(mir_json::block(
            span_json(),
            serde_json::json!([]),
            mir_json::call(
                mir_json::fun(&callee_id, empty_generics()),
                serde_json::json!([copy_local(1, &fn_ty)]),
                typed_local(2 + i, callee_output),
                i + 1,
                i + 1,
            ),
        ));
    }
    blocks.push(mir_json::block(
        span_json(),
        serde_json::json!([]),
        "Return",
    ));
    serde_json::json!({
        "def_id": def_id,
        "item_meta": item_meta_json(path, "", true),
        "signature": mir_json::signature(serde_json::json!([fn_ty]), unit_ty()),
        "src": "Normal",
        "body": mir_json::unstructured(span_json(), 1, &locals, &blocks),
    })
}

fn call_wrappers_with_fn(
    def_id: u64,
    path: &[&str],
    wrapper_ids: &[u64],
    stored_fun: u64,
) -> serde_json::Value {
    let fn_ty = fnptr_ty();
    let mut locals = vec![local_ty(0, &unit_ty()), local_ty(1, &fn_ty)];
    for i in 0..wrapper_ids.len() as u64 {
        locals.push(local_ty(2 + i, &unit_ty()));
    }
    let mut blocks = vec![mir_json::block(
        span_json(),
        serde_json::json!([assign_local(
            1,
            &fn_ty,
            fn_def_to_fn_ptr(fn_def_const(stored_fun))
        )]),
        mir_json::call(
            mir_json::fun(&wrapper_ids[0], empty_generics()),
            serde_json::json!([copy_local(1, &fn_ty)]),
            typed_local(2, &unit_ty()),
            1,
            1,
        ),
    )];
    for (i, wrapper_id) in wrapper_ids.iter().enumerate().skip(1) {
        let i = i as u64;
        blocks.push(mir_json::block(
            span_json(),
            serde_json::json!([]),
            mir_json::call(
                mir_json::fun(&wrapper_id, empty_generics()),
                serde_json::json!([copy_local(1, &fn_ty)]),
                typed_local(2 + i, &unit_ty()),
                i + 1,
                i + 1,
            ),
        ));
    }
    blocks.push(mir_json::block(
        span_json(),
        serde_json::json!([]),
        "Return",
    ));
    serde_json::json!({
        "def_id": def_id,
        "item_meta": item_meta_json(path, "", true),
        "signature": mir_json::signature(serde_json::json!([]), unit_ty()),
        "src": "Normal",
        "body": mir_json::unstructured(span_json(), 0, &locals, &blocks),
    })
}

/// A 25-layer diamond of wrappers (two callers per layer, 2^25 paths to
/// the constructor) closes over the one FunDecl constant at the top in
/// linear time (`RPythonAnnotator.complete` worklist, not a DFS of paths).
#[test]
fn fnptr_field_family_resolves_diamond_wrapper_chain_in_linear_time() {
    const LAYERS: usize = 25;
    let f_id = 1u64;
    let make_id = 2u64;
    let top_id = 3u64;
    let wrapper_id = |layer: usize, which: usize| 10 + (layer as u64) * 2 + (which as u64);
    let mut names = Vec::new();
    for layer in 0..LAYERS {
        for which in 0..2 {
            names.push(format!("w{layer:02}{}", if which == 0 { 'a' } else { 'b' }));
        }
    }
    let mut funs = vec![
        unit_fun(f_id, &["c", "mod", "f"]),
        table_param_constructor(make_id, &["c", "mod", "make"], 0),
    ];
    let table_ty = adt_ty(0);
    let unit = unit_ty();
    for layer in 0..LAYERS {
        let callees: Vec<u64> = if layer == 0 {
            vec![make_id]
        } else {
            vec![wrapper_id(layer - 1, 0), wrapper_id(layer - 1, 1)]
        };
        let output = if layer == 0 { &table_ty } else { &unit };
        for which in 0..2 {
            let name = &names[layer * 2 + which];
            funs.push(forward_param_to_callees(
                wrapper_id(layer, which),
                &["c", "mod", name],
                &callees,
                output,
            ));
        }
    }
    funs.push(call_wrappers_with_fn(
        top_id,
        &["c", "mod", "top"],
        &[wrapper_id(LAYERS - 1, 0), wrapper_id(LAYERS - 1, 1)],
        f_id,
    ));
    let llbc = fnptr_family_llbc(
        vec![table_type(0, &["c", "mod", "Table"], &["slot"])],
        funs,
        vec![],
    );
    let started = std::time::Instant::now();
    let rows = discover_fnptr_field_families(&llbc);
    let elapsed = started.elapsed();
    assert_eq!(
        family_members(&rows, "mod::Table", "slot"),
        ["c::mod::f"],
        "diamond chain closes over the top FunDecl: {rows:?}"
    );
    assert!(
        elapsed < std::time::Duration::from_secs(1),
        "diamond chain of {LAYERS} layers took {elapsed:?}"
    );
}

/// `a = phi(b, f)`, `b = phi(a, g)`: querying `a` then `b` from one
/// function still closes `b` over both FunDecls. Caching a cycle-cut
/// `ClosedCopy` on `b` while `a` is on the stack would keep only `g`.
#[test]
fn fnptr_field_family_unions_cyclic_local_phis_on_second_query() {
    let fn_ty = fnptr_ty();
    let table_a = adt_ty(0);
    let table_b = adt_ty(1);
    let cycle = serde_json::json!({
        "def_id": 23,
        "item_meta": item_meta_json(&["c", "mod", "cycle"], "", true),
        "signature": mir_json::signature(serde_json::json!([]), unit_ty()),
        "src": "Normal",
        "body": mir_json::unstructured(
            span_json(),
            0,
            serde_json::json!([
                local_ty(0, &unit_ty()),
                local_ty(1, &fn_ty),
                local_ty(2, &fn_ty),
                local_ty(3, &table_a),
                local_ty(4, &table_b)
            ]),
            serde_json::json!([
                mir_json::block(
                    span_json(),
                    serde_json::json!([
                        assign_local(1, &fn_ty, fn_def_to_fn_ptr(fn_def_const(1))),
                        assign_local(2, &fn_ty, fn_def_to_fn_ptr(fn_def_const(2))),
                        assign_local(
                            1,
                            &fn_ty,
                            serde_json::json!({"Use": [copy_local(2, &fn_ty), "No"]})
                        ),
                        assign_local(
                            2,
                            &fn_ty,
                            serde_json::json!({"Use": [copy_local(1, &fn_ty), "No"]})
                        )
                    ]),
                    mir_json::call(
                        mir_json::fun(21, empty_generics()),
                        serde_json::json!([copy_local(1, &fn_ty)]),
                        typed_local(3, &table_a),
                        1,
                        1,
                    ),
                ),
                mir_json::block(
                    span_json(),
                    serde_json::json!([]),
                    mir_json::call(
                        mir_json::fun(22, empty_generics()),
                        serde_json::json!([copy_local(2, &fn_ty)]),
                        typed_local(4, &table_b),
                        2,
                        2,
                    ),
                ),
                mir_json::block(span_json(), serde_json::json!([]), "Return"),
            ]),
        ),
    });
    let llbc = fnptr_family_llbc(
        vec![
            table_type(0, &["c", "mod", "TableA"], &["slot"]),
            table_type(1, &["c", "mod", "TableB"], &["slot"]),
        ],
        vec![
            unit_fun(1, &["c", "mod", "f"]),
            unit_fun(2, &["c", "mod", "g"]),
            table_param_constructor(21, &["c", "mod", "make_a"], 0),
            table_param_constructor(22, &["c", "mod", "make_b"], 1),
            cycle,
        ],
        vec![],
    );
    let rows = discover_fnptr_field_families(&llbc);
    assert_eq!(
        family_members(&rows, "mod::TableA", "slot"),
        ["c::mod::f", "c::mod::g"],
        "first query a unions f and g: {rows:?}"
    );
    assert_eq!(
        family_members(&rows, "mod::TableB", "slot"),
        ["c::mod::f", "c::mod::g"],
        "second query b must still include f: {rows:?}"
    );
}

fn unique_dynamic_call(llbc: &Llbc, body: &Unstructured) -> Option<CallPayload> {
    for bb in body.body() {
        if let Ok(TermKind::Call { call, .. }) = bb.term_ref(llbc)
            && matches!(call.func, CallFunc::Dynamic(_, _))
        {
            return Some(call.clone());
        }
    }
    None
}

fn dynamic_call_fun(
    def_id: u64,
    path: &[&str],
    statements: Vec<serde_json::Value>,
    dyn_operand: serde_json::Value,
    locals: Vec<serde_json::Value>,
    arg_count: u64,
    inputs: Vec<serde_json::Value>,
) -> serde_json::Value {
    serde_json::json!({
        "def_id": def_id,
        "item_meta": item_meta_json(path, "", true),
        "signature": mir_json::signature(&inputs, unit_ty()),
        "src": "Normal",
        "body": mir_json::unstructured(
            span_json(),
            &arg_count,
            &locals,
            serde_json::json!([
                mir_json::block(
                    span_json(),
                    &statements,
                    mir_json::call(
                        serde_json::json!({"Dynamic": [dyn_operand, {"regions": []}]}),
                        serde_json::json!([]),
                        typed_local(0, &unit_ty()),
                        1,
                        1,
                    ),
                ),
                mir_json::block(span_json(), serde_json::json!([]), "Return"),
            ]),
        ),
    })
}

/// A Dynamic call through a harvested FnPtr field is `analyze_indirect_call`
/// over the family members, not `graphs is None`.
#[test]
fn fnptr_field_dynamic_call_follows_family_members() {
    let table = adt_ty(0);
    let table_ptr = serde_json::json!({"RawPtr": [table.clone(), "Const"]});
    let fn_ty = fnptr_ty();
    let field_place = serde_json::json!({
        "kind": {"Projection": [
            {"kind": {"Projection": [
                {"kind": {"Local": 1}, "ty": table_ptr.clone()},
                "Deref"
            ]}, "ty": table},
            {"Field": [null, 0]}
        ]},
        "ty": fn_ty.clone()
    });
    let harvested = dynamic_call_fun(
        30,
        &["c", "mod", "harvested_caller"],
        vec![assign_local(
            2,
            &fn_ty,
            serde_json::json!({"Use": [{"Read": field_place}, "No"]}),
        )],
        copy_local(2, &fn_ty),
        vec![
            local_ty(0, &unit_ty()),
            local_ty(1, &table_ptr),
            local_ty(2, &fn_ty),
        ],
        1,
        vec![table_ptr],
    );
    let residual = dynamic_call_fun(
        31,
        &["c", "mod", "residual_caller"],
        vec![],
        copy_local(1, &fn_ty),
        vec![local_ty(0, &unit_ty()), local_ty(1, &fn_ty)],
        1,
        vec![fn_ty],
    );
    let llbc = fnptr_family_llbc(
        vec![table_type(0, &["c", "mod", "Table"], &["left", "right"])],
        vec![
            unit_fun(1, &["c", "mod", "foo"]),
            unit_fun(2, &["c", "mod", "bar"]),
            table_initializer(
                20,
                &["c", "mod", "TABLE"],
                10,
                0,
                vec![
                    fn_def_to_fn_ptr(fn_def_const(1)),
                    fn_def_to_fn_ptr(fn_def_const(2)),
                ],
            ),
            harvested,
            residual,
        ],
        vec![table_static(10, &["c", "mod", "TABLE"], 0, 20)],
    );
    let cg = crate::memory::gctransform::framework::build(&llbc);
    let harvested_callees = cg.callees.get(&30).expect("harvested caller");
    assert!(
        harvested_callees.contains(&1),
        "left stores foo: {harvested_callees:?}"
    );
    assert!(
        !harvested_callees.contains(&2),
        "right is a different slot: {harvested_callees:?}"
    );
    assert!(
        !cg.indirect.contains(&30),
        "harvested Dynamic is analyze_indirect_call, not top_result"
    );
    assert!(
        cg.indirect.contains(&31),
        "a Dynamic call through a non-harvested pointer stays unresolved"
    );
    let residual_callees = cg.callees.get(&31).cloned().unwrap_or_default();
    assert!(
        residual_callees.is_empty(),
        "non-harvested Dynamic has no family edges: {residual_callees:?}"
    );
}

/// `rpbc.py` `FunctionReprBase.call` — the family is the slot's value set.
/// A `BuiltinCode.fastfunc_2` field read (through `Option::Some`.0) is in
/// the family; a same-signature fn-pointer parameter is not.
#[test]
fn operand_reads_family_field_is_the_slot_not_the_signature() {
    let code_ty = adt_node(0);
    let option_ty = adt_node(1);
    let fn_ty = unit_fn_ptr();
    let ptr_ty = json!({"RawPtr": [code_ty.clone(), "Const"]});
    let llbc = llbc_with_types(
        "c",
        vec![
            json!({
                "def_id": 0,
                "item_meta": type_decl_meta(&["gateway", "BuiltinCode"]),
                "kind": {"Struct": [{
                    "name": "fastfunc_2",
                    "ty": option_ty.clone(),
                    "attr_info": null
                }]}
            }),
            option_enum(1),
        ],
        vec![],
    );
    let field_place = json!({
        "kind": {"Projection": [
            deref_place(1, &ptr_ty, &code_ty),
            {"Field": [null, 0]}
        ]},
        "ty": option_ty
    });
    let some_place = json!({
        "kind": {"Projection": [
            {
                "kind": {"Projection": [place_of(2, &option_ty), {"Downcast": 1}]},
                "ty": option_ty
            },
            {"Field": [null, 0]}
        ]},
        "ty": fn_ty
    });
    let field_body: Unstructured = serde_json::from_value(json!({
        "span": span_json(),
        "locals": {"arg_count": 1, "locals": [
            local_of(0, &unit_ty()),
            local_of(1, &ptr_ty),
            local_of(2, &option_ty),
            local_of(3, &fn_ty),
            local_of(4, &fn_ty)
        ]},
        "body": [bb(
            vec![
                assign_stmt(place_of(2, &option_ty), json!({"Use": [{"Read": field_place}, "No"]})),
                assign_stmt(place_of(3, &fn_ty), json!({"Use": [{"Read": some_place}, "No"]})),
                assign_stmt(place_of(4, &fn_ty), json!({"Use": [{"Read": place_of(3, &fn_ty)}, "No"]})),
            ],
            json!("Return"),
        )]
    }))
    .expect("field-provenance body");
    let field_operand: Operand =
        serde_json::from_value(move_op(place_of(4, &fn_ty))).expect("field operand");
    assert!(
        operand_reads_family_field(&llbc, &field_body, &field_operand),
        "BuiltinCode.fastfunc_2 field through Option::Some is the family slot"
    );

    let param_body: Unstructured = serde_json::from_value(json!({
        "span": span_json(),
        "locals": {"arg_count": 1, "locals": [
            local_of(0, &unit_ty()),
            local_of(1, &fn_ty)
        ]},
        "body": [bb(vec![], json!("Return"))]
    }))
    .expect("parameter body");
    let param_operand: Operand =
        serde_json::from_value(json!({"Read": place_of(1, &fn_ty)})).expect("param operand");
    assert!(
        !operand_reads_family_field(&llbc, &param_body, &param_operand),
        "a same-signature fn-pointer parameter is not the family slot"
    );
}

/// rustc's promoted-const wrapper copies one `Place::Global` and
/// returns a reference. That inner id is the NamedConst `getfunctionptr`
/// would name (`Transformer.handle_residual_call`).
#[test]
fn promoted_const_initializer_copies_the_inner_global() {
    let body: majit_charon_reader::ullbc::Unstructured = serde_json::from_value(serde_json::json!({
            "span": {"Deduplicated": 0},
            "locals": {"arg_count": 0, "locals": []},
            "body": [{
                "statements": [
                    {"span": {"Deduplicated": 0}, "kind": {"StorageLive": 1}},
                    {"span": {"Deduplicated": 0}, "kind": {"Assign": [
                        {"kind": {"Local": 1}, "ty": {"Deduplicated": 0}},
                        {"Use": [{"Read": {
                            "kind": {"Global": {
                                "id": 31,
                                "generics": {"regions": [], "types": [], "const_generics": [], "trait_refs": []}
                            }},
                            "ty": {"Deduplicated": 0}
                        }}, "Yes"]}
                    ]}},
                    {"span": {"Deduplicated": 0}, "kind": {"Assign": [
                        {"kind": {"Local": 0}, "ty": {"Deduplicated": 0}},
                        {"Ref": {
                            "place": {"kind": {"Local": 1}, "ty": {"Deduplicated": 0}},
                            "kind": "Shared",
                            "ptr_metadata": {"Const": {"Deduplicated": 0}}
                        }}
                    ]}}
                ],
                "terminator": {"span": {"Deduplicated": 0}, "kind": "Return"},
                "kind": "Regular"
            }]
        }))
        .expect("promoted-const wrapper fixture parses");
    let place = super::promoted_const_copied_global(&body).expect("inner global");
    assert_eq!(super::inner_global_id(&place), 31);
}

/// rustc promotes a `&str` literal to `_1 = const C; _0 = &_1`.
#[test]
fn promoted_const_initializer_copies_the_inner_const() {
    let body: majit_charon_reader::ullbc::Unstructured =
        serde_json::from_value(serde_json::json!({
            "span": {"Deduplicated": 0},
            "locals": {"arg_count": 0, "locals": []},
            "body": [mir_json::block(
                serde_json::json!({"Deduplicated": 0}),
                serde_json::json!([
                    {"span": {"Deduplicated": 0}, "kind": {"StorageLive": 1}},
                    {"span": {"Deduplicated": 0}, "kind": {"Assign": [
                        {"kind": {"Local": 1}, "ty": {"Deduplicated": 0}},
                        {"Use": [{"Const": {"Deduplicated": 20437}}, "Yes"]}
                    ]}},
                    {"span": {"Deduplicated": 0}, "kind": {"Assign": [
                        {"kind": {"Local": 0}, "ty": {"Deduplicated": 0}},
                        {"Ref": {
                            "place": {"kind": {"Local": 1}, "ty": {"Deduplicated": 0}},
                            "kind": "Shared",
                            "ptr_metadata": {"Const": {"Deduplicated": 0}}
                        }}
                    ]}}
                ]),
                "Return",
            )],
        }))
        .expect("promoted-const literal wrapper fixture parses");
    let value = super::promoted_const_copied_const(&body).expect("inner const");
    assert_eq!(
        value.get("Deduplicated").and_then(|v| v.as_u64()),
        Some(20437)
    );
}

fn promoted_const_unstructured(
    blocks: serde_json::Value,
) -> majit_charon_reader::ullbc::Unstructured {
    serde_json::from_value(serde_json::json!({
        "span": {"Deduplicated": 0},
        "locals": {"arg_count": 0, "locals": []},
        "body": blocks
    }))
    .expect("promoted-const fixture parses")
}

fn global_place(id: u64) -> serde_json::Value {
    serde_json::json!({
        "kind": {"Global": {"id": id, "generics": mir_json::no_generics()}},
        "ty": {"Deduplicated": 0},
    })
}

fn local_place(id: u64) -> serde_json::Value {
    serde_json::json!({"kind": {"Local": id}, "ty": {"Deduplicated": 0}})
}

fn assign_copy(dest: serde_json::Value, src: serde_json::Value) -> serde_json::Value {
    serde_json::json!({
        "span": {"Deduplicated": 0},
        "kind": {"Assign": [dest, {"Use": [{"Read": src}, "Yes"]}]}
    })
}

fn assign_shared_ref(dest: serde_json::Value, src: serde_json::Value) -> serde_json::Value {
    serde_json::json!({
        "span": {"Deduplicated": 0},
        "kind": {"Assign": [dest, {"Ref": {
            "place": src,
            "kind": "Shared",
            "ptr_metadata": {"Const": {"Deduplicated": 0}}
        }}]}
    })
}

fn return_bb(statements: Vec<serde_json::Value>) -> serde_json::Value {
    mir_json::block(
        serde_json::json!({"Deduplicated": 0}),
        &statements,
        "Return",
    )
}

/// Shape (b): `_0 = copy Global(id); return`.
#[test]
fn promoted_const_initializer_copies_the_inner_global_by_value() {
    let body = promoted_const_unstructured(serde_json::json!([return_bb(vec![assign_copy(
        local_place(0),
        global_place(31)
    ),])]));
    let place = super::promoted_const_copied_global(&body).expect("inner global");
    assert_eq!(super::inner_global_id(&place), 31);
}

/// `_1 = copy G; _0 = &(_1.field); return` is not a read of G.
#[test]
fn promoted_const_initializer_rejects_field_projection_ref() {
    let field = serde_json::json!({
        "kind": {"Projection": [local_place(1), {"Field": [null, 0]}]},
        "ty": {"Deduplicated": 0}
    });
    let body = promoted_const_unstructured(serde_json::json!([return_bb(vec![
        assign_copy(local_place(1), global_place(31)),
        assign_shared_ref(local_place(0), field),
    ])]));
    assert!(super::promoted_const_copied_global(&body).is_none());
}

/// rustc's promoted-const wrapper does not emit a local-to-local copy
/// chain (`_2 = copy _1; _0 = &_2`). Reject it so a copy of a copy is
/// not folded as the global.
#[test]
fn promoted_const_initializer_rejects_local_to_local_copy_chain() {
    let body = promoted_const_unstructured(serde_json::json!([return_bb(vec![
        assign_copy(local_place(1), global_place(31)),
        assign_copy(local_place(2), local_place(1)),
        assign_shared_ref(local_place(0), local_place(2)),
    ])]));
    assert!(super::promoted_const_copied_global(&body).is_none());
}

/// A global copied only in an unreachable block is not the returned value.
#[test]
fn promoted_const_initializer_rejects_unreachable_block_global() {
    let unreachable = return_bb(vec![
        assign_copy(local_place(1), global_place(31)),
        assign_shared_ref(local_place(0), local_place(1)),
    ]);
    let entry = mir_json::block(
        serde_json::json!({"Deduplicated": 0}),
        serde_json::json!([]),
        "Return",
    );
    let body = promoted_const_unstructured(serde_json::json!([entry, unreachable]));
    assert!(super::promoted_const_copied_global(&body).is_none());
    assert!(super::promoted_const_copied_const(&body).is_none());
}

/// `resolve_place` of a projected global falls back to the inner Global
/// and drops the field, so a copy of `G.field` is not accepted as G.
#[test]
fn promoted_const_initializer_rejects_projected_global() {
    let projected = serde_json::json!({
        "kind": {"Projection": [global_place(31), {"Field": [null, 0]}]},
        "ty": {"Deduplicated": 0}
    });
    let body = promoted_const_unstructured(serde_json::json!([return_bb(vec![
        assign_copy(local_place(1), projected),
        assign_shared_ref(local_place(0), local_place(1)),
    ])]));
    assert!(super::promoted_const_copied_global(&body).is_none());
}

/// A Charon-instantiated FunDecl's function-item path uses the same
/// specialized leaf `registered_path_for_fun_decl` registers
/// (`FunctionDesc.cachedgraph`).
#[test]
fn fundecl_fn_item_segments_uses_the_registered_instance_leaf() {
    let span = serde_json::json!({"data": {
        "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 10}
    }});
    let ident = |s: &str| serde_json::json!({"Ident": [s, 0]});
    let args = serde_json::json!({
        "regions": [],
        "types": [{"Scalar": {"Integer": {"Signed": "I64"}}}],
        "const_generics": [],
        "trait_refs": []
    });
    let file = mir_json::krate(
        "fixture",
        serde_json::json!({"fun_decls": [{
            "def_id": 0,
            "item_meta": mir_json::item_meta(
                span.clone(),
                serde_json::json!([
                        ident("fixture"),
                        ident("f"),
                        {"Instantiated": {
                            "params": {},
                            "kind": "Other",
                            "skip_binder": args
                        }}
                    ]),
                true,
            ),
            "signature": mir_json::signature(
                serde_json::json!([]),
                serde_json::json!({"Scalar": "Bool"}),
            ),
            "body": mir_json::unstructured(&span, 0, serde_json::json!([]), serde_json::json!([])),
        }]}),
    );
    let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("instance fixture parses");
    let fd = llbc.fn_by_id(0).expect("f");
    let registered = super::registered_path_for_fun_decl(&llbc, fd);
    let item = super::fundecl_fn_item_segments(&llbc, fd);
    let harvest = super::spec_segments(&llbc, fd, &super::registered_leaf(&llbc, fd));
    assert_eq!(item, harvest);
    let leaf = item.last().expect("leaf");
    assert!(leaf.starts_with("f__spec_"), "{leaf}");
    assert_ne!(leaf.as_str(), "f");
    assert_eq!(
        registered.segments.last().map(String::as_str),
        Some(leaf.as_str())
    );
}

/// A bodyless foreign Instantiated FunDecl is still `spec_leaf`
/// (`FunctionDesc.cachedgraph`). Two substitutions are two leaves.
#[test]
fn bodyless_foreign_instance_leaf_is_spec_leaf_per_substitution() {
    let span = serde_json::json!({"data": {
        "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 10}
    }});
    let ident = |s: &str| serde_json::json!({"Ident": [s, 0]});
    let instantiated = |ty: serde_json::Value| {
        serde_json::json!({
            "Instantiated": {
                "params": {},
                "kind": "Other",
                "skip_binder": {
                    "regions": [],
                    "types": [ty],
                    "const_generics": [],
                    "trait_refs": []
                }
            }
        })
    };
    let fun = |def_id: u64, ty: serde_json::Value| {
        serde_json::json!({
            "def_id": def_id,
            "item_meta": mir_json::item_meta(
                span.clone(),
                serde_json::json!([
                    ident("core"),
                    ident("iter"),
                    ident("position"),
                    instantiated(ty)
                ]),
                false,
            ),
            "signature": mir_json::signature(
                serde_json::json!([]),
                serde_json::json!({"Scalar": "Bool"}),
            ),
            "body": "Opaque",
        })
    };
    let file = mir_json::krate(
        "fixture",
        serde_json::json!({"fun_decls": [
            fun(0, serde_json::json!({"Scalar": {"Integer": {"Signed": "I64"}}})),
            fun(1, serde_json::json!({"Scalar": "Bool"}))
        ]}),
    );
    let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("instance fixture parses");
    let fd_i64 = llbc.fn_by_id(0).expect("position<i64>");
    let fd_bool = llbc.fn_by_id(1).expect("position<bool>");
    let leaf_i64 = super::registered_leaf(&llbc, fd_i64);
    let leaf_bool = super::registered_leaf(&llbc, fd_bool);
    assert!(leaf_i64.starts_with("position__spec_"), "{leaf_i64}");
    assert!(leaf_bool.starts_with("position__spec_"), "{leaf_bool}");
    assert_ne!(leaf_i64, leaf_bool);
}

/// A call that names a specialized copy stamps identity with that copy's
/// leaf and `cachedgraph` key, not the base FunDecl leaf.
#[test]
fn identity_path_for_fun_decl_uses_the_call_leaf_and_specialization() {
    let span = serde_json::json!({"data": {
        "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 10}
    }});
    let ident = |s: &str| serde_json::json!({"Ident": [s, 0]});
    let file = mir_json::krate(
        "fixture",
        serde_json::json!({"fun_decls": [{
            "def_id": 0,
            "item_meta": mir_json::item_meta(
                span.clone(),
                serde_json::json!([ident("fixture"), ident("load_attr")]),
                true,
            ),
            "signature": mir_json::signature(
                serde_json::json!([]),
                serde_json::json!({"Scalar": "Bool"}),
            ),
            "body": mir_json::unstructured(&span, 0, serde_json::json!([]), serde_json::json!([])),
        }]}),
    );
    let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("load_attr fixture parses");
    let fd = llbc.fn_by_id(0).expect("load_attr");
    let base = super::registered_path_for_fun_decl(&llbc, fd);
    assert_eq!(base.segments.last().map(String::as_str), Some("load_attr"));
    assert_eq!(
        base.specialization,
        crate::parse::GraphSpecialization::Regular
    );
    let spec_leaf = "load_attr__spec_PyFrame_ab";
    let spec = super::identity_path_for_fun_decl(
        &llbc,
        fd,
        spec_leaf,
        crate::parse::GraphSpecialization::AccessDirect,
    );
    assert_eq!(spec.segments.last().map(String::as_str), Some(spec_leaf));
    assert_eq!(
        spec.specialization,
        crate::parse::GraphSpecialization::AccessDirect
    );
    assert_ne!(spec.segments, base.segments);
}

/// One Charon `NameSeg` in an `inherent_adt_impl_make_llbc` family fixture.
#[derive(Clone, Copy)]
enum FixtureSeg<'a> {
    Ident(&'a str),
    /// Inherent `impl Self` whose TypeDecl is `id`.
    Inherent(u64),
    /// `impl Trait for Self` (`Trait` is the `trait_impls` row).
    TraitImpl {
        self_ty: u64,
        trait_impl: u64,
    },
}

/// JSON LLBC: inherent `fn make` methods whose Self is an ADT TypeDecl.
/// `types` is `(def_id, ident path)`; `methods` is
/// `(fun def_id, impl-module idents, self TypeDecl id)`.
fn inherent_adt_impl_make_llbc(types: &[(u64, &[&str])], methods: &[(u64, &[&str], u64)]) -> Llbc {
    let types: Vec<(u64, Vec<FixtureSeg<'_>>)> = types
        .iter()
        .map(|(id, path)| (*id, path.iter().copied().map(FixtureSeg::Ident).collect()))
        .collect();
    let funs: Vec<(u64, Vec<FixtureSeg<'_>>)> = methods
        .iter()
        .map(|(def_id, module, self_id)| {
            let mut segs: Vec<FixtureSeg<'_>> =
                module.iter().copied().map(FixtureSeg::Ident).collect();
            segs.push(FixtureSeg::Inherent(*self_id));
            segs.push(FixtureSeg::Ident("make"));
            (*def_id, segs)
        })
        .collect();
    fixture_adt_llbc(&types, &funs, &[], &[])
}

/// Sparse `type_decls` / `fun_decls` / `trait_decls` / `trait_impls`
/// indexed by `def_id`. `traits` is `(id, ident path)`; `trait_impls`
/// is `(impl_id, trait_id, self TypeDecl id)`.
fn fixture_adt_llbc(
    types: &[(u64, Vec<FixtureSeg<'_>>)],
    funs: &[(u64, Vec<FixtureSeg<'_>>)],
    traits: &[(u64, &[&str])],
    trait_impls: &[(u64, u64, u64)],
) -> Llbc {
    let span = serde_json::json!({"data": {
        "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 10}
    }});
    let ident = |s: &str| serde_json::json!({"Ident": [s, 0]});
    let meta = |name: Vec<serde_json::Value>| mir_json::item_meta(span.clone(), &name, true);
    let generics = mir_json::no_generics();
    let adt = |id: u64| {
        serde_json::json!({
            "Adt": {"id": id, "generics": generics.clone(), "builtin": null}
        })
    };
    let ty = |id: u64| serde_json::json!({"Value": [id, adt(id)]});
    let seg_json = |seg: FixtureSeg<'_>| match seg {
        FixtureSeg::Ident(s) => ident(s),
        FixtureSeg::Inherent(id) => serde_json::json!({"Impl": {"Ty": {
            "skip_binder": ty(id),
            "kind": "InherentImplBlock"
        }}}),
        FixtureSeg::TraitImpl {
            self_ty,
            trait_impl,
        } => serde_json::json!({"Impl": {
            "Ty": {"skip_binder": ty(self_ty), "kind": "TraitImpl"},
            "Trait": trait_impl
        }}),
    };
    let fill = |rows: Vec<(u64, serde_json::Value)>| {
        let n = rows
            .iter()
            .map(|(id, _)| *id)
            .max()
            .map(|id| id + 1)
            .unwrap_or(0);
        let mut out = vec![serde_json::Value::Null; n as usize];
        for (id, value) in rows {
            out[id as usize] = value;
        }
        out
    };
    let type_decls = fill(
        types
            .iter()
            .map(|(id, path)| {
                (
                    *id,
                    serde_json::json!({
                        "def_id": id,
                        "item_meta": meta(path.iter().copied().map(seg_json).collect()),
                        "kind": {"Struct": []}
                    }),
                )
            })
            .collect(),
    );
    let fun_decls = fill(
        funs.iter()
            .map(|(def_id, path)| {
                (
                    *def_id,
                    serde_json::json!({
                        "def_id": def_id,
                        "item_meta": meta(path.iter().copied().map(seg_json).collect()),
                        "signature": mir_json::signature(
                            serde_json::json!([]),
                            serde_json::json!({"Scalar": "Bool"}),
                        ),
                        "body": mir_json::unstructured(
                            span.clone(),
                            0,
                            serde_json::json!([]),
                            serde_json::json!([]),
                        ),
                    }),
                )
            })
            .collect(),
    );
    let trait_decls = fill(
        traits
            .iter()
            .map(|(id, path)| {
                (
                    *id,
                    serde_json::json!({
                        "def_id": id,
                        "item_meta": meta(path.iter().copied().map(ident).collect()),
                        "methods": []
                    }),
                )
            })
            .collect(),
    );
    let trait_impl_decls = fill(
        trait_impls
            .iter()
            .map(|(impl_id, trait_id, self_ty)| {
                (
                    *impl_id,
                    serde_json::json!({
                        "impl_trait": {
                            "id": trait_id,
                            "generics": {"types": [adt(*self_ty)], "const_generics": []}
                        },
                        "methods": []
                    }),
                )
            })
            .collect(),
    );
    let file = mir_json::krate(
        "c",
        serde_json::json!({
            "type_decls": type_decls,
            "fun_decls": fun_decls,
            "trait_decls": trait_decls,
            "trait_impls": trait_impl_decls,
        }),
    );
    Llbc::from_slice(file.to_string().as_bytes()).expect("inherent ADT impl fixture parses")
}

fn identity_segs(llbc: &Llbc, id: u64) -> Vec<String> {
    super::registered_path_for_fun_decl(llbc, llbc.fn_by_id(id).expect("fun")).segments
}

/// Two inherent impls in one module whose Self types are `a::T` and
/// `b::T` (non-generic). Harvest `for_impl_method` already names the
/// TypeDecl (`a::T::make` / `b::T::make`). The FunDecl identity is the
/// TypeDecl path plus the method (`c::a::T::make` / `c::b::T::make`);
/// last-Ident-only Self (`T`) would collapse both onto `c::m::T::make`
/// (`Bookkeeper.getdesc` keys the function object).
///
/// `fnptr_family_llbc` / `unit_fun` mint Ident-only `item_meta` paths
/// and cannot carry an Impl payload; this fixture is the same JSON
/// shape as `lltype/tests.rs`
/// `spec_segments_distinguishes_impls_that_share_a_self_leaf`.
#[test]
fn registered_path_for_fun_decl_distinguishes_inherent_impls_that_share_a_self_leaf() {
    let llbc = inherent_adt_impl_make_llbc(
        &[(0, &["c", "a", "T"]), (1, &["c", "b", "T"])],
        &[(1, &["c", "m"], 0), (2, &["c", "m"], 1)],
    );
    let a = llbc.fn_by_id(1).expect("impl a::T");
    let b = llbc.fn_by_id(2).expect("impl b::T");
    let a_harvest = super::harvest_path_for_fun_decl(&llbc, a).segments;
    let b_harvest = super::harvest_path_for_fun_decl(&llbc, b).segments;
    assert_eq!(
        a_harvest,
        crate::parse::CallPath::for_impl_method("a::T", "make").segments
    );
    assert_eq!(
        b_harvest,
        crate::parse::CallPath::for_impl_method("b::T", "make").segments
    );
    assert_ne!(a_harvest, b_harvest, "harvest a::T vs b::T collapsed");
    let a_id = super::registered_path_for_fun_decl(&llbc, a).segments;
    let b_id = super::registered_path_for_fun_decl(&llbc, b).segments;
    assert_ne!(
        a_id, b_id,
        "identity a::T vs b::T collapsed: {a_id:?} {b_id:?}"
    );
    assert_eq!(
        a_id,
        ["c", "a", "T", "make"]
            .into_iter()
            .map(str::to_string)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        b_id,
        ["c", "b", "T", "make"]
            .into_iter()
            .map(str::to_string)
            .collect::<Vec<_>>()
    );
}

/// Suffix-overlap of the impl module with Self's TypeDecl path is not
/// an identity: `impl` in `c::x::m` for `c::m::T` and `impl` in `c::x`
/// for `c::x::m::T` both became `c::x::m::T::make` under that rule.
#[test]
fn registered_path_for_fun_decl_distinguishes_inherent_impls_whose_module_overlaps_self() {
    let llbc = inherent_adt_impl_make_llbc(
        &[(0, &["c", "m", "T"]), (1, &["c", "x", "m", "T"])],
        &[(1, &["c", "x", "m"], 0), (2, &["c", "x"], 1)],
    );
    let in_xm = identity_segs(&llbc, 1);
    let in_x = identity_segs(&llbc, 2);
    assert_ne!(
        in_xm, in_x,
        "identity c::m::T vs c::x::m::T collapsed: {in_xm:?} {in_x:?}"
    );
    assert_eq!(
        in_xm,
        ["c", "m", "T", "make"]
            .into_iter()
            .map(str::to_string)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        in_x,
        ["c", "x", "m", "T", "make"]
            .into_iter()
            .map(str::to_string)
            .collect::<Vec<_>>()
    );
}

/// Same-module `impl T`: identity is the TypeDecl path plus the method,
/// which matches the pre-250 spelling `c::m::T::make`.
#[test]
fn registered_path_for_fun_decl_same_module_inherent_impl_is_type_decl_path() {
    let llbc = inherent_adt_impl_make_llbc(&[(0, &["c", "m", "T"])], &[(1, &["c", "m"], 0)]);
    assert_eq!(
        identity_segs(&llbc, 1),
        ["c", "m", "T", "make"]
            .into_iter()
            .map(str::to_string)
            .collect::<Vec<_>>()
    );
}

/// `impl A { fn build() { struct T; impl T { fn make() {} } } }` vs
/// `impl B { fn build() { struct T; impl T { fn make() {} } } }`.
/// TypeDecl paths carry the enclosing inherent Impl; Ident-only Self
/// (`c::build::T::make`) collides (`Bookkeeper.getdesc` keys the
/// function object).
#[test]
fn registered_path_for_fun_decl_distinguishes_nested_type_decls_in_inherent_impls() {
    let llbc = fixture_adt_llbc(
        &[
            (0, vec![FixtureSeg::Ident("c"), FixtureSeg::Ident("A")]),
            (1, vec![FixtureSeg::Ident("c"), FixtureSeg::Ident("B")]),
            (
                2,
                vec![
                    FixtureSeg::Ident("c"),
                    FixtureSeg::Inherent(0),
                    FixtureSeg::Ident("build"),
                    FixtureSeg::Ident("T"),
                ],
            ),
            (
                3,
                vec![
                    FixtureSeg::Ident("c"),
                    FixtureSeg::Inherent(1),
                    FixtureSeg::Ident("build"),
                    FixtureSeg::Ident("T"),
                ],
            ),
        ],
        &[
            (
                1,
                vec![
                    FixtureSeg::Ident("c"),
                    FixtureSeg::Inherent(2),
                    FixtureSeg::Ident("make"),
                ],
            ),
            (
                2,
                vec![
                    FixtureSeg::Ident("c"),
                    FixtureSeg::Inherent(3),
                    FixtureSeg::Ident("make"),
                ],
            ),
        ],
        &[],
        &[],
    );
    let in_a = identity_segs(&llbc, 1);
    let in_b = identity_segs(&llbc, 2);
    assert_ne!(
        in_a, in_b,
        "nested TypeDecl T in impl A vs impl B collapsed: {in_a:?} {in_b:?}"
    );
}

/// Same nested `struct T; impl T { fn make }`, but the enclosing scope
/// is `impl X for A { fn build() }` vs `impl Y for A { fn build() }`
/// (same Self, different traits).
#[test]
fn registered_path_for_fun_decl_distinguishes_nested_type_decls_in_trait_impls() {
    let llbc = fixture_adt_llbc(
        &[
            (0, vec![FixtureSeg::Ident("c"), FixtureSeg::Ident("A")]),
            (
                1,
                vec![
                    FixtureSeg::Ident("c"),
                    FixtureSeg::TraitImpl {
                        self_ty: 0,
                        trait_impl: 0,
                    },
                    FixtureSeg::Ident("build"),
                    FixtureSeg::Ident("T"),
                ],
            ),
            (
                2,
                vec![
                    FixtureSeg::Ident("c"),
                    FixtureSeg::TraitImpl {
                        self_ty: 0,
                        trait_impl: 1,
                    },
                    FixtureSeg::Ident("build"),
                    FixtureSeg::Ident("T"),
                ],
            ),
        ],
        &[
            (
                1,
                vec![
                    FixtureSeg::Ident("c"),
                    FixtureSeg::Inherent(1),
                    FixtureSeg::Ident("make"),
                ],
            ),
            (
                2,
                vec![
                    FixtureSeg::Ident("c"),
                    FixtureSeg::Inherent(2),
                    FixtureSeg::Ident("make"),
                ],
            ),
        ],
        &[(0, &["c", "X"]), (1, &["c", "Y"])],
        &[(0, 0, 0), (1, 1, 0)],
    );
    let in_x = identity_segs(&llbc, 1);
    let in_y = identity_segs(&llbc, 2);
    assert_ne!(
        in_x, in_y,
        "nested TypeDecl T in impl X for A vs impl Y for A collapsed: {in_x:?} {in_y:?}"
    );
}

/// FunDecl nested in a trait-impl method:
/// `impl X for A { fn build() { fn helper() {} } }` vs
/// `impl Y for A { fn build() { fn helper() {} } }`. The last Impl is
/// the trait impl; `scope_owner_impl_seg` / last-Impl `render_trait_impl`
/// must keep X vs Y.
#[test]
fn registered_path_for_fun_decl_distinguishes_helpers_nested_in_trait_impl_methods() {
    let llbc = fixture_adt_llbc(
        &[(0, vec![FixtureSeg::Ident("c"), FixtureSeg::Ident("A")])],
        &[
            (
                1,
                vec![
                    FixtureSeg::Ident("c"),
                    FixtureSeg::TraitImpl {
                        self_ty: 0,
                        trait_impl: 0,
                    },
                    FixtureSeg::Ident("build"),
                    FixtureSeg::Ident("helper"),
                ],
            ),
            (
                2,
                vec![
                    FixtureSeg::Ident("c"),
                    FixtureSeg::TraitImpl {
                        self_ty: 0,
                        trait_impl: 1,
                    },
                    FixtureSeg::Ident("build"),
                    FixtureSeg::Ident("helper"),
                ],
            ),
        ],
        &[(0, &["c", "X"]), (1, &["c", "Y"])],
        &[(0, 0, 0), (1, 1, 0)],
    );
    let in_x = identity_segs(&llbc, 1);
    let in_y = identity_segs(&llbc, 2);
    assert_ne!(
        in_x, in_y,
        "helper nested in impl X for A vs impl Y for A collapsed: {in_x:?} {in_y:?}"
    );
}

/// A monomorphized vtable keeps its method slots as `*const ()`, so the
/// `dyn` call casts the slot into a temporary and calls that; the slot
/// read is recovered from the temporary's single producer.
#[test]
fn a_mono_vtable_call_reads_the_slot_under_its_fn_ptr_cast() {
    let ty = ptr_ty();
    let slot = serde_json::json!({"Read": {"kind": {"Projection": [
            {"kind": {"Projection": [{"kind": {"Local": 1}, "ty": ty}, "Deref"]}, "ty": ty},
            {"Field": [null, 4]}
        ]}, "ty": ty}});
    let assign = |dst: u64, rvalue: serde_json::Value| {
        serde_json::json!({"span": span_json(), "kind": {"Assign": [
            {"kind": {"Local": dst}, "ty": ty},
            rvalue
        ]}})
    };
    let local = |index: u64| serde_json::json!({"index": index, "name": null, "span": span_json(), "ty": ty});
    let fun = serde_json::json!({
        "def_id": 0,
        "item_meta": item_meta_json(&["fixture", "dyn_call"], "", true),
        "signature": {"is_unsafe": true, "inputs": [ty], "output": ty},
        "body": {"Unstructured": {
            "span": span_json(),
            "locals": {"arg_count": 1, "locals": [local(0), local(1), local(2), local(3)]},
            "body": [{
                "statements": [
                    assign(2, serde_json::json!({"UnaryOp": [
                        {"Cast": {"RawPtr": [ty, ty]}},
                        slot
                    ]})),
                    assign(3, serde_json::json!({"Use": [slot, "No"]}))
                ],
                "kind": "Regular",
                "terminator": {"span": span_json(), "kind": "Return"}
            }]
        }}
    });
    let llbc = const_artifact("fixture", serde_json::json!([fun]), serde_json::json!([]));
    let fd = llbc.iter_local_fns().next().expect("fixture fn");
    let body = fd.unstructured().expect("fixture body");
    let operand = |index: u64| {
        serde_json::from_value::<majit_charon_reader::ullbc::Operand>(serde_json::json!(
            {"Read": {"kind": {"Local": index}, "ty": ty}}
        ))
        .unwrap()
    };
    let peeled = super::vtable_slot_under_fn_ptr_cast(&llbc, &body, &operand(2))
        .expect("the cast temporary names its vtable slot");
    let expected =
        serde_json::from_value::<majit_charon_reader::ullbc::Operand>(slot.clone()).unwrap();
    assert_eq!(format!("{peeled:?}"), format!("{expected:?}"));
    assert!(
        super::vtable_slot_under_fn_ptr_cast(&llbc, &body, &operand(3)).is_none(),
        "a plain copy of the slot is not a cast temporary"
    );
}

#[test]
fn vtable_slot_under_fn_ptr_cast_peels_vtable_lookup() {
    let ty = serde_json::json!({"Scalar": {"Integer": {"Unsigned": "Usize"}}});
    let vtable_tref = serde_json::json!({
        "id": 0,
        "builtin": null,
        "generics": {"regions": [], "types": [], "const_generics": [], "trait_refs": []}
    });
    let vtable_ty = serde_json::json!({"Adt": vtable_tref});
    let vtable_decl = serde_json::json!({
        "def_id": 0,
        "item_meta": item_meta_json(&["fixture", "Trait", "{vtable}"], "", true),
        "src": {"VTable": {"field_map": ["Size", "Align", "Drop", {"Method": [0, []]}]}},
        "kind": {"Struct": [
            {"name": "size", "ty": ty, "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true}},
            {"name": "align", "ty": ty, "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true}},
            {"name": "drop", "ty": ty, "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true}},
            {"name": "method_run", "ty": ty, "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true}}
        ]}
    });
    let ptr = serde_json::json!({"Read": {"kind": {"Local": 1}, "ty": ty}});
    let assign = |dst: u64, rvalue: serde_json::Value| {
        serde_json::json!({"span": span_json(), "kind": {"Assign": [
            {"kind": {"Local": dst}, "ty": ty},
            rvalue
        ]}})
    };
    let local = |index: u64| serde_json::json!({"index": index, "name": null, "span": span_json(), "ty": ty});
    let fun = serde_json::json!({
        "def_id": 0,
        "item_meta": item_meta_json(&["fixture", "dyn_call"], "", true),
        "signature": {"is_unsafe": true, "inputs": [ty], "output": ty},
        "body": {"Unstructured": {
            "span": span_json(),
            "locals": {"arg_count": 1, "locals": [local(0), local(1), local(2), local(3)]},
            "body": [{
                "statements": [
                    assign(2, serde_json::json!({"UnaryOp": [
                        {"VTableLookup": [vtable_tref, {"Method": [0, []]}]},
                        ptr
                    ]})),
                    assign(3, serde_json::json!({"UnaryOp": [
                        {"Cast": {"RawPtr": [ty, ty]}},
                        {"Read": {"kind": {"Local": 2}, "ty": ty}}
                    ]}))
                ],
                "kind": "Regular",
                "terminator": {"span": span_json(), "kind": "Return"}
            }]
        }}
    });
    let llbc = fnptr_family_llbc(vec![vtable_decl], vec![fun], vec![]);
    let fd = llbc.iter_local_fns().next().expect("fixture fn");
    let body = fd.unstructured().expect("fixture body");
    let operand = |index: u64| {
        serde_json::from_value::<majit_charon_reader::ullbc::Operand>(serde_json::json!(
            {"Read": {"kind": {"Local": index}, "ty": ty}}
        ))
        .unwrap()
    };
    let expected = serde_json::from_value::<majit_charon_reader::ullbc::Operand>(serde_json::json!(
        {"Read": {"kind": {"Projection": [
            {"kind": {"Projection": [{"kind": {"Local": 1}, "ty": ty}, "Deref"]}, "ty": vtable_ty},
            {"Field": [null, 3]}
        ]}, "ty": ty}}
    ))
    .unwrap();
    for local_idx in [2, 3] {
        let peeled = super::vtable_slot_under_fn_ptr_cast(&llbc, &body, &operand(local_idx))
            .expect("VTableLookup peels to its vtable field");
        assert_eq!(format!("{peeled:?}"), format!("{expected:?}"));
    }
}

/// The `Vec` index fold must accept a `usize` index.
///
/// `usize` types as `Unsigned`, not `Int`, so gating on `Int` alone left
/// both the read and write lifts dead for every real callsite — caught
/// only by the `#[ignore]`d real-LLBC anchor
/// (`vec_index_mut_fill_user_function_args_real`), which does not run in
/// CI.  This pins the acceptance set without the 440MB corpus.
#[test]
fn vec_index_gate_accepts_both_integer_banks_and_rejects_range() {
    let llbc = llbc_with_trait_impls(serde_json::json!([]));
    let ty = |v: serde_json::Value| {
        serde_json::from_value::<super::TyRef>(serde_json::json!({
            "Value": [0, v]
        }))
        .expect("fixture TyRef parses")
    };
    let usize_ty = ty(serde_json::json!({"Scalar": {"Integer": {"Unsigned": "Usize"}}}));
    assert_eq!(
        super::tyref_to_value_type(&usize_ty, &llbc),
        crate::model::ValueType::Unsigned,
        "usize must type as Unsigned — the trap this gate fell into"
    );
    let gc_struct_ids = super::harvest_declared_gc_facts(&llbc).gc_struct_ids();
    assert!(
        super::vec_index_type_is_scalar(
            &usize_ty,
            &llbc,
            &gc_struct_ids,
            &std::collections::HashSet::<String>::new(),
            None,
        ),
        "Vec index fold must accept a usize index"
    );
    assert!(
        super::vec_index_type_is_scalar(
            &ty(serde_json::json!({"Scalar": {"Integer": {"Signed": "I64"}}})),
            &llbc,
            &gc_struct_ids,
            &std::collections::HashSet::<String>::new(),
            None,
        ),
        "Vec index fold must accept a signed index"
    );
    assert!(
        !super::vec_index_type_is_scalar(
            &ty(serde_json::json!({ "Adt": { "id": 7  } })),
            &llbc,
            &gc_struct_ids,
            &std::collections::HashSet::<String>::new(),
            None,
        ),
        "a Range index types as Ref and must stay rejected"
    );
}

#[test]
fn add_dest_single_deref_guard_classifies_uses() {
    use majit_charon_reader::ullbc::Unstructured;
    // brick 3's escape guard: the `.add`-result local `_1` may be
    // dereferenced once and never escape as a raw pointer.  Each
    // fixture defines `_1` with one bare-local write (standing in for
    // the `add` call, which the guard counts the same as any other
    // bare-local definition) and varies how `_1` is then used.
    let ty = || serde_json::json!({"Deduplicated": 0});
    let place_local = |i: u64| serde_json::json!({"kind": {"Local": i}, "ty": ty()});
    let deref_place = |i: u64| {
        serde_json::json!({
            "kind": {"Projection": [place_local(i), "Deref"]}, "ty": ty()
        })
    };
    let local = |i: u64| serde_json::json!({"index": i, "name": null, "span": span(), "ty": ty()});
    let stmt = |kind: serde_json::Value| serde_json::json!({"kind": kind, "comments_before": [], "span": span()});
    // A single-block body: `_1 = const` (the def) followed by `extra`,
    // returning.  `dest` = `_1`.
    let body_of = |extra: Vec<serde_json::Value>| -> Unstructured {
        let mut statements = vec![stmt(
            serde_json::json!({"Assign": [place_local(1), {"Use": [{"Const": null}, "No"]}]}),
        )];
        statements.extend(extra);
        let bb = serde_json::json!({
            "statements": statements,
            "terminator": {"kind": "Return"}
        });
        let body_json = serde_json::json!({
            "span": span(),
            "locals": {"arg_count": 0, "locals": [local(0), local(1), local(2)]},
            "body": [bb]
        });
        serde_json::from_value(body_json).expect("fixture Unstructured parses")
    };

    // `_2 = *_1` — one deref read: accepted.
    let read = body_of(vec![stmt(serde_json::json!({
        "Assign": [place_local(2), {"Use": [{"Read": deref_place(1)}, "No"]}]
    }))]);
    assert!(super::add_dest_used_only_as_single_deref(
        &fixture_llbc(),
        &read,
        1
    ));

    // `*_1 = _2` — one deref write: accepted.
    let write = body_of(vec![stmt(serde_json::json!({
        "Assign": [deref_place(1), {"Use": [{"Read": place_local(2)}, "No"]}]
    }))]);
    assert!(super::add_dest_used_only_as_single_deref(
        &fixture_llbc(),
        &write,
        1
    ));

    // `_2 = _1` — the pointer escapes by value: rejected.
    let escape = body_of(vec![stmt(serde_json::json!({
        "Assign": [place_local(2), {"Use": [{"Read": place_local(1)}, "No"]}]
    }))]);
    assert!(!super::add_dest_used_only_as_single_deref(
        &fixture_llbc(),
        &escape,
        1
    ));

    // `_2 = *_1; _3 = *_1` — two derefs: rejected.
    let twice = body_of(vec![
        stmt(
            serde_json::json!({"Assign": [place_local(2), {"Use": [{"Read": deref_place(1)}, "No"]}]}),
        ),
        stmt(
            serde_json::json!({"Assign": [place_local(2), {"Use": [{"Read": deref_place(1)}, "No"]}]}),
        ),
    ]);
    assert!(!super::add_dest_used_only_as_single_deref(
        &fixture_llbc(),
        &twice,
        1
    ));

    // No use at all (just the def): rejected (no element load/store).
    let dead = body_of(vec![]);
    assert!(!super::add_dest_used_only_as_single_deref(
        &fixture_llbc(),
        &dead,
        1
    ));
}

#[test]
fn format_str_locals_follows_must_use_and_ref() {
    let llbc = format_as_bytes_window_llbc();
    let body = llbc
        .fn_by_id(0)
        .and_then(|fd| fd.unstructured())
        .expect("subject unstructured");
    let marks = super::format_str_locals(&body, &llbc);
    assert_eq!(
        marks.get(2).copied(),
        Some(true),
        "format dest is format_str: {marks:?}"
    );
    assert_eq!(
        marks.get(3).copied(),
        Some(true),
        "must_use dest is format_str: {marks:?}"
    );
    assert_eq!(
        marks.get(4).copied(),
        Some(true),
        "shared-ref temp is format_str: {marks:?}"
    );
    assert_eq!(
        marks.get(1).copied(),
        Some(false),
        "Arguments parameter is not format_str: {marks:?}"
    );
    assert_eq!(
        marks.get(5).copied(),
        Some(false),
        "as_bytes dest is not format_str: {marks:?}"
    );
}

fn format_mut_borrowed_format_string_llbc() -> majit_charon_reader::Llbc {
    let string = string_adt();
    let args_ty = fmt_arguments_adt();
    let unit = unit_ty();
    let shared = ref_string("Shared");
    let mut_ref = ref_string("Mut");
    let window = window_shared_slice();
    let slice = window_slice();
    let name = "format_mut_borrowed_format_string";
    llbc_with_types(
        "fixture",
        vec![string_decl(), fmt_arguments_decl()],
        vec![
            subject_decl(
                name,
                1,
                vec![args_ty.clone()],
                unit.clone(),
                vec![
                    local_of(0, &unit),
                    local_of(1, &args_ty),
                    local_of(2, &string),
                    local_of(3, &string),
                    local_of(4, &shared),
                    local_of(5, &window),
                    local_of(6, &window),
                    local_of(7, &mut_ref),
                ],
                vec![
                    bb(
                        vec![],
                        call_term(
                            1,
                            vec![move_op(place_of(1, &args_ty))],
                            place_of(2, &string),
                            1,
                            5,
                        ),
                    ),
                    bb(
                        vec![],
                        call_term(
                            2,
                            vec![move_op(place_of(2, &string))],
                            place_of(3, &string),
                            2,
                            5,
                        ),
                    ),
                    bb(
                        vec![
                            assign_stmt(
                                place_of(7, &mut_ref),
                                ref_rvalue(place_of(3, &string), "Mut"),
                            ),
                            assign_stmt(
                                place_of(4, &shared),
                                ref_rvalue(place_of(3, &string), "Shared"),
                            ),
                        ],
                        call_term(
                            3,
                            vec![move_op(place_of(4, &shared))],
                            place_of(5, &window),
                            3,
                            5,
                        ),
                    ),
                    bb(
                        vec![assign_stmt(
                            place_of(6, &window),
                            ref_rvalue(deref_place(5, &window, &slice), "Shared"),
                        )],
                        call_term(
                            4,
                            vec![move_op(place_of(6, &window))],
                            place_of(0, &unit),
                            4,
                            5,
                        ),
                    ),
                    bb(vec![], json!("Return")),
                    bb(vec![], json!("UnwindResume")),
                ],
            ),
            fmt_format_decl(1),
            hint_must_use_decl(2),
            string_as_bytes_decl(),
            opaque_decl(4, &["fixture", "g"], vec![window], unit),
        ],
    )
}

#[test]
fn format_str_locals_declines_a_mut_borrowed_format_string() {
    let llbc = format_mut_borrowed_format_string_llbc();
    let body = llbc
        .fn_by_id(0)
        .and_then(|fd| fd.unstructured())
        .expect("subject unstructured");
    let marks = super::format_str_locals(&body, &llbc);
    assert_eq!(
        marks.get(2).copied(),
        Some(true),
        "format dest is format_str: {marks:?}"
    );
    assert_eq!(
        marks.get(3).copied(),
        Some(false),
        "must_use dest is declined by &mut: {marks:?}"
    );
    assert_eq!(
        marks.get(4).copied(),
        Some(false),
        "shared-ref of a declined local is not format_str: {marks:?}"
    );
}

#[test]
fn add_dest_struct_field_guard_classifies_uses() {
    use majit_charon_reader::ullbc::Unstructured;
    let ty = || serde_json::json!({"Deduplicated": 0});
    let place_local = |i: u64| serde_json::json!({"kind": {"Local": i}, "ty": ty()});
    let deref_place = |i: u64| {
        serde_json::json!({
            "kind": {"Projection": [place_local(i), "Deref"]},
            "ty": ty()
        })
    };
    let field_place = |i: u64, idx: u64| {
        serde_json::json!({
            "kind": {"Projection": [deref_place(i), {"Field": [null, idx]}]},
            "ty": ty()
        })
    };
    let local = |i: u64| serde_json::json!({"index": i, "name": null, "span": span(), "ty": ty()});
    let stmt = |kind: serde_json::Value| serde_json::json!({"kind": kind, "comments_before": [], "span": span()});
    let body_with = |n_locals: u64, extra: Vec<serde_json::Value>| -> Unstructured {
        let mut statements = vec![stmt(serde_json::json!({
            "Assign": [place_local(1), {"Use": [{"Const": null}, "No"]}]
        }))];
        statements.extend(extra);
        let locals: Vec<_> = (0..n_locals).map(local).collect();
        let body_json = serde_json::json!({
            "span": span(),
            "locals": {"arg_count": 0, "locals": locals},
            "body": [{
                "statements": statements,
                "terminator": {"kind": "Return"}
            }]
        });
        serde_json::from_value(body_json).expect("fixture Unstructured parses")
    };
    let body_of = |extra: Vec<serde_json::Value>| -> Unstructured { body_with(3, extra) };
    let llbc = fixture_llbc();
    let accepts =
        |body: &Unstructured| super::struct_field_whole_entry_aliases(&llbc, body, 1).is_some();
    let elem_accepts = |body: &Unstructured| super::add_dest_used_as_struct_elem(&llbc, body, 1);

    let read = body_of(vec![
        stmt(serde_json::json!({"StorageLive": 1})),
        stmt(serde_json::json!({
            "Assign": [place_local(2), {"Use": [{"Read": field_place(1, 0)}, "No"]}]
        })),
    ]);
    assert!(accepts(&read), "one field read");

    let write = body_of(vec![stmt(serde_json::json!({
        "Assign": [field_place(1, 1), {"Use": [{"Read": place_local(2)}, "No"]}]
    }))]);
    assert!(accepts(&write), "one field write");

    let twice = body_of(vec![
        stmt(serde_json::json!({
            "Assign": [place_local(2), {"Use": [{"Read": field_place(1, 0)}, "No"]}]
        })),
        stmt(serde_json::json!({
            "Assign": [place_local(2), {"Use": [{"Read": field_place(1, 1)}, "No"]}]
        })),
    ]);
    assert!(accepts(&twice), "two field reads of one add");

    let escape = body_of(vec![stmt(serde_json::json!({
        "Assign": [place_local(2), {"Use": [{"Read": place_local(1)}, "No"]}]
    }))]);
    assert!(!accepts(&escape), "the pointer escapes by value");
    assert!(
        !elem_accepts(&escape),
        "a pointer copied into an unused local has no elem"
    );

    let bare = body_of(vec![stmt(serde_json::json!({
        "Assign": [place_local(2), {"Use": [{"Read": deref_place(1)}, "No"]}]
    }))]);
    assert!(!accepts(&bare), "a bare deref is not a struct field");

    let address = body_of(vec![stmt(serde_json::json!({
        "Assign": [place_local(2), {
            "Ref": {"place": field_place(1, 0), "kind": "Shared", "ptr_metadata": null}
        }]
    }))]);
    assert!(
        !accepts(&address),
        "&(*dest).field of an unresolved type is not a value read"
    );

    let field_place_ty = |i: u64, idx: u64, field_ty: serde_json::Value| {
        serde_json::json!({
            "kind": {"Projection": [deref_place(i), {"Field": [null, idx]}]},
            "ty": field_ty
        })
    };
    let address_word = body_of(vec![stmt(serde_json::json!({
        "Assign": [place_local(2), {
            "Ref": {
                "place": field_place_ty(1, 0, scalar_ty("Usize")),
                "kind": "Shared",
                "ptr_metadata": null
            }
        }]
    }))]);
    assert!(
        accepts(&address_word),
        "&(*dest).field of a copy scalar is a value read"
    );
    let mut extra_live_dests = bit_set::BitSet::new();
    super::struct_field_value_dests_in_block(&llbc, &address_word.body()[0], &mut extra_live_dests);
    assert!(
        extra_live_dests.contains(1),
        "identity-word &(*dest).field is a dest use for extra-live"
    );

    let reborrow = body_with(
        4,
        vec![
            stmt(serde_json::json!({
                "Assign": [place_local(2), {
                    "Ref": {"place": deref_place(1), "kind": "Mut", "ptr_metadata": null}
                }]
            })),
            stmt(serde_json::json!({
                "Assign": [place_local(3), {
                    "Ref": {
                        "place": field_place_ty(2, 0, scalar_ty("Usize")),
                        "kind": "Shared",
                        "ptr_metadata": null
                    }
                }]
            })),
        ],
    );
    assert!(
        accepts(&reborrow),
        "whole-struct reborrow then identity-word field of reborrow dest"
    );

    let reborrow_escape = body_with(
        4,
        vec![
            stmt(serde_json::json!({
                "Assign": [place_local(2), {
                    "Ref": {"place": deref_place(1), "kind": "Mut", "ptr_metadata": null}
                }]
            })),
            stmt(serde_json::json!({
                "Assign": [place_local(3), {"Use": [{"Read": place_local(2)}, "No"]}]
            })),
        ],
    );
    assert!(
        !accepts(&reborrow_escape),
        "whole-struct reborrow that then copies the pointer stays residual"
    );

    let address_typevar = body_of(vec![stmt(serde_json::json!({
        "Assign": [place_local(2), {
            "Ref": {
                "place": field_place_ty(1, 0, serde_json::json!({"TypeVar": {"Bound": [0, 0]}})),
                "kind": "Shared",
                "ptr_metadata": null
            }
        }]
    }))]);
    assert!(
        accepts(&address_typevar),
        "&(*dest).field of a TypeVar is a value read"
    );
    assert!(
        elem_accepts(&address),
        "&(*dest).field is an element use for getitem SSA"
    );

    let reborrow = body_of(vec![stmt(serde_json::json!({
        "Assign": [place_local(2), {
            "Ref": {"place": deref_place(1), "kind": "Mut", "ptr_metadata": null}
        }]
    }))]);
    assert!(
        elem_accepts(&reborrow),
        "&mut *dest is an element use for getitem SSA"
    );

    let deeper = body_of(vec![stmt(serde_json::json!({
        "Assign": [place_local(2), {"Use": [{"Read": {
            "kind": {"Projection": [field_place(1, 0), {"Field": [null, 0]}]},
            "ty": ty()
        }}, "No"]}]
    }))]);
    assert!(!accepts(&deeper), "a further projection escapes");

    let nested_index = body_of(vec![stmt(serde_json::json!({
        "Assign": [{
            "kind": {"Projection": [field_place(1, 1), {"Index": {
                "offset": {"Read": place_local(2)},
                "from_end": false
            }}]},
            "ty": ty()
        }, {"Use": [{"Read": place_local(2)}, "No"]}]
    }))]);
    assert!(
        accepts(&nested_index),
        "(*dest).field[i] is a struct-field use"
    );

    let dead = body_of(vec![]);
    assert!(!accepts(&dead), "no field use");

    let redefined = body_of(vec![
        stmt(serde_json::json!({
            "Assign": [place_local(1), {"Use": [{"Const": null}, "No"]}]
        })),
        stmt(serde_json::json!({
            "Assign": [place_local(2), {"Use": [{"Read": field_place(1, 0)}, "No"]}]
        })),
    ]);
    assert!(!accepts(&redefined), "a second definition stays residual");

    let call_body = {
        let body_json = serde_json::json!({
            "span": span(),
            "locals": {"arg_count": 0, "locals": [local(0), local(1), local(2)]},
            "body": [{
                "statements": [stmt(serde_json::json!({
                    "Assign": [place_local(1), {"Use": [{"Const": null}, "No"]}]
                }))],
                "kind": "Regular",
                "terminator": {
                    "kind": mir_json::call(
                        mir_json::fun(1, mir_json::no_generics()),
                        serde_json::json!([{"Read": field_place(1, 0)}]),
                        place_local(2),
                        0,
                        0,
                    ),
                },
            }],
        });
        serde_json::from_value::<Unstructured>(body_json).expect("call fixture parses")
    };
    assert!(accepts(&call_body), "a call argument is a value field use");

    let elem_escape_call = {
        let body_json = serde_json::json!({
            "span": span(),
            "locals": {"arg_count": 0, "locals": [local(0), local(1), local(2)]},
            "body": [{
                "statements": [
                    stmt(serde_json::json!({
                        "Assign": [place_local(1), {"Use": [{"Const": null}, "No"]}]
                    })),
                    stmt(serde_json::json!({
                        "Assign": [place_local(2), {
                            "Ref": {"place": field_place(1, 0), "kind": "Shared", "ptr_metadata": null}
                        }]
                    })),
                ],
                "kind": "Regular",
                "terminator": {
                    "kind": mir_json::call(
                        mir_json::fun(1, mir_json::no_generics()),
                        serde_json::json!([{"Read": place_local(1)}]),
                        place_local(2),
                        0,
                        0,
                    ),
                },
            }],
        });
        serde_json::from_value::<Unstructured>(body_json).expect("elem+escape call fixture parses")
    };
    assert!(
        !elem_accepts(&elem_escape_call),
        "a by-value call argument of dest escapes even with a Ref elem use"
    );

    let raw_addr = body_of(vec![stmt(serde_json::json!({
        "Assign": [place_local(2), {
            "RawPtr": {"place": field_place(1, 0), "kind": "Mut", "ptr_metadata": null}
        }]
    }))]);
    assert!(
        !elem_accepts(&raw_addr),
        "&raw of an element field is not an elem use"
    );
}

#[test]
fn add_dest_struct_field_guard_accepts_ptr_write_of_dest() {
    use majit_charon_reader::ullbc::Unstructured;
    let ty = || serde_json::json!({"Deduplicated": 0});
    let adt = || adt_ty(0);
    let i64_ty = serde_json::json!({"Scalar": {"Integer": {"Signed": "I64"}}});
    let field = |name: &str| {
        serde_json::json!({
            "name": name,
            "ty": i64_ty,
            "attr_info": {
                "attributes": [],
                "inline": null,
                "rename": null,
                "public": true
            }
        })
    };
    let place_local =
        |i: u64, t: serde_json::Value| serde_json::json!({"kind": {"Local": i}, "ty": t});
    let local = |i: u64, t: serde_json::Value| serde_json::json!({"index": i, "name": null, "span": span(), "ty": t});
    let stmt = |kind: serde_json::Value| serde_json::json!({"kind": kind, "comments_before": [], "span": span()});
    let llbc = llbc_with_types(
        "fixture",
        vec![type_decl_struct(
            0,
            &["fixture", "Point"],
            vec![field("x"), field("y")],
        )],
        vec![opaque_decl(
            0,
            &["core", "ptr", "write"],
            vec![ty(), adt()],
            unit_ty(),
        )],
    );
    let body_json = serde_json::json!({
        "span": span(),
        "locals": {"arg_count": 0, "locals": [
            local(0, unit_ty()),
            local(1, ty()),
            local(2, adt())
        ]},
        "body": [{
            "statements": [stmt(serde_json::json!({
                "Assign": [place_local(1, ty()), {"Use": [{"Const": null}, "No"]}]
            }))],
            "kind": "Regular",
            "terminator": {
                "kind": mir_json::call(
                    mir_json::fun(0, mir_json::no_generics()),
                    serde_json::json!([
                                {"Read": place_local(1, ty())},
                                {"Read": place_local(2, adt())}
                            ]),
                    place_local(0, unit_ty()),
                    0,
                    0,
                ),
            },
        }],
    });
    let body: Unstructured = serde_json::from_value(body_json).expect("ptr::write fixture parses");
    assert!(
        super::struct_field_whole_entry_aliases(&llbc, &body, 1).is_some(),
        "ptr::write(dest, T) is a whole-struct field store"
    );
}

/// Distinctive `fn(bool) -> bool` so this fixture cannot collide with
/// `unit_fn_ptr` / BuiltinCodeFn. Member names are invented (`hook_a` /
/// `hook_b`); discovery keys on the `ProfileFunc` type, not those names.
fn bool_fn_ptr() -> serde_json::Value {
    json!({"FnPtr": {
        "skip_binder": mir_json::signature(json!([{"Scalar": "Bool"}]), json!({"Scalar": "Bool"})),
    }})
}

fn const_fndef(fun: u64, ty: &serde_json::Value) -> serde_json::Value {
    json!({"Const": [{
        "FnDef": {
            "kind": {"Fun": fun},
            "generics": empty_generics()
        }
    }, ty]})
}

fn profilefunc_fun(
    def_id: u64,
    name: &str,
    inputs: Vec<serde_json::Value>,
    output: serde_json::Value,
    arg_count: u64,
    locals: Vec<serde_json::Value>,
    blocks: Vec<serde_json::Value>,
) -> serde_json::Value {
    json!({
        "def_id": def_id,
        "item_meta": item_meta_json(&["fixture", name], "", true),
        "signature": mir_json::signature(&inputs, &output),
        "body": mir_json::unstructured(span_json(), &arg_count, &locals, &blocks),
    })
}

fn matching_profilefunc_member(def_id: u64, name: &str) -> serde_json::Value {
    let ty = json!({"Scalar": "Bool"});
    profilefunc_fun(
        def_id,
        name,
        vec![ty.clone()],
        ty.clone(),
        1,
        vec![local_of(0, &ty), local_of(1, &ty)],
        vec![bb(vec![], json!("Return"))],
    )
}

fn profilefunc_family_llbc() -> Llbc {
    let bool_fn = bool_fn_ptr();
    let profilefunc_adt = adt_node(1);
    let option_ty = option_adt_node(0, profilefunc_adt.clone());
    let ec_ty = adt_node(2);
    let unit = json!({"Tuple": []});
    let types = vec![
        option_enum(0),
        type_decl_alias(1, &["fixture", "ProfileFunc"], bool_fn.clone()),
        type_decl_struct(
            2,
            &["fixture", "ExecutionContext"],
            vec![json!({
                "name": "profilefunc",
                "ty": option_ty,
                "attr_info": null
            })],
        ),
    ];
    let hook_a = matching_profilefunc_member(0, "hook_a");
    let hook_b = matching_profilefunc_member(1, "hook_b");
    let other_fn = profilefunc_fun(
        2,
        "other_fn",
        vec![],
        unit.clone(),
        0,
        vec![local_of(0, &unit)],
        vec![bb(vec![], json!("Return"))],
    );
    let setllprofile = profilefunc_fun(
        3,
        "setllprofile",
        vec![ec_ty.clone(), option_adt_node(0, profilefunc_adt.clone())],
        unit.clone(),
        2,
        vec![
            local_of(0, &unit),
            local_of(1, &ec_ty),
            local_of(2, &option_adt_node(0, profilefunc_adt.clone())),
            local_of(3, &profilefunc_adt),
        ],
        vec![bb(
            vec![assign_stmt(
                place_of(3, &profilefunc_adt),
                json!({"Use": [const_fndef(0, &bool_fn), "Yes"]}),
            )],
            json!("Return"),
        )],
    );
    let setprofile = profilefunc_fun(
        4,
        "setprofile",
        vec![ec_ty.clone()],
        unit.clone(),
        1,
        vec![local_of(0, &unit), local_of(1, &ec_ty)],
        vec![
            bb(
                vec![],
                call_term(
                    3,
                    vec![move_op(place_of(1, &ec_ty)), const_fndef(1, &bool_fn)],
                    place_of(0, &unit),
                    1,
                    2,
                ),
            ),
            bb(vec![], json!("Return")),
            bb(vec![], json!("UnwindResume")),
        ],
    );
    let trace_profile = dynamic_call_fun(
        5,
        &["fixture", "trace_profile"],
        vec![],
        copy_local(1, &profilefunc_adt),
        vec![local_ty(0, &unit), local_ty(1, &profilefunc_adt)],
        1,
        vec![profilefunc_adt],
    );
    let bool_ty = json!({"Scalar": "Bool"});
    let none_agg = json!({"Aggregate": [{"Adt": [0, 0, null]}, []]});
    let store_profilefunc = profilefunc_fun(
        6,
        "store_profilefunc",
        vec![ec_ty.clone(), option_ty.clone(), bool_ty.clone()],
        unit.clone(),
        3,
        vec![
            local_of(0, &unit),
            local_of(1, &ec_ty),
            local_of(2, &option_ty),
            local_of(3, &bool_ty),
        ],
        vec![bb(vec![], json!("Return"))],
    );
    let clear_profile = profilefunc_fun(
        7,
        "clear_profile",
        vec![ec_ty.clone(), bool_ty.clone()],
        unit.clone(),
        2,
        vec![
            local_of(0, &unit),
            local_of(1, &ec_ty),
            local_of(2, &bool_ty),
            local_of(3, &option_ty),
        ],
        vec![
            bb(
                vec![assign_stmt(place_of(3, &option_ty), none_agg.clone())],
                call_term(
                    6,
                    vec![
                        move_op(place_of(1, &ec_ty)),
                        move_op(place_of(3, &option_ty)),
                        move_op(place_of(2, &bool_ty)),
                    ],
                    place_of(0, &unit),
                    1,
                    2,
                ),
            ),
            bb(vec![], json!("Return")),
            bb(vec![], json!("UnwindResume")),
        ],
    );
    let other_option = option_adt_node(0, unit_fn_ptr());
    let clear_other_fn = profilefunc_fun(
        8,
        "clear_other_fn",
        vec![],
        unit.clone(),
        0,
        vec![local_of(0, &unit), local_of(1, &other_option)],
        vec![bb(
            vec![assign_stmt(place_of(1, &other_option), none_agg)],
            json!("Return"),
        )],
    );
    llbc_with_types(
        "fixture",
        types,
        vec![
            hook_a,
            hook_b,
            other_fn,
            setllprofile,
            setprofile,
            trace_profile,
            store_profilefunc,
            clear_profile,
            clear_other_fn,
        ],
    )
}

/// `discover_eval_hook_graphs` analogue: the family is the `ProfileFunc`
/// type plus stores into that slot (`setllprofile` / `setprofile`), not
/// baked member names.
#[test]
fn discover_profilefunc_graphs_keys_on_type_not_member_names() {
    let llbc = profilefunc_family_llbc();
    let graphs = super::discover_profilefunc_graphs(&llbc);
    assert!(
        graphs
            .iter()
            .any(|path| path == "hook_a" || path.ends_with("::hook_a")),
        "signature-matching / stored FnDef hook_a must be in the family, got {graphs:?}"
    );
    assert!(
        graphs
            .iter()
            .any(|path| path == "hook_b" || path.ends_with("::hook_b")),
        "signature-matching / setprofile-stored FnDef hook_b must be in the family, got {graphs:?}"
    );
    assert!(
        graphs
            .iter()
            .all(|path| !path.ends_with("other_fn") && path != "other_fn"),
        "a FunDecl whose fn type is not ProfileFunc stays out, got {graphs:?}"
    );
    let spellings = super::discover_profilefunc_spellings(&llbc);
    assert!(
        spellings
            .iter()
            .any(|s| s == "ProfileFunc" || s.ends_with("::ProfileFunc")),
        "alias leaf must be published, got {spellings:?}"
    );
    assert!(
        spellings.iter().any(|s| s.contains("fn(")),
        "expanded fn(...) after alias peel must be published, got {spellings:?}"
    );
}

/// `eval_hook_graphs_for_call` analogue: a Dynamic call whose operand is
/// the `ProfileFunc` alias carries the published family (`call.py
/// graphs_from` of `indirect_call`). Returning `None` here leaves
/// `graphs is None` and BFS residual-skips `app_profile_call`.
#[test]
fn profilefunc_graphs_for_call_returns_published_family() {
    let llbc = profilefunc_family_llbc();
    llbc.set_profilefunc_graphs(vec!["hook_a".into(), "hook_b".into()]);
    let operand: majit_charon_reader::ullbc::Operand =
        serde_json::from_value(copy_local(0, &adt_node(1))).expect("ProfileFunc operand parses");
    let graphs = super::profilefunc_graphs_for_call(&llbc, &operand)
        .expect("ProfileFunc-typed operand must name the published family");
    let names: Vec<String> = graphs.iter().map(|p| p.canonical_key()).collect();
    assert!(
        names
            .iter()
            .any(|n| n == "hook_a" || n.ends_with("::hook_a")),
        "published hook_a must be attached, got {names:?}"
    );
    assert!(
        names
            .iter()
            .any(|n| n == "hook_b" || n.ends_with("::hook_b")),
        "published hook_b must be attached, got {names:?}"
    );
}

/// `_trace`'s `profilefunc(...)` Dynamic call is `indirect_call` with
/// `c_graphs` (`rpbc.py FunctionReprBase.call`), so `find_all_graphs`
/// follows the family. Residual/`__dyn_call` leaves AccessDirect copies
/// outside `jit_graphs`.
#[test]
fn profilefunc_dynamic_call_attaches_published_family() {
    let llbc = profilefunc_family_llbc();
    llbc.set_profilefunc_graphs(vec!["hook_a".into(), "hook_b".into()]);
    let graph = crate::front::mir::lower_function(&llbc, "trace_profile")
        .expect("lower Dynamic ProfileFunc caller");
    let families: Vec<Vec<String>> = graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter_map(|op| match &op.kind {
            crate::model::OpKind::IndirectCall {
                graphs: Some(graphs),
                ..
            } => Some(graphs.iter().map(|p| p.canonical_key()).collect()),
            _ => None,
        })
        .collect();
    assert_eq!(
        families.len(),
        1,
        "exactly one IndirectCall with graphs, got {families:?}; ops={:?}",
        graph
            .blocks
            .iter()
            .flat_map(|b| &b.operations)
            .map(|op| format!("{:?}", op.kind))
            .collect::<Vec<_>>()
    );
    let names = &families[0];
    assert!(
        names
            .iter()
            .any(|n| n == "hook_a" || n.ends_with("::hook_a")),
        "hook_a must be on the indirect_call family, got {names:?}"
    );
    assert!(
        names
            .iter()
            .any(|n| n == "hook_b" || n.ends_with("::hook_b")),
        "hook_b must be on the indirect_call family, got {names:?}"
    );
}

#[test]
fn profilefunc_graphs_for_call_attaches_the_pbc_family() {
    let llbc = profilefunc_family_llbc();
    let operand: Operand = serde_json::from_value(move_op(place_of(0, &adt_node(1))))
        .expect("ProfileFunc local deserializes");
    let graphs = profilefunc_graphs_for_call(&llbc, &operand)
        .expect("FunctionsPBCRepr.call attaches c_graphs for ProfileFunc");
    assert!(
        graphs.iter().any(|path| {
            path.last_segment() == Some("hook_a") || path.display_name().ends_with("::hook_a")
        }),
        "hook_a must be in the attached family, got {graphs:?}"
    );
    assert!(
        graphs.iter().any(|path| {
            path.last_segment() == Some("hook_b") || path.display_name().ends_with("::hook_b")
        }),
        "hook_b must be in the attached family, got {graphs:?}"
    );
    let other: Operand = serde_json::from_value(move_op(place_of(0, &unit_fn_ptr())))
        .expect("unrelated fn local deserializes");
    assert!(
        profilefunc_graphs_for_call(&llbc, &other).is_none(),
        "a non-ProfileFunc fn pointer must not claim the family"
    );
}

#[test]
fn discover_profilefunc_graphs_ignores_unrelated_fn_pointer_fields() {
    let unit = json!({"Tuple": []});
    let types = vec![
        option_enum(0),
        type_decl_struct(
            1,
            &["fixture", "Hooks"],
            vec![json!({
                "name": "callback",
                "ty": option_adt_node(0, unit_fn_ptr()),
                "attr_info": null
            })],
        ),
    ];
    let other = profilefunc_fun(
        0,
        "plain_callback",
        vec![],
        unit.clone(),
        0,
        vec![local_of(0, &unit)],
        vec![bb(vec![], json!("Return"))],
    );
    let llbc = llbc_with_types("fixture", types, vec![other]);
    assert!(
        super::discover_profilefunc_graphs(&llbc).is_empty(),
        "a non-profilefunc Option<fn> field must not become a PBC family"
    );
    assert!(
        super::discover_profilefunc_spellings(&llbc).is_empty(),
        "no ProfileFunc alias / profilefunc field ⇒ no published spelling"
    );
}

struct RestoreProfileFuncFamily;

impl Drop for RestoreProfileFuncFamily {
    fn drop(&mut self) {
        crate::profilefunc_family::register_profilefunc_family(Vec::new(), Vec::new());
    }
}

/// The stored discovery of an artefact does not take over a family that
/// another artefact published on the thread. The query that lowering asks
/// does read the published spellings.
#[test]
fn profilefunc_discovery_reads_the_artefact_alone() {
    let _restore = RestoreProfileFuncFamily;
    let llbc = llbc_with_types("fixture", vec![option_enum(0)], vec![]);
    let ty = tyref_of(unit_fn_ptr());
    let spelling = super::tyref_to_ast_string(&ty, &llbc);
    crate::profilefunc_family::register_profilefunc_family(Vec::new(), vec![spelling]);

    let info = super::profilefunc_type_info(&llbc);
    assert!(!super::tyref_is_profilefunc_family_with(&ty, &llbc, info));
    assert!(super::tyref_is_profilefunc_family(&ty, &llbc));
}

fn null_fn_result_and_spelling(
    graph: &crate::model::FunctionGraph,
) -> (crate::flowspace::model::Variable, String) {
    use crate::model::{LinkArg, OpKind};
    for block in &graph.blocks {
        for op in &block.operations {
            let OpKind::Call { target, args, .. } = &op.kind else {
                continue;
            };
            if target.path_segments().as_deref() != Some(&["core", "ptr", "null_fn"][..]) {
                continue;
            }
            let result = op.result.clone().expect("null_fn result");
            let spelling = match args.first() {
                Some(LinkArg::Const(c)) => {
                    std::str::from_utf8(c.value.as_byte_str().expect("null_fn spelling is ByteStr"))
                        .expect("utf8 spelling")
                        .to_string()
                }
                other => panic!("null_fn spelling arg, got {other:?}"),
            };
            return (result, spelling);
        }
    }
    panic!(
        "expected a null_fn call; ops={:?}",
        graph
            .blocks
            .iter()
            .flat_map(|b| &b.operations)
            .map(|op| format!("{:?}", op.kind))
            .collect::<Vec<_>>()
    );
}

/// A ProfileFunc `None` aggregate lowers to `null_fn` with the bare
/// payload spelling (`fn_null_constant` `s_None`). An unrelated
/// `Option<fn>` keeps the wrapped spelling and constant `SomePtr`.
#[test]
fn profilefunc_none_aggregate_is_bare_s_none_null_fn() {
    use crate::annotator::bookkeeper::Bookkeeper;
    use crate::annotator::model::SomeValue;
    use crate::model::{ConcreteType, FunctionGraph};
    use crate::translator::rtyper::legacy_annotator::annotate_with_bookkeeper;
    use std::rc::Rc;

    let _restore = RestoreProfileFuncFamily;
    let llbc = profilefunc_family_llbc();
    let graphs = super::discover_profilefunc_graphs(&llbc);
    let spellings = super::discover_profilefunc_spellings(&llbc);
    llbc.set_profilefunc_graphs(graphs.clone());
    llbc.set_profilefunc_spellings(spellings.clone());
    crate::profilefunc_family::register_profilefunc_family(graphs, spellings);

    let graph = crate::front::mir::lower_function(&llbc, "clear_profile")
        .expect("lower ProfileFunc None caller");
    let (null_var, spelling) = null_fn_result_and_spelling(&graph);
    assert!(
        spelling.starts_with("fn(") && !spelling.contains("Option<"),
        "ProfileFunc None is the bare payload spelling, got {spelling}"
    );
    assert_eq!(
        FunctionGraph::concretetype_of(&null_var),
        ConcreteType::Void
    );
    let bk = Rc::new(Bookkeeper::new());
    annotate_with_bookkeeper(&graph, Some(&bk));
    assert!(
        matches!(
            null_var.annotation.borrow().as_deref(),
            Some(SomeValue::None_(_))
        ),
        "bare ProfileFunc null_fn annotates as s_None, got {:?}",
        null_var.annotation.borrow()
    );

    let other = crate::front::mir::lower_function(&llbc, "clear_other_fn")
        .expect("lower unrelated Option<fn> None");
    let (other_var, other_spelling) = null_fn_result_and_spelling(&other);
    assert!(
        other_spelling.contains("Option<") && other_spelling.contains("fn("),
        "unrelated Option<fn> None keeps the wrapped spelling, got {other_spelling}"
    );
    annotate_with_bookkeeper(&other, Some(&bk));
    match other_var.annotation.borrow().as_deref() {
        Some(sv @ SomeValue::Ptr(p)) => {
            use crate::annotator::model::SomeObjectTrait;
            use crate::translator::rtyper::lltypesystem::lltype::PtrTarget;
            assert!(
                matches!(p.ll_ptrtype.TO, PtrTarget::Func(_)) && sv.is_constant(),
                "unrelated Option<fn> null_fn is constant SomePtr, got {sv:?}"
            );
        }
        other => panic!("unrelated Option<fn> null_fn is SomePtr, got {other:?}"),
    }
}

fn builtin_u16_ty() -> serde_json::Value {
    serde_json::json!({"Scalar": {"Integer": {"Unsigned": "U16"}}})
}

fn builtin_usize_ty() -> serde_json::Value {
    serde_json::json!({"Scalar": {"Integer": {"Unsigned": "Usize"}}})
}

fn builtin_array_len(digits: &str) -> serde_json::Value {
    serde_json::json!([
        {"Integer": {"Unsigned": ["Usize", digits]}},
        builtin_usize_ty()
    ])
}

fn builtin_u16_array4() -> serde_json::Value {
    serde_json::json!({"Array": [builtin_u16_ty(), builtin_array_len("4"), null]})
}

fn builtin_symbolic_array() -> serde_json::Value {
    serde_json::json!({"Array": [
        {"TypeVar": {"Bound": [0, 0]}},
        {"ConstGeneric": {"Param": {"name": "N", "index": 0}}},
        null
    ]})
}

fn core_array_impl_fun(def_id: u64, leaf: &str, impl_seg: serde_json::Value) -> serde_json::Value {
    serde_json::json!({
        "def_id": def_id,
        "item_meta": {
            "name": [
                {"Ident": ["core", 0]},
                {"Ident": ["array", 0]},
                impl_seg,
                {"Ident": [leaf, 0]}
            ],
            "span": span_json(),
            "source_text": "",
            "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
            "is_local": false
        },
        "signature": mir_json::signature(serde_json::json!([]), unit_ty()),
        "body": "Opaque",
    })
}

fn inline_array_impl_seg(self_ty: &serde_json::Value) -> serde_json::Value {
    serde_json::json!({"Impl": {"Ty": {
        "skip_binder": {"Value": [0, self_ty]},
        "kind": "InherentImplBlock"
    }}})
}

fn trait_array_impl_seg(trait_id: u64) -> serde_json::Value {
    serde_json::json!({"Impl": {"Trait": trait_id}})
}

fn regular_fun_call(id: u64) -> RegularCall {
    serde_json::from_value(serde_json::json!({
        "kind": {"Fun": id},
        "generics": mir_json::no_generics(),
    }))
    .expect("RegularCall parses")
}

fn tyref_of(node: serde_json::Value) -> super::TyRef {
    serde_json::from_value::<super::TyRef>(serde_json::json!({"Value": [0, node]}))
        .expect("fixture TyRef parses")
}

fn assert_array_index_leaf(llbc: &Llbc, id: u64, leaf: &'static str, index_ty: &super::TyRef) {
    let call = regular_fun_call(id);
    assert_eq!(
        super::array_index_regular_unchecked_leaf(&call, llbc),
        Some(leaf),
        "unchecked leaf for fun {id}"
    );
    let gc_struct_ids = super::harvest_declared_gc_facts(llbc).gc_struct_ids();
    assert_eq!(
        super::array_index_regular_leaf_with_callsite(
            &call,
            Some(index_ty),
            llbc,
            &gc_struct_ids,
            &std::collections::HashSet::<String>::new(),
            None,
        ),
        Some(leaf),
        "scalar wrapper must admit usize for fun {id}"
    );
}

#[test]
fn builtin_array_index_impl_self_is_recognized() {
    let array_ty = builtin_u16_array4();
    let llbc = llbc_with_types_impls(
        "core",
        vec![],
        vec![
            core_array_impl_fun(0, "index", inline_array_impl_seg(&array_ty)),
            core_array_impl_fun(1, "index_mut", inline_array_impl_seg(&array_ty)),
            core_array_impl_fun(2, "index", trait_array_impl_seg(0)),
            core_array_impl_fun(3, "index_mut", trait_array_impl_seg(0)),
        ],
        vec![serde_json::json!({
            "impl_trait": {
                "id": 0,
                "generics": {
                    "regions": [],
                    "types": [array_ty],
                    "const_generics": [],
                    "trait_refs": []
                }
            }
        })],
    );
    let usize_ty = tyref_of(builtin_usize_ty());
    assert_array_index_leaf(&llbc, 0, "index", &usize_ty);
    assert_array_index_leaf(&llbc, 1, "index_mut", &usize_ty);
    assert_array_index_leaf(&llbc, 2, "index", &usize_ty);
    assert_array_index_leaf(&llbc, 3, "index_mut", &usize_ty);
}

#[test]
fn builtin_array_index_impl_symbolic_length_is_recognized() {
    let array_ty = builtin_symbolic_array();
    let llbc = llbc_with_types(
        "core",
        vec![],
        vec![
            core_array_impl_fun(0, "index", inline_array_impl_seg(&array_ty)),
            core_array_impl_fun(1, "index_mut", inline_array_impl_seg(&array_ty)),
        ],
    );
    let usize_ty = tyref_of(builtin_usize_ty());
    assert_array_index_leaf(&llbc, 0, "index", &usize_ty);
    assert_array_index_leaf(&llbc, 1, "index_mut", &usize_ty);
    let self_ty = tyref_of(array_ty);
    assert!(
        crate::front::mir::views::tyref_array_parts(&self_ty, &llbc).is_some(),
        "symbolic [T; N] is still Array"
    );
    assert!(
        crate::front::mir::views::tyref_raw_array_parts(&self_ty, &llbc).is_none(),
        "symbolic N must not parse as u64"
    );
}

#[test]
fn builtin_array_index_range_and_lookalike_are_rejected() {
    let array_ty = builtin_u16_array4();
    let lookalike = serde_json::json!({
        "def_id": 1,
        "item_meta": item_meta_json(&["fixture", "lookalike", "index"], "", false),
        "signature": mir_json::signature(serde_json::json!([]), unit_ty()),
        "body": "Opaque",
    });
    let llbc = llbc_with_types(
        "fixture",
        vec![],
        vec![
            core_array_impl_fun(0, "index", inline_array_impl_seg(&array_ty)),
            lookalike,
        ],
    );
    let gc_struct_ids = super::harvest_declared_gc_facts(&llbc).gc_struct_ids();
    let range_ty = tyref_of(adt_ty(7));
    let array_call = regular_fun_call(0);
    assert_eq!(
        super::array_index_regular_unchecked_leaf(&array_call, &llbc),
        Some("index"),
        "range rejection is the scalar wrapper, not the owner proof"
    );
    assert_eq!(
        super::array_index_regular_leaf_with_callsite(
            &array_call,
            Some(&range_ty),
            &llbc,
            &gc_struct_ids,
            &std::collections::HashSet::<String>::new(),
            None,
        ),
        None,
        "a Range index must stay rejected"
    );
    let lookalike_call = regular_fun_call(1);
    assert_eq!(
        super::array_index_regular_unchecked_leaf(&lookalike_call, &llbc),
        None,
        "a non-core leaf index is not a builtin array impl"
    );
}

fn i64_fn_ptr() -> serde_json::Value {
    serde_json::json!({
        "FnPtr": {"skip_binder": mir_json::signature(serde_json::json!([i64_ty()]), i64_ty())},
    })
}

fn unit_tuple_ty() -> serde_json::Value {
    serde_json::json!({"Adt": {
        "builtin": "Tuple",
        "generics": empty_generics()
    }})
}

fn fn_once_trait_decl() -> serde_json::Value {
    serde_json::json!({
        "def_id": 0,
        "item_meta": item_meta_json(&["core", "ops", "function", "FnOnce"], "", false),
        "methods": []
    })
}

fn fn_once_trait_kind() -> serde_json::Value {
    serde_json::json!({"Trait": [
        {
            "kind": "Unknown",
            "trait_decl_ref": {"skip_binder": {"id": 0}}
        },
        0
    ]})
}

fn closure_env_type(
    def_id: u64,
    path: &[&str],
    body_id: u64,
    field_ty: &serde_json::Value,
) -> serde_json::Value {
    serde_json::json!({
        "def_id": def_id,
        "item_meta": item_meta_json(path, "", true),
        "src": {"Closure": {"info": {
            "kind": "FnOnce",
            "closure_body": {"id": body_id, "generics": empty_generics()},
            "fn_mut_impl": null,
            "fn_once_impl": null,
            "fn_impl": null
        }}},
        "kind": {"Struct": [{
            "name": null,
            "ty": field_ty,
            "attr_info": null
        }]}
    })
}

fn call_through_llbc(
    types: Vec<serde_json::Value>,
    funs: Vec<serde_json::Value>,
    with_fn_once: bool,
) -> Llbc {
    let trait_decls = if with_fn_once {
        vec![fn_once_trait_decl()]
    } else {
        Vec::new()
    };
    let assoc = if with_fn_once {
        serde_json::json!([{"types": [], "methods": ["call_once"], "consts": []}])
    } else {
        serde_json::json!([])
    };
    let file = mir_json::krate(
        "c",
        serde_json::json!({
            "type_decls": pad_by_def_id(types),
            "fun_decls": pad_by_def_id(funs),
            "trait_decls": pad_by_def_id(trait_decls),
            "assoc_item_names": assoc,
        }),
    );
    Llbc::from_slice(file.to_string().as_bytes()).expect("call-through fixture parses")
}

fn regular_fun_call_blocks(
    dest: serde_json::Value,
    _dest_ty: &serde_json::Value,
    fun_id: u64,
    args: Vec<serde_json::Value>,
) -> Vec<serde_json::Value> {
    vec![
        mir_json::block(
            span_json(),
            serde_json::json!([]),
            mir_json::call(mir_json::fun(&fun_id, empty_generics()), &args, &dest, 2, 1),
        ),
        mir_json::block(span_json(), serde_json::json!([]), "UnwindResume"),
        mir_json::block(span_json(), serde_json::json!([]), "Return"),
    ]
}

fn graph_call_leafs(graph: &crate::model::FunctionGraph) -> Vec<String> {
    call_leafs(&graph_ops(graph))
}

fn graph_has_indirect(graph: &crate::model::FunctionGraph) -> bool {
    graph_ops(graph)
        .iter()
        .any(|op| matches!(op.kind, OpKind::IndirectCall { .. }))
}

fn graph_has_neg(graph: &crate::model::FunctionGraph) -> bool {
    graph_ops(graph)
        .iter()
        .any(|op| matches!(&op.kind, OpKind::UnaryOp { op, .. } if op == "neg"))
}

fn graph_has_const_int(graph: &crate::model::FunctionGraph, n: i64) -> bool {
    graph_ops(graph)
        .iter()
        .any(|op| matches!(op.kind, OpKind::ConstInt(v) if v == n))
}

/// Finding 1: a wrapper `side_effect(); f(x)` stays a call of the wrapper
/// (`inline.py` `BaseInliner.copy_block`).
#[test]
fn wrapper_with_side_effect_stays_a_graph_call() {
    let fn_ty = i64_fn_ptr();
    let i64 = i64_ty();
    let unit = unit_ty();
    let side_effect = unit_fun(1, &["c", "mod", "side_effect"]);
    let wrapper = serde_json::json!({
        "def_id": 2,
        "item_meta": item_meta_json(&["c", "mod", "wrapper_keeps_side_effect"], "", true),
        "signature": mir_json::signature(
            serde_json::json!([fn_ty.clone(), i64.clone()]),
            i64.clone(),
        ),
        "src": "Normal",
        "body": mir_json::unstructured(
            span_json(),
            2,
            serde_json::json!([
                local_ty(0, &i64),
                local_ty(1, &fn_ty),
                local_ty(2, &i64),
                local_ty(3, &unit)
            ]),
            serde_json::json!([
                mir_json::block(
                    span_json(),
                    serde_json::json!([]),
                    mir_json::call(
                        mir_json::fun(1, empty_generics()),
                        serde_json::json!([]),
                        typed_local(3, &unit),
                        2,
                        1,
                    ),
                ),
                mir_json::block(span_json(), serde_json::json!([]), "UnwindResume"),
                mir_json::block(
                    span_json(),
                    serde_json::json!([]),
                    mir_json::call(
                        serde_json::json!({"Dynamic": [copy_local(1, &fn_ty), {"regions": []}]}),
                        serde_json::json!([copy_local(2, &i64)]),
                        typed_local(0, &i64),
                        4,
                        3,
                    ),
                ),
                mir_json::block(span_json(), serde_json::json!([]), "UnwindResume"),
                mir_json::block(span_json(), serde_json::json!([]), "Return"),
            ]),
        ),
    });
    let caller = serde_json::json!({
        "def_id": 3,
        "item_meta": item_meta_json(&["c", "mod", "caller_of_wrapper_keeps_side_effect"], "", true),
        "signature": mir_json::signature(
            serde_json::json!([fn_ty.clone(), i64.clone()]),
            i64.clone(),
        ),
        "src": "Normal",
        "body": mir_json::unstructured(
            span_json(),
            2,
            serde_json::json!([
                local_ty(0, &i64),
                local_ty(1, &fn_ty),
                local_ty(2, &i64)
            ]),
            regular_fun_call_blocks(
                typed_local(0, &i64),
                &i64,
                2,
                vec![copy_local(1, &fn_ty), copy_local(2, &i64)],
            ),
        ),
    });
    let llbc = call_through_llbc(vec![], vec![side_effect, wrapper, caller], false);
    let caller_graph =
        crate::front::mir::lower_function(&llbc, "caller_of_wrapper_keeps_side_effect")
            .expect("lower caller of wrapper");
    let leafs = graph_call_leafs(&caller_graph);
    assert!(
        leafs.iter().any(|leaf| leaf == "wrapper_keeps_side_effect"),
        "caller must keep the wrapper call; leafs={leafs:?} ops={:?}",
        graph_ops(&caller_graph)
            .iter()
            .map(|op| format!("{:?}", op.kind))
            .collect::<Vec<_>>()
    );
    assert!(
        !graph_has_indirect(&caller_graph),
        "the wrapper must not be rewritten to the inner Dynamic; ops={:?}",
        graph_ops(&caller_graph)
            .iter()
            .map(|op| format!("{:?}", op.kind))
            .collect::<Vec<_>>()
    );
    let wrapper_graph = crate::front::mir::lower_function(&llbc, "wrapper_keeps_side_effect")
        .expect("lower wrapper");
    let wrapper_leafs = graph_call_leafs(&wrapper_graph);
    assert!(
        wrapper_leafs.iter().any(|leaf| leaf == "side_effect"),
        "wrapper body keeps side_effect; leafs={wrapper_leafs:?}"
    );
}

/// Finding 3: a wrapper that forwards `f(-x)` keeps the negation
/// (`inline.py` `BaseInliner.copy_operation`).
#[test]
fn wrapper_forwarding_negated_arg_keeps_neg() {
    let fn_ty = i64_fn_ptr();
    let i64 = i64_ty();
    let wrapper = serde_json::json!({
        "def_id": 1,
        "item_meta": item_meta_json(&["c", "mod", "wrapper_keeps_neg"], "", true),
        "signature": mir_json::signature(
            serde_json::json!([fn_ty.clone(), i64.clone()]),
            i64.clone(),
        ),
        "src": "Normal",
        "body": mir_json::unstructured(
            span_json(),
            2,
            serde_json::json!([
                local_ty(0, &i64),
                local_ty(1, &fn_ty),
                local_ty(2, &i64),
                local_ty(3, &i64)
            ]),
            serde_json::json!([
                mir_json::block(
                    span_json(),
                    serde_json::json!([assign_local(
                        3,
                        &i64,
                        serde_json::json!({"UnaryOp": ["Neg", copy_local(2, &i64)]})
                    )]),
                    mir_json::call(
                        serde_json::json!({"Dynamic": [copy_local(1, &fn_ty), {"regions": []}]}),
                        serde_json::json!([copy_local(3, &i64)]),
                        typed_local(0, &i64),
                        2,
                        1,
                    ),
                ),
                mir_json::block(span_json(), serde_json::json!([]), "UnwindResume"),
                mir_json::block(span_json(), serde_json::json!([]), "Return"),
            ]),
        ),
    });
    let caller = serde_json::json!({
        "def_id": 2,
        "item_meta": item_meta_json(&["c", "mod", "caller_of_wrapper_keeps_neg"], "", true),
        "signature": mir_json::signature(
            serde_json::json!([fn_ty.clone(), i64.clone()]),
            i64.clone(),
        ),
        "src": "Normal",
        "body": mir_json::unstructured(
            span_json(),
            2,
            serde_json::json!([
                local_ty(0, &i64),
                local_ty(1, &fn_ty),
                local_ty(2, &i64)
            ]),
            regular_fun_call_blocks(
                typed_local(0, &i64),
                &i64,
                1,
                vec![copy_local(1, &fn_ty), copy_local(2, &i64)],
            ),
        ),
    });
    let llbc = call_through_llbc(vec![], vec![wrapper, caller], false);
    let caller_graph = crate::front::mir::lower_function(&llbc, "caller_of_wrapper_keeps_neg")
        .expect("lower caller of neg wrapper");
    let leafs = graph_call_leafs(&caller_graph);
    assert!(
        leafs.iter().any(|leaf| leaf == "wrapper_keeps_neg"),
        "caller must keep the wrapper call; leafs={leafs:?}"
    );
    assert!(
        !graph_has_indirect(&caller_graph),
        "f(-x) must not become an IndirectCall of f(x) on the caller"
    );
    let wrapper_graph =
        crate::front::mir::lower_function(&llbc, "wrapper_keeps_neg").expect("lower neg wrapper");
    assert!(
        graph_has_neg(&wrapper_graph),
        "wrapper body keeps Neg; ops={:?}",
        graph_ops(&wrapper_graph)
            .iter()
            .map(|op| format!("{:?}", op.kind))
            .collect::<Vec<_>>()
    );
}

/// Finding 2: FnOnce of `|| { f(); 7 }` is a direct call of the closure
/// body, which keeps the 7 (`inline.py` `BaseInliner.copy_link`).
#[test]
fn closure_call_once_keeps_const_result() {
    let fn_ty = unit_fn_ptr();
    let i64 = i64_ty();
    let unit = unit_ty();
    let env = adt_ty(0);
    let args_ty = unit_tuple_ty();
    let env_type = closure_env_type(0, &["c", "mod", "Env"], 1, &fn_ty);
    let body = serde_json::json!({
        "def_id": 1,
        "item_meta": item_meta_json(&["c", "mod", "closure_body_keeps_const"], "", true),
        "signature": mir_json::signature(
            serde_json::json!([env.clone(), args_ty.clone()]),
            i64.clone(),
        ),
        "src": "Normal",
        "body": mir_json::unstructured(
            span_json(),
            2,
            serde_json::json!([
                local_ty(0, &i64),
                local_ty(1, &env),
                local_ty(2, &args_ty),
                local_ty(3, &fn_ty),
                local_ty(4, &unit)
            ]),
            serde_json::json!([
                mir_json::block(
                    span_json(),
                    serde_json::json!([assign_local(
                        3,
                        &fn_ty,
                        serde_json::json!({"Use": [{
                            "Read": {
                                "kind": {"Projection": [
                                    {"kind": {"Local": 1}, "ty": env.clone()},
                                    {"Field": [null, 0]}
                                ]},
                                "ty": fn_ty.clone()
                            }
                        }, "No"]})
                    )]),
                    mir_json::call(
                        serde_json::json!({"Dynamic": [copy_local(3, &fn_ty), {"regions": []}]}),
                        serde_json::json!([]),
                        typed_local(4, &unit),
                        2,
                        1,
                    ),
                ),
                mir_json::block(span_json(), serde_json::json!([]), "UnwindResume"),
                mir_json::block(
                    span_json(),
                    serde_json::json!([assign_local(
                        0,
                        &i64,
                        serde_json::json!({"Use": [{
                            "Const": [{"Integer": {"Signed": ["I64", "7"]}}, i64.clone()]
                        }, "No"]})
                    )]),
                    "Return",
                ),
            ]),
        ),
    });
    let caller = serde_json::json!({
        "def_id": 2,
        "item_meta": item_meta_json(&["c", "mod", "caller_of_closure_keeps_const"], "", true),
        "signature": mir_json::signature(serde_json::json!([env.clone()]), i64.clone()),
        "src": "Normal",
        "body": mir_json::unstructured(
            span_json(),
            1,
            serde_json::json!([
                local_ty(0, &i64),
                local_ty(1, &env),
                local_ty(2, &args_ty)
            ]),
            serde_json::json!([
                mir_json::block(
                    span_json(),
                    serde_json::json!([assign_local(
                        2,
                        &args_ty,
                        serde_json::json!({"Aggregate": [
                            {"Adt": {"builtin": "Tuple", "generics": empty_generics()}},
                            []
                        ]})
                    )]),
                    mir_json::call(
                        serde_json::json!({"Regular": {
                                "kind": fn_once_trait_kind(),
                                "generics": empty_generics()
                            }}),
                        serde_json::json!([
                            copy_local(1, &env),
                            move_local(2, &args_ty)
                        ]),
                        typed_local(0, &i64),
                        2,
                        1,
                    ),
                ),
                mir_json::block(span_json(), serde_json::json!([]), "UnwindResume"),
                mir_json::block(span_json(), serde_json::json!([]), "Return"),
            ]),
        ),
    });
    let llbc = call_through_llbc(vec![env_type], vec![body, caller], true);
    let caller_graph = crate::front::mir::lower_function(&llbc, "caller_of_closure_keeps_const")
        .expect("lower FnOnce of closure");
    let leafs = graph_call_leafs(&caller_graph);
    assert!(
        leafs.iter().any(|leaf| leaf == "closure_body_keeps_const"),
        "FnOnce of the closure must become a direct call of the body; leafs={leafs:?} ops={:?}",
        graph_ops(&caller_graph)
            .iter()
            .map(|op| format!("{:?}", op.kind))
            .collect::<Vec<_>>()
    );
    assert!(
        !graph_has_indirect(&caller_graph),
        "the closure result must not become the inner f() Dynamic"
    );
    let body_graph = crate::front::mir::lower_function(&llbc, "closure_body_keeps_const")
        .expect("lower closure body");
    assert!(
        graph_has_const_int(&body_graph, 7),
        "closure body keeps ConstInt 7; ops={:?}",
        graph_ops(&body_graph)
            .iter()
            .map(|op| format!("{:?}", op.kind))
            .collect::<Vec<_>>()
    );
}

/// Finding 4: a captured fn pointer is called through the captured value
/// (`rpbc.py` `FunctionReprBase.call` `vfn = hop.inputarg(self, arg=0)`).
#[test]
fn captured_fnptr_call_uses_captured_value_not_overwritten_field() {
    let table = adt_ty(0);
    let env = adt_ty(1);
    let table_ptr = serde_json::json!({"RawPtr": [table.clone(), "Mut"]});
    let fn_ty = unit_fn_ptr();
    let unit = unit_ty();
    let args_ty = unit_tuple_ty();
    let src_field = serde_json::json!({
        "kind": {"Projection": [
            {"kind": {"Projection": [
                {"kind": {"Local": 1}, "ty": table_ptr.clone()},
                "Deref"
            ]}, "ty": table.clone()},
            {"Field": [null, 0]}
        ]},
        "ty": fn_ty.clone()
    });
    let table_type = table_type(0, &["c", "mod", "Table"], &["slot"]);
    let env_type = closure_env_type(1, &["c", "mod", "Env"], 2, &fn_ty);
    let f = unit_fun(3, &["c", "mod", "f"]);
    let g = unit_fun(4, &["c", "mod", "g"]);
    let body = serde_json::json!({
        "def_id": 2,
        "item_meta": item_meta_json(&["c", "mod", "captured_closure_body"], "", true),
        "signature": mir_json::signature(
            serde_json::json!([env.clone(), args_ty.clone()]),
            unit.clone(),
        ),
        "src": "Normal",
        "body": mir_json::unstructured(
            span_json(),
            2,
            serde_json::json!([
                local_ty(0, &unit),
                local_ty(1, &env),
                local_ty(2, &args_ty),
                local_ty(3, &fn_ty)
            ]),
            serde_json::json!([
                mir_json::block(
                    span_json(),
                    serde_json::json!([assign_local(
                        3,
                        &fn_ty,
                        serde_json::json!({"Use": [{
                            "Read": {
                                "kind": {"Projection": [
                                    {"kind": {"Local": 1}, "ty": env.clone()},
                                    {"Field": [null, 0]}
                                ]},
                                "ty": fn_ty.clone()
                            }
                        }, "No"]})
                    )]),
                    mir_json::call(
                        serde_json::json!({"Dynamic": [copy_local(3, &fn_ty), {"regions": []}]}),
                        serde_json::json!([]),
                        typed_local(0, &unit),
                        2,
                        1,
                    ),
                ),
                mir_json::block(span_json(), serde_json::json!([]), "UnwindResume"),
                mir_json::block(span_json(), serde_json::json!([]), "Return"),
            ]),
        ),
    });
    let caller = serde_json::json!({
        "def_id": 5,
        "item_meta": item_meta_json(&["c", "mod", "captured_then_overwritten"], "", true),
        "signature": mir_json::signature(serde_json::json!([table_ptr.clone()]), unit.clone()),
        "src": "Normal",
        "body": mir_json::unstructured(
            span_json(),
            1,
            serde_json::json!([
                local_ty(0, &unit),
                local_ty(1, &table_ptr),
                local_ty(2, &fn_ty),
                local_ty(3, &env),
                local_ty(4, &args_ty)
            ]),
            serde_json::json!([
                mir_json::block(
                    span_json(),
                    serde_json::json!([
                        assign_local(
                            2,
                            &fn_ty,
                            serde_json::json!({"Use": [{"Read": src_field.clone()}, "No"]})
                        ),
                        assign_local(
                            3,
                            &env,
                            serde_json::json!({"Aggregate": [{"Adt": [1, null]}, [
                                copy_local(2, &fn_ty)
                            ]]})
                        ),
                        {
                            "span": span_json(),
                            "kind": {"Assign": [src_field, fn_def_to_fn_ptr(fn_def_const(4))]}
                        },
                        assign_local(
                            4,
                            &args_ty,
                            serde_json::json!({"Aggregate": [
                                {"Adt": {"builtin": "Tuple", "generics": empty_generics()}},
                                []
                            ]})
                        )
                    ]),
                    mir_json::call(
                        serde_json::json!({"Regular": {
                                "kind": fn_once_trait_kind(),
                                "generics": empty_generics()
                            }}),
                        serde_json::json!([
                            move_local(3, &env),
                            move_local(4, &args_ty)
                        ]),
                        typed_local(0, &unit),
                        2,
                        1,
                    ),
                ),
                mir_json::block(span_json(), serde_json::json!([]), "UnwindResume"),
                mir_json::block(span_json(), serde_json::json!([]), "Return"),
            ]),
        ),
    });
    let llbc = call_through_llbc(vec![table_type, env_type], vec![body, f, g, caller], true);
    let caller_graph = crate::front::mir::lower_function(&llbc, "captured_then_overwritten")
        .expect("lower capture-then-overwrite caller");
    let leafs = graph_call_leafs(&caller_graph);
    assert!(
        leafs.iter().any(|leaf| leaf == "captured_closure_body"),
        "FnOnce of the captured env must call the closure body; leafs={leafs:?} ops={:?}",
        graph_ops(&caller_graph)
            .iter()
            .map(|op| format!("{:?}", op.kind))
            .collect::<Vec<_>>()
    );
    assert!(
        !graph_has_indirect(&caller_graph),
        "the callable must not be a reload of the overwritten source field"
    );
}

/// Finding 5: `pick(f, g) -> Some(g)` must not put `f` in the destination
/// field family (`description.py` `FunctionDesc.pycall`).
#[test]
fn pick_option_fn_does_not_take_first_argument_as_payload() {
    let option_ty = option_adt_node(0, fnptr_ty());
    let fn_ty = fnptr_ty();
    let table = adt_ty(1);
    let pick = serde_json::json!({
        "def_id": 4,
        "item_meta": item_meta_json(&["c", "mod", "pick"], "", true),
        "signature": mir_json::signature(
            serde_json::json!([fn_ty.clone(), fn_ty.clone()]),
            option_ty.clone(),
        ),
        "src": "Normal",
        "body": mir_json::unstructured(
            span_json(),
            2,
            serde_json::json!([
                local_ty(0, &option_ty),
                local_ty(1, &fn_ty),
                local_ty(2, &fn_ty)
            ]),
            serde_json::json!([mir_json::block(
                span_json(),
                serde_json::json!([assign_local(
                    0,
                    &option_ty,
                    serde_json::json!({"Aggregate": [{"Adt": [0, 1]}, [
                        copy_local(2, &fn_ty)
                    ]]})
                )]),
                "Return",
            )]),
        ),
    });
    let store = serde_json::json!({
        "def_id": 5,
        "item_meta": item_meta_json(&["c", "mod", "store_pick"], "", true),
        "signature": mir_json::signature(serde_json::json!([]), table.clone()),
        "src": "Normal",
        "body": mir_json::unstructured(
            span_json(),
            0,
            serde_json::json!([
                local_ty(0, &table),
                local_ty(1, &fn_ty),
                local_ty(2, &fn_ty),
                local_ty(3, &option_ty)
            ]),
            serde_json::json!([
                mir_json::block(
                    span_json(),
                    serde_json::json!([
                        assign_local(1, &fn_ty, fn_def_to_fn_ptr(fn_def_const(2))),
                        assign_local(2, &fn_ty, fn_def_to_fn_ptr(fn_def_const(3)))
                    ]),
                    mir_json::call(
                        mir_json::fun(4, empty_generics()),
                        serde_json::json!([
                            copy_local(1, &fn_ty),
                            copy_local(2, &fn_ty)
                        ]),
                        typed_local(3, &option_ty),
                        2,
                        1,
                    ),
                ),
                mir_json::block(span_json(), serde_json::json!([]), "UnwindResume"),
                mir_json::block(
                    span_json(),
                    serde_json::json!([assign_local(
                        0,
                        &table,
                        serde_json::json!({"Aggregate": [{"Adt": [1, null]}, [
                            copy_local(3, &option_ty)
                        ]]})
                    )]),
                    "Return",
                ),
            ]),
        ),
    });
    let llbc = fnptr_family_llbc(
        vec![
            option_enum(0),
            option_fn_table_type(1, 0, &["c", "mod", "Table"], "slot"),
        ],
        vec![
            unit_fun(2, &["c", "mod", "f"]),
            unit_fun(3, &["c", "mod", "g"]),
            pick,
            store,
        ],
        vec![],
    );
    let rows = discover_fnptr_field_families(&llbc);
    let members = family_members(&rows, "mod::Table", "slot");
    assert!(
        !members.contains(&"c::mod::f"),
        "pick(f, g) -> Some(g) must not put f in the family: {rows:?}"
    );
    assert_eq!(members, ["c::mod::g"], "pick's return is Some(g): {rows:?}");
}

#[test]
fn cached_unique_local_defs_handles_single_multiple_and_empty_locals() {
    let ty = serde_json::json!({"Scalar": {"Integer": {"Signed": "I64"}}});
    let lit = serde_json::json!({"Const": {"Value": [0, [{"Literal": {"Scalar": {"Signed": ["I64", 1]}}}, ty]]}});
    let fun = serde_json::json!({
        "def_id": 0,
        "item_meta": item_meta_json(&["fixture", "defs"], "", true),
        "signature": mir_json::signature(serde_json::json!([]), &ty),
        "body": {"Unstructured": {
            "span": span_json(),
            // Intentionally leave `locals` empty to exercise dynamic sizing beyond declared locals.
            "locals": {"arg_count": 0, "locals": []},
            "body": [
                mir_json::block(
                    span_json(),
                    serde_json::json!([
                        assign_local(1, &ty, serde_json::json!({"Use": [lit, "No"]})),
                        assign_local(2, &ty, serde_json::json!({"Use": [lit, "No"]})),
                        assign_local(2, &ty, serde_json::json!({"Use": [lit, "No"]}))
                    ]),
                    mir_json::call(
                        mir_json::fun(99, empty_generics()),
                        serde_json::json!([]),
                        typed_local(3, &ty),
                        1,
                        1,
                    ),
                ),
                mir_json::block(
                    span_json(),
                    serde_json::json!([
                        assign_local(4, &ty, serde_json::json!({"Use": [lit, "No"]}))
                    ]),
                    mir_json::call(
                        mir_json::fun(99, empty_generics()),
                        serde_json::json!([]),
                        typed_local(4, &ty),
                        2,
                        2,
                    ),
                ),
                mir_json::block(span_json(), serde_json::json!([]), "Return"),
            ]
        }}
    });
    let llbc = const_artifact("fixture", serde_json::json!([fun]), serde_json::json!([]));
    let fd = llbc.iter_local_fns().next().expect("fixture fn");
    let body = fd.unstructured().expect("fixture body");

    assert!(super::defining_assign(&llbc, &body, 1).is_some());
    assert!(super::defining_call(&llbc, &body, 1).is_none());
    assert!(super::defining_assign(&llbc, &body, 2).is_none());
    assert!(super::defining_call(&llbc, &body, 3).is_some());
    assert!(super::defining_assign(&llbc, &body, 3).is_none());
    assert!(super::defining_assign(&llbc, &body, 4).is_none());
    assert!(super::defining_call(&llbc, &body, 4).is_none());
    assert!(super::defining_assign(&llbc, &body, 99).is_none());
}

#[test]
fn resolve_fnptr_field_families_ignores_unreachable_call_args_chains() {
    let mut inputs = super::FnPtrFamilyInputs::default();
    inputs.stores.push(super::FieldStore::Param {
        narrowed: false,
        struct_path: "mod::Table".into(),
        field: "slot".into(),
        fn_path: "c::mod::outer".into(),
        arg_pos: 0,
    });
    inputs.call_args.insert(
        "c::mod::outer".into(),
        vec![vec![super::PathArg::Sources(super::PathSources {
            can_be_none: false,
            funs: ["c::mod::target".into()].into(),
            params: Default::default(),
            fields: Default::default(),
        })]],
    );
    inputs.call_args.insert(
        "c::mod::unrelated".into(),
        vec![vec![super::PathArg::Sources(super::PathSources {
            can_be_none: false,
            funs: Default::default(),
            params: [super::FnPtrSource::whole(("c::mod::unrelated".into(), 0))].into(),
            fields: Default::default(),
        })]],
    );
    let rows = super::resolve_fnptr_field_families(&inputs);
    assert_eq!(
        rows,
        vec![("mod::Table".into(), "slot".into(), "c::mod::target".into())]
    );
}

fn sorted_members<'a>(
    rows: &'a [(String, String, String)],
    struct_path: &str,
    field: &str,
) -> Vec<&'a str> {
    let mut members = family_members(rows, struct_path, field);
    members.sort_unstable();
    members
}

fn two_field_param_constructor(def_id: u64, path: &[&str], type_id: u64) -> serde_json::Value {
    let struct_ty = adt_ty(type_id);
    let fn_ty = fnptr_ty();
    serde_json::json!({
        "def_id": def_id,
        "item_meta": item_meta_json(path, "", true),
        "signature": mir_json::signature(
            serde_json::json!([fn_ty.clone(), fn_ty.clone()]),
            struct_ty.clone(),
        ),
        "src": "Normal",
        "body": mir_json::unstructured(
            span_json(),
            2,
            serde_json::json!([
                local_ty(0, &struct_ty),
                local_ty(1, &fn_ty),
                local_ty(2, &fn_ty)
            ]),
            serde_json::json!([mir_json::block(
                span_json(),
                serde_json::json!([assign_local(
                    0,
                    &struct_ty,
                    serde_json::json!({"Aggregate": [{"Adt": [type_id, null]}, [
                        move_local(1, &fn_ty),
                        move_local(2, &fn_ty)
                    ]]})
                )]),
                "Return",
            )]),
        ),
    })
}

fn call_ctor_with_two_fns(
    def_id: u64,
    path: &[&str],
    ctor_id: u64,
    eq_fun: u64,
    hash_fun: u64,
    type_id: u64,
) -> serde_json::Value {
    let struct_ty = adt_ty(type_id);
    let fn_ty = fnptr_ty();
    serde_json::json!({
        "def_id": def_id,
        "item_meta": item_meta_json(path, "", true),
        "signature": mir_json::signature(serde_json::json!([]), unit_ty()),
        "src": "Normal",
        "body": mir_json::unstructured(
            span_json(),
            0,
            serde_json::json!([
                local_ty(0, &unit_ty()),
                local_ty(1, &fn_ty),
                local_ty(2, &fn_ty),
                local_ty(3, &struct_ty)
            ]),
            serde_json::json!([
                mir_json::block(
                    span_json(),
                    serde_json::json!([
                        assign_local(1, &fn_ty, fn_def_to_fn_ptr(fn_def_const(eq_fun))),
                        assign_local(2, &fn_ty, fn_def_to_fn_ptr(fn_def_const(hash_fun)))
                    ]),
                    mir_json::call(
                        mir_json::fun(&ctor_id, empty_generics()),
                        serde_json::json!([
                            move_local(1, &fn_ty),
                            move_local(2, &fn_ty)
                        ]),
                        typed_local(3, &struct_ty),
                        1,
                        1,
                    ),
                ),
                mir_json::block(span_json(), serde_json::json!([]), "Return"),
            ]),
        ),
    })
}

fn value_field_place(
    local: u64,
    struct_ty: &serde_json::Value,
    field_idx: u64,
    field_ty: &serde_json::Value,
) -> serde_json::Value {
    serde_json::json!({
        "kind": {"Projection": [
            {"kind": {"Local": local}, "ty": struct_ty.clone()},
            {"Field": [null, field_idx]}
        ]},
        "ty": field_ty.clone()
    })
}

fn option_payload_place(
    local: u64,
    option_ty: &serde_json::Value,
    payload_ty: &serde_json::Value,
) -> serde_json::Value {
    serde_json::json!({
        "kind": {"Projection": [
            {"kind": {"Local": local}, "ty": option_ty.clone()},
            {"Field": [1, 0]}
        ]},
        "ty": payload_ty.clone()
    })
}

fn get_callbacks_option(
    def_id: u64,
    path: &[&str],
    option_id: u64,
    callbacks_id: u64,
    eq_fun: u64,
    hash_fun: u64,
) -> serde_json::Value {
    let callbacks_ty = adt_ty(callbacks_id);
    let option_ty = option_adt_node(option_id, callbacks_ty.clone());
    let fn_ty = fnptr_ty();
    serde_json::json!({
        "def_id": def_id,
        "item_meta": item_meta_json(path, "", true),
        "signature": {"is_unsafe": false, "inputs": [], "output": option_ty.clone()},
        "src": "Normal",
        "body": {"Unstructured": {
            "span": span_json(),
            "locals": {"arg_count": 0, "locals": [
                local_ty(0, &option_ty),
                local_ty(1, &fn_ty),
                local_ty(2, &fn_ty),
                local_ty(3, &callbacks_ty)
            ]},
            "body": [{
                "statements": [
                    assign_local(1, &fn_ty, fn_def_to_fn_ptr(fn_def_const(eq_fun))),
                    assign_local(2, &fn_ty, fn_def_to_fn_ptr(fn_def_const(hash_fun))),
                    assign_local(
                        3,
                        &callbacks_ty,
                        serde_json::json!({"Aggregate": [{"Adt": [callbacks_id, null]}, [
                            move_local(1, &fn_ty),
                            move_local(2, &fn_ty)
                        ]]})
                    ),
                    assign_local(
                        0,
                        &option_ty,
                        serde_json::json!({"Aggregate": [{"Adt": [option_id, 1]}, [
                            move_local(3, &callbacks_ty)
                        ]]})
                    )
                ],
                "kind": "Regular",
                "terminator": {"span": span_json(), "kind": "Return"}
            }]
        }}
    })
}

fn install_from_option_copy(
    def_id: u64,
    path: &[&str],
    getter_id: u64,
    ctor_id: u64,
    option_id: u64,
    callbacks_id: u64,
    policy_id: u64,
) -> serde_json::Value {
    let callbacks_ty = adt_ty(callbacks_id);
    let option_ty = option_adt_node(option_id, callbacks_ty.clone());
    let policy_ty = adt_ty(policy_id);
    let fn_ty = fnptr_ty();
    serde_json::json!({
        "def_id": def_id,
        "item_meta": item_meta_json(path, "", true),
        "signature": mir_json::signature(serde_json::json!([]), unit_ty()),
        "src": "Normal",
        "body": mir_json::unstructured(
            span_json(),
            0,
            serde_json::json!([
                local_ty(0, &unit_ty()),
                local_ty(1, &option_ty),
                local_ty(2, &callbacks_ty),
                local_ty(3, &fn_ty),
                local_ty(4, &fn_ty),
                local_ty(5, &policy_ty)
            ]),
            serde_json::json!([
                mir_json::block(
                    span_json(),
                    serde_json::json!([]),
                    mir_json::call(
                        mir_json::fun(&getter_id, empty_generics()),
                        serde_json::json!([]),
                        typed_local(1, &option_ty),
                        1,
                        2,
                    ),
                ),
                mir_json::block(
                    span_json(),
                    serde_json::json!([
                        assign_local(
                            2,
                            &callbacks_ty,
                            serde_json::json!({"Use": [
                                {"Read": option_payload_place(1, &option_ty, &callbacks_ty)},
                                "No"
                            ]})
                        ),
                        assign_local(
                            3,
                            &fn_ty,
                            serde_json::json!({"Use": [
                                {"Read": value_field_place(2, &callbacks_ty, 0, &fn_ty)},
                                "No"
                            ]})
                        ),
                        assign_local(
                            4,
                            &fn_ty,
                            serde_json::json!({"Use": [
                                {"Read": value_field_place(2, &callbacks_ty, 1, &fn_ty)},
                                "No"
                            ]})
                        )
                    ]),
                    mir_json::call(
                        mir_json::fun(&ctor_id, empty_generics()),
                        serde_json::json!([
                            copy_local(3, &fn_ty),
                            copy_local(4, &fn_ty)
                        ]),
                        typed_local(5, &policy_ty),
                        2,
                        2,
                    ),
                ),
                mir_json::block(span_json(), serde_json::json!([]), "Return"),
            ]),
        ),
    })
}

fn ctor_alias_policy_types() -> Vec<serde_json::Value> {
    vec![
        option_enum(0),
        table_type(1, &["c", "mod", "Callbacks"], &["eq", "hash"]),
        table_type(2, &["c", "mod", "Policy"], &["eq", "hash"]),
    ]
}

fn ctor_alias_member_funs() -> Vec<serde_json::Value> {
    vec![
        unit_fun(1, &["c", "mod", "deferred_eq"]),
        unit_fun(2, &["c", "mod", "trampoline_eq"]),
        unit_fun(3, &["c", "mod", "typed_eq"]),
        unit_fun(4, &["c", "mod", "deferred_hash"]),
        unit_fun(5, &["c", "mod", "trampoline_hash"]),
        unit_fun(6, &["c", "mod", "typed_hash"]),
    ]
}

/// Field alias through a constructor parameter: `Callbacks` is copied
/// through an `Option` return/get/copy, then `Policy::with_callbacks`
/// stores `cb.eq` / `cb.hash`. Direct deferred and typed call sites
/// union with the source-field members
/// (`dictdef.py DictKey.update_rdict_annotations`).
#[test]
fn fnptr_field_family_unions_alias_through_constructor_params() {
    let llbc = fnptr_family_llbc(
        ctor_alias_policy_types(),
        [
            ctor_alias_member_funs(),
            vec![
                get_callbacks_option(20, &["c", "mod", "get_callbacks"], 0, 1, 2, 5),
                two_field_param_constructor(21, &["c", "mod", "with_callbacks"], 2),
                install_from_option_copy(22, &["c", "mod", "install_copied"], 20, 21, 0, 1, 2),
                call_ctor_with_two_fns(23, &["c", "mod", "call_deferred"], 21, 1, 4, 2),
                call_ctor_with_two_fns(24, &["c", "mod", "call_typed"], 21, 3, 6, 2),
            ],
        ]
        .concat(),
        vec![],
    );
    let rows = discover_fnptr_field_families(&llbc);
    let eq_members = [
        "c::mod::deferred_eq",
        "c::mod::trampoline_eq",
        "c::mod::typed_eq",
    ];
    let hash_members = [
        "c::mod::deferred_hash",
        "c::mod::trampoline_hash",
        "c::mod::typed_hash",
    ];
    assert_eq!(
        sorted_members(&rows, "mod::Callbacks", "eq"),
        ["c::mod::trampoline_eq"],
        "source Callbacks.eq: {rows:?}"
    );
    assert_eq!(
        sorted_members(&rows, "mod::Callbacks", "hash"),
        ["c::mod::trampoline_hash"],
        "source Callbacks.hash: {rows:?}"
    );
    assert_eq!(
        sorted_members(&rows, "mod::Policy", "eq"),
        eq_members,
        "Policy.eq unions source-field plus deferred and typed: {rows:?}"
    );
    assert_eq!(
        sorted_members(&rows, "mod::Policy", "hash"),
        hash_members,
        "Policy.hash unions source-field plus deferred and typed: {rows:?}"
    );
    assert!(
        super::fnptr_field_family_contains(&llbc, "mod::Policy", "eq"),
        "Policy.eq must stay published"
    );
    assert!(
        super::fnptr_field_family_contains(&llbc, "mod::Policy", "hash"),
        "Policy.hash must stay published"
    );
}

fn join_alias_and_direct_fn(
    def_id: u64,
    path: &[&str],
    ctor_id: u64,
    callbacks_id: u64,
    policy_id: u64,
    trampoline_eq: u64,
    trampoline_hash: u64,
    typed_eq: u64,
) -> serde_json::Value {
    let callbacks_ty = adt_ty(callbacks_id);
    let policy_ty = adt_ty(policy_id);
    let fn_ty = fnptr_ty();
    let bool_ty = serde_json::json!({"Scalar": "Bool"});
    serde_json::json!({
        "def_id": def_id,
        "item_meta": item_meta_json(path, "", true),
        "signature": mir_json::signature(serde_json::json!([bool_ty.clone()]), unit_ty()),
        "src": "Normal",
        "body": mir_json::unstructured(
            span_json(),
            1,
            serde_json::json!([
                local_ty(0, &unit_ty()),
                local_ty(1, &bool_ty),
                local_ty(2, &fn_ty),
                local_ty(3, &fn_ty),
                local_ty(4, &callbacks_ty),
                local_ty(5, &fn_ty),
                local_ty(6, &policy_ty)
            ]),
            serde_json::json!([
                mir_json::block(
                    span_json(),
                    serde_json::json!([
                        assign_local(2, &fn_ty, fn_def_to_fn_ptr(fn_def_const(trampoline_eq))),
                        assign_local(3, &fn_ty, fn_def_to_fn_ptr(fn_def_const(trampoline_hash))),
                        assign_local(
                            4,
                            &callbacks_ty,
                            serde_json::json!({"Aggregate": [{"Adt": [callbacks_id, null]}, [
                                move_local(2, &fn_ty),
                                move_local(3, &fn_ty)
                            ]]})
                        )
                    ]),
                    serde_json::json!({"Switch": {
                        "discr": {"Read": typed_local(1, &bool_ty)},
                        "targets": {"If": [1, 2]}
                    }}),
                ),
                mir_json::block(
                    span_json(),
                    serde_json::json!([assign_local(
                        5,
                        &fn_ty,
                        serde_json::json!({"Use": [
                            {"Read": value_field_place(4, &callbacks_ty, 0, &fn_ty)},
                            "No"
                        ]})
                    )]),
                    serde_json::json!({"Goto": {"target": 3}}),
                ),
                mir_json::block(
                    span_json(),
                    serde_json::json!([assign_local(
                        5,
                        &fn_ty,
                        fn_def_to_fn_ptr(fn_def_const(typed_eq))
                    )]),
                    serde_json::json!({"Goto": {"target": 3}}),
                ),
                mir_json::block(
                    span_json(),
                    serde_json::json!([assign_local(
                        3,
                        &fn_ty,
                        fn_def_to_fn_ptr(fn_def_const(trampoline_hash))
                    )]),
                    mir_json::call(
                        mir_json::fun(&ctor_id, empty_generics()),
                        serde_json::json!([
                            copy_local(5, &fn_ty),
                            copy_local(3, &fn_ty)
                        ]),
                        typed_local(6, &policy_ty),
                        4,
                        4,
                    ),
                ),
                mir_json::block(span_json(), serde_json::json!([]), "Return"),
            ]),
        ),
    })
}

/// One arm passes a field alias, the other a direct function item.
/// The family is their union (`FunctionReprBase.call` `s_pbc.descriptions`).
#[test]
fn fnptr_field_family_unions_field_alias_and_direct_fn_join() {
    let llbc = fnptr_family_llbc(
        ctor_alias_policy_types(),
        [
            ctor_alias_member_funs(),
            vec![
                two_field_param_constructor(21, &["c", "mod", "with_callbacks"], 2),
                join_alias_and_direct_fn(22, &["c", "mod", "join_arms"], 21, 1, 2, 2, 5, 3),
            ],
        ]
        .concat(),
        vec![],
    );
    let rows = discover_fnptr_field_families(&llbc);
    let eq = sorted_members(&rows, "mod::Policy", "eq");
    assert_eq!(
        eq,
        ["c::mod::trampoline_eq", "c::mod::typed_eq"],
        "field alias joined with a direct FunDecl stays closed: {rows:?}"
    );
    assert!(
        super::fnptr_field_family_contains(&llbc, "mod::Policy", "eq"),
        "mixed closed join must not suppress Policy.eq"
    );
}

fn install_opaque_fnptr(
    def_id: u64,
    path: &[&str],
    ctor_id: u64,
    policy_id: u64,
) -> serde_json::Value {
    let policy_ty = adt_ty(policy_id);
    let fn_ty = fnptr_ty();
    serde_json::json!({
        "def_id": def_id,
        "item_meta": item_meta_json(path, "", true),
        "signature": mir_json::signature(serde_json::json!([fn_ty.clone()]), unit_ty()),
        "src": "Normal",
        "body": mir_json::unstructured(
            span_json(),
            1,
            serde_json::json!([
                local_ty(0, &unit_ty()),
                local_ty(1, &fn_ty),
                local_ty(2, &policy_ty)
            ]),
            serde_json::json!([
                mir_json::block(
                    span_json(),
                    serde_json::json!([]),
                    mir_json::call(
                        mir_json::fun(&ctor_id, empty_generics()),
                        serde_json::json!([
                            copy_local(1, &fn_ty),
                            copy_local(1, &fn_ty)
                        ]),
                        typed_local(2, &policy_ty),
                        1,
                        1,
                    ),
                ),
                mir_json::block(span_json(), serde_json::json!([]), "Return"),
            ]),
        ),
    })
}

/// A genuinely unresolved runtime function pointer at one constructor
/// call site unpublished the destination (`FnPtrFamily::Unknown`).
#[test]
fn fnptr_field_family_unpublished_when_constructor_arg_is_opaque() {
    let llbc = fnptr_family_llbc(
        ctor_alias_policy_types(),
        [
            ctor_alias_member_funs(),
            vec![
                two_field_param_constructor(21, &["c", "mod", "with_callbacks"], 2),
                call_ctor_with_two_fns(23, &["c", "mod", "call_deferred"], 21, 1, 4, 2),
                install_opaque_fnptr(25, &["c", "mod", "install_opaque"], 21, 2),
            ],
        ]
        .concat(),
        vec![],
    );
    let rows = discover_fnptr_field_families(&llbc);
    assert!(
        sorted_members(&rows, "mod::Policy", "eq").is_empty(),
        "opaque constructor argument suppresses Policy.eq: {rows:?}"
    );
    assert!(
        sorted_members(&rows, "mod::Policy", "hash").is_empty(),
        "opaque constructor argument suppresses Policy.hash: {rows:?}"
    );
    assert!(
        !super::fnptr_field_family_contains(&llbc, "mod::Policy", "eq"),
        "fnptr_struct_field_target must not name an unknown family"
    );
}

fn install_from_callbacks_ptr(
    def_id: u64,
    path: &[&str],
    ctor_id: u64,
    callbacks_id: u64,
    policy_id: u64,
) -> serde_json::Value {
    let callbacks_ty = adt_ty(callbacks_id);
    let callbacks_ptr = serde_json::json!({"RawPtr": [callbacks_ty.clone(), "Const"]});
    let policy_ty = adt_ty(policy_id);
    let fn_ty = fnptr_ty();
    serde_json::json!({
        "def_id": def_id,
        "item_meta": item_meta_json(path, "", true),
        "signature": mir_json::signature(serde_json::json!([callbacks_ptr.clone()]), unit_ty()),
        "src": "Normal",
        "body": mir_json::unstructured(
            span_json(),
            1,
            serde_json::json!([
                local_ty(0, &unit_ty()),
                local_ty(1, &callbacks_ptr),
                local_ty(2, &fn_ty),
                local_ty(3, &fn_ty),
                local_ty(4, &policy_ty)
            ]),
            serde_json::json!([
                mir_json::block(
                    span_json(),
                    serde_json::json!([
                        assign_local(
                            2,
                            &fn_ty,
                            serde_json::json!({"Use": [
                                {"Read": fnptr_field_place(1, &callbacks_ptr, callbacks_ty.clone())},
                                "No"
                            ]})
                        ),
                        assign_local(
                            3,
                            &fn_ty,
                            serde_json::json!({"Use": [
                                {"Read": {
                                    "kind": {"Projection": [
                                        {"kind": {"Projection": [
                                            {"kind": {"Local": 1}, "ty": callbacks_ptr.clone()},
                                            "Deref"
                                        ]}, "ty": callbacks_ty.clone()},
                                        {"Field": [null, 1]}
                                    ]},
                                    "ty": fn_ty.clone()
                                }},
                                "No"
                            ]})
                        )
                    ]),
                    mir_json::call(
                        mir_json::fun(&ctor_id, empty_generics()),
                        serde_json::json!([
                            copy_local(2, &fn_ty),
                            copy_local(3, &fn_ty)
                        ]),
                        typed_local(4, &policy_ty),
                        1,
                        1,
                    ),
                ),
                mir_json::block(span_json(), serde_json::json!([]), "Return"),
            ]),
        ),
    })
}

/// Callback aggregate construction lives in one artefact; `with_callbacks`
/// and the destination table live in another
/// (`FunctionDesc.pycall` unions over the program).
#[test]
fn fnptr_field_family_unions_constructor_alias_across_artefacts() {
    let callbacks = fnptr_family_llbc(
        ctor_alias_policy_types(),
        [
            ctor_alias_member_funs(),
            vec![get_callbacks_option(
                20,
                &["c", "mod", "get_callbacks"],
                0,
                1,
                2,
                5,
            )],
        ]
        .concat(),
        vec![],
    );
    let policy = fnptr_family_llbc(
        ctor_alias_policy_types(),
        [
            ctor_alias_member_funs(),
            vec![
                two_field_param_constructor(21, &["c", "mod", "with_callbacks"], 2),
                opaque_fun(
                    20,
                    &["c", "mod", "get_callbacks"],
                    vec![],
                    option_adt_node(0, adt_ty(1)),
                ),
                install_from_callbacks_ptr(22, &["c", "mod", "from_alias"], 21, 1, 2),
                call_ctor_with_two_fns(23, &["c", "mod", "call_deferred"], 21, 1, 4, 2),
                call_ctor_with_two_fns(24, &["c", "mod", "call_typed"], 21, 3, 6, 2),
            ],
        ]
        .concat(),
        vec![],
    );
    let source_only = discover_fnptr_field_families(&callbacks);
    assert_eq!(
        sorted_members(&source_only, "mod::Callbacks", "eq"),
        ["c::mod::trampoline_eq"],
        "callbacks artefact stores trampoline_eq: {source_only:?}"
    );
    let published = publish_fnptr_field_families_across(&[&callbacks, &policy]);
    assert_eq!(
        sorted_members(&published, "mod::Policy", "eq"),
        [
            "c::mod::deferred_eq",
            "c::mod::trampoline_eq",
            "c::mod::typed_eq"
        ],
        "cross-artefact alias reaches Policy.eq: {published:?}"
    );
    assert_eq!(
        sorted_members(&published, "mod::Policy", "hash"),
        [
            "c::mod::deferred_hash",
            "c::mod::trampoline_hash",
            "c::mod::typed_hash"
        ],
        "cross-artefact alias reaches Policy.hash: {published:?}"
    );
    assert_eq!(
        sorted_members(&discover_fnptr_field_families(&policy), "mod::Policy", "eq"),
        [
            "c::mod::deferred_eq",
            "c::mod::trampoline_eq",
            "c::mod::typed_eq"
        ],
        "seeded policy artefact sees the program-wide family"
    );
}

/// `RDict::insert`, `get` and `get_value` cast their receiver to the
/// instantiated dict (`rordereddict.py ll_dict_setitem` / `ll_dict_lookup`);
/// another leaf, another owner and an uninstantiated `RDict` do not.
#[test]
fn rdict_cast_root_covers_the_by_value_lookup() {
    let rdict = |types: Vec<serde_json::Value>| {
        json!({"Adt": {
            "id": 0,
            "generics": {"regions": [], "types": types, "const_generics": [], "trait_refs": []}
        }})
    };
    let llbc = llbc_with_types(
        "fixture",
        vec![type_decl_struct(0, &["rordereddict", "RDict"], vec![])],
        vec![],
    );
    let ty = |value: serde_json::Value| {
        serde_json::from_value::<majit_charon_reader::ullbc::TyRef>(value).expect("type")
    };
    let instantiated = ty(json!({
        "RawPtr": [rdict(vec![i64_ty(), i64_ty(), i64_ty()]), "Mut"]
    }));
    let segments = |owner: &str, leaf: &str| -> Vec<String> {
        ["rordereddict", owner, leaf].map(str::to_string).to_vec()
    };
    for leaf in ["insert", "get", "get_value", "get_value__inst_i64"] {
        let root =
            super::rdict_insert_get_cast_root(&segments("RDict", leaf), Some(&instantiated), &llbc);
        assert_eq!(root.as_deref(), Some("RDict<i64,i64,i64>"), "{leaf}");
    }
    for (owner, leaf) in [("RDict", "len"), ("OtherMap", "get_value")] {
        assert_eq!(
            super::rdict_insert_get_cast_root(&segments(owner, leaf), Some(&instantiated), &llbc),
            None,
            "{owner}::{leaf}"
        );
    }
    assert_eq!(
        super::rdict_insert_get_cast_root(
            &segments("RDict", "get_value"),
            Some(&ty(rdict(vec![]))),
            &llbc,
        ),
        None
    );
}

/// `llannotation.py` `SomePtr.call`: a pointer a function declares as its
/// result is `SomePtr(Ptr(FuncType))`, so the call through it takes the
/// converted instance (`annlowlevel.py` `cast_instance_to_base_ptr`). A
/// parameter can be a function PBC and keeps the source-level argument.
#[test]
fn declared_fnptr_result_call_converts_its_instance_argument() {
    let obj_ptr = json!({"RawPtr": [adt_node(0), "Mut"]});
    let callback = json!({"FnPtr": {"skip_binder": {
        "inputs": [obj_ptr.clone()], "output": i64_ty(), "is_unsafe": true
    }}});
    let dyn_call = |callee: serde_json::Value, target: u64, unwind: u64| {
        mir_json::call(
            json!({"Dynamic": [callee, {"regions": []}]}),
            json!([copy_local(1, &obj_ptr)]),
            place_of(0, &i64_ty()),
            &target,
            &unwind,
        )
    };
    let declared = profilefunc_fun(
        0,
        "installed_callback",
        vec![],
        callback.clone(),
        0,
        vec![local_of(0, &callback)],
        vec![bb(vec![], json!("Return"))],
    );
    let result_caller = profilefunc_fun(
        1,
        "call_installed",
        vec![obj_ptr.clone()],
        i64_ty(),
        1,
        vec![
            local_of(0, &i64_ty()),
            local_of(1, &obj_ptr),
            local_of(2, &callback),
            local_of(3, &callback),
        ],
        vec![
            bb(vec![], call_term(0, vec![], place_of(2, &callback), 1, 3)),
            bb(
                vec![assign_stmt(
                    place_of(3, &callback),
                    json!({"Use": [copy_local(2, &callback), "Yes"]}),
                )],
                dyn_call(copy_local(3, &callback), 2, 3),
            ),
            bb(vec![], json!("Return")),
            bb(vec![], json!("UnwindResume")),
        ],
    );
    let param_caller = profilefunc_fun(
        2,
        "call_param",
        vec![obj_ptr.clone(), callback.clone()],
        i64_ty(),
        2,
        vec![
            local_of(0, &i64_ty()),
            local_of(1, &obj_ptr),
            local_of(2, &callback),
        ],
        vec![
            bb(vec![], dyn_call(copy_local(2, &callback), 1, 2)),
            bb(vec![], json!("Return")),
            bb(vec![], json!("UnwindResume")),
        ],
    );
    let llbc = llbc_with_types(
        "fixture",
        vec![type_decl_struct(
            0,
            &["fixture", "Obj"],
            vec![json!({"name": "ob_type", "ty": i64_ty(), "attr_info": null})],
        )],
        vec![declared, result_caller, param_caller],
    );
    let converted_args = |name: &str| -> Vec<bool> {
        let graph = crate::front::mir::lower_function(&llbc, name).expect("lower Dynamic caller");
        let ops = graph_ops(&graph);
        let casts: Vec<_> = ops
            .iter()
            .filter(|op| {
                matches!(&op.kind, OpKind::Call { target, .. }
                    if target.path_segments().as_deref().and_then(<[_]>::last)
                        .is_some_and(|leaf| *leaf == "cast_instance_to_base_ptr"))
            })
            .filter_map(|op| op.result.clone())
            .collect();
        ops.iter()
            .filter_map(|op| match &op.kind {
                OpKind::Call { target, args, .. }
                    if target.path_segments().as_deref() == Some(&["__dyn_call"][..]) =>
                {
                    let arg = args.last().and_then(|arg| arg.as_variable())?;
                    Some(casts.contains(arg))
                }
                _ => None,
            })
            .collect()
    };
    assert_eq!(converted_args("call_installed"), [true]);
    assert_eq!(converted_args("call_param"), [false]);
}

/// A call operand is the `global_hook!` pointer only when the cell read is
/// the local's one definition. A second store may leave a source-level
/// function there, which `FunctionsPBCRepr` calls differently.
#[test]
fn fnptrcell_hook_read_follows_long_and_copied_origins() {
    let cell_ty = adt_node(0);
    let cell_ref = json!({"Ref": [null, cell_ty, "Shared"]});
    let fn_ty = fnptr_ty();
    let llbc = llbc_with_types(
        "fixture",
        vec![json!({
            "def_id": 0,
            "item_meta": item_meta_json(&["majit_gc", "hook_cell", "FnPtrCell"], "", true),
            "kind": "Opaque"
        })],
        vec![json!({
            "def_id": 0,
            "item_meta": item_meta_json(&["majit_gc", "hook_cell", "FnPtrCell", "get"], "", true),
            "signature": {"is_unsafe": false, "inputs": [cell_ref.clone()], "output": fn_ty.clone()},
            "body": "Opaque"
        })],
    );
    // Local 2 is the cell read; each later local is `step` of the one before.
    let is_hook_read = |links: u64, step: &dyn Fn(serde_json::Value) -> serde_json::Value| {
        let last = 2 + links;
        let mut locals = vec![local_ty(0, &unit_ty()), local_ty(1, &cell_ref)];
        locals.extend((2..=last).map(|i| local_ty(i, &fn_ty)));
        let stores = (3..=last)
            .map(|i| assign_local(i, &fn_ty, step(copy_local(i - 1, &fn_ty))))
            .collect();
        let body: Unstructured = serde_json::from_value(json!({
            "span": span_json(),
            "locals": {"arg_count": 1, "locals": locals},
            "body": [
                bb(vec![], call_term(0, vec![move_local(1, &cell_ref)], typed_local(2, &fn_ty), 1, 2)),
                bb(stores, json!("Return")),
                bb(vec![], json!("Return"))
            ]
        }))
        .expect("hook body");
        let operand: Operand = serde_json::from_value(copy_local(last, &fn_ty)).expect("operand");
        operand_is_fnptrcell_hook_read(&llbc, &body, &operand)
    };
    let copy = |operand| json!({"Use": [operand, "No"]});
    let cast = |operand| json!({"Cast": ["Transmute", operand, fn_ty.clone()]});
    assert!(is_hook_read(1, &copy), "one copy of the read");
    assert!(is_hook_read(40, &copy), "a long chain of copies");
    assert!(is_hook_read(40, &cast), "a long chain of casts");
}

#[test]
fn fnptrcell_hook_read_requires_the_read_to_be_the_only_definition() {
    let cell_ty = adt_node(0);
    let cell_ref = json!({"Ref": [null, cell_ty, "Shared"]});
    let fn_ty = fnptr_ty();
    let bool_ty = json!({"Scalar": "Bool"});
    let llbc = llbc_with_types(
        "fixture",
        vec![json!({
            "def_id": 0,
            "item_meta": item_meta_json(&["majit_gc", "hook_cell", "FnPtrCell"], "", true),
            "kind": "Opaque"
        })],
        vec![json!({
            "def_id": 0,
            "item_meta": item_meta_json(&["majit_gc", "hook_cell", "FnPtrCell", "get"], "", true),
            "signature": {"is_unsafe": false, "inputs": [cell_ref.clone()], "output": fn_ty.clone()},
            "body": "Opaque"
        })],
    );
    let is_hook_read = |stores: Vec<serde_json::Value>| {
        let body: Unstructured = serde_json::from_value(json!({
            "span": span_json(),
            "locals": {"arg_count": 3, "locals": [
                local_ty(0, &unit_ty()),
                local_ty(1, &cell_ref),
                local_ty(2, &bool_ty),
                local_ty(3, &fn_ty),
                local_ty(4, &fn_ty)
            ]},
            "body": [
                bb(vec![], call_term(0, vec![move_local(1, &cell_ref)], typed_local(4, &fn_ty), 1, 3)),
                bb(vec![], json!({"Switch": {
                    "discr": copy_local(2, &bool_ty),
                    "targets": {"If": [2, 3]}
                }})),
                bb(stores, json!({"Goto": {"target": 3}})),
                bb(vec![], json!("Return"))
            ]
        }))
        .expect("hook body");
        let operand: Operand = serde_json::from_value(copy_local(4, &fn_ty)).expect("operand");
        operand_is_fnptrcell_hook_read(&llbc, &body, &operand)
    };
    assert!(is_hook_read(vec![]), "the cell read is the only definition");
    assert!(
        !is_hook_read(vec![assign_local(
            4,
            &fn_ty,
            json!({"Use": [copy_local(3, &fn_ty), "No"]})
        )]),
        "a parameter may also reach the call"
    );
}

/// A parameter store into a struct this artefact sees as Opaque seeds the
/// call-argument fixpoint once the owning artefact's layout names its slot.
#[test]
fn resolve_fnptr_field_families_seeds_opaque_slot_params() {
    let mut inputs = super::FnPtrFamilyInputs::default();
    inputs
        .layouts
        .insert("mod::Table".into(), vec![None, Some("slot".into())]);
    inputs.stores.push(super::FieldStore::OpaqueSlot {
        struct_path: "mod::Table".into(),
        field_idx: 1,
        kind: super::OpaqueSlotKind::Param {
            narrowed: false,
            fn_path: "c::mod::outer".into(),
            arg_pos: 0,
        },
    });
    inputs.call_args.insert(
        "c::mod::outer".into(),
        vec![vec![super::PathArg::Sources(super::PathSources {
            params: [super::FnPtrSource::whole(("c::mod::outermost".into(), 0))].into(),
            ..Default::default()
        })]],
    );
    inputs.call_args.insert(
        "c::mod::outermost".into(),
        vec![vec![super::PathArg::Sources(super::PathSources {
            can_be_none: true,
            funs: ["c::mod::target".into()].into(),
            ..Default::default()
        })]],
    );
    let (rows, nullable) = super::resolve_fnptr_field_sources(&inputs);
    assert!(nullable.contains(&("mod::Table".into(), "slot".into())));
    assert_eq!(
        rows,
        vec![("mod::Table".into(), "slot".into(), "c::mod::target".into())]
    );
}
