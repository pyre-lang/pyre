use crate::model::{CallTarget, LinkArg, OpKind, ValueType};
use crate::test_support::mir_json;

use majit_charon_reader::{Llbc, ullbc::TyRef};

use crate::front::mir::tests::{
    call_leafs, fixture_item_meta, graph_ops, ident_path, interior_struct, llbc_with_trait_impls,
    std_extern_call_fixture_with_types, u64_ty, window_call_leafs, window_empty_generics,
    window_graph_ops, window_llbc, window_local, window_meta, window_mut_slice, window_opaque_fun,
    window_place, window_shared_slice, window_span, window_u8, window_unwind_and_return_blocks,
    window_usize,
};

fn generics(types: Vec<serde_json::Value>) -> serde_json::Value {
    serde_json::json!({
        "regions": [], "types": types, "const_generics": [], "trait_refs": []
    })
}

/// `k = w_bytes_data(key); entries.get(k)` keeps `k` as one `Ptr(STR)`
/// word (`space.bytes_w` / `BytesDictStrategy.unwrap`). The host
/// `RDict::get` (`rtype_method_get` → `ll_dict_get`) sees two args.
#[test]
fn w_bytes_data_local_stays_str_view_for_rdict_get() {
    use crate::model::{CallTarget, OpKind};

    let rdict_adt = serde_json::json!({
        "Adt": {"id": 0, "builtin": null, "generics": window_empty_generics()}
    });
    let bytes_adt = serde_json::json!({
        "Adt": {"id": 1, "builtin": null, "generics": window_empty_generics()}
    });
    let rdict_ref = serde_json::json!({"Ref": ["Erased", rdict_adt, "Shared"]});
    let bytes_ref = serde_json::json!({"Ref": ["Erased", bytes_adt, "Shared"]});
    let shared = window_shared_slice();
    let n = window_usize();
    let rdict = serde_json::json!({
        "def_id": 0,
        "item_meta": window_meta(&["fixture", "RDict"], true),
        "kind": {"Struct": []}
    });
    let w_bytes = serde_json::json!({
        "def_id": 1,
        "item_meta": window_meta(&["pyre_object", "bytesobject", "W_BytesObject"], true),
        "kind": {"Struct": []}
    });
    let (unwind, ret) = window_unwind_and_return_blocks();
    let w_bytes_data = window_opaque_fun(
        1,
        &["pyre_object", "bytesobject", "w_bytes_data"],
        vec![bytes_ref.clone()],
        shared.clone(),
    );
    let get = window_opaque_fun(
        2,
        &["fixture", "RDict", "get"],
        vec![rdict_ref.clone(), shared.clone()],
        n.clone(),
    );
    let caller = serde_json::json!({
        "def_id": 0,
        "item_meta": window_meta(&["fixture", "w_bytes_data_rdict_get"], true),
        "signature": {"is_unsafe": false, "inputs": [rdict_ref, bytes_ref], "output": n},
        "body": {"Unstructured": {
            "span": window_span(),
            "locals": {"arg_count": 2, "locals": [
                window_local(0, &n),
                window_local(1, &rdict_ref),
                window_local(2, &bytes_ref),
                window_local(3, &shared)
            ]},
            "body": [
                {
                    "statements": [],
                    "kind": "Regular",
                    "terminator": {"span": window_span(), "kind": {"Call": {"call": {
                        "func": {"Regular": {
                            "kind": {"Fun": 1},
                            "generics": window_empty_generics()
                        }},
                        "args": [{"Read": window_place(serde_json::json!({"Local": 2}), &bytes_ref)}]}, "dest": window_place(serde_json::json!({"Local": 3}), &shared), "target": 2, "on_unwind": 1}}}
                },
                unwind,
                {
                    "statements": [],
                    "kind": "Regular",
                    "terminator": {"span": window_span(), "kind": {"Call": {"call": {
                        "func": {"Regular": {
                            "kind": {"Fun": 2},
                            "generics": window_empty_generics()
                        }},
                        "args": [
                            {"Read": window_place(serde_json::json!({"Local": 1}), &rdict_ref)},
                            {"Read": window_place(serde_json::json!({"Local": 3}), &shared)}
                        ]}, "dest": window_place(serde_json::json!({"Local": 0}), &n), "target": 3, "on_unwind": 1}}}
                },
                ret
            ]
        }}
    });
    let llbc = window_llbc(vec![rdict, w_bytes], vec![caller, w_bytes_data, get]);
    let graph = crate::test_support::lower_function(&llbc, "w_bytes_data_rdict_get")
        .expect("lower STR-view RDict::get");
    let leafs = window_call_leafs(&graph);
    assert!(
        !leafs.iter().any(|leaf| {
            leaf == "direct_ptradd"
                || leaf == "__strlen"
                || leaf == crate::runtime_names::shims::GET_RAW_ADDRESS_OF_STRING
        }),
        "STR-view key is not converted to a window; leafs={leafs:?} graph={}",
        graph.dump()
    );
    let get_args: Vec<usize> = window_graph_ops(&graph)
        .into_iter()
        .filter_map(|op| match &op.kind {
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                args,
                ..
            } if segments.last().map(String::as_str) == Some("get") => Some(args.len()),
            OpKind::Call {
                target: CallTarget::Method { name, .. },
                args,
                ..
            } if name == "get" => Some(args.len()),
            _ => None,
        })
        .collect();
    assert_eq!(
        get_args.as_slice(),
        &[2],
        "RDict::get is receiver + STR key; graph={}",
        graph.dump()
    );
    assert!(
        !super::is_rdict_borrowed_key_method("fixture::NotRDictish::get"),
        "fixture::NotRDictish::get is not an RDict method"
    );
    assert!(
        super::is_rdict_borrowed_key_method("fixture::RDict::get_value"),
        "RDict::get_value is rtype_method_get / ll_dict_get"
    );
    assert!(
        !super::is_rdict_borrowed_key_method("fixture::NotRDictish::get_value"),
        "fixture::NotRDictish::get_value is not an RDict method"
    );
}

#[test]
fn rust_vec_std_leaf_accepts_both_callee_spellings() {
    let path = |p: &[&str]| p.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    for p in [
        path(&["alloc", "vec", "<Impl>", "new"]),
        path(&["alloc", "vec", "Vec", "new"]),
        path(&["vec", "Vec", "new"]),
    ] {
        assert_eq!(super::rust_vec_std_leaf(&p), Some("new"), "{p:?}");
    }
    assert_eq!(
        super::rust_vec_std_leaf(&path(&[
            "alloc",
            "vec",
            "<Impl>",
            "clone_from__spec_deadbeef",
        ])),
        Some("clone_from")
    );
    assert_eq!(
        super::rust_vec_std_leaf(&path(&["alloc", "vec", "<Impl>", "resize__spec_1"])),
        Some("resize")
    );
    assert_eq!(
        super::rust_vec_std_leaf(&path(&["vec", "Vec", "clear__spec_2"])),
        Some("clear")
    );
    assert_eq!(
        super::rust_vec_std_leaf(&path(&["vec", "Vec", "try_reserve_exact"])),
        Some("try_reserve_exact")
    );
    for p in [
        path(&["alloc", "boxed", "<Impl>", "new"]),
        path(&["vec", "VecDeque", "new"]),
        path(&["new"]),
    ] {
        assert_eq!(super::rust_vec_std_leaf(&p), None, "{p:?}");
    }
    for (p, leaf) in [
        (path(&["alloc", "vec", "<Impl>", "deref_mut"]), "deref_mut"),
        (path(&["alloc", "vec", "Vec", "deref_mut"]), "deref_mut"),
        (path(&["vec", "Vec", "deref_mut"]), "deref_mut"),
        (
            path(&["alloc", "vec", "<Impl>", "as_mut_slice"]),
            "as_mut_slice",
        ),
        (path(&["vec", "Vec", "as_slice"]), "as_slice"),
    ] {
        assert_eq!(super::rust_vec_slice_view_leaf(&p), Some(leaf), "{p:?}");
    }
    for p in [
        path(&["alloc", "vec", "<Impl>", "extend_from_slice"]),
        path(&["alloc", "vec", "Vec", "extend_from_slice"]),
        path(&["vec", "Vec", "extend_from_slice"]),
    ] {
        assert_eq!(
            super::rust_vec_std_leaf(&p),
            Some("extend_from_slice"),
            "{p:?}"
        );
        assert!(super::path_is_vec_extend_from_slice(&p.join("::")), "{p:?}");
    }
    assert!(super::path_is_vec_slice_view("vec::Vec::deref_mut"));
    assert!(!super::path_is_vec_slice_view("vec::Vec::push"));
    assert!(super::path_is_vec_extend_from_slice(
        "alloc::vec::<Impl>::extend_from_slice"
    ));
    assert!(!super::path_is_vec_extend_from_slice("vec::Vec::extend"));
    assert!(super::path_is_build_refs_pair_abi(
        "pyre_interpreter::runtime_ops::build_list_from_refs"
    ));
    assert!(super::path_is_build_refs_pair_abi(
        "pyre_interpreter::build_tuple_from_refs"
    ));
    assert!(!super::path_is_build_refs_pair_abi(
        "pyre_interpreter::runtime_ops::build_map_from_refs"
    ));
    assert_eq!(
        super::rust_vec_std_leaf(&path(&[
            "vec",
            "Vec",
            "<impl core::ops::deref::Deref<alloc::vec::Vec<v0,v1>>>",
            "deref",
        ])),
        Some("deref")
    );
}

#[test]
fn is_std_vec_extend_from_slice_requires_vec_identity() {
    let path = |p: &[&str]| p.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    assert!(super::is_std_vec_extend_from_slice(&path(&[
        "alloc",
        "vec",
        "<Impl>",
        "extend_from_slice",
    ])));
    assert!(super::is_std_vec_extend_from_slice(&path(&[
        "alloc",
        "vec",
        "Vec",
        "extend_from_slice",
    ])));
    assert!(super::is_std_vec_extend_from_slice(&path(&[
        "vec",
        "Vec",
        "extend_from_slice",
    ])));
    assert!(!super::is_std_vec_extend_from_slice(&path(&[
        "extend_from_slice"
    ])));
    assert!(!super::is_std_vec_extend_from_slice(&path(&[
        "mycrate",
        "extend_from_slice",
    ])));
    assert!(!super::is_std_vec_extend_from_slice(&path(&[
        "mycrate",
        "bytes",
        "extend_from_slice",
    ])));
}

#[test]
fn rust_vec_slice_view_accepts_inherent_and_trait_impl_spellings() {
    let cases = [
        ("alloc::vec::<Impl>::deref", super::RustVecSliceView::Deref),
        (
            "alloc::vec::<Impl>::deref_mut",
            super::RustVecSliceView::DerefMut,
        ),
        (
            "alloc::vec::<Impl>::as_slice",
            super::RustVecSliceView::AsSlice,
        ),
        (
            "alloc::vec::<Impl>::as_mut_slice",
            super::RustVecSliceView::AsMutSlice,
        ),
        ("vec::Vec::deref", super::RustVecSliceView::Deref),
        ("vec::Vec::as_slice", super::RustVecSliceView::AsSlice),
        (
            "vec::Vec::<impl core::ops::deref::Deref<alloc::vec::Vec<v0,v1>>>::deref",
            super::RustVecSliceView::Deref,
        ),
        (
            "vec::Vec::<impl core::ops::deref::DerefMut<alloc::vec::Vec<v0,v1>>>::deref_mut",
            super::RustVecSliceView::DerefMut,
        ),
        (
            "vec::Vec::<impl core::ops::deref::Deref<alloc::vec::Vec<v0,v1>>>::as_slice",
            super::RustVecSliceView::AsSlice,
        ),
        (
            "alloc::vec::Vec::<impl core::ops::deref::Deref<alloc::vec::Vec<v0,v1>>>::as_mut_slice",
            super::RustVecSliceView::AsMutSlice,
        ),
    ];
    for (path, view) in cases {
        assert_eq!(super::rust_vec_slice_view(path), Some(view), "{path}");
    }
    assert_eq!(
        super::rust_vec_slice_view("core::slice::<Impl>::as_slice"),
        None
    );
    assert_eq!(
        super::rust_vec_slice_view(
            "vec::Vec::<impl core::ops::index::Index<core::ops::range::RangeFull>>::index"
        ),
        None
    );
    let index = [
        "vec",
        "Vec",
        "<impl core::ops::index::Index<core::ops::range::RangeFull>>",
        "index",
    ]
    .into_iter()
    .map(str::to_string)
    .collect::<Vec<_>>();
    assert_eq!(super::rust_vec_std_leaf(&index), Some("index"));
}

#[test]
fn rust_vec_clone_path_accepts_inherent_and_trait_impl_spellings() {
    for path in [
        "alloc::vec::<Impl>::clone",
        "alloc::vec::Vec::clone",
        "vec::Vec::clone",
        "vec::Vec::<impl core::clone::Clone<alloc::vec::Vec<v0,v1>>>::clone",
        "alloc::vec::Vec::<impl core::clone::Clone<alloc::vec::Vec<v0,v1>>>::clone",
    ] {
        assert!(super::rust_vec_clone_path(path), "{path}");
    }
    assert!(!super::rust_vec_clone_path("alloc::vec::<Impl>::deref"));
    assert!(!super::rust_vec_clone_path(
        "core::clone::impls::<Impl>::clone"
    ));
    assert!(!super::rust_vec_clone_path("core::clone::<Impl>::clone"));
}

fn one_word_item_ty() -> serde_json::Value {
    use crate::front::mir::tests::{named_adt, usize_ty};
    named_adt(1, vec![usize_ty()])
}

fn one_word_item_decls() -> Vec<serde_json::Value> {
    use crate::front::mir::tests::{struct_field_json, type_decl_struct, usize_ty};
    vec![
        type_decl_struct(0, &["alloc", "vec", "Vec"], vec![]),
        type_decl_struct(
            1,
            &["fixture", "Item"],
            vec![struct_field_json("value", usize_ty())],
        ),
    ]
}

fn one_word_item_vec_llbc(
    caller: &str,
    extra_funs: Vec<serde_json::Value>,
) -> (serde_json::Value, Llbc) {
    use crate::front::mir::tests::{
        copy_impl_json, marker_copy_trait_decl, named_adt, trait_clone_call_fixture_full, vec_of,
    };
    let vec_ty = vec_of(one_word_item_ty());
    let llbc = trait_clone_call_fixture_full(
        caller,
        vec_ty.clone(),
        one_word_item_decls(),
        vec![marker_copy_trait_decl()],
        vec![copy_impl_json(named_adt(1, vec![]))],
        extra_funs,
    );
    (vec_ty, llbc)
}

/// `Vec<Item { value: usize }>` is the Int `ll_copy`. A field write and an
/// opaque `fn(&mut Vec<Item>)` elsewhere are not a proof.
#[test]
fn rust_vec_clone_path_accepts_one_word_copy_struct_item() {
    use crate::front::mir::tests::{
        field_write_fun_decl, opaque_mut_take_fun_decls, usize_ty, vec_of,
    };
    let item = one_word_item_ty();
    let mut extra = opaque_mut_take_fun_decls(vec_of(item.clone()));
    extra.push(field_write_fun_decl(3, item, usize_ty()));
    let (vec_ty, llbc) = one_word_item_vec_llbc("clone_one_word_item_vec", extra);
    let ty = serde_json::from_value::<TyRef>(vec_ty).expect("Vec TyRef");
    assert!(
        super::tyref_vec_clone_is_ll_copy(&ty, &llbc),
        "Vec of a named one-word Copy struct is ll_copy"
    );
}

#[test]
fn rust_vec_clone_path_accepts_index_mut_slot_write_item() {
    use crate::front::mir::tests::copy_struct_index_mut_slot_write_fixture;
    let (llbc, _item, vec_ty) = copy_struct_index_mut_slot_write_fixture();
    let ty = serde_json::from_value::<TyRef>(vec_ty).expect("Vec TyRef");
    assert!(
        super::tyref_vec_clone_is_ll_copy(&ty, &llbc),
        "Vec of a one-word Copy struct is ll_copy with an IndexMut slot write in the artefact"
    );
}

/// Projection of `Vec<Item { value: usize }>` is `VecItemKind::Int` with
/// physical spelling `usize` / Unsigned header. `&[Item]` is the same Int pair.
#[test]
fn one_word_copy_struct_vec_projection_is_unsigned_int() {
    use majit_ir::rvec::VecItemKind;
    let (vec_ty, llbc) = one_word_item_vec_llbc("clone_one_word_item_vec", Vec::new());
    let ty = serde_json::from_value::<TyRef>(vec_ty).expect("Vec TyRef");
    let proj = super::tyref_rust_vec_projection(&ty, &llbc)
        .expect("Vec of a one-word Copy struct is a RustVec");
    assert_eq!(proj.kind, VecItemKind::Int);
    assert_eq!(proj.annotation_item, "usize");
    assert_eq!(
        super::tyref_one_word_vec_ast(&ty, &llbc).as_deref(),
        Some("Vec<usize>")
    );
    assert_eq!(
        super::rust_vec_header_lltype(
            proj.kind,
            Some(&proj.annotation_item),
            None,
            &Default::default()
        ),
        super::rust_vec_header_lltype(VecItemKind::Int, Some("usize"), None, &Default::default()),
    );
    let slice = serde_json::json!({
        "Ref": ["'_", { "Slice": [one_word_item_ty(), null] }, "Shared"]
    });
    let slice_ty = serde_json::from_value::<TyRef>(slice).expect("slice TyRef");
    assert_eq!(
        super::tyref_pair_slice_item_kind(&slice_ty, &llbc),
        Some(VecItemKind::Int)
    );
}

#[test]
fn signed_byte_vec_as_ptr_converts_the_header_and_wraps_ccharp() {
    let i8_ty = serde_json::json!({"Scalar": {"Integer": {"Signed": "I8"}}});
    let vec_ty = serde_json::json!({
        "Adt": {"id": 0, "generics": generics(vec![i8_ty.clone()])}
    });
    let i8_ptr = serde_json::json!({"RawPtr": [i8_ty.clone(), "Const"]});
    let i8_mut_ptr = serde_json::json!({"RawPtr": [i8_ty, "Mut"]});
    let vec_decl = {
        let name: Vec<serde_json::Value> = ["alloc", "vec", "Vec"]
            .iter()
            .map(|s| serde_json::json!({"Ident": [s, 0]}))
            .collect();
        serde_json::json!({
            "def_id": 0,
            "item_meta": mir_json::item_meta(
                serde_json::json!({"data": {
                    "file_id": 0,
                    "beg": {"line": 1, "col": 0},
                    "end": {"line": 1, "col": 1}
                }}),
                &name,
                false,
            ),
            "kind": {"Struct": []},
        })
    };
    let expected = super::rust_vec_as_ptr_helper_segments();
    for (caller, leaf, dest_ty) in [
        ("vec_i8_as_ptr", "as_ptr", i8_ptr),
        ("vec_i8_as_mut_ptr", "as_mut_ptr", i8_mut_ptr),
    ] {
        let llbc = std_extern_call_fixture_with_types(
            caller,
            &["alloc", "vec", "<Impl>", leaf],
            &[vec_ty.clone()],
            dest_ty,
            vec![vec_decl.clone()],
        );
        let graph =
            crate::test_support::lower_function(&llbc, caller).expect("lower Vec<i8> as_ptr");
        let ops = graph_ops(&graph);
        assert!(
            ops.iter().any(|op| matches!(
                &op.kind,
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                } if *segments == expected
            )),
            "Vec::{leaf} on Vec<i8> must call {expected:?}; ops={ops:?}"
        );
        assert!(
            !ops.iter().any(|op| matches!(
                &op.kind,
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                } if segments.last().map(String::as_str) == Some(leaf)
            )),
            "Vec::{leaf} on Vec<i8> must not stay residual; ops={ops:?}"
        );
        let as_ptr_arg = ops.iter().find_map(|op| match &op.kind {
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                args,
                ..
            } if *segments == expected => args.first().and_then(LinkArg::as_variable).cloned(),
            _ => None,
        });
        let as_ptr_arg = as_ptr_arg.expect("ll_vec_as_ptr argument");
        let r_uint_src = ops.iter().find_map(|op| match &op.kind {
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                args,
                ..
            } if op.result.as_ref() == Some(&as_ptr_arg)
                && segments.last().map(String::as_str) == Some("r_uint") =>
            {
                args.first().and_then(LinkArg::as_variable).cloned()
            }
            _ => None,
        });
        let r_uint_src = r_uint_src.expect("ll_vec_as_ptr argument is r_uint of the header");
        assert!(
            ops.iter().any(|op| match &op.kind {
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                } if op.result.as_ref() == Some(&r_uint_src)
                    && segments.last().map(String::as_str) == Some("cast_ptr_to_int") =>
                {
                    true
                }
                _ => false,
            }),
            "Vec::{leaf} header is cast_ptr_to_int then r_uint; ops={ops:?}"
        );
        let items = ops.iter().find_map(|op| match &op.kind {
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } if *segments == expected => op.result.clone(),
            _ => None,
        });
        let items = items.expect("ll_vec_as_ptr result");
        assert!(
            ops.iter().any(|op| match &op.kind {
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    args,
                    ..
                } if segments.last().map(String::as_str) == Some("cast_int_to_ptr")
                    && args.len() == 2
                    && args.get(1).and_then(LinkArg::as_variable) == Some(&items) =>
                {
                    true
                }
                _ => false,
            }),
            "Vec::{leaf} items word is cast_int_to_ptr(CCHARP); ops={ops:?}"
        );
    }
}

#[test]
fn rust_vec_as_len_helper_segments_match_the_rvec_path() {
    let expected: Vec<String> = majit_ir::rvec::VEC_AS_LEN
        .split("::")
        .map(str::to_string)
        .collect();
    assert_eq!(super::rust_vec_as_len_helper_segments(), expected);
}

#[test]
fn native_kind_none_vec_spelling_matches_header_vecs() {
    assert!(super::native_kind_none_vec_spelling("Vec<u8>"));
    assert!(super::native_kind_none_vec_spelling("*mut Vec<u8>"));
    assert!(super::native_kind_none_vec_spelling("&mut Vec<u8>"));
    assert!(super::native_kind_none_vec_spelling("alloc::vec::Vec<u8>"));
    assert!(!super::native_kind_none_vec_spelling("[u8]"));
    assert!(!super::native_kind_none_vec_spelling("&mut [u8]"));
    assert!(!super::native_kind_none_vec_spelling("Vec<usize>"));
    assert!(!super::native_kind_none_vec_spelling("Vec<String>"));
}

/// `Vec<&str>::new()` is `ll_vec_newemptylist_r`: the item is a one-word
/// STR view, so the constructor is the Ref-bank empty header, not a
/// residual `vec::Vec::new`.
#[test]
fn str_view_item_vec_new_retargets_to_the_vec_helper() {
    use majit_ir::rvec::{VecItemKind, VecOp, vec_helper_path};

    let str_ref = serde_json::json!({
        "Ref": ["Erased", {"Adt": {"builtin": "Str"}}, "Shared"]
    });
    let vec_ty = serde_json::json!({
        "Adt": {"id": 0, "generics": generics(vec![str_ref])}
    });
    let vec_decl = {
        let name: Vec<serde_json::Value> = ["alloc", "vec", "Vec"]
            .iter()
            .map(|s| serde_json::json!({"Ident": [s, 0]}))
            .collect();
        serde_json::json!({
            "def_id": 0,
            "item_meta": mir_json::item_meta(
                serde_json::json!({"data": {
                    "file_id": 0,
                    "beg": {"line": 1, "col": 0},
                    "end": {"line": 1, "col": 1}
                }}),
                &name,
                false,
            ),
            "kind": {"Struct": []},
        })
    };
    let llbc = std_extern_call_fixture_with_types(
        "vec_str_new",
        &["alloc", "vec", "<Impl>", "new"],
        &[],
        vec_ty,
        vec![vec_decl],
    );
    let graph =
        crate::test_support::lower_function(&llbc, "vec_str_new").expect("lower Vec<&str>::new");
    let expected: Vec<String> = vec_helper_path(VecOp::NewEmpty, VecItemKind::Ref)
        .split("::")
        .map(str::to_string)
        .collect();
    let ops = graph_ops(&graph);
    assert!(
        ops.iter().any(|op| matches!(
            &op.kind,
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } if *segments == expected
        )),
        "Vec::new on Vec<&str> must call {expected:?}; ops={ops:?}"
    );
    assert!(
        !ops.iter().any(|op| matches!(
            &op.kind,
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } if segments == &["vec".to_string(), "Vec".to_string(), "new".to_string()]
        )),
        "Vec::new on Vec<&str> must not stay residual vec::Vec::new; ops={ops:?}"
    );
}

#[test]
fn payload_enum_vec_deref_stays_residual() {
    let slot_ty = serde_json::json!({
        "Adt": {"id": 1, "generics": generics(vec![])}
    });
    let vec_ty = serde_json::json!({
        "Adt": {"id": 0, "generics": generics(vec![slot_ty.clone()])}
    });
    let slot_slice = serde_json::json!({
        "Ref": ["'_", {"Slice": [slot_ty, null]}, "Shared"]
    });
    let item_meta = |path: &[&str]| {
        let name: Vec<serde_json::Value> = path
            .iter()
            .map(|s| serde_json::json!({"Ident": [s, 0]}))
            .collect();
        mir_json::item_meta(
            serde_json::json!({"data": {
                "file_id": 0,
                "beg": {"line": 1, "col": 0},
                "end": {"line": 1, "col": 1}
            }}),
            &name,
            false,
        )
    };
    let vec_decl = serde_json::json!({
        "def_id": 0,
        "item_meta": item_meta(&["alloc", "vec", "Vec"]),
        "kind": {"Struct": []}
    });
    let slot_decl = serde_json::json!({
        "def_id": 1,
        "item_meta": item_meta(&["fixture", "SlotValue"]),
        "kind": {"Enum": [
            {"name": "Int", "fields": [{
                "name": "v",
                "ty": {"Scalar": {"Integer": {"Signed": "I64"}}},
                "attr_info": null
            }]}
        ]}
    });
    let llbc = std_extern_call_fixture_with_types(
        "vec_slot_deref",
        &["vec", "Vec", "deref"],
        &[vec_ty],
        slot_slice,
        vec![vec_decl, slot_decl],
    );
    let graph =
        super::lower_function(&llbc, "vec_slot_deref").expect("payload-enum Vec deref must lower");
    let leafs = call_leafs(&graph_ops(&graph));
    assert!(
        leafs.iter().any(|leaf| leaf == "deref"),
        "Vec<SlotValue>::deref stays residual; leafs={leafs:?}"
    );
    assert!(
        !leafs.iter().any(|leaf| leaf.starts_with("ll_vec_items")),
        "payload-enum Vec deref is not a pair view; leafs={leafs:?}"
    );
}

/// `code.varnames.len()` and `code.localspluskinds[i]` share one field
/// read. Each use gets its own fat-pointer word; the shared read is
/// not a `Vec` component and is not rewritten in place.
#[test]
fn fat_box_len_and_index_keep_the_field_read() {
    use crate::flowspace::model::ConstValue;
    use crate::model::{FieldDescriptor, FunctionGraph, LinkArg, OpKind, ValueType, VecFieldPart};

    let mut graph = FunctionGraph::new("fat_box_field");
    let code = graph
        .push_op_var(
            graph.startblock,
            OpKind::input("code", ValueType::Ref(None)),
            true,
        )
        .expect("code");
    let varnames = graph
        .push_op_var(
            graph.startblock,
            OpKind::FieldRead {
                base: code.clone(),
                field: FieldDescriptor::new("varnames", Some("bytecode::CodeObject".into())),
                ty: ValueType::Ref(None),
                pure: true,
            },
            true,
        )
        .expect("varnames");
    let marked = vec![varnames.clone()];
    let bb = graph.startblock;
    let len = super::retarget_fat_operand(&mut graph, &marked, bb, &varnames, VecFieldPart::FatLen)
        .expect("same-block len");
    let data =
        super::retarget_fat_operand(&mut graph, &marked, bb, &varnames, VecFieldPart::FatData)
            .expect("same-block data");
    assert_ne!(len, varnames);
    assert_ne!(data, varnames);
    assert_ne!(len, data);
    assert!(
        super::retarget_fat_operand(&mut graph, &marked, bb, &code, VecFieldPart::FatLen).is_none()
    );
    assert!(
        super::retarget_fat_operand(&mut graph, &[], bb, &varnames, VecFieldPart::FatLen).is_none()
    );
    let mut saw_original = false;
    let mut saw_len = false;
    let mut saw_data = false;
    for op in graph
        .blocks
        .iter()
        .flat_map(|block| block.operations.iter())
    {
        let OpKind::FieldRead {
            base, field, ty, ..
        } = &op.kind
        else {
            continue;
        };
        if op.result.as_ref() == Some(&varnames) {
            saw_original = field.vec_part.is_none()
                && !field.inline_vec
                && field.name == "varnames"
                && field.owner_root.as_deref() == Some("bytecode::CodeObject")
                && base == &code;
        } else if op.result.as_ref() == Some(&len) {
            saw_len = field.vec_part == Some(VecFieldPart::FatLen)
                && field.name == "varnames"
                && field.owner_root.as_deref() != Some("alloc::vec::Vec")
                && base == &code
                && matches!(ty, ValueType::Int);
        } else if op.result.as_ref() == Some(&data) {
            saw_data = field.vec_part == Some(VecFieldPart::FatData)
                && base == &code
                && matches!(ty, ValueType::Ref(None));
        }
    }
    assert!(saw_original, "shared field read stays whole");
    assert!(saw_len, "len reads the metadata word");
    assert!(saw_data, "index reads the data word");

    let mut raw_graph = FunctionGraph::new("raw_fat_box");
    let raw_base = raw_graph
        .push_op_var(
            raw_graph.startblock,
            OpKind::input("raw", ValueType::Int),
            true,
        )
        .expect("raw");
    let raw_box = raw_graph
        .push_op_var(
            raw_graph.startblock,
            OpKind::FieldRead {
                base: raw_base,
                field: FieldDescriptor::new("items", Some("RawOwner".into()))
                    .with_owner_declared_gc(Some(false)),
                ty: ValueType::Int,
                pure: true,
            },
            true,
        )
        .expect("items");
    let start = raw_graph.startblock;
    let raw_data = super::retarget_fat_operand(
        &mut raw_graph,
        &[raw_box.clone()],
        start,
        &raw_box,
        VecFieldPart::FatData,
    )
    .expect("raw data word");
    let raw_ty = raw_graph.blocks.iter().find_map(|block| {
        block.operations.iter().find_map(|op| {
            if op.result.as_ref() != Some(&raw_data) {
                return None;
            }
            match &op.kind {
                OpKind::FieldRead { ty, .. } => Some(ty.clone()),
                _ => None,
            }
        })
    });
    assert!(
        matches!(raw_ty, Some(ValueType::Int)),
        "a raw owner's fat data word is an address"
    );

    let (next, inputs) = graph.create_block_with_arg_vars(1);
    graph.set_goto(graph.startblock, next, vec![varnames.clone()]);
    let hopped =
        super::retarget_fat_operand(&mut graph, &marked, next, &inputs[0], VecFieldPart::FatLen)
            .expect("one phi hop");
    let block = graph.block(next);
    let last = block.operations.last().expect("phi retarget");
    assert_eq!(last.result.as_ref(), Some(&hopped));
    match &last.kind {
        OpKind::FieldRead {
            base, field, ty, ..
        } => {
            assert_eq!(base, &code);
            assert_eq!(field.vec_part, Some(VecFieldPart::FatLen));
            assert_eq!(field.name, "varnames");
            assert!(matches!(ty, ValueType::Int));
        }
        other => panic!("phi copy must retarget, got {other:?}"),
    }

    let mut other = FunctionGraph::new("fat_const_phi");
    let (merge, merge_inputs) = other.create_block_with_arg_vars(1);
    other.set_goto_mixed(
        other.startblock,
        merge,
        vec![LinkArg::from(ConstValue::Int(1))],
    );
    let dummy = other.alloc_value_var();
    assert!(
        super::retarget_fat_operand(
            &mut other,
            &[dummy],
            merge,
            &merge_inputs[0],
            VecFieldPart::FatLen,
        )
        .is_none(),
        "a constant phi is not a fat field"
    );
}

/// The Sized gate: a shared reference to a fat pointee (`&[T]`, spelled
/// `{"Ref":[_, {"Slice": elem}, "Shared"]}`) has no ADT def-id, so
/// `type_node_shared_ref_pointee` + `adt_node_def_id` must NOT accept it;
/// while a shared ref to a nominal `{"Adt": {"id": N}}` pointee
/// DOES. Uses the existing `Llbc::from_slice` minimal-fixture pattern
/// (`llbc_with_trait_impls` in this file), no real corpus.
/// A one-word-item `&[T]` / `&mut [T]` is a pair slice. A host
/// `&[u8]`, a borrowed array, a double borrow and a bare slice
/// are not. BytesBlock / STR views share the `&[u8]` spelling and
/// are identified by provenance, not by this type predicate.
#[test]
fn pair_slice_item_kind_is_one_borrow_over_a_one_word_slice() {
    use majit_ir::rvec::VecItemKind;
    let file = mir_json::krate(
        "fixture",
        serde_json::json!({"type_decls": [{
            "def_id": 0,
            "item_meta": fixture_item_meta(ident_path(&["PyObject"])),
            "kind": {"Struct": []}
        }]}),
    );
    let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture Llbc parses");
    let usize_ty = serde_json::json!({ "Scalar": { "Integer": { "Unsigned": "Usize" } } });
    let objptr = serde_json::json!({
        "RawPtr": [{"Adt": {"id": 0, "generics": {"types": []}}}, "Mut"]
    });
    let kind = |node: serde_json::Value| {
        super::tyref_pair_slice_item_kind(&TyRef::Other(node.into()), &llbc)
    };
    assert_eq!(
        kind(serde_json::json!({ "Ref": ["'_", { "Slice": [usize_ty.clone(), null] }, "Shared"] })),
        Some(VecItemKind::Int)
    );
    assert_eq!(
        kind(
            serde_json::json!({ "Ref": ["'_", { "Slice": [{ "Scalar": { "Float": "F64" } }, null] }, "Mut"] })
        ),
        Some(VecItemKind::Float)
    );
    assert_eq!(
        kind(
            serde_json::json!({ "Ref": ["'_", { "Slice": [{ "Scalar": { "Integer": { "Unsigned": "U8" } } }, null] }, "Shared"] })
        ),
        None
    );
    assert!(super::tyref_is_fat_slice(
        &TyRef::Other(serde_json::json!({
            "Ref": ["'_", { "Slice": [{ "Scalar": { "Integer": { "Unsigned": "U8" } } }, null] }, "Shared"]
        }).into()),
        &llbc,
    ));
    assert!(super::tyref_is_fat_slice(
        &TyRef::Other(
            serde_json::json!({
                "Ref": ["'_", { "Slice": [usize_ty.clone(), null] }, "Shared"]
            })
            .into()
        ),
        &llbc,
    ));
    assert!(!super::tyref_is_fat_slice(
        &TyRef::Other(serde_json::json!({
            "Ref": ["'_", { "Array": [usize_ty.clone(), { "Value": { "Scalar": { "Unsigned": ["Usize", "4"] } } }] }, "Shared"]
        }).into()),
        &llbc,
    ));
    assert_eq!(
        kind(
            serde_json::json!({ "Ref": ["'_", { "Array": [usize_ty.clone(), { "Value": { "Scalar": { "Unsigned": ["Usize", "4"] } } }] }, "Shared"] })
        ),
        None
    );
    assert_eq!(
        kind(
            serde_json::json!({ "Ref": ["'_", { "Ref": ["'_", { "Slice": [usize_ty.clone(), null] }, "Shared"] }, "Shared"] })
        ),
        None
    );
    assert_eq!(
        kind(serde_json::json!({ "Slice": [usize_ty.clone(), null] })),
        None
    );
    assert_eq!(super::spelling_pair_field_kind("[PyObjectRef]"), None);
    assert_eq!(super::spelling_pair_field_kind("[*mut PyObject]"), None);
    assert_eq!(
        super::spelling_pair_field_kind("[*const pyre_object::PyObject]"),
        None
    );
    assert_eq!(
        super::spelling_pair_field_kind("[*mut u8]"),
        Some(VecItemKind::Int),
        "*mut u8 is rffi.CCHARP, a word"
    );
    assert_eq!(
        super::spelling_pair_field_kind("[GCREF]"),
        Some(VecItemKind::Ref)
    );
    assert!(super::gcref_item_spelling("GCREF"));
    assert!(super::gcref_item_spelling("majit_gc::GCREF"));
    assert!(!super::gcref_item_spelling("*mut u8"));
    assert_eq!(
        super::spelling_pair_field_kind("[usize]"),
        Some(VecItemKind::Int)
    );
    assert_eq!(
        super::spelling_pair_field_kind("&[usize]"),
        Some(VecItemKind::Int)
    );
    assert_eq!(super::spelling_pair_field_kind("&&[usize]"), None);
    assert_eq!(super::spelling_pair_field_kind("&[u8]"), None);
    assert_eq!(super::spelling_pair_field_kind("[u8]"), None);
    assert_eq!(
        kind(serde_json::json!({
            "Ref": ["'_", { "Slice": [objptr.clone(), null] }, "Mut"]
        })),
        Some(VecItemKind::Ref),
        "object-pointer &mut [T] is the {{ptr, len}} view"
    );
    assert_eq!(
        kind(serde_json::json!({
            "Ref": ["'_", { "Slice": [objptr, null] }, "Shared"]
        })),
        None,
        "object-pointer &[T] stays the length-prefixed object array"
    );
    // A slice of a Copy associated type is the same `{ptr, len}` fat
    // pointer. Unique-impl resolution spells a raw pointer; an
    // unresolved projection is still one word.
    let ptr = serde_json::json!({"RawPtr": [usize_ty.clone(), "Mut"]});
    let binding = serde_json::json!({
        "kind": {"TraitType": [0, 0]},
        "skip_binder": {"value": ptr}
    });
    let row = serde_json::json!({
        "impl_trait": {"id": 0, "generics": {"types": []}},
        "types": [binding],
        "implied_trait_refs": []
    });
    let unique = llbc_with_trait_impls(serde_json::json!([row.clone()]));
    let projection = serde_json::json!({"TraitType": [
        {"kind": {"Clause": {"Bound": [0, 0]}}, "trait_decl_ref": {"skip_binder": {"id": 0}}},
        0,
        mir_json::no_generics(),
    ]});
    let slice_of = |item: serde_json::Value| serde_json::json!({ "Ref": ["'_", { "Slice": [item, null] }, "Shared"] });
    assert_eq!(
        super::tyref_pair_slice_item_kind(
            &TyRef::Other(slice_of(projection.clone()).into()),
            &unique
        ),
        Some(VecItemKind::Int),
        "unique-impl *mut usize is a word (`rffi.CCHARP` / Address)"
    );
    let ambiguous = llbc_with_trait_impls(serde_json::json!([row.clone(), row]));
    assert_eq!(
        super::tyref_pair_slice_item_kind(&TyRef::Other(slice_of(projection).into()), &ambiguous),
        Some(VecItemKind::Ref)
    );
}

/// `&&[T]` / `&mut &[T]` field storage is one pointer word
/// (`symbolic.py` `get_size`). `*const &[T]` is already one pointer.
#[test]
fn spelling_pair_field_kind_nested_ref_is_one_pointer_word() {
    assert_eq!(super::spelling_pair_field_kind("&&[usize]"), None);
    assert_eq!(super::spelling_pair_field_kind("&mut &[usize]"), None);
    assert_eq!(super::spelling_pair_field_kind("*const &[usize]"), None);
    assert_eq!(super::spelling_pair_field_kind("*mut &mut [usize]"), None);
    assert_eq!(super::spelling_pair_field_kind("&&[u8]"), None);
}

/// Nested `(ptr, len)` items of an `as_chunks` dest tuple allocate and
/// field-read through the inner 2-tuple owner
/// (`rtuple.py` `TupleRepr.newtuple` / `getitem_internal`).
#[test]
fn as_chunks_nested_pair_items_use_the_inner_tuple_owner() {
    let u8_ty = window_u8();
    let n = window_usize();
    let shared = window_shared_slice();
    let array_len = serde_json::json!([
        {"Integer": {"Unsigned": ["Usize", "8"]}},
        n
    ]);
    let array_ty = serde_json::json!({"Array": [u8_ty.clone(), array_len, null]});
    let chunks_ty = serde_json::json!({
        "Ref": ["Erased", {"Slice": [array_ty, null]}, "Shared"]
    });
    let tuple_ty = serde_json::json!({
        "Adt": {
            "id": 0,
            "builtin": "Tuple",
            "generics": {
                "regions": [],
                "types": [chunks_ty.clone(), shared.clone()],
                "const_generics": [],
                "trait_refs": []
            }
        }
    });
    let (unwind, ret) = window_unwind_and_return_blocks();
    let as_chunks = window_opaque_fun(
        1,
        &["core", "slice", "<Impl>", "as_chunks"],
        vec![shared.clone()],
        tuple_ty.clone(),
    );
    let slice_len = window_opaque_fun(
        2,
        &["core", "slice", "<Impl>", "len"],
        vec![chunks_ty.clone()],
        n.clone(),
    );
    let tuple_place = window_place(serde_json::json!({"Local": 2}), &tuple_ty);
    let chunks_place = window_place(
        serde_json::json!({"Projection": [tuple_place, {"Field": [null, 0]}]}),
        &chunks_ty,
    );
    let caller = serde_json::json!({
        "def_id": 0,
        "item_meta": window_meta(&["fixture", "as_chunks_nested_pair"], true),
        "signature": {"is_unsafe": true, "inputs": [shared.clone()], "output": n.clone()},
        "body": {"Unstructured": {
            "span": window_span(),
            "locals": {"arg_count": 1, "locals": [
                window_local(0, &n),
                window_local(1, &shared),
                window_local(2, &tuple_ty)
            ]},
            "body": [
                {
                    "statements": [],
                    "kind": "Regular",
                    "terminator": {"span": window_span(), "kind": {"Call": {"call": {
                        "func": {"Regular": {
                            "kind": {"Fun": 1},
                            "generics": {
                                "regions": [],
                                "types": [],
                                "const_generics": [[{"Integer": {"Unsigned": ["Usize", "8"]}}, n.clone()]],
                                "trait_refs": []
                            }
                        }},
                        "args": [{"Read": window_place(serde_json::json!({"Local": 1}), &shared)}]
                    }, "dest": window_place(serde_json::json!({"Local": 2}), &tuple_ty), "target": 2, "on_unwind": 1}}}
                },
                unwind,
                {
                    "statements": [],
                    "kind": "Regular",
                    "terminator": {"span": window_span(), "kind": {"Call": {"call": {
                        "func": {"Regular": {
                            "kind": {"Fun": 2},
                            "generics": window_empty_generics()
                        }},
                        "args": [{"Read": chunks_place}]
                    }, "dest": window_place(serde_json::json!({"Local": 0}), &n), "target": 3, "on_unwind": 1}}}
                },
                ret
            ]
        }}
    });
    let llbc = window_llbc(vec![], vec![caller, as_chunks, slice_len]);
    let graph = crate::test_support::lower_function(&llbc, "as_chunks_nested_pair")
        .expect("lower as_chunks dest nested pair");
    let inner = super::nested_ptr_len_tuple_owner();
    let mut inner_allocs = 0usize;
    let mut inner_writes = 0usize;
    let mut inner_reads = 0usize;
    let mut parent_item_ty = Vec::new();
    for op in window_graph_ops(&graph) {
        match &op.kind {
            OpKind::Call {
                target: CallTarget::SyntheticTransparentCtor { name, .. },
                result_ty,
                ..
            } if name == &inner => {
                assert_eq!(
                    result_ty,
                    &ValueType::Ref(Some(inner.clone())),
                    "inner alloc; graph={}",
                    graph.dump()
                );
                inner_allocs += 1;
            }
            OpKind::FieldWrite { field, ty, .. }
                if field.owner_root.as_deref() == Some(inner.as_str()) =>
            {
                assert!(
                    field.name == "__pos_0" || field.name == "__pos_1",
                    "inner write {}; graph={}",
                    field.name,
                    graph.dump()
                );
                inner_writes += 1;
                let _ = ty;
            }
            OpKind::FieldWrite { field, ty, .. }
                if field.name.starts_with("__pos_")
                    && majit_ir::descr::is_shaped_tuple_name(
                        field.owner_root.as_deref().unwrap_or(""),
                    )
                    && field.owner_root.as_deref() != Some(inner.as_str()) =>
            {
                parent_item_ty.push((
                    field.owner_root.clone().unwrap_or_default(),
                    field.name.clone(),
                    ty.clone(),
                ));
            }
            OpKind::FieldRead { field, ty, .. }
                if field.owner_root.as_deref() == Some(inner.as_str()) =>
            {
                assert!(
                    field.name == "__pos_0" || field.name == "__pos_1",
                    "inner read {}; graph={}",
                    field.name,
                    graph.dump()
                );
                inner_reads += 1;
                let _ = ty;
            }
            OpKind::FieldRead { field, ty, .. }
                if field.name.starts_with("__pos_")
                    && majit_ir::descr::is_shaped_tuple_name(
                        field.owner_root.as_deref().unwrap_or(""),
                    )
                    && field.owner_root.as_deref() != Some(inner.as_str()) =>
            {
                parent_item_ty.push((
                    field.owner_root.clone().unwrap_or_default(),
                    field.name.clone(),
                    ty.clone(),
                ));
            }
            _ => {}
        }
    }
    assert!(
        inner_allocs >= 1,
        "inner 2-tuple allocation; inner_allocs={inner_allocs} graph={}",
        graph.dump()
    );
    assert!(
        inner_writes >= 2,
        "inner FieldWrites; inner_writes={inner_writes} graph={}",
        graph.dump()
    );
    assert!(
        inner_reads >= 1,
        "inner FieldReads; inner_reads={inner_reads} graph={}",
        graph.dump()
    );
    assert!(
        parent_item_ty
            .iter()
            .any(|(_, _, ty)| *ty == ValueType::Ref(Some(inner.clone()))),
        "parent item is Ref(inner); parent={parent_item_ty:?} graph={}",
        graph.dump()
    );
    assert!(
        parent_item_ty.iter().all(|(owner, _, _)| owner != &inner),
        "parent field descriptor keeps the outer owner; parent={parent_item_ty:?} graph={}",
        graph.dump()
    );
}

/// `fn align_to_bytes(items: &[item]) -> usize { items.align_to::<u8>().1.len() }`
fn align_to_bytes_llbc(types: Vec<serde_json::Value>, item: serde_json::Value) -> Llbc {
    let n = window_usize();
    let items = serde_json::json!({"Ref": ["Erased", {"Slice": [item.clone(), null]}, "Shared"]});
    let bytes = window_shared_slice();
    let tuple_ty = serde_json::json!({
        "Adt": {
            "id": 0,
            "builtin": "Tuple",
            "generics": {
                "regions": [],
                "types": [items.clone(), bytes.clone(), items.clone()],
                "const_generics": [],
                "trait_refs": []
            }
        }
    });
    let (unwind, ret) = window_unwind_and_return_blocks();
    let align_to = window_opaque_fun(
        1,
        &["core", "slice", "<Impl>", "align_to"],
        vec![items.clone()],
        tuple_ty.clone(),
    );
    let slice_len = window_opaque_fun(
        2,
        &["core", "slice", "<Impl>", "len"],
        vec![bytes.clone()],
        n.clone(),
    );
    let tuple_place = window_place(serde_json::json!({"Local": 2}), &tuple_ty);
    let bytes_place = window_place(
        serde_json::json!({"Projection": [tuple_place, {"Field": [null, 1]}]}),
        &bytes,
    );
    let caller = serde_json::json!({
        "def_id": 0,
        "item_meta": window_meta(&["fixture", "align_to_bytes"], true),
        "signature": {"is_unsafe": true, "inputs": [items.clone()], "output": n.clone()},
        "body": {"Unstructured": {
            "span": window_span(),
            "locals": {"arg_count": 1, "locals": [
                window_local(0, &n),
                window_local(1, &items),
                window_local(2, &tuple_ty)
            ]},
            "body": [
                {
                    "statements": [],
                    "kind": "Regular",
                    "terminator": {"span": window_span(), "kind": {"Call": {"call": {
                        "func": {"Regular": {
                            "kind": {"Fun": 1},
                            "generics": {
                                "regions": [],
                                "types": [item, window_u8()],
                                "const_generics": [],
                                "trait_refs": []
                            }
                        }},
                        "args": [{"Read": window_place(serde_json::json!({"Local": 1}), &items)}]
                    }, "dest": window_place(serde_json::json!({"Local": 2}), &tuple_ty), "target": 2, "on_unwind": 1}}}
                },
                unwind,
                {
                    "statements": [],
                    "kind": "Regular",
                    "terminator": {"span": window_span(), "kind": {"Call": {"call": {
                        "func": {"Regular": {
                            "kind": {"Fun": 2},
                            "generics": window_empty_generics()
                        }},
                        "args": [{"Read": bytes_place}]
                    }, "dest": window_place(serde_json::json!({"Local": 0}), &n), "target": 3, "on_unwind": 1}}}
                },
                ret
            ]
        }}
    });
    window_llbc(types, vec![caller, align_to, slice_len])
}

/// The slice of a zero-sized item is all `prefix`, and its length is not a
/// byte count: the call stays.
#[test]
fn align_to_bytes_of_zero_sized_items_keeps_the_call() {
    let marker = serde_json::json!({
        "def_id": 0,
        "item_meta": window_meta(&["fixture", "Marker"], true),
        "kind": {"Struct": []},
        "layout": [{
            "key": "fixture-target",
            "value": {
                "size": 0,
                "align": 1,
                "variant_layouts": [{"field_offsets": []}],
                "repr": {"transparent": false}
            }
        }]
    });
    let item = serde_json::json!({
        "Adt": {"id": 0, "builtin": null, "generics": window_empty_generics()}
    });
    let llbc = align_to_bytes_llbc(vec![marker], item.clone());
    let items = serde_json::json!({"Ref": ["Erased", {"Slice": [item, null]}, "Shared"]});
    assert_eq!(
        super::tyref_f1_shared_slice_item_bytes(&TyRef::Other(items.into()), &llbc),
        Some(0)
    );
    let graph =
        crate::test_support::lower_function(&llbc, "align_to_bytes").expect("lower align_to::<u8>");
    assert!(
        window_call_leafs(&graph)
            .iter()
            .any(|leaf| leaf == "align_to"),
        "graph={}",
        graph.dump()
    );
}

/// A `&[u8]` window has a GC owner that the tuple cannot hold: the call
/// stays.
#[test]
fn align_to_bytes_of_a_byte_window_keeps_the_call() {
    let llbc = align_to_bytes_llbc(vec![], window_u8());
    let graph =
        crate::test_support::lower_function(&llbc, "align_to_bytes").expect("lower align_to::<u8>");
    assert!(
        window_call_leafs(&graph)
            .iter()
            .any(|leaf| leaf == "align_to"),
        "graph={}",
        graph.dump()
    );
}

/// `[u32]::align_to::<u8>()` builds `(empty, bytes, empty)`: the byte
/// window is the item address with a length of `len * 4`, `.1` reads it
/// back as the two words of that window, and the last slice starts after
/// the last item.
#[test]
fn align_to_bytes_builds_the_byte_window_of_the_items() {
    let u32_ty = serde_json::json!({"Scalar": {"Integer": {"Unsigned": "U32"}}});
    let llbc = align_to_bytes_llbc(vec![], u32_ty);
    let graph =
        crate::test_support::lower_function(&llbc, "align_to_bytes").expect("lower align_to::<u8>");
    let ops = window_graph_ops(&graph);
    assert!(
        !ops.iter().any(|op| matches!(
            &op.kind,
            OpKind::Call { target: CallTarget::FunctionPath { segments, .. }, .. }
                if segments.last().is_some_and(|leaf| leaf == "align_to")
        )),
        "align_to is lowered; graph={}",
        graph.dump()
    );
    let four = ops
        .iter()
        .find_map(|op| matches!(op.kind, OpKind::ConstUInt(4)).then(|| op.result.clone()))
        .flatten()
        .unwrap_or_else(|| panic!("item size; graph={}", graph.dump()));
    let (len, byte_len) = ops
        .iter()
        .find_map(|op| match &op.kind {
            OpKind::BinOp {
                op: name, lhs, rhs, ..
            } if name == "mul" && *rhs == four => Some((lhs.clone(), op.result.clone()?)),
            _ => None,
        })
        .unwrap_or_else(|| panic!("len * 4; graph={}", graph.dump()));
    let stored = |name: &str, part: crate::model::VecFieldPart| {
        ops.iter()
            .find_map(|op| match &op.kind {
                OpKind::FieldWrite { field, value, .. }
                    if field.name == name && field.vec_part == Some(part) =>
                {
                    value.as_variable().cloned()
                }
                _ => None,
            })
            .unwrap_or_else(|| panic!("{name} {part:?}; graph={}", graph.dump()))
    };
    use crate::model::VecFieldPart::{FatData, FatLen};
    assert_eq!(stored("__pos_1", FatLen), byte_len);
    let empty = stored("__pos_0", FatLen);
    assert_eq!(stored("__pos_2", FatLen), empty);
    assert!(
        ops.iter()
            .any(|op| op.result.as_ref() == Some(&empty) && matches!(op.kind, OpKind::ConstUInt(0))),
        "prefix and suffix are empty; graph={}",
        graph.dump()
    );
    // The address of the last slice is `direct_ptradd(items, len)`, stored
    // as an integer word.
    let mut end = stored("__pos_2", FatData);
    let moved = loop {
        let Some(OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            args,
            ..
        }) = ops
            .iter()
            .find(|op| op.result.as_ref() == Some(&end))
            .map(|op| &op.kind)
        else {
            panic!("the last slice is not moved; graph={}", graph.dump());
        };
        if segments.last().is_some_and(|leaf| leaf == "direct_ptradd") {
            break args[1].clone();
        }
        end = args
            .iter()
            .find_map(|arg| arg.as_variable().cloned())
            .unwrap_or_else(|| panic!("cast operand; graph={}", graph.dump()));
    };
    assert_eq!(moved, LinkArg::Value(len), "graph={}", graph.dump());
    assert!(
        ops.iter().any(|op| matches!(
            &op.kind,
            OpKind::FieldRead { field, .. }
                if field.name == "__pos_1" && field.vec_part == Some(FatLen)
        )),
        "`.1` reads the window length; graph={}",
        graph.dump()
    );
}

/// [`tyref_pair_field_kind`] of `&&[u64]` is `None`; `&[u64]` is `Int`.
#[test]
fn tyref_pair_field_kind_nested_ref_is_not_a_pair() {
    use majit_ir::rvec::VecItemKind;
    let file = mir_json::krate("fixture", serde_json::json!({}));
    let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture Llbc parses");
    let u64_ty = serde_json::json!({ "Scalar": { "Integer": { "Unsigned": "U64" } } });
    let slice = serde_json::json!({ "Slice": [u64_ty, null] });
    let field_kind =
        |node: serde_json::Value| super::tyref_pair_field_kind(&TyRef::Other(node.into()), &llbc);
    assert_eq!(
        field_kind(serde_json::json!({ "Ref": ["'_", slice.clone(), "Shared"] })),
        Some(VecItemKind::Int)
    );
    assert_eq!(
        field_kind(serde_json::json!({
            "Ref": ["'_", { "Ref": ["'_", slice, "Shared"] }, "Shared"]
        })),
        None
    );
}

fn nested_u64_slice_ref_ty() -> serde_json::Value {
    serde_json::json!({
        "Ref": ["Erased", {
            "Ref": ["Erased", {"Slice": [u64_ty(), null]}, "Shared"]
        }, "Shared"]
    })
}

fn u64_slice_ref_ty() -> serde_json::Value {
    serde_json::json!({
        "Ref": ["Erased", {"Slice": [u64_ty(), null]}, "Shared"]
    })
}

fn nested_slice_ref_holder_adt() -> serde_json::Value {
    serde_json::json!({
        "Adt": {"id": 0, "builtin": null, "generics": window_empty_generics()}
    })
}

fn nested_slice_ref_holder_decl() -> serde_json::Value {
    interior_struct(
        0,
        &["fixture", "S"],
        &[
            ("view", nested_u64_slice_ref_ty()),
            ("next", window_usize()),
        ],
        16,
        &[0, 8],
        false,
    )
}

fn field_write_names(graph: &crate::model::FunctionGraph) -> Vec<String> {
    window_graph_ops(graph)
        .iter()
        .filter_map(|op| match &op.kind {
            OpKind::FieldWrite { field, .. } => Some(field.name.clone()),
            _ => None,
        })
        .collect()
}

/// `S { view: existing.view }` copies a `&&[u64]` field as one word
/// (`rclass.py` `InstanceRepr.getfield` / `setfield`).
#[test]
fn nested_slice_ref_field_ctor_copies_one_word() {
    let s_ty = nested_slice_ref_holder_adt();
    let view_ty = nested_u64_slice_ref_ty();
    let next_ty = window_usize();
    let src = window_place(serde_json::json!({"Local": 1}), &s_ty);
    let view_place = window_place(
        serde_json::json!({"Projection": [src.clone(), {"Field": [null, 0]}]}),
        &view_ty,
    );
    let next_place = window_place(
        serde_json::json!({"Projection": [src, {"Field": [null, 1]}]}),
        &next_ty,
    );
    let dest = window_place(serde_json::json!({"Local": 0}), &s_ty);
    let caller = serde_json::json!({
        "def_id": 0,
        "item_meta": window_meta(&["fixture", "copy_nested_slice_ref_field"], true),
        "signature": {"is_unsafe": false, "inputs": [s_ty], "output": s_ty},
        "body": {"Unstructured": {
            "span": window_span(),
            "locals": {"arg_count": 1, "locals": [
                window_local(0, &s_ty),
                window_local(1, &s_ty)
            ]},
            "body": [{
                "statements": [{
                    "span": window_span(),
                    "kind": {"Assign": [
                        dest,
                        {"Aggregate": [
                            {"Adt": [
                                {"id": 0, "generics": window_empty_generics()},
                                0,
                                null
                            ]},
                            [
                                {"Read": view_place},
                                {"Read": next_place}
                            ]
                        ]}
                    ]}
                }],
                "kind": "Regular",
                "terminator": {"span": window_span(), "kind": "Return"}
            }]
        }}
    });
    let llbc = window_llbc(vec![nested_slice_ref_holder_decl()], vec![caller]);
    let graph = crate::test_support::lower_function(&llbc, "copy_nested_slice_ref_field")
        .expect("lower S { view: existing.view }");
    let names = field_write_names(&graph);
    let len_name = super::pair_len_field_name("view");
    assert!(
        names.iter().any(|n| n == "view"),
        "one-word view write, got {names:?}; graph={}",
        graph.dump()
    );
    assert!(
        names.iter().any(|n| n == "next"),
        "next write, got {names:?}; graph={}",
        graph.dump()
    );
    assert!(
        !names.iter().any(|n| n == &len_name || n.ends_with(".len")),
        "&&[u64] field has no .len write, got {names:?}; graph={}",
        graph.dump()
    );
}

/// A pair-shadowed `&&[u64]` body local holds the inner `{data, len}`
/// (`bind_pair_local`), not the address of a `&[T]` cell. Storing it
/// into a `&&[T]` field is `Unsupported`.
#[test]
fn pair_shadowed_nested_slice_ref_field_store_is_unsupported() {
    let s_ty = nested_slice_ref_holder_adt();
    let view_ty = nested_u64_slice_ref_ty();
    let slice_ty = u64_slice_ref_ty();
    let next_ty = window_usize();
    let slice_place = window_place(serde_json::json!({"Local": 1}), &slice_ty);
    let next_place = window_place(serde_json::json!({"Local": 2}), &next_ty);
    let view_place = window_place(serde_json::json!({"Local": 3}), &view_ty);
    let dest = window_place(serde_json::json!({"Local": 0}), &s_ty);
    let caller = serde_json::json!({
        "def_id": 0,
        "item_meta": window_meta(&["fixture", "store_pair_shadowed_nested_slice_ref"], true),
        "signature": {"is_unsafe": false, "inputs": [slice_ty, next_ty], "output": s_ty},
        "body": {"Unstructured": {
            "span": window_span(),
            "locals": {"arg_count": 2, "locals": [
                window_local(0, &s_ty),
                window_local(1, &slice_ty),
                window_local(2, &next_ty),
                window_local(3, &view_ty)
            ]},
            "body": [{
                "statements": [
                    {
                        "span": window_span(),
                        "kind": {"Assign": [
                            view_place.clone(),
                            {"Ref": {"place": slice_place, "kind": "Shared", "ptr_metadata": null}}
                        ]}
                    },
                    {
                        "span": window_span(),
                        "kind": {"Assign": [
                            dest,
                            {"Aggregate": [
                                {"Adt": [
                                    {"id": 0, "generics": window_empty_generics()},
                                    0,
                                    null
                                ]},
                                [
                                    {"Read": view_place},
                                    {"Read": next_place}
                                ]
                            ]}
                        ]}
                    }
                ],
                "kind": "Regular",
                "terminator": {"span": window_span(), "kind": "Return"}
            }]
        }}
    });
    let llbc = window_llbc(vec![nested_slice_ref_holder_decl()], vec![caller]);
    let err = crate::test_support::lower_function(&llbc, "store_pair_shadowed_nested_slice_ref")
        .expect_err("pair-shadowed &&[T] local has no &[T] cell address");
    let crate::front::mir::LowerError::Unsupported(msg) = err else {
        panic!("expected Unsupported, got {err:?}");
    };
    assert!(
        msg.contains("pair-shadowed") && msg.contains("&&[T]"),
        "named &&[T] pair-shadowed store, got {msg}"
    );
    assert!(
        !msg.contains(&super::pair_len_field_name("view")),
        "must not write view.len, got {msg}"
    );
}

#[test]
fn spelling_pair_field_kind_matches_tyref_pair_shapes() {
    use majit_ir::rvec::VecItemKind;
    let file = mir_json::krate("fixture", serde_json::json!({}));
    let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture Llbc parses");
    let usize_ty = serde_json::json!({ "Scalar": { "Integer": { "Unsigned": "Usize" } } });
    let slice = serde_json::json!({ "Slice": [usize_ty, null] });
    let field_kind =
        |node: serde_json::Value| super::tyref_pair_field_kind(&TyRef::Other(node.into()), &llbc);

    assert_eq!(
        super::spelling_pair_field_kind("&[usize]"),
        Some(VecItemKind::Int)
    );
    assert_eq!(
        field_kind(serde_json::json!({ "Ref": ["'_", slice.clone(), "Shared"] })),
        Some(VecItemKind::Int)
    );

    assert_eq!(
        super::spelling_pair_field_kind("&mut [usize]"),
        Some(VecItemKind::Int)
    );
    assert_eq!(
        field_kind(serde_json::json!({ "Ref": ["'_", slice.clone(), "Mut"] })),
        Some(VecItemKind::Int)
    );

    assert_eq!(
        super::spelling_pair_field_kind("*const [usize]"),
        Some(VecItemKind::Int)
    );
    assert_eq!(
        field_kind(serde_json::json!({ "RawPtr": [slice.clone(), "Const"] })),
        Some(VecItemKind::Int)
    );

    assert_eq!(
        super::spelling_pair_field_kind("*mut [usize]"),
        Some(VecItemKind::Int)
    );
    assert_eq!(
        field_kind(serde_json::json!({ "RawPtr": [slice.clone(), "Mut"] })),
        Some(VecItemKind::Int)
    );

    assert_eq!(super::spelling_pair_field_kind("&&[usize]"), None);
    assert_eq!(
        field_kind(serde_json::json!({
            "Ref": ["'_", { "Ref": ["'_", slice.clone(), "Shared"] }, "Shared"]
        })),
        None
    );

    assert_eq!(super::spelling_pair_field_kind("*const &[usize]"), None);
    assert_eq!(
        field_kind(serde_json::json!({
            "RawPtr": [{ "Ref": ["'_", slice, "Shared"] }, "Const"]
        })),
        None
    );
}

/// `rbuiltin.py BuiltinFunctionRepr.findbltintyper` keys the actual
/// `alloc::vec::from_elem` builtin. A user `application::vec::from_elem`
/// is an ordinary function.
#[test]
fn alloc_vec_from_elem_requires_the_allocator_namespace() {
    assert!(super::is_alloc_vec_from_elem(&[
        "alloc".into(),
        "vec".into(),
        "from_elem".into(),
    ]));
    assert!(super::is_alloc_vec_from_elem(&[
        "alloc".into(),
        "vec".into(),
        "from_elem_global".into(),
    ]));
    assert!(!super::is_alloc_vec_from_elem(&[
        "application".into(),
        "vec".into(),
        "from_elem".into(),
    ]));
    assert!(!super::is_alloc_vec_from_elem(&[
        "application".into(),
        "vec".into(),
        "from_elem_global".into(),
    ]));
    assert!(!super::is_alloc_vec_from_elem(&[
        "core".into(),
        "alloc".into(),
        "vec".into(),
        "from_elem".into(),
    ]));
}
/// `from_mut(&mut byte).copy_from_slice(src)` on a body-local `&mut [u8]`
/// is `ll_slice_arraycopy_u8` (`rgc.ll_arraycopy` / `rlist.py`
/// `ll_listsetslice`). The producer fills `(ptr, 1)`.
#[test]
fn from_mut_copy_from_slice_is_arraycopy() {
    let mut_slice = window_mut_slice();
    let shared = window_shared_slice();
    let mut_byte = serde_json::json!({"Ref": ["Erased", window_u8(), "Mut"]});
    let unit = serde_json::json!({"Tuple": []});
    let (unwind, ret) = window_unwind_and_return_blocks();
    let from_mut = window_opaque_fun(
        1,
        &["core", "slice", "from_mut"],
        vec![mut_byte.clone()],
        mut_slice.clone(),
    );
    let copy_from_slice = window_opaque_fun(
        2,
        &["core", "slice", "<Impl>", "copy_from_slice"],
        vec![mut_slice.clone(), shared.clone()],
        unit.clone(),
    );
    let caller = serde_json::json!({
        "def_id": 0,
        "item_meta": window_meta(&["fixture", "from_mut_copy_from_slice"], true),
        "signature": {"is_unsafe": true, "inputs": [mut_byte, shared], "output": unit},
        "body": {"Unstructured": {
            "span": window_span(),
            "locals": {"arg_count": 2, "locals": [
                window_local(0, &unit),
                window_local(1, &mut_byte),
                window_local(2, &shared),
                window_local(3, &mut_slice)
            ]},
            "body": [
                {
                    "statements": [],
                    "kind": "Regular",
                    "terminator": {"span": window_span(), "kind": {"Call": {"call": {
                        "func": {"Regular": {
                            "kind": {"Fun": 1},
                            "generics": window_empty_generics()
                        }},
                        "args": [
                            {"Read": window_place(serde_json::json!({"Local": 1}), &mut_byte)}
                        ]}, "dest": window_place(serde_json::json!({"Local": 3}), &mut_slice), "target": 2, "on_unwind": 1}}}
                },
                unwind,
                {
                    "statements": [],
                    "kind": "Regular",
                    "terminator": {"span": window_span(), "kind": {"Call": {"call": {
                        "func": {"Regular": {
                            "kind": {"Fun": 2},
                            "generics": window_empty_generics()
                        }},
                        "args": [
                            {"Read": window_place(serde_json::json!({"Local": 3}), &mut_slice)},
                            {"Read": window_place(serde_json::json!({"Local": 2}), &shared)}
                        ]}, "dest": window_place(serde_json::json!({"Local": 0}), &unit), "target": 3, "on_unwind": 1}}}
                },
                ret
            ]
        }}
    });
    let llbc = window_llbc(vec![], vec![caller, from_mut, copy_from_slice]);
    let graph = crate::test_support::lower_function(&llbc, "from_mut_copy_from_slice")
        .expect("lower from_mut.copy_from_slice");
    let leafs = window_call_leafs(&graph);
    assert!(
        !leafs.iter().any(|leaf| leaf == "from_mut"),
        "from_mut inlines as (ptr, 1); leafs={leafs:?} graph={}",
        graph.dump()
    );
    assert!(
        !leafs.iter().any(|leaf| leaf == "copy_from_slice"),
        "copy_from_slice of a mut window is ll_slice_arraycopy_u8; leafs={leafs:?} graph={}",
        graph.dump()
    );
    assert!(
        leafs.iter().any(|leaf| leaf == "ll_slice_arraycopy_u8"),
        "CHAR copy is ll_slice_arraycopy_u8; leafs={leafs:?} graph={}",
        graph.dump()
    );
}

/// `v.extend_from_slice(window)` of a CHAR list dest copies the window
/// into the dest (`rlist.py` `ll_extend_with_str`). No intermediate
/// `ll_charpsize2uintlist` list.
#[test]
fn window_extend_from_slice_is_ll_extend_with_charp() {
    let shared = window_shared_slice();
    let u8_ty = window_u8();
    let unit = serde_json::json!({"Tuple": []});
    let vec_generics = serde_json::json!({
        "regions": [], "types": [u8_ty], "const_generics": [], "trait_refs": []
    });
    let vec_ty = serde_json::json!({
        "Adt": {"id": 0, "builtin": null, "generics": vec_generics}
    });
    let vec_ref = serde_json::json!({"Ref": ["Erased", vec_ty, "Mut"]});
    let vec_decl = serde_json::json!({
        "def_id": 0,
        "item_meta": window_meta(&["alloc", "vec", "Vec"], false),
        "kind": {"Struct": []}
    });
    let (unwind, ret) = window_unwind_and_return_blocks();
    let extend = window_opaque_fun(
        1,
        &["alloc", "vec", "<Impl>", "extend_from_slice"],
        vec![vec_ref.clone(), shared.clone()],
        unit.clone(),
    );
    let caller = serde_json::json!({
        "def_id": 0,
        "item_meta": window_meta(&["fixture", "window_extend_from_slice"], true),
        "signature": {"is_unsafe": false, "inputs": [vec_ref, shared], "output": unit},
        "body": {"Unstructured": {
            "span": window_span(),
            "locals": {"arg_count": 2, "locals": [
                window_local(0, &unit),
                window_local(1, &vec_ref),
                window_local(2, &shared)
            ]},
            "body": [
                {
                    "statements": [],
                    "kind": "Regular",
                    "terminator": {"span": window_span(), "kind": {"Call": {"call": {
                        "func": {"Regular": {
                            "kind": {"Fun": 1},
                            "generics": window_empty_generics()
                        }},
                        "args": [
                            {"Read": window_place(serde_json::json!({"Local": 1}), &vec_ref)},
                            {"Read": window_place(serde_json::json!({"Local": 2}), &shared)}
                        ]}, "dest": window_place(serde_json::json!({"Local": 0}), &unit), "target": 2, "on_unwind": 1}}}
                },
                unwind,
                ret
            ]
        }}
    });
    let llbc = window_llbc(vec![vec_decl], vec![caller, extend]);
    let graph = crate::test_support::lower_function(&llbc, "window_extend_from_slice")
        .expect("lower window extend_from_slice");
    let leafs = window_call_leafs(&graph);
    assert!(
        graph.blocks.iter().any(|block| {
            block
                .operations
                .iter()
                .any(|op| matches!(&op.kind, OpKind::ExtendWithCharp { .. }))
        }),
        "window extend_from_slice emits extend_with_charp; leafs={leafs:?} graph={}",
        graph.dump()
    );
    assert!(
        !leafs.iter().any(|leaf| leaf == "ll_extend_with_charp"),
        "front emits the op, not a helper Call; leafs={leafs:?} graph={}",
        graph.dump()
    );
    assert!(
        !leafs
            .iter()
            .any(|leaf| leaf == crate::front::join_chars::LL_CHARPSIZE2UINTLIST),
        "window extend_from_slice does not allocate ll_charpsize2uintlist; leafs={leafs:?} graph={}",
        graph.dump()
    );
    assert!(
        !leafs.iter().any(|leaf| leaf == "extend_from_slice"),
        "extend_from_slice must not remain as a residual; leafs={leafs:?} graph={}",
        graph.dump()
    );
}

/// `user::alloc::vec_helpers::index` contains `"alloc::vec"` and the leaf
/// `index` but is not the standard `Vec` `Index` impl
/// (`flowcontext.py` `FlowContext.call_function`).
#[test]
fn user_alloc_vec_helpers_index_is_not_window_subslice() {
    let shared = window_shared_slice();
    let u8_ty = window_u8();
    let n = window_usize();
    let vec_generics = serde_json::json!({
        "regions": [], "types": [u8_ty], "const_generics": [], "trait_refs": []
    });
    let vec_ty = serde_json::json!({
        "Adt": {"id": 0, "builtin": null, "generics": vec_generics}
    });
    let vec_ref = serde_json::json!({"Ref": ["Erased", vec_ty, "Shared"]});
    let range_generics = serde_json::json!({
        "regions": [],
        "types": [n.clone()],
        "const_generics": [],
        "trait_refs": []
    });
    let range_adt = serde_json::json!({
        "Adt": {"id": 1, "builtin": null, "generics": range_generics.clone()}
    });
    let vec_decl = serde_json::json!({
        "def_id": 0,
        "item_meta": window_meta(&["alloc", "vec", "Vec"], false),
        "kind": {"Struct": []}
    });
    let range = serde_json::json!({
        "def_id": 1,
        "item_meta": window_meta(&["core", "ops", "range", "Range"], true),
        "kind": {"Struct": [
            {"name": "start", "ty": n, "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true}},
            {"name": "end", "ty": n, "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true}}
        ]}
    });
    let (unwind, ret) = window_unwind_and_return_blocks();
    let index = window_opaque_fun(
        1,
        &["user", "alloc", "vec_helpers", "index"],
        vec![vec_ref.clone(), range_adt.clone()],
        shared.clone(),
    );
    let range_place = window_place(serde_json::json!({"Local": 4}), &range_adt);
    let caller = serde_json::json!({
        "def_id": 0,
        "item_meta": window_meta(&["fixture", "user_vec_helpers_index"], true),
        "signature": {"is_unsafe": true, "inputs": [vec_ref, n, n], "output": shared},
        "body": {"Unstructured": {
            "span": window_span(),
            "locals": {"arg_count": 3, "locals": [
                window_local(0, &shared),
                window_local(1, &vec_ref),
                window_local(2, &n),
                window_local(3, &n),
                window_local(4, &range_adt)
            ]},
            "body": [
                {
                    "statements": [{
                        "span": window_span(),
                        "kind": {"Assign": [
                            range_place,
                            {"Aggregate": [
                                {"Adt": [
                                    {"id": 1, "generics": range_generics.clone()},
                                    0,
                                    null
                                ]},
                                [
                                    {"Read": window_place(serde_json::json!({"Local": 2}), &n)},
                                    {"Read": window_place(serde_json::json!({"Local": 3}), &n)}
                                ]
                            ]}
                        ]}
                    }],
                    "kind": "Regular",
                    "terminator": {"span": window_span(), "kind": {"Call": {"call": {
                        "func": {"Regular": {
                            "kind": {"Fun": 1},
                            "generics": window_empty_generics()
                        }},
                        "args": [
                            {"Read": window_place(serde_json::json!({"Local": 1}), &vec_ref)},
                            {"Move": window_place(serde_json::json!({"Local": 4}), &range_adt)}
                        ]}, "dest": window_place(serde_json::json!({"Local": 0}), &shared), "target": 2, "on_unwind": 1}}}
                },
                unwind,
                ret
            ]
        }}
    });
    let llbc = window_llbc(vec![vec_decl, range], vec![caller, index]);
    let graph = crate::test_support::lower_function(&llbc, "user_vec_helpers_index")
        .expect("lower user::alloc::vec_helpers::index");
    let has_user_index = window_graph_ops(&graph).iter().any(|op| {
        matches!(
            &op.kind,
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } if segments.as_slice() == ["user", "alloc", "vec_helpers", "index"]
        )
    });
    assert!(
        has_user_index,
        "user::alloc::vec_helpers::index must remain a Call; graph={}",
        graph.dump()
    );
}

#[test]
fn splice_tagged_option_discs_inserts_before_payload() {
    use crate::model::FunctionGraph;

    let mut graph = FunctionGraph::new("splice");
    let self_arg = graph.alloc_value_var();
    let payload = graph.alloc_value_var();
    let last = graph.alloc_value_var();
    let disc = graph.alloc_value_var();
    let out = super::splice_tagged_option_discs(
        vec![self_arg.clone(), payload.clone(), last.clone()],
        vec![(1, disc.clone())],
    );
    assert_eq!(out, vec![self_arg, disc, payload, last]);
}

#[test]
fn splice_call_arg_words_tags_then_pair_len() {
    use crate::model::FunctionGraph;

    let mut graph = FunctionGraph::new("splice_words");
    let self_arg = graph.alloc_value_var();
    let payload = graph.alloc_value_var();
    let pair_ptr = graph.alloc_value_var();
    let disc = graph.alloc_value_var();
    let pair_len = graph.alloc_value_var();
    let out = super::splice_call_arg_words(
        vec![self_arg.clone(), payload.clone(), pair_ptr.clone()],
        vec![(2, pair_len.clone())],
        vec![(1, disc.clone())],
    );
    assert_eq!(out, vec![self_arg, disc, payload, pair_ptr, pair_len]);
}

#[test]
fn tagged_formals_from_trampoline_arg_names_marks_payload_slots() {
    let names = [
        Some("__majit_arg_0"),
        Some("__majit_arg_1"),
        Some("__majit_arg_1_payload"),
        Some("__majit_arg_2"),
        Some("__majit_arg_2_payload"),
        Some("__majit_arg_3"),
    ];
    assert_eq!(
        super::tagged_formals_from_trampoline_arg_names(4, &names),
        vec![false, true, true, false]
    );
}

#[test]
fn collapsed_rawptr_formals_recover_tags_from_trampoline() {
    use crate::front::mir::tests::{fixture_item_meta, llbc_with_types};

    let span = serde_json::json!({"data": {
        "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
    }});
    let i64_ty = serde_json::json!({"Scalar": {"Integer": {"Signed": "I64"}}});
    let raw = serde_json::json!({"RawPtr": [{"Tuple": []}, "Mut"]});
    let impl_seg = serde_json::json!({"Impl": {"kind": "InherentImplBlock"}});
    let orig_name = serde_json::json!([
        {"Ident": ["fixture", 0]},
        impl_seg.clone(),
        {"Ident": ["f", 0]}
    ]);
    let trampoline_name = serde_json::json!([
        {"Ident": ["fixture", 0]},
        impl_seg,
        {"Ident": ["__majit_call_target_f", 0]}
    ]);
    let named_local = |index: u64, name: Option<&str>, ty: &serde_json::Value| {
        serde_json::json!({
            "index": index,
            "name": name,
            "span": span,
            "ty": ty
        })
    };
    let orig = serde_json::json!({
        "def_id": 0,
        "item_meta": fixture_item_meta(orig_name),
        "signature": mir_json::signature(
            serde_json::json!([raw.clone(), raw.clone(), raw.clone(), raw.clone()]),
            serde_json::json!({"Tuple": []}),
        ),
        "body": "Opaque",
    });
    let trampoline = serde_json::json!({
        "def_id": 1,
        "item_meta": fixture_item_meta(trampoline_name),
        "signature": mir_json::signature(
            serde_json::json!([
                i64_ty.clone(), i64_ty.clone(), i64_ty.clone(),
                i64_ty.clone(), i64_ty.clone(), i64_ty.clone()
            ]),
            serde_json::json!({"Tuple": []}),
        ),
        "body": mir_json::unstructured(
            &span,
            6,
            serde_json::json!([
                    named_local(0, None, &i64_ty),
                    named_local(1, Some("__majit_arg_0"), &i64_ty),
                    named_local(2, Some("__majit_arg_1"), &i64_ty),
                    named_local(3, Some("__majit_arg_1_payload"), &i64_ty),
                    named_local(4, Some("__majit_arg_2"), &i64_ty),
                    named_local(5, Some("__majit_arg_2_payload"), &i64_ty),
                    named_local(6, Some("__majit_arg_3"), &i64_ty)
                ]),
            serde_json::json!([{"statements": [], "terminator": {"span": span, "kind": "Return"}}]),
        ),
    });
    let llbc = llbc_with_types("fixture", vec![], vec![orig, trampoline]);
    let fd = llbc
        .iter_local_fns()
        .find(|fd| fd.item_meta.name_path_str().ends_with("::f"))
        .expect("original FunDecl");
    assert_eq!(
        super::tagged_formals_from_dont_look_inside_trampoline(&llbc, fd, 4),
        vec![false, true, true, false]
    );
}

#[test]
fn path_segments_split_keeps_return_arrow() {
    assert_eq!(
        super::path_segments_respecting_angles("Foo::<fn() -> bar::Baz>"),
        vec!["Foo".to_string(), "<fn() -> bar::Baz>".to_string()]
    );
}

fn rust_vec_stamp_llbc() -> Llbc {
    let file = mir_json::krate(
        "fixture",
        serde_json::json!({"type_decls": [crate::front::mir::tests::vec_decl_json()]}),
    );
    Llbc::from_slice(file.to_string().as_bytes()).expect("fixture Llbc parses")
}

/// `alloc_value_var_with_type(Signed)` writes the kind-collapsed integer.
/// `stamp_rust_vec_header` replaces it with `RustVecRepr.lowleveltype`
/// (`rtyper.py` `setconcretetype` from `FUNC.RESULT`).
#[test]
fn stamp_rust_vec_header_replaces_kind_collapsed_signed() {
    use crate::flowspace::model::Variable;
    use crate::model::{ConcreteType, getkind};
    use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
    use crate::translator::rtyper::rrustvec::rust_vec_item_kind;
    use majit_ir::rvec::VecItemKind;

    let llbc = rust_vec_stamp_llbc();
    let ty = TyRef::Other(crate::front::mir::tests::vec_usize_ty_json().into());
    let var = Variable::new();
    var.set_concretetype(Some(LowLevelType::Signed));
    super::stamp_rust_vec_header(&var, &ty, &llbc, None, &Default::default());
    let ct = var.concretetype().expect("RustVec header");
    assert_eq!(getkind(&ct), ConcreteType::Signed);
    assert_eq!(rust_vec_item_kind(&ct), Some(VecItemKind::Int));
}

/// The item of a `Vec<*mut T>` header is the registered `Ptr` of `T`
/// (`rlist.py` `ListRepr` keeps `item_repr.lowleveltype`). Two declarations
/// that share the path below the crate, and two instantiations of one
/// declaration, are different items, whether the arguments differ in a type
/// that shares its leaf or in a constant. A payload enum is raw storage like
/// a struct; raw storage without declared fields is an opaque pointer.
#[test]
fn raw_struct_pointer_vec_item_keeps_the_pointee_identity() {
    use crate::annotator::bookkeeper::raw_pointer_lltype;
    use crate::flowspace::model::Variable;
    use crate::front::mir::tests::{
        holder_type_var, i64_ty, named_adt, type_decl_generic_alias, type_decl_struct, usize_ty,
        vec_decl_json, vec_of,
    };
    use crate::translator::rtyper::lltypesystem::lltype::{
        LowLevelType, OpaqueType, Ptr, PtrTarget,
    };
    use crate::translator::rtyper::rrustvec::rust_vec_lltype;

    let paths = ["a::ffi::S", "b::ffi::S"];
    let params = |names: [&str; 2]| {
        serde_json::json!({"types": [
            {"index": 0, "name": names[0]}, {"index": 1, "name": names[1]}
        ]})
    };
    let mut vec_decl = vec_decl_json();
    vec_decl["generics"] = params(["T", "A"]);
    let mut map_values =
        type_decl_struct(10, &["std", "collections", "hash", "map", "Values"], vec![]);
    map_values["generics"] = params(["K", "V"]);
    let file = mir_json::krate(
        "fixture",
        serde_json::json!({"type_decls": [
            vec_decl,
            type_decl_struct(1, &["a", "ffi", "S"], vec![]),
            type_decl_struct(2, &["b", "ffi", "S"], vec![]),
            type_decl_struct(3, &["a", "ffi", "Slot"], vec![]),
            type_decl_struct(4, &["a", "ffi", "Tag"], vec![]),
            type_decl_struct(5, &["a", "Node"], vec![]),
            type_decl_struct(6, &["b", "Node"], vec![]),
            type_decl_struct(7, &["alloc", "alloc", "Global"], vec![]),
            type_decl_struct(8, &["a", "Global"], vec![]),
            type_decl_generic_alias(
                9,
                &["a", "Alias"],
                &["T"],
                0,
                named_adt(1, vec![holder_type_var()]),
            ),
            map_values,
        ]}),
    );
    let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture Llbc parses");
    let slot = "a::ffi::Slot";
    let tag = "a::ffi::Tag";
    llbc.register_raw_pointee_paths(paths.into_iter().chain([slot, tag]).map(String::from));
    let (layouts, _ids) = crate::test_support::raw_layout_table_for(&[paths[0], paths[1], slot]);
    let mut registry = crate::front::StructFieldRegistry::default();
    for path in paths {
        registry
            .fields
            .insert(path.to_string(), vec![("word".into(), "isize".into())]);
        registry.raw_word_owners.insert(path.to_string());
    }
    let discriminant = || vec![("__discriminant".into(), "u8".into())];
    for path in [slot, tag] {
        registry.fields.insert(path.to_string(), discriminant());
        registry.raw_word_owners.insert(path.to_string());
    }
    registry.fields.insert(
        format!("{slot}::Word"),
        vec![crate::front::semantic::FieldRow::positional(
            "__pos_0", "usize",
        )],
    );

    let mut headers = Vec::new();
    for (def_id, args, spelling) in [
        (1, vec![], "a::ffi::S"),
        (2, vec![], "b::ffi::S"),
        (1, vec![i64_ty()], "a::ffi::S<i64>"),
        (1, vec![usize_ty()], "a::ffi::S<usize>"),
        (3, vec![], slot),
        (1, vec![named_adt(5, vec![])], "a::ffi::S<a::Node>"),
        (1, vec![named_adt(6, vec![])], "a::ffi::S<b::Node>"),
        (1, vec![named_adt(8, vec![])], "a::ffi::S<a::Global>"),
        // The allocator is a default only in its slot of a std container.
        (
            1,
            vec![named_adt(7, vec![]), usize_ty()],
            "a::ffi::S<alloc::alloc::Global,usize>",
        ),
        (
            1,
            vec![usize_ty(), named_adt(7, vec![])],
            "a::ffi::S<usize,alloc::alloc::Global>",
        ),
        (
            1,
            vec![named_adt(0, vec![i64_ty(), named_adt(7, vec![])])],
            "a::ffi::S<alloc::vec::Vec<i64>>",
        ),
        (
            1,
            vec![named_adt(
                0,
                vec![named_adt(7, vec![]), named_adt(7, vec![])],
            )],
            "a::ffi::S<alloc::vec::Vec<alloc::alloc::Global>>",
        ),
        (
            1,
            vec![named_adt(10, vec![usize_ty(), named_adt(7, vec![])])],
            "a::ffi::S<std::collections::hash::map::Values<usize,alloc::alloc::Global>>",
        ),
        (1, vec![], "a::ffi::S<2>"),
        (1, vec![], "a::ffi::S<4>"),
    ] {
        let mut pointee = named_adt(def_id, args);
        if let Some(len) = ["2", "4"]
            .into_iter()
            .find(|len| spelling.ends_with(&format!("<{len}>")))
        {
            pointee["Adt"]["generics"]["const_generics"] = serde_json::json!([[
                {"Integer": {"Unsigned": ["Usize", len]}},
                usize_ty()
            ]]);
        }
        let item = serde_json::json!({"RawPtr": [pointee, "Mut"]});
        let ty = TyRef::Other(vec_of(item).into());
        assert_eq!(
            super::tyref_rust_vec_projection(&ty, &llbc).map(|proj| proj.annotation_item),
            Some(format!("*mut {spelling}"))
        );
        let registered = raw_pointer_lltype(Some(&registry), &layouts, &format!("*mut {spelling}"))
            .expect("a raw struct has a registered Ptr");
        let var = Variable::new();
        super::stamp_rust_vec_header(&var, &ty, &llbc, Some(&registry), &layouts);
        let header = var.concretetype().expect("RustVec header");
        assert_eq!(header, rust_vec_lltype(&registered), "{spelling}");
        assert!(
            !headers.contains(&header),
            "{spelling} is a type of its own"
        );
        headers.push(header);
    }

    // An alias application is the instantiation it denotes.
    let aliased = serde_json::json!({"RawPtr": [named_adt(9, vec![i64_ty()]), "Mut"]});
    assert_eq!(
        super::tyref_rust_vec_projection(&TyRef::Other(vec_of(aliased).into()), &llbc)
            .map(|proj| proj.annotation_item),
        Some("*mut a::ffi::S<i64>".to_string())
    );

    // Without a layout the declared fields still name the struct. Without
    // fields the pointer is opaque.
    let header_of = |registry: &crate::front::StructFieldRegistry| {
        let item = serde_json::json!({"RawPtr": [named_adt(4, vec![]), "Mut"]});
        let ty = TyRef::Other(vec_of(item).into());
        let var = Variable::new();
        super::stamp_rust_vec_header(&var, &ty, &llbc, Some(registry), &layouts);
        var.concretetype()
    };
    let declared =
        raw_pointer_lltype(Some(&registry), &layouts, &format!("*mut {tag}")).expect("raw storage");
    // Every spelling of an argument is one type.
    registry
        .fields
        .insert("a::Node".to_string(), vec![("word".into(), "isize".into())]);
    let of_arg = |arg: &str| {
        raw_pointer_lltype(Some(&registry), &layouts, &format!("*mut {tag}<{arg}>"))
            .expect("raw storage")
    };
    assert_eq!(of_arg("Node"), of_arg("a::Node"));
    assert_ne!(of_arg("a::Node"), of_arg("b::Node"));
    let LowLevelType::Ptr(ptr) = &declared else {
        panic!("a pointer to raw storage is a Ptr, got {declared:?}");
    };
    assert!(matches!(ptr.TO, PtrTarget::Struct(_)), "{:?}", ptr.TO);
    assert_eq!(header_of(&registry), Some(rust_vec_lltype(&declared)));
    registry.fields.remove(tag);
    let opaque = LowLevelType::Ptr(Box::new(Ptr {
        TO: PtrTarget::Opaque(OpaqueType::new(tag)),
    }));
    assert_eq!(header_of(&registry), Some(rust_vec_lltype(&opaque)));

    let layout = layouts
        .borrow()
        .get(&majit_ir::descr::StructId::from_canonical("a::ffi::S"))
        .cloned()
        .expect("fixture layout");
    assert!(layout.instantiated_ll_struct("ffi::S<i64>").is_some());
    assert_eq!(
        layout.instantiated_ll_struct("ffi::S<i64>"),
        layout.instantiated_ll_struct("a::ffi::S<i64>")
    );
    assert_eq!(layout.instantiated_ll_struct("a::ffi::S<f64>"), None);
}

/// A GC pointer already on the cell is not a kind-collapsed integer.
/// `_handle_list_call` must still see that layout, not a raw header.
#[test]
fn stamp_rust_vec_header_keeps_existing_gc_pointer() {
    use crate::flowspace::model::Variable;
    use crate::translator::rtyper::rclass::OBJECTPTR;
    use crate::translator::rtyper::rrustvec::rust_vec_item_kind;

    let llbc = rust_vec_stamp_llbc();
    let ty = TyRef::Other(crate::front::mir::tests::vec_usize_ty_json().into());
    let var = Variable::new();
    var.set_concretetype(Some((*OBJECTPTR).clone()));
    super::stamp_rust_vec_header(&var, &ty, &llbc, None, &Default::default());
    assert_eq!(var.concretetype().as_ref(), Some(&*OBJECTPTR));
    assert_eq!(rust_vec_item_kind(&var.concretetype().unwrap()), None);
}

/// F1 data is `LowLevelType::Address` (`two_word_fat_struct`);
/// `history.py` `getkind` maps Address to `'int'`.
#[test]
fn f1_stored_data_value_type_is_unsigned() {
    use crate::model::ValueType;

    assert_eq!(super::f1_stored_data_value_type(), ValueType::Unsigned);
}

/// One FatData value type per declared F1 field (`descr.py`
/// `get_field_descr`). List-interned data is the list Ref; every other
/// F1 field is Address.
#[test]
fn f1_field_fat_data_value_type_list_ref_is_ref_else_unsigned() {
    use crate::model::{ValueType, VecFieldPart};

    assert_eq!(
        super::f1_field_fat_data_value_type(false),
        ValueType::Unsigned
    );
    assert_eq!(
        super::f1_field_fat_data_value_type(true),
        super::fat_part_value_type(VecFieldPart::FatData, None)
    );
}

/// Residual object-Vec dest: intern may have written a GC pointer; the
/// native formal still needs the raw header.
#[test]
fn stamp_rust_vec_header_force_replaces_gc_pointer() {
    use crate::flowspace::model::Variable;
    use crate::model::{ConcreteType, getkind};
    use crate::translator::rtyper::rclass::OBJECTPTR;
    use crate::translator::rtyper::rrustvec::rust_vec_item_kind;
    use majit_ir::rvec::VecItemKind;

    let llbc = rust_vec_stamp_llbc();
    let ty = TyRef::Other(crate::front::mir::tests::vec_usize_ty_json().into());
    let var = Variable::new();
    var.set_concretetype(Some((*OBJECTPTR).clone()));
    super::stamp_rust_vec_header_force(&var, &ty, &llbc, None, &Default::default());
    let ct = var.concretetype().expect("RustVec header");
    assert_eq!(getkind(&ct), ConcreteType::Signed);
    assert_eq!(rust_vec_item_kind(&ct), Some(VecItemKind::Int));
}

fn u8_array_n(n: &str) -> serde_json::Value {
    serde_json::json!({
        "Array": [
            window_u8(),
            [{"Integer": {"Unsigned": ["Usize", n]}}, window_usize()],
            null
        ]
    })
}

fn nested_u8_array_slice_ref(inner_n: &str) -> serde_json::Value {
    serde_json::json!({
        "Ref": ["Erased", {"Slice": [u8_array_n(inner_n), null]}, "Shared"]
    })
}

fn nested_u8_array_fixed_ref(inner_n: &str, outer_m: &str) -> serde_json::Value {
    serde_json::json!({
        "Ref": ["Erased", {
            "Array": [
                u8_array_n(inner_n),
                [{"Integer": {"Unsigned": ["Usize", outer_m]}}, window_usize()],
                null
            ]
        }, "Shared"]
    })
}

fn nested_u8_array_slice_len_shadow(arg_count: u64, local_index: usize) -> Option<usize> {
    let fat = nested_u8_array_slice_ref("1");
    let n = window_usize();
    let locals_json: Vec<serde_json::Value> = (0..=local_index.max(arg_count as usize))
        .map(|i| {
            if i == local_index {
                window_local(i as u64, &fat)
            } else {
                window_local(i as u64, &n)
            }
        })
        .collect();
    let locals: majit_charon_reader::ullbc::Locals = serde_json::from_value(serde_json::json!({
        "arg_count": arg_count,
        "locals": locals_json
    }))
    .expect("nested-u8-array Locals");
    let n_locals = locals.locals.len();
    let llbc = window_llbc(vec![], vec![]);
    super::pair_len_shadows_of(
        "nested_u8_array",
        &locals,
        &llbc,
        &vec![false; n_locals],
        &vec![false; n_locals],
        &vec![false; n_locals],
        &[],
        &[],
        &vec![false; n_locals],
        &[],
        crate::ErrorCarrierSpec::default(),
    )[local_index]
}

/// `&[[u8; N]]` parameters take a length slot: rustc fat pointer
/// (`ll_fixed_items` / `ll_fixed_length`), the same two-word ABI body
/// dests of that type already had.
#[test]
fn nested_u8_array_slice_param_has_length_shadow() {
    assert!(
        nested_u8_array_slice_len_shadow(1, 1).is_some(),
        "`&[[u8; N]]` parameter is {{ptr, len}}"
    );
    assert!(
        nested_u8_array_slice_len_shadow(1, 2).is_some(),
        "`&[[u8; N]]` body local keeps a length slot"
    );
}

/// Unsize of `&[[u8; N]; M]` onto `&[[u8; N]]` is `{array address, M}`.
/// An opaque callee whose formal is that slice takes both words.
#[test]
fn nested_u8_array_unsize_call_passes_ptr_and_const_len() {
    let n = window_usize();
    let thin = nested_u8_array_fixed_ref("1", "4");
    let fat = nested_u8_array_slice_ref("1");
    let (unwind, ret) = window_unwind_and_return_blocks();
    let take = window_opaque_fun(1, &["fixture", "take"], vec![fat.clone()], n.clone());
    let unsize = serde_json::json!({
        "UnaryOp": [
            {"Cast": {"Unsize": [
                fat.clone(),
                {"Length": [{"Integer": {"Unsigned": ["Usize", "4"]}}, n.clone()]},
                []
            ]}},
            {"Move": window_place(serde_json::json!({"Local": 1}), &thin)}
        ]
    });
    let caller = serde_json::json!({
        "def_id": 0,
        "item_meta": window_meta(&["fixture", "unsize_nested_u8_array"], true),
        "signature": {"is_unsafe": false, "inputs": [thin.clone()], "output": n.clone()},
        "body": {"Unstructured": {
            "span": window_span(),
            "locals": {"arg_count": 1, "locals": [
                window_local(0, &n),
                window_local(1, &thin),
                window_local(2, &fat)
            ]},
            "body": [
                {
                    "statements": [{
                        "span": window_span(),
                        "kind": {"Assign": [
                            window_place(serde_json::json!({"Local": 2}), &fat),
                            unsize
                        ]}
                    }],
                    "kind": "Regular",
                    "terminator": {"span": window_span(), "kind": {"Call": {"call": {
                        "func": {"Regular": {
                            "kind": {"Fun": 1},
                            "generics": window_empty_generics()
                        }},
                        "args": [{"Move": window_place(serde_json::json!({"Local": 2}), &fat)}]}, "dest": window_place(serde_json::json!({"Local": 0}), &n), "target": 2, "on_unwind": 1}}}
                },
                unwind,
                ret
            ]
        }}
    });
    let llbc = window_llbc(vec![], vec![caller, take]);
    let graph = crate::test_support::lower_function(&llbc, "unsize_nested_u8_array")
        .expect("lower Unsize of &[[u8; N]; M]");
    let ops = window_graph_ops(&graph);
    assert!(
        ops.iter()
            .any(|op| matches!(&op.kind, OpKind::ConstUInt(4))),
        "Unsize length is M=4; graph={}",
        graph.dump()
    );
    let take_args: Vec<usize> = ops
        .iter()
        .filter_map(|op| match &op.kind {
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                args,
                ..
            } if segments.last().map(String::as_str) == Some("take") => Some(args.len()),
            _ => None,
        })
        .collect();
    assert_eq!(
        take_args.as_slice(),
        &[2],
        "opaque `&[[u8; N]]` formal is two words; graph={}",
        graph.dump()
    );
}

/// `parts.iter().enumerate()` walks the one list parameter
/// (`AbstractBaseListRepr.rtype_iter`, `EnumerateIteratorRepr`).
#[test]
fn join_module_name_iterates_the_parts_list() {
    let llbc = crate::test_support::load_ullbc(crate::runtime_names::artifacts::INTERPRETER_ULLBC);
    let graph = crate::test_support::lower_function(llbc, "join_module_name")
        .unwrap_or_else(|err| panic!("lower join_module_name: {err}"));
    let start_inputs = &graph.block(graph.startblock).inputargs;
    assert_eq!(
        start_inputs.len(),
        1,
        "parts is one list; graph={}",
        graph.dump()
    );
    let mut saw_iter = false;
    let mut saw_enumerate = false;
    let mut saw_next = false;
    for block in &graph.blocks {
        for op in &block.operations {
            let OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                args,
                ..
            } = &op.kind
            else {
                continue;
            };
            let leaf = segments.last().map(String::as_str).unwrap_or("");
            match leaf {
                // `lst.iter().enumerate()` is `iter(__majit_enumerate(lst))`.
                "__majit_enumerate" => {
                    saw_enumerate = true;
                    assert!(
                        graph.blocks.iter().any(|block| {
                            block
                                .inputargs
                                .iter()
                                .any(|v| Some(v) == args[0].as_variable())
                        }),
                        "enumerate walks the parts list; graph={}",
                        graph.dump()
                    );
                }
                "iter" => saw_iter = true,
                "__iter_next" | "next" => saw_next = true,
                _ => {}
            }
        }
    }
    assert!(
        saw_iter && saw_enumerate && saw_next,
        "join_module_name iterates with enumerate; graph={}",
        graph.dump()
    );
}

#[test]
fn alloc_vec_type_decl_id_caches_and_invalidates_on_type_decls_mut() {
    let mut llbc = rust_vec_stamp_llbc();
    let first = super::alloc_vec_type_decl_id(&llbc).expect("Vec TypeDecl present");
    assert_eq!(super::alloc_vec_type_decl_id(&llbc), Some(first));
    // Mutating type decls drops `Llbc::derived`, so the cached id recomputes.
    let new_id = first + 100;
    for td in llbc.type_decls_mut() {
        if td.def_id == first {
            td.def_id = new_id;
        }
    }
    assert_eq!(super::alloc_vec_type_decl_id(&llbc), Some(new_id));
}
