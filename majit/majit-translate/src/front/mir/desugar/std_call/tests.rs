use crate::test_support::mir_json;
use majit_charon_reader::{
    Llbc,
    ullbc::{CallKind, FunId, RegularCall, TyRef, Unstructured},
};

use super::{Lowering, deref_callee_fun_decl, impl_owner_path, referent_hash_method};

fn with_fixture_lowering(llbc: &Llbc, f: impl FnOnce(&Lowering<'_>)) {
    with_fixture_lowering_mut(llbc, |lowering| f(lowering));
}

fn with_fixture_lowering_mut(llbc: &Llbc, f: impl FnOnce(&mut Lowering<'_>)) {
    let span = serde_json::json!({"data": {
        "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
    }});
    let body: Unstructured = serde_json::from_value(serde_json::json!({
        "locals": {"arg_count": 0, "locals": []}, "body": [], "span": span
    }))
    .unwrap();
    let inputs = crate::front::mir::tests::LoweringInputs::new(llbc);
    let mut lowering = inputs.lowering(llbc, &body, "fixture");
    f(&mut lowering);
}

fn deref_impl_fixture(owner_path: &[&str]) -> (Llbc, RegularCall) {
    let span = serde_json::json!({"data": {
        "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 10}
    }});
    let meta = |path: &[&str]| {
        mir_json::item_meta(
            span.clone(),
            path.iter()
                .map(|s| serde_json::json!({"Ident": [s, 0]}))
                .collect::<Vec<_>>(),
            false,
        )
    };
    let owner_adt = serde_json::json!({
        "Adt": {"id": 0, "builtin": null, "generics": {"types": []}}
    });
    let owner_td = serde_json::json!({
        "def_id": 0,
        "item_meta": meta(owner_path),
        "kind": {"Struct": []}
    });
    let mut name = owner_path
        .iter()
        .map(|s| serde_json::json!({"Ident": [s, 0]}))
        .collect::<Vec<_>>();
    name.push(serde_json::json!({"Impl": {
        "Ty": {"skip_binder": {"Value": [0, owner_adt.clone()]}},
        "Trait": 0
    }}));
    name.push(serde_json::json!({"Ident": ["deref", 0]}));
    let deref_fd = serde_json::json!({
        "def_id": 1,
        "item_meta": mir_json::item_meta(span.clone(), &name, false),
        "signature": mir_json::signature(
            serde_json::json!([{"Ref": [null, owner_adt.clone(), "Shared"]}]),
            serde_json::json!({"Tuple": []}),
        ),
        "body": null,
    });
    let file = mir_json::krate(
        "fixture",
        serde_json::json!({
            "type_decls": [owner_td],
            "fun_decls": [null, deref_fd],
            "trait_decls": [{
                "def_id": 0,
                "item_meta": meta(&["core", "ops", "deref", "Deref"]),
                "methods": [{"skip_binder": {"name": "deref"}}]
            }],
            "trait_impls": [{
                "impl_trait": {"id": 0, "generics": {"types": [owner_adt]}},
                "generics": {"types": [], "const_generics": [], "trait_refs": []},
                "methods": [{
                    "kind": {"TraitMethod": [0, 0]},
                    "skip_binder": {"id": 1}
                }]
            }],
        }),
    );
    let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture Llbc parses");
    let call = serde_json::from_value::<RegularCall>(serde_json::json!({
        "kind": {"Trait": [{
            "kind": {"TraitImpl": {
                "id": 0,
                "generics": {"types": [], "const_generics": [], "trait_refs": []}
            }}
        }, 0]},
        "generics": {}
    }))
    .expect("TraitImpl deref call parses");
    (llbc, call)
}

/// `emit_item_interior` stamps `InteriorPtrRepr`'s item word when the
/// parent ARRAY is already on the pointer: `PARENTTYPE` that ARRAY,
/// `TO` the item, offsets `[Index(0)]`, and `concretetype` is `Ptr` of
/// `Ptr._interior_ptr_type_with_index`.
#[test]
fn emit_item_interior_stamps_annotation_when_parent_array_is_known() {
    use crate::annotator::model::SomeValue;
    use crate::flowspace::model::ConstValue;
    use crate::model::OpKind;
    use crate::translator::rtyper::llannotation::SomeInteriorPtr;
    use crate::translator::rtyper::lltypesystem::lltype::{
        Array, InteriorOffset, LowLevelType, Ptr, PtrTarget, Struct,
    };

    let item = LowLevelType::Struct(Box::new(Struct::new(
        "Entry",
        vec![("n".to_string(), LowLevelType::Signed)],
    )));
    let array = Array::gc(item.clone());
    let parent = LowLevelType::Ptr(Box::new(Ptr {
        TO: PtrTarget::Array(array.clone()),
    }));
    let item_ty =
        TyRef::Other(serde_json::json!({"Scalar": {"Integer": {"Signed": "I64"}}}).into());
    let (llbc, _) = deref_impl_fixture(&["fixture", "Item"]);
    with_fixture_lowering_mut(&llbc, |lo| {
        let array_ptr = lo.graph.alloc_value_var();
        array_ptr.set_concretetype(Some(parent));
        let index = lo.graph.alloc_value_var();
        let res = lo.emit_item_interior(lo.graph.startblock, array_ptr, index, &item_ty);

        let annotation = res.annotation.borrow();
        let Some(SomeValue::InteriorPtr(SomeInteriorPtr { ll_ptrtype, .. })) =
            annotation.as_ref().map(|rc| rc.as_ref())
        else {
            panic!("expected SomeInteriorPtr, got {annotation:?}");
        };
        assert_eq!(
            ll_ptrtype.PARENTTYPE.as_ref(),
            &LowLevelType::Array(Box::new(array.clone()))
        );
        assert_eq!(ll_ptrtype.TO.as_ref(), &item);
        assert_eq!(ll_ptrtype.offsets, vec![InteriorOffset::Index(0)]);
        drop(annotation);

        let concretetype = res.concretetype().expect("interior concretetype");
        let LowLevelType::Ptr(ptr) = &concretetype else {
            panic!("concretetype {concretetype:?}");
        };
        let PtrTarget::Struct(struct_t) = &ptr.TO else {
            panic!("concretetype {concretetype:?}");
        };
        assert_eq!(struct_t._name, "Interior");
        assert!(matches!(
            struct_t._hints.get("interior_ptr_type"),
            Some(ConstValue::Bool(true))
        ));
        assert_eq!(
            struct_t._names,
            vec!["ptr".to_string(), "index".to_string()]
        );
        assert!(
            lo.graph.blocks.iter().any(|block| {
                block.operations.iter().any(|op| {
                    matches!(&op.kind, OpKind::New { owner, .. } if owner == "Interior")
                        && op.result.as_ref() == Some(&res)
                })
            }),
            "item pointer producer still emits New"
        );
    });
}

fn tuple_pos_field(name: &str) -> super::super::AggregateField {
    super::super::AggregateField {
        name: name.into(),
        ty: crate::model::ValueType::Int,
        void: false,
        harvested_llptr: None,
        narrow_root: None,
        window: false,
        dyn_fat: false,
        pair_slice: false,
        fat_struct: false,
        list_ref: false,
        raw_u8: false,
        str_value: false,
        list_of_str: false,
        raw_owned_root: None,
        owner_root: None,
        cell_address: false,
        peeled_shared_primitive: false,
        skip_signed_paint: false,
        by_value_struct: None,
        rust_vec_null: None,
        tagged_raw_option: false,
        tagged_int_option: None,
        declared_value_type: None,
    }
}

/// `NewTuple.consider` of an enumerate payload: counter is
/// `SomeInteger`, item is `emit_item_interior`'s annotation, the
/// tuple itself is not pre-stamped, and a `FrameState.copy` across a
/// block boundary does not invent `SomeObject`.
#[test]
fn enumerate_tuple_annotation_matches_newtuple_consider_across_block() {
    use super::super::AggregateCtor;
    use crate::annotator::model::{SomeTuple, SomeValue};
    use crate::front::mir::stamp_enumerate_counter;
    use crate::model::CallTarget;

    fn consider_from_operands(items: &[crate::flowspace::model::Variable]) -> SomeTuple {
        SomeTuple::new(
            items
                .iter()
                .map(|item| {
                    item.annotation
                        .borrow()
                        .as_deref()
                        .expect("operands carry producer annotations")
                        .clone()
                })
                .collect(),
        )
    }
    use crate::translator::rtyper::lltypesystem::lltype::{Array, LowLevelType, Ptr, PtrTarget};

    let item = LowLevelType::Struct(Box::new(
        crate::translator::rtyper::lltypesystem::lltype::Struct::new(
            "Entry",
            vec![("n".to_string(), LowLevelType::Signed)],
        ),
    ));
    let array = Array::gc(item.clone());
    let parent = LowLevelType::Ptr(Box::new(Ptr {
        TO: PtrTarget::Array(array.clone()),
    }));
    let item_ty =
        TyRef::Other(serde_json::json!({"Scalar": {"Integer": {"Signed": "I64"}}}).into());
    let usize_ty =
        TyRef::Other(serde_json::json!({"Scalar": {"Integer": {"Unsigned": "Usize"}}}).into());
    let (llbc, _) = deref_impl_fixture(&["fixture", "Item"]);
    with_fixture_lowering_mut(&llbc, |lo| {
        let array_ptr = lo.graph.alloc_value_var();
        array_ptr.set_concretetype(Some(parent));
        let index = lo.graph.alloc_value_var();
        stamp_enumerate_counter(&index);
        let bb0 = lo.graph.startblock;
        let interior = lo.emit_item_interior(bb0, array_ptr, index.clone(), &item_ty);
        let ctor = AggregateCtor {
            target: CallTarget::synthetic_transparent_ctor("Tuple<usize,GCREF>"),
            result_owner: "Tuple<usize,GCREF>".into(),
            owner_id: None,
            owner_path: Vec::new(),
            ctor_name: "Tuple".into(),
            raw: false,
            fields: vec![tuple_pos_field("__pos_0"), tuple_pos_field("__pos_1")],
        };
        let tuple = lo.emit_tuple_ctor_with_typed_fields(
            bb0,
            &ctor,
            &[index.clone(), interior.clone()],
            &[usize_ty, item_ty.clone()],
        );
        assert!(
            tuple.annotation.borrow().is_none(),
            "newtuple consider owns the tuple annotation, got {:?}",
            tuple.annotation.borrow()
        );
        let considered = consider_from_operands(&[index.clone(), interior.clone()]);
        assert!(matches!(considered.items[0], SomeValue::Integer(_)));
        assert!(matches!(considered.items[1], SomeValue::InteriorPtr(_)));
        assert!(
            considered
                .items
                .iter()
                .all(|item| !matches!(item, SomeValue::Object(_))),
            "NewTuple.consider must not invent SomeObject, got {:?}",
            considered.items
        );
        assert_eq!(
            considered.items[1],
            interior.annotation.borrow().as_deref().unwrap().clone()
        );

        let bb1 = lo.graph.create_block();
        let copied = lo.graph.alloc_value_var();
        lo.graph.push_inputarg_var(bb1, copied.clone());
        assert!(
            copied.annotation.borrow().is_none(),
            "FrameState.copy leaves the tuple unannotated, got {:?}",
            copied.annotation.borrow()
        );
        let saved = consider_from_operands(&[index, interior]);
        assert_eq!(saved.items, considered.items);
    });
}

/// A user `foo::Vec` Deref impl is not identity. The leaf `Vec` would
/// alias it with `alloc::vec::Vec`; the declaration path does not.
#[test]
fn user_vec_deref_is_not_container_identity() {
    let slice_ty = TyRef::Other(
        serde_json::json!({
            "Ref": [null, {"Slice": [{"Scalar": {"Integer": {"Unsigned": "U8"}}}, null]}, "Shared"]
        })
        .into(),
    );
    let i64_ty = TyRef::Other(
        serde_json::json!({
            "Ref": [null, {"Scalar": {"Integer": {"Signed": "I64"}}}, "Shared"]
        })
        .into(),
    );

    let (llbc, call) = deref_impl_fixture(&["foo", "Vec"]);
    with_fixture_lowering(&llbc, |lo| {
        assert!(
            !lo.is_container_identity_deref_for(&call, None, None),
            "foo::Vec Deref must keep its body"
        );
        assert!(
            !lo.is_container_identity_deref_for(&call, None, Some(&slice_ty)),
            "foo::Vec Deref is not a slice identity either"
        );
    });

    let (llbc, call) = deref_impl_fixture(&["alloc", "vec", "Vec"]);
    let fd = deref_callee_fun_decl(&call, None, &llbc).expect("Vec Deref FunDecl");
    assert_eq!(
        impl_owner_path(&llbc, fd).as_deref(),
        Some("alloc::vec::Vec")
    );
    with_fixture_lowering(&llbc, |lo| {
        assert!(
            lo.is_container_identity_deref_for(&call, None, None),
            "alloc::vec::Vec Deref is identity in the lifted list model"
        );
    });

    let (llbc, call) = deref_impl_fixture(&["alloc", "string", "String"]);
    let fd = deref_callee_fun_decl(&call, None, &llbc).expect("String Deref FunDecl");
    assert_eq!(
        impl_owner_path(&llbc, fd).as_deref(),
        Some("alloc::string::String")
    );
    with_fixture_lowering(&llbc, |lo| {
        assert!(
            lo.is_container_identity_deref_for(&call, None, None),
            "alloc::string::String Deref is identity in the lifted string model"
        );
    });

    let (llbc, call) = deref_impl_fixture(&["alloc", "boxed", "Box"]);
    let fd = deref_callee_fun_decl(&call, None, &llbc).expect("Box Deref FunDecl");
    assert_eq!(
        impl_owner_path(&llbc, fd).as_deref(),
        Some("alloc::boxed::Box")
    );
    with_fixture_lowering(&llbc, |lo| {
        assert!(
            lo.is_container_identity_deref_for(&call, None, Some(&slice_ty)),
            "alloc::boxed::Box<[T]> Deref is identity"
        );
        assert!(
            !lo.is_container_identity_deref_for(&call, None, Some(&i64_ty)),
            "alloc::boxed::Box<i64> Deref is a thin pointer, not identity"
        );
    });

    let (llbc, call) = deref_impl_fixture(&["foo", "Box"]);
    with_fixture_lowering(&llbc, |lo| {
        assert!(
            !lo.is_container_identity_deref_for(&call, None, Some(&slice_ty)),
            "foo::Box with a slice dest is not alloc::boxed::Box"
        );
    });

    let (llbc, call) = deref_impl_fixture(&["foo", "alloc", "vec", "Vec"]);
    let fd = deref_callee_fun_decl(&call, None, &llbc).expect("foo::alloc::vec::Vec Deref FunDecl");
    assert_eq!(
        impl_owner_path(&llbc, fd).as_deref(),
        Some("foo::alloc::vec::Vec")
    );
    with_fixture_lowering(&llbc, |lo| {
        assert!(
            !lo.is_container_identity_deref_for(&call, None, None),
            "foo::alloc::vec::Vec Deref is not alloc::vec::Vec"
        );
    });

    let (llbc, call) = deref_impl_fixture(&["foo", "alloc", "string", "String"]);
    with_fixture_lowering(&llbc, |lo| {
        assert!(
            !lo.is_container_identity_deref_for(&call, None, None),
            "foo::alloc::string::String Deref is not alloc::string::String"
        );
    });

    let (llbc, call) = deref_impl_fixture(&["foo", "alloc", "boxed", "Box"]);
    with_fixture_lowering(&llbc, |lo| {
        assert!(
            !lo.is_container_identity_deref_for(&call, None, Some(&slice_ty)),
            "foo::alloc::boxed::Box with a slice dest is not alloc::boxed::Box"
        );
    });
}

/// `PathBuf::deref` → `&Path` through [`Lowering::bind_str_view_of_receiver`].
/// The dest is os-path-family, not string-family, so the call must not
/// residualize as a `PathBuf` … `deref` FunctionPath.
fn pathbuf_deref_llbc() -> Llbc {
    use crate::front::mir::tests::{
        window_empty_generics, window_meta, window_place, window_span,
        window_unwind_and_return_blocks,
    };
    let span = window_span();
    let gens = window_empty_generics();
    let pathbuf_adt = serde_json::json!({
        "Adt": {"id": 0, "builtin": null, "generics": gens.clone()}
    });
    let path_adt = serde_json::json!({
        "Adt": {"id": 1, "builtin": null, "generics": gens.clone()}
    });
    let pathbuf_ref = serde_json::json!({"Ref": [null, pathbuf_adt.clone(), "Shared"]});
    let path_ref = serde_json::json!({"Ref": [null, path_adt.clone(), "Shared"]});
    let opaque = |id: u64, path: &[&str]| {
        serde_json::json!({
            "def_id": id,
            "item_meta": window_meta(path, false),
            "kind": "Opaque"
        })
    };
    let mut deref_name = ["std", "path", "PathBuf"]
        .iter()
        .map(|s| serde_json::json!({"Ident": [s, 0]}))
        .collect::<Vec<_>>();
    deref_name.push(serde_json::json!({"Impl": {
        "Ty": {"skip_binder": {"Value": [0, pathbuf_adt.clone()]}},
        "Trait": 0
    }}));
    deref_name.push(serde_json::json!({"Ident": ["deref", 0]}));
    let deref_fd = serde_json::json!({
        "def_id": 1,
        "item_meta": mir_json::item_meta(span.clone(), &deref_name, false),
        "signature": mir_json::signature(
            serde_json::json!([pathbuf_ref.clone()]),
            path_ref.clone(),
        ),
        "body": "Opaque",
    });
    let (unwind, ret) = window_unwind_and_return_blocks();
    let arg = window_place(serde_json::json!({"Local": 1}), &pathbuf_adt);
    let dest = window_place(serde_json::json!({"Local": 0}), &path_ref);
    let viewer = serde_json::json!({
        "def_id": 0,
        "item_meta": window_meta(&["fixture", "view_pathbuf_deref"], true),
        "signature": mir_json::signature(
            serde_json::json!([pathbuf_adt.clone()]),
            path_ref.clone(),
        ),
        "body": mir_json::unstructured(
            span.clone(),
            1,
            serde_json::json!([
                {"index": 0, "name": null, "span": span.clone(), "ty": path_ref.clone()},
                {"index": 1, "name": "buf", "span": span.clone(), "ty": pathbuf_adt.clone()}
            ]),
            serde_json::json!([
                mir_json::block(
                    span.clone(),
                    serde_json::json!([]),
                    serde_json::json!({"Call": {
                        "call": {
                            "func": mir_json::fun(1, gens.clone()),
                            "args": [{"Read": arg}],
                            "safety": "Inherit",
                        },
                        "dest": dest,
                        "target": 2,
                        "on_unwind": 1,
                    }}),
                ),
                unwind,
                ret,
            ]),
        ),
    });
    let file = mir_json::krate(
        "fixture",
        serde_json::json!({
            "type_decls": [
                opaque(0, &["std", "path", "PathBuf"]),
                opaque(1, &["std", "path", "Path"])
            ],
            "fun_decls": [viewer, deref_fd],
            "trait_decls": [{
                "def_id": 0,
                "item_meta": window_meta(&["core", "ops", "deref", "Deref"], false),
                "methods": [{"skip_binder": {"name": "deref"}}]
            }],
            "trait_impls": [{
                "impl_trait": {"id": 0, "generics": {"types": [pathbuf_adt]}},
                "generics": {"types": [], "const_generics": [], "trait_refs": []},
                "methods": [{
                    "kind": {"TraitMethod": [0, 0]},
                    "skip_binder": {"id": 1}
                }]
            }],
        }),
    );
    Llbc::from_slice(file.to_string().as_bytes()).expect("PathBuf deref fixture Llbc parses")
}

#[test]
fn pathbuf_deref_does_not_residualize_function_path() {
    use crate::model::{CallTarget, OpKind};

    let llbc = pathbuf_deref_llbc();
    let graph = crate::front::mir::lower_function(&llbc, "view_pathbuf_deref")
        .expect("PathBuf::deref viewer lowers");
    let residual: Vec<Vec<String>> = graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter_map(|op| match &op.kind {
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } => {
                let has_pathbuf = segments.iter().any(|seg| seg.contains("PathBuf"));
                let leaf_deref = segments.last().is_some_and(|leaf| leaf == "deref");
                (has_pathbuf && leaf_deref).then(|| segments.clone())
            }
            OpKind::Call {
                target: CallTarget::Method { name, .. },
                ..
            } if name == "deref" => Some(vec![name.clone()]),
            _ => None,
        })
        .collect();
    assert!(
        residual.is_empty(),
        "PathBuf::deref must not residualize; graph={graph:?} residual={residual:?}"
    );
}

fn bits_fixture() -> (Llbc, TyRef, TyRef) {
    use crate::front::mir::tests::{window_empty_generics, window_meta, window_span};
    let span = window_span();
    let ident = |s: &str| serde_json::json!({"Ident": [s, 0]});
    let codeflags_adt = serde_json::json!({
        "Adt": {"id": 0, "builtin": null, "generics": window_empty_generics()}
    });
    let u32_ty = serde_json::json!({"Scalar": {"Integer": {"Unsigned": "U32"}}});
    let flags_ref = serde_json::json!({"Ref": [null, codeflags_adt.clone(), "Shared"]});
    let inherent_impl = serde_json::json!({"Impl": {"Ty": {
        "skip_binder": {"Value": [0, codeflags_adt.clone()]},
        "kind": "InherentImplBlock"
    }}});
    let bits_fd = |def_id: u64, name: Vec<serde_json::Value>| {
        serde_json::json!({
            "def_id": def_id,
            "item_meta": mir_json::item_meta(span.clone(), &name, true),
            "signature": mir_json::signature(
                serde_json::json!([flags_ref.clone()]),
                u32_ty.clone(),
            ),
            "body": mir_json::unstructured(
                span.clone(),
                1,
                serde_json::json!([]),
                serde_json::json!([]),
            ),
        })
    };
    let file = mir_json::krate(
        "fixture",
        serde_json::json!({
            "type_decls": [{
                "def_id": 0,
                "item_meta": window_meta(
                    &["rustpython_compiler_core", "bytecode", "CodeFlags"],
                    true
                ),
                "kind": {"Struct": []}
            }],
            "fun_decls": [
                null,
                bits_fd(1, vec![
                    ident("rustpython_compiler_core"),
                    ident("bytecode"),
                    inherent_impl,
                    ident("bits"),
                ]),
                bits_fd(2, vec![ident("application"), ident("bits")]),
            ],
        }),
    );
    let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture Llbc parses");
    let src = TyRef::Other(flags_ref.into());
    let dest = TyRef::Other(u32_ty.into());
    (llbc, src, dest)
}

fn bits_call(id: u64) -> RegularCall {
    serde_json::from_value(serde_json::json!({"kind": {"Fun": id}, "generics": null}))
        .expect("fixture call parses")
}

/// A free `application::bits(CodeFlags) -> u32` is not the generated
/// `bitflags!` accessor, even though its leaf is `bits`.
#[test]
fn transparent_scalar_word_identity_is_the_generated_bitflags_bits_accessor() {
    let (llbc, src, dest) = bits_fixture();
    with_fixture_lowering(&llbc, |lowering| {
        let inherent = bits_call(1);
        let free = bits_call(2);
        assert!(
            lowering.is_transparent_scalar_word_identity(&inherent, Some(&src), &dest),
            "CodeFlags::bits is the generated accessor"
        );
        assert!(
            !lowering.is_transparent_scalar_word_identity(&free, Some(&src), &dest),
            "application::bits is an ordinary function"
        );
        assert!(matches!(
            inherent.kind,
            CallKind::Fun(FunId::Regular { id: 1 })
        ));
    });
}

/// `impl<T: Hash> Hash for &T` of core forwards to `T::hash`. An impl for a
/// reference to a type of another crate has a body of its own.
#[test]
fn only_the_reference_hash_of_core_runs_the_referent_hash() {
    use serde_json::{Value, json};

    let key = json!({"Adt": {"id": 0, "generics": mir_json::no_generics()}});
    let key_ref = json!({"Ref": ["Erased", key, "Shared"]});
    let row = |id: u64, ty: &Value| {
        json!({
            "def_id": id,
            "impl_trait": {
                "id": 0,
                "generics": {
                    "regions": [], "types": [ty],
                    "const_generics": [], "trait_refs": []
                }
            },
            "implied_trait_refs": [],
            "methods": [{
                "kind": {"TraitMethod": [0, 0]},
                "skip_binder": {"id": id, "generics": mir_json::no_generics()}
            }]
        })
    };
    let impl_ref = |id: u64, trait_refs: Value| {
        json!({"kind": {"TraitImpl": {"id": id, "generics": {
            "regions": [], "types": [], "const_generics": [], "trait_refs": trait_refs
        }}}})
    };
    let hash_of = |krate: &str, payload: Value| {
        let span = json!({"data": {
            "file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}
        }});
        let method = |id: u64, krate: &str| {
            json!({
                "def_id": id,
                "item_meta": mir_json::item_meta(
                    span.clone(), mir_json::idents(&[krate, "hash"]), false
                ),
                "signature": mir_json::signature(json!([]), json!({"Scalar": "Bool"})),
                "body": "Opaque"
            })
        };
        let file = mir_json::krate(
            "fixture",
            json!({
                "fun_decls": [method(0, "keys"), method(1, krate)],
                "trait_impls": [row(0, &key), row(1, &key_ref)]
            }),
        );
        let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("fixture");
        referent_hash_method(&payload, &llbc)
    };
    let of_key = || json!([impl_ref(0, json!([])), 0]);
    let of_ref = || json!([impl_ref(1, json!([impl_ref(0, json!([]))])), 0]);
    assert_eq!(hash_of("core", of_ref()), Some(0));
    assert_eq!(hash_of("keys", of_ref()), None);
    assert_eq!(hash_of("core", of_key()), None);
}
