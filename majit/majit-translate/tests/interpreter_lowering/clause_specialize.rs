//! Concrete generic instantiations get distinct graphs.
//!
//! `RDict::get` for a `Wtf8Chars` probe into a `StrKey` table must reach
//! `Wtf8Chars`'s `Equivalent<StrKey>::equivalent`. The `ObjectKey`
//! instantiation must reach `ObjectKey::eq`. The two graphs do not share
//! a key.

use crate::common;

use common::{MODULE_LLBC, OBJECT_LLBC, load_llbc};
use common::{
    build_semantic_program_from_llbcs_with_static_addrs_and_function_names, lower_function,
};
use majit_charon_reader::Llbc;
use majit_translate::{
    CallPath, HostStaticAddrs, SemanticProgram,
    codewriter::{
        call::{CallControl, CallKind},
        policy::{DefaultJitPolicy, JitPolicy, contains_unsupported_variable_type},
    },
    front::llbc_hints::harvest_hints_from_llbcs,
    model::{CallTarget, ConcreteType, FunctionGraph, OpKind, SpaceOperation, ValueType},
};

/// The dict functions of `pyre_object`, lowered once and checked by the
/// helpers it calls.
#[test]
fn dict_program_graphs() {
    let llbc = load_llbc(OBJECT_LLBC);
    let program = build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
        std::slice::from_ref(llbc),
        HostStaticAddrs::default(),
        &[
            "celldict",
            "dictmultiobject",
            "identitydict",
            "lowlevel_string",
            "rordereddict",
            "rordereddict_entries",
        ],
        &[
            "_orig_dict_entries_insert_hashed",
            "_orig_dict_entries_probe_object",
            "_orig_module_dict_entries_get",
            "_orig_w_dict_lookup_identity_strategy",
            "dict_entries_insert_hashed",
            "dict_entries_value_set_at",
            "get_value_with_hash",
            "getitem",
            "hash",
            "hash_of",
            "ll_dict_hash_of",
            "ll_dict_lookup",
            "ll_dict_lookup_orig",
            "ll_dict_lookup_trampoline",
            "ll_dict_setitem",
            "ll_dict_setitem_lookup_done",
            "ll_dict_setitem_lookup_done_orig",
            "module_dict_entries_insert_block",
            "nth_key",
            "w_dict_delitem_int_strategy",
            "w_dict_lookup_checked",
            "w_dict_lookup_int_strategy",
            "w_dict_store_bytes_strategy",
            "w_dict_store_int_strategy",
            "w_dict_store_object_strategy",
            "write_i64",
        ],
    )
    .expect("lower the dict program");
    check_rdict_string_and_objectkey_instantiations_resolve_distinct_eq(&program);
    check_object_key_eqv_spec_has_no_borrow_trait_call_and_calls_object_key_eq(&program);
    check_dict_entries_value_set_at_writes_the_entry_value_in_place(&program);
    check_identitykey_get_slot_does_not_cast_objectkey_entry(&program);
    check_identitykey_get_slot_does_not_recast_monomorph_entry(&program);
    check_int_dict_lookup_orig_is_unroll_safe(&program);
    check_int_strategy_getitem_calls_hash_of_and_lookup(&program);
    check_lookup_int_strategy_is_looked_inside_from_checked(&program);
    check_integer_repr_hash_hash_is_int_inout(&program);
    check_intkeyhasher_write_i64_is_setfield_not_raw_store(&program);
    check_copy_struct_item_of_str_key_entry_has_a_graph(&program);
    check_dict_get_set_graphs_drop_interior_malloc(&program);
    crate::rdict_len_field::check_identity_and_module_lookup_residualize_distinct_instantiations(
        &program,
    );
    crate::calldescr_kinds_mir::check_int_dict_keys_are_int(&program);
    // It clears the annotations of the graphs it reads, so it is last.
    check_objectkey_setitem_lookup_done_orig_resolves_concretetype(&program);
}

/// The set functions of `pyre_object`, lowered once and checked by the
/// helpers it calls.
#[test]
fn set_program_graphs() {
    let llbc = load_llbc(OBJECT_LLBC);
    let program = build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
        std::slice::from_ref(llbc),
        HostStaticAddrs::default(),
        &["setobject", "rordereddict", "rordereddict_entries"],
        &["add", "key_at", "w_set_add_checked"],
    )
    .expect("lower the set program");
    check_objectkey_unit_entries_item_ptr_is_interior_ptr(&program);
    check_setitem_void_residual_has_a_concrete_graph(&program);
    crate::dyn_fat_vtable::check_set_strategy_add_family_has_six_impls_and_regular_ict(&program);
}

fn check_rdict_string_and_objectkey_instantiations_resolve_distinct_eq(program: &SemanticProgram) {
    let specialized: Vec<_> = program
        .functions
        .iter()
        .filter(|f| f.name.contains("__spec_"))
        .collect();
    assert!(
        specialized.len() >= 2,
        "expected a specialized graph per instantiation, got {}",
        specialized.len()
    );
    let names: Vec<_> = specialized.iter().map(|f| f.name.as_str()).collect();
    assert_eq!(
        names.len(),
        names.iter().collect::<std::collections::HashSet<_>>().len(),
        "instantiation keys collided: {names:?}"
    );

    let wtf8_eq = specialized
        .iter()
        .any(|f| graph_calls_wtf8chars_strkey_equivalent(f.graph()));
    let object_eq = specialized
        .iter()
        .any(|f| graph_calls_object_key_eq(f.graph()));
    assert!(
        wtf8_eq,
        "StrKey/Wtf8Chars instantiation did not reach Wtf8Chars Equivalent<StrKey>::equivalent; graphs: {names:?}"
    );
    assert!(
        object_eq,
        "ObjectKey instantiation did not reach ObjectKey::eq; graphs: {names:?}"
    );
    assert!(
        specialized
            .iter()
            .filter(|f| graph_calls_wtf8chars_strkey_equivalent(f.graph()))
            .all(|f| !graph_calls_object_key_eq(f.graph()))
    );
}

/// `fn mk<T: Default>() -> T` at `T = i64` and `T = String` is two graphs.
/// The i64 copy's produced value is `Int`. The String copy's produced
/// value is the ref bank (`Str`, same register class as `Ref`).
#[test]
fn mk_i64_and_string_spec_graphs_have_int_and_ref_returns() {
    let llbc = Llbc::from_slice(mk_fixture_llbc().as_bytes()).expect("parse mk fixture");
    let program = build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
        &[llbc],
        HostStaticAddrs::default(),
        &["fixture"],
        &["use_i64", "use_string"],
    )
    .expect("lower mk callers");
    let specs: Vec<_> = program
        .functions
        .iter()
        .filter(|f| f.name.contains("mk__s"))
        .collect();
    assert_eq!(
        specs.len(),
        2,
        "expected two mk instantiations, got {:?}",
        specs.iter().map(|f| &f.name).collect::<Vec<_>>()
    );
    assert_ne!(specs[0].name, specs[1].name);
    let mut kinds = Vec::new();
    for spec in &specs {
        let kind = graph_return_kind(spec.graph());
        assert!(
            kind == "Int" || kind == "Ref",
            "{} return kind {kind}, ops {:?}",
            spec.name,
            op_kinds(spec.graph())
        );
        kinds.push(kind);
    }
    kinds.sort();
    assert_eq!(kinds, vec!["Int", "Ref"]);
}

/// `fn eqv<Q: Eq, K: Borrow<Q>>` at `Q = K = ObjectKey` (the remaining
/// blanket `Equivalent` instance: reflexive `Borrow<T> for T`) does not
/// call the `Borrow::borrow` trait method, and compares with
/// `ObjectKey::eq`. The identity borrow is not a residual call.
fn check_object_key_eqv_spec_has_no_borrow_trait_call_and_calls_object_key_eq(
    program: &SemanticProgram,
) {
    let eqv: Vec<_> = program
        .functions
        .iter()
        .filter(|f| f.name.contains("equivalent__spec_ObjectKey_ObjectKey_"))
        .collect();
    assert!(
        !eqv.is_empty(),
        "no ObjectKey equivalent copy; specs: {:?}",
        program
            .functions
            .iter()
            .filter(|f| f.name.contains("__spec_"))
            .map(|f| f.name.as_str())
            .collect::<Vec<_>>()
    );
    for spec in &eqv {
        assert!(
            !graph_calls_trait_borrow(spec.graph()),
            "{} still calls the Borrow::borrow trait method: {:?}",
            spec.name,
            op_kinds(spec.graph())
        );
        assert!(
            graph_calls_object_key_eq(spec.graph()),
            "{} does not call ObjectKey::eq: {:?}",
            spec.name,
            op_kinds(spec.graph())
        );
    }
}

/// A spec copy at `V = ()` calls `put<V>(slot: &mut V, v: V) -> V`.
/// Neither the unit value nor a borrow of it has a runtime word, so both
/// inputs are void.
#[test]
fn put_unit_spec_graph_has_no_argument_word() {
    let llbc = Llbc::from_slice(put_fixture_llbc().as_bytes()).expect("parse put fixture");
    let program = build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
        &[llbc],
        HostStaticAddrs::default(),
        &["fixture"],
        &["use_unit"],
    )
    .expect("lower use_unit");
    let puts: Vec<_> = program
        .functions
        .iter()
        .filter(|f| f.name.contains("put__s"))
        .collect();
    assert_eq!(
        puts.len(),
        1,
        "expected one specialized put, got {:?}",
        program
            .functions
            .iter()
            .map(|f| f.name.as_str())
            .collect::<Vec<_>>()
    );
    let kinds = non_void_input_kinds(puts[0].graph());
    assert_eq!(
        kinds,
        Vec::<&str>::new(),
        "{} non-void inputs {kinds:?}, ops {:?}",
        puts[0].name,
        op_kinds(puts[0].graph())
    );
}

/// A monomorphic caller of type-only `put<V>` (`&mut V`, no trait clause,
/// no clause-bearing wrapper) still gets `put__s`. `default_specialize`
/// / `FunctionDesc.cachedgraph` key one graph per concrete types.
#[test]
fn monomorphic_caller_specializes_type_only_generic() {
    let llbc = Llbc::from_slice(put_fixture_llbc().as_bytes()).expect("parse put fixture");
    let program = build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
        &[llbc],
        HostStaticAddrs::default(),
        &["fixture"],
        &["use_put"],
    )
    .expect("lower use_put");
    let puts: Vec<_> = program
        .functions
        .iter()
        .filter(|f| f.name.contains("put__s"))
        .collect();
    assert_eq!(
        puts.len(),
        1,
        "expected one specialized put, got {:?}",
        program
            .functions
            .iter()
            .map(|f| f.name.as_str())
            .collect::<Vec<_>>()
    );
    // A pointer to a raw word has the int kind.
    assert_eq!(non_void_input_kinds(puts[0].graph()), ["Int", "Int"]);
    let use_put = program
        .functions
        .iter()
        .find(|f| f.name == "use_put")
        .expect("use_put graph");
    assert!(
        graph_calls_spec_leaf(use_put.graph(), "put__s"),
        "use_put must bind put__spec_, ops {:?}",
        op_kinds(use_put.graph())
    );
}

/// A monomorphic caller of by-value type-only `id<T>(T) -> T` still
/// gets `id__s`. `FunctionDesc.cachedgraph` / `default_specialize`
/// copy every concrete instantiation from any caller.
#[test]
fn monomorphic_caller_specializes_by_value_type_only_generic() {
    let llbc = Llbc::from_slice(put_fixture_llbc().as_bytes()).expect("parse put fixture");
    let program = build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
        &[llbc],
        HostStaticAddrs::default(),
        &["fixture"],
        &["use_id"],
    )
    .expect("lower use_id");
    let ids: Vec<_> = program
        .functions
        .iter()
        .filter(|f| f.name.contains("id__s"))
        .collect();
    assert_eq!(
        ids.len(),
        1,
        "expected one specialized id, got {:?}",
        program
            .functions
            .iter()
            .map(|f| f.name.as_str())
            .collect::<Vec<_>>()
    );
    let use_id = program
        .functions
        .iter()
        .find(|f| f.name == "use_id")
        .expect("use_id graph");
    assert!(
        graph_calls_spec_leaf(use_id.graph(), "id__s"),
        "use_id must bind id__spec_, ops {:?}",
        op_kinds(use_id.graph())
    );
}

/// `dict_entries_value_set_at` is monomorphic (`ObjectDictStorage`) and
/// calls type-only `set_slot_value<K,V,S>`. The spec copy writes the
/// entry's `value` in place, as `entry.value = value` does in
/// `rordereddict.py` `_ll_dict_setitem_lookup_done`: one
/// `setinteriorfield` (`rptr.py` `InteriorPtrRepr.rtype_setattr`,
/// `jtransform.py` `rewrite_op_setinteriorfield`). An entry reference
/// returned by a call is a raw address, not the `{ptr, index}` pair of
/// `InteriorPtrRepr`, so the entry address is formed inside this body:
/// the graph calls neither `entry_at_mut` nor `entries_item_ptr`. The
/// barrier comes before the store.
fn check_dict_entries_value_set_at_writes_the_entry_value_in_place(program: &SemanticProgram) {
    let setter = program
        .functions
        .iter()
        .find(|f| f.name == "dict_entries_value_set_at")
        .expect("dict_entries_value_set_at graph");
    assert!(
        graph_calls_spec_leaf(setter.graph(), "set_slot_value__spec_"),
        "dict_entries_value_set_at must bind set_slot_value__spec_, ops {:?}",
        op_kinds(setter.graph())
    );
    assert!(
        !graph_calls_leaf(setter.graph(), "set_slot_value"),
        "dict_entries_value_set_at must not bind unspecialized set_slot_value, ops {:?}",
        op_kinds(setter.graph())
    );

    let setters: Vec<_> = program
        .functions
        .iter()
        .filter(|f| f.name.contains("set_slot_value__spec_"))
        .collect();
    assert!(
        !setters.is_empty(),
        "expected set_slot_value__spec_ graphs, got {:?}",
        program
            .functions
            .iter()
            .map(|f| f.name.as_str())
            .collect::<Vec<_>>()
    );
    for spec in &setters {
        assert!(
            spec.graph().blocks.iter().flat_map(|b| &b.operations).any(
                |op| matches!(&op.kind, OpKind::InteriorFieldWrite { field, .. }
                if field.name == "value"),
            ),
            "{} must setinteriorfield value, ops {:?}",
            spec.name,
            op_kinds(spec.graph())
        );
        assert!(
            spec.graph()
                .blocks
                .iter()
                .flat_map(|b| &b.operations)
                .all(|op| !matches!(&op.kind, OpKind::FieldWrite { field, .. }
                if field.name == "value"),),
            "{} must not setfield the item address, ops {:?}",
            spec.name,
            op_kinds(spec.graph())
        );
        assert!(
            graph_calls_leaf(spec.graph(), "barrier_entries")
                || graph_calls_spec_leaf(spec.graph(), "barrier_entries__spec_"),
            "{} must keep barrier_entries, ops {:?}",
            spec.name,
            op_kinds(spec.graph())
        );
        assert!(
            !graph_calls_leaf(spec.graph(), "entry_at_mut")
                && !graph_calls_spec_leaf(spec.graph(), "entry_at_mut__spec_"),
            "{} must not call entry_at_mut, ops {:?}",
            spec.name,
            op_kinds(spec.graph())
        );
        assert!(
            !graph_calls_leaf(spec.graph(), "entries_item_ptr")
                && !graph_calls_spec_leaf(spec.graph(), "entries_item_ptr__spec_"),
            "{} must not call entries_item_ptr, ops {:?}",
            spec.name,
            op_kinds(spec.graph())
        );
    }
}

/// `w_set` storage is `RDict<ObjectKey, ()>`. Its `entries_item_ptr`
/// spec is `InteriorPtrRepr` (`rptr.py`): malloc of
/// `GcStruct('Interior', ptr, index)` at index 0, not `cast_int_to_ptr`
/// of the items address (`jtransform.py` `rewrite_op_direct_ptradd` is
/// raw-only). A leftover `__cast_instance_intrinsic` onto unsuffixed
/// `GcEntries` then getattr `items` is the annotator skip (`Array` has
/// no named `items`).
fn check_objectkey_unit_entries_item_ptr_is_interior_ptr(program: &SemanticProgram) {
    let names: Vec<_> = program.functions.iter().map(|f| f.name.as_str()).collect();
    let unit_ptrs: Vec<_> = program
        .functions
        .iter()
        .filter(|f| f.name.contains("entries_item_ptr__spec_ObjectKey____"))
        .collect();
    assert!(
        !unit_ptrs.is_empty(),
        "expected ObjectKey+() entries_item_ptr spec, got {names:?}"
    );
    for spec in &unit_ptrs {
        assert!(
            spec.graph()
                .blocks
                .iter()
                .flat_map(|b| &b.operations)
                .any(|op| matches!(&op.kind, OpKind::New { owner, .. } if owner == "Interior"),),
            "{} must malloc Interior(array, 0), ops {:?}",
            spec.name,
            op_kinds(spec.graph())
        );
        let return_ty = spec.graph().block(spec.graph().returnblock).inputargs[0]
            .concretetype()
            .expect("Interior return TYPE");
        for op in spec
            .graph()
            .blocks
            .iter()
            .flat_map(|block| &block.operations)
        {
            let OpKind::Call { target, args, .. } = &op.kind else {
                continue;
            };
            if !target
                .path_segments()
                .is_some_and(|segments| segments.last().copied() == Some("cast_int_to_ptr"))
            {
                continue;
            }
            assert!(
                matches!(args.get(1), Some(majit_translate::model::LinkArg::Const(c))
                    if c.value == majit_translate::flowspace::model::ConstValue::Int(0)),
                "{} may cast nullptr, never an item address: {op:?}",
                spec.name
            );
            assert_eq!(
                op.result.as_ref().and_then(|v| v.concretetype()),
                Some(return_ty.clone()),
                "{} null and non-null returns have the same Interior TYPE",
                spec.name
            );
        }
        let has_items_field =
            spec.graph().blocks.iter().flat_map(|b| &b.operations).any(
                |op| matches!(&op.kind, OpKind::FieldRead { field, .. } if field.name == "items"),
            );
        assert!(
            !has_items_field,
            "{} must not getattr items, ops {:?}",
            spec.name,
            op_kinds(spec.graph())
        );
    }
}

/// Identity-key `get_slot` must not recast the inlined `DICTENTRY` onto
/// `Entry<ObjectKey, …>`. That ClassDef leaking into another-K spec is
/// `mergeinputargs` UnionError (`lltype.py` `Struct` is not a class).
fn check_identitykey_get_slot_does_not_cast_objectkey_entry(program: &SemanticProgram) {
    use majit_translate::model::cast_instance_root;

    let names: Vec<_> = program.functions.iter().map(|f| f.name.as_str()).collect();
    let slots: Vec<_> = program
        .functions
        .iter()
        .filter(|f| f.name.contains("get_slot__spec_IdentityKey"))
        .collect();
    assert!(
        !slots.is_empty(),
        "expected IdentityKey get_slot spec, got {names:?}"
    );
    for spec in &slots {
        let objectkey_casts: Vec<_> = spec
            .graph()
            .blocks
            .iter()
            .flat_map(|b| &b.operations)
            .filter_map(|op| {
                let root = cast_instance_root(&op.kind)?;
                root.contains("Entry<ObjectKey").then(|| root.to_string())
            })
            .collect();
        assert!(
            objectkey_casts.is_empty(),
            "{} must not recast onto ObjectKey Entry, casts {objectkey_casts:?}, ops {:?}",
            spec.name,
            op_kinds(spec.graph())
        );
        assert!(
            !graph_calls_leaf(spec.graph(), "entries_item_ptr"),
            "{} must not bind unspecialized entries_item_ptr, ops {:?}",
            spec.name,
            op_kinds(spec.graph())
        );
        assert!(
            !graph_calls_spec_leaf(spec.graph(), "entries_item_ptr__spec_ObjectKey"),
            "{} must not bind ObjectKey entries_item_ptr, ops {:?}",
            spec.name,
            op_kinds(spec.graph())
        );
    }
}

/// `ll_dict_copy` returns a new `DICT` whose `entries` is null or the copied
/// array. Both name the `DICTENTRYARRAY` of this key and value
/// (`get_ll_dict`), so the construction must not recast either onto the
/// entry template without its arguments.
#[test]
fn clone_rooted_names_the_instantiated_entry_array() {
    use majit_translate::model::cast_instance_root;

    let llbc = load_llbc(OBJECT_LLBC);
    let program = build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
        std::slice::from_ref(llbc),
        HostStaticAddrs::default(),
        &["dictmultiobject", "rordereddict", "rordereddict_entries"],
        &["w_dict_copy_object_strategy"],
    )
    .expect("lower w_dict_copy_object_strategy");

    let specs: Vec<_> = program
        .functions
        .iter()
        .filter(|f| f.name.contains("clone_rooted__spec_ObjectKey"))
        .collect();
    assert!(
        !specs.is_empty(),
        "expected ObjectKey clone_rooted spec, got {:?}",
        program
            .functions
            .iter()
            .map(|f| f.name.as_str())
            .collect::<Vec<_>>()
    );
    for spec in &specs {
        let template_casts: Vec<_> = spec
            .graph()
            .blocks
            .iter()
            .flat_map(|b| &b.operations)
            .filter_map(|op| {
                let root = cast_instance_root(&op.kind)?;
                let (_, tail) = root.split_once("rordereddict_entries::Entry")?;
                (!tail.starts_with('<')).then(|| root.to_string())
            })
            .collect();
        assert!(
            template_casts.is_empty(),
            "{} recasts onto the entry template, casts {template_casts:?}, ops {:?}",
            spec.name,
            op_kinds(spec.graph())
        );
    }
}

/// `rordereddict.py` `_ll_dict_setitem_lookup_done` binds
/// `entry = d.entries[i]` as InteriorPtr of `DICTENTRY` (`lltype.py`
/// `Struct` in `GcArray`). A classdef recast onto `Entry<K, V>` is
/// `mergeinputargs` UnionError of two monomorph ClassDefs.
/// IdentityKey `get_slot` and `entries_item_ptr` (via `entry_valid` /
/// `entry_ptr`) must not recast the ITEM.
fn check_identitykey_get_slot_does_not_recast_monomorph_entry(program: &SemanticProgram) {
    use majit_translate::model::cast_instance_root;

    let names: Vec<_> = program.functions.iter().map(|f| f.name.as_str()).collect();
    assert!(
        names
            .iter()
            .any(|name| name.contains("get_slot__spec_IdentityKey")),
        "nth_key calls get_slot, so the IdentityKey spec is built, got {names:?}"
    );
    let specs: Vec<_> = program
        .functions
        .iter()
        .filter(|f| {
            f.name.contains("get_slot__spec_IdentityKey")
                || f.name.contains("entries_item_ptr__spec_IdentityKey")
        })
        .collect();
    assert!(
        specs
            .iter()
            .any(|f| f.name.contains("entries_item_ptr__spec_IdentityKey")),
        "expected IdentityKey entries_item_ptr spec, got {names:?}"
    );
    for spec in &specs {
        let entry_casts: Vec<_> = spec
            .graph()
            .blocks
            .iter()
            .flat_map(|b| &b.operations)
            .filter_map(|op| {
                let root = cast_instance_root(&op.kind)?;
                (root.contains("Entry<") || root.ends_with("::Entry") || root == "Entry")
                    .then(|| root.to_string())
            })
            .collect();
        assert!(
            entry_casts.is_empty(),
            "{} must not recast onto the Entry monomorph, recasts {entry_casts:?}, return_class_root {:?}, ops {:?}",
            spec.name,
            spec.return_class_root,
            op_kinds(spec.graph())
        );
        if spec.name.contains("entries_item_ptr__spec_IdentityKey") {
            use majit_translate::translator::rtyper::lltypesystem::lltype::{
                LowLevelType, PtrTarget,
            };
            assert!(
                spec.return_class_root.is_none(),
                "{} Interior uses its parent ARRAY, not an ITEM class key",
                spec.name
            );
            let ret = &spec.graph().block(spec.graph().returnblock).inputargs[0];
            assert_eq!(FunctionGraph::concretetype_of(ret), ConcreteType::GcRef);
            assert!(
                matches!(ret.concretetype(), Some(LowLevelType::Ptr(ptr))
                if matches!(&ptr.TO, PtrTarget::Struct(st)
                    if st._hints.get("interior_ptr_type") == Some(&majit_translate::flowspace::model::ConstValue::Bool(true)))),
                "{} must retain InteriorPtrRepr.lowleveltype",
                spec.name
            );
        }
    }
}

/// `ll_dict_lookup` / `_ll_write_indexes` access the mutable GcArray behind
/// `d.indexes`. They must keep GC array operations rather than escaping to
/// raw pointer arithmetic or treating the shared integer storage as immutable.
#[test]
fn dict_indexes_keep_mutable_gc_array_reads_and_writes() {
    let llbc = load_llbc(OBJECT_LLBC);
    let graph = lower_function(llbc, "index_at").expect("lower index_at");
    assert!(
        graph
            .blocks
            .iter()
            .flat_map(|block| &block.operations)
            .any(|op| matches!(
                op.kind,
                OpKind::ArrayRead {
                    item_ty: ValueType::Int,
                    nolength: false,
                    pure: false,
                    ..
                }
            )),
        "dict index reads must use mutable GC array items, ops {:?}",
        op_kinds(&graph)
    );
    let graph = lower_function(llbc, "set_index_at").expect("lower set_index_at");
    assert!(
        graph
            .blocks
            .iter()
            .flat_map(|block| &block.operations)
            .any(|op| matches!(
                op.kind,
                OpKind::ArrayWrite {
                    item_ty: ValueType::Int,
                    nolength: false,
                    ..
                }
            )),
        "dict index writes must use GC array items, ops {:?}",
        op_kinds(&graph)
    );
}

/// `set_mustfree_flag` is `data.sub(1).write(flag)` on `*mut u8`. The
/// caller intercepts `sub` as `direct_ptradd`; a type-only spec copy of
/// `offset<u8>` / `sub<u8>` from this non-spec caller is not minted
/// (`rffi.py` `ptradd` is the primitive).
#[test]
fn set_mustfree_flag_does_not_specialize_ptradd_helpers() {
    let llbc = load_llbc(MODULE_LLBC);
    let graph = lower_function(llbc, "set_mustfree_flag").expect("lower set_mustfree_flag");
    assert!(
        !graph_calls_core_ptr_arith_spec(&graph),
        "set_mustfree_flag must not bind add/sub/offset spec copies, ops {:?}",
        op_kinds(&graph)
    );
}

/// `object_array::ll_arraymove_int_items_block` uses `base.add(source_start)`
/// as a raw pointer for `ptr::copy`. `typed_items_block_items_base` stays the
/// GcArray header; `direct_ptradd` then `rffi.cast`s that Instance onto
/// `CArrayPtr` so `ann_direct_ptradd` sees `SomePtr`.
#[test]
fn ll_arraymove_int_items_block_ptradd_rffi_casts_base() {
    let llbc = load_llbc(OBJECT_LLBC);
    let graph = lower_function(llbc, "object_array::ll_arraymove_int_items_block")
        .expect("lower ll_arraymove_int_items_block");
    assert!(
        graph_calls_leaf(&graph, "direct_ptradd"),
        "ll_arraymove_int_items_block must emit direct_ptradd of the items pointer, ops {:?}",
        op_kinds(&graph)
    );
    assert!(
        graph_calls_leaf(&graph, "cast_int_to_ptr"),
        "ll_arraymove_int_items_block's direct_ptradd operand must be rffi.cast SomePtr, ops {:?}",
        op_kinds(&graph)
    );
}

/// A spec copy calls `pyre_object::lltype::malloc_typed`. The call stays
/// on the bare path: `HOST_ENV` already owns that builtin, so no
/// `malloc_typed__s` graph is built.
#[test]
fn spec_copy_keeps_bare_lltype_malloc_typed() {
    let llbc =
        Llbc::from_slice(malloc_typed_fixture_llbc().as_bytes()).expect("parse malloc fixture");
    let program = build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
        &[llbc],
        HostStaticAddrs::default(),
        &["fixture"],
        &["use_wrap"],
    )
    .expect("lower use_wrap");
    let wraps: Vec<_> = program
        .functions
        .iter()
        .filter(|f| f.name.contains("wrap__s"))
        .collect();
    assert_eq!(
        wraps.len(),
        1,
        "expected one specialized wrap, got {:?}",
        program
            .functions
            .iter()
            .map(|f| f.name.as_str())
            .collect::<Vec<_>>()
    );
    assert!(
        graph_calls_bare_malloc_typed(wraps[0].graph()),
        "{} dropped the bare malloc_typed call, ops {:?}",
        wraps[0].name,
        op_kinds(wraps[0].graph())
    );
    assert!(
        program
            .functions
            .iter()
            .all(|f| !f.name.contains("malloc_typed__s")),
        "host builtin was copied: {:?}",
        program
            .functions
            .iter()
            .map(|f| f.name.as_str())
            .filter(|name| name.contains("malloc"))
            .collect::<Vec<_>>()
    );
}

/// `probe_i64_store` / `probe_i64_lookup` are `unroll_safe` and only reached
/// from a `BuildHasher` spec copy. `look_inside_graph` declines a loopy copy
/// that dropped `_jit_unroll_safe_`, and the call then residualizes at a
/// symbolic fnaddr.
fn check_int_dict_lookup_orig_is_unroll_safe(program: &SemanticProgram) {
    let lookups: Vec<_> = program
        .functions
        .iter()
        .filter(|f| f.name.contains("ll_dict_lookup_orig"))
        .collect();
    assert!(!lookups.is_empty(), "no ll_dict_lookup_orig graph");
    for lookup in lookups {
        assert!(
            lookup.hints.iter().any(|hint| hint == "unroll_safe"),
            "{} hints {:?}",
            lookup.name,
            lookup.hints
        );
    }
}

/// The int-strategy getitem body calls `ll_dict_hash_of` and
/// `ll_dict_lookup` (or the look_inside_iff trampoline). `fnkeyhash`
/// for `IntDictStrategy` is `ll_hash_int` (`rint.py`); the trampoline
/// is `OS_DICT_LOOKUP`.
fn check_int_strategy_getitem_calls_hash_of_and_lookup(program: &SemanticProgram) {
    let llbc = load_llbc(OBJECT_LLBC);
    let harvested = harvest_hints_from_llbcs(std::slice::from_ref(llbc));
    let trampoline_rows: Vec<_> = harvested
        .iter()
        .filter(|(path, _)| {
            path.contains("ll_dict_lookup_trampoline") && !path.contains("oopspec_")
        })
        .map(|(path, hints)| format!("{path} -> {hints:?}"))
        .collect();
    assert!(
        trampoline_rows.iter().any(|row| {
            row.contains("oopspec:ordereddict.lookup(d, key, hash, flag)")
                && row.contains("oopspec_argnames:d,key,hash,flag")
        }),
        "trampoline harvest missing ordereddict.lookup argnames: {trampoline_rows:?}"
    );

    let mut calls = Vec::new();
    for f in &program.functions {
        if !(f.name.contains("w_dict_lookup_int_strategy")
            || f.name.contains("getitem")
            || f.name.contains("ll_dict_lookup"))
        {
            continue;
        }
        for op in f.graph().blocks.iter().flat_map(|b| &b.operations) {
            let OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                args,
                ..
            } = &op.kind
            else {
                continue;
            };
            let leaf = segments.last().map(String::as_str).unwrap_or("");
            if leaf.contains("hash_of")
                || leaf.contains("ll_dict_lookup")
                || leaf.contains("getitem")
            {
                calls.push(format!(
                    "{} -> {} argc={}",
                    f.name,
                    segments.join("::"),
                    args.len()
                ));
            }
        }
    }
    assert!(
        calls
            .iter()
            .any(|c| c.contains("ll_dict_hash_of") || c.contains("hash_of")),
        "int strategy getitem never calls hash_of/ll_dict_hash_of: {calls:?}"
    );
    assert!(
        calls
            .iter()
            .any(|c| c.contains("ll_dict_lookup") || c.contains("ll_dict_lookup_trampoline")),
        "int strategy getitem never calls ll_dict_lookup: {calls:?}"
    );
}

fn call_target_debug(op: &SpaceOperation) -> Option<String> {
    match &op.kind {
        OpKind::Call { target, args, .. } => Some(format!("{target:?} argc={}", args.len())),
        _ => None,
    }
}

/// `w_dict_lookup_checked` must Regular-call `w_dict_lookup_int_strategy`,
/// and that callee must be looked inside so the trampoline residual is
/// `OS_DICT_LOOKUP` (`rordereddict.py` `ll_dict_lookup`).
fn check_lookup_int_strategy_is_looked_inside_from_checked(program: &SemanticProgram) {
    let mut cc = CallControl::new();
    cc.set_struct_fields(program.struct_fields.clone());
    let mut checked_path = None;
    let mut lookup_path = None;
    let mut lookup_graph = None;
    for func in &program.functions {
        let graph = std::rc::Rc::new(func.graph().clone());
        let mut paths = Vec::new();
        if !func.call_segments.is_empty() {
            paths.push(CallPath::from_segments(func.call_segments.iter().cloned()));
        }
        if !func.harvest_segments.is_empty() {
            paths.push(CallPath::from_segments(
                func.harvest_segments.iter().cloned(),
            ));
        }
        if let Some(owner) = func.self_ty_root.as_deref() {
            paths.push(CallPath::for_impl_method(owner, &func.name));
        }
        if paths.is_empty() {
            paths.push(CallPath::from_segments([func.name.clone()]));
        }
        if func.name.contains("w_dict_lookup_checked") && checked_path.is_none() {
            checked_path = Some(paths[0].clone());
        }
        if func.name.contains("w_dict_lookup_int_strategy") && lookup_path.is_none() {
            lookup_path = Some(paths[0].clone());
            lookup_graph = Some(std::rc::Rc::clone(&graph));
        }
        for path in paths {
            cc.register_function_graph(path, std::rc::Rc::clone(&graph));
        }
    }
    let checked_path = checked_path.expect("w_dict_lookup_checked path");
    let lookup_path = lookup_path.expect("w_dict_lookup_int_strategy path");
    let lookup = lookup_graph.expect("w_dict_lookup_int_strategy graph");

    let checked_func = program
        .functions
        .iter()
        .find(|f| f.name.contains("w_dict_lookup_checked"))
        .expect("checked func");
    let lookup_calls: Vec<String> = checked_func
        .graph()
        .blocks
        .iter()
        .flat_map(|b| &b.operations)
        .filter_map(call_target_debug)
        .filter(|s| s.contains("lookup_int_strategy") || s.contains("get_value"))
        .collect();

    let mut policy = DefaultJitPolicy::new();
    policy.state_mut().supports_floats = true;
    policy.state_mut().supports_longlong = true;
    policy.state_mut().supports_singlefloats = true;
    cc.find_helper_graphs(&mut policy, std::slice::from_ref(&checked_path));

    let lookup_call_op = checked_func
        .graph()
        .blocks
        .iter()
        .flat_map(|b| &b.operations)
        .find(|op| call_target_debug(op).is_some_and(|s| s.contains("w_dict_lookup_int_strategy")));
    let kind = lookup_call_op.map(|op| cc.guess_call_kind(op));
    let candidate = cc.is_candidate(&lookup_path);
    let look = {
        let mut p = DefaultJitPolicy::new();
        p.state_mut().supports_floats = true;
        p.state_mut().supports_longlong = true;
        p.state_mut().supports_singlefloats = true;
        p.look_inside_graph(&lookup)
    };
    let unsupported = contains_unsupported_variable_type(&lookup, true, true, true);

    assert!(
        lookup_call_op.is_some(),
        "checked does not call lookup_int_strategy\n{lookup_calls:?}"
    );
    assert!(
        look,
        "lookup_int_strategy declined look_inside={look} unsupported={unsupported}"
    );
    assert!(
        candidate,
        "lookup_int_strategy is not a BFS candidate under {lookup_path:?}"
    );
    assert_eq!(
        kind,
        Some(CallKind::Regular),
        "checked must Regular-call lookup_int_strategy so OS_DICT_LOOKUP can record"
    );
}

/// `get_ll_dict` `keyhash` (`rordereddict.py`): int keys are
/// `ll_hash_int` (`rint.py` `intmask`), `RDictKeyHash<i64> for IntKeyHash`.
/// Other keys look inside `ll_dict_hash_of` so `Hash::hash` /
/// `Hasher::finish` / `BuildHasher::build_hasher` run from their bodies.
///
/// It has its own program: a lookup by an `i64` key does call
/// `ll_dict_hash_of` (`RDict::hash_of`), so the functions of
/// [`dict_program_graphs`] hold that instantiation.
#[test]
fn rdict_hash_of_is_looked_inside() {
    let llbc = load_llbc(OBJECT_LLBC);
    let program = build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
        std::slice::from_ref(llbc),
        HostStaticAddrs::default(),
        &["dictmultiobject", "rordereddict"],
        &[
            "w_dict_store_int_strategy",
            "w_dict_store_object_strategy",
            "w_dict_store_bytes_strategy",
            "ll_dict_setitem_lookup_done_orig",
            "ll_dict_hash_of",
        ],
    )
    .expect("lower dict-strategy store");
    let hashes: Vec<_> = program
        .functions
        .iter()
        .filter(|f| f.name.contains("ll_dict_hash_of"))
        .collect();
    assert!(
        !hashes.is_empty(),
        "no ll_dict_hash_of graph, names {:?}",
        program
            .functions
            .iter()
            .map(|f| f.name.as_str())
            .filter(|n| n.contains("hash_of") || n.contains("ll_dict_hash_of"))
            .collect::<Vec<_>>()
    );
    for f in &hashes {
        assert!(
            !f.hints.iter().any(|h| h == "dont_look_inside"),
            "{} must be looked inside (fnkeyhash / ll_hash_int); hints {:?}",
            f.name,
            f.hints
        );
    }
    assert!(
        hashes
            .iter()
            .all(|f| !f.name.contains("ll_dict_hash_of__spec_i64")),
        "i64 keys use RDictKeyHash::keyhash / ll_hash_int, not ll_dict_hash_of; names {:?}",
        hashes.iter().map(|f| f.name.as_str()).collect::<Vec<_>>()
    );
    let spec = hashes
        .iter()
        .find(|f| f.name.contains("ll_dict_hash_of__spec_BytesKey"))
        .unwrap_or_else(|| {
            panic!(
                "no BytesKey ll_dict_hash_of spec, names {:?}",
                hashes.iter().map(|f| f.name.as_str()).collect::<Vec<_>>()
            )
        });
    let calls: Vec<Vec<String>> = spec
        .graph()
        .blocks
        .iter()
        .flat_map(|b| &b.operations)
        .filter_map(|op| match &op.kind {
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } => Some(segments.clone()),
            _ => None,
        })
        .collect();
    let leaf = |s: &[String]| s.last().cloned().unwrap_or_default();
    assert!(
        calls.iter().any(|s| leaf(s).contains("hash__spec_")),
        "BytesKey Hash::hash is a specialized body, not a residual trait method; calls={calls:?}"
    );
    let hash_spec_leaf = calls
        .iter()
        .find(|s| leaf(s).contains("hash__spec_"))
        .map(|s| leaf(s))
        .expect("specialized Hash::hash leaf");
    let hash_body = program
        .functions
        .iter()
        .find(|f| f.name.contains(&hash_spec_leaf))
        .unwrap_or_else(|| {
            panic!(
                "no graph for {hash_spec_leaf}, names {:?}",
                program
                    .functions
                    .iter()
                    .map(|f| f.name.as_str())
                    .filter(|n| n.contains("hash"))
                    .collect::<Vec<_>>()
            )
        });
    let hash_calls: Vec<Vec<String>> = hash_body
        .graph()
        .blocks
        .iter()
        .flat_map(|b| &b.operations)
        .filter_map(|op| match &op.kind {
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } => Some(segments.clone()),
            _ => None,
        })
        .collect();
    assert!(
        hash_calls.iter().any(|s| leaf(s).starts_with("write")),
        "BytesKey Hash::hash writes hasher bytes (`core::hash`); hash_calls={hash_calls:?}"
    );
    assert!(
        calls.iter().any(|s| {
            let l = leaf(s);
            l == "finish" || l.starts_with("finish__")
        }),
        "BytesKey fnkeyhash must Call Hasher::finish so the hasher body runs; calls={calls:?}"
    );
    assert!(
        calls.iter().any(|s| {
            let l = leaf(s);
            l == "default" || l.contains("default") || l == "build_hasher"
        }),
        "BytesKey fnkeyhash must run Default / build_hasher; calls={calls:?}"
    );
    assert!(
        !calls.iter().any(|s| s.as_slice() == ["Hash", "hash"]),
        "BytesKey Hash::hash must not residualize the trait method; calls={calls:?}"
    );
}

/// `ll_dict_getitem` hashes a borrowed key: `<&K as Hash>::hash` runs
/// `K::hash`, so each typed table's `ll_dict_hash_of` has a graph.
#[test]
fn borrowed_key_hash_runs_the_key_hash() {
    let llbc = Llbc::load(OBJECT_LLBC).expect("load pyre-object.ullbc");
    let program = build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
        std::slice::from_ref(&llbc),
        HostStaticAddrs::default(),
        &["dictmultiobject", "rordereddict", "lowlevel_string"],
        &[
            "w_dict_lookup_unicode_strategy",
            "w_dict_lookup_bytes_strategy",
            "getitem",
            "hash_of",
            "ll_dict_hash_of",
            "hash",
        ],
    )
    .expect("lower borrowed-key Hash::hash");
    let leaf = |s: &[String]| s.last().cloned().unwrap_or_default();
    let calls = |name: &str, callee: &str| -> Vec<String> {
        program
            .functions
            .iter()
            .filter(|f| {
                f.name
                    .rsplit("::")
                    .next()
                    .unwrap_or(&f.name)
                    .starts_with(name)
            })
            .flat_map(|f| &f.graph().blocks)
            .flat_map(|b| &b.operations)
            .filter_map(|op| match &op.kind {
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                } => Some(leaf(segments)),
                _ => None,
            })
            .filter(|l| l.starts_with(callee))
            .collect()
    };
    for key in ["UnicodeKey", "BytesKey"] {
        let getitem = format!("getitem__spec_{key}_");
        let hash_of = calls(&getitem, "hash_of__spec_");
        assert_eq!(
            hash_of.len(),
            1,
            "{getitem} hashes its key once: {hash_of:?}"
        );
        let ll_hash_of = calls(&hash_of[0], "ll_dict_hash_of__spec_");
        assert_eq!(ll_hash_of.len(), 1, "{} -> {ll_hash_of:?}", hash_of[0]);
        let hash = calls(&ll_hash_of[0], "hash__spec_");
        assert_eq!(
            hash.len(),
            1,
            "{} must Call {key}'s own hash body, got {hash:?}",
            ll_hash_of[0]
        );
    }
}

/// `_hash_string` reads `s[0]` of the bytes it is passed, so the digest of a
/// name has a graph down to its byte reads.
#[test]
fn string_digest_reads_its_first_byte() {
    let llbc = Llbc::load(OBJECT_LLBC).expect("load pyre-object.ullbc");
    let program = build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
        std::slice::from_ref(&llbc),
        HostStaticAddrs::default(),
        &["lowlevel_string"],
        &["hash_string_bytes"],
    )
    .expect("lower hash_string_bytes");
    let digest = program
        .functions
        .iter()
        .find(|f| f.name.ends_with("hash_string_bytes"))
        .expect("hash_string_bytes has a graph");
    let ops: Vec<&OpKind> = digest
        .graph()
        .blocks
        .iter()
        .flat_map(|b| &b.operations)
        .map(|op| &op.kind)
        .collect();
    let byte_reads = ops
        .iter()
        .filter(|op| matches!(op, OpKind::RawLoad { itemsize: 1, .. }))
        .count();
    assert_eq!(byte_reads, 2, "`s[0]` and the loop's `s[i]`: {ops:?}");
    for op in ops {
        assert!(!matches!(op, OpKind::ArrayRead { .. }), "{op:?}");
        if let OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            ..
        } = op
        {
            // The window is `{data, len}`: its length is not read off `data`.
            let leaf = segments.last().map(String::as_str);
            assert!(!matches!(leaf, Some("first" | "__len")), "{op:?}");
        }
    }
}

/// IntegerRepr `Hash::hash` (`rint.py` `ll_hash_int`): `&mut H` is the
/// hasher word in and the hasher word out. Integer keys lower to the
/// hasher's `write_*` (`core::hash`); identity is what that body does.
fn check_integer_repr_hash_hash_is_int_inout(program: &SemanticProgram) {
    let start_inputs = |f: &majit_translate::SemanticFunction| -> Vec<ValueType> {
        let graph = f.graph();
        graph
            .block(graph.startblock)
            .operations
            .iter()
            .filter_map(|op| match &op.kind {
                OpKind::Input { ty, .. } => Some(ty.clone()),
                _ => None,
            })
            .collect()
    };
    let call_segments = |f: &majit_translate::SemanticFunction| -> Vec<Vec<String>> {
        f.graph()
            .blocks
            .iter()
            .flat_map(|b| &b.operations)
            .filter_map(|op| match &op.kind {
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                } => Some(segments.clone()),
                _ => None,
            })
            .collect()
    };
    let hash_leaf = |name: &str| {
        let leaf = name.rsplit("::").next().unwrap_or(name);
        leaf.starts_with("hash__spec_")
            || leaf.starts_with("write_i")
            || leaf.starts_with("write_u")
    };
    let hashes: Vec<_> = program
        .functions
        .iter()
        .filter(|f| {
            hash_leaf(&f.name) && f.graph().return_type.as_deref() != Some("()") && {
                let inputs = start_inputs(f);
                inputs.len() >= 2
                    && inputs
                        .iter()
                        .any(|ty| matches!(ty, ValueType::Int | ValueType::Unsigned))
            }
        })
        .collect();
    assert!(
        !hashes.is_empty(),
        "no IntegerRepr Hash::hash / write_* in-out (hasher Input Int); graphs {:?}",
        program
            .functions
            .iter()
            .filter(|f| {
                let leaf = f.name.rsplit("::").next().unwrap_or(&f.name);
                leaf.contains("hash") || leaf.contains("write_i") || leaf.contains("write_u")
            })
            .map(|f| (f.name.as_str(), start_inputs(f), call_segments(f)))
            .collect::<Vec<_>>()
    );
    for f in &hashes {
        let calls = call_segments(f);
        assert_ne!(
            f.graph().return_type.as_deref(),
            Some("()"),
            "{} stamped void; IntegerRepr Hash::hash returns the hasher word",
            f.name
        );
        let graph = f.graph();
        let ret = graph.block(graph.returnblock);
        let kind = ret.inputargs.first().map(FunctionGraph::concretetype_of);
        assert_eq!(
            kind,
            Some(ConcreteType::Signed),
            "{} CFG return is {kind:?}, expected Int hasher word; calls={calls:?}",
            f.name
        );
        // `write_i64` rebinds the hasher formal to the written word
        // (`rint.py` `ll_hash_int`). The block that Calls it must
        // forward that result, not the hasher Input
        // (`PtrRepr.rtype_setattr`).
        let hasher_input = graph
            .block(graph.startblock)
            .operations
            .iter()
            .filter_map(|op| match &op.kind {
                OpKind::Input { .. } => op.result.clone(),
                _ => None,
            })
            .last();
        for block in &graph.blocks {
            let write_results: Vec<_> = block
                .operations
                .iter()
                .filter_map(|op| match &op.kind {
                    OpKind::Call {
                        target: CallTarget::FunctionPath { segments, .. },
                        result_ty: ValueType::Int | ValueType::Unsigned,
                        ..
                    } if segments.last().is_some_and(|leaf| {
                        leaf.starts_with("write_i") || leaf.starts_with("write_u")
                    }) =>
                    {
                        op.result.clone()
                    }
                    _ => None,
                })
                .collect();
            if write_results.is_empty() {
                continue;
            }
            for link in &block.exits {
                let args: Vec<_> = link
                    .args
                    .iter()
                    .filter_map(|arg| arg.as_variable().cloned())
                    .collect();
                if args.is_empty() {
                    continue;
                }
                assert!(
                    !hasher_input
                        .as_ref()
                        .is_some_and(|h| args.iter().any(|a| a == h)),
                    "{} write_* block still forwards the hasher Input; calls={calls:?}\n{}",
                    f.name,
                    graph.dump()
                );
                assert!(
                    write_results.iter().any(|w| args.iter().any(|a| a == w)),
                    "{} write_* block forwards the Call result; calls={calls:?}\n{}",
                    f.name,
                    graph.dump()
                );
            }
        }
    }
}

/// `IntKeyHasher::write_i64` is `self.0 = value as u64`. `IntegerRepr`
/// has no field (`rint.py` `ll_hash_int`): `(*self).0 = v` rebinds the
/// hasher word. `raw_store` / `setfield` of the Int-bank word would treat
/// the hash value as an address.
fn check_intkeyhasher_write_i64_is_setfield_not_raw_store(program: &SemanticProgram) {
    let writes: Vec<_> = program
        .functions
        .iter()
        .filter(|f| {
            f.name.contains("write_i64")
                || f.call_segments.iter().any(|s| s.contains("write_i64"))
                || f.harvest_segments.iter().any(|s| s.contains("write_i64"))
        })
        .collect();
    assert!(
        !writes.is_empty(),
        "no write_i64 graph, names {:?}",
        program
            .functions
            .iter()
            .map(|f| (f.name.as_str(), f.self_ty_root.as_deref(), &f.call_segments))
            .collect::<Vec<_>>()
    );
    for f in &writes {
        let ops: Vec<_> = f
            .graph()
            .blocks
            .iter()
            .flat_map(|b| &b.operations)
            .collect();
        assert!(
            ops.iter()
                .all(|op| !matches!(op.kind, OpKind::RawStore { .. } | OpKind::FieldWrite { .. })),
            "{} {:?} rebinds the IntegerRepr word, not raw_store/setfield; ops={ops:?}",
            f.name,
            f.call_segments
        );
        let graph = f.graph();
        if graph.return_type.as_deref() == Some("()") {
            continue;
        }
        let kind = graph
            .block(graph.returnblock)
            .inputargs
            .first()
            .map(FunctionGraph::concretetype_of);
        assert_eq!(
            kind,
            Some(ConcreteType::Signed),
            "{} CFG return is {kind:?}, expected Int hasher word",
            f.name
        );
        let inputs: Vec<_> = graph
            .block(graph.startblock)
            .operations
            .iter()
            .filter_map(|op| match &op.kind {
                OpKind::Input { .. } => op.result.clone(),
                _ => None,
            })
            .collect();
        let ret_arg = graph.blocks.iter().find_map(|block| {
            block.exits.iter().find_map(|link| {
                (link.target == graph.returnblock)
                    .then(|| link.args.first().and_then(|arg| arg.as_variable().cloned()))
                    .flatten()
            })
        });
        assert_ne!(
            ret_arg.as_ref(),
            inputs.first(),
            "{} return-link is the hasher Input unrebound\n{}",
            f.name,
            graph.dump()
        );
    }
}

/// `FunctionDesc.cachedgraph` keeps the argument specialization of a
/// Void residual. `GraphAnalyzer.analyze` must see its concrete fields,
/// including the set table's `num_live_items` after an insertion.
fn check_setitem_void_residual_has_a_concrete_graph(program: &SemanticProgram) {
    let residuals: Vec<_> = program
        .functions
        .iter()
        .filter(|f| {
            f.name
                .contains("ll_dict_setitem_lookup_done_trampoline__inst_")
        })
        .collect();
    assert!(
        residuals.iter().any(|f| f.name.contains("i64")),
        "integer-set insertion needs its concrete residual graph: {:?}",
        residuals.iter().map(|f| &f.name).collect::<Vec<_>>()
    );
    assert!(
        residuals
            .iter()
            .all(|f| f.return_type.as_deref() == Some("()"))
    );
    let insertion_bodies: Vec<_> = program
        .functions
        .iter()
        .filter(|f| f.name.contains("ll_dict_setitem_lookup_done_orig") && f.name.contains("i64"))
        .collect();
    // `GcRefOffsets::NEEDS_WRITE_BARRIER` of `S::Key` is the selected impl's
    // literal. Left unresolved it stamps `dont_look_inside`, and the call
    // from `ll_dict_setitem_lookup_done` has no jitcode to enter.
    assert!(
        insertion_bodies
            .iter()
            .all(|f| !f.hints.iter().any(|hint| hint == "dont_look_inside")),
        "the insertion body must stay look-inside: {:?}",
        insertion_bodies
            .iter()
            .map(|f| (&f.name, &f.hints))
            .collect::<Vec<_>>()
    );
    assert!(
        insertion_bodies.iter().any(|f| {
            f.graph().blocks.iter().any(|block| {
                block.operations.iter().any(|op| {
                    matches!(
                        &op.kind,
                        OpKind::FieldWrite { field, .. }
                            if field.name == "num_live_items"
                    )
                })
            })
        }),
        "integer-set insertion must publish the num_live_items setfield for WriteAnalyzer: {}",
        insertion_bodies
            .iter()
            .map(|f| format!("{}\n{}", f.name, f.graph().dump()))
            .collect::<Vec<_>>()
            .join("\n")
    );
}

/// `ll_dict_setitem_lookup_done_orig` for `ObjectKey` must rtype.
///
/// A `GcArray` item pointer is `InteriorPtrRepr` (`rptr.py`). Storing
/// the entry by value reads the nested key through that pointer
/// (`jtransform.py` `rewrite_op_setinteriorfield`). `malloc.py`
/// scalar-replacement must retarget `prefix.rest` onto the stored
/// substructure (`rewrite_op_getsubstruct`) before it drops the
/// aggregate malloc. The Skip arm then clears annotations and runs
/// `legacy_annotator::annotate` then `resolve_types`
/// (`rtyper.py` `setconcretetype`).
fn check_objectkey_setitem_lookup_done_orig_resolves_concretetype(program: &SemanticProgram) {
    use majit_translate::translator::rtyper::legacy_annotator::annotate;
    use majit_translate::translator::rtyper::legacy_resolve::resolve_types;

    // `dict_entries_insert_hashed` is the look-inside caller whose
    // `_orig_` body does `entries.insert(ObjectKey { .. }, value)`.
    // `FunctionDesc.cachedgraph` then builds
    // `ll_dict_setitem_lookup_done_orig__spec_ObjectKey_…`. The
    // display leaf of that copy is `SemanticFunction.name`.
    let graphs: Vec<_> = program
        .functions
        .iter()
        .filter(|f| {
            let name = f.name.as_str();
            name.contains("ll_dict_setitem_lookup_done_orig") && name.contains("ObjectKey")
        })
        .collect();
    assert!(
        !graphs.is_empty(),
        "no ObjectKey orig graph, names {:?}",
        program
            .functions
            .iter()
            .map(|f| f.name.as_str())
            .filter(|name| {
                name.contains("setitem") || name.contains("ObjectKey") || name.contains("insert")
            })
            .collect::<Vec<_>>()
    );
    for f in graphs {
        let graph = f.graph();
        let dotted: Vec<_> = graph
            .blocks
            .iter()
            .flat_map(|block| &block.operations)
            .filter_map(|op| match &op.kind {
                OpKind::FieldRead { field, .. } if field.name.contains('.') => {
                    Some(field.name.clone())
                }
                _ => None,
            })
            .collect();
        assert!(
            dotted.is_empty(),
            "{} still reads a dotted inlined field ({dotted:?}); rewrite_op_getsubstruct",
            f.name
        );
        let interior = graph.blocks.iter().any(|block| {
            block.operations.iter().any(|op| {
                matches!(
                    op.kind,
                    OpKind::InteriorFieldRead { .. } | OpKind::InteriorFieldWrite { .. }
                )
            })
        });
        assert!(
            interior,
            "{} has no getinteriorfield/setinteriorfield",
            f.name
        );
        for var in graph.iter_variables() {
            *var.annotation.borrow_mut() = None;
        }
        annotate(graph);
        resolve_types(graph, &program.raw_alloc_flavor_structs);
    }
}

/// `rgc.py` `copy_struct_item` of a `StrKey` entry has a graph. The body
/// tests `K::GC_REF_OFFSETS.is_empty()`, which borrows the associated slice
/// through `&*s`; only its length is known. Without this graph every caller
/// up to `insert_with_hash` has no annotation.
fn check_copy_struct_item_of_str_key_entry_has_a_graph(program: &SemanticProgram) {
    let copy = program
        .functions
        .iter()
        .find(|f| f.name.contains("copy_struct_item__spec_StrKey_PyObject"))
        .unwrap_or_else(|| {
            panic!(
                "no copy_struct_item graph, names {:?}",
                program
                    .functions
                    .iter()
                    .map(|f| f.name.as_str())
                    .collect::<Vec<_>>()
            )
        });
    let fields: Vec<&str> = copy
        .graph()
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter_map(|op| match &op.kind {
            OpKind::InteriorFieldWrite { field, .. } => Some(field.name.as_str()),
            _ => None,
        })
        .collect();
    for name in ["key", "f_valid", "value", "f_hash"] {
        assert_eq!(
            fields.iter().filter(|field| **field == name).count(),
            1,
            "one interior write of {name}, got {fields:?}"
        );
    }
}

/// Dict get/set jitcode must not still malloc `Interior`.
///
/// `LLTypeMallocRemover` runs before the codewriter. A helper that
/// returns the pointer (`entries_item_ptr`) escapes that graph and is
/// excluded. Every other `ll_dict_lookup` / `ll_dict_setitem` graph
/// drops the word.
fn check_dict_get_set_graphs_drop_interior_malloc(program: &SemanticProgram) {
    let graphs: Vec<_> = program
        .functions
        .iter()
        .filter(|f| {
            let name = f.name.as_str();
            (name.contains("ll_dict_lookup") || name.contains("ll_dict_setitem"))
                && !name.contains("entries_item_ptr")
        })
        .collect();
    assert!(
        !graphs.is_empty(),
        "no dict get/set graph, names {:?}",
        program
            .functions
            .iter()
            .map(|f| f.name.as_str())
            .collect::<Vec<_>>()
    );
    for f in graphs {
        let interior_new = f.graph().blocks.iter().any(|block| {
            block
                .operations
                .iter()
                .any(|op| matches!(&op.kind, OpKind::New { owner, .. } if owner == "Interior"))
        });
        assert!(!interior_new, "{} still mallocs Interior", f.name);
    }
}

/// `BytesKey::as_bytes` is a STR-view no-op (`space.bytes_w`). Receiver
/// and dest share a `Ptr(STR)` repr class, so the graph is identity
/// `ref_return` — no host window, no `__strlen` on an Int-kinded operand.
#[test]
fn byteskey_as_bytes_is_str_identity_not_window_strlen() {
    let llbc = load_llbc(OBJECT_LLBC);
    let path = llbc
        .iter_local_fns()
        .map(|f| f.item_meta.name_path())
        .find(|p| p.contains("dictmultiobject") && p.ends_with("::as_bytes"))
        .expect("BytesKey::as_bytes in pyre-object.ullbc");
    let graph = lower_function(llbc, &path).expect("lower as_bytes");
    let ops = op_kinds(&graph);
    assert!(
        !ops.iter()
            .any(|op| op.contains("__strlen") || op.contains("strlen")),
        "as_bytes must not plant strlen, ops {ops:?}"
    );
    assert!(
        !ops.iter().any(|op| op.contains("ll_slice_len_slot")),
        "as_bytes must not take a window length slot, ops {ops:?}"
    );
    assert!(
        !ops.iter().any(|op| op.contains("bytes_block_chars")),
        "as_bytes must not residual-call bytes_block_chars, ops {ops:?}"
    );
    assert_eq!(
        graph_return_kind(&graph),
        "Ref",
        "as_bytes returns a Ptr(STR) word, ops {ops:?}"
    );
}

/// `fn f(s: &mut S) { replace(&mut s.u, ()) }` where `S.u` is `()`.
/// The borrow aliases a Void field read: no `getfield` of `u`.
#[test]
fn unit_field_borrow_is_void_and_emits_no_getfield() {
    let llbc = Llbc::from_slice(unit_field_fixture_llbc().as_bytes()).expect("parse S fixture");
    let graph = lower_function(&llbc, "f").expect("lower f");
    assert!(
        !graph_reads_field(&graph, "u"),
        "zero-sized field u must not be a getfield, ops {:?}",
        op_kinds(&graph)
    );
    let arg = replace_first_arg(&graph);
    assert_eq!(
        FunctionGraph::concretetype_of(arg),
        ConcreteType::Void,
        "&mut s.u must be Void, ops {:?}",
        op_kinds(&graph)
    );
}

fn graph_reads_field(graph: &FunctionGraph, name: &str) -> bool {
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .any(|op| matches!(&op.kind, OpKind::FieldRead { field, .. } if field.name == name))
}

fn replace_first_arg(graph: &FunctionGraph) -> &majit_translate::flowspace::model::Variable {
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .find_map(|op| match &op.kind {
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                args,
                ..
            } if segments.as_slice() == ["fixture", "put"] && !args.is_empty() => {
                args[0].as_variable()
            }
            _ => None,
        })
        .expect("call fixture::put")
}

fn non_void_input_kinds(graph: &majit_translate::model::FunctionGraph) -> Vec<&'static str> {
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter_map(|op| match &op.kind {
            OpKind::Input { ty, .. } if !matches!(ty, ValueType::Void) => match ty {
                ValueType::Ref(_) | ValueType::Str => Some("Ref"),
                ValueType::Int | ValueType::Unsigned => Some("Int"),
                _ => Some("other"),
            },
            _ => None,
        })
        .collect()
}

fn graph_return_kind(graph: &majit_translate::model::FunctionGraph) -> &'static str {
    let mut saw_int = false;
    let mut saw_ref = false;
    let mut saw = false;
    for block in &graph.blocks {
        for link in &block.exits {
            if link.target != graph.returnblock {
                continue;
            }
            for arg in &link.args {
                saw = true;
                let kind = match arg.as_variable() {
                    Some(var) => returned_kind(graph, var),
                    None => "other",
                };
                match kind {
                    "Int" => saw_int = true,
                    "Ref" => saw_ref = true,
                    "Void" => {}
                    _ => return "mixed",
                }
            }
        }
    }
    if !saw {
        for var in &graph.block(graph.returnblock).inputargs {
            match returned_kind(graph, var) {
                "Int" => saw_int = true,
                "Ref" => saw_ref = true,
                "Void" => {}
                _ => return "mixed",
            }
        }
    }
    if saw_int && !saw_ref {
        "Int"
    } else if saw_ref && !saw_int {
        "Ref"
    } else {
        "mixed"
    }
}

/// Kind of a value that reaches the return block: its producer's type,
/// or the variable's concretetype when the producer carries none.
fn returned_kind(
    graph: &majit_translate::model::FunctionGraph,
    var: &majit_translate::flowspace::model::Variable,
) -> &'static str {
    if let Some(ty) = producer_value_type(graph, var) {
        return value_type_kind(ty);
    }
    match FunctionGraph::concretetype_of(var) {
        majit_translate::model::ConcreteType::Signed => "Int",
        majit_translate::model::ConcreteType::GcRef => "Ref",
        majit_translate::model::ConcreteType::Void => "Void",
        _ => "other",
    }
}

fn value_type_kind(ty: &majit_translate::model::ValueType) -> &'static str {
    use majit_translate::model::ValueType;
    match ty {
        ValueType::Int | ValueType::Unsigned | ValueType::Bool => "Int",
        ValueType::Ref(_) | ValueType::Str | ValueType::StringBuilder => "Ref",
        ValueType::Void => "Void",
        _ => "other",
    }
}

fn producer_value_type<'a>(
    graph: &'a majit_translate::model::FunctionGraph,
    var: &majit_translate::flowspace::model::Variable,
) -> Option<&'a majit_translate::model::ValueType> {
    graph.blocks.iter().find_map(|block| {
        block.operations.iter().find_map(|op| {
            if op.result.as_ref() != Some(var) {
                return None;
            }
            match &op.kind {
                OpKind::Input { ty, .. }
                | OpKind::Call { result_ty: ty, .. }
                | OpKind::UnaryOp { result_ty: ty, .. }
                | OpKind::BinOp { result_ty: ty, .. }
                | OpKind::FieldRead { ty, .. } => Some(ty),
                _ => None,
            }
        })
    })
}

fn op_kinds(graph: &majit_translate::model::FunctionGraph) -> Vec<String> {
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .map(|op| format!("{:?}", op.kind))
        .collect()
}

fn call_leaf_is_borrow(segments: &[String]) -> bool {
    segments.last().map(String::as_str) == Some("borrow")
}

fn call_path_leaf(op: &majit_translate::model::SpaceOperation) -> Option<&str> {
    match &op.kind {
        OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            ..
        } => segments.last().map(String::as_str),
        _ => None,
    }
}

fn graph_calls_leaf(graph: &majit_translate::model::FunctionGraph, leaf: &str) -> bool {
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .any(|op| call_path_leaf(op) == Some(leaf))
}

fn graph_calls_spec_leaf(graph: &majit_translate::model::FunctionGraph, prefix: &str) -> bool {
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .any(|op| call_path_leaf(op).is_some_and(|leaf| leaf.starts_with(prefix)))
}

fn core_ptr_arith_spec_leaf(leaf: &str) -> bool {
    let Some((name, _)) = leaf.split_once("__spec") else {
        return false;
    };
    matches!(
        name,
        "add"
            | "sub"
            | "offset"
            | "wrapping_add"
            | "wrapping_sub"
            | "wrapping_offset"
            | "byte_add"
            | "byte_sub"
            | "wrapping_byte_add"
            | "wrapping_byte_sub"
            | "ptradd"
    )
}

fn graph_calls_core_ptr_arith_spec(graph: &majit_translate::model::FunctionGraph) -> bool {
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .any(|op| call_path_leaf(op).is_some_and(core_ptr_arith_spec_leaf))
}

fn path_is_wtf8chars_strkey_equivalent(segments: &[String]) -> bool {
    segments.last().map(String::as_str) == Some("equivalent")
        && segments.iter().any(|s| s.contains("Wtf8Chars"))
        && segments
            .iter()
            .any(|s| s.contains("Equivalent") && s.contains("StrKey"))
}

/// `impl Equivalent<StrKey> for Wtf8Chars` (`celldict.rs`).
fn graph_calls_wtf8chars_strkey_equivalent(graph: &majit_translate::model::FunctionGraph) -> bool {
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .any(|op| match &op.kind {
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } => path_is_wtf8chars_strkey_equivalent(segments),
            OpKind::Call {
                target:
                    CallTarget::Method {
                        name,
                        receiver_root,
                        resolved_path,
                        ..
                    },
                ..
            } => {
                resolved_path
                    .as_ref()
                    .is_some_and(|path| path_is_wtf8chars_strkey_equivalent(&path.segments))
                    || (name == "equivalent"
                        && receiver_root
                            .as_deref()
                            .is_some_and(|root| root.contains("Wtf8Chars")))
            }
            _ => false,
        })
}

/// A `borrow` call still dispatched through the trait: a `Method` call,
/// or a path whose owner is the `Borrow` trait.
fn graph_calls_trait_borrow(graph: &majit_translate::model::FunctionGraph) -> bool {
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .any(|op| match &op.kind {
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } => {
                call_leaf_is_borrow(segments)
                    && segments.len() >= 2
                    && segments[segments.len() - 2] == "Borrow"
            }
            OpKind::Call {
                target: CallTarget::Method { name, .. },
                ..
            } => name == "borrow",
            _ => false,
        })
}

fn mk_fixture_llbc() -> String {
    use serde_json::json;
    let span =
        json!({"data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}});
    let meta = |path: &[&str], local: bool| {
        json!({
            "name": path.iter().map(|seg| json!({"Ident": [seg, 0]})).collect::<Vec<_>>(),
            "span": span,
            "source_text": null,
            "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
            "is_local": local
        })
    };
    let i64_ty = json!({"Scalar": {"Integer": {"Signed": "I64"}}});
    let string_ty = json!({"Adt": {"id": 0, "generics": {"regions": [], "types": [], "const_generics": [], "trait_refs": []}}});
    let tvar = json!({"TypeVar": {"Bound": [0, 0]}});
    let empty_g = json!({"regions": [], "types": [], "const_generics": [], "trait_refs": []});
    let impl_ref = |id: u64, ty: &serde_json::Value| json!({"kind": {"TraitImpl": {"id": id, "generics": {"regions": [], "types": [ty], "const_generics": [], "trait_refs": []}}}});
    let opaque = |id: u64, path: &[&str], out: &serde_json::Value| {
        json!({
            "def_id": id,
            "item_meta": meta(path, false),
            "signature": {"is_unsafe": false, "inputs": [], "output": out},
            "body": null
        })
    };
    let body = |ret: &serde_json::Value, func: serde_json::Value| {
        json!({
            "Unstructured": {
                "span": span,
                "locals": {"arg_count": 0, "locals": [{"index": 0, "name": null, "span": span, "ty": ret}]},
                "body": [
                    {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": {"Call": {
                        "call": {"func": func, "args": []}, "dest": {"kind": {"Local": 0}, "ty": ret},
                        "target": 2,
                        "on_unwind": 1
                    }}}},
                    {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "UnwindResume"}},
                    {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}}
                ]
            }
        })
    };
    let call_mk = |id: u64, name: &str, ty: &serde_json::Value, impl_id: u64| {
        json!({
            "def_id": id,
            "item_meta": meta(&["fixture", name], true),
            "signature": {"is_unsafe": false, "inputs": [], "output": ty},
            "body": body(ty, json!({"Regular": {
                "kind": {"Fun": 3},
                "generics": {"regions": [], "types": [ty], "const_generics": [], "trait_refs": [impl_ref(impl_id, ty)]}
            }}))
        })
    };
    let mk = json!({
        "def_id": 3,
        "item_meta": meta(&["fixture", "mk"], true),
        "signature": {"is_unsafe": false, "inputs": [], "output": tvar},
        "generics": {
            "regions": [],
            "types": [{"index": 0, "name": "T"}],
            "const_generics": [],
            "trait_clauses": [{"clause_id": 0}],
            "regions_outlive": [],
            "types_outlive": [],
            "trait_type_constraints": []
        },
        "body": body(&tvar, json!({"Regular": {
            "kind": {"Trait": [{"kind": {"Clause": {"Bound": [0, 0]}}}, 0]},
            "generics": empty_g
        }}))
    });
    let file = json!({
        "charon_version": "0.1.201",
        "has_errors": false,
        "translated": {
            "crate_name": "fixture",
            "fun_decls": [
                opaque(0, &["core", "default", "Default", "default"], &tvar),
                opaque(1, &["core", "default", "Default", "default"], &i64_ty),
                opaque(2, &["alloc", "string", "String", "default"], &string_ty),
                mk,
                call_mk(4, "use_i64", &i64_ty, 0),
                call_mk(5, "use_string", &string_ty, 1)
            ],
            "global_decls": [],
            "type_decls": [{
                "def_id": 0,
                "item_meta": meta(&["alloc", "string", "String"], false),
                "kind": "Opaque",
                "src": "Normal"
            }],
            "trait_decls": [{
                "def_id": 0,
                "item_meta": meta(&["core", "default", "Default"], false)
            }],
            "trait_impls": [
                {
                    "methods": [{"kind": {"TraitMethod": [0, 0]}, "skip_binder": {"id": 1}}],
                    "impl_trait": {"id": 0, "generics": {"regions": [], "types": [i64_ty], "const_generics": [], "trait_refs": []}},
                    "implied_trait_refs": []
                },
                {
                    "methods": [{"kind": {"TraitMethod": [0, 0]}, "skip_binder": {"id": 2}}],
                    "impl_trait": {"id": 0, "generics": {"regions": [], "types": [string_ty], "const_generics": [], "trait_refs": []}},
                    "implied_trait_refs": []
                }
            ]
        }
    });
    file.to_string()
}

fn put_fixture_llbc() -> String {
    use serde_json::json;
    let span =
        json!({"data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}});
    let meta = |path: &[&str], local: bool| {
        json!({
            "name": path.iter().map(|seg| json!({"Ident": [seg, 0]})).collect::<Vec<_>>(),
            "span": span,
            "source_text": null,
            "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
            "is_local": local
        })
    };
    let empty_g = json!({"regions": [], "types": [], "const_generics": [], "trait_refs": []});
    let unit = json!({"Adt": {"id": 99, "builtin": "Tuple", "generics": empty_g}});
    let tvar = json!({"TypeVar": {"Bound": [0, 0]}});
    let slot_ty = json!({"Ref": ["Erased", tvar, "Mut"]});
    let place = |id: u64, ty: &serde_json::Value| json!({"kind": {"Local": id}, "ty": ty});
    let local = |index: u64, name: Option<&str>, ty: &serde_json::Value| json!({"index": index, "name": name, "span": span, "ty": ty});
    let impl_ref = json!({
        "kind": {"TraitImpl": {"id": 0, "generics": {"regions": [], "types": [unit], "const_generics": [], "trait_refs": []}}}
    });
    let generics = |clauses: bool| {
        json!({
            "regions": [],
            "types": [{"index": 0, "name": "V"}],
            "const_generics": [],
            "trait_clauses": if clauses { json!([{"clause_id": 0}]) } else { json!([]) },
            "regions_outlive": [],
            "types_outlive": [],
            "trait_type_constraints": []
        })
    };
    let sig = json!({
        "is_unsafe": false,
        "inputs": [slot_ty, tvar],
        "output": tvar
    });
    let return_v = json!({"span": span, "kind": {"Assign": [
        place(0, &tvar), {"Use": [{"Read": place(2, &tvar)}, "Yes"]}
    ]}});
    let put_body = json!({
        "Unstructured": {
            "span": span,
            "locals": {
                "arg_count": 2,
                "locals": [local(0, None, &tvar), local(1, Some("slot"), &slot_ty), local(2, Some("v"), &tvar)]
            },
            "body": [
                {"statements": [return_v], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}}
            ]
        }
    });
    let fill_body = json!({
        "Unstructured": {
            "span": span,
            "locals": {
                "arg_count": 2,
                "locals": [
                    local(0, None, &tvar),
                    local(1, Some("slot"), &slot_ty),
                    local(2, Some("v"), &tvar),
                    local(3, Some("tmp"), &tvar)
                ]
            },
            "body": [
                {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": {"Call": {
                    "call": {
                        "func": {"Regular": {
                            "kind": {"Trait": [{"kind": {"Clause": {"Bound": [0, 0]}}}, 0]},
                            "generics": empty_g
                        }},
                        "args": []}, "dest": place(3, &tvar),
                    "target": 2,
                    "on_unwind": 1
                }}}},
                {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "UnwindResume"}},
                {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": {"Call": {
                    "call": {
                        "func": {"Regular": {
                            "kind": {"Fun": 2},
                            "generics": {"regions": [], "types": [tvar], "const_generics": [], "trait_refs": []}
                        }},
                        "args": [{"Read": place(1, &slot_ty)}, {"Read": place(2, &tvar)}]}, "dest": place(0, &tvar),
                    "target": 3,
                    "on_unwind": 1
                }}}},
                {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}}
            ]
        }
    });
    let use_body = json!({
        "Unstructured": {
            "span": span,
            "locals": {"arg_count": 0, "locals": [local(0, None, &unit)]},
            "body": [
                {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": {"Call": {
                    "call": {
                        "func": {"Regular": {
                            "kind": {"Fun": 3},
                            "generics": {"regions": [], "types": [unit], "const_generics": [], "trait_refs": [impl_ref]}
                        }},
                        "args": []}, "dest": place(0, &unit),
                    "target": 2,
                    "on_unwind": 1
                }}}},
                {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "UnwindResume"}},
                {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}}
            ]
        }
    });
    let word = json!({"Scalar": {"Integer": {"Signed": "I64"}}});
    let use_put_body = json!({
        "Unstructured": {
            "span": span,
            "locals": {"arg_count": 0, "locals": [local(0, None, &word)]},
            "body": [
                {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": {"Call": {
                    "call": {
                        "func": {"Regular": {
                            "kind": {"Fun": 2},
                            "generics": {"regions": [], "types": [word], "const_generics": [], "trait_refs": []}
                        }},
                        "args": []}, "dest": place(0, &word),
                    "target": 2,
                    "on_unwind": 1
                }}}},
                {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "UnwindResume"}},
                {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}}
            ]
        }
    });
    let id_sig = json!({
        "is_unsafe": false,
        "inputs": [tvar],
        "output": tvar
    });
    let id_body = json!({
        "Unstructured": {
            "span": span,
            "locals": {
                "arg_count": 1,
                "locals": [local(0, None, &tvar), local(1, Some("v"), &tvar)]
            },
            "body": [
                {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}}
            ]
        }
    });
    let use_id_body = json!({
        "Unstructured": {
            "span": span,
            "locals": {"arg_count": 0, "locals": [local(0, None, &unit)]},
            "body": [
                {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": {"Call": {
                    "call": {
                        "func": {"Regular": {
                            "kind": {"Fun": 6},
                            "generics": {"regions": [], "types": [unit], "const_generics": [], "trait_refs": []}
                        }},
                        "args": []}, "dest": place(0, &unit),
                    "target": 2,
                    "on_unwind": 1
                }}}},
                {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "UnwindResume"}},
                {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}}
            ]
        }
    });
    let file = json!({
        "charon_version": "0.1.201",
        "has_errors": false,
        "translated": {
            "crate_name": "fixture",
            "fun_decls": [
                {
                    "def_id": 0,
                    "item_meta": meta(&["core", "default", "Default", "default"], false),
                    "signature": {"is_unsafe": false, "inputs": [], "output": tvar},
                    "body": null
                },
                {
                    "def_id": 1,
                    "item_meta": meta(&["core", "default", "Default", "default"], false),
                    "signature": {"is_unsafe": false, "inputs": [], "output": unit},
                    "body": null
                },
                {
                    "def_id": 2,
                    "item_meta": meta(&["fixture", "put"], true),
                    "signature": sig,
                    "generics": generics(false),
                    "body": put_body
                },
                {
                    "def_id": 3,
                    "item_meta": meta(&["fixture", "fill"], true),
                    "signature": sig,
                    "generics": generics(true),
                    "body": fill_body
                },
                {
                    "def_id": 4,
                    "item_meta": meta(&["fixture", "use_unit"], true),
                    "signature": {"is_unsafe": false, "inputs": [], "output": unit},
                    "body": use_body
                },
                {
                    "def_id": 5,
                    "item_meta": meta(&["fixture", "use_put"], true),
                    "signature": {"is_unsafe": false, "inputs": [], "output": word},
                    "body": use_put_body
                },
                {
                    "def_id": 6,
                    "item_meta": meta(&["fixture", "id"], true),
                    "signature": id_sig,
                    "generics": generics(false),
                    "body": id_body
                },
                {
                    "def_id": 7,
                    "item_meta": meta(&["fixture", "use_id"], true),
                    "signature": {"is_unsafe": false, "inputs": [], "output": unit},
                    "body": use_id_body
                }
            ],
            "global_decls": [],
            "type_decls": [],
            "trait_decls": [{
                "def_id": 0,
                "item_meta": meta(&["core", "default", "Default"], false)
            }],
            "trait_impls": [{
                "methods": [{"kind": {"TraitMethod": [0, 0]}, "skip_binder": {"id": 1}}],
                "impl_trait": {"id": 0, "generics": {"regions": [], "types": [unit], "const_generics": [], "trait_refs": []}},
                "implied_trait_refs": []
            }]
        }
    });
    file.to_string()
}

fn unit_field_fixture_llbc() -> String {
    use serde_json::json;
    let span =
        json!({"data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}});
    let meta = |path: &[&str], local: bool| {
        json!({
            "name": path.iter().map(|seg| json!({"Ident": [seg, 0]})).collect::<Vec<_>>(),
            "span": span,
            "source_text": null,
            "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
            "is_local": local
        })
    };
    let empty_g = json!({"regions": [], "types": [], "const_generics": [], "trait_refs": []});
    let i64_ty = json!({"Scalar": {"Integer": {"Signed": "I64"}}});
    let unit = json!({"Adt": {"id": 99, "builtin": "Tuple", "generics": {"types": []}}});
    let s_ty = json!({"Adt": {"id": 0, "generics": empty_g}});
    let s_ref = json!({"Ref": ["Erased", s_ty, "Mut"]});
    let place = |id: u64, ty: &serde_json::Value| json!({"kind": {"Local": id}, "ty": ty});
    let local = |index: u64, name: Option<&str>, ty: &serde_json::Value| json!({"index": index, "name": name, "span": span, "ty": ty});
    let field_u = json!({
        "kind": {"Projection": [
            {"kind": {"Projection": [place(1, &s_ref), "Deref"]}, "ty": s_ty},
            {"Field": [null, 1]}
        ]},
        "ty": unit
    });
    let file = json!({
        "charon_version": "0.1.201",
        "has_errors": false,
        "translated": {
            "crate_name": "fixture",
            "type_decls": [{
                "def_id": 0,
                "item_meta": meta(&["fixture", "S"], true),
                "kind": {"Struct": [
                    {"name": "a", "ty": i64_ty, "attr_info": null},
                    {"name": "u", "ty": unit, "attr_info": null}
                ]}
            }],
            "fun_decls": [
                {
                    "def_id": 0,
                    "item_meta": meta(&["fixture", "f"], true),
                    "signature": {"is_unsafe": false, "inputs": [s_ref], "output": unit},
                    "body": {"Unstructured": {
                        "span": span,
                        "locals": {"arg_count": 1, "locals": [
                            local(0, None, &unit),
                            local(1, Some("s"), &s_ref),
                            local(2, Some("slot"), &unit),
                            local(3, Some("val"), &unit)
                        ]},
                        "body": [
                            {"statements": [
                                {"span": span, "kind": {"Assign": [
                                    place(2, &unit),
                                    {"Ref": {"place": field_u, "kind": "Mut", "ptr_metadata": "None"}}
                                ]}},
                                {"span": span, "kind": {"Assign": [
                                    place(3, &unit),
                                    {"Aggregate": [{"Adt": ["Tuple", null, null, empty_g]}, []]}
                                ]}}
                            ], "kind": "Regular", "terminator": {"span": span, "kind": {"Call": {
                                "call": {
                                    "func": {"Regular": {
                                        "kind": {"Fun": 1},
                                        "generics": empty_g
                                    }},
                                    "args": [{"Read": place(2, &unit)}, {"Read": place(3, &unit)}]}, "dest": place(0, &unit),
                                "target": 1,
                                "on_unwind": 2
                            }}}},
                            {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}},
                            {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "UnwindResume"}}
                        ]
                    }}
                },
                {
                    "def_id": 1,
                    "item_meta": meta(&["fixture", "put"], true),
                    "signature": {"is_unsafe": false, "inputs": [unit, unit], "output": unit},
                    "body": null
                }
            ],
            "global_decls": [],
            "trait_decls": [],
            "trait_impls": []
        }
    });
    file.to_string()
}

fn graph_calls_bare_malloc_typed(graph: &FunctionGraph) -> bool {
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .any(|op| match &op.kind {
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } => {
                segments.last().map(String::as_str) == Some("malloc_typed")
                    && segments.iter().any(|segment| segment == "lltype")
            }
            _ => false,
        })
}

fn malloc_typed_fixture_llbc() -> String {
    use serde_json::json;
    let span =
        json!({"data": {"file_id": 0, "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}});
    let meta = |path: &[&str], local: bool| {
        json!({
            "name": path.iter().map(|seg| json!({"Ident": [seg, 0]})).collect::<Vec<_>>(),
            "span": span,
            "source_text": null,
            "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true},
            "is_local": local
        })
    };
    let i64_ty = json!({"Scalar": {"Integer": {"Signed": "I64"}}});
    let tvar = json!({"TypeVar": {"Bound": [0, 0]}});
    let empty_g = json!({"regions": [], "types": [], "const_generics": [], "trait_refs": []});
    let impl_ref = json!({
        "kind": {"TraitImpl": {"id": 0, "generics": {"regions": [], "types": [i64_ty], "const_generics": [], "trait_refs": []}}}
    });
    let generics = json!({
        "regions": [],
        "types": [{"index": 0, "name": "T"}],
        "const_generics": [],
        "trait_clauses": [{"clause_id": 0}],
        "regions_outlive": [],
        "types_outlive": [],
        "trait_type_constraints": []
    });
    let ret_body = |ty: &serde_json::Value| {
        json!({
            "Unstructured": {
                "span": span,
                "locals": {"arg_count": 0, "locals": [{"index": 0, "name": null, "span": span, "ty": ty}]},
                "body": [
                    {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}}
                ]
            }
        })
    };
    let place = |id: u64, ty: &serde_json::Value| json!({"kind": {"Local": id}, "ty": ty});
    let local = |index: u64, ty: &serde_json::Value| json!({"index": index, "name": null, "span": span, "ty": ty});
    let wrap_body = json!({
        "Unstructured": {
            "span": span,
            "locals": {
                "arg_count": 0,
                "locals": [local(0, &i64_ty), local(1, &i64_ty)]
            },
            "body": [
                {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": {"Call": {
                    "call": {
                        "func": {"Regular": {
                            "kind": {"Trait": [{"kind": {"Clause": {"Bound": [0, 0]}}}, 0]},
                            "generics": empty_g
                        }},
                        "args": []}, "dest": place(1, &i64_ty),
                    "target": 2,
                    "on_unwind": 1
                }}}},
                {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "UnwindResume"}},
                {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": {"Call": {
                    "call": {
                        "func": {"Regular": {
                            "kind": {"Fun": 2},
                            "generics": {"regions": [], "types": [i64_ty], "const_generics": [], "trait_refs": []}
                        }},
                        "args": []}, "dest": place(0, &i64_ty),
                    "target": 3,
                    "on_unwind": 1
                }}}},
                {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}}
            ]
        }
    });
    let use_body = json!({
        "Unstructured": {
            "span": span,
            "locals": {"arg_count": 0, "locals": [local(0, &i64_ty)]},
            "body": [
                {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": {"Call": {
                    "call": {
                        "func": {"Regular": {
                            "kind": {"Fun": 3},
                            "generics": {"regions": [], "types": [i64_ty], "const_generics": [], "trait_refs": [impl_ref]}
                        }},
                        "args": []}, "dest": place(0, &i64_ty),
                    "target": 2,
                    "on_unwind": 1
                }}}},
                {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "UnwindResume"}},
                {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}}
            ]
        }
    });
    let file = json!({
        "charon_version": "0.1.201",
        "has_errors": false,
        "translated": {
            "crate_name": "fixture",
            "fun_decls": [
                {
                    "def_id": 0,
                    "item_meta": meta(&["core", "marker", "Marker", "mark"], false),
                    "signature": {"is_unsafe": false, "inputs": [], "output": tvar},
                    "body": null
                },
                {
                    "def_id": 1,
                    "item_meta": meta(&["fixture", "mark_i64"], false),
                    "signature": {"is_unsafe": false, "inputs": [], "output": i64_ty},
                    "body": null
                },
                {
                    "def_id": 2,
                    "item_meta": meta(&["pyre_object", "lltype", "malloc_typed"], true),
                    "signature": {"is_unsafe": false, "inputs": [], "output": i64_ty},
                    "generics": {
                        "regions": [],
                        "types": [{"index": 0, "name": "T"}],
                        "const_generics": [],
                        "trait_clauses": [],
                        "regions_outlive": [],
                        "types_outlive": [],
                        "trait_type_constraints": []
                    },
                    "body": ret_body(&i64_ty)
                },
                {
                    "def_id": 3,
                    "item_meta": meta(&["fixture", "wrap"], true),
                    "signature": {"is_unsafe": false, "inputs": [], "output": i64_ty},
                    "generics": generics,
                    "body": wrap_body
                },
                {
                    "def_id": 4,
                    "item_meta": meta(&["fixture", "use_wrap"], true),
                    "signature": {"is_unsafe": false, "inputs": [], "output": i64_ty},
                    "body": use_body
                }
            ],
            "global_decls": [],
            "type_decls": [],
            "trait_decls": [{
                "def_id": 0,
                "item_meta": meta(&["core", "marker", "Marker"], false)
            }],
            "trait_impls": [{
                "methods": [{"kind": {"TraitMethod": [0, 0]}, "skip_binder": {"id": 1}}],
                "impl_trait": {"id": 0, "generics": {"regions": [], "types": [i64_ty], "const_generics": [], "trait_refs": []}},
                "implied_trait_refs": []
            }]
        }
    });
    file.to_string()
}

fn path_is_object_key_eq(segments: &[String]) -> bool {
    segments.iter().any(|segment| segment == "ObjectKey")
        && segments.last().map(String::as_str) == Some("eq")
}

fn graph_calls_object_key_eq(graph: &majit_translate::model::FunctionGraph) -> bool {
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .any(|op| match &op.kind {
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } => path_is_object_key_eq(segments),
            OpKind::Call {
                target:
                    CallTarget::Method {
                        name,
                        receiver_root,
                        resolved_path,
                        ..
                    },
                ..
            } => {
                resolved_path
                    .as_ref()
                    .is_some_and(|path| path_is_object_key_eq(&path.segments))
                    || (name == "eq"
                        && receiver_root
                            .as_deref()
                            .is_some_and(|root| root.contains("ObjectKey")))
            }
            _ => false,
        })
}

/// `ll_slice_getitem_fast_i` returns the unsigned helper word. A signed
/// i64 item retypes through `rarithmetic.intmask` before it is passed to
/// `setitem` (`IntegerRepr.convert_from_to`).
#[test]
fn int_storage_passes_intmask_of_slice_getitem_to_setitem() {
    let llbc = load_llbc(OBJECT_LLBC);
    let graph = lower_function(llbc, "setobject::_orig_int_storage_from_unwrapped")
        .expect("lower _orig_int_storage_from_unwrapped");
    let mut key = None;
    let mut by_result = std::collections::HashMap::new();
    for op in graph.blocks.iter().flat_map(|b| &b.operations) {
        if let Some(result) = op.result.as_ref() {
            by_result.insert(result.id(), op);
        }
        if let OpKind::Call { target, args, .. } = &op.kind {
            let leaf = match target {
                CallTarget::FunctionPath { segments, .. } => segments.last().map(String::as_str),
                CallTarget::Method { name, .. } => Some(name.as_str()),
                _ => None,
            };
            if leaf == Some("setitem") {
                key = args[1].as_variable().cloned();
            }
        }
    }
    // The value the links forward into a block's inputarg.
    let source_of = |var: &majit_translate::flowspace::model::Variable| {
        let mut var = var.clone();
        while let Some((block, index)) = graph.blocks.iter().find_map(|block| {
            let index = block.inputargs.iter().position(|arg| *arg == var)?;
            Some((block, index))
        }) {
            let link = graph
                .blocks
                .iter()
                .flat_map(|source| &source.exits)
                .find(|link| link.target == block.id)
                .expect("an inputarg enters through a link");
            var = link.args[index]
                .as_variable()
                .expect("the link forwards a variable")
                .clone();
        }
        var
    };
    let arg = source_of(&key.expect("calls setitem"));
    let producer = *by_result
        .get(&arg.id())
        .expect("the setitem key has a producer");
    let OpKind::Call {
        target: CallTarget::FunctionPath { segments, .. },
        args,
        ..
    } = &producer.kind
    else {
        panic!("the setitem key producer is not a call");
    };
    assert_eq!(
        segments.last().map(String::as_str),
        Some("intmask"),
        "signed i64 slice item must retype through intmask"
    );
    let getitem = source_of(
        args[0]
            .as_variable()
            .expect("intmask argument is a variable"),
    );
    let getitem_op = *by_result
        .get(&getitem.id())
        .expect("intmask argument has a producer");
    let OpKind::Call {
        target: CallTarget::FunctionPath { segments, .. },
        ..
    } = &getitem_op.kind
    else {
        panic!("intmask argument producer is not a call");
    };
    assert_eq!(
        segments.last().map(String::as_str),
        Some("ll_slice_getitem_fast_i")
    );
}
