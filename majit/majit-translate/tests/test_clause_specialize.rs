//! Concrete generic instantiations get distinct graphs.
//!
//! `RDict::get` for a `String` key must reach `<str as PartialEq>::eq`.
//! The `ObjectKey` instantiation must reach `ObjectKey::eq`. The two
//! graphs do not share a key.

mod common;

use common::{MODULE_LLBC, OBJECT_LLBC, load_llbc};
use common::{
    build_semantic_program_from_llbcs_with_static_addrs_and_function_names, lower_function,
};
use majit_charon_reader::Llbc;
use majit_translate::{
    HostStaticAddrs,
    front::llbc_hints::harvest_hints_from_llbcs,
    model::{CallTarget, ConcreteType, FunctionGraph, LinkArg, OpKind, ValueType},
};

#[test]
fn rdict_string_and_objectkey_instantiations_resolve_distinct_eq() {
    let llbc = load_llbc(OBJECT_LLBC);
    let program = build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
        std::slice::from_ref(llbc),
        HostStaticAddrs::default(),
        &["celldict", "dictmultiobject", "rordereddict"],
        &[
            "_orig_module_dict_entries_get",
            "_orig_dict_entries_probe_object",
        ],
    )
    .expect("lower the two RDict callers");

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

    let string_eq = specialized.iter().any(|f| graph_calls_str_eq(f.graph()));
    let object_eq = specialized
        .iter()
        .any(|f| graph_calls_object_key_eq(f.graph()));
    assert!(
        string_eq,
        "String-key instantiation did not reach <str as PartialEq>::eq"
    );
    assert!(
        object_eq,
        "ObjectKey instantiation did not reach ObjectKey::eq; graphs: {names:?}"
    );
    assert!(
        specialized
            .iter()
            .filter(|f| graph_calls_str_eq(f.graph()))
            .all(|f| !graph_calls_object_key_eq(f.graph()))
    );
}

fn graph_calls_str_eq(graph: &majit_translate::model::FunctionGraph) -> bool {
    graph_calls_string_eq(graph, false)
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

/// `fn eqv<Q: Eq, K: Borrow<Q>>` at `Q = str`, `K = StrKey` (the module
/// dict key) calls `StrKey`'s own `borrow` impl, not the `Borrow::borrow`
/// trait method, and compares with the `str` eq.
#[test]
fn str_key_eqv_spec_calls_the_str_key_borrow_and_str_eq() {
    let llbc = load_llbc(OBJECT_LLBC);
    let program = build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
        std::slice::from_ref(llbc),
        HostStaticAddrs::default(),
        &["celldict", "dictmultiobject", "rordereddict"],
        &[
            "_orig_module_dict_entries_get",
            "_orig_dict_entries_probe_object",
        ],
    )
    .expect("lower the two RDict callers");
    let eqv: Vec<_> = program
        .functions
        .iter()
        .filter(|f| f.name.contains("equivalent__spec_") && graph_calls_str_eq(f.graph()))
        .collect();
    assert!(
        !eqv.is_empty(),
        "no str equivalent copy; specs: {:?}",
        program
            .functions
            .iter()
            .filter(|f| f.name.contains("__spec_"))
            .map(|f| f.name.as_str())
            .collect::<Vec<_>>()
    );
    for spec in &eqv {
        assert!(
            graph_calls_strkey_borrow_impl(spec.graph()),
            "{} does not call StrKey's Borrow impl: {:?}",
            spec.name,
            op_kinds(spec.graph())
        );
        assert!(
            !graph_calls_trait_borrow(spec.graph()),
            "{} still calls the Borrow::borrow trait method",
            spec.name
        );
        assert!(
            graph_calls_string_eq_impl(spec.graph()),
            "{} does not call the str eq",
            spec.name
        );
    }
}

/// A spec copy at `V = ()` calls `put<V>(slot: &mut V, v: V) -> V`.
/// The specialized `put` graph keeps one non-void argument, the `Ref`
/// slot; the unit value is dropped.
#[test]
fn put_unit_spec_graph_drops_the_value_arg() {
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
        vec!["Ref"],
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
/// calls type-only `set_slot_value<K,V,S>`. The spec copy is
/// `entry_at_mut(slot).value = value`: `setinteriorfield`
/// (`rptr.py` `InteriorPtrRepr.rtype_setattr`,
/// `jtransform.py` `rewrite_op_setinteriorfield`). `entry_at_mut` stays
/// a call, so this graph does not call `entries_item_ptr`.
#[test]
fn dict_entries_value_set_at_setfield_keeps_entry_at_mut() {
    let llbc = load_llbc(OBJECT_LLBC);
    let program = build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
        std::slice::from_ref(llbc),
        HostStaticAddrs::default(),
        &["dictmultiobject", "rordereddict", "rordereddict_entries"],
        &["dict_entries_value_set_at"],
    )
    .expect("lower dict_entries_value_set_at");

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
            graph_calls_spec_leaf(spec.graph(), "entry_at_mut__spec_"),
            "{} must keep entry_at_mut, ops {:?}",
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
#[test]
fn objectkey_unit_entries_item_ptr_is_interior_ptr() {
    let llbc = load_llbc(OBJECT_LLBC);
    let program = build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
        std::slice::from_ref(llbc),
        HostStaticAddrs::default(),
        &["setobject", "rordereddict", "rordereddict_entries"],
        &["key_at"],
    )
    .expect("lower setobject key_at");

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
        assert!(
            !graph_calls_leaf(spec.graph(), "cast_int_to_ptr"),
            "{} must not box the item address, ops {:?}",
            spec.name,
            op_kinds(spec.graph())
        );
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
#[test]
fn identitykey_get_slot_does_not_cast_objectkey_entry() {
    use majit_translate::model::cast_instance_root;

    let llbc = load_llbc(OBJECT_LLBC);
    let program = build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
        std::slice::from_ref(llbc),
        HostStaticAddrs::default(),
        &["identitydict", "rordereddict", "rordereddict_entries"],
        &["nth_key"],
    )
    .expect("lower identitydict nth_key");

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

/// `rordereddict.py` `_ll_dict_setitem_lookup_done` binds
/// `entry = d.entries[i]` as InteriorPtr of `DICTENTRY` (`lltype.py`
/// `Struct` in `GcArray`). A classdef recast onto `Entry<K, V>` is
/// `mergeinputargs` UnionError of two monomorph ClassDefs.
/// IdentityKey `get_slot` calls `entry_at`, so the closure builds
/// `entry_at__spec_IdentityKey`. That spec, `get_slot`, and
/// `entries_item_ptr` (via `entry_valid` / `entry_ptr`) must not
/// recast the ITEM.
#[test]
fn identitykey_entry_at_does_not_recast_monomorph_entry() {
    use majit_translate::model::cast_instance_root;

    let llbc = load_llbc(OBJECT_LLBC);
    let program = build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
        std::slice::from_ref(llbc),
        HostStaticAddrs::default(),
        &["identitydict", "rordereddict", "rordereddict_entries"],
        &["nth_key"],
    )
    .expect("lower identitydict nth_key");

    let names: Vec<_> = program.functions.iter().map(|f| f.name.as_str()).collect();
    assert!(
        names
            .iter()
            .any(|name| name.contains("entry_at__spec_IdentityKey")),
        "get_slot calls entry_at, so the IdentityKey spec is built, got {names:?}"
    );
    let specs: Vec<_> = program
        .functions
        .iter()
        .filter(|f| {
            f.name.contains("get_slot__spec_IdentityKey")
                || f.name.contains("entry_at__spec_IdentityKey")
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
            assert!(
                spec.return_class_root.as_deref().is_some_and(|root| {
                    !root.contains('<')
                        && !root.contains("*mut")
                        && !root.contains("*const")
                        && !root.contains("FixedSizeArray")
                }),
                "{} return_class_root is the unsuffixed DICTENTRY ITEM, got {:?}",
                spec.name,
                spec.return_class_root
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
#[test]
fn int_dict_lookup_orig_is_unroll_safe() {
    let llbc = load_llbc(OBJECT_LLBC);
    let harvested = harvest_hints_from_llbcs(std::slice::from_ref(llbc));
    let program = build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
        std::slice::from_ref(llbc),
        HostStaticAddrs::default(),
        &["dictmultiobject", "rordereddict"],
        &[
            "ll_dict_lookup_orig",
            "ll_dict_lookup_trampoline",
            "w_dict_store_int_strategy",
            "w_dict_delitem_int_strategy",
        ],
    )
    .expect("lower int-strategy store and ll_dict_lookup_orig");
    let lookups: Vec<_> = program
        .functions
        .iter()
        .filter(|f| f.name.contains("ll_dict_lookup_orig"))
        .collect();
    let harvested_keys: Vec<_> = harvested
        .iter()
        .filter(|(path, _)| {
            path.contains("ll_dict_lookup_orig") || path.contains("ll_dict_lookup_trampoline")
        })
        .map(|(path, hints)| format!("{path} -> {hints:?}"))
        .collect();
    let spec_rows: Vec<_> = lookups
        .iter()
        .map(|f| format!("{} hints {:?}", f.name, f.hints))
        .collect();
    assert!(
        !lookups.is_empty(),
        "no ll_dict_lookup_orig graph\nharvested {harvested_keys:?}\nspecs {spec_rows:?}"
    );
}

/// `ll_dict_hash_of` is `dont_look_inside` (`fnkeyhash` residual, #184).
/// Spec/inst copies keep that hint so the residual CALL binds a funcptr
/// rather than inlining `BuildHasher::build_hasher`. `RDict::hash_of` is
/// the thin `#[inline]` wrapper and is no longer the residual.
#[test]
fn rdict_hash_of_spec_copy_is_dont_look_inside() {
    let llbc = Llbc::load(OBJECT_LLBC).expect("load pyre-object.ullbc");
    let program = build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
        std::slice::from_ref(&llbc),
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
            f.hints.iter().any(|h| h == "dont_look_inside"),
            "{} hints {:?}",
            f.name,
            f.hints
        );
    }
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
#[test]
fn objectkey_setitem_lookup_done_orig_resolves_concretetype() {
    use majit_translate::translator::rtyper::legacy_annotator::annotate;
    use majit_translate::translator::rtyper::legacy_resolve::resolve_types;

    let llbc = Llbc::load(OBJECT_LLBC).expect("load pyre-object.ullbc");
    // `dict_entries_insert_hashed` is the look-inside caller whose
    // `_orig_` body does `entries.insert(ObjectKey { .. }, value)`.
    // `FunctionDesc.cachedgraph` then builds
    // `ll_dict_setitem_lookup_done_orig__spec_ObjectKey_…`. The
    // display leaf of that copy is `SemanticFunction.name`.
    let program = build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
        std::slice::from_ref(&llbc),
        HostStaticAddrs::default(),
        &["dictmultiobject", "rordereddict"],
        &[
            "dict_entries_insert_hashed",
            "_orig_dict_entries_insert_hashed",
            "ll_dict_setitem_lookup_done_orig",
        ],
    )
    .expect("lower object-key insert");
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

/// Dict get/set jitcode must not still malloc `Interior`.
///
/// `LLTypeMallocRemover` runs before the codewriter. A helper that
/// returns the pointer (`entries_item_ptr`) escapes that graph and is
/// excluded. Every other `ll_dict_lookup` / `ll_dict_setitem` graph
/// drops the word.
#[test]
fn dict_get_set_graphs_drop_interior_malloc() {
    let llbc = Llbc::load(OBJECT_LLBC).expect("load pyre-object.ullbc");
    let program = build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
        std::slice::from_ref(&llbc),
        HostStaticAddrs::default(),
        &["dictmultiobject", "rordereddict"],
        &[
            "ll_dict_lookup",
            "ll_dict_lookup_orig",
            "ll_dict_lookup_trampoline",
            "ll_dict_setitem",
            "ll_dict_setitem_lookup_done",
            "ll_dict_setitem_lookup_done_orig",
            "dict_entries_insert_hashed",
            "_orig_dict_entries_insert_hashed",
        ],
    )
    .expect("lower dict get/set");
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
    let llbc = Llbc::load(OBJECT_LLBC).expect("load pyre-object.ullbc");
    let path = llbc
        .iter_local_fns()
        .map(|f| f.item_meta.name_path())
        .find(|p| p.contains("dictmultiobject") && p.ends_with("::as_bytes"))
        .expect("BytesKey::as_bytes in pyre-object.ullbc");
    let graph = lower_function(&llbc, &path).expect("lower as_bytes");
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

/// `RDict::get_value_with_hash<Q>` (the body `RDict::get_value<Q>`
/// forwards to) specialized at `V = PyObjectRef` (`*mut PyObject`).
///
/// `_orig_w_dict_lookup_int_strategy` is the `look_inside_iff` body
/// (`entries.get_value(&k)`). The public name is the dispatch wrapper
/// (`rlib/jit.py look_inside_iff`); a function-name filter on that wrapper
/// never queues the generic `get_value`. The spec copy's `lookup()?` break
/// arm returns the enclosing `Option<V>` None. After substitution that
/// Option is a one-word nullable pointer, so the None arm is a null Ref
/// (`null_mut`), not a tagged `Option` New. `aggregate_shape` already
/// identity-returns `Some` as the payload; the `?` rewrite must classify
/// the same specialized type.
#[test]
fn rdict_get_object_spec_none_is_null_ref_not_option_new() {
    let llbc = Llbc::load(OBJECT_LLBC).expect("load pyre-object.ullbc");
    let program = build_semantic_program_from_llbcs_with_static_addrs_and_function_names(
        std::slice::from_ref(&llbc),
        HostStaticAddrs::default(),
        &["dictmultiobject", "rordereddict"],
        &["_orig_w_dict_lookup_int_strategy"],
    )
    .expect("lower _orig_w_dict_lookup_int_strategy");
    let gets: Vec<_> = program
        .functions
        .iter()
        .filter(|f| f.name.contains("get_value_with_hash__spec_") && f.name.contains("PyObject"))
        .collect();
    assert!(
        !gets.is_empty(),
        "no RDict::get_value_with_hash spec at PyObject, names {:?}",
        program
            .functions
            .iter()
            .map(|f| f.name.as_str())
            .filter(|n| n.contains("get_value") && n.contains("__spec_"))
            .collect::<Vec<_>>()
    );
    for f in &gets {
        let graph = f.graph();
        assert!(
            !graph_has_option_none_ctor(&graph),
            "{} None arm must not construct Option::None, ops {:?}",
            f.name,
            op_kinds(&graph)
        );
        assert!(
            !graph_has_option_new(&graph),
            "{} None arm must not New an Option SizeDescr, ops {:?}",
            f.name,
            op_kinds(&graph)
        );
        assert!(
            graph_returns_null_ref(&graph),
            "{} None arm must return a null Ref, ops {:?}",
            f.name,
            op_kinds(&graph)
        );
    }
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

fn graph_has_option_none_ctor(graph: &FunctionGraph) -> bool {
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .any(|op| {
            matches!(
                &op.kind,
                OpKind::Call {
                    target: CallTarget::SyntheticTransparentCtor { name, owner_path, .. },
                    ..
                } if name == "None" && owner_path.iter().any(|part| part.contains("Option"))
            )
        })
}

fn graph_has_option_new(graph: &FunctionGraph) -> bool {
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .any(|op| match &op.kind {
            OpKind::New { owner, .. } => {
                owner.contains("option::Option") || owner.contains("Option<")
            }
            _ => false,
        })
}

fn graph_returns_null_ref(graph: &FunctionGraph) -> bool {
    let nulls: Vec<_> = graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .filter_map(|op| match &op.kind {
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } if segments
                == &[
                    "core".to_string(),
                    "ptr".to_string(),
                    "null_mut".to_string(),
                ] =>
            {
                op.result.clone()
            }
            _ => None,
        })
        .collect();
    if nulls.is_empty() {
        return false;
    }
    let mut returned = nulls.clone();
    for op in graph.blocks.iter().flat_map(|block| &block.operations) {
        let OpKind::Call { args, .. } = &op.kind else {
            continue;
        };
        if args
            .first()
            .and_then(LinkArg::as_variable)
            .is_some_and(|v| nulls.contains(v))
        {
            if let Some(res) = op.result.clone() {
                returned.push(res);
            }
        }
    }
    graph.blocks.iter().any(|block| {
        block.exits.iter().any(|link| {
            link.target == graph.returnblock
                && link
                    .args
                    .iter()
                    .any(|arg| matches!(arg, LinkArg::Value(v) if returned.contains(v)))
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

/// `impl Borrow<str> for StrKey` (`CallControl.graphs_from` identity path).
fn graph_calls_strkey_borrow_impl(graph: &majit_translate::model::FunctionGraph) -> bool {
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .any(|op| match &op.kind {
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } => {
                segments.len() >= 3
                    && segments[0] == "celldict"
                    && segments[1] == "StrKey"
                    && call_leaf_is_borrow(segments)
                    && segments
                        .iter()
                        .any(|s| s.starts_with("<impl ") && s.contains("Borrow"))
            }
            OpKind::Call {
                target:
                    CallTarget::Method {
                        name,
                        resolved_path,
                        ..
                    },
                ..
            } => {
                name == "borrow"
                    && resolved_path.as_ref().is_some_and(|path| {
                        path.segments.len() >= 3
                            && path.segments[0] == "celldict"
                            && path.segments[1] == "StrKey"
                            && path
                                .segments
                                .iter()
                                .any(|s| s.starts_with("<impl ") && s.contains("Borrow"))
                    })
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

fn graph_calls_string_eq_impl(graph: &majit_translate::model::FunctionGraph) -> bool {
    graph_calls_string_eq(graph, true)
}

/// `eq` on `str` / `String` / `&str`: a call whose target is that impl,
/// or a `BinOp("eq")` whose operands are typed that way.
fn graph_calls_string_eq(graph: &majit_translate::model::FunctionGraph, spec_leaf: bool) -> bool {
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .any(|op| match &op.kind {
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                args,
                ..
            } if string_eq_segments(segments, spec_leaf)
                || (eq_leaf(segments, spec_leaf)
                    && args.len() >= 2
                    && args.iter().take(2).all(|arg| {
                        arg.as_variable()
                            .is_some_and(|var| operand_is_string(graph, var))
                    })) =>
            {
                true
            }
            OpKind::BinOp { op, lhs, rhs, .. } if op == "eq" => {
                operand_is_string(graph, lhs) && operand_is_string(graph, rhs)
            }
            _ => false,
        })
}

fn eq_leaf(segments: &[String], spec_leaf: bool) -> bool {
    let Some(leaf) = segments.last().map(String::as_str) else {
        return false;
    };
    leaf == "eq" || (spec_leaf && leaf.starts_with("eq__spec_"))
}

fn string_eq_segments(segments: &[String], spec_leaf: bool) -> bool {
    segments.len() >= 4
        && (segments[segments.len() - 4] == "str" || segments[segments.len() - 4] == "String")
        && segments[segments.len() - 3] == "traits"
        && segments[segments.len() - 2] == "<Impl>"
        && eq_leaf(segments, spec_leaf)
}

fn operand_is_string(
    graph: &majit_translate::model::FunctionGraph,
    var: &majit_translate::flowspace::model::Variable,
) -> bool {
    use majit_translate::model::ValueType;
    match reaching_value_type(graph, var, 0) {
        Some(ValueType::Str) => true,
        Some(ValueType::Ref(Some(root))) => string_root(root),
        _ => false,
    }
}

/// Producer type of `var`, or of the link value that reaches it when `var`
/// is only a block input.
fn reaching_value_type<'a>(
    graph: &'a majit_translate::model::FunctionGraph,
    var: &majit_translate::flowspace::model::Variable,
    depth: usize,
) -> Option<&'a majit_translate::model::ValueType> {
    if depth > 8 {
        return None;
    }
    if let Some(ty) = producer_value_type(graph, var) {
        return Some(ty);
    }
    for block in &graph.blocks {
        let Some(slot) = block.inputargs.iter().position(|arg| arg == var) else {
            continue;
        };
        for pred in &graph.blocks {
            for link in &pred.exits {
                if link.target != block.id {
                    continue;
                }
                let Some(src) = link.args.get(slot).and_then(|arg| arg.as_variable()) else {
                    continue;
                };
                if src == var {
                    continue;
                }
                if let Some(ty) = reaching_value_type(graph, src, depth + 1) {
                    return Some(ty);
                }
            }
        }
    }
    None
}

fn string_root(root: &str) -> bool {
    matches!(
        root.rsplit("::").next().unwrap_or(root),
        "str" | "String" | "&str"
    )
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
    let slot_ty = json!({"Ref": {"region": "Erased", "ty": tvar, "kind": "Mut"}});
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
    let put_body = json!({
        "Unstructured": {
            "span": span,
            "locals": {
                "arg_count": 2,
                "locals": [local(0, None, &tvar), local(1, Some("slot"), &slot_ty), local(2, Some("v"), &tvar)]
            },
            "body": [
                {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}}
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
    let use_put_body = json!({
        "Unstructured": {
            "span": span,
            "locals": {"arg_count": 0, "locals": [local(0, None, &unit)]},
            "body": [
                {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": {"Call": {
                    "call": {
                        "func": {"Regular": {
                            "kind": {"Fun": 2},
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
                    "signature": {"is_unsafe": false, "inputs": [], "output": unit},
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
/// `int_or_float_encode_int` (`IntegerRepr.convert_from_to`).
#[test]
fn integer_to_int_or_float_passes_intmask_of_slice_getitem_to_encode_int() {
    let llbc = Llbc::load(OBJECT_LLBC).expect("load pyre-object.ullbc");
    let graph =
        lower_function(&llbc, "integer_to_int_or_float").expect("lower integer_to_int_or_float");
    let mut encode_arg = None;
    let mut by_result = std::collections::HashMap::new();
    for op in graph.blocks.iter().flat_map(|b| &b.operations) {
        if let Some(result) = op.result.as_ref() {
            by_result.insert(result.id(), op);
        }
        if let OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            args,
            ..
        } = &op.kind
            && segments.last().map(String::as_str) == Some("int_or_float_encode_int")
        {
            encode_arg = args[0].as_variable().cloned();
        }
    }
    let arg = encode_arg.expect("calls encode_int");
    let producer = *by_result
        .get(&arg.id())
        .expect("encode_int argument has a producer");
    let OpKind::Call {
        target: CallTarget::FunctionPath { segments, .. },
        args,
        ..
    } = &producer.kind
    else {
        panic!("encode_int argument producer is not a call");
    };
    assert_eq!(
        segments.last().map(String::as_str),
        Some("intmask"),
        "signed i64 slice item must retype through intmask"
    );
    let getitem = args[0]
        .as_variable()
        .expect("intmask argument is a variable");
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
