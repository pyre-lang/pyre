//! A call that returns a non-byte raw scalar pointer uses the integer
//! bank. `history.py` `getkind` banks a raw `Ptr` as `int`, and
//! `pygraph_initial_block` already records that parameter as `Int`.
//! `CallControl::getcalldescr` compares the two.
//!
//! `IntArray::base` and `FloatArray::base` return an interior
//! `*mut i64` / `*mut f64` (`rffi` raw `Ptr`, `getkind` `'int'`). The
//! GC block is `IntArray.block` / `FloatArray.block`. An integer cast
//! to a non-byte raw scalar stays in the int bank.
//!
//! A byte pointer is `int`: `*mut u8` is `rffi.CCHARP`, and
//! `history.py` `getkind` banks every raw `Ptr` as `int`.
//! `llmemory.GCREF` (`*mut GCREFOpaque`) is `ref`.
//!
//! A call that passes `&` / `&mut` of a function-local primitive into a
//! raw scalar-pointer parameter uses one Char-varsize cell for that
//! local's storage scope (`scoped_alloc` / `OS_RAW_MALLOC_VARSIZE_CHAR`).
//! Reads are `raw_load`, writes `raw_store`, and the address is the cell
//! pointer. A residual `&T` of a parameter or field uses one extra
//! Char-varsize cell for the enclosing function (`ScopedAlloc` of caller
//! storage), freed on every modeled exit. A raw `*const T` of a
//! parameter or projection still materializes a per-call `Tuple<i64>`
//! address (`RawMalloc` / `RawStore` / `RawFree`).
//! `history.py` `getkind` banks that parameter as `int`, and `Rvalue::Ref`
//! of a non-cell aliases the pointee word.
//! Two borrows of one place share that address. A raw pointer of that
//! place uses the same address. A raw pointer of another primitive
//! place (`&raw mut other`) is a second address. A raw pointer with no
//! referent is not lowered. A raw pointer taken while its local is still clean reloads
//! a later store of the address, including through a callee that
//! returns that load and through a field that holds the pointer. A
//! borrow of a field or a constant index names that path
//! (`place_referent`), so a later store into the leaf is visible
//! through the pointer. Drop glue sees a field referent lifted from
//! the dropped place (`dropped_address`). A
//! cast keeps that name only when the destination pointee still
//! covers the source (`cast_covers_referent_pointee`). A nested field
//! store refolds its parents. A constant index is a
//! `const_expr_literal`. A mutable raw parameter
//! copies the written word back into the borrowed place, including a
//! field projection. An address-sized integer whose provenance is the
//! spilled place is passed that same pointer
//! (`attach_aliasing_raw_arguments`). A pointer packed into a tuple,
//! struct, or array stays on the caller's place
//! (`local_hides_spill_alias`), so that call stays unlowered. An
//! address-sized integer that is a call result, arithmetic, or
//! `pair.0` stays unlowered (`spill_address_source`). A parameter that
//! is a plain integer stays the caller's value (`hash_known`). An
//! integer literal still lowers. `[q; N]` keeps `q`'s
//! referent on each element (`repeat_slots`). A union folds that
//! referent onto the local (`rvalue_referent`); its fields overlap, so
//! they are not split (`aggregate_slots`). A store through an index
//! that is not a constant stays unlowered when the value or a cleared
//! element names a place (`untracked_projection_carries_referent`).
//! Drop glue refolds a lifted child into its parent
//! (`lift_referent_field`). A call result keeps the callee's fields
//! and a direct return (`AddressEscape`). Several null checks stay
//! the same branch (`callee_returns_spill_address`). The return
//! summary is taken after the join settles
//! (`unstructured_address_escape`), so a return block above the
//! assignment still sees that assignment. A block that becomes
//! reachable after its own turn still runs (`join_reached`), so a
//! later null return keeps the pointer from staying direct.
//! `Len` of a fixed array is the
//! const generic. `Len` of a slice is the length recorded for that
//! slice (`rvalue_length_metadata`). A call that returns the spill
//! address is not lowered: the free would run before the caller
//! dereferences it.

use crate::common;

use common::{
    INTERPRETER_LLBC, MODULE_LLBC, OBJECT_LLBC, RLIB_LLBC, load_llbc, load_llbc_if_present,
    lower_named, with_shared_lowering,
};
use majit_charon_reader::{FunDecl, Llbc, TypeDeclSrc};
use majit_translate::front::mir::build_semantic_program_from_llbc;
use majit_translate::{
    CallPath, ErrorCarrierSpec, HostStaticAddrs,
    call::CallControl,
    codewriter::codewriter::CodeWriter,
    codewriter::jtransform::{GraphTransformConfig, Transformer},
    flatten::{FlatOp, RegKind, Register, SSARepr},
    flowspace::model::ConstValue,
    format::format_assembler,
    front::llbc_hints::harvest_immutable_fields_from_llbcs,
    front::mir::{
        LowerError, discover_fnptr_field_families, lower_fun_decl, lower_function,
        lower_function_with_static_addrs,
    },
    jitcode::JitCode,
    model::{
        CallTarget, ConcreteType, FunctionGraph, IndirectFamilyKey, LinkArg, OpKind,
        SpaceOperation, ValueType, cast_instance_root,
    },
    translator::rtyper::lltypesystem::lltype::{GcKind, LowLevelType, PtrTarget},
};
use serde_json::{Value, json};

const CORPUS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../charon-corpus/corpus.ullbc");

fn defining_op<'a>(
    graph: &'a FunctionGraph,
    var: &majit_translate::flowspace::model::Variable,
) -> Option<&'a OpKind> {
    graph.blocks.iter().find_map(|block| {
        block
            .operations
            .iter()
            .find_map(|op| (op.result.as_ref() == Some(var)).then_some(&op.kind))
    })
}

fn root_op<'a>(
    graph: &'a FunctionGraph,
    var: &majit_translate::flowspace::model::Variable,
) -> Option<&'a OpKind> {
    let mut current = var.clone();
    for _ in 0..32 {
        if let Some(op) = defining_op(graph, &current) {
            return Some(op);
        }
        let mut next = None;
        for block in &graph.blocks {
            let Some(slot) = block.inputargs.iter().position(|arg| arg == &current) else {
                continue;
            };
            for pred in &graph.blocks {
                for exit in &pred.exits {
                    if exit.target == block.id
                        && let Some(src) = exit.args.get(slot).and_then(LinkArg::as_variable)
                        && src != &current
                    {
                        next = Some(src.clone());
                    }
                }
            }
        }
        current = next?;
    }
    None
}

fn returned_var(graph: &FunctionGraph) -> majit_translate::flowspace::model::Variable {
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.exits)
        .find(|link| link.target == graph.returnblock)
        .and_then(|link| link.args.first())
        .and_then(LinkArg::as_variable)
        .cloned()
        .unwrap_or_else(|| panic!("{} does not return a variable", graph.name))
}

fn call_leaf(target: &CallTarget) -> Option<&str> {
    match target {
        CallTarget::FunctionPath { segments, .. } => segments.last().map(String::as_str),
        CallTarget::Method { name, .. } => Some(name.as_str()),
        _ => None,
    }
}

/// Residual generic calls name `leaf__inst_<types>`
/// (`residual_generic_fun_segments` / `template_callable_leaf`).
fn callable_leaf_stem(leaf: &str) -> &str {
    match leaf.split_once("__inst_") {
        Some((stem, rest)) if !stem.is_empty() && !rest.is_empty() => stem,
        _ => leaf,
    }
}

fn ops(graph: &FunctionGraph) -> impl Iterator<Item = &SpaceOperation> {
    graph.blocks.iter().flat_map(|block| &block.operations)
}

fn call_result(kind: &OpKind) -> Option<(&ValueType, Option<&str>)> {
    match kind {
        OpKind::Call {
            result_ty, target, ..
        } => Some((result_ty, call_leaf(target))),
        OpKind::IndirectCall { result_ty, .. } => Some((result_ty, None)),
        _ => None,
    }
}

/// `name_path` renders every inherent impl as `<Impl>`, so
/// `ActionFlag::ticker_addr` and `SpaceActionFlag::ticker_addr` share one
/// suffix. The impl segment's `Self` type is the receiver.
fn receiver_path(llbc: &Llbc, fd: &FunDecl) -> Option<String> {
    let id = fd.item_meta.name.iter().find_map(|seg| {
        seg.impl_ty_skip_binder()
            .and_then(|value| value.get("Deduplicated"))
            .and_then(|value| value.as_u64())
    })?;
    let def_id = llbc.dedup_to_adt_def_id(id)?;
    Some(llbc.type_by_id(def_id)?.item_meta.name_path())
}

fn find_method<'a>(llbc: &'a Llbc, leaf: &str, owner: &str) -> &'a FunDecl {
    let suffix = format!("::{leaf}");
    let owner_suffix = format!("::{owner}");
    llbc.iter_local_fns()
        .find(|fd| {
            fd.item_meta.name_path_str().ends_with(&suffix)
                && receiver_path(llbc, fd)
                    .is_some_and(|path| path == owner || path.ends_with(&owner_suffix))
        })
        .unwrap_or_else(|| panic!("missing {owner}::{leaf}"))
}

fn find_exact<'a>(llbc: &'a Llbc, path: &str) -> &'a FunDecl {
    llbc.iter_local_fns()
        .find(|fd| fd.item_meta.name_path_str() == path)
        .unwrap_or_else(|| panic!("missing {path}"))
}

fn call_results_named<'a>(graph: &'a FunctionGraph, leaf: &str) -> Vec<&'a ValueType> {
    ops(graph)
        .filter_map(|op| {
            let (ty, name) = call_result(&op.kind)?;
            (name == Some(leaf)).then_some(ty)
        })
        .collect()
}

fn assert_returned_call(graph: &FunctionGraph, leaf: &str) {
    match root_op(graph, &returned_var(graph)).and_then(call_result) {
        Some((ValueType::Int, Some(got))) if got == leaf => {}
        other => panic!(
            "{} must return an int `{leaf}` call, got {other:?}",
            graph.name
        ),
    }
}

#[test]
fn call_returned_raw_scalar_pointer_is_int() {
    let llbc = load_llbc(INTERPRETER_LLBC);
    common::with_shared_lowering(llbc, |context| {
        let inner = lower_fun_decl(context, find_method(llbc, "ticker_addr", "ActionFlag"))
            .expect("lower ActionFlag::ticker_addr");
        assert_returned_call(&inner, "as_ptr");

        let producer = lower_fun_decl(context, find_method(llbc, "ticker_addr", "SpaceActionFlag"))
            .expect("lower SpaceActionFlag::ticker_addr");
        assert_returned_call(&producer, "ticker_addr");
    });
}

fn mapdict_fns<'a>(llbc: &'a Llbc, leaf: &str) -> Vec<&'a FunDecl> {
    let suffix = format!("::{leaf}");
    llbc.iter_local_fns()
        .filter(|fd| {
            let path = fd.item_meta.name_path_str();
            path.ends_with(&suffix) && path.contains("mapdict")
        })
        .collect()
}

fn mapdict_access_fns<'a>(llbc: &'a Llbc, field: &str) -> Vec<&'a FunDecl> {
    let suffix = format!("::{field}");
    llbc.iter_local_fns()
        .filter(|fd| {
            let path = fd.item_meta.name_path_str();
            path.ends_with(&suffix) && path.contains("MAPDICT_ACCESS")
        })
        .collect()
}

fn graph_reads_map_gcref(graph: &FunctionGraph) -> bool {
    ops(graph).any(|op| {
        matches!(
            &op.kind,
            OpKind::FieldRead {
                field,
                ty: ValueType::Ref(_),
                ..
            } if field.name == "map"
        )
    })
}

fn graph_has_fnptr_slot_dispatch(graph: &FunctionGraph, field: &str) -> bool {
    ops(graph).any(|op| {
        matches!(
            &op.kind,
            OpKind::IndirectCall {
                family_key: Some(IndirectFamilyKey::FnPtrField { field_name, .. }),
                ..
            } if field_name == field
        )
    })
}

#[test]
fn mapdict_get_reads_map_field_as_ref() {
    let object = load_llbc(OBJECT_LLBC);
    common::with_shared_lowering(object, |context| {
        let loads = mapdict_fns(object, "mapdict_typed_load_map");
        assert!(
            !loads.is_empty(),
            "mapdict_typed_load_map is in pyre-object LLBC"
        );
        for fd in loads {
            let graph = lower_fun_decl(context, fd)
                .unwrap_or_else(|err| panic!("lower {}: {err}", fd.item_meta.name_path_str()));
            assert!(
                graph_has_fnptr_slot_dispatch(&graph, "get_map"),
                "{} dispatches through the get_map slot",
                graph.name
            );
            assert!(
                !graph_has_word_to_map_class_cast(&graph),
                "{} must not cast a word to AbstractAttribute",
                graph.name
            );
        }
    });

    let mut saw_map = false;
    for llbc_path in [OBJECT_LLBC, INTERPRETER_LLBC] {
        let llbc = load_llbc(llbc_path);
        common::with_shared_lowering(llbc, |ctx| {
            let gets = mapdict_access_fns(&llbc, "get_map");
            for fd in gets {
                let graph = lower_fun_decl(&ctx, fd)
                    .unwrap_or_else(|err| panic!("lower {}: {err}", fd.item_meta.name_path_str()));
                if graph_reads_map_gcref(&graph) {
                    saw_map = true;
                }
            }
        });
    }
    assert!(saw_map, "per-carrier get_map FieldReads the map GCREF");
}

/// `IntArray::base` / `FloatArray::base` collapse onto the GC block
/// header (`l.items`). `history.py` `getkind` of a GC pointer is `ref`.
/// The spelled `*mut i64` / `*mut f64` interior is `rffi.cast` after
/// the call (`lltype.py` `cast_ptr_to_int` then `cast_int_to_ptr`) so
/// `ann_direct_ptradd` sees `SomePtr`. This test previously asserted
/// the dest-spelling deviation (`getkind` int on that CALL).
#[test]
fn typed_array_base_call_stays_int() {
    let llbc = load_llbc(OBJECT_LLBC);
    common::with_shared_lowering(llbc, |context| {
        for path in [
            "pyre_object::int_array::<Impl>::index",
            "pyre_object::float_array::<Impl>::index",
        ] {
            let graph = lower_fun_decl(context, find_exact(llbc, path)).unwrap_or_else(|err| {
                panic!("lower {path}: {err}");
            });
            let bases = call_results_named(&graph, "base");
            assert!(
                !bases.is_empty(),
                "{path} must call base, ops in {}",
                graph.name
            );
            assert!(
                bases.iter().all(|ty| matches!(ty, ValueType::Ref(_))),
                "{path} base() is the GcArray header (`getkind` ref), got {bases:?}"
            );
            let leaves: Vec<_> = ops(&graph)
                .filter_map(|op| call_result(&op.kind).and_then(|(_, leaf)| leaf))
                .collect();
            assert!(
                leaves.contains(&"cast_int_to_ptr"),
                "{path} must rffi.cast the header onto CArrayPtr, got {leaves:?}"
            );
        }
    });
}

#[test]
fn integer_cast_to_raw_scalar_stays_int() {
    let llbc = load_llbc(MODULE_LLBC);
    common::with_shared_lowering(llbc, |context| {
        let graph = lower_fun_decl(context, find_method(llbc, "as_ptr", "HashStateStorage"))
            .expect("lower HashStateStorage::as_ptr");
        let leaves: Vec<_> = ops(&graph)
            .filter_map(|op| call_result(&op.kind).and_then(|(_, leaf)| leaf))
            .collect();
        assert!(
            leaves.contains(&"cast_ptr_to_int"),
            "the field address still crosses into the integer, got {leaves:?}"
        );
        assert!(
            !leaves.contains(&"cast_int_to_ptr"),
            "usize as *const usize stays in the int bank, got {leaves:?} in {}",
            graph.name
        );
        match root_op(&graph, &returned_var(&graph)) {
            Some(OpKind::BinOp { result_ty, .. })
                if matches!(result_ty, ValueType::Int | ValueType::Unsigned) => {}
            // `rarithmetic.py` `intmask`: usize arithmetic is Unsigned, the
            // `*const usize` return is the Signed address word
            // (`history.py` `getkind` of a raw Ptr).
            Some(OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                result_ty,
                ..
            }) if segments.last().map(String::as_str) == Some("intmask")
                && matches!(result_ty, ValueType::Int | ValueType::Unsigned) => {}
            other => panic!(
                "{} must return the aligned integer word, got {other:?}",
                graph.name
            ),
        }

        let widened = lower_fun_decl(context, find_method(llbc, "as_mut_ptr", "HashStateStorage"))
            .expect("lower HashStateStorage::as_mut_ptr");
        assert_returned_call(&widened, "as_ptr");
    });
}

/// `HashStateStorage.words` is `[usize; N]`. Charon spells that as a
/// `Value`-wrapped `Array` whose item is interned `Deduplicated` usize.
/// `history.py` `getkind` has no kind for a `FixedSizeArray` value; the
/// fill of `[0; N]` (`lltype.FixedSizeArray` items) is that integer.
/// A `Ref` field against an `Int` fill panics in
/// `jtransform.py` `rewrite_op_setfield`.
#[test]
fn hashlib_copy_repeat_fill_matches_words_item_kind() {
    let llbc = load_llbc(MODULE_LLBC);
    common::with_shared_lowering(llbc, |context| {
        let graph = lower_fun_decl(context, find_method(llbc, "copy", "W_HashState"))
            .expect("lower W_HashState::copy");
        let word_writes: Vec<&ValueType> = ops(&graph)
            .filter_map(|op| match &op.kind {
                OpKind::FieldWrite { field, ty, .. } if field.name == "words" => Some(ty),
                _ => None,
            })
            .collect();
        assert!(
            !word_writes.is_empty(),
            "copy writes HashStateStorage.words"
        );
        assert!(
            word_writes
                .iter()
                .all(|ty| matches!(ty, ValueType::Int | ValueType::Unsigned)),
            "words is a scalar FixedSizeArray item, got {word_writes:?}"
        );
    });
}

#[test]
fn sizehint_i64_cast_stays_gcarray_write() {
    let llbc = load_llbc(OBJECT_LLBC);
    let graph = lower_named(llbc, "pyre_object::listobject::set_sizehint_state_value")
        .expect("lower set_sizehint_state_value");
    let raw_stores = ops(&graph)
        .filter(|op| matches!(op.kind, OpKind::RawStore { .. }))
        .count();
    assert_eq!(
        raw_stores, 0,
        "set_sizehint_state_value must keep the GcArray write"
    );
    let ptr_to_int = call_results_named(&graph, "cast_ptr_to_int");
    assert!(
        ptr_to_int.is_empty(),
        "*mut u8 as *mut i64 must not become cast_ptr_to_int, got {ptr_to_int:?}"
    );
    assert!(
        ops(&graph).any(|op| {
            matches!(
                &op.kind,
                OpKind::ArrayWrite {
                    item_ty: ValueType::Int,
                    array_type_id: Some(array_type_id),
                    array: _,
                    ..
                } if array_type_id == "[i64]"
            )
        }),
        "set_sizehint_state_value must write GcArray(Signed)"
    );
}

#[test]
fn call_returned_gcref_stays_ref() {
    let llbc = load_llbc(OBJECT_LLBC);
    let graph = lower_named(llbc, "gc_hook::try_gc_alloc_young_nonmoving_raw")
        .expect("lower try_gc_alloc_young_nonmoving_raw");
    let gcref_calls: Vec<_> = ops(&graph)
        .filter_map(|op| call_result(&op.kind))
        .filter(|(_, leaf)| *leaf == Some("try_gc_alloc_stable_raw"))
        .map(|(ty, _)| ty.clone())
        .collect();
    assert!(
        !gcref_calls.is_empty(),
        "try_gc_alloc_young_nonmoving_raw must call try_gc_alloc_stable_raw, ops in {}",
        graph.name
    );
    assert!(
        gcref_calls.iter().all(|ty| matches!(ty, ValueType::Ref(_))),
        "GCREF call result is ref (`llmemory.GCREF`), got {gcref_calls:?} in {}",
        graph.name
    );
}

/// Front-end: `map_terminator` loads `AbstractAttribute.terminator`
/// and `map_terminator_w_cls` loads `Terminator.w_cls` as GCREF field
/// reads (`getfield_gc_r`). Per-carrier `getclass` calls that helper
/// (`BaseUserClassMapdict.getclass`). The parent is first-field-inlined
/// (`GcStruct._first_struct`); a downcast (`cast_pointer`) keeps the
/// object start. `jtransform.py rewrite_op_getfield` marks `w_cls` pure
/// from `_immutable_fields_`.
#[test]
fn map_terminator_w_cls_is_gc_field_read_from_object_start() {
    let llbc = load_llbc(OBJECT_LLBC);
    common::with_shared_lowering(llbc, |context| {
        let ranks = harvest_immutable_fields_from_llbcs(std::slice::from_ref(llbc));
        assert!(
            ranks.get("Terminator").is_some_and(|fields| {
                fields.iter().any(|(name, _)| name == "w_cls")
                    && fields.iter().any(|(name, _)| name == "allow_unboxing")
            }),
            "harvested _immutable_fields_ for Terminator: {:?}",
            ranks.get("Terminator")
        );
        assert!(
            ranks
                .get("AbstractAttribute")
                .is_some_and(|fields| fields.iter().any(|(name, _)| name == "terminator")),
            "harvested _immutable_fields_ for AbstractAttribute: {:?}",
            ranks.get("AbstractAttribute")
        );
        let mut saw_terminator = false;
        let mut saw_w_cls = false;
        let mut saw_terminator_gcref = false;
        let mut saw_w_cls_gcref = false;
        let mut saw_pure_w_cls = false;
        let mut saw_raw_overlay = false;
        let mut helper_has_cast_ptr_to_int = false;
        let mut helper_has_cast_int_to_ptr = false;
        for leaf in [
            "map_terminator",
            "map_terminator_w_cls",
            "instance_getclass",
        ] {
            let fns = mapdict_fns(llbc, leaf);
            assert!(!fns.is_empty(), "{leaf} is in pyre-object LLBC");
            for fd in fns {
                let graph = lower_fun_decl(context, fd)
                    .unwrap_or_else(|err| panic!("lower {}: {err}", fd.item_meta.name_path_str()));
                let is_helper = leaf == "map_terminator_w_cls";
                for op in ops(&graph) {
                    if let OpKind::Call {
                        target: CallTarget::FunctionPath { segments, .. },
                        args,
                        ..
                    } = &op.kind
                    {
                        let last = segments.last().map(String::as_str);
                        if is_helper && last == Some("cast_ptr_to_int") {
                            helper_has_cast_ptr_to_int = true;
                        }
                        if is_helper && last == Some("cast_int_to_ptr") {
                            helper_has_cast_int_to_ptr = true;
                        }
                        if (last == Some("cast_int_to_ptr") || last == Some("cast_pointer"))
                            && args.len() == 2
                            && let LinkArg::Const(c) = &args[0]
                            && let ConstValue::LowLevelType(ll) = &c.value
                            && let LowLevelType::Ptr(ptr) = ll.as_ref()
                            && let PtrTarget::Struct(st) = &ptr.TO
                            && st._gckind == GcKind::Raw
                        {
                            saw_raw_overlay = true;
                        }
                    }
                    if is_helper && let OpKind::UnaryOp { op: unop, .. } = &op.kind {
                        if unop == "cast_ptr_to_int" {
                            helper_has_cast_ptr_to_int = true;
                        }
                        if unop == "cast_int_to_ptr" {
                            helper_has_cast_int_to_ptr = true;
                        }
                    }
                    if let OpKind::FieldRead { field, ty, .. } = &op.kind {
                        if field.name == "terminator" {
                            saw_terminator = true;
                            if matches!(ty, ValueType::Ref(_)) {
                                saw_terminator_gcref = true;
                            }
                        }
                        if field.name == "w_cls" {
                            saw_w_cls = true;
                            if matches!(ty, ValueType::Ref(_)) {
                                saw_w_cls_gcref = true;
                            }
                        }
                    }
                }
                let mut cc = CallControl::new();
                for (owner, fields) in &ranks {
                    for (name, rank) in fields {
                        cc.set_layout_field_rank(owner, name, *rank);
                    }
                }
                let out = Transformer::new(&GraphTransformConfig::default())
                    .with_callcontrol(&mut cc)
                    .transform(&graph);
                for op in ops(&out.graph) {
                    if let OpKind::FieldRead { field, pure, .. } = &op.kind
                        && field.name == "w_cls"
                        && *pure
                    {
                        saw_pure_w_cls = true;
                    }
                }
            }
        }
        assert!(
            !saw_raw_overlay,
            "map_terminator_w_cls is a GC field read, not a raw overlay"
        );
        assert!(
            !helper_has_cast_ptr_to_int,
            "map_terminator_w_cls has no cast_ptr_to_int"
        );
        assert!(
            !helper_has_cast_int_to_ptr,
            "map_terminator_w_cls has no cast_int_to_ptr"
        );
        assert!(saw_terminator, "FieldRead of terminator");
        assert!(saw_terminator_gcref, "terminator FieldRead is GCREF");
        assert!(saw_w_cls, "FieldRead of w_cls");
        assert!(saw_w_cls_gcref, "w_cls FieldRead is GCREF");
        assert!(
            saw_pure_w_cls,
            "jtransform rewrite_op_getfield marks w_cls as pure getfield_gc_r"
        );
    });
}

fn is_mapdict_node_leaf(root: &str) -> bool {
    root.contains("mapdict")
        && matches!(
            root.rsplit("::").next(),
            Some("AbstractAttribute" | "Terminator" | "PlainAttribute" | "UnboxedPlainAttribute")
        )
}

fn is_w_root(root: &str) -> bool {
    root.rsplit("::").next() == Some("PyObject")
}

fn field_read_result<'a>(
    graph: &'a FunctionGraph,
    field: &str,
) -> Option<&'a majit_translate::flowspace::model::Variable> {
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .find_map(|op| match &op.kind {
            OpKind::FieldRead { field: descr, .. } if descr.name == field => op.result.as_ref(),
            _ => None,
        })
}

fn field_read_ty<'a>(graph: &'a FunctionGraph, field: &str) -> Option<&'a ValueType> {
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .find_map(|op| match &op.kind {
            OpKind::FieldRead {
                field: descr, ty, ..
            } if descr.name == field => Some(ty),
            _ => None,
        })
}

fn recast_of_var_is_w_root(
    graph: &FunctionGraph,
    var: &majit_translate::flowspace::model::Variable,
) -> bool {
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .any(|op| {
            let Some(root) = cast_instance_root(&op.kind) else {
                return false;
            };
            if !is_w_root(root) {
                return false;
            }
            match &op.kind {
                OpKind::Call { args, .. } => args
                    .first()
                    .and_then(LinkArg::as_variable)
                    .is_some_and(|operand| operand == var),
                _ => false,
            }
        })
}

/// `w_none` reads a `OnceLock<usize>` whose refs row is the interned
/// object. The `as PyObjectRef` dest is `Bookkeeper.immutablevalue` of
/// that prebuilt `W_Root`, so the ConstRefAddr is narrowed onto
/// `pyobject::PyObject` rather than left as `SomePtr(GCREF)`.
#[test]
fn prebuilt_none_singleton_narrows_to_w_root() {
    let llbc = load_llbc(OBJECT_LLBC);
    let addr = 0x1234_5678;
    let refs = [("noneobject::NONE_SINGLETON", addr)];
    let graph = lower_function_with_static_addrs(
        llbc,
        "pyre_object::noneobject::w_none",
        HostStaticAddrs {
            refs: &refs,
            ..Default::default()
        },
    )
    .expect("lower w_none");
    assert!(
        graph
            .blocks
            .iter()
            .flat_map(|block| &block.operations)
            .any(|op| matches!(&op.kind, OpKind::ConstRefAddr(value) if *value == addr)),
        "w_none keeps the registered prebuilt address"
    );
    match root_op(&graph, &returned_var(&graph)) {
        Some(kind) if cast_instance_root(kind).is_some_and(is_w_root) => {}
        other => panic!("w_none must return a pyobject::PyObject recast, got {other:?}"),
    }
}

/// GC-owner `Terminator.w_cls` is `PyObjectRef`. `InstanceRepr.getfield`
/// (`rclass.py`) is already SomeInstance of `pyobject::PyObject`, so
/// `instance_getclass` merges it with `(*obj).w_class`. Overlay
/// `SomePtr.getattr` plus `cast_base_ptr_to_instance` is the raw-owner
/// path (`lltype.py` `ann_cast_opaque_ptr`); mapdict nodes are GC.
#[test]
fn map_terminator_w_cls_narrows_to_w_root() {
    let llbc = load_llbc(OBJECT_LLBC);
    common::with_shared_lowering(llbc, |context| {
        let mut saw = false;
        let mut seen = Vec::new();
        for leaf in ["map_terminator_w_cls", "instance_getclass"] {
            let fns = mapdict_fns(&llbc, leaf);
            assert!(!fns.is_empty(), "{leaf} is in pyre-object LLBC");
            for fd in fns {
                let graph = lower_fun_decl(&context, fd)
                    .unwrap_or_else(|err| panic!("lower {}: {err}", fd.item_meta.name_path()));
                if let Some(ty) = field_read_ty(&graph, "w_cls") {
                    seen.push(ty.clone());
                    if let ValueType::Ref(Some(root)) = ty
                        && is_w_root(root)
                    {
                        saw = true;
                        if let Some(w_cls) = field_read_result(&graph, "w_cls") {
                            assert!(
                                !recast_of_var_is_w_root(&graph, w_cls),
                                "GC-owner w_cls FieldRead is already pyobject::PyObject"
                            );
                        }
                    }
                }
            }
        }
        assert!(
            saw,
            "FieldRead of w_cls is already pyobject::PyObject, got {seen:?}"
        );
    });
}

fn operand_is_word(graph: &FunctionGraph, arg: &LinkArg) -> bool {
    match arg {
        LinkArg::Const(c) => matches!(c.value, ConstValue::Int(_) | ConstValue::UInt(_)),
        _ => arg
            .as_variable()
            .is_some_and(|var| var_is_word(graph, var, 0)),
    }
}

fn var_is_word(
    graph: &FunctionGraph,
    var: &majit_translate::flowspace::model::Variable,
    depth: usize,
) -> bool {
    if depth > 32 {
        return false;
    }
    match root_op(graph, var) {
        Some(OpKind::Hint { value, .. }) => var_is_word(graph, value, depth + 1),
        Some(OpKind::Call { result_ty, .. }) => {
            matches!(result_ty, ValueType::Int | ValueType::Unsigned)
        }
        Some(OpKind::FieldRead { ty, .. }) => {
            matches!(ty, ValueType::Int | ValueType::Unsigned)
        }
        Some(OpKind::GcLoadIndexed { item_ty, .. }) => {
            matches!(item_ty, ValueType::Int | ValueType::Unsigned)
        }
        Some(OpKind::ConstInt(_) | OpKind::ConstUInt(_)) => true,
        _ => false,
    }
}

fn graph_has_word_to_map_class_cast(graph: &FunctionGraph) -> bool {
    ops(graph).any(|op| {
        majit_translate::model::cast_instance_root(&op.kind).is_some_and(is_mapdict_node_leaf)
            && operand_is_word(
                graph,
                match &op.kind {
                    OpKind::Call { args, .. } => args.first().unwrap(),
                    _ => return false,
                },
            )
    })
}

/// `instance_getclass` dispatches through the type's `getclass` slot
/// (`ClassRepr.getclsfield` then `FunctionReprBase.call`). Per-carrier
/// `getclass` FieldReads the mixin `map` as a GCREF (`getfield_gc_r`).
#[test]
fn instance_getclass_loads_typed_mapref_field() {
    let llbc = load_llbc(OBJECT_LLBC);
    common::with_shared_lowering(llbc, |context| {
        let fns = mapdict_fns(llbc, "instance_getclass");
        assert!(!fns.is_empty(), "instance_getclass is in pyre-object LLBC");
        for fd in fns {
            let graph = lower_fun_decl(context, fd)
                .unwrap_or_else(|err| panic!("lower {}: {err}", fd.item_meta.name_path_str()));
            assert!(
                graph_has_fnptr_slot_dispatch(&graph, "getclass"),
                "{} dispatches through the getclass slot",
                graph.name
            );
            assert!(
                !graph_has_word_to_map_class_cast(&graph),
                "{} must not cast a word to AbstractAttribute",
                graph.name
            );
        }
    });

    let mut saw_map = false;
    for llbc_path in [OBJECT_LLBC, INTERPRETER_LLBC] {
        let artefact = load_llbc(llbc_path);
        common::with_shared_lowering(artefact, |ctx| {
            for fd in mapdict_access_fns(&artefact, "getclass") {
                let graph = lower_fun_decl(&ctx, fd)
                    .unwrap_or_else(|err| panic!("lower {}: {err}", fd.item_meta.name_path_str()));
                if graph_reads_map_gcref(&graph) {
                    saw_map = true;
                }
                assert!(
                    !graph_has_word_to_map_class_cast(&graph),
                    "{} must not cast a word to AbstractAttribute",
                    graph.name
                );
            }
        });
    }
    assert!(saw_map, "per-carrier getclass FieldReads the map GCREF");

    let interp = load_llbc(INTERPRETER_LLBC);
    common::with_shared_lowering(interp, |interp_ctx| {
        let terms = mapdict_fns(interp, "_get_mapdict_map");
        assert!(!terms.is_empty(), "_get_mapdict_map is in interpreter LLBC");
        for fd in terms {
            let graph = lower_fun_decl(interp_ctx, fd)
                .unwrap_or_else(|err| panic!("lower {}: {err}", fd.item_meta.name_path_str()));
            assert!(
                !graph_has_word_to_map_class_cast(&graph),
                "{} must not keep a word-operand AbstractAttribute cast",
                graph.name
            );
        }
    });
}

/// Nested `getclass` FunDecls stored in `mapdict_mixin_access!` consts
/// are family members (`FunctionReprBase.call` `c_graphs` /
/// `descs = list(s_pbc.descriptions)`). `_share_methods` stores one shared
/// FunDecl plus the `W_ObjectObject` `import_from_mixin` copy.
#[test]
fn mapdict_getclass_fnptr_family_includes_object_carrier() {
    let llbc = load_llbc(OBJECT_LLBC);
    let rows = discover_fnptr_field_families(&llbc);
    let getclass: Vec<&str> = rows
        .iter()
        .filter(|(path, field, _)| path == "mapdict::MapdictMixinAccess" && field == "getclass")
        .map(|(_, _, path)| path.as_str())
        .collect();
    assert_eq!(
        getclass.len(),
        2,
        "getclass family is shared + object copy: {getclass:?}"
    );
    // Members are registered_path_for_fun_decl: the FunDecl identity keeps the crate Ident.
    assert!(
        getclass
            .iter()
            .any(|path| *path == "pyre_object::mapdict::base_user_class_mapdict_getclass"),
        "shared getclass member path: {getclass:?}"
    );
    assert!(
        getclass.iter().any(|path| {
            *path == "pyre_object::objectobject::W_OBJECT_OBJECT_MAPDICT_ACCESS::getclass"
        }),
        "object getclass member path: {getclass:?}"
    );
    let get_map: Vec<&str> = rows
        .iter()
        .filter(|(path, field, _)| path == "mapdict::MapdictMixinAccess" && field == "get_map")
        .map(|(_, _, path)| path.as_str())
        .collect();
    assert!(!get_map.is_empty(), "get_map family members after harvest");
}

fn graph_ops_dump(graph: &FunctionGraph) -> String {
    graph
        .blocks
        .iter()
        .flat_map(|block| block.operations.iter())
        .map(|op| format!("{:?}", op.kind))
        .collect::<Vec<_>>()
        .join("\n")
}

fn graph_has_fnptr_field_indirect(graph: &FunctionGraph, field: &str) -> bool {
    graph.blocks.iter().any(|block| {
        block.operations.iter().any(|op| {
            matches!(
                &op.kind,
                OpKind::IndirectCall {
                    family_key: Some(IndirectFamilyKey::FnPtrField { field_name, .. }),
                    ..
                } if field_name == field
            )
        })
    })
}

/// Regular-path body: `IndirectCall` of `fastfunc_2`, or of the env field
/// whose harvested members are that same FunDecl set
/// (`FunctionReprBase.call` `s_pbc.descriptions`).
fn graph_indirect_shares_fnptr_family(
    graph: &FunctionGraph,
    rows: &[(String, String, String)],
    family: &[&str],
) -> bool {
    graph.blocks.iter().any(|block| {
        block.operations.iter().any(|op| {
            let OpKind::IndirectCall {
                family_key:
                    Some(IndirectFamilyKey::FnPtrField {
                        struct_path,
                        field_name,
                    }),
                ..
            } = &op.kind
            else {
                return false;
            };
            if field_name == "fastfunc_2" {
                return true;
            }
            rows.iter().any(|(path, field, member)| {
                path == struct_path && field == field_name && family.contains(&member.as_str())
            })
        })
    })
}

/// `gateway.py` `BuiltinCode2.fastcall_2` calls `self.fastfunc_2`. The
/// annotator PBC of that field is the FunDecl set stored by
/// `make_fastfunc`. The wrapper stays a graph call; the closure body
/// emits `indirect_call` with that family (`FunctionReprBase.call`
/// `vfn = hop.inputarg`, `CallControl.graphs_from`).
#[test]
fn builtin_code_fastcall_2_indirect_call_has_fastfunc_2_family() {
    let llbc = load_llbc(INTERPRETER_LLBC);
    let rows = discover_fnptr_field_families(&llbc);
    let family: Vec<&str> = rows
        .iter()
        .filter(|(path, field, _)| field == "fastfunc_2" && path.ends_with("BuiltinCode"))
        .map(|(_, _, path)| path.as_str())
        .collect();
    assert!(
        !family.is_empty(),
        "fastfunc_2 family is the stored FunDecl set: {rows:?}"
    );
    let graph = lower_named(llbc, "builtin_code_fastcall_2")
        .unwrap_or_else(|err| panic!("lower builtin_code_fastcall_2: {err}"));
    let wrapper_has_call = graph.blocks.iter().any(|block| {
        block
            .operations
            .iter()
            .any(|op| matches!(op.kind, OpKind::Call { .. }))
    });
    assert!(
        wrapper_has_call,
        "fastcall_2 keeps the wrapper as a graph call\n{}",
        graph_ops_dump(&graph)
    );
    assert!(
        !graph_has_fnptr_field_indirect(&graph, "fastfunc_2"),
        "fastcall_2 must not remap the wrapper to the inner Dynamic\n{}",
        graph_ops_dump(&graph)
    );
    let body_ids: Vec<u64> = llbc
        .iter_type_decls()
        .filter_map(|td| {
            let TypeDeclSrc::Closure(info) = &td.src else {
                return None;
            };
            td.item_meta
                .name_path_str()
                .contains("builtin_code_fastcall_2")
                .then_some(info.closure_body_id)?
        })
        .collect();
    assert!(
        !body_ids.is_empty(),
        "builtin_code_fastcall_2 owns a closure body"
    );
    let (saw, body_dump) = with_shared_lowering(llbc, |ctx| {
        let mut dump = String::new();
        let mut saw = false;
        for id in &body_ids {
            let Some(fd) = llbc.fn_by_id(*id) else {
                dump.push_str(&format!("missing FunDecl {id}\n"));
                continue;
            };
            dump.push_str(&format!("body {} {}\n", id, fd.item_meta.name_path_str()));
            match lower_fun_decl(ctx, fd) {
                Ok(body_graph) => {
                    if graph_indirect_shares_fnptr_family(&body_graph, &rows, &family) {
                        saw = true;
                    }
                    dump.push_str(&graph_ops_dump(&body_graph));
                    dump.push('\n');
                }
                Err(err) => dump.push_str(&format!("lower error: {err}\n")),
            }
        }
        (saw, dump)
    });
    assert!(
        saw,
        "closure body of fastcall_2 must IndirectCall the fastfunc_2 family\nwrapper:\n{}\nbody:\n{body_dump}",
        graph_ops_dump(&graph)
    );
}

fn residual_input_types(graph: &FunctionGraph) -> Vec<&ValueType> {
    let start = graph.block(graph.startblock);
    start
        .inputargs
        .iter()
        .filter_map(|arg| {
            start.operations.iter().find_map(|op| match &op.kind {
                OpKind::Input { ty, .. } if op.result.as_ref() == Some(arg) => Some(ty),
                _ => None,
            })
        })
        .collect()
}

fn is_int_bank(ty: &ValueType) -> bool {
    matches!(ty, ValueType::Int | ValueType::Unsigned)
}

#[test]
fn copy_string_to_raw_residual_keeps_gc_src_and_ccharp_dst() {
    // `rstr.py copy_string_to_raw` is residual (`oopspec` /
    // `copy_raw_to_string` `@jit.dont_look_inside`): GC string + raw
    // `CCHARP`. `jtransform.py rewrite_op_cast_ptr_to_adr` rejects a GC
    // source, so the Address conversion stays inside the residual.
    let Some(llbc) = load_llbc_if_present(RLIB_LLBC) else {
        return;
    };
    let copy = lower_named(llbc, "copy_string_to_raw").expect("lower copy_string_to_raw");
    let tys = residual_input_types(&copy);
    assert_eq!(tys.len(), 3, "copy_string_to_raw takes src, dst, length");
    assert!(
        matches!(tys[0], ValueType::Str),
        "src is the GC string (`rstr.py copy_string_to_raw`), got {:?}",
        tys[0]
    );
    assert!(
        is_int_bank(tys[1]),
        "dst is raw CCHARP (`getkind` int), got {:?}",
        tys[1]
    );
    assert!(is_int_bank(tys[2]), "length is Signed, got {:?}", tys[2]);

    let back = lower_named(llbc, "copy_raw_to_string").expect("lower copy_raw_to_string");
    let back_tys = residual_input_types(&back);
    assert_eq!(
        back_tys.len(),
        3,
        "copy_raw_to_string takes src, dst, length"
    );
    assert!(
        is_int_bank(back_tys[0]),
        "src is raw CCHARP (`rstr.py copy_raw_to_string`), got {:?}",
        back_tys[0]
    );
    assert!(
        matches!(back_tys[1], ValueType::Ref(_)),
        "dst is the GC string, got {:?}",
        back_tys[1]
    );
    assert!(
        is_int_bank(back_tys[2]),
        "length is Signed, got {:?}",
        back_tys[2]
    );

    let graph = lower_named(llbc, "str2charp").expect("str2charp must lower");
    assert!(
        ops(&graph).any(|op| match &op.kind {
            OpKind::Call { target, .. } => call_leaf(target) == Some("copy_string_to_raw"),
            _ => false,
        }),
        "str2charp residual-calls copy_string_to_raw (`rffi.py str2charp`)"
    );

    let from_raw = lower_named(llbc, "charpsize2str").expect("charpsize2str must lower");
    assert!(
        ops(&from_raw).any(|op| match &op.kind {
            OpKind::Call { target, .. } => call_leaf(target) == Some("copy_raw_to_string"),
            _ => false,
        }),
        "charpsize2str residual-calls copy_raw_to_string (`rffi.py charpsize2str`)"
    );
}

/// `IntArray::as_slice` is looked-inside `rlist.py` `ll_items`: the body
/// is a `[i64]` GcArray. The pair-slice `u64` token is the pointer word
/// of a residual fat slice and must not become FUNC.RESULT.
#[test]
fn int_array_as_slice_does_not_stamp_pair_slice_token() {
    let llbc = Llbc::load(OBJECT_LLBC).expect("pyre-object.ullbc is already extracted");
    let program = build_semantic_program_from_llbc(&llbc).expect("build object SemanticProgram");
    let func = program
        .functions
        .iter()
        .find(|func| {
            func.name == "as_slice" && func.self_ty_root.as_deref() == Some("int_array::IntArray")
        })
        .expect("IntArray::as_slice in SemanticProgram");
    assert_eq!(
        func.return_type.as_deref(),
        None,
        "looked-inside IntArray::as_slice FUNC.RESULT follows the CFG GcArray, \
         not the pair-slice u64 token; got {:?} trait_root={:?}",
        func.return_type,
        func.trait_root
    );
}

#[test]
fn set_strategy_add_key_ptr_returns_gcref() {
    let llbc = Llbc::load(OBJECT_LLBC).expect("pyre-object.ullbc is already extracted");
    let graph = lower_function(&llbc, "setobject::set_strategy_add_key_ptr")
        .expect("lower set_strategy_add_key_ptr");
    let ret = returned_var(&graph);
    let ty = match defining_op(&graph, &ret) {
        Some(OpKind::Call { result_ty, .. }) => result_ty,
        Some(OpKind::Input { ty, .. }) => ty,
        other => panic!(
            "set_strategy_add_key_ptr must return a GCREF word, got {other:?} in {}",
            graph.name
        ),
    };
    assert!(
        matches!(ty, ValueType::Ref(_)),
        "SetStrategy.add residual is GCREF (`llmemory.GCREF`), got {ty:?} in {}",
        graph.name
    );
}

#[test]
fn cast_into_ccharp_to_voidp_stays_int() {
    let llbc = Llbc::load(CORPUS).expect("load corpus.ullbc");
    let program = build_semantic_program_from_llbc(&llbc).expect("build corpus SemanticProgram");
    let func = program
        .functions
        .iter()
        .find(|func| func.name == "ccharp_to_voidp" && func.trait_root.is_some())
        .expect("CastCcharpToVoidP::ccharp_to_voidp in SemanticProgram");
    assert_eq!(
        func.return_type.as_deref(),
        Some("i64"),
        "rffi.VOIDP is int (`rffi.py VOIDP`); trait-method FUNC.RESULT must stamp i64, got {:?} trait_root={:?}",
        func.return_type,
        func.trait_root
    );
    let mut graph = func.graph().clone();
    graph.return_type = func.return_type.clone();
    let path = CallPath::from_segments(["charon_corpus", "ccharp_to_voidp"]);
    let mut callcontrol = CallControl::new();
    callcontrol.register_function_graph(path.clone(), graph.clone());
    let mut codewriter = CodeWriter::new();
    let jitcode = std::sync::Arc::new(JitCode::new("ccharp_to_voidp"));
    codewriter.transform_graph_to_jitcode(
        &graph,
        &path,
        &mut callcontrol,
        &GraphTransformConfig::default(),
        &jitcode,
        false,
        0,
    );
}

fn i64_ty() -> Value {
    json!({"Scalar": {"Integer": {"Signed": "I64"}}})
}

fn bool_ty() -> Value {
    json!({"Scalar": "Bool"})
}

fn u64_ty() -> Value {
    json!({"Scalar": {"Integer": {"Unsigned": "U64"}}})
}

fn u8_ty() -> Value {
    json!({"Scalar": {"Integer": {"Unsigned": "U8"}}})
}

fn u32_ty() -> Value {
    json!({"Scalar": {"Integer": {"Unsigned": "U32"}}})
}

fn usize_ty() -> Value {
    json!({"Scalar": {"Integer": {"Unsigned": "Usize"}}})
}

fn raw_ptr(pointee: &Value, kind: &str) -> Value {
    json!({"RawPtr": [pointee, kind]})
}

fn option_of(inner: &Value) -> Value {
    json!({"Adt": {
        "id": 0,
        "generics": {
            "regions": [],
            "types": [inner],
            "const_generics": [],
            "trait_refs": []
        }
    }})
}

fn nest_option(inner: Value, depth: usize) -> Value {
    let mut ty = inner;
    for _ in 0..depth {
        ty = option_of(&ty);
    }
    ty
}

fn borrow_ty(pointee: &Value, kind: &str) -> Value {
    json!({"Ref": ["Erased", pointee, kind]})
}

fn place(id: u64, ty: &Value) -> Value {
    json!({"kind": {"Local": id}, "ty": ty})
}

/// How `write_hash` passes local 2 into `sink_pair`.
enum Pass {
    /// `_b = &kind word`, then pass `_b`. `ret_local` is copied into the
    /// return slot after the call (`2` is the word, `1` is `flag`).
    Borrow { kind: &'static str, ret_local: u64 },
    /// Pass local 2 itself.
    Direct { ret_local: u64 },
    /// Copy the word, then pass `&mut` of the original, then return the copy.
    CopyThenMutBorrow,
    /// `_p = &raw mut word`, then pass `_p`.
    RawPtrOfLocal { ret_local: u64 },
    /// `_b = &mut word; _p = &raw mut *_b`, then pass `_p`.
    RawReborrow { ret_local: u64 },
    /// `_b = &mut word; _p = _b as *mut T`, then pass `_p`.
    CastMutToRaw { ret_local: u64 },
}

fn lower_probe(word_name: &str, word_ty: &Value, sink_param: &Value, pass: Pass) -> FunctionGraph {
    lower_probe_with(word_name, word_ty, sink_param, pass, false)
}

fn lower_probe_with(
    word_name: &str,
    word_ty: &Value,
    sink_param: &Value,
    pass: Pass,
    dont_look_inside: bool,
) -> FunctionGraph {
    lower_probe_cfg(
        word_name,
        word_ty,
        sink_param,
        pass,
        dont_look_inside,
        None,
        &[],
    )
}

fn type_var_q() -> Value {
    json!({"TypeVar": {"Bound": [0, 0]}})
}

fn pair_struct_ty() -> Value {
    json!({"Adt": {
        "id": 0,
        "generics": {"regions": [], "types": [], "const_generics": [], "trait_refs": []}
    }})
}

fn pair_struct_decl() -> Value {
    named_decl(
        0,
        &["probe", "Pair"],
        json!({"Struct": [
            field_decl("a", &i64_ty()),
            field_decl("b", &i64_ty()),
        ]}),
    )
}

fn lower_generic_q_probe(
    word_name: &str,
    word_ty: &Value,
    pass: Pass,
    dont_look_inside: bool,
    q_arg: &Value,
    type_decls: &[Value],
) -> FunctionGraph {
    let kind = match &pass {
        Pass::Borrow { kind, .. } => *kind,
        Pass::CopyThenMutBorrow
        | Pass::RawReborrow { .. }
        | Pass::RawPtrOfLocal { .. }
        | Pass::CastMutToRaw { .. } => "Mut",
        Pass::Direct { .. } => "Shared",
    };
    lower_probe_cfg(
        word_name,
        word_ty,
        &borrow_ty(&type_var_q(), kind),
        pass,
        dont_look_inside,
        Some(q_arg),
        type_decls,
    )
}

fn lower_probe_cfg(
    word_name: &str,
    word_ty: &Value,
    sink_param: &Value,
    pass: Pass,
    dont_look_inside: bool,
    generic_q: Option<&Value>,
    type_decls: &[Value],
) -> FunctionGraph {
    let span = json!({"data": {"file_id": 0,
        "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}});
    let meta = |path: &[&str]| {
        json!({
            "name": path.iter().map(|seg| json!({"Ident": [seg, 0]})).collect::<Vec<_>>(),
            "span": span, "source_text": null, "is_local": true,
            "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true}
        })
    };
    let generics = match generic_q {
        Some(q) => {
            json!({"regions": [], "types": [q], "const_generics": [], "trait_refs": []})
        }
        None => json!({"regions": [], "types": [], "const_generics": [], "trait_refs": []}),
    };
    let ret = i64_ty();
    // Narrower than a pointer. An address-sized integer parameter beside
    // the spill stays unlowered (`spill_address_source`).
    let flag = u32_ty();
    let local = |index: u64, name: Option<&str>, ty: &Value| json!({"index": index, "name": name, "span": span, "ty": ty});
    let mut locals = vec![
        local(0, None, &ret),
        local(1, Some("flag"), &flag),
        local(2, Some(word_name), word_ty),
    ];
    let (statements, call_args, dest, ret_local) = match pass {
        Pass::Borrow { kind, ret_local } => {
            let borrowed = borrow_ty(word_ty, kind);
            locals.push(local(3, None, &borrowed));
            locals.push(local(4, None, &ret));
            let word = place(2, word_ty);
            let borrow = place(3, &borrowed);
            (
                vec![
                    json!({"span": span, "kind": {"Assign": [borrow.clone(), {"Ref": {
                        "place": word, "kind": kind, "ptr_metadata": null
                    }}]}}),
                ],
                vec![json!({"Read": place(1, &flag)}), json!({"Move": borrow})],
                place(4, &ret),
                ret_local,
            )
        }
        Pass::Direct { ret_local } => {
            locals.push(local(3, None, &ret));
            (
                vec![],
                vec![
                    json!({"Read": place(1, &flag)}),
                    json!({"Move": place(2, word_ty)}),
                ],
                place(3, &ret),
                ret_local,
            )
        }
        Pass::CopyThenMutBorrow => {
            let borrowed = borrow_ty(word_ty, "Mut");
            locals.push(local(3, None, word_ty));
            locals.push(local(4, None, &borrowed));
            locals.push(local(5, None, &ret));
            let word = place(2, word_ty);
            let borrow = place(4, &borrowed);
            (
                vec![
                    json!({"span": span, "kind": {"Assign": [
                        place(3, word_ty),
                        {"Use": [{"Read": word.clone()}, "Yes"]}
                    ]}}),
                    json!({"span": span, "kind": {"Assign": [borrow.clone(), {"Ref": {
                        "place": word, "kind": "Mut", "ptr_metadata": null
                    }}]}}),
                ],
                vec![json!({"Read": place(1, &flag)}), json!({"Move": borrow})],
                place(5, &ret),
                3,
            )
        }
        Pass::RawPtrOfLocal { ret_local } => {
            let ptr_ty = raw_ptr(word_ty, "Mut");
            locals.push(local(3, None, &ptr_ty));
            locals.push(local(4, None, &ret));
            let word = place(2, word_ty);
            let raw = place(3, &ptr_ty);
            (
                vec![raw_mut_assign(3, &ptr_ty, word)],
                vec![json!({"Read": place(1, &flag)}), json!({"Move": raw})],
                place(4, &ret),
                ret_local,
            )
        }
        Pass::RawReborrow { ret_local } => {
            let borrowed = borrow_ty(word_ty, "Mut");
            let ptr_ty = raw_ptr(word_ty, "Mut");
            locals.push(local(3, None, &borrowed));
            locals.push(local(4, None, &ptr_ty));
            locals.push(local(5, None, &ret));
            let word = place(2, word_ty);
            let borrow = place(3, &borrowed);
            let raw = place(4, &ptr_ty);
            (
                vec![
                    json!({"span": span, "kind": {"Assign": [borrow.clone(), {"Ref": {
                        "place": word.clone(), "kind": "Mut", "ptr_metadata": null
                    }}]}}),
                    raw_mut_assign(4, &ptr_ty, deref_place(borrow, word_ty)),
                ],
                vec![json!({"Read": place(1, &flag)}), json!({"Move": raw})],
                place(5, &ret),
                ret_local,
            )
        }
        Pass::CastMutToRaw { ret_local } => {
            let borrowed = borrow_ty(word_ty, "Mut");
            let ptr_ty = raw_ptr(word_ty, "Mut");
            locals.push(local(3, None, &borrowed));
            locals.push(local(4, None, &ptr_ty));
            locals.push(local(5, None, &ret));
            let word = place(2, word_ty);
            let borrow = place(3, &borrowed);
            let raw = place(4, &ptr_ty);
            (
                vec![
                    json!({"span": span, "kind": {"Assign": [borrow.clone(), {"Ref": {
                        "place": word, "kind": "Mut", "ptr_metadata": null
                    }}]}}),
                    assign_to(raw.clone(), ptr_cast(borrow, &borrowed, &ptr_ty)),
                ],
                vec![json!({"Read": place(1, &flag)}), json!({"Move": raw})],
                place(5, &ret),
                ret_local,
            )
        }
    };
    let ret_place_ty = if ret_local == 1 {
        flag.clone()
    } else {
        word_ty.clone()
    };
    let fun = |id: u64, name: &[&str], inputs: Vec<Value>, body: Value| {
        json!({
            "def_id": id,
            "item_meta": meta(name),
            "signature": {"is_unsafe": false, "inputs": inputs, "output": ret.clone()},
            "body": body
        })
    };
    let caller = fun(
        0,
        &["probe", "write_hash"],
        vec![flag.clone(), word_ty.clone()],
        json!({"Unstructured": {"span": span, "locals": {"arg_count": 2, "locals": locals}, "body": [
            {"statements": statements, "terminator": {"span": span, "kind": {"Call": {
                "call": {"func": {"Regular": {"kind": {"Fun": 1}, "generics": generics}},
                    "args": call_args}, "dest": dest,
                "target": 1, "on_unwind": 2
            }}}},
            {"statements": [{"span": span, "kind": {"Assign": [
                place(0, &ret),
                {"Use": [{"Read": place(ret_local, &ret_place_ty)}, "Yes"]}
            ]}}], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}},
            {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "UnwindResume"}}
        ]}}),
    );
    let params = vec![flag.clone(), sink_param.clone()];
    let mut sink = fun(
        1,
        &["probe", "sink_pair"],
        params.clone(),
        idle_body(&ret, &params),
    );
    if generic_q.is_some() {
        sink["generics"] = json!({
            "regions": [],
            "types": [{"index": 0, "name": "Q"}],
            "const_generics": [],
            "trait_clauses": [],
            "regions_outlive": [],
            "types_outlive": [],
            "trait_type_constraints": []
        });
    }
    let mut global_decls = Vec::new();
    if dont_look_inside {
        // `_jit_look_inside_<leaf>` bool false is `dont_look_inside`
        // (`harvest_hints_from_llbcs` / `fun_decl_is_dont_look_inside`).
        global_decls.push(json!({
            "def_id": 0,
            "item_meta": meta(&["probe", "_jit_look_inside_sink_pair"]),
            "global_kind": "NamedConst",
            "ty": {"Scalar": "Bool"},
            "value": [{"Bool": false}, {"Scalar": "Bool"}]
        }));
    }
    let file = json!({"charon_version": "0.1.201", "has_errors": false, "translated": {
        "crate_name": "probe", "type_decls": type_decls, "fun_decls": [caller, sink],
        "global_decls": global_decls, "trait_decls": [], "trait_impls": []
    }});
    let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("probe fixture parses");
    lower_function(&llbc, "write_hash").unwrap_or_else(|err| panic!("lower write_hash: {err}"))
}

fn op_lines(graph: &FunctionGraph) -> String {
    ops(graph)
        .map(|op| format!("{:?}", op.kind))
        .collect::<Vec<_>>()
        .join("\n")
}

fn input_var<'a>(
    graph: &'a FunctionGraph,
    name: &str,
) -> &'a majit_translate::flowspace::model::Variable {
    ops(graph)
        .find_map(|op| match &op.kind {
            OpKind::Input { name: got, .. } if got == name => op.result.as_ref(),
            _ => None,
        })
        .unwrap_or_else(|| {
            panic!(
                "missing input {name} in {}\n{}",
                graph.name,
                op_lines(graph)
            )
        })
}

fn sink_call(graph: &FunctionGraph) -> &OpKind {
    let mut found = None;
    for op in ops(graph) {
        let OpKind::Call { target, .. } = &op.kind else {
            continue;
        };
        if call_leaf(target).is_some_and(|leaf| callable_leaf_stem(leaf) == "sink_pair") {
            assert!(found.is_none(), "two sink_pair calls\n{}", op_lines(graph));
            found = Some(&op.kind);
        }
    }
    found.unwrap_or_else(|| panic!("missing sink_pair\n{}", op_lines(graph)))
}

fn call_arg(kind: &OpKind, index: usize) -> &majit_translate::flowspace::model::Variable {
    let OpKind::Call { args, .. } = kind else {
        panic!("not a call");
    };
    args.get(index)
        .and_then(LinkArg::as_variable)
        .unwrap_or_else(|| panic!("call arg {index} is not a variable: {kind:?}"))
}

fn raw_ops(graph: &FunctionGraph, pred: impl Fn(&OpKind) -> bool) -> Vec<&SpaceOperation> {
    ops(graph).filter(|op| pred(&op.kind)).collect()
}

fn assert_no_raw_address(graph: &FunctionGraph, label: &str) {
    let spilled = raw_ops(graph, |kind| {
        matches!(
            kind,
            OpKind::RawMalloc { .. }
                | OpKind::RawStore { .. }
                | OpKind::RawLoad { .. }
                | OpKind::RawFree { .. }
        )
    });
    assert!(
        spilled.is_empty(),
        "{label} must pass the word, got\n{}",
        op_lines(graph)
    );
}

fn assert_address_spill(graph: &FunctionGraph, copy_out: bool, return_is_reload: bool) {
    assert_address_spill_word(
        graph,
        "keyhash",
        ValueType::Int,
        8,
        true,
        copy_out,
        return_is_reload,
    );
}

fn assert_address_spill_word(
    graph: &FunctionGraph,
    word_name: &str,
    expected_item_ty: ValueType,
    itemsize: usize,
    is_item_signed: bool,
    copy_out: bool,
    return_is_reload: bool,
) {
    let flag = input_var(graph, "flag");
    let word = input_var(graph, word_name);
    let mallocs = raw_ops(graph, |kind| matches!(kind, OpKind::RawMalloc { .. }));
    assert_eq!(
        mallocs.len(),
        1,
        "one raw spill allocation\n{}",
        op_lines(graph)
    );
    let ptr = mallocs[0].result.as_ref().expect("RawMalloc result");
    match &mallocs[0].kind {
        OpKind::RawMalloc {
            owner, zero: false, ..
        } if owner == "Tuple<i64>" => {}
        other => panic!("spill owner is Tuple<i64>, got {other:?}"),
    }
    let stores = raw_ops(graph, |kind| matches!(kind, OpKind::RawStore { .. }));
    assert_eq!(
        stores.len(),
        1,
        "one store of the word\n{}",
        op_lines(graph)
    );
    match &stores[0].kind {
        OpKind::RawStore {
            base,
            offset,
            value,
            item_ty: store_ty,
            itemsize: store_size,
            is_item_signed: store_signed,
        } if base == ptr
            && value == word
            && *store_ty == expected_item_ty
            && *store_size == itemsize
            && *store_signed == is_item_signed =>
        {
            assert!(
                matches!(defining_op(graph, offset), Some(OpKind::ConstInt(0))),
                "store offset is the zero constant"
            );
        }
        other => panic!("store must write {word_name} through the spill, got {other:?}"),
    }
    let call = sink_call(graph);
    assert_eq!(call_arg(call, 0), flag, "flag stays the first argument");
    assert_eq!(
        call_arg(call, 1),
        ptr,
        "the raw parameter receives the address\n{}",
        op_lines(graph)
    );
    let loads = raw_ops(graph, |kind| matches!(kind, OpKind::RawLoad { .. }));
    let frees = raw_ops(graph, |kind| matches!(kind, OpKind::RawFree { .. }));
    assert_eq!(frees.len(), 1, "the spill is freed\n{}", op_lines(graph));
    assert!(
        matches!(&frees[0].kind, OpKind::RawFree { ptr: freed } if freed == ptr),
        "RawFree releases the spill"
    );
    let call_block = graph
        .blocks
        .iter()
        .find(|block| {
            block
                .operations
                .iter()
                .any(|op| std::ptr::eq(&op.kind, call))
        })
        .expect("call block");
    let pos = |pred: &dyn Fn(&OpKind) -> bool| {
        call_block
            .operations
            .iter()
            .position(|op| pred(&op.kind))
            .expect("op in the call block")
    };
    let malloc_at = pos(&|kind| matches!(kind, OpKind::RawMalloc { .. }));
    let store_at = pos(&|kind| matches!(kind, OpKind::RawStore { .. }));
    let call_at = pos(&|kind| std::ptr::eq(kind, call));
    let free_at = pos(&|kind| matches!(kind, OpKind::RawFree { .. }));
    assert!(malloc_at < store_at && store_at < call_at && call_at < free_at);
    if copy_out {
        assert_eq!(
            loads.len(),
            1,
            "mutable out-parameter reloads\n{}",
            op_lines(graph)
        );
        match &loads[0].kind {
            OpKind::RawLoad {
                base,
                offset,
                item_ty: load_ty,
                itemsize: load_size,
                is_item_signed: load_signed,
            } if base == ptr
                && *load_ty == expected_item_ty
                && *load_size == itemsize
                && *load_signed == is_item_signed =>
            {
                assert!(matches!(
                    defining_op(graph, offset),
                    Some(OpKind::ConstInt(0))
                ));
            }
            other => panic!("reload must read the spill, got {other:?}"),
        }
        let load_at = pos(&|kind| matches!(kind, OpKind::RawLoad { .. }));
        assert!(call_at < load_at && load_at < free_at);
    } else {
        assert!(
            loads.is_empty(),
            "a shared or const parameter is not written back\n{}",
            op_lines(graph)
        );
    }
    let returned = root_op(graph, &returned_var(graph));
    if return_is_reload {
        match returned {
            Some(OpKind::RawLoad {
                base,
                item_ty: load_ty,
                itemsize: load_size,
                is_item_signed: load_signed,
                ..
            }) if base == ptr
                && *load_ty == expected_item_ty
                && *load_size == itemsize
                && *load_signed == is_item_signed => {}
            other => panic!("the caller must observe the reloaded word, got {other:?}"),
        }
    } else {
        match returned {
            Some(OpKind::Input { name, .. }) if name == word_name => {}
            other => panic!("the returned word must stay the pre-call input, got {other:?}"),
        }
    }
}

#[test]
fn mut_borrow_of_i64_passed_to_raw_pointer_reloads_the_word() {
    let word = i64_ty();
    let graph = lower_probe(
        "keyhash",
        &word,
        &raw_ptr(&word, "Mut"),
        Pass::Borrow {
            kind: "Mut",
            ret_local: 2,
        },
    );
    assert_address_spill(&graph, true, true);
}

/// rustc `&mut keyhash` into `hash_out: *mut i64` is `_r = &mut keyhash;
/// _p = &raw mut (*_r)`. The call operand is already a raw pointer whose
/// value is the aliased word; that pointer still has to be spilled.
#[test]
fn rustc_mut_borrow_coerced_to_raw_pointer_spills_the_word() {
    let word = i64_ty();
    let graph = lower_probe(
        "keyhash",
        &word,
        &raw_ptr(&word, "Mut"),
        Pass::RawReborrow { ret_local: 2 },
    );
    assert_address_spill(&graph, true, true);
}

#[test]
fn raw_mut_of_i64_local_passed_as_pointer_reloads_the_word() {
    let word = i64_ty();
    let graph = lower_probe(
        "keyhash",
        &word,
        &raw_ptr(&word, "Mut"),
        Pass::RawPtrOfLocal { ret_local: 2 },
    );
    assert_address_spill(&graph, true, true);
}

#[test]
fn raw_reborrow_of_i64_local_passed_as_pointer_reloads_the_word() {
    let word = i64_ty();
    let graph = lower_probe(
        "keyhash",
        &word,
        &raw_ptr(&word, "Mut"),
        Pass::RawReborrow { ret_local: 2 },
    );
    assert_address_spill(&graph, true, true);
}

#[test]
fn cast_mut_i64_local_to_raw_pointer_reloads_the_word() {
    let word = i64_ty();
    let graph = lower_probe(
        "keyhash",
        &word,
        &raw_ptr(&word, "Mut"),
        Pass::CastMutToRaw { ret_local: 2 },
    );
    assert_address_spill(&graph, true, true);
}

#[test]
fn raw_reborrow_of_bool_local_passed_as_pointer_reloads_the_word() {
    let word = bool_ty();
    let graph = lower_probe(
        "keyhash",
        &word,
        &raw_ptr(&word, "Mut"),
        Pass::RawReborrow { ret_local: 2 },
    );
    assert_address_spill_word(&graph, "keyhash", ValueType::Bool, 1, false, true, true);
}

#[test]
fn pre_call_copy_keeps_the_word_the_borrow_reloads() {
    let word = i64_ty();
    let graph = lower_probe(
        "keyhash",
        &word,
        &raw_ptr(&word, "Mut"),
        Pass::CopyThenMutBorrow,
    );
    assert_address_spill(&graph, true, false);
}

#[test]
fn shared_borrow_of_i64_into_const_pointer_is_not_copied_out() {
    let word = i64_ty();
    let graph = lower_probe(
        "keyhash",
        &word,
        &raw_ptr(&word, "Const"),
        Pass::Borrow {
            kind: "Shared",
            ret_local: 2,
        },
    );
    assert_address_spill(&graph, false, false);
}

/// Inlined wrapper `fwd(key: &i64)` forwards that parameter to a
/// residual `leaf(key: &i64)`. The residual ABI publishes `&i64` as a
/// pointer, so the operand (the Int word) is stored in a function-scope
/// Char-varsize cell (`scoped_alloc`) and the cell address is passed.
#[test]
fn inlined_wrapper_forwards_i64_ref_to_residual_as_raw_cell() {
    let (span, generics, meta, local) = probe_parts();
    let word = i64_ty();
    let key_ty = borrow_ty(&word, "Shared");
    let wrapper_locals = vec![
        local(0, None, &word),
        local(1, Some("key"), &key_ty),
        local(2, None, &word),
    ];
    let wrapper = json!({
        "def_id": 0,
        "item_meta": meta(&["probe", "fwd"]),
        "signature": {"is_unsafe": false, "inputs": [key_ty.clone()], "output": word.clone()},
        "body": {"Unstructured": {"span": span, "locals": {"arg_count": 1, "locals": wrapper_locals}, "body": [
            {"statements": [], "terminator": {"span": span, "kind": {"Call": {
                "call": {"func": {"Regular": {"kind": {"Fun": 1}, "generics": generics}},
                    "args": [{"Read": place(1, &key_ty)}]}, "dest": place(2, &word),
                "target": 1, "on_unwind": 2
            }}}},
            {"statements": [{"span": span, "kind": {"Assign": [
                place(0, &word),
                {"Use": [{"Read": place(2, &word)}, "Yes"]}
            ]}}], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}},
            {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "UnwindResume"}}
        ]}}
    });
    let leaf = json!({
        "def_id": 1,
        "item_meta": meta(&["probe", "leaf"]),
        "signature": {"is_unsafe": false, "inputs": [key_ty], "output": word},
        "body": Value::Null
    });
    let file = json!({"charon_version": "0.1.201", "has_errors": false, "translated": {
        "crate_name": "probe", "type_decls": [], "fun_decls": [wrapper, leaf],
        "global_decls": [], "trait_decls": [], "trait_impls": []
    }});
    let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("wrapper fixture parses");
    let graph = lower_function(&llbc, "fwd").unwrap_or_else(|err| panic!("lower fwd: {err}"));
    let key = input_var(&graph, "key");
    match ops(&graph).find_map(|op| match &op.kind {
        OpKind::Input { name, ty, .. } if name == "key" => Some(ty),
        _ => None,
    }) {
        Some(ValueType::Int) => {}
        other => panic!("wrapper `&i64` param is the Int word, got {other:?}"),
    }
    assert_function_scope_char_cell(&graph, &key, "leaf", 8);
}

/// Specialized `&i64` is the Int word. The residual still takes `&i64`.
#[test]
fn inlined_wrapper_forwards_i64_value_to_residual_ref_as_raw_cell() {
    let (span, generics, meta, local) = probe_parts();
    let word = i64_ty();
    let key_ty = borrow_ty(&word, "Shared");
    let wrapper_locals = vec![
        local(0, None, &word),
        local(1, Some("key"), &word),
        local(2, None, &word),
    ];
    let wrapper = json!({
        "def_id": 0,
        "item_meta": meta(&["probe", "fwd_val"]),
        "signature": {"is_unsafe": false, "inputs": [word.clone()], "output": word.clone()},
        "body": {"Unstructured": {"span": span, "locals": {"arg_count": 1, "locals": wrapper_locals}, "body": [
            {"statements": [], "terminator": {"span": span, "kind": {"Call": {
                "call": {"func": {"Regular": {"kind": {"Fun": 1}, "generics": generics}},
                    "args": [{"Read": place(1, &word)}]}, "dest": place(2, &word),
                "target": 1, "on_unwind": 2
            }}}},
            {"statements": [{"span": span, "kind": {"Assign": [
                place(0, &word),
                {"Use": [{"Read": place(2, &word)}, "Yes"]}
            ]}}], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}},
            {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "UnwindResume"}}
        ]}}
    });
    let leaf = json!({
        "def_id": 1,
        "item_meta": meta(&["probe", "leaf"]),
        "signature": {"is_unsafe": false, "inputs": [key_ty], "output": word},
        "body": Value::Null
    });
    let file = json!({"charon_version": "0.1.201", "has_errors": false, "translated": {
        "crate_name": "probe", "type_decls": [], "fun_decls": [wrapper, leaf],
        "global_decls": [], "trait_decls": [], "trait_impls": []
    }});
    let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("wrapper fixture parses");
    let graph =
        lower_function(&llbc, "fwd_val").unwrap_or_else(|err| panic!("lower fwd_val: {err}"));
    let key = input_var(&graph, "key");
    match ops(&graph).find_map(|op| match &op.kind {
        OpKind::Input { name, ty, .. } if name == "key" => Some(ty),
        _ => None,
    }) {
        Some(ValueType::Int) => {}
        other => panic!("wrapper i64 param is the Int word, got {other:?}"),
    }
    assert_function_scope_char_cell(&graph, &key, "leaf", 8);
}

/// Sibling `&Ctx` is not the cell. The raw-pointer alias walk would treat
/// any other reference as a packing of the spill address.
#[test]
fn inlined_wrapper_forwards_i64_ref_beside_another_ref_as_raw_cell() {
    let (span, generics, meta, local) = probe_parts();
    let word = i64_ty();
    let key_ty = borrow_ty(&word, "Shared");
    let ctx_ty = adt_ty(0, vec![]);
    let ctx_ref = borrow_ty(&ctx_ty, "Shared");
    let wrapper_locals = vec![
        local(0, None, &word),
        local(1, Some("key"), &key_ty),
        local(2, Some("ctx"), &ctx_ref),
        local(3, None, &word),
    ];
    let wrapper = json!({
        "def_id": 0,
        "item_meta": meta(&["probe", "fwd"]),
        "signature": {
            "is_unsafe": false,
            "inputs": [key_ty.clone(), ctx_ref.clone()],
            "output": word.clone()
        },
        "body": {"Unstructured": {"span": span, "locals": {"arg_count": 2, "locals": wrapper_locals}, "body": [
            {"statements": [], "terminator": {"span": span, "kind": {"Call": {
                "call": {"func": {"Regular": {"kind": {"Fun": 1}, "generics": generics}},
                    "args": [
                        {"Read": place(1, &key_ty)},
                        {"Read": place(2, &ctx_ref)}
                    ]}, "dest": place(3, &word),
                "target": 1, "on_unwind": 2
            }}}},
            {"statements": [{"span": span, "kind": {"Assign": [
                place(0, &word),
                {"Use": [{"Read": place(3, &word)}, "Yes"]}
            ]}}], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}},
            {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "UnwindResume"}}
        ]}}
    });
    let leaf = json!({
        "def_id": 1,
        "item_meta": meta(&["probe", "leaf"]),
        "signature": {
            "is_unsafe": false,
            "inputs": [key_ty, ctx_ref.clone()],
            "output": word
        },
        "body": Value::Null
    });
    let ctx_decl = named_decl(
        0,
        &["probe", "Ctx"],
        json!({"Struct": [field_decl("0", &word)]}),
    );
    let file = json!({"charon_version": "0.1.201", "has_errors": false, "translated": {
        "crate_name": "probe", "type_decls": [ctx_decl], "fun_decls": [wrapper, leaf],
        "global_decls": [], "trait_decls": [], "trait_impls": []
    }});
    let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("wrapper fixture parses");
    let graph = lower_function(&llbc, "fwd").unwrap_or_else(|err| panic!("lower fwd: {err}"));
    let key = input_var(&graph, "key");
    let ctx = input_var(&graph, "ctx");
    assert_function_scope_char_cell(&graph, &key, "leaf", 8);
    let mut leaf_call = None;
    for op in ops(&graph) {
        let OpKind::Call { target, .. } = &op.kind else {
            continue;
        };
        if call_leaf(target) == Some("leaf") {
            assert!(leaf_call.is_none(), "two leaf calls\n{}", op_lines(&graph));
            leaf_call = Some(&op.kind);
        }
    }
    let call = leaf_call.unwrap_or_else(|| panic!("missing leaf\n{}", op_lines(&graph)));
    assert_eq!(
        call_arg(call, 1),
        ctx,
        "sibling `&Ctx` stays the object word\n{}",
        op_lines(&graph)
    );
}

/// Residual `&i64` of a struct field: no local storage scope, so the
/// Char-varsize cell lives until function exit (`scoped_alloc` of caller
/// storage). An opaque callee may stash the address.
#[test]
fn opaque_residual_ref_of_struct_field_uses_function_scope_cell() {
    let (span, generics, meta, local) = probe_parts();
    let word = i64_ty();
    let ret = i64_ty();
    let empty_g = generics.clone();
    let pair_ty = json!({"Adt": {"id": 0, "generics": empty_g}});
    let borrowed = borrow_ty(&word, "Shared");
    let field = json!({
        "kind": {"Projection": [place(1, &pair_ty), {"Field": [null, 0]}]},
        "ty": word
    });
    let borrow = place(2, &borrowed);
    let pair_decl = json!({
        "def_id": 0,
        "item_meta": meta(&["probe", "Pair"]),
        "kind": {"Struct": [{"name": "word", "ty": word, "attr_info": null}]}
    });
    let caller = json!({
        "def_id": 0,
        "item_meta": meta(&["probe", "write_hash"]),
        "signature": {"is_unsafe": false, "inputs": [pair_ty.clone()], "output": ret.clone()},
        "body": {"Unstructured": {"span": span, "locals": {"arg_count": 1, "locals": [
            local(0, None, &ret),
            local(1, Some("pair"), &pair_ty),
            local(2, None, &borrowed),
            local(3, None, &ret)
        ]}, "body": [
            {"statements": [
                {"span": span, "kind": {"Assign": [borrow.clone(), {"Ref": {
                    "place": field, "kind": "Shared", "ptr_metadata": null
                }}]}}
            ], "kind": "Regular", "terminator": {"span": span, "kind": {"Call": {
                "call": {"func": {"Regular": {"kind": {"Fun": 1}, "generics": generics}},
                    "args": [{"Move": borrow}]}, "dest": place(3, &ret),
                "target": 1, "on_unwind": 2
            }}}},
            {"statements": [{"span": span, "kind": {"Assign": [
                place(0, &ret),
                {"Use": [{"Read": place(3, &ret)}, "Yes"]}
            ]}}], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}},
            {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "UnwindResume"}}
        ]}}
    });
    let leaf = json!({
        "def_id": 1,
        "item_meta": meta(&["probe", "leaf"]),
        "signature": {"is_unsafe": false, "inputs": [borrowed], "output": ret},
        "body": Value::Null
    });
    let file = json!({"charon_version": "0.1.201", "has_errors": false, "translated": {
        "crate_name": "probe", "type_decls": [pair_decl], "fun_decls": [caller, leaf],
        "global_decls": [], "trait_decls": [], "trait_impls": []
    }});
    let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("field fixture parses");
    let graph =
        lower_function(&llbc, "write_hash").unwrap_or_else(|err| panic!("lower write_hash: {err}"));
    let pair = input_var(&graph, "pair");
    let reads = raw_ops(&graph, |kind| matches!(kind, OpKind::FieldRead { .. }));
    assert_eq!(reads.len(), 1, "one field read\n{}", op_lines(&graph));
    let read_var = reads[0].result.as_ref().expect("FieldRead result");
    match &reads[0].kind {
        OpKind::FieldRead {
            base,
            field,
            ty: ValueType::Int,
            ..
        } if base == pair
            && field.name == "word"
            && field.owner_root.as_deref() == Some("Pair") => {}
        other => panic!("the cell stores pair.word, got {other:?}"),
    }
    assert_function_scope_char_cell(&graph, read_var, "leaf", 8);
}

#[test]
fn raw_scalar_address_spill_leaves_other_arguments_as_the_word() {
    let i64_ty = i64_ty();
    let cases: [(&str, &str, Value, Value, Pass); 4] = [
        (
            "&mut i64 parameter",
            "keyhash",
            i64_ty.clone(),
            borrow_ty(&i64_ty, "Mut"),
            Pass::Borrow {
                kind: "Mut",
                ret_local: 2,
            },
        ),
        (
            "already raw *mut i64",
            "keyhash",
            raw_ptr(&i64_ty, "Mut"),
            raw_ptr(&i64_ty, "Mut"),
            Pass::Direct { ret_local: 2 },
        ),
        (
            "i64 passed by value",
            "keyhash",
            i64_ty.clone(),
            i64_ty.clone(),
            Pass::Direct { ret_local: 2 },
        ),
        (
            "&mut i64 into *mut u64",
            "keyhash",
            i64_ty.clone(),
            raw_ptr(&u64_ty(), "Mut"),
            Pass::Borrow {
                kind: "Mut",
                ret_local: 2,
            },
        ),
    ];
    for (label, word_name, word_ty, sink_param, pass) in cases {
        let graph = lower_probe(word_name, &word_ty, &sink_param, pass);
        assert_no_raw_address(&graph, label);
        let call = sink_call(&graph);
        assert_eq!(
            call_arg(call, 0),
            input_var(&graph, "flag"),
            "{label}: flag"
        );
        let word = input_var(&graph, word_name);
        let arg1 = call_arg(call, 1);
        if label == "&mut u8 into *mut u8" {
            // Declared integer / `&mut u8` is not CCHARP (`ann_cast_int_to_ptr`).
            assert_ne!(
                arg1,
                word,
                "{label}: cast_int_to_ptr result reaches the call, not the Input\n{}",
                op_lines(&graph)
            );
            match defining_op(&graph, arg1) {
                Some(OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    ..
                }) if segments.last().map(String::as_str) == Some("cast_int_to_ptr") => {}
                other => panic!(
                    "{label}: producer is cast_int_to_ptr, got {other:?}\n{}",
                    op_lines(&graph)
                ),
            }
        } else {
            assert_eq!(
                arg1,
                word,
                "{label}: the argument stays the word\n{}",
                op_lines(&graph)
            );
        }
    }
    // `*mut u8` is `rffi.CCHARP`: `&mut u8` into that parameter is an
    // address, so the byte is spilled and `flag` stays the other word.
    let graph = lower_probe(
        "byte",
        &u8_ty(),
        &raw_ptr(&u8_ty(), "Mut"),
        Pass::Borrow {
            kind: "Mut",
            ret_local: 1,
        },
    );
    let mallocs = raw_ops(&graph, |kind| matches!(kind, OpKind::RawMalloc { .. }));
    assert_eq!(
        mallocs.len(),
        1,
        "&mut u8 into *mut u8 spills the byte\n{}",
        op_lines(&graph)
    );
    let ptr = mallocs[0].result.as_ref().expect("RawMalloc result");
    let call = sink_call(&graph);
    assert_eq!(
        call_arg(call, 0),
        input_var(&graph, "flag"),
        "&mut u8 into *mut u8: flag stays the word"
    );
    assert_eq!(
        call_arg(call, 1),
        ptr,
        "&mut u8 into *mut u8: the raw parameter receives the address\n{}",
        op_lines(&graph)
    );
}

#[test]
fn looked_inside_shared_borrow_of_i64_stays_the_word() {
    let word = i64_ty();
    let graph = lower_probe(
        "keyhash",
        &word,
        &borrow_ty(&word, "Shared"),
        Pass::Borrow {
            kind: "Shared",
            ret_local: 2,
        },
    );
    assert_no_raw_address(&graph, "looked-inside &i64");
    let call = sink_call(&graph);
    assert_eq!(call_arg(call, 0), input_var(&graph, "flag"));
    assert_eq!(
        call_arg(call, 1),
        input_var(&graph, "keyhash"),
        "looked-inside &i64 stays the word\n{}",
        op_lines(&graph)
    );
}

#[test]
fn residual_generic_q_of_struct_does_not_spill() {
    let pair = pair_struct_ty();
    let decl = pair_struct_decl();
    let graph = lower_generic_q_probe(
        "pair",
        &pair,
        Pass::Borrow {
            kind: "Shared",
            ret_local: 1,
        },
        true,
        &pair,
        std::slice::from_ref(&decl),
    );
    assert_no_raw_address(&graph, "generic dont_look_inside &Q with Q a struct");
}

#[test]
fn looked_inside_generic_q_of_i64_stays_the_word() {
    let word = i64_ty();
    let graph = lower_generic_q_probe(
        "keyhash",
        &word,
        Pass::Borrow {
            kind: "Shared",
            ret_local: 2,
        },
        false,
        &word,
        &[],
    );
    assert_no_raw_address(&graph, "looked-inside generic &Q with Q = i64");
    let call = sink_call(&graph);
    assert_eq!(call_arg(call, 0), input_var(&graph, "flag"));
    assert_eq!(
        call_arg(call, 1),
        input_var(&graph, "keyhash"),
        "looked-inside generic &Q stays the word\n{}",
        op_lines(&graph)
    );
}

enum BorrowAlias {
    /// `&word` passed twice.
    SamePlace,
    /// `&left` and `&right`.
    TwoInputs,
    /// `let copy = word; f(&word, &copy)` — one word, two places.
    CopiedPlace,
}

fn probe_graph(type_decls: Value, fun_decls: Value, name: &str) -> FunctionGraph {
    let file = json!({
        "charon_version": "0.1.201",
        "has_errors": false,
        "translated": {
            "crate_name": "probe",
            "type_decls": type_decls,
            "fun_decls": fun_decls,
            "global_decls": [],
            "trait_decls": [],
            "trait_impls": []
        }
    });
    let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("probe fixture parses");
    lower_function(&llbc, name).unwrap_or_else(|err| panic!("lower {name}: {err}"))
}

fn probe_parts() -> (
    Value,
    Value,
    impl Fn(&[&str]) -> Value,
    impl Fn(u64, Option<&str>, &Value) -> Value,
) {
    let span = json!({"data": {"file_id": 0,
        "beg": {"line": 1, "col": 0}, "end": {"line": 1, "col": 1}}});
    let span_meta = span.clone();
    let meta = move |path: &[&str]| {
        json!({
            "name": path.iter().map(|seg| json!({"Ident": [seg, 0]})).collect::<Vec<_>>(),
            "span": span_meta, "source_text": null, "is_local": true,
            "attr_info": {"attributes": [], "inline": null, "rename": null, "public": true}
        })
    };
    let span_local = span.clone();
    let local = move |index: u64, name: Option<&str>, ty: &Value| json!({"index": index, "name": name, "span": span_local, "ty": ty});
    (
        span,
        json!({"regions": [], "types": [], "const_generics": [], "trait_refs": []}),
        meta,
        local,
    )
}

fn lower_two_borrows(alias: BorrowAlias) -> FunctionGraph {
    let (span, generics, meta, local) = probe_parts();
    let word = i64_ty();
    let ret = i64_ty();
    let borrowed = borrow_ty(&word, "Shared");
    let ptr = raw_ptr(&word, "Const");
    let (arg_count, inputs, locals, statements, call_args, ret_local, ret_ty) = match alias {
        BorrowAlias::SamePlace => {
            let borrow_a = place(2, &borrowed);
            let borrow_b = place(3, &borrowed);
            let word_place = place(1, &word);
            (
                1u64,
                vec![word.clone()],
                vec![
                    local(0, None, &ret),
                    local(1, Some("word"), &word),
                    local(2, None, &borrowed),
                    local(3, None, &borrowed),
                    local(4, None, &ret),
                ],
                vec![
                    json!({"span": span, "kind": {"Assign": [borrow_a.clone(), {"Ref": {
                        "place": word_place.clone(), "kind": "Shared", "ptr_metadata": null
                    }}]}}),
                    json!({"span": span, "kind": {"Assign": [borrow_b.clone(), {"Ref": {
                        "place": word_place, "kind": "Shared", "ptr_metadata": null
                    }}]}}),
                ],
                vec![json!({"Move": borrow_a}), json!({"Move": borrow_b})],
                1u64,
                word.clone(),
            )
        }
        BorrowAlias::TwoInputs => {
            let left = place(1, &word);
            let right = place(2, &word);
            let borrow_left = place(3, &borrowed);
            let borrow_right = place(4, &borrowed);
            (
                2,
                vec![word.clone(), word.clone()],
                vec![
                    local(0, None, &ret),
                    local(1, Some("left"), &word),
                    local(2, Some("right"), &word),
                    local(3, None, &borrowed),
                    local(4, None, &borrowed),
                    local(5, None, &ret),
                ],
                vec![
                    json!({"span": span, "kind": {"Assign": [borrow_left.clone(), {"Ref": {
                        "place": left, "kind": "Shared", "ptr_metadata": null
                    }}]}}),
                    json!({"span": span, "kind": {"Assign": [borrow_right.clone(), {"Ref": {
                        "place": right, "kind": "Shared", "ptr_metadata": null
                    }}]}}),
                ],
                vec![json!({"Move": borrow_left}), json!({"Move": borrow_right})],
                1,
                word.clone(),
            )
        }
        BorrowAlias::CopiedPlace => {
            let word_place = place(1, &word);
            let copy = place(2, &word);
            let borrow_word = place(3, &borrowed);
            let borrow_copy = place(4, &borrowed);
            (
                1,
                vec![word.clone()],
                vec![
                    local(0, None, &ret),
                    local(1, Some("word"), &word),
                    local(2, Some("copy"), &word),
                    local(3, None, &borrowed),
                    local(4, None, &borrowed),
                    local(5, None, &ret),
                ],
                vec![
                    json!({"span": span, "kind": {"Assign": [
                        copy.clone(),
                        {"Use": [{"Read": word_place.clone()}, "Yes"]}
                    ]}}),
                    json!({"span": span, "kind": {"Assign": [borrow_word.clone(), {"Ref": {
                        "place": word_place, "kind": "Shared", "ptr_metadata": null
                    }}]}}),
                    json!({"span": span, "kind": {"Assign": [borrow_copy.clone(), {"Ref": {
                        "place": copy, "kind": "Shared", "ptr_metadata": null
                    }}]}}),
                ],
                vec![json!({"Move": borrow_word}), json!({"Move": borrow_copy})],
                1,
                word.clone(),
            )
        }
    };
    let dest = place(locals.len() as u64 - 1, &ret);
    let fun = |id: u64, name: &[&str], inputs: Vec<Value>, body: Value| {
        json!({
            "def_id": id,
            "item_meta": meta(name),
            "signature": {"is_unsafe": false, "inputs": inputs, "output": ret.clone()},
            "body": body
        })
    };
    let caller = fun(
        0,
        &["probe", "write_hash"],
        inputs,
        json!({"Unstructured": {"span": span, "locals": {"arg_count": arg_count, "locals": locals}, "body": [
            {"statements": statements, "terminator": {"span": span, "kind": {"Call": {
                "call": {"func": {"Regular": {"kind": {"Fun": 1}, "generics": generics}},
                    "args": call_args}, "dest": dest,
                "target": 1, "on_unwind": 2
            }}}},
            {"statements": [{"span": span, "kind": {"Assign": [
                place(0, &ret),
                {"Use": [{"Read": place(ret_local, &ret_ty)}, "Yes"]}
            ]}}], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}},
            {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "UnwindResume"}}
        ]}}),
    );
    let params = vec![ptr.clone(), ptr.clone()];
    let sink = fun(
        1,
        &["probe", "sink_pair"],
        params.clone(),
        idle_body(&ret, &params),
    );
    probe_graph(json!([]), json!([caller, sink]), "write_hash")
}

fn malloc_ptrs(graph: &FunctionGraph) -> Vec<majit_translate::flowspace::model::Variable> {
    raw_ops(graph, |kind| {
        matches!(
            kind,
            OpKind::RawMalloc {
                owner,
                zero: false,
                ..
            } if owner == "Tuple<i64>"
        )
    })
    .into_iter()
    .map(|op| op.result.clone().expect("RawMalloc result"))
    .collect()
}

fn cell_malloc_ptrs(graph: &FunctionGraph) -> Vec<majit_translate::flowspace::model::Variable> {
    raw_ops(graph, |kind| {
        matches!(
            kind,
            OpKind::RawMalloc {
                owner,
                length: Some(_),
                zero: false,
                ..
            } if owner == "Array(Char)"
        )
    })
    .into_iter()
    .map(|op| op.result.clone().expect("RawMalloc result"))
    .collect()
}

/// Residual `&T` of a parameter or field: one Char-varsize cell malloc'd
/// on entry, stored before the residual call, not freed until function
/// exit (`scoped_alloc`).
fn assert_function_scope_char_cell(
    graph: &FunctionGraph,
    stored: &majit_translate::flowspace::model::Variable,
    callee: &str,
    itemsize: u64,
) {
    let ptrs = cell_malloc_ptrs(graph);
    assert_eq!(ptrs.len(), 1, "one Char-varsize cell\n{}", op_lines(graph));
    let ptr = &ptrs[0];
    assert_eq!(malloc_length(graph, ptr), itemsize);
    let malloc_block = graph
        .blocks
        .iter()
        .find(|block| {
            block
                .operations
                .iter()
                .any(|op| op.result.as_ref() == Some(ptr))
        })
        .expect("cell malloc block");
    assert_eq!(
        malloc_block.id,
        graph.startblock,
        "the cell is allocated on function entry\n{}",
        op_lines(graph)
    );
    let stores = raw_ops(graph, |kind| matches!(kind, OpKind::RawStore { .. }));
    assert!(
        stores.iter().any(|op| match &op.kind {
            OpKind::RawStore {
                base,
                value,
                itemsize: store_size,
                is_item_signed: true,
                ..
            } if base == ptr && value == stored && *store_size as u64 == itemsize => true,
            _ => false,
        }),
        "the aliased word is stored into the cell\n{}",
        op_lines(graph)
    );
    let mut leaf_call = None;
    for op in ops(graph) {
        let OpKind::Call { target, .. } = &op.kind else {
            continue;
        };
        if call_leaf(target) == Some(callee) {
            assert!(
                leaf_call.is_none(),
                "two {callee} calls\n{}",
                op_lines(graph)
            );
            leaf_call = Some(&op.kind);
        }
    }
    let call = leaf_call.unwrap_or_else(|| panic!("missing {callee}\n{}", op_lines(graph)));
    match root_op(graph, call_arg(call, 0)) {
        Some(OpKind::RawMalloc { owner, .. }) if owner == "Array(Char)" => {}
        other => panic!(
            "residual `&T` receives the cell address, got {other:?}\n{}",
            op_lines(graph)
        ),
    }
    let call_block = call_block_of(graph, call);
    let call_at = call_block
        .operations
        .iter()
        .position(|op| std::ptr::eq(&op.kind, call))
        .expect("call");
    assert!(
        !call_block.operations[call_at..]
            .iter()
            .any(|op| matches!(op.kind, OpKind::RawFree { .. })),
        "the cell is not freed right after the call\n{}",
        op_lines(graph)
    );
    let frees = raw_ops(graph, |kind| matches!(kind, OpKind::RawFree { .. }));
    assert!(
        !frees.is_empty(),
        "the cell is freed at function exit\n{}",
        op_lines(graph)
    );
    for free in &frees {
        match &free.kind {
            OpKind::RawFree { ptr: freed } => match root_op(graph, freed) {
                Some(OpKind::RawMalloc { owner, .. }) if owner == "Array(Char)" => {}
                other => panic!(
                    "RawFree must release the cell, got {other:?}\n{}",
                    op_lines(graph)
                ),
            },
            other => panic!("expected RawFree, got {other:?}"),
        }
    }
}

fn malloc_length(graph: &FunctionGraph, ptr: &majit_translate::flowspace::model::Variable) -> u64 {
    let Some(OpKind::RawMalloc {
        length: Some(len), ..
    }) = defining_op(graph, ptr)
    else {
        panic!("cell malloc has no length\n{}", op_lines(graph));
    };
    match defining_op(graph, len) {
        Some(OpKind::ConstUInt(n)) => *n,
        Some(OpKind::ConstInt(n)) => u64::try_from(*n).expect("length fits u64"),
        other => panic!(
            "cell length is a constant, got {other:?}\n{}",
            op_lines(graph)
        ),
    }
}

fn call_block_of<'a>(graph: &'a FunctionGraph, call: &OpKind) -> &'a majit_translate::model::Block {
    graph
        .blocks
        .iter()
        .find(|block| {
            block
                .operations
                .iter()
                .any(|op| std::ptr::eq(&op.kind, call))
        })
        .expect("call block")
}

fn assert_const_spills(
    graph: &FunctionGraph,
    ptrs: &[majit_translate::flowspace::model::Variable],
) {
    let stores = raw_ops(graph, |kind| matches!(kind, OpKind::RawStore { .. }));
    assert_eq!(
        stores.len(),
        ptrs.len(),
        "one store per address\n{}",
        op_lines(graph)
    );
    let frees = raw_ops(graph, |kind| matches!(kind, OpKind::RawFree { .. }));
    assert_eq!(
        frees.len(),
        ptrs.len(),
        "one free per address\n{}",
        op_lines(graph)
    );
    assert!(
        raw_ops(graph, |kind| matches!(kind, OpKind::RawLoad { .. })).is_empty(),
        "a const parameter is not written back\n{}",
        op_lines(graph)
    );
    let call = sink_call(graph);
    let call_block = graph
        .blocks
        .iter()
        .find(|block| {
            block
                .operations
                .iter()
                .any(|op| std::ptr::eq(&op.kind, call))
        })
        .expect("call block");
    let pos = |pred: &dyn Fn(&OpKind) -> bool| {
        call_block
            .operations
            .iter()
            .position(|op| pred(&op.kind))
            .expect("op")
    };
    let call_at = pos(&|kind| std::ptr::eq(kind, call));
    let first_free = call_block
        .operations
        .iter()
        .position(|op| matches!(op.kind, OpKind::RawFree { .. }))
        .expect("free");
    let last_store = call_block
        .operations
        .iter()
        .rposition(|op| matches!(op.kind, OpKind::RawStore { .. }))
        .expect("store");
    assert!(last_store < call_at && call_at < first_free);
}

#[test]
fn two_borrows_of_one_local_share_the_spill_address() {
    let graph = lower_two_borrows(BorrowAlias::SamePlace);
    let ptrs = malloc_ptrs(&graph);
    assert_eq!(
        ptrs.len(),
        1,
        "one address for one place\n{}",
        op_lines(&graph)
    );
    let call = sink_call(&graph);
    assert_eq!(call_arg(call, 0), &ptrs[0]);
    assert_eq!(call_arg(call, 1), &ptrs[0]);
    match &raw_ops(&graph, |kind| matches!(kind, OpKind::RawStore { .. }))[0].kind {
        OpKind::RawStore { value, base, .. }
            if base == &ptrs[0] && value == input_var(&graph, "word") => {}
        other => panic!("the store writes the borrowed word, got {other:?}"),
    }
    assert_const_spills(&graph, &ptrs);
}

#[test]
fn borrows_of_two_locals_keep_distinct_spill_addresses() {
    let graph = lower_two_borrows(BorrowAlias::TwoInputs);
    let ptrs = malloc_ptrs(&graph);
    assert_eq!(
        ptrs.len(),
        2,
        "two places, two addresses\n{}",
        op_lines(&graph)
    );
    assert_ne!(&ptrs[0], &ptrs[1]);
    let call = sink_call(&graph);
    assert_eq!(call_arg(call, 0), &ptrs[0]);
    assert_eq!(call_arg(call, 1), &ptrs[1]);
    let stores = raw_ops(&graph, |kind| matches!(kind, OpKind::RawStore { .. }));
    match (&stores[0].kind, &stores[1].kind) {
        (
            OpKind::RawStore {
                base: base0,
                value: value0,
                ..
            },
            OpKind::RawStore {
                base: base1,
                value: value1,
                ..
            },
        ) if base0 == &ptrs[0]
            && base1 == &ptrs[1]
            && value0 == input_var(&graph, "left")
            && value1 == input_var(&graph, "right") => {}
        other => panic!("each store writes its own local, got {other:?}"),
    }
    assert_const_spills(&graph, &ptrs);
}

#[test]
fn copied_local_keeps_a_distinct_spill_address() {
    let graph = lower_two_borrows(BorrowAlias::CopiedPlace);
    let param_ptrs = malloc_ptrs(&graph);
    let cell_ptrs = cell_malloc_ptrs(&graph);
    assert_eq!(
        param_ptrs.len(),
        1,
        "the parameter stays a per-call Tuple spill\n{}",
        op_lines(&graph)
    );
    assert_eq!(
        cell_ptrs.len(),
        1,
        "the copy is a scoped Char-varsize cell\n{}",
        op_lines(&graph)
    );
    assert_ne!(&param_ptrs[0], &cell_ptrs[0]);
    let call = sink_call(&graph);
    let args = [call_arg(call, 0), call_arg(call, 1)];
    assert!(
        args.contains(&&param_ptrs[0]) && args.contains(&&cell_ptrs[0]),
        "the two places keep distinct addresses\n{}",
        op_lines(&graph)
    );
    let word = input_var(&graph, "word");
    for store in raw_ops(&graph, |kind| matches!(kind, OpKind::RawStore { .. })) {
        match &store.kind {
            OpKind::RawStore { value, .. } if value == word => {}
            other => panic!("both stores write the aliased word, got {other:?}"),
        }
    }
}

#[derive(Clone, Copy)]
enum RawAlias {
    /// `q = &mut word as *mut i64`, passed with `&mut word`.
    CastSamePlace,
    /// `q = &raw mut other`.
    OtherPlace,
    /// `q` is an argument. This body never names its referent.
    Unknown,
    /// `&mut pair.word` with `q = &raw mut pair`.
    CoveringPlace,
    /// `q = &mut word as *mut i64 as usize`, passed with `&mut word`.
    UsizeSamePlace,
    /// The callee returns that `usize`.
    UsizeReturned,
    /// `q` is a constant `usize` with no pointer provenance.
    UsizeConst,
    /// `q = &mut other as usize`.
    UsizeOtherPlace,
    /// `q = &mut word as u32`. The integer is narrower than a pointer.
    UsizeNarrow,
    /// `&mut pair.word` with `q = &pair as usize`.
    UsizeCovering,
}

fn lower_raw_alias(
    alias: RawAlias,
) -> Result<FunctionGraph, majit_translate::front::mir::LowerError> {
    let (span, generics, meta, local) = probe_parts();
    let word = i64_ty();
    let ret = i64_ty();
    let borrowed = borrow_ty(&word, "Mut");
    let ptr = raw_ptr(&word, "Mut");
    let pair_ty = json!({"Adt": {"id": 0, "generics": generics.clone()}});
    let pair_ptr = raw_ptr(&pair_ty, "Mut");
    let (arg_count, inputs, locals, statements, call_args, decls, q_ty) = match alias {
        RawAlias::CastSamePlace => {
            let word_place = place(1, &word);
            let borrow = place(2, &borrowed);
            let q = place(3, &ptr);
            (
                1u64,
                vec![word.clone()],
                vec![
                    local(0, None, &ret),
                    local(1, Some("word"), &word),
                    local(2, None, &borrowed),
                    local(3, Some("q"), &ptr),
                    local(4, None, &ret),
                ],
                vec![
                    json!({"span": span, "kind": {"Assign": [borrow.clone(), {"Ref": {
                        "place": word_place, "kind": "Mut", "ptr_metadata": null
                    }}]}}),
                    assign_to(q.clone(), ptr_cast(borrow.clone(), &borrowed, &ptr)),
                ],
                vec![json!({"Move": borrow}), json!({"Move": q})],
                json!([]),
                ptr.clone(),
            )
        }
        RawAlias::OtherPlace => {
            let word_place = place(1, &word);
            let other = place(2, &word);
            let borrow = place(3, &borrowed);
            let q = place(4, &ptr);
            (
                2,
                vec![word.clone(), word.clone()],
                vec![
                    local(0, None, &ret),
                    local(1, Some("word"), &word),
                    local(2, Some("other"), &word),
                    local(3, None, &borrowed),
                    local(4, Some("q"), &ptr),
                    local(5, None, &ret),
                ],
                vec![
                    json!({"span": span, "kind": {"Assign": [borrow.clone(), {"Ref": {
                        "place": word_place, "kind": "Mut", "ptr_metadata": null
                    }}]}}),
                    json!({"span": span, "kind": {"Assign": [q.clone(), {"RawPtr": {
                        "place": other, "kind": "Mut", "ptr_metadata": null
                    }}]}}),
                ],
                vec![json!({"Move": borrow}), json!({"Move": q})],
                json!([]),
                ptr.clone(),
            )
        }
        RawAlias::Unknown => {
            let word_place = place(1, &word);
            let borrow = place(3, &borrowed);
            let q = place(2, &ptr);
            (
                2,
                vec![word.clone(), ptr.clone()],
                vec![
                    local(0, None, &ret),
                    local(1, Some("word"), &word),
                    local(2, Some("q"), &ptr),
                    local(3, None, &borrowed),
                    local(4, None, &ret),
                ],
                vec![
                    json!({"span": span, "kind": {"Assign": [borrow.clone(), {"Ref": {
                        "place": word_place, "kind": "Mut", "ptr_metadata": null
                    }}]}}),
                ],
                vec![json!({"Move": borrow}), json!({"Read": q})],
                json!([]),
                ptr.clone(),
            )
        }
        RawAlias::CoveringPlace => {
            let field = json!({
                "kind": {"Projection": [place(1, &pair_ty), {"Field": [null, 0]}]},
                "ty": word
            });
            let borrow = place(2, &borrowed);
            let q = place(3, &pair_ptr);
            (
                1,
                vec![pair_ty.clone()],
                vec![
                    local(0, None, &ret),
                    local(1, Some("pair"), &pair_ty),
                    local(2, None, &borrowed),
                    local(3, Some("q"), &pair_ptr),
                    local(4, None, &ret),
                ],
                vec![
                    json!({"span": span, "kind": {"Assign": [borrow.clone(), {"Ref": {
                        "place": field, "kind": "Mut", "ptr_metadata": null
                    }}]}}),
                    json!({"span": span, "kind": {"Assign": [q.clone(), {"RawPtr": {
                        "place": place(1, &pair_ty), "kind": "Mut", "ptr_metadata": null
                    }}]}}),
                ],
                vec![json!({"Move": borrow}), json!({"Move": q})],
                json!([{
                    "def_id": 0,
                    "item_meta": meta(&["probe", "Pair"]),
                    "kind": {"Struct": [{"name": "word", "ty": word, "attr_info": null}]}
                }]),
                pair_ptr.clone(),
            )
        }
        RawAlias::UsizeSamePlace | RawAlias::UsizeReturned => {
            let word_place = place(1, &word);
            let borrow = place(2, &borrowed);
            let raw = place(3, &ptr);
            let q = place(4, &usize_ty());
            (
                1,
                vec![word.clone()],
                vec![
                    local(0, None, &ret),
                    local(1, Some("word"), &word),
                    local(2, None, &borrowed),
                    local(3, None, &ptr),
                    local(4, Some("q"), &usize_ty()),
                    local(5, None, &ret),
                ],
                vec![
                    json!({"span": span, "kind": {"Assign": [borrow.clone(), {"Ref": {
                        "place": word_place, "kind": "Mut", "ptr_metadata": null
                    }}]}}),
                    assign_to(raw.clone(), ptr_cast(borrow.clone(), &borrowed, &ptr)),
                    assign_scalar_cast(4, 3, &ptr, &usize_ty()),
                ],
                vec![json!({"Move": borrow}), json!({"Move": q})],
                json!([]),
                usize_ty(),
            )
        }
        RawAlias::UsizeConst => {
            let word_place = place(1, &word);
            let borrow = place(2, &borrowed);
            let q = place(3, &usize_ty());
            (
                1,
                vec![word.clone()],
                vec![
                    local(0, None, &ret),
                    local(1, Some("word"), &word),
                    local(2, None, &borrowed),
                    local(3, Some("q"), &usize_ty()),
                    local(4, None, &ret),
                ],
                vec![
                    json!({"span": span, "kind": {"Assign": [borrow.clone(), {"Ref": {
                        "place": word_place, "kind": "Mut", "ptr_metadata": null
                    }}]}}),
                    assign_to(
                        q.clone(),
                        json!({"Use": [{"Const": [
                        {"Integer": {"Unsigned": ["Usize", "0"]}},
                        {"Scalar": {"Integer": {"Unsigned": "Usize"}}}
                    ]}, "Yes"]}),
                    ),
                ],
                vec![json!({"Move": borrow}), json!({"Move": q})],
                json!([]),
                usize_ty(),
            )
        }
        RawAlias::UsizeOtherPlace => {
            let word_place = place(1, &word);
            let other = place(2, &word);
            let borrow = place(3, &borrowed);
            let other_borrow = place(4, &borrowed);
            let q = place(5, &usize_ty());
            (
                2,
                vec![word.clone(), word.clone()],
                vec![
                    local(0, None, &ret),
                    local(1, Some("word"), &word),
                    local(2, Some("other"), &word),
                    local(3, None, &borrowed),
                    local(4, None, &borrowed),
                    local(5, Some("q"), &usize_ty()),
                    local(6, None, &ret),
                ],
                vec![
                    json!({"span": span, "kind": {"Assign": [borrow.clone(), {"Ref": {
                        "place": word_place, "kind": "Mut", "ptr_metadata": null
                    }}]}}),
                    json!({"span": span, "kind": {"Assign": [other_borrow.clone(), {"Ref": {
                        "place": other, "kind": "Mut", "ptr_metadata": null
                    }}]}}),
                    assign_scalar_cast(5, 4, &borrowed, &usize_ty()),
                ],
                vec![json!({"Move": borrow}), json!({"Move": q})],
                json!([]),
                usize_ty(),
            )
        }
        RawAlias::UsizeNarrow => {
            let word_place = place(1, &word);
            let borrow = place(2, &borrowed);
            let narrow = u32_ty();
            let q = place(3, &narrow);
            (
                1,
                vec![word.clone()],
                vec![
                    local(0, None, &ret),
                    local(1, Some("word"), &word),
                    local(2, None, &borrowed),
                    local(3, Some("q"), &narrow),
                    local(4, None, &ret),
                ],
                vec![
                    json!({"span": span, "kind": {"Assign": [borrow.clone(), {"Ref": {
                        "place": word_place, "kind": "Mut", "ptr_metadata": null
                    }}]}}),
                    assign_scalar_cast(3, 2, &borrowed, &narrow),
                ],
                vec![json!({"Move": borrow}), json!({"Move": q})],
                json!([]),
                narrow,
            )
        }
        RawAlias::UsizeCovering => {
            let field = json!({
                "kind": {"Projection": [place(1, &pair_ty), {"Field": [null, 0]}]},
                "ty": word
            });
            let borrow = place(2, &borrowed);
            let pair_ref = place(3, &borrow_ty(&pair_ty, "Mut"));
            let q = place(4, &usize_ty());
            (
                1,
                vec![pair_ty.clone()],
                vec![
                    local(0, None, &ret),
                    local(1, Some("pair"), &pair_ty),
                    local(2, None, &borrowed),
                    local(3, None, &borrow_ty(&pair_ty, "Mut")),
                    local(4, Some("q"), &usize_ty()),
                    local(5, None, &ret),
                ],
                vec![
                    json!({"span": span, "kind": {"Assign": [borrow.clone(), {"Ref": {
                        "place": field, "kind": "Mut", "ptr_metadata": null
                    }}]}}),
                    json!({"span": span, "kind": {"Assign": [pair_ref.clone(), {"Ref": {
                        "place": place(1, &pair_ty), "kind": "Mut", "ptr_metadata": null
                    }}]}}),
                    assign_scalar_cast(4, 3, &borrow_ty(&pair_ty, "Mut"), &usize_ty()),
                ],
                vec![json!({"Move": borrow}), json!({"Move": q})],
                json!([{
                    "def_id": 0,
                    "item_meta": meta(&["probe", "Pair"]),
                    "kind": {"Struct": [{"name": "word", "ty": word, "attr_info": null}]}
                }]),
                usize_ty(),
            )
        }
    };
    let ret_local = locals.len() as u64 - 1;
    let fun = |id: u64, name: &[&str], inputs: Vec<Value>, body: Value| {
        json!({
            "def_id": id,
            "item_meta": meta(name),
            "signature": {"is_unsafe": false, "inputs": inputs, "output": ret.clone()},
            "body": body
        })
    };
    let caller = fun(
        0,
        &["probe", "write_hash"],
        inputs,
        json!({"Unstructured": {"span": span, "locals": {"arg_count": arg_count, "locals": locals}, "body": [
            {"statements": statements, "terminator": {"span": span, "kind": {"Call": {
                "call": {"func": {"Regular": {"kind": {"Fun": 1}, "generics": generics}},
                    "args": call_args}, "dest": place(ret_local, &ret),
                "target": 1, "on_unwind": 2
            }}}},
            {"statements": [{"span": span, "kind": {"Assign": [
                place(0, &ret),
                {"Use": [{"Read": place(ret_local, &ret)}, "Yes"]}
            ]}}], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}},
            {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "UnwindResume"}}
        ]}}),
    );
    let (sink_extra, sink_statements): (Vec<Value>, Vec<Value>) = match alias {
        RawAlias::UsizeSamePlace => (
            vec![local(3, Some("r"), &ptr)],
            vec![
                assign_deref(1, &ptr, const_use()),
                assign_scalar_cast(3, 2, &q_ty, &ptr),
                assign_to(place(0, &ret), copy_use(deref_place(place(3, &ptr), &ret))),
            ],
        ),
        RawAlias::UsizeReturned => (vec![], vec![assign_scalar_cast(0, 2, &q_ty, &ret)]),
        RawAlias::UsizeConst
        | RawAlias::UsizeOtherPlace
        | RawAlias::UsizeNarrow
        | RawAlias::UsizeCovering => (
            vec![],
            vec![
                assign_deref(1, &ptr, const_use()),
                assign_to(place(0, &ret), const_use()),
            ],
        ),
        RawAlias::CastSamePlace
        | RawAlias::OtherPlace
        | RawAlias::Unknown
        | RawAlias::CoveringPlace => (
            vec![],
            vec![
                assign_deref(1, &ptr, const_use()),
                assign_to(place(0, &ret), copy_use(deref_place(place(2, &q_ty), &ret))),
            ],
        ),
    };
    let mut sink_locals = vec![
        local(0, None, &ret),
        local(1, Some("p"), &ptr),
        local(2, Some("q"), &q_ty),
    ];
    sink_locals.extend(sink_extra);
    let sink_body = json!({"Unstructured": {
        "span": span,
        "locals": {"arg_count": 2, "locals": sink_locals},
        "body": [{"statements": sink_statements, "terminator": {"span": span, "kind": "Return"}}]
    }});
    let sink = fun(1, &["probe", "sink_pair"], vec![ptr, q_ty], sink_body);
    let file = json!({
        "charon_version": "0.1.201",
        "has_errors": false,
        "translated": {
            "crate_name": "probe",
            "type_decls": decls,
            "fun_decls": [caller, sink],
            "global_decls": [],
            "trait_decls": [],
            "trait_impls": []
        }
    });
    let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("probe fixture parses");
    lower_function(&llbc, "write_hash")
}

#[test]
fn raw_pointer_to_the_spilled_place_uses_that_address() {
    let graph = lower_raw_alias(RawAlias::CastSamePlace).unwrap_or_else(|err| {
        panic!("a raw pointer of the spilled place must use that address: {err}")
    });
    let ptrs = malloc_ptrs(&graph);
    assert_eq!(
        ptrs.len(),
        1,
        "one address for the place\n{}",
        op_lines(&graph)
    );
    let call = sink_call(&graph);
    assert_eq!(call_arg(call, 0), &ptrs[0]);
    assert_eq!(call_arg(call, 1), &ptrs[0]);
    assert!(
        ops(&graph).any(|op| matches!(op.kind, OpKind::RawFree { .. })),
        "the spill is freed after the call\n{}",
        op_lines(&graph)
    );
}

#[test]
fn raw_pointer_to_another_place_gets_its_own_address() {
    let graph = lower_raw_alias(RawAlias::OtherPlace)
        .unwrap_or_else(|err| panic!("a raw pointer of another bare local must spill: {err}"));
    let ptrs = malloc_ptrs(&graph);
    assert_eq!(
        ptrs.len(),
        2,
        "one address per bare local\n{}",
        op_lines(&graph)
    );
    assert_ne!(&ptrs[0], &ptrs[1]);
    let call = sink_call(&graph);
    let arg0 = call_arg(call, 0);
    let arg1 = call_arg(call, 1);
    assert_ne!(arg0, arg1, "the two places do not share an address");
    assert!(
        ptrs.iter().any(|ptr| ptr == arg0),
        "first argument is a spill address\n{}",
        op_lines(&graph)
    );
    assert!(
        ptrs.iter().any(|ptr| ptr == arg1),
        "second argument is a spill address\n{}",
        op_lines(&graph)
    );
    let frees = raw_ops(&graph, |kind| matches!(kind, OpKind::RawFree { .. }));
    assert_eq!(
        frees.len(),
        2,
        "each spill is freed after the call\n{}",
        op_lines(&graph)
    );
}

#[test]
fn raw_pointer_with_no_referent_is_not_lowered() {
    let err = lower_raw_alias(RawAlias::Unknown)
        .expect_err("a raw pointer with no referent must not lower");
    let msg = err.to_string();
    assert!(msg.contains("unspilled raw argument"), "{msg}");
}

#[test]
fn raw_pointer_covering_the_spilled_field_is_not_lowered() {
    let err = lower_raw_alias(RawAlias::CoveringPlace)
        .expect_err("a pointer that covers the spilled field must not lower");
    let msg = err.to_string();
    assert!(msg.contains("unspilled raw argument"), "{msg}");
}

#[test]
fn usize_alias_of_the_spilled_place_uses_that_address() {
    let graph = lower_raw_alias(RawAlias::UsizeSamePlace).unwrap_or_else(|err| {
        panic!("a usize cast of the spilled place must use that address: {err}")
    });
    let ptrs = malloc_ptrs(&graph);
    assert_eq!(
        ptrs.len(),
        1,
        "one address for the place\n{}",
        op_lines(&graph)
    );
    let call = sink_call(&graph);
    assert_eq!(call_arg(call, 0), &ptrs[0]);
    assert_eq!(call_arg(call, 1), &ptrs[0]);
    assert!(
        ops(&graph).any(|op| matches!(op.kind, OpKind::RawFree { .. })),
        "the spill is freed after the call\n{}",
        op_lines(&graph)
    );
}

#[test]
fn usize_alias_returned_from_the_callee_is_not_lowered() {
    let err = lower_raw_alias(RawAlias::UsizeReturned)
        .expect_err("returning the usize form of the spill address must not lower");
    let msg = err.to_string();
    assert!(msg.contains("call result"), "{msg}");
}

#[test]
fn usize_constant_stays_beside_the_spill() {
    let graph = lower_raw_alias(RawAlias::UsizeConst)
        .unwrap_or_else(|err| panic!("a constant usize must still free the spill: {err}"));
    let ptrs = malloc_ptrs(&graph);
    assert_eq!(ptrs.len(), 1, "one spilled place\n{}", op_lines(&graph));
    let call = sink_call(&graph);
    assert_eq!(call_arg(call, 0), &ptrs[0]);
    assert_ne!(call_arg(call, 1), &ptrs[0]);
}

#[test]
fn usize_of_another_place_stays_put() {
    let graph = lower_raw_alias(RawAlias::UsizeOtherPlace)
        .unwrap_or_else(|err| panic!("a usize of another place must still free the spill: {err}"));
    let ptrs = malloc_ptrs(&graph);
    assert_eq!(ptrs.len(), 1, "one spilled place\n{}", op_lines(&graph));
    let call = sink_call(&graph);
    assert_eq!(call_arg(call, 0), &ptrs[0]);
    assert_ne!(call_arg(call, 1), &ptrs[0]);
}

#[test]
fn narrow_integer_of_the_spilled_place_stays_put() {
    let graph = lower_raw_alias(RawAlias::UsizeNarrow).unwrap_or_else(|err| {
        panic!("a u32 cast of the spilled place must still free the spill: {err}")
    });
    let ptrs = malloc_ptrs(&graph);
    assert_eq!(ptrs.len(), 1, "one spilled place\n{}", op_lines(&graph));
    let call = sink_call(&graph);
    assert_eq!(call_arg(call, 0), &ptrs[0]);
    assert_ne!(call_arg(call, 1), &ptrs[0]);
}

#[test]
fn usize_covering_the_spilled_field_is_not_lowered() {
    let err = lower_raw_alias(RawAlias::UsizeCovering)
        .expect_err("a usize that covers the spilled field must not lower");
    let msg = err.to_string();
    assert!(msg.contains("unspilled raw argument"), "{msg}");
}

#[derive(Clone, Copy, Debug)]
enum PackedArg {
    /// `f(&mut word, (q,))` with `q = &raw mut word`.
    TupleRawSame,
    /// `q = &raw mut other`.
    TupleRawOther,
    /// `f(&mut word, ((q,),))`.
    NestedTupleRawSame,
    /// `f(&mut word, Hold { p: q })`.
    StructRawSame,
    /// `let pair2 = pair; f(&mut word, pair2)`.
    CopiedTupleRawSame,
    /// `f(&mut word, (1i64, 2i64))`.
    TupleI64,
    /// `q = &mut word as *mut i64 as usize`, packed in a tuple.
    TupleUsizeSame,
    /// `q = &mut other as usize`.
    TupleUsizeOther,
    /// `q` is the constant `0usize`.
    TupleUsizeConst,
    /// `q` is an incoming `*mut i64`.
    TupleUnknownRaw,
    /// `q = &mut word as u32`.
    TupleNarrow,
    /// `f(&mut word, &pair)` and `pair` holds `q`.
    RefOfTupleRawSame,
    /// `pair = (q_other,); pair.0 = q` after `q` names `word`.
    FieldStoreRawSame,
    /// `f(&mut word, [q])`.
    ArrayRawSame,
}

fn i64_const_operand(text: &str) -> Value {
    json!({"Const": [
        {"Integer": {"Signed": ["I64", text]}},
        {"Scalar": {"Integer": {"Signed": "I64"}}}
    ]})
}

fn usize_const_operand(text: &str) -> Value {
    json!({"Const": [
        {"Integer": {"Unsigned": ["Usize", text]}},
        {"Scalar": {"Integer": {"Unsigned": "Usize"}}}
    ]})
}

fn raw_mut_assign(dest: u64, dest_ty: &Value, src: Value) -> Value {
    assign_to(
        place(dest, dest_ty),
        json!({"RawPtr": {"place": src, "kind": "Mut", "ptr_metadata": null}}),
    )
}

fn lower_packed_alias(
    alias: PackedArg,
) -> Result<FunctionGraph, majit_translate::front::mir::LowerError> {
    let (span, generics, meta, local) = probe_parts();
    let word = i64_ty();
    let ret = i64_ty();
    let borrowed = borrow_ty(&word, "Mut");
    let ptr = raw_ptr(&word, "Mut");
    let narrow = u32_ty();
    let bits = usize_ty();
    let struct_ty = json!({"Adt": {"id": 0, "generics": generics.clone()}});
    let ptr_tuple = tuple_ty(vec![ptr.clone()]);
    let nested_tuple = tuple_ty(vec![ptr_tuple.clone()]);
    let i64_tuple = tuple_ty(vec![word.clone(), word.clone()]);
    let usize_tuple = tuple_ty(vec![bits.clone()]);
    let narrow_tuple = tuple_ty(vec![narrow.clone()]);
    let array = array_ty(&ptr);
    let pair_ref = borrow_ty(&ptr_tuple, "Shared");
    let (arg_count, inputs, locals, statements, second_ty, decls) = match alias {
        PackedArg::TupleRawSame => (
            1u64,
            vec![word.clone()],
            vec![
                local(0, None, &ret),
                local(1, Some("word"), &word),
                local(2, None, &borrowed),
                local(3, Some("q"), &ptr),
                local(4, Some("pair"), &ptr_tuple),
                local(5, None, &ret),
            ],
            vec![
                ref_assign_mut(2, &borrowed, place(1, &word)),
                raw_mut_assign(3, &ptr, place(1, &word)),
                assign_to(
                    place(4, &ptr_tuple),
                    tuple_of(vec![json!({"Read": place(3, &ptr)})]),
                ),
            ],
            ptr_tuple.clone(),
            json!([]),
        ),
        PackedArg::TupleRawOther => (
            2,
            vec![word.clone(), word.clone()],
            vec![
                local(0, None, &ret),
                local(1, Some("word"), &word),
                local(2, Some("other"), &word),
                local(3, None, &borrowed),
                local(4, Some("q"), &ptr),
                local(5, Some("pair"), &ptr_tuple),
                local(6, None, &ret),
            ],
            vec![
                ref_assign_mut(3, &borrowed, place(1, &word)),
                raw_mut_assign(4, &ptr, place(2, &word)),
                assign_to(
                    place(5, &ptr_tuple),
                    tuple_of(vec![json!({"Read": place(4, &ptr)})]),
                ),
            ],
            ptr_tuple.clone(),
            json!([]),
        ),
        PackedArg::NestedTupleRawSame => (
            1,
            vec![word.clone()],
            vec![
                local(0, None, &ret),
                local(1, Some("word"), &word),
                local(2, None, &borrowed),
                local(3, Some("q"), &ptr),
                local(4, Some("inner"), &ptr_tuple),
                local(5, Some("outer"), &nested_tuple),
                local(6, None, &ret),
            ],
            vec![
                ref_assign_mut(2, &borrowed, place(1, &word)),
                raw_mut_assign(3, &ptr, place(1, &word)),
                assign_to(
                    place(4, &ptr_tuple),
                    tuple_of(vec![json!({"Read": place(3, &ptr)})]),
                ),
                assign_to(
                    place(5, &nested_tuple),
                    tuple_of(vec![json!({"Read": place(4, &ptr_tuple)})]),
                ),
            ],
            nested_tuple.clone(),
            json!([]),
        ),
        PackedArg::StructRawSame => (
            1,
            vec![word.clone()],
            vec![
                local(0, None, &ret),
                local(1, Some("word"), &word),
                local(2, None, &borrowed),
                local(3, Some("q"), &ptr),
                local(4, Some("hold"), &struct_ty),
                local(5, None, &ret),
            ],
            vec![
                ref_assign_mut(2, &borrowed, place(1, &word)),
                raw_mut_assign(3, &ptr, place(1, &word)),
                assign_to(
                    place(4, &struct_ty),
                    json!({"Aggregate": [{"Adt": [0, null]}, [json!({"Read": place(3, &ptr)})]]}),
                ),
            ],
            struct_ty.clone(),
            json!([{
                "def_id": 0,
                "item_meta": meta(&["probe", "Hold"]),
                "kind": {"Struct": [field_decl("p", &ptr)]},
                "src": "Normal"
            }]),
        ),
        PackedArg::CopiedTupleRawSame => (
            1,
            vec![word.clone()],
            vec![
                local(0, None, &ret),
                local(1, Some("word"), &word),
                local(2, None, &borrowed),
                local(3, Some("q"), &ptr),
                local(4, Some("pair"), &ptr_tuple),
                local(5, Some("pair2"), &ptr_tuple),
                local(6, None, &ret),
            ],
            vec![
                ref_assign_mut(2, &borrowed, place(1, &word)),
                raw_mut_assign(3, &ptr, place(1, &word)),
                assign_to(
                    place(4, &ptr_tuple),
                    tuple_of(vec![json!({"Read": place(3, &ptr)})]),
                ),
                assign_to(place(5, &ptr_tuple), copy_use(place(4, &ptr_tuple))),
            ],
            ptr_tuple.clone(),
            json!([]),
        ),
        PackedArg::TupleI64 => (
            1,
            vec![word.clone()],
            vec![
                local(0, None, &ret),
                local(1, Some("word"), &word),
                local(2, None, &borrowed),
                local(3, Some("pair"), &i64_tuple),
                local(4, None, &ret),
            ],
            vec![
                ref_assign_mut(2, &borrowed, place(1, &word)),
                assign_to(
                    place(3, &i64_tuple),
                    tuple_of(vec![i64_const_operand("1"), i64_const_operand("2")]),
                ),
            ],
            i64_tuple.clone(),
            json!([]),
        ),
        PackedArg::TupleUsizeSame => (
            1,
            vec![word.clone()],
            vec![
                local(0, None, &ret),
                local(1, Some("word"), &word),
                local(2, None, &borrowed),
                local(3, None, &ptr),
                local(4, Some("q"), &bits),
                local(5, Some("pair"), &usize_tuple),
                local(6, None, &ret),
            ],
            vec![
                ref_assign_mut(2, &borrowed, place(1, &word)),
                assign_to(
                    place(3, &ptr),
                    ptr_cast(place(2, &borrowed), &borrowed, &ptr),
                ),
                assign_scalar_cast(4, 3, &ptr, &bits),
                assign_to(
                    place(5, &usize_tuple),
                    tuple_of(vec![json!({"Read": place(4, &bits)})]),
                ),
            ],
            usize_tuple.clone(),
            json!([]),
        ),
        PackedArg::TupleUsizeOther => (
            2,
            vec![word.clone(), word.clone()],
            vec![
                local(0, None, &ret),
                local(1, Some("word"), &word),
                local(2, Some("other"), &word),
                local(3, None, &borrowed),
                local(4, None, &borrowed),
                local(5, Some("q"), &bits),
                local(6, Some("pair"), &usize_tuple),
                local(7, None, &ret),
            ],
            vec![
                ref_assign_mut(3, &borrowed, place(1, &word)),
                ref_assign_mut(4, &borrowed, place(2, &word)),
                assign_scalar_cast(5, 4, &borrowed, &bits),
                assign_to(
                    place(6, &usize_tuple),
                    tuple_of(vec![json!({"Read": place(5, &bits)})]),
                ),
            ],
            usize_tuple.clone(),
            json!([]),
        ),
        PackedArg::TupleUsizeConst => (
            1,
            vec![word.clone()],
            vec![
                local(0, None, &ret),
                local(1, Some("word"), &word),
                local(2, None, &borrowed),
                local(3, Some("pair"), &usize_tuple),
                local(4, None, &ret),
            ],
            vec![
                ref_assign_mut(2, &borrowed, place(1, &word)),
                assign_to(
                    place(3, &usize_tuple),
                    tuple_of(vec![usize_const_operand("0")]),
                ),
            ],
            usize_tuple.clone(),
            json!([]),
        ),
        PackedArg::TupleUnknownRaw => (
            2,
            vec![word.clone(), ptr.clone()],
            vec![
                local(0, None, &ret),
                local(1, Some("word"), &word),
                local(2, Some("q"), &ptr),
                local(3, None, &borrowed),
                local(4, Some("pair"), &ptr_tuple),
                local(5, None, &ret),
            ],
            vec![
                ref_assign_mut(3, &borrowed, place(1, &word)),
                assign_to(
                    place(4, &ptr_tuple),
                    tuple_of(vec![json!({"Read": place(2, &ptr)})]),
                ),
            ],
            ptr_tuple.clone(),
            json!([]),
        ),
        PackedArg::TupleNarrow => (
            1,
            vec![word.clone()],
            vec![
                local(0, None, &ret),
                local(1, Some("word"), &word),
                local(2, None, &borrowed),
                local(3, Some("q"), &narrow),
                local(4, Some("pair"), &narrow_tuple),
                local(5, None, &ret),
            ],
            vec![
                ref_assign_mut(2, &borrowed, place(1, &word)),
                assign_scalar_cast(3, 2, &borrowed, &narrow),
                assign_to(
                    place(4, &narrow_tuple),
                    tuple_of(vec![json!({"Read": place(3, &narrow)})]),
                ),
            ],
            narrow_tuple.clone(),
            json!([]),
        ),
        PackedArg::RefOfTupleRawSame => (
            1,
            vec![word.clone()],
            vec![
                local(0, None, &ret),
                local(1, Some("word"), &word),
                local(2, None, &borrowed),
                local(3, Some("q"), &ptr),
                local(4, Some("pair"), &ptr_tuple),
                local(5, Some("r"), &pair_ref),
                local(6, None, &ret),
            ],
            vec![
                ref_assign_mut(2, &borrowed, place(1, &word)),
                raw_mut_assign(3, &ptr, place(1, &word)),
                assign_to(
                    place(4, &ptr_tuple),
                    tuple_of(vec![json!({"Read": place(3, &ptr)})]),
                ),
                ref_assign(5, &pair_ref, place(4, &ptr_tuple)),
            ],
            pair_ref.clone(),
            json!([]),
        ),
        PackedArg::FieldStoreRawSame => (
            2,
            vec![word.clone(), word.clone()],
            vec![
                local(0, None, &ret),
                local(1, Some("word"), &word),
                local(2, Some("other"), &word),
                local(3, None, &borrowed),
                local(4, Some("q_other"), &ptr),
                local(5, Some("q"), &ptr),
                local(6, Some("pair"), &ptr_tuple),
                local(7, None, &ret),
            ],
            vec![
                ref_assign_mut(3, &borrowed, place(1, &word)),
                raw_mut_assign(4, &ptr, place(2, &word)),
                raw_mut_assign(5, &ptr, place(1, &word)),
                assign_to(
                    place(6, &ptr_tuple),
                    tuple_of(vec![json!({"Read": place(4, &ptr)})]),
                ),
                assign_to(
                    field_place(6, &ptr_tuple, 0, &ptr),
                    copy_use(place(5, &ptr)),
                ),
            ],
            ptr_tuple.clone(),
            json!([]),
        ),
        PackedArg::ArrayRawSame => (
            1,
            vec![word.clone()],
            vec![
                local(0, None, &ret),
                local(1, Some("word"), &word),
                local(2, None, &borrowed),
                local(3, Some("q"), &ptr),
                local(4, Some("arr"), &array),
                local(5, None, &ret),
            ],
            vec![
                ref_assign_mut(2, &borrowed, place(1, &word)),
                raw_mut_assign(3, &ptr, place(1, &word)),
                assign_to(
                    place(4, &array),
                    array_of(&ptr, vec![json!({"Read": place(3, &ptr)})]),
                ),
            ],
            array.clone(),
            json!([]),
        ),
    };
    let ret_local = locals.len() as u64 - 1;
    let pair_local = ret_local - 1;
    let fun = |id: u64, name: &[&str], fun_inputs: Vec<Value>, body: Value| {
        json!({
            "def_id": id,
            "item_meta": meta(name),
            "signature": {"is_unsafe": false, "inputs": fun_inputs, "output": ret.clone()},
            "body": body
        })
    };
    let caller = fun(
        0,
        &["probe", "write_hash"],
        inputs,
        json!({"Unstructured": {"span": span, "locals": {"arg_count": arg_count, "locals": locals}, "body": [
            {"statements": statements, "terminator": {"span": span, "kind": {"Call": {
                "call": {"func": {"Regular": {"kind": {"Fun": 1}, "generics": generics}},
                    "args": [{"Move": place(if arg_count == 1 { 2 } else { 3 }, &borrowed)}, {"Move": place(pair_local, &second_ty)}]}, "dest": place(ret_local, &ret),
                "target": 1, "on_unwind": 2
            }}}},
            {"statements": [{"span": span, "kind": {"Assign": [
                place(0, &ret),
                {"Use": [{"Read": place(ret_local, &ret)}, "Yes"]}
            ]}}], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}},
            {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "UnwindResume"}}
        ]}}),
    );
    let sink_inputs = vec![ptr.clone(), second_ty.clone()];
    let sink = fun(
        1,
        &["probe", "sink_pair"],
        sink_inputs.clone(),
        idle_body(&ret, &sink_inputs),
    );
    let file = json!({
        "charon_version": "0.1.201",
        "has_errors": false,
        "translated": {
            "crate_name": "probe",
            "type_decls": decls,
            "fun_decls": [caller, sink],
            "global_decls": [],
            "trait_decls": [],
            "trait_impls": []
        }
    });
    let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("probe fixture parses");
    lower_function(&llbc, "write_hash")
}

fn ref_assign_mut(dest: u64, dest_ty: &Value, src: Value) -> Value {
    let (span, _, _, _) = probe_parts();
    json!({"span": span, "kind": {"Assign": [
        place(dest, dest_ty),
        {"Ref": {"place": src, "kind": "Mut", "ptr_metadata": null}}
    ]}})
}

fn assert_packed_escapes(alias: PackedArg) {
    let err = lower_packed_alias(alias)
        .expect_err(&format!("a packed spill alias must not lower: {alias:?}"));
    let msg = err.to_string();
    assert!(msg.contains("unspilled raw argument"), "{alias:?}: {msg}");
}

fn assert_packed_frees(alias: PackedArg) {
    let graph = lower_packed_alias(alias).unwrap_or_else(|err| {
        panic!("a packed value that misses the spill must still lower ({alias:?}): {err}")
    });
    let ptrs = malloc_ptrs(&graph);
    assert_eq!(
        ptrs.len(),
        1,
        "{alias:?}: one spilled place\n{}",
        op_lines(&graph)
    );
    let call = sink_call(&graph);
    assert_eq!(call_arg(call, 0), &ptrs[0], "{alias:?}");
    assert_ne!(
        call_arg(call, 1),
        &ptrs[0],
        "{alias:?}: the packed argument stays the caller's value\n{}",
        op_lines(&graph)
    );
    assert!(
        ops(&graph).any(|op| matches!(op.kind, OpKind::RawFree { .. })),
        "{alias:?}: the spill is freed after the call\n{}",
        op_lines(&graph)
    );
}

#[test]
fn packed_raw_aliases_of_the_spilled_place_are_not_lowered() {
    for arg in [
        PackedArg::TupleRawSame,
        PackedArg::NestedTupleRawSame,
        PackedArg::StructRawSame,
        PackedArg::CopiedTupleRawSame,
        PackedArg::TupleUsizeSame,
        PackedArg::TupleUnknownRaw,
        PackedArg::RefOfTupleRawSame,
        PackedArg::FieldStoreRawSame,
        PackedArg::ArrayRawSame,
    ] {
        assert_packed_escapes(arg);
    }
}

#[test]
fn packed_values_beside_the_spill_still_free() {
    for arg in [
        PackedArg::TupleRawOther,
        PackedArg::TupleI64,
        PackedArg::TupleUsizeOther,
        PackedArg::TupleUsizeConst,
        PackedArg::TupleNarrow,
    ] {
        assert_packed_frees(arg);
    }
}

#[derive(Clone, Copy, Debug)]
enum TracedInt {
    /// `f(&mut word, pair.0)` with `pair = (q,)` and `q` naming `word`.
    FieldSame,
    /// `pair.0` names `other`.
    FieldOther,
    /// `pair.0` is the literal `0usize`.
    FieldConst,
    /// The second parameter is an incoming `usize`.
    Param,
    /// `q = usize_source(); f(&mut word, q)`.
    CallResult,
    /// The second argument is the literal `0usize`.
    DirectConst,
    /// `f(&mut word, (q,))` and `q` is an incoming `usize`.
    TupleParam,
    /// `f(&mut word, (pair.0,))` and `pair.0` names `word`.
    TupleFieldSame,
    /// `q = 1usize + 2usize`.
    Sum,
    /// `let bits = pair.0` and `pair.0` names `word`.
    CopiedField,
    /// `pair = (q,); pair.0 = q` with `q` naming `word`. Pass `pair.0`.
    SameStore,
    /// `pair = (0usize,); pair.0 = q` with `q` naming `word`. Pass `pair.0`.
    ConflictStore,
    /// `q = &mut word as u8 as usize`.
    RoundTripU8,
}

fn lower_traced_int(
    kind: TracedInt,
) -> Result<FunctionGraph, majit_translate::front::mir::LowerError> {
    let (span, generics, meta, local) = probe_parts();
    let word = i64_ty();
    let ret = i64_ty();
    let borrowed = borrow_ty(&word, "Mut");
    let ptr = raw_ptr(&word, "Mut");
    let bits = usize_ty();
    let narrow = u8_ty();
    let usize_tuple = tuple_ty(vec![bits.clone()]);
    let (arg_count, inputs, locals, statements, call_args, second_ty) = match kind {
        TracedInt::FieldSame | TracedInt::SameStore => (
            1u64,
            vec![word.clone()],
            vec![
                local(0, None, &ret),
                local(1, Some("word"), &word),
                local(2, None, &borrowed),
                local(3, None, &ptr),
                local(4, Some("q"), &bits),
                local(5, Some("pair"), &usize_tuple),
                local(6, None, &ret),
            ],
            {
                let mut stmts = vec![
                    ref_assign_mut(2, &borrowed, place(1, &word)),
                    assign_to(
                        place(3, &ptr),
                        ptr_cast(place(2, &borrowed), &borrowed, &ptr),
                    ),
                    assign_scalar_cast(4, 3, &ptr, &bits),
                    assign_to(
                        place(5, &usize_tuple),
                        tuple_of(vec![json!({"Read": place(4, &bits)})]),
                    ),
                ];
                if matches!(kind, TracedInt::SameStore) {
                    stmts.push(assign_to(
                        field_place(5, &usize_tuple, 0, &bits),
                        copy_use(place(4, &bits)),
                    ));
                }
                stmts
            },
            vec![
                json!({"Move": place(2, &borrowed)}),
                json!({"Move": field_place(5, &usize_tuple, 0, &bits)}),
            ],
            bits.clone(),
        ),
        TracedInt::FieldOther => (
            2,
            vec![word.clone(), word.clone()],
            vec![
                local(0, None, &ret),
                local(1, Some("word"), &word),
                local(2, Some("other"), &word),
                local(3, None, &borrowed),
                local(4, None, &borrowed),
                local(5, Some("q"), &bits),
                local(6, Some("pair"), &usize_tuple),
                local(7, None, &ret),
            ],
            vec![
                ref_assign_mut(3, &borrowed, place(1, &word)),
                ref_assign_mut(4, &borrowed, place(2, &word)),
                assign_scalar_cast(5, 4, &borrowed, &bits),
                assign_to(
                    place(6, &usize_tuple),
                    tuple_of(vec![json!({"Read": place(5, &bits)})]),
                ),
            ],
            vec![
                json!({"Move": place(3, &borrowed)}),
                json!({"Move": field_place(6, &usize_tuple, 0, &bits)}),
            ],
            bits.clone(),
        ),
        TracedInt::FieldConst => (
            1,
            vec![word.clone()],
            vec![
                local(0, None, &ret),
                local(1, Some("word"), &word),
                local(2, None, &borrowed),
                local(3, Some("pair"), &usize_tuple),
                local(4, None, &ret),
            ],
            vec![
                ref_assign_mut(2, &borrowed, place(1, &word)),
                assign_to(
                    place(3, &usize_tuple),
                    tuple_of(vec![usize_const_operand("0")]),
                ),
            ],
            vec![
                json!({"Move": place(2, &borrowed)}),
                json!({"Move": field_place(3, &usize_tuple, 0, &bits)}),
            ],
            bits.clone(),
        ),
        TracedInt::Param => (
            2,
            vec![word.clone(), bits.clone()],
            vec![
                local(0, None, &ret),
                local(1, Some("word"), &word),
                local(2, Some("q"), &bits),
                local(3, None, &borrowed),
                local(4, None, &ret),
            ],
            vec![ref_assign_mut(3, &borrowed, place(1, &word))],
            vec![
                json!({"Move": place(3, &borrowed)}),
                json!({"Read": place(2, &bits)}),
            ],
            bits.clone(),
        ),
        TracedInt::CallResult => (
            1,
            vec![word.clone()],
            vec![
                local(0, None, &ret),
                local(1, Some("word"), &word),
                local(2, None, &borrowed),
                local(3, Some("q"), &bits),
                local(4, None, &ret),
            ],
            vec![ref_assign_mut(2, &borrowed, place(1, &word))],
            vec![
                json!({"Move": place(2, &borrowed)}),
                json!({"Move": place(3, &bits)}),
            ],
            bits.clone(),
        ),
        TracedInt::DirectConst => (
            1,
            vec![word.clone()],
            vec![
                local(0, None, &ret),
                local(1, Some("word"), &word),
                local(2, None, &borrowed),
                local(3, None, &ret),
            ],
            vec![ref_assign_mut(2, &borrowed, place(1, &word))],
            vec![
                json!({"Move": place(2, &borrowed)}),
                usize_const_operand("0"),
            ],
            bits.clone(),
        ),
        TracedInt::TupleParam => (
            2,
            vec![word.clone(), bits.clone()],
            vec![
                local(0, None, &ret),
                local(1, Some("word"), &word),
                local(2, Some("q"), &bits),
                local(3, None, &borrowed),
                local(4, Some("pair"), &usize_tuple),
                local(5, None, &ret),
            ],
            vec![
                ref_assign_mut(3, &borrowed, place(1, &word)),
                assign_to(
                    place(4, &usize_tuple),
                    tuple_of(vec![json!({"Read": place(2, &bits)})]),
                ),
            ],
            vec![
                json!({"Move": place(3, &borrowed)}),
                json!({"Move": place(4, &usize_tuple)}),
            ],
            usize_tuple.clone(),
        ),
        TracedInt::TupleFieldSame => (
            1,
            vec![word.clone()],
            vec![
                local(0, None, &ret),
                local(1, Some("word"), &word),
                local(2, None, &borrowed),
                local(3, None, &ptr),
                local(4, Some("q"), &bits),
                local(5, Some("pair"), &usize_tuple),
                local(6, Some("outer"), &usize_tuple),
                local(7, None, &ret),
            ],
            vec![
                ref_assign_mut(2, &borrowed, place(1, &word)),
                assign_to(
                    place(3, &ptr),
                    ptr_cast(place(2, &borrowed), &borrowed, &ptr),
                ),
                assign_scalar_cast(4, 3, &ptr, &bits),
                assign_to(
                    place(5, &usize_tuple),
                    tuple_of(vec![json!({"Read": place(4, &bits)})]),
                ),
                assign_to(
                    place(6, &usize_tuple),
                    tuple_of(vec![json!({
                        "Read": field_place(5, &usize_tuple, 0, &bits)
                    })]),
                ),
            ],
            vec![
                json!({"Move": place(2, &borrowed)}),
                json!({"Move": place(6, &usize_tuple)}),
            ],
            usize_tuple.clone(),
        ),
        TracedInt::Sum => (
            1,
            vec![word.clone()],
            vec![
                local(0, None, &ret),
                local(1, Some("word"), &word),
                local(2, None, &borrowed),
                local(3, Some("q"), &bits),
                local(4, None, &ret),
            ],
            vec![
                ref_assign_mut(2, &borrowed, place(1, &word)),
                assign_to(
                    place(3, &bits),
                    json!({"BinaryOp": [
                        "Add",
                        usize_const_operand("1"),
                        usize_const_operand("2")
                    ]}),
                ),
            ],
            vec![
                json!({"Move": place(2, &borrowed)}),
                json!({"Move": place(3, &bits)}),
            ],
            bits.clone(),
        ),
        TracedInt::CopiedField => (
            1,
            vec![word.clone()],
            vec![
                local(0, None, &ret),
                local(1, Some("word"), &word),
                local(2, None, &borrowed),
                local(3, None, &ptr),
                local(4, Some("q"), &bits),
                local(5, Some("pair"), &usize_tuple),
                local(6, Some("bits"), &bits),
                local(7, None, &ret),
            ],
            vec![
                ref_assign_mut(2, &borrowed, place(1, &word)),
                assign_to(
                    place(3, &ptr),
                    ptr_cast(place(2, &borrowed), &borrowed, &ptr),
                ),
                assign_scalar_cast(4, 3, &ptr, &bits),
                assign_to(
                    place(5, &usize_tuple),
                    tuple_of(vec![json!({"Read": place(4, &bits)})]),
                ),
                assign_to(
                    place(6, &bits),
                    copy_use(field_place(5, &usize_tuple, 0, &bits)),
                ),
            ],
            vec![
                json!({"Move": place(2, &borrowed)}),
                json!({"Move": place(6, &bits)}),
            ],
            bits.clone(),
        ),
        TracedInt::ConflictStore => (
            1,
            vec![word.clone()],
            vec![
                local(0, None, &ret),
                local(1, Some("word"), &word),
                local(2, None, &borrowed),
                local(3, None, &ptr),
                local(4, Some("q"), &bits),
                local(5, Some("pair"), &usize_tuple),
                local(6, None, &ret),
            ],
            vec![
                ref_assign_mut(2, &borrowed, place(1, &word)),
                assign_to(
                    place(3, &ptr),
                    ptr_cast(place(2, &borrowed), &borrowed, &ptr),
                ),
                assign_scalar_cast(4, 3, &ptr, &bits),
                assign_to(
                    place(5, &usize_tuple),
                    tuple_of(vec![usize_const_operand("0")]),
                ),
                assign_to(
                    field_place(5, &usize_tuple, 0, &bits),
                    copy_use(place(4, &bits)),
                ),
            ],
            vec![
                json!({"Move": place(2, &borrowed)}),
                json!({"Move": field_place(5, &usize_tuple, 0, &bits)}),
            ],
            bits.clone(),
        ),
        TracedInt::RoundTripU8 => (
            1,
            vec![word.clone()],
            vec![
                local(0, None, &ret),
                local(1, Some("word"), &word),
                local(2, None, &borrowed),
                local(3, Some("narrow"), &narrow),
                local(4, Some("q"), &bits),
                local(5, None, &ret),
            ],
            vec![
                ref_assign_mut(2, &borrowed, place(1, &word)),
                assign_scalar_cast(3, 2, &borrowed, &narrow),
                assign_scalar_cast(4, 3, &narrow, &bits),
            ],
            vec![
                json!({"Move": place(2, &borrowed)}),
                json!({"Move": place(4, &bits)}),
            ],
            bits.clone(),
        ),
    };
    let ret_local = locals.len() as u64 - 1;
    let fun = |id: u64, name: &[&str], fun_inputs: Vec<Value>, body: Value| {
        json!({
            "def_id": id,
            "item_meta": meta(name),
            "signature": {"is_unsafe": false, "inputs": fun_inputs, "output": ret.clone()},
            "body": body
        })
    };
    let sink_call = json!({"statements": statements, "terminator": {"span": span, "kind": {"Call": {
        "call": {"func": {"Regular": {"kind": {"Fun": 1}, "generics": generics.clone()}},
            "args": call_args}, "dest": place(ret_local, &ret),
        "target": if matches!(kind, TracedInt::CallResult) { 2 } else { 1 },
        "on_unwind": if matches!(kind, TracedInt::CallResult) { 3 } else { 2 }
    }}}});
    let body = if matches!(kind, TracedInt::CallResult) {
        json!([
            {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": {"Call": {
                "call": {"func": {"Regular": {"kind": {"Fun": 2}, "generics": generics.clone()}},
                    "args": []}, "dest": place(3, &bits),
                "target": 1, "on_unwind": 3
            }}}},
            sink_call,
            {"statements": [{"span": span, "kind": {"Assign": [
                place(0, &ret),
                {"Use": [{"Read": place(ret_local, &ret)}, "Yes"]}
            ]}}], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}},
            {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "UnwindResume"}}
        ])
    } else {
        json!([
            sink_call,
            {"statements": [{"span": span, "kind": {"Assign": [
                place(0, &ret),
                {"Use": [{"Read": place(ret_local, &ret)}, "Yes"]}
            ]}}], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}},
            {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "UnwindResume"}}
        ])
    };
    let caller = fun(
        0,
        &["probe", "write_hash"],
        inputs,
        json!({"Unstructured": {"span": span, "locals": {"arg_count": arg_count, "locals": locals}, "body": body}}),
    );
    let sink_inputs = vec![ptr.clone(), second_ty];
    let sink = fun(
        1,
        &["probe", "sink_pair"],
        sink_inputs.clone(),
        idle_body(&ret, &sink_inputs),
    );
    let mut funs = vec![caller, sink];
    if matches!(kind, TracedInt::CallResult) {
        funs.push(json!({
            "def_id": 2,
            "item_meta": meta(&["probe", "usize_source"]),
            "signature": {"is_unsafe": false, "inputs": [], "output": bits.clone()},
            "body": idle_body(&bits, &[])
        }));
    }
    let file = json!({
        "charon_version": "0.1.201",
        "has_errors": false,
        "translated": {
            "crate_name": "probe",
            "type_decls": [],
            "fun_decls": funs,
            "global_decls": [],
            "trait_decls": [],
            "trait_impls": []
        }
    });
    let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("probe fixture parses");
    lower_function(&llbc, "write_hash")
}

fn assert_traced_escapes(kind: TracedInt) {
    let err = lower_traced_int(kind).expect_err(&format!(
        "an untraced address-sized integer must not lower: {kind:?}"
    ));
    let msg = err.to_string();
    assert!(msg.contains("unspilled raw argument"), "{kind:?}: {msg}");
}

fn assert_traced_frees(kind: TracedInt) {
    let graph = lower_traced_int(kind).unwrap_or_else(|err| {
        panic!("an integer that misses the spill must still lower ({kind:?}): {err}")
    });
    let ptrs = malloc_ptrs(&graph);
    assert_eq!(
        ptrs.len(),
        1,
        "{kind:?}: one spilled place\n{}",
        op_lines(&graph)
    );
    let call = sink_call(&graph);
    assert_eq!(call_arg(call, 0), &ptrs[0], "{kind:?}");
    assert_ne!(
        call_arg(call, 1),
        &ptrs[0],
        "{kind:?}: the integer stays the caller's value\n{}",
        op_lines(&graph)
    );
    assert!(
        ops(&graph).any(|op| matches!(op.kind, OpKind::RawFree { .. })),
        "{kind:?}: the spill is freed after the call\n{}",
        op_lines(&graph)
    );
}

fn assert_traced_relocates(kind: TracedInt) {
    let graph = lower_traced_int(kind).unwrap_or_else(|err| {
        panic!("a field that names the spill must use that address ({kind:?}): {err}")
    });
    let ptrs = malloc_ptrs(&graph);
    assert_eq!(
        ptrs.len(),
        1,
        "{kind:?}: one spilled place\n{}",
        op_lines(&graph)
    );
    let call = sink_call(&graph);
    assert_eq!(call_arg(call, 0), &ptrs[0], "{kind:?}");
    assert_eq!(
        call_arg(call, 1),
        &ptrs[0],
        "{kind:?}: the integer is the spill pointer\n{}",
        op_lines(&graph)
    );
    assert!(
        ops(&graph).any(|op| matches!(op.kind, OpKind::RawFree { .. })),
        "{kind:?}: the spill is freed after the call\n{}",
        op_lines(&graph)
    );
}

#[test]
fn traced_usize_aliases_are_not_lowered() {
    for arg in [
        TracedInt::Param,
        TracedInt::CallResult,
        TracedInt::TupleParam,
        TracedInt::TupleFieldSame,
        TracedInt::Sum,
        TracedInt::ConflictStore,
        TracedInt::RoundTripU8,
    ] {
        assert_traced_escapes(arg);
    }
}

#[test]
fn traced_usize_aliases_use_the_spill_address() {
    for arg in [
        TracedInt::FieldSame,
        TracedInt::CopiedField,
        TracedInt::SameStore,
    ] {
        assert_traced_relocates(arg);
    }
}

#[test]
fn traced_usize_values_beside_the_spill_still_free() {
    for arg in [
        TracedInt::FieldOther,
        TracedInt::FieldConst,
        TracedInt::DirectConst,
    ] {
        assert_traced_frees(arg);
    }
}

fn lower_field_out() -> FunctionGraph {
    let (span, generics, meta, local) = probe_parts();
    let word = i64_ty();
    let ret = i64_ty();
    let empty_g = generics.clone();
    let pair_ty = json!({"Adt": {"id": 0, "generics": empty_g}});
    let borrowed = borrow_ty(&word, "Mut");
    let field = json!({
        "kind": {"Projection": [place(1, &pair_ty), {"Field": [null, 0]}]},
        "ty": word
    });
    let borrow = place(2, &borrowed);
    let pair_decl = json!({
        "def_id": 0,
        "item_meta": meta(&["probe", "Pair"]),
        "kind": {"Struct": [{"name": "word", "ty": word, "attr_info": null}]}
    });
    let fun = |id: u64, name: &[&str], inputs: Vec<Value>, body: Value| {
        json!({
            "def_id": id,
            "item_meta": meta(name),
            "signature": {"is_unsafe": false, "inputs": inputs, "output": ret.clone()},
            "body": body
        })
    };
    let caller = fun(
        0,
        &["probe", "write_hash"],
        vec![pair_ty.clone()],
        json!({"Unstructured": {"span": span, "locals": {"arg_count": 1, "locals": [
            local(0, None, &ret),
            local(1, Some("pair"), &pair_ty),
            local(2, None, &borrowed),
            local(3, None, &ret)
        ]}, "body": [
            {"statements": [
                {"span": span, "kind": {"Assign": [borrow.clone(), {"Ref": {
                    "place": field, "kind": "Mut", "ptr_metadata": null
                }}]}}
            ], "kind": "Regular", "terminator": {"span": span, "kind": {"Call": {
                "call": {"func": {"Regular": {"kind": {"Fun": 1}, "generics": generics}},
                    "args": [{"Move": borrow}]}, "dest": place(3, &ret),
                "target": 1, "on_unwind": 2
            }}}},
            {"statements": [{"span": span, "kind": {"Assign": [
                place(0, &ret),
                {"Use": [{"Read": place(3, &ret)}, "Yes"]}
            ]}}], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}},
            {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "UnwindResume"}}
        ]}}),
    );
    let params = vec![raw_ptr(&word, "Mut")];
    let sink = fun(
        1,
        &["probe", "sink_pair"],
        params.clone(),
        idle_body(&ret, &params),
    );
    probe_graph(json!([pair_decl]), json!([caller, sink]), "write_hash")
}

#[test]
fn mut_borrow_of_struct_field_writes_the_word_back() {
    let graph = lower_field_out();
    let pair = input_var(&graph, "pair");
    let ptrs = malloc_ptrs(&graph);
    assert_eq!(
        ptrs.len(),
        1,
        "one spill for the field\n{}",
        op_lines(&graph)
    );
    let ptr = &ptrs[0];
    let reads = raw_ops(&graph, |kind| matches!(kind, OpKind::FieldRead { .. }));
    assert_eq!(reads.len(), 1, "one field read\n{}", op_lines(&graph));
    let read_var = reads[0].result.as_ref().expect("FieldRead result");
    match &reads[0].kind {
        OpKind::FieldRead {
            base,
            field,
            ty: ValueType::Int,
            ..
        } if base == pair
            && field.name == "word"
            && field.owner_root.as_deref() == Some("Pair") => {}
        other => panic!("the spill reads pair.word, got {other:?}"),
    }
    match &raw_ops(&graph, |kind| matches!(kind, OpKind::RawStore { .. }))[0].kind {
        OpKind::RawStore {
            base,
            value,
            item_ty: ValueType::Int,
            itemsize: 8,
            is_item_signed: true,
            ..
        } if base == ptr && value == read_var => {}
        other => panic!("the store writes the field read, got {other:?}"),
    }
    let call = sink_call(&graph);
    assert_eq!(
        call_arg(call, 0),
        ptr,
        "the raw parameter receives the address"
    );
    let loads = raw_ops(&graph, |kind| matches!(kind, OpKind::RawLoad { .. }));
    assert_eq!(
        loads.len(),
        1,
        "the mutable parameter reloads\n{}",
        op_lines(&graph)
    );
    let loaded = loads[0].result.as_ref().expect("RawLoad result");
    match &loads[0].kind {
        OpKind::RawLoad {
            base,
            item_ty: ValueType::Int,
            itemsize: 8,
            is_item_signed: true,
            ..
        } if base == ptr => {}
        other => panic!("reload reads the spill, got {other:?}"),
    }
    let writes = raw_ops(&graph, |kind| matches!(kind, OpKind::FieldWrite { .. }));
    assert_eq!(
        writes.len(),
        1,
        "the word is written back\n{}",
        op_lines(&graph)
    );
    match &writes[0].kind {
        OpKind::FieldWrite {
            base,
            field,
            value,
            ty: ValueType::Int,
        } if base == pair
            && field.name == "word"
            && field.owner_root.as_deref() == Some("Pair")
            && value.as_variable() == Some(loaded) => {}
        other => panic!("FieldWrite must store the reload into pair.word, got {other:?}"),
    }
    let call_block = graph
        .blocks
        .iter()
        .find(|block| {
            block
                .operations
                .iter()
                .any(|op| std::ptr::eq(&op.kind, call))
        })
        .expect("call block");
    let pos = |pred: &dyn Fn(&OpKind) -> bool| {
        call_block
            .operations
            .iter()
            .position(|op| pred(&op.kind))
            .expect("op in the call block")
    };
    let read_at = pos(&|kind| matches!(kind, OpKind::FieldRead { .. }));
    let malloc_at = pos(&|kind| matches!(kind, OpKind::RawMalloc { .. }));
    let store_at = pos(&|kind| matches!(kind, OpKind::RawStore { .. }));
    let call_at = pos(&|kind| std::ptr::eq(kind, call));
    let load_at = pos(&|kind| matches!(kind, OpKind::RawLoad { .. }));
    let write_at = pos(&|kind| matches!(kind, OpKind::FieldWrite { .. }));
    let free_at = pos(&|kind| matches!(kind, OpKind::RawFree { .. }));
    assert!(
        read_at < malloc_at
            && malloc_at < store_at
            && store_at < call_at
            && call_at < load_at
            && load_at < write_at
            && write_at < free_at,
        "field read, spill, call, reload, field write, free\n{}",
        op_lines(&graph)
    );
}

fn lower_returned_address_with(
    result_ty: &Value,
    extra_decls: &[Value],
    carrier_path: Option<&str>,
) -> Result<FunctionGraph, majit_translate::front::mir::LowerError> {
    lower_returned_address_sink(result_ty, extra_decls, carrier_path, None, &[])
}

fn lower_returned_address_sink(
    result_ty: &Value,
    extra_decls: &[Value],
    carrier_path: Option<&str>,
    sink_body: Option<&Value>,
    extra_funs: &[Value],
) -> Result<FunctionGraph, majit_translate::front::mir::LowerError> {
    let (span, generics, meta, local) = probe_parts();
    let word = i64_ty();
    let borrowed = borrow_ty(&word, "Shared");
    let ptr = raw_ptr(&word, "Const");
    let borrow = place(2, &borrowed);
    let fun = |id: u64, name: &[&str], inputs: Vec<Value>, output: &Value, body: Value| {
        json!({
            "def_id": id,
            "item_meta": meta(name),
            "signature": {"is_unsafe": false, "inputs": inputs, "output": output},
            "body": body
        })
    };
    let caller = fun(
        0,
        &["probe", "write_hash"],
        vec![word.clone()],
        result_ty,
        json!({"Unstructured": {"span": span, "locals": {"arg_count": 1, "locals": [
            local(0, None, result_ty),
            local(1, Some("word"), &word),
            local(2, None, &borrowed),
            local(3, None, result_ty)
        ]}, "body": [
            {"statements": [
                {"span": span, "kind": {"Assign": [borrow.clone(), {"Ref": {
                    "place": place(1, &word), "kind": "Shared", "ptr_metadata": null
                }}]}}
            ], "kind": "Regular", "terminator": {"span": span, "kind": {"Call": {
                "call": {"func": {"Regular": {"kind": {"Fun": 1}, "generics": generics}},
                    "args": [{"Move": borrow}]}, "dest": place(3, result_ty),
                "target": 1, "on_unwind": 2
            }}}},
            {"statements": [{"span": span, "kind": {"Assign": [
                place(0, result_ty),
                {"Use": [{"Read": place(3, result_ty)}, "Yes"]}
            ]}}], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}},
            {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "UnwindResume"}}
        ]}}),
    );
    let sink = fun(
        1,
        &["probe", "sink_pair"],
        vec![ptr.clone()],
        result_ty,
        sink_body
            .cloned()
            .unwrap_or_else(|| idle_body(result_ty, std::slice::from_ref(&ptr))),
    );
    let mut fun_decls = vec![caller, sink];
    fun_decls.extend(extra_funs.iter().cloned());
    let mut type_decls = vec![json!({
        "def_id": 0,
        "item_meta": meta(&["core", "option", "Option"]),
        "kind": "Opaque",
        "src": "Normal"
    })];
    type_decls.extend(extra_decls.iter().cloned());
    let file = json!({
        "charon_version": "0.1.201",
        "has_errors": false,
        "translated": {
            "crate_name": "probe",
            "type_decls": type_decls,
            "fun_decls": fun_decls,
            "global_decls": [],
            "trait_decls": [],
            "trait_impls": []
        }
    });
    let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("probe fixture parses");
    match carrier_path {
        None => lower_function(&llbc, "write_hash"),
        Some(path) => lower_function_with_static_addrs(
            &llbc,
            "write_hash",
            HostStaticAddrs {
                error_carrier: ErrorCarrierSpec {
                    carrier_path: path,
                    carrier_class: "",
                    carrier_wrappers: &[],
                    to_exc_object: None,
                    from_exc_object: None,
                },
                ..HostStaticAddrs::default()
            },
        ),
    }
}

fn adt_ty(id: u64, types: Vec<Value>) -> Value {
    json!({"Adt": {
        "id": id,
        "generics": {
            "regions": [],
            "types": types,
            "const_generics": [],
            "trait_refs": []
        }
    }})
}

fn tuple_ty(types: Vec<Value>) -> Value {
    json!({"Adt": {
        "id": 99,
        "builtin": "Tuple",
        "generics": {
            "regions": [],
            "types": types,
            "const_generics": [],
            "trait_refs": []
        }
    }})
}

fn named_decl(id: u64, path: &[&str], kind: Value) -> Value {
    let (_, _, meta, _) = probe_parts();
    json!({
        "def_id": id,
        "item_meta": meta(path),
        "kind": kind,
        "src": "Normal"
    })
}

fn decl_with_layout(id: u64, path: &[&str], kind: Value, layout: Value) -> Value {
    let mut decl = named_decl(id, path, kind);
    decl["layout"] = layout;
    decl
}

fn zero_sized_layout() -> Value {
    json!([{"key": "host", "value": {"size": 0, "align": 1}}])
}

fn type_var_field(name: &str, index: u64) -> Value {
    field_decl(name, &json!({"TypeVar": {"Bound": [0, index]}}))
}

fn field_decl(name: &str, ty: &Value) -> Value {
    json!({"name": name, "ty": ty, "attr_info": null})
}

fn result_decl() -> Value {
    named_decl(1, &["core", "result", "Result"], json!("Opaque"))
}

fn result_of(ok: &Value, err: &Value) -> Value {
    adt_ty(1, vec![ok.clone(), err.clone()])
}

fn assert_spill_freed(label: &str, result_ty: &Value, extra: &[Value], carrier: Option<&str>) {
    let graph = lower_returned_address_with(result_ty, extra, carrier)
        .unwrap_or_else(|err| panic!("{label}: a status result must still free the spill: {err}"));
    assert!(
        ops(&graph).any(|op| matches!(op.kind, OpKind::RawMalloc { .. })),
        "{label}: the spill is allocated\n{}",
        op_lines(&graph)
    );
    assert!(
        ops(&graph).any(|op| matches!(op.kind, OpKind::RawFree { .. })),
        "{label}: the spill is freed after the call\n{}",
        op_lines(&graph)
    );
}

fn assert_spill_escapes(result_ty: &Value, extra: &[Value], carrier: Option<&str>) {
    let err = lower_returned_address_with(result_ty, extra, carrier)
        .expect_err("a returned spill address must not lower");
    let msg = err.to_string();
    assert!(msg.contains("spill address would escape"), "{msg}");
}

#[test]
fn returned_spill_address_is_not_lowered() {
    let ptr = raw_ptr(&i64_ty(), "Const");
    assert_spill_escapes(&ptr, &[], None);
}

#[test]
fn returned_pointer_under_four_options_is_not_lowered() {
    let ptr = raw_ptr(&i64_ty(), "Const");
    assert_spill_escapes(&nest_option(ptr, 4), &[], None);
}

#[test]
fn returned_scalar_aggregates_still_free_the_spill() {
    let cases: [(&str, Value, Vec<Value>); 5] = [
        (
            "returned_i64_under_four_options",
            nest_option(i64_ty(), 4),
            vec![],
        ),
        (
            "returned_i64_under_nine_options",
            nest_option(i64_ty(), 9),
            vec![],
        ),
        (
            "returned_tuple_of_i64",
            tuple_ty(vec![i64_ty(), i64_ty()]),
            vec![],
        ),
        (
            "returned_pair_of_i64",
            adt_ty(1, vec![i64_ty(), i64_ty()]),
            vec![pair_decl()],
        ),
        (
            "returned_deduped_i64_argument",
            adt_ty(1, vec![i64_ty(), json!({"Deduplicated": 8})]),
            vec![pair_decl(), dedup_holder(i64_ty())],
        ),
    ];
    for (label, ty, decls) in cases {
        assert_spill_freed(label, &ty, &decls, None);
    }
}

#[test]
fn returned_pointer_under_nine_options_is_not_lowered() {
    let ptr = raw_ptr(&i64_ty(), "Const");
    assert_spill_escapes(&nest_option(ptr, 9), &[], None);
}

#[test]
fn returned_err_pointer_is_not_lowered() {
    let ptr = raw_ptr(&i64_ty(), "Const");
    assert_spill_escapes(&result_of(&i64_ty(), &ptr), &[result_decl()], None);
}

#[test]
fn returned_ok_pointer_is_not_lowered() {
    let ptr = raw_ptr(&i64_ty(), "Const");
    assert_spill_escapes(&result_of(&ptr, &i64_ty()), &[result_decl()], None);
}

#[test]
fn returned_tuple_pointer_is_not_lowered() {
    let ptr = raw_ptr(&i64_ty(), "Const");
    assert_spill_escapes(&tuple_ty(vec![i64_ty(), ptr]), &[], None);
}

#[test]
fn returned_struct_pointer_field_is_not_lowered() {
    let ptr = raw_ptr(&i64_ty(), "Const");
    let decl = named_decl(
        1,
        &["probe", "Hold"],
        json!({"Struct": [field_decl("ptr", &ptr)]}),
    );
    assert_spill_escapes(&adt_ty(1, vec![]), &[decl], None);
}

#[test]
fn returned_struct_i64_field_still_frees_the_spill() {
    let decl = named_decl(
        1,
        &["probe", "Hold"],
        json!({"Struct": [field_decl("word", &i64_ty())]}),
    );
    assert_spill_freed("struct_i64_field", &adt_ty(1, vec![]), &[decl], None);
}

#[test]
fn returned_enum_pointer_field_is_not_lowered() {
    let ptr = raw_ptr(&i64_ty(), "Const");
    let decl = named_decl(
        1,
        &["probe", "Hold"],
        json!({"Enum": [
            {"name": "Word", "fields": [field_decl("value", &i64_ty())]},
            {"name": "Ptr", "fields": [field_decl("value", &ptr)]}
        ]}),
    );
    assert_spill_escapes(&adt_ty(1, vec![]), &[decl], None);
}

#[test]
fn returned_array_pointer_is_not_lowered() {
    let ptr = raw_ptr(&i64_ty(), "Const");
    assert_spill_escapes(&json!({"Array": [ptr, null, null]}), &[], None);
}

#[test]
fn returned_carrier_err_still_frees_the_spill() {
    let carrier = "pyre_interpreter::error::PyError";
    let ptr = raw_ptr(&i64_ty(), "Const");
    let decl = named_decl(
        2,
        &["pyre_interpreter", "error", "PyError"],
        json!({"Struct": [field_decl("obj", &ptr)]}),
    );
    let result = result_of(&i64_ty(), &adt_ty(2, vec![]));
    assert_spill_freed(
        "carrier_err",
        &result,
        &[result_decl(), decl],
        Some(carrier),
    );
}

#[test]
fn returned_opaque_newtype_is_not_lowered() {
    let decl = named_decl(1, &["probe", "Handle"], json!("Opaque"));
    assert_spill_escapes(&adt_ty(1, vec![]), &[decl], None);
}

#[test]
fn returned_opaque_i64_generic_is_not_lowered() {
    let decl = named_decl(1, &["probe", "Handle"], json!("Opaque"));
    assert_spill_escapes(&adt_ty(1, vec![i64_ty()]), &[decl], None);
}

#[test]
fn returned_phantom_pointer_still_frees_the_spill() {
    let ptr = raw_ptr(&i64_ty(), "Const");
    let decl = named_decl(1, &["core", "marker", "PhantomData"], json!({"Struct": []}));
    assert_spill_freed("phantom_pointer", &adt_ty(1, vec![ptr]), &[decl], None);
}

#[test]
fn returned_zero_sized_opaque_still_frees_the_spill() {
    let ptr = raw_ptr(&i64_ty(), "Const");
    let decl = decl_with_layout(
        1,
        &["probe", "Marker"],
        json!("Opaque"),
        zero_sized_layout(),
    );
    assert_spill_freed("zero_sized_opaque", &adt_ty(1, vec![ptr]), &[decl], None);
}

#[test]
fn returned_typevar_pointer_field_is_not_lowered() {
    let ptr = raw_ptr(&i64_ty(), "Const");
    let decl = named_decl(
        1,
        &["probe", "Hold"],
        json!({"Struct": [type_var_field("value", 0)]}),
    );
    assert_spill_escapes(&adt_ty(1, vec![ptr]), &[decl], None);
}

#[test]
fn returned_typevar_i64_field_still_frees_the_spill() {
    let decl = named_decl(
        1,
        &["probe", "Hold"],
        json!({"Struct": [type_var_field("value", 0)]}),
    );
    assert_spill_freed(
        "typevar_i64_field",
        &adt_ty(1, vec![i64_ty()]),
        &[decl],
        None,
    );
}

#[test]
fn returned_non_carrier_struct_pointer_is_not_lowered() {
    let ptr = raw_ptr(&i64_ty(), "Const");
    let decl = named_decl(
        2,
        &["pyre_interpreter", "error", "PyError"],
        json!({"Struct": [field_decl("obj", &ptr)]}),
    );
    let result = result_of(&i64_ty(), &adt_ty(2, vec![]));
    assert_spill_escapes(&result, &[result_decl(), decl], None);
}

fn option_typevar_field() -> Value {
    field_decl("value", &option_of(&json!({"TypeVar": {"Bound": [0, 0]}})))
}

#[test]
fn returned_option_typevar_pointer_is_not_lowered() {
    let ptr = raw_ptr(&i64_ty(), "Const");
    let decl = named_decl(
        1,
        &["probe", "Hold"],
        json!({"Struct": [option_typevar_field()]}),
    );
    assert_spill_escapes(&adt_ty(1, vec![ptr]), &[decl], None);
}

#[test]
fn returned_option_typevar_i64_still_frees_the_spill() {
    let decl = named_decl(
        1,
        &["probe", "Hold"],
        json!({"Struct": [option_typevar_field()]}),
    );
    assert_spill_freed(
        "option_typevar_i64",
        &adt_ty(1, vec![i64_ty()]),
        &[decl],
        None,
    );
}

#[test]
fn returned_nested_struct_typevar_pointer_is_not_lowered() {
    let ptr = raw_ptr(&i64_ty(), "Const");
    let inner_ty = adt_ty(2, vec![json!({"TypeVar": {"Bound": [0, 0]}})]);
    let hold = named_decl(
        1,
        &["probe", "Hold"],
        json!({"Struct": [field_decl("value", &inner_ty)]}),
    );
    let inner = named_decl(
        2,
        &["probe", "Inner"],
        json!({"Struct": [type_var_field("word", 0)]}),
    );
    assert_spill_escapes(&adt_ty(1, vec![ptr]), &[hold, inner], None);
}

#[test]
fn returned_nested_struct_typevar_i64_still_frees_the_spill() {
    let inner_ty = adt_ty(2, vec![json!({"TypeVar": {"Bound": [0, 0]}})]);
    let hold = named_decl(
        1,
        &["probe", "Hold"],
        json!({"Struct": [field_decl("value", &inner_ty)]}),
    );
    let inner = named_decl(
        2,
        &["probe", "Inner"],
        json!({"Struct": [type_var_field("word", 0)]}),
    );
    assert_spill_freed(
        "nested_struct_typevar_i64",
        &adt_ty(1, vec![i64_ty()]),
        &[hold, inner],
        None,
    );
}

#[test]
fn returned_deeper_binder_typevar_is_not_lowered() {
    let decl = named_decl(
        1,
        &["probe", "Hold"],
        json!({"Struct": [field_decl("value", &json!({"TypeVar": {"Bound": [1, 0]}}))]}),
    );
    assert_spill_escapes(&adt_ty(1, vec![i64_ty()]), &[decl], None);
}

fn pair_decl() -> Value {
    named_decl(
        1,
        &["probe", "Pair"],
        json!({"Struct": [type_var_field("a", 0), type_var_field("b", 1)]}),
    )
}

fn dedup_holder(body: Value) -> Value {
    named_decl(
        2,
        &["probe", "Dedup"],
        json!({"Struct": [field_decl("body", &json!({"Value": [8, body]}))]}),
    )
}

#[test]
fn returned_caller_typevar_in_a_generic_argument_is_not_lowered() {
    let caller = json!({"TypeVar": {"Bound": [0, 0]}});
    assert_spill_escapes(&adt_ty(1, vec![i64_ty(), caller]), &[pair_decl()], None);
}

#[test]
fn returned_pair_pointer_argument_is_not_lowered() {
    let ptr = raw_ptr(&i64_ty(), "Const");
    assert_spill_escapes(&adt_ty(1, vec![i64_ty(), ptr]), &[pair_decl()], None);
}

#[test]
fn returned_deduped_caller_typevar_is_not_lowered() {
    let caller = json!({"TypeVar": {"Bound": [0, 0]}});
    assert_spill_escapes(
        &adt_ty(1, vec![i64_ty(), json!({"Deduplicated": 8})]),
        &[pair_decl(), dedup_holder(caller)],
        None,
    );
}

#[test]
fn returned_deduped_pointer_argument_is_not_lowered() {
    let ptr = raw_ptr(&i64_ty(), "Const");
    assert_spill_escapes(
        &adt_ty(1, vec![i64_ty(), json!({"Deduplicated": 8})]),
        &[pair_decl(), dedup_holder(ptr)],
        None,
    );
}

fn sink_unstructured(result_ty: &Value, ptr_ty: &Value, statements: Vec<Value>) -> Value {
    let (span, _, _, local) = probe_parts();
    json!({"Unstructured": {
        "span": span,
        "locals": {"arg_count": 1, "locals": [
            local(0, None, result_ty),
            local(1, Some("p"), ptr_ty)
        ]},
        "body": [{"statements": statements, "terminator": {"span": span, "kind": "Return"}}]
    }})
}

/// Dest-only `CastKind` (`Remove the target types of casts`).
fn dest_only_cast_kind(src_ty: &Value, dest_ty: &Value) -> Value {
    let is_ptr = |ty: &Value| ty.get("RawPtr").is_some() || ty.get("Ref").is_some();
    if is_ptr(dest_ty) && is_ptr(src_ty) {
        json!({"RawPtr": dest_ty})
    } else if is_ptr(dest_ty) {
        json!({"PtrWithExposedProvenance": dest_ty})
    } else if is_ptr(src_ty) {
        json!({"PtrExposeProvenance": {"Unsigned": "Usize"}})
    } else if let Some(scalar) = dest_ty.get("Scalar") {
        json!({"Scalar": scalar})
    } else {
        json!({"Scalar": dest_ty})
    }
}

fn assign_scalar_cast(dest: u64, src: u64, src_ty: &Value, dest_ty: &Value) -> Value {
    let (span, _, _, _) = probe_parts();
    json!({"span": span, "kind": {"Assign": [
        place(dest, dest_ty),
        {"UnaryOp": [
            {"Cast": dest_only_cast_kind(src_ty, dest_ty)},
            {"Read": place(src, src_ty)}
        ]}
    ]}})
}

fn assert_sink_escapes(result_ty: &Value, sink_body: &Value) {
    let err = lower_returned_address_sink(result_ty, &[], None, Some(sink_body), &[])
        .expect_err("a returned spill address must not lower");
    let msg = err.to_string();
    assert!(msg.contains("spill address would escape"), "{msg}");
}

fn assert_sink_frees(result_ty: &Value, sink_body: &Value) {
    let graph = lower_returned_address_sink(result_ty, &[], None, Some(sink_body), &[])
        .unwrap_or_else(|err| panic!("a status result must still free the spill: {err}"));
    assert!(
        ops(&graph).any(|op| matches!(op.kind, OpKind::RawMalloc { .. })),
        "the spill is allocated\n{}",
        op_lines(&graph)
    );
    assert!(
        ops(&graph).any(|op| matches!(op.kind, OpKind::RawFree { .. })),
        "the spill is freed after the call\n{}",
        op_lines(&graph)
    );
}

#[test]
fn returned_pointer_cast_to_u64_is_not_lowered() {
    let ptr = raw_ptr(&i64_ty(), "Const");
    let result = u64_ty();
    let body = sink_unstructured(&result, &ptr, vec![assign_scalar_cast(0, 1, &ptr, &result)]);
    assert_sink_escapes(&result, &body);
}

#[test]
fn returned_pointer_cast_to_byte_pointer_is_not_lowered() {
    let ptr = raw_ptr(&i64_ty(), "Const");
    let result = raw_ptr(&u8_ty(), "Mut");
    let body = sink_unstructured(&result, &ptr, vec![assign_scalar_cast(0, 1, &ptr, &result)]);
    assert_sink_escapes(&result, &body);
}

#[test]
fn byte_pointer_dest_is_not_lowered() {
    // Dest `*mut u8` is the int-kinded address (`rffi.CCHARP` /
    // `history.py` `getkind` of a raw `Ptr`), same as dest `*mut i64`.
    let ptr = raw_ptr(&i64_ty(), "Const");
    let result = raw_ptr(&u8_ty(), "Mut");
    let body = sink_unstructured(&result, &ptr, vec![]);
    assert_sink_escapes(&result, &body);
}

#[test]
fn opaque_dynamic_callee_returning_byte_pointer_is_not_lowered() {
    let (span, _, _, local) = probe_parts();
    let ptr = raw_ptr(&i64_ty(), "Const");
    let result = raw_ptr(&u8_ty(), "Mut");
    let fp = i64_ty();
    let mut body = sink_unstructured(&result, &ptr, vec![]);
    body["Unstructured"]["locals"]["locals"]
        .as_array_mut()
        .expect("locals")
        .push(local(2, Some("fp"), &fp));
    body["Unstructured"]["body"] = json!([
        {"statements": [assign_to(place(2, &fp), const_use())], "kind": "Regular",
            "terminator": {"span": span, "kind": {"Call": {
                "call": {"func": {"Dynamic": [{"Copy": place(2, &fp)}, {"regions": []}]},
                    "args": [{"Move": place(1, &ptr)}], "dest": place(0, &result)},
                "target": 1, "on_unwind": 2
            }}}},
        {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}},
        {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "UnwindResume"}}
    ]);
    assert_sink_escapes(&result, &body);
}

#[test]
fn returned_pointer_cast_through_a_local_is_not_lowered() {
    let (span, _, _, local) = probe_parts();
    let ptr = raw_ptr(&i64_ty(), "Const");
    let result = u64_ty();
    let mut body = sink_unstructured(
        &result,
        &ptr,
        vec![
            assign_scalar_cast(2, 1, &ptr, &result),
            json!({"span": span, "kind": {"Assign": [
                place(0, &result),
                {"Use": [{"Read": place(2, &result)}, "Yes"]}
            ]}}),
        ],
    );
    body["Unstructured"]["locals"]["locals"]
        .as_array_mut()
        .expect("locals")
        .push(local(2, Some("bits"), &result));
    assert_sink_escapes(&result, &body);
}

#[test]
fn loaded_pointee_still_frees_the_spill() {
    let (span, _, _, _) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let loaded = json!({"kind": {"Projection": [place(1, &ptr), "Deref"]}, "ty": word});
    let body = sink_unstructured(
        &word,
        &ptr,
        vec![json!({"span": span, "kind": {"Assign": [
            place(0, &word),
            {"Use": [{"Read": loaded}, "Yes"]}
        ]}})],
    );
    assert_sink_frees(&word, &body);
}

#[test]
fn load_through_a_copied_spill_pointer_still_frees() {
    let (span, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let body = sink_with_extra(
        &word,
        &ptr,
        vec![local(2, Some("q"), &ptr)],
        vec![
            assign_to(place(2, &ptr), copy_use(place(1, &ptr))),
            json!({"span": span, "kind": {"Assign": [
                place(0, &word),
                {"Use": [{"Read": deref_place(place(2, &ptr), &word)}, "Yes"]}
            ]}}),
        ],
    );
    assert_sink_frees(&word, &body);
}

#[test]
fn load_through_a_derived_pointer_is_not_lowered() {
    let (span, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let bits = u64_ty();
    let body = sink_with_extra(
        &word,
        &ptr,
        vec![local(2, Some("bits"), &bits), local(3, Some("q"), &ptr)],
        vec![
            assign_scalar_cast(2, 1, &ptr, &bits),
            json!({"span": span, "kind": {"Assign": [
                place(2, &bits),
                {"BinaryOp": ["Add", {"Read": place(2, &bits)}, {"Const": zero_const()}]}
            ]}}),
            assign_scalar_cast(3, 2, &bits, &ptr),
            json!({"span": span, "kind": {"Assign": [
                place(0, &word),
                {"Use": [{"Read": deref_place(place(3, &ptr), &word)}, "Yes"]}
            ]}}),
        ],
    );
    assert_sink_escapes(&word, &body);
}

#[test]
fn callee_body_that_does_not_return_the_address_still_frees() {
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let body = sink_unstructured(&word, &ptr, vec![]);
    assert_sink_frees(&word, &body);
}

fn idle_body(output: &Value, inputs: &[Value]) -> Value {
    let (span, _, _, local) = probe_parts();
    let mut locals = vec![local(0, None, output)];
    for (index, ty) in inputs.iter().enumerate() {
        locals.push(local((index + 1) as u64, None, ty));
    }
    json!({"Unstructured": {
        "span": span,
        "locals": {"arg_count": inputs.len() as u64, "locals": locals},
        "body": [{"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}}]
    }})
}

fn probe_fun(id: u64, name: &[&str], inputs: Vec<Value>, output: &Value, body: Value) -> Value {
    let (_, _, meta, _) = probe_parts();
    json!({
        "def_id": id,
        "item_meta": meta(name),
        "signature": {"is_unsafe": false, "inputs": inputs, "output": output},
        "body": body
    })
}

fn call_into_return(result: &Value, ptr: &Value, callee: u64) -> Value {
    let (span, generics, _, _) = probe_parts();
    let mut body = sink_unstructured(result, ptr, vec![]);
    body["Unstructured"]["body"] = json!([
        {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": {"Call": {
            "call": {"func": {"Regular": {"kind": {"Fun": callee}, "generics": generics}},
                "args": [{"Move": place(1, ptr)}]}, "dest": place(0, result),
            "target": 1, "on_unwind": 2
        }}}},
        {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}},
        {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "UnwindResume"}}
    ]);
    body
}

fn zero_const() -> Value {
    json!([
        {"Integer": {"Unsigned": ["U64", "0"]}},
        {"Scalar": {"Integer": {"Unsigned": "U64"}}}
    ])
}

fn int_const(text: &str) -> Value {
    json!([
        {"Integer": {"Unsigned": ["U64", text]}},
        {"Scalar": {"Integer": {"Unsigned": "U64"}}}
    ])
}

fn assign_binop(op: &str, src_ty: &Value) -> Value {
    let (span, _, _, _) = probe_parts();
    let word = i64_ty();
    json!({"span": span, "kind": {"Assign": [
        place(0, &word),
        {"BinaryOp": [op, {"Read": place(1, src_ty)}, {"Const": null}]}
    ]}})
}

fn assign_compare(op: &str, src_ty: &Value, rhs: Value) -> Value {
    let (span, _, _, _) = probe_parts();
    let word = i64_ty();
    json!({"span": span, "kind": {"Assign": [
        place(0, &word),
        {"BinaryOp": [op, {"Read": place(1, src_ty)}, {"Const": rhs}]}
    ]}})
}

#[test]
fn status_from_a_call_still_frees_the_spill() {
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let body = call_into_return(&word, &ptr, 2);
    let helper = probe_fun(
        2,
        &["probe", "write_narrowed"],
        vec![ptr.clone()],
        &word,
        idle_body(&word, &[ptr]),
    );
    let graph = lower_returned_address_sink(&word, &[], None, Some(&body), &[helper])
        .unwrap_or_else(|err| panic!("a status result must still free the spill: {err}"));
    assert!(
        ops(&graph).any(|op| matches!(op.kind, OpKind::RawFree { .. })),
        "the spill is freed after the call\n{}",
        op_lines(&graph)
    );
}

#[test]
fn opaque_scalar_result_is_not_lowered() {
    let body = json!("Opaque");
    assert_sink_escapes(&u64_ty(), &body);
}

#[test]
fn call_of_opaque_into_the_return_slot_is_not_lowered() {
    let ptr = raw_ptr(&i64_ty(), "Const");
    let result = u64_ty();
    let body = call_into_return(&result, &ptr, 2);
    let expose = probe_fun(2, &["probe", "expose"], vec![ptr], &result, json!("Opaque"));
    let err = lower_returned_address_sink(&result, &[], None, Some(&body), &[expose])
        .expect_err("a call that may return the address must not lower");
    let msg = err.to_string();
    assert!(msg.contains("spill address would escape"), "{msg}");
}

#[test]
fn pointer_comparison_still_frees_the_spill() {
    let ptr = raw_ptr(&i64_ty(), "Const");
    let body = sink_unstructured(
        &i64_ty(),
        &ptr,
        vec![assign_compare("Eq", &ptr, zero_const())],
    );
    assert_sink_frees(&i64_ty(), &body);
}

#[test]
fn returned_sign_of_the_address_is_not_lowered() {
    let (_, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let body = sink_with_extra(
        &word,
        &ptr,
        vec![local(2, Some("bits"), &word)],
        vec![
            assign_scalar_cast(2, 1, &ptr, &word),
            compare_with_zero("Lt", 0, &word, 2, &word),
        ],
    );
    assert_sink_escapes(&word, &body);
}

#[test]
fn pointer_compared_with_another_pointer_is_not_lowered() {
    let (span, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let body = sink_with_extra(
        &word,
        &ptr,
        vec![local(2, Some("q"), &ptr)],
        vec![json!({"span": span, "kind": {"Assign": [
            place(0, &word),
            {"BinaryOp": ["Eq", {"Read": place(1, &ptr)}, {"Read": place(2, &ptr)}]}
        ]}})],
    );
    assert_sink_escapes(&word, &body);
}

#[test]
fn pointer_compared_with_a_nonzero_constant_is_not_lowered() {
    let ptr = raw_ptr(&i64_ty(), "Const");
    let body = sink_unstructured(
        &i64_ty(),
        &ptr,
        vec![assign_compare("Eq", &ptr, int_const("1"))],
    );
    assert_sink_escapes(&i64_ty(), &body);
}

#[test]
fn pointer_compared_with_an_unknown_constant_is_not_lowered() {
    let ptr = raw_ptr(&i64_ty(), "Const");
    let body = sink_unstructured(
        &i64_ty(),
        &ptr,
        vec![assign_compare("Eq", &ptr, Value::Null)],
    );
    assert_sink_escapes(&i64_ty(), &body);
}

#[test]
fn deduped_null_comparison_still_frees_the_spill() {
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let anchor = named_decl(
        1,
        &["probe", "Anchor"],
        json!({"Struct": [field_decl("n", &json!({"Value": [11, zero_const()]}))]}),
    );
    let body = sink_unstructured(
        &word,
        &ptr,
        vec![assign_compare("Eq", &ptr, json!({"Deduplicated": 11}))],
    );
    let graph = lower_returned_address_sink(&word, &[anchor], None, Some(&body), &[])
        .unwrap_or_else(|err| panic!("a deduped null comparison must still free the spill: {err}"));
    assert!(
        ops(&graph).any(|op| matches!(op.kind, OpKind::RawFree { .. })),
        "the spill is freed after the call\n{}",
        op_lines(&graph)
    );
}

#[test]
fn cast_pointer_compared_with_zero_still_frees() {
    let (_, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let bits = u64_ty();
    let body = sink_with_extra(
        &word,
        &ptr,
        vec![local(2, Some("bits"), &bits)],
        vec![
            assign_scalar_cast(2, 1, &ptr, &bits),
            assign_to(
                place(0, &word),
                json!({"BinaryOp": ["Eq", {"Read": place(2, &bits)}, {"Const": zero_const()}]}),
            ),
        ],
    );
    assert_sink_frees(&word, &body);
}

#[test]
fn usize_pointer_compared_with_zero_still_frees() {
    let (_, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let bits = usize_ty();
    let body = sink_with_extra(
        &word,
        &ptr,
        vec![local(2, Some("bits"), &bits)],
        vec![
            assign_scalar_cast(2, 1, &ptr, &bits),
            assign_to(
                place(0, &word),
                json!({"BinaryOp": ["Eq", {"Read": place(2, &bits)}, {"Const": zero_const()}]}),
            ),
        ],
    );
    assert_sink_frees(&word, &body);
}

#[test]
fn narrowed_pointer_byte_compared_with_zero_is_not_lowered() {
    let (_, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let bits = usize_ty();
    let low = u8_ty();
    let body = sink_with_extra(
        &word,
        &ptr,
        vec![local(2, Some("bits"), &bits), local(3, Some("low"), &low)],
        vec![
            assign_scalar_cast(2, 1, &ptr, &bits),
            assign_scalar_cast(3, 2, &bits, &low),
            assign_to(
                place(0, &word),
                json!({"BinaryOp": ["Eq", {"Read": place(3, &low)}, {"Const": zero_const()}]}),
            ),
        ],
    );
    assert_sink_escapes(&word, &body);
}

#[test]
fn masked_pointer_compared_with_zero_is_not_lowered() {
    let (_, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let bits = u64_ty();
    let body = sink_with_extra(
        &word,
        &ptr,
        vec![
            local(2, Some("bits"), &bits),
            local(3, Some("masked"), &bits),
        ],
        vec![
            assign_scalar_cast(2, 1, &ptr, &bits),
            assign_to(
                place(3, &bits),
                json!({"BinaryOp": [
                    "BitAnd",
                    {"Read": place(2, &bits)},
                    {"Const": int_const("7")}
                ]}),
            ),
            assign_to(
                place(0, &word),
                json!({"BinaryOp": ["Eq", {"Read": place(3, &bits)}, {"Const": zero_const()}]}),
            ),
        ],
    );
    assert_sink_escapes(&word, &body);
}

#[test]
fn reborrow_compared_with_zero_still_frees() {
    let (_, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let r_ty = borrow_ty(&word, "Shared");
    let body = sink_with_extra(
        &word,
        &ptr,
        vec![local(2, Some("r"), &r_ty)],
        vec![
            ref_assign(2, &r_ty, deref_place(place(1, &ptr), &word)),
            assign_to(
                place(0, &word),
                json!({"BinaryOp": ["Eq", {"Read": place(2, &r_ty)}, {"Const": zero_const()}]}),
            ),
        ],
    );
    assert_sink_frees(&word, &body);
}

#[test]
fn pointer_bitand_is_not_lowered() {
    let ptr = raw_ptr(&i64_ty(), "Const");
    let body = sink_unstructured(&i64_ty(), &ptr, vec![assign_binop("BitAnd", &ptr)]);
    assert_sink_escapes(&i64_ty(), &body);
}

fn assign_deref(ptr_local: u64, ptr_ty: &Value, rvalue: Value) -> Value {
    let (span, _, _, _) = probe_parts();
    let word = i64_ty();
    let dest = json!({"kind": {"Projection": [place(ptr_local, ptr_ty), "Deref"]}, "ty": word});
    json!({"span": span, "kind": {"Assign": [dest, rvalue]}})
}

fn const_use() -> Value {
    json!({"Use": [{"Const": null}, "Yes"]})
}

#[test]
fn store_of_a_status_through_the_pointer_still_frees() {
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let body = sink_unstructured(&word, &ptr, vec![assign_deref(1, &ptr, const_use())]);
    assert_sink_frees(&word, &body);
}

#[test]
fn store_through_a_copied_spill_pointer_still_frees() {
    let (_, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let body = sink_with_extra(
        &word,
        &ptr,
        vec![local(2, Some("q"), &ptr)],
        vec![
            assign_to(place(2, &ptr), copy_use(place(1, &ptr))),
            assign_deref(2, &ptr, const_use()),
        ],
    );
    assert_sink_frees(&word, &body);
}

#[test]
fn store_through_a_derived_pointer_is_not_lowered() {
    let (span, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let bits = u64_ty();
    let body = sink_with_extra(
        &word,
        &ptr,
        vec![local(2, Some("bits"), &bits), local(3, Some("q"), &ptr)],
        vec![
            assign_scalar_cast(2, 1, &ptr, &bits),
            json!({"span": span, "kind": {"Assign": [
                place(2, &bits),
                {"BinaryOp": ["Add", {"Read": place(2, &bits)}, {"Const": zero_const()}]}
            ]}}),
            assign_scalar_cast(3, 2, &bits, &ptr),
            assign_deref(3, &ptr, const_use()),
            assign_to(place(0, &word), const_use()),
        ],
    );
    assert_sink_escapes(&word, &body);
}

#[test]
fn store_through_a_reference_to_the_pointer_still_frees() {
    let (_, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let q_ty = borrow_ty(&ptr, "Shared");
    let body = sink_with_extra(
        &word,
        &ptr,
        vec![local(2, Some("q"), &q_ty)],
        vec![
            ref_assign(2, &q_ty, place(1, &ptr)),
            assign_to(deref_place(place(2, &q_ty), &ptr), const_use()),
            assign_to(place(0, &word), const_use()),
        ],
    );
    assert_sink_frees(&word, &body);
}

#[test]
fn reference_overwrite_then_the_pointer_still_frees() {
    let (_, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let result = u64_ty();
    let q_ty = borrow_ty(&ptr, "Shared");
    let body = sink_with_extra(
        &result,
        &ptr,
        vec![local(2, Some("q"), &q_ty)],
        vec![
            ref_assign(2, &q_ty, place(1, &ptr)),
            assign_to(deref_place(place(2, &q_ty), &ptr), const_use()),
            assign_scalar_cast(0, 1, &ptr, &result),
        ],
    );
    assert_sink_frees(&result, &body);
}

fn joined_reference_overwrite(rename: bool) -> Value {
    let (span, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let result = u64_ty();
    let q_ty = borrow_ty(&ptr, "Shared");
    let mut body = sink_with_extra(
        &result,
        &ptr,
        vec![local(2, Some("q"), &q_ty), local(3, Some("other"), &word)],
        vec![],
    );
    let other = if rename {
        ref_assign(2, &q_ty, place(3, &word))
    } else {
        ref_assign(2, &q_ty, place(1, &ptr))
    };
    body["Unstructured"]["body"] = json!([
        {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": {
            "Switch": {"discr": {"Const": null}, "targets": {"If": [1, 2]}}
        }}},
        {"statements": [ref_assign(2, &q_ty, place(1, &ptr))],
            "terminator": {"span": span, "kind": {"Goto": {"target": 3}}}},
        {"statements": [other],
            "terminator": {"span": span, "kind": {"Goto": {"target": 3}}}},
        {"statements": [
            assign_to(deref_place(place(2, &q_ty), &ptr), const_use()),
            assign_scalar_cast(0, 1, &ptr, &result)
        ], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}}
    ]);
    body
}

#[test]
fn joined_reference_overwrite_still_frees() {
    assert_sink_frees(&u64_ty(), &joined_reference_overwrite(false));
}

#[test]
fn joined_reference_to_another_local_is_not_lowered() {
    assert_sink_escapes(&u64_ty(), &joined_reference_overwrite(true));
}

#[test]
fn reference_overwrite_then_the_reload_still_frees() {
    let (span, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let result = u64_ty();
    let q_ty = borrow_ty(&ptr, "Shared");
    let body = sink_with_extra(
        &result,
        &ptr,
        vec![local(2, Some("q"), &q_ty)],
        vec![
            ref_assign(2, &q_ty, place(1, &ptr)),
            assign_to(deref_place(place(2, &q_ty), &ptr), const_use()),
            json!({"span": span, "kind": {"Assign": [
                place(0, &result),
                {"UnaryOp": [
                    {"Cast": {"PtrExposeProvenance": {"Unsigned": "Usize"}}},
                    {"Read": deref_place(place(2, &q_ty), &ptr)}
                ]}
            ]}}),
        ],
    );
    assert_sink_frees(&result, &body);
}

#[test]
fn copied_reference_overwrite_then_the_pointer_still_frees() {
    let (_, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let result = u64_ty();
    let q_ty = borrow_ty(&ptr, "Shared");
    let body = sink_with_extra(
        &result,
        &ptr,
        vec![local(2, Some("q"), &q_ty), local(3, Some("r"), &q_ty)],
        vec![
            ref_assign(2, &q_ty, place(1, &ptr)),
            assign_to(place(3, &q_ty), copy_use(place(2, &q_ty))),
            assign_to(deref_place(place(3, &q_ty), &ptr), const_use()),
            assign_scalar_cast(0, 1, &ptr, &result),
        ],
    );
    assert_sink_frees(&result, &body);
}

#[test]
fn narrowed_reference_overwrite_is_not_lowered() {
    let (_, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let result = u64_ty();
    let q_ty = borrow_ty(&ptr, "Shared");
    let low = u8_ty();
    let back = raw_ptr(&ptr, "Mut");
    let body = sink_with_extra(
        &result,
        &ptr,
        vec![
            local(2, Some("q"), &q_ty),
            local(3, Some("low"), &low),
            local(4, Some("back"), &back),
        ],
        vec![
            ref_assign(2, &q_ty, place(1, &ptr)),
            assign_scalar_cast(3, 2, &q_ty, &low),
            assign_scalar_cast(4, 3, &low, &back),
            assign_to(deref_place(place(4, &back), &ptr), const_use()),
            assign_scalar_cast(0, 1, &ptr, &result),
        ],
    );
    assert_sink_escapes(&result, &body);
}

#[test]
fn store_of_the_address_through_the_pointer_is_not_lowered() {
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let body = sink_unstructured(
        &word,
        &ptr,
        vec![assign_deref(1, &ptr, {
            let (span, _, _, _) = probe_parts();
            let _ = span;
            json!({"UnaryOp": [
                {"Cast": {"PtrExposeProvenance": {"Unsigned": "Usize"}}},
                {"Read": place(1, &ptr)}
            ]})
        })],
    );
    assert_sink_escapes(&word, &body);
}

#[test]
fn address_stored_through_an_out_param_is_not_lowered() {
    let graph = out_param_case(true);
    let err = graph.expect_err("an address stored through an out parameter must not lower");
    let msg = err.to_string();
    assert!(msg.contains("spill address would escape"), "{msg}");
}

#[test]
fn status_stored_through_an_out_param_still_frees() {
    let graph = out_param_case(false)
        .unwrap_or_else(|err| panic!("a status out parameter must still free the spill: {err}"));
    assert!(
        ops(&graph).any(|op| matches!(op.kind, OpKind::RawFree { .. })),
        "the spill is freed after the call\n{}",
        op_lines(&graph)
    );
}

fn out_param_case(
    store_address: bool,
) -> Result<FunctionGraph, majit_translate::front::mir::LowerError> {
    let (span, generics, _, local) = probe_parts();
    let word = u64_ty();
    let ptr = raw_ptr(&i64_ty(), "Const");
    let bits_ref = borrow_ty(&word, "Mut");
    let stored = json!({"kind": {"Projection": [place(1, &bits_ref), "Deref"]}, "ty": word});
    let stored_value = if store_address {
        json!({"UnaryOp": [
            {"Cast": {"PtrExposeProvenance": {"Unsigned": "Usize"}}},
            {"Read": place(2, &ptr)}
        ]})
    } else {
        const_use()
    };
    let inner_body = json!({"Unstructured": {
        "span": span,
        "locals": {"arg_count": 2, "locals": [
            local(0, None, &word),
            local(1, Some("bits"), &bits_ref),
            local(2, Some("p"), &ptr)
        ]},
        "body": [{"statements": [
            {"span": span, "kind": {"Assign": [stored, stored_value]}},
            {"span": span, "kind": {"Assign": [place(0, &word), const_use()]}}
        ], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}}]
    }});
    let inner = probe_fun(
        2,
        &["probe", "inner"],
        vec![bits_ref.clone(), ptr.clone()],
        &word,
        inner_body,
    );
    let mut outer = sink_unstructured(&word, &ptr, vec![]);
    outer["Unstructured"]["locals"]["locals"]
        .as_array_mut()
        .expect("locals")
        .extend([
            local(2, Some("bits"), &word),
            local(3, None, &bits_ref),
            local(4, None, &word),
        ]);
    outer["Unstructured"]["body"] = json!([
        {"statements": [
            {"span": span, "kind": {"Assign": [
                place(3, &bits_ref),
                {"Ref": {"place": place(2, &word), "kind": "Mut", "ptr_metadata": null}}
            ]}}
        ], "kind": "Regular", "terminator": {"span": span, "kind": {"Call": {
            "call": {"func": {"Regular": {"kind": {"Fun": 2}, "generics": generics}},
                "args": [{"Move": place(3, &bits_ref)}, {"Read": place(1, &ptr)}]}, "dest": place(4, &word),
            "target": 1, "on_unwind": 2
        }}}},
        {"statements": [
            {"span": span, "kind": {"Assign": [
                place(0, &word),
                {"Use": [{"Read": place(2, &word)}, "Yes"]}
            ]}}
        ], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}},
        {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "UnwindResume"}}
    ]);
    lower_returned_address_sink(&word, &[], None, Some(&outer), &[inner])
}

#[test]
fn opaque_call_then_a_status_is_not_lowered() {
    let (span, generics, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let mut body = sink_unstructured(&word, &ptr, vec![]);
    body["Unstructured"]["locals"]["locals"]
        .as_array_mut()
        .expect("locals")
        .push(local(2, Some("status"), &word));
    body["Unstructured"]["body"] = json!([
        {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": {"Call": {
            "call": {"func": {"Regular": {"kind": {"Fun": 2}, "generics": generics}},
                "args": [{"Move": place(1, &ptr)}]}, "dest": place(2, &word),
            "target": 1, "on_unwind": 2
        }}}},
        {"statements": [
            {"span": span, "kind": {"Assign": [place(0, &word), const_use()]}}
        ], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}},
        {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "UnwindResume"}}
    ]);
    let expose = probe_fun(2, &["probe", "expose"], vec![ptr], &word, json!("Opaque"));
    let err = lower_returned_address_sink(&word, &[], None, Some(&body), &[expose])
        .expect_err("an opaque call that receives the address must not lower");
    let msg = err.to_string();
    assert!(msg.contains("spill address would escape"), "{msg}");
}

fn deref_place(base: Value, ty: &Value) -> Value {
    json!({"kind": {"Projection": [base, "Deref"]}, "ty": ty})
}

fn ref_assign(dest: u64, dest_ty: &Value, src: Value) -> Value {
    let (span, _, _, _) = probe_parts();
    json!({"span": span, "kind": {"Assign": [
        place(dest, dest_ty),
        {"Ref": {"place": src, "kind": "Shared", "ptr_metadata": null}}
    ]}})
}

fn raw_const_assign(dest: u64, dest_ty: &Value, src: Value) -> Value {
    assign_to(
        place(dest, dest_ty),
        json!({"RawPtr": {"place": src, "kind": "Const", "ptr_metadata": null}}),
    )
}

/// `let mut bits = 0; let q = &raw const bits; bits = p as usize`.
fn clean_raw_alias_body(reload: CleanAliasReload) -> Value {
    let (_, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let result = u64_ty();
    let bits = u64_ty();
    let q_ty = raw_ptr(&bits, "Const");
    let reload_stored = match reload {
        CleanAliasReload::AfterStore => vec![
            assign_scalar_cast(2, 1, &ptr, &bits),
            assign_to(
                place(0, &result),
                copy_use(deref_place(place(3, &q_ty), &result)),
            ),
        ],
        CleanAliasReload::BeforeStore => vec![
            assign_to(
                place(0, &result),
                copy_use(deref_place(place(3, &q_ty), &result)),
            ),
            assign_scalar_cast(2, 1, &ptr, &bits),
        ],
        CleanAliasReload::Never => vec![
            assign_scalar_cast(2, 1, &ptr, &bits),
            assign_to(place(0, &result), const_use()),
        ],
    };
    let mut statements = vec![
        assign_to(place(2, &bits), const_use()),
        raw_const_assign(3, &q_ty, place(2, &bits)),
    ];
    statements.extend(reload_stored);
    sink_with_extra(
        &result,
        &ptr,
        vec![local(2, Some("bits"), &bits), local(3, Some("q"), &q_ty)],
        statements,
    )
}

enum CleanAliasReload {
    /// `return *q` after `bits` holds the address.
    AfterStore,
    /// `return *q` while `bits` is still zero, then store the address.
    BeforeStore,
    /// Store the address and return a constant.
    Never,
}

#[test]
fn clean_raw_alias_reloaded_after_the_store_is_not_lowered() {
    assert_sink_escapes(
        &u64_ty(),
        &clean_raw_alias_body(CleanAliasReload::AfterStore),
    );
}

#[test]
fn reload_before_the_store_through_a_clean_alias_still_frees() {
    assert_sink_frees(
        &u64_ty(),
        &clean_raw_alias_body(CleanAliasReload::BeforeStore),
    );
}

#[test]
fn clean_raw_alias_that_is_not_reloaded_still_frees() {
    assert_sink_frees(&u64_ty(), &clean_raw_alias_body(CleanAliasReload::Never));
}

enum AliasCallee {
    /// `read` returns `*q` after `bits` holds the address.
    Reload,
    /// `read` returns `*q` before that store.
    ReloadFirst,
    /// `read` returns a constant after the store.
    Constant,
    /// `read` has no body.
    Opaque,
}

fn read_through_clean_alias(kind: AliasCallee) -> (Value, Value) {
    let (span, generics, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let result = u64_ty();
    let q_ty = raw_ptr(&result, "Const");
    let store = assign_scalar_cast(2, 1, &ptr, &result);
    let mut early = vec![
        assign_to(place(2, &result), const_use()),
        raw_const_assign(3, &q_ty, place(2, &result)),
    ];
    let mut late = Vec::new();
    match kind {
        AliasCallee::ReloadFirst => late.push(store),
        _ => early.push(store),
    }
    let mut body = sink_with_extra(
        &result,
        &ptr,
        vec![local(2, Some("bits"), &result), local(3, Some("q"), &q_ty)],
        vec![],
    );
    body["Unstructured"]["body"] = json!([
        {"statements": early, "terminator": {"span": span, "kind": {"Call": {
            "call": {"func": {"Regular": {"kind": {"Fun": 2}, "generics": generics}},
                "args": [{"Read": place(3, &q_ty)}]}, "dest": place(0, &result),
            "target": 1, "on_unwind": 2
        }}}},
        {"statements": late, "terminator": {"span": span, "kind": "Return"}},
        {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "UnwindResume"}}
    ]);
    let helper_body = match kind {
        AliasCallee::Constant => sink_unstructured(
            &result,
            &q_ty,
            vec![assign_to(place(0, &result), const_use())],
        ),
        AliasCallee::Opaque => json!("Opaque"),
        AliasCallee::Reload | AliasCallee::ReloadFirst => sink_unstructured(
            &result,
            &q_ty,
            vec![assign_to(
                place(0, &result),
                copy_use(deref_place(place(1, &q_ty), &result)),
            )],
        ),
    };
    let helper = probe_fun(2, &["probe", "read"], vec![q_ty], &result, helper_body);
    (body, helper)
}

#[test]
fn read_of_a_clean_alias_after_the_store_is_not_lowered() {
    let result = u64_ty();
    let (body, helper) = read_through_clean_alias(AliasCallee::Reload);
    let err = lower_returned_address_sink(&result, &[], None, Some(&body), &[helper])
        .expect_err("read of the alias after the store must not lower");
    let msg = err.to_string();
    assert!(msg.contains("spill address would escape"), "{msg}");
}

#[test]
fn read_of_a_clean_alias_before_the_store_still_frees() {
    let result = u64_ty();
    let (body, helper) = read_through_clean_alias(AliasCallee::ReloadFirst);
    let graph = lower_returned_address_sink(&result, &[], None, Some(&body), &[helper])
        .unwrap_or_else(|err| panic!("read before the store must still free the spill: {err}"));
    assert!(
        ops(&graph).any(|op| matches!(op.kind, OpKind::RawFree { .. })),
        "the spill is freed after the call\n{}",
        op_lines(&graph)
    );
}

#[test]
fn read_of_a_clean_alias_that_returns_a_constant_still_frees() {
    let result = u64_ty();
    let (body, helper) = read_through_clean_alias(AliasCallee::Constant);
    let graph = lower_returned_address_sink(&result, &[], None, Some(&body), &[helper])
        .unwrap_or_else(|err| panic!("a constant read must still free the spill: {err}"));
    assert!(
        ops(&graph).any(|op| matches!(op.kind, OpKind::RawFree { .. })),
        "the spill is freed after the call\n{}",
        op_lines(&graph)
    );
}

#[test]
fn opaque_read_of_a_clean_alias_is_not_lowered() {
    let result = u64_ty();
    let (body, helper) = read_through_clean_alias(AliasCallee::Opaque);
    let err = lower_returned_address_sink(&result, &[], None, Some(&body), &[helper])
        .expect_err("an opaque read of the alias must not lower");
    let msg = err.to_string();
    assert!(msg.contains("spill address would escape"), "{msg}");
}

fn compare_through_clean_alias(op: &str) -> (Value, Value) {
    let (span, generics, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let mut body = sink_with_extra(
        &word,
        &ptr,
        vec![local(2, Some("bits"), &word), local(3, Some("q"), &ptr)],
        vec![],
    );
    body["Unstructured"]["body"] = json!([
        {"statements": [
            assign_to(place(2, &word), const_use()),
            raw_const_assign(3, &ptr, place(2, &word)),
            compare_with_zero(op, 2, &word, 1, &ptr)
        ], "kind": "Regular", "terminator": {"span": span, "kind": {"Call": {
            "call": {"func": {"Regular": {"kind": {"Fun": 2}, "generics": generics}},
                "args": [{"Read": place(3, &ptr)}]}, "dest": place(0, &word),
            "target": 1, "on_unwind": 2
        }}}},
        {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}},
        {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "UnwindResume"}}
    ]);
    let helper = probe_fun(
        2,
        &["probe", "read"],
        vec![ptr.clone()],
        &word,
        sink_unstructured(
            &word,
            &ptr,
            vec![assign_to(
                place(0, &word),
                copy_use(deref_place(place(1, &ptr), &word)),
            )],
        ),
    );
    (body, helper)
}

#[test]
fn read_of_an_ordering_through_a_clean_alias_is_not_lowered() {
    let word = i64_ty();
    let (body, helper) = compare_through_clean_alias("Lt");
    let err = lower_returned_address_sink(&word, &[], None, Some(&body), &[helper])
        .expect_err("read of p < 0 through the alias must not lower");
    let msg = err.to_string();
    assert!(msg.contains("spill address would escape"), "{msg}");
}

#[test]
fn read_of_a_null_check_through_a_clean_alias_still_frees() {
    let word = i64_ty();
    let (body, helper) = compare_through_clean_alias("Eq");
    let graph = lower_returned_address_sink(&word, &[], None, Some(&body), &[helper])
        .unwrap_or_else(|err| panic!("read of p == null through the alias must still free: {err}"));
    assert!(
        ops(&graph).any(|op| matches!(op.kind, OpKind::RawFree { .. })),
        "the spill is freed after the call\n{}",
        op_lines(&graph)
    );
}

enum PackedAlias {
    /// `return *pair.0` after `bits` holds the address.
    Reload,
    /// `return *pair.0` before that store.
    ReloadFirst,
    /// `return pair.1`, the clean sibling.
    Sibling,
    /// `read` returns `*pair.0`.
    Helper,
}

fn pair_holding_clean_alias(kind: PackedAlias) -> (Value, Option<Value>) {
    let (span, generics, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let result = u64_ty();
    let q_ty = raw_ptr(&result, "Const");
    let pair_ty = tuple_ty(vec![q_ty.clone(), result.clone()]);
    let store = assign_scalar_cast(2, 1, &ptr, &result);
    let load_alias = assign_to(
        place(0, &result),
        copy_use(deref_place(field_place(4, &pair_ty, 0, &q_ty), &result)),
    );
    let load_sibling = assign_to(
        place(0, &result),
        copy_use(field_place(4, &pair_ty, 1, &result)),
    );
    let mut statements = vec![
        assign_to(place(2, &result), const_use()),
        raw_const_assign(3, &q_ty, place(2, &result)),
        assign_to(
            place(4, &pair_ty),
            tuple_of(vec![
                json!({"Read": place(3, &q_ty)}),
                json!({"Const": null}),
            ]),
        ),
    ];
    let helper = match kind {
        PackedAlias::Reload => {
            statements.push(store);
            statements.push(load_alias);
            None
        }
        PackedAlias::ReloadFirst => {
            statements.push(load_alias);
            statements.push(store);
            None
        }
        PackedAlias::Sibling => {
            statements.push(store);
            statements.push(load_sibling);
            None
        }
        PackedAlias::Helper => {
            statements.push(store);
            Some(probe_fun(
                2,
                &["probe", "read"],
                vec![pair_ty.clone()],
                &result,
                sink_unstructured(
                    &result,
                    &pair_ty,
                    vec![assign_to(
                        place(0, &result),
                        copy_use(deref_place(field_place(1, &pair_ty, 0, &q_ty), &result)),
                    )],
                ),
            ))
        }
    };
    let call_statements = statements.clone();
    let mut body = sink_with_extra(
        &result,
        &ptr,
        vec![
            local(2, Some("bits"), &result),
            local(3, Some("q"), &q_ty),
            local(4, Some("pair"), &pair_ty),
        ],
        statements,
    );
    if matches!(kind, PackedAlias::Helper) {
        body["Unstructured"]["body"] = json!([
            {"statements": call_statements, "terminator": {"span": span, "kind": {"Call": {
                "call": {"func": {"Regular": {"kind": {"Fun": 2}, "generics": generics}},
                    "args": [{"Read": place(4, &pair_ty)}]}, "dest": place(0, &result),
                "target": 1, "on_unwind": 2
            }}}},
            {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}},
            {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "UnwindResume"}}
        ]);
    }
    (body, helper)
}

#[test]
fn alias_in_a_field_reloaded_after_the_store_is_not_lowered() {
    let result = u64_ty();
    let (body, _) = pair_holding_clean_alias(PackedAlias::Reload);
    let err = lower_returned_address_sink(&result, &[], None, Some(&body), &[])
        .expect_err("a reload through the packed alias must not lower");
    let msg = err.to_string();
    assert!(msg.contains("spill address would escape"), "{msg}");
}

#[test]
fn alias_in_a_field_reloaded_before_the_store_still_frees() {
    let result = u64_ty();
    let (body, _) = pair_holding_clean_alias(PackedAlias::ReloadFirst);
    let graph = lower_returned_address_sink(&result, &[], None, Some(&body), &[])
        .unwrap_or_else(|err| panic!("a reload before the store must still free the spill: {err}"));
    assert!(
        ops(&graph).any(|op| matches!(op.kind, OpKind::RawFree { .. })),
        "the spill is freed after the call\n{}",
        op_lines(&graph)
    );
}

#[test]
fn clean_field_beside_a_clean_alias_still_frees() {
    let result = u64_ty();
    let (body, _) = pair_holding_clean_alias(PackedAlias::Sibling);
    let graph = lower_returned_address_sink(&result, &[], None, Some(&body), &[])
        .unwrap_or_else(|err| panic!("the clean sibling field must still free the spill: {err}"));
    assert!(
        ops(&graph).any(|op| matches!(op.kind, OpKind::RawFree { .. })),
        "the spill is freed after the call\n{}",
        op_lines(&graph)
    );
}

#[test]
fn read_of_a_packed_alias_is_not_lowered() {
    let result = u64_ty();
    let (body, helper) = pair_holding_clean_alias(PackedAlias::Helper);
    let helper = helper.expect("helper");
    let err = lower_returned_address_sink(&result, &[], None, Some(&body), &[helper])
        .expect_err("a callee reload of the packed alias must not lower");
    let msg = err.to_string();
    assert!(msg.contains("spill address would escape"), "{msg}");
}

fn sink_with_extra(
    result: &Value,
    ptr: &Value,
    extras: Vec<Value>,
    statements: Vec<Value>,
) -> Value {
    let mut body = sink_unstructured(result, ptr, statements);
    body["Unstructured"]["locals"]["locals"]
        .as_array_mut()
        .expect("locals")
        .extend(extras);
    body
}

#[test]
fn address_reloaded_through_a_reference_is_not_lowered() {
    let (span, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let result = u64_ty();
    let q_ty = borrow_ty(&ptr, "Shared");
    let body = sink_with_extra(
        &result,
        &ptr,
        vec![local(2, Some("q"), &q_ty)],
        vec![
            ref_assign(2, &q_ty, place(1, &ptr)),
            json!({"span": span, "kind": {"Assign": [
                place(0, &result),
                {"UnaryOp": [
                    {"Cast": {"PtrExposeProvenance": {"Unsigned": "Usize"}}},
                    {"Read": deref_place(place(2, &q_ty), &ptr)}
                ]}
            ]}}),
        ],
    );
    assert_sink_escapes(&result, &body);
}

#[test]
fn address_reloaded_through_a_copied_reference_is_not_lowered() {
    let (span, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let result = u64_ty();
    let q_ty = borrow_ty(&ptr, "Shared");
    let body = sink_with_extra(
        &result,
        &ptr,
        vec![local(2, Some("q"), &q_ty), local(3, Some("r"), &q_ty)],
        vec![
            ref_assign(2, &q_ty, place(1, &ptr)),
            json!({"span": span, "kind": {"Assign": [
                place(3, &q_ty),
                {"Use": [{"Read": place(2, &q_ty)}, "Yes"]}
            ]}}),
            json!({"span": span, "kind": {"Assign": [
                place(0, &result),
                {"UnaryOp": [
                    {"Cast": {"PtrExposeProvenance": {"Unsigned": "Usize"}}},
                    {"Read": deref_place(place(3, &q_ty), &ptr)}
                ]}
            ]}}),
        ],
    );
    assert_sink_escapes(&result, &body);
}

#[test]
fn address_reloaded_through_two_references_is_not_lowered() {
    let (span, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let result = u64_ty();
    let q_ty = borrow_ty(&ptr, "Shared");
    let s_ty = borrow_ty(&q_ty, "Shared");
    let body = sink_with_extra(
        &result,
        &ptr,
        vec![local(2, Some("q"), &q_ty), local(3, Some("s"), &s_ty)],
        vec![
            ref_assign(2, &q_ty, place(1, &ptr)),
            ref_assign(3, &s_ty, place(2, &q_ty)),
            json!({"span": span, "kind": {"Assign": [
                place(0, &result),
                {"UnaryOp": [
                    {"Cast": {"PtrExposeProvenance": {"Unsigned": "Usize"}}},
                    {"Read": deref_place(deref_place(place(3, &s_ty), &q_ty), &ptr)}
                ]}
            ]}}),
        ],
    );
    assert_sink_escapes(&result, &body);
}

#[test]
fn integer_reloaded_through_a_reference_is_not_lowered() {
    let (span, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let result = u64_ty();
    let bits_ref = borrow_ty(&result, "Shared");
    let body = sink_with_extra(
        &result,
        &ptr,
        vec![
            local(2, Some("bits"), &result),
            local(3, Some("pb"), &bits_ref),
        ],
        vec![
            json!({"span": span, "kind": {"Assign": [
                place(2, &result),
                {"UnaryOp": [
                    {"Cast": {"PtrExposeProvenance": {"Unsigned": "Usize"}}},
                    {"Read": place(1, &ptr)}
                ]}
            ]}}),
            ref_assign(3, &bits_ref, place(2, &result)),
            json!({"span": span, "kind": {"Assign": [
                place(0, &result),
                {"Use": [{"Read": deref_place(place(3, &bits_ref), &result)}, "Yes"]}
            ]}}),
        ],
    );
    assert_sink_escapes(&result, &body);
}

#[test]
fn reference_to_the_pointer_then_a_status_still_frees() {
    let (_, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let q_ty = borrow_ty(&ptr, "Shared");
    let body = sink_with_extra(
        &word,
        &ptr,
        vec![local(2, Some("q"), &q_ty)],
        vec![ref_assign(2, &q_ty, place(1, &ptr)), {
            let (span, _, _, _) = probe_parts();
            json!({"span": span, "kind": {"Assign": [place(0, &word), const_use()]}})
        }],
    );
    assert_sink_frees(&word, &body);
}

#[test]
fn address_of_the_pointer_local_still_frees() {
    let (span, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let result = u64_ty();
    let q_ty = borrow_ty(&ptr, "Shared");
    let body = sink_with_extra(
        &result,
        &ptr,
        vec![local(2, Some("q"), &q_ty)],
        vec![
            ref_assign(2, &q_ty, place(1, &ptr)),
            json!({"span": span, "kind": {"Assign": [
                place(0, &result),
                {"UnaryOp": [
                    {"Cast": {"PtrExposeProvenance": {"Unsigned": "Usize"}}},
                    {"Read": place(2, &q_ty)}
                ]}
            ]}}),
        ],
    );
    assert_sink_frees(&result, &body);
}

#[test]
fn reborrow_then_loaded_pointee_still_frees() {
    let (span, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let r_ty = borrow_ty(&word, "Shared");
    let body = sink_with_extra(
        &word,
        &ptr,
        vec![local(2, Some("r"), &r_ty)],
        vec![
            ref_assign(2, &r_ty, deref_place(place(1, &ptr), &word)),
            json!({"span": span, "kind": {"Assign": [
                place(0, &word),
                {"Use": [{"Read": deref_place(place(2, &r_ty), &word)}, "Yes"]}
            ]}}),
        ],
    );
    assert_sink_frees(&word, &body);
}

fn global_place(ty: &Value) -> Value {
    json!({
        "kind": {"Global": {
            "generics": {"regions": [], "types": [], "const_generics": [], "trait_refs": []},
            "id": 0
        }},
        "ty": ty
    })
}

fn assign_to(dest: Value, rvalue: Value) -> Value {
    let (span, _, _, _) = probe_parts();
    json!({"span": span, "kind": {"Assign": [dest, rvalue]}})
}

fn ptr_cast(src: Value, src_ty: &Value, dest_ty: &Value) -> Value {
    let _ = src_ty;
    json!({"UnaryOp": [
        {"Cast": {"RawPtr": dest_ty}},
        {"Read": src}
    ]})
}

fn status_return_after_drop(result: &Value, ptr: &Value, dropped: Value, glue: u64) -> Value {
    let (span, generics, _, _) = probe_parts();
    let mut body = sink_unstructured(result, ptr, vec![]);
    body["Unstructured"]["body"] = json!([
        {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": {"Drop": {
            "place": dropped,
            "fn_ptr": {"kind": {"Fun": glue}, "generics": generics},
            "target": 1,
            "on_unwind": 2
        }}}},
        {"statements": [assign_to(place(0, result), const_use())],
            "terminator": {"span": span, "kind": "Return"}},
        {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "UnwindResume"}}
    ]);
    body
}

#[test]
fn store_of_the_address_into_a_global_is_not_lowered() {
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let saved = u64_ty();
    let body = sink_unstructured(
        &word,
        &ptr,
        vec![
            assign_to(global_place(&saved), ptr_cast(place(1, &ptr), &ptr, &saved)),
            assign_to(place(0, &word), const_use()),
        ],
    );
    assert_sink_escapes(&word, &body);
}

#[test]
fn store_of_a_status_into_a_global_still_frees() {
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let body = sink_unstructured(
        &word,
        &ptr,
        vec![
            assign_to(global_place(&word), const_use()),
            assign_to(place(0, &word), const_use()),
        ],
    );
    assert_sink_frees(&word, &body);
}

#[test]
fn drop_of_an_untainted_local_still_frees() {
    let (_, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let mut body = status_return_after_drop(&word, &ptr, place(2, &word), 2);
    body["Unstructured"]["locals"]["locals"]
        .as_array_mut()
        .expect("locals")
        .push(local(2, Some("flag"), &word));
    let glue = probe_fun(
        2,
        &["probe", "drop_flag"],
        vec![word.clone()],
        &word,
        json!("Opaque"),
    );
    let graph =
        lower_returned_address_sink(&word, &[], None, Some(&body), &[glue]).unwrap_or_else(|err| {
            panic!("dropping an untainted local must still free the spill: {err}")
        });
    assert!(
        ops(&graph).any(|op| matches!(op.kind, OpKind::RawFree { .. })),
        "the spill is freed after the call\n{}",
        op_lines(&graph)
    );
}

#[test]
fn opaque_drop_of_the_pointer_is_not_lowered() {
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let body = status_return_after_drop(&word, &ptr, place(1, &ptr), 2);
    let glue = probe_fun(
        2,
        &["probe", "drop_ptr"],
        vec![ptr.clone()],
        &word,
        json!("Opaque"),
    );
    let err = lower_returned_address_sink(&word, &[], None, Some(&body), &[glue])
        .expect_err("an opaque drop of the pointer must not lower");
    let msg = err.to_string();
    assert!(msg.contains("spill address would escape"), "{msg}");
}

#[test]
fn drop_glue_that_returns_still_frees() {
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let slot = raw_ptr(&ptr, "Mut");
    let body = status_return_after_drop(&word, &ptr, place(1, &ptr), 2);
    let glue = probe_fun(
        2,
        &["probe", "drop_ptr"],
        vec![slot.clone()],
        &word,
        idle_body(&word, &[slot]),
    );
    let graph = lower_returned_address_sink(&word, &[], None, Some(&body), &[glue])
        .unwrap_or_else(|err| panic!("a drop glue that returns must still free the spill: {err}"));
    assert!(
        ops(&graph).any(|op| matches!(op.kind, OpKind::RawFree { .. })),
        "the spill is freed after the call\n{}",
        op_lines(&graph)
    );
}

#[test]
fn drop_glue_that_saves_the_address_is_not_lowered() {
    let (span, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let saved = u64_ty();
    let slot = raw_ptr(&ptr, "Mut");
    let body = status_return_after_drop(&word, &ptr, place(1, &ptr), 2);
    let glue_body = json!({"Unstructured": {
        "span": span,
        "locals": {"arg_count": 1, "locals": [
            local(0, None, &word),
            local(1, Some("slot"), &slot)
        ]},
        "body": [{"statements": [
            assign_to(
                global_place(&saved),
                ptr_cast(deref_place(place(1, &slot), &ptr), &ptr, &saved),
            )
        ], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}}]
    }});
    let glue = probe_fun(2, &["probe", "drop_ptr"], vec![slot], &word, glue_body);
    let err = lower_returned_address_sink(&word, &[], None, Some(&body), &[glue])
        .expect_err("drop glue that stores the address must not lower");
    let msg = err.to_string();
    assert!(msg.contains("spill address would escape"), "{msg}");
}

#[test]
fn deref_of_a_cast_pointer_still_frees() {
    let (span, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let result = u64_ty();
    let q_ty = raw_ptr(&ptr, "Const");
    let body = sink_with_extra(
        &result,
        &ptr,
        vec![local(2, Some("q"), &q_ty)],
        vec![
            assign_to(place(2, &q_ty), ptr_cast(place(1, &ptr), &ptr, &q_ty)),
            json!({"span": span, "kind": {"Assign": [
                place(0, &result),
                ptr_cast(deref_place(place(2, &q_ty), &ptr), &ptr, &result)
            ]}}),
        ],
    );
    assert_sink_frees(&result, &body);
}

#[test]
fn deref_after_both_pointer_depths_is_not_lowered() {
    let (span, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let result = u64_ty();
    let q_ty = raw_ptr(&ptr, "Const");
    let body = sink_with_extra(
        &result,
        &ptr,
        vec![local(2, Some("q"), &q_ty)],
        vec![
            assign_to(place(2, &q_ty), ptr_cast(place(1, &ptr), &ptr, &q_ty)),
            ref_assign(2, &q_ty, place(1, &ptr)),
            json!({"span": span, "kind": {"Assign": [
                place(0, &result),
                ptr_cast(deref_place(place(2, &q_ty), &ptr), &ptr, &result)
            ]}}),
        ],
    );
    assert_sink_escapes(&result, &body);
}

fn compare_with_zero(op: &str, dest: u64, dest_ty: &Value, src: u64, src_ty: &Value) -> Value {
    let (span, _, _, _) = probe_parts();
    json!({"span": span, "kind": {"Assign": [
        place(dest, dest_ty),
        {"BinaryOp": [op, {"Read": place(src, src_ty)}, {"Const": zero_const()}]}
    ]}})
}

fn comparison_assign(dest: u64, dest_ty: &Value, src: u64, src_ty: &Value) -> Value {
    compare_with_zero("Lt", dest, dest_ty, src, src_ty)
}

#[test]
fn pointer_comparison_used_as_a_switch_is_not_lowered() {
    let (span, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let mut body = sink_unstructured(&word, &ptr, vec![]);
    body["Unstructured"]["locals"]["locals"]
        .as_array_mut()
        .expect("locals")
        .push(local(2, Some("flag"), &word));
    body["Unstructured"]["body"] = json!([
        {"statements": [comparison_assign(2, &word, 1, &ptr)], "kind": "Regular", "terminator": {"span": span, "kind": {
            "Switch": {"discr": {"Read": place(2, &word)}, "targets": {"If": [1, 2]}}
        }}},
        {"statements": [assign_to(place(0, &word), const_use())],
            "terminator": {"span": span, "kind": "Return"}},
        {"statements": [assign_to(place(0, &word), const_use())],
            "terminator": {"span": span, "kind": "Return"}},
        {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "UnwindResume"}}
    ]);
    assert_sink_escapes(&word, &body);
}

#[test]
fn null_check_used_as_a_switch_still_frees() {
    let (span, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let mut body = sink_unstructured(&word, &ptr, vec![]);
    body["Unstructured"]["locals"]["locals"]
        .as_array_mut()
        .expect("locals")
        .push(local(2, Some("flag"), &word));
    body["Unstructured"]["body"] = json!([
        {"statements": [compare_with_zero("Eq", 2, &word, 1, &ptr)], "kind": "Regular", "terminator": {"span": span, "kind": {
            "Switch": {"discr": {"Read": place(2, &word)}, "targets": {"If": [1, 2]}}
        }}},
        {"statements": [assign_to(place(0, &word), const_use())],
            "terminator": {"span": span, "kind": "Return"}},
        {"statements": [assign_to(place(0, &word), const_use())],
            "terminator": {"span": span, "kind": "Return"}},
        {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "UnwindResume"}}
    ]);
    assert_sink_frees(&word, &body);
}

fn assert_term(cond: Value, target: u64, on_unwind: u64) -> Value {
    json!({"Assert": {
        "assert": {"cond": cond, "expected": true, "check_kind": null},
        "target": target,
        "on_unwind": on_unwind
    }})
}

#[test]
fn assertion_of_the_address_is_not_lowered() {
    let (span, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let mut body = sink_unstructured(&word, &ptr, vec![]);
    body["Unstructured"]["locals"]["locals"]
        .as_array_mut()
        .expect("locals")
        .push(local(2, Some("flag"), &word));
    body["Unstructured"]["body"] = json!([
        {"statements": [comparison_assign(2, &word, 1, &ptr)], "kind": "Regular", "terminator": {"span": span, "kind":
            assert_term(json!({"Read": place(2, &word)}), 1, 2)
        }},
        {"statements": [assign_to(place(0, &word), const_use())],
            "terminator": {"span": span, "kind": "Return"}},
        {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "UnwindResume"}}
    ]);
    assert_sink_escapes(&word, &body);
}

#[test]
fn statement_assertion_of_the_address_is_not_lowered() {
    let (span, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let body = sink_with_extra(
        &word,
        &ptr,
        vec![local(2, Some("flag"), &word)],
        vec![
            comparison_assign(2, &word, 1, &ptr),
            json!({"span": span, "kind": {"Assert": {
                "cond": {"Read": place(2, &word)},
                "expected": true,
                "check_kind": null
            }}}),
            assign_to(place(0, &word), const_use()),
        ],
    );
    assert_sink_escapes(&word, &body);
}

#[test]
fn null_check_used_as_an_assertion_still_frees() {
    let (span, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let mut body = sink_unstructured(&word, &ptr, vec![]);
    body["Unstructured"]["locals"]["locals"]
        .as_array_mut()
        .expect("locals")
        .push(local(2, Some("flag"), &word));
    body["Unstructured"]["body"] = json!([
        {"statements": [compare_with_zero("Ne", 2, &word, 1, &ptr)], "kind": "Regular", "terminator": {"span": span, "kind":
            assert_term(json!({"Read": place(2, &word)}), 1, 2)
        }},
        {"statements": [assign_to(place(0, &word), const_use())],
            "terminator": {"span": span, "kind": "Return"}},
        {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "UnwindResume"}}
    ]);
    assert_sink_frees(&word, &body);
}

#[test]
fn statement_assertion_of_a_null_check_still_frees() {
    let (span, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let body = sink_with_extra(
        &word,
        &ptr,
        vec![local(2, Some("flag"), &word)],
        vec![
            compare_with_zero("Eq", 2, &word, 1, &ptr),
            json!({"span": span, "kind": {"Assert": {
                "cond": {"Read": place(2, &word)},
                "expected": true,
                "check_kind": null
            }}}),
            assign_to(place(0, &word), const_use()),
        ],
    );
    assert_sink_frees(&word, &body);
}

#[test]
fn assertion_of_a_status_still_frees() {
    let (span, _, _, _) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let mut body = sink_unstructured(&word, &ptr, vec![]);
    body["Unstructured"]["body"] = json!([
        {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind":
            assert_term(json!({"Const": null}), 1, 2)
        }},
        {"statements": [assign_to(place(0, &word), const_use())],
            "terminator": {"span": span, "kind": "Return"}},
        {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "UnwindResume"}}
    ]);
    assert_sink_frees(&word, &body);
}

fn zero_arg_call(func: Value, dest: Value) -> Value {
    json!({"Call": {
        "call": {"func": func, "args": []}, "dest": dest,
        "target": 1,
        "on_unwind": 2
    }})
}

fn indirect_call_body(tainted: bool, func: Value) -> Value {
    let (span, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let mut body = sink_with_extra(
        &word,
        &ptr,
        vec![
            local(2, Some("flag"), &word),
            local(3, Some("table"), &word),
            local(4, Some("fp"), &word),
            local(5, Some("status"), &word),
        ],
        vec![],
    );
    let select = if tainted {
        vec![
            comparison_assign(2, &word, 1, &ptr),
            assign_to(
                place(4, &word),
                copy_use(index_place(3, &word, 2, &word, &word)),
            ),
        ]
    } else {
        vec![assign_to(place(4, &word), const_use())]
    };
    body["Unstructured"]["body"] = json!([
        {"statements": select, "terminator": {"span": span, "kind":
            zero_arg_call(func, place(5, &word))
        }},
        {"statements": [assign_to(place(0, &word), const_use())],
            "terminator": {"span": span, "kind": "Return"}},
        {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "UnwindResume"}}
    ]);
    body
}

#[test]
fn dynamic_call_through_the_address_is_not_lowered() {
    let word = i64_ty();
    let body = indirect_call_body(
        true,
        json!({"Dynamic": [{"Read": place(4, &word)}, {"regions": []}]}),
    );
    assert_sink_escapes(&word, &body);
}

#[test]
fn dynamic_call_through_a_clean_pointer_still_frees() {
    let word = i64_ty();
    let body = indirect_call_body(
        false,
        json!({"Dynamic": [{"Read": place(4, &word)}, {"regions": []}]}),
    );
    assert_sink_frees(&word, &body);
}

#[test]
fn pointer_call_through_the_address_is_not_lowered() {
    let (_, generics, _, _) = probe_parts();
    let word = i64_ty();
    let body = indirect_call_body(
        true,
        json!({"Regular": {"kind": {"Ptr": {"Read": place(4, &word)}}, "generics": generics}}),
    );
    assert_sink_escapes(&word, &body);
}

#[test]
fn pointer_call_through_a_clean_pointer_still_frees() {
    let (_, generics, _, _) = probe_parts();
    let word = i64_ty();
    let body = indirect_call_body(
        false,
        json!({"Regular": {"kind": {"Ptr": {"Read": place(4, &word)}}, "generics": generics}}),
    );
    assert_sink_frees(&word, &body);
}

#[test]
fn arithmetic_on_a_pointer_comparison_is_not_lowered() {
    let (span, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let result = u64_ty();
    let body = sink_with_extra(
        &result,
        &ptr,
        vec![local(2, Some("flag"), &word)],
        vec![
            comparison_assign(2, &word, 1, &ptr),
            json!({"span": span, "kind": {"Assign": [
                place(0, &result),
                {"BinaryOp": ["Add", {"Read": place(2, &word)}, {"Const": null}]}
            ]}}),
        ],
    );
    assert_sink_escapes(&result, &body);
}

fn null_check_plus_one(op: &str) -> Value {
    let (_, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let result = u64_ty();
    sink_with_extra(
        &result,
        &ptr,
        vec![local(2, Some("flag"), &word), local(3, Some("n"), &result)],
        vec![
            compare_with_zero(op, 2, &word, 1, &ptr),
            assign_scalar_cast(3, 2, &word, &result),
            assign_to(
                place(0, &result),
                json!({"BinaryOp": [
                    "Add",
                    {"Read": place(3, &result)},
                    {"Const": int_const("1")}
                ]}),
            ),
        ],
    )
}

#[test]
fn null_check_plus_one_still_frees() {
    assert_sink_frees(&u64_ty(), &null_check_plus_one("Eq"));
}

#[test]
fn ordering_plus_one_is_not_lowered() {
    assert_sink_escapes(&u64_ty(), &null_check_plus_one("Lt"));
}

fn field_of_pair_passed_to_helper(field: u64) -> (Value, Value) {
    let (span, generics, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let result = u64_ty();
    let mut body = sink_with_extra(
        &result,
        &ptr,
        vec![
            local(2, Some("bits"), &result),
            local(3, Some("pair"), &result),
        ],
        vec![],
    );
    body["Unstructured"]["body"] = json!([
        {"statements": [
            assign_scalar_cast(2, 1, &ptr, &result),
            assign_to(place(3, &result), tuple_of(vec![
                json!({"Read": place(2, &result)}),
                json!({"Const": null})
            ]))
        ], "kind": "Regular", "terminator": {"span": span, "kind": {"Call": {
            "call": {"func": {"Regular": {"kind": {"Fun": 2}, "generics": generics}},
                "args": [{"Move": place(3, &result)}]}, "dest": place(0, &result),
            "target": 1, "on_unwind": 2
        }}}},
        {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}},
        {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "UnwindResume"}}
    ]);
    let helper = probe_fun(
        2,
        &["probe", "field"],
        vec![result.clone()],
        &result,
        sink_unstructured(
            &result,
            &result,
            vec![assign_to(
                place(0, &result),
                copy_use(field_place(1, &result, field, &result)),
            )],
        ),
    );
    (body, helper)
}

#[test]
fn clean_field_passed_to_a_helper_still_frees() {
    let result = u64_ty();
    let (body, helper) = field_of_pair_passed_to_helper(1);
    let graph = lower_returned_address_sink(&result, &[], None, Some(&body), &[helper])
        .unwrap_or_else(|err| panic!("a clean aggregate field must still free the spill: {err}"));
    assert!(
        ops(&graph).any(|op| matches!(op.kind, OpKind::RawFree { .. })),
        "the spill is freed after the call\n{}",
        op_lines(&graph)
    );
}

#[test]
fn address_field_passed_to_a_helper_is_not_lowered() {
    let result = u64_ty();
    let (body, helper) = field_of_pair_passed_to_helper(0);
    let err = lower_returned_address_sink(&result, &[], None, Some(&body), &[helper])
        .expect_err("the address field of a passed aggregate must not lower");
    let msg = err.to_string();
    assert!(msg.contains("spill address would escape"), "{msg}");
}

fn comparison_helper_switch(op: &str) -> (Value, Value) {
    let (span, generics, _, _) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let mut body = sink_unstructured(&word, &ptr, vec![]);
    body["Unstructured"]["body"] = json!([
        {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": {"Call": {
            "call": {"func": {"Regular": {"kind": {"Fun": 2}, "generics": generics}},
                "args": [{"Move": place(1, &ptr)}]}, "dest": place(2, &word),
            "target": 1, "on_unwind": 3
        }}}},
        {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": {
            "Switch": {"discr": {"Read": place(2, &word)}, "targets": {"If": [2, 2]}}
        }}},
        {"statements": [assign_to(place(0, &word), const_use())],
            "terminator": {"span": span, "kind": "Return"}},
        {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "UnwindResume"}}
    ]);
    body["Unstructured"]["locals"]["locals"]
        .as_array_mut()
        .expect("locals")
        .push({
            let (_, _, _, local) = probe_parts();
            local(2, Some("flag"), &word)
        });
    let helper = probe_fun(
        2,
        &["probe", "less"],
        vec![ptr.clone()],
        &word,
        sink_unstructured(&word, &ptr, vec![compare_with_zero(op, 0, &word, 1, &ptr)]),
    );
    (body, helper)
}

#[test]
fn comparison_helper_then_a_switch_is_not_lowered() {
    let word = i64_ty();
    let (body, helper) = comparison_helper_switch("Lt");
    let err = lower_returned_address_sink(&word, &[], None, Some(&body), &[helper])
        .expect_err("a switch on a comparison helper must not lower");
    let msg = err.to_string();
    assert!(msg.contains("spill address would escape"), "{msg}");
}

#[test]
fn null_check_helper_then_a_switch_still_frees() {
    let word = i64_ty();
    let (body, helper) = comparison_helper_switch("Eq");
    let graph = lower_returned_address_sink(&word, &[], None, Some(&body), &[helper])
        .unwrap_or_else(|err| panic!("a switch on p == null must still free the spill: {err}"));
    assert!(
        ops(&graph).any(|op| matches!(op.kind, OpKind::RawFree { .. })),
        "the spill is freed after the call\n{}",
        op_lines(&graph)
    );
}

#[test]
fn comparison_aggregate_is_not_lowered() {
    let (span, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let body = sink_with_extra(
        &word,
        &ptr,
        vec![local(2, Some("lo"), &word), local(3, Some("hi"), &word)],
        vec![
            comparison_assign(2, &word, 1, &ptr),
            comparison_assign(3, &word, 1, &ptr),
            json!({"span": span, "kind": {"Assign": [
                place(0, &word),
                {"Aggregate": ["Tuple", [
                    {"Read": place(2, &word)},
                    {"Read": place(3, &word)}
                ]]}
            ]}}),
        ],
    );
    assert_sink_escapes(&word, &body);
}

#[test]
fn store_of_a_comparison_into_a_global_is_not_lowered() {
    let (span, _, _, _) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let body = sink_unstructured(
        &word,
        &ptr,
        vec![
            json!({"span": span, "kind": {"Assign": [
                global_place(&word),
                {"BinaryOp": ["Lt", {"Read": place(1, &ptr)}, {"Const": null}]}
            ]}}),
            assign_to(place(0, &word), const_use()),
        ],
    );
    assert_sink_escapes(&word, &body);
}

#[test]
fn store_of_a_comparison_through_the_pointer_is_not_lowered() {
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let body = sink_unstructured(
        &word,
        &ptr,
        vec![
            assign_deref(
                1,
                &ptr,
                json!({"BinaryOp": ["Lt", {"Read": place(1, &ptr)}, {"Const": null}]}),
            ),
            assign_to(place(0, &word), const_use()),
        ],
    );
    assert_sink_escapes(&word, &body);
}

#[test]
fn indexed_store_of_a_comparison_is_not_lowered() {
    let (_, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let body = sink_with_extra(
        &word,
        &ptr,
        vec![
            local(2, Some("flag"), &word),
            local(3, Some("table"), &word),
        ],
        vec![
            comparison_assign(2, &word, 1, &ptr),
            assign_to(index_place(3, &word, 2, &word, &word), const_use()),
            assign_to(place(0, &word), copy_use(place(3, &word))),
        ],
    );
    assert_sink_escapes(&word, &body);
}

fn index_place(base: u64, base_ty: &Value, index: u64, index_ty: &Value, elem_ty: &Value) -> Value {
    json!({
        "kind": {"Projection": [
            place(base, base_ty),
            {"Index": {"offset": {"Read": place(index, index_ty)}, "from_end": false}}
        ]},
        "ty": elem_ty
    })
}

fn copy_use(src: Value) -> Value {
    json!({"Use": [{"Read": src}, "Yes"]})
}

#[test]
fn indexed_comparison_still_frees_the_spill() {
    let (_, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let body = sink_with_extra(
        &word,
        &ptr,
        vec![
            local(2, Some("flag"), &word),
            local(3, Some("table"), &word),
        ],
        vec![
            compare_with_zero("Eq", 2, &word, 1, &ptr),
            assign_to(place(3, &word), const_use()),
            assign_to(
                place(0, &word),
                copy_use(index_place(3, &word, 2, &word, &word)),
            ),
        ],
    );
    assert_sink_frees(&word, &body);
}

#[test]
fn indexed_ordering_is_not_lowered() {
    let (_, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let body = sink_with_extra(
        &word,
        &ptr,
        vec![
            local(2, Some("flag"), &word),
            local(3, Some("table"), &word),
        ],
        vec![
            comparison_assign(2, &word, 1, &ptr),
            assign_to(place(3, &word), const_use()),
            assign_to(
                place(0, &word),
                copy_use(index_place(3, &word, 2, &word, &word)),
            ),
        ],
    );
    assert_sink_escapes(&word, &body);
}

#[test]
fn const_index_still_frees_the_spill() {
    let (_, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let indexed = json!({
        "kind": {"Projection": [
            place(2, &word),
            {"Index": {"offset": {"Const": null}, "from_end": false}}
        ]},
        "ty": word
    });
    let body = sink_with_extra(
        &word,
        &ptr,
        vec![local(2, Some("table"), &word)],
        vec![
            assign_to(place(2, &word), const_use()),
            assign_to(place(0, &word), copy_use(indexed)),
        ],
    );
    assert_sink_frees(&word, &body);
}

fn lower_const_index_table(
    name: &str,
    statements: Vec<Value>,
) -> Result<FunctionGraph, majit_translate::front::mir::LowerError> {
    let (_, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let body = sink_with_extra(
        &word,
        &ptr,
        vec![local(2, Some("table"), &word)],
        statements,
    );
    let fun = probe_fun(0, &["probe", name], vec![ptr], &word, body);
    let file = json!({
        "charon_version": "0.1.201",
        "has_errors": false,
        "translated": {
            "crate_name": "probe",
            "type_decls": [],
            "fun_decls": [fun],
            "global_decls": [],
            "trait_decls": [],
            "trait_impls": []
        }
    });
    let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("probe fixture parses");
    lower_function(&llbc, name)
}

fn lower_const_index_table_read(
    from_end: bool,
) -> Result<FunctionGraph, majit_translate::front::mir::LowerError> {
    let word = i64_ty();
    let indexed = json!({
        "kind": {"Projection": [
            place(2, &word),
            {"Index": {"offset": {"Const": zero_const()}, "from_end": from_end}}
        ]},
        "ty": word
    });
    lower_const_index_table(
        "indexed_read",
        vec![
            assign_to(
                place(2, &word),
                json!({"Use": [{"Const": zero_const()}, "Yes"]}),
            ),
            assign_to(place(0, &word), copy_use(indexed)),
        ],
    )
}

fn lower_const_index_table_write() -> Result<FunctionGraph, majit_translate::front::mir::LowerError>
{
    let word = i64_ty();
    let indexed = json!({
        "kind": {"Projection": [
            place(2, &word),
            {"Index": {"offset": {"Const": zero_const()}, "from_end": true}}
        ]},
        "ty": word
    });
    lower_const_index_table(
        "indexed_write",
        vec![
            assign_to(
                place(2, &word),
                json!({"Use": [{"Const": zero_const()}, "Yes"]}),
            ),
            assign_to(indexed, json!({"Use": [{"Const": zero_const()}, "Yes"]})),
            assign_to(place(0, &word), copy_use(place(2, &word))),
        ],
    )
}

#[test]
fn suffix_index_into_an_array_with_no_length_is_unsupported() {
    let result = lower_const_index_table_read(true);
    assert!(
        matches!(
            result,
            Err(LowerError::Unsupported(ref message))
                if message.contains("suffix index read from an array with no length")
        ),
        "suffix index read from an array with no length must stay unsupported, got {result:?}"
    );
    let result = lower_const_index_table_write();
    assert!(
        matches!(
            result,
            Err(LowerError::Unsupported(ref message))
                if message.contains("suffix index store into an array with no length")
        ),
        "suffix index store into an array with no length must stay unsupported, got {result:?}"
    );
}

#[test]
fn indexed_comparison_or_is_not_lowered() {
    let (span, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let result = u64_ty();
    let body = sink_with_extra(
        &result,
        &ptr,
        vec![
            local(2, Some("flag"), &word),
            local(3, Some("table"), &result),
            local(4, Some("lo"), &result),
            local(5, Some("hi"), &result),
        ],
        vec![
            comparison_assign(2, &word, 1, &ptr),
            assign_to(place(3, &result), const_use()),
            assign_to(
                place(4, &result),
                copy_use(index_place(3, &result, 2, &word, &result)),
            ),
            assign_to(
                place(5, &result),
                copy_use(index_place(3, &result, 2, &word, &result)),
            ),
            json!({"span": span, "kind": {"Assign": [
                place(0, &result),
                {"BinaryOp": ["BitOr", {"Read": place(4, &result)}, {"Read": place(5, &result)}]}
            ]}}),
        ],
    );
    assert_sink_escapes(&result, &body);
}

#[test]
fn index_by_the_address_is_not_lowered() {
    let (_, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let result = u64_ty();
    let body = sink_with_extra(
        &result,
        &ptr,
        vec![
            local(2, Some("bits"), &result),
            local(3, Some("table"), &result),
        ],
        vec![
            assign_scalar_cast(2, 1, &ptr, &result),
            assign_to(place(3, &result), const_use()),
            assign_to(
                place(0, &result),
                copy_use(index_place(3, &result, 2, &result, &result)),
            ),
        ],
    );
    assert_sink_escapes(&result, &body);
}

fn field_place(base: u64, base_ty: &Value, field: u64, elem_ty: &Value) -> Value {
    project_field(place(base, base_ty), field, elem_ty)
}

fn project_field(base: Value, field: u64, elem_ty: &Value) -> Value {
    json!({
        "kind": {"Projection": [base, {"Field": field}]},
        "ty": elem_ty
    })
}

#[test]
fn field_stores_of_comparisons_are_not_lowered() {
    let (_, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let body = sink_with_extra(
        &word,
        &ptr,
        vec![
            local(2, Some("lo"), &word),
            local(3, Some("hi"), &word),
            local(4, Some("parts"), &word),
        ],
        vec![
            comparison_assign(2, &word, 1, &ptr),
            comparison_assign(3, &word, 1, &ptr),
            assign_to(field_place(4, &word, 0, &word), copy_use(place(2, &word))),
            assign_to(field_place(4, &word, 1, &word), copy_use(place(3, &word))),
            assign_to(place(0, &word), copy_use(place(4, &word))),
        ],
    );
    assert_sink_escapes(&word, &body);
}

#[test]
fn const_index_stores_of_comparisons_are_not_lowered() {
    let (_, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let slot = |index: i64| {
        json!({
            "kind": {"Projection": [
                place(4, &word),
                {"Index": {"offset": {"Const": index}, "from_end": false}}
            ]},
            "ty": word
        })
    };
    let body = sink_with_extra(
        &word,
        &ptr,
        vec![
            local(2, Some("lo"), &word),
            local(3, Some("hi"), &word),
            local(4, Some("parts"), &word),
        ],
        vec![
            comparison_assign(2, &word, 1, &ptr),
            comparison_assign(3, &word, 1, &ptr),
            assign_to(slot(0), copy_use(place(2, &word))),
            assign_to(slot(1), copy_use(place(3, &word))),
            assign_to(place(0, &word), copy_use(place(4, &word))),
        ],
    );
    assert_sink_escapes(&word, &body);
}

#[test]
fn drop_glue_that_publishes_a_comparison_is_not_lowered() {
    let (span, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let slot = raw_ptr(&word, "Mut");
    let mut body = status_return_after_drop(&word, &ptr, place(2, &word), 2);
    body["Unstructured"]["body"][0]["statements"] = json!([comparison_assign(2, &word, 1, &ptr)]);
    body["Unstructured"]["locals"]["locals"]
        .as_array_mut()
        .expect("locals")
        .push(local(2, Some("flag"), &word));
    let glue_body = json!({"Unstructured": {
        "span": span,
        "locals": {"arg_count": 1, "locals": [
            local(0, None, &word),
            local(1, Some("slot"), &slot)
        ]},
        "body": [{"statements": [
            assign_to(global_place(&word), copy_use(deref_place(place(1, &slot), &word)))
        ], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}}]
    }});
    let glue = probe_fun(2, &["probe", "drop_flag"], vec![slot], &word, glue_body);
    let err = lower_returned_address_sink(&word, &[], None, Some(&body), &[glue])
        .expect_err("drop glue that publishes a comparison must not lower");
    let msg = err.to_string();
    assert!(msg.contains("spill address would escape"), "{msg}");
}

#[test]
fn drop_of_a_comparison_with_idle_glue_still_frees() {
    let (_, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let slot = raw_ptr(&word, "Mut");
    let mut body = status_return_after_drop(&word, &ptr, place(2, &word), 2);
    body["Unstructured"]["body"][0]["statements"] = json!([comparison_assign(2, &word, 1, &ptr)]);
    body["Unstructured"]["locals"]["locals"]
        .as_array_mut()
        .expect("locals")
        .push(local(2, Some("flag"), &word));
    let glue = probe_fun(
        2,
        &["probe", "drop_flag"],
        vec![slot.clone()],
        &word,
        idle_body(&word, &[slot]),
    );
    let graph = lower_returned_address_sink(&word, &[], None, Some(&body), &[glue])
        .unwrap_or_else(|err| panic!("idle drop glue must still free the spill: {err}"));
    assert!(
        ops(&graph).any(|op| matches!(op.kind, OpKind::RawFree { .. })),
        "the spill is freed after the call\n{}",
        op_lines(&graph)
    );
}

fn drop_glue_switching_on(
    op: &str,
) -> Result<FunctionGraph, majit_translate::front::mir::LowerError> {
    let (span, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let slot = raw_ptr(&word, "Mut");
    let mut body = status_return_after_drop(&word, &ptr, place(2, &word), 2);
    body["Unstructured"]["body"][0]["statements"] =
        json!([compare_with_zero(op, 2, &word, 1, &ptr)]);
    body["Unstructured"]["locals"]["locals"]
        .as_array_mut()
        .expect("locals")
        .push(local(2, Some("flag"), &word));
    let glue_body = json!({"Unstructured": {
        "span": span,
        "locals": {"arg_count": 1, "locals": [
            local(0, None, &word),
            local(1, Some("slot"), &slot)
        ]},
        "body": [
            {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": {"Switch": {
                "discr": {"Read": deref_place(place(1, &slot), &word)},
                "targets": {"If": [1, 2]}
            }}}},
            {"statements": [assign_to(place(0, &word), const_use())],
                "terminator": {"span": span, "kind": "Return"}},
            {"statements": [assign_to(place(0, &word), const_use())],
                "terminator": {"span": span, "kind": "Return"}}
        ]
    }});
    let glue = probe_fun(2, &["probe", "drop_flag"], vec![slot], &word, glue_body);
    lower_returned_address_sink(&word, &[], None, Some(&body), &[glue])
}

#[test]
fn drop_glue_switching_on_a_null_check_still_frees() {
    let graph = drop_glue_switching_on("Eq").unwrap_or_else(|err| {
        panic!("drop glue that switches on p == null must still free the spill: {err}")
    });
    assert!(
        ops(&graph).any(|op| matches!(op.kind, OpKind::RawFree { .. })),
        "the spill is freed after the call\n{}",
        op_lines(&graph)
    );
}

#[test]
fn drop_glue_switching_on_an_ordering_is_not_lowered() {
    let err =
        drop_glue_switching_on("Lt").expect_err("drop glue that switches on p < 0 must not lower");
    let msg = err.to_string();
    assert!(msg.contains("spill address would escape"), "{msg}");
}

#[test]
fn dynamic_index_store_of_a_comparison_is_not_lowered() {
    let (_, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let body = sink_with_extra(
        &word,
        &ptr,
        vec![
            local(2, Some("flag"), &word),
            local(3, Some("i"), &word),
            local(4, Some("table"), &word),
        ],
        vec![
            comparison_assign(2, &word, 1, &ptr),
            assign_to(place(3, &word), const_use()),
            assign_to(
                index_place(4, &word, 3, &word, &word),
                copy_use(place(2, &word)),
            ),
            assign_to(place(0, &word), copy_use(place(4, &word))),
        ],
    );
    assert_sink_escapes(&word, &body);
}

fn discriminant_assign(dest: u64, dest_ty: &Value, src: u64, src_ty: &Value) -> Value {
    assign_to(
        place(dest, dest_ty),
        json!({"Discriminant": place(src, src_ty)}),
    )
}

#[test]
fn combined_discriminants_of_the_address_are_not_lowered() {
    let (span, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let result = u64_ty();
    let body = sink_with_extra(
        &result,
        &ptr,
        vec![
            local(2, Some("bits"), &result),
            local(3, Some("lo"), &result),
            local(4, Some("hi"), &result),
        ],
        vec![
            assign_scalar_cast(2, 1, &ptr, &result),
            discriminant_assign(3, &result, 2, &result),
            discriminant_assign(4, &result, 2, &result),
            json!({"span": span, "kind": {"Assign": [
                place(0, &result),
                {"BinaryOp": ["BitOr", {"Read": place(3, &result)}, {"Read": place(4, &result)}]}
            ]}}),
        ],
    );
    assert_sink_escapes(&result, &body);
}

#[test]
fn discriminant_of_the_address_is_not_lowered() {
    let (_, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let result = u64_ty();
    let body = sink_with_extra(
        &result,
        &ptr,
        vec![local(2, Some("bits"), &result)],
        vec![
            assign_scalar_cast(2, 1, &ptr, &result),
            discriminant_assign(0, &result, 2, &result),
        ],
    );
    assert_sink_escapes(&result, &body);
}

#[test]
fn discriminant_of_a_narrowed_address_tag_is_not_lowered() {
    let (_, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let bits = usize_ty();
    let low = u8_ty();
    let body = sink_with_extra(
        &word,
        &ptr,
        vec![
            local(2, Some("bits"), &bits),
            local(3, Some("masked"), &bits),
            local(4, Some("low"), &low),
        ],
        vec![
            assign_scalar_cast(2, 1, &ptr, &bits),
            assign_to(
                place(3, &bits),
                json!({"BinaryOp": [
                    "BitAnd",
                    {"Read": place(2, &bits)},
                    {"Const": int_const("3")}
                ]}),
            ),
            assign_scalar_cast(4, 3, &bits, &low),
            discriminant_assign(0, &word, 4, &low),
        ],
    );
    assert_sink_escapes(&word, &body);
}

#[test]
fn discriminant_of_a_status_still_frees() {
    let (_, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let body = sink_with_extra(
        &word,
        &ptr,
        vec![local(2, Some("status"), &word)],
        vec![
            assign_to(place(2, &word), const_use()),
            discriminant_assign(0, &word, 2, &word),
        ],
    );
    assert_sink_frees(&word, &body);
}

#[test]
fn dynamic_index_store_of_a_status_still_frees() {
    let (_, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let body = sink_with_extra(
        &word,
        &ptr,
        vec![local(2, Some("i"), &word), local(3, Some("table"), &word)],
        vec![
            assign_to(place(2, &word), const_use()),
            assign_to(index_place(3, &word, 2, &word, &word), const_use()),
            assign_to(place(0, &word), const_use()),
        ],
    );
    assert_sink_frees(&word, &body);
}

fn call_through(dest: Value, inner_returns_address: bool) -> (Value, Value) {
    let (span, generics, _, _) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let result = u64_ty();
    let inner_stmts = if inner_returns_address {
        vec![assign_scalar_cast(0, 1, &ptr, &result)]
    } else {
        vec![assign_to(place(0, &result), const_use())]
    };
    let inner = probe_fun(
        2,
        &["probe", "inner"],
        vec![ptr.clone()],
        &result,
        sink_unstructured(&result, &ptr, inner_stmts),
    );
    let mut body = sink_unstructured(&word, &ptr, vec![]);
    body["Unstructured"]["body"] = json!([
        {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": {"Call": {
            "call": {"func": {"Regular": {"kind": {"Fun": 2}, "generics": generics}},
                "args": [{"Move": place(1, &ptr)}]}, "dest": dest,
            "target": 1, "on_unwind": 2
        }}}},
        {"statements": [assign_to(place(0, &word), const_use())],
            "terminator": {"span": span, "kind": "Return"}},
        {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "UnwindResume"}}
    ]);
    (body, inner)
}

#[test]
fn call_result_stored_through_the_pointer_is_not_lowered() {
    let word = i64_ty();
    let result = u64_ty();
    let out = raw_ptr(&result, "Mut");
    let (mut body, inner) = call_through(deref_place(place(2, &out), &result), true);
    let (_, _, _, local) = probe_parts();
    body["Unstructured"]["locals"]["locals"]
        .as_array_mut()
        .expect("locals")
        .push(local(2, Some("out"), &out));
    let err = lower_returned_address_sink(&word, &[], None, Some(&body), &[inner])
        .expect_err("a call result stored through a pointer must not lower");
    let msg = err.to_string();
    assert!(msg.contains("spill address would escape"), "{msg}");
}

#[test]
fn call_result_stored_into_a_global_is_not_lowered() {
    let word = i64_ty();
    let result = u64_ty();
    let (body, inner) = call_through(global_place(&result), true);
    let err = lower_returned_address_sink(&word, &[], None, Some(&body), &[inner])
        .expect_err("a call result stored into a global must not lower");
    let msg = err.to_string();
    assert!(msg.contains("spill address would escape"), "{msg}");
}

#[test]
fn call_result_status_stored_through_the_pointer_still_frees() {
    let word = i64_ty();
    let result = u64_ty();
    let out = raw_ptr(&result, "Mut");
    let (mut body, inner) = call_through(deref_place(place(2, &out), &result), false);
    let (_, _, _, local) = probe_parts();
    body["Unstructured"]["locals"]["locals"]
        .as_array_mut()
        .expect("locals")
        .push(local(2, Some("out"), &out));
    let graph = lower_returned_address_sink(&word, &[], None, Some(&body), &[inner])
        .unwrap_or_else(|err| panic!("a status stored through a pointer must still free: {err}"));
    assert!(
        ops(&graph).any(|op| matches!(op.kind, OpKind::RawFree { .. })),
        "the spill is freed after the call\n{}",
        op_lines(&graph)
    );
}

#[test]
fn overwritten_address_still_frees() {
    let (_, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let result = u64_ty();
    let body = sink_with_extra(
        &result,
        &ptr,
        vec![local(2, Some("result"), &result)],
        vec![
            assign_scalar_cast(2, 1, &ptr, &result),
            assign_to(place(2, &result), const_use()),
            assign_to(place(0, &result), copy_use(place(2, &result))),
        ],
    );
    assert_sink_frees(&result, &body);
}

#[test]
fn address_kept_on_another_path_is_not_lowered() {
    let (span, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let result = u64_ty();
    let mut body = sink_with_extra(
        &result,
        &ptr,
        vec![local(2, Some("result"), &result)],
        vec![],
    );
    body["Unstructured"]["body"] = json!([
        {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": {
            "Switch": {"discr": {"Const": null}, "targets": {"If": [1, 2]}}
        }}},
        {"statements": [
            assign_scalar_cast(2, 1, &ptr, &result),
            assign_to(place(0, &result), copy_use(place(2, &result)))
        ], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}},
        {"statements": [
            assign_to(place(2, &result), const_use()),
            assign_to(place(0, &result), copy_use(place(2, &result)))
        ], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}}
    ]);
    assert_sink_escapes(&result, &body);
}

fn ref_of(src: Value) -> Value {
    json!({"Ref": {"place": src, "kind": "Shared", "ptr_metadata": null}})
}

fn tuple_of(fields: Vec<Value>) -> Value {
    json!({"Aggregate": ["Tuple", fields]})
}

#[test]
fn reference_to_the_address_stored_in_a_global_is_not_lowered() {
    let (_, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let reference = borrow_ty(&ptr, "Shared");
    let body = sink_with_extra(
        &word,
        &ptr,
        vec![local(2, Some("cell"), &ptr)],
        vec![
            assign_to(place(2, &ptr), copy_use(place(1, &ptr))),
            assign_to(global_place(&reference), ref_of(place(2, &ptr))),
            assign_to(place(0, &word), const_use()),
        ],
    );
    assert_sink_escapes(&word, &body);
}

#[test]
fn reference_to_a_clean_local_stored_in_a_global_still_frees() {
    let (_, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let reference = borrow_ty(&word, "Shared");
    let body = sink_with_extra(
        &word,
        &ptr,
        vec![local(2, Some("cell"), &word)],
        vec![
            assign_to(place(2, &word), const_use()),
            assign_to(global_place(&reference), ref_of(place(2, &word))),
            assign_to(place(0, &word), const_use()),
        ],
    );
    assert_sink_frees(&word, &body);
}

#[test]
fn clean_aggregate_field_still_frees() {
    let (_, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let result = u64_ty();
    let body = sink_with_extra(
        &result,
        &ptr,
        vec![
            local(2, Some("bits"), &result),
            local(3, Some("pair"), &result),
        ],
        vec![
            assign_scalar_cast(2, 1, &ptr, &result),
            assign_to(
                place(3, &result),
                tuple_of(vec![
                    json!({"Read": place(2, &result)}),
                    json!({"Const": null}),
                ]),
            ),
            assign_to(
                place(0, &result),
                copy_use(field_place(3, &result, 1, &result)),
            ),
        ],
    );
    assert_sink_frees(&result, &body);
}

fn nested_pair_body(leaf: u64) -> Value {
    let (_, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let result = u64_ty();
    sink_with_extra(
        &result,
        &ptr,
        vec![
            local(2, Some("bits"), &result),
            local(3, Some("inner"), &result),
            local(4, Some("outer"), &result),
        ],
        vec![
            assign_scalar_cast(2, 1, &ptr, &result),
            assign_to(
                place(3, &result),
                tuple_of(vec![
                    json!({"Read": place(2, &result)}),
                    json!({"Const": null}),
                ]),
            ),
            assign_to(
                place(4, &result),
                tuple_of(vec![json!({"Read": place(3, &result)})]),
            ),
            assign_to(
                place(0, &result),
                copy_use(project_field(
                    field_place(4, &result, 0, &result),
                    leaf,
                    &result,
                )),
            ),
        ],
    )
}

#[test]
fn clean_nested_aggregate_field_still_frees() {
    assert_sink_frees(&u64_ty(), &nested_pair_body(1));
}

#[test]
fn nested_address_field_is_not_lowered() {
    assert_sink_escapes(&u64_ty(), &nested_pair_body(0));
}

fn len_of(src: Value) -> Value {
    json!({"Len": src})
}

fn array_ty(elem: &Value) -> Value {
    json!({"Array": [elem, null, null]})
}

fn slice_ty(elem: &Value) -> Value {
    json!({"Slice": [elem, null]})
}

fn array_of(elem: &Value, operands: Vec<Value>) -> Value {
    json!({"Aggregate": [{"Array": [elem, null]}, operands]})
}

fn unsize_to_slice(src: Value, src_ty: &Value, dest_ty: &Value) -> Value {
    json!({"UnaryOp": [
        {"Cast": {"Unsize": [src_ty, dest_ty, {"Length": null}]}},
        {"Read": src}
    ]})
}

#[test]
fn len_of_a_pointer_is_not_lowered() {
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let result = u64_ty();
    let body = sink_unstructured(
        &result,
        &ptr,
        vec![assign_to(place(0, &result), len_of(place(1, &ptr)))],
    );
    assert_sink_escapes(&result, &body);
}

#[test]
fn len_of_a_clean_array_still_frees() {
    let (_, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let array = array_ty(&word);
    let body = sink_with_extra(
        &word,
        &ptr,
        vec![local(2, Some("values"), &array)],
        vec![
            assign_to(
                place(2, &array),
                array_of(&word, vec![json!({"Const": null})]),
            ),
            assign_to(place(0, &word), len_of(place(2, &array))),
        ],
    );
    assert_sink_frees(&word, &body);
}

#[test]
fn len_of_an_address_array_still_frees() {
    let (_, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let bits = u64_ty();
    let array = array_ty(&bits);
    let body = sink_with_extra(
        &bits,
        &ptr,
        vec![
            local(2, Some("bits"), &bits),
            local(3, Some("values"), &array),
        ],
        vec![
            assign_scalar_cast(2, 1, &ptr, &bits),
            assign_to(
                place(3, &array),
                array_of(&bits, vec![json!({"Read": place(2, &bits)})]),
            ),
            assign_to(place(0, &bits), len_of(place(3, &array))),
        ],
    );
    assert_sink_frees(&bits, &body);
}

#[test]
fn len_of_a_reference_to_an_address_array_still_frees() {
    let (_, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let bits = u64_ty();
    let array = array_ty(&bits);
    let array_ref = borrow_ty(&array, "Shared");
    let body = sink_with_extra(
        &bits,
        &ptr,
        vec![
            local(2, Some("bits"), &bits),
            local(3, Some("values"), &array),
            local(4, Some("r"), &array_ref),
        ],
        vec![
            assign_scalar_cast(2, 1, &ptr, &bits),
            assign_to(
                place(3, &array),
                array_of(&bits, vec![json!({"Read": place(2, &bits)})]),
            ),
            ref_assign(4, &array_ref, place(3, &array)),
            assign_to(place(0, &bits), len_of(place(4, &array_ref))),
        ],
    );
    assert_sink_frees(&bits, &body);
}

#[test]
fn len_of_an_unsized_address_array_still_frees() {
    let (_, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let bits = u64_ty();
    let array = array_ty(&bits);
    let array_ref = borrow_ty(&array, "Shared");
    let slice = slice_ty(&bits);
    let slice_ref = borrow_ty(&slice, "Shared");
    let body = sink_with_extra(
        &bits,
        &ptr,
        vec![
            local(2, Some("bits"), &bits),
            local(3, Some("values"), &array),
            local(4, Some("r"), &array_ref),
            local(5, Some("s"), &slice_ref),
            local(6, Some("t"), &slice_ref),
        ],
        vec![
            assign_scalar_cast(2, 1, &ptr, &bits),
            assign_to(
                place(3, &array),
                array_of(&bits, vec![json!({"Read": place(2, &bits)})]),
            ),
            ref_assign(4, &array_ref, place(3, &array)),
            assign_to(
                place(5, &slice_ref),
                unsize_to_slice(place(4, &array_ref), &array_ref, &slice_ref),
            ),
            assign_to(place(6, &slice_ref), copy_use(place(5, &slice_ref))),
            assign_to(
                place(0, &bits),
                len_of(deref_place(place(6, &slice_ref), &slice)),
            ),
        ],
    );
    assert_sink_frees(&bits, &body);
}

#[test]
fn len_of_an_untracked_slice_is_not_lowered() {
    let (_, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let bits = u64_ty();
    let slice = slice_ty(&bits);
    let slice_ref = borrow_ty(&slice, "Shared");
    let body = sink_with_extra(
        &bits,
        &ptr,
        vec![local(2, Some("s"), &slice_ref)],
        vec![
            assign_scalar_cast(2, 1, &ptr, &slice_ref),
            assign_to(
                place(0, &bits),
                len_of(deref_place(place(2, &slice_ref), &slice)),
            ),
        ],
    );
    assert_sink_escapes(&bits, &body);
}

fn mixed_address_join(return_pair: bool) -> Value {
    let (span, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let result = u64_ty();
    let mut body = sink_with_extra(
        &result,
        &ptr,
        vec![
            local(2, Some("bits"), &result),
            local(3, Some("pair"), &result),
        ],
        vec![],
    );
    let ret = if return_pair {
        assign_to(place(0, &result), copy_use(place(3, &result)))
    } else {
        assign_to(place(0, &result), const_use())
    };
    body["Unstructured"]["body"] = json!([
        {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": {
            "Switch": {"discr": {"Const": null}, "targets": {"If": [1, 2]}}
        }}},
        {"statements": [
            assign_scalar_cast(2, 1, &ptr, &result),
            assign_to(place(3, &result), tuple_of(vec![
                json!({"Read": place(2, &result)}),
                json!({"Const": null})
            ]))
        ], "kind": "Regular", "terminator": {"span": span, "kind": {"Goto": {"target": 3}}}},
        {"statements": [
            assign_scalar_cast(3, 1, &ptr, &result)
        ], "kind": "Regular", "terminator": {"span": span, "kind": {"Goto": {"target": 3}}}},
        {"statements": [ret], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}}
    ]);
    body
}

#[test]
fn split_and_whole_local_join_of_the_address_is_not_lowered() {
    let result = u64_ty();
    assert_sink_escapes(&result, &mixed_address_join(true));
}

#[test]
fn split_and_whole_local_join_then_a_status_still_frees() {
    let result = u64_ty();
    assert_sink_frees(&result, &mixed_address_join(false));
}

#[test]
fn address_aggregate_field_is_not_lowered() {
    let (_, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let result = u64_ty();
    let body = sink_with_extra(
        &result,
        &ptr,
        vec![
            local(2, Some("bits"), &result),
            local(3, Some("pair"), &result),
        ],
        vec![
            assign_scalar_cast(2, 1, &ptr, &result),
            assign_to(
                place(3, &result),
                tuple_of(vec![
                    json!({"Read": place(2, &result)}),
                    json!({"Const": null}),
                ]),
            ),
            assign_to(
                place(0, &result),
                copy_use(field_place(3, &result, 0, &result)),
            ),
        ],
    );
    assert_sink_escapes(&result, &body);
}

#[test]
fn deref_of_a_direct_field_still_frees() {
    let (_, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let body = sink_with_extra(
        &word,
        &ptr,
        vec![local(2, Some("pair"), &word)],
        vec![
            assign_to(
                place(2, &word),
                tuple_of(vec![json!({"Read": place(1, &ptr)})]),
            ),
            assign_to(
                place(0, &word),
                copy_use(deref_place(field_place(2, &word, 0, &ptr), &word)),
            ),
        ],
    );
    assert_sink_frees(&word, &body);
}

#[test]
fn deref_of_an_offset_field_is_not_lowered() {
    let (_, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let bits = u64_ty();
    let body = sink_with_extra(
        &word,
        &ptr,
        vec![
            local(2, Some("bits"), &bits),
            local(3, Some("q"), &ptr),
            local(4, Some("pair"), &word),
        ],
        vec![
            assign_scalar_cast(2, 1, &ptr, &bits),
            assign_to(
                place(2, &bits),
                json!({"BinaryOp": [
                    "Add",
                    {"Read": place(2, &bits)},
                    {"Const": zero_const()}
                ]}),
            ),
            assign_scalar_cast(3, 2, &bits, &ptr),
            assign_to(
                place(4, &word),
                tuple_of(vec![json!({"Read": place(3, &ptr)})]),
            ),
            assign_to(
                place(0, &word),
                copy_use(deref_place(field_place(4, &word, 0, &ptr), &word)),
            ),
        ],
    );
    assert_sink_escapes(&word, &body);
}

fn constant_index_of_pair(index: i64) -> Value {
    let (_, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let result = u64_ty();
    let indexed = json!({
        "kind": {"Projection": [
            place(3, &result),
            {"Index": {"offset": {"Const": index}, "from_end": false}}
        ]},
        "ty": result
    });
    sink_with_extra(
        &result,
        &ptr,
        vec![
            local(2, Some("bits"), &result),
            local(3, Some("arr"), &result),
        ],
        vec![
            assign_scalar_cast(2, 1, &ptr, &result),
            assign_to(
                place(3, &result),
                tuple_of(vec![
                    json!({"Read": place(2, &result)}),
                    json!({"Const": null}),
                ]),
            ),
            assign_to(place(0, &result), copy_use(indexed)),
        ],
    )
}

#[test]
fn clean_constant_index_still_frees() {
    assert_sink_frees(&u64_ty(), &constant_index_of_pair(1));
}

#[test]
fn constant_index_of_the_address_is_not_lowered() {
    assert_sink_escapes(&u64_ty(), &constant_index_of_pair(0));
}

#[test]
fn dynamic_index_of_an_address_aggregate_is_not_lowered() {
    let (_, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let result = u64_ty();
    let body = sink_with_extra(
        &result,
        &ptr,
        vec![
            local(2, Some("bits"), &result),
            local(3, Some("arr"), &result),
            local(4, Some("i"), &result),
        ],
        vec![
            assign_scalar_cast(2, 1, &ptr, &result),
            assign_to(
                place(3, &result),
                tuple_of(vec![
                    json!({"Read": place(2, &result)}),
                    json!({"Const": null}),
                ]),
            ),
            assign_to(place(4, &result), json!({"Use": [{"Const": 1}, "Yes"]})),
            assign_to(
                place(0, &result),
                copy_use(index_place(3, &result, 4, &result, &result)),
            ),
        ],
    );
    assert_sink_escapes(&result, &body);
}

fn copied_aggregate_body(field: u64, mov: bool) -> Value {
    let (_, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let result = u64_ty();
    let source = place(3, &result);
    let carried = if mov {
        json!({"Use": [{"Move": source}, "Yes"]})
    } else {
        copy_use(source)
    };
    sink_with_extra(
        &result,
        &ptr,
        vec![
            local(2, Some("bits"), &result),
            local(3, Some("pair"), &result),
            local(4, Some("copy"), &result),
        ],
        vec![
            assign_scalar_cast(2, 1, &ptr, &result),
            assign_to(
                place(3, &result),
                tuple_of(vec![
                    json!({"Read": place(2, &result)}),
                    json!({"Const": null}),
                ]),
            ),
            assign_to(place(4, &result), carried),
            assign_to(
                place(0, &result),
                copy_use(field_place(4, &result, field, &result)),
            ),
        ],
    )
}

#[test]
fn copied_aggregate_clean_field_still_frees() {
    let result = u64_ty();
    assert_sink_frees(&result, &copied_aggregate_body(1, false));
}

#[test]
fn moved_aggregate_clean_field_still_frees() {
    let result = u64_ty();
    assert_sink_frees(&result, &copied_aggregate_body(1, true));
}

#[test]
fn copied_aggregate_address_field_is_not_lowered() {
    let result = u64_ty();
    assert_sink_escapes(&result, &copied_aggregate_body(0, false));
}

fn projected_aggregate_body(field: u64) -> Value {
    let (_, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let result = u64_ty();
    sink_with_extra(
        &result,
        &ptr,
        vec![
            local(2, Some("bits"), &result),
            local(3, Some("inner"), &result),
            local(4, Some("outer"), &result),
            local(5, Some("inner2"), &result),
        ],
        vec![
            assign_scalar_cast(2, 1, &ptr, &result),
            assign_to(
                place(3, &result),
                tuple_of(vec![
                    json!({"Read": place(2, &result)}),
                    json!({"Const": null}),
                ]),
            ),
            assign_to(
                place(4, &result),
                tuple_of(vec![
                    json!({"Read": place(3, &result)}),
                    json!({"Const": null}),
                ]),
            ),
            assign_to(
                place(5, &result),
                copy_use(field_place(4, &result, 0, &result)),
            ),
            assign_to(
                place(0, &result),
                copy_use(field_place(5, &result, field, &result)),
            ),
        ],
    )
}

#[test]
fn copied_projection_clean_field_still_frees() {
    assert_sink_frees(&u64_ty(), &projected_aggregate_body(1));
}

#[test]
fn copied_projection_address_field_is_not_lowered() {
    assert_sink_escapes(&u64_ty(), &projected_aggregate_body(0));
}

fn union_field_body(address: bool) -> (Value, Value) {
    let (_, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let result = u64_ty();
    let union_ty = adt_ty(1, vec![]);
    let decl = named_decl(
        1,
        &["probe", "U"],
        json!({"Union": [
            field_decl("p", &ptr),
            field_decl("bits", &result)
        ]}),
    );
    let operand = if address {
        json!({"Read": place(1, &ptr)})
    } else {
        json!({"Const": null})
    };
    let body = sink_with_extra(
        &result,
        &ptr,
        vec![local(2, Some("word"), &union_ty)],
        vec![
            assign_to(
                place(2, &union_ty),
                json!({"Aggregate": [{"Adt": [1, null]}, [operand]]}),
            ),
            assign_to(
                place(0, &result),
                copy_use(field_place(2, &union_ty, 1, &result)),
            ),
        ],
    );
    (decl, body)
}

#[test]
fn union_field_of_the_address_is_not_lowered() {
    let result = u64_ty();
    let (decl, body) = union_field_body(true);
    let err = lower_returned_address_sink(&result, &[decl], None, Some(&body), &[])
        .expect_err("another field of a union that holds the spill address must not lower");
    let msg = err.to_string();
    assert!(msg.contains("spill address would escape"), "{msg}");
}

#[test]
fn union_field_of_a_status_still_frees() {
    let result = u64_ty();
    let (decl, body) = union_field_body(false);
    let graph = lower_returned_address_sink(&result, &[decl], None, Some(&body), &[])
        .unwrap_or_else(|err| panic!("a clean union field must still free the spill: {err}"));
    assert!(
        ops(&graph).any(|op| matches!(op.kind, OpKind::RawFree { .. })),
        "the spill is freed after the call\n{}",
        op_lines(&graph)
    );
}

/// `let q = &raw const bits; let aliases = [q; N]; bits = p as usize`.
fn repeat_clean_alias(count: Value, index: u64, reload_after: bool) -> Value {
    let (_, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let result = u64_ty();
    let q_ty = raw_ptr(&result, "Const");
    let aliases_ty = array_ty(&q_ty);
    let store = assign_scalar_cast(2, 1, &ptr, &result);
    let load = assign_to(
        place(0, &result),
        copy_use(deref_place(
            const_index_place(4, &aliases_ty, index, &q_ty),
            &result,
        )),
    );
    let mut statements = vec![
        assign_to(place(2, &result), const_use()),
        raw_const_assign(3, &q_ty, place(2, &result)),
        assign_to(
            place(4, &aliases_ty),
            json!({"Repeat": {
                "operand": json!({"Read": place(3, &q_ty)}),
                "count": count,
                "elem_is_copy": null,
                "elem_is_sized": null
            }}),
        ),
    ];
    if reload_after {
        statements.push(store);
        statements.push(load);
    } else {
        statements.push(load);
        statements.push(store);
    }
    sink_with_extra(
        &result,
        &ptr,
        vec![
            local(2, Some("bits"), &result),
            local(3, Some("q"), &q_ty),
            local(4, Some("aliases"), &aliases_ty),
        ],
        statements,
    )
}

fn usize_repeat_count(text: &str) -> Value {
    json!([
        {"Integer": {"Unsigned": ["Usize", text]}},
        {"Scalar": {"Integer": {"Unsigned": "Usize"}}}
    ])
}

#[test]
fn repeat_of_a_clean_alias_reloaded_after_the_store_is_not_lowered() {
    assert_sink_escapes(
        &u64_ty(),
        &repeat_clean_alias(usize_repeat_count("1"), 0, true),
    );
}

#[test]
fn repeat_of_a_clean_alias_reloaded_before_the_store_still_frees() {
    assert_sink_frees(
        &u64_ty(),
        &repeat_clean_alias(usize_repeat_count("1"), 0, false),
    );
}

#[test]
fn repeat_element_one_of_a_clean_alias_is_not_lowered() {
    assert_sink_escapes(
        &u64_ty(),
        &repeat_clean_alias(usize_repeat_count("2"), 1, true),
    );
}

#[test]
fn repeat_of_a_clean_alias_with_an_unknown_count_is_not_lowered() {
    assert_sink_escapes(&u64_ty(), &repeat_clean_alias(Value::Null, 0, true));
}

#[test]
fn repeat_of_a_constant_still_frees() {
    let (_, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let result = u64_ty();
    let aliases_ty = array_ty(&result);
    let body = sink_with_extra(
        &result,
        &ptr,
        vec![local(2, Some("aliases"), &aliases_ty)],
        vec![
            assign_to(
                place(2, &aliases_ty),
                json!({"Repeat": {
                    "operand": json!({"Const": null}),
                    "count": usize_repeat_count("1"),
                    "elem_is_copy": null,
                    "elem_is_sized": null
                }}),
            ),
            assign_to(place(0, &result), const_use()),
        ],
    );
    assert_sink_frees(&result, &body);
}

/// `let q = &raw const bits; let u = U { q }; bits = p as usize; return *u.q`.
fn union_clean_alias(reload_after: bool) -> (Value, Value) {
    let (_, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let result = u64_ty();
    let q_ty = raw_ptr(&result, "Const");
    let union_ty = adt_ty(1, vec![]);
    let decl = named_decl(
        1,
        &["probe", "U"],
        json!({"Union": [field_decl("q", &q_ty), field_decl("bits", &result)]}),
    );
    let store = assign_scalar_cast(2, 1, &ptr, &result);
    let load = assign_to(
        place(0, &result),
        copy_use(deref_place(field_place(4, &union_ty, 0, &q_ty), &result)),
    );
    let mut statements = vec![
        assign_to(place(2, &result), const_use()),
        raw_const_assign(3, &q_ty, place(2, &result)),
        assign_to(
            place(4, &union_ty),
            json!({"Aggregate": [
                {"Adt": [1, null]},
                [json!({"Read": place(3, &q_ty)})]
            ]}),
        ),
    ];
    if reload_after {
        statements.push(store);
        statements.push(load);
    } else {
        statements.push(load);
        statements.push(store);
    }
    let body = sink_with_extra(
        &result,
        &ptr,
        vec![
            local(2, Some("bits"), &result),
            local(3, Some("q"), &q_ty),
            local(4, Some("u"), &union_ty),
        ],
        statements,
    );
    (decl, body)
}

#[test]
fn union_of_a_clean_alias_reloaded_after_the_store_is_not_lowered() {
    let result = u64_ty();
    let (decl, body) = union_clean_alias(true);
    let err = lower_returned_address_sink(&result, &[decl], None, Some(&body), &[])
        .expect_err("a reload through a union alias must not lower");
    let msg = err.to_string();
    assert!(msg.contains("spill address would escape"), "{msg}");
}

#[test]
fn union_of_a_clean_alias_reloaded_before_the_store_still_frees() {
    let result = u64_ty();
    let (decl, body) = union_clean_alias(false);
    let graph = lower_returned_address_sink(&result, &[decl], None, Some(&body), &[])
        .unwrap_or_else(|err| panic!("a reload before the store must still free the spill: {err}"));
    assert!(
        ops(&graph).any(|op| matches!(op.kind, OpKind::RawFree { .. })),
        "the spill is freed after the call\n{}",
        op_lines(&graph)
    );
}

fn bare_stmt(kind: Value) -> Value {
    let (span, _, _, _) = probe_parts();
    json!({"span": span, "kind": kind})
}

fn status_after(statements: Vec<Value>) -> Value {
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let mut statements = statements;
    statements.push(assign_to(place(0, &word), const_use()));
    sink_with_extra(&word, &ptr, vec![], statements)
}

fn unknown_place(ty: &Value) -> Value {
    json!({"kind": {"Mystery": null}, "ty": ty})
}

#[test]
fn storage_live_then_a_status_still_frees() {
    let word = i64_ty();
    assert_sink_frees(
        &word,
        &status_after(vec![bare_stmt(json!({"StorageLive": 1}))]),
    );
}

#[test]
fn set_discriminant_then_a_status_still_frees() {
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    assert_sink_frees(
        &word,
        &status_after(vec![bare_stmt(
            json!({"SetDiscriminant": [place(1, &ptr), 0]}),
        )]),
    );
}

#[test]
fn set_discriminant_through_the_spill_pointer_still_frees() {
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    assert_sink_frees(
        &word,
        &status_after(vec![bare_stmt(json!({
            "SetDiscriminant": [deref_place(place(1, &ptr), &word), 0]
        }))]),
    );
}

#[test]
fn set_discriminant_through_a_derived_pointer_is_not_lowered() {
    let (span, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let bits = u64_ty();
    let body = sink_with_extra(
        &word,
        &ptr,
        vec![local(2, Some("bits"), &bits), local(3, Some("q"), &ptr)],
        vec![
            assign_scalar_cast(2, 1, &ptr, &bits),
            json!({"span": span, "kind": {"Assign": [
                place(2, &bits),
                {"BinaryOp": ["Add", {"Read": place(2, &bits)}, {"Const": zero_const()}]}
            ]}}),
            assign_scalar_cast(3, 2, &bits, &ptr),
            bare_stmt(json!({
                "SetDiscriminant": [deref_place(place(3, &ptr), &word), 0]
            })),
            assign_to(place(0, &word), const_use()),
        ],
    );
    assert_sink_escapes(&word, &body);
}

#[test]
fn nop_then_a_status_still_frees() {
    let word = i64_ty();
    assert_sink_frees(&word, &status_after(vec![bare_stmt(json!({"Nop": null}))]));
}

#[test]
fn copy_nonoverlapping_is_not_lowered() {
    let word = i64_ty();
    assert_sink_escapes(
        &word,
        &status_after(vec![bare_stmt(json!({"CopyNonOverlapping": null}))]),
    );
}

#[test]
fn unparsed_statement_is_not_lowered() {
    let word = i64_ty();
    assert_sink_escapes(
        &word,
        &status_after(vec![bare_stmt(json!({"StorageLive": "nope"}))]),
    );
}

#[test]
fn unknown_rvalue_is_not_lowered() {
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let body = sink_unstructured(
        &word,
        &ptr,
        vec![
            assign_to(place(0, &word), json!({"Mystery": null})),
            assign_to(place(0, &word), const_use()),
        ],
    );
    assert_sink_escapes(&word, &body);
}

#[test]
fn size_of_still_frees() {
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let body = sink_unstructured(
        &word,
        &ptr,
        vec![assign_to(
            place(0, &word),
            json!({"NullaryOp": ["SizeOf", word]}),
        )],
    );
    assert_sink_frees(&word, &body);
}

#[test]
fn read_of_an_unknown_place_is_not_lowered() {
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let body = sink_unstructured(
        &word,
        &ptr,
        vec![assign_to(place(0, &word), copy_use(unknown_place(&word)))],
    );
    assert_sink_escapes(&word, &body);
}

#[test]
fn store_of_the_address_to_an_unknown_place_is_not_lowered() {
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let result = u64_ty();
    let body = sink_unstructured(
        &result,
        &ptr,
        vec![
            assign_to(
                unknown_place(&result),
                ptr_cast(place(1, &ptr), &ptr, &result),
            ),
            assign_to(place(0, &result), const_use()),
        ],
    );
    assert_sink_escapes(&result, &body);
}

#[test]
fn store_of_a_status_to_an_unknown_place_still_frees() {
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let body = sink_unstructured(
        &word,
        &ptr,
        vec![
            assign_to(unknown_place(&word), const_use()),
            assign_to(place(0, &word), const_use()),
        ],
    );
    assert_sink_frees(&word, &body);
}

#[test]
fn call_with_an_unknown_place_is_not_lowered() {
    let (span, generics, _, _) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let mut body = sink_unstructured(&word, &ptr, vec![]);
    body["Unstructured"]["body"] = json!([
        {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": {"Call": {
            "call": {
                "func": {"Regular": {"kind": {"Fun": 2}, "generics": generics}},
                "args": [{"Read": unknown_place(&word)}]}, "dest": place(0, &word),
            "target": 1,
            "on_unwind": 2
        }}}},
        {"statements": [assign_to(place(0, &word), const_use())],
            "terminator": {"span": span, "kind": "Return"}},
        {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "UnwindResume"}}
    ]);
    assert_sink_escapes(&word, &body);
}

#[test]
fn drop_of_an_unknown_place_is_not_lowered() {
    let (span, generics, _, _) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let mut body = sink_unstructured(&word, &ptr, vec![]);
    body["Unstructured"]["body"] = json!([
        {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": {"Drop": {
            "place": unknown_place(&word),
            "fn_ptr": {"kind": {"Fun": 2}, "generics": generics},
            "target": 1,
            "on_unwind": 2
        }}}},
        {"statements": [assign_to(place(0, &word), const_use())],
            "terminator": {"span": span, "kind": "Return"}},
        {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "UnwindResume"}}
    ]);
    assert_sink_escapes(&word, &body);
}

/// `q = &raw mut bits; bits = p as usize; qcast = q as *mut T; *qcast = 0`.
/// `*mut u8` does not cover the `u64`. `*mut u64` does, so the store
/// clears `bits`.
fn cast_store_of_clean_alias(wide: bool) -> Value {
    let (_, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let bits = u64_ty();
    let q_ty = raw_ptr(&bits, "Mut");
    let narrow = u8_ty();
    let cast_ty = if wide {
        q_ty.clone()
    } else {
        raw_ptr(&narrow, "Mut")
    };
    let stored = if wide { bits.clone() } else { narrow };
    sink_with_extra(
        &bits,
        &ptr,
        vec![
            local(2, Some("bits"), &bits),
            local(3, Some("q"), &q_ty),
            local(4, Some("qcast"), &cast_ty),
        ],
        vec![
            assign_to(place(2, &bits), const_use()),
            assign_to(
                place(3, &q_ty),
                json!({"RawPtr": {
                    "place": place(2, &bits),
                    "kind": "Mut",
                    "ptr_metadata": null
                }}),
            ),
            assign_scalar_cast(2, 1, &ptr, &bits),
            assign_to(
                place(4, &cast_ty),
                ptr_cast(place(3, &q_ty), &q_ty, &cast_ty),
            ),
            assign_to(deref_place(place(4, &cast_ty), &stored), const_use()),
            assign_to(place(0, &bits), copy_use(place(2, &bits))),
        ],
    )
}

#[test]
fn byte_store_through_a_narrow_cast_is_not_lowered() {
    assert_sink_escapes(&u64_ty(), &cast_store_of_clean_alias(false));
}

#[test]
fn word_store_through_a_wide_cast_still_frees() {
    assert_sink_frees(&u64_ty(), &cast_store_of_clean_alias(true));
}

/// `inner = (p as usize, 0); outer = (inner,); outer.0.0 = 0`.
fn nested_leaf_store_body(store: bool, field: u64) -> Value {
    let (_, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let result = u64_ty();
    let mut statements = vec![
        assign_scalar_cast(2, 1, &ptr, &result),
        assign_to(
            place(3, &result),
            tuple_of(vec![
                json!({"Read": place(2, &result)}),
                json!({"Const": null}),
            ]),
        ),
        assign_to(
            place(4, &result),
            tuple_of(vec![json!({"Read": place(3, &result)})]),
        ),
    ];
    if store {
        statements.push(assign_to(
            project_field(project_field(place(4, &result), 0, &result), 0, &result),
            const_use(),
        ));
    }
    statements.push(assign_to(
        place(0, &result),
        copy_use(project_field(
            project_field(place(4, &result), 0, &result),
            field,
            &result,
        )),
    ));
    sink_with_extra(
        &result,
        &ptr,
        vec![
            local(2, Some("bits"), &result),
            local(3, Some("inner"), &result),
            local(4, Some("outer"), &result),
        ],
        statements,
    )
}

#[test]
fn nested_clean_store_of_the_address_still_frees() {
    assert_sink_frees(&u64_ty(), &nested_leaf_store_body(true, 0));
}

#[test]
fn nested_clean_store_leaves_the_sibling_free() {
    assert_sink_frees(&u64_ty(), &nested_leaf_store_body(true, 1));
}

#[test]
fn nested_address_without_the_store_is_not_lowered() {
    assert_sink_escapes(&u64_ty(), &nested_leaf_store_body(false, 0));
}

/// Same pair as `constant_index_of_pair`, with a `Usize` `ConstantExpr`
/// (`const_expr_literal`) instead of a bare JSON integer.
fn constant_expr_index_of_pair(text: &str) -> Value {
    let (_, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let result = u64_ty();
    let offset = json!([
        {"Integer": {"Unsigned": ["Usize", text]}},
        {"Scalar": {"Integer": {"Unsigned": "Usize"}}}
    ]);
    let indexed = json!({
        "kind": {"Projection": [
            place(3, &result),
            {"Index": {"offset": {"Const": offset}, "from_end": false}}
        ]},
        "ty": result
    });
    sink_with_extra(
        &result,
        &ptr,
        vec![
            local(2, Some("bits"), &result),
            local(3, Some("arr"), &result),
        ],
        vec![
            assign_scalar_cast(2, 1, &ptr, &result),
            assign_to(
                place(3, &result),
                tuple_of(vec![
                    json!({"Read": place(2, &result)}),
                    json!({"Const": null}),
                ]),
            ),
            assign_to(place(0, &result), copy_use(indexed)),
        ],
    )
}

#[test]
fn constant_expr_index_of_the_clean_element_still_frees() {
    assert_sink_frees(&u64_ty(), &constant_expr_index_of_pair("1"));
}

#[test]
fn constant_expr_index_of_the_address_is_not_lowered() {
    assert_sink_escapes(&u64_ty(), &constant_expr_index_of_pair("0"));
}

fn const_index_place(base: u64, base_ty: &Value, index: u64, elem_ty: &Value) -> Value {
    json!({
        "kind": {"Projection": [
            place(base, base_ty),
            {"Index": {"offset": {"Const": index}, "from_end": false}}
        ]},
        "ty": elem_ty
    })
}

fn const_expr_index_place(base: u64, base_ty: &Value, text: &str, elem_ty: &Value) -> Value {
    let offset = json!([
        {"Integer": {"Unsigned": ["Usize", text]}},
        {"Scalar": {"Integer": {"Unsigned": "Usize"}}}
    ]);
    json!({
        "kind": {"Projection": [
            place(base, base_ty),
            {"Index": {"offset": {"Const": offset}, "from_end": false}}
        ]},
        "ty": elem_ty
    })
}

fn cast_into(dest: Value, src: u64, src_ty: &Value, dest_ty: &Value) -> Value {
    assign_to(
        dest,
        json!({"UnaryOp": [
            {"Cast": dest_only_cast_kind(src_ty, dest_ty)},
            {"Read": place(src, src_ty)}
        ]}),
    )
}

/// `pair = (0, 0); q = &raw const pair.field; pair.field = p as usize`.
fn field_alias_reload(store_before_return: bool) -> Value {
    let (_, _, _, local) = probe_parts();
    let ptr = raw_ptr(&i64_ty(), "Const");
    let result = u64_ty();
    let q_ty = raw_ptr(&result, "Const");
    let leaf = field_place(2, &result, 0, &result);
    let mut statements = vec![
        assign_to(
            place(2, &result),
            tuple_of(vec![json!({"Const": null}), json!({"Const": null})]),
        ),
        raw_const_assign(3, &q_ty, leaf),
    ];
    let reload = assign_to(
        place(0, &result),
        copy_use(deref_place(place(3, &q_ty), &result)),
    );
    let store = cast_into(field_place(2, &result, 0, &result), 1, &ptr, &result);
    if store_before_return {
        statements.push(store);
        statements.push(reload);
    } else {
        statements.push(reload);
        statements.push(store);
    }
    sink_with_extra(
        &result,
        &ptr,
        vec![local(2, Some("pair"), &result), local(3, Some("q"), &q_ty)],
        statements,
    )
}

#[test]
fn field_alias_of_a_later_store_is_not_lowered() {
    assert_sink_escapes(&u64_ty(), &field_alias_reload(true));
}

#[test]
fn field_alias_read_before_the_store_still_frees() {
    assert_sink_frees(&u64_ty(), &field_alias_reload(false));
}

/// `arr = (0, 0); q = &arr[index]; arr[0] = p as usize; return *q`.
fn index_alias_reload(index_place: Value) -> Value {
    let (_, _, _, local) = probe_parts();
    let ptr = raw_ptr(&i64_ty(), "Const");
    let result = u64_ty();
    let q_ty = raw_ptr(&result, "Const");
    sink_with_extra(
        &result,
        &ptr,
        vec![local(2, Some("arr"), &result), local(3, Some("q"), &q_ty)],
        vec![
            assign_to(
                place(2, &result),
                tuple_of(vec![json!({"Const": null}), json!({"Const": null})]),
            ),
            raw_const_assign(3, &q_ty, index_place),
            cast_into(const_index_place(2, &result, 0, &result), 1, &ptr, &result),
            assign_to(
                place(0, &result),
                copy_use(deref_place(place(3, &q_ty), &result)),
            ),
        ],
    )
}

#[test]
fn const_index_alias_of_a_later_store_is_not_lowered() {
    let result = u64_ty();
    assert_sink_escapes(
        &result,
        &index_alias_reload(const_index_place(2, &result, 0, &result)),
    );
}

#[test]
fn const_index_alias_of_the_sibling_still_frees() {
    let result = u64_ty();
    assert_sink_frees(
        &result,
        &index_alias_reload(const_index_place(2, &result, 1, &result)),
    );
}

#[test]
fn const_expr_index_alias_of_a_later_store_is_not_lowered() {
    let result = u64_ty();
    assert_sink_escapes(
        &result,
        &index_alias_reload(const_expr_index_place(2, &result, "0", &result)),
    );
}

/// `pair = (p as usize, p as usize); q = &pair.0; *q = 0; return pair.field`.
fn clear_named_field_through_alias(field: u64) -> Value {
    let (_, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let result = u64_ty();
    let q_ty = raw_ptr(&result, "Mut");
    sink_with_extra(
        &result,
        &ptr,
        vec![
            local(2, Some("pair"), &result),
            local(3, Some("q"), &q_ty),
            local(4, Some("bits"), &result),
        ],
        vec![
            assign_scalar_cast(4, 1, &ptr, &result),
            assign_to(
                place(2, &result),
                tuple_of(vec![
                    json!({"Read": place(4, &result)}),
                    json!({"Read": place(4, &result)}),
                ]),
            ),
            assign_to(
                place(3, &q_ty),
                json!({"RawPtr": {
                    "place": field_place(2, &result, 0, &result),
                    "kind": "Mut",
                    "ptr_metadata": null
                }}),
            ),
            assign_to(deref_place(place(3, &q_ty), &result), const_use()),
            assign_to(
                place(0, &result),
                copy_use(field_place(2, &result, field, &result)),
            ),
        ],
    )
}

#[test]
fn store_through_a_field_alias_still_frees() {
    assert_sink_frees(&u64_ty(), &clear_named_field_through_alias(0));
}

#[test]
fn store_through_a_field_alias_leaves_the_sibling() {
    assert_sink_escapes(&u64_ty(), &clear_named_field_through_alias(1));
}

/// `bits = 0; q = &raw const bits; wrapper = (q,); bits = p as usize; drop wrapper`.
fn alias_in_wrapper_drop(store_address: bool) -> Value {
    let (span, generics, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let bits = u64_ty();
    let q_ty = raw_ptr(&bits, "Const");
    let mut statements = vec![
        assign_to(place(2, &bits), const_use()),
        raw_const_assign(3, &q_ty, place(2, &bits)),
        assign_to(
            place(4, &word),
            tuple_of(vec![json!({"Read": place(3, &q_ty)})]),
        ),
    ];
    if store_address {
        statements.push(assign_scalar_cast(2, 1, &ptr, &bits));
    }
    let mut body = sink_with_extra(
        &word,
        &ptr,
        vec![
            local(2, Some("bits"), &bits),
            local(3, Some("q"), &q_ty),
            local(4, Some("wrapper"), &word),
        ],
        statements.clone(),
    );
    body["Unstructured"]["body"] = json!([
        {"statements": statements, "terminator": {"span": span, "kind": {"Drop": {
            "place": place(4, &word),
            "fn_ptr": {"kind": {"Fun": 2}, "generics": generics},
            "target": 1,
            "on_unwind": 2
        }}}},
        {"statements": [assign_to(place(0, &word), const_use())],
            "terminator": {"span": span, "kind": "Return"}},
        {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "UnwindResume"}}
    ]);
    body
}

fn glue_that_publishes_the_field() -> Value {
    let (span, _, _, local) = probe_parts();
    let word = i64_ty();
    let bits = u64_ty();
    let saved = u64_ty();
    let field_ptr = raw_ptr(&bits, "Const");
    let slot = raw_ptr(&word, "Mut");
    let glue_body = json!({"Unstructured": {
        "span": span,
        "locals": {"arg_count": 1, "locals": [
            local(0, None, &word),
            local(1, Some("slot"), &slot)
        ]},
        "body": [{"statements": [
            assign_to(
                global_place(&saved),
                ptr_cast(
                    deref_place(
                        project_field(deref_place(place(1, &slot), &word), 0, &field_ptr),
                        &bits,
                    ),
                    &bits,
                    &saved,
                ),
            )
        ], "terminator": {"span": span, "kind": "Return"}}]
    }});
    probe_fun(2, &["probe", "drop_wrapper"], vec![slot], &word, glue_body)
}

#[test]
fn drop_of_a_field_referent_is_not_lowered() {
    let body = alias_in_wrapper_drop(true);
    let glue = glue_that_publishes_the_field();
    let err = lower_returned_address_sink(&i64_ty(), &[], None, Some(&body), &[glue])
        .expect_err("drop glue that publishes a field referent must not lower");
    let msg = err.to_string();
    assert!(msg.contains("spill address would escape"), "{msg}");
}

#[test]
fn drop_of_a_clean_field_referent_still_frees() {
    let body = alias_in_wrapper_drop(false);
    let glue = glue_that_publishes_the_field();
    let graph = lower_returned_address_sink(&i64_ty(), &[], None, Some(&body), &[glue])
        .unwrap_or_else(|err| {
            panic!("dropping a clean field referent must still free the spill: {err}")
        });
    assert!(
        ops(&graph).any(|op| matches!(op.kind, OpKind::RawFree { .. })),
        "the spill is freed after the call\n{}",
        op_lines(&graph)
    );
}

#[test]
fn idle_drop_of_a_field_referent_still_frees() {
    let word = i64_ty();
    let body = alias_in_wrapper_drop(true);
    let slot = raw_ptr(&word, "Mut");
    let glue = probe_fun(
        2,
        &["probe", "drop_wrapper"],
        vec![slot.clone()],
        &word,
        idle_body(&word, &[slot]),
    );
    let graph = lower_returned_address_sink(&word, &[], None, Some(&body), &[glue])
        .unwrap_or_else(|err| panic!("idle drop glue must still free the spill: {err}"));
    assert!(
        ops(&graph).any(|op| matches!(op.kind, OpKind::RawFree { .. })),
        "the spill is freed after the call\n{}",
        op_lines(&graph)
    );
}

/// `aliases = [q; 1]; aliases[i] = stored; bits = p as usize; return *aliases[0]`.
fn dynamic_store_into_repeat(stored_alias: bool, alias_elements: bool) -> Value {
    let (_, _, _, local) = probe_parts();
    let ptr = raw_ptr(&i64_ty(), "Const");
    let result = u64_ty();
    let q_ty = raw_ptr(&result, "Const");
    let aliases_ty = array_ty(&q_ty);
    let element = if alias_elements {
        json!({"Read": place(3, &q_ty)})
    } else {
        json!({"Const": null})
    };
    let stored = if stored_alias {
        copy_use(place(3, &q_ty))
    } else {
        const_use()
    };
    sink_with_extra(
        &result,
        &ptr,
        vec![
            local(2, Some("bits"), &result),
            local(3, Some("q"), &q_ty),
            local(4, Some("aliases"), &aliases_ty),
            local(5, Some("i"), &result),
        ],
        vec![
            assign_to(place(2, &result), const_use()),
            raw_const_assign(3, &q_ty, place(2, &result)),
            assign_to(
                place(4, &aliases_ty),
                json!({"Repeat": {
                    "operand": element,
                    "count": usize_repeat_count("1"),
                    "elem_is_copy": null,
                    "elem_is_sized": null
                }}),
            ),
            assign_to(place(5, &result), const_use()),
            assign_to(index_place(4, &aliases_ty, 5, &result, &q_ty), stored),
            assign_scalar_cast(2, 1, &ptr, &result),
            assign_to(
                place(0, &result),
                copy_use(deref_place(
                    const_index_place(4, &aliases_ty, 0, &q_ty),
                    &result,
                )),
            ),
        ],
    )
}

#[test]
fn dynamic_index_store_of_a_clean_alias_is_not_lowered() {
    assert_sink_escapes(&u64_ty(), &dynamic_store_into_repeat(true, true));
}

#[test]
fn dynamic_index_store_over_a_clean_alias_is_not_lowered() {
    assert_sink_escapes(&u64_ty(), &dynamic_store_into_repeat(false, true));
}

#[test]
fn dynamic_index_store_of_a_constant_repeat_still_frees() {
    assert_sink_frees(&u64_ty(), &dynamic_store_into_repeat(false, false));
}

/// `inner = (q,); outer = (inner,); bits = p as usize; drop(outer)`.
fn nested_alias_in_wrapper_drop(store_address: bool) -> Value {
    let (span, generics, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let bits = u64_ty();
    let q_ty = raw_ptr(&bits, "Const");
    let mut statements = vec![
        assign_to(place(2, &bits), const_use()),
        raw_const_assign(3, &q_ty, place(2, &bits)),
        assign_to(
            place(4, &word),
            tuple_of(vec![json!({"Read": place(3, &q_ty)})]),
        ),
        assign_to(
            place(5, &word),
            tuple_of(vec![json!({"Read": place(4, &word)})]),
        ),
    ];
    if store_address {
        statements.push(assign_scalar_cast(2, 1, &ptr, &bits));
    }
    let mut body = sink_with_extra(
        &word,
        &ptr,
        vec![
            local(2, Some("bits"), &bits),
            local(3, Some("q"), &q_ty),
            local(4, Some("inner"), &word),
            local(5, Some("outer"), &word),
        ],
        statements.clone(),
    );
    body["Unstructured"]["body"] = json!([
        {"statements": statements, "terminator": {"span": span, "kind": {"Drop": {
            "place": place(5, &word),
            "fn_ptr": {"kind": {"Fun": 2}, "generics": generics},
            "target": 1,
            "on_unwind": 2
        }}}},
        {"statements": [assign_to(place(0, &word), const_use())],
            "terminator": {"span": span, "kind": "Return"}},
        {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "UnwindResume"}}
    ]);
    body
}

fn glue_that_publishes_the_nested_field() -> Value {
    let (span, _, _, local) = probe_parts();
    let word = i64_ty();
    let bits = u64_ty();
    let saved = u64_ty();
    let field_ptr = raw_ptr(&bits, "Const");
    let slot = raw_ptr(&word, "Mut");
    let glue_body = json!({"Unstructured": {
        "span": span,
        "locals": {"arg_count": 1, "locals": [
            local(0, None, &word),
            local(1, Some("slot"), &slot)
        ]},
        "body": [{"statements": [
            assign_to(
                global_place(&saved),
                ptr_cast(
                    deref_place(
                        project_field(
                            project_field(deref_place(place(1, &slot), &word), 0, &word),
                            0,
                            &field_ptr,
                        ),
                        &bits,
                    ),
                    &bits,
                    &saved,
                ),
            )
        ], "terminator": {"span": span, "kind": "Return"}}]
    }});
    probe_fun(2, &["probe", "drop_nested"], vec![slot], &word, glue_body)
}

#[test]
fn drop_of_a_nested_field_referent_is_not_lowered() {
    let body = nested_alias_in_wrapper_drop(true);
    let glue = glue_that_publishes_the_nested_field();
    let err = lower_returned_address_sink(&i64_ty(), &[], None, Some(&body), &[glue])
        .expect_err("drop glue that publishes a nested field referent must not lower");
    let msg = err.to_string();
    assert!(msg.contains("spill address would escape"), "{msg}");
}

#[test]
fn drop_of_a_clean_nested_field_referent_still_frees() {
    let body = nested_alias_in_wrapper_drop(false);
    let glue = glue_that_publishes_the_nested_field();
    let graph = lower_returned_address_sink(&i64_ty(), &[], None, Some(&body), &[glue])
        .unwrap_or_else(|err| {
            panic!("dropping a clean nested field referent must still free the spill: {err}")
        });
    assert!(
        ops(&graph).any(|op| matches!(op.kind, OpKind::RawFree { .. })),
        "the spill is freed after the call\n{}",
        op_lines(&graph)
    );
}

fn pair_field_return(field: u64) -> (Value, Value) {
    let (helper_span, _, _, helper_local) = probe_parts();
    let ptr = raw_ptr(&i64_ty(), "Const");
    let bits = u64_ty();
    let helper_body = json!({"Unstructured": {
        "span": helper_span,
        "locals": {"arg_count": 1, "locals": [
            helper_local(0, None, &bits),
            helper_local(1, Some("p"), &ptr),
            helper_local(2, Some("bits"), &bits)
        ]},
        "body": [{"statements": [
            assign_scalar_cast(2, 1, &ptr, &bits),
            assign_to(place(0, &bits), tuple_of(vec![
                json!({"Read": place(2, &bits)}),
                json!({"Const": null})
            ]))
        ], "kind": "Regular", "terminator": {"span": helper_span, "kind": "Return"}}]
    }});
    pair_field_against(field, helper_body)
}

/// Block 1 returns the pair. Block 2 writes it and jumps back, so the
/// first visit of the return has no slots yet.
fn pair_assigned_in_a_later_block() -> Value {
    let (span, _, _, helper_local) = probe_parts();
    let ptr = raw_ptr(&i64_ty(), "Const");
    let bits = u64_ty();
    json!({"Unstructured": {
        "span": span,
        "locals": {"arg_count": 1, "locals": [
            helper_local(0, None, &bits),
            helper_local(1, Some("p"), &ptr),
            helper_local(2, Some("bits"), &bits)
        ]},
        "body": [
            {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": {"Goto": {"target": 2}}}},
            {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}},
            {"statements": [
                assign_scalar_cast(2, 1, &ptr, &bits),
                assign_to(place(0, &bits), tuple_of(vec![
                    json!({"Read": place(2, &bits)}),
                    json!({"Const": null})
                ]))
            ], "terminator": {"span": span, "kind": {"Goto": {"target": 1}}}}
        ]
    }})
}

fn pair_field_against(field: u64, helper_body: Value) -> (Value, Value) {
    let (span, generics, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let bits = u64_ty();
    let mut body = sink_unstructured(&bits, &ptr, vec![]);
    body["Unstructured"]["locals"]["locals"]
        .as_array_mut()
        .expect("locals")
        .push(local(2, Some("pair"), &bits));
    body["Unstructured"]["body"] = json!([
        {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": {"Call": {
            "call": {"func": {"Regular": {"kind": {"Fun": 2}, "generics": generics}},
                "args": [{"Move": place(1, &ptr)}]}, "dest": place(2, &bits),
            "target": 1, "on_unwind": 2
        }}}},
        {"statements": [assign_to(
            place(0, &bits),
            copy_use(field_place(2, &bits, field, &bits)),
        )], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}},
        {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "UnwindResume"}}
    ]);
    let helper = probe_fun(2, &["probe", "pair"], vec![ptr], &bits, helper_body);
    (body, helper)
}

#[test]
fn clean_field_of_a_returned_pair_still_frees() {
    let bits = u64_ty();
    let (body, helper) = pair_field_return(1);
    let graph = lower_returned_address_sink(&bits, &[], None, Some(&body), &[helper])
        .unwrap_or_else(|err| panic!("the clean field of a returned pair must still free: {err}"));
    assert!(
        ops(&graph).any(|op| matches!(op.kind, OpKind::RawFree { .. })),
        "the spill is freed after the call\n{}",
        op_lines(&graph)
    );
}

#[test]
fn address_field_of_a_returned_pair_is_not_lowered() {
    let bits = u64_ty();
    let (body, helper) = pair_field_return(0);
    let err = lower_returned_address_sink(&bits, &[], None, Some(&body), &[helper])
        .expect_err("the address field of a returned pair must not lower");
    let msg = err.to_string();
    assert!(msg.contains("spill address would escape"), "{msg}");
}

#[test]
fn clean_field_after_a_later_pair_still_frees() {
    let bits = u64_ty();
    let (body, helper) = pair_field_against(1, pair_assigned_in_a_later_block());
    let graph = lower_returned_address_sink(&bits, &[], None, Some(&body), &[helper])
        .unwrap_or_else(|err| panic!("a clean field after a later pair must still free: {err}"));
    assert!(
        ops(&graph).any(|op| matches!(op.kind, OpKind::RawFree { .. })),
        "the spill is freed after the call\n{}",
        op_lines(&graph)
    );
}

#[test]
fn address_field_after_a_later_pair_is_not_lowered() {
    let bits = u64_ty();
    let (body, helper) = pair_field_against(0, pair_assigned_in_a_later_block());
    let err = lower_returned_address_sink(&bits, &[], None, Some(&body), &[helper])
        .expect_err("the address field after a later pair must not lower");
    let msg = err.to_string();
    assert!(msg.contains("spill address would escape"), "{msg}");
}

fn returned_pointer_check(op: &str) -> (Value, Value) {
    let ptr = raw_ptr(&i64_ty(), "Const");
    returned_pointer_against(
        op,
        sink_unstructured(
            &ptr,
            &ptr,
            vec![assign_to(place(0, &ptr), copy_use(place(1, &ptr)))],
        ),
    )
}

/// Block 1 returns. Block 2, which block 0 jumps to, writes `_0 = p`
/// and jumps back. The first visit of block 1 has no incoming state.
fn identity_assigned_in_a_later_block() -> Value {
    let (span, _, _, _) = probe_parts();
    let ptr = raw_ptr(&i64_ty(), "Const");
    let mut body = sink_unstructured(&ptr, &ptr, vec![]);
    body["Unstructured"]["body"] = json!([
        {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": {"Goto": {"target": 2}}}},
        {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}},
        {"statements": [assign_to(place(0, &ptr), copy_use(place(1, &ptr)))],
            "terminator": {"span": span, "kind": {"Goto": {"target": 1}}}}
    ]);
    body
}

fn returned_pointer_against(op: &str, helper_body: Value) -> (Value, Value) {
    let (span, generics, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    let mut body = sink_unstructured(&word, &ptr, vec![]);
    body["Unstructured"]["locals"]["locals"]
        .as_array_mut()
        .expect("locals")
        .push(local(2, Some("q"), &ptr));
    body["Unstructured"]["body"] = json!([
        {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": {"Call": {
            "call": {"func": {"Regular": {"kind": {"Fun": 2}, "generics": generics}},
                "args": [{"Move": place(1, &ptr)}]}, "dest": place(2, &ptr),
            "target": 1, "on_unwind": 2
        }}}},
        {"statements": [compare_with_zero(op, 0, &word, 2, &ptr)],
            "terminator": {"span": span, "kind": "Return"}},
        {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "UnwindResume"}}
    ]);
    let helper = probe_fun(
        2,
        &["probe", "identity"],
        vec![ptr.clone()],
        &ptr,
        helper_body,
    );
    (body, helper)
}

#[test]
fn null_check_of_a_returned_pointer_still_frees() {
    let word = i64_ty();
    let (body, helper) = returned_pointer_check("Eq");
    let graph = lower_returned_address_sink(&word, &[], None, Some(&body), &[helper])
        .unwrap_or_else(|err| panic!("a null check of a returned pointer must still free: {err}"));
    assert!(
        ops(&graph).any(|op| matches!(op.kind, OpKind::RawFree { .. })),
        "the spill is freed after the call\n{}",
        op_lines(&graph)
    );
}

#[test]
fn ordering_of_a_returned_pointer_is_not_lowered() {
    let word = i64_ty();
    let (body, helper) = returned_pointer_check("Lt");
    let err = lower_returned_address_sink(&word, &[], None, Some(&body), &[helper])
        .expect_err("an ordering of a returned pointer must not lower");
    let msg = err.to_string();
    assert!(msg.contains("spill address would escape"), "{msg}");
}

#[test]
fn null_check_after_a_later_assignment_still_frees() {
    let word = i64_ty();
    let (body, helper) = returned_pointer_against("Eq", identity_assigned_in_a_later_block());
    let graph = lower_returned_address_sink(&word, &[], None, Some(&body), &[helper])
        .unwrap_or_else(|err| {
            panic!("a null check after a later assignment must still free: {err}")
        });
    assert!(
        ops(&graph).any(|op| matches!(op.kind, OpKind::RawFree { .. })),
        "the spill is freed after the call\n{}",
        op_lines(&graph)
    );
}

#[test]
fn ordering_after_a_later_assignment_is_not_lowered() {
    let word = i64_ty();
    let (body, helper) = returned_pointer_against("Lt", identity_assigned_in_a_later_block());
    let err = lower_returned_address_sink(&word, &[], None, Some(&body), &[helper])
        .expect_err("an ordering after a later assignment must not lower");
    let msg = err.to_string();
    assert!(msg.contains("spill address would escape"), "{msg}");
}

/// Block 0 switches to block 1 (`return p`) and block 2. Block 2
/// clears `p` and jumps forward to block 6; blocks 6, 5, and 4 jump
/// back to block 3 (`return null`). Block 5 becomes reachable only
/// after its turn, and the cleared pointer adds no address facts, so
/// `join_reached` has to keep walking until block 3 is in the summary.
fn pointer_cleared_on_a_backward_chain() -> Value {
    let (span, _, _, _) = probe_parts();
    let ptr = raw_ptr(&i64_ty(), "Const");
    let mut body = sink_unstructured(&ptr, &ptr, vec![]);
    body["Unstructured"]["body"] = json!([
        {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": {
            "Switch": {"discr": {"Const": null}, "targets": {"If": [1, 2]}}
        }}},
        {"statements": [assign_to(place(0, &ptr), copy_use(place(1, &ptr)))],
            "terminator": {"span": span, "kind": "Return"}},
        {"statements": [assign_to(place(1, &ptr), const_use())],
            "terminator": {"span": span, "kind": {"Goto": {"target": 6}}}},
        {"statements": [assign_to(place(0, &ptr), const_use())],
            "terminator": {"span": span, "kind": "Return"}},
        {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": {"Goto": {"target": 3}}}},
        {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": {"Goto": {"target": 4}}}},
        {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": {"Goto": {"target": 5}}}}
    ]);
    body
}

#[test]
fn null_check_after_a_backward_null_return_is_not_lowered() {
    let word = i64_ty();
    let (body, helper) = returned_pointer_against("Eq", pointer_cleared_on_a_backward_chain());
    let err = lower_returned_address_sink(&word, &[], None, Some(&body), &[helper])
        .expect_err("a null check after a backward null return must not lower");
    let msg = err.to_string();
    assert!(msg.contains("spill address would escape"), "{msg}");
}

fn two_returned_comparisons(second: &str) -> Value {
    let (_, _, _, local) = probe_parts();
    let word = i64_ty();
    let ptr = raw_ptr(&word, "Const");
    sink_with_extra(
        &word,
        &ptr,
        vec![local(2, Some("eq"), &word), local(3, Some("other"), &word)],
        vec![
            compare_with_zero("Eq", 2, &word, 1, &ptr),
            compare_with_zero(second, 3, &word, 1, &ptr),
            assign_to(
                place(0, &word),
                tuple_of(vec![
                    json!({"Read": place(2, &word)}),
                    json!({"Read": place(3, &word)}),
                ]),
            ),
        ],
    )
}

#[test]
fn two_null_checks_still_free() {
    assert_sink_frees(&i64_ty(), &two_returned_comparisons("Ne"));
}

#[test]
fn null_check_beside_an_ordering_is_not_lowered() {
    assert_sink_escapes(&i64_ty(), &two_returned_comparisons("Lt"));
}

fn gcref_ty() -> Value {
    adt_ty(0, vec![])
}

fn gcref_decl() -> Value {
    gcref_decl_at(0)
}

fn gcref_decl_at(id: u64) -> Value {
    named_decl(
        id,
        &["majit_ir", "value", "GcRef"],
        json!({"Struct": [field_decl("0", &usize_ty())]}),
    )
}

/// Pointer-niche `Option` so `tyref_is_niche_option_ptr` sees a one-word
/// nullable payload. `size` 8 with no `Branch` tag is that layout.
fn option_niche_decl() -> Value {
    decl_with_layout(
        0,
        &["core", "option", "Option"],
        json!({"Enum": [
            {"name": "None", "fields": []},
            {"name": "Some", "fields": [field_decl("0", &json!({"TypeVar": {"Bound": [0, 0]}}))]}
        ]}),
        json!([{"key": "host", "value": {"size": 8, "align": 8}}]),
    )
}

fn bool_true_use() -> Value {
    json!({"Use": [{"Const": [{"Bool": true}, {"Scalar": "Bool"}]}, "Yes"]})
}

/// `f(tid, size, &mut flag) -> GcRef` with a function-local `flag`.
/// `size` is a `usize` parameter; the callee is bodyless.
fn lower_fresh_cell_gcref(
    extra_address_take: bool,
) -> Result<FunctionGraph, majit_translate::front::mir::LowerError> {
    lower_fresh_cell_into(&gcref_ty(), vec![gcref_decl()], extra_address_take)
}

/// Bodyless `fn(u32, usize, *mut bool) -> ret` with a fresh `&mut bool` local.
fn lower_fresh_cell_into(
    ret: &Value,
    type_decls: Vec<Value>,
    extra_address_take: bool,
) -> Result<FunctionGraph, majit_translate::front::mir::LowerError> {
    lower_fresh_cell_into_sink(
        ret,
        type_decls,
        extra_address_take,
        json!("Opaque"),
        &[],
        &[],
        None,
    )
}

/// `fn(u32, usize, *mut bool, ...extra) -> ret` with a fresh `&mut bool` local.
fn lower_fresh_cell_into_sink(
    ret: &Value,
    type_decls: Vec<Value>,
    extra_address_take: bool,
    sink_body: Value,
    extra_funs: &[Value],
    extra_sink_inputs: &[Value],
    extra_caller_param: Option<&Value>,
) -> Result<FunctionGraph, majit_translate::front::mir::LowerError> {
    let (span, generics, _, local) = probe_parts();
    let tid_ty = u32_ty();
    let size_ty = usize_ty();
    let flag_ty = bool_ty();
    let borrowed = borrow_ty(&flag_ty, "Mut");
    let raw_flag = raw_ptr(&flag_ty, "Mut");
    let ret = ret.clone();
    let flag_local = if extra_caller_param.is_some() {
        4u64
    } else {
        3
    };
    let borrow_local = flag_local + 1;
    let extra_take_local = borrow_local + 1;
    let dest_local = if extra_address_take {
        extra_take_local + 1
    } else {
        extra_take_local
    };
    let arg_count = if extra_caller_param.is_some() {
        3u64
    } else {
        2
    };
    let mut locals = vec![
        local(0, None, &ret),
        local(1, Some("tid"), &tid_ty),
        local(2, Some("size"), &size_ty),
    ];
    if let Some(ty) = extra_caller_param {
        locals.push(local(3, Some("slot"), ty));
    }
    locals.push(local(flag_local, Some("flag"), &flag_ty));
    locals.push(local(borrow_local, None, &borrowed));
    if extra_address_take {
        locals.push(local(extra_take_local, Some("extra"), &raw_flag));
    }
    locals.push(local(dest_local, None, &ret));
    let mut statements = vec![
        assign_to(place(flag_local, &flag_ty), bool_true_use()),
        ref_assign_mut(borrow_local, &borrowed, place(flag_local, &flag_ty)),
    ];
    if extra_address_take {
        statements.push(raw_mut_assign(
            extra_take_local,
            &raw_flag,
            place(flag_local, &flag_ty),
        ));
    }
    let mut call_args = vec![
        json!({"Read": place(1, &tid_ty)}),
        json!({"Read": place(2, &size_ty)}),
        json!({"Move": place(borrow_local, &borrowed)}),
    ];
    if let Some(ty) = extra_caller_param {
        call_args.push(json!({"Read": place(3, ty)}));
    }
    let mut caller_inputs = vec![tid_ty.clone(), size_ty.clone()];
    if let Some(ty) = extra_caller_param {
        caller_inputs.push(ty.clone());
    }
    let caller = probe_fun(
        0,
        &["probe", "place_flag"],
        caller_inputs,
        &ret,
        json!({"Unstructured": {"span": span, "locals": {"arg_count": arg_count, "locals": locals}, "body": [
            {"statements": statements, "kind": "Regular", "terminator": {"span": span, "kind": {"Call": {
                "call": {"func": {"Regular": {"kind": {"Fun": 1}, "generics": generics}},
                    "args": call_args}, "dest": place(dest_local, &ret),
                "target": 1, "on_unwind": 2
            }}}},
            {"statements": [{"span": span, "kind": {"Assign": [
                place(0, &ret),
                {"Use": [{"Read": place(dest_local, &ret)}, "Yes"]}
            ]}}], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}},
            {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "UnwindResume"}}
        ]}}),
    );
    let mut sink_inputs = vec![tid_ty, size_ty, raw_flag];
    sink_inputs.extend(extra_sink_inputs.iter().cloned());
    let sink = probe_fun(1, &["probe", "sink_pair"], sink_inputs, &ret, sink_body);
    let mut fun_decls = vec![caller, sink];
    fun_decls.extend(extra_funs.iter().cloned());
    let file = json!({
        "charon_version": "0.1.201",
        "has_errors": false,
        "translated": {
            "crate_name": "probe",
            "type_decls": type_decls,
            "fun_decls": fun_decls,
            "global_decls": [],
            "trait_decls": [],
            "trait_impls": []
        }
    });
    let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("probe fixture parses");
    lower_function(&llbc, "place_flag")
}

fn fresh_cell_gcref_sink(
    sink_body: Value,
) -> Result<FunctionGraph, majit_translate::front::mir::LowerError> {
    lower_fresh_cell_into_sink(
        &gcref_ty(),
        vec![gcref_decl()],
        false,
        sink_body,
        &[],
        &[],
        None,
    )
}

/// Unstructured `fn(u32, usize, *mut bool, ...extra_args) -> ret`.
fn fresh_cell_sink_body(
    ret: &Value,
    extra_arg_tys: &[Value],
    extra_locals: Vec<Value>,
    statements: Vec<Value>,
) -> Value {
    let (span, _, _, local) = probe_parts();
    let tid_ty = u32_ty();
    let size_ty = usize_ty();
    let raw_flag = raw_ptr(&bool_ty(), "Mut");
    let mut locals = vec![
        local(0, None, ret),
        local(1, Some("tid"), &tid_ty),
        local(2, Some("size"), &size_ty),
        local(3, Some("p"), &raw_flag),
    ];
    for ty in extra_arg_tys {
        let index = locals.len() as u64;
        locals.push(local(index, None, ty));
    }
    locals.extend(extra_locals);
    json!({"Unstructured": {
        "span": span,
        "locals": {"arg_count": 3 + extra_arg_tys.len() as u64, "locals": locals},
        "body": [{"statements": statements, "kind": "Regular", "terminator": {"span": span, "kind": "Return"}}]
    }})
}

#[test]
fn fresh_cell_usize_beside_bool_spill_into_gcref_lowers() {
    let graph = lower_fresh_cell_gcref(false).unwrap_or_else(|err| {
        panic!("a fresh-cell bool spill beside a usize size into GcRef must lower: {err}")
    });
    assert_fresh_cell_bool_spill_lowers(&graph);
}

#[test]
fn fresh_cell_address_taken_elsewhere_lowers() {
    let graph = lower_fresh_cell_gcref(true).unwrap_or_else(|err| {
        panic!("an extra in-scope address of the same cell must lower: {err}")
    });
    assert_fresh_cell_bool_spill_lowers(&graph);
}

fn assert_fresh_cell_bool_spill_lowers(graph: &FunctionGraph) {
    let ptrs = cell_malloc_ptrs(graph);
    assert_eq!(
        ptrs.len(),
        1,
        "one Char-varsize cell for the flag\n{}",
        op_lines(graph)
    );
    assert_eq!(
        malloc_length(graph, &ptrs[0]),
        1,
        "bool cell is one byte\n{}",
        op_lines(graph)
    );
    assert!(
        raw_ops(graph, |kind| matches!(
            kind,
            OpKind::RawMalloc { owner, .. } if owner == "Tuple<i64>"
        ))
        .is_empty(),
        "the flag is not a per-call Tuple spill\n{}",
        op_lines(graph)
    );
    let call = sink_call(graph);
    assert_ne!(
        call_arg(call, 0),
        &ptrs[0],
        "tid stays the caller's value\n{}",
        op_lines(graph)
    );
    assert_ne!(
        call_arg(call, 1),
        &ptrs[0],
        "size stays the caller's usize\n{}",
        op_lines(graph)
    );
    assert_eq!(
        call_arg(call, 2),
        &ptrs[0],
        "the out-parameter receives the cell pointer\n{}",
        op_lines(graph)
    );
    let stores = raw_ops(graph, |kind| matches!(kind, OpKind::RawStore { .. }));
    assert!(
        stores.iter().any(|op| match &op.kind {
            OpKind::RawStore {
                base,
                itemsize: 1,
                is_item_signed: false,
                ..
            } if base == &ptrs[0] => true,
            _ => false,
        }),
        "writes of the flag are raw_store into the cell\n{}",
        op_lines(graph)
    );
    let call_block = call_block_of(graph, call);
    let call_at = call_block
        .operations
        .iter()
        .position(|op| std::ptr::eq(&op.kind, call))
        .expect("call");
    assert!(
        !call_block.operations[call_at..]
            .iter()
            .any(|op| matches!(op.kind, OpKind::RawFree { .. })),
        "the cell is not freed right after the call\n{}",
        op_lines(graph)
    );
    assert!(
        !call_block.operations[call_at..]
            .iter()
            .any(|op| matches!(op.kind, OpKind::RawLoad { .. })),
        "the cell has no copy-out RawLoad after the call\n{}",
        op_lines(graph)
    );
    assert!(
        ops(graph).any(|op| matches!(op.kind, OpKind::RawFree { .. })),
        "the cell is freed at scope exit\n{}",
        op_lines(graph)
    );
}

#[test]
fn fresh_cell_bool_spill_into_option_gcref_lowers() {
    let graph = lower_fresh_cell_into(
        &option_of(&adt_ty(1, vec![])),
        vec![option_niche_decl(), gcref_decl_at(1)],
        false,
    )
    .unwrap_or_else(|err| panic!("a fresh-cell bool spill into Option<GcRef> must lower: {err}"));
    assert_fresh_cell_bool_spill_lowers(&graph);
}

#[test]
fn fresh_cell_bool_spill_into_option_raw_u64_stays_unlowered() {
    let err = lower_fresh_cell_into(
        &option_of(&raw_ptr(&u64_ty(), "Mut")),
        vec![option_niche_decl()],
        false,
    )
    .expect_err("a fresh-cell bool spill into Option<*mut u64> must stay unlowered");
    let msg = err.to_string();
    assert!(msg.contains("spill address would escape"), "{msg}");
}

#[test]
fn fresh_cell_gcref_store_into_global_stays_unlowered() {
    let raw_flag = raw_ptr(&bool_ty(), "Mut");
    let body = fresh_cell_sink_body(
        &gcref_ty(),
        &[],
        vec![],
        vec![assign_to(
            global_place(&raw_flag),
            copy_use(place(3, &raw_flag)),
        )],
    );
    let err = fresh_cell_gcref_sink(body).expect_err(
        "a fresh-cell GcRef sink that stores the spill into a global must stay unlowered",
    );
    let msg = err.to_string();
    assert!(msg.contains("spill address would escape"), "{msg}");
}

#[test]
fn fresh_cell_gcref_store_through_derived_pointer_stays_unlowered() {
    let raw_flag = raw_ptr(&bool_ty(), "Mut");
    let out_ty = raw_ptr(&raw_flag, "Mut");
    let body = fresh_cell_sink_body(
        &gcref_ty(),
        &[out_ty.clone()],
        vec![],
        vec![assign_to(
            deref_place(place(4, &out_ty), &raw_flag),
            copy_use(place(3, &raw_flag)),
        )],
    );
    let err = lower_fresh_cell_into_sink(
        &gcref_ty(),
        vec![gcref_decl()],
        false,
        body,
        &[],
        &[out_ty.clone()],
        Some(&out_ty),
    )
    .expect_err(
        "a fresh-cell GcRef sink that stores the spill through *mut *mut bool must stay unlowered",
    );
    let msg = err.to_string();
    assert!(msg.contains("spill address would escape"), "{msg}");
}

#[test]
fn fresh_cell_gcref_pointee_store_lowers() {
    let raw_flag = raw_ptr(&bool_ty(), "Mut");
    let body = fresh_cell_sink_body(
        &gcref_ty(),
        &[],
        vec![],
        vec![assign_to(
            deref_place(place(3, &raw_flag), &bool_ty()),
            bool_true_use(),
        )],
    );
    let graph = fresh_cell_gcref_sink(body).unwrap_or_else(|err| {
        panic!("a fresh-cell GcRef sink that only writes *p must lower: {err}")
    });
    assert_fresh_cell_bool_spill_lowers(&graph);
}

#[test]
fn fresh_cell_gcref_function_pointer_hook_lowers() {
    let (span, generics, _, local) = probe_parts();
    let tid_ty = u32_ty();
    let size_ty = usize_ty();
    let raw_flag = raw_ptr(&bool_ty(), "Mut");
    let ret = gcref_ty();
    let fp_ty = i64_ty();
    let body = json!({"Unstructured": {
        "span": span,
        "locals": {"arg_count": 3, "locals": [
            local(0, None, &ret),
            local(1, Some("tid"), &tid_ty),
            local(2, Some("size"), &size_ty),
            local(3, Some("p"), &raw_flag),
            local(4, Some("hook"), &fp_ty)
        ]},
        "body": [
            {"statements": [assign_to(place(4, &fp_ty), const_use())],
                "kind": "Regular",
                "terminator": {"span": span, "kind": {"Call": {
                    "call": {"func": {"Regular": {"kind": {"Ptr": {"Read": place(4, &fp_ty)}}, "generics": generics}},
                        "args": [{"Read": place(3, &raw_flag)}]}, "dest": place(0, &ret),
                    "target": 1, "on_unwind": 2
                }}}},
            {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}},
            {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "UnwindResume"}}
        ]
    }});
    let graph = fresh_cell_gcref_sink(body).unwrap_or_else(|err| {
        panic!("a fresh-cell GcRef sink that forwards through a function pointer must lower: {err}")
    });
    assert_fresh_cell_bool_spill_lowers(&graph);
}

fn lower_scoped_bool_cell(
    extra_caller_input: Option<&Value>,
    body: Value,
) -> Result<FunctionGraph, majit_translate::front::mir::LowerError> {
    let (span, _, _, local) = probe_parts();
    let tid_ty = u32_ty();
    let size_ty = usize_ty();
    let flag_ty = bool_ty();
    let borrowed = borrow_ty(&flag_ty, "Mut");
    let raw_flag = raw_ptr(&flag_ty, "Mut");
    let ret = i64_ty();
    let mut caller_inputs = vec![tid_ty.clone(), size_ty.clone()];
    if let Some(ty) = extra_caller_input {
        caller_inputs.push(ty.clone());
    }
    let arg_count = caller_inputs.len() as u64;
    let mut locals = vec![
        local(0, None, &ret),
        local(1, Some("tid"), &tid_ty),
        local(2, Some("size"), &size_ty),
    ];
    if let Some(ty) = extra_caller_input {
        locals.push(local(3, Some("again"), ty));
    }
    let flag_local = if extra_caller_input.is_some() {
        4u64
    } else {
        3
    };
    locals.push(local(flag_local, Some("flag"), &flag_ty));
    locals.push(local(flag_local + 1, None, &borrowed));
    locals.push(local(flag_local + 2, None, &ret));
    let caller = probe_fun(
        0,
        &["probe", "place_flag"],
        caller_inputs,
        &ret,
        json!({"Unstructured": {
            "span": span,
            "locals": {"arg_count": arg_count, "locals": locals},
            "body": body
        }}),
    );
    let sink = probe_fun(
        1,
        &["probe", "sink_pair"],
        vec![tid_ty, size_ty, raw_flag],
        &ret,
        json!("Opaque"),
    );
    let file = json!({
        "charon_version": "0.1.201",
        "has_errors": false,
        "translated": {
            "crate_name": "probe",
            "type_decls": [],
            "fun_decls": [caller, sink],
            "global_decls": [],
            "trait_decls": [],
            "trait_impls": []
        }
    });
    let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("probe fixture parses");
    lower_function(&llbc, "place_flag")
}

#[test]
fn scoped_bool_cell_storage_live_frees_on_early_return() {
    let (span, generics, _, _) = probe_parts();
    let tid_ty = u32_ty();
    let size_ty = usize_ty();
    let flag_ty = bool_ty();
    let borrowed = borrow_ty(&flag_ty, "Mut");
    let ret = i64_ty();
    let graph = lower_scoped_bool_cell(
        None,
        json!([
            {"statements": [
                bare_stmt(json!({"StorageLive": 3})),
                assign_to(place(3, &flag_ty), bool_true_use())
            ], "kind": "Regular", "terminator": {"span": span, "kind": {
                "Switch": {"discr": {"Read": place(3, &flag_ty)}, "targets": {"If": [1, 2]}}
            }}},
            {"statements": [assign_to(place(0, &ret), json!({"Use": [i64_const_operand("0"), "Yes"]}))],
                "kind": "Regular", "terminator": {"span": span, "kind": "Return"}},
            {"statements": [ref_assign_mut(4, &borrowed, place(3, &flag_ty))],
                "kind": "Regular", "terminator": {"span": span, "kind": {"Call": {
                    "call": {"func": {"Regular": {"kind": {"Fun": 1}, "generics": generics}},
                        "args": [
                            {"Read": place(1, &tid_ty)},
                            {"Read": place(2, &size_ty)},
                            {"Move": place(4, &borrowed)}
                        ]}, "dest": place(5, &ret),
                    "target": 3, "on_unwind": 4
                }}}},
            {"statements": [
                bare_stmt(json!({"StorageDead": 3})),
                assign_to(place(0, &ret), copy_use(place(5, &ret)))
            ], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}},
            {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "UnwindResume"}}
        ]),
    )
    .unwrap_or_else(|err| {
        panic!("a StorageLive bool cell passed to an opaque callee must lower: {err}")
    });
    let ptrs = cell_malloc_ptrs(&graph);
    assert_eq!(
        ptrs.len(),
        1,
        "one Char-varsize cell at StorageLive\n{}",
        op_lines(&graph)
    );
    assert_eq!(malloc_length(&graph, &ptrs[0]), 1);
    let call = sink_call(&graph);
    match root_op(&graph, call_arg(call, 2)) {
        Some(OpKind::RawMalloc { owner, .. }) if owner == "Array(Char)" => {}
        other => panic!(
            "the out-parameter receives the cell pointer, got {other:?}\n{}",
            op_lines(&graph)
        ),
    }
    let stores = raw_ops(&graph, |kind| matches!(kind, OpKind::RawStore { .. }));
    assert!(
        stores.iter().any(|op| match &op.kind {
            OpKind::RawStore {
                base, itemsize: 1, ..
            } if base == &ptrs[0] => true,
            _ => false,
        }),
        "writes of the flag are raw_store\n{}",
        op_lines(&graph)
    );
    let loads = raw_ops(&graph, |kind| matches!(kind, OpKind::RawLoad { .. }));
    assert!(
        loads.iter().any(|op| match &op.kind {
            OpKind::RawLoad {
                base, itemsize: 1, ..
            } if base == &ptrs[0] => true,
            _ => false,
        }),
        "reads of the flag are raw_load\n{}",
        op_lines(&graph)
    );
    let call_block = call_block_of(&graph, call);
    let call_at = call_block
        .operations
        .iter()
        .position(|op| std::ptr::eq(&op.kind, call))
        .expect("call");
    assert!(
        !call_block.operations[call_at..]
            .iter()
            .any(|op| matches!(op.kind, OpKind::RawFree { .. })),
        "the cell is not freed right after the call\n{}",
        op_lines(&graph)
    );
    let frees = raw_ops(&graph, |kind| matches!(kind, OpKind::RawFree { .. }));
    assert_eq!(
        frees.len(),
        2,
        "free at StorageDead and at the early return\n{}",
        op_lines(&graph)
    );
}

#[test]
fn scoped_bool_cell_storage_live_in_a_loop_mallocs_per_iteration() {
    let (span, generics, _, _) = probe_parts();
    let tid_ty = u32_ty();
    let size_ty = usize_ty();
    let flag_ty = bool_ty();
    let borrowed = borrow_ty(&flag_ty, "Mut");
    let again = bool_ty();
    let ret = i64_ty();
    let graph = lower_scoped_bool_cell(
        Some(&again),
        json!([
            {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": {"Goto": {"target": 1}}}},
            {"statements": [
                bare_stmt(json!({"StorageLive": 4})),
                assign_to(place(4, &flag_ty), bool_true_use()),
                ref_assign_mut(5, &borrowed, place(4, &flag_ty))
            ], "kind": "Regular", "terminator": {"span": span, "kind": {"Call": {
                "call": {"func": {"Regular": {"kind": {"Fun": 1}, "generics": generics}},
                    "args": [
                        {"Read": place(1, &tid_ty)},
                        {"Read": place(2, &size_ty)},
                        {"Move": place(5, &borrowed)}
                    ]}, "dest": place(6, &ret),
                "target": 2, "on_unwind": 4
            }}}},
            {"statements": [bare_stmt(json!({"StorageDead": 4}))],
                "kind": "Regular", "terminator": {"span": span, "kind": {
                    "Switch": {"discr": {"Read": place(3, &again)}, "targets": {"If": [1, 3]}}
                }}},
            {"statements": [assign_to(place(0, &ret), copy_use(place(6, &ret)))],
                "kind": "Regular", "terminator": {"span": span, "kind": "Return"}},
            {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "UnwindResume"}}
        ]),
    )
    .unwrap_or_else(|err| {
        panic!("a loop StorageLive bool cell passed to an opaque callee must lower: {err}")
    });
    let ptrs = cell_malloc_ptrs(&graph);
    assert_eq!(
        ptrs.len(),
        1,
        "one Char-varsize malloc in the loop body\n{}",
        op_lines(&graph)
    );
    assert_eq!(malloc_length(&graph, &ptrs[0]), 1);
    let malloc_block = graph
        .blocks
        .iter()
        .find(|block| {
            block.operations.iter().any(|op| {
                op.result.as_ref() == Some(&ptrs[0]) && matches!(op.kind, OpKind::RawMalloc { .. })
            })
        })
        .expect("malloc block");
    assert_ne!(
        malloc_block.id,
        graph.startblock,
        "the loop cell is not hoisted to function entry\n{}",
        op_lines(&graph)
    );
    let call = sink_call(&graph);
    assert_eq!(call_arg(call, 2), &ptrs[0]);
    let call_block = call_block_of(&graph, call);
    let call_at = call_block
        .operations
        .iter()
        .position(|op| std::ptr::eq(&op.kind, call))
        .expect("call");
    assert!(
        !call_block.operations[call_at..]
            .iter()
            .any(|op| matches!(op.kind, OpKind::RawFree { .. })),
        "StorageDead, not the call, frees the cell\n{}",
        op_lines(&graph)
    );
    let free_blocks: Vec<_> = graph
        .blocks
        .iter()
        .filter(|block| {
            block
                .operations
                .iter()
                .any(|op| matches!(op.kind, OpKind::RawFree { .. }))
        })
        .collect();
    assert_eq!(
        free_blocks.len(),
        1,
        "one RawFree at the loop StorageDead\n{}",
        op_lines(&graph)
    );
    assert_ne!(
        free_blocks[0].id,
        graph.startblock,
        "the loop free is not at function entry\n{}",
        op_lines(&graph)
    );
}

/// Product MIR of `&mut flag` coerced to `*mut bool`:
/// `_r = &mut flag; _p = &raw mut *_r; call(..., _p)`.
fn lower_fresh_cell_raw_reborrow() -> Result<FunctionGraph, majit_translate::front::mir::LowerError>
{
    let (span, generics, _, local) = probe_parts();
    let tid_ty = u32_ty();
    let size_ty = usize_ty();
    let flag_ty = bool_ty();
    let borrowed = borrow_ty(&flag_ty, "Mut");
    let raw_flag = raw_ptr(&flag_ty, "Mut");
    let ret = gcref_ty();
    let caller = probe_fun(
        0,
        &["probe", "place_flag"],
        vec![tid_ty.clone(), size_ty.clone()],
        &ret,
        json!({"Unstructured": {"span": span, "locals": {"arg_count": 2, "locals": [
            local(0, None, &ret),
            local(1, Some("tid"), &tid_ty),
            local(2, Some("size"), &size_ty),
            local(3, Some("flag"), &flag_ty),
            local(4, None, &borrowed),
            local(5, None, &raw_flag),
            local(6, None, &ret)
        ]}, "body": [
            {"statements": [
                assign_to(place(3, &flag_ty), bool_true_use()),
                ref_assign_mut(4, &borrowed, place(3, &flag_ty)),
                raw_mut_assign(5, &raw_flag, deref_place(place(4, &borrowed), &flag_ty))
            ], "kind": "Regular", "terminator": {"span": span, "kind": {"Call": {
                "call": {"func": {"Regular": {"kind": {"Fun": 1}, "generics": generics}},
                    "args": [
                        {"Read": place(1, &tid_ty)},
                        {"Read": place(2, &size_ty)},
                        {"Move": place(5, &raw_flag)}
                    ]}, "dest": place(6, &ret),
                "target": 1, "on_unwind": 2
            }}}},
            {"statements": [{"span": span, "kind": {"Assign": [
                place(0, &ret),
                {"Use": [{"Read": place(6, &ret)}, "Yes"]}
            ]}}], "kind": "Regular", "terminator": {"span": span, "kind": "Return"}},
            {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "UnwindResume"}}
        ]}}),
    );
    let sink = probe_fun(
        1,
        &["probe", "sink_pair"],
        vec![tid_ty, size_ty, raw_flag],
        &ret,
        json!("Opaque"),
    );
    let file = json!({
        "charon_version": "0.1.201",
        "has_errors": false,
        "translated": {
            "crate_name": "probe",
            "type_decls": [gcref_decl()],
            "fun_decls": [caller, sink],
            "global_decls": [],
            "trait_decls": [],
            "trait_impls": []
        }
    });
    let llbc = Llbc::from_slice(file.to_string().as_bytes()).expect("probe fixture parses");
    lower_function(&llbc, "place_flag")
}

#[test]
fn scoped_bool_cell_raw_reborrow_of_mut_ref_lowers() {
    let graph = lower_fresh_cell_raw_reborrow().unwrap_or_else(|err| {
        panic!("a raw reborrow of `&mut flag` into `*mut bool` must lower: {err}")
    });
    assert_fresh_cell_bool_spill_lowers(&graph);
}

#[test]
fn scoped_bool_cell_address_returned_beyond_scope_stays_unlowered() {
    let (span, generics, _, _) = probe_parts();
    let tid_ty = u32_ty();
    let size_ty = usize_ty();
    let flag_ty = bool_ty();
    let borrowed = borrow_ty(&flag_ty, "Mut");
    let ret = i64_ty();
    let err = lower_scoped_bool_cell(
        None,
        json!([
            {"statements": [
                assign_to(place(3, &flag_ty), bool_true_use()),
                ref_assign_mut(4, &borrowed, place(3, &flag_ty))
            ], "kind": "Regular", "terminator": {"span": span, "kind": {"Call": {
                "call": {"func": {"Regular": {"kind": {"Fun": 1}, "generics": generics}},
                    "args": [
                        {"Read": place(1, &tid_ty)},
                        {"Read": place(2, &size_ty)},
                        {"Move": place(4, &borrowed)}
                    ]}, "dest": place(5, &ret),
                "target": 1, "on_unwind": 2
            }}}},
            {"statements": [assign_to(place(0, &ret), copy_use(place(4, &borrowed)))],
                "kind": "Regular", "terminator": {"span": span, "kind": "Return"}},
            {"statements": [], "kind": "Regular", "terminator": {"span": span, "kind": "UnwindResume"}}
        ]),
    )
    .expect_err("returning the cell address past StorageDead must stay unlowered");
    let msg = err.to_string();
    assert!(msg.contains("spill address would escape"), "{msg}");
}

#[test]
fn idle_drop_of_a_nested_field_referent_still_frees() {
    let word = i64_ty();
    let body = nested_alias_in_wrapper_drop(true);
    let slot = raw_ptr(&word, "Mut");
    let glue = probe_fun(
        2,
        &["probe", "drop_nested"],
        vec![slot.clone()],
        &word,
        idle_body(&word, &[slot]),
    );
    let graph = lower_returned_address_sink(&word, &[], None, Some(&body), &[glue])
        .unwrap_or_else(|err| panic!("idle nested drop glue must still free the spill: {err}"));
    assert!(
        ops(&graph).any(|op| matches!(op.kind, OpKind::RawFree { .. })),
        "the spill is freed after the call\n{}",
        op_lines(&graph)
    );
}

/// `flatten.py` `getkind` of an untyped cell is `'r'`.
fn flatten_kind(var: &majit_translate::flowspace::model::Variable) -> char {
    match FunctionGraph::concretetype_of(var) {
        ConcreteType::Signed => 'i',
        ConcreteType::GcRef => 'r',
        ConcreteType::Float => 'f',
        ConcreteType::Void => 'v',
        ConcreteType::Unknown => 'r',
    }
}

fn call_is_std_alloc_raw(target: &CallTarget) -> bool {
    let CallTarget::FunctionPath { segments, .. } = target else {
        return false;
    };
    let segs: Vec<&str> = segments.iter().map(String::as_str).collect();
    match segs.as_slice() {
        [.., crate_or_std, "alloc", leaf]
            if matches!(*crate_or_std, "std" | "alloc" | "core")
                && matches!(*leaf, "alloc" | "alloc_zeroed") =>
        {
            true
        }
        [.., "alloc_zeroed"] => true,
        _ => false,
    }
}

fn int_add_flatten_key(op: &SpaceOperation) -> Option<String> {
    let OpKind::BinOp {
        op: name, lhs, rhs, ..
    } = &op.kind
    else {
        return None;
    };
    if name != "add" && name != "int_add" {
        return None;
    }
    let result = op.result.as_ref()?;
    Some(format!(
        "int_add/{}{}>{}",
        flatten_kind(lhs),
        flatten_kind(rhs),
        flatten_kind(result)
    ))
}

/// `std::alloc::alloc` is `llmemory.raw_malloc`: the result is Address
/// (`history.py` `getkind` `'int'`). Adding the GcArray header size is
/// `int_add/ii>i`, not `int_add/ri>i`.
#[test]
fn std_alloc_address_plus_signed_constant_flattens_int_add_ii() {
    let llbc = load_llbc(OBJECT_LLBC);
    common::with_shared_lowering(llbc, |context| {
        let graph = lower_fun_decl(
            &context,
            find_exact(&llbc, "pyre_object::object_array::std_alloc_gc_array"),
        )
        .expect("lower std_alloc_gc_array");

        let mut alloc_dests = Vec::new();
        for op in ops(&graph) {
            let OpKind::Call {
                target, result_ty, ..
            } = &op.kind
            else {
                continue;
            };
            if !call_is_std_alloc_raw(target) {
                continue;
            }
            assert_eq!(
                result_ty,
                &ValueType::Int,
                "raw_malloc Address is int-kind, got {result_ty:?} dest={:?} in {}",
                op.result.as_ref().map(FunctionGraph::concretetype_of),
                graph.name
            );
            let dest = op.result.as_ref().expect("std.alloc.alloc dest").clone();
            assert_eq!(
                FunctionGraph::concretetype_of(&dest),
                ConcreteType::Signed,
                "Address from alloc is Signed from birth in {}",
                graph.name
            );
            alloc_dests.push(dest);
        }
        assert!(
            !alloc_dests.is_empty(),
            "std_alloc_gc_array must call std.alloc.alloc / alloc_zeroed"
        );

        let config = GraphTransformConfig::default();
        let mut cc = CallControl::new();
        let rewritten = Transformer::new(&config)
            .with_callcontrol(&mut cc)
            .transform(&graph)
            .graph;
        for dest in &alloc_dests {
            assert_eq!(
                FunctionGraph::concretetype_of(dest),
                ConcreteType::Signed,
                "residual rewrite keeps the Address in the int bank"
            );
        }
        // `authoritative_result_types` overlays ConstInt / ConstUInt as Signed
        // before flatten (`history.py` `getkind` of Signed / Unsigned).
        for block in &rewritten.blocks {
            for op in &block.operations {
                if matches!(&op.kind, OpKind::ConstInt(_) | OpKind::ConstUInt(_))
                    && let Some(result) = op.result.as_ref()
                {
                    FunctionGraph::set_concretetype_of_inline(result, ConcreteType::Signed);
                }
            }
        }
        let add_keys: Vec<String> = ops(&rewritten).filter_map(int_add_flatten_key).collect();
        assert!(
            add_keys.iter().any(|key| key == "int_add/ii>i"),
            "header add of an Address and a Signed constant is int_add/ii>i, got {add_keys:?}"
        );
        assert!(
            add_keys.iter().all(|key| key == "int_add/ii>i"),
            "no mixed-kind int_add; got {add_keys:?}"
        );
    });
}

/// `instance_getclass` reads the typeptr (`jtransform.py`
/// `handle_getfield_typeptr`) and dispatches through the type's
/// `getclass` slot. Map nodes are GC objects (`rclass.py`
/// `getgcflavor`); the assembled jitcode therefore has `guard_class`,
/// not `int_guard_value` of a raw map address. `liveness.py`
/// `compute_liveness` over projected Registers puts the guarded colour
/// in the `-live-` immediately before the guard.
#[test]
fn instance_getclass_live_before_guard_value_includes_guarded_register() {
    let llbc = load_llbc(OBJECT_LLBC);
    common::with_shared_lowering(llbc, |context| {
        let ranks = harvest_immutable_fields_from_llbcs(std::slice::from_ref(llbc));
        let getclass_fd = mapdict_fns(&llbc, "instance_getclass")
            .into_iter()
            .next()
            .expect("instance_getclass is in pyre-object LLBC");
        let helper_fd = mapdict_fns(&llbc, "map_terminator_w_cls")
            .into_iter()
            .next()
            .expect("map_terminator_w_cls is in pyre-object LLBC");
        let getclass = lower_fun_decl(&context, getclass_fd)
            .unwrap_or_else(|err| panic!("lower instance_getclass: {err}"));
        let helper = lower_fun_decl(&context, helper_fd)
            .unwrap_or_else(|err| panic!("lower map_terminator_w_cls: {err}"));

        let path_of = |graph: &FunctionGraph| {
            CallPath::from_segments(
                graph
                    .name
                    .split("::")
                    .map(str::to_string)
                    .collect::<Vec<_>>(),
            )
        };
        let getclass_path = path_of(&getclass);
        let helper_path = path_of(&helper);

        let mut callcontrol = CallControl::new();
        callcontrol.set_struct_fields(context.struct_field_registry());
        callcontrol.immutable_fields_by_struct = ranks;
        // Same install as `interpreter_lowering/fast2locals_codewriter.rs`: the graph was lowered
        // from this LLBC, so `fielddescrof` `getattr`s the harvested field
        // names (`LowerContext::struct_field_registry`).
        callcontrol.set_struct_fields(context.struct_field_registry());
        callcontrol.register_function_graph(getclass_path.clone(), getclass.clone());
        callcontrol.register_function_graph(helper_path, helper);

        let mut codewriter = CodeWriter::new();
        codewriter.debug = false;
        let jitcode = std::sync::Arc::new(JitCode::new("instance_getclass"));
        let cfg = GraphTransformConfig::default();
        codewriter.transform_graph_to_jitcode(
            &getclass,
            &getclass_path,
            &mut callcontrol,
            &cfg,
            &jitcode,
            false,
            0,
        );

        let ssarepr = jitcode
            .body()
            ._ssarepr
            .as_ref()
            .and_then(|repr| repr.as_any().downcast_ref::<SSARepr>())
            .expect("assembled instance_getclass keeps its SSA representation");
        let dump = format_assembler(ssarepr);
        let positions = ssarepr
            .insns_pos
            .as_ref()
            .expect("assemble records insns_pos");
        let guard_idx = ssarepr
            .insns
            .iter()
            .enumerate()
            .find_map(|(i, op)| match op {
                FlatOp::Op(inner) => match &inner.kind {
                    OpKind::GuardValue { .. } | OpKind::GuardClass { .. } => Some(i),
                    _ => None,
                },
                _ => None,
            })
            .unwrap_or_else(|| {
                panic!("instance_getclass emits guard_class or guard_value\n{dump}")
            });
        let body = jitcode.body();
        let lo = guard_idx.saturating_sub(12);
        let hi = (guard_idx + 12).min(ssarepr.insns.len());
        let mut window = String::new();
        for (i, op) in ssarepr.insns[lo..hi].iter().enumerate() {
            let idx = lo + i;
            let pc = positions.get(idx).copied().unwrap_or(usize::MAX);
            window.push_str(&format!("  [{idx}] pc={pc} {op:?}\n"));
        }
        let guard_pc = positions[guard_idx];
        let opnum = body
            .code
            .get(guard_pc)
            .copied()
            .expect("guard opcode is in the assembled stream");
        let (guard_key, guard_regkind) = codewriter
            .assembler
            .insns
            .iter()
            .find_map(|(key, &n)| {
                if n != opnum {
                    return None;
                }
                let kind = if key.starts_with("int_guard_value") {
                    RegKind::Int
                } else if key.starts_with("ref_guard_value") || key.starts_with("guard_class") {
                    RegKind::Ref
                } else if key.starts_with("float_guard_value") {
                    RegKind::Float
                } else {
                    return None;
                };
                Some((key.as_str(), kind))
            })
            .unwrap_or_else(|| {
                panic!("wired opcode for guard opnum {opnum}\nwindow:\n{window}\n{dump}")
            });
        assert_eq!(
            body.code.get(guard_pc).copied(),
            Some(opnum),
            "insns_pos[{guard_idx}] must be {guard_key}\nwindow:\n{window}\n{dump}"
        );
        let guarded = Register::new(
            guard_regkind,
            *body
                .code
                .get(guard_pc + 1)
                .expect("the guard carries the guarded register") as usize,
        );
        let mut live_before = None;
        for op in ssarepr.insns[..guard_idx].iter().rev() {
            match op {
                FlatOp::Live { live_values } => {
                    live_before = Some(live_values.as_slice());
                    break;
                }
                FlatOp::EndOfBlock | FlatOp::Label(_) => {}
                _ => break,
            }
        }
        let live = live_before
            .unwrap_or_else(|| panic!("-live- before {guard_key}\nwindow:\n{window}\n{dump}"));
        assert!(
            live.contains(&guarded),
            "liveness.py adds the guarded ref; {} missing from {live:?}\nwindow:\n{window}\n{dump}",
            guarded.repr()
        );
    });
}
