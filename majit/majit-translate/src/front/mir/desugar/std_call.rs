//! Hand lowering of std/core/pyre callees (`emit_w_str_utf8_read` … `nonnull_new_identity_alias`).

use super::*;

/// Name paths `is_source_write_barrier_call` erases. Jitcode is produced
/// before the GC transform, so these calls do not survive: the backend
/// rewrite inserts `COND_CALL_GC_WB` in front of the following
/// `setfield_gc`.
///
/// `type_write_barrier` and `list_write_barrier` match the leaf.
/// The store-side barriers match their full host path
/// (`pyre_object::gc_hook::gc_store_write_barrier`, its `_if_owned`
/// form, and `gc_store_write_barrier_or_prebuilt`), not the leaf, so a
/// same-named function elsewhere keeps its call.
fn is_source_write_barrier_name_path(path: &str) -> bool {
    let leaf = path.rsplit("::").next().unwrap_or(path);
    let leaf = leaf.strip_prefix("__majit_call_target_").unwrap_or(leaf);
    matches!(leaf, "type_write_barrier" | "list_write_barrier")
        || is_host_name_path(path, "pyre_object::gc_hook::gc_store_write_barrier")
        || is_host_name_path(
            path,
            "pyre_object::gc_hook::gc_store_write_barrier_if_owned",
        )
        || is_host_name_path(
            path,
            "pyre_object::gc_hook::gc_store_write_barrier_or_prebuilt",
        )
}

/// Match `path` to a full host spelling. Strip a leading
/// `__majit_call_target_`; otherwise split at the last `::`, strip that
/// prefix from the leaf, and compare `head::leaf` to `host`.
fn is_host_name_path(path: &str, host: &str) -> bool {
    let path = path.strip_prefix("__majit_call_target_").unwrap_or(path);
    if path == host {
        return true;
    }
    if let Some((head, leaf)) = path.rsplit_once("::") {
        let leaf = leaf.strip_prefix("__majit_call_target_").unwrap_or(leaf);
        return format!("{head}::{leaf}") == host;
    }
    false
}

/// `majit_gc::gc_write_barrier_from_array` is the host spelling of
/// `incminimark.py` `write_barrier_from_array`. `rgc.py` `copy_struct_item`
/// has no source call; `framework.py` `transform_generic_set` inserts it
/// on `setinteriorfield`. The interpreter copies that call into the
/// Rust body; looking inside must drop it so the backend rewrite puts
/// `COND_CALL_GC_WB_ARRAY` on the interior store.
///
/// Match the full host path `NONCOLLECTING_GC_OPS` lists
/// (`framework.rs` `NONCOLLECTING_GC_OPS`), not the leaf: a leaf match
/// would also drop `try_gc_write_barrier_from_array`, which stays
/// residual (`jtransform.rs` `is_gc_write_barrier_path`).
fn is_gc_write_barrier_from_array_name_path(path: &str) -> bool {
    is_host_name_path(path, "majit_gc::gc_write_barrier_from_array")
}

/// `BuildHasherDefault<H>` / a `type T = BuildHasherDefault<H>` alias.
fn tyref_is_build_hasher_default(ty: &TyRef, llbc: &Llbc) -> bool {
    let Some(node) = tyref_node(ty, llbc)
        .and_then(|n| strip_ty_wrappers(n, llbc))
        .and_then(|n| type_node_peel_aliases(n, llbc))
    else {
        return false;
    };
    let path = adt_node_def_id(node)
        .and_then(|id| llbc.type_by_id(id))
        .map(|td| td.item_meta.name_path())
        .or_else(|| {
            node.get("Adt")
                .and_then(|adt| adt.get("id"))
                .and_then(|id| id.get("Path"))
                .and_then(serde_json::Value::as_str)
                .map(str::to_string)
        });
    path.is_some_and(|path| {
        let leaf = path
            .split('<')
            .next()
            .unwrap_or(path.as_str())
            .rsplit("::")
            .next()
            .unwrap_or(path.as_str());
        leaf == "BuildHasherDefault"
    })
}

/// ADT def id of `ty`, peeling a `TraitType` associated-type projection
/// (`<S as BuildHasher>::Hasher` → `IntKeyHasher`).
fn tyref_adt_id_after_assoc(ty: &TyRef, llbc: &Llbc) -> Option<u64> {
    let node = tyref_node(ty, llbc)?;
    let peeled = strip_ty_wrappers(node, llbc).and_then(|n| type_node_peel_aliases(n, llbc))?;
    if let Some(id) = adt_node_def_id(peeled) {
        return Some(id);
    }
    let resolved = trait_assoc_projection_target(peeled, llbc)?;
    let resolved_node = tyref_node(&resolved, llbc)?;
    let peeled =
        strip_ty_wrappers(resolved_node, llbc).and_then(|n| type_node_peel_aliases(n, llbc))?;
    adt_node_def_id(peeled)
}

/// Concrete type a `TraitType` projection names, or `None` when `ty` is
/// already an ADT / scalar (the caller keeps `ty`).
fn tyref_resolve_assoc(ty: &TyRef, llbc: &Llbc) -> Option<TyRef> {
    let node = tyref_node(ty, llbc)?;
    let peeled = strip_ty_wrappers(node, llbc).and_then(|n| type_node_peel_aliases(n, llbc))?;
    if adt_node_def_id(peeled).is_some() {
        return None;
    }
    trait_assoc_projection_target(peeled, llbc)
}

/// `H` of `Hash::hash` / `Hasher::finish` is IntegerRepr (`rint.py`
/// `ll_hash_int`) when the hasher ADT is a one-integer tuple struct.
/// The ADT is resolved the same way [`tyref_adt_id_after_assoc`] names
/// the `Hasher` impl: peel refs, then `<S as BuildHasher>::Hasher`.
fn hasher_is_integer_repr(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_adt_id_after_assoc(ty, llbc)
        .and_then(|id| llbc.type_by_id(id))
        .is_some_and(|td| type_decl_is_by_value_integer_newtype(td, llbc))
}

/// Type-argument JSON for IntegerRepr `H` (`Hash::hash<H>`).
fn integer_repr_hasher_type_arg(ty: &TyRef, llbc: &Llbc) -> Option<serde_json::Value> {
    let id = tyref_adt_id_after_assoc(ty, llbc)?;
    Some(serde_json::json!({
        "Adt": {
            "id": id,
            "generics": {
                "regions": [],
                "types": [],
                "const_generics": [],
                "trait_refs": []
            }
        }
    }))
}

/// The `hash` a borrowed key runs: `impl<T: Hash> Hash for &T` forwards to
/// `T::hash`, and its one clause is the `T: Hash` that names that impl.
/// `None` when the call's own impl is not that one of core.
///
/// A reference to a key is the key's word here, so the arguments stay as
/// they are; `integer_hasher_write_leaf` peels an integer key the same way.
fn referent_hash_method(payload: &serde_json::Value, llbc: &Llbc) -> Option<u64> {
    let method_idx = payload.get(1)?.clone();
    let mut payload = payload.clone();
    let mut borrowed = false;
    loop {
        let impl_id = crate::front::clause_spec::resolved_trait_impl_id(&payload, llbc)?;
        let (fn_id, generics) = crate::front::clause_spec::trait_impl_method(&payload, None, llbc)?;
        let self_ty = llbc
            .trait_impls_raw()
            .get(impl_id as usize)?
            .pointer("/impl_trait/generics/types/0")?;
        if strip_ty_indirections(self_ty, llbc)?.get("Ref").is_none() {
            return borrowed.then_some(fn_id);
        }
        // A `Hash` impl for a reference to a type of another crate is its own
        // `keyhash`.
        let method = llbc.fn_by_id(fn_id)?;
        if !method.item_meta.name_path_str().starts_with("core::") {
            return None;
        }
        let [referent] = generics.get("trait_refs")?.as_array()?.as_slice() else {
            return None;
        };
        payload = serde_json::json!([referent, method_idx]);
        borrowed = true;
    }
}

/// Hasher method `core::hash` uses for an integer `Hash::hash` (`write_i64` …).
fn integer_hasher_write_leaf(ty: &TyRef, llbc: &Llbc) -> Option<&'static str> {
    let node = tyref_node(ty, llbc)?;
    let peeled = strip_ty_wrappers(node, llbc)?;
    let integer = peeled
        .as_object()?
        .get("Scalar")?
        .as_object()?
        .get("Integer")?
        .as_object()?;
    if let Some(width) = integer.get("Signed").and_then(serde_json::Value::as_str) {
        return Some(match width {
            "I8" => "write_i8",
            "I16" => "write_i16",
            "I32" => "write_i32",
            "I64" => "write_i64",
            "I128" => "write_i128",
            "Isize" => "write_isize",
            _ => return None,
        });
    }
    if let Some(width) = integer.get("Unsigned").and_then(serde_json::Value::as_str) {
        return Some(match width {
            "U8" => "write_u8",
            "U16" => "write_u16",
            "U32" => "write_u32",
            "U64" => "write_u64",
            "U128" => "write_u128",
            "Usize" => "write_usize",
            _ => return None,
        });
    }
    None
}

/// `Hash::hash` of a string-family key with no specializable body is
/// `Hasher::write` of those bytes then `write_u8(0xff)` (`str` / `Wtf8`).
/// IntegerRepr `&mut H` is in-out of that word: those hasher methods run.
fn integer_repr_hash_writes_str_bytes(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_strips_to_str(ty, llbc) || tyref_is_string_value(ty, llbc)
}

fn graph_var_with_id(graph: &crate::model::FunctionGraph, id: u64) -> Option<Variable> {
    for block in &graph.blocks {
        for op in &block.operations {
            if let Some(result) = &op.result {
                if result.id() == id {
                    return Some(result.clone());
                }
            }
        }
        if let Some(arg) = block.inputargs.iter().find(|arg| arg.id() == id) {
            return Some(arg.clone());
        }
    }
    None
}

fn format_memo_operand(op: &Operand) -> String {
    match op {
        Operand::Copy(place) => format!("Copy({})", format_memo_place(&place.kind)),
        Operand::Move(place) => format!("Move({})", format_memo_place(&place.kind)),
        Operand::Const(value) => format!("Const({value})"),
    }
}

fn format_memo_place(kind: &PlaceKind) -> String {
    match kind {
        PlaceKind::Local(i) => format!("Local({i})"),
        PlaceKind::Global { id, .. } => format!("Global({id})"),
        PlaceKind::Projection(place, _) => {
            format!("Projection({})", format_memo_place(&place.kind))
        }
        PlaceKind::Unknown => "Unknown".to_string(),
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum MemoKey {
    Str(String),
    Int(i128),
    Bool(bool),
}

fn format_memo_args(keys: &[MemoKey]) -> String {
    keys.iter()
        .map(|key| match key {
            MemoKey::Str(s) => format!("{s:?}"),
            MemoKey::Int(n) => n.to_string(),
            MemoKey::Bool(b) => b.to_string(),
        })
        .collect::<Vec<_>>()
        .join(", ")
}

fn memo_key_from_const_lit(lit: ConstLit) -> Option<MemoKey> {
    match lit {
        ConstLit::Str(s) => Some(MemoKey::Str(s)),
        ConstLit::Int(n) => Some(MemoKey::Int(i128::from(n))),
        ConstLit::UInt(n) => Some(MemoKey::Int(i128::from(n))),
        ConstLit::Bool(b) => Some(MemoKey::Bool(b)),
        _ => None,
    }
}

/// Signed and unsigned integer scalars of every width, converted to
/// `i128` exactly. A `u128` above `i128::MAX` has no exact `MemoArg::Int`.
fn memo_key_from_integer_scalar(kind: &str, text: &str) -> Option<MemoKey> {
    match kind {
        "Signed" | "Isize" => text.parse::<i128>().ok().map(MemoKey::Int),
        "Unsigned" | "Usize" => text
            .parse::<u128>()
            .ok()
            .and_then(|n| i128::try_from(n).ok())
            .map(MemoKey::Int),
        _ => None,
    }
}

fn memo_key_from_const_value(
    llbc: &majit_charon_reader::Llbc,
    value: &serde_json::Value,
) -> Option<MemoKey> {
    if let Some(literal) = llbc.const_expr_literal(value)
        && let Some(scalar) = literal.get("Scalar").and_then(serde_json::Value::as_object)
        && let Some((kind, payload)) = scalar.into_iter().next()
        && let Some(pair) = payload.as_array()
        && let Some(text) = pair.get(1).and_then(serde_json::Value::as_str)
        && let Some(key) = memo_key_from_integer_scalar(kind.as_str(), text)
    {
        return Some(key);
    }
    decode_const_lit(llbc, value).and_then(memo_key_from_const_lit)
}

fn memo_arg_matches(arg: &crate::MemoArg<'_>, want: &MemoKey) -> bool {
    match (arg, want) {
        (crate::MemoArg::Str(s), MemoKey::Str(w)) => *s == w.as_str(),
        (crate::MemoArg::Int(n), MemoKey::Int(w)) => *n == *w,
        (crate::MemoArg::Bool(b), MemoKey::Bool(w)) => *b == *w,
        _ => false,
    }
}

/// Fresh empty array aggregate: a 0-arg `SyntheticTransparentCtor`.
/// A fresh `[]` value has no address a program may rely on (it is folded
/// to the prebuilt zero-length GC array); any reference, constant or not,
/// keeps its address through `cast_ptr_to_int`
/// (`jtransform.py rewrite_op_cast_ptr_to_int`).
fn opkind_is_empty_array_aggregate(kind: &OpKind) -> bool {
    matches!(
        kind,
        OpKind::Call {
            target: CallTarget::SyntheticTransparentCtor { .. },
            args,
            ..
        } if args.is_empty()
    )
}

/// Static class of a local an atomic `load` / `store` arm cares about
/// (`rptr.py InteriorPtrRepr`). Indexed by MIR local.
#[derive(Clone, Debug)]
pub(in crate::front::mir) enum AtomicClass {
    Unknown,
    Interior(Shape),
    Plain,
    Invalid,
}

/// Parent pointer plus the static field / index path
/// (`rptr.py InteriorPtrRepr`; `rptr.py rtype_getitem` stores `ptr` and
/// `index`; `rptr.py rtype_getattr` copies them and appends).
#[derive(Clone, Debug)]
pub(in crate::front::mir) struct Shape {
    pub root: ShapeRoot,
    pub path: Vec<ShapeElem>,
}

/// Root of an interior pointer (`rptr.py InteriorPtrRepr`).
#[derive(Clone, Debug)]
pub(in crate::front::mir) enum ShapeRoot {
    /// `Deref` of a parent local; `ty` is that local's declared type.
    Deref {
        ty: TyRef,
    },
    PinnedStatic {
        id: u64,
    },
    /// A whole local with no `Deref` above it. MIR borrowck keeps it
    /// unassigned while borrowed.
    PinnedLocal {
        local: usize,
    },
}

/// One static projection of an interior path. A dynamic index is a
/// position, not an operand local (`rptr.py rtype_getitem`).
#[derive(Clone, Debug, PartialEq)]
pub(in crate::front::mir) enum ShapeElem {
    Field(Value),
    ConstIndex(Value),
    DynIndex,
}

/// What the definitions reaching an atomic receiver bottom out in, through
/// copies, pure reborrows and `Atomic*::from_ptr`.
#[derive(Default)]
pub(in crate::front::mir) struct AtomicReceiverSources {
    /// A `Ref` / `RawPtr` of a place that is not a pure reborrow.
    pub borrow: bool,
    /// A non-`from_ptr` call result reached through copies / moves only,
    /// with no `from_ptr` on the path, back to a `Ref` pure reborrow
    /// `&(*c)` whose source chain (copies only) reaches that call. A
    /// lowered callee returning `&Atomic*` returns the field value it
    /// designates, so the reborrow aliases that value.
    pub call_value: bool,
    /// Anything else the walk stops at: a parameter, a `RawPtr` reborrow
    /// `&raw (*c)`, a `from_ptr` on the path, a call result reached
    /// without a `Ref` reborrow, a cast, ... — an address.
    pub address: bool,
}

/// `Option::take` is `mem::replace(self, None)`; [`Lowering::try_lower_mem_exchange`] inlines it as `old = place; place = None`.
pub(in crate::front::mir) fn is_option_take_path(name: &str) -> bool {
    matches!(
        name,
        "core::option::<Impl>::take" | "std::option::<Impl>::take"
    )
}

/// `core::mem::replace` / `swap` / `take` (and the `std::mem` re-exports),
/// and inherent `Option::take` (`core::option::<Impl>::take` /
/// `std::option::<Impl>::take`).
/// [`Lowering::try_lower_mem_exchange`] inlines these as `old = place; place = new`
/// (`Option::take` stores `None`).
pub(in crate::front::mir) fn is_inlined_mem_exchange_path(name: &str) -> bool {
    ((name.starts_with("core::mem::") || name.starts_with("std::mem::"))
        && matches!(name.rsplit("::").next(), Some("replace" | "swap" | "take")))
        || is_option_take_path(name)
}

/// Matched in full. `std::array::from_fn` is this `core::` item in LLBC.
const ARRAY_FROM_FN_PATH: &str = "core::array::from_fn";

/// Inherent `char::from_u32_unchecked` in extracted LLBC. Matched in
/// full: `specialcase.py` `register_flow_sc` keys special cases by
/// callable identity. `rint.py` `rtype_unichr` lowers it to
/// `cast_int_to_unichar`.
const CHAR_FROM_U32_UNCHECKED_PATH: &str = "core::char::methods::<Impl>::from_u32_unchecked";

/// [`CHAR_FROM_U32_UNCHECKED_PATH`], compared to `name_path_str()`.
pub(in crate::front::mir) fn is_char_from_u32_unchecked(name: &str) -> bool {
    name == CHAR_FROM_U32_UNCHECKED_PATH
}

/// `<[S] as Join<&str>>::join(&slice, sep)` in extracted LLBC. Matched
/// in full like [`ARRAY_FROM_FN_PATH`]. `Join::join` for slices is the
/// `alloc::slice` impl. `unaryop.py` `method_join` and `rstr.py`
/// `AbstractStringRepr.rtype_method_join` are `sep.join(items)`
/// (`LLHelpers.ll_join`).
const SLICE_JOIN_PATH: &str = "alloc::slice::<Impl>::join";

/// [`SLICE_JOIN_PATH`], compared to `name_path_str()`.
fn is_slice_join_path(path: &str) -> bool {
    path == SLICE_JOIN_PATH
}

fn json_tyref_is_string_family(node: &serde_json::Value, llbc: &Llbc) -> bool {
    tyref_is_string_family(&TyRef::Other(node.clone().into()), llbc)
}

/// Item type of a string-family `join` receiver: `&[S]`, `Box<[S]>`,
/// `Vec<S>`, or a borrow of those, after peeling references
/// (`tyref_is_string_family`).
fn tyref_join_items_are_string_family(ty: &TyRef, llbc: &Llbc) -> bool {
    if let Some(elem) = tyref_slice_elem(ty, llbc) {
        return json_tyref_is_string_family(elem, llbc);
    }
    let Some(node) = tyref_node(ty, llbc).and_then(|n| strip_ty_wrappers(n, llbc)) else {
        return false;
    };
    if node.get("Adt").and_then(type_decl_ref_builtin) == Some("Slice") {
        return adt_node_type_subst(node, llbc)
            .first()
            .is_some_and(|elem| json_tyref_is_string_family(elem, llbc));
    }
    tyref_is_vec_value(ty, llbc)
        && adt_node_type_subst(node, llbc)
            .first()
            .is_some_and(|elem| json_tyref_is_string_family(elem, llbc))
}

/// `from_fn::<T, N, F>(f)` as `[f(0), …, f(N-1)]` when `N` is concrete and
/// `F`'s `FnMut::call_mut` (or the closure body when `F` is `Fn` / `FnMut`)
/// is a local unstructured body. `from_fn` requires `F: FnMut`; a
/// `call_once` body is not reused. `from_fn` owns `f` and drops it on
/// return; a plan exists only for a closure type that is trivially
/// dropless (the predicate a `TermKind::Drop` of such a local uses to
/// emit nothing), so that drop emits nothing.
pub(in crate::front::mir) struct ArrayFromFnPlan {
    n: u64,
    call_fn_id: u64,
    args_ty: TyRef,
    idx_ty: TyRef,
    elem_ty: TyRef,
}

/// `Some` when `core::array::from_fn` can be the array literal of `N`
/// calls of `F`. Independent of lowering so `residual_escape` does not
/// flag a call this desugar handles.
pub(in crate::front::mir) fn array_from_fn_plan(
    call: &CallPayload,
    llbc: &Llbc,
) -> Option<ArrayFromFnPlan> {
    let CallFunc::Regular(reg) = &call.func else {
        return None;
    };
    if regular_call_name_path(reg, llbc).as_deref() != Some(ARRAY_FROM_FN_PATH) {
        return None;
    }
    if call.args.len() != 1 {
        return None;
    }
    let td = closure_env_of_operand(&call.args[0], llbc)?;
    if !super::enum_site::type_decl_is_trivially_dropless(td, llbc, 0) {
        return None;
    }
    let call_fn_id = closure_call_fn_id(td, llbc)?;
    let fd = llbc.fn_by_id(call_fn_id)?;
    let dest_parts = dest_array_elem_and_len(&call.dest.ty, llbc);
    let n = dest_parts
        .as_ref()
        .map(|(_, n)| *n)
        .or_else(|| n_from_const_generics(&reg.generics, llbc))?;
    let elem_ty = match dest_parts {
        Some((elem, _)) => elem,
        None => {
            t_from_call_generics(&reg.generics).unwrap_or_else(|| clone_tyref(&fd.signature.output))
        }
    };
    let args_ty = fd.signature.inputs.get(1).map(clone_tyref)?;
    let idx_ty = tyref_tuple_element(&args_ty, 0, llbc)?;
    Some(ArrayFromFnPlan {
        n,
        call_fn_id,
        args_ty,
        idx_ty,
        elem_ty,
    })
}

fn dest_array_elem_and_len(ty: &TyRef, llbc: &Llbc) -> Option<(TyRef, u64)> {
    let node = tyref_node(ty, llbc).and_then(|node| strip_ty_indirections(node, llbc))?;
    let arr = node.get("Array")?.as_array()?;
    let elem = serde_json::from_value(arr.first()?.clone()).ok()?;
    let n = charon_array_len_to_string(arr.get(1)?, llbc).parse().ok()?;
    Some((elem, n))
}

fn n_from_const_generics(generics: &serde_json::Value, llbc: &Llbc) -> Option<u64> {
    generics
        .get("const_generics")?
        .as_array()?
        .iter()
        .find_map(|value| charon_array_len_to_string(value, llbc).parse().ok())
}

fn t_from_call_generics(generics: &serde_json::Value) -> Option<TyRef> {
    serde_json::from_value(generics.get("types")?.as_array()?.first()?.clone()).ok()
}

fn closure_env_of_operand<'a>(op: &Operand, llbc: &'a Llbc) -> Option<&'a TypeDecl> {
    let ty = operand_tyref(op)?;
    let node = tyref_node(ty, llbc).and_then(|node| strip_ty_wrappers(node, llbc))?;
    let td = llbc.type_by_id(adt_node_def_id(node)?)?;
    type_decl_is_closure_env(td).then_some(td)
}

fn operand_ty_is_fnptr(op: &Operand, llbc: &Llbc) -> bool {
    operand_tyref(op)
        .cloned()
        .or_else(|| const_operand_tyref(op, llbc))
        .is_some_and(|ty| tyref_is_fnptr(&ty, llbc))
}

fn fnptr_operand_arity(op: &Operand, llbc: &Llbc) -> Option<usize> {
    let ty = operand_tyref(op)
        .cloned()
        .or_else(|| const_operand_tyref(op, llbc))?;
    let owned = crate::front::result_exc::tyref_option_payload(&ty, llbc);
    let ty = owned.as_ref().unwrap_or(&ty);
    let node = tyref_node(ty, llbc)?;
    let peeled = type_node_peel_aliases(node, llbc)?;
    let fnptr = peeled.as_object()?.get("FnPtr")?;
    let sig = fnptr.get("skip_binder").unwrap_or(fnptr).as_object()?;
    Some(
        sig.get("inputs")
            .and_then(serde_json::Value::as_array)?
            .len(),
    )
}

fn closure_call_fn_id(td: &TypeDecl, llbc: &Llbc) -> Option<u64> {
    let TypeDeclSrc::Closure(info) = &td.src else {
        return None;
    };
    if let Some(fn_id) = info
        .fn_mut_impl_id
        .and_then(|impl_id| crate::front::clause_spec::impl_method_fn_id(llbc, impl_id, 0))
        && llbc
            .fn_by_id(fn_id)
            .is_some_and(FunDecl::has_unstructured_body)
    {
        return Some(fn_id);
    }
    let kind = info.kind.as_deref()?;
    if !matches!(kind, "Fn" | "FnMut") {
        return None;
    }
    let body_id = info.closure_body_id?;
    llbc.fn_by_id(body_id)
        .filter(|fd| fd.has_unstructured_body())
        .map(|fd| fd.def_id)
}

/// The type of the one item a closure (`|x| ..`) or a function item takes.
pub(in crate::front::mir) fn callable_item_tyref(f_ty: &TyRef, llbc: &Llbc) -> Option<TyRef> {
    let node = tyref_node(f_ty, llbc).and_then(|node| strip_ty_wrappers(node, llbc))?;
    if let Some(id) = type_node_fn_def_fun_id(node, llbc) {
        let [item] = llbc.fn_by_id(id)?.signature.inputs.as_slice() else {
            return None;
        };
        return Some(clone_tyref(item));
    }
    let td = llbc.type_by_id(adt_node_def_id(node)?)?;
    let [_, args] = llbc
        .fn_by_id(closure_call_fn_id(td, llbc)?)?
        .signature
        .inputs
        .as_slice()
    else {
        return None;
    };
    // `call_mut` takes the arguments as a tuple, the closure body takes
    // them one by one.
    Some(tyref_tuple_element(args, 0, llbc).unwrap_or_else(|| clone_tyref(args)))
}

/// Generated `bitflags!` `bits()` accessor: inherent or `Flags` trait
/// method of `src_ty`, matched by FunDecl identity.
fn fun_decl_is_generated_bitflags_bits_accessor(fd: &FunDecl, llbc: &Llbc, src_ty: &TyRef) -> bool {
    let Some(src_path) = adt_path_of_tyref(src_ty, llbc) else {
        return false;
    };
    if let Some((owner, leaf)) = impl_method_owner_for_fundecl(llbc, fd) {
        if leaf != "bits" {
            return false;
        }
        // A local trait method named `bits` on the same type is not the
        // generated accessor. Non-local `bitflags::Flags` leaves
        // `trait_impl_trait_path_for_fundecl` empty.
        if trait_impl_trait_path_for_fundecl(llbc, fd).is_some() {
            return false;
        }
        return bitflags_bits_owner_matches_src(&owner, &src_path);
    }
    generated_ident_type_bits_path(fd, &src_path)
}

fn bitflags_bits_owner_matches_src(owner: &str, src_path: &str) -> bool {
    if owner == src_path {
        return true;
    }
    let owner_stripped = strip_crate_prefix(owner);
    let src_stripped = strip_crate_prefix(src_path);
    owner == src_stripped.as_str()
        || owner_stripped.as_str() == src_path
        || owner_stripped == src_stripped
}

fn generated_ident_type_bits_path(fd: &FunDecl, src_path: &str) -> bool {
    let path = fd.item_meta.name_path();
    let Some(without_bits) = path.strip_suffix("::bits") else {
        return false;
    };
    bitflags_bits_owner_matches_src(without_bits, src_path)
}

/// Declared type of field `name` on `td`, with `instantiated`'s type
/// arguments applied (`substitute_spill_typevars`, the same substitution
/// `collect_by_value_struct_leaves` uses before it decides a field is a
/// leaf). The leaf already carries this name; the scan is the decl's
/// own field list.
fn struct_decl_field_ty(
    td: &TypeDecl,
    instantiated: &TyRef,
    name: &str,
    llbc: &Llbc,
) -> Option<TyRef> {
    let TypeDeclKind::Struct(fields) = &td.kind else {
        return None;
    };
    let owner_node = tyref_node(instantiated, llbc).and_then(|n| strip_ty_wrappers(n, llbc));
    for (i, field) in fields.iter().enumerate() {
        let field_name = field
            .name
            .clone()
            .unwrap_or_else(|| majit_charon_reader::ullbc::positional_field_name(i));
        if field_name != name {
            continue;
        }
        return Some(
            owner_node
                .and_then(|owner| substitute_spill_typevars(&field.ty, owner, llbc))
                .unwrap_or_else(|| clone_tyref(&field.ty)),
        );
    }
    None
}

/// Last segment of a leaf's own field, for [`decl_leaf_field_ty`]
/// (`rdict.py` `recast_key` / `recast_value`). The `getinteriorfield`
/// name is [`interior_access_field_name`], not this segment.
fn bare_field_name(name: &str) -> &str {
    name.rsplit('.').next().unwrap_or(name)
}

/// Leaf path relative to the struct being copied (`nest_inline_leaf`).
/// `super_path` already ends in `.` when a hop was peeled.
fn inline_leaf_path(leaf: &crate::model::InlineLeaf) -> String {
    let mut path = String::with_capacity(leaf.super_path.len() + leaf.field.name.len());
    path.push_str(&leaf.super_path);
    path.push_str(&leaf.field.name);
    path
}

/// Name of one `getinteriorfield` / `setinteriorfield`.
///
/// `jtransform.py` `rewrite_op_getinteriorfield` asserts three arguments,
/// so a deeper path is one field name. `container_path` is the field
/// names from the array ITEM down to the struct being copied
/// (`InteriorPtr.offsets`, then every field peeled after that word).
/// `leaf_path` is [`inline_leaf_path`], relative to that struct. The
/// name is those two sequences joined with `.`. An empty
/// `container_path` is `leaf_path`.
fn interior_access_field_name(container_path: &[String], leaf_path: &str) -> String {
    if container_path.is_empty() {
        return leaf_path.to_string();
    }
    if leaf_path.is_empty() {
        return container_path.join(".");
    }
    let mut name = container_path.join(".");
    name.push('.');
    name.push_str(leaf_path);
    name
}

/// Declared type of bare field `bare_name` on the struct whose
/// [`struct_copy_owner_keys`] owner is `owner_root`, walking by-value
/// fields of `td` (`heaptracker.py` `get_fielddescr_index_in`).
/// A direct hit wins. A miss keeps walking: the leaf's owner is the
/// nested struct, not `td`.
fn decl_leaf_field_ty(
    td: &TypeDecl,
    instantiated: &TyRef,
    owner_root: Option<&str>,
    bare_name: &str,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> Option<TyRef> {
    let (owner, _) = struct_copy_owner_keys(td, tombstoned);
    if owner_root == Some(owner.as_str())
        && let Some(ty) = struct_decl_field_ty(td, instantiated, bare_name, llbc)
    {
        return Some(ty);
    }
    let TypeDeclKind::Struct(fields) = &td.kind else {
        return None;
    };
    let owner_node = tyref_node(instantiated, llbc).and_then(|node| strip_ty_wrappers(node, llbc));
    for field in fields {
        let field_ty = owner_node
            .and_then(|owner| substitute_spill_typevars(&field.ty, owner, llbc))
            .unwrap_or_else(|| clone_tyref(&field.ty));
        let Some(child) = tyref_by_value_struct_decl(
            &field_ty,
            llbc,
            tombstoned,
            gc_struct_ids,
            raw_alloc_flavor_structs,
            struct_fields,
        ) else {
            continue;
        };
        if let Some(found) = decl_leaf_field_ty(
            child,
            &field_ty,
            owner_root,
            bare_name,
            llbc,
            tombstoned,
            gc_struct_ids,
            raw_alloc_flavor_structs,
            struct_fields,
        ) {
            return Some(found);
        }
    }
    None
}

/// Unpacked `GcArray` item pointer (`rptr.py` `InteriorPtrRepr`).
///
/// `array_ptr` is `Interior.ptr` (`Ptr(Array)` when the item is
/// registered). `index` is `Interior.index` (`Signed`). The flowing
/// value those two words were read from is the `Interior` `GcRef`,
/// never an address in a `Ref` box (`lltype.py`
/// `Ptr._interior_ptr_type_with_index`).
pub(in crate::front::mir) struct ItemInteriorWords {
    pub array_ptr: Variable,
    pub index: Variable,
    pub array_type_id: Option<String>,
    pub array: Option<crate::translator::rtyper::lltypesystem::lltype::Array>,
}

/// Where an item-pointer destination was produced. The check is the
/// type and the MIR shape; this only names which producer the caller has.
pub(in crate::front::mir) enum GcArrayItemPtrProducer<'a> {
    Rvalue(&'a Rvalue),
    Call(&'a CallPayload),
}

/// Integer text of a `ConstantExpr` `Integer` payload (`Signed` /
/// `Unsigned`: `[width, text]`).
fn integer_payload_is_zero(int: &serde_json::Value) -> bool {
    let Some(pair) = int.get("Signed").or_else(|| int.get("Unsigned")) else {
        return false;
    };
    pair.as_array()
        .and_then(|parts| parts.get(1))
        .and_then(serde_json::Value::as_str)
        .is_some_and(|text| matches!(text, "0" | "-0" | "+0"))
}

/// `[T; 0]` whose element is a non-pointer ADT. Same shape
/// `gcarray_item_wrappers` keys (`lltype.py` `GcArray`).
fn array_zero_item_def_id(ty: &TyRef, llbc: &Llbc) -> Option<u64> {
    let (item, len) = tyref_raw_array_parts(ty, llbc)?;
    if len != 0 {
        return None;
    }
    let item = strip_ty_indirections(item, llbc)?;
    let item_cow = type_node_peel_aliases_subst(item, llbc);
    let item = item_cow.as_deref().unwrap_or(item);
    if one_level_pointer_pointee(item, llbc).is_some() {
        return None;
    }
    adt_node_def_id(item)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ZeroWalk {
    None,
    Zero,
    NonZero,
}

fn merge_zero_walk(left: ZeroWalk, right: ZeroWalk) -> ZeroWalk {
    match (left, right) {
        (ZeroWalk::NonZero, _) | (_, ZeroWalk::NonZero) => ZeroWalk::NonZero,
        (ZeroWalk::Zero, _) | (_, ZeroWalk::Zero) => ZeroWalk::Zero,
        (ZeroWalk::None, ZeroWalk::None) => ZeroWalk::None,
    }
}

/// Integers nested in a pointer-constant payload. A `Ref` payload is
/// not null. `{"Value": ...}` / `{"Deduplicated": id}` resolve through
/// `const_expr_kind`; a bare array is walked element-wise so a later
/// non-zero is not hidden behind the first element.
fn walk_pointer_const_integers(llbc: &Llbc, value: &serde_json::Value, depth: u32) -> ZeroWalk {
    if depth > 12 || value.is_null() {
        return ZeroWalk::None;
    }
    if value
        .as_object()
        .is_some_and(|obj| obj.contains_key("Value") || obj.contains_key("Deduplicated"))
        && let Some(kind) = llbc.const_expr_kind(value)
        && &kind != value
    {
        return walk_pointer_const_integers(llbc, &kind, depth + 1);
    }
    if let Some(items) = value.as_array() {
        return items.iter().fold(ZeroWalk::None, |acc, item| {
            merge_zero_walk(acc, walk_pointer_const_integers(llbc, item, depth + 1))
        });
    }
    let Some(obj) = value.as_object() else {
        return ZeroWalk::None;
    };
    if obj.contains_key("Ref") {
        return ZeroWalk::NonZero;
    }
    if let Some(int) = obj.get("Integer") {
        return if integer_payload_is_zero(int) {
            ZeroWalk::Zero
        } else {
            ZeroWalk::NonZero
        };
    }
    obj.values().fold(ZeroWalk::None, |acc, item| {
        merge_zero_walk(acc, walk_pointer_const_integers(llbc, item, depth + 1))
    })
}

/// `ConstantExprKind::Ptr` payload that is null, empty, or only zero
/// integers. A non-zero address is not null (`PtrRepr.convert_const`
/// keeps the pointer; this only recognises the null spelling).
fn ptr_payload_is_null(llbc: &Llbc, payload: &serde_json::Value) -> bool {
    if payload.is_null() {
        return true;
    }
    if let Some(items) = payload.as_array()
        && (items.is_empty() || items.iter().all(serde_json::Value::is_null))
    {
        return true;
    }
    walk_pointer_const_integers(llbc, payload, 0) == ZeroWalk::Zero
}

/// Null pointer constant: integer 0, a `RawPtr` cast of one, or a `Ptr`
/// payload of zeros. `Ref` constants are not null.
fn const_kind_is_null_pointer(llbc: &Llbc, kind: &serde_json::Value, depth: u32) -> bool {
    if depth > 8 {
        return false;
    }
    let Some(obj) = kind.as_object() else {
        return false;
    };
    if obj.contains_key("Ref") {
        return false;
    }
    if let Some(int) = obj.get("Integer") {
        return integer_payload_is_zero(int);
    }
    if let Some(cast) = obj.get("Cast").and_then(serde_json::Value::as_array) {
        let (Some(inner), Some(cast_kind)) = (cast.first(), cast.get(1)) else {
            return false;
        };
        if !cast_kind_is_raw_ptr(cast_kind) {
            return false;
        }
        if let Some(inner_kind) = llbc.const_expr_kind(inner) {
            return const_kind_is_null_pointer(llbc, &inner_kind, depth + 1);
        }
        return const_kind_is_null_pointer(llbc, inner, depth + 1);
    }
    obj.get("Ptr")
        .is_some_and(|payload| ptr_payload_is_null(llbc, payload))
}

fn const_expr_is_null_pointer(llbc: &Llbc, expr: &serde_json::Value) -> bool {
    let Some(kind) = llbc.const_expr_kind(expr) else {
        return const_kind_is_null_pointer(llbc, expr, 0);
    };
    const_kind_is_null_pointer(llbc, &kind, 0)
}

fn rvalue_item_ptr_label(rvalue: &Rvalue) -> &'static str {
    match rvalue {
        Rvalue::Use(Operand::Copy(_), _) => "Use(Copy)",
        Rvalue::Use(Operand::Move(_), _) => "Use(Move)",
        Rvalue::Use(Operand::Const(_), _) => "Use(Const)",
        Rvalue::BinaryOp(_, _, _) => "BinaryOp",
        Rvalue::UnaryOp(op, _) if unary_op_is_cast(op) => "UnaryOp(Cast)",
        Rvalue::UnaryOp(_, _) => "UnaryOp",
        Rvalue::Ref { .. } => "Ref",
        Rvalue::Aggregate(_, _) => "Aggregate",
        Rvalue::Discriminant(_) => "Discriminant",
        Rvalue::Cast(_, _, _) => "Cast",
        Rvalue::Len(_) => "Len",
        Rvalue::Repeat { .. } => "Repeat",
        Rvalue::ShallowInitBox(_, _) => "ShallowInitBox",
        Rvalue::RawPtr { .. } => "RawPtr",
        Rvalue::NullaryOp(_, _) => "NullaryOp",
        Rvalue::Unknown => "Unknown",
    }
}

pub(in crate::front::mir) fn regular_call_is_fn_family(reg: &RegularCall, llbc: &Llbc) -> bool {
    let CallKind::Trait(v) = &reg.kind else {
        return false;
    };
    trait_payload_path_and_method(v, llbc).is_some_and(|(trait_path, method_leaf)| {
        matches!(
            (trait_path.as_str(), method_leaf.as_str()),
            ("core::ops::function::FnOnce", "call_once")
                | ("core::ops::function::Fn", "call")
                | ("core::ops::function::FnMut", "call_mut")
        )
    })
}

/// How a bodyless one-word `Deref::deref` lowers
/// ([`Lowering::deref_cast_root`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(in crate::front::mir) enum DerefCast {
    /// `cast_pointer(T, p)` onto the pointee struct root (`lltype.py`).
    Pointer(String),
    /// The handle holds a transparent scalar inline; `*p` is its word
    /// (`same_as`, `rint.py` `IntegerRepr`).
    Word,
}

impl<'a> Lowering<'a> {
    /// `w_obj._utf8` — narrow the `PyObjectRef` receiver to
    /// `W_UnicodeObject` and read its `value` field, the rstr `STR`
    /// payload.
    pub(in crate::front::mir) fn emit_w_str_utf8_read(
        &mut self,
        bb_id: BlockId,
        base: Variable,
    ) -> Variable {
        let narrowed = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(narrowed.clone()),
            kind: crate::model::cast_instance_call("W_UnicodeObject", base),
        });
        let result = self
            .graph
            .alloc_value_var_with_type(concretetype_for_field(&ValueType::Str));
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(result.clone()),
            kind: OpKind::FieldRead {
                base: narrowed,
                field: FieldDescriptor::new("value", Some("W_UnicodeObject".to_string()))
                    .with_owner_id(Some(majit_ir::descr::StructId::from_canonical(
                        "unicodeobject::W_UnicodeObject",
                    )))
                    .with_base_is_deref(true),
                ty: ValueType::Str,
                pure: false,
            },
        });
        result
    }

    /// `arr[i]` / `arr[i] = v` on a workspace fixed-array type —
    /// resolves to its `Index::index` / `IndexMut::index_mut` impl,
    /// whose body bottoms out at raw-slice construction
    /// (`as_mut_slice` → `from_raw_parts`) with no graph lowering.
    /// The structs are length-prefixed GcArray layouts (see
    /// `FixedObjectArray`), so the callsite IS RPython's
    /// getarrayitem/setarrayitem on the receiver and is devirtualized
    /// to `ArrayRead`/`ArrayWrite` by the caller.
    pub(in crate::front::mir) fn is_workspace_index_call(&self, reg: &RegularCall) -> bool {
        is_workspace_index_regular(reg, self.llbc)
    }

    /// `v[i]` / `v[i] = x` on a `Vec<T>` — its `<Vec<T> as Index>::index`
    /// (read) or `<Vec<T> as IndexMut>::index_mut` (write) impl.  Unlike
    /// the workspace fixed arrays ([`is_workspace_index_call`]), the
    /// receiver is a resized `ListRepr` (`length` + `items` block), so the
    /// element load goes through the rtyper's `getitem`
    /// (`AbstractBaseListRepr.rtype_getitem`, which loads the `items` field
    /// before indexing).  The caller lowers the read to `ArrayRead` and the
    /// paired `*p = v` write to `ArrayWrite`; the flowspace `getitem` /
    /// `setitem` they become are repr-dispatched, so the resized
    /// indirection is added by `rtype_getitem` / `rtype_setitem` rather than
    /// the front end.  Delegates to the free [`is_vec_index_regular`] so the
    /// same gate is shared with the deferred-write liveness pre-pass.
    pub(in crate::front::mir) fn is_vec_index_call(
        &self,
        reg: &RegularCall,
        index_ty: Option<&TyRef>,
    ) -> bool {
        is_vec_index_regular_with_callsite(
            reg,
            index_ty,
            self.llbc,
            self.gc_struct_ids,
            &self.raw_alloc_flavor_structs,
            self.struct_fields,
        )
    }

    /// `[T; N][i]` / `[T; N][i] = x` with an integer index. `lltype.py`
    /// `FixedSizeArray` exposes these as getarrayitem/setarrayitem, matching
    /// `rlist.py` `AbstractBaseListRepr.rtype_getitem` / `rtype_setitem`;
    /// range indices remain slice operations.
    pub(in crate::front::mir) fn is_array_index_call(
        &self,
        reg: &RegularCall,
        index_ty: Option<&TyRef>,
    ) -> bool {
        array_index_regular_leaf_with_callsite(
            reg,
            index_ty,
            self.llbc,
            self.gc_struct_ids,
            &self.raw_alloc_flavor_structs,
            self.struct_fields,
        )
        .is_some()
    }

    /// `core::slice::index::<Impl>::index(_mut)` — the trait shim for both
    /// scalar `s[i]` and range `s[a..b]`. Scalar sites take
    /// [`Self::is_slice_scalar_index_call`]; range sites take the
    /// `__getslice_*` marker when the receiver is a string byte view.
    pub(in crate::front::mir) fn is_slice_index_path(&self, reg: &RegularCall) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        self.llbc.fn_by_id(*id).is_some_and(|fd| {
            matches!(
                fd.item_meta.name_path_str(),
                "core::slice::index::<Impl>::index" | "core::slice::index::<Impl>::index_mut"
            )
        })
    }

    /// `core::slice::index::SliceIndex<usize>::index(_mut)` — scalar slice
    /// indexing.  RPython represents the same operation directly as
    /// `getitem` / `setitem`; the Rust trait shim is opaque in Charon and must
    /// not survive as a residual call.  Range implementations share the same
    /// name, so accept only an integer-bank second argument. `usize` is the
    /// ordinary spelling, but Charon may preserve an integer alias instead of
    /// the literal atom; [`vec_index_type_is_scalar`] performs the same
    /// representation test used by `Vec::index`. RangeFrom / RangeTo remain
    /// Ref-bank values and continue through `front::slice_index`'s bounded
    /// getslice rewrites.
    pub(in crate::front::mir) fn is_slice_scalar_index_call(
        &self,
        reg: &RegularCall,
        index_ty: Option<&TyRef>,
    ) -> bool {
        if !self.is_slice_index_path(reg) {
            return false;
        }
        let callsite_index_is_scalar = index_ty.is_some_and(|ty| {
            vec_index_type_is_scalar(
                ty,
                self.llbc,
                self.gc_struct_ids,
                &self.raw_alloc_flavor_structs,
                self.struct_fields,
            )
        }) || reg
            .generics
            .get("types")
            .and_then(serde_json::Value::as_array)
            .and_then(|types| types.get(1))
            .and_then(|ty| serde_json::from_value::<TyRef>(ty.clone()).ok())
            .is_some_and(|ty| {
                vec_index_type_is_scalar(
                    &ty,
                    self.llbc,
                    self.gc_struct_ids,
                    &self.raw_alloc_flavor_structs,
                    self.struct_fields,
                )
            });
        callsite_index_is_scalar
    }

    /// `<[T]>::get::<I>(slice, index)` / `get_mut` with a scalar `I`.  For a
    /// local index, MIR supplies the type through the operand Place; for a
    /// literal index it only survives in Charon's method generics (`[T, I]`).
    /// Preserve that distinction so `get(1)` takes the guarded-item Option
    /// diamond while `get(1..)` continues through `front::slice_index` as a
    /// subslice.  The FunDecl spelling is `core::slice::<Impl>::get{,_mut}`
    /// (and the `alloc::slice` twin); `core::slice::index::<Impl>::get` is
    /// not this function.
    pub(in crate::front::mir) fn is_slice_get_scalar_call(
        &self,
        reg: &RegularCall,
        index_ty: Option<&TyRef>,
    ) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        let is_get = self.llbc.fn_by_id(*id).is_some_and(|fd| {
            crate::front::slice_get::is_slice_get_name_path(fd.item_meta.name_path_str())
        });
        is_get
            && callsite_or_generic_index_is_scalar(
                reg,
                index_ty,
                self.llbc,
                self.gc_struct_ids,
                &self.raw_alloc_flavor_structs,
                self.struct_fields,
            )
    }

    /// `true` when `reg` is `<[T]>::get_mut` (not `get`).  `get_mut` of a
    /// thin pointer is the same two-argument diamond as `get`; `get_mut` of
    /// a scalar is not recorded (`slice_get_element_may_record`).
    pub(in crate::front::mir) fn is_slice_get_mut_call(&self, reg: &RegularCall) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        self.llbc.fn_by_id(*id).is_some_and(|fd| {
            crate::front::slice_get::is_slice_get_mut_name_path(fd.item_meta.name_path_str())
        })
    }

    pub(in crate::front::mir) fn is_slice_get_call(&self, reg: &RegularCall) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        self.llbc.fn_by_id(*id).is_some_and(|fd| {
            crate::front::slice_get::is_slice_get_name_path(&fd.item_meta.name_path())
        })
    }

    /// `true` when `reg` is `core::slice::<Impl>::first`, `last`, or
    /// `last_mut`. Those share `get`'s `T` generic, so this gates the
    /// `slice_get_element` walk. `last_mut` is `last` with a mutable
    /// borrow; for a GC-ref element `ArrayRead` yields the pointer.
    pub(in crate::front::mir) fn is_slice_first_or_last_call(&self, reg: &RegularCall) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        self.llbc.fn_by_id(*id).is_some_and(|fd| {
            matches!(
                fd.item_meta.name_path_str(),
                "core::slice::<Impl>::first"
                    | "core::slice::<Impl>::last"
                    | "core::slice::<Impl>::last_mut"
            )
        })
    }

    /// `first` / `last` / a scalar `get`: an item read bounded by the length
    /// of the slice.
    pub(in crate::front::mir) fn is_slice_item_option_call(
        &self,
        reg: &RegularCall,
        index_ty: Option<&TyRef>,
    ) -> bool {
        self.is_slice_first_or_last_call(reg) || self.is_slice_get_scalar_call(reg, index_ty)
    }

    /// ARRAY identity proof for the scalar-index `<[T]>::get` rewrite.
    ///
    /// This is the `get` counterpart of the `Index::index` element gate: a
    /// scalar carries an element spelling so the descr computes its exact
    /// stride; a thin pointer is already one word and needs no identity. Any
    /// other inline Rust aggregate declines — including a string or tuple
    /// element, which is one GC pointer only inside a list the translation
    /// builds, never inside the host slice this call reads.
    /// `AtomicU64` (`portal_diag_bump`) and `Option<Entry>` (`RDict` slots)
    /// are that decline: an `ArrayRead` would copy the aggregate, and the
    /// consumer mutates the live slot (`fetch_add`, `*slot = …`).
    /// The outer `Option` is the proof, while the inner one is the optional
    /// ARRAY identity (`Some(None)` means the proven thin-pointer case).
    pub(in crate::front::mir) fn slice_get_element(
        &self,
        reg: &RegularCall,
    ) -> Option<(ValueType, Option<String>)> {
        let element_ty = reg
            .generics
            .get("types")
            .and_then(serde_json::Value::as_array)
            .and_then(|types| types.first())
            .and_then(|ty| serde_json::from_value::<TyRef>(ty.clone()).ok())?;
        let element = tyref_node(&element_ty, self.llbc)?;
        // `get` returns `Option<&T>`, but its devirtualized ArrayRead is the
        // same RPython getarrayitem operation as `Index::index`: it produces
        // T, not a Rust slot reference.  Read the bank from the call's T
        // generic before looking at the reference-wrapped destination.
        let item_ty = self.value_type_of(&element_ty);
        // Identity only for an object pointer or a scalar element spelling.
        // A fallback type string must not hand an inline aggregate or an
        // unproven pointer an ARRAY identity. A thin pointer is one word
        // and carries no identity.
        if json_ty_is_objectptr(element, self.llbc) {
            let array_type_id = slice_array_type_id("*mut PyObject")
                .expect("an object-pointer slice names the object gcarray");
            return Some((item_ty, Some(array_type_id)));
        }
        if let Some(spelling) = json_ty_scalar_element_spelling(element, self.llbc) {
            let array_type_id =
                slice_array_type_id(&spelling).unwrap_or_else(|| format!("[{spelling}]"));
            return Some((item_ty, Some(array_type_id)));
        }
        json_ty_is_thin_pointer_element(element, self.llbc).then_some((item_ty, None))
    }

    /// Byte size of a packed Copy C-repr struct `T` for `<[T]>::get`.
    ///
    /// `slice_get_element` declines a named ADT: an `ArrayRead` would
    /// copy it. Packed Copy structs (`CodeUnit`) keep `Option<&T>` as
    /// the element ADDRESS instead; this is that proof. Interior
    /// mutability (`AtomicU64`) and payload enums (`Option<Entry>`)
    /// stay residual.
    pub(in crate::front::mir) fn slice_get_packed_element(
        &self,
        reg: &RegularCall,
    ) -> Option<usize> {
        let element_ty = reg
            .generics
            .get("types")
            .and_then(serde_json::Value::as_array)
            .and_then(|types| types.first())
            .and_then(|ty| serde_json::from_value::<TyRef>(ty.clone()).ok())?;
        let element = tyref_node(&element_ty, self.llbc)?;
        json_ty_packed_copy_struct_byte_size(element, self.llbc)
    }

    pub(in crate::front::mir) fn is_slice_scalar_index_mut_call(&self, reg: &RegularCall) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        self.llbc.fn_by_id(*id).is_some_and(|fd| {
            fd.item_meta.name_path_str() == "core::slice::index::<Impl>::index_mut"
        })
    }

    /// `<[T]>::swap(s, a, b)` (`core::slice::<Impl>::swap`) — an
    /// in-place element exchange through a `&mut [T]`.  The slice base
    /// is the same `FixedObjectArray` shape `is_workspace_index_call`
    /// reads, so the callsite lowers to the getarrayitem/setarrayitem
    /// decomposition rather than residualizing the Opaque core body.
    pub(in crate::front::mir) fn is_slice_swap_call(&self, reg: &RegularCall) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        self.llbc
            .fn_by_id(*id)
            .is_some_and(|fd| fd.item_meta.name_path_str() == "core::slice::<Impl>::swap")
    }

    /// Element type of a `core::slice::<Impl>::swap` call, read off the
    /// call's own type arguments (`generics.types[0]`) the way
    /// [`Self::tyref_adt_type_arg`] reads an ADT's.  The swap decomposition
    /// synthesizes `ArrayRead`/`ArrayWrite` pairs the MIR never spells, and
    /// `swap` is matched by name alone, so the element kind has to be the
    /// SLICE's rather than a fixed guess.
    ///
    /// Returns the `TyRef` itself, not a [`ValueType`], because the two
    /// consumers need different strengths of answer.  The item kind may use
    /// `tyref_to_value_type`'s `Ref(None)` fallback — that is what the
    /// decomposition assumed unconditionally before, so an unresolved
    /// element is no worse than the old behaviour.  The array identity may
    /// NOT: Charon runs `monomorphize:false`, so a call inside a generic
    /// body (`listsort::sort_with<T>` reaching `swap` through
    /// `reverse_slice`) carries a `TypeVar` here, and every unresolved shape
    /// lands on that same `Ref(None)`.  Reading the fallback as "this is the
    /// object block" would stamp the object-array descr onto the `i64` /
    /// `f64` / `usize` sort paths, aliasing them onto the real object array
    /// and giving them a pointer itemsize — 4 bytes on wasm32, where the
    /// scalar banks stride 8.
    pub(in crate::front::mir) fn slice_swap_elem_tyref(&self, reg: &RegularCall) -> Option<TyRef> {
        reg.generics
            .get("types")
            .and_then(serde_json::Value::as_array)
            .and_then(|types| types.first())
            .and_then(|node| serde_json::from_value::<TyRef>(node.clone()).ok())
    }

    /// `FixedObjectArray::set_ref(self, index, value)` — the GC-published
    /// element store whose body hand-rolls the write barrier.  Recognised as
    /// the receiver of a `setarrayitem_gc` collapse (`ll_setitem_fast`,
    /// rlist.py); the barrier is a backend rewrite, not a traced call.
    pub(in crate::front::mir) fn is_object_array_set_ref_call(&self, reg: &RegularCall) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        self.llbc.fn_by_id(*id).is_some_and(|fd| {
            fd.item_meta.name_path_str() == "pyre_object::object_array::<Impl>::set_ref"
        })
    }

    /// `FixedObjectArray::load_atomic(self, index, order)` — `ll_getitem_fast`
    /// (`rlist.py`) of the same length-prefixed array `set_ref` writes.
    /// The body is `item_atomic_ptr(index).load(order)`; collapsing the
    /// call keeps `item_atomic_ptr` off the SomeList intern.
    pub(in crate::front::mir) fn is_object_array_load_atomic_call(
        &self,
        reg: &RegularCall,
    ) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        self.llbc.fn_by_id(*id).is_some_and(|fd| {
            fd.item_meta.name_path_str() == "pyre_object::object_array::<Impl>::load_atomic"
        })
    }

    /// `FixedObjectArray::item_atomic_ptr(self, index)` — address of
    /// `l.items[index]` (`rlist.py` `ll_getitem_fast` interior). Callers
    /// `Atomic::load` that slot or `AtomicPtr::compare_exchange` it.
    pub(in crate::front::mir) fn is_object_array_item_atomic_ptr_call(
        &self,
        reg: &RegularCall,
    ) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        self.llbc.fn_by_id(*id).is_some_and(|fd| {
            fd.item_meta.name_path_str() == "pyre_object::object_array::<Impl>::item_atomic_ptr"
        })
    }

    /// `object_array::items_block_set_ref(block, index, value)`, the
    /// `ItemsBlock` element store whose body hand-rolls the write barrier.
    pub(in crate::front::mir) fn is_items_block_set_ref_call(&self, reg: &RegularCall) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        self.llbc.fn_by_id(*id).is_some_and(|fd| {
            fd.item_meta.name_path_str() == "pyre_object::object_array::items_block_set_ref"
        })
    }

    /// Source-level write-barrier helpers in front of a following `setfield`.
    /// `typeobject::type_write_barrier` for `W_TypeObject` fields;
    /// `listobject::list_write_barrier` for `W_ListObject` item-block stores
    /// (`_ll_list_resize_hint_really` `l.items = newitems`);
    /// `gc_hook::gc_store_write_barrier` / `gc_store_write_barrier_if_owned`
    /// / `gc_store_write_barrier_or_prebuilt` for a generic store-side barrier.
    pub(in crate::front::mir) fn is_source_write_barrier_call(&self, reg: &RegularCall) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        self.llbc
            .fn_by_id(*id)
            .is_some_and(|fd| is_source_write_barrier_name_path(fd.item_meta.name_path_str()))
    }

    /// Two-arg `majit_gc::gc_write_barrier_from_array` (`rgc.py`
    /// `copy_struct_item` / `framework.py` `transform_generic_set`).
    pub(in crate::front::mir) fn is_source_write_barrier_from_array_call(
        &self,
        reg: &RegularCall,
    ) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        self.llbc.fn_by_id(*id).is_some_and(|fd| {
            is_gc_write_barrier_from_array_name_path(fd.item_meta.name_path_str())
        })
    }

    /// Address-taken `[T; N]` field whose result is `var`.
    ///
    /// `direct_arrayitems` (`lltype.py`) is that field's address. The
    /// header is the field-read base; the byte offset is the field's
    /// layout offset (`array_items_base` for a length-prefixed array).
    /// `get_array_token` reads `carray.items.offset` off the actual
    /// array, so element alignment comes from the source local and
    /// header. `dest_ty` is the `.cast()` dest and is only the
    /// instantiated element when those source types have no layout.
    /// An address-taken array field with no recoverable items offset
    /// stops translation rather than emit a different address.
    pub(in crate::front::mir) fn taken_array_field_address(
        &self,
        bb_id: BlockId,
        var: &Variable,
        dest_ty: Option<&TyRef>,
    ) -> Result<Option<(Variable, u64)>, LowerError> {
        let found = {
            let block = self.graph.block(bb_id);
            let mut found = None;
            for op in &block.operations {
                let OpKind::FieldRead { base, field, .. } = &op.kind else {
                    continue;
                };
                if op.result.as_ref() != Some(var) || !field.taken_by_address {
                    continue;
                }
                let Some(owner) = field.owner_root.clone() else {
                    continue;
                };
                found = Some((base.clone(), owner, field.name.clone()));
                break;
            }
            found
        };
        let Some(found) = found else {
            return Ok(None);
        };
        let instantiated_align = Self::array_tail_instantiated_elem_align(
            self.instantiated_elem_align_of_var(var, &found.2),
            self.instantiated_elem_align_of_var(&found.0, &found.2),
            dest_ty.and_then(|ty| self.instantiated_elem_align_from_tyref(ty, &found.2)),
        );
        let offset = self.array_field_tail_offset(&found.1, &found.2, instantiated_align)?;
        if offset.is_none() && !self.owner_field_is_array_tail(&found.1, &found.2) {
            return Ok(None);
        }
        let offset = Self::array_field_items_offset(offset, &found.1, &found.2)?;
        Ok(Some((found.0, offset)))
    }

    /// Whether `owner.field` is a `[T; N]` tail on some matching Struct decl.
    /// Used to distinguish "not an array field" (`Ok(None)`) from "array
    /// field whose items offset is unknown" (translation error).
    pub(in crate::front::mir) fn owner_field_is_array_tail(
        &self,
        owner: &str,
        field_name: &str,
    ) -> bool {
        let leaf = owner
            .rsplit("::")
            .next()
            .unwrap_or(owner)
            .split('<')
            .next()
            .unwrap_or(owner);
        self.llbc.iter_type_decls().any(|td| {
            let name = td.item_meta.name_path();
            let td_leaf = name.rsplit("::").next().unwrap_or("");
            if td_leaf.split('<').next().unwrap_or(td_leaf) != leaf {
                return false;
            }
            let TypeDeclKind::Struct(fields) = &td.kind else {
                return false;
            };
            fields.iter().any(|field| {
                field.name.as_deref() == Some(field_name)
                    && tyref_node(&field.ty, self.llbc)
                        .and_then(|node| strip_ty_wrappers(node, self.llbc))
                        .is_some_and(|stripped| {
                            stripped
                                .get("Array")
                                .and_then(serde_json::Value::as_array)
                                .is_some()
                        })
            })
        })
    }

    /// Alignment of the array element named by MIR local `var`.
    pub(in crate::front::mir) fn instantiated_elem_align_of_var(
        &self,
        var: &Variable,
        field_name: &str,
    ) -> Option<usize> {
        for (i, slot) in self.local_var.iter().enumerate() {
            let Some(value) = slot else {
                continue;
            };
            let bound = match value {
                LocalValue::One(v)
                | LocalValue::Impossible(v)
                | LocalValue::FieldInterior(v, _)
                | LocalValue::ScalarAddress(v, _)
                | LocalValue::ItemAddr(v) => v,
                LocalValue::Pair(v, _, _, _) => v,
                LocalValue::SliceIter { items, .. } => items,
            };
            if bound == var {
                return self.instantiated_elem_align_from_tyref(
                    &self.body.locals.locals.get(i)?.ty,
                    field_name,
                );
            }
        }
        None
    }

    /// Element alignment of an instantiated array-tail field, or of the
    /// `.cast()` dest / array element at a use site. Type variables (the
    /// generic declaration) are `None`.
    pub(in crate::front::mir) fn instantiated_elem_align_from_tyref(
        &self,
        ty: &TyRef,
        field_name: &str,
    ) -> Option<usize> {
        self.instantiated_elem_align_from_json(&tyref_json(ty), field_name)
    }

    pub(in crate::front::mir) fn instantiated_elem_align_from_json(
        &self,
        ty: &serde_json::Value,
        field_name: &str,
    ) -> Option<usize> {
        let body = strip_ty_indirections(ty, self.llbc)?;
        if let Some(raw) = body.get("RawPtr").and_then(serde_json::Value::as_array) {
            return self.instantiated_elem_align_from_json(raw.first()?, field_name);
        }
        if let Some(reference) = body.get("Ref").and_then(serde_json::Value::as_array) {
            return self.instantiated_elem_align_from_json(reference.get(1)?, field_name);
        }
        if let Some(arr) = body.get("Array").and_then(serde_json::Value::as_array) {
            return self.instantiated_elem_align_from_json(arr.first()?, field_name);
        }
        let adt = body.get("Adt")?.as_object()?;
        let td = self.llbc.type_by_id(type_decl_ref_adt_id(adt)?)?;
        if let TypeDeclKind::Struct(fields) = &td.kind
            && let Some(field) = fields
                .iter()
                .find(|field| field.name.as_deref() == Some(field_name))
            && let Some(node) = tyref_node(&field.ty, self.llbc)
            && let Some(stripped) = strip_ty_wrappers(node, self.llbc)
            && stripped
                .get("Array")
                .and_then(serde_json::Value::as_array)
                .is_some()
        {
            let subst = type_decl_ref_generics(adt, self.llbc)
                .and_then(|g| g.get("types"))
                .and_then(serde_json::Value::as_array)
                .cloned()
                .unwrap_or_default();
            let (_, align) = mem_size_align(self.llbc, &tyref_json(&field.ty), &subst, 0)?;
            return usize::try_from(align).ok().filter(|&a| a > 0);
        }
        // `size_align_const_from_tyexpr` only resolves `Value` /
        // `Deduplicated` wrappers. A spec copy replaces those with a
        // plain `Adt` that already carries the instantiation.
        mem_size_align(self.llbc, body, &[], 0)
            .and_then(|(_, align)| usize::try_from(align).ok())
            .filter(|&a| a > 0)
    }

    /// Byte offset of the `[T; N]` field `field_name` on struct leaf
    /// `owner`. Every matching declaration must agree. A missing layout
    /// with the array at field 1 (the `usize` length word of
    /// `GcEntries`) is that word rounded up to `T`'s alignment
    /// (`array_items_base`). The declaration of a generic struct has no
    /// layout and unresolved type variables, so `instantiated_elem_align`
    /// is the use-site `T`. Unknown element alignment is `None`.
    pub(in crate::front::mir) fn array_field_tail_offset(
        &self,
        owner: &str,
        field_name: &str,
        instantiated_elem_align: Option<usize>,
    ) -> Result<Option<u64>, LowerError> {
        let leaf = owner
            .rsplit("::")
            .next()
            .unwrap_or(owner)
            .split('<')
            .next()
            .unwrap_or(owner);
        let target = crate::front::mir::consteval::layout_target();
        let mut offset: Option<u64> = None;
        let mut index: Option<usize> = None;
        let mut elem_align: Option<u64> = None;
        let mut saw = false;
        for td in self.llbc.iter_type_decls() {
            let name = td.item_meta.name_path_str();
            let td_leaf = name.rsplit("::").next().unwrap_or("");
            if td_leaf.split('<').next().unwrap_or(td_leaf) != leaf {
                continue;
            }
            let TypeDeclKind::Struct(fields) = &td.kind else {
                continue;
            };
            let Some(idx) = fields
                .iter()
                .position(|field| field.name.as_deref() == Some(field_name))
            else {
                continue;
            };
            let Some(node) = tyref_node(&fields[idx].ty, self.llbc) else {
                continue;
            };
            let Some(stripped) = strip_ty_wrappers(node, self.llbc) else {
                continue;
            };
            let Some(array) = stripped.get("Array").and_then(serde_json::Value::as_array) else {
                continue;
            };
            saw = true;
            match index {
                None => index = Some(idx),
                Some(prev) if prev != idx => return Ok(None),
                Some(_) => {}
            }
            if let Some(elem) = array.first()
                && let Some(align) = self
                    .size_align_const_from_tyexpr(true, elem)?
                    .and_then(|a| u64::try_from(a).ok())
                    .filter(|&a| a > 0)
            {
                match elem_align {
                    None => elem_align = Some(align),
                    Some(prev) if prev != align => return Ok(None),
                    Some(_) => {}
                }
            }
            if let Some(layout) = td.layout_for_target(self.llbc, &target)? {
                let Some(off) = layout.struct_field_offset(idx) else {
                    continue;
                };
                match offset {
                    None => offset = Some(off),
                    Some(prev) if prev != off => return Ok(None),
                    Some(_) => {}
                }
            }
        }
        if let Some(off) = offset {
            return Ok(Some(off));
        }
        if saw && index == Some(1) {
            let align = elem_align
                .and_then(|a| usize::try_from(a).ok())
                .or(instantiated_elem_align);
            return Ok(Self::array_field_tail_offset_fallback(
                crate::layout::target_word_size(),
                align,
            ));
        }
        Ok(None)
    }

    /// Items offset of a length-prefixed `[T; 0]` sitting at field 1 when
    /// Charon recorded no layout. Items start at the length word rounded
    /// up to `T`'s alignment (`array_items_base` / `symbolic.get_array_token`).
    /// Unknown element alignment is `None`.
    pub(in crate::front::mir) fn array_field_tail_offset_fallback(
        word: usize,
        elem_align: Option<usize>,
    ) -> Option<u64> {
        let align = elem_align.filter(|&a| a > 0)?;
        Some(crate::codewriter::call::array_items_base(word, align) as u64)
    }

    /// `get_array_token` reads `carray.items.offset` off the actual array
    /// type. Source local and header win over a `.cast()` dest so a
    /// differently aligned reinterpret cannot change the items address.
    pub(in crate::front::mir) fn array_tail_instantiated_elem_align(
        source_local: Option<usize>,
        source_header: Option<usize>,
        dest: Option<usize>,
    ) -> Option<usize> {
        source_local.or(source_header).or(dest)
    }

    /// `direct_arrayitems` builds a pointer to item zero of the actual
    /// array. Unknown items offset stops translation rather than select
    /// a different address operation.
    pub(in crate::front::mir) fn array_field_items_offset(
        offset: Option<u64>,
        owner: &str,
        field: &str,
    ) -> Result<u64, LowerError> {
        offset.ok_or_else(|| {
            LowerError::Unsupported(format!(
                "direct_arrayitems: items offset of {owner}.{field} is unknown"
            ))
        })
    }

    /// `direct_arrayitems` (`lltype.py`) as `cast_ptr_to_int` + add +
    /// `cast_int_to_ptr`. The integer is not recorded in
    /// `cast_ptr_to_int_src`: the round-trip fold would drop `offset`.
    ///
    /// A non-GC `Struct` inlined in `GcArray` (`lltype.py`
    /// `direct_arrayitems`; `_subarray._makeptr` builds
    /// `FixedSizeArray(ITEM, 1)`). Index 0 has that address, and
    /// `_ptr._expose` of the raw parent is `Ptr(ITEM)`.
    /// `ann_cast_int_to_ptr` answers `SomePtr(PtrT.const)` for that
    /// constant `Ptr` and `SomePtr(GCREF)` for the 1-arg form. The 2-arg
    /// cast names the instantiated item from `item_ty`; an unbound
    /// `??TypeVar` keeps the template name
    /// (`raw_struct_array_item_lltype_inner`). Offset 0 still casts the
    /// header to an int so the typed cast has an int operand. When that
    /// `Ptr` cannot be built, the 1-arg cast stays. A root that is not
    /// the inlined item still takes `cast_instance`. Offset 0 of that
    /// root is the header itself (`GcArray` items at byte 0). A root with
    /// `_alloc_flavor_ = "raw"` (`rclass.py` `getgcflavor`) narrows the int:
    /// `gen_cast` of `Signed` onto a raw `Ptr` is `cast_int_to_ptr`, while
    /// the 1-arg form answers a GCREF, which has no raw destination
    /// (`rgcref.py` `pairtype(GCRefRepr, Repr)`).
    pub(in crate::front::mir) fn emit_array_tail_item_ptr(
        &mut self,
        bb_id: BlockId,
        base: Variable,
        offset: u64,
        root: &str,
        item_ty: &TyRef,
    ) -> Variable {
        let (is_item, item_ptr_ty) = self.array_tail_gcarray_item_ptr_lltype(root, item_ty);
        // history.py getkind of a raw Ptr dest is 'int'. A leftover
        // 1-arg GCREF wrap would stamp Ref onto that dest (CFG r vs
        // FUNC.RESULT i). Offset 0 of a non-item root is the header.
        // A typed item cast still needs `cast_ptr_to_int` so
        // `ann_cast_int_to_ptr` has an int operand (`direct_arrayitems`).
        let dest_int = matches!(self.value_type_of(item_ty), ValueType::Int);
        let keep_int = is_item || dest_int;
        let raw = if item_ptr_ty.is_some() || offset != 0 {
            let addr = push_cast_ptr_to_int(&mut self.graph, bb_id, base);
            let sum = self.array_items_int_operand(bb_id, addr, offset);
            if let Some(ptr_ty) = item_ptr_ty {
                return emit_dest_typed_cast_int_to_ptr(&mut self.graph, bb_id, sum, ptr_ty);
            }
            if keep_int {
                return sum; // int address of the first item
            }
            if crate::front::llbc_hints::alloc_flavor_raw_contains(
                &self.raw_alloc_flavor_structs,
                root,
            ) {
                sum
            } else {
                self.emit_untyped_cast_int_to_ptr(bb_id, sum)
            }
        } else {
            base
        };
        if keep_int {
            return raw;
        }
        let res = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(res.clone()),
            kind: crate::model::cast_instance_call(root, raw),
        });
        res
    }

    /// `Ptr(ITEM)` for index 0 of `direct_arrayitems`
    /// (`_subarray._makeptr` is `FixedSizeArray(ITEM, 1)`;
    /// `_ptr._expose` of a raw parent is `Ptr(ITEM)`), or `None` when
    /// `root` is not that item or the struct cannot be built. The bool
    /// is the item test alone: a failed build keeps the 1-arg cast.
    fn array_tail_gcarray_item_ptr_lltype(
        &self,
        root: &str,
        item_ty: &TyRef,
    ) -> (
        bool,
        Option<crate::translator::rtyper::lltypesystem::lltype::LowLevelType>,
    ) {
        let Some(reg) = self.struct_fields else {
            return (false, None);
        };
        if !crate::annotator::bookkeeper::struct_root_template_is_gcarray_item(reg, root) {
            return (false, None);
        }
        let ptr_ty =
            match instantiated_struct_item_spelling(item_ty, self.llbc, self.tombstoned_leaves) {
                Some(spelling) => gcarray_item_struct_ptr_lltype(reg, &spelling),
                None => gcarray_item_struct_ptr_lltype(reg, root),
            };
        (true, ptr_ty)
    }

    /// `*mut ITEM` / `&ITEM` / `&mut ITEM` of a non-empty scanned `GcArray`
    /// item (`rptr.py` `InteriorPtrRepr`). A raw address is not.
    pub(in crate::front::mir) fn ty_is_item_pointer(&self, ty: &TyRef) -> bool {
        ty_is_gcarray_item_pointer(
            ty,
            self.llbc,
            self.gc_struct_ids,
            &self.raw_alloc_flavor_structs,
        )
    }

    /// `lltype.py` `_ptr._expose` builds an `_interior_ptr`
    /// (`rptr.py` `InteriorPtrRepr`) only when the exposed value's parent
    /// is the GC container (`direct_arrayitems`). A `Ptr` to a standalone
    /// or raw-malloc'd object stays an ordinary pointer. A destination
    /// [`Self::ty_is_item_pointer`] accepts may therefore be produced only
    /// by a shape whose parent is that `GcArray`, or by a forward of an
    /// existing item pointer: the items-field address (`emit_item_interior`),
    /// `interior_alias_item_ptr`, `emit_resolved_adt_field_read`,
    /// `try_lower_struct_field_ptr_add`, `emit_interior_getitem`,
    /// `ptr::add` / `ptr::sub` of an item pointer, a copy or move, a call
    /// whose return type is that pointer, a same-pointee `*mut` / `*const`
    /// cast, `core::ptr::null` / `null_mut`, or a join of those. Anything
    /// else is a lowering error, so an ordinary address is not read as the
    /// interior word.
    pub(in crate::front::mir) fn require_gcarray_item_ptr_producer(
        &self,
        mir_bb: usize,
        dest_ty: &TyRef,
        producer: GcArrayItemPtrProducer<'_>,
    ) -> Result<(), LowerError> {
        if !self.ty_is_item_pointer(dest_ty) {
            return Ok(());
        }
        let accepted = match &producer {
            GcArrayItemPtrProducer::Rvalue(rvalue) => {
                self.rvalue_item_ptr_accepted(mir_bb, dest_ty, rvalue)?
            }
            GcArrayItemPtrProducer::Call(call) => {
                self.call_item_ptr_accepted(mir_bb, dest_ty, call)?
            }
        };
        if accepted {
            Ok(())
        } else {
            Err(self.item_ptr_producer_error(dest_ty, &producer))
        }
    }

    fn item_ptr_producer_error(
        &self,
        dest_ty: &TyRef,
        producer: &GcArrayItemPtrProducer<'_>,
    ) -> LowerError {
        let identity = tyref_class_root_with(dest_ty, self.llbc, self.tombstoned_leaves)
            .unwrap_or_else(|| tyref_to_ast_string(dest_ty, self.llbc));
        let shape = match producer {
            GcArrayItemPtrProducer::Rvalue(rvalue) => {
                format!("rvalue {}", rvalue_item_ptr_label(rvalue))
            }
            GcArrayItemPtrProducer::Call(call) => {
                format!("callee {}", self.call_item_ptr_label(call))
            }
        };
        LowerError::Unsupported(format!(
            "{}: item pointer {identity} must come from its GcArray; {shape}",
            self.graph.name
        ))
    }

    fn call_item_ptr_label(&self, call: &CallPayload) -> String {
        match &call.func {
            CallFunc::Regular(reg) => {
                regular_call_name_path(reg, self.llbc).unwrap_or_else(|| "<unresolved>".to_string())
            }
            CallFunc::Dynamic(_, _) => "<dynamic>".to_string(),
            CallFunc::Unknown => "<unknown>".to_string(),
        }
    }

    fn item_pointee_def_id(&self, ty: &TyRef) -> Option<u64> {
        if !self.ty_is_item_pointer(ty) {
            return None;
        }
        let node = tyref_node(ty, self.llbc)?;
        let pointee = one_level_pointer_pointee(node, self.llbc)?;
        let pointee = strip_ty_indirections(pointee.as_ref(), self.llbc)?;
        let pointee_cow = type_node_peel_aliases_subst(pointee, self.llbc);
        let pointee = pointee_cow.as_deref().unwrap_or(pointee);
        adt_node_def_id(pointee)
    }

    fn same_item_pointee(&self, src: &TyRef, dest: &TyRef) -> bool {
        match (
            self.item_pointee_def_id(src),
            self.item_pointee_def_id(dest),
        ) {
            (Some(src_id), Some(dest_id)) => src_id == dest_id,
            _ => false,
        }
    }

    fn operand_same_item_pointee(&self, operand: &Operand, dest_ty: &TyRef) -> bool {
        if let Some(ty) = operand_tyref(operand) {
            return self.same_item_pointee(ty, dest_ty);
        }
        const_operand_tyref(operand, self.llbc)
            .is_some_and(|ty| self.same_item_pointee(&ty, dest_ty))
    }

    fn operand_is_null_pointer(&self, operand: &Operand) -> bool {
        let Operand::Const(value) = operand else {
            return false;
        };
        const_expr_is_null_pointer(self.llbc, value)
    }

    /// `Deref` of an item pointer, or a local that already is one.
    /// A by-value item local is not an item pointer.
    fn place_forwards_item_pointer(&self, place: &Place) -> bool {
        match &place.kind {
            PlaceKind::Local(_) => self.ty_is_item_pointer(&place.ty),
            PlaceKind::Projection(inner, elem) => {
                let through_item = matches!(elem, ProjectionElem::Atom(name) if name == "Deref")
                    && self.ty_is_item_pointer(&inner.ty);
                through_item || self.place_forwards_item_pointer(inner)
            }
            PlaceKind::Global { .. } | PlaceKind::Unknown => false,
        }
    }

    /// Field 1 of a `{integer, [T; 0]}` wrapper (`gcarray_item_wrappers`).
    /// A bare `[T; 0]` local is not that field.
    fn place_is_wrapper_items_field(&self, place: &Place, dest_ty: &TyRef) -> bool {
        let PlaceKind::Projection(inner, elem) = &place.kind else {
            return false;
        };
        let Some(payload) = elem.field_payload() else {
            return false;
        };
        let Some((variant, index)) = indexed_field_parts(payload) else {
            return false;
        };
        if variant.is_some() || index != 1 {
            return false;
        }
        let Some(dest_item) = self.item_pointee_def_id(dest_ty) else {
            return false;
        };
        if array_zero_item_def_id(&place.ty, self.llbc) != Some(dest_item) {
            return false;
        }
        let Some(def_id) = tyref_node(&inner.ty, self.llbc)
            .and_then(|node| type_node_peel_aliases(node, self.llbc))
            .and_then(adt_node_def_id)
        else {
            return false;
        };
        let Some(fields) = self
            .llbc
            .type_by_id(def_id)
            .and_then(|td| type_decl_struct_fields(td, self.llbc))
        else {
            return false;
        };
        fields.len() == 2
            && tyref_is_integer_scalar(&fields[0].ty, self.llbc)
            && array_zero_item_def_id(&fields[1].ty, self.llbc) == Some(dest_item)
    }

    fn lowered_emit_bb(&self, mir_bb: usize) -> Option<crate::model::BlockId> {
        self.emit_block
            .is_lowered(mir_bb)
            .then(|| self.emit_bb(mir_bb))
    }

    /// Copy or move of the items field, or of a local this block already
    /// bound with `taken_array_field_address` (`direct_arrayitems`).
    fn operand_from_items_field(
        &self,
        mir_bb: usize,
        operand: &Operand,
        dest_ty: &TyRef,
    ) -> Result<bool, LowerError> {
        let (Operand::Copy(place) | Operand::Move(place)) = operand else {
            return Ok(false);
        };
        if self.place_is_wrapper_items_field(place, dest_ty) {
            return Ok(true);
        }
        let PlaceKind::Local(local) = &place.kind else {
            return Ok(false);
        };
        let Some(var) = self.bound_local_var(*local as usize) else {
            return Ok(false);
        };
        let Some(bb_id) = self.lowered_emit_bb(mir_bb) else {
            return Ok(false);
        };
        Ok(self
            .taken_array_field_address(bb_id, &var, Some(dest_ty))?
            .is_some())
    }

    fn cast_operand_item_ptr_accepted(
        &self,
        mir_bb: usize,
        dest_ty: &TyRef,
        operand: &Operand,
    ) -> Result<bool, LowerError> {
        if self.operand_same_item_pointee(operand, dest_ty) || self.operand_is_null_pointer(operand)
        {
            return Ok(true);
        }
        self.operand_from_items_field(mir_bb, operand, dest_ty)
    }

    fn rvalue_item_ptr_accepted(
        &self,
        mir_bb: usize,
        dest_ty: &TyRef,
        rvalue: &Rvalue,
    ) -> Result<bool, LowerError> {
        match rvalue {
            Rvalue::Use(Operand::Copy(place) | Operand::Move(place), _) => {
                Ok(self.ty_is_item_pointer(&place.ty))
            }
            Rvalue::Use(Operand::Const(value), _) => {
                Ok(const_expr_is_null_pointer(self.llbc, value))
            }
            Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. } => Ok(self
                .place_forwards_item_pointer(place)
                || self.place_is_wrapper_items_field(place, dest_ty)),
            Rvalue::UnaryOp(op, operand) if unary_op_is_cast(op) => {
                self.cast_operand_item_ptr_accepted(mir_bb, dest_ty, operand)
            }
            Rvalue::Cast(_, operand, _) => {
                self.cast_operand_item_ptr_accepted(mir_bb, dest_ty, operand)
            }
            Rvalue::BinaryOp(_, _, _)
            | Rvalue::UnaryOp(_, _)
            | Rvalue::Aggregate(_, _)
            | Rvalue::Discriminant(_)
            | Rvalue::Len(_)
            | Rvalue::Repeat { .. }
            | Rvalue::ShallowInitBox(_, _)
            | Rvalue::NullaryOp(_, _)
            | Rvalue::Unknown => Ok(false),
        }
    }

    fn call_item_ptr_accepted(
        &self,
        mir_bb: usize,
        dest_ty: &TyRef,
        call: &CallPayload,
    ) -> Result<bool, LowerError> {
        let CallFunc::Regular(reg) = &call.func else {
            return Ok(true);
        };
        if regular_call_name_path(reg, self.llbc)
            .is_some_and(|path| is_core_ptr_null_fun_path(&path))
        {
            return Ok(true);
        }
        if self.ptr_call_is_offset(reg) {
            let same = call
                .args
                .first()
                .is_some_and(|arg| self.operand_same_item_pointee(arg, dest_ty));
            return Ok(same);
        }
        if self.is_ptr_identity_cast(reg) {
            let Some(arg) = call.args.first() else {
                return Ok(false);
            };
            return self.cast_operand_item_ptr_accepted(mir_bb, dest_ty, arg);
        }
        Ok(true)
    }

    /// By-value non-empty `GcArray` item (`lltype.py` `Struct` in
    /// `GcArray`). The scan is the `{integer, [T; 0]}` wrapper; the
    /// registry is `struct_root_template_is_gcarray_item`. Either one is
    /// `rptr.py` `InteriorPtrRepr`: `(array, index)`, not an interior
    /// address. A pointer word is [`Self::ty_is_item_pointer`].
    pub(in crate::front::mir) fn ty_scan_is_item(&self, ty: &TyRef) -> bool {
        ty_scan_is_gcarray_item(ty, self.llbc, self.gc_struct_ids)
            || self.container_ty_is_gcarray_item(ty)
    }

    /// `ARRAY` a `GcArray` item pointer unpacks into
    /// (`jtransform.py` `rewrite_op_getinteriorfield`,
    /// `op.args[0].concretetype.TO`).
    ///
    /// The spelling is [`instantiated_struct_item_spelling`]. No registered
    /// `GcArray` still names `GcArray<{spelling}>` and leaves the lltype
    /// unset. A hit is `Ptr(Array)` stamped on the unpacked `ptr`.
    pub(in crate::front::mir) fn gcarray_item_array_binding(
        &self,
        item_ty: &TyRef,
    ) -> (
        Option<String>,
        Option<crate::translator::rtyper::lltypesystem::lltype::Array>,
        Option<crate::translator::rtyper::lltypesystem::lltype::LowLevelType>,
    ) {
        use crate::translator::rtyper::lltypesystem::lltype::{LowLevelType, Ptr, PtrTarget};
        let spelling =
            instantiated_struct_item_spelling(item_ty, self.llbc, self.tombstoned_leaves)
                .or_else(|| tyref_class_root_with(item_ty, self.llbc, self.tombstoned_leaves));
        let Some(spelling) = spelling else {
            return (None, None, None);
        };
        let Some(reg) = self.struct_fields else {
            return (Some(format!("GcArray<{spelling}>")), None, None);
        };
        let Some(array) = gcarray_of_bound_struct_item(reg, &spelling) else {
            return (Some(format!("GcArray<{spelling}>")), None, None);
        };
        let array_type_id = crate::codewriter::call::array_type_id_of_lltype(&array);
        let ptr = LowLevelType::Ptr(Box::new(Ptr {
            TO: PtrTarget::Array(array.clone()),
        }));
        (Some(array_type_id), Some(array), Some(ptr))
    }

    /// `rptr.py` `InteriorPtrRepr.rtype_getitem`: `malloc` of
    /// `GcStruct('Interior', ('ptr', parent), ('index', Signed))`, then
    /// `setfield` of both words. The result kind is `'r'`
    /// (`jtransform.py` `rewrite_op_malloc`).
    pub(in crate::front::mir) fn emit_item_interior(
        &mut self,
        bb_id: BlockId,
        array_ptr: Variable,
        index: Variable,
        item_ty: &TyRef,
    ) -> Variable {
        use crate::annotator::model::SomeValue;
        use crate::translator::rtyper::llannotation::SomeInteriorPtr;
        use crate::translator::rtyper::lltypesystem::lltype::{
            InteriorOffset, InteriorPtr, LowLevelType, Ptr, PtrTarget,
        };

        let binding = self.gcarray_item_array_binding(item_ty);
        if let Some(parent) = binding.2.clone() {
            array_ptr.set_concretetype(Some(parent));
        }
        // `Interior.index` is lltype.Signed, even when Rust spells the
        // incoming array index usize (`rptr.py` InteriorPtrRepr).
        let signed_index = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Signed);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(signed_index.clone()),
            kind: crate::front::mir::operation::rarithmetic_mask("intmask", index, ValueType::Int),
        });
        let index = signed_index;
        let res = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::GcRef);
        // `Ptr._interior_ptr_type_with_index` keeps the parent ARRAY in
        // the TYPE. Different entry families must never share one Python
        // ClassDef whose `ptr` attribute unions their low-level pointers.
        // `InteriorPtrRepr` publishes that array on the result
        // (`SomeInteriorPtr`: `PARENTTYPE` the ARRAY, `TO` the item,
        // offsets `[Index(0)]`). An unknown parent leaves the annotation
        // empty — do not invent a `PARENTTYPE`.
        let known_array = match array_ptr.concretetype() {
            Some(LowLevelType::Ptr(parent)) => match &parent.TO {
                PtrTarget::Array(array) => {
                    let array = array.clone();
                    let interior = parent._interior_ptr_type_with_index(&array.OF);
                    res.set_concretetype(Some(LowLevelType::Ptr(Box::new(Ptr {
                        TO: PtrTarget::Struct(interior),
                    }))));
                    Some(array)
                }
                _ => None,
            },
            _ => None,
        };
        // Unknown parent: no concretetype, so this stays unset.
        // `StructId::instantiate` keys the descr on the parent pointer
        // (`descr.py` `get_size_descr` / `get_field_descr`).
        let owner_id = crate::codewriter::call::interior_struct_id_of_var(&res);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(res.clone()),
            kind: OpKind::New {
                owner: "Interior".to_string(),
                owner_id,
            },
        });
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: None,
            kind: OpKind::FieldWrite {
                base: res.clone(),
                field: FieldDescriptor::new("ptr", Some("Interior".to_string()))
                    .with_owner_id(owner_id)
                    .with_owner_declared_gc(Some(true)),
                value: LinkArg::Value(array_ptr),
                ty: ValueType::Ref(None),
            },
        });
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: None,
            kind: OpKind::FieldWrite {
                base: res.clone(),
                field: FieldDescriptor::new("index", Some("Interior".to_string()))
                    .with_owner_id(owner_id)
                    .with_owner_declared_gc(Some(true)),
                value: LinkArg::Value(index),
                ty: ValueType::Int,
            },
        });
        if let Some(array) = known_array {
            *res.annotation.borrow_mut() = Some(std::rc::Rc::new(SomeValue::InteriorPtr(
                SomeInteriorPtr::new(InteriorPtr {
                    PARENTTYPE: Box::new(LowLevelType::Array(Box::new(array.clone()))),
                    TO: Box::new(array.OF.clone()),
                    offsets: vec![InteriorOffset::Index(0)],
                }),
            )));
        }
        res
    }

    /// `getfield` of `Interior.ptr` and `Interior.index`
    /// (`rptr.py` `InteriorPtrRepr.rtype_getattr` reads the pair;
    /// `jtransform.py` `rewrite_op_getinteriorfield` takes the unpacked
    /// array and the Signed index). `ptr` is `GcRef` and, when the item
    /// has a registered `GcArray`, `Ptr(Array)`.
    pub(in crate::front::mir) fn unpack_item_interior(
        &mut self,
        bb_id: BlockId,
        interior: Variable,
        item_ty: &TyRef,
    ) -> ItemInteriorWords {
        let (mut array_type_id, mut array, mut ptr_ll) = self.gcarray_item_array_binding(item_ty);
        // A container borrow's word names the parent ARRAY
        // (`InteriorPtr.PARENTTYPE`). The borrow's Rust type is the
        // field struct, so the item binding would retarget the array.
        if let Some(ann) = annotated_interior(&interior)
            && let crate::translator::rtyper::lltypesystem::lltype::LowLevelType::Array(parent) =
                ann.ll_ptrtype.PARENTTYPE.as_ref()
        {
            use crate::translator::rtyper::lltypesystem::lltype::{LowLevelType, Ptr, PtrTarget};
            let parent_array = parent.as_ref().clone();
            array_type_id = Some(crate::codewriter::call::array_type_id_of_lltype(
                &parent_array,
            ));
            ptr_ll = Some(LowLevelType::Ptr(Box::new(Ptr {
                TO: PtrTarget::Array(parent_array.clone()),
            })));
            array = Some(parent_array);
        }
        let array_ptr = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::GcRef);
        if let Some(ptr) = ptr_ll {
            array_ptr.set_concretetype(Some(ptr));
        }
        let owner_id =
            crate::codewriter::call::interior_struct_id_of_var(&interior).or_else(|| {
                annotated_interior(&interior).and_then(|ann| {
                    crate::codewriter::call::interior_struct_id_from_container(
                        ann.ll_ptrtype.PARENTTYPE.as_ref(),
                    )
                })
            });
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(array_ptr.clone()),
            kind: OpKind::FieldRead {
                base: interior.clone(),
                field: FieldDescriptor::new("ptr", Some("Interior".to_string()))
                    .with_owner_id(owner_id)
                    .with_owner_declared_gc(Some(true)),
                ty: ValueType::Ref(None),
                pure: false,
            },
        });
        let index = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Signed);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(index.clone()),
            kind: OpKind::FieldRead {
                base: interior,
                field: FieldDescriptor::new("index", Some("Interior".to_string()))
                    .with_owner_id(owner_id)
                    .with_owner_declared_gc(Some(true)),
                ty: ValueType::Int,
                pure: false,
            },
        });
        ItemInteriorWords {
            array_ptr,
            index,
            array_type_id,
            array,
        }
    }

    /// MIR local whose word is a `GcArray` item pointer, walked through
    /// field projections down to one `Deref` of that local.
    fn gcarray_item_pointer_local(&self, place: &Place) -> Option<(usize, TyRef)> {
        let mut cur = place;
        loop {
            match &cur.kind {
                PlaceKind::Projection(pre, ProjectionElem::Atom(atom)) if atom == "Deref" => {
                    if let PlaceKind::Local(local) = pre.kind {
                        let local = local as usize;
                        // A recorded `ptr::add` is `(array, index)` even
                        // when the pointer scan misses
                        // (`rptr.py` `InteriorPtrRepr.rtype_getitem`).
                        // Index-only `SomeInteriorPtr` is the item word
                        // (`emit_item_interior` /
                        // `InteriorPtrRepr.rtype_getitem`).
                        // `ty_is_item_pointer` is the declared-`GcType`
                        // scan; the annotation still names `PARENTTYPE`
                        // when that scan misses. A field offset is a
                        // container borrow, not this item.
                        if self.ty_is_item_pointer(&pre.ty)
                            || self.interior_field_alias.contains_key(&local)
                            || self.index_only_interior_word(local).is_some()
                        {
                            return Some((local, clone_tyref(&pre.ty)));
                        }
                    }
                    return None;
                }
                PlaceKind::Projection(pre, ProjectionElem::Tagged(payload))
                    if payload
                        .as_object()
                        .is_some_and(|map| map.contains_key("Field")) =>
                {
                    cur = pre;
                }
                _ => return None,
            }
        }
    }

    /// Array object and Signed index of `place`, when `place` reaches a
    /// `GcArray` item pointer.
    ///
    /// A recorded struct-field `ptr::add` alias already holds the header
    /// and the index (`try_emit_interior_field_read`). Unpacking that
    /// destination would read `ptr`/`index` off the header. Every other
    /// item pointer is the `Interior` word: `getfield` both halves
    /// (`rptr.py` `InteriorPtrRepr`).
    pub(in crate::front::mir) fn item_interior_words(
        &mut self,
        mir_bb: usize,
        place: &Place,
    ) -> Result<Option<ItemInteriorWords>, LowerError> {
        let Some((local, ty)) = self.gcarray_item_pointer_local(place) else {
            return Ok(None);
        };
        let bb_id = self.emit_bb(mir_bb);
        // A stamped word already captured the parent and the index
        // (`emit_item_interior` / `bind_extended_interior_word`).
        // `realias_operand` would re-resolve the header.
        if let Some(var) = self.bound_local_var(local)
            && annotated_interior(&var).is_some()
        {
            return Ok(Some(self.unpack_item_interior(bb_id, var, &ty)));
        }
        if let Some(alias) = self.interior_field_alias.get(&local).cloned() {
            let alias_array = self.interior_alias_array(&alias);
            let header = self.interior_header_base(bb_id, &alias, alias_array.as_ref())?;
            let index = self.realias_operand(Some(alias.index_local), alias.index_var.clone());
            let (binding_id, binding_array, _) = self.gcarray_item_array_binding(&ty);
            let array_type_id = if alias.array_type_id.is_empty() {
                binding_id
            } else {
                Some(alias.array_type_id.clone())
            };
            return Ok(Some(ItemInteriorWords {
                array_ptr: header,
                index,
                array_type_id,
                array: alias_array.or(binding_array),
            }));
        }
        let interior = self.defined_local(mir_bb, local)?;
        Ok(Some(self.unpack_item_interior(bb_id, interior, &ty)))
    }

    /// `getinteriorfield` / `setinteriorfield` of one scalar leaf
    /// (`jtransform.py` `rewrite_op_getinteriorfield`). `field.name` is
    /// the leaf `interiorfielddescrof` looks up on the item.
    pub(in crate::front::mir) fn push_item_interior_field_read(
        &mut self,
        bb_id: BlockId,
        words: &ItemInteriorWords,
        field: FieldDescriptor,
        item_ty: ValueType,
    ) -> Variable {
        let res = self.graph.alloc_value_var();
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(res.clone()),
            kind: OpKind::InteriorFieldRead {
                base: words.array_ptr.clone(),
                index: words.index.clone(),
                field: Box::new(field),
                item_ty,
                array_type_id: words.array_type_id.clone(),
                array: words.array.clone(),
            },
        });
        res
    }

    /// `setinteriorfield` of one scalar leaf. `value` is a [`LinkArg`]:
    /// `rewrite_op_setinteriorfield` passes `v_value` through, so a pooled
    /// constant stays a Constant operand.
    pub(in crate::front::mir) fn push_item_interior_field_write(
        &mut self,
        bb_id: BlockId,
        words: &ItemInteriorWords,
        field: FieldDescriptor,
        value: LinkArg,
        item_ty: ValueType,
    ) {
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: None,
            kind: OpKind::InteriorFieldWrite {
                base: words.array_ptr.clone(),
                index: words.index.clone(),
                field: Box::new(field),
                value,
                item_ty,
                array_type_id: words.array_type_id.clone(),
                array: words.array.clone(),
            },
        });
    }

    /// Leaves of the by-value struct `nested` that a copy moves.
    ///
    /// `llmemory.py` `_reccopy` moves every field of the `Struct`. A struct
    /// whose layout is unknown has no complete list, so the graph is declined.
    fn by_value_struct_leaves(
        &self,
        nested: &TypeDecl,
        instantiated: &TyRef,
    ) -> Result<Vec<crate::model::InlineLeaf>, LowerError> {
        collect_by_value_struct_leaves(
            nested,
            instantiated,
            self.llbc,
            self.tombstoned_leaves,
            self.gc_struct_ids,
            &self.raw_alloc_flavor_structs,
            self.struct_fields,
        )
        .ok_or_else(|| {
            LowerError::Unsupported(format!(
                "by-value copy of `{}`, whose field layout is unknown",
                nested.item_meta.name_path_str()
            ))
        })
    }

    /// Copy `src`'s by-value leaves into the item `words` names.
    ///
    /// Every leaf is read before the first one is written (`llmemory.py`
    /// `_reccopy_lazy`).
    ///
    /// Reads use the source struct's own leaf descriptors.
    /// `container_path` is the field names from the array ITEM down to
    /// the struct being copied. Each `setinteriorfield` name is
    /// [`interior_access_field_name`] of that path and the leaf
    /// (`rptr.py` `InteriorPtrRepr.rtype_setattr`;
    /// `jtransform.py` `rewrite_op_setinteriorfield`). A pointer leaf is
    /// recast on the item (`rdict.py` `recast_key` / `recast_value`).
    pub(in crate::front::mir) fn store_by_value_into_item(
        &mut self,
        bb_id: BlockId,
        words: &ItemInteriorWords,
        src: &Variable,
        nested: &TypeDecl,
        instantiated: &TyRef,
        item_owner: Option<&str>,
        container_path: &[String],
    ) -> Result<(), LowerError> {
        let leaves = self.by_value_struct_leaves(nested, instantiated)?;
        let mut steps = Vec::with_capacity(leaves.len());
        for leaf in leaves {
            let read = self.graph.alloc_value_var();
            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: Some(read.clone()),
                kind: OpKind::FieldRead {
                    base: src.clone(),
                    field: leaf.field.clone(),
                    ty: leaf.ty.clone(),
                    pure: false,
                },
            });
            steps.push((leaf, read));
        }
        for (leaf, read) in steps {
            let leaf_path = inline_leaf_path(&leaf);
            let stored_name = interior_access_field_name(container_path, &leaf_path);
            // Recast looks up the leaf on its own struct. The interior
            // name is the access path (`recast_key` / `recast_value`).
            let recast = self.item_leaf_recast_ty(
                nested,
                instantiated,
                &leaf,
                item_owner,
                bare_field_name(&leaf.field.name),
            );
            let stored = if let Some((owner, field_ty)) = recast {
                self.recast_gcarray_item_field_store(
                    bb_id,
                    &owner,
                    &[&field_ty],
                    LinkArg::Value(read),
                )
            } else {
                LinkArg::Value(read)
            };
            let mut field = leaf.field;
            field.name = stored_name;
            field.base_is_deref = Some(true);
            self.push_item_interior_field_write(bb_id, words, field, stored, leaf.ty);
        }
        Ok(())
    }

    /// Declared type of `bare` for a recast (`rdict.py` `recast_key` /
    /// `recast_value`). A direct field uses
    /// [`Self::inlined_struct_leaf_recast_site`]. A leaf whose owner is a
    /// nested struct (`ObjectKey.obj` kept at offset 0) is that nested
    /// field's type, then the same item-template word test.
    fn item_leaf_recast_ty(
        &self,
        nested: &TypeDecl,
        instantiated: &TyRef,
        leaf: &crate::model::InlineLeaf,
        item_owner: Option<&str>,
        bare: &str,
    ) -> Option<(String, TyRef)> {
        if let Some(hit) =
            self.inlined_struct_leaf_recast_site(nested, instantiated, leaf, item_owner, false)
        {
            return Some(hit);
        }
        let owner = item_owner?;
        let field_ty = decl_leaf_field_ty(
            nested,
            instantiated,
            leaf.field.owner_root.as_deref(),
            bare,
            self.llbc,
            self.tombstoned_leaves,
            self.gc_struct_ids,
            &self.raw_alloc_flavor_structs,
            self.struct_fields,
        )?;
        self.gcarray_item_field_word(owner, &[&field_ty])
            .is_some()
            .then(|| (owner.to_string(), field_ty))
    }

    /// Integer operand of `cast_int_to_ptr`. Offset 0 is `addr` itself
    /// (`direct_arrayitems` of a zero items base). A nonzero offset is
    /// `addr + offset`; that add is not folded back through
    /// `cast_ptr_to_int_src`.
    fn array_items_int_operand(&mut self, bb_id: BlockId, addr: Variable, offset: u64) -> Variable {
        if offset == 0 {
            return addr;
        }
        let off = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Signed);
        let off_n = i64::try_from(offset).expect("array field offset fits in Signed");
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(off.clone()),
            kind: OpKind::ConstInt(off_n),
        });
        let sum = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Signed);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(sum.clone()),
            kind: OpKind::BinOp {
                op: "add".to_string(),
                lhs: addr,
                rhs: off,
                result_ty: ValueType::Int,
            },
        });
        sum
    }

    /// 1-arg `lltype.cast_int_to_ptr` (`ann_cast_int_to_ptr` → `SomePtr(GCREF)`).
    fn emit_untyped_cast_int_to_ptr(&mut self, bb_id: BlockId, sum: Variable) -> Variable {
        let raw = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(raw.clone()),
            kind: OpKind::Call {
                target: CallTarget::FunctionPath {
                    segments: [
                        "rpython",
                        "rtyper",
                        "lltypesystem",
                        "lltype",
                        "cast_int_to_ptr",
                    ]
                    .into_iter()
                    .map(str::to_string)
                    .collect(),
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    is_closure_body: false,
                    specialization: crate::parse::GraphSpecialization::Regular,
                },
                args: crate::model::call_args(vec![sum]),
                result_ty: ValueType::Ref(None),
            },
        });
        raw
    }

    /// True when `*mut u8 as *mut i64` (or `*mut f64`) must be `rffi.cast`
    /// onto `CArrayPtr` rather than an alias of the GC header.
    ///
    /// `index_words_ptr` returns that raw address; look-inside of the
    /// alias would feed `SomeInstance` to the caller's `direct_ptradd`
    /// (`ann_direct_ptradd`, `rffi.py` `ptradd`). The source kind is the
    /// SSA `getkind` of the operand (`rtyper.py` `setconcretetype` of the
    /// items-base call, `Ref` of the GcArray header). The place spelling
    /// `*mut u8` is CCHARP `int` and would skip the cast. An already-int
    /// raw scalar (`*const usize as *mut usize`, `HashStateStorage::as_mut_ptr`)
    /// stays in the int bank. An items-base accessor (`IntArray::base`)
    /// and a function that stores through the same spelling
    /// (`set_sizehint_state_value`) keep the header so getarrayitem /
    /// setarrayitem still fire.
    pub(in crate::front::mir) fn should_emit_rffi_cast_identity_to_raw_scalar(
        &self,
        dest_ty: &TyRef,
        src_kind: Option<&ValueType>,
    ) -> bool {
        if graph_is_items_block_base_accessor(&self.graph.name) {
            return false;
        }
        if raw_scalar_address_value_type(dest_ty, self.llbc).is_none() {
            return false;
        }
        if matches!(src_kind, Some(ValueType::Int | ValueType::Unsigned)) {
            return false;
        }
        if !matches!(src_kind, Some(ValueType::Ref(_))) {
            return false;
        }
        self.body
            .locals
            .locals
            .first()
            .is_some_and(|ret| raw_scalar_address_value_type(&ret.ty, self.llbc).is_some())
    }

    /// `rffi.cast(CArrayPtr(T), p)` of a GC / erased byte pointer onto a
    /// raw scalar address (`*mut i64`, `*mut f64`). A GC pointer annotates as
    /// `SomeInstance`; `ann_direct_ptradd` needs `SomePtr` (`lltype.py`
    /// `ann_direct_ptradd`, `rffi.py` `ptradd`). `cast_ptr_to_int` then
    /// `cast_int_to_ptr` is that cast (`lltype.py`).
    pub(in crate::front::mir) fn emit_rffi_cast_to_raw_scalar_ptr(
        &mut self,
        bb_id: BlockId,
        ptr: Variable,
        dest_ty: &TyRef,
    ) -> Variable {
        let item = tyref_peel_one_raw_ptr_node(dest_ty, self.llbc)
            .or_else(|| tyref_peel_one_ref_node(dest_ty, self.llbc))
            .and_then(|pointee| json_ty_byte_size(pointee, self.llbc))
            .map(item_lltype_for_size)
            .unwrap_or(crate::translator::rtyper::lltypesystem::lltype::LowLevelType::Signed);
        emit_rffi_cast_to_carray_ptr(&mut self.graph, bb_id, ptr, &item)
    }

    /// Pointer reinterprets `*const T::cast_mut` / `*mut T::cast_const`
    /// / `<ptr>::cast` — address-preserving const↔mut flips and pointee
    /// retypes.  The same i64 machine repr as the receiver, so the JIT
    /// models them as identity, the receiver-method twin of the
    /// `CastKind::RawPtr` Rvalue (`same_as`, [`cast_label_from_payload`]).
    /// Gating on a `RawPtr` self excludes unrelated inherent `cast`
    /// methods on non-pointer owners.
    pub(in crate::front::mir) fn is_ptr_identity_cast(&self, reg: &RegularCall) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        let Some(fd) = self.llbc.fn_by_id(*id) else {
            return false;
        };
        let leaf = fd
            .item_meta
            .name_path_str()
            .rsplit("::")
            .next()
            .unwrap_or("")
            .to_string();
        if !matches!(leaf.as_str(), "cast" | "cast_mut" | "cast_const") {
            return false;
        }
        fd.signature.inputs.first().is_some_and(|t| {
            tyref_node(t, self.llbc)
                .and_then(|n| strip_ty_wrappers(n, self.llbc))
                .and_then(serde_json::Value::as_object)
                .is_some_and(|o| o.contains_key("RawPtr"))
        })
    }

    /// Destination is `*mut u8` / `*const u8` / `*mut CHAR` and the source
    /// is an integer-kinded raw pointer (`*mut c_void` from `malloc`).
    /// `lltype.py` `ann_cast_int_to_ptr` / `rffi.cast` onto `CCHARP`.
    pub(in crate::front::mir) fn identity_cast_int_raw_ptr_to_ccharp(
        &self,
        dest_ty: &TyRef,
        src_ty: Option<&TyRef>,
    ) -> bool {
        if !tyref_is_raw_byte_ptr(dest_ty, self.llbc) {
            return false;
        }
        let Some(src_ty) = src_ty else {
            return false;
        };
        if !tyref_is_raw_pointer(src_ty, self.llbc) || tyref_is_raw_byte_ptr(src_ty, self.llbc) {
            return false;
        }
        matches!(
            self.value_type_of(src_ty),
            ValueType::Int | ValueType::Unsigned
        )
    }

    /// Recognize `<core::sync::atomic::Atomic*>::load(&self, ordering)`.
    /// This is only method recognition; `lower_call` must check ordering
    /// separately before applying the existing Relaxed fold.
    /// The atomic types are layout-transparent
    /// over their inner scalar/pointer (asserted for the `PyType`
    /// `subclassrange_*` / `instantiate` vtable fields), so the JIT
    /// models the load as that inner value: [`tyref_atomic_inner_value_type`]
    /// types the `Atomic*` field as its inner [`ValueType`], the `&self`
    /// `Ref` rvalue aliases to that field read, and this aliases the load
    /// destination to the receiver.  Gating on an atomic receiver
    /// excludes unrelated inherent `load` methods, and the method name
    /// never reaches the rtyper as a `ptr.getattr`.
    /// `core::mem::replace(&mut place, new)`, `swap`, and `take`.
    ///
    /// RPython has no `mem::replace`. The move is `old = place; place = new`:
    /// `getarrayitem_gc` then `setarrayitem_gc`, or `getfield_gc` then
    /// `setfield_gc`. No recorded place leaves the residual call.
    pub(in crate::front::mir) fn try_lower_mem_exchange(
        &mut self,
        mir_bb: usize,
        reg: &RegularCall,
        args: &[Variable],
        arg_locals: &[Option<usize>],
        dest_local: usize,
        target: usize,
    ) -> Result<bool, LowerError> {
        let Some(name) = regular_call_name_path(reg, self.llbc) else {
            return Ok(false);
        };
        if !is_inlined_mem_exchange_path(&name) {
            return Ok(false);
        }
        let option_take = is_option_take_path(&name);
        let leaf = name.rsplit("::").next();
        let arg_address = |this: &Self, index: usize| -> Option<Variable> {
            let local = arg_locals.get(index).copied().flatten()?;
            match this.local_var.get(local)? {
                Some(LocalValue::One(var) | LocalValue::Impossible(var)) => Some(var.clone()),
                _ => None,
            }
        };
        // The words a store through each argument replaces.
        let referent_of = |this: &Self, index: usize| {
            arg_locals
                .get(index)
                .copied()
                .flatten()
                .and_then(|local| this.borrow_referents.get(local).cloned().flatten())
                .unwrap_or(BorrowReferent::SelfWord)
        };
        match leaf {
            Some("replace") if args.len() == 2 => {
                let Some(slot) =
                    self.exchange_slot(mir_bb, arg_locals.first().copied().flatten())?
                else {
                    return Ok(false);
                };
                let address = arg_address(self, 0);
                // `*p = new` where `p` is not an `index_mut` alias is one word
                // at that address: `raw_load` then `raw_store`
                // (`rewrite_op_raw_load` / `rewrite_op_raw_store`). A
                // multi-word pointee is the same move field by field
                // (`rffi.py` `_get_structcopy_fn`): each Charon field offset,
                // not one residual copy. A `__deref_write` call has no bound
                // address.
                //
                // A nullable-GCREF `Option` is that pointer word
                // (`model.py` `SomeObject.noneify`): exchange the slot
                // pointer. `move_plan` still sees Charon's multi-word
                // enum layout and would `getfield` the box.
                if let Some(place) = self.bare_deref_place(&slot)
                    && self.option_value_is_nullable_gcref(&place.ty)
                {
                    let Some(old) = self.with_slot_locals(mir_bb, &slot, |this| {
                        this.exchange_nullable_gcref_option(
                            mir_bb,
                            &place,
                            args[1].clone(),
                            address,
                        )
                    })?
                    else {
                        return Ok(false);
                    };
                    self.bind_local_word(mir_bb, dest_local, old)?;
                } else if let Some(place) = self.bare_deref_place(&slot) {
                    let Some(old) = self.with_slot_locals(mir_bb, &slot, |this| {
                        if let Some(old) =
                            this.exchange_deref_word(mir_bb, &place, args[1].clone())?
                        {
                            return Ok(Some(old));
                        }
                        this.exchange_deref_aggregate(mir_bb, &place, args[1].clone(), address)
                    })?
                    else {
                        return Ok(false);
                    };
                    self.bind_local_word(mir_bb, dest_local, old)?;
                } else {
                    let old = self.read_mem_slot(mir_bb, &slot)?;
                    self.write_mem_slot(mir_bb, slot, args[1].clone())?;
                    self.refresh_borrow_words(&referent_of(self, 0), &args[1]);
                    self.bind_local_word(mir_bb, dest_local, old)?;
                }
            }
            Some("swap") if args.len() == 2 => {
                let Some(slot0) =
                    self.exchange_slot(mir_bb, arg_locals.first().copied().flatten())?
                else {
                    return Ok(false);
                };
                let Some(slot1) =
                    self.exchange_slot(mir_bb, arg_locals.get(1).copied().flatten())?
                else {
                    return Ok(false);
                };
                let address0 = arg_address(self, 0);
                let address1 = arg_address(self, 1);
                if let (Some(place0), Some(place1)) =
                    (self.bare_deref_place(&slot0), self.bare_deref_place(&slot1))
                    && self.move_plan(&place0.ty)?.is_some()
                {
                    let Some(old0) = self.with_slot_locals(mir_bb, &slot0, |this| {
                        this.read_moved_aggregate(mir_bb, &place0, address0.clone())
                    })?
                    else {
                        return Ok(false);
                    };
                    let Some(old1) = self.with_slot_locals(mir_bb, &slot1, |this| {
                        this.read_moved_aggregate(mir_bb, &place1, address1.clone())
                    })?
                    else {
                        return Ok(false);
                    };
                    if !self.with_slot_locals(mir_bb, &slot0, |this| {
                        this.store_moved_aggregate(mir_bb, &place0, &old1, address0)
                    })? || !self.with_slot_locals(mir_bb, &slot1, |this| {
                        this.store_moved_aggregate(mir_bb, &place1, &old0, address1)
                    })? {
                        return Ok(false);
                    }
                } else {
                    let old0 = self.read_mem_slot(mir_bb, &slot0)?;
                    let old1 = self.read_mem_slot(mir_bb, &slot1)?;
                    self.write_mem_slot(mir_bb, slot0, old1.clone())?;
                    self.write_mem_slot(mir_bb, slot1, old0.clone())?;
                    self.refresh_borrow_words(&referent_of(self, 0), &old1);
                    self.refresh_borrow_words(&referent_of(self, 1), &old0);
                }
                let bb_id = self.emit_bb(mir_bb);
                let unit = self.emit_unit(bb_id);
                self.bind_local_word(mir_bb, dest_local, unit)?;
            }
            Some("take") if args.len() == 1 => {
                if !option_take
                    && let Some(acc) =
                        self.string_accumulator_of_take_arg(arg_locals.first().copied().flatten())
                {
                    // `std::mem::take(&mut acc)` on a String / Wtf8Buf
                    // accumulator is `old = place; place = empty`
                    // (`rbuilder.py` `StringBuilder.build` then
                    // `StringBuilder()`).  The generic mem-slot path
                    // cannot rebind an SSA string local (`zero_for_mem_slot`
                    // refuses `ValueType::Str`).
                    let taken = if self.builder_mode && self.accumulator_is_builder_mode(acc) {
                        let built = self.resolve_builder_build(mir_bb, acc)?;
                        let bb_id = self.emit_bb(mir_bb);
                        let fresh = self
                            .graph
                            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                        let size = self
                            .graph
                            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                            result: Some(size.clone()),
                            kind: OpKind::ConstInt(
                                crate::runtime_names::shims::STRINGBUILDER_INIT_SIZE,
                            ),
                        });
                        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                            result: Some(fresh.clone()),
                            kind: OpKind::Call {
                                target: CallTarget::FunctionPath {
                                    segments: vec![
                                        crate::runtime_names::shims::STRINGBUILDER_NEW.to_string(),
                                    ],
                                    resolved_path: None,
                                    fun_decl_id: None,
                                    generic_rust_args: Vec::new(),
                                    specialization: crate::parse::GraphSpecialization::Regular,
                                    is_closure_body: false,
                                },
                                args: crate::model::call_args(vec![size]),
                                // `AbstractStringBuilderRepr.rtyper_new`.
                                result_ty: ValueType::StringBuilder,
                            },
                        });
                        self.local_var[acc] = Some(LocalValue::One(fresh));
                        built
                    } else {
                        let Some(old) = self
                            .local_var
                            .get(acc)
                            .and_then(Option::as_ref)
                            .and_then(|value| value.one().ok())
                        else {
                            return Ok(false);
                        };
                        let bb_id = self.emit_bb(mir_bb);
                        let empty = emit_str_const(&mut self.graph, bb_id, "");
                        self.local_var[acc] = Some(LocalValue::One(empty));
                        old
                    };
                    self.bind_local_word(mir_bb, dest_local, taken)?;
                } else {
                    let Some(slot) =
                        self.exchange_slot(mir_bb, arg_locals.first().copied().flatten())?
                    else {
                        return Ok(false);
                    };
                    let address = arg_address(self, 0);
                    if let Some(place) = self.bare_deref_place(&slot)
                        && self.option_value_is_nullable_gcref(&place.ty)
                    {
                        // The Option word is the nullable pointer:
                        // read it, store None, return it. No `getfield`
                        // of the box (`execute_and_record` of a null
                        // struct when the Option is None).
                        let Some(fresh) = self.emit_option_none(mir_bb, &place.ty)? else {
                            return Ok(false);
                        };
                        let Some(old) = self.with_slot_locals(mir_bb, &slot, |this| {
                            this.exchange_nullable_gcref_option(mir_bb, &place, fresh, address)
                        })?
                        else {
                            return Ok(false);
                        };
                        self.bind_local_word(mir_bb, dest_local, old)?;
                    } else if let Some(place) = self.bare_deref_place(&slot)
                        && self.move_plan(&place.ty)?.is_some()
                    {
                        let fresh = if option_take {
                            // `Option::take` is `replace(self, None)`: no
                            // `Default` bound. The new value is the same
                            // `Rvalue::Aggregate` of the `None` variant
                            // `build_rvalue` emits for a fieldless Adt None.
                            let Some(fresh) = self.emit_option_none(mir_bb, &place.ty)? else {
                                return Ok(false);
                            };
                            fresh
                        } else {
                            // `mem::take` is `replace(dest, <T as Default>::default())`.
                            // Resolve that call before any read: a missing impl
                            // leaves the whole `take` residual and emits nothing.
                            let Some(target) = self.default_call_for_take(reg, &place.ty) else {
                                return Ok(false);
                            };
                            let result_ty = self.value_type_of(&place.ty);
                            let bb_id = self.emit_bb(mir_bb);
                            let fresh = self
                                .graph
                                .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                                result: Some(fresh.clone()),
                                kind: OpKind::Call {
                                    target,
                                    args: Vec::new(),
                                    result_ty,
                                },
                            });
                            fresh
                        };
                        let Some(old) = self.with_slot_locals(mir_bb, &slot, |this| {
                            this.exchange_deref_aggregate(mir_bb, &place, fresh, address)
                        })?
                        else {
                            return Ok(false);
                        };
                        self.bind_local_word(mir_bb, dest_local, old)?;
                    } else {
                        let fresh = if option_take {
                            // `Option::take` is `replace(self, None)`: no
                            // `Default` bound. The new value is the same
                            // `Rvalue::Aggregate` of the `None` variant
                            // `build_rvalue` emits for a fieldless Adt None.
                            // A scalar `zero_for_mem_slot` would store
                            // integer 0 into a pointer niche.
                            let (MemSlot::Place(place) | MemSlot::CapturedPlace { place, .. }) =
                                &slot
                            else {
                                return Ok(false);
                            };
                            let Some(fresh) = self.emit_option_none(mir_bb, &place.ty)? else {
                                return Ok(false);
                            };
                            fresh
                        } else {
                            let Some(default) = self.default_for_mem_slot(mir_bb, &slot) else {
                                return Ok(false);
                            };
                            default
                        };
                        let old = self.read_mem_slot(mir_bb, &slot)?;
                        self.write_mem_slot(mir_bb, slot, fresh.clone())?;
                        self.refresh_borrow_words(&referent_of(self, 0), &fresh);
                        self.bind_local_word(mir_bb, dest_local, old)?;
                    }
                }
            }
            _ => return Ok(false),
        }
        let bb_id = self.emit_bb(mir_bb);
        let target_bb = self.block_id[target];
        let link_args = self.edge_args(mir_bb, target)?;
        self.graph.set_goto(bb_id, target_bb, link_args);
        Ok(true)
    }

    /// `Option<T>` whose rtyper value is a nullable GCREF
    /// (`model.py` `SomeObject.noneify`). A scalar payload (`Option<u64>`)
    /// stays the tagged inline enum: its payload bank is not `Ref`.
    fn option_value_is_nullable_gcref(&self, ty: &TyRef) -> bool {
        let dest = self
            .tyref_peel_ref_to_pointee(ty)
            .unwrap_or_else(|| ty.clone());
        if !crate::front::result_exc::tyref_is_option(&dest, self.llbc) {
            return false;
        }
        matches!(self.value_type_of(&dest), ValueType::Ref(_))
            && matches!(
                self.tyref_option_payload_value_type(&dest),
                Some(ValueType::Ref(_))
            )
    }

    /// Read the Option slot as a pointer, store `new_value`, return the
    /// old pointer. The box is not loaded (`getfield` of a null struct).
    fn exchange_nullable_gcref_option(
        &mut self,
        mir_bb: usize,
        place: &Place,
        new_value: Variable,
        address: Option<Variable>,
    ) -> Result<Option<Variable>, LowerError> {
        if let Some(old) = self.exchange_deref_word(mir_bb, place, new_value.clone())? {
            return Ok(Some(old));
        }
        let PlaceKind::Projection(inner, _) = &place.kind else {
            return Ok(None);
        };
        let base = if let PlaceKind::Local(i) = &inner.kind
            && self
                .local_var
                .get(*i as usize)
                .and_then(|var| var.as_ref())
                .is_none()
            && let Some(address) = address
        {
            address
        } else {
            self.resolve_place(mir_bb, (**inner).clone())?
        };
        let bb_id = self.emit_bb(mir_bb);
        let itemsize = crate::layout::target_word_size();
        let offset = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(offset.clone()),
            kind: OpKind::ConstInt(0),
        });
        let old = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        let item_ty = self.value_type_of(&place.ty);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(old.clone()),
            kind: OpKind::RawLoad {
                base: base.clone(),
                offset: offset.clone(),
                item_ty: item_ty.clone(),
                itemsize,
                is_item_signed: false,
            },
        });
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: None,
            kind: OpKind::RawStore {
                base,
                offset,
                value: new_value,
                item_ty,
                itemsize,
                is_item_signed: false,
            },
        });
        Ok(Some(old))
    }

    /// `None` of `dest_ty` as `Lowering::build_rvalue` builds an MIR
    /// `Rvalue::Aggregate` of the Adt `None` variant with no fields.
    pub(in crate::front::mir) fn emit_option_none(
        &mut self,
        mir_bb: usize,
        dest_ty: &TyRef,
    ) -> Result<Option<Variable>, LowerError> {
        self.emit_option_variant(mir_bb, dest_ty, "None", Vec::new())
    }

    /// The `variant` aggregate of the Option `dest_ty` over `fields`.
    fn emit_option_variant(
        &mut self,
        mir_bb: usize,
        dest_ty: &TyRef,
        variant: &str,
        fields: Vec<Operand>,
    ) -> Result<Option<Variable>, LowerError> {
        let Some(kind) = self.option_variant_aggregate_kind(dest_ty, variant) else {
            return Ok(None);
        };
        let (op, var) = self.build_rvalue(
            mir_bb,
            Rvalue::Aggregate(kind.into(), fields),
            dest_ty,
            None,
        )?;
        if let Some(op) = op {
            let bb_id = self.emit_bb(mir_bb);
            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: Some(var.clone()),
                kind: op,
            });
        }
        Ok(Some(var))
    }

    /// Charon `AggregateKind::Adt` head for the `variant` of `dest_ty`.
    /// Same encoding `constructor_fn_item_shape` feeds `aggregate_shape`.
    pub(in crate::front::mir) fn option_variant_aggregate_kind(
        &self,
        dest_ty: &TyRef,
        variant: &str,
    ) -> Option<serde_json::Value> {
        let dest = self
            .tyref_peel_ref_to_pointee(dest_ty)
            .unwrap_or_else(|| dest_ty.clone());
        if !crate::front::result_exc::tyref_is_option(&dest, self.llbc) {
            return None;
        }
        let node = strip_ty_indirections(tyref_node(&dest, self.llbc)?, self.llbc)?;
        let head = node.as_object()?.get("Adt")?.clone();
        let type_id = match head.as_u64() {
            Some(id) => id,
            None => type_decl_ref_adt_id(head.as_object()?)?,
        };
        let td = self.llbc.type_by_id(type_id)?;
        let TypeDeclKind::Enum(variants) = &td.kind else {
            return None;
        };
        let variant_idx = variants.iter().position(|v| v.name == variant)?;
        Some(serde_json::json!({ "Adt": [head, variant_idx, null] }))
    }

    /// `Option::insert(&mut self, value) -> &mut T`: `*self = Some(value)`,
    /// then a borrow of the payload.
    ///
    /// Only a `Vec` payload is inlined. The Option of a list is that list or
    /// `None` (`rlist.py` `AbstractBaseListRepr`), and a `&mut Vec` is the
    /// same list, so the borrow is `value`. A borrow of any other payload is
    /// an address inside the Option and the call stays.
    pub(in crate::front::mir) fn try_lower_option_insert(
        &mut self,
        mir_bb: usize,
        reg: &RegularCall,
        args: &[Variable],
        arg_locals: &[Option<usize>],
        call_args: &[Operand],
        dest_local: usize,
        target: usize,
    ) -> Result<bool, LowerError> {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return Ok(false);
        };
        let is_insert = self.llbc.fn_by_id(*id).is_some_and(|fd| {
            matches!(
                fd.item_meta.name_path_str(),
                "core::option::<Impl>::insert" | "std::option::<Impl>::insert"
            )
        });
        let (true, [_, value], [_, payload]) = (is_insert, args, call_args) else {
            return Ok(false);
        };
        let Some(place) =
            self.resolved_option_receiver_place(arg_locals.first().copied().flatten(), call_args)
        else {
            return Ok(false);
        };
        let option_ty = self
            .tyref_peel_ref_to_pointee(&place.ty)
            .unwrap_or_else(|| clone_tyref(&place.ty));
        if !tyref_is_option_of_inline_vec(&option_ty, self.llbc) {
            return Ok(false);
        }
        let value = value.clone();
        let Some(some) =
            self.emit_option_variant(mir_bb, &option_ty, "Some", vec![payload.clone()])?
        else {
            return Ok(false);
        };
        self.write_mem_slot(mir_bb, MemSlot::Place(place), some)?;
        self.bind_local_word(mir_bb, dest_local, value)?;
        let bb_id = self.emit_bb(mir_bb);
        let target_bb = self.block_id[target];
        let link_args = self.edge_args(mir_bb, target)?;
        self.graph.set_goto(bb_id, target_bb, link_args);
        Ok(true)
    }

    /// `Option::take(&mut self) -> Option<T>`: read the slot, write `None`,
    /// return the old value. `core::mem::take` is Default; this is the
    /// inherent None store (`option.rs take`). FunDecl path is exact
    /// (`is_reflexive_into_iter`).
    pub(in crate::front::mir) fn try_lower_option_take(
        &mut self,
        mir_bb: usize,
        reg: &RegularCall,
        arg_locals: &[Option<usize>],
        call_args: &[Operand],
        dest_local: usize,
        target: usize,
    ) -> Result<bool, LowerError> {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return Ok(false);
        };
        let is_take = self.llbc.fn_by_id(*id).is_some_and(|fd| {
            impl_method_owner_for_fundecl(self.llbc, fd)
                .is_some_and(|(owner, leaf)| owner == "option::Option" && leaf == "take")
        });
        if !is_take {
            return Ok(false);
        }
        // The slot is the borrowed Option place. `mem_slot` covers an
        // `atomic_ref_place` / `index_elem_alias` local; a field borrow
        // (`self.pending_loop_exit.take()`) is the referent
        // `argument_borrow_place` already walks, or the operand Place
        // when Charon passes the field projection directly.
        let Some(place) =
            self.resolved_option_receiver_place(arg_locals.first().copied().flatten(), call_args)
        else {
            return Ok(false);
        };
        let Some(option_ty) = self.tyref_peel_ref_to_pointee(&place.ty) else {
            return Ok(false);
        };
        if !crate::front::result_exc::tyref_is_option(&option_ty, self.llbc) {
            return Ok(false);
        }
        let old = self.read_mem_slot(mir_bb, &MemSlot::Place(clone_place(&place)))?;
        let bb_id = self.emit_bb(mir_bb);
        let none = if self.tyref_is_niche_option_ptr(&option_ty) {
            self.push_niche_null_ptr(mir_bb, &option_ty, place_root_local(&place))?
        } else {
            self.graph.push_niche_null(bb_id, None)
        };
        self.write_mem_slot(mir_bb, MemSlot::Place(place), none)?;
        self.local_var[dest_local] = Some(LocalValue::One(old));
        let target_bb = self.block_id[target];
        let link_args = self.edge_args(mir_bb, target)?;
        self.graph.set_goto(bb_id, target_bb, link_args);
        Ok(true)
    }

    /// `<T as Default>::default` bound by `take`'s trait obligation.
    ///
    /// The call carries the `TraitImpl` of `core::default::Default` for
    /// `T`. That impl's `default` method is the assoc-fn target
    /// `call_target_segments` would emit for a direct call: no receiver,
    /// so a `FunctionPath` of `[owner, default]`.
    pub(in crate::front::mir) fn default_call_for_take(
        &self,
        reg: &RegularCall,
        ty: &TyRef,
    ) -> Option<CallTarget> {
        let want = self.tyref_adt_def_id(ty)?;
        let refs = reg.generics.get("trait_refs")?.as_array()?;
        for raw in refs {
            let Some(node) = traitref_unwrap(raw, self.llbc, 0) else {
                continue;
            };
            let Some(impl_id) = node
                .get("kind")
                .and_then(|kind| kind.get("TraitImpl"))
                .and_then(|impl_row| impl_row.get("id"))
                .and_then(serde_json::Value::as_u64)
            else {
                continue;
            };
            let Some(trait_id) = crate::front::clause_spec::trait_decl_pred(node)
                .and_then(|pred| pred.get("id"))
                .and_then(serde_json::Value::as_u64)
            else {
                continue;
            };
            let Some(trait_path) = self
                .llbc
                .trait_by_id(trait_id)
                .map(|decl| decl.item_meta.name_path_str())
            else {
                continue;
            };
            if trait_path != "core::default::Default" {
                continue;
            }
            let Some(ti) = self.llbc.trait_impl_by_id(impl_id) else {
                continue;
            };
            let Some(self_ty) = ti
                .get("impl_trait")
                .and_then(|row| row.get("generics"))
                .and_then(|generics| generics.get("types"))
                .and_then(serde_json::Value::as_array)
                .and_then(|types| types.first())
            else {
                continue;
            };
            if self.resolve_tyexpr_to_adt_def_id(self_ty) != Some(want) {
                continue;
            }
            let Some(methods) = self.llbc.trait_impl_methods_of_def(impl_id) else {
                continue;
            };
            for method in methods {
                let Some(fid) = method.as_ref().and_then(|method| method.fn_id) else {
                    continue;
                };
                let Some(fd) = self.llbc.fn_by_id(fid) else {
                    continue;
                };
                if fd.item_meta.name_path_str().rsplit("::").next() != Some("default") {
                    continue;
                }
                return Some(self.assoc_fn_call_target(fd));
            }
        }
        None
    }

    /// Call target of an impl-owned function, matching `call_target_segments`
    /// for a direct call of `fd`.
    pub(in crate::front::mir) fn assoc_fn_call_target(&self, fd: &FunDecl) -> CallTarget {
        let method_hint = self.impl_method_owner(fd);
        let segments = if method_hint.is_none()
            && let Some((_, leaf)) = impl_method_owner_for_fundecl(self.llbc, fd)
        {
            spec_segments(self.llbc, fd, &leaf)
        } else {
            fd.item_meta
                .name_path_str()
                .split("::")
                .map(str::to_string)
                .collect()
        };
        let mut target = match method_hint {
            Some((owner_root, leaf, _)) => CallTarget::method(leaf, Some(owner_root)),
            None => CallTarget::FunctionPath {
                segments,
                resolved_path: None,
                fun_decl_id: None,
                generic_rust_args: Vec::new(),
                specialization: crate::parse::GraphSpecialization::Regular,
                is_closure_body: false,
            },
        };
        target = target.with_fun_decl_id(fd.def_id);
        target = stamp_call_target_fun_decl(target, self.llbc, fd);
        target
    }

    pub(in crate::front::mir) fn mem_slot(&self, local: Option<usize>) -> Option<MemSlot> {
        let local = local?;
        // Field-only `InteriorPtrRepr`: getattr/setattr on the dest's
        // parent (`rtype_getattr` / `rtype_setattr`). `MemSlot::Place`
        // recovers a recorded owner local and does not apply.
        if self.is_field_interior_local(local) {
            return Some(MemSlot::FieldInterior(local));
        }
        if let Some(place) = self.atomic_ref_place.get(&local).map(clone_place) {
            return Some(MemSlot::Place(place));
        }
        if self.index_elem_alias.contains_key(&local)
            && self.local_var.get(local).and_then(Option::as_ref).is_some()
        {
            return Some(MemSlot::Index(local));
        }
        None
    }

    /// The slot `mem::replace` / `swap` / `take` exchanges through `local`.
    /// A `&mut` GC local names the place it borrows on every path that
    /// reaches the call.
    fn exchange_slot(
        &self,
        mir_bb: usize,
        local: Option<usize>,
    ) -> Result<Option<MemSlot>, LowerError> {
        let Some(borrow) = local.filter(|local| {
            self.gc_mut_ref_locals.contains(*local) && !self.is_field_interior_local(*local)
        }) else {
            return Ok(self.mem_slot(local));
        };
        match self.borrow_referents.get(borrow).and_then(Option::as_ref) {
            Some(BorrowReferent::Conflict) => Err(merged_borrow_error(mir_bb, borrow)),
            Some(BorrowReferent::Place { place, locals }) => {
                if locals.is_empty() {
                    return Ok(Some(MemSlot::Place(place.clone())));
                }
                Ok(Some(MemSlot::CapturedPlace {
                    place: place.clone(),
                    locals: locals.clone(),
                }))
            }
            // One assignment: `atomic_ref_place` names the cell.
            Some(BorrowReferent::Cell) if self.reassigned_locals.contains(borrow) => {
                Ok(self.gc_mut_ref_cell_root(borrow).map(|root| MemSlot::Cell {
                    local: borrow,
                    root,
                }))
            }
            _ => Ok(self.mem_slot(local)),
        }
    }

    /// Run `f` with the values the locals of `slot` held at the borrow.
    fn with_slot_locals<T>(
        &mut self,
        mir_bb: usize,
        slot: &MemSlot,
        f: impl FnOnce(&mut Self) -> Result<T, LowerError>,
    ) -> Result<T, LowerError> {
        match slot {
            MemSlot::CapturedPlace { locals, .. } => self.with_captured_locals(mir_bb, locals, f),
            _ => f(self),
        }
    }

    /// `&mut *borrow` where `borrow` is itself `&mut place` is that place.
    /// A bare `Deref` that is not a field, an array element, or a raw word
    /// declines the graph (`emit_projection_write`).
    pub(in crate::front::mir) fn concrete_borrow_place(&self, mut place: Place) -> Place {
        for _ in 0..8 {
            let PlaceKind::Projection(inner, elem) = &place.kind else {
                break;
            };
            let ProjectionElem::Atom(name) = elem else {
                break;
            };
            if name != "Deref" {
                break;
            }
            let PlaceKind::Local(local) = inner.kind else {
                break;
            };
            let Some(next) = self.atomic_ref_place.get(&(local as usize)).cloned() else {
                break;
            };
            place = next;
        }
        place
    }

    /// `*p` that is not an `index_mut` element and not a reborrow of a field.
    pub(in crate::front::mir) fn bare_deref_place(&self, slot: &MemSlot) -> Option<Place> {
        let (MemSlot::Place(place) | MemSlot::CapturedPlace { place, .. }) = slot else {
            return None;
        };
        let place = self.concrete_borrow_place(place.clone());
        let PlaceKind::Projection(inner, elem) = &place.kind else {
            return None;
        };
        let ProjectionElem::Atom(name) = elem else {
            return None;
        };
        if name != "Deref" {
            return None;
        }
        let PlaceKind::Local(local) = inner.kind else {
            return None;
        };
        if self.index_elem_alias.contains_key(&(local as usize)) {
            return None;
        }
        Some(place)
    }

    /// One-word pointee: `raw_load` of the old value, then `raw_store` of
    /// `new`. `None` means the pointee is not one word and the call stays.
    pub(in crate::front::mir) fn exchange_deref_word(
        &mut self,
        mir_bb: usize,
        place: &Place,
        new_value: Variable,
    ) -> Result<Option<Variable>, LowerError> {
        // `*p` of a cell parameter exchanges the cell's `value` field.
        // Raw memory cannot hold the GC reference.
        if let Some(cell) = self.deref_cell_param_local(place)
            && let Some(root) = self.gc_mut_ref_cell_root(cell)
        {
            let base = self.defined_local(mir_bb, cell)?;
            let old = self.emit_gc_mut_ref_field_read(mir_bb, base.clone(), &root);
            let bb_id = self.emit_bb(mir_bb);
            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: None,
                kind: OpKind::FieldWrite {
                    base,
                    field: FieldDescriptor::new("value", Some(root)),
                    value: LinkArg::Value(new_value),
                    ty: ValueType::Ref(None),
                },
            });
            return Ok(Some(old));
        }
        let PlaceKind::Projection(inner, _) = &place.kind else {
            return Ok(None);
        };
        let Some((item_ty, itemsize, is_item_signed)) = self.raw_word_descr(&place.ty) else {
            return Ok(None);
        };
        let base = self.resolve_place(mir_bb, (**inner).clone())?;
        let bb_id = self.emit_bb(mir_bb);
        let offset = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(offset.clone()),
            kind: OpKind::ConstInt(0),
        });
        let old = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(old.clone()),
            kind: OpKind::RawLoad {
                base: base.clone(),
                offset: offset.clone(),
                item_ty: item_ty.clone(),
                itemsize,
                is_item_signed,
            },
        });
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: None,
            kind: OpKind::RawStore {
                base,
                offset,
                value: new_value,
                item_ty,
                itemsize,
                is_item_signed,
            },
        });
        Ok(Some(old))
    }

    /// Read `place`'s fields into a fresh aggregate, then store `new_value`'s
    /// fields over it. `Ok(None)` leaves the residual call.
    ///
    /// `rffi.py` `_get_structcopy_fn` copies an inline struct one field at a
    /// time. The offsets are Charon's `variant_layouts`, so a 16-byte enum
    /// (`Dynamic`'s `Union`) moves as those fields rather than one word.
    pub(in crate::front::mir) fn exchange_deref_aggregate(
        &mut self,
        mir_bb: usize,
        place: &Place,
        new_value: Variable,
        address: Option<Variable>,
    ) -> Result<Option<Variable>, LowerError> {
        let Some(old) = self.read_moved_aggregate(mir_bb, place, address.clone())? else {
            return Ok(None);
        };
        if !self.store_moved_aggregate(mir_bb, place, &new_value, address)? {
            return Ok(None);
        }
        Ok(Some(old))
    }

    pub(in crate::front::mir) fn read_moved_aggregate(
        &mut self,
        mir_bb: usize,
        place: &Place,
        address: Option<Variable>,
    ) -> Result<Option<Variable>, LowerError> {
        let Some(plan) = self.move_plan(&place.ty)? else {
            return Ok(None);
        };
        if !plan.arms.is_empty() {
            return self.copy_enum_switch(mir_bb, place, &plan, None, address);
        }
        let base = self.deref_base(mir_bb, place, address)?;
        let mut parts = Vec::with_capacity(plan.spans.len());
        for span in &plan.spans {
            parts.push(self.emit_span_read(mir_bb, &base, span));
        }
        Ok(Some(self.emit_span_aggregate(mir_bb, &plan, &parts)))
    }

    pub(in crate::front::mir) fn store_moved_aggregate(
        &mut self,
        mir_bb: usize,
        place: &Place,
        value: &Variable,
        address: Option<Variable>,
    ) -> Result<bool, LowerError> {
        // GC `Vec` / `Option<Vec>` field: copy the native 24-byte header
        // onto the parent (`InteriorPtrRepr` field-only `parentptrtype`).
        if let Some((base, container, field_ty)) =
            self.resolve_gc_header_field_dest(mir_bb, place)?
        {
            let _ = address;
            self.emit_gc_header_field_store(mir_bb, &base, container, value, &field_ty)?;
            return Ok(true);
        }
        let Some(plan) = self.move_plan(&place.ty)? else {
            return Ok(false);
        };
        if !plan.arms.is_empty() {
            self.copy_enum_switch(mir_bb, place, &plan, Some(value.clone()), address)?;
            return Ok(true);
        }
        let base = self.deref_base(mir_bb, place, address)?;
        for span in &plan.spans {
            let part = self.emit_span_read(mir_bb, value, span);
            self.emit_span_write(mir_bb, &base, span, part);
        }
        Ok(true)
    }

    /// Move `src` into `slot` when `slot` is the address of an inline
    /// aggregate at offset 0 (`Dynamic.__pos_0`, `HeldCell.0`).
    pub(in crate::front::mir) fn write_aggregate_into(
        &mut self,
        mir_bb: usize,
        slot: &Variable,
        plan: &MovePlan,
        src: &Variable,
    ) -> Result<(), LowerError> {
        if plan.arms.is_empty() {
            for span in &plan.spans {
                let part = self.emit_span_read(mir_bb, src, span);
                self.emit_span_write(mir_bb, slot, span, part);
            }
            return Ok(());
        }
        self.store_enum_variant(mir_bb, slot, src, plan)
    }

    /// Switch on `__discriminant` and copy that variant's fields into
    /// `slot`. One builder for an inline field store and for
    /// `copy_enum_switch`'s store.
    pub(in crate::front::mir) fn store_enum_variant(
        &mut self,
        mir_bb: usize,
        slot: &Variable,
        src: &Variable,
        plan: &MovePlan,
    ) -> Result<(), LowerError> {
        let discr = plan
            .spans
            .first()
            .expect("enum move plan carries __discriminant");
        let head = self.emit_bb(mir_bb);
        let tag = self.emit_span_read(mir_bb, src, discr);
        let join = self.graph.create_block();
        let mut links = Vec::with_capacity(plan.arms.len());
        for arm in &plan.arms {
            let arm_bb = self.graph.create_block();
            self.emit_block.set(mir_bb, arm_bb);
            for span in &arm.spans {
                let part = self.emit_span_read(mir_bb, src, span);
                self.emit_span_write(mir_bb, slot, span, part);
            }
            self.emit_span_write(mir_bb, slot, discr, tag.clone());
            self.graph.set_goto(arm_bb, join, Vec::new());
            links.push(
                Link::from_variables(
                    &self.graph,
                    Vec::new(),
                    arm_bb,
                    Some(ExitCase::Const(ConstValue::Int(arm.discr))),
                )
                .with_prevblock(head)
                .with_llexitcase_from_exitcase(),
            );
        }
        self.graph.block_mut(head).exitswitch = Some(ExitSwitch::Value(tag));
        self.graph.closeblock(head, links);
        self.emit_block.set(mir_bb, join);
        Ok(())
    }

    pub(in crate::front::mir) fn struct_field_offset_from_payload(
        &self,
        base_ty: &TyRef,
        payload: &serde_json::Value,
    ) -> Result<Option<u64>, LowerError> {
        let Some((variant_idx, field_idx)) = indexed_field_parts(payload) else {
            return Ok(None);
        };
        if variant_idx.is_some() {
            return Ok(None);
        }
        let Some(type_id) = self.field_base_adt(base_ty).and_then(type_decl_ref_adt_id) else {
            return Ok(None);
        };
        let Some(td) = self.llbc.type_by_id(type_id) else {
            return Ok(None);
        };
        let target = crate::front::mir::consteval::layout_target();
        if let Some(off) = td
            .layout_for_target(self.llbc, &target)?
            .and_then(|layout| layout.struct_field_offset(field_idx))
        {
            return Ok(Some(off));
        }
        // A generic `repr(C)` decl can leave every field offset
        // unresolved (`TypeDecl::layout_for_target` has no row for the
        // field). `llmemory.offsetof` of that instantiation is
        // [`repr_c_struct_field_offset`] with the place's type arguments
        // ([`adt_node_type_subst`]), the same walk
        // [`Lowering::inline_substruct_field_offset`] uses for a
        // classdef-less `repr(C)` pointee. A decl that is not `repr(C)`
        // stays `None`.
        let Some(node) = tyref_node(base_ty, self.llbc) else {
            return Ok(None);
        };
        let Some(node) = strip_ty_wrappers(node, self.llbc) else {
            return Ok(None);
        };
        let node = type_node_peel_aliases(node, self.llbc).unwrap_or(node);
        let subst = adt_node_type_subst(node, self.llbc);
        Ok(repr_c_struct_field_offset(self.llbc, td, &subst, field_idx))
    }

    /// Whole-enum move: switch on `__discriminant`, then copy that
    /// variant's fields. `new_value` stores into `place`; `None` reads
    /// `place` and returns the join phi.
    pub(in crate::front::mir) fn copy_enum_switch(
        &mut self,
        mir_bb: usize,
        place: &Place,
        plan: &MovePlan,
        new_value: Option<Variable>,
        address: Option<Variable>,
    ) -> Result<Option<Variable>, LowerError> {
        if new_value.is_some() {
            let slot = self.deref_base(mir_bb, place, address)?;
            let src = new_value.expect("enum store has a source");
            self.store_enum_variant(mir_bb, &slot, &src, plan)?;
            return Ok(None);
        }
        let discr = plan
            .spans
            .first()
            .expect("enum move plan carries __discriminant");
        let head = self.emit_bb(mir_bb);
        let slot = self.deref_base(mir_bb, place, address)?;
        let tag = self.emit_span_read(mir_bb, &slot, discr);
        let (join, vars) = self.graph.create_block_with_arg_vars(1);
        let phi = vars.into_iter().next().expect("enum move phi");
        let mut links = Vec::with_capacity(plan.arms.len());
        for arm in &plan.arms {
            let arm_bb = self.graph.create_block();
            self.emit_block.set(mir_bb, arm_bb);
            let mut parts = Vec::with_capacity(1 + arm.spans.len());
            parts.push(tag.clone());
            for span in &arm.spans {
                parts.push(self.emit_span_read(mir_bb, &slot, span));
            }
            let mut spans = Vec::with_capacity(parts.len());
            spans.push(discr.clone());
            spans.extend(arm.spans.iter().cloned());
            let agg_plan = MovePlan {
                ctor_id: plan.ctor_id,
                spans,
                arms: Vec::new(),
            };
            let agg = self.emit_span_aggregate(mir_bb, &agg_plan, &parts);
            self.graph.set_goto(arm_bb, join, vec![agg]);
            links.push(
                Link::from_variables(
                    &self.graph,
                    Vec::new(),
                    arm_bb,
                    Some(ExitCase::Const(ConstValue::Int(arm.discr))),
                )
                .with_prevblock(head)
                .with_llexitcase_from_exitcase(),
            );
        }
        self.graph.block_mut(head).exitswitch = Some(ExitSwitch::Value(tag));
        self.graph.closeblock(head, links);
        self.emit_block.set(mir_bb, join);
        Ok(Some(phi))
    }

    pub(in crate::front::mir) fn deref_base(
        &mut self,
        mir_bb: usize,
        place: &Place,
        address: Option<Variable>,
    ) -> Result<Variable, LowerError> {
        let PlaceKind::Projection(inner, _) = &place.kind else {
            return Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: aggregate exchange place is not a deref"
            )));
        };
        // `&*p` aliases `p`. The `&mut` argument's own variable is that
        // address; the inner local is not live in the replace block.
        if let PlaceKind::Local(i) = &inner.kind
            && self
                .local_var
                .get(*i as usize)
                .and_then(|var| var.as_ref())
                .is_none()
            && let Some(address) = address
        {
            return Ok(address);
        }
        self.resolve_place(mir_bb, (**inner).clone())
    }

    /// Charon fields of a multi-word inline value. A transparent newtype
    /// (`Dynamic` over `Union`) contributes the inner type's fields. A
    /// struct field and an enum field are both `getfield`/`setfield`.
    /// Overlapping enum fields keep the wider span. A wide JIT tag must
    /// not swallow the payload that sits in the next bytes.
    pub(in crate::front::mir) fn move_plan(
        &self,
        ty: &TyRef,
    ) -> Result<Option<MovePlan>, LowerError> {
        let Some(id) = self.tyref_adt_def_id(ty) else {
            return Ok(None);
        };
        let Some(td) = self.llbc.type_by_id(id) else {
            return Ok(None);
        };
        if td.published_struct_copy {
            return Ok(None);
        }
        let target = crate::front::mir::consteval::layout_target();
        let Some(layout) = td.layout_for_target(self.llbc, &target)? else {
            return Ok(None);
        };
        let Some(size) = layout.size else {
            return Ok(None);
        };
        if size <= 8 {
            return Ok(None);
        }
        match &td.kind {
            TypeDeclKind::Struct(fields) => {
                if td.is_repr_transparent() && fields.len() == 1 {
                    return self.move_plan(&fields[0].ty);
                }
                let name_path = td.item_meta.name_path_str();
                let owner = class_identity_spelling(&name_path, self.tombstoned_leaves);
                let owner_id =
                    majit_ir::descr::StructId::from_canonical(&strip_crate_prefix(&name_path));
                let mut spans = Vec::with_capacity(fields.len());
                for (i, field) in fields.iter().enumerate() {
                    let Some(offset) = layout.struct_field_offset(i) else {
                        return Ok(None);
                    };
                    // `rffi.py` `_get_structcopy_fn.copyfn` copies a
                    // ContainerType field by recursing into its leaves.
                    // A nested container has no recursive plan yet, so
                    // the whole type is declined. Proven scalars stay
                    // one span (`struct_field_span_raw`).
                    let Some((_, itemsize, _)) = self.struct_field_span_raw(&field.ty)? else {
                        return Ok(None);
                    };
                    if itemsize == 0 || itemsize > 8 {
                        return Ok(None);
                    }
                    let name = field
                        .name
                        .clone()
                        .unwrap_or_else(|| majit_charon_reader::ullbc::positional_field_name(i));
                    let value_ty = self.value_type_of(&field.ty);
                    spans.push(MoveSpan {
                        offset,
                        bytes: itemsize,
                        kind: SpanKind::Field {
                            name,
                            owner: owner.clone(),
                            owner_id,
                            ty: value_ty,
                        },
                    });
                }
                if spans.is_empty() {
                    return Ok(None);
                }
                Ok(Some(MovePlan {
                    ctor_id: id,
                    spans,
                    arms: Vec::new(),
                }))
            }
            TypeDeclKind::Enum(variants) => {
                let name_path = td.item_meta.name_path_str();
                let leaf = class_identity_spelling(&name_path, self.tombstoned_leaves);
                let canon = strip_crate_prefix(&name_path);
                let base_id = majit_ir::descr::StructId::from_canonical(&canon);
                // A union payload has no single kind (`rclass.py` never
                // bit-copies a pointer into an int). The move is a switch
                // on `__discriminant` and a typed copy of the live variant.
                let (Some(disc_offset), Some(int_ty)) =
                    (layout.discriminant_offset(), layout.discriminant_int_type())
                else {
                    return Ok(None);
                };
                let itemsize = int_type_byte_width(int_ty) as usize;
                if itemsize == 0 || itemsize > 8 {
                    return Ok(None);
                }
                let signed = int_ty.starts_with('i');
                let item_ty = if signed {
                    ValueType::Int
                } else {
                    ValueType::Unsigned
                };
                let discr = MoveSpan {
                    offset: disc_offset,
                    bytes: itemsize,
                    kind: SpanKind::Field {
                        name: "__discriminant".to_string(),
                        owner: leaf.clone(),
                        owner_id: base_id,
                        ty: item_ty,
                    },
                };
                let mut arms = Vec::with_capacity(variants.len());
                for (vidx, variant) in variants.iter().enumerate() {
                    let Some(discr_value) = variant.discriminant_i64() else {
                        return Ok(None);
                    };
                    let variant_owner = format!("{leaf}::{}", variant.name);
                    let inst_adt = tyref_adt_map(ty, self.llbc);
                    let variant_id = concrete_adt_struct_id(
                        majit_ir::descr::StructId::from_canonical(&format!(
                            "{canon}::{}",
                            variant.name
                        )),
                        inst_adt,
                        self.llbc,
                        self.tombstoned_leaves,
                    );
                    let inst_args = inst_adt
                        .map(|adt| render_adt_type_args(adt, self.llbc, 0, self.tombstoned_leaves))
                        .unwrap_or_default();
                    ensure_enum_variant_instance_layout(
                        self.llbc,
                        td,
                        vidx,
                        &inst_args,
                        inst_adt,
                        Some(ty),
                        variant_id,
                        self.tombstoned_leaves,
                        self.gc_struct_ids,
                        &self.raw_alloc_flavor_structs,
                        &self.struct_layouts,
                        self.struct_fields,
                    )?;
                    let mut candidates: Vec<MoveSpan> = Vec::new();
                    for (i, field) in variant.fields.iter().enumerate() {
                        let Some(offset) = layout.field_offset(vidx, i) else {
                            return Ok(None);
                        };
                        let Some((_, itemsize, _)) = self.span_raw_for_ty(&field.ty)? else {
                            return Ok(None);
                        };
                        if itemsize == 0 {
                            continue;
                        }
                        if itemsize > 8 {
                            return Ok(None);
                        }
                        let name = field.name.clone().unwrap_or_else(|| {
                            majit_charon_reader::ullbc::positional_field_name(i)
                        });
                        let value_ty = self.value_type_of(&field.ty);
                        candidates.push(MoveSpan {
                            offset,
                            bytes: itemsize,
                            kind: SpanKind::Field {
                                name,
                                owner: variant_owner.clone(),
                                owner_id: variant_id,
                                ty: value_ty,
                            },
                        });
                    }
                    candidates.sort_by(|left, right| {
                        left.offset
                            .cmp(&right.offset)
                            .then(right.bytes.cmp(&left.bytes))
                    });
                    let mut arm_spans: Vec<MoveSpan> = Vec::new();
                    for candidate in candidates {
                        let start = candidate.offset;
                        let end = start + candidate.bytes as u64;
                        let overlaps = arm_spans.iter().any(|kept| {
                            let kept_end = kept.offset + kept.bytes as u64;
                            start < kept_end && kept.offset < end
                        });
                        if !overlaps {
                            arm_spans.push(candidate);
                        }
                    }
                    arms.push(EnumMoveArm {
                        discr: discr_value,
                        spans: arm_spans,
                    });
                }
                if arms.is_empty() {
                    return Ok(None);
                }
                Ok(Some(MovePlan {
                    ctor_id: id,
                    spans: vec![discr],
                    arms,
                }))
            }
            _ => Ok(None),
        }
    }

    /// Dest is a GC `Vec<one-word>` or `Option<Vec<one-word>>` field.
    /// The container descriptor is the parent field (`InteriorPtrRepr`).
    /// The Variable is the GC parent, never a materialized field address.
    fn resolve_gc_header_field_dest(
        &mut self,
        mir_bb: usize,
        place: &Place,
    ) -> Result<Option<(Variable, FieldDescriptor, TyRef)>, LowerError> {
        let field_place = match &place.kind {
            PlaceKind::Projection(inner, ProjectionElem::Atom(name)) if name == "Deref" => {
                inner.as_ref()
            }
            _ => place,
        };
        if let PlaceKind::Projection(inner, ProjectionElem::Tagged(elem)) = &field_place.kind
            && let Some(field_payload) = elem.as_object().and_then(|m| m.get("Field"))
            && container_declared_gc(
                &inner.ty,
                self.llbc,
                self.gc_struct_ids,
                self.immutable_fields,
                &self.raw_alloc_flavor_structs,
            ) == Some(true)
            && let Some((owner_root, field_name, field_ty, owner_id, host_index)) =
                self.resolve_adt_field(&inner.ty, field_payload)?
            && (tyref_rust_vec_item_kind(&field_ty, self.llbc).is_some()
                || tyref_is_option_of_inline_vec(&field_ty, self.llbc)
                || tyref_rust_vec_item_kind(&place.ty, self.llbc).is_some()
                || tyref_is_option_of_inline_vec(&place.ty, self.llbc))
        {
            let field = FieldDescriptor::new(field_name, Some(owner_root))
                .with_owner_id(owner_id)
                .with_owner_declared_gc(Some(true))
                .with_host_index(host_index)
                .with_inline_vec(true);
            let ty = if tyref_rust_vec_item_kind(&field_ty, self.llbc).is_some()
                || tyref_is_option_of_inline_vec(&field_ty, self.llbc)
            {
                field_ty
            } else {
                clone_tyref(&place.ty)
            };
            let base = self.resolve_place(mir_bb, (**inner).clone())?;
            return Ok(Some((base, field, ty)));
        }
        if let PlaceKind::Local(i) = &field_place.kind
            && let Some(var) = self
                .local_var
                .get(*i as usize)
                .and_then(|slot| slot.as_ref())
                .and_then(|v| v.one().ok())
            && let Some((base, field)) = Self::field_read_producer(&self.graph, &var)
            && field.owner_declared_gc == Some(true)
            && (tyref_rust_vec_item_kind(&place.ty, self.llbc).is_some()
                || tyref_is_option_of_inline_vec(&place.ty, self.llbc))
        {
            return Ok(Some((
                base,
                field.with_inline_vec(true),
                clone_tyref(&place.ty),
            )));
        }
        Ok(None)
    }

    /// Replace constructor FieldWrites of GC `Vec` / `Option<Vec>` with
    /// native 24-byte header stores (`InteriorPtrRepr` parent leaves).
    pub(in crate::front::mir) fn rewrite_gc_header_ctor_stores(
        &mut self,
        mir_bb: usize,
        dest_ty: &TyRef,
        res: &Variable,
    ) -> Result<(), LowerError> {
        if container_declared_gc(
            dest_ty,
            self.llbc,
            self.gc_struct_ids,
            self.immutable_fields,
            &self.raw_alloc_flavor_structs,
        ) != Some(true)
        {
            return Ok(());
        }
        let bb_id = self.emit_bb(mir_bb);
        let mut rewrites: Vec<(usize, FieldDescriptor, Variable, TyRef)> = Vec::new();
        for (i, op) in self.graph.block(bb_id).operations.iter().enumerate() {
            let OpKind::FieldWrite {
                base, field, value, ..
            } = &op.kind
            else {
                continue;
            };
            if base != res {
                continue;
            }
            let LinkArg::Value(src) = value else {
                continue;
            };
            let Some(decl) = self.named_field_decl(dest_ty, &field.name) else {
                continue;
            };
            if tyref_inline_rust_vec_item_kind(&decl.ty, self.llbc).is_none()
                && !tyref_is_option_of_inline_vec(&decl.ty, self.llbc)
            {
                continue;
            }
            rewrites.push((i, field.clone(), src.clone(), clone_tyref(&decl.ty)));
        }
        for (i, _, _, _) in rewrites.iter().rev() {
            self.graph.block_mut(bb_id).operations.remove(*i);
        }
        for (_, field, src, field_ty) in rewrites {
            let mut field = field;
            field.owner_declared_gc = Some(true);
            field.inline_vec = true;
            field.taken_by_address = false;
            self.emit_gc_header_field_store(mir_bb, res, field, &src, &field_ty)?;
        }
        Ok(())
    }

    /// Store a JIT-local `Vec` / tagged `Option<Vec>` into a GC field as
    /// the native 24-byte cap-niched header (`vec_layout::probe`).
    pub(in crate::front::mir) fn emit_gc_header_field_store(
        &mut self,
        mir_bb: usize,
        dest_base: &Variable,
        dest_field: FieldDescriptor,
        src: &Variable,
        field_ty: &TyRef,
    ) -> Result<(), LowerError> {
        if tyref_is_option_of_inline_vec(field_ty, self.llbc) {
            self.emit_gc_option_vec_field_store(mir_bb, dest_base, dest_field, src, field_ty)
        } else {
            self.emit_gc_vec_field_store(mir_bb, dest_base, dest_field, src);
            Ok(())
        }
    }

    fn emit_gc_vec_field_store(
        &mut self,
        mir_bb: usize,
        dest_base: &Variable,
        dest_field: FieldDescriptor,
        src: &Variable,
    ) {
        let (cap, buf, len) = self.load_vec_header_words(mir_bb, src);
        self.store_vec_header_words(mir_bb, dest_base, dest_field, cap, buf, len);
    }

    fn emit_gc_option_vec_field_store(
        &mut self,
        mir_bb: usize,
        dest_base: &Variable,
        dest_field: FieldDescriptor,
        src: &Variable,
        field_ty: &TyRef,
    ) -> Result<(), LowerError> {
        let source_header =
            gc_parent_inline_vec_field_var(&self.graph, src).unwrap_or_else(|| src.clone());
        let native_src = Self::field_read_producer(&self.graph, &source_header)
            .filter(|(_, field)| field.owner_declared_gc == Some(true) && field.vec_part.is_none());
        let tag = self.raw_enum_host_tag(field_ty)?.ok_or_else(|| {
            LowerError::Unsupported("native Option<Vec> field has no niche layout".into())
        })?;
        let none_word = crate::front::host_layout::host_tag_value_for_variant(&tag, 0)
            .unwrap_or(0)
            .min(u128::from(u64::MAX)) as u64;
        // A native None initializes only the niche word. Do not read its
        // inactive buffer/length payload, especially not as a GC reference.
        let local_tag = if let Some((base, field)) = &native_src {
            let is_some = self
                .graph
                .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
            self.emit_option_field_is_some(
                mir_bb,
                base.clone(),
                field.clone(),
                crate::model::VecFieldPart::OptionCap,
                false,
                is_some.clone(),
            );
            is_some
        } else {
            self.emit_local_option_vec_tag(mir_bb, src.clone(), field_ty)
        };
        let head = self.emit_bb(mir_bb);
        let none_bb = self.graph.create_block();
        let some_bb = self.graph.create_block();
        let join = self.graph.create_block();
        self.emit_block.set(mir_bb, none_bb);
        let none_cap = self
            .graph
            .push_op_var(none_bb, OpKind::ConstUInt(none_word), true)
            .expect("None cap niche");
        let zero = self
            .graph
            .push_op_var(none_bb, OpKind::ConstUInt(0), true)
            .expect("None zero word");
        self.store_vec_header_words(
            mir_bb,
            dest_base,
            dest_field.clone(),
            none_cap,
            zero.clone(),
            zero,
        );
        self.graph.set_goto(none_bb, join, Vec::new());
        self.emit_block.set(mir_bb, some_bb);
        if let Some((base, field)) = native_src {
            let (cap, buf, len) = self.load_inline_vec_field_words(mir_bb, &base, field);
            self.store_vec_header_words(mir_bb, dest_base, dest_field, cap, buf, len);
        } else {
            let header = self.emit_option_some_vec_header(mir_bb, src, field_ty);
            self.emit_gc_vec_field_store(mir_bb, dest_base, dest_field, &header);
        }
        self.graph.set_goto(some_bb, join, Vec::new());
        self.graph
            .set_branch(head, local_tag, some_bb, Vec::new(), none_bb, Vec::new());
        self.emit_block.set(mir_bb, join);
        Ok(())
    }

    /// `Some` payload of a JIT-local `Option<Vec>`: the Vec header address
    /// (`RustVecRepr`). One-word items hold that address as the Option word;
    /// the tagged shell of other items holds it in `__pos_0`.
    fn emit_option_some_vec_header(
        &mut self,
        mir_bb: usize,
        src: &Variable,
        field_ty: &TyRef,
    ) -> Variable {
        if let Some(header) = self.recast_option_vec_word(mir_bb, src.clone(), field_ty) {
            return header;
        }
        let owner = self
            .tyref_adt_class_root(field_ty)
            .map(|root| format!("{root}::Some"));
        let owner_id = owner
            .as_deref()
            .map(majit_ir::descr::StructId::from_canonical);
        let bb_id = self.emit_bb(mir_bb);
        self.graph
            .push_op_var(
                bb_id,
                OpKind::FieldRead {
                    base: src.clone(),
                    field: FieldDescriptor::new("__pos_0", owner)
                        .with_owner_id(owner_id)
                        .with_owner_declared_gc(Some(false)),
                    ty: ValueType::Int,
                    pure: true,
                },
                true,
            )
            .expect("Option Some Vec header")
    }

    fn load_vec_header_words(
        &mut self,
        mir_bb: usize,
        src: &Variable,
    ) -> (Variable, Variable, Variable) {
        if let Some((src_base, src_field)) = Self::field_read_producer(&self.graph, src)
            && src_field.vec_part.is_none()
            && (src_field.inline_vec || src_field.owner_declared_gc == Some(true))
        {
            return self.load_inline_vec_field_words(mir_bb, &src_base, src_field);
        }
        let layout = crate::vec_layout::probe();
        let cap = self.emit_vec_header_word(mir_bb, src, layout.cap_offset);
        let bb_id = self.emit_bb(mir_bb);
        let buf =
            retarget_vec_operand(&mut self.graph, bb_id, src, crate::model::VecFieldPart::Buf);
        let len =
            retarget_vec_operand(&mut self.graph, bb_id, src, crate::model::VecFieldPart::Len);
        (cap, buf, len)
    }

    fn load_inline_vec_field_words(
        &mut self,
        mir_bb: usize,
        src_base: &Variable,
        src_field: FieldDescriptor,
    ) -> (Variable, Variable, Variable) {
        let bb_id = self.emit_bb(mir_bb);
        let cap = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        let mut cap_field = src_field
            .clone()
            .with_taken_by_address(false)
            .with_vec_part(crate::model::VecFieldPart::Cap);
        cap_field.inline_vec = false;
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(cap.clone()),
            kind: OpKind::FieldRead {
                base: src_base.clone(),
                field: cap_field,
                ty: ValueType::Int,
                pure: false,
            },
        });
        let buf =
            self.emit_vec_part_read(bb_id, src_base, &src_field, crate::model::VecFieldPart::Buf);
        let len =
            self.emit_vec_part_read(bb_id, src_base, &src_field, crate::model::VecFieldPart::Len);
        (cap, buf, len)
    }

    fn emit_vec_part_read(
        &mut self,
        bb_id: crate::model::BlockId,
        base: &Variable,
        field: &FieldDescriptor,
        part: crate::model::VecFieldPart,
    ) -> Variable {
        let ty = ValueType::Int;
        let res = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(res.clone()),
            kind: OpKind::FieldRead {
                base: base.clone(),
                field: field
                    .clone()
                    .with_taken_by_address(false)
                    .with_vec_part(part),
                ty,
                pure: false,
            },
        });
        res
    }

    fn emit_vec_header_word(
        &mut self,
        mir_bb: usize,
        header: &Variable,
        offset: usize,
    ) -> Variable {
        let off = self.emit_i64(mir_bb, offset as i64);
        self.emit_raw_tag_load(
            mir_bb,
            header.clone(),
            off,
            crate::layout::target_word_size(),
        )
    }

    fn store_vec_header_words(
        &mut self,
        mir_bb: usize,
        dest_base: &Variable,
        dest_field: FieldDescriptor,
        cap: Variable,
        buf: Variable,
        len: Variable,
    ) {
        let bb_id = self.emit_bb(mir_bb);
        let mut cap_field = dest_field
            .clone()
            .with_taken_by_address(false)
            .with_vec_part(crate::model::VecFieldPart::Cap);
        cap_field.inline_vec = false;
        let buf_field = dest_field
            .clone()
            .with_taken_by_address(false)
            .with_vec_part(crate::model::VecFieldPart::Buf);
        let len_field = dest_field
            .with_taken_by_address(false)
            .with_vec_part(crate::model::VecFieldPart::Len);
        for (field, value, ty) in [
            (cap_field, cap, ValueType::Int),
            (buf_field, buf, ValueType::Int),
            (len_field, len, ValueType::Int),
        ] {
            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: None,
                kind: OpKind::FieldWrite {
                    base: dest_base.clone(),
                    field,
                    value: crate::model::LinkArg::Value(value),
                    ty,
                },
            });
        }
    }

    pub(in crate::front::mir) fn emit_span_read(
        &mut self,
        mir_bb: usize,
        base: &Variable,
        span: &MoveSpan,
    ) -> Variable {
        let bb_id = self.emit_bb(mir_bb);
        let SpanKind::Field {
            name,
            owner,
            owner_id,
            ty,
        } = &span.kind;
        let result = self
            .graph
            .alloc_value_var_with_type(concretetype_for_field(ty));
        stamp_int_type(&result, ty);
        let kind = OpKind::FieldRead {
            base: base.clone(),
            field: crate::model::FieldDescriptor::new(name.clone(), Some(owner.clone()))
                .with_owner_id(Some(*owner_id)),
            ty: ty.clone(),
            pure: false,
        };
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(result.clone()),
            kind,
        });
        result
    }

    pub(in crate::front::mir) fn emit_span_write(
        &mut self,
        mir_bb: usize,
        base: &Variable,
        span: &MoveSpan,
        value: Variable,
    ) {
        let bb_id = self.emit_bb(mir_bb);
        let SpanKind::Field {
            name,
            owner,
            owner_id,
            ty,
        } = &span.kind;
        let value = self.coerce_gcref_null_store(
            bb_id,
            owner,
            name,
            Some(ty),
            crate::model::LinkArg::Value(value),
        );
        let value = field_store_link_arg(value, ty);
        let kind = OpKind::FieldWrite {
            base: base.clone(),
            field: crate::model::FieldDescriptor::new(name.clone(), Some(owner.clone()))
                .with_owner_id(Some(*owner_id)),
            value,
            ty: ty.clone(),
        };
        self.graph
            .block_mut(bb_id)
            .operations
            .push(SpaceOperation { result: None, kind });
    }

    /// Owner and declared type a by-value struct leaf is recast against.
    ///
    /// A non-dotted leaf's type is [`struct_decl_field_ty`]. The nested
    /// owner is tried first when the leaf is that struct's own field and
    /// the container field's offset is known; the container owner follows
    /// when it is a different struct. `None` leaves the value unchanged:
    /// the container is not a `GcArray` ITEM, or the leaf is not a pointer
    /// word (`rdict.py` `recast_key` / `recast_value`, `llops.convertvar`;
    /// `annlowlevel.py` `cast_instance_to_gcref`,
    /// `cast_instance_to_base_ptr`, `LLStrEntry`).
    fn inlined_struct_leaf_recast_site(
        &self,
        nested: &TypeDecl,
        instantiated: &TyRef,
        leaf: &crate::model::InlineLeaf,
        container_owner: Option<&str>,
        from_substruct: bool,
    ) -> Option<(String, TyRef)> {
        if leaf.field.name.contains('.') {
            return None;
        }
        let field_ty = struct_decl_field_ty(nested, instantiated, &leaf.field.name, self.llbc)?;
        let nested_owner = struct_copy_owner_keys(nested, self.tombstoned_leaves).0;
        let direct =
            from_substruct && leaf.field.owner_root.as_deref() == Some(nested_owner.as_str());
        if direct
            && self
                .gcarray_item_field_word(&nested_owner, &[&field_ty])
                .is_some()
        {
            return Some((nested_owner, field_ty));
        }
        if let Some(owner) = container_owner {
            if (!direct || owner != nested_owner)
                && self.gcarray_item_field_word(owner, &[&field_ty]).is_some()
            {
                return Some((owner.to_string(), field_ty));
            }
        }
        None
    }

    /// Copy `src` into `dest` one inner leaf at a time: every read, then
    /// every write (`llmemory.py` `_reccopy_lazy`).
    ///
    /// `src` is the inlined struct value; `dest` is the outer object.
    /// Reads use the inner struct's relative leaf descriptors. A
    /// `_first_struct` hop (`lltype.py` `Struct._first_struct`: declared
    /// field 0 at ABI offset 0) keeps that inner descr on the write
    /// (`heaptracker.all_fielddescrs` / `Transformer.zero_contents`: the
    /// outer object is an inner object at that address). A later nested
    /// field, a field 0 that moved off offset 0, or an unknown offset
    /// writes `{field}.{leaf}` on the container (`nest_inline_leaf`);
    /// `nested_struct_leaf` sums enclosing offsets.
    /// A pointer leaf of a `GcArray` ITEM is recast before that write
    /// (`rdict.py` `recast_key` / `recast_value`; `annlowlevel.py`
    /// `cast_instance_to_gcref`, `cast_instance_to_base_ptr`, `LLStrEntry`).
    pub(in crate::front::mir) fn emit_inlined_struct_leaf_copy(
        &mut self,
        mir_bb: usize,
        dest: &Variable,
        src: &Variable,
        nested: &TypeDecl,
        dest_ty: &TyRef,
        container_field: &FieldDescriptor,
        at_offset_zero: bool,
        from_substruct: bool,
    ) -> Result<(), LowerError> {
        let leaves = self.by_value_struct_leaves(nested, dest_ty)?;
        let bb_id = self.emit_bb(mir_bb);
        let mut steps = Vec::with_capacity(leaves.len());
        for leaf in leaves {
            let read = self
                .graph
                .alloc_value_var_with_type(concretetype_for_field(&leaf.ty));
            stamp_int_type(&read, &leaf.ty);
            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: Some(read.clone()),
                kind: OpKind::FieldRead {
                    base: src.clone(),
                    field: leaf.field.clone(),
                    ty: leaf.ty.clone(),
                    pure: false,
                },
            });
            steps.push((leaf, read));
        }
        for (leaf, read) in steps {
            let cell_slot = leaf.field.name == "value"
                && leaf.field.owner_root.as_deref().is_some_and(|owner| {
                    owner == "cell::UnsafeCell"
                        || owner.ends_with("::UnsafeCell")
                        || owner == "cell::Cell"
                        || owner.ends_with("::cell::Cell")
                });
            let read = field_store_value(read, &leaf.ty);
            let write_field = if cell_slot {
                container_field.clone()
            } else {
                container_leaf_descriptor(container_field, at_offset_zero, 0, &leaf)
            };
            let value = if let Some((owner, field_ty)) = self.inlined_struct_leaf_recast_site(
                nested,
                dest_ty,
                &leaf,
                container_field.owner_root.as_deref(),
                from_substruct,
            ) {
                self.recast_gcarray_item_field_store(
                    bb_id,
                    &owner,
                    &[&field_ty],
                    LinkArg::Value(read),
                )
            } else {
                LinkArg::Value(read)
            };
            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: None,
                kind: OpKind::FieldWrite {
                    base: dest.clone(),
                    field: write_field,
                    value,
                    ty: leaf.ty,
                },
            });
        }
        Ok(())
    }

    /// `container_ty` is the `lltype.Struct` inlined as a `GcArray` ITEM
    /// (`struct_root_template_is_gcarray_item`). The bool is that test
    /// alone (`array_tail_gcarray_item_ptr_lltype`); the pointer is not
    /// recast.
    pub(in crate::front::mir) fn container_ty_is_gcarray_item(&self, container_ty: &TyRef) -> bool {
        let Some(root) = tyref_class_root_with(container_ty, self.llbc, self.tombstoned_leaves)
        else {
            return false;
        };
        self.array_tail_gcarray_item_ptr_lltype(&root, container_ty)
            .0
    }

    /// Sub-struct pointer of one inlined field of a non-item `container_ty`.
    ///
    /// A `GcArray` item is `(array, index)` (`rptr.py`
    /// `InteriorPtrRepr.rtype_getattr`) and is returned unchanged.
    /// Offset 0 keeps the container pointer (`Transformer.zero_contents`).
    /// A nonzero offset is `cast_ptr_to_int` plus the byte add
    /// (`jtransform.py` `rewrite_op_direct_ptradd`, raw-only, result
    /// Signed). An unknown offset keeps the container pointer; the caller
    /// spells the leaves on it (`nest_inline_leaf`).
    pub(in crate::front::mir) fn emit_inlined_struct_substruct_ptr(
        &mut self,
        mir_bb: usize,
        base: Variable,
        container_ty: &TyRef,
        field_payload: &serde_json::Value,
    ) -> Result<(Variable, Option<u64>), LowerError> {
        if self.ty_scan_is_item(container_ty) {
            return Ok((base, None));
        }
        let offset = self.struct_field_offset_from_payload(container_ty, field_payload)?;
        let sub = match offset {
            Some(0) | None => base,
            Some(n) => {
                let bb_id = self.emit_bb(mir_bb);
                let addr = push_cast_ptr_to_int(&mut self.graph, bb_id, base);
                self.array_items_int_operand(bb_id, addr, n)
            }
        };
        Ok((sub, offset))
    }

    /// `base` is the interior address of a `GcArray` item, not the
    /// `Interior` object (`rptr.py` `InteriorPtrRepr`).
    ///
    /// `direct_ptradd` and the 2-arg `cast_int_to_ptr` stamp Signed
    /// (`history.getkind` of a raw `Ptr`). The 1-arg form is
    /// `ann_cast_int_to_ptr` → `SomePtr(GCREF)` while the cell is still
    /// Unknown; unpacking that word FieldReads `Interior.ptr` and
    /// `promote_gc_field_bases` walks the address.
    fn gcarray_item_base_is_address(&self, base: &Variable) -> bool {
        if crate::model::FunctionGraph::concretetype_of(base) == crate::model::ConcreteType::Signed
        {
            return true;
        }
        let Some((block_id, idx)) = resolve_to_producer_op(&self.graph, base) else {
            return false;
        };
        let Some(op) = self
            .graph
            .blocks
            .iter()
            .find(|block| block.id == block_id)
            .and_then(|block| block.operations.get(idx))
        else {
            return false;
        };
        let OpKind::Call { target, .. } = &op.kind else {
            return false;
        };
        let CallTarget::FunctionPath { segments, .. } = target else {
            return false;
        };
        segments.last().map(String::as_str) == Some("cast_int_to_ptr")
    }

    /// Read counterpart of [`Self::emit_inlined_struct_leaf_copy`].
    ///
    /// `base` is the `GcArray` ITEM pointer. The result is a by-value
    /// struct built the way an `Rvalue::Aggregate` is: an empty
    /// constructor, then one store per leaf (`emit_span_aggregate`).
    /// A `GcArray` item is `(array, index)`: each leaf is
    /// `getinteriorfield` (`rptr.py` `InteriorPtrRepr.rtype_getattr`,
    /// `jtransform.py` `rewrite_op_getinteriorfield`). `container_path`
    /// is the field names from the ITEM down to this struct; the descr
    /// name joins it with the leaf. A Signed base is
    /// the address integer of a raw `Struct` (`history.getkind`); its
    /// leaves are `getfield_raw`, and that address is not put on the ref
    /// bank. Any other container is `getfield` on the sub-struct pointer
    /// (`PtrRepr.rtype_getattr`). A `_first_struct` hop (`lltype.py`
    /// `Struct._first_struct`: declared field 0 at ABI offset 0;
    /// `host_index == Some((0, 0))` as in
    /// `gc_instance_first_struct_parent_root`) keeps the inner leaf
    /// descriptor (`heaptracker.all_fielddescrs`) and marks the read as a
    /// deref of that pointer. A known nonzero offset still reads inner
    /// names off the substruct pointer. A later field at ABI offset 0, or
    /// an unknown offset, spells `{field}.{leaf}` on the container
    /// (`nest_inline_leaf`). A pointer leaf is `cast_gcref_to_instance`
    /// or `cast_base_ptr_to_instance`
    /// (`annlowlevel.py`), tried on the leaf's struct and then on the
    /// container (`rordereddict.py` `DICTENTRY` holds the key by value).
    /// A nonzero offset of a non-item is `cast_ptr_to_int` plus the byte
    /// add (`jtransform.py` `rewrite_op_direct_ptradd`, raw-only).
    #[expect(
        clippy::too_many_arguments,
        reason = "getinteriorfield of a by-value item field keeps the item word, the struct, and the container path as separate arguments"
    )]
    pub(in crate::front::mir) fn emit_inlined_struct_value_read(
        &mut self,
        mir_bb: usize,
        base: &Variable,
        nested: &TypeDecl,
        instantiated: &TyRef,
        container_ty: &TyRef,
        field_payload: &serde_json::Value,
        container_field: &FieldDescriptor,
        container_path: &[String],
    ) -> Result<Variable, LowerError> {
        let leaves = self.by_value_struct_leaves(nested, instantiated)?;
        // `rptr.py` `InteriorPtrRepr.rtype_getattr`: each leaf is
        // `getinteriorfield(array, index, name)` (`jtransform.py`
        // `rewrite_op_getinteriorfield`). The item word is not a byte
        // address (`rewrite_op_direct_ptradd` is raw-only).
        // A Signed base is that address. Unpacking it FieldReads
        // `Interior.ptr`, and `promote_gc_field_bases` would cast the
        // address onto the ref bank.
        // A deferred `&K` names the field struct as `container_ty`.
        // The word's annotation is still the item (`SomeInteriorPtr`).
        let item = self.ty_scan_is_item(container_ty) || annotated_interior(base).is_some();
        let signed_address = item && self.gcarray_item_base_is_address(base);
        if item && !signed_address {
            let bb_id = self.emit_bb(mir_bb);
            let words = self.unpack_item_interior(bb_id, base.clone(), container_ty);
            let mut parts = Vec::with_capacity(leaves.len());
            let mut spans = Vec::with_capacity(leaves.len());
            for leaf in &leaves {
                // `rewrite_op_getinteriorfield` asserts 3 arguments. The
                // descr name joins `container_path` with this leaf.
                let leaf_path = inline_leaf_path(leaf);
                let mut field = leaf.field.clone();
                field.name = interior_access_field_name(container_path, &leaf_path);
                field.base_is_deref = Some(true);
                let read =
                    self.push_item_interior_field_read(bb_id, &words, field, leaf.ty.clone());
                let read = if let Some((owner, field_ty)) = self.item_leaf_recast_ty(
                    nested,
                    instantiated,
                    leaf,
                    container_field.owner_root.as_deref(),
                    bare_field_name(&leaf.field.name),
                ) {
                    self.cast_gcarray_item_field_read(bb_id, &owner, &[&field_ty], read.clone())
                        .unwrap_or(read)
                } else {
                    read
                };
                let owner = leaf
                    .field
                    .owner_root
                    .clone()
                    .expect("inlined struct leaf names its owner");
                let owner_id = leaf
                    .field
                    .owner_id
                    .expect("inlined struct leaf names its owner_id");
                parts.push(read);
                spans.push(MoveSpan {
                    offset: 0,
                    bytes: 0,
                    kind: SpanKind::Field {
                        name: leaf.field.name.clone(),
                        owner,
                        owner_id,
                        ty: leaf.ty.clone(),
                    },
                });
            }
            let plan = MovePlan {
                ctor_id: nested.def_id,
                spans,
                arms: Vec::new(),
            };
            return Ok(self.emit_span_aggregate(mir_bb, &plan, &parts));
        }
        let (sub, offset) = if signed_address {
            (base.clone(), Some(0))
        } else {
            self.emit_inlined_struct_substruct_ptr(
                mir_bb,
                base.clone(),
                container_ty,
                field_payload,
            )?
        };
        let from_substruct = offset.is_some();
        // `lltype.py` `Struct._first_struct`: declared field 0 at ABI
        // offset 0. `gc_instance_first_struct_parent_root` uses
        // `host_index == Some((0, 0))` for that field. A later field at
        // offset 0 is composition.
        let is_first_struct = container_field.host_index == Some((0, 0)) && offset == Some(0);
        let keep_inner = signed_address || is_first_struct || matches!(offset, Some(n) if n != 0);
        let mut parts = Vec::with_capacity(leaves.len());
        let mut spans = Vec::with_capacity(leaves.len());
        for leaf in &leaves {
            let descr = if keep_inner {
                let mut field = leaf.field.clone();
                if offset == Some(0) {
                    field = field.with_base_is_deref(true);
                }
                // Integer base: `STRUCT._gckind` raw (`history.getkind`).
                // `field_owner_is_gc` reads `owner_declared_gc` when
                // `struct_storage` has no row. The inlined item is not a
                // GC object; stamping the address GcRef is the bad root.
                if signed_address {
                    field = field.with_owner_declared_gc(Some(false));
                }
                field
            } else {
                container_leaf_descriptor(container_field, false, 0, leaf)
            };
            let bb_id = self.emit_bb(mir_bb);
            let read = self.graph.alloc_value_var();
            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: Some(read.clone()),
                kind: OpKind::FieldRead {
                    base: sub.clone(),
                    field: descr,
                    ty: leaf.ty.clone(),
                    pure: false,
                },
            });
            let read = if let Some((owner, field_ty)) = self.inlined_struct_leaf_recast_site(
                nested,
                instantiated,
                leaf,
                container_field.owner_root.as_deref(),
                from_substruct,
            ) {
                self.cast_gcarray_item_field_read(bb_id, &owner, &[&field_ty], read.clone())
                    .unwrap_or(read)
            } else {
                read
            };
            let owner = leaf
                .field
                .owner_root
                .clone()
                .expect("inlined struct leaf names its owner");
            let owner_id = leaf
                .field
                .owner_id
                .expect("inlined struct leaf names its owner_id");
            parts.push(read);
            spans.push(MoveSpan {
                offset: 0,
                bytes: 0,
                kind: SpanKind::Field {
                    name: leaf.field.name.clone(),
                    owner,
                    owner_id,
                    ty: leaf.ty.clone(),
                },
            });
        }
        let plan = MovePlan {
            ctor_id: nested.def_id,
            spans,
            arms: Vec::new(),
        };
        Ok(self.emit_span_aggregate(mir_bb, &plan, &parts))
    }

    /// Fresh aggregate holding `parts`, in `plan.spans` order. The
    /// constructor is the same empty `malloc` marker an `Rvalue::Aggregate`
    /// emits; the parts are the field stores.
    pub(in crate::front::mir) fn emit_span_aggregate(
        &mut self,
        mir_bb: usize,
        plan: &MovePlan,
        parts: &[Variable],
    ) -> Variable {
        let bb_id = self.emit_bb(mir_bb);
        let td = self
            .llbc
            .type_by_id(plan.ctor_id)
            .expect("move plan type is in the LLBC");
        let name_path = td.item_meta.name_path_str();
        let mut segments: Vec<String> = name_path.split("::").map(str::to_string).collect();
        let leaf = segments.pop().unwrap_or_default();
        let result = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        let owner = if segments.is_empty() {
            leaf.clone()
        } else {
            format!("{}::{leaf}", segments.join("::"))
        };
        let mut ctor_target = CallTarget::synthetic_transparent_struct_ctor(segments, leaf);
        if td.is_repr_transparent() {
            ctor_target = ctor_target.with_repr_transparent();
        }
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(result.clone()),
            kind: OpKind::Call {
                target: ctor_target,
                args: Vec::new(),
                result_ty: ValueType::Ref(Some(owner)),
            },
        });
        for (span, part) in plan.spans.iter().zip(parts.iter()) {
            self.emit_span_write(mir_bb, &result, span, part.clone());
        }
        result
    }

    /// Proven scalar width: a `json_ty_raw_store_descr` word, a thin
    /// pointer, or `core::sync::atomic::Atomic<T>` classified by `T`
    /// (`tyref_atomic_arg`). Nested ADTs are left to the caller.
    pub(in crate::front::mir) fn span_raw_scalar_ptr_or_atomic(
        &self,
        ty: &TyRef,
    ) -> Option<(ValueType, usize, bool)> {
        if let Some(node) = tyref_node(ty, self.llbc)
            && let Some(descr) = json_ty_raw_store_descr(node, self.llbc, self.gc_struct_ids)
        {
            return Some(descr);
        }
        if tyref_is_copy_scalar_or_thin_ptr(ty, self.llbc) {
            return Some((
                ValueType::Ref(None),
                crate::layout::target_word_size(),
                false,
            ));
        }
        if let Some(inner) = tyref_atomic_arg(ty, self.llbc)
            && let Some(descr) = json_ty_raw_store_descr(inner, self.llbc, self.gc_struct_ids)
        {
            return Some(descr);
        }
        None
    }

    /// Byte width of one struct field for a whole-value move
    /// (`rffi.py` `_get_structcopy_fn.copyfn`). A nested container
    /// (struct, tuple, data-carrying enum, union) is declined until
    /// `move_plan` can recurse into its leaves the way `copyfn` does.
    /// A fieldless (C-like) enum is its scalar tag.
    pub(in crate::front::mir) fn struct_field_span_raw(
        &self,
        ty: &TyRef,
    ) -> Result<Option<(ValueType, usize, bool)>, LowerError> {
        if let Some(descr) = self.span_raw_scalar_ptr_or_atomic(ty) {
            return Ok(Some(descr));
        }
        fieldless_enum_raw_store_descr(ty, self.llbc)
    }

    /// Byte width of one field for a whole-value move. A literal uses
    /// its Charon size. A thin pointer or a small ADT (a `Box`, a C-like
    /// tag) is that many bytes, so a 16-byte `Union` still moves field by
    /// field when a payload is not an integer.
    ///
    /// `core::sync::atomic::Atomic<T>` is Opaque and carries no Charon
    /// layout; the stored word is `T` (`tyref_atomic_arg`), classified
    /// with the same `json_ty_raw_store_descr` the Scalar arm uses
    /// (`tyref_atomic_inner_value_type` paints the FieldWrite that way).
    pub(in crate::front::mir) fn span_raw_for_ty(
        &self,
        ty: &TyRef,
    ) -> Result<Option<(ValueType, usize, bool)>, LowerError> {
        if let Some(descr) = self.span_raw_scalar_ptr_or_atomic(ty) {
            return Ok(Some(descr));
        }
        let Some(size) = self.tyref_layout_byte_size(ty)? else {
            return Ok(None);
        };
        if size == 0 || size > 8 {
            return Ok(None);
        }
        Ok(Some((ValueType::Unsigned, size as usize, false)))
    }

    /// `majit_ir::llop::gc_load_indexed::<T, _>(base, index, scale, base_ofs)`
    /// is `llop.gc_load_indexed(T, base, index, scale, base_ofs)`. The item
    /// is described from the destination type `T`; `scale` and `base_ofs`
    /// must be literals (`rewrite_op_gc_load_indexed` raises
    /// `NotImplementedError` otherwise), and `T` is not a GC reference.
    pub(in crate::front::mir) fn lower_llop_gc_load_indexed(
        &mut self,
        mir_bb: usize,
        bb_id: crate::model::BlockId,
        args: &[Variable],
        arg_operands: &[Operand],
        dest_ty: &TyRef,
    ) -> Result<Variable, LowerError> {
        let ([base, index, ..], [_, _, Operand::Const(scale), Operand::Const(base_ofs)]) =
            (args, arg_operands)
        else {
            return Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: gc_load_indexed: 'scale' and 'base_ofs' should be constants"
            )));
        };
        let (Some(scale), Some(base_ofs)) = (
            const_operand_index(self.llbc, scale),
            const_operand_index(self.llbc, base_ofs),
        ) else {
            return Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: gc_load_indexed: 'scale' and 'base_ofs' should be constants"
            )));
        };
        let Some((item_ty, itemsize, is_item_signed)) = self.raw_word_descr(dest_ty) else {
            return Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: gc_load_indexed: no item descr for the result type"
            )));
        };
        let result_ct = match item_ty {
            ValueType::Int | ValueType::Unsigned => crate::model::ConcreteType::Signed,
            ValueType::Float => crate::model::ConcreteType::Float,
            _ => {
                return Err(LowerError::Unsupported(format!(
                    "bb{mir_bb}: gc_load_indexed of a GC reference"
                )));
            }
        };
        let loaded = self.graph.alloc_value_var_with_type(result_ct);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(loaded.clone()),
            kind: OpKind::GcLoadIndexed {
                base: base.clone(),
                index: index.clone(),
                scale: scale as i64,
                base_ofs: base_ofs as i64,
                item_ty,
                itemsize,
                is_item_signed,
            },
        });
        Ok(loaded)
    }

    pub(in crate::front::mir) fn tyref_layout_byte_size(
        &self,
        ty: &TyRef,
    ) -> Result<Option<u64>, LowerError> {
        let Some(id) = self.tyref_adt_def_id(ty) else {
            return Ok(None);
        };
        let Some(td) = self.llbc.type_by_id(id) else {
            return Ok(None);
        };
        let target = crate::front::mir::consteval::layout_target();
        // `layout_for_target` refuses a layout whose field offsets are
        // still `Deduplicated`. `size_align_for_target` still answers
        // `size_of` (`DynLike` over `HeldUnion` is 16 bytes).
        Ok(td
            .size_align_for_target(self.llbc, &target)?
            .and_then(|(size, _)| size))
    }

    pub(in crate::front::mir) fn raw_word_descr(
        &self,
        ty: &TyRef,
    ) -> Option<(ValueType, usize, bool)> {
        if !tyref_is_copy_scalar_or_thin_ptr(ty, self.llbc) {
            return None;
        }
        json_ty_raw_store_descr(tyref_node(ty, self.llbc)?, self.llbc, self.gc_struct_ids)
    }

    /// Word descr of an `Atomic*::load` result: the destination scalar, or
    /// the atomic wrapper's inner value when dest is not a copy scalar.
    pub(in crate::front::mir) fn atomic_load_word_descr(
        &self,
        dest_ty: &TyRef,
        recv_ty: Option<&TyRef>,
    ) -> Option<(ValueType, usize, bool)> {
        self.raw_word_descr(dest_ty).or_else(|| {
            recv_ty.and_then(|ty| {
                let peeled = self
                    .tyref_peel_ref_to_pointee(ty)
                    .unwrap_or_else(|| ty.clone());
                let item_ty = tyref_atomic_inner_value_type(
                    &peeled,
                    self.llbc,
                    self.gc_struct_ids,
                    &self.raw_alloc_flavor_structs,
                )?;
                let is_item_signed = matches!(item_ty, ValueType::Int);
                let itemsize = match &item_ty {
                    ValueType::Bool => 1,
                    ValueType::Int | ValueType::Unsigned | ValueType::Ref(_) => {
                        crate::layout::target_word_size()
                    }
                    _ => return None,
                };
                Some((item_ty, itemsize, is_item_signed))
            })
        })
    }

    /// `raw_load` of one word at `base+0`. Bool / int results bank as Signed
    /// (`history.py` `getkind`).
    pub(in crate::front::mir) fn emit_raw_word_load(
        &mut self,
        bb_id: crate::model::BlockId,
        base: Variable,
        item_ty: ValueType,
        itemsize: usize,
        is_item_signed: bool,
    ) -> Variable {
        let offset = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(offset.clone()),
            kind: OpKind::ConstInt(0),
        });
        let result_ct = match item_ty {
            ValueType::Int | ValueType::Unsigned | ValueType::Bool => {
                crate::model::ConcreteType::Signed
            }
            ValueType::Float | ValueType::SingleFloat => crate::model::ConcreteType::Float,
            _ => crate::model::ConcreteType::Unknown,
        };
        let loaded = self.graph.alloc_value_var_with_type(result_ct);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(loaded.clone()),
            kind: OpKind::RawLoad {
                base,
                offset,
                item_ty,
                itemsize,
                is_item_signed,
            },
        });
        loaded
    }

    /// The value moved out of `slot`, read before the exchange stores into it.
    pub(in crate::front::mir) fn read_mem_slot(
        &mut self,
        mir_bb: usize,
        slot: &MemSlot,
    ) -> Result<Variable, LowerError> {
        let value = self.read_mem_slot_view(mir_bb, slot)?;
        if self
            .mem_slot_place(slot)
            .is_some_and(|place| self.is_one_word_item_vec_field(&place))
        {
            return Ok(self.detach_vec_field_read(mir_bb, value));
        }
        Ok(value)
    }

    /// The place `slot` names, or `None` for an element or a pointer cell.
    fn mem_slot_place(&self, slot: &MemSlot) -> Option<Place> {
        match slot {
            MemSlot::Place(place) | MemSlot::CapturedPlace { place, .. } => {
                Some(self.concrete_borrow_place(place.clone()))
            }
            MemSlot::FieldInterior(local) => self.field_interior_place(*local).cloned(),
            MemSlot::Cell { .. } | MemSlot::Index(_) => None,
        }
    }

    fn is_one_word_item_vec_field(&self, place: &Place) -> bool {
        matches!(&place.kind, PlaceKind::Projection(_, elem) if elem.label() == "Field")
            && tyref_is_vec_value(&place.ty, self.llbc)
            && tyref_rust_vec_item_kind(&place.ty, self.llbc).is_some()
    }

    /// Make the read of a `Vec` field a copy of its header.
    ///
    /// The read of such a field is otherwise a view: `inline_vec` and
    /// `taken_by_address` keep it the field's address, and a later `len` or
    /// index reads the parent field again (`gc_parent_inline_vec_field_var`).
    /// A borrow allows that because nothing stores into the field while it
    /// lives. An exchange stores into the field right after the read, so the
    /// moved value is the header words themselves
    /// (`Transformer::rewrite_native_vec_read`). `same_as` separates its uses
    /// from the field read that produced them.
    fn detach_vec_field_read(&mut self, mir_bb: usize, value: Variable) -> Variable {
        let read = self
            .graph
            .blocks
            .iter_mut()
            .flat_map(|block| block.operations.iter_mut())
            .find(|op| op.result.as_ref() == Some(&value));
        let Some(SpaceOperation {
            kind: OpKind::FieldRead { field, .. },
            ..
        }) = read
        else {
            return value;
        };
        field.inline_vec = false;
        field.taken_by_address = false;
        let moved = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        let bb_id = self.emit_bb(mir_bb);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(moved.clone()),
            kind: OpKind::UnaryOp {
                op: "same_as".to_string(),
                operand: value,
                result_ty: ValueType::Int,
            },
        });
        moved
    }

    fn read_mem_slot_view(
        &mut self,
        mir_bb: usize,
        slot: &MemSlot,
    ) -> Result<Variable, LowerError> {
        match slot {
            MemSlot::Place(place) => {
                self.resolve_place(mir_bb, self.concrete_borrow_place(place.clone()))
            }
            MemSlot::Index(local) => self
                .local_var
                .get(*local)
                .and_then(Option::as_ref)
                .ok_or_else(|| {
                    LowerError::Unsupported(format!(
                        "bb{mir_bb}: indexed mem slot lost its element"
                    ))
                })?
                .one(),
            MemSlot::FieldInterior(local) => self
                .field_interior_value_at_use(mir_bb, *local)?
                .ok_or_else(|| {
                    LowerError::Unsupported(format!(
                        "bb{mir_bb}: field-interior mem slot {local} lost its owner"
                    ))
                }),
            MemSlot::CapturedPlace { place, locals } => {
                self.with_captured_locals(mir_bb, locals, |this| {
                    this.resolve_place(mir_bb, place.clone())
                })
            }
            MemSlot::Cell { local, root } => {
                let cell = self.defined_local(mir_bb, *local)?;
                Ok(self.emit_gc_mut_ref_field_read(mir_bb, cell, root))
            }
        }
    }

    pub(in crate::front::mir) fn write_mem_slot(
        &mut self,
        mir_bb: usize,
        slot: MemSlot,
        value: Variable,
    ) -> Result<(), LowerError> {
        match slot {
            MemSlot::Place(place) => {
                let place = self.concrete_borrow_place(place);
                match place.kind {
                    PlaceKind::Local(i) => {
                        self.bind_local_word(mir_bb, i as usize, value)?;
                        // The stored word of a `&mut` local borrows whatever
                        // its source did.
                        self.record_borrow_referent(i as usize, BorrowReferent::Conflict);
                        Ok(())
                    }
                    PlaceKind::Projection(inner, elem) => self.emit_projection_write(
                        mir_bb,
                        *inner,
                        elem,
                        LinkArg::Value(value),
                        &place.ty,
                        None,
                    ),
                    _ => Err(LowerError::Unsupported(format!(
                        "bb{mir_bb}: mem place is not a local or a projection"
                    ))),
                }
            }
            MemSlot::Index(local) => {
                let place = Place {
                    kind: PlaceKind::Local(local as u64),
                    ty: unit_tyref(),
                };
                self.emit_projection_write(
                    mir_bb,
                    place,
                    ProjectionElem::Atom("Deref".to_string()),
                    LinkArg::Value(value),
                    &unit_tyref(),
                    None,
                )
            }
            MemSlot::FieldInterior(local) => {
                if !self.field_interior_store_at_use(mir_bb, local, LinkArg::Value(value))? {
                    return Err(LowerError::Unsupported(format!(
                        "bb{mir_bb}: field-interior mem slot {local} lost its owner"
                    )));
                }
                Ok(())
            }
            MemSlot::CapturedPlace { place, locals } => {
                self.with_captured_locals(mir_bb, &locals, |this| {
                    this.write_mem_slot(mir_bb, MemSlot::Place(place), value)
                })
            }
            MemSlot::Cell { local, root } => {
                let base = self.defined_local(mir_bb, local)?;
                let bb_id = self.emit_bb(mir_bb);
                self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                    result: None,
                    kind: OpKind::FieldWrite {
                        base,
                        field: FieldDescriptor::new("value", Some(root)),
                        value: LinkArg::Value(value),
                        ty: ValueType::Ref(None),
                    },
                });
                Ok(())
            }
        }
    }

    /// `<T as Default>::default()` that `mem::take` stores back into `slot`,
    /// or `None` when the call has to stay residual.
    ///
    /// A local is rebound, so any default [`Self::emit_default_of_ty`] builds
    /// will do. A field is native storage: a scalar is zero, and a `Vec` of
    /// one-word items is an empty header stored word by word. A `Vec<u8>` or
    /// `String` field is a three-word native header while its value is a GC
    /// list or `STR`, so neither the moved value nor the empty one can cross.
    /// `*v` of a `v: &mut Vec<T>` is `v` itself, and the store would empty
    /// the value `take` returns.
    fn default_for_mem_slot(&mut self, mir_bb: usize, slot: &MemSlot) -> Option<Variable> {
        if let Some(place) = self.mem_slot_place(slot) {
            let is_local =
                matches!(slot, MemSlot::Place(_)) && matches!(place.kind, PlaceKind::Local(_));
            let bb_id = self.emit_bb(mir_bb);
            // Checked first: a tuple whose later element has no default must
            // not leave the allocations of the earlier ones in the block.
            if is_local
                && self.can_emit_default_of_ty(&place.ty)
                && let Some(default) = self.emit_default_of_ty(bb_id, &place.ty)
            {
                return Some(default);
            }
            if self.is_one_word_item_vec_field(&place) {
                return Some(self.emit_vec_new(bb_id, &place.ty));
            }
            // Zero is not an empty header.
            if tyref_is_vec_value(&place.ty, self.llbc) {
                return None;
            }
        }
        self.zero_for_mem_slot(mir_bb, slot)
    }

    /// Zero of a scalar slot, or `None`.
    pub(in crate::front::mir) fn zero_for_mem_slot(
        &mut self,
        mir_bb: usize,
        slot: &MemSlot,
    ) -> Option<Variable> {
        let vt = match slot {
            MemSlot::Place(place) | MemSlot::CapturedPlace { place, .. } => {
                self.value_type_of(&place.ty)
            }
            // The cell holds a GC reference, which has no literal default.
            MemSlot::Cell { .. } => return None,
            MemSlot::Index(local) => self.index_elem_alias.get(local)?.item_ty.clone(),
            MemSlot::FieldInterior(local) => {
                self.value_type_of(&self.field_interior_place(*local)?.ty)
            }
        };
        let bb_id = self.emit_bb(mir_bb);
        let kind = match vt {
            ValueType::Int => OpKind::ConstInt(0),
            ValueType::Unsigned => OpKind::ConstUInt(0),
            ValueType::Bool => OpKind::ConstBool(false),
            ValueType::Float => OpKind::ConstFloat(0.0f64.to_bits()),
            ValueType::Void => return Some(self.emit_unit(bb_id)),
            _ => return None,
        };
        let res = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(res.clone()),
            kind,
        });
        Some(res)
    }

    pub(in crate::front::mir) fn is_atomic_load(&self, reg: &RegularCall) -> bool {
        is_atomic_load(self.llbc, reg)
    }

    /// What the definitions reaching an atomic receiver bottom out in,
    /// through copies, pure reborrows and `Atomic*::from_ptr`.
    ///
    /// `call_value` holds only when the chain is copies / moves only, with
    /// no `from_ptr`, back to a `Ref` pure reborrow `&(*c)` whose source
    /// chain (copies only) reaches a non-`from_ptr` call result `c`. A
    /// `RawPtr` reborrow `&raw (*c)`, any `from_ptr`, or a call result
    /// reached without a `Ref` reborrow is `address`.
    pub(in crate::front::mir) fn atomic_receiver_sources(
        &self,
        mir_bb: usize,
        recv: usize,
    ) -> AtomicReceiverSources {
        let mut sources = AtomicReceiverSources::default();
        let mut seen: Vec<(usize, usize, usize, bool, bool)> = Vec::new();
        let mut work = vec![(
            recv,
            mir_bb,
            self.body.body()[mir_bb].statements.len(),
            true,
            false,
        )];
        while let Some((local, bb, stmt, copies_only, crossed_ref)) = work.pop() {
            let defs = self.reaching_definitions(local, bb, stmt);
            if defs.is_empty() {
                sources.address = true;
                continue;
            }
            for (def_bb, def_stmt) in defs {
                let point = if let Some(idx) = def_stmt {
                    let Ok(StmtKind::Assign(_, rvalue)) =
                        self.body.body()[def_bb].statements[idx].stmt_kind_ref()
                    else {
                        sources.address = true;
                        continue;
                    };
                    if matches!(rvalue, Rvalue::Ref { .. } | Rvalue::RawPtr { .. })
                        && atomic_pure_reborrow_source(rvalue).is_none()
                    {
                        sources.borrow = true;
                        continue;
                    }
                    if let Some(src) = atomic_pure_reborrow_source(rvalue) {
                        match rvalue {
                            Rvalue::Ref { .. } => (src, def_bb, idx, copies_only, true),
                            _ => (src, def_bb, idx, false, crossed_ref),
                        }
                    } else if let Some(src) = whole_local_copy_source(rvalue) {
                        (src, def_bb, idx, copies_only, crossed_ref)
                    } else {
                        sources.address = true;
                        continue;
                    }
                } else {
                    let Ok(TermKind::Call { call, .. }) =
                        self.body.body()[def_bb].term_ref(self.llbc)
                    else {
                        sources.address = true;
                        continue;
                    };
                    let CallFunc::Regular(reg) = &call.func else {
                        sources.address = true;
                        continue;
                    };
                    if !self.is_atomic_from_ptr_identity(reg) {
                        if copies_only && crossed_ref {
                            sources.call_value = true;
                        } else {
                            sources.address = true;
                        }
                        continue;
                    }
                    let Some(src) = operand_local(call.args.first()) else {
                        sources.address = true;
                        continue;
                    };
                    (
                        src,
                        def_bb,
                        self.body.body()[def_bb].statements.len(),
                        false,
                        crossed_ref,
                    )
                };
                if !seen.contains(&point) {
                    seen.push(point);
                    work.push(point);
                }
            }
        }
        sources
    }

    /// Last projection is a `Field` whose owner lists it quasi-immutable.
    pub(in crate::front::mir) fn atomic_template_final_field_is_quasi_immutable(
        &self,
        template: &Place,
    ) -> Result<bool, LowerError> {
        let PlaceKind::Projection(inner, elem) = &template.kind else {
            return Ok(false);
        };
        let Some(payload) = elem.field_payload() else {
            return Ok(false);
        };
        let Some((owner_root, field_name, ..)) = self.resolve_adt_field(&inner.ty, payload)? else {
            return Ok(false);
        };
        Ok(self
            .immutable_fields
            .get(&owner_root)
            .is_some_and(|fields| {
                fields
                    .iter()
                    .any(|(name, rank)| name == &field_name && rank.is_quasi_immutable())
            }))
    }

    /// Foldable interior receiver (`rptr.py InteriorPtrRepr`): `Interior`
    /// class, parent slot captured when the root is `Deref`, every index
    /// slot captured. Returns the representative template and the captured
    /// parent (none for a pinned root).
    pub(in crate::front::mir) fn atomic_foldable_interior(
        &self,
        recv: usize,
    ) -> Option<(Place, Option<Variable>)> {
        let AtomicClass::Interior(shape) = self.atomic_class.get(recv)? else {
            return None;
        };
        let template = self.atomic_template.get(recv)?.as_ref()?;
        let shadow = self.atomic_shadow.get(recv)?;
        let parent = match &shape.root {
            ShapeRoot::Deref { .. } => Some(self.atomic_captured_slot(shadow.parent?)?),
            ShapeRoot::PinnedStatic { .. } | ShapeRoot::PinnedLocal { .. } => None,
        };
        for &slot in &shadow.indexes {
            let _ = self.atomic_captured_slot(slot)?;
        }
        Some((clone_place(template), parent))
    }

    /// Captured shadow-slot value: `LocalValue::One` that is not an
    /// unbound default, nor a `FrameState.copy` of one.
    pub(in crate::front::mir) fn atomic_captured_slot(&self, slot: usize) -> Option<Variable> {
        match self.local_var.get(slot).and_then(|value| value.as_ref()) {
            Some(LocalValue::One(value) | LocalValue::Impossible(value))
                if !self.is_atomic_unbound_default(value) =>
            {
                Some(value.clone())
            }
            _ => None,
        }
    }

    /// The predecessors of each block, over the blocks reached from the
    /// entry. Built once per body.
    fn block_predecessors(&self) -> &[Vec<usize>] {
        self.block_predecessors.get_or_init(|| {
            let n = self.body.body().len();
            let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
            for p in 0..n {
                if !self.forward_reached[p] {
                    continue;
                }
                for s in crate::front::mir::gcroot::block_successors(self.llbc, self.body, p) {
                    preds[s].push(p);
                }
            }
            preds
        })
    }

    /// Definitions of `local` that reach the point just before statement
    /// `stmt` of block `bb` (`stmt == statements.len()` is the terminator):
    /// on each path back, the last statement assigning `local` kills every
    /// earlier one. A path that reaches the entry with no definition
    /// carries the incoming value and adds nothing. A call writing `local`
    /// is listed as `(block, None)` and kills like an
    /// assignment on its return edge; on its unwind edge it wrote nothing.
    fn reaching_definitions(
        &self,
        local: usize,
        bb: usize,
        stmt: usize,
    ) -> Vec<(usize, Option<usize>)> {
        let statements = &self.body.body()[bb].statements;
        let end = stmt.min(statements.len());
        for idx in (0..end).rev() {
            let Ok(StmtKind::Assign(dest, _)) = statements[idx].stmt_kind_ref() else {
                continue;
            };
            let PlaceKind::Local(index) = dest.kind else {
                continue;
            };
            if index as usize == local {
                return vec![(bb, Some(idx))];
            }
        }

        let n = self.body.body().len();
        let preds = self.block_predecessors();

        let mut defs = Vec::new();
        let mut seen = vec![[false; 2]; n];
        let mut work = Vec::new();
        for &p in &preds[bb] {
            work.push((p, bb));
        }
        while let Some((p, s)) = work.pop() {
            let block = &self.body.body()[p];
            let returns_into = matches!(
                block.term_ref(self.llbc),
                Ok(TermKind::Call { call, target, .. })
                    if matches!(call.dest.kind, PlaceKind::Local(i) if i as usize == local)
                        && *target as usize == s
            );
            if seen[p][usize::from(returns_into)] {
                continue;
            }
            seen[p][usize::from(returns_into)] = true;
            if returns_into {
                defs.push((p, None));
                continue;
            }
            let mut killed = false;
            for idx in (0..block.statements.len()).rev() {
                let Ok(StmtKind::Assign(dest, _)) = block.statements[idx].stmt_kind_ref() else {
                    continue;
                };
                let PlaceKind::Local(index) = dest.kind else {
                    continue;
                };
                if index as usize == local {
                    defs.push((p, Some(idx)));
                    killed = true;
                    break;
                }
            }
            if !killed {
                for &pp in &preds[p] {
                    work.push((pp, p));
                }
            }
        }
        defs
    }

    /// `<core::sync::atomic::Atomic*>::store(&self, value, ordering)` — the
    /// write twin of [`Lowering::is_atomic_load`].  A Relaxed store to a
    /// layout-transparent atomic, and a Release store of a quasi-immutable
    /// field, lower to the same `FieldWrite` a plain field write emits.
    pub(in crate::front::mir) fn is_atomic_store(&self, reg: &RegularCall) -> bool {
        is_atomic_store(self.llbc, reg)
    }

    /// The `core::sync::atomic::Ordering` variant name an `Rvalue::Aggregate`
    /// builds, or `None` when the rvalue is not one.
    ///
    /// Keyed on the enum's own path and read back by variant NAME rather than
    /// index, so a reordering of `Ordering`'s variants cannot silently turn a
    /// `Release` into a `Relaxed`.
    pub(in crate::front::mir) fn atomic_ordering_variant(&self, rvalue: &Rvalue) -> Option<String> {
        let Rvalue::Aggregate(kind, _) = rvalue else {
            return None;
        };
        // Same head shapes `resolve_aggregate_adt` decodes: a bare `type_id`
        // or a full `TypeDeclRef` object.
        let adt = kind.as_object()?.get("Adt")?.as_array()?;
        let head = adt.first()?;
        let type_id = match head.as_u64() {
            Some(id) => id,
            None => type_decl_ref_adt_id(head.as_object()?)?,
        };
        let td = self.llbc.type_by_id(type_id)?;
        if td.item_meta.name_path_str() != "core::sync::atomic::Ordering" {
            return None;
        }
        let TypeDeclKind::Enum(variants) = &td.kind else {
            return None;
        };
        let variant_idx = adt.get(1).and_then(serde_json::Value::as_u64)? as usize;
        Some(variants.get(variant_idx)?.name.clone())
    }

    /// `FnPtrCell::get` (`hook_cell::FnPtrCell::get`). Keyed on the
    /// receiver ADT path and the method leaf, never on the static's name.
    pub(in crate::front::mir) fn is_fnptrcell_get(&self, reg: &RegularCall) -> bool {
        regular_call_is_fnptrcell_get(self.llbc, reg)
    }

    /// `OnceLock::get` on a `OnceLock<fn>` receiver. Leaf `get` only
    /// (`get_or_init` stays [`Self::is_prebuilt_once_lock_get_or_init`]).
    /// The receiver type is the call-site operand, so a generic FunDecl
    /// whose signature still has a TypeVar still matches.
    pub(in crate::front::mir) fn is_oncelock_fn_get(
        &self,
        reg: &RegularCall,
        recv_ty: Option<&TyRef>,
    ) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        let Some(fd) = self.llbc.fn_by_id(*id) else {
            return false;
        };
        if fd.item_meta.name_path_str().rsplit("::").next() != Some("get") {
            return false;
        }
        recv_ty.is_some_and(|t| tyref_is_oncelock_fn(t, self.llbc))
    }

    /// `core::sync::atomic::Atomic*::from_ptr(p)` is a layout-transparent
    /// pointer view.  Match the exact core associated function and require an
    /// atomic output wrapper so unrelated `from_ptr` constructors (notably
    /// `CStr::from_ptr`) keep their own semantics.
    pub(in crate::front::mir) fn is_atomic_from_ptr_identity(&self, reg: &RegularCall) -> bool {
        is_atomic_from_ptr_identity(
            self.llbc,
            self.gc_struct_ids,
            &self.raw_alloc_flavor_structs,
            reg,
        )
    }

    /// `std::sync::OnceLock::get_or_init` whose receiver is a
    /// [`OpKind::ConstRefAddr`], or that address wrapped as
    /// `__cast_instance_intrinsic` of the payload STRUCT. dest is `&T`
    /// (`cache.py Cache.getorbuild` / `bookkeeper.py immutablevalue`): a
    /// refs row is the initialized object, and an immutable-static
    /// sentinel is the cell address unique-graph treats as that prebuilt
    /// when the host table has no row. Aliasing dest typed as `&T` makes
    /// a subsequent `.0.get()` a FieldRead of `T`.
    /// std's `get_or_init` cannot carry `specialize:memo`
    /// (`objectmodel.py specialize.memo`), so it keeps this by-name
    /// rule.
    pub(in crate::front::mir) fn is_prebuilt_once_lock_get_or_init(
        &self,
        reg: &RegularCall,
        recv: &Variable,
    ) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        let is_get_or_init = self.llbc.fn_by_id(*id).is_some_and(|fd| {
            let name = fd.item_meta.name_path_str();
            name.contains("::once_lock::") && name.rsplit("::").next() == Some("get_or_init")
        });
        is_get_or_init && self.is_once_lock_prebuilt_receiver(recv)
    }

    fn is_specialize_memo_callee(&self, reg: &RegularCall) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        let Some(fd) = self.llbc.fn_by_id(*id) else {
            return false;
        };
        crate::front::llbc_hints::fun_decl_has_harvested_hint(self.llbc, fd, &self.specialize_memo)
    }

    /// Fold a `specialize:memo` call whose receiver is a registered
    /// MemoTable row (`specialize.py` `MemoTable`). `None` when this
    /// call is not that shape. An Identity-row receiver with no
    /// MemoTable row, a non-constant key, or a missing row is a hard
    /// annotator error (`all_values` / no MemoTable entry).
    pub(in crate::front::mir) fn try_specialize_memo_table_fold(
        &mut self,
        mir_bb: usize,
        bb_id: crate::model::BlockId,
        reg: &RegularCall,
        args: &[Variable],
        arg_operands: &[Operand],
    ) -> Result<Option<Variable>, LowerError> {
        if args.is_empty() || !self.is_specialize_memo_callee(reg) {
            return Ok(None);
        }
        let Some(recv_addr) = self.const_ref_addr_of(&args[0]) else {
            return Ok(None);
        };
        let Some(receiver_key) = self.identity_refs_key_for_addr(recv_addr) else {
            return Ok(None);
        };
        let Some(callee) = self.memo_callee_key(reg) else {
            return Ok(None);
        };
        let mut keys: Vec<MemoKey> = Vec::new();
        for (operand, resolved) in arg_operands.iter().zip(args.iter()).skip(1) {
            let Some(key) = self.memo_arg_key(operand, resolved) else {
                return Err(LowerError::Unsupported(format!(
                    "memo call: argument must be a class or a frozen PBC, got {} at bb{mir_bb}",
                    format_memo_operand(operand)
                )));
            };
            keys.push(key);
        }
        let Some(result) = self.memo_result_for(&callee, receiver_key, &keys) else {
            return Err(LowerError::Unsupported(format!(
                "memo call: no MemoTable entry for {}({}) at bb{mir_bb}",
                receiver_key,
                format_memo_args(&keys)
            )));
        };
        if result == recv_addr {
            return Ok(Some(args[0].clone()));
        }
        let payload = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(payload.clone()),
            kind: OpKind::ConstRefAddr(result),
        });
        Ok(Some(payload))
    }

    fn const_ref_addr_of(&self, recv: &Variable) -> Option<i64> {
        if let Some(addr) = self.direct_const_ref_addr(recv) {
            return Some(addr);
        }
        self.graph
            .blocks
            .iter()
            .flat_map(|block| &block.operations)
            .find_map(|op| {
                if op.result.as_ref() != Some(recv) {
                    return None;
                }
                crate::model::cast_instance_root(&op.kind)?;
                let OpKind::Call { args, .. } = &op.kind else {
                    return None;
                };
                args.first()
                    .and_then(|arg| arg.as_variable())
                    .and_then(|operand| self.direct_const_ref_addr(operand))
            })
    }

    fn direct_const_ref_addr(&self, var: &Variable) -> Option<i64> {
        self.graph
            .blocks
            .iter()
            .flat_map(|block| &block.operations)
            .find_map(|op| {
                if op.result.as_ref() != Some(var) {
                    return None;
                }
                match op.kind {
                    OpKind::ConstRefAddr(addr) => Some(addr),
                    _ => None,
                }
            })
    }

    fn identity_refs_key_for_addr(&self, addr: i64) -> Option<&str> {
        self.static_addrs.refs.iter().find_map(|(key, a)| {
            (*a == addr
                && self.static_addrs.ref_kind_for_key(key) == crate::StaticRefKind::Identity)
                .then_some(*key)
        })
    }

    fn memo_callee_key(&self, reg: &RegularCall) -> Option<String> {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return None;
        };
        let fd = self.llbc.fn_by_id(*id)?;
        crate::front::llbc_hints::fun_decl_hint_keys(self.llbc, fd)
            .into_iter()
            .next()
    }

    fn memo_result_for(&self, callee: &str, receiver_key: &str, keys: &[MemoKey]) -> Option<i64> {
        self.static_addrs
            .memo
            .iter()
            .find_map(|(row_callee, key, args, result, _)| {
                if *row_callee != callee || *key != receiver_key || args.len() != keys.len() {
                    return None;
                }
                args.iter()
                    .zip(keys.iter())
                    .all(|(arg, want)| memo_arg_matches(arg, want))
                    .then_some(*result)
            })
    }

    fn memo_arg_key(&self, operand: &Operand, resolved: &Variable) -> Option<MemoKey> {
        if let Operand::Const(value) = operand
            && let Some(key) = memo_key_from_const_value(self.llbc, value)
        {
            return Some(key);
        }
        if let Operand::Copy(place) | Operand::Move(place) = operand
            && let PlaceKind::Local(i) = place.kind
            && let Some(Rvalue::Use(inner, _)) =
                unique_assign_rvalue_in_body(self.body, self.llbc, i as usize)
            && let Operand::Const(value) = inner
            && let Some(key) = memo_key_from_const_value(self.llbc, &value)
        {
            return Some(key);
        }
        if let Some(s) = self.unique_str_const_of(resolved) {
            return Some(MemoKey::Str(s));
        }
        if let Some(n) = self.unique_int_const_of(resolved) {
            return Some(MemoKey::Int(n));
        }
        self.unique_bool_const_of(resolved).map(MemoKey::Bool)
    }

    fn unique_defining_op(&self, var: &Variable) -> Option<&SpaceOperation> {
        let mut found = None;
        for op in self.graph.blocks.iter().flat_map(|block| &block.operations) {
            if op.result.as_ref() != Some(var) {
                continue;
            }
            if found.is_some() {
                return None;
            }
            found = Some(op);
        }
        found
    }

    fn unique_str_const_of(&self, var: &Variable) -> Option<String> {
        match &self.unique_defining_op(var)?.kind {
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } if segments.first().map(String::as_str) == Some("__str_const") => {
                segments.get(1).cloned()
            }
            _ => None,
        }
    }

    pub(in crate::front::mir) fn unique_int_const_of(&self, var: &Variable) -> Option<i128> {
        match self.unique_defining_op(var)?.kind {
            OpKind::ConstInt(n) => Some(i128::from(n)),
            OpKind::ConstUInt(n) => Some(i128::from(n)),
            OpKind::ConstInt128(n) => Some(n),
            OpKind::ConstUInt128(n) => i128::try_from(n).ok(),
            _ => None,
        }
    }

    fn unique_bool_const_of(&self, var: &Variable) -> Option<bool> {
        match self.unique_defining_op(var)?.kind {
            OpKind::ConstBool(b) => Some(b),
            _ => None,
        }
    }

    /// Receiver of a prebuilt OnceLock cell: any `ConstRefAddr` (refs row
    /// or immutable-static sentinel), or `__cast_instance_intrinsic` of
    /// that address when the payload `T` is a STRUCT
    /// (`Bookkeeper.immutablevalue` of the memo result).
    fn is_once_lock_prebuilt_receiver(&self, recv: &Variable) -> bool {
        if self.is_const_ref_addr_cell(recv) {
            return true;
        }
        self.graph
            .blocks
            .iter()
            .flat_map(|block| &block.operations)
            .any(|op| {
                op.result.as_ref() == Some(recv)
                    && crate::model::cast_instance_root(&op.kind).is_some()
                    && match &op.kind {
                        OpKind::Call { args, .. } => args
                            .first()
                            .and_then(|arg| arg.as_variable())
                            .is_some_and(|operand| self.is_const_ref_addr_cell(operand)),
                        _ => false,
                    }
            })
    }

    fn is_const_ref_addr_cell(&self, var: &Variable) -> bool {
        self.graph
            .blocks
            .iter()
            .flat_map(|block| &block.operations)
            .any(|op| {
                op.result.as_ref() == Some(var)
                    && matches!(
                        op.kind,
                        OpKind::ConstRefAddr(addr)
                            if self.static_addrs.ref_kind_for_addr(addr)
                                != Some(crate::StaticRefKind::Identity)
                    )
            })
    }

    /// `core::sync::atomic::Atomic*::new(v)` — the wrapper constructor over
    /// the inner scalar the field translates as.  Keyed on the exact core
    /// associated function and an atomic output wrapper, like
    /// [`Self::is_atomic_from_ptr_identity`].
    pub(in crate::front::mir) fn is_atomic_new_identity(&self, reg: &RegularCall) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        self.llbc.fn_by_id(*id).is_some_and(|fd| {
            fd.item_meta.name_path_str() == "core::sync::atomic::<Impl>::new"
                && tyref_atomic_inner_value_type(
                    &fd.signature.output,
                    self.llbc,
                    self.gc_struct_ids,
                    &self.raw_alloc_flavor_structs,
                )
                .is_some()
        })
    }

    /// `<*mut T>::add` / `<*const T>::add` inside an `ItemsBlock` or
    /// `TypedItemsBlock` items-base accessor (`items_block_items_base` /
    /// `items_block_items_ptr` / `typed_items_block_items_base`), whose
    /// whole body is `(block as *mut u8).add(*_ITEMS_OFFSET)` — the items
    /// pointer of a GC array backing a list or rbigint digit array.
    ///
    /// The runtime reads list items through a `gcarray` descr whose
    /// `base_size` already folds in the header offset
    /// (`pyobject_gcarray_descr` base_size = `ITEMS_BLOCK_ITEMS_OFFSET`),
    /// so the JIT's items base *is* the header pointer.  The accessor
    /// body therefore collapses to its receiver, dropping the
    /// `core::ptr::mut_ptr::<Impl>::add` call (no graph lowering, not a
    /// registered callee).
    ///
    /// The soundness boundary is the *enclosing accessor*, not the
    /// `.add` callee or its constant offset: a `.add(NAMED_OFFSET)`
    /// whose interior pointer is dereferenced in place — `runtime_ops`
    /// reading `*(p.add(PYFRAME_W_BUILTIN_OFFSET))`, or
    /// `w_tuple_getitem_known`'s `*base.add(idx)` — must keep its offset.
    /// Only an accessor that *returns* the interior pointer for
    /// descr-based consumption is safe to alias to its receiver.
    pub(in crate::front::mir) fn is_items_block_base_ptr_add(&self, reg: &RegularCall) -> bool {
        graph_is_items_block_base_accessor(&self.graph.name)
            && (regular_call_is_ptr_add(reg, self.llbc)
                || (is_typed_array_base_adapter(&self.graph.name)
                    && regular_call_is_ptr_wrapping_add(reg, self.llbc)))
    }

    pub(in crate::front::mir) fn is_container_items_view_from_raw_parts(
        &self,
        reg: &RegularCall,
    ) -> bool {
        if !(self.graph.name.ends_with("rbigint::<Impl>::digits")
            || self.graph.name.ends_with("rbigint::<Impl>::digits_mut"))
        {
            return false;
        }
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        self.llbc.fn_by_id(*id).is_some_and(|fd| {
            matches!(
                fd.item_meta.name_path_str(),
                "core::slice::raw::from_raw_parts" | "core::slice::raw::from_raw_parts_mut"
            )
        })
    }

    /// Return the owning `BytesBlock` for a raw-slice constructor over
    /// address-taken `chars`. Function-scoped to `bytes_block_chars`.
    pub(in crate::front::mir) fn bytes_block_header_from_raw_parts(
        &self,
        bb_id: BlockId,
        reg: &RegularCall,
        chars: &Variable,
    ) -> Option<Variable> {
        if !self.graph_is_bytes_block_chars_or_string_view() {
            return None;
        }
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return None;
        };
        if self.llbc.fn_by_id(*id)?.item_meta.name_path_str() != "core::slice::raw::from_raw_parts"
        {
            return None;
        }
        self.graph
            .block(bb_id)
            .operations
            .iter()
            .rev()
            .find_map(|op| match (&op.result, &op.kind) {
                (Some(result), OpKind::FieldRead { base, field, .. })
                    if result == chars
                        && field.name == "chars"
                        && field.owner_root.as_deref() == Some("bytesobject::BytesBlock")
                        && field.taken_by_address =>
                {
                    Some(base.clone())
                }
                _ => None,
            })
    }

    /// Whether this is the sole Rust-only forwarding query inside
    /// `pyre_object::gc_hook::try_gc_current_object_address`.
    ///
    /// RPython never emits such a source-level helper: its GC transformer
    /// reloads every live GC variable from the shadow stack after a safepoint.
    /// Keep the match graph-scoped so runtime consumers that deliberately
    /// normalize a stored raw address are not rewritten as identities.
    pub(in crate::front::mir) fn is_gc_current_object_address_adapter(
        &self,
        reg: &RegularCall,
    ) -> bool {
        if !self.is_gc_current_object_address_adapter_graph() {
            return false;
        }
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        self.llbc
            .fn_by_id(*id)
            .is_some_and(|fd| fd.item_meta.name_path_str() == "majit_gc::gc_current_object_address")
    }

    pub(in crate::front::mir) fn is_gc_current_object_address_adapter_graph(&self) -> bool {
        self.graph.name == "pyre_object::gc_hook::try_gc_current_object_address"
    }

    /// `*items_block_items_base(block).add(idx)` — a list / tuple
    /// element load (`x = *p`) or store (`*p = v`) through an
    /// `ItemsBlock` items pointer.  brick 1 rewrites the accessor to
    /// return the block *header*, so the runtime reaches `items[idx]`
    /// through a `gcarray` descr whose `base_size` folds in
    /// `ITEMS_BLOCK_ITEMS_OFFSET`; this lowers the dereferenced `.add`
    /// as that getarrayitem / setarrayitem — the same decomposition as
    /// the workspace [`Lowering::is_workspace_index_call`] path, but
    /// reached through a raw `.add` rather than `Index::index`.
    ///
    /// Five conditions, cheapest first (so the body scans run only on
    /// genuine candidates): the callee is `<ptr>::add`; two arguments;
    /// the receiver points at a managed reference
    /// ([`is_object_ref_items_ptr`]); the index is the second argument
    /// (a local or a constant element count — `*base.add(1)` is
    /// `l.items[1]`); the base traces to an items-base accessor
    /// ([`base_traces_to_items_block_accessor`]) — so the header
    /// `base_size` re-add lands on `items[0]`; and the `.add` result is
    /// dereferenced exactly once and never escapes as a raw pointer
    /// ([`add_dest_used_only_as_single_deref`]). Brick 1's byte-offset
    /// add lives in the accessor graph and its dest escapes, so that
    /// gate keeps it out.
    pub(in crate::front::mir) fn is_list_items_elem_ptr_add(
        &self,
        reg: &RegularCall,
        args_len: usize,
        arg_locals: &[Option<usize>],
        first_arg_ty: Option<&TyRef>,
        dest_local: usize,
    ) -> bool {
        is_list_items_elem_ptr_add_parts(
            reg,
            args_len,
            arg_locals.first().copied().flatten(),
            first_arg_ty,
            dest_local,
            self.body,
            self.llbc,
        )
    }

    /// `l.items[index]` of a `BytesListStrategy` / `AsciiListStrategy` list.
    /// The block is the `ItemsBlock` an object list uses; the element pointer
    /// is `*const STR`, so the list item is `str` and only its storage is
    /// GCREF (`rmodel.externalvsinternal(..., gcref=True)`).
    pub(in crate::front::mir) fn is_string_items_elem_ptr_add(
        &self,
        reg: &RegularCall,
        args_len: usize,
        arg_locals: &[Option<usize>],
        first_arg_ty: Option<&TyRef>,
        dest_local: usize,
    ) -> bool {
        is_string_items_elem_ptr_add_parts(
            reg,
            args_len,
            arg_locals.first().copied().flatten(),
            first_arg_ty,
            dest_local,
            self.body,
            self.llbc,
        )
    }

    /// Scalar `GcArray(Signed|Float)` counterpart of
    /// [`Self::is_list_items_elem_ptr_add`]. Returns the RPython item bank and
    /// ARRAY identity when the pointer traces to
    /// `typed_items_block_items_base`, names an `i64`/`f64` element, and is
    /// consumed by one immediate dereference.
    pub(in crate::front::mir) fn typed_items_elem_ptr_add(
        &self,
        reg: &RegularCall,
        args_len: usize,
        arg_locals: &[Option<usize>],
        first_arg_ty: Option<&TyRef>,
        dest_local: usize,
    ) -> Option<(ValueType, String)> {
        if !is_typed_items_elem_ptr_add_parts(
            reg,
            args_len,
            arg_locals.first().copied().flatten(),
            first_arg_ty,
            dest_local,
            self.body,
            self.llbc,
            self.struct_fields,
        ) {
            return None;
        }
        raw_ptr_typed_items_element(first_arg_ty?, self.llbc, self.struct_fields)
    }

    /// `*(&[u8]).as_ptr().add(i)` — `ll_stritem_nonneg` on a shared
    /// `&[u8]`, `getarrayitem` on `&mut [u8]`.
    pub(in crate::front::mir) fn u8_slice_elem_ptr_add(
        &self,
        reg: &RegularCall,
        args_len: usize,
        arg_locals: &[Option<usize>],
        first_arg_ty: Option<&TyRef>,
        dest_local: usize,
    ) -> Option<(ValueType, String)> {
        if !is_u8_slice_elem_ptr_add_parts(
            reg,
            args_len,
            arg_locals.first().copied().flatten(),
            first_arg_ty,
            arg_locals.get(1).copied().flatten(),
            dest_local,
            self.body,
            self.llbc,
        ) {
            return None;
        }
        raw_ptr_u8_slice_element(first_arg_ty?, self.llbc)
    }

    /// `<*const T>::cast_mut` / `<*mut T>::cast_const` — pointer casts that
    /// change only const/mut, never the pointee type.  The JIT does not
    /// model the mut/const distinction (`Ref` / `RawPtr` lower to a
    /// same-Variable alias), so a `p.cast_mut()` callsite binds
    /// its destination straight to the pointer argument instead of
    /// emitting a call to core's raw-pointer method (which has no graph
    /// lowering and is not a registered callee).
    ///
    /// The pointee-changing `<ptr>::cast::<U>()` is NOT matched here: it
    /// routes to [`is_ptr_identity_cast`], which narrows a
    /// `cast::<RegisteredStruct>()` to `SomeInstance(root)` (the same
    /// `cast_pointer` shape as `obj as *const W_Foo`) instead of leaving
    /// the destination classdef-less and blocking the downstream getattr.
    pub(in crate::front::mir) fn is_noop_ptr_cast(&self, reg: &RegularCall) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        self.llbc.fn_by_id(*id).is_some_and(|fd| {
            matches!(
                fd.item_meta.name_path_str(),
                "core::ptr::const_ptr::<Impl>::cast_mut" | "core::ptr::mut_ptr::<Impl>::cast_const"
            )
        })
    }

    /// A thin-pointer `Deref::deref` / `DerefMut::deref_mut` whose
    /// dereferenced `&T` is a registered struct, resolved to the pointee
    /// struct root.  Valid only for a bodyless declaration whose handle is
    /// one pointer word that *is* the pointee address, so `*p` is a
    /// zero-offset reinterpret: `Box<T>` (no header — `Unique<T>` points
    /// straight at `T`) and `repr(transparent)` single-pointer wrappers
    /// (`{UnsafeCell<T>}`).  The handle is recognised by the same
    /// one-word predicates the rest of the front end uses
    /// ([`opaque_pointer_handle`], [`transparent_handle_has_deref_class`],
    /// [`one_word_pointer_pointee`]).  For these the caller lowers the
    /// deref to the `cast_pointer(T, p)` downcast marker
    /// (`cast_pointer_marker_op`), which yields `SomeInstance(T)`
    /// (lltype.py) independent of the receiver's (classdef-less)
    /// annotation — the same shape emitted for `obj as *const W_Foo`.
    ///
    /// A multi-field handle is not that word.  `PtrRepr.rtype_getattr`
    /// (`rpython/rtyper/rptr.py`) uses `cast_pointer` only for
    /// `TO._first_struct()` header inlining and `getsubstruct` /
    /// `getfield` otherwise; this returns `None` so the call lowers on
    /// the ordinary path and reaches the `Deref` body (field access).
    ///
    /// A declaration that carries an unstructured body in this LLBC is an
    /// ordinary method.  The body reads the pointee out of the handle, so
    /// the caller lowers the call on the normal path and that body is
    /// lowered and inlined like any other callee.  This returns `None`
    /// for those.
    ///
    /// `Rc<T>` / `Arc<T>` are the exception among bodyless handles: their
    /// word points at a refcount header, so the pointee sits at a non-zero
    /// offset and `cast_pointer` would reinterpret the header.  They are
    /// subtracted by owner-type leaf; an unresolved owner keeps the ordinary
    /// thin-pointer treatment, since the dereferenced `&T` must still
    /// resolve a registered struct root below.
    ///
    /// `ManuallyDrop<T>` is `repr(transparent)` over `T` and its `deref`
    /// returns that `T`, so over a linked transparent scalar it yields
    /// [`DerefCast::Word`]: the scalar is `SomeInteger` (`rint.py`
    /// `IntegerRepr`), never a struct `cast_pointer` could reinterpret
    /// onto. The layout of any other handle does not say what its `deref`
    /// returns.
    ///
    /// Returns `None` when the call is not a `deref` / `deref_mut` leaf,
    /// the callee has a body, the handle is not one pointer word, or the
    /// dereferenced type is not a named ADT (slice / `str` derefs resolve
    /// no struct root — their `&[T]` / `&str` value model is the
    /// receiver's, narrowed by the list / string reprs, not a pointer
    /// downcast).
    pub(in crate::front::mir) fn deref_cast_root(
        &self,
        reg: &RegularCall,
        dest_ty: &TyRef,
        first_arg_ty: Option<&TyRef>,
    ) -> Result<Option<DerefCast>, LowerError> {
        let Some(fd) = deref_callee_fun_decl(reg, first_arg_ty, self.llbc) else {
            return Ok(None);
        };
        if !is_deref_fundecl(fd, self.llbc) {
            return Ok(None);
        }
        // The body is the impl.  A one-word reinterpret would skip it.
        if crate::front::clause_spec::decl_has_unstructured_body(fd) {
            return Ok(None);
        }
        if let Some(leaf) = deref_impl_owner_leaf(self.llbc, fd)
            && matches!(leaf.as_str(), "Rc" | "Arc")
        {
            return Ok(None);
        }
        let Some(recv) = fd.signature.inputs.first() else {
            return Ok(None);
        };
        let Some(recv_node) =
            tyref_node(recv, self.llbc).and_then(|node| strip_ty_indirections(node, self.llbc))
        else {
            return Ok(None);
        };
        let self_node = if let Some(inner) = recv_node
            .as_object()
            .and_then(|obj| obj.get("Ref"))
            .and_then(serde_json::Value::as_array)
            .and_then(|arr| arr.get(1))
        {
            strip_ty_indirections(inner, self.llbc).unwrap_or(inner)
        } else {
            recv_node
        };
        let self_node_cow = type_node_peel_aliases_subst(self_node, self.llbc);
        let self_node = self_node_cow.as_deref().unwrap_or(self_node);
        if !self.deref_handle_is_one_pointer_word(self_node)? {
            return Ok(None);
        }
        let Some(root) = tyref_class_root_with(dest_ty, self.llbc, self.tombstoned_leaves) else {
            return Ok(None);
        };
        let is_manually_drop = adt_node_def_id(self_node)
            .and_then(|id| self.llbc.type_by_id(id))
            .is_some_and(|decl| decl.item_meta.name_path_str() == MANUALLY_DROP_PATH);
        if is_manually_drop && transparent_scalar_kind_for_path(&root, self.llbc).is_some() {
            return Ok(Some(DerefCast::Word));
        }
        Ok(Some(DerefCast::Pointer(root)))
    }

    /// `Self` of a bodyless `Deref` after peeling `&self`: one pointer
    /// word whose address is the pointee.  A published multi-field copy
    /// (`apply_published_structs`) keeps its field list and layout size.
    /// An Opaque foreign guard with no field list (`MutexGuard`) is one
    /// word iff that layout size is the pointer width — the size half of
    /// [`opaque_pointer_handle`], without requiring `repr(transparent)`.
    fn deref_handle_is_one_pointer_word(
        &self,
        self_node: &serde_json::Value,
    ) -> Result<bool, LowerError> {
        if one_word_pointer_pointee(self_node, self.llbc).is_some() {
            return Ok(true);
        }
        let Some(decl) = adt_node_def_id(self_node).and_then(|id| self.llbc.type_by_id(id)) else {
            // Unresolved owner keeps the ordinary thin-pointer treatment.
            return Ok(true);
        };
        if opaque_pointer_handle(decl, self.llbc)
            || transparent_handle_has_deref_class(
                decl,
                decl.def_id,
                self.llbc,
                self.tombstoned_leaves,
                self.gc_struct_ids,
                &self.raw_alloc_flavor_structs,
            )
        {
            return Ok(true);
        }
        let target = crate::front::mir::consteval::layout_target();
        let layout_size = decl
            .layout_for_target(self.llbc, &target)?
            .and_then(|layout| layout.size);
        let one_word_layout = self
            .llbc
            .target_pointer_size()
            .is_some_and(|width| layout_size == Some(u64::from(width)));
        Ok(match &decl.kind {
            TypeDeclKind::Struct(fields) => {
                let nonzst = fields
                    .iter()
                    .filter(|field| !field_is_zst(&field.ty, self.llbc))
                    .count();
                nonzst == 1 && one_word_layout
            }
            TypeDeclKind::Opaque | TypeDeclKind::Unknown => match layout_size {
                Some(_) => one_word_layout,
                None => true,
            },
            _ => false,
        })
    }

    /// `<String as Deref>::deref(&self) -> &str` / `<Vec<T> as
    /// Deref>::deref(&self) -> &[T]` (and their `deref_mut`).  Unlike the
    /// bodyless one-word handles [`Self::deref_cast_root`] reinterprets as
    /// a typed struct pointer, the owning-container deref returns the same
    /// value the lifted model already carries: Rust `String`/`&str` both
    /// lower to the immutable rpy_string and `Vec<T>`/`&[T]` both to the
    /// rpy_list, so `*s` is identity.  `deref_cast_root` returns `None`
    /// here (a `str`/slice target has no class root), so without this the
    /// callsite falls through to a `CallTarget::Method` `deref` getattr the
    /// rtyper cannot route on the classdef-less receiver.  Bind the
    /// destination to the argument instead, the same alias shape as the
    /// blanket-`into` identity above.
    pub(in crate::front::mir) fn is_container_identity_deref(&self, reg: &RegularCall) -> bool {
        self.is_container_identity_deref_for(reg, None, None)
    }

    /// [`Self::is_container_identity_deref`] with a known receiver and
    /// dest, so a Trait `Box<[T]>::deref` whose dest is a slice aliases.
    pub(in crate::front::mir) fn is_container_identity_deref_for(
        &self,
        reg: &RegularCall,
        first_arg_ty: Option<&TyRef>,
        dest_ty: Option<&TyRef>,
    ) -> bool {
        let Some(fd) = deref_callee_fun_decl(reg, first_arg_ty, self.llbc) else {
            return false;
        };
        if !is_deref_fundecl(fd, self.llbc) {
            return false;
        }
        impl_owner_path(self.llbc, fd)
            .is_some_and(|path| container_identity_deref_owner(&path, dest_ty, self.llbc))
    }

    /// A resolved `core::borrow::Borrow::borrow` whose impl is one of the
    /// core/alloc identity views and whose method has no extracted body.
    /// A `Clause` ref and a local impl with a body stay calls.
    pub(in crate::front::mir) fn is_std_borrow_identity(&self, reg: &RegularCall) -> bool {
        let CallKind::Trait(payload) = &reg.kind else {
            return false;
        };
        let Some(impl_id) = crate::front::clause_spec::resolved_trait_impl_id(payload, self.llbc)
        else {
            return false;
        };
        let Some((fn_id, _)) =
            crate::front::clause_spec::trait_impl_method(payload, Some(&reg.generics), self.llbc)
        else {
            return false;
        };
        let Some(fd) = self.llbc.fn_by_id(fn_id) else {
            return false;
        };
        if fd.has_unstructured_body() {
            return false;
        }
        if fd.item_meta.name_path_str().rsplit("::").next() != Some("borrow") {
            return false;
        }
        let Some(ti) = self.llbc.trait_impls_raw().get(impl_id as usize) else {
            return false;
        };
        let Some(trait_id) = ti
            .pointer("/impl_trait/id")
            .and_then(serde_json::Value::as_u64)
        else {
            return false;
        };
        let Some(td) = self.llbc.trait_by_id(trait_id) else {
            return false;
        };
        if td.item_meta.name_path_str() != "core::borrow::Borrow" {
            return false;
        }
        let Some(types) = ti
            .pointer("/impl_trait/generics/types")
            .and_then(serde_json::Value::as_array)
        else {
            return false;
        };
        let (Some(self_ty), Some(borrowed)) = (types.first(), types.get(1)) else {
            return false;
        };
        crate::front::std_identity::is_identity_borrow_pair(self_ty, borrowed, self.llbc)
    }

    /// `<String as AsRef<str>>::as_ref(&self) -> &str`,
    /// `String::as_str(&self) -> &str`, `Wtf8::as_str(&self) -> &str`, and
    /// `<String as Borrow<str>>::borrow(&self) -> &str`, and pyre's
    /// `as_str_unchecked(&Wtf8) -> &str` — every one
    /// returns a `&str` view of the same string, an identity in the
    /// lifted value model (Rust `String`/`&str`/`str`/`Wtf8`/`Wtf8Buf`
    /// all lower to the immutable rpy_string).  `as_str_unchecked` names
    /// the view `Wtf8::as_str` gives once its validity arm has been taken
    /// separately: `as_str` itself returns `Result<&str, Utf8Error>`,
    /// whose destination does not strip to `str`, so it fails the gate
    /// below and stays a wall.  Without the intercept the
    /// call keeps a `CallTarget::Method` `as_ref` getattr the rtyper
    /// cannot route on the classdef-less string receiver (the `Cannot
    /// find attribute "as_ref" on UnicodeString` wall).  Bind the
    /// destination to the receiver instead, the same alias shape as the
    /// container deref above, except a rust-heap `{cap, ptr, len}`
    /// interpolant is `Repr.rtype_str` ([`Self::bind_str_view_of_receiver`]).
    /// Gated on the receiver being a string-family value
    /// (`tyref_is_string_family`: already-STR `str`/`Wtf8`/`Wtf8Buf` or a
    /// rust-heap `String`), more precise than the impl owner-leaf, plus
    /// the `str`-typed result so `AsRef<[u8]>` is the `as_bytes` byte view
    /// ([`Self::is_string_as_bytes_identity`]) and `AsRef<OsStr>` /
    /// `AsRef<Path>` keep their ordinary lowering.
    pub(in crate::front::mir) fn is_string_to_str_identity(
        &self,
        reg: &RegularCall,
        first_arg_ty: Option<&TyRef>,
        dest_ty: &TyRef,
    ) -> bool {
        let leaf_owned: Option<String> = match &reg.kind {
            CallKind::Fun(FunId::Regular { id }) => self.llbc.fn_by_id(*id).and_then(|fd| {
                fd.item_meta
                    .name_path_str()
                    .rsplit("::")
                    .next()
                    .map(str::to_string)
            }),
            CallKind::Trait(payload) => {
                trait_payload_path_and_method(payload, self.llbc).map(|(_, method)| method)
            }
            _ => None,
        };
        let Some(leaf) = leaf_owned else {
            return false;
        };
        if !matches!(
            leaf.as_str(),
            "as_ref" | "as_str" | "as_str_unchecked" | "borrow"
        ) {
            return false;
        }
        if !first_arg_ty.is_some_and(|ty| tyref_is_string_family(ty, self.llbc)) {
            return false;
        }
        tyref_strips_to_str(dest_ty, self.llbc)
    }

    /// `<String as Index<RangeFull>>::index` (`&string[..]`): the whole
    /// string, the same view [`Self::is_string_to_str_identity`] names. A
    /// bounded range is a slice (`rstr.py` `ll_stringslice_startstop`) and
    /// stays an ordinary call.
    pub(in crate::front::mir) fn is_string_rangefull_index_identity(
        &self,
        reg: &RegularCall,
        first_arg_ty: Option<&TyRef>,
        index_ty: Option<&TyRef>,
        dest_ty: &TyRef,
    ) -> bool {
        regular_call_name_path(reg, self.llbc)
            .is_some_and(|path| path.rsplit("::").next() == Some("index"))
            && first_arg_ty.is_some_and(|ty| tyref_is_string_family(ty, self.llbc))
            && index_ty.is_some_and(|ty| tyref_to_ast_string(ty, self.llbc) == "RangeFull")
            && tyref_strips_to_str(dest_ty, self.llbc)
    }

    /// `PathBuf::as_path` → `&Path` and `OsString::as_os_str` → `&OsStr`.
    /// Dest and receiver are [`tyref_is_os_path_family`]; the view is
    /// [`Self::bind_str_view_of_receiver`]. Kept off
    /// [`tyref_is_string_family`] so `AsRef<Path>` stays ordinary.
    pub(in crate::front::mir) fn is_os_path_view_identity(
        &self,
        reg: &RegularCall,
        first_arg_ty: Option<&TyRef>,
        dest_ty: &TyRef,
    ) -> bool {
        let leaf_owned: Option<String> = match &reg.kind {
            CallKind::Fun(FunId::Regular { id }) => self.llbc.fn_by_id(*id).and_then(|fd| {
                fd.item_meta
                    .name_path_str()
                    .rsplit("::")
                    .next()
                    .map(str::to_string)
            }),
            CallKind::Trait(payload) => {
                trait_payload_path_and_method(payload, self.llbc).map(|(_, method)| method)
            }
            _ => None,
        };
        let Some(leaf) = leaf_owned else {
            return false;
        };
        if !matches!(leaf.as_str(), "as_path" | "as_os_str") {
            return false;
        }
        first_arg_ty.is_some_and(|ty| tyref_is_os_path_family(ty, self.llbc))
            && tyref_is_os_path_family(dest_ty, self.llbc)
    }

    /// `utf8_payload_wtf8(*const UnicodeValueStorage) -> &Wtf8` — the STR
    /// header is already the string value (`Utf8Str` maps to `ValueType::Str`).
    pub(in crate::front::mir) fn is_utf8_payload_wtf8_identity(&self, reg: &RegularCall) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        let Some(fd) = self.llbc.fn_by_id(*id) else {
            return false;
        };
        fd.item_meta.name_path_str().rsplit("::").next() == Some("utf8_payload_wtf8")
    }

    /// `prebuilt_str_storage(&str) -> *mut UnicodeValueStorage` — the
    /// prebuilt rstr `STR` of a literal (`CONST_STR_CACHE`), the value its
    /// `&str` already lowers to.
    pub(in crate::front::mir) fn is_prebuilt_str_storage_identity(
        &self,
        reg: &RegularCall,
    ) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        let Some(fd) = self.llbc.fn_by_id(*id) else {
            return false;
        };
        matches!(
            fd.item_meta.name_path_str(),
            "pyre_object::unicodeobject::prebuilt_str_storage"
                | "pyre_object::unicodeobject::prebuilt_wtf8_storage"
        )
    }

    /// `utf8_payload_bytes(*const UnicodeValueStorage) -> &[u8]` — byte view
    /// of the same rstr `STR` header.
    pub(in crate::front::mir) fn is_utf8_payload_bytes_identity(&self, reg: &RegularCall) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        let Some(fd) = self.llbc.fn_by_id(*id) else {
            return false;
        };
        fd.item_meta.name_path_str().rsplit("::").next() == Some("utf8_payload_bytes")
    }

    pub(in crate::front::mir) fn is_w_str_storage(&self, reg: &RegularCall) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        self.llbc.fn_by_id(*id).is_some_and(|fd| {
            fd.item_meta.name_path_str().rsplit("::").next() == Some("w_str_storage")
        })
    }

    pub(in crate::front::mir) fn is_bytes_block_chars(&self, reg: &RegularCall) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        self.llbc.fn_by_id(*id).is_some_and(|fd| {
            fd.item_meta.name_path().rsplit("::").next() == Some("bytes_block_chars")
        })
    }

    pub(in crate::front::mir) fn graph_is_bytes_block_chars_or_string_view(&self) -> bool {
        self.graph
            .name
            .rsplit("::")
            .next()
            .unwrap_or(&self.graph.name)
            == "bytes_block_chars"
    }

    pub(in crate::front::mir) fn is_w_bytes_data(&self, reg: &RegularCall) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        self.llbc.fn_by_id(*id).is_some_and(|fd| {
            fd.item_meta.name_path_str().rsplit("::").next() == Some("w_bytes_data")
        })
    }

    pub(in crate::front::mir) fn is_w_bytes_block(&self, reg: &RegularCall) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        self.llbc.fn_by_id(*id).is_some_and(|fd| {
            fd.item_meta.name_path_str().rsplit("::").next() == Some("w_bytes_block")
        })
    }

    /// `W_BytesObject.data` as `rstr.py` `STR` (`W_BytesObject._value`).
    pub(in crate::front::mir) fn emit_w_bytes_data_str_read(
        &mut self,
        bb_id: BlockId,
        base: Variable,
    ) -> Variable {
        self.emit_w_bytes_data_field_read(bb_id, base, ValueType::Str)
    }

    /// Copy a `STR` into a list of unsigned (`Vec<u8>`). `list(str)` yields
    /// `Char`. Inverse of `rstr.py` `LLHelpers.ll_join_chars`.
    pub(in crate::front::mir) fn emit_ll_str_to_u8_list(
        &mut self,
        bb_id: BlockId,
        s: Variable,
    ) -> Variable {
        let dest = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::GcRef);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(dest.clone()),
            kind: OpKind::Call {
                target: CallTarget::function_path([crate::front::join_chars::LL_STR2UINTLIST]),
                args: crate::model::call_args(vec![s]),
                result_ty: ValueType::Ref(None),
            },
        });
        dest
    }

    /// `{chars address, length}` of a `Ptr(STR)` header. Owner → window is a
    /// borrow: `rffi.get_raw_address_of_string` (`rgc.can_move` →
    /// `rgc.move_out_of_nursery`, then `offsetof(STR, 'chars')`) plus
    /// `__strlen`.
    pub(in crate::front::mir) fn emit_str_to_window(
        &mut self,
        mir_bb: usize,
        header: Variable,
    ) -> (Variable, Variable, Variable) {
        let owner = header.clone();
        let bb_id = self.emit_bb(mir_bb);
        let data = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Signed);
        stamp_as_ccharp(&data);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(data.clone()),
            kind: OpKind::Call {
                target: CallTarget::FunctionPath {
                    segments: vec![
                        crate::runtime_names::shims::GET_RAW_ADDRESS_OF_STRING.to_string(),
                    ],
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: crate::model::call_args(vec![header.clone()]),
                result_ty: ValueType::Int,
            },
        });
        let len = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Signed);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(len.clone()),
            kind: OpKind::Call {
                target: CallTarget::FunctionPath {
                    segments: vec!["__strlen".to_string()],
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: crate::model::call_args(vec![header]),
                result_ty: ValueType::Int,
            },
        });
        (data, len, owner)
    }

    /// Items address of a resizable byte list
    /// (`rgc.nonmoving_raw_ptr_for_resizable_list`). Result is CCHARP.
    pub(in crate::front::mir) fn emit_list_items_ccharp(
        &mut self,
        mir_bb: usize,
        list: Variable,
    ) -> Variable {
        if list
            .concretetype()
            .as_ref()
            .is_some_and(lltype_is_raw_char_array_ptr)
        {
            // Already the items address (`rffi.py` `CCHARP`). A second
            // `nonmoving_raw_ptr_for_resizable_list` would annotate the
            // CCHARP as a list (`rgc.py` `_check_resizable_list_of_chars`).
            return self.ensure_window_ccharp(mir_bb, list);
        }
        let bb_id = self.emit_bb(mir_bb);
        let data = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Signed);
        stamp_as_ccharp(&data);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(data.clone()),
            kind: OpKind::Call {
                target: CallTarget::FunctionPath {
                    segments: vec![
                        crate::runtime_names::shims::NONMOVING_RAW_PTR_FOR_RESIZABLE_LIST
                            .to_string(),
                    ],
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: crate::model::call_args(vec![list]),
                result_ty: ValueType::Int,
            },
        });
        self.ensure_window_ccharp(mir_bb, data)
    }

    /// `{items address, length}` of a `Vec<u8>` / `&mut [u8]` list.
    /// A native kind-None `Vec` is `(ll_vec_as_ptr, ll_vec_as_len)`
    /// (`rlist.py` `ll_items` / `ll_length`). Other owners are a borrow
    /// (`rgc.nonmoving_raw_ptr_for_resizable_list`). A fixed-size list
    /// (`Box<[u8]>` / `[u8; N]`) has no raw pointer:
    /// `rgc._check_resizable_list_of_chars` forces `listdef.resize()`.
    pub(in crate::front::mir) fn emit_list_to_window(
        &mut self,
        mir_bb: usize,
        list: Variable,
        src_ty: Option<&TyRef>,
    ) -> Result<(Variable, Variable), LowerError> {
        if let Some(len) = self.window_len_companion(&list) {
            let bb_id = self.emit_bb(mir_bb);
            let len = self.bind_array_view_len_in_block(bb_id, len);
            return Ok((self.ensure_window_ccharp(mir_bb, list), len));
        }
        // Native kind-None `Vec` (`Vec<u8>`): `{cap, ptr, len}`. The
        // window is `(ll_vec_as_ptr, ll_vec_as_len)` (`rlist.py`
        // `ll_items` / `ll_length`). `__len` / `ArrayLen` on that
        // header is `ll_fixed_length` / `getarraysize`
        // (`jtransform.py` `rewrite_op_getarraysize`) and reads
        // `VEC_CAP_WORD`. A CCHARP items word is already that
        // window; pairing it again reads `{cap, ptr, len}` from the
        // payload.
        if list
            .concretetype()
            .as_ref()
            .is_some_and(lltype_is_raw_char_array_ptr)
        {
            return Err(LowerError::Unsupported(
                "emit_list_to_window: window data word without a length".to_string(),
            ));
        }
        if self.var_or_ty_is_native_kind_none_vec(&list, src_ty) {
            if let Some((ptr, len)) = self.window_of_native_vec(&list) {
                let bb_id = self.emit_bb(mir_bb);
                let len = self.bind_array_view_len_in_block(bb_id, len);
                return Ok((self.ensure_window_ccharp(mir_bb, ptr), len));
            }
            let owner = list.clone();
            let (ptr, len) = self.pair_of_native_vec(mir_bb, list, true);
            self.record_native_vec_window(owner.clone(), ptr.clone(), len.clone());
            self.capture_window_owner_of_var(&owner, Some(owner.clone()));
            return Ok((ptr, len));
        }
        let bb_id = self.emit_bb(mir_bb);
        if let Some(data) =
            self.window_fat_component(bb_id, &list, crate::model::VecFieldPart::FatData)
        {
            let len = self
                .window_fat_component(bb_id, &list, crate::model::VecFieldPart::FatLen)
                .unwrap_or_else(|| {
                    let len = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Signed);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(len.clone()),
                        kind: OpKind::ArrayLen {
                            base: list.clone(),
                            array_type_id: Some("[u8]".to_string()),
                            array: Some(crate::codewriter::call::gcarray_char()),
                            nolength: false,
                            gckind: crate::model::ArrayGcKind::Gc,
                        },
                    });
                    len
                });
            return Ok((self.ensure_window_ccharp(mir_bb, data), len));
        }
        if src_ty.is_some_and(|ty| tyref_is_fixed_u8_list(ty, self.llbc)) {
            return Err(LowerError::Unsupported(
                "fixed-size list has no nonmoving raw ptr (rgc._check_resizable_list_of_chars)"
                    .to_string(),
            ));
        }
        let owner = list.clone();
        let data = self.emit_list_items_ccharp(mir_bb, list.clone());
        let bb_id = self.emit_bb(mir_bb);
        // `<Vec<u8>>::len()` on a `SomeList` receiver is `__len`
        // ([`Self::is_container_len`]; `rlist.py` `ll_length`).
        let len = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Signed);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(len.clone()),
            kind: OpKind::Call {
                target: CallTarget::FunctionPath {
                    segments: vec!["__len".to_string()],
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: crate::model::call_args(vec![list]),
                result_ty: ValueType::Int,
            },
        });
        self.capture_window_owner_of_var(&owner, Some(owner.clone()));
        Ok((data, len))
    }

    /// Window data word is `CCHARP` (int-kind address) on every link.
    /// A GC fat box is split; a GC header is `rffi.cast(CCHARP, p)`;
    /// a Signed / unstamped Integer address is `cast_int_to_ptr(CCHARP, int)`
    /// (`lltype.py` `ann_cast_int_to_ptr`, `rffi.py` `rffi.cast`) so
    /// `rffi.py` `charpsize2str` merge does not union `Ptr(Array)` with
    /// `Integer`.
    pub(in crate::front::mir) fn ensure_window_ccharp(
        &mut self,
        mir_bb: usize,
        ptr: Variable,
    ) -> Variable {
        if self.is_fat_box_var(&ptr)
            && let Ok((data, _)) = self.split_window_value(mir_bb, ptr.clone())
        {
            return data;
        }
        let bb_id = self.emit_bb(mir_bb);
        self.coerce_ccharp_in_block(bb_id, ptr)
    }

    /// Stamp or wrap `ptr` as `rffi.py` `CCHARP` in `bb_id`.
    /// Already-`CCHARP` producers (`str2charp` / `get_nonmovingbuffer` /
    /// `cast_int_to_ptr`) alias. An Input is classified from its declared
    /// type: a raw `*u8` is already `CCHARP`; a raw pointer to any other
    /// pointee is one `rffi.cast` (`ll2ctypes.py` `ForceCastEntry`); a
    /// declared integer or a reference to one is `cast_int_to_ptr`
    /// (`lltype.py` `ann_cast_int_to_ptr`). A Call (`cast_ptr_to_int`) /
    /// Const / BinOp address word is `cast_int_to_ptr` at this producer.
    pub(in crate::front::mir) fn coerce_ccharp_in_block(
        &mut self,
        bb_id: BlockId,
        ptr: Variable,
    ) -> Variable {
        if self.var_already_ccharp(&ptr) {
            stamp_as_ccharp(&ptr);
            return ptr;
        }
        match self.input_ccharp_kind(&ptr) {
            Some(InputCcharpKind::AlreadyCcharp) => {
                stamp_as_ccharp(&ptr);
                return ptr;
            }
            Some(InputCcharpKind::ForceCast) => {
                return emit_rffi_cast(
                    &mut self.graph,
                    bb_id,
                    ptr,
                    (*crate::translator::rtyper::lltypesystem::rffi::CCHARP).clone(),
                );
            }
            Some(InputCcharpKind::CastIntToPtr) => {
                return emit_cast_int_to_ccharp(&mut self.graph, bb_id, ptr);
            }
            None => {}
        }
        if self.var_is_gc_ref_value(&ptr) {
            return emit_rffi_cast_to_carray_ptr(
                &mut self.graph,
                bb_id,
                ptr,
                &crate::translator::rtyper::lltypesystem::lltype::LowLevelType::Char,
            );
        }
        // `rbuiltin.py` `gen_cast`: a raw `Ptr` ORIG (`rffi.CCHARP` /
        // `VOIDP`) is Ptr → Ptr (`rffi.cast`). `history.py` `getkind`
        // `'int'` is the register bank, not ORIG.
        if orig_lltype_is_ptr(&ptr) {
            return emit_rffi_cast(
                &mut self.graph,
                bb_id,
                ptr,
                (*crate::translator::rtyper::lltypesystem::rffi::CCHARP).clone(),
            );
        }
        if self.var_is_int_kind(&ptr) {
            emit_cast_int_to_ccharp(&mut self.graph, bb_id, ptr)
        } else {
            ptr
        }
    }

    /// `usize` / raw pointer whose window data word is not yet `CCHARP`.
    pub(in crate::front::mir) fn mir_ty_is_raw_ptr_or_int(&self, ty: Option<&TyRef>) -> bool {
        let Some(ty) = ty else {
            return false;
        };
        if tyref_is_raw_pointer(ty, self.llbc) {
            return true;
        }
        matches!(self.value_type_of(ty), ValueType::Int | ValueType::Unsigned)
    }

    /// `from_raw_parts{,_mut}` data word: cast a raw pointer / integer to
    /// `CCHARP` at this producer (`lltype.py` `ann_cast_int_to_ptr`).
    pub(in crate::front::mir) fn emit_window_from_raw_parts_ptr(
        &mut self,
        mir_bb: usize,
        ptr: Variable,
        ptr_ty: Option<&TyRef>,
    ) -> Variable {
        if self.mir_ty_is_raw_ptr_or_int(ptr_ty)
            && !ptr.concretetype().as_ref().is_some_and(lltype_is_ccharp)
        {
            let bb_id = self.emit_bb(mir_bb);
            if self.var_is_gc_ref_value(&ptr) {
                return self.emit_gc_ref_as_ccharp(mir_bb, ptr);
            }
            if orig_lltype_is_ptr(&ptr) {
                return emit_rffi_cast(
                    &mut self.graph,
                    bb_id,
                    ptr,
                    (*crate::translator::rtyper::lltypesystem::rffi::CCHARP).clone(),
                );
            }
            emit_cast_int_to_ccharp(&mut self.graph, bb_id, ptr)
        } else {
            self.ensure_window_ccharp(mir_bb, ptr)
        }
    }

    /// CCHARP operand for `llmemory.raw_memcopy` of a window.
    /// Already-`CCHARP` aliases (`lltype.py` `ann_cast_int_to_ptr` of a
    /// CCHARP is CCHARP→Integer). An Integer / unstamped word is a fresh
    /// `cast_int_to_ptr(CCHARP, int)` so a carried Integer local is not
    /// this operand.
    pub(in crate::front::mir) fn ccharp_memcopy_operand(
        &mut self,
        mir_bb: usize,
        ptr: Variable,
    ) -> Variable {
        if self.var_already_ccharp(&ptr) {
            return ptr;
        }
        let bb_id = self.emit_bb(mir_bb);
        if self.var_is_gc_ref_value(&ptr) {
            return self.emit_gc_ref_as_ccharp(mir_bb, ptr);
        }
        if orig_lltype_is_ptr(&ptr) {
            return emit_rffi_cast(
                &mut self.graph,
                bb_id,
                ptr,
                (*crate::translator::rtyper::lltypesystem::rffi::CCHARP).clone(),
            );
        }
        emit_cast_int_to_ccharp(&mut self.graph, bb_id, ptr)
    }

    /// Length word of a window data `var`, if this frame already holds it.
    /// A one-word list view that copied an already-split window records
    /// that length outside `local_var` (`record_numeric_array_view_len`).
    pub(in crate::front::mir) fn window_len_companion(&self, var: &Variable) -> Option<Variable> {
        for (local, slot) in self.local_var.iter().enumerate() {
            let Some(value) = slot.as_ref() else {
                continue;
            };
            match value {
                LocalValue::Pair(ptr, len, _, _) if ptr == var => return Some(len.clone()),
                LocalValue::One(ptr) | LocalValue::Impossible(ptr) if ptr == var => {
                    if let Some(shadow) = self.len_shadow.get(local).copied().flatten()
                        && let Some(LocalValue::One(len)) =
                            self.local_var.get(shadow).and_then(|slot| slot.as_ref())
                    {
                        return Some(len.clone());
                    }
                }
                _ => {}
            }
        }
        self.array_view_logical_len_for_var(var)
    }

    /// Window → STR copy (`rffi.py` `charpsize2str`).
    ///
    /// Upstream is `mallocfn(size)` (`rstr.py` `mallocstr`) plus
    /// `copy_raw_to_string(cp, ll_str, 0, size)` plus `hlstrtype(ll_str)`.
    /// The dest is rstr `STR`. The interned
    /// `majit_rlib::rffi::buffer::charpsize2str` graph returns
    /// `Result<Vec<u8>, MemoryError>` and must not be the Call target of
    /// this dest-Str site. Dest-list window copies go through
    /// [`Self::emit_ll_charpsize2uintlist`].
    pub(in crate::front::mir) fn emit_charpsize2str(
        &mut self,
        mir_bb: usize,
        ptr: Variable,
        len: Variable,
    ) -> Variable {
        let ptr = {
            let coerced = self.ensure_window_ccharp(mir_bb, ptr);
            stamp_as_ccharp(&coerced);
            coerced
        };
        let bb_id = self.emit_bb(mir_bb);
        self.push_charpsize2str(bb_id, ptr, len)
    }

    pub(in crate::front::mir) fn push_charpsize2str(
        &mut self,
        bb_id: BlockId,
        ptr: Variable,
        len: Variable,
    ) -> Variable {
        // `rffi.py` `charpsize2str(cp, size)`: `cp` is `CCHARP`. A diamond
        // Ok-arm extra is a fresh phi; coerce in this block so a raw
        // address word is `rffi.cast` / `cast_int_to_ptr` at the producer.
        let ptr = self.coerce_ccharp_in_block(bb_id, ptr);
        let header = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::GcRef);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(header.clone()),
            kind: OpKind::Call {
                target: CallTarget::function_path([crate::front::join_chars::LL_CHARPSIZE2STR]),
                args: crate::model::call_args(vec![ptr, len]),
                result_ty: ValueType::Str,
            },
        });
        stamp_as_rstr_str(&header);
        header
    }

    /// NUL-terminated CCHARP → STR (`rffi.py` `charp2str`).
    /// The front spells `__majit_charp2str`; the HOST_ENV builtin
    /// annotates `s_str0()` and rtype `gendirectcall`s `ll_charp2str`.
    pub(in crate::front::mir) fn emit_charp2str(
        &mut self,
        mir_bb: usize,
        ptr: Variable,
    ) -> Variable {
        let bb_id = self.emit_bb(mir_bb);
        self.push_charp2str(bb_id, ptr)
    }

    pub(in crate::front::mir) fn push_charp2str(
        &mut self,
        bb_id: BlockId,
        ptr: Variable,
    ) -> Variable {
        let header = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::GcRef);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(header.clone()),
            kind: OpKind::Call {
                target: CallTarget::function_path([crate::runtime_names::shims::CHARP2STR]),
                args: crate::model::call_args(vec![ptr]),
                result_ty: ValueType::Str,
            },
        });
        stamp_as_rstr_str(&header);
        header
    }

    /// Integer / CCHARP word used as `&str`. A window data word copies
    /// `len` bytes (`charpsize2str`); a NUL-terminated C string copies
    /// until NUL (`charp2str`). 1-arg `cast_int_to_ptr` of `Int → Str`
    /// is `Ptr(MAJIT_REF_OPAQUE)` (`lltype.py` `ann_cast_int_to_ptr`).
    pub(in crate::front::mir) fn emit_int_word_as_rstr_str(
        &mut self,
        mir_bb: usize,
        ptr: Variable,
    ) -> Variable {
        if let Some(orig) = self.cast_ptr_to_int_src.get(&ptr).cloned() {
            return orig;
        }
        if let Some(len) = self.window_len_companion(&ptr) {
            let data = self.ensure_window_ccharp(mir_bb, ptr);
            return self.emit_charpsize2str(mir_bb, data, len);
        }
        let data = self.ensure_window_ccharp(mir_bb, ptr);
        self.emit_charp2str(mir_bb, data)
    }

    /// A raw `*u8` argument is `CCHARP`. Stamp an already-int actual so
    /// `getcalldescr` sees Int-kind, matching the callee Input.
    /// FunDecl inputs and the operand place type both count: a
    /// `monomorphize:false` TypeVar on the decl still has a `*mut u8`
    /// place, and a residual whose `CallKind` is not `FunId::Regular`
    /// still has that place.
    ///
    /// A GC-ref actual stays the GC header inside an items-base accessor:
    /// `<*mut u8>::add` there aliases to it, and converting it to CCHARP
    /// would make the return arm Int beside a GC `null_mut`. Window callees
    /// that return `Vec<u8>` (`charpsize2str`) still `rffi.cast` the header.
    pub(in crate::front::mir) fn coerce_ccharp_call_args(
        &mut self,
        mir_bb: usize,
        reg: &RegularCall,
        mut args: Vec<Variable>,
        arg_tys: &[Option<TyRef>],
    ) -> Vec<Variable> {
        let mut stamp = vec![false; args.len()];
        let mut convert_window = false;
        if let CallKind::Fun(FunId::Regular { id }) = &reg.kind
            && let Some(fd) = self.llbc.fn_by_id(*id)
        {
            convert_window = tyref_returns_u8_list(&fd.signature.output, self.llbc);
            for (i, ty) in fd.signature.inputs.iter().enumerate() {
                if i < stamp.len() && tyref_is_raw_u8_ptr(ty, self.llbc) {
                    stamp[i] = true;
                }
            }
        }
        for (i, ty) in arg_tys.iter().enumerate() {
            if i < stamp.len()
                && ty
                    .as_ref()
                    .is_some_and(|ty| tyref_is_raw_u8_ptr(ty, self.llbc))
            {
                stamp[i] = true;
            }
        }
        for (i, should) in stamp.iter().enumerate() {
            if !*should {
                continue;
            }
            // An items-base accessor keeps `llmemory.cast_ptr_to_adr`
            // (Address), including after dest `*mut u8` banks `int`.
            // CCHARP overlay would recast the collapsed header.
            if !convert_window && graph_is_items_block_base_accessor(&self.graph.name) {
                continue;
            }
            // Stamp only an int-kind source (`rffi.py` `CCHARP`). A
            // declared raw pointer that is not `*u8` is one `rffi.cast`
            // (`ll2ctypes.py` `ForceCastEntry`). A Ref-banked GC start
            // still `rffi.cast`s via `cast_ptr_to_int`. An items-base
            // accessor aliases `<*mut u8>::add` to the GC header
            // (`rlist.py` `ll_items`); ForceCast of that Input would
            // make the offset arm Int beside a GC `null_mut`.
            let accessor = graph_is_items_block_base_accessor(&self.graph.name);
            if self.var_is_int_kind(&args[i])
                || (matches!(
                    self.input_ccharp_kind(&args[i]),
                    Some(InputCcharpKind::ForceCast)
                ) && (convert_window || !accessor))
            {
                let coerced = self.ensure_window_ccharp(mir_bb, args[i].clone());
                stamp_as_ccharp(&coerced);
                args[i] = coerced;
            } else {
                args[i] = self.emit_gc_ref_as_ccharp(mir_bb, args[i].clone());
            }
        }
        args
    }

    /// Window → unsigned list (`rlist.py` `ll_newlist` + `ll_setitem_fast`
    /// of `size` raw chars from `cp`). The interned
    /// `majit_rlib::rffi::buffer::charpsize2str` graph returns
    /// `Result<Vec<u8>, MemoryError>` and is not this copy.
    pub(in crate::front::mir) fn emit_ll_charpsize2uintlist(
        &mut self,
        mir_bb: usize,
        ptr: Variable,
        len: Variable,
    ) -> Variable {
        let dest = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::GcRef);
        let ptr = {
            let coerced = self.ensure_window_ccharp(mir_bb, ptr);
            stamp_as_ccharp(&coerced);
            coerced
        };
        let bb_id = self.emit_bb(mir_bb);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(dest.clone()),
            kind: OpKind::Call {
                target: CallTarget::function_path([
                    crate::front::join_chars::LL_CHARPSIZE2UINTLIST,
                ]),
                args: crate::model::call_args(vec![ptr, len]),
                result_ty: ValueType::Ref(None),
            },
        });
        dest
    }

    /// Window → append onto an existing unsigned list (`rlist.py`
    /// `ll_extend_with_str` / `_ll_resize_ge` then `ll_setitem_fast`
    /// of `size` raw chars from `cp`).
    pub(in crate::front::mir) fn emit_ll_extend_with_charp(
        &mut self,
        mir_bb: usize,
        lst: Variable,
        ptr: Variable,
        len: Variable,
    ) {
        let ptr = {
            let coerced = self.ensure_window_ccharp(mir_bb, ptr);
            stamp_as_ccharp(&coerced);
            coerced
        };
        let bb_id = self.emit_bb(mir_bb);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: None,
            kind: OpKind::ExtendWithCharp {
                lst,
                cp: ptr,
                count: len,
            },
        });
    }

    /// One-byte `raw_load` at `data + index` (`CCHARP`).
    ///
    /// The result is `Signed` (`rstr.py` `CHAR`): `Unknown` banks as `'r'`
    /// and `rewrite_op_raw_load` would wrap the byte in `cast_int_to_ptr`.
    pub(in crate::front::mir) fn emit_window_raw_load(
        &mut self,
        mir_bb: usize,
        data: Variable,
        index: Variable,
    ) -> Variable {
        let bb_id = self.emit_bb(mir_bb);
        let loaded = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Signed);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(loaded.clone()),
            kind: OpKind::RawLoad {
                base: data,
                offset: index,
                item_ty: ValueType::Unsigned,
                itemsize: 1,
                is_item_signed: false,
            },
        });
        loaded
    }

    /// One-byte `raw_store` at `data + index` (`CCHARP`), the write half of
    /// [`Self::emit_window_raw_load`].
    pub(in crate::front::mir) fn emit_window_raw_store(
        &mut self,
        mir_bb: usize,
        data: Variable,
        index: Variable,
        value: Variable,
    ) {
        let bb_id = self.emit_bb(mir_bb);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: None,
            kind: OpKind::RawStore {
                base: data,
                offset: index,
                value,
                item_ty: ValueType::Unsigned,
                itemsize: 1,
                is_item_signed: false,
            },
        });
    }

    /// The items pointer of `*s` when `s` is a `&mut [u8]` over a native
    /// `Vec<u8>` header ([`native_vec_header_locals`]). Its items are bytes
    /// behind `ll_vec_as_ptr`, not the `items` array of a GC list.
    pub(in crate::front::mir) fn native_mut_u8_items(
        &mut self,
        mir_bb: usize,
        place: &Place,
    ) -> Result<Option<Variable>, LowerError> {
        let PlaceKind::Projection(slice, ProjectionElem::Atom(atom)) = &place.kind else {
            return Ok(None);
        };
        let PlaceKind::Local(local) = slice.kind else {
            return Ok(None);
        };
        if atom != "Deref"
            || !tyref_is_mut_u8_slice(&slice.ty, self.llbc)
            || !self
                .native_vec_header_locals
                .get(local as usize)
                .copied()
                .unwrap_or(false)
        {
            return Ok(None);
        }
        if let Some((ptr, _)) = self.pair_place_parts(mir_bb, slice)? {
            return Ok(Some(ptr));
        }
        let header = self.resolve_place(mir_bb, (**slice).clone())?;
        let (ptr, _) = self.owner_to_window(mir_bb, header, Some(&slice.ty))?;
        Ok(Some(ptr))
    }

    /// Byte-stride `data + k` of a window (`direct_ptradd` of `Char`).
    pub(in crate::front::mir) fn window_ptr_add(
        &mut self,
        mir_bb: usize,
        ptr: Variable,
        count: Variable,
    ) -> Variable {
        let bb_id = self.emit_bb(mir_bb);
        let item = item_lltype_for_size(1);
        let addr = push_direct_ptradd(&mut self.graph, bb_id, ptr, count, &item);
        self.ensure_window_ccharp(mir_bb, addr)
    }

    /// Item-stride `data + i*sizeof(T)` of leftover F1 `&[T]`
    /// (`jtransform.py` `rewrite_op_direct_ptradd`; `rlist.py`
    /// `ll_getitem_fast`).
    pub(in crate::front::mir) fn leftover_f1_item_ptr_add(
        &mut self,
        mir_bb: usize,
        ptr: Variable,
        count: Variable,
        item_bytes: i64,
    ) -> Variable {
        let bb_id = self.emit_bb(mir_bb);
        let item = item_lltype_for_size(item_bytes);
        push_direct_ptradd(&mut self.graph, bb_id, ptr, count, &item)
    }

    /// Base of `xs[i]` whose item is a window byte (`s[i]` or `(*s)[i]`).
    pub(in crate::front::mir) fn place_is_window_index_base(&self, place: &Place) -> bool {
        if self.place_is_list_view(place) {
            return false;
        }
        if tyref_is_u8_window(&place.ty, self.llbc)
            || tyref_is_shared_u8_slice(&place.ty, self.llbc)
        {
            return true;
        }
        if let PlaceKind::Projection(inner, ProjectionElem::Atom(atom)) = &place.kind
            && atom == "Deref"
            && tyref_is_u8_window(&inner.ty, self.llbc)
        {
            return true;
        }
        false
    }

    /// `(ptr, len)` of a window operand, `None` when `op` is not a window.
    pub(in crate::front::mir) fn window_operand(
        &mut self,
        mir_bb: usize,
        op: &Operand,
    ) -> Result<Option<(Variable, Variable)>, LowerError> {
        let place = match op {
            Operand::Copy(place) | Operand::Move(place) => place,
            Operand::Const(_) => return Ok(None),
        };
        if place_is_bare_global(place) {
            return Ok(None);
        }
        // A `&&[u8]` with a length slot is the window it aliases. One
        // without a slot is one word and never a place to load a pair from.
        if tyref_is_shared_ref_to_u8_window(&place.ty, self.llbc) {
            return self.pair_place_parts(mir_bb, place);
        }
        let window_place = tyref_is_u8_window(&place.ty, self.llbc)
            || tyref_is_mut_u8_slice(&place.ty, self.llbc)
            || matches!(
                &place.kind,
                PlaceKind::Projection(inner, ProjectionElem::Atom(atom))
                    if atom == "Deref"
                        && (tyref_is_u8_window(&inner.ty, self.llbc)
                            || tyref_is_mut_u8_slice(&inner.ty, self.llbc))
            )
            || matches!(
                &place.kind,
                PlaceKind::Projection(inner, ProjectionElem::Tagged(v))
                    if (v.get("Field").is_some() || v.get("Downcast").is_some())
                        && (tyref_is_u8_window(&inner.ty, self.llbc)
                            || tyref_is_mut_u8_slice(&inner.ty, self.llbc))
            );
        if window_place && let Some((ptr, len)) = self.pair_place_parts(mir_bb, place)? {
            return Ok(Some((self.ensure_window_ccharp(mir_bb, ptr), len)));
        }
        if self.operand_is_string_byte_view(op) || self.operand_is_list_view(op) {
            return Ok(None);
        }
        if !window_place {
            return Ok(None);
        }
        if let PlaceKind::Local(local) = place.kind {
            // A `&mut [u8]` parameter has no length slot (F4): it stays the
            // one-word list. Body locals of that type take a slot and are
            // the `{ptr, len}` view (`rffi.ptradd` / `rgc.ll_arraycopy` /
            // `rlist.py` `ll_listsetslice`).
            if tyref_is_mut_u8_slice(&place.ty, self.llbc)
                && self
                    .len_shadow
                    .get(local as usize)
                    .copied()
                    .flatten()
                    .is_none()
            {
                return Ok(None);
            }
            let var = self.resolve_place(mir_bb, place.clone())?;
            if self.local_holds_str_view(local as usize) || self.var_is_str_repr(&var) {
                let (ptr, len, owner) = self.emit_str_to_window(mir_bb, var);
                self.bind_window_owner_shadow(local as usize, Some(owner));
                return Ok(Some((self.ensure_window_ccharp(mir_bb, ptr), len)));
            }
            if self
                .len_shadow
                .get(local as usize)
                .copied()
                .flatten()
                .is_some()
            {
                self.convert_one_word_owner_to_window_dest(
                    mir_bb,
                    local as usize,
                    var,
                    Some(&place.ty),
                )?;
                let (ptr, len) = self.pair_local_parts(mir_bb, local as usize)?;
                return Ok(Some((self.ensure_window_ccharp(mir_bb, ptr), len)));
            }
            let (ptr, len) = self.owner_to_window(mir_bb, var, Some(&place.ty))?;
            return Ok(Some((self.ensure_window_ccharp(mir_bb, ptr), len)));
        }
        Err(LowerError::Unsupported(format!(
            "bb{mir_bb}: window read through a projection"
        )))
    }

    /// `(ptr, len)` of an rvalue flowing into a window dest, or `None`
    /// when the rvalue is not a window / owner conversion this lowering
    /// knows.
    pub(in crate::front::mir) fn window_rvalue_parts(
        &mut self,
        mir_bb: usize,
        rvalue: &Rvalue,
    ) -> Result<Option<(Variable, Variable)>, LowerError> {
        match rvalue {
            Rvalue::Use(op, _) => {
                if operand_tyref(op).is_some_and(|ty| {
                    tyref_is_u8_window(ty, self.llbc) || tyref_is_mut_u8_slice(ty, self.llbc)
                }) {
                    return self.window_operand(mir_bb, op);
                }
                if let Some(parts) = self.window_operand(mir_bb, op)? {
                    return Ok(Some(parts));
                }
                let Some(var) = (match op {
                    Operand::Copy(place) | Operand::Move(place) if !place_is_bare_global(place) => {
                        self.resolve_place(mir_bb, place.clone()).ok()
                    }
                    _ => None,
                }) else {
                    return Ok(None);
                };
                Ok(Some(self.owner_to_window(
                    mir_bb,
                    var,
                    operand_tyref(op),
                )?))
            }
            Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. } => match &place.kind {
                PlaceKind::Projection(inner, ProjectionElem::Atom(atom)) if atom == "Deref" => {
                    if place_is_bare_global(inner) {
                        return Ok(None);
                    }
                    if let Some(parts) = self.pair_place_parts(mir_bb, inner)? {
                        return Ok(Some(parts));
                    }
                    let var = self.resolve_place(mir_bb, inner.as_ref().clone())?;
                    Ok(Some(self.owner_to_window(mir_bb, var, Some(&inner.ty))?))
                }
                _ => {
                    if place_is_bare_global(place) {
                        return Ok(None);
                    }
                    if let Some(parts) = self.pair_place_parts(mir_bb, place)? {
                        return Ok(Some(parts));
                    }
                    if let Some(parts) = self.u8_array_unsize_source(mir_bb, place) {
                        return Ok(Some(parts));
                    }
                    let var = self.resolve_place(mir_bb, place.clone())?;
                    Ok(Some(self.owner_to_window(mir_bb, var, Some(&place.ty))?))
                }
            },
            Rvalue::UnaryOp(cast, Operand::Copy(src) | Operand::Move(src))
                if cast_kind_is_unsize(cast) =>
            {
                Ok(self.u8_array_unsize_source(mir_bb, src))
            }
            Rvalue::Cast(cast, op, _) => match op {
                Operand::Copy(src) | Operand::Move(src) if cast_kind_is_unsize(cast) => {
                    if let Some(parts) = self.u8_array_unsize_source(mir_bb, src) {
                        return Ok(Some(parts));
                    }
                    self.window_operand(mir_bb, op)
                }
                _ => self.window_operand(mir_bb, op),
            },
            _ => Ok(None),
        }
    }

    /// Split a fat window SSA (`FieldRead` or residual call result) into
    /// `{data, len}`.
    pub(in crate::front::mir) fn split_window_value(
        &mut self,
        mir_bb: usize,
        fat: Variable,
    ) -> Result<(Variable, Variable), LowerError> {
        let bb_id = self.emit_bb(mir_bb);
        if let Some(data) =
            self.window_fat_component(bb_id, &fat, crate::model::VecFieldPart::FatData)
            && let Some(len) =
                self.window_fat_component(bb_id, &fat, crate::model::VecFieldPart::FatLen)
        {
            return Ok((self.ensure_window_ccharp(mir_bb, data), len));
        }
        let data = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Signed);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(data.clone()),
            kind: OpKind::FieldRead {
                base: fat.clone(),
                field: FieldDescriptor::new("data", None)
                    .with_vec_part(crate::model::VecFieldPart::FatData)
                    .with_owner_declared_gc(Some(false)),
                ty: ValueType::Unsigned,
                pure: false,
            },
        });
        stamp_as_ccharp(&data);
        let len = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Signed);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(len.clone()),
            kind: OpKind::FieldRead {
                base: fat,
                field: FieldDescriptor::new("len", None)
                    .with_vec_part(crate::model::VecFieldPart::FatLen)
                    .with_owner_declared_gc(Some(false)),
                ty: ValueType::Int,
                pure: false,
            },
        });
        Ok((self.ensure_window_ccharp(mir_bb, data), len))
    }

    /// Convert a STR / list / fat-box owner into a window pair.
    /// Decide by the value's representation first: a STR header is
    /// `emit_str_to_window` whatever the place's static type is.
    pub(in crate::front::mir) fn owner_to_window(
        &mut self,
        mir_bb: usize,
        var: Variable,
        src_ty: Option<&TyRef>,
    ) -> Result<(Variable, Variable), LowerError> {
        if let Some(len) = self.window_len_companion(&var) {
            return Ok((self.ensure_window_ccharp(mir_bb, var), len));
        }
        if var
            .concretetype()
            .as_ref()
            .is_some_and(lltype_is_raw_char_array_ptr)
        {
            return Err(LowerError::Unsupported(
                "owner_to_window: window data word without a length".to_string(),
            ));
        }
        if self.var_is_str_repr(&var)
            || self.var_has_str_value_type(&var)
            || src_ty.is_some_and(|ty| tyref_is_w1_str(ty, self.llbc))
        {
            let (ptr, len, owner) = self.emit_str_to_window(mir_bb, var.clone());
            self.capture_window_owner_of_var(&var, Some(owner));
            return Ok((self.ensure_window_ccharp(mir_bb, ptr), len));
        }
        if self.list_view_local_of_var(&var).is_some() {
            return self.emit_list_view_to_window(mir_bb, var);
        }
        if src_ty.is_some_and(|ty| tyref_is_u8_list(ty, self.llbc)) {
            return self.emit_list_to_window(mir_bb, var, src_ty);
        }
        if src_ty.is_some_and(|ty| tyref_is_u8_window(ty, self.llbc)) {
            let bb_id = self.emit_bb(mir_bb);
            if let Some(data) =
                self.window_fat_component(bb_id, &var, crate::model::VecFieldPart::FatData)
            {
                let len = self
                    .window_fat_component(bb_id, &var, crate::model::VecFieldPart::FatLen)
                    .ok_or_else(|| {
                        LowerError::Unsupported(format!(
                            "bb{mir_bb}: window fat box has no length word"
                        ))
                    })?;
                return Ok((data, len));
            }
            // A window is SomeTuple([SomePtr(CCHARP), SomeInteger])
            // (`model.py SomeTuple`, `rffi.py CCHARP`), so an already-split
            // buffer is read as its two fields (`rtuple.py TupleRepr.getitem`).
            // `var` addresses the `{data, len}` slot; the FieldRead
            // {FatData, FatLen} fallback `pair_place_parts` uses for a
            // non-Local window loads those two words.
            return self.split_window_value(mir_bb, var);
        }
        Err(LowerError::Unsupported(format!(
            "bb{mir_bb}: owner_to_window: unclassified owner"
        )))
    }

    /// `[u8; N]` / `&[u8; N]` unsized onto a window: `{array, N}`.
    ///
    /// A fresh empty array aggregate `[]` does not read the array local:
    /// a fresh `[]` has no address a program may rely on (it is folded to
    /// the prebuilt zero-length GC array). `jtransform.py
    /// rewrite_op_cast_ptr_to_int` keeps `cast_ptr_to_int` for any
    /// reference, constant or not. rustc's empty-slice data word is
    /// `NonNull::dangling` (`align_of::<u8>() == 1`) only for that fresh
    /// `[]`. A live or constant `&[u8; 0]` keeps its address through the
    /// cast path below.
    pub(in crate::front::mir) fn u8_array_unsize_source(
        &mut self,
        mir_bb: usize,
        src: &Place,
    ) -> Option<(Variable, Variable)> {
        let PlaceKind::Local(local) = src.kind else {
            return None;
        };
        // A const byte-string is one `Ptr(STR)` word (`rstr.py`
        // `ll_stritem_nonneg`). Splitting it into `{array, N}` would
        // emit `cast_ptr_to_int`.
        if self.string_byte_view_locals.contains(&(local as usize)) {
            return None;
        }
        let array_ty = ref_pointee_ty(&src.ty, self.llbc).unwrap_or_else(|| clone_tyref(&src.ty));
        let (item, len) = tyref_raw_array_parts(&array_ty, self.llbc)?;
        if json_ty_scalar_element_spelling(item, self.llbc).as_deref() != Some("u8") {
            return None;
        }
        let ptr = self
            .local_var
            .get(local as usize)
            .and_then(|slot| slot.as_ref())
            .and_then(|value| value.one().ok())?;
        if len == 0 && self.var_is_empty_array_aggregate(&ptr) {
            // A fresh `[]` has no address a program may rely on; any
            // reference, constant or not, keeps its address.
            // `jtransform.py rewrite_op_cast_ptr_to_int` keeps
            // `cast_ptr_to_int` for a tagged GC value.
            // `emit_const_uint` is Unknown; `push_cast_ptr_to_int` stamps
            // Signed (`rtype_cast_ptr_to_int`). ConstInt(1) Signed is
            // `NonNull::<u8>::dangling`.
            return Some(self.emit_dangling_empty_u8_window(mir_bb));
        }
        let bb_id = self.emit_bb(mir_bb);
        let ptr = push_cast_ptr_to_int(&mut self.graph, bb_id, ptr);
        let ptr = self.ensure_window_ccharp(mir_bb, ptr);
        let len = self.emit_const_uint(mir_bb, len);
        Some((ptr, len))
    }

    /// `NonNull::<u8>::dangling()` data word with length 0.
    fn emit_dangling_empty_u8_window(&mut self, mir_bb: usize) -> (Variable, Variable) {
        let bb_id = self.emit_bb(mir_bb);
        let ptr = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Signed);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(ptr.clone()),
            kind: OpKind::ConstInt(1),
        });
        let ptr = self.ensure_window_ccharp(mir_bb, ptr);
        let len = self.emit_const_uint(mir_bb, 0);
        (ptr, len)
    }

    /// True when `var` is defined by a fresh empty array aggregate in this
    /// graph (0-arg `SyntheticTransparentCtor`). `w_bytes_empty` assigns
    /// `[]` as that ctor; `unit_variant_fold` later folds it to a GC
    /// `ConstRef`.
    fn var_is_empty_array_aggregate(&self, var: &Variable) -> bool {
        self.producer_op(var)
            .is_some_and(|op| opkind_is_empty_array_aggregate(&op.kind))
    }

    /// Subslice of a window: `{data + start, end - start}` (byte stride).
    pub(in crate::front::mir) fn window_subslice(
        &mut self,
        mir_bb: usize,
        ptr: Variable,
        len: Variable,
        range: &Variable,
        range_is_full: bool,
        checked: bool,
    ) -> Result<(Variable, Variable), LowerError> {
        if range_is_full {
            return Ok((self.ensure_window_ccharp(mir_bb, ptr), len));
        }
        let (start, end) = if let Some(site) = self
            .slice_index_range_sites
            .iter()
            .find(|site| site.range_result == *range)
        {
            (Some(site.start.clone()), site.end.clone())
        } else if let Some(site) = self
            .slice_index_rangefrom_sites
            .iter()
            .find(|site| site.range_result == *range)
        {
            (Some(site.start.clone()), len.clone())
        } else if let Some(site) = self
            .slice_index_rangeto_sites
            .iter()
            .find(|site| site.range_result == *range)
        {
            (None, site.end.clone())
        } else {
            return Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: window subslice by a range this body did not build"
            )));
        };
        let Some(start) = start else {
            if !checked {
                return Ok((self.ensure_window_ccharp(mir_bb, ptr), end));
            }
            let in_bounds = self.emit_uint_binop(mir_bb, "le", end.clone(), len);
            let carried = self.fork_in_bounds(mir_bb, in_bounds, &[ptr, end])?;
            return Ok((
                self.ensure_window_ccharp(mir_bb, carried[0].clone()),
                carried[1].clone(),
            ));
        };
        let (ptr, start, end) = if checked {
            let start_le_end = self.emit_uint_binop(mir_bb, "le", start.clone(), end.clone());
            let end_le_len = self.emit_uint_binop(mir_bb, "le", end.clone(), len);
            let in_bounds = self.emit_uint_binop(mir_bb, "bitand", start_le_end, end_le_len);
            let carried = self.fork_in_bounds(mir_bb, in_bounds, &[ptr, start, end])?;
            (carried[0].clone(), carried[1].clone(), carried[2].clone())
        } else {
            (ptr, start, end)
        };
        let ptr = self.window_ptr_add(mir_bb, ptr, start.clone());
        let len = self.emit_uint_binop(mir_bb, "sub", end, start);
        Ok((ptr, len))
    }

    /// Subslice of a shared F1 fat `&[T]`: `{data + start, end - start}`
    /// with item stride `item_bytes` (`rffi.ptradd` / `item_lltype_for_size`;
    /// `rtuple.py` `TupleRepr` keeps both words).
    pub(in crate::front::mir) fn fat_ref_subslice(
        &mut self,
        mir_bb: usize,
        ptr: Variable,
        len: Variable,
        range: &Variable,
        range_is_full: bool,
        checked: bool,
        item_bytes: i64,
    ) -> Result<(Variable, Variable), LowerError> {
        if range_is_full {
            return Ok((ptr, len));
        }
        let (start, end) = if let Some(site) = self
            .slice_index_range_sites
            .iter()
            .find(|site| site.range_result == *range)
        {
            (Some(site.start.clone()), site.end.clone())
        } else if let Some(site) = self
            .slice_index_rangefrom_sites
            .iter()
            .find(|site| site.range_result == *range)
        {
            (Some(site.start.clone()), len.clone())
        } else if let Some(site) = self
            .slice_index_rangeto_sites
            .iter()
            .find(|site| site.range_result == *range)
        {
            (None, site.end.clone())
        } else {
            return Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: F1 fat slice subslice by a range this body did not build"
            )));
        };
        let Some(start) = start else {
            if !checked {
                return Ok((ptr, end));
            }
            let in_bounds = self.emit_uint_binop(mir_bb, "le", end.clone(), len);
            let carried = self.fork_in_bounds(mir_bb, in_bounds, &[ptr, end])?;
            return Ok((carried[0].clone(), carried[1].clone()));
        };
        let (ptr, start, end) = if checked {
            let start_le_end = self.emit_uint_binop(mir_bb, "le", start.clone(), end.clone());
            let end_le_len = self.emit_uint_binop(mir_bb, "le", end.clone(), len);
            let in_bounds = self.emit_uint_binop(mir_bb, "bitand", start_le_end, end_le_len);
            let carried = self.fork_in_bounds(mir_bb, in_bounds, &[ptr, start, end])?;
            (carried[0].clone(), carried[1].clone(), carried[2].clone())
        } else {
            (ptr, start, end)
        };
        let ptr = self.f1_data_word_add(mir_bb, ptr, start.clone(), item_bytes);
        let len = self.emit_uint_binop(mir_bb, "sub", end, start);
        Ok((ptr, len))
    }

    /// The data word of an F1 `&[T]` moved by `count` items. The word is an
    /// address (`f1_stored_data_value_type`): `direct_ptradd` takes the array
    /// pointer, and the sum is stored back as the same word.
    fn f1_data_word_add(
        &mut self,
        mir_bb: usize,
        ptr: Variable,
        count: Variable,
        item_bytes: i64,
    ) -> Variable {
        let bb_id = self.emit_bb(mir_bb);
        let item = item_lltype_for_size(item_bytes);
        let array_ty = lltype_for_direct_ptradd_pointer(None, &item);
        let array = emit_rffi_cast(&mut self.graph, bb_id, ptr, array_ty);
        let moved = push_direct_ptradd(&mut self.graph, bb_id, array, count, &item);
        let (retype, word) = push_ptr_to_unsigned_cast(&mut self.graph, bb_id, moved);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(word.clone()),
            kind: retype,
        });
        word
    }

    /// True when `range` is a `Range` / `RangeFrom` / `RangeTo` this
    /// body constructed (`slice_index.py` records the bounds at the
    /// constructor, then `ll_stringslice` consumes them).
    pub(in crate::front::mir) fn window_index_is_body_range(&self, range: &Variable) -> bool {
        self.slice_index_range_sites
            .iter()
            .any(|site| site.range_result == *range)
            || self
                .slice_index_rangefrom_sites
                .iter()
                .any(|site| site.range_result == *range)
            || self
                .slice_index_rangeto_sites
                .iter()
                .any(|site| site.range_result == *range)
    }

    /// Proven window-view identity. `jtransform.handle_regular_call` keeps
    /// the target graph; only these callees may drop the call. Deref is
    /// [`Self::is_container_identity_deref`], borrow is
    /// [`Self::is_std_borrow_identity`].
    pub(in crate::front::mir) fn is_window_view_identity(&self, reg: &RegularCall) -> bool {
        self.is_container_slice_identity(reg)
            || self.is_container_identity_deref(reg)
            || self.is_std_borrow_identity(reg)
    }

    /// Dest is a window local: STR→WINDOW / LIST→WINDOW / `(p, n)` /
    /// identity / residual fat split. Never `ll_join_chars`.
    pub(in crate::front::mir) fn lower_window_dest_call(
        &mut self,
        mir_bb: usize,
        name: &str,
        args: &[Variable],
        arg_tys: &[Option<TyRef>],
        pair_lens: &[(usize, Variable)],
        reg: &RegularCall,
        dest_ty: &TyRef,
        arg_is_range_full: bool,
        arg_is_string_chars: bool,
    ) -> Result<(Variable, Variable), LowerError> {
        if matches!(
            name,
            "core::slice::raw::from_raw_parts" | "core::slice::raw::from_raw_parts_mut"
        ) && args.len() == 2
        {
            let ptr_ty = arg_tys
                .first()
                .and_then(Option::as_ref)
                .map(|ty| self.value_type_of(ty));
            let ptr = match ptr_ty {
                // `s.chars` of a STR lowers to the STR itself.
                _ if arg_is_string_chars => self.string_chars_address(mir_bb, args[0].clone()),
                Some(ty @ (ValueType::Int | ValueType::Unsigned)) => {
                    self.retype_word(mir_bb, args[0].clone(), &ty, &ValueType::Unsigned)
                }
                Some(ValueType::Ref(_)) => {
                    self.emit_gen_cast_ptr_to_unsigned(mir_bb, args[0].clone())
                }
                _ => args[0].clone(),
            };
            return Ok((
                self.emit_window_from_raw_parts_ptr(
                    mir_bb,
                    ptr,
                    arg_tys.first().and_then(Option::as_ref),
                ),
                args[1].clone(),
            ));
        }
        if is_slice_from_ref_name(name) && args.len() == 1 {
            let ptr_ty = arg_tys
                .first()
                .and_then(Option::as_ref)
                .map(|ty| self.value_type_of(ty));
            let ptr = match ptr_ty {
                Some(ty @ (ValueType::Int | ValueType::Unsigned)) => {
                    self.retype_word(mir_bb, args[0].clone(), &ty, &ValueType::Unsigned)
                }
                Some(ValueType::Ref(_)) => {
                    self.emit_gen_cast_ptr_to_unsigned(mir_bb, args[0].clone())
                }
                _ => args[0].clone(),
            };
            let len = self.emit_const_uint(mir_bb, 1);
            return Ok((self.ensure_window_ccharp(mir_bb, ptr), len));
        }
        if matches!(
            name,
            "core::slice::index::<Impl>::index"
                | "core::slice::index::<Impl>::index_mut"
                | "core::slice::<Impl>::get"
                | "core::slice::[v0]::get"
                | "alloc::vec::<Impl>::index"
                | "alloc::vec::<Impl>::index_mut"
                | "core::array::<Impl>::index"
                | "core::array::<Impl>::index_mut"
        ) && args.len() == 2
            && let Some(len) = pair_lens
                .iter()
                .find(|(index, _)| *index == 0)
                .map(|(_, len)| len.clone())
                .or_else(|| self.window_len_companion(&args[0]))
        {
            // `get` with a usize is `Option<&T>` (`ll_getitem_fast`).
            // Only a Range built in this body is `ll_stringslice`
            // (`rstr.py` `ll_stringslice` / `rffi.ptradd`).
            let get = matches!(name, "core::slice::<Impl>::get" | "core::slice::[v0]::get");
            if !get || arg_is_range_full || self.window_index_is_body_range(&args[1]) {
                return self.window_subslice(
                    mir_bb,
                    args[0].clone(),
                    len,
                    &args[1],
                    arg_is_range_full,
                    true,
                );
            }
        }
        if let Some((0, len)) = pair_lens.first().cloned()
            && self.is_window_view_identity(reg)
        {
            return Ok((self.ensure_window_ccharp(mir_bb, args[0].clone()), len));
        }
        let first_ty = arg_tys.first().and_then(Option::as_ref);
        // The bytes of a rust-heap `String` are its own buffer. The codewriter
        // reads both words from the `{cap, ptr, len}` header when the value is
        // one (`rewrite_rust_heap_string_word`).
        let w1_str = first_ty.is_some_and(|ty| {
            tyref_is_string_value(ty, self.llbc)
                || tyref_raw_ptr_pointee_is_string_value(ty, self.llbc)
                || tyref_is_rust_heap_string(ty, self.llbc)
        });
        let str_src = args.len() == 1
            && ((self.is_string_as_bytes_identity(reg, first_ty, dest_ty) && w1_str)
                || self.is_utf8_payload_bytes_identity(reg)
                || self.is_bytes_block_chars(reg)
                || self.is_w_bytes_data(reg)
                || self.is_w_bytes_block(reg)
                || self.is_w_str_storage(reg));
        if str_src {
            let header = if self.is_w_bytes_data(reg) || self.is_w_bytes_block(reg) {
                let bb_id = self.emit_bb(mir_bb);
                self.emit_w_bytes_data_str_read(bb_id, args[0].clone())
            } else if self.is_w_str_storage(reg) {
                let bb_id = self.emit_bb(mir_bb);
                self.emit_w_str_utf8_read(bb_id, args[0].clone())
            } else {
                args[0].clone()
            };
            let (ptr, len, owner) = self.emit_str_to_window(mir_bb, header.clone());
            self.capture_window_owner_of_var(&args[0], Some(owner.clone()));
            self.capture_window_owner_of_var(&header, Some(owner));
            return Ok((self.ensure_window_ccharp(mir_bb, ptr), len));
        }
        if args.len() == 1
            && (self.is_container_slice_identity(reg)
                || self.is_container_identity_deref(reg)
                || (first_ty.is_some_and(|ty| tyref_is_u8_list(ty, self.llbc))
                    && self.is_window_view_identity(reg)))
        {
            return self.emit_list_to_window(mir_bb, args[0].clone(), first_ty);
        }
        if args.len() == 1 && self.list_view_local_of_var(&args[0]).is_some() {
            return self.emit_list_view_to_window(mir_bb, args[0].clone());
        }
        if args.len() == 2
            && first_ty.is_some_and(|ty| tyref_is_u8_list(ty, self.llbc))
            && is_std_index_impl_name(name)
        {
            let (ptr, len) = self.emit_list_to_window(mir_bb, args[0].clone(), first_ty)?;
            return self.window_subslice(mir_bb, ptr, len, &args[1], arg_is_range_full, true);
        }
        if args.len() == 1
            && first_ty
                .is_some_and(|ty| tyref_is_w1_str(ty, self.llbc) || tyref_is_u8_list(ty, self.llbc))
            && self.is_window_view_identity(reg)
        {
            return Ok(self.owner_to_window(mir_bb, args[0].clone(), first_ty)?);
        }
        // A callee whose output is a window uses the two-word return ABI:
        // the caller allocates `ret_len_slot_local` (`SLICE_LEN_SLOT_NEW`),
        // passes it, and reads the length (`SLICE_LEN_SLOT_TAKE`). Same
        // path as `lower_pair_call` residual pair-return.
        if let Some(fd) = regular_call_fun_decl_id(&reg.kind)
            .and_then(|id| self.llbc.fn_by_id(id))
            .filter(|fd| self.pair_or_window_fun_inputs(fd, &reg.generics).1)
        {
            let slot = self.emit_return_len_slot(mir_bb, fd);
            let target_op = self.pair_call_target(
                mir_bb,
                reg,
                args,
                pair_lens,
                &crate::front::repr_binding::BindingKey::all_one(),
            )?;
            let mut call_args = splice_pair_lens(args.to_vec(), pair_lens.to_vec());
            call_args.push(slot.clone());
            let ptr = self
                .graph
                .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
            // Window data word is `rffi.py` `CCHARP`. Dest starts
            // Unknown so `ensure_window_ccharp` cannot stamp it; the
            // walker reads this concretetype as `SomePtr(CCHARP)`.
            stamp_as_ccharp(&ptr);
            let bb_id = self.emit_bb(mir_bb);
            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: Some(ptr.clone()),
                kind: OpKind::Call {
                    target: target_op,
                    args: crate::model::call_args(call_args),
                    result_ty: ValueType::Unsigned,
                },
            });
            let len = self.emit_path_call(
                mir_bb,
                pair_out_slot_take_path(&dest_ty, self.llbc),
                vec![slot],
                pair_len_input_value_type(&dest_ty, self.llbc),
            );
            return Ok((self.ensure_window_ccharp(mir_bb, ptr), len));
        }
        let target_op = self.pair_call_target(
            mir_bb,
            reg,
            args,
            pair_lens,
            &crate::front::repr_binding::BindingKey::all_one(),
        )?;
        let call_args = splice_pair_lens(args.to_vec(), pair_lens.to_vec());
        let fat = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        let bb_id = self.emit_bb(mir_bb);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(fat.clone()),
            kind: OpKind::Call {
                target: target_op,
                args: crate::model::call_args(call_args),
                result_ty: ValueType::Int,
            },
        });
        self.fat_box_vars.push(fat.clone());
        self.split_window_value(mir_bb, fat)
    }

    /// Two `FieldWrite`s of a window pair into a fat `{data, len}` field.
    pub(in crate::front::mir) fn emit_window_field_write(
        &mut self,
        mir_bb: usize,
        inner: Place,
        elem: ProjectionElem,
        ptr: Variable,
        len: Variable,
    ) -> Result<(), LowerError> {
        self.emit_fat_pair_field_write(
            mir_bb,
            inner,
            elem,
            ptr,
            len,
            crate::model::VecFieldPart::FatData,
            crate::model::VecFieldPart::FatLen,
            ValueType::Unsigned,
            ValueType::Int,
            Some(false),
        )
    }

    /// Two `FieldWrite`s of an F1 fat pair into `{data, len}` of the same
    /// field (`rtuple.py` `TupleRepr` items of `two_word_fat_struct`).
    pub(in crate::front::mir) fn emit_f1_field_write(
        &mut self,
        mir_bb: usize,
        inner: Place,
        elem: ProjectionElem,
        ptr: Variable,
        len: Variable,
        dest_ty: &TyRef,
    ) -> Result<(), LowerError> {
        let owner_gc = if tyref_is_u8_window(dest_ty, self.llbc) {
            Some(false)
        } else {
            None
        };
        let data_ty =
            f1_field_fat_data_value_type(tyref_f1_fat_data_keeps_list_ref(dest_ty, self.llbc));
        self.emit_fat_pair_field_write(
            mir_bb,
            inner,
            elem,
            ptr,
            len,
            crate::model::VecFieldPart::FatData,
            crate::model::VecFieldPart::FatLen,
            data_ty,
            ValueType::Int,
            owner_gc,
        )
    }

    /// Two `FieldWrite`s of a fat `&dyn Trait` pair into `{data, vtable}`.
    /// `rclass.py` `OBJECT.typeptr`; the dest type of an `Unsize` to `dyn`
    /// decides this shape (`tyref_is_fat_dyn`).
    pub(in crate::front::mir) fn emit_dyn_fat_field_write(
        &mut self,
        mir_bb: usize,
        inner: Place,
        elem: ProjectionElem,
        ptr: Variable,
        meta: Variable,
    ) -> Result<(), LowerError> {
        self.emit_fat_pair_field_write(
            mir_bb,
            inner,
            elem,
            ptr,
            meta,
            crate::model::VecFieldPart::FatData,
            crate::model::VecFieldPart::FatMeta,
            ValueType::Ref(None),
            ValueType::Int,
            None,
        )
    }

    /// `(base, field)` of a fat `{data, metadata}` field projection for
    /// the write path ([`Self::emit_fat_pair_field_write`]). The matching
    /// read ([`Self::dyn_fat_field_parts`]) reuses the ordinary field
    /// `resolve_place` so a tuple item keeps that item's owner
    /// (`rtuple.py` `TupleRepr.getitem_internal`) and an enum payload
    /// narrows first (`rclass.py` `InstanceRepr.getfield`).
    pub(in crate::front::mir) fn resolve_fat_pair_field(
        &mut self,
        mir_bb: usize,
        inner: Place,
        elem: ProjectionElem,
    ) -> Result<(Variable, FieldDescriptor), LowerError> {
        let ProjectionElem::Tagged(v) = elem else {
            return Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: fat-pair field through a non-field projection"
            )));
        };
        let field_payload = v.as_object().and_then(|m| m.get("Field")).ok_or_else(|| {
            LowerError::Unsupported(format!(
                "bb{mir_bb}: fat-pair field without a Field payload"
            ))
        })?;
        let field_base_ty = clone_tyref(&inner.ty);
        let base_is_deref = matches!(
            &inner.kind,
            PlaceKind::Projection(_, ProjectionElem::Atom(atom)) if atom == "Deref"
        );
        let base = self.resolve_place(mir_bb, inner)?;
        let field = match self.resolve_adt_field(&field_base_ty, field_payload)? {
            Some((owner_root, field_name, _, owner_id, host_index)) => {
                FieldDescriptor::new(field_name, Some(owner_root))
                    .with_owner_id(owner_id)
                    .with_base_is_deref(base_is_deref)
                    .with_host_index(host_index)
            }
            None => {
                let idx = self.positional_field_index(field_payload).ok_or_else(|| {
                    LowerError::Unsupported(format!(
                        "bb{mir_bb}: fat-pair field: unresolved field index"
                    ))
                })?;
                FieldDescriptor::new(format!("__pos_{idx}"), None).with_base_is_deref(base_is_deref)
            }
        };
        Ok((base, field))
    }

    fn emit_fat_pair_field_write(
        &mut self,
        mir_bb: usize,
        inner: Place,
        elem: ProjectionElem,
        ptr: Variable,
        meta: Variable,
        data_part: crate::model::VecFieldPart,
        meta_part: crate::model::VecFieldPart,
        data_ty: ValueType,
        meta_ty: ValueType,
        owner_declared_gc: Option<bool>,
    ) -> Result<(), LowerError> {
        let (base, field) = self.resolve_fat_pair_field(mir_bb, inner, elem)?;
        let field = match owner_declared_gc {
            Some(gc) => field.with_owner_declared_gc(Some(gc)),
            None => field,
        };
        let bb_id = self.emit_bb(mir_bb);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: None,
            kind: OpKind::FieldWrite {
                base: base.clone(),
                field: field.clone().with_vec_part(data_part),
                value: LinkArg::Value(ptr),
                ty: data_ty,
            },
        });
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: None,
            kind: OpKind::FieldWrite {
                base,
                field: field.with_vec_part(meta_part),
                value: LinkArg::Value(meta),
                ty: meta_ty,
            },
        });
        Ok(())
    }

    pub(in crate::front::mir) fn emit_w_bytes_data_field_read(
        &mut self,
        bb_id: BlockId,
        base: Variable,
        ty: ValueType,
    ) -> Variable {
        let narrowed = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(narrowed.clone()),
            kind: crate::model::cast_instance_call("W_BytesObject", base),
        });
        let field = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(field.clone()),
            kind: OpKind::FieldRead {
                base: narrowed,
                field: FieldDescriptor::new("data", Some("W_BytesObject".to_string()))
                    .with_owner_id(Some(majit_ir::descr::StructId::from_canonical(
                        "bytesobject::W_BytesObject",
                    )))
                    .with_base_is_deref(true),
                ty,
                pure: false,
            },
        });
        // `W_BytesObject.data` is `*const BytesBlock` / rstr `STR`.
        stamp_as_rstr_str(&field);
        field
    }

    /// View no-op: `as_*` whose receiver and dest share a representation
    /// class ([`is_as_view_noop`]). `str::bytes` is the same byte view
    /// and is not an `as_*` name, so it stays a separate arm.
    ///
    /// Sound only for len / equality / iteration consumers.  A scalar
    /// index (`as_bytes()[i]`) lowers to `getitem` on `StringRepr`, which
    /// yields a `Char`, not the `u8` the Rust source expects; there is no
    /// `(CharRepr, IntegerRepr)` eq/arithmetic pairtype, so such a use
    /// fails rtype and residualizes rather than miscompiling.  Do NOT add
    /// a `(CharRepr, IntegerRepr)` eq arm without lowering a real
    /// byte-slice view first.
    pub(in crate::front::mir) fn is_string_as_bytes_identity(
        &self,
        reg: &RegularCall,
        first_arg_ty: Option<&TyRef>,
        dest_ty: &TyRef,
    ) -> bool {
        if is_as_view_noop(self.llbc, reg, first_arg_ty, dest_ty)
            && first_arg_ty.is_some_and(|ty| tyref_is_w1_str_receiver(ty, self.llbc))
            && tyref_is_w1_str_view_dest(dest_ty, self.llbc)
        {
            return true;
        }
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        let Some(fd) = self.llbc.fn_by_id(*id) else {
            return false;
        };
        let path = fd.item_meta.name_path_str();
        let leaf = path.rsplit("::").next();
        // `str::bytes` is the same byte view as `as_bytes`: the iterator
        // yields `u8` and the string is already its bytes. `str::chars`
        // yields Unicode scalars (`Utf8StringIterator`), so it is not a
        // byte view and keeps the ordinary call.
        // `<String as AsRef<[u8]>>::as_ref` is `as_bytes`.
        // A Rust-heap `String` receiver keeps the `as_bytes` identity for
        // len / eq / iteration consumers; a window dest reads the words of
        // its header ([`Self::lower_window_dest_call`]).
        let byte_view = leaf == Some("as_bytes")
            || (leaf == Some("bytes") && path.contains("str"))
            || is_as_ref_byte_view(leaf, dest_ty, self.llbc);
        if !byte_view {
            return false;
        }
        first_arg_ty.is_some_and(|ty| {
            tyref_is_string_family(ty, self.llbc) || tyref_is_w1_str(ty, self.llbc)
        })
    }

    /// `alloc::str` methods that are already `StringRepr` rtype methods.
    /// `to_ascii_lowercase` is the ASCII case fold `ll_lower` performs on the
    /// byte string. `replace` is `ll_replace_chr_chr` (receiver, pattern, repl).
    pub(in crate::front::mir) fn string_repr_method_name(
        &self,
        reg: &RegularCall,
        argc: usize,
        first_arg_ty: Option<&TyRef>,
    ) -> Option<&'static str> {
        if !first_arg_ty.is_some_and(|ty| tyref_is_string_value(ty, self.llbc)) {
            return None;
        }
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return None;
        };
        let path = self.llbc.fn_by_id(*id)?.item_meta.name_path_str();
        let leaf = path.rsplit("::").next()?;
        match (leaf, argc) {
            ("to_ascii_lowercase", 1) if path.contains("str") => Some("lower"),
            ("replace", 3) if path.contains("str") => Some("replace"),
            _ => None,
        }
    }

    /// `<[S] as Join<&str>>::join(items, sep)` when S and sep are
    /// string-family. Upstream `unaryop.py` `method_join` is
    /// `sep.join(items)` (`rstr.py` `AbstractStringRepr.rtype_method_join`,
    /// `LLHelpers.ll_join`). A non-string-family `join` stays residual.
    pub(in crate::front::mir) fn try_lower_slice_join(
        &mut self,
        mir_bb: usize,
        reg: &RegularCall,
        args: &[Variable],
        items_ty: Option<&TyRef>,
        sep_ty: Option<&TyRef>,
        dest_local: usize,
        target: usize,
    ) -> Result<bool, LowerError> {
        if args.len() != 2 {
            return Ok(false);
        }
        let Some(path) = regular_call_name_path(reg, self.llbc) else {
            return Ok(false);
        };
        if !is_slice_join_path(&path) {
            return Ok(false);
        }
        let Some(items_ty) = items_ty else {
            return Ok(false);
        };
        let Some(sep_ty) = sep_ty else {
            return Ok(false);
        };
        if !tyref_is_string_family(sep_ty, self.llbc) {
            return Ok(false);
        }
        if !tyref_join_items_are_string_family(items_ty, self.llbc) {
            return Ok(false);
        }
        let bb_id = self.emit_bb(mir_bb);
        let res = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(res.clone()),
            kind: OpKind::Call {
                target: CallTarget::method("join", Some("str".into())),
                args: crate::model::call_args(vec![args[1].clone(), args[0].clone()]),
                result_ty: ValueType::Str,
            },
        });
        self.local_var[dest_local] = Some(LocalValue::One(res));
        let target_bb = self.block_id[target];
        let link_args = self.edge_args(mir_bb, target)?;
        self.graph.set_goto(bb_id, target_bb, link_args);
        Ok(true)
    }

    /// `Wtf8::from_bytes_unchecked` — the inverse of `Wtf8::as_bytes`.
    /// The destination is the string; the operand is its byte storage.
    pub(in crate::front::mir) fn is_wtf8_from_bytes_identity(
        &self,
        reg: &RegularCall,
        dest_ty: &TyRef,
    ) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        let Some(fd) = self.llbc.fn_by_id(*id) else {
            return false;
        };
        let path = fd.item_meta.name_path_str();
        let leaf = path.rsplit("::").next();
        // `str::from_utf8_unchecked(&[u8]) -> &str` is the same byte-for-byte
        // view as `Wtf8::from_bytes_unchecked`: the destination is the string.
        if leaf != Some("from_bytes_unchecked") && leaf != Some("from_utf8_unchecked") {
            return false;
        }
        tyref_is_string_value(dest_ty, self.llbc)
    }

    /// Inherent checked `Wtf8::from_bytes(&[u8]) -> Option<&Wtf8>`.
    /// Distinct from [`Self::is_wtf8_from_bytes_identity`]: that arm is
    /// only `from_bytes_unchecked` / `from_utf8_unchecked`.
    pub(in crate::front::mir) fn is_wtf8_from_bytes_checked(
        &self,
        reg: &RegularCall,
        dest_ty: &TyRef,
    ) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        let Some(fd) = self.llbc.fn_by_id(*id) else {
            return false;
        };
        let owner_ok = impl_method_owner_for_fundecl(self.llbc, fd).is_some_and(|(owner, leaf)| {
            leaf == "from_bytes" && owner.rsplit("::").next() == Some("Wtf8")
        });
        if !owner_ok {
            return false;
        }
        crate::front::result_exc::tyref_is_option(dest_ty, self.llbc)
            && self
                .tyref_adt_type_arg(dest_ty, 0)
                .is_some_and(|payload| tyref_is_string_family(&payload, self.llbc))
    }

    /// `alloc::string::<Impl>::from_utf8_lossy`. Dest is `Cow<str>` or
    /// the fused `&str` / `String` of `&from_utf8_lossy(...)`.
    pub(in crate::front::mir) fn is_string_from_utf8_lossy(
        &self,
        reg: &RegularCall,
        dest_ty: &TyRef,
    ) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        let Some(fd) = self.llbc.fn_by_id(*id) else {
            return false;
        };
        fd.item_meta.name_path_str().ends_with("::from_utf8_lossy")
            && self.dest_is_plain_or_cow_str(dest_ty)
    }

    /// Dest of a lossy UTF-8 decode: `Cow<str>`, rust-heap `String`, or
    /// `&str`. Fused `&String::from_utf8_lossy(bytes)` stores `&str`.
    pub(in crate::front::mir) fn dest_is_plain_or_cow_str(&self, dest_ty: &TyRef) -> bool {
        tyref_is_cow_str(dest_ty, self.llbc)
            || tyref_is_string_family(dest_ty, self.llbc)
            || tyref_strips_to_str(dest_ty, self.llbc)
    }

    /// `CStr` / `OsStr` / `Path::to_string_lossy` → `Cow<str>`.
    /// `Wtf8::to_string_lossy` is a string-family identity, not this arm.
    pub(in crate::front::mir) fn is_ffi_to_string_lossy(
        &self,
        reg: &RegularCall,
        dest_ty: &TyRef,
    ) -> bool {
        self.ffi_to_string_lossy_is_cstr(reg).is_some() && self.dest_is_plain_or_cow_str(dest_ty)
    }

    /// `Some(true)` for `CStr::to_string_lossy` (NUL-terminated),
    /// `Some(false)` for `OsStr` / `Path` (counted bytes).
    pub(in crate::front::mir) fn ffi_to_string_lossy_is_cstr(
        &self,
        reg: &RegularCall,
    ) -> Option<bool> {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return None;
        };
        let fd = self.llbc.fn_by_id(*id)?;
        if !fd.item_meta.name_path_str().ends_with("::to_string_lossy") {
            return None;
        }
        let owner = impl_method_owner_for_fundecl(self.llbc, fd)
            .map(|(owner, _)| owner)
            .or_else(|| {
                fd.signature
                    .inputs
                    .first()
                    .and_then(|ty| adt_path_of_tyref(ty, self.llbc))
            })?;
        match owner.rsplit("::").next()? {
            "CStr" => Some(true),
            "OsStr" | "Path" => Some(false),
            _ => None,
        }
    }

    /// `CStr::from_ptr(*const c_char) -> &CStr` is the pointer itself
    /// (`rffi.py` `CCHARP`). Unrelated `from_ptr` (atomics) keep their arm.
    pub(in crate::front::mir) fn is_cstr_from_ptr(
        &self,
        reg: &RegularCall,
        dest_ty: &TyRef,
    ) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        let Some(fd) = self.llbc.fn_by_id(*id) else {
            return false;
        };
        if !fd.item_meta.name_path_str().ends_with("::from_ptr") {
            return false;
        }
        self.tyref_is_cstr(dest_ty) || self.tyref_is_cstr(&fd.signature.output)
    }

    pub(in crate::front::mir) fn tyref_is_cstr(&self, ty: &TyRef) -> bool {
        adt_path_of_tyref(ty, self.llbc).is_some_and(|p| p.ends_with("::CStr"))
    }

    /// `Wtf8::to_string_lossy` / string-family `to_string_lossy` is identity
    /// in the lifted model (already rstr `STR`).
    pub(in crate::front::mir) fn is_string_family_to_string_lossy(
        &self,
        reg: &RegularCall,
        first_arg_ty: Option<&TyRef>,
        dest_ty: &TyRef,
    ) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        let Some(fd) = self.llbc.fn_by_id(*id) else {
            return false;
        };
        fd.item_meta.name_path_str().ends_with("::to_string_lossy")
            && first_arg_ty.is_some_and(|ty| tyref_is_string_family(ty, self.llbc))
            && self.dest_is_plain_or_cow_str(dest_ty)
    }

    /// `Cow<str>::into_owned` of a lossy-decode dest is the produced string.
    pub(in crate::front::mir) fn is_cow_str_into_owned(
        &self,
        reg: &RegularCall,
        first_arg_ty: Option<&TyRef>,
        dest_ty: &TyRef,
    ) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        let Some(fd) = self.llbc.fn_by_id(*id) else {
            return false;
        };
        fd.item_meta.name_path_str().ends_with("::into_owned")
            && first_arg_ty.is_some_and(|ty| tyref_is_cow_str(ty, self.llbc))
            && (tyref_is_string_family(dest_ty, self.llbc)
                || tyref_strips_to_str(dest_ty, self.llbc))
    }

    pub(in crate::front::mir) fn fun_decl_id_path_ends_with(&self, suffix: &[&str]) -> Option<u64> {
        let mut found = None;
        for fd in self.llbc.iter_fun_decls() {
            let segs: Vec<&str> = fd.item_meta.name_path_str().split("::").collect();
            if !segs.ends_with(suffix) {
                continue;
            }
            if found.is_some() {
                return None;
            }
            found = Some(fd.def_id);
        }
        found
    }

    /// `pyre_object::rutf8::check_utf8` (`rutf8.py check_utf8`).
    pub(in crate::front::mir) fn rutf8_check_utf8_fun_decl_id(&self) -> Option<u64> {
        self.fun_decl_id_path_ends_with(&["rutf8", "check_utf8"])
    }

    /// `typedef::decode_utf8_with_errors` (`unicodehelper.py
    /// _str_decode_utf8_slowpath` / `str_decode_utf8` replace).
    pub(in crate::front::mir) fn decode_utf8_with_errors_fun_decl_id(&self) -> Option<u64> {
        self.fun_decl_id_path_ends_with(&["typedef", "decode_utf8_with_errors"])
    }

    pub(in crate::front::mir) fn emit_fun_decl_call(
        &mut self,
        bb_id: BlockId,
        fun_decl_id: u64,
        segments: Vec<String>,
        args: Vec<Variable>,
        result_ty: ValueType,
    ) -> Variable {
        let result = self.alloc_legacy_result(&result_ty);
        let mut target = CallTarget::FunctionPath {
            segments,
            resolved_path: None,
            fun_decl_id: None,
            generic_rust_args: Vec::new(),
            specialization: crate::parse::GraphSpecialization::Regular,
            is_closure_body: false,
        }
        .with_fun_decl_id(fun_decl_id);
        if let Some(fd) = self.llbc.fn_by_id(fun_decl_id) {
            target = stamp_call_target_fun_decl(target, self.llbc, fd);
        }
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(result.clone()),
            kind: OpKind::Call {
                target,
                args: crate::model::call_args(args),
                result_ty,
            },
        });
        result
    }

    pub(in crate::front::mir) fn stamp_successor_local_as_rstr_str(
        &mut self,
        target: usize,
        dest_local: usize,
    ) {
        if !self.block_id.is_lowered(target) {
            return;
        }
        let row = self.block_id.row(target);
        let entry = self.block_entry_local_var[row].unpack();
        if let Some(Some(var)) = entry.get(dest_local) {
            stamp_as_rstr_str(var);
        }
        // The dest is already a string byte view in this block
        // (`from_utf8_lossy` / niche `from_bytes`).  Successor `Deref` /
        // `&*cow` hydrates `block_entry_string_byte_view_locals`; without
        // the mark a projected `&Cow<str>` keeps the residual Cow deref.
        if !self.block_byte_view_conflict[row].contains(dest_local) {
            self.block_byte_view_seen[row].insert(dest_local);
            self.block_entry_string_byte_view_locals[row].insert(dest_local);
        }
    }

    /// Split a terminator-call block on `disc`. `set_branch` wraps
    /// `bool()`, so a Result tag 0 (Ok) takes the false arm and Err
    /// takes the true arm.
    ///
    /// Arms join a fresh block, then that join is the emit cursor for
    /// this MIR block (`emit_block.set`) and the goto to the MIR
    /// successor — the slice-bounds fork shape.  Framestate pass 1
    /// unions `emit_bb`'s exits, so a direct arm→successor edge would
    /// drop the MIR successor out of the pending set.
    ///
    /// `true_raises` closes the Err arm with
    /// `set_raise_implicit(AssertionError)` (`regular_call_is_panicking_abort`
    /// / `TermKind::Abort` / `rtyper/debug.py ll_assert`) and does not
    /// goto the join.  `unicodehelper.py str_decode_utf8` replace never
    /// returns Err.  W1 leaves this false: its Err arm is the real
    /// `Option::None`.
    #[expect(
        clippy::too_many_arguments,
        reason = "Diamond wiring matches the emit-time Result unwrap; a context object would hide the arm extras"
    )]
    pub(in crate::front::mir) fn close_call_diamond(
        &mut self,
        mir_bb: usize,
        target: usize,
        dest_local: usize,
        disc: Variable,
        mark_string: bool,
        true_raises: bool,
        true_extras: &[Variable],
        false_extras: &[Variable],
        true_produce: impl FnOnce(&mut Self, BlockId, &[Variable]) -> Variable,
        false_produce: impl FnOnce(&mut Self, BlockId, &[Variable]) -> Variable,
    ) -> Result<(), LowerError> {
        let bb_id = self.emit_bb(mir_bb);
        let placeholder = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        if mark_string {
            stamp_as_rstr_str(&placeholder);
            if !self.string_byte_view_locals.contains(&dest_local) {
                self.string_byte_view_locals.push(dest_local);
            }
        }
        self.local_var[dest_local] = Some(LocalValue::One(placeholder.clone()));
        let target_bb = self.block_id[target];
        let link_args = self.edge_args(mir_bb, target)?;

        let mut carried: Vec<Variable> = Vec::new();
        for v in &link_args {
            if *v != placeholder && !carried.contains(v) {
                carried.push(v.clone());
            }
        }

        let mut true_sources = Vec::new();
        if !true_raises {
            true_sources = carried.clone();
            for extra in true_extras {
                if !true_sources.contains(extra) {
                    true_sources.push(extra.clone());
                }
            }
        }
        let mut false_sources = carried.clone();
        for extra in false_extras {
            if !false_sources.contains(extra) {
                false_sources.push(extra.clone());
            }
        }

        let (true_bb, true_inputs) = self.graph.create_block_with_arg_vars(true_sources.len());
        let (false_bb, false_inputs) = self.graph.create_block_with_arg_vars(false_sources.len());

        let true_mapped: Vec<Variable> = if true_raises {
            Vec::new()
        } else {
            true_extras
                .iter()
                .map(|v| {
                    let mapped =
                        crate::front::option_variant::map_source(&true_sources, &true_inputs, v)
                            .expect("true-arm extra threaded");
                    // `Variable.copy` (`flowspace/model.py`) keeps
                    // `concretetype`. A CCHARP extra must keep that stamp
                    // so the Ok arm does not recast `SomePtr`.
                    copy_concretetype(v, &mapped);
                    mapped
                })
                .collect()
        };
        let false_mapped: Vec<Variable> = false_extras
            .iter()
            .map(|v| {
                let mapped =
                    crate::front::option_variant::map_source(&false_sources, &false_inputs, v)
                        .expect("false-arm extra threaded");
                copy_concretetype(v, &mapped);
                mapped
            })
            .collect();

        let true_val = if true_raises {
            None
        } else {
            Some(true_produce(self, true_bb, &true_mapped))
        };
        let false_val = false_produce(self, false_bb, &false_mapped);

        let (join, join_inputs) = self.graph.create_block_with_arg_vars(link_args.len());
        if let Some(true_val) = true_val {
            let true_args = remap_diamond_goto_args(
                &link_args,
                &placeholder,
                &true_val,
                &true_sources,
                &true_inputs,
            );
            self.graph.set_goto(true_bb, join, true_args);
        } else {
            self.graph.set_raise_implicit(true_bb, "AssertionError");
        }
        let false_args = remap_diamond_goto_args(
            &link_args,
            &placeholder,
            &false_val,
            &false_sources,
            &false_inputs,
        );
        self.graph.set_goto(false_bb, join, false_args);
        self.graph
            .set_branch(bb_id, disc, true_bb, true_sources, false_bb, false_sources);

        // Same forwarded-word remap as the slice-bounds fork, not an
        // optimizer side table: join phis replace the head Variables so
        // framestate `getstate` after the split is defined on `join`.
        let mut remap: std::collections::HashMap<u64, Variable> = std::collections::HashMap::new();
        for (src, dst) in link_args.iter().zip(join_inputs.iter()) {
            remap.insert(src.id(), dst.clone());
        }
        for value in self.local_var.iter_mut().flatten() {
            value.remap_words(&remap);
        }
        self.remap_forwarded_provenance(&remap);
        if mark_string {
            if let Some(LocalValue::One(var) | LocalValue::Impossible(var)) =
                &self.local_var[dest_local]
            {
                stamp_as_rstr_str(var);
            }
            self.stamp_successor_local_as_rstr_str(target, dest_local);
        }
        self.emit_block.set(mir_bb, join);
        let join_args = self.edge_args(mir_bb, target)?;
        self.graph.set_goto(join, target_bb, join_args);
        Ok(())
    }

    /// Checked `Wtf8::from_bytes` → `rutf8.check_utf8(bytes, true)` then
    /// Ok → `Option::Some` of the unchecked byte identity, Err → `None`.
    /// `rutf8.py check_utf8` / `unicodehelper.py str_decode_utf8` fast arm.
    ///
    /// `check_utf8`'s `&[u8]` formal is a window (`pair_or_window_fun_inputs` /
    /// `pair_len_shadows_of`), so the emitted call is `{data: CCHARP, len}`
    /// plus `allow_surrogates`. A one-word STR owner is split the same way
    /// other `&[u8]` callees are. Dest `&Wtf8` is `rstr.STR`; the Ok arm
    /// is that header (`charpsize2str` of the window, or the STR itself).
    pub(in crate::front::mir) fn try_lower_wtf8_from_bytes_checked(
        &mut self,
        mir_bb: usize,
        reg: &RegularCall,
        args: &[Variable],
        dest_local: usize,
        dest_ty: &TyRef,
        target: usize,
    ) -> Result<bool, LowerError> {
        if !self.is_wtf8_from_bytes_checked(reg, dest_ty) {
            return Ok(false);
        }
        let (data, len, ok_str) = match args {
            [bytes] => {
                if let Some(len) = self.window_len_companion(bytes) {
                    (self.ensure_window_ccharp(mir_bb, bytes.clone()), len, None)
                } else if self.var_is_str_repr(bytes) || self.var_has_str_value_type(bytes) {
                    let (data, len, owner) = self.emit_str_to_window(mir_bb, bytes.clone());
                    self.capture_window_owner_of_var(bytes, Some(owner));
                    (data, len, Some(bytes.clone()))
                } else {
                    return Ok(false);
                }
            }
            [data, len] => (
                self.ensure_window_ccharp(mir_bb, data.clone()),
                len.clone(),
                None,
            ),
            _ => return Ok(false),
        };
        let Some(check_id) = self.rutf8_check_utf8_fun_decl_id() else {
            return Ok(false);
        };
        let Some(fd) = self.llbc.fn_by_id(check_id) else {
            return Ok(false);
        };
        let segments = spec_segments(self.llbc, fd, &registered_leaf(self.llbc, fd));
        let output_ty = clone_tyref(&fd.signature.output);
        let Some((result_owner, _, _, _, _, _)) = self.resolve_result_owners(&output_ty) else {
            return Ok(false);
        };
        let niche = self.tyref_is_niche_option_ptr(dest_ty);
        let tagged_owners = if niche {
            None
        } else {
            match self.resolve_option_dest_owners(dest_ty) {
                Some(owners) => Some(owners),
                None => return Ok(false),
            }
        };
        let none_vsid = self.stamp_variant_vsid(dest_ty, "None")?;
        let some_vsid = self.stamp_variant_vsid(dest_ty, "Some")?;
        let result_ok_vsid = self.stamp_variant_vsid(&output_ty, "Ok")?;
        let bb_id = self.emit_bb(mir_bb);
        let allow = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(allow.clone()),
            kind: OpKind::ConstBool(true),
        });
        // Window pair + `allow_surrogates=True`: `rutf8.py check_utf8`.
        let result_var = self.emit_fun_decl_call(
            bb_id,
            check_id,
            segments,
            vec![data.clone(), len.clone(), allow],
            ValueType::Ref(Some(result_owner.clone())),
        );
        let disc = emit_enum_disc_read(
            &mut self.graph,
            bb_id,
            result_var,
            &result_owner,
            result_ok_vsid,
        );
        let option_owner = tagged_owners.as_ref().map(|(o, _, _)| o.clone());
        let some_owner = tagged_owners.as_ref().map(|(_, s, _)| s.clone());
        let payload_ty = tagged_owners
            .as_ref()
            .map(|(_, _, t)| t.clone())
            .unwrap_or(ValueType::Str);
        let ok_from_window = ok_str.is_none();
        let ok_extras: Vec<Variable> = match ok_str {
            Some(header) => vec![header],
            None => vec![data, len],
        };
        // Result Ok=0 is the false arm of `bool(disc)`.
        self.close_call_diamond(
            mir_bb,
            target,
            dest_local,
            disc,
            niche,
            false,
            &[],
            &ok_extras,
            |this, err_bb, _| {
                if niche {
                    let cast = this.option_niche_null_cast(dest_ty);
                    this.graph.push_niche_null(err_bb, cast.as_ref())
                } else {
                    crate::front::option_variant::emit_option_variant(
                        &mut this.graph,
                        err_bb,
                        option_owner.as_ref().expect("tagged Option owner"),
                        0,
                        None,
                        none_vsid,
                    )
                }
            },
            |this, ok_bb, mapped| {
                let header = if ok_from_window {
                    this.push_charpsize2str(ok_bb, mapped[0].clone(), mapped[1].clone())
                } else {
                    let header = mapped[0].clone();
                    stamp_as_rstr_str(&header);
                    header
                };
                if niche {
                    header
                } else {
                    crate::front::option_variant::emit_option_variant(
                        &mut this.graph,
                        ok_bb,
                        option_owner.as_ref().expect("tagged Option owner"),
                        1,
                        Some((
                            some_owner.as_ref().expect("tagged Some owner").as_str(),
                            header,
                            payload_ty.clone(),
                        )),
                        some_vsid,
                    )
                }
            },
        )?;
        Ok(true)
    }

    /// `String::from_utf8_lossy` → `decode_utf8_with_errors(data, len, "replace")`
    /// then Ok payload as a plain string (`unicodehelper.py str_decode_utf8`
    /// replace / U+FFFD). Dest is not a Cow ADT.
    ///
    /// `decode_utf8_with_errors`'s `&[u8]` is a window
    /// (`pair_or_window_fun_inputs`: fat `&[u8]` → `CCHARP` + Signed;
    /// str only via `rffi.charpsize2str` when a copy is needed). The
    /// decoder consumes the window, so the emitted call is
    /// `{data, len, "replace"}` — the same ABI as `rutf8.py check_utf8`.
    /// A one-word STR owner is split (`get_raw_address_of_string` /
    /// `__strlen`) the way other `&[u8]` callees are.
    pub(in crate::front::mir) fn try_lower_from_utf8_lossy(
        &mut self,
        mir_bb: usize,
        reg: &RegularCall,
        args: &[Variable],
        dest_local: usize,
        dest_ty: &TyRef,
        target: usize,
    ) -> Result<bool, LowerError> {
        if !self.is_string_from_utf8_lossy(reg, dest_ty) {
            return Ok(false);
        }
        let (data, len) = match args {
            [bytes] => {
                if let Some(len) = self.window_len_companion(bytes) {
                    (self.ensure_window_ccharp(mir_bb, bytes.clone()), len)
                } else if self.var_is_str_repr(bytes) || self.var_has_str_value_type(bytes) {
                    let (data, len, owner) = self.emit_str_to_window(mir_bb, bytes.clone());
                    self.capture_window_owner_of_var(bytes, Some(owner));
                    (data, len)
                } else {
                    return Ok(false);
                }
            }
            [data, len] => (self.ensure_window_ccharp(mir_bb, data.clone()), len.clone()),
            _ => return Ok(false),
        };
        self.emit_decode_utf8_replace_to_dest(mir_bb, dest_local, target, vec![data, len])
    }

    /// `CStr` / `OsStr` / `Path::to_string_lossy` →
    /// `decode_utf8_with_errors(data, len, "replace")` then Ok payload as
    /// a plain string (`unicodehelper.py str_decode_utf8` replace / U+FFFD).
    #[expect(
        clippy::too_many_arguments,
        reason = "Mirrors the other try_lower_* call intercepts"
    )]
    pub(in crate::front::mir) fn try_lower_to_string_lossy(
        &mut self,
        mir_bb: usize,
        reg: &RegularCall,
        args: &[Variable],
        dest_local: usize,
        dest_ty: &TyRef,
        target: usize,
    ) -> Result<bool, LowerError> {
        let Some(is_cstr) = self.ffi_to_string_lossy_is_cstr(reg) else {
            return Ok(false);
        };
        if !self.dest_is_plain_or_cow_str(dest_ty) {
            return Ok(false);
        }
        let (data, len) = match args {
            [bytes] => {
                if let Some(len) = self.window_len_companion(bytes) {
                    (self.ensure_window_ccharp(mir_bb, bytes.clone()), len)
                } else if self.var_is_str_repr(bytes) || self.var_has_str_value_type(bytes) {
                    let (data, len, owner) = self.emit_str_to_window(mir_bb, bytes.clone());
                    self.capture_window_owner_of_var(bytes, Some(owner));
                    (data, len)
                } else if is_cstr {
                    // `CStr::from_ptr` is the CCHARP itself; `rffi.py`
                    // `charp2str` copies until NUL, then decode the STR
                    // window (`unicodehelper.py str_decode_utf8`).
                    let data = self.ensure_window_ccharp(mir_bb, bytes.clone());
                    let header = self.emit_charp2str(mir_bb, data);
                    let (data, len, owner) = self.emit_str_to_window(mir_bb, header.clone());
                    self.capture_window_owner_of_var(&header, Some(owner));
                    (data, len)
                } else {
                    return Ok(false);
                }
            }
            [data, len] => (self.ensure_window_ccharp(mir_bb, data.clone()), len.clone()),
            _ => return Ok(false),
        };
        self.emit_decode_utf8_replace_to_dest(mir_bb, dest_local, target, vec![data, len])
    }

    /// `Option`/`Result` `unwrap_or_default` of a string dest is the
    /// payload or empty rstr `STR`. `unwrap_or` of the same dest uses the
    /// provided default instead of `""`. CHARON_CORE's body residualizes
    /// a classdef-less Instance that unions with the SomeString seed.
    #[expect(
        clippy::too_many_arguments,
        reason = "Mirrors the other try_lower_* call intercepts"
    )]
    pub(in crate::front::mir) fn try_lower_unwrap_or_default_string(
        &mut self,
        mir_bb: usize,
        reg: &RegularCall,
        args: &[Variable],
        first_arg_ty: Option<&TyRef>,
        dest_local: usize,
        dest_ty: &TyRef,
        target: usize,
    ) -> Result<bool, LowerError> {
        let Some(path) = regular_call_name_path(reg, self.llbc) else {
            return Ok(false);
        };
        let leaf = path.rsplit("::").next();
        let default_var = match (leaf, args.len()) {
            (Some("unwrap_or_default"), 1) => None,
            (Some("unwrap_or"), 2) => Some(args[1].clone()),
            _ => return Ok(false),
        };
        if !tyref_is_string_family(dest_ty, self.llbc) && !self.dest_is_plain_or_cow_str(dest_ty) {
            return Ok(false);
        }
        if self.builder_mode && self.accumulator_is_builder_mode(dest_local) {
            return Ok(false);
        }
        let Some(recv_ty) = first_arg_ty else {
            return Ok(false);
        };
        let Some(peeled) = self.peel_to_option_or_result(recv_ty) else {
            return Ok(false);
        };
        let recv = args[0].clone();
        let none_extras: Vec<Variable> = default_var.into_iter().collect();
        if crate::front::result_exc::tyref_is_option(&peeled, self.llbc) {
            if self.tyref_is_niche_option_ptr(&peeled) {
                return Ok(false);
            }
            let Some((option_owner, some_owner, _)) = self.resolve_option_consumer_owners(&peeled)
            else {
                return Ok(false);
            };
            let bb_id = self.emit_bb(mir_bb);
            let disc =
                emit_enum_disc_read(&mut self.graph, bb_id, recv.clone(), &option_owner, None);
            if tyref_is_option_of_inline_vec(&peeled, self.llbc) {
                self.native_header_tag_sites
                    .push((disc.clone(), clone_tyref(&peeled)));
            }
            // Option Some=1 is the true arm of `bool(disc)`.
            self.close_call_diamond(
                mir_bb,
                target,
                dest_local,
                disc,
                true,
                false,
                std::slice::from_ref(&recv),
                none_extras.as_slice(),
                |this, some_bb, mapped| {
                    let payload = emit_payload_read(
                        &mut this.graph,
                        some_bb,
                        mapped[0].clone(),
                        &some_owner,
                        None,
                        ValueType::Str,
                        false,
                    );
                    stamp_as_rstr_str(&payload);
                    payload
                },
                |this, none_bb, mapped| {
                    if let Some(default) = mapped.first() {
                        stamp_as_rstr_str(default);
                        default.clone()
                    } else {
                        emit_str_const(&mut this.graph, none_bb, "")
                    }
                },
            )?;
            return Ok(true);
        }
        if crate::front::result_exc::tyref_is_result(&peeled, self.llbc) {
            let Some((result_owner, ok_owner, _, _, _, _)) = self.resolve_result_owners(&peeled)
            else {
                return Ok(false);
            };
            let bb_id = self.emit_bb(mir_bb);
            let disc =
                emit_enum_disc_read(&mut self.graph, bb_id, recv.clone(), &result_owner, None);
            // Result Ok=0 is the false arm of `bool(disc)`.
            self.close_call_diamond(
                mir_bb,
                target,
                dest_local,
                disc,
                true,
                false,
                none_extras.as_slice(),
                std::slice::from_ref(&recv),
                |this, err_bb, mapped| {
                    if let Some(default) = mapped.first() {
                        stamp_as_rstr_str(default);
                        default.clone()
                    } else {
                        emit_str_const(&mut this.graph, err_bb, "")
                    }
                },
                |this, ok_bb, mapped| {
                    let payload = emit_payload_read(
                        &mut this.graph,
                        ok_bb,
                        mapped[0].clone(),
                        &ok_owner,
                        None,
                        ValueType::Str,
                        false,
                    );
                    stamp_as_rstr_str(&payload);
                    payload
                },
            )?;
            return Ok(true);
        }
        Ok(false)
    }

    /// Dest of a GCREF recast / `*mut GCREFOpaque` payload.
    fn dest_is_gcref(&self, dest_ty: &TyRef) -> bool {
        tyref_class_root_with(dest_ty, self.llbc, self.tombstoned_leaves)
            .as_deref()
            .is_some_and(crate::annotator::bookkeeper::is_gcref_type_spelling)
    }

    /// Niche `Option<*mut GCREFOpaque>::unwrap_or(default)` is
    /// `ptr_iszero` then the default, else the pointer (`rnone.py`
    /// `rtype_is_None`). CHARON_CORE's tagged-enum body residualizes a
    /// classdef-less Instance that dual-gate types Void against GCREF.
    #[expect(
        clippy::too_many_arguments,
        reason = "Mirrors the other try_lower_* call intercepts"
    )]
    pub(in crate::front::mir) fn try_lower_unwrap_or_gcref(
        &mut self,
        mir_bb: usize,
        reg: &RegularCall,
        args: &[Variable],
        first_arg_ty: Option<&TyRef>,
        dest_local: usize,
        dest_ty: &TyRef,
        target: usize,
    ) -> Result<bool, LowerError> {
        let Some(path) = regular_call_name_path(reg, self.llbc) else {
            return Ok(false);
        };
        let leaf = path.rsplit("::").next();
        let default_var = match (leaf, args.len()) {
            (Some("unwrap_or"), 2) => Some(args[1].clone()),
            _ => return Ok(false),
        };
        if !self.dest_is_gcref(dest_ty) {
            return Ok(false);
        }
        let Some(recv_ty) = first_arg_ty else {
            return Ok(false);
        };
        let Some(peeled) = self.peel_to_option_or_result(recv_ty) else {
            return Ok(false);
        };
        if !crate::front::result_exc::tyref_is_option(&peeled, self.llbc)
            || !self.tyref_is_niche_option_ptr(&peeled)
        {
            return Ok(false);
        }
        let recv = args[0].clone();
        let bb_id = self.emit_bb(mir_bb);
        let none = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Void);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(none.clone()),
            kind: OpKind::ConstNone,
        });
        let disc = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(disc.clone()),
            kind: OpKind::BinOp {
                op: "is_".to_string(),
                lhs: recv.clone(),
                rhs: none,
                result_ty: ValueType::Int,
            },
        });
        if tyref_is_option_of_inline_vec(&peeled, self.llbc) {
            self.native_header_tag_sites
                .push((disc.clone(), clone_tyref(&peeled)));
        }
        let none_extras: Vec<Variable> = default_var.into_iter().collect();
        self.close_call_diamond(
            mir_bb,
            target,
            dest_local,
            disc,
            false,
            false,
            none_extras.as_slice(),
            std::slice::from_ref(&recv),
            |_, _, mapped| {
                mapped
                    .first()
                    .cloned()
                    .expect("unwrap_or default is threaded")
            },
            |_, _, mapped| mapped[0].clone(),
        )?;
        Ok(true)
    }

    /// `decode_utf8_with_errors(data, len, "replace")` then Ok payload as STR.
    /// The registered FunDecl window-expands `&[u8]` so the call is
    /// `{CCHARP, len, err_mode}`. `unicodehelper.py str_decode_utf8`
    /// replace never returns Err.
    fn emit_decode_utf8_replace_to_dest(
        &mut self,
        mir_bb: usize,
        dest_local: usize,
        target: usize,
        window: Vec<Variable>,
    ) -> Result<bool, LowerError> {
        let data = window[0].clone();
        let len = window[1].clone();
        let Some(decode_id) = self.decode_utf8_with_errors_fun_decl_id() else {
            return Ok(false);
        };
        let Some(fd) = self.llbc.fn_by_id(decode_id) else {
            return Ok(false);
        };
        let segments = spec_segments(self.llbc, fd, &registered_leaf(self.llbc, fd));
        let output_ty = clone_tyref(&fd.signature.output);
        let Some((result_owner, ok_owner, _, _, _, _)) = self.resolve_result_owners(&output_ty)
        else {
            return Ok(false);
        };
        let bb_id = self.emit_bb(mir_bb);
        let replace = emit_str_const(&mut self.graph, bb_id, "replace");
        let result_var = self.emit_fun_decl_call(
            bb_id,
            decode_id,
            segments,
            vec![data, len, replace],
            ValueType::Ref(Some(result_owner.clone())),
        );
        let result_ok_vsid = self.stamp_variant_vsid(&output_ty, "Ok")?;
        let disc = emit_enum_disc_read(
            &mut self.graph,
            bb_id,
            result_var.clone(),
            &result_owner,
            result_ok_vsid,
        );
        // Result Ok=0 is the false arm of `bool(disc)`. Err is unreachable:
        // `unicodehelper.py str_decode_utf8` replace never returns Err, so
        // the true arm is `RaiseImplicit(AssertionError)` (`rtyper/debug.py
        // ll_assert`) and does not join.
        self.close_call_diamond(
            mir_bb,
            target,
            dest_local,
            disc,
            true,
            true,
            &[],
            std::slice::from_ref(&result_var),
            |_, _, _| unreachable!("unicodehelper.py str_decode_utf8 replace never returns Err"),
            |this, ok_bb, mapped| {
                let payload = emit_payload_read(
                    &mut this.graph,
                    ok_bb,
                    mapped[0].clone(),
                    &ok_owner,
                    result_ok_vsid,
                    ValueType::Str,
                    false,
                );
                stamp_as_rstr_str(&payload);
                payload
            },
        )?;
        Ok(true)
    }

    pub(in crate::front::mir) fn is_to_string_path(&self, reg: &RegularCall) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        self.llbc
            .fn_by_id(*id)
            .is_some_and(|fd| fd.item_meta.name_path_str().ends_with("::to_string"))
    }

    /// `Wtf8::to_wtf8_buf(&self) -> Wtf8Buf`, `<str as ToOwned>::to_owned
    /// (&self) -> String`, and a string-family `<_ as Clone>::clone(&self)`
    /// — an owned copy of a value that is already a string in the lifted
    /// model (`String`/`&str`/`str`/`Wtf8`/`Wtf8Buf` all lower to the
    /// immutable rpy_string), so it is an identity on the receiver.
    /// `clone` / `to_owned` are generic leaves shared by every `Clone` /
    /// `ToOwned` impl, so gate on the receiver
    /// being a string value (`tyref_is_string_value`): a `Vec`/`BigInt`/`[T]`
    /// (`<[T]>::to_owned -> Vec<T>`) receiver is outside the family and keeps
    /// its ordinary lowering.  A receiver-string `clone`/`to_owned`/
    /// `to_wtf8_buf` returns the same string family, so the receiver gate
    /// alone fixes the result value model; no destination check is needed.
    pub(in crate::front::mir) fn is_string_clone_identity(
        &self,
        reg: &RegularCall,
        first_arg_ty: Option<&TyRef>,
    ) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        let Some(fd) = self.llbc.fn_by_id(*id) else {
            return false;
        };
        let np = fd.item_meta.name_path_str();
        let Some(leaf) = np.rsplit("::").next() else {
            return false;
        };
        if !matches!(leaf, "to_wtf8_buf" | "to_owned" | "clone") {
            return false;
        }
        first_arg_ty.is_some_and(|ty| tyref_is_string_family(ty, self.llbc))
    }

    /// `core::clone::impls::<Impl>::clone` on a Copy scalar or thin-pointer
    /// pointee is the value itself (`FunctionDesc.pycall` of the compiler
    /// builtin). A named ADT with a field, including a `Copy` wrapper, is
    /// not: `ClassDesc.lookup` follows the selected `impl Clone`. A
    /// zero-sized type lowers to `Void` and its clone is that value:
    /// `ll_dict_copy` (`rordereddict.py`) has no hasher object to copy.
    pub(in crate::front::mir) fn is_copy_scalar_or_thin_ptr_clone(
        &self,
        reg: &RegularCall,
        first_arg_ty: Option<&TyRef>,
    ) -> bool {
        if !self.is_copy_or_trait_clone_call(reg) {
            return false;
        }
        self.clone_identity_pointee_node(reg, first_arg_ty)
            .is_some_and(|pointee| {
                json_ty_is_builtin_copy_clone(pointee, self.llbc)
                    || tyref_is_void_zst(&TyRef::Other(pointee.clone().into()), self.llbc)
            })
    }

    /// `core::option::<Impl>::clone` of a pointer-niche `Option<T>` with
    /// `T: Copy`. The option is `Copy` and is the one nullable word
    /// (`InstanceRepr.convert_const(None)`), so its clone is that word. A
    /// tagged `Option<i64>` is an instance of its own, and `Option<Box<T>>`
    /// clones its referent; neither is this. Nor is a named `Copy` payload:
    /// its `impl Clone` is a method of its own
    /// ([`Self::is_copy_scalar_or_thin_ptr_clone`]).
    pub(in crate::front::mir) fn is_copy_niche_option_clone(
        &self,
        reg: &RegularCall,
        first_arg_ty: Option<&TyRef>,
    ) -> bool {
        let is_option_clone = regular_call_name_path(reg, self.llbc)
            .as_deref()
            .is_some_and(is_core_option_clone_path);
        if !is_option_clone
            && !matches!(&reg.kind, CallKind::Trait(v) if is_trait_clone_clone(v, self.llbc))
        {
            return false;
        }
        self.trait_clone_receiver_ty(reg, first_arg_ty)
            .is_some_and(|option| {
                tyref_is_niche_option(&option, self.llbc)
                    && crate::front::result_exc::tyref_option_payload(&option, self.llbc)
                        .is_some_and(|payload| {
                            tyref_is_compiler_copy(&payload, self.llbc)
                                && tyref_node(&payload, self.llbc).is_some_and(|node| {
                                    json_ty_is_builtin_copy_clone(node, self.llbc)
                                })
                        })
            })
    }

    pub(in crate::front::mir) fn is_copy_or_trait_clone_call(&self, reg: &RegularCall) -> bool {
        match &reg.kind {
            CallKind::Fun(FunId::Regular { id }) => self
                .llbc
                .fn_by_id(*id)
                .is_some_and(|fd| is_core_clone_impls_clone_path(fd.item_meta.name_path_str())),
            CallKind::Trait(v) => is_trait_clone_clone(v, self.llbc),
            _ => false,
        }
    }

    /// Pointee of `&self` for `Clone::clone`, or the `Self` type in a
    /// trait-ref `Clone` obligation.
    pub(in crate::front::mir) fn clone_identity_pointee_node<'l>(
        &'l self,
        reg: &'l RegularCall,
        first_arg_ty: Option<&'l TyRef>,
    ) -> Option<&'l serde_json::Value> {
        if let CallKind::Trait(v) = &reg.kind
            && let Some(node) = trait_clone_self_node(v, self.llbc)
        {
            return Some(node);
        }
        first_arg_ty.and_then(|ty| tyref_clone_pointee_node(ty, self.llbc))
    }

    pub(in crate::front::mir) fn trait_clone_receiver_ty(
        &self,
        reg: &RegularCall,
        first_arg_ty: Option<&TyRef>,
    ) -> Option<TyRef> {
        let node = self.clone_identity_pointee_node(reg, first_arg_ty)?;
        serde_json::from_value(node.clone()).ok()
    }

    /// Trait `Clone::clone` of `Vec<T>` is `rlist.py` `ll_copy` (the `list`
    /// builtin `<[T]>::to_vec` retargets to) when `T: Copy` and the item
    /// word is the value — `copy_nonoverlapping` / `ll_arraycopy` never
    /// calls `T::clone`. A tuple is `build_clone_shim`
    /// (`CloneShimBuilder`): bitwise when the tuple type is `Copy`,
    /// otherwise `tuple_like_shim` calls `Clone::clone` on every field.
    /// Anything else stays residual.
    pub(in crate::front::mir) fn try_lower_trait_clone(
        &mut self,
        mir_bb: usize,
        reg: &RegularCall,
        first_arg_ty: Option<&TyRef>,
        dest_ty: &TyRef,
        dest_local: usize,
        args: &[Variable],
        target: usize,
    ) -> Result<bool, LowerError> {
        // Charon resolves `Vec<T>::clone` to the impl FunDecl
        // (`alloc::vec::<Impl>::clone`) the way `deref` becomes
        // `alloc::vec::<Impl>::deref` (`rust_vec_slice_view`). A
        // `CallKind::Trait` obligation is the other spelling.
        let is_vec_impl_clone = regular_call_name_path(reg, self.llbc)
            .as_deref()
            .is_some_and(rust_vec_clone_path);
        if !is_vec_impl_clone {
            let CallKind::Trait(_) = &reg.kind else {
                return Ok(false);
            };
            if !self.is_copy_or_trait_clone_call(reg) {
                return Ok(false);
            }
        }
        let Some(recv) = args.first().cloned() else {
            return Ok(false);
        };
        let Some(self_ty) = self.trait_clone_receiver_ty(reg, first_arg_ty) else {
            return Ok(false);
        };
        if tyref_vec_clone_is_ll_copy(&self_ty, self.llbc) {
            self.emit_vec_list_clone(mir_bb, dest_local, recv, dest_ty, target)?;
            return Ok(true);
        }
        if tyref_is_tuple(&self_ty, self.llbc) && self.tuple_clone_is_ready(&self_ty, 0) {
            let tuple_ty = if tyref_is_tuple(dest_ty, self.llbc) {
                dest_ty
            } else {
                &self_ty
            };
            return self.emit_tuple_clone(mir_bb, dest_local, recv, tuple_ty, target);
        }
        Ok(false)
    }

    /// Every field of `ty` has a [`tuple_field_clone_plan`]. A nested tuple
    /// uses its own `Copy`-ness (`build_clone_shim`).
    fn tuple_fields_clone(&self, ty: &TyRef, depth: u8) -> bool {
        if depth > 8 {
            return false;
        }
        let parent_is_copy = tyref_is_compiler_copy(ty, self.llbc);
        let mut idx = 0;
        loop {
            let Some(elem_ty) = tyref_tuple_element(ty, idx, self.llbc) else {
                return idx > 0;
            };
            match tuple_field_clone_plan(&elem_ty, parent_is_copy, self.llbc) {
                None => return false,
                Some(TupleFieldClone::NestedTuple) => {
                    if !self.tuple_fields_clone(&elem_ty, depth + 1) {
                        return false;
                    }
                }
                Some(
                    TupleFieldClone::ListCopy
                    | TupleFieldClone::ReuseWord
                    | TupleFieldClone::CallClone { .. },
                ) => {}
            }
            idx += 1;
        }
    }

    /// Every `CallClone` in `ty` names a concrete graph
    /// (`FunctionDesc.cachedgraph` / `specialize`). An open generic
    /// declines the shim before any op is emitted.
    fn tuple_clone_targets_ready(&self, ty: &TyRef, depth: u8) -> bool {
        if depth > 8 {
            return false;
        }
        let parent_is_copy = tyref_is_compiler_copy(ty, self.llbc);
        let mut idx = 0;
        loop {
            let Some(elem_ty) = tyref_tuple_element(ty, idx, self.llbc) else {
                return idx > 0;
            };
            match tuple_field_clone_plan(&elem_ty, parent_is_copy, self.llbc) {
                None => return false,
                Some(TupleFieldClone::NestedTuple) => {
                    if !self.tuple_clone_targets_ready(&elem_ty, depth + 1) {
                        return false;
                    }
                }
                Some(TupleFieldClone::CallClone {
                    fun_decl_id,
                    segments,
                    generics,
                }) => {
                    if self
                        .tuple_field_clone_segments(fun_decl_id, &segments, &generics)
                        .is_none()
                    {
                        return false;
                    }
                }
                Some(TupleFieldClone::ListCopy | TupleFieldClone::ReuseWord) => {}
            }
            idx += 1;
        }
    }

    /// Segments of one field `Clone`. Impl generics merged with the
    /// method's empty generics, then `enqueue_spec` (`specialize` /
    /// `FunctionDesc.cachedgraph`). A monomorphic body keeps its
    /// registered path (`FunctionDesc.pycall`). A generic with no
    /// concrete graph declines.
    fn tuple_field_clone_segments(
        &self,
        fun_decl_id: u64,
        segments: &[String],
        generics: &serde_json::Value,
    ) -> Option<Vec<String>> {
        let fd = self.llbc.fn_by_id(fun_decl_id)?;
        let method_generics = serde_json::json!({
            "types": [],
            "const_generics": [],
            "trait_refs": []
        });
        let merged = merge_impl_and_method_generics(generics, &method_generics);
        if let Some(specialized) = self.enqueue_spec(
            fd,
            &merged,
            crate::front::repr_binding::BindingKey::all_one(),
        ) {
            return Some(specialized);
        }
        if !crate::front::clause_spec::decl_is_generic(fd) {
            return Some(segments.to_vec());
        }
        None
    }

    /// Shape gate for [`Self::emit_tuple_clone`]: every nested tuple has a
    /// positional root and a ctor (`space.newtuple`) before any op is emitted.
    fn tuple_clone_is_ready(&self, ty: &TyRef, depth: u8) -> bool {
        if depth > 8 || !self.tuple_fields_clone(ty, depth) {
            return false;
        }
        if tyref_positional_aggregate_root(ty, self.llbc).is_none() {
            return false;
        }
        let mut n = 0usize;
        let mut nested = Vec::new();
        loop {
            let Some(elem_ty) = tyref_tuple_element(ty, n, self.llbc) else {
                break;
            };
            if tyref_is_tuple(&elem_ty, self.llbc) {
                nested.push(elem_ty);
            }
            n += 1;
        }
        if n == 0 {
            return false;
        }
        let kind = serde_json::json!({ "Tuple": serde_json::Value::Null });
        let Ok(shape) = self.aggregate_shape(&kind, ty, n) else {
            return false;
        };
        if !matches!(shape, AggregateShape::Ctor(_)) {
            return false;
        }
        nested
            .iter()
            .all(|elem| self.tuple_clone_is_ready(elem, depth + 1))
    }

    pub(in crate::front::mir) fn emit_vec_list_clone(
        &mut self,
        mir_bb: usize,
        dest_local: usize,
        recv: Variable,
        dest_ty: &TyRef,
        target: usize,
    ) -> Result<(), LowerError> {
        let res = self.emit_list_copy(mir_bb, recv, dest_ty);
        self.local_var[dest_local] = Some(LocalValue::One(res));
        let bb_id = self.emit_bb(mir_bb);
        let target_bb = self.block_id[target];
        let link_args = self.edge_args(mir_bb, target)?;
        self.graph.set_goto(bb_id, target_bb, link_args);
        Ok(())
    }

    pub(in crate::front::mir) fn emit_list_copy(
        &mut self,
        mir_bb: usize,
        recv: Variable,
        dest_ty: &TyRef,
    ) -> Variable {
        let result_ty = self.value_type_of(dest_ty);
        self.emit_path_call(mir_bb, "list", vec![recv], result_ty)
    }

    pub(in crate::front::mir) fn emit_tuple_field_read(
        &mut self,
        mir_bb: usize,
        base: Variable,
        tuple_ty: &TyRef,
        idx: usize,
        elem_ty: &TyRef,
    ) -> Variable {
        let bb_id = self.emit_bb(mir_bb);
        let owner = tyref_positional_aggregate_root(tuple_ty, self.llbc)
            .expect("emit_tuple_clone only reads a shaped tuple");
        let ty = tuple_element_field_value_type(
            elem_ty,
            Some(clone_tyref(elem_ty)),
            self.llbc,
            self.tombstoned_leaves,
            self.gc_struct_ids,
            &self.raw_alloc_flavor_structs,
            self.struct_fields,
        );
        let res = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(res.clone()),
            kind: OpKind::FieldRead {
                base,
                field: FieldDescriptor::new(format!("__pos_{idx}"), Some(owner)),
                ty,
                pure: false,
            },
        });
        stamp_raw_u8_ccharp(&res, elem_ty, self.llbc);
        res
    }

    pub(in crate::front::mir) fn emit_tuple_clone(
        &mut self,
        mir_bb: usize,
        dest_local: usize,
        recv: Variable,
        tuple_ty: &TyRef,
        target: usize,
    ) -> Result<bool, LowerError> {
        let Some(tuple) = self.emit_tuple_clone_value(mir_bb, recv, tuple_ty)? else {
            return Ok(false);
        };
        self.local_var[dest_local] = Some(LocalValue::One(tuple));
        let bb_id = self.emit_bb(mir_bb);
        let target_bb = self.block_id[target];
        let link_args = self.edge_args(mir_bb, target)?;
        self.graph.set_goto(bb_id, target_bb, link_args);
        Ok(true)
    }

    /// `space.newtuple` of one clone per field (`tuple_like_shim` /
    /// `build_clone_shim`). A `Vec` field is `ll_copy` or the tuple
    /// declines. A nested tuple is this same ctor. A builtin copy or a
    /// `Copy` tuple's word is the field value. Any other named field is
    /// that field's `impl Clone`. The shape gate runs before any op is emitted.
    fn emit_tuple_clone_value(
        &mut self,
        mir_bb: usize,
        recv: Variable,
        tuple_ty: &TyRef,
    ) -> Result<Option<Variable>, LowerError> {
        if !self.tuple_clone_is_ready(tuple_ty, 0) || !self.tuple_clone_targets_ready(tuple_ty, 0) {
            return Ok(None);
        }
        let mut elem_tys = Vec::new();
        let mut idx = 0;
        loop {
            let Some(elem_ty) = tyref_tuple_element(tuple_ty, idx, self.llbc) else {
                break;
            };
            elem_tys.push(elem_ty);
            idx += 1;
        }
        let kind = serde_json::json!({ "Tuple": serde_json::Value::Null });
        let Ok(shape) = self.aggregate_shape(&kind, tuple_ty, elem_tys.len()) else {
            return Ok(None);
        };
        let AggregateShape::Ctor(ctor) = shape else {
            return Ok(None);
        };
        let parent_is_copy = tyref_is_compiler_copy(tuple_ty, self.llbc);
        let mut cloned = Vec::with_capacity(elem_tys.len());
        for (idx, elem_ty) in elem_tys.iter().enumerate() {
            let field = self.emit_tuple_field_read(mir_bb, recv.clone(), tuple_ty, idx, elem_ty);
            let value = match tuple_field_clone_plan(elem_ty, parent_is_copy, self.llbc) {
                Some(TupleFieldClone::ListCopy) => self.emit_list_copy(mir_bb, field, elem_ty),
                Some(TupleFieldClone::NestedTuple) => {
                    let Some(inner) = self.emit_tuple_clone_value(mir_bb, field, elem_ty)? else {
                        return Err(LowerError::Unsupported(
                            "tuple clone field did not lower after the shape gate".to_string(),
                        ));
                    };
                    inner
                }
                Some(TupleFieldClone::ReuseWord) => field,
                Some(TupleFieldClone::CallClone {
                    fun_decl_id,
                    segments,
                    generics,
                }) => {
                    let Some(segments) =
                        self.tuple_field_clone_segments(fun_decl_id, &segments, &generics)
                    else {
                        return Err(LowerError::Unsupported(
                            "tuple clone field did not lower after the shape gate".to_string(),
                        ));
                    };
                    let bb_id = self.emit_bb(mir_bb);
                    self.emit_fun_decl_call(
                        bb_id,
                        fun_decl_id,
                        segments,
                        vec![field],
                        self.value_type_of(elem_ty),
                    )
                }
                None => {
                    return Err(LowerError::Unsupported(
                        "tuple clone field did not lower after the shape gate".to_string(),
                    ));
                }
            };
            cloned.push(value);
        }
        let bb_id = self.emit_bb(mir_bb);
        Ok(Some(self.emit_tuple_ctor_with_typed_fields(
            bb_id, &ctor, &cloned, &elem_tys,
        )))
    }

    /// `core::default::<Impl>::default` / `core::ptr::mut_ptr::<Impl>::default`
    /// for a scalar or thin-pointer destination: the zero of that kind.
    pub(in crate::front::mir) fn is_scalar_or_ptr_default(
        &self,
        reg: &RegularCall,
        dest_ty: &TyRef,
    ) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        let Some(fd) = self.llbc.fn_by_id(*id) else {
            return false;
        };
        is_core_default_path(fd.item_meta.name_path_str())
            && tyref_is_copy_scalar_or_thin_ptr(dest_ty, self.llbc)
    }

    /// `core::default::<Impl>::default` / `alloc::string::<Impl>::default`
    /// / `String::new` of a string-family dest: empty rstr `STR`. The
    /// lookalike `core::default::Default::default` stays residual.
    pub(in crate::front::mir) fn is_string_family_default(
        &self,
        reg: &RegularCall,
        dest_ty: &TyRef,
    ) -> bool {
        regular_call_is_string_family_default(self.llbc, reg, dest_ty)
    }

    /// `core::tuple::<Impl>::default` whose destination is a non-unit
    /// tuple whose every element has a Default the front end already
    /// lowers (primitive scalar zero, unit / `PhantomData`, empty `Vec`,
    /// nested tuple).
    pub(in crate::front::mir) fn is_tuple_default(
        &self,
        reg: &RegularCall,
        dest_ty: &TyRef,
    ) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        let Some(fd) = self.llbc.fn_by_id(*id) else {
            return false;
        };
        is_core_tuple_default_path(fd.item_meta.name_path_str())
            && tyref_is_tuple(dest_ty, self.llbc)
            && self.can_emit_default_of_ty(dest_ty)
    }

    /// `CallKind::Trait` naming `core::default::Default::default`. Distinct
    /// from a Fun Regular path of the same spelling (the lookalike).
    pub(in crate::front::mir) fn is_trait_default_call(&self, reg: &RegularCall) -> bool {
        let CallKind::Trait(v) = &reg.kind else {
            return false;
        };
        trait_payload_path_and_method(v, self.llbc).is_some_and(|(trait_path, method_leaf)| {
            trait_path == "core::default::Default" && method_leaf == "default"
        })
    }

    /// `<T as core::hash::Hash>::hash` — Trait payload, a FunDecl that is
    /// that trait method on a `Hash` impl (resolved through the impl's
    /// trait ref), or the core Fun path.
    pub(in crate::front::mir) fn is_core_hash_hash_call(&self, reg: &RegularCall) -> bool {
        if let CallKind::Trait(v) = &reg.kind {
            return trait_payload_path_and_method(v, self.llbc).is_some_and(
                |(trait_path, method_leaf)| {
                    matches!(trait_path.as_str(), "core::hash::Hash" | "std::hash::Hash")
                        && method_leaf == "hash"
                },
            );
        }
        if let CallKind::Fun(FunId::Regular { id }) = &reg.kind
            && let Some(fd) = self.llbc.fn_by_id(*id)
            && fun_decl_impl_trait_method(self.llbc, fd).is_some_and(|(path, method)| {
                matches!(path.as_str(), "core::hash::Hash" | "std::hash::Hash") && method == "hash"
            })
        {
            return true;
        }
        regular_call_name_path(reg, self.llbc).is_some_and(|p| is_core_hash_hash_path(&p))
    }

    /// `BuildHasher::build_hasher` — Trait payload or the core Fun impl.
    pub(in crate::front::mir) fn is_core_build_hasher_build_hasher_call(
        &self,
        reg: &RegularCall,
    ) -> bool {
        if let CallKind::Trait(v) = &reg.kind {
            return trait_payload_path_and_method(v, self.llbc).is_some_and(
                |(trait_path, method_leaf)| {
                    matches!(
                        trait_path.as_str(),
                        "core::hash::BuildHasher" | "std::hash::BuildHasher"
                    ) && method_leaf == "build_hasher"
                },
            );
        }
        regular_call_name_path(reg, self.llbc)
            .is_some_and(|p| is_core_build_hasher_build_hasher_path(&p))
    }

    /// `Hasher::finish` — Trait payload or the core Fun impl.
    pub(in crate::front::mir) fn is_core_hasher_finish_call(&self, reg: &RegularCall) -> bool {
        if let CallKind::Trait(v) = &reg.kind {
            return trait_payload_path_and_method(v, self.llbc).is_some_and(
                |(trait_path, method_leaf)| {
                    matches!(
                        trait_path.as_str(),
                        "core::hash::Hasher" | "std::hash::Hasher"
                    ) && method_leaf == "finish"
                },
            );
        }
        regular_call_name_path(reg, self.llbc).is_some_and(|p| is_core_hasher_finish_path(&p))
    }

    /// `i64::hash(&v, s)` is `s.write_i64(v)` (`core::hash` integer impls).
    /// IntegerRepr `&mut H` is in-out of that word (`rint.py`
    /// `IntegerRepr`): the hasher's own `write_*` runs. Identity is
    /// what those bodies do (`ll_hash_int`).
    pub(in crate::front::mir) fn try_lower_integer_hash_hash(
        &mut self,
        mir_bb: usize,
        reg: &RegularCall,
        first_arg_ty: Option<&TyRef>,
        second_arg_ty: Option<&TyRef>,
        dest_local: usize,
        args: &[Variable],
        hasher_op: Option<&Operand>,
        target: usize,
        _spec_bindings: &crate::front::repr_binding::BindingKey,
    ) -> Result<bool, LowerError> {
        if args.len() != 2 || !self.is_core_hash_hash_call(reg) {
            return Ok(false);
        }
        let Some(key_ty) = first_arg_ty else {
            return Ok(false);
        };
        let Some(hasher_ty) = second_arg_ty else {
            return Ok(false);
        };
        let inout = hasher_is_integer_repr(hasher_ty, self.llbc);
        if let Some(write_leaf) = integer_hasher_write_leaf(key_ty, self.llbc) {
            let bb_id = self.emit_bb(mir_bb);
            let Some((fn_id, segments)) = self.hasher_method_target(hasher_ty, write_leaf) else {
                return Ok(false);
            };
            let res = self.graph.alloc_value_var_with_type(if inout {
                crate::model::ConcreteType::Signed
            } else {
                crate::model::ConcreteType::Void
            });
            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: Some(res.clone()),
                kind: OpKind::Call {
                    target: CallTarget::function_path(segments).with_fun_decl_id(fn_id),
                    args: crate::model::call_args(vec![args[1].clone(), args[0].clone()]),
                    result_ty: if inout {
                        ValueType::Int
                    } else {
                        ValueType::Void
                    },
                },
            });
            if inout {
                self.copy_back_mut_integer_newtype_operand(
                    mir_bb,
                    hasher_op,
                    &args[1],
                    res.clone(),
                )?;
                let unit = self.emit_unit(bb_id);
                self.local_var[dest_local] = Some(LocalValue::One(unit));
                if let Some(op) = hasher_op
                    && let Some(root) = self.mut_integer_newtype_operand_root_local(op)
                {
                    self.rebind_mut_integer_newtype_local(root, res);
                }
            } else {
                self.local_var[dest_local] = Some(LocalValue::One(res));
            }
            let target_bb = self.block_id[target];
            let link_args = self.edge_args(mir_bb, target)?;
            self.graph.set_goto(bb_id, target_bb, link_args);
            return Ok(true);
        }
        if !inout {
            return Ok(false);
        }
        // A specialized Hash impl returns the hasher word (`rint.py`
        // `ll_hash_int`). An Opaque import has no such graph
        // (`FunctionDesc.cachedgraph`); residualizing it as Signed and
        // copy-backing the Call paints the hasher SomeNone, so
        // `finish(&self)` rshifts None. The hasher is a flattened word:
        // a residual callee would need its address, so that call cannot
        // stay. String-family keys still contribute through the hasher's
        // `write` / `write_u8` (`str` / `Wtf8`). Any other missing body
        // declines the enclosing graph.
        let Some(segments) =
            self.integer_repr_hash_hash_spec_segments(reg, first_arg_ty, hasher_ty)
        else {
            if integer_repr_hash_writes_str_bytes(key_ty, self.llbc) {
                return self.emit_integer_repr_str_hash(
                    mir_bb, dest_local, args, hasher_op, hasher_ty, key_ty, target,
                );
            }
            return Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: Hash::hash with IntegerRepr hasher has no specializable body"
            )));
        };
        let bb_id = self.emit_bb(mir_bb);
        let res = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Signed);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(res.clone()),
            kind: OpKind::Call {
                target: CallTarget::function_path(segments),
                args: crate::model::call_args(args.to_vec()),
                result_ty: ValueType::Int,
            },
        });
        self.copy_back_mut_integer_newtype_operand(mir_bb, hasher_op, &args[1], res.clone())?;
        let unit = self.emit_unit(bb_id);
        self.local_var[dest_local] = Some(LocalValue::One(unit));
        if let Some(op) = hasher_op
            && let Some(root) = self.mut_integer_newtype_operand_root_local(op)
        {
            self.rebind_mut_integer_newtype_local(root, res);
        }
        let target_bb = self.block_id[target];
        let link_args = self.edge_args(mir_bb, target)?;
        self.graph.set_goto(bb_id, target_bb, link_args);
        Ok(true)
    }

    /// `Hash::hash` of a string-family key: `write` the bytes, then
    /// `write_u8(0xff)` (`str` / `Wtf8`). Each Hasher method is in-out of
    /// the IntegerRepr word. `write(&[u8])` is the window pair
    /// (`pair_or_window_fun_inputs`): hasher word plus `{data, len}`.
    /// A one-word STR owner is split the same way other `&[u8]` callees
    /// are (`get_raw_address_of_string` / `__strlen`).
    #[expect(
        clippy::too_many_arguments,
        reason = "Mirrors the other try_lower_* call intercepts"
    )]
    fn emit_integer_repr_str_hash(
        &mut self,
        mir_bb: usize,
        dest_local: usize,
        args: &[Variable],
        hasher_op: Option<&Operand>,
        hasher_ty: &TyRef,
        key_ty: &TyRef,
        target: usize,
    ) -> Result<bool, LowerError> {
        let bb_id = self.emit_bb(mir_bb);
        let Some((write_id, write_segments)) = self.hasher_method_target(hasher_ty, "write") else {
            return Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: IntegerRepr hasher has no write"
            )));
        };
        let Some((write_u8_id, write_u8_segments)) =
            self.hasher_method_target(hasher_ty, "write_u8")
        else {
            return Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: IntegerRepr hasher has no write_u8"
            )));
        };
        let (ptr, len) = self.owner_to_window(mir_bb, args[0].clone(), Some(key_ty))?;
        let after_write = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Signed);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(after_write.clone()),
            kind: OpKind::Call {
                target: CallTarget::function_path(write_segments).with_fun_decl_id(write_id),
                args: crate::model::call_args(vec![args[1].clone(), ptr, len]),
                result_ty: ValueType::Int,
            },
        });
        let terminator = self.emit_const_uint(mir_bb, 0xff);
        let after_term = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Signed);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(after_term.clone()),
            kind: OpKind::Call {
                target: CallTarget::function_path(write_u8_segments).with_fun_decl_id(write_u8_id),
                args: crate::model::call_args(vec![after_write, terminator]),
                result_ty: ValueType::Int,
            },
        });
        self.emit_converted_window_owner_keepalives(mir_bb, [args[0].clone()]);
        self.copy_back_mut_integer_newtype_operand(
            mir_bb,
            hasher_op,
            &args[1],
            after_term.clone(),
        )?;
        let unit = self.emit_unit(bb_id);
        self.local_var[dest_local] = Some(LocalValue::One(unit));
        if let Some(op) = hasher_op
            && let Some(root) = self.mut_integer_newtype_operand_root_local(op)
        {
            self.rebind_mut_integer_newtype_local(root, after_term);
        }
        let target_bb = self.block_id[target];
        let link_args = self.edge_args(mir_bb, target)?;
        self.graph.set_goto(bb_id, target_bb, link_args);
        Ok(true)
    }

    /// Rebind locals holding the passed hasher word (`PtrRepr.rtype_setattr`).
    /// The enclosing function's `&mut` IntegerRepr formal is not rebound
    /// unless it is the root of that operand.
    fn copy_back_mut_integer_newtype_operand(
        &mut self,
        mir_bb: usize,
        operand: Option<&Operand>,
        hasher: &Variable,
        word: Variable,
    ) -> Result<(), LowerError> {
        self.rebind_locals_holding(hasher, word);
        if let Some(op) = operand
            && let Some(root) = self.mut_integer_newtype_operand_root_local(op)
        {
            self.refuse_mut_integer_newtype_copy_back_to_non_inout_formal(mir_bb, root)?;
        }
        Ok(())
    }

    /// `Hasher::finish(&state)` is the hasher impl's `finish` (`ll_hash_int`).
    pub(in crate::front::mir) fn try_lower_hasher_finish(
        &mut self,
        mir_bb: usize,
        reg: &RegularCall,
        first_arg_ty: Option<&TyRef>,
        dest_ty: &TyRef,
        dest_local: usize,
        args: &[Variable],
        target: usize,
    ) -> Result<bool, LowerError> {
        if args.len() != 1 || !self.is_core_hasher_finish_call(reg) {
            return Ok(false);
        }
        let Some(hasher_ty) = first_arg_ty else {
            return Ok(false);
        };
        let bb_id = self.emit_bb(mir_bb);
        let Some((fn_id, segments)) = self.hasher_method_target(hasher_ty, "finish") else {
            return Ok(false);
        };
        let result_ty = self.value_type_of(dest_ty);
        let res = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(res.clone()),
            kind: OpKind::Call {
                target: CallTarget::function_path(segments).with_fun_decl_id(fn_id),
                args: crate::model::call_args(vec![args[0].clone()]),
                result_ty,
            },
        });
        self.local_var[dest_local] = Some(LocalValue::One(res));
        let target_bb = self.block_id[target];
        let link_args = self.edge_args(mir_bb, target)?;
        self.graph.set_goto(bb_id, target_bb, link_args);
        Ok(true)
    }

    pub(in crate::front::mir) fn rebind_locals_holding(&mut self, from: &Variable, to: Variable) {
        // `IntegerRepr` has no field (`rint.py`): FieldInterior /
        // ScalarAddress of that word is the same storage. A snapshot
        // Copy is a distinct Variable and is not in this set.
        for slot in &mut self.local_var {
            match slot {
                Some(
                    LocalValue::One(v)
                    | LocalValue::Impossible(v)
                    | LocalValue::FieldInterior(v, _)
                    | LocalValue::ScalarAddress(v, _),
                ) if v == from => {
                    *slot = Some(LocalValue::One(to.clone()));
                }
                _ => {}
            }
        }
    }

    /// `PtrRepr.rtype_setattr` writes the referenced storage. Locals that
    /// still hold that word — the formal and reborrows — rebind together.
    /// A scalar already read is a distinct Variable (`rint.py`
    /// `IntegerRepr`) and is not in this set.
    pub(in crate::front::mir) fn rebind_mut_integer_newtype_local(
        &mut self,
        local: usize,
        word: Variable,
    ) {
        let from = match self.local_var.get(local).and_then(Option::as_ref) {
            Some(
                LocalValue::One(v)
                | LocalValue::Impossible(v)
                | LocalValue::FieldInterior(v, _)
                | LocalValue::ScalarAddress(v, _),
            ) => Some(v.clone()),
            _ => None,
        };
        if let Some(from) = from {
            self.rebind_locals_holding(&from, word);
        } else {
            self.local_var[local] = Some(LocalValue::One(word));
        }
    }

    /// Word a local aliases when it names IntegerRepr storage
    /// (`PtrRepr.rtype_setattr`). The formal's type is the wrapper;
    /// a field reborrow is `&mut u64` of the same word.
    pub(in crate::front::mir) fn mut_integer_newtype_alias_word(
        &self,
        local: usize,
    ) -> Option<Variable> {
        if self.is_cell_local(local) {
            return None;
        }
        let word = self
            .local_var
            .get(local)
            .and_then(Option::as_ref)?
            .link_word();
        let aliases = self.body.locals.locals.iter().enumerate().any(|(i, loc)| {
            tyref_is_borrowed_mut_integer_newtype(&loc.ty, self.llbc)
                && self
                    .local_var
                    .get(i)
                    .and_then(Option::as_ref)
                    .is_some_and(|value| value.link_word() == word)
        });
        aliases.then_some(word)
    }

    /// In-out IntegerRepr argument of the body being lowered
    /// (`rint.py` `ll_hash_int`).
    pub(in crate::front::mir) fn current_mut_integer_newtype_inout_local(&self) -> Option<usize> {
        locals_mut_integer_newtype_inout_local(self.llbc, &self.body.locals).or_else(|| {
            let fd = self.llbc.fn_by_id(self.fn_id)?;
            mut_integer_newtype_inout_local(self.llbc, fd, &self.body.locals)
        })
    }

    fn local_is_mut_integer_newtype_arg(&self, local: usize) -> bool {
        let n = self.body.locals.arg_count as usize;
        (1..=n).contains(&local)
            && self
                .body
                .locals
                .locals
                .get(local)
                .is_some_and(|loc| tyref_is_borrowed_mut_integer_newtype(&loc.ty, self.llbc))
    }

    pub(in crate::front::mir) fn mut_integer_newtype_operand_root_local(
        &self,
        op: &Operand,
    ) -> Option<usize> {
        let start = match op {
            Operand::Copy(p) | Operand::Move(p) => place_root_local(p)?,
            Operand::Const(_) => return None,
        };
        Some(follow_copy_reborrow_root(
            &copy_reborrow_parent_locals(&self.body),
            start,
        ))
    }

    pub(in crate::front::mir) fn refuse_mut_integer_newtype_copy_back_to_non_inout_formal(
        &self,
        mir_bb: usize,
        root: usize,
    ) -> Result<(), LowerError> {
        if self.current_mut_integer_newtype_inout_local().is_none()
            && self.local_is_mut_integer_newtype_arg(root)
        {
            return Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: in-out integer-newtype copy-back into a non-in-out formal (rptr.py PtrRepr.rtype_setattr)"
            )));
        }
        Ok(())
    }

    /// A store through a `&mut` IntegerRepr formal (or a reborrow of it)
    /// in a body that is not in-out cannot propagate the update
    /// (`rptr.py` `PtrRepr.rtype_setattr`). The graph declines.
    pub(in crate::front::mir) fn refuse_unsupported_mut_integer_newtype_store(
        &self,
        mir_bb: usize,
        local: usize,
    ) -> Result<(), LowerError> {
        if self.current_mut_integer_newtype_inout_local().is_some() {
            return Ok(());
        }
        let aliases = mut_integer_newtype_formal_alias_flags(self.llbc, &self.body);
        if aliases.get(local).copied().unwrap_or(false) {
            return Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: store through &mut integer-newtype is not in-out (rptr.py PtrRepr.rtype_setattr)"
            )));
        }
        Ok(())
    }

    /// Word-passing a `&mut` IntegerRepr argument is the in-out protocol
    /// or a read of a look-inside body. Anything else would hand the
    /// flattened word to a pointer ABI (`rptr.py` `PtrRepr.rtype_setattr`).
    pub(in crate::front::mir) fn refuse_unsupported_mut_integer_newtype_word_call(
        &self,
        mir_bb: usize,
        call_arg_tys: &[Option<TyRef>],
        look_inside_fds: &[&FunDecl],
        inout_index: Option<usize>,
    ) -> Result<(), LowerError> {
        if inout_index.is_some() {
            return Ok(());
        }
        let mut any_mut = call_arg_tys
            .iter()
            .flatten()
            .any(|ty| tyref_is_borrowed_mut_integer_newtype(ty, self.llbc));
        if !any_mut {
            for fd in look_inside_fds {
                if fd
                    .signature
                    .inputs
                    .iter()
                    .any(|ty| tyref_is_borrowed_mut_integer_newtype(ty, self.llbc))
                {
                    any_mut = true;
                    break;
                }
            }
        }
        if !any_mut {
            return Ok(());
        }
        if look_inside_fds.is_empty() {
            return Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: &mut integer-newtype argument of a non-in-out call (rptr.py PtrRepr.rtype_setattr)"
            )));
        }
        for fd in look_inside_fds {
            if fun_decl_writes_mut_integer_newtype_formals(self.llbc, fd) {
                return Err(LowerError::Unsupported(format!(
                    "bb{mir_bb}: &mut integer-newtype argument of a non-in-out writer (rptr.py PtrRepr.rtype_setattr)"
                )));
            }
        }
        Ok(())
    }

    /// `BuildHasherDefault<H>::build_hasher` is `H::default()`.
    pub(in crate::front::mir) fn try_lower_build_hasher_default_build_hasher(
        &mut self,
        mir_bb: usize,
        reg: &RegularCall,
        first_arg_ty: Option<&TyRef>,
        dest_ty: &TyRef,
        dest_local: usize,
        target: usize,
    ) -> Result<bool, LowerError> {
        if !self.is_core_build_hasher_build_hasher_call(reg) {
            return Ok(false);
        }
        let Some(recv_ty) = first_arg_ty else {
            return Ok(false);
        };
        if !tyref_is_build_hasher_default(recv_ty, self.llbc) {
            return Ok(false);
        }
        let resolved_dest = tyref_resolve_assoc(dest_ty, self.llbc);
        let dest_ty = resolved_dest.as_ref().unwrap_or(dest_ty);
        let bb_id = self.emit_bb(mir_bb);
        if let Some(value) = self.emit_default_of_ty(bb_id, dest_ty) {
            self.local_var[dest_local] = Some(LocalValue::One(value));
            let target_bb = self.block_id[target];
            let link_args = self.edge_args(mir_bb, target)?;
            self.graph.set_goto(bb_id, target_bb, link_args);
            return Ok(true);
        }
        let Some((fn_id, segments)) = self.default_impl_target(dest_ty) else {
            return Ok(false);
        };
        let res = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        let result_ty = self.value_type_of(dest_ty);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(res.clone()),
            kind: OpKind::Call {
                target: CallTarget::function_path(segments).with_fun_decl_id(fn_id),
                args: Vec::new(),
                result_ty,
            },
        });
        self.local_var[dest_local] = Some(LocalValue::One(res));
        let target_bb = self.block_id[target];
        let link_args = self.edge_args(mir_bb, target)?;
        self.graph.set_goto(bb_id, target_bb, link_args);
        Ok(true)
    }

    /// `Hash::hash` with an IntegerRepr hasher: specialize `H` to that
    /// hasher ADT so the callee types `&mut H` as Int and returns the
    /// hasher word (`rint.py` `ll_hash_int`).
    fn integer_repr_hash_hash_spec_segments(
        &self,
        reg: &RegularCall,
        first_arg_ty: Option<&TyRef>,
        hasher_ty: &TyRef,
    ) -> Option<Vec<String>> {
        let fn_id = match &reg.kind {
            CallKind::Fun(FunId::Regular { id }) => *id,
            CallKind::Trait(v) => referent_hash_method(v, self.llbc)
                .or_else(|| {
                    crate::front::clause_spec::trait_impl_method(v, Some(&reg.generics), self.llbc)
                        .map(|(id, _)| id)
                })
                .or_else(|| {
                    trait_method_on_known_receiver(first_arg_ty, v, self.llbc).map(|(id, _, _)| id)
                })?,
            _ => return None,
        };
        let fd = self.llbc.fn_by_id(fn_id)?;
        if !crate::front::clause_spec::decl_has_unstructured_body(fd) {
            return None;
        }
        // `fn hash<H: Hasher>(...)`: bind `H` to the hasher ADT the
        // call already resolved (`tyref_adt_id_after_assoc`). Call
        // generics may list `Self` first; the FunDecl's type argument
        // is the hasher.
        let hasher_ty_arg = integer_repr_hasher_type_arg(hasher_ty, self.llbc)?;
        let generics = serde_json::json!({
            "regions": [],
            "types": [hasher_ty_arg],
            "const_generics": [],
            "trait_refs": [],
        });
        if let Some(specialized) = self.enqueue_spec(
            fd,
            &generics,
            crate::front::repr_binding::BindingKey::all_one(),
        ) {
            return Some(specialized);
        }
        if !crate::front::clause_spec::decl_is_generic(fd) {
            return Some(spec_segments(
                self.llbc,
                fd,
                &registered_leaf(self.llbc, fd),
            ));
        }
        None
    }

    /// Hasher word a unit-return unique `&mut` IntegerRepr argument
    /// returns (`rint.py` `IntegerRepr`). The in-out local is that
    /// argument, not the last formal (`write_i64` last is the value).
    pub(in crate::front::mir) fn integer_repr_hash_hash_return_word(&self) -> Option<Variable> {
        let local = self.current_mut_integer_newtype_inout_local()?;
        match self.local_var.get(local)?.as_ref()? {
            LocalValue::One(v)
            | LocalValue::Impossible(v)
            | LocalValue::FieldInterior(v, _)
            | LocalValue::ScalarAddress(v, _) => Some(v.clone()),
            _ => None,
        }
    }

    fn hasher_method_target(
        &self,
        hasher_ty: &TyRef,
        method_leaf: &str,
    ) -> Option<(u64, Vec<String>)> {
        let adt_id = tyref_adt_id_after_assoc(hasher_ty, self.llbc)?;
        for path in ["core::hash::Hasher", "std::hash::Hasher"] {
            let Some(trait_id) = unique_trait_decl_id(self.llbc, path) else {
                continue;
            };
            let Some(impl_id) = unique_trait_impl_for_adt(self.llbc, trait_id, adt_id) else {
                continue;
            };
            let Some(method_idx) =
                (0..64u64).find(|&i| self.llbc.trait_method_name(trait_id, i) == Some(method_leaf))
            else {
                continue;
            };
            if let Some(target) = impl_method_call_segments(self.llbc, impl_id, method_idx) {
                return Some(target);
            }
        }
        None
    }

    fn default_impl_target(&self, dest_ty: &TyRef) -> Option<(u64, Vec<String>)> {
        let adt_id = tyref_adt_id_after_assoc(dest_ty, self.llbc)?;
        let trait_id = unique_trait_decl_id(self.llbc, "core::default::Default")
            .or_else(|| unique_trait_decl_id(self.llbc, "std::default::Default"))?;
        let impl_id = unique_trait_impl_for_adt(self.llbc, trait_id, adt_id)?;
        let method_idx =
            (0..16u64).find(|&i| self.llbc.trait_method_name(trait_id, i) == Some("default"))?;
        impl_method_call_segments(self.llbc, impl_id, method_idx)
    }

    /// `CallKind::Trait` naming `core::ops::function::FnOnce::call_once` /
    /// `Fn::call` / `FnMut::call_mut`. The generated shim for a function item.
    pub(in crate::front::mir) fn is_fn_family_call_once(&self, reg: &RegularCall) -> bool {
        regular_call_is_fn_family(reg, self.llbc)
    }

    /// rustc's `FnOnce`/`Fn`/`FnMut` shim for a function item unpacks
    /// `Args` and tail-calls the `FnDef`. Rewrite that trait call into
    /// the ordinary `Fun` call so argument conversion runs on the named
    /// function's own inputs. A closure ADT, an arity mismatch, a const
    /// non-unit tuple, or unreadable generics declines and the trait
    /// call stays as it is. Calling a function object is typed as a direct
    /// call of the function's graph, with the arguments rearranged against
    /// that graph's own signature — `rpbc.py` `FunctionReprBase.call`
    /// (reached from `rtype_simple_call` / `rtype_call_args`) passing
    /// the hop through `callparse.py` `callparse` and `getrresult`.
    pub(in crate::front::mir) fn fn_item_call_once_direct_call(
        &self,
        call: &CallPayload,
    ) -> Option<CallPayload> {
        let CallFunc::Regular(reg) = &call.func else {
            return None;
        };
        if !self.is_fn_family_call_once(reg) {
            return None;
        }
        if call.args.len() != 2 {
            return None;
        }
        let fn_item = operand_fn_item_call(self.llbc, call.args.first())?;
        let CallKind::Fun(FunId::Regular { id }) = &fn_item.kind else {
            return None;
        };
        let fd = self.llbc.fn_by_id(*id)?;
        if fn_item.generics.as_object().is_none() {
            return None;
        }
        let n = fd.signature.inputs.len();
        let args = if n == 0 {
            let unit = match &call.args[1] {
                Operand::Copy(p) | Operand::Move(p) => is_unit_type(&p.ty, self.llbc),
                Operand::Const(_) => const_operand_tyref(&call.args[1], self.llbc)
                    .is_some_and(|ty| is_unit_type(&ty, self.llbc)),
            };
            if !unit {
                return None;
            }
            Vec::new()
        } else {
            let (is_move, place) = match &call.args[1] {
                Operand::Copy(p) => (false, p),
                Operand::Move(p) => (true, p),
                Operand::Const(_) => return None,
            };
            if tyref_tuple_arity(&place.ty, self.llbc) != n {
                return None;
            }
            let mut args = Vec::with_capacity(n);
            for i in 0..n {
                let ty = tyref_tuple_element(&place.ty, i, self.llbc)?;
                // Extracted LLBC spells a variant-less tuple field as
                // `"Field":[null, idx]` (`build/llbc/majit-rlib.ullbc`).
                let field = Place {
                    kind: PlaceKind::Projection(
                        Box::new(place.clone()),
                        ProjectionElem::Tagged(
                            serde_json::json!({
                                "Field": [serde_json::Value::Null, i]
                            })
                            .into(),
                        ),
                    ),
                    ty,
                };
                args.push(if is_move {
                    Operand::Move(field)
                } else {
                    Operand::Copy(field)
                });
            }
            args
        };
        Some(CallPayload {
            func: CallFunc::Regular(fn_item),
            args,
            dest: call.dest.clone(),
        })
    }

    /// `FnOnce`/`Fn`/`FnMut` of a stored fn-pointer: unpack `Args` and
    /// emit the Dynamic call the pointer's own graph would see.
    pub(in crate::front::mir) fn fn_ptr_call_once_direct_call(
        &self,
        call: &CallPayload,
    ) -> Option<CallPayload> {
        let CallFunc::Regular(reg) = &call.func else {
            return None;
        };
        if !self.is_fn_family_call_once(reg) {
            return None;
        }
        if call.args.len() != 2 {
            return None;
        }
        let f = call.args.first()?;
        if !operand_ty_is_fnptr(f, self.llbc) {
            return None;
        }
        let n = fnptr_operand_arity(f, self.llbc)?;
        let args = if n == 0 {
            let unit = match &call.args[1] {
                Operand::Copy(p) | Operand::Move(p) => is_unit_type(&p.ty, self.llbc),
                Operand::Const(_) => const_operand_tyref(&call.args[1], self.llbc)
                    .is_some_and(|ty| is_unit_type(&ty, self.llbc)),
            };
            if !unit {
                return None;
            }
            Vec::new()
        } else {
            let (is_move, place) = match &call.args[1] {
                Operand::Copy(p) => (false, p),
                Operand::Move(p) => (true, p),
                Operand::Const(_) => return None,
            };
            if tyref_tuple_arity(&place.ty, self.llbc) != n {
                return None;
            }
            let mut args = Vec::with_capacity(n);
            for i in 0..n {
                let ty = tyref_tuple_element(&place.ty, i, self.llbc)?;
                let field = Place {
                    kind: PlaceKind::Projection(
                        Box::new(place.clone()),
                        ProjectionElem::Tagged(
                            serde_json::json!({
                                "Field": [serde_json::Value::Null, i]
                            })
                            .into(),
                        ),
                    ),
                    ty,
                };
                args.push(if is_move {
                    Operand::Move(field)
                } else {
                    Operand::Copy(field)
                });
            }
            args
        };
        Some(CallPayload {
            func: CallFunc::Dynamic(f.clone(), serde_json::json!({"regions": []})),
            args,
            dest: call.dest.clone(),
        })
    }

    /// FnOnce/Fn/FnMut of a closure ADT is a direct call of the
    /// closure body graph. `FunctionReprBase.call` of that PBC names the
    /// body; the trait method is rustc's calling convention, not a
    /// second graph. Arguments stay the env and Args tuple the
    /// FnOnce call already holds when that matches the body's
    /// formals (`inline.py` `BaseInliner` copies the body's own
    /// operations later).
    pub(in crate::front::mir) fn closure_call_once_direct_call(
        &self,
        call: &CallPayload,
    ) -> Option<CallPayload> {
        let CallFunc::Regular(reg) = &call.func else {
            return None;
        };
        if !self.is_fn_family_call_once(reg) {
            return None;
        }
        let env = call.args.first()?;
        let td = closure_env_of_operand(env, self.llbc)?;
        let TypeDeclSrc::Closure(info) = &td.src else {
            return None;
        };
        let body_id = info.closure_body_id?;
        if let CallFunc::Regular(reg) = &call.func
            && let CallKind::Fun(FunId::Regular { id }) = &reg.kind
            && *id == body_id
        {
            return None;
        }
        let fd = self.llbc.fn_by_id(body_id)?;
        if !fd.has_unstructured_body() {
            return None;
        }
        let n = fd.signature.inputs.len();
        let args = if n == call.args.len() {
            call.args.clone()
        } else if n == 1 {
            vec![env.clone()]
        } else if call.args.len() == 2 && n > 1 {
            let (is_move, place) = match call.args.get(1)? {
                Operand::Copy(p) => (false, p),
                Operand::Move(p) => (true, p),
                Operand::Const(_) => return None,
            };
            let unpacked = n - 1;
            if tyref_tuple_arity(&place.ty, self.llbc) != unpacked {
                return None;
            }
            let mut args = Vec::with_capacity(n);
            args.push(env.clone());
            for i in 0..unpacked {
                let ty = tyref_tuple_element(&place.ty, i, self.llbc)?;
                let field = Place {
                    kind: PlaceKind::Projection(
                        Box::new(place.clone()),
                        ProjectionElem::Tagged(
                            serde_json::json!({ "Field": [serde_json::Value::Null, i] }).into(),
                        ),
                    ),
                    ty,
                };
                args.push(if is_move {
                    Operand::Move(field)
                } else {
                    Operand::Copy(field)
                });
            }
            args
        } else {
            return None;
        };
        // The body FunDecl is written in the env's binder, so the env's
        // arguments are the body's (`FunctionDesc.cachedgraph` key). Two
        // instantiations of the enclosing function have two env classes
        // and need two graphs.
        let generics = tyref_adt_map(operand_tyref(env)?, self.llbc)?
            .get("generics")
            .cloned()
            .unwrap_or_else(|| {
                serde_json::json!({
                    "regions": [], "types": [], "const_generics": [], "trait_refs": []
                })
            });
        Some(CallPayload {
            func: CallFunc::Regular(RegularCall {
                kind: CallKind::Fun(FunId::Regular { id: body_id }),
                generics: generics.into(),
            }),
            args,
            dest: call.dest.clone(),
        })
    }

    /// `[u8]::as_chunks::<N>()` is `(chunks, rest)`: `chunks` is
    /// `&[[u8; N]]` of `len / N` arrays, `rest` is the leftover `&[u8]`.
    /// The helper is Opaque; residualizing it leaves an unregistered
    /// FunctionPath in `Hasher::write`.
    pub(in crate::front::mir) fn try_lower_as_chunks(
        &mut self,
        mir_bb: usize,
        call: &CallPayload,
        dest_local: usize,
        target: usize,
    ) -> Result<bool, LowerError> {
        let CallFunc::Regular(reg) = &call.func else {
            return Ok(false);
        };
        let Some(path) = regular_call_name_path(reg, self.llbc) else {
            return Ok(false);
        };
        if core_slice_inherent_leaf(&path) != Some("as_chunks") {
            return Ok(false);
        }
        if call.args.len() != 1 {
            return Ok(false);
        }
        let Some(n) = n_from_const_generics(&reg.generics, self.llbc) else {
            return Ok(false);
        };
        if n == 0 {
            return Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: as_chunks of zero-sized chunks"
            )));
        }
        if tyref_tuple_arity(&call.dest.ty, self.llbc) != 2 {
            return Ok(false);
        }
        let Some((ptr, len)) = self.pair_or_window_operand(mir_bb, &call.args[0])? else {
            return Ok(false);
        };
        let ptr = self.ensure_window_ccharp(mir_bb, ptr);
        let n_word = self.emit_const_uint(mir_bb, n);
        let chunks_len = self.emit_uint_binop(mir_bb, "floordiv", len.clone(), n_word.clone());
        let rest_len = self.emit_uint_binop(mir_bb, "mod", len, n_word.clone());
        let rest_off = self.emit_uint_binop(mir_bb, "mul", chunks_len.clone(), n_word);
        let rest_ptr = self.window_ptr_add(mir_bb, ptr.clone(), rest_off);
        // `TupleRepr` of a `&[u8]` item is the address as `r_uint`
        // (`rtuple.py`). `direct_ptradd` leaves a `SomePtr`; setattr of
        // that pointer onto the interned integer field is Ptr ∪ Integer.
        let rest_ptr = if tyref_tuple_element(&call.dest.ty, 1, self.llbc)
            .as_ref()
            .is_some_and(|ty| tyref_is_u8_window(ty, self.llbc))
        {
            let bb_id = self.emit_bb(mir_bb);
            let (retype, word) = push_ptr_to_unsigned_cast(&mut self.graph, bb_id, rest_ptr);
            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: Some(word.clone()),
                kind: retype,
            });
            word
        } else {
            rest_ptr
        };
        let tuple_kind = serde_json::json!({ "Tuple": serde_json::Value::Null });
        let shape = self.aggregate_shape(&tuple_kind, &call.dest.ty, 2)?;
        let AggregateShape::Ctor(mut ctor) = shape else {
            return Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: as_chunks dest is not a tuple"
            )));
        };
        // Each slice is a nested `(ptr, len)` 2-tuple. A window field
        // on the parent would store FatData/FatLen, which the adapter
        // cannot rebuild as `newtuple`.
        for field in &mut ctor.fields {
            field.window = false;
            field.dyn_fat = false;
            field.pair_slice = false;
        }
        let bb_id = self.emit_bb(mir_bb);
        let tuple = emit_aggregate_ctor_with_pairs(
            &mut self.graph,
            bb_id,
            &ctor,
            &[ptr, rest_ptr],
            &[Some(chunks_len), Some(rest_len)],
            tuple_carries_nested_byte_pairs(&call.dest.ty, self.llbc),
        )?;
        self.local_var[dest_local] = Some(LocalValue::One(tuple));
        // Owner of the ctor just emitted: later `.0` / `.1` reads are
        // `FieldRead __pos_N` of this class, including in the successor
        // block of the `as_chunks` Call.
        self.positional_aggregate_locals
            .insert(dest_local, ctor.result_owner.clone());
        let target_bb = self.block_id[target];
        let link_args = self.edge_args(mir_bb, target)?;
        self.graph.set_goto(bb_id, target_bb, link_args);
        Ok(true)
    }

    /// `[T]::align_to::<u8>()` is `(prefix, bytes, suffix)`: `bytes` is
    /// `rffi.cast` of the item pointer with a length of `len * sizeof(T)`.
    /// Every address is aligned for `u8` and every item is a whole number
    /// of bytes, so `prefix` and `suffix` are empty: one at the first item,
    /// the other after the last. The helper is Opaque. A zero-sized item
    /// keeps the call: its slice is all `prefix`. So does a `&[u8]`: that
    /// window has a GC owner, and the tuple has no field for it.
    pub(in crate::front::mir) fn try_lower_align_to_bytes(
        &mut self,
        mir_bb: usize,
        call: &CallPayload,
        dest_local: usize,
        target: usize,
    ) -> Result<bool, LowerError> {
        let CallFunc::Regular(reg) = &call.func else {
            return Ok(false);
        };
        let Some(path) = regular_call_name_path(reg, self.llbc) else {
            return Ok(false);
        };
        if core_slice_inherent_leaf(&path) != Some("align_to")
            || call.args.len() != 1
            || tyref_tuple_arity(&call.dest.ty, self.llbc) != 3
            || !tyref_tuple_element(&call.dest.ty, 1, self.llbc)
                .is_some_and(|ty| tyref_is_u8_window(&ty, self.llbc))
        {
            return Ok(false);
        }
        let Some(item_bytes) = operand_tyref(&call.args[0])
            .filter(|ty| tyref_is_f1_shared_fat_slice(ty, self.llbc))
            .and_then(|ty| tyref_f1_shared_slice_item_bytes(ty, self.llbc))
            .filter(|bytes| *bytes > 0)
        else {
            return Ok(false);
        };
        let Some((ptr, len)) = self.pair_or_window_operand(mir_bb, &call.args[0])? else {
            return Ok(false);
        };
        let tuple_kind = serde_json::json!({ "Tuple": serde_json::Value::Null });
        let AggregateShape::Ctor(ctor) = self.aggregate_shape(&tuple_kind, &call.dest.ty, 3)?
        else {
            return Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: align_to dest is not a tuple"
            )));
        };
        let item_size = self.emit_const_uint(mir_bb, item_bytes as u64);
        let byte_len = self.emit_uint_binop(mir_bb, "mul", len.clone(), item_size);
        let bytes = self.ensure_window_ccharp(mir_bb, ptr.clone());
        let end = self.f1_data_word_add(mir_bb, ptr.clone(), len, item_bytes);
        let empty = self.emit_const_uint(mir_bb, 0);
        let bb_id = self.emit_bb(mir_bb);
        let tuple = emit_aggregate_ctor_with_pairs(
            &mut self.graph,
            bb_id,
            &ctor,
            &[ptr, bytes, end],
            &[Some(empty.clone()), Some(byte_len), Some(empty)],
            false,
        )?;
        self.local_var[dest_local] = Some(LocalValue::One(tuple));
        self.positional_aggregate_locals
            .insert(dest_local, ctor.result_owner.clone());
        let target_bb = self.block_id[target];
        let link_args = self.edge_args(mir_bb, target)?;
        self.graph.set_goto(bb_id, target_bb, link_args);
        Ok(true)
    }

    /// `it.enumerate()` of a slice iterator is the same `{index, items}`
    /// words. The adapter has no body; residualizing it leaves an
    /// unregistered FunctionPath in front of `fold`.
    pub(in crate::front::mir) fn try_lower_slice_iter_enumerate_alias(
        &mut self,
        mir_bb: usize,
        call: &CallPayload,
        dest_local: usize,
        target: usize,
    ) -> Result<bool, LowerError> {
        let CallFunc::Regular(reg) = &call.func else {
            return Ok(false);
        };
        let leaf = if let CallKind::Trait(v) = &reg.kind {
            trait_payload_path_and_method(v, self.llbc).map(|(_, method)| method)
        } else {
            regular_call_name_path(reg, self.llbc)
                .and_then(|p| p.rsplit("::").next().map(str::to_string))
        };
        if leaf.as_deref() != Some("enumerate") {
            return Ok(false);
        }
        if call.args.len() != 1 {
            return Ok(false);
        }
        let Some(recv) = operand_deref_or_local(call.args.first()) else {
            return Ok(false);
        };
        let Some((index, items)) = self.slice_iter_words_of_local(recv) else {
            return Ok(false);
        };
        if self.len_shadow.get(dest_local).copied().flatten().is_some() {
            self.bind_slice_iter(dest_local, index, items, self.pair_start_of_local(recv));
        } else {
            self.local_var[dest_local] = Some(LocalValue::SliceIter { index, items });
        }
        let bb_id = self.emit_bb(mir_bb);
        let target_bb = self.block_id[target];
        let link_args = self.edge_args(mir_bb, target)?;
        self.graph.set_goto(bb_id, target_bb, link_args);
        Ok(true)
    }

    /// Length word of the pair window whose data pointer is `items`.
    fn pair_len_of_items(&self, items: &Variable) -> Option<Variable> {
        for slot in &self.local_var {
            if let Some(LocalValue::Pair(ptr, len, _, _)) = slot.as_ref()
                && ptr == items
            {
                return Some(len.clone());
            }
        }
        None
    }

    /// `it.fold(init, f)` of a slice iterator is a counted loop over the
    /// window: `f(acc, (i, byte))` for `i` in `0..len`. The adapter
    /// `fold` is Opaque. The closure pattern `(i, &byte)` uses the
    /// loaded window byte as item.1; the address would leave
    /// `byte as u64` as an `lshift` of a pointer.
    pub(in crate::front::mir) fn try_lower_iterator_fold(
        &mut self,
        mir_bb: usize,
        call: &CallPayload,
        dest_local: usize,
        target: usize,
    ) -> Result<bool, LowerError> {
        let CallFunc::Regular(reg) = &call.func else {
            return Ok(false);
        };
        let leaf = if let CallKind::Trait(v) = &reg.kind {
            trait_payload_path_and_method(v, self.llbc).map(|(_, method)| method)
        } else {
            regular_call_name_path(reg, self.llbc)
                .and_then(|p| p.rsplit("::").next().map(str::to_string))
        };
        if leaf.as_deref() != Some("fold") {
            return Ok(false);
        }
        if call.args.len() != 3 {
            return Ok(false);
        }
        let Some(recv) = operand_deref_or_local(call.args.first()) else {
            return Ok(false);
        };
        let Some((_, items)) = self.slice_iter_words_of_local(recv) else {
            return Ok(false);
        };
        // The source window pair is often dead at this block; the
        // iterator carries the window length in `start_shadow`.
        let Some(len) = self
            .u8_window_iter_len_of_local(recv)
            .or_else(|| self.pair_len_of_items(&items))
        else {
            return Ok(false);
        };
        let Some(env_td) = closure_env_of_operand(&call.args[2], self.llbc) else {
            return Ok(false);
        };
        let Some(call_fn_id) = closure_call_fn_id(env_td, self.llbc) else {
            return Ok(false);
        };
        let Some(call_fd) = self.llbc.fn_by_id(call_fn_id) else {
            return Ok(false);
        };
        let Some(args_ty) = call_fd.signature.inputs.get(1).map(clone_tyref) else {
            return Ok(false);
        };
        let Some(acc_ty) = tyref_tuple_element(&args_ty, 0, self.llbc) else {
            return Ok(false);
        };
        let Some(item_ty) = tyref_tuple_element(&args_ty, 1, self.llbc) else {
            return Ok(false);
        };
        let Some(idx_ty) = tyref_tuple_element(&item_ty, 0, self.llbc) else {
            return Ok(false);
        };
        let Some(byte_ref_ty) = tyref_tuple_element(&item_ty, 1, self.llbc) else {
            return Ok(false);
        };
        let acc = self.resolve_operand(mir_bb, call.args[1].clone())?;
        let env = self.resolve_operand(mir_bb, call.args[2].clone())?;
        let ptr = self.ensure_window_ccharp(mir_bb, items);
        let i = self.emit_const_uint(mir_bb, 0);
        let call_target = self.assoc_fn_call_target(call_fd);
        let result_ty = self.value_type_of(&call.dest.ty);
        let placeholder = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.local_var[dest_local] = Some(LocalValue::One(placeholder.clone()));
        let target_bb = self.block_id[target];
        let link_args = self.edge_args(mir_bb, target)?;
        let mut header_sources = vec![
            acc.clone(),
            i.clone(),
            ptr.clone(),
            len.clone(),
            env.clone(),
        ];
        for v in &link_args {
            if *v != placeholder && !header_sources.contains(v) {
                header_sources.push(v.clone());
            }
        }
        let head = self.emit_bb(mir_bb);
        let (header, header_inputs) = self.graph.create_block_with_arg_vars(header_sources.len());
        for (src, dst) in header_sources.iter().zip(header_inputs.iter()) {
            copy_concretetype(src, dst);
        }
        self.graph.set_goto(head, header, header_sources.clone());
        let acc_h = header_inputs[0].clone();
        let i_h = header_inputs[1].clone();
        let len_h = header_inputs[3].clone();
        self.emit_block.set(mir_bb, header);
        let cond = self.emit_uint_binop(mir_bb, "lt", i_h.clone(), len_h.clone());
        let (body, body_inputs) = self.graph.create_block_with_arg_vars(header_inputs.len());
        for (src, dst) in header_inputs.iter().zip(body_inputs.iter()) {
            copy_concretetype(src, dst);
        }
        let done_sources: Vec<Variable> = link_args
            .iter()
            .map(|v| {
                if *v == placeholder {
                    acc_h.clone()
                } else {
                    let idx = header_sources
                        .iter()
                        .position(|s| s == v)
                        .expect("fold continuation value is a header source");
                    header_inputs[idx].clone()
                }
            })
            .collect();
        let (done, done_inputs) = self.graph.create_block_with_arg_vars(link_args.len());
        for (src, dst) in done_sources.iter().zip(done_inputs.iter()) {
            copy_concretetype(src, dst);
        }
        self.graph.set_branch(
            header,
            cond,
            body,
            header_inputs.clone(),
            done,
            done_sources,
        );
        self.emit_block.set(mir_bb, body);
        let acc_b = body_inputs[0].clone();
        let i_b = body_inputs[1].clone();
        let ptr_b = body_inputs[2].clone();
        let env_b = body_inputs[4].clone();
        let loaded = self.emit_window_raw_load(mir_bb, ptr_b, i_b.clone());
        let stored_ty = self
            .tyref_peel_ref_to_pointee(&byte_ref_ty)
            .unwrap_or(byte_ref_ty);
        let tuple_kind = serde_json::json!({ "Tuple": serde_json::Value::Null });
        let item_shape = self.aggregate_shape(&tuple_kind, &item_ty, 2)?;
        let AggregateShape::Ctor(mut item_ctor) = item_shape else {
            return Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: fold item is not a tuple"
            )));
        };
        let item_owner = format!(
            "Tuple{}",
            tyref_closure_args_tuple_suffix(&item_ty, self.llbc)
        );
        item_ctor.target = CallTarget::synthetic_transparent_ctor(&item_owner);
        item_ctor.result_owner = item_owner;
        let body_bb = self.emit_bb(mir_bb);
        let item_tuple = self.emit_tuple_ctor_with_typed_fields(
            body_bb,
            &item_ctor,
            &[i_b.clone(), loaded],
            &[idx_ty, stored_ty],
        );
        let args_shape = self.aggregate_shape(&tuple_kind, &args_ty, 2)?;
        let AggregateShape::Ctor(mut args_ctor) = args_shape else {
            return Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: fold Args is not a tuple"
            )));
        };
        let args_owner = format!(
            "Tuple{}",
            tyref_closure_args_tuple_suffix(&args_ty, self.llbc)
        );
        args_ctor.target = CallTarget::synthetic_transparent_ctor(&args_owner);
        args_ctor.result_owner = args_owner;
        let args_tuple = self.emit_tuple_ctor_with_typed_fields(
            body_bb,
            &args_ctor,
            &[acc_b, item_tuple],
            &[acc_ty, item_ty],
        );
        let env_borrow = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph
            .block_mut(body_bb)
            .operations
            .push(SpaceOperation {
                result: Some(env_borrow.clone()),
                kind: OpKind::UnaryOp {
                    op: "same_as".to_string(),
                    operand: env_b,
                    result_ty: ValueType::Ref(None),
                },
            });
        let acc_next = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph
            .block_mut(body_bb)
            .operations
            .push(SpaceOperation {
                result: Some(acc_next.clone()),
                kind: OpKind::Call {
                    target: call_target,
                    args: crate::model::call_args(vec![env_borrow, args_tuple]),
                    result_ty: result_ty.clone(),
                },
            });
        let one = self.emit_const_uint(mir_bb, 1);
        let i_next = self.emit_uint_binop(mir_bb, "add", i_b, one);
        let mut back_args = body_inputs.clone();
        back_args[0] = acc_next;
        back_args[1] = i_next;
        self.graph.set_goto(body_bb, header, back_args);
        let mut remap: std::collections::HashMap<u64, Variable> = std::collections::HashMap::new();
        for (src, dst) in link_args.iter().zip(done_inputs.iter()) {
            remap.insert(src.id(), dst.clone());
        }
        for value in self.local_var.iter_mut().flatten() {
            value.remap_words(&remap);
        }
        self.remap_forwarded_provenance(&remap);
        self.emit_block.set(mir_bb, done);
        let join_args = self.edge_args(mir_bb, target)?;
        self.graph.set_goto(done, target_bb, join_args);
        Ok(true)
    }

    /// `core::array::from_fn::<T, N, F>(f)` is `[f(0), …, f(N-1)]`. Each
    /// element is the same Call of `F`'s `call_mut` (or the `Fn`/`FnMut`
    /// closure body) a direct `f(i)` would emit, then the Array aggregate
    /// a literal `[v0, …, vN-1]` builds. `from_fn` owns `f` and drops it
    /// on return; a plan exists only for a closure type that is trivially
    /// dropless (the predicate a [`TermKind::Drop`] of such a local uses
    /// to emit nothing), so that drop emits nothing. `N` calls stay in
    /// this block: a recursive `lower_call` would close it.
    pub(in crate::front::mir) fn try_lower_array_from_fn(
        &mut self,
        mir_bb: usize,
        call: &CallPayload,
        dest_local: usize,
        target: usize,
    ) -> Result<bool, LowerError> {
        let Some(plan) = array_from_fn_plan(call, self.llbc) else {
            return Ok(false);
        };
        if tyref_gc_mut_ref_cell_root(
            &plan.idx_ty,
            self.llbc,
            self.tombstoned_leaves,
            self.gc_struct_ids,
            &self.raw_alloc_flavor_structs,
            self.struct_fields,
        )
        .is_some()
        {
            return Ok(false);
        }
        let n = usize::try_from(plan.n).map_err(|_| {
            LowerError::Unsupported(format!(
                "bb{mir_bb}: array::from_fn length does not fit usize"
            ))
        })?;
        let Some(arg) = call.args.first() else {
            return Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: array::from_fn without a closure argument"
            )));
        };
        let f = self.resolve_operand(mir_bb, arg.clone())?;
        let call_fd = self.llbc.fn_by_id(plan.call_fn_id).ok_or_else(|| {
            LowerError::Unsupported(format!(
                "bb{mir_bb}: array::from_fn closure body disappeared"
            ))
        })?;
        let call_target = self.assoc_fn_call_target(call_fd);
        let elem_result_ty = self.value_type_of(&plan.elem_ty);
        let idx_unsigned = matches!(
            self.value_type_of(&plan.idx_ty),
            ValueType::Unsigned | ValueType::UInt128
        );
        let bb_id = self.emit_bb(mir_bb);
        let tuple_kind = serde_json::json!({ "Tuple": serde_json::Value::Null });
        let array_kind = serde_json::json!({ "Array": serde_json::Value::Null });
        let mut elems = Vec::with_capacity(n);
        for i in 0..n {
            let idx = self
                .graph
                .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: Some(idx.clone()),
                kind: if idx_unsigned {
                    OpKind::ConstUInt(i as u64)
                } else {
                    OpKind::ConstInt(i as i64)
                },
            });
            let tuple_shape = self.aggregate_shape(&tuple_kind, &plan.args_ty, 1)?;
            let AggregateShape::Ctor(mut tuple_ctor) = tuple_shape else {
                return Err(LowerError::Unsupported(format!(
                    "bb{mir_bb}: array::from_fn args tuple is not an aggregate"
                )));
            };
            let owner = format!(
                "Tuple{}",
                tyref_closure_args_tuple_suffix(&plan.args_ty, self.llbc)
            );
            tuple_ctor.target = CallTarget::synthetic_transparent_ctor(&owner);
            tuple_ctor.result_owner = owner;
            let args_tuple = self.emit_tuple_ctor_with_typed_fields(
                bb_id,
                &tuple_ctor,
                &[idx],
                std::slice::from_ref(&plan.idx_ty),
            );
            let elem = self
                .graph
                .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: Some(elem.clone()),
                kind: OpKind::Call {
                    target: call_target.clone(),
                    args: crate::model::call_args(vec![f.clone(), args_tuple]),
                    result_ty: elem_result_ty.clone(),
                },
            });
            elems.push(elem);
        }
        let array_shape = self.aggregate_shape(&array_kind, &call.dest.ty, n)?;
        let array = match array_shape {
            AggregateShape::Ctor(ctor) => {
                let elem_tys = vec![clone_tyref(&plan.elem_ty); n];
                self.emit_tuple_ctor_with_typed_fields(bb_id, &ctor, &elems, &elem_tys)
            }
            AggregateShape::Void => self.emit_unit(bb_id),
            _ => {
                return Err(LowerError::Unsupported(format!(
                    "bb{mir_bb}: array::from_fn dest is not an array aggregate"
                )));
            }
        };
        self.local_var[dest_local] = Some(LocalValue::One(array));
        let target_bb = self.block_id[target];
        let link_args = self.edge_args(mir_bb, target)?;
        self.graph.set_goto(bb_id, target_bb, link_args);
        Ok(true)
    }

    /// True when [`Self::emit_default_of_ty`] can build `ty` without a
    /// residual `Default` call. Checked before any op is pushed so a
    /// later unknown element does not leave a half-built tuple in the
    /// block.
    pub(in crate::front::mir) fn can_emit_default_of_ty(&self, ty: &TyRef) -> bool {
        if tyref_is_tuple(ty, self.llbc) {
            let mut idx = 0;
            loop {
                let Some(elem_ty) = tyref_tuple_element(ty, idx, self.llbc) else {
                    return idx > 0;
                };
                if !self.can_emit_default_of_ty(&elem_ty) {
                    return false;
                }
                idx += 1;
            }
        }
        // A primitive scalar's default is zero. A thin pointer is not
        // accepted: `Box<T>::default` allocates a `T::default()`, not null.
        // A rust-heap `String` is `{cap, ptr, len}` at the Rust layout
        // and empty rstr `STR` in the lifted model.
        tyref_default_is_unit(ty, self.llbc)
            || tyref_is_primitive_scalar(ty, self.llbc)
            || tyref_is_vec_value(ty, self.llbc)
            || tyref_is_string_value(ty, self.llbc)
            || tyref_is_rust_heap_string(ty, self.llbc)
    }

    /// Default of `ty`: primitive scalar zero, unit / std void ZST
    /// (`PhantomData`, `BuildHasherDefault`), empty `Vec`
    /// (`vec::Vec::new` → `newlist` / `ll_newemptylist`), empty rstr
    /// `STR` (`Wtf8` / `Wtf8Buf` / `str`), or `TupleRepr.newtuple` of
    /// those.
    pub(in crate::front::mir) fn emit_default_of_ty(
        &mut self,
        bb_id: BlockId,
        ty: &TyRef,
    ) -> Option<Variable> {
        if tyref_is_tuple(ty, self.llbc) {
            return self.emit_tuple_of_element_defaults(bb_id, ty);
        }
        if tyref_default_is_unit(ty, self.llbc) {
            return Some(self.emit_unit(bb_id));
        }
        if tyref_is_primitive_scalar(ty, self.llbc) {
            return self.emit_zero_constant_of_ty(bb_id, ty);
        }
        if tyref_is_vec_value(ty, self.llbc) {
            return Some(self.emit_vec_new(bb_id, ty));
        }
        if tyref_is_string_value(ty, self.llbc) || tyref_is_rust_heap_string(ty, self.llbc) {
            return Some(emit_str_const(&mut self.graph, bb_id, ""));
        }
        None
    }

    pub(in crate::front::mir) fn emit_tuple_of_element_defaults(
        &mut self,
        bb_id: BlockId,
        ty: &TyRef,
    ) -> Option<Variable> {
        let mut args = Vec::new();
        let mut elem_tys = Vec::new();
        let mut idx = 0;
        loop {
            let Some(elem_ty) = tyref_tuple_element(ty, idx, self.llbc) else {
                break;
            };
            args.push(self.emit_default_of_ty(bb_id, &elem_ty)?);
            elem_tys.push(elem_ty);
            idx += 1;
        }
        if args.is_empty() {
            return None;
        }
        // `TupleRepr.newtuple`: malloc of the tuple GcStruct plus one
        // setfield per item. The frontend spelling is the same
        // SyntheticTransparentCtor + FieldWrite chain a Charon tuple
        // Aggregate already uses. Raw `OpKind::NewTuple` is the
        // high-level `space.newtuple` op; when a graph still drops to
        // the legacy walker it reaches the assembler as
        // `newtuple/<kinds>>r`, and the production blackhole only
        // wires `newtuple/rr>r`.
        let kind = serde_json::json!({ "Tuple": serde_json::Value::Null });
        let shape = self.aggregate_shape(&kind, ty, args.len()).ok()?;
        let AggregateShape::Ctor(ctor) = shape else {
            return None;
        };
        Some(self.emit_tuple_ctor_with_typed_fields(bb_id, &ctor, &args, &elem_tys))
    }

    /// `emit_aggregate_ctor` plus per-item `FieldWrite.ty` from the
    /// element type. Tuple items may be Int (a `Vec` header) rather
    /// than Ref; a hardcoded Ref write would emit `setfield_gc_r` of
    /// an integer word.
    pub(in crate::front::mir) fn emit_tuple_ctor_with_typed_fields(
        &mut self,
        bb_id: BlockId,
        ctor: &AggregateCtor,
        args: &[Variable],
        elem_tys: &[TyRef],
    ) -> Variable {
        let res = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(res.clone()),
            kind: OpKind::Call {
                target: ctor.target.clone().with_allocated_struct_id(ctor.owner_id),
                args: Vec::new(),
                result_ty: ValueType::Ref(Some(ctor.result_owner.clone())),
            },
        });
        let mut intern_fields: Vec<(String, ValueType)> = Vec::new();
        for (i, field) in ctor.fields.iter().enumerate() {
            if field.void {
                continue;
            }
            let Some(value) = args.get(i) else {
                continue;
            };
            let mut ty = elem_tys
                .get(i)
                .map(|elem_ty| self.value_type_of(elem_ty))
                .unwrap_or(ValueType::Ref(None));
            if matches!(ty, ValueType::Void) {
                continue;
            }
            ty = crate::virtualizable_decl::overlay_virtualizable_llfield_value_type(
                &ctor.result_owner,
                &field.name,
                ty,
            );
            intern_fields.push((field.name.clone(), ty.clone()));
            let value = match &field.narrow_root {
                Some(root)
                    if nullptr_root_is_the_word_type(root)
                        && graph_var_is_constant_null(&self.graph, value) =>
                {
                    intern_dest_typed_nullptr(&mut self.graph, bb_id, root)
                }
                Some(root) => {
                    let narrowed = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(narrowed.clone()),
                        kind: crate::model::cast_instance_call(root, value.clone()),
                    });
                    narrowed
                }
                None if str_dest_nullptr_root(&ty).is_some()
                    && graph_var_is_constant_null(&self.graph, value) =>
                {
                    intern_dest_typed_nullptr(&mut self.graph, bb_id, "str")
                }
                None => value.clone(),
            };
            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: None,
                kind: OpKind::FieldWrite {
                    base: res.clone(),
                    field: crate::model::FieldDescriptor {
                        name: field.name.clone(),
                        owner_root: Some(ctor.result_owner.clone()),
                        owner_id: ctor.owner_id,
                        // Built by value: the store is not a dereference of a
                        // live container (`base_is_local_aggregate`).
                        base_is_deref: Some(false),
                        taken_by_address: false,
                        inline_vec: false,
                        vec_part: None,
                        owner_declared_gc: None,
                        owner_typeptr_hint: false,
                        host_index: None,
                        scalar_word: None,
                        declared_fn_ptr: false,
                    },
                    value: crate::model::LinkArg::Value(value),
                    ty,
                },
            });
        }
        // `TupleRepr.newtuple` / `NewTuple.consider`: the annotator
        // builds `SomeTuple` from the operand annotations when it
        // reaches the op. Do not pre-stamp the result.
        intern_positional_ctor_field_kinds(
            &ctor.result_owner,
            intern_fields.iter().map(|(name, ty)| (name.as_str(), ty)),
        );
        res
    }

    /// Empty `Vec::new()`, with the constructor an ordinary call selects
    /// (`rust_vec_std_call`): a `Vec` of one-word items is the
    /// `RustVecRepr` raw header, built by its `ll_vec_*` `NewEmpty`
    /// helper; any other `Vec` keeps `vec::Vec::new`, which
    /// `flowspace_adapter` rewrites to `newlist()` / `ll_newemptylist`.
    /// A raw `NewList` in a graph that still drops to the legacy walker
    /// has no blackhole handler (`newlist/r>r`).
    pub(in crate::front::mir) fn emit_vec_new(
        &mut self,
        bb_id: BlockId,
        dest_ty: &TyRef,
    ) -> Variable {
        let vec_new: Vec<String> = ["vec", "Vec", "new"].map(str::to_string).into();
        let segments = match rust_vec_std_call(&vec_new, 0, dest_ty, None, self.llbc) {
            Some((op, kind)) => rust_vec_helper_segments(op, kind),
            None => vec_new,
        };
        let res = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        let result_ty = self.value_type_of(dest_ty);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(res.clone()),
            kind: OpKind::Call {
                target: CallTarget::function_path(segments),
                args: crate::model::call_args(vec![]),
                result_ty,
            },
        });
        stamp_rust_vec_header(
            &res,
            dest_ty,
            self.llbc,
            self.struct_fields,
            &self.struct_layouts,
        );
        res
    }

    fn reg_matches_leaf(&self, reg: &RegularCall, want: &str) -> bool {
        match &reg.kind {
            CallKind::Fun(FunId::Regular { id }) => self
                .llbc
                .fn_by_id(*id)
                .is_some_and(|fd| fd.item_meta.name_path_str().rsplit("::").next() == Some(want)),
            CallKind::Trait(v) => v.as_array().is_some_and(|a| {
                if let Some(name) = a.get(1).and_then(serde_json::Value::as_str) {
                    name == want
                } else if let Some(id) = a.get(2).and_then(serde_json::Value::as_u64) {
                    self.llbc.fn_by_id(id).is_some_and(|fd| {
                        fd.item_meta.name_path_str().rsplit("::").next() == Some(want)
                    })
                } else {
                    true
                }
            }),
            _ => false,
        }
    }

    pub(in crate::front::mir) fn is_slice_iter_copied(
        &self,
        mir_bb: usize,
        reg: &RegularCall,
    ) -> bool {
        if !self.reg_matches_leaf(reg, "copied") {
            return false;
        }
        let Ok((emitted, _)) = self.call_target_segments(
            mir_bb,
            reg,
            None,
            &crate::front::repr_binding::BindingKey::all_one(),
        ) else {
            return false;
        };
        emitted.as_slice() == ["slice", "iter", "Iter", "copied"]
    }

    pub(in crate::front::mir) fn is_slice_iter_position(
        &self,
        mir_bb: usize,
        reg: &RegularCall,
    ) -> bool {
        if !self.reg_matches_leaf(reg, "position") {
            return false;
        }
        let Ok((emitted, _)) = self.call_target_segments(
            mir_bb,
            reg,
            None,
            &crate::front::repr_binding::BindingKey::all_one(),
        ) else {
            return false;
        };
        crate::front::iter_adapter::is_iterator_find_or_position_target(
            &call_target_with_template_leaf(&CallTarget::function_path(emitted)),
        ) == Some(crate::front::iter_adapter::IteratorFindKind::Position)
    }

    /// Haystack STR of a `["core","slice","iter"]` iterator that was
    /// copied through `ll_str2uintlist`, or whose receiver is already a
    /// STR view. A STR-view `iter().position` look-ahead aliases the
    /// iterator local to the STR itself.
    pub(in crate::front::mir) fn str_origin_of_slice_iter(
        &self,
        iter: &Variable,
    ) -> Option<Variable> {
        if self.var_is_str_repr(iter) {
            return Some(iter.clone());
        }
        let recv = self.slice_iter_receiver(iter)?;
        if let Some(s) = self.str_from_uintlist_copy(&recv) {
            return Some(s);
        }
        self.var_is_str_repr(&recv).then_some(recv)
    }

    /// Successor terminator is `Iter::position` with a `|&b| b == c`
    /// predicate, so the iterator is never walked.
    pub(in crate::front::mir) fn mir_target_is_const_eq_iter_position(
        &self,
        target: usize,
    ) -> bool {
        let Some(bb) = self.body.body().get(target) else {
            return false;
        };
        let Ok(TermKind::Call { call, .. }) = bb.term_ref(self.llbc) else {
            return false;
        };
        let CallFunc::Regular(reg) = &call.func else {
            return false;
        };
        if call.args.len() != 2 || !self.is_slice_iter_position(target, reg) {
            return false;
        }
        let pred_ty = match call.args.get(1) {
            Some(Operand::Copy(p) | Operand::Move(p)) => clone_tyref(&p.ty),
            Some(op @ Operand::Const(_)) => {
                let Some(ty) = const_operand_tyref(op, self.llbc) else {
                    return false;
                };
                ty
            }
            _ => return false,
        };
        self.const_eq_u8_of_predicate(&pred_ty).is_some()
    }

    pub(in crate::front::mir) fn slice_iter_receiver(&self, iter: &Variable) -> Option<Variable> {
        let op = self.producer_op(iter)?;
        let OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            args,
            ..
        } = &op.kind
        else {
            return None;
        };
        if segments.as_slice() != ["core", "slice", "iter"] || args.len() != 1 {
            return None;
        }
        args[0].as_variable().cloned()
    }

    pub(in crate::front::mir) fn str_from_uintlist_copy(&self, var: &Variable) -> Option<Variable> {
        let op = self.producer_op(var)?;
        let OpKind::Call {
            target: CallTarget::FunctionPath { segments, .. },
            args,
            ..
        } = &op.kind
        else {
            return None;
        };
        if segments.as_slice() != [crate::front::join_chars::LL_STR2UINTLIST] || args.len() != 1 {
            return None;
        }
        args[0].as_variable().cloned()
    }

    pub(in crate::front::mir) fn producer_op(&self, var: &Variable) -> Option<&SpaceOperation> {
        let (block_id, idx) = resolve_to_producer_op(&self.graph, var)?;
        self.graph
            .blocks
            .iter()
            .find(|block| block.id == block_id)
            .and_then(|block| block.operations.get(idx))
    }

    /// FieldRead of a GC `Option<Vec>` overlay is the header word, even
    /// when `taken_by_address` is set (`FieldDescriptor::taken_by_address`:
    /// address-of still yields the field's value; `rewrite_op_getfield`
    /// keeps getfield). A raw owner keeps getsubstruct (`int_add`); that
    /// Variable is the overlay address.
    fn recv_is_ref_input(&self, recv: &Variable) -> bool {
        matches!(
            self.producer_op(recv).map(|op| &op.kind),
            Some(OpKind::Input {
                ty: crate::model::ValueType::Ref(_),
                ..
            })
        )
    }

    fn recv_is_gc_overlay_field_value(&self, recv: &Variable) -> bool {
        let mut current = recv.clone();
        for _ in 0..8 {
            let Some(op) = self.producer_op(&current) else {
                return false;
            };
            match &op.kind {
                OpKind::UnaryOp {
                    op: name, operand, ..
                } if name == "same_as"
                    || name == "cast_ptr_to_int"
                    || name == "cast_int_to_ptr" =>
                {
                    current = operand.clone();
                }
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    args,
                    ..
                } if segments.last().is_some_and(|s| {
                    s == "cast_ptr_to_int" || s == "cast_int_to_ptr" || s == "same_as"
                }) =>
                {
                    let Some(arg) = args.first().and_then(|a| a.as_variable()) else {
                        return false;
                    };
                    current = arg.clone();
                }
                OpKind::FieldRead { field, .. } => {
                    return field.owner_declared_gc != Some(false);
                }
                _ => return false,
            }
        }
        false
    }

    /// Constant byte a predicate closure compares its item against
    /// (`|&byte| byte == c`). The needle lives in the closure FunDecl
    /// body; captures are empty.
    pub(in crate::front::mir) fn const_eq_u8_of_predicate(&self, pred_ty: &TyRef) -> Option<u8> {
        let def_id = self
            .tyref_adt_def_id(pred_ty)
            .or_else(|| self.tyref_ref_adt_def_id(pred_ty))?;
        let td = self.llbc.type_by_id(def_id)?;
        if !type_decl_is_closure_env(td) {
            return None;
        }
        for fd in self.llbc.iter_fun_decls() {
            if !fd.has_unstructured_body() {
                continue;
            }
            let Some(first) = fd.signature.inputs.first() else {
                continue;
            };
            let first_id = self
                .tyref_adt_def_id(first)
                .or_else(|| self.tyref_ref_adt_def_id(first));
            if first_id != Some(def_id) {
                continue;
            }
            let Some(body) = fd.unstructured() else {
                continue;
            };
            if let Some(byte) = const_eq_u8_in_unstructured(self.llbc, &body) {
                return Some(byte);
            }
        }
        None
    }

    /// Signed find result `res` becomes `Option`: `found = res != -1`,
    /// then a diamond Some(`r_uint(res)` when the payload is Unsigned,
    /// else `res`) / None. Tagged or niche Option dest
    /// (`rarithmetic.py` `r_uint` / `rstr.py` `rtype_method_find`).
    /// The `ne -1` compare stays on the Signed result.
    pub(in crate::front::mir) fn close_find_result_option(
        &mut self,
        mir_bb: usize,
        target: usize,
        dest_local: usize,
        dest_ty: &TyRef,
        res: Variable,
        niche: bool,
        tagged_owners: Option<(String, String, ValueType)>,
    ) -> Result<(), LowerError> {
        let some_vsid = self.stamp_variant_vsid(dest_ty, "Some")?;
        let none_vsid = self.stamp_variant_vsid(dest_ty, "None")?;
        let bb_id = self.emit_bb(mir_bb);
        let neg1 = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Signed);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(neg1.clone()),
            kind: OpKind::ConstInt(-1),
        });
        let found = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(found.clone()),
            kind: OpKind::BinOp {
                op: "ne".to_string(),
                lhs: res.clone(),
                rhs: neg1,
                result_ty: ValueType::Bool,
            },
        });
        let option_owner = tagged_owners.as_ref().map(|(o, _, _)| o.clone());
        let some_owner = tagged_owners.as_ref().map(|(_, s, _)| s.clone());
        let payload_ty = tagged_owners
            .as_ref()
            .map(|(_, _, t)| t.clone())
            .unwrap_or(ValueType::Int);
        self.close_call_diamond(
            mir_bb,
            target,
            dest_local,
            found,
            false,
            false,
            std::slice::from_ref(&res),
            &[],
            |this, some_bb, mapped| {
                if niche {
                    mapped[0].clone()
                } else {
                    let v = mapped[0].clone();
                    // `rarithmetic.py` `r_uint(x)` / `rbuiltin.py` `gen_cast`
                    // to Unsigned when the dest is usize. The `ne -1`
                    // compare stays on the Signed find result.
                    let payload = if payload_ty == ValueType::Unsigned {
                        crate::front::mir::operation::push_r_uint(&mut this.graph, some_bb, v)
                    } else {
                        v
                    };
                    crate::front::option_variant::emit_option_variant(
                        &mut this.graph,
                        some_bb,
                        option_owner.as_ref().expect("tagged Option owner"),
                        1,
                        Some((
                            some_owner.as_ref().expect("tagged Some owner").as_str(),
                            payload,
                            payload_ty.clone(),
                        )),
                        some_vsid,
                    )
                }
            },
            |this, none_bb, _| {
                if niche {
                    let cast = this.option_niche_null_cast(dest_ty);
                    this.graph.push_niche_null(none_bb, cast.as_ref())
                } else {
                    crate::front::option_variant::emit_option_variant(
                        &mut this.graph,
                        none_bb,
                        option_owner.as_ref().expect("tagged Option owner"),
                        0,
                        None,
                        none_vsid,
                    )
                }
            },
        )
    }

    /// `iter().position(|&b| b == c)` of a STR-view slice iterator is
    /// `str.find(c)` (`rpython_str_find_char`) wrapped as `Option<usize>`.
    pub(in crate::front::mir) fn try_lower_str_view_iter_position(
        &mut self,
        mir_bb: usize,
        reg: &RegularCall,
        args: &[Variable],
        dest_local: usize,
        dest_ty: &TyRef,
        target: usize,
        pred_ty: Option<&TyRef>,
    ) -> Result<bool, LowerError> {
        if args.len() != 2 || !self.is_slice_iter_position(mir_bb, reg) {
            return Ok(false);
        }
        let Some(haystack) = self.str_origin_of_slice_iter(&args[0]) else {
            return Ok(false);
        };
        let Some(pred_ty) = pred_ty else {
            return Ok(false);
        };
        let Some(byte) = self.const_eq_u8_of_predicate(pred_ty) else {
            return Ok(false);
        };
        let Some(owners) = self.resolve_option_dest_owners(dest_ty) else {
            return Ok(false);
        };
        let bb_id = self.emit_bb(mir_bb);
        // Needle is a 1-char STR. `emit_str_const` is the `__str_const`
        // define the adapter pre-folds to `Constant('text')`; a raw
        // `ConstStr` is skipped (`translate_op`) without that fold, so
        // `find`'s needle is used before definition.
        let needle = emit_str_const(&mut self.graph, bb_id, &char::from(byte).to_string());
        let start = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Signed);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(start.clone()),
            kind: OpKind::ConstInt(0),
        });
        let idx = crate::front::str_find::emit_rpython_str_find_char(
            &mut self.graph,
            bb_id,
            &[haystack, needle, start],
        )
        .map_err(LowerError::Unsupported)?;
        self.close_find_result_option(
            mir_bb,
            target,
            dest_local,
            dest_ty,
            idx,
            false,
            Some(owners),
        )?;
        Ok(true)
    }

    /// `bool::then_some(t)` → `if self { Some(t) } else { None }`.
    ///
    /// `core::bool::<Impl>::then_some` is a foreign leaf for every
    /// instantiation Charon did not extract. An unregistered callee
    /// Skips the calling graph (`call.py guess_call_kind` residual of a
    /// funcobj without a graph; [`crate::front::slice_get`] documents
    /// the same Skip cascade for Opaque `<[T]>::get`). The residual ABI
    /// of a non-niche `Option<T>` is two registers with the discriminant
    /// in the first (`ResidualRet`), so a walker that reads one result
    /// word receives `1` for `Some` and then `getfield_gc` of
    /// `__discriminant` at address 1 faults.
    ///
    /// Synthesize the diamond the extracted body already lowers to,
    /// via [`crate::front::option_variant::emit_option_variant`]. A
    /// one-word niche forwards `t` versus a typed null. `bool::then`
    /// takes a closure and stays a call.
    pub(in crate::front::mir) fn try_lower_then_some(
        &mut self,
        mir_bb: usize,
        segments: &[String],
        args: &[Variable],
        dest_local: usize,
        dest_ty: &TyRef,
        target: usize,
    ) -> Result<bool, LowerError> {
        let is_then_some = call_path_ends_with(segments, &["bool", "<Impl>", "then_some"])
            || (call_template_leaf(segments) == Some("then_some")
                && segments.iter().any(|s| s == "bool"));
        if !is_then_some {
            return Ok(false);
        }
        let [disc, payload] = args else {
            return Ok(false);
        };
        let niche = self.tyref_is_niche_option_ptr(dest_ty);
        let tagged_owners = if niche {
            None
        } else {
            match self.resolve_option_dest_owners(dest_ty) {
                Some(owners) => Some(owners),
                None => return Ok(false),
            }
        };
        let option_owner = tagged_owners.as_ref().map(|(o, _, _)| o.clone());
        let some_owner = tagged_owners.as_ref().map(|(_, s, _)| s.clone());
        let payload_ty = tagged_owners.as_ref().map(|(_, _, t)| t.clone());
        let some_vsid = self.stamp_variant_vsid(dest_ty, "Some")?;
        let none_vsid = self.stamp_variant_vsid(dest_ty, "None")?;
        let option_owner_some = option_owner.clone();
        let payload = payload.clone();
        self.close_call_diamond(
            mir_bb,
            target,
            dest_local,
            disc.clone(),
            false,
            false,
            std::slice::from_ref(&payload),
            &[],
            move |this, some_bb, mapped| {
                if niche {
                    mapped[0].clone()
                } else {
                    crate::front::option_variant::emit_option_variant(
                        &mut this.graph,
                        some_bb,
                        option_owner_some.as_ref().expect("tagged Option owner"),
                        1,
                        Some((
                            some_owner.as_ref().expect("tagged Some owner").as_str(),
                            mapped[0].clone(),
                            payload_ty.clone().expect("tagged Option payload"),
                        )),
                        some_vsid,
                    )
                }
            },
            move |this, none_bb, _| {
                if niche {
                    let cast = this.option_niche_null_cast(dest_ty);
                    this.graph.push_niche_null(none_bb, cast.as_ref())
                } else {
                    crate::front::option_variant::emit_option_variant(
                        &mut this.graph,
                        none_bb,
                        option_owner.as_ref().expect("tagged Option owner"),
                        0,
                        None,
                        none_vsid,
                    )
                }
            },
        )?;
        Ok(true)
    }

    pub(in crate::front::mir) fn is_const_ptr_as_ref(&self, reg: &RegularCall) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        let Some(fd) = self.llbc.fn_by_id(*id) else {
            return false;
        };
        let path = fd.item_meta.name_path_str();
        let segs: Vec<&str> = path.split("::").collect();
        matches!(
            segs.as_slice(),
            ["core", "ptr", "const_ptr", "<Impl>", "as_ref"]
        )
    }

    /// Zero-argument std `default` whose destination is a void ZST.
    ///
    /// `name_path` spells the impl as `core::hash::<Impl>::default`. The
    /// layout size, not the `Self` name, is the gate: a zero-sized
    /// `core`/`std`/`alloc` `default` is `lltype.Void`
    /// (`ObjectDictStrategy.get_empty_storage`). A `Default` with a
    /// payload stays a call, and a pyre `default` stays a call.
    pub(in crate::front::mir) fn is_void_zst_std_default(
        &self,
        reg: &RegularCall,
        dest_ty: &TyRef,
    ) -> bool {
        if !tyref_is_void_zst(dest_ty, self.llbc)
            || tyref_keeps_empty_class_instance(dest_ty, self.llbc, self.tombstoned_leaves)
        {
            return false;
        }
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        let Some(fd) = self.llbc.fn_by_id(*id) else {
            return false;
        };
        let path = fd.item_meta.name_path_str();
        let root = path.split("::").next().unwrap_or("");
        path.rsplit("::").next() == Some("default") && matches!(root, "core" | "std" | "alloc")
    }

    /// `<*mut T>::add` / `<*const T>::add` / `::sub`, whether or not the
    /// pointee has a byte size. A `GcArray` item pointer is
    /// `InteriorPtrRepr` and does not need `llmemory.sizeof`
    /// (`jtransform.py` `rewrite_op_direct_ptradd` is raw-only).
    pub(in crate::front::mir) fn ptr_call_is_offset(&self, reg: &RegularCall) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        let Some(fd) = self.llbc.fn_by_id(*id) else {
            return false;
        };
        let path = fd.item_meta.name_path_str();
        is_core_ptr_add_path(path) || is_core_ptr_sub_path(path)
    }

    /// `<*mut ITEM>::add` / `::sub` when `ITEM` is a non-empty scanned
    /// `GcArray` item.
    ///
    /// `rptr.py` `InteriorPtrRepr` (`numitemoffsets > 0`): unpack
    /// `(array, index)`, add the item count to `index`, malloc the pair
    /// again. A specialized item may have no MIR byte size
    /// (`json_ty_byte_size`); that must not leave `<*T>::add` residual,
    /// because the operand is already the interior word.
    pub(in crate::front::mir) fn emit_gcarray_item_ptr_offset(
        &mut self,
        bb_id: BlockId,
        reg: &RegularCall,
        args: &[Variable],
        first_arg_ty: &TyRef,
    ) -> Option<Variable> {
        if args.len() != 2
            || !self.ptr_call_is_offset(reg)
            || !self.ty_is_item_pointer(first_arg_ty)
        {
            return None;
        }
        let mut count = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Signed);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(count.clone()),
            kind: crate::front::mir::operation::rarithmetic_mask(
                "intmask",
                args[1].clone(),
                ValueType::Int,
            ),
        });
        if self.ptr_offset_is_sub(reg) {
            let neg = self
                .graph
                .alloc_value_var_with_type(crate::model::ConcreteType::Signed);
            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: Some(neg.clone()),
                kind: OpKind::UnaryOp {
                    op: "neg".to_string(),
                    operand: count,
                    result_ty: ValueType::Int,
                },
            });
            count = neg;
        }
        let words = self.unpack_item_interior(bb_id, args[0].clone(), first_arg_ty);
        let index = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Signed);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(index.clone()),
            kind: OpKind::BinOp {
                op: "add".to_string(),
                lhs: words.index,
                rhs: count,
                result_ty: ValueType::Int,
            },
        });
        Some(self.emit_item_interior(bb_id, words.array_ptr, index, first_arg_ty))
    }

    /// `<*mut T>::add` / `<*const T>::add` / `::sub` when the pointee has a
    /// known byte size, so the count can be scaled to a byte offset before
    /// `lltype.direct_ptradd`.
    pub(in crate::front::mir) fn ptr_add_pointee_size(
        &self,
        reg: &RegularCall,
        first_arg_ty: Option<&TyRef>,
    ) -> Option<i64> {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return None;
        };
        let fd = self.llbc.fn_by_id(*id)?;
        let path = fd.item_meta.name_path_str();
        if !is_core_ptr_add_path(path) && !is_core_ptr_sub_path(path) {
            return None;
        }
        let pointee = first_arg_ty.and_then(|ty| {
            tyref_peel_one_raw_ptr_node(ty, self.llbc)
                .or_else(|| tyref_peel_one_ref_node(ty, self.llbc))
        })?;
        json_ty_byte_size(pointee, self.llbc)
    }

    /// `<*mut T>::offset_from` / `<*const T>::offset_from` when the pointee
    /// has a known byte size, so `(ptr - origin) / size_of::<T>()` can be
    /// `adr_delta` then int floordiv (`llmemory` address ops).
    pub(in crate::front::mir) fn ptr_offset_from_pointee_size(
        &self,
        reg: &RegularCall,
        first_arg_ty: Option<&TyRef>,
    ) -> Option<i64> {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return None;
        };
        let fd = self.llbc.fn_by_id(*id)?;
        let path = fd.item_meta.name_path();
        if !is_core_ptr_offset_from_path(path.as_str()) {
            return None;
        }
        let pointee = first_arg_ty.and_then(|ty| {
            tyref_peel_one_raw_ptr_node(ty, self.llbc)
                .or_else(|| tyref_peel_one_ref_node(ty, self.llbc))
        })?;
        json_ty_byte_size(pointee, self.llbc)
    }

    pub(in crate::front::mir) fn ptr_offset_is_sub(&self, reg: &RegularCall) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        self.llbc
            .fn_by_id(*id)
            .is_some_and(|fd| is_core_ptr_sub_path(fd.item_meta.name_path_str()))
    }

    /// `(header as *const u8).add(LOWLEVEL_STRING_CHARS_OFFSET)` — `s.chars`
    /// (`rstr.py` `STR`). The add is on a `u8` pointer, the peeled base is
    /// the low-level string header (`*const Utf8Str` or `&Utf8Str`), and
    /// the dest is a `u8` pointer. `sub` and any other pointee keep
    /// `rtype_direct_ptradd`.
    pub(in crate::front::mir) fn is_string_header_chars_byte_ptr_add(
        &self,
        reg: &RegularCall,
        arg_locals: &[Option<usize>],
        arg_operands: &[Operand],
        first_arg_ty: Option<&TyRef>,
        dest_ty: &TyRef,
    ) -> bool {
        if self.ptr_offset_is_sub(reg) {
            return false;
        }
        if !tyref_is_raw_u8_ptr(dest_ty, self.llbc) {
            return false;
        }
        if !first_arg_ty.is_some_and(|ty| tyref_is_raw_u8_ptr(ty, self.llbc)) {
            return false;
        }
        if !arg_operands
            .get(1)
            .is_some_and(|op| operand_is_lowlevel_string_chars_offset(self.body, self.llbc, op))
        {
            return false;
        }
        arg_locals
            .first()
            .copied()
            .flatten()
            .and_then(|local| peel_copy_and_cast(self.llbc, self.body, local))
            .and_then(|base| self.body.locals.locals.get(base))
            .is_some_and(|decl| {
                tyref_is_lowlevel_string_header_ptr(&decl.ty, self.llbc)
                    || tyref_is_bytes_block_ptr(&decl.ty, self.llbc)
            })
    }

    /// Later intercepts in this same `RegularCall` match already lower
    /// some `.add` calls: items-base accessors alias to the header
    /// (brick 1), and a `.add` consumed by one deref becomes getarrayitem
    /// (brick 3).  Those must run instead of `direct_ptradd`.
    pub(in crate::front::mir) fn ptr_add_has_later_intercept(
        &self,
        reg: &RegularCall,
        args_len: usize,
        arg_locals: &[Option<usize>],
        first_arg_ty: Option<&TyRef>,
        dest_local: usize,
    ) -> bool {
        (args_len == 2 && self.is_items_block_base_ptr_add(reg))
            || self.is_string_items_elem_ptr_add(
                reg,
                args_len,
                arg_locals,
                first_arg_ty,
                dest_local,
            )
            || self.is_list_items_elem_ptr_add(reg, args_len, arg_locals, first_arg_ty, dest_local)
            || self
                .typed_items_elem_ptr_add(reg, args_len, arg_locals, first_arg_ty, dest_local)
                .is_some()
        // `u8_slice_elem_ptr_add` also matches a STR-view `as_ptr().add`.
        // `try_lower_byte_view_ptr_add` plants `__string_byte_getitem` on
        // the STR (`ll_stritem_nonneg`); that intercept must win so the
        // header is not `rffi.cast` to CCHARP first.
    }

    /// `core::ptr::write` of a Copy scalar or thin pointer.  An aggregate
    /// write of a fused GcArray ITEM is `setinteriorfield`; any other
    /// aggregate stays a residual call so `lower_struct_ptr_writes` can
    /// still turn a constructor-shaped operand into field stores.
    pub(in crate::front::mir) fn ptr_write_store_descr(
        &self,
        reg: &RegularCall,
        value_ty: Option<&TyRef>,
    ) -> Option<(ValueType, usize, bool)> {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return None;
        };
        let fd = self.llbc.fn_by_id(*id)?;
        if !is_core_ptr_write_path(fd.item_meta.name_path_str()) {
            return None;
        }
        // A Const value has no Place type (`operand_tyref` is place-only).
        // `write(0)` in `alloc_lowlevel_string` is that shape; the FunDecl
        // `write::<T>` value is `signature.inputs[1]`.
        let ty = value_ty.or_else(|| fd.signature.inputs.get(1))?;
        if !tyref_is_copy_scalar_or_thin_ptr(ty, self.llbc) {
            return None;
        }
        json_ty_raw_store_descr(tyref_node(ty, self.llbc)?, self.llbc, self.gc_struct_ids)
    }

    pub(in crate::front::mir) fn emit_zero_constant_of_ty(
        &mut self,
        bb_id: BlockId,
        dest_ty: &TyRef,
    ) -> Option<Variable> {
        if !tyref_is_copy_scalar_or_thin_ptr(dest_ty, self.llbc) {
            return None;
        }
        let node = tyref_node(dest_ty, self.llbc)
            .and_then(|node| strip_ty_indirections(node, self.llbc))?;
        // `T::default` for a thin pointer is otherwise a GCREF
        // `ConstRefNull`. `fn` / `Option<fn>` are `Ptr(FuncType)`, and
        // `history.getkind` puts that in the int bank — the same answer
        // [`tyref_to_value_type_with`] gives. A ref null copied into that
        // inputarg is the `Move` from Ref to Int.
        let value_ty = self.value_type_of(dest_ty);
        if matches!(value_ty, ValueType::Int)
            && (type_node_is_fn_ptr(node, self.llbc)
                || tyref_option_payload_is_fn_ptr(dest_ty, self.llbc))
        {
            return Some(self.graph.push_null_fn_ptr_with_spelling(
                bb_id,
                tyref_fn_ptr_spelling(dest_ty, self.llbc).as_deref(),
            ));
        }
        let kind = if json_ty_is_thin_pointer_element(node, self.llbc)
            && !matches!(value_ty, ValueType::Int | ValueType::Unsigned)
        {
            OpKind::ConstRefNull
        } else {
            match value_ty {
                ValueType::Int => OpKind::ConstInt(0),
                ValueType::Unsigned => OpKind::ConstUInt(0),
                ValueType::Bool => OpKind::ConstBool(false),
                ValueType::Float => OpKind::ConstFloat(0),
                ValueType::SingleFloat => OpKind::ConstSingleFloat(0),
                ValueType::Int128 => OpKind::ConstInt128(0),
                ValueType::UInt128 => OpKind::ConstUInt128(0),
                ValueType::Ref(_) | ValueType::Str => OpKind::ConstRefNull,
                ValueType::Void => OpKind::ConstNone,
                ValueType::StringBuilder | ValueType::State | ValueType::Unknown => {
                    return None;
                }
            }
        };
        let is_gcref_null = matches!(kind, OpKind::ConstRefNull);
        let res = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(res.clone()),
            kind,
        });
        // `T::default` / `null_mut` of a thin GC pointer is
        // `lltype.nullptr(T.TO)`. `ValueType::Str` dest (including
        // `Option<Wtf8Buf>`) and GCREF are typed on the null itself. A
        // classed dest is the null converted onto its class
        // (`InstanceRepr.convert_const(None)`).
        if is_gcref_null {
            if matches!(value_ty, ValueType::Str) {
                stamp_as_rstr_str(&res);
            } else if tyref_is_gcref_spelling(dest_ty, self.llbc) {
                stamp_nullptr_of_field_root(&res, "GCREF");
            } else if self.ptr_pointee_is_declared_gc(Some(dest_ty))
                && let Some((op, recast)) = self.ptr_cast_marker(
                    Some(&ValueType::Ref(None)),
                    None,
                    dest_ty,
                    &res,
                    self.cast_src_is_pointer(None, Some(&ValueType::Ref(None)), &res),
                    None,
                )
            {
                self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                    result: Some(recast.clone()),
                    kind: op,
                });
                return Some(recast);
            }
        }
        Some(res)
    }

    /// `pyre_object::gc_storage::gc_alloc_storage_box::<Wtf8Buf>` is the
    /// physical Rust owner for a value that the translated model already
    /// represents as one RPython string.  Admit only the exact string-family
    /// input and exactly-one-raw-pointer string-family result; other storage
    /// boxes retain their allocation body.
    pub(in crate::front::mir) fn is_string_storage_box_identity(
        &self,
        reg: &RegularCall,
        first_arg_ty: Option<&TyRef>,
        dest_ty: &TyRef,
    ) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        let Some(fd) = self.llbc.fn_by_id(*id) else {
            return false;
        };
        fd.item_meta.name_path_str() == "pyre_object::gc_storage::gc_alloc_storage_box"
            && first_arg_ty.is_some_and(|ty| tyref_is_string_value(ty, self.llbc))
            && tyref_raw_ptr_pointee_is_string_value(dest_ty, self.llbc)
    }

    /// `Option::as_ref` / `Option::as_mut` / `Option::<&T>::copied` /
    /// `Option::<T: Clone>::cloned` — changes only whether a pointer-niche
    /// payload is borrowed or read through that borrow.  In the lifted value
    /// model a `&T` / `&mut T` and a pointer-shaped `T` are the same one GC
    /// pointer word (`slice_first`'s payload note: the front has no
    /// pointer-to-slot op, so a `.first()` payload is already the element
    /// VALUE, and `Option<&T>` / `Option<T>` share the niche discriminant +
    /// one-word representation), so all four are identities on the receiver.
    /// `as_mut` sits beside `as_ref` for the same reason: `&mut T` and `T`
    /// are one word and the Option tag is unchanged.  All four are gated to a
    /// pointer-niche receiver and destination: an arbitrary `Option<T>` can be
    /// wider than `Option<&T>` and must keep its real projection.  A nominal
    /// `Copy`/`Clone` struct is what separates the two for `copied` / `cloned`
    /// -- `Option<&Foo>` is one nullable word while `Option<Foo>` is a
    /// discriminant plus the fields, so aliasing the destination to the
    /// receiver would have later projections read the payload at the wrong
    /// representation.  Without the intercept the call keeps a
    /// `CallTarget::Method` (`as_ref`/`as_mut`/`copied`/`cloned`) getattr the
    /// rtyper cannot route on the classdef-less `Option` receiver (the
    /// `getattr (opt, "copied")` census wall — e.g. `_codecs::lookup_codec`'s
    /// `args.first().copied()`).  Bind the destination to the receiver
    /// instead, the same alias shape as `NonNull::as_ptr`.
    ///
    /// Gated on BOTH the receiver and the destination: a slice/iterator
    /// `.copied()` or a `Vec::clone` — a real copy, not an identity — has a
    /// non-`Option` receiver/dest, which the niche predicate rejects on its
    /// first line, and keeps its ordinary lowering.  (`Option::clone` on a
    /// `Copy` payload is itself an identity, so the `cloned` arm is sound for
    /// the `Option` family.)  The receiver is peeled first because `as_ref` /
    /// `as_mut` take `&Option<T>` / `&mut Option<T>` while `copied` /
    /// `cloned` take the `Option<&T>` by value;
    /// [`Self::tyref_peel_ref_to_pointee`] returns a non-reference unchanged.
    pub(in crate::front::mir) fn is_option_value_identity(
        &self,
        reg: &RegularCall,
        first_arg_ty: Option<&TyRef>,
        dest_ty: &TyRef,
    ) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        let Some(fd) = self.llbc.fn_by_id(*id) else {
            return false;
        };
        let np = fd.item_meta.name_path_str();
        let Some(leaf) = np.rsplit("::").next() else {
            return false;
        };
        if !matches!(leaf, "as_ref" | "as_mut" | "copied" | "cloned") {
            return false;
        }
        let receiver_is_option = first_arg_ty.is_some_and(|ty| {
            crate::front::result_exc::tyref_is_option(ty, self.llbc)
                || crate::front::result_exc::tyref_is_option_ref(ty, self.llbc)
        });
        if !receiver_is_option {
            return false;
        }
        let Some(receiver_ty) = first_arg_ty.and_then(|ty| self.tyref_peel_ref_to_pointee(ty))
        else {
            return false;
        };
        self.tyref_is_niche_option_ptr(&receiver_ty) && self.tyref_is_niche_option_ptr(dest_ty)
    }

    /// True when an `Option` payload is a string-family value (`String` /
    /// `&str` / `Wtf8` / `PathBuf`) or a nested `Option` of one. Heap
    /// `String` paints `Ref` (`option_niche_null_cast`) while the rtyper
    /// annotates the payload FieldRead as `Str`, which is
    /// `pairtype(SomeObject, SomeObject).union` of `Ref ∪ Str`.
    fn option_as_ref_payload_is_string_family(&self, ty: &TyRef) -> bool {
        let Some(payload) = crate::front::result_exc::tyref_option_payload(ty, self.llbc) else {
            return false;
        };
        let payload = self.tyref_peel_ref_to_pointee(&payload).unwrap_or(payload);
        if tyref_is_string_value(&payload, self.llbc)
            || tyref_is_cow_str(&payload, self.llbc)
            || tyref_is_rust_heap_string(&payload, self.llbc)
            || tyref_is_string_or_os_path_family(&payload, self.llbc)
        {
            return true;
        }
        crate::front::result_exc::tyref_is_option(&payload, self.llbc)
            && self.option_as_ref_payload_is_string_family(&payload)
    }

    /// Tagged `Option<T>::as_ref` / `as_mut` → null-niche `Option<&T>`.
    ///
    /// `core::option::Option::as_ref` is an Opaque FunDecl (no unstructured
    /// body), so `call.py guess_call_kind` residualizes it. A pointer-niche
    /// receiver is identity ([`Self::is_option_value_identity`]). Int-bank
    /// dest (`ty_is_raw_address`, `Option<&RawStruct>`) is
    /// `rewrite_op_getsubstruct`. Ref-bank dest of a non-string payload is
    /// the disc / payload / null diamond `lower_rbigint_option_as_deref`
    /// already emits.
    pub(in crate::front::mir) fn try_lower_tagged_option_as_ref(
        &mut self,
        mir_bb: usize,
        reg: &RegularCall,
        first_arg_ty: Option<&TyRef>,
        dest_ty: &TyRef,
        dest_local: usize,
        recv: Variable,
        target: usize,
    ) -> Result<bool, LowerError> {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return Ok(false);
        };
        let Some(fd) = self.llbc.fn_by_id(*id) else {
            return Ok(false);
        };
        let np = fd.item_meta.name_path_str();
        let Some(leaf) = np.rsplit("::").next() else {
            return Ok(false);
        };
        if !matches!(leaf, "as_ref" | "as_mut") {
            return Ok(false);
        }
        let receiver_is_option = first_arg_ty.is_some_and(|ty| {
            crate::front::result_exc::tyref_is_option(ty, self.llbc)
                || crate::front::result_exc::tyref_is_option_ref(ty, self.llbc)
        });
        if !receiver_is_option {
            return Ok(false);
        }
        let Some(receiver_ty) = first_arg_ty.and_then(|ty| self.tyref_peel_ref_to_pointee(ty))
        else {
            return Ok(false);
        };
        if self.tyref_is_niche_option_ptr(&receiver_ty) {
            return Ok(false);
        }
        if !self.tyref_is_niche_option_ptr(dest_ty) {
            return Ok(false);
        }
        let Some((option_owner, some_owner, payload_ty)) =
            self.resolve_option_consumer_owners(&receiver_ty)
        else {
            return Ok(false);
        };
        if self.option_as_ref_payload_is_string_family(&receiver_ty)
            || self.option_as_ref_payload_is_string_family(dest_ty)
        {
            return Ok(false);
        }
        let take_addr = self.option_niche_word_is_int_bank(dest_ty);
        if !take_addr {
            let dest_vt = self.value_type_of(dest_ty);
            if !matches!(
                (&payload_ty, &dest_vt),
                (ValueType::Ref(_), ValueType::Ref(_))
            ) {
                return Ok(false);
            }
        }
        let some_ty = if take_addr {
            ValueType::Int
        } else {
            payload_ty
        };
        let int_null = self.option_niche_int_null(dest_ty);
        let null_cast = self.option_niche_null_cast(dest_ty);
        let none_vsid = self.stamp_variant_vsid(&receiver_ty, "None")?;
        let some_vsid = self.stamp_variant_vsid(&receiver_ty, "Some")?;
        let bb_id = self.emit_bb(mir_bb);
        let disc = emit_enum_disc_read(
            &mut self.graph,
            bb_id,
            recv.clone(),
            &option_owner,
            none_vsid.or(some_vsid),
        );
        // A GC parent's inline `Option<Vec<_>>` stores the host cap-niched
        // header, and `finish_gc_header_views` rewrites a registered tag
        // read to `cap != None niche` (`rptr.py` `InteriorPtrRepr`).
        if tyref_is_option_of_inline_vec(&receiver_ty, self.llbc) {
            self.native_header_tag_sites
                .push((disc.clone(), clone_tyref(&receiver_ty)));
        }
        self.close_call_diamond(
            mir_bb,
            target,
            dest_local,
            disc,
            false,
            false,
            std::slice::from_ref(&recv),
            &[],
            |this, some_bb, mapped| {
                if take_addr {
                    emit_payload_addr(
                        &mut this.graph,
                        some_bb,
                        mapped[0].clone(),
                        &some_owner,
                        some_vsid,
                        some_ty.clone(),
                    )
                } else {
                    emit_payload_read(
                        &mut this.graph,
                        some_bb,
                        mapped[0].clone(),
                        &some_owner,
                        some_vsid,
                        some_ty.clone(),
                        false,
                    )
                }
            },
            |this, none_bb, _| {
                emit_niche_null(&mut this.graph, none_bb, int_null.as_ref(), &null_cast)
            },
        )?;
        Ok(true)
    }

    /// Copy a `Vec<PyObjectRef>` header into the destination
    /// `FixedSizeListRepr` GcArray (`rlist.py`; `Vec::as_slice` uses the
    /// same helper).
    fn emit_gcarray_from_ref_vec_header(
        &mut self,
        block: BlockId,
        header: Variable,
        list_root: &str,
    ) -> Variable {
        let view = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(block).operations.push(SpaceOperation {
            result: Some(view.clone()),
            kind: OpKind::Call {
                target: CallTarget::FunctionPath {
                    segments: "pyre_object::gc_roots::gcarray_from_pyobject_vec"
                        .split("::")
                        .map(str::to_string)
                        .collect(),
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: crate::model::call_args(vec![header]),
                result_ty: ValueType::Ref(None),
            },
        });
        self.narrow_value_to_instance_root(block, crate::model::LinkArg::Value(view), list_root)
            .as_variable()
            .expect("cast_instance of a Variable stays a Variable")
            .clone()
    }

    /// `Option<String>::as_deref` → nullable `Ptr(STR)`.
    ///
    /// The Option word is the rust-heap `{cap, ptr, len}` header or null,
    /// so it is not the `Option<&str>` word. Some is `Repr.rtype_str` of
    /// that header, the conversion `String::as_str` takes
    /// ([`Self::bind_str_view_of_receiver`]); None is
    /// `StringRepr.convert_const(None)`. A receiver that is already
    /// `Ptr(STR)` keeps the identity lowering.
    pub(in crate::front::mir) fn try_lower_option_of_heap_string_as_deref(
        &mut self,
        mir_bb: usize,
        reg: &RegularCall,
        first_arg_ty: Option<&TyRef>,
        dest_ty: &TyRef,
        dest_local: usize,
        recv: Variable,
        target: usize,
    ) -> Result<bool, LowerError> {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return Ok(false);
        };
        let is_as_deref = self
            .llbc
            .fn_by_id(*id)
            .is_some_and(|fd| fd.item_meta.name_path_str().rsplit("::").next() == Some("as_deref"));
        if !is_as_deref {
            return Ok(false);
        }
        let Some(receiver_ty) = first_arg_ty.and_then(|ty| self.tyref_peel_ref_to_pointee(ty))
        else {
            return Ok(false);
        };
        let payload_is_heap_string =
            crate::front::result_exc::tyref_option_payload(&receiver_ty, self.llbc)
                .is_some_and(|payload| tyref_is_rust_heap_string(&payload, self.llbc));
        if !payload_is_heap_string
            || !tyref_is_option_of_string_value(dest_ty, self.llbc)
            || !self.tyref_is_niche_option_ptr(&receiver_ty)
            || !self.tyref_is_niche_option_ptr(dest_ty)
            || recv.concretetype().as_ref()
                == Some(&*crate::translator::rtyper::lltypesystem::rstr::STRPTR)
        {
            return Ok(false);
        }
        let recv_null_cast = self.option_niche_null_cast(&receiver_ty);
        let dest_null_cast = self.option_niche_null_cast(dest_ty);
        let bb_id = self.emit_bb(mir_bb);
        let disc = emit_niche_some_tag(&mut self.graph, bb_id, recv.clone(), None, &recv_null_cast);
        self.close_call_diamond(
            mir_bb,
            target,
            dest_local,
            disc,
            false,
            false,
            std::slice::from_ref(&recv),
            &[],
            |this, some_bb, mapped| {
                let view = this
                    .graph
                    .alloc_value_var_with_type(crate::model::ConcreteType::GcRef);
                stamp_as_rstr_str(&view);
                this.graph
                    .block_mut(some_bb)
                    .operations
                    .push(SpaceOperation {
                        result: Some(view.clone()),
                        kind: OpKind::UnaryOp {
                            op: "str".to_string(),
                            operand: mapped[0].clone(),
                            result_ty: ValueType::Str,
                        },
                    });
                view
            },
            |this, none_bb, _| emit_niche_null(&mut this.graph, none_bb, None, &dest_null_cast),
        )?;
        Ok(true)
    }

    /// `Option<Vec<PyObjectRef>>::as_deref` → nullable object GcArray.
    ///
    /// Dest `Option<&[PyObjectRef]>` is one `FixedSizeListRepr` word
    /// (`rlist.py`; `tyref_is_option_of_object_pointer_slice`). Some is
    /// `gcarray_from_pyobject_vec` of the Vec header (`Vec::as_slice`);
    /// None is `convert_const(None)` on that list. `ll_vec_items_r` is
    /// the buffer address, not the GcArray, so it is not this dest.
    ///
    /// Storage is the `FLAG_UNSIGNED` overlay (`rrustvec.rs
    /// rust_vec_lltype`): one word, the nullable header.
    /// `as_deref` takes `&self`. A Signed receiver is that word: a
    /// FieldRead of the overlay on a GC owner is getfield of the value
    /// (`rewrite_op_getfield`; `taken_by_address` still yields the
    /// field's value). A remaining Ref receiver whose producer is that
    /// FieldRead is the same overlay word. Any other Ref is the address
    /// of the overlay (`RawLoad` of `WORD` bytes). Disc is
    /// `header is not None` (`rnone.py` `rtype_is_None`). On a GC
    /// parent's inline field `finish_gc_header_views` rewrites it to
    /// the cap-niche test, as for `__discriminant`. A tagged
    /// `__discriminant` / `__pos_0` diamond would read a two-word Option
    /// the overlay does not store.
    ///
    /// A null header is the common `Arguments::new` keyword-names path. The
    /// diamond keeps that arm off the `dont_look_inside` helper.
    pub(in crate::front::mir) fn try_lower_option_of_rust_vec_as_deref(
        &mut self,
        mir_bb: usize,
        reg: &RegularCall,
        first_arg_ty: Option<&TyRef>,
        dest_ty: &TyRef,
        dest_local: usize,
        recv: Variable,
        target: usize,
    ) -> Result<bool, LowerError> {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return Ok(false);
        };
        let Some(fd) = self.llbc.fn_by_id(*id) else {
            return Ok(false);
        };
        let np = fd.item_meta.name_path_str();
        let Some(leaf) = np.rsplit("::").next() else {
            return Ok(false);
        };
        if leaf != "as_deref" {
            return Ok(false);
        }
        let receiver_is_option = first_arg_ty.is_some_and(|ty| {
            crate::front::result_exc::tyref_is_option(ty, self.llbc)
                || crate::front::result_exc::tyref_is_option_ref(ty, self.llbc)
        });
        if !receiver_is_option {
            return Ok(false);
        }
        let Some(receiver_ty) = first_arg_ty.and_then(|ty| self.tyref_peel_ref_to_pointee(ty))
        else {
            return Ok(false);
        };
        if tyref_option_of_rust_vec_item_kind(&receiver_ty, self.llbc)
            != Some(majit_ir::rvec::VecItemKind::Ref)
        {
            return Ok(false);
        }
        if !tyref_is_option_of_object_pointer_slice(dest_ty, self.llbc) {
            return Ok(false);
        }
        if !self.tyref_is_niche_option_ptr(dest_ty) {
            return Ok(false);
        }
        let Some(payload) = crate::front::result_exc::tyref_option_payload(dest_ty, self.llbc)
        else {
            return Ok(false);
        };
        let Some(list_root) = object_pointer_gcarray_list_root(&payload, self.llbc) else {
            return Ok(false);
        };
        let (Some(null), Some(header_ty)) = (
            option_of_rust_vec_null(&receiver_ty, self.llbc),
            tyref_option_of_rust_vec_projection(&receiver_ty, self.llbc),
        ) else {
            return Ok(false);
        };
        let null_cast = self.option_niche_null_cast(dest_ty);
        let bb_id = self.emit_bb(mir_bb);
        let kind = crate::model::FunctionGraph::concretetype_of(&recv);
        let word = match kind {
            crate::model::ConcreteType::Signed
            | crate::model::ConcreteType::GcRef
            | crate::model::ConcreteType::Unknown
                if !self.recv_is_ref_input(&recv) || self.recv_is_gc_overlay_field_value(&recv) =>
            {
                // An unstamped phi is the header its arms hold (`flatten.py`
                // `insert_renamings` copies within one kind).
                if kind == crate::model::ConcreteType::Unknown {
                    recv.set_concretetype(Some(rust_vec_header_lltype(
                        header_ty.kind,
                        Some(&header_ty.annotation_item),
                        self.struct_fields,
                        &self.struct_layouts,
                    )));
                }
                recv
            }
            crate::model::ConcreteType::Void => null.push(&mut self.graph, bb_id),
            // `&Option<Vec>` Input is the field address (`RawLoad`).
            _ => {
                let offset = self
                    .graph
                    .push_op_var(bb_id, OpKind::ConstInt(0), true)
                    .expect("ConstInt");
                self.emit_raw_tag_load(mir_bb, recv, offset, crate::layout::target_word_size())
            }
        };
        let header = self
            .recast_option_vec_word(mir_bb, word, &receiver_ty)
            .expect("the receiver's items are one word");
        // A GC parent's inline `Option<Vec>` stores the host cap-niched header;
        // `finish_gc_header_views` rewrites this tag to `cap != None niche`
        // (`rptr.py` `InteriorPtrRepr`: the field follows its parent's storage).
        let disc = self.emit_local_option_vec_tag(mir_bb, header.clone(), &receiver_ty);
        self.close_call_diamond(
            mir_bb,
            target,
            dest_local,
            disc,
            false,
            false,
            std::slice::from_ref(&header),
            &[],
            |this, some_bb, mapped| {
                this.emit_gcarray_from_ref_vec_header(some_bb, mapped[0].clone(), &list_root)
            },
            |this, none_bb, _| emit_niche_null(&mut this.graph, none_bb, None, &null_cast),
        )?;
        Ok(true)
    }

    /// Borrowed Option place behind residual `as_ref` / `take`.
    /// `mem_slot` covers `atomic_ref_place`; a field projection on the
    /// operand is used when Charon passes it directly.
    pub(in crate::front::mir) fn resolved_option_receiver_place(
        &self,
        recv_local: Option<usize>,
        call_args: &[Operand],
    ) -> Option<Place> {
        let place = if let Some(MemSlot::Place(p)) = self.mem_slot(recv_local) {
            p
        } else if let Some(p) = self.resolved_borrow_place(recv_local) {
            p
        } else {
            match call_args.first() {
                Some(Operand::Copy(p) | Operand::Move(p))
                    if !matches!(p.kind, PlaceKind::Local(_)) =>
                {
                    clone_place(p)
                }
                _ => return None,
            }
        };
        Some(self.concrete_borrow_place(place))
    }

    /// `alloc::fmt::format(args)` (the `format!` macro's String producer)
    /// — the call whose `format_args!` argument the #277 recognizer
    /// back-traces.  `write!`/`writeln!` lower to `fmt::Write::write_fmt`
    /// (a `Result`), never `fmt::format`, so the two-segment tail keeps
    /// the match precise.
    pub(in crate::front::mir) fn is_fmt_format_call(&self, reg: &RegularCall) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        self.llbc.fn_by_id(*id).is_some_and(|fd| {
            let np = fd.item_meta.name_path_str();
            let segs: Vec<String> = np.split("::").map(str::to_string).collect();
            fmt_path_ends_with(&segs, &["fmt", "format"])
        })
    }

    /// `fmt::Arguments::from_str(s)` — the no-placeholder `format_args!`
    /// constructor a constant message lowers to (`debug_assert!` /
    /// `assert!` / `panic!` with a literal, and `format!("literal")`).
    /// Its sole argument is the `&'static str` literal itself (an already
    /// string-family value in the lifted model), so the `Arguments` is the
    /// constant string: the caller aliases the destination to that operand
    /// instead of emitting the unregistered ctor.  The result then flows
    /// either to a residualized panic (`Abort` → `RaiseImplicit`) or to
    /// `alloc::fmt::format` (handled by [`Self::traces_to_str_const`]).
    ///
    /// `from_str_nonconst(s) { Arguments::from_str(s) }` is the identical
    /// constructor the compiler emits when the no-placeholder `format_args!`
    /// sits in a non-`const` body (the `#[new]`/setter gateways) — same
    /// `&'static str` argument, same constant-string `Arguments` — so it
    /// takes the same alias.
    pub(in crate::front::mir) fn is_arguments_from_str(&self, reg: &RegularCall) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        // `from_str` is an inherent-impl associated function on
        // `core::fmt::Arguments`, so its `name_path()` carries an `<Impl>`
        // placeholder, not the owner name — resolve the owner the same way
        // `call_target_segments` spells the `["fmt", "Arguments",
        // "from_str"]` `FunctionPath` (via `impl_method_owner_for_fundecl`).
        self.llbc.fn_by_id(*id).is_some_and(|fd| {
            impl_method_owner_for_fundecl(self.llbc, fd).is_some_and(|(owner, leaf)| {
                (leaf == "from_str" || leaf == "from_str_nonconst")
                    && owner.ends_with("fmt::Arguments")
            })
        })
    }

    /// Whether `var` is produced by a `__str_const` synthetic call (a
    /// string literal — see [`Lowering::emit_constant`]), following the
    /// cross-block back-trace.  Used to recognize `alloc::fmt::format`
    /// applied to a constant message (a folded `Arguments::from_str`),
    /// whose render is the constant itself.
    pub(in crate::front::mir) fn traces_to_str_const(&self, var: &Variable) -> bool {
        use crate::model::{CallTarget, OpKind};
        resolve_to_producer_op(&self.graph, var)
            .and_then(|(b, i)| {
                self.graph
                    .blocks
                    .iter()
                    .find(|blk| blk.id == b)
                    .and_then(|blk| blk.operations.get(i))
                    .map(|op| &op.kind)
            })
            .is_some_and(|kind| {
                matches!(
                    kind,
                    OpKind::Call {
                        target: CallTarget::FunctionPath { segments, .. },
                        ..
                    } if segments.first().map(String::as_str) == Some("__str_const")
                )
            })
    }

    /// The blanket `impl<I: Iterator> IntoIterator for I`
    /// (`core::iter::traits::collect`) — its `into_iter(self) -> I`
    /// returns the receiver unchanged, so a `for` desugar's `into_iter`
    /// callsite aliases its argument instead of calling core's identity
    /// body (an unregistered callee).  Container impls
    /// (`Vec`/array/`Range`) live under other module paths, so the exact
    /// path match selects only the reflexive blanket.
    pub(in crate::front::mir) fn is_reflexive_into_iter(&self, reg: &RegularCall) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        self.llbc.fn_by_id(*id).is_some_and(|fd| {
            fd.item_meta.name_path_str() == "core::iter::traits::collect::<Impl>::into_iter"
        })
    }

    /// The concrete container `IntoIterator` impls — `<&[T] as
    /// IntoIterator>::into_iter` and the `Vec` / array forms.  Unlike the
    /// reflexive blanket (`is_reflexive_into_iter`), the receiver type
    /// (the container) differs from the destination (a fresh iterator), so
    /// they cannot be identity-aliased; the caller lowers them to the
    /// `iter` operation on the container instead of an unregistered
    /// `FunctionPath` callee.  `<[T]>::iter` / `iter_mut` take the same
    /// bridge with `fun_decl_id: None`: the FunDecl input is unsubstituted
    /// `&[T]`, which would paint a STR-view receiver as List.
    pub(in crate::front::mir) fn is_concrete_iter_constructor(&self, reg: &RegularCall) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        self.llbc.fn_by_id(*id).is_some_and(|fd| {
            matches!(
                fd.item_meta.name_path_str(),
                "core::slice::iter::<Impl>::into_iter"
                    | "alloc::vec::<Impl>::into_iter"
                    // `core::array::<Impl>` is the `&[T; N]` by-reference
                    // `IntoIterator` (delegates to slice iter); `core::array::
                    // iter::<Impl>` is the by-value `[T; N]` form
                    // (`core/src/array/iter.rs`, yielding owned `T`). Both walk
                    // the same element sequence — an identity on the list model.
                    | "core::array::<Impl>::into_iter"
                    | "core::array::iter::<Impl>::into_iter"
                    // `alloc/src/boxed/iter.rs` — the `Box<[T]>` forms, by
                    // value and by reference; the latter delegates to slice
                    // iter. A boxed slice is the same element sequence as the
                    // slice it owns (`project_struct_field_type` strips the
                    // `Box`), so both walk the receiver's list.
                    | "alloc::boxed::iter::<Impl>::into_iter"
                    | "core::slice::<Impl>::iter"
                    | "core::slice::<Impl>::iter_mut"
            )
        })
    }

    /// `core::str::<Impl>::chars` / `core::str::chars` on a string-family
    /// receiver (`tyref_is_string_family`), including autoderef
    /// `String` → `str`.  Yields Unicode scalars (`Utf8StringIterator`),
    /// so it is not a byte-view identity and not a slice `iter`.
    pub(in crate::front::mir) fn is_str_chars_constructor(
        &self,
        reg: &RegularCall,
        first_arg_ty: Option<&TyRef>,
    ) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        let Some(fd) = self.llbc.fn_by_id(*id) else {
            return false;
        };
        let path = fd.item_meta.name_path_str();
        let leaf = path.rsplit("::").next();
        if leaf != Some("chars") || !path.contains("str") {
            return false;
        }
        first_arg_ty.is_some_and(|ty| tyref_is_string_family(ty, self.llbc))
    }

    /// `core::str::<Impl>::as_ptr` / `core::str::as_ptr` on a
    /// string-family receiver (`tyref_is_string_family` /
    /// `tyref_strips_to_str`).  `as_ptr` contains the substring
    /// `"str"`, so the owner test is a path *segment* `== "str"`.
    pub(in crate::front::mir) fn is_str_as_ptr(
        &self,
        reg: &RegularCall,
        first_arg_ty: Option<&TyRef>,
        const_arg_ty: Option<&TyRef>,
    ) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        let Some(fd) = self.llbc.fn_by_id(*id) else {
            return false;
        };
        let path = fd.item_meta.name_path_str();
        let leaf = path.rsplit("::").next();
        if leaf != Some("as_ptr") || !path.split("::").any(|seg| seg == "str") {
            return false;
        }
        first_arg_ty.or(const_arg_ty).is_some_and(|ty| {
            tyref_is_string_family(ty, self.llbc) || tyref_strips_to_str(ty, self.llbc)
        })
    }

    /// `core::str::<Impl>::len` on a string-family receiver is
    /// `len(s)` = `ll_strlen` (`rstr.py AbstractStringRepr.rtype_len`),
    /// planted as the `__strlen` marker the rtyper adapter and
    /// `jtransform` both lower. Slice/Vec/Wtf8 `len` have their own
    /// arms.
    pub(in crate::front::mir) fn is_str_len(
        &self,
        reg: &RegularCall,
        first_arg_ty: Option<&TyRef>,
        const_arg_ty: Option<&TyRef>,
    ) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        let Some(fd) = self.llbc.fn_by_id(*id) else {
            return false;
        };
        let path = fd.item_meta.name_path_str();
        let leaf = path.rsplit("::").next();
        if leaf != Some("len") || !path.split("::").any(|seg| seg == "str") {
            return false;
        }
        first_arg_ty.or(const_arg_ty).is_some_and(|ty| {
            tyref_is_string_family(ty, self.llbc) || tyref_strips_to_str(ty, self.llbc)
        })
    }

    /// `core::str::<Impl>::contains` / `core::str::contains`.
    /// Distinct from `Range::contains`, slice `contains`, and flag-set
    /// `contains`. The haystack place type is not consulted —
    /// `FMTS.contains(spec)` materialises a `Ref` of the static whose
    /// Dedup id can share a number with a layout node, so
    /// `tyref_is_string_family` is not a reliable gate here.
    pub(in crate::front::mir) fn is_str_contains_call(&self, reg: &RegularCall) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        let Some(fd) = self.llbc.fn_by_id(*id) else {
            return false;
        };
        let path = fd.item_meta.name_path_str();
        core_str_leaf(path) == Some("contains")
    }

    /// `core::str::<Impl>::find` / `core::str::<Impl>::rfind` /
    /// `core::str::find` / `core::str::rfind`. Dedup-id caveat as
    /// [`Self::is_str_contains_call`].
    pub(in crate::front::mir) fn is_str_findlike_call(
        &self,
        reg: &RegularCall,
    ) -> Option<&'static str> {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return None;
        };
        let Some(fd) = self.llbc.fn_by_id(*id) else {
            return None;
        };
        let path = fd.item_meta.name_path_str();
        match core_str_leaf(path) {
            Some("find") => Some("find"),
            Some("rfind") => Some("rfind"),
            _ => None,
        }
    }

    /// `core::str::<Impl>::split_once` / `core::str::<Impl>::rsplit_once` /
    /// `core::str::split_once` / `core::str::rsplit_once`. Dedup-id caveat
    /// as [`Self::is_str_contains_call`]. Returns the RPython find method
    /// (`rstr.py` `rtype_method_find`): `split_once` → `find`
    /// (`ll_find` / `ll_find_char`), `rsplit_once` → `rfind`
    /// (`ll_rfind` / `ll_rfind_char`). The Some payload is
    /// `(s[:i], s[i+len(pat):])` (`ll_stringslice_startstop` /
    /// `ll_stringslice_startonly`); a `char` Pattern is
    /// `rutf8.py unichr_as_utf8`.
    pub(in crate::front::mir) fn is_str_split_once_call(
        &self,
        reg: &RegularCall,
    ) -> Option<&'static str> {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return None;
        };
        let Some(fd) = self.llbc.fn_by_id(*id) else {
            return None;
        };
        let path = fd.item_meta.name_path_str();
        match core_str_leaf(path) {
            Some("split_once") => Some("find"),
            Some("rsplit_once") => Some("rfind"),
            _ => None,
        }
    }

    /// `str::contains`'s `Pattern` generic, monomorphised.  `char` (and
    /// a code-point Variable that rustc still types as `char`) becomes a
    /// UTF-8 string needle; `&str` / `&String` stay a string needle.
    pub(in crate::front::mir) fn str_contains_needle_kind(
        &self,
        reg: &RegularCall,
        second_arg_ty: Option<&TyRef>,
        second_const_arg_ty: Option<&TyRef>,
    ) -> Option<StrContainsNeedleKind> {
        let mut tys: Vec<TyRef> = Vec::new();
        if let Some(ty) = str_contains_pattern_generic(reg, self.llbc) {
            tys.push(ty);
        }
        if let Some(ty) = second_arg_ty {
            tys.push(ty.clone());
        }
        if let Some(ty) = second_const_arg_ty {
            tys.push(ty.clone());
        }
        if tys.iter().any(|ty| tyref_is_char(ty, self.llbc)) {
            return Some(StrContainsNeedleKind::Char);
        }
        if tys
            .iter()
            .any(|ty| tyref_is_string_family(ty, self.llbc) || tyref_strips_to_str(ty, self.llbc))
        {
            return Some(StrContainsNeedleKind::Str);
        }
        // After `str::chars` → utf8iter the live needle is a nonneg
        // SomeInteger code point while the MIR Pattern is still `char`.
        if tys.iter().any(|ty| tyref_is_integer_scalar(ty, self.llbc)) {
            return Some(StrContainsNeedleKind::Char);
        }
        None
    }

    /// `str::find` / `str::rfind` is the flowspace method call
    /// (`getattr(s, 'find'/'rfind')` + `simple_call(needle)`), then the
    /// `Option<usize>` dest is `None` when the RPython result is `-1`
    /// and `Some(res)` otherwise (`rstr.py` `rtype_method_find`). The
    /// method result stays Signed; a usize Some payload is `r_uint`
    /// (`rarithmetic.py` `r_uint`, the same `gen_cast` to Unsigned the
    /// front already does). The needle is always a string needle. A
    /// `char` Pattern becomes a one-code-point UTF-8 string
    /// (`rutf8.py unichr_as_utf8`) as in `strip_prefix` / `contains`;
    /// `&str` / `&String` stay a string needle. Any other Pattern
    /// keeps the residual FunctionPath.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::front::mir) fn try_lower_str_findlike(
        &mut self,
        mir_bb: usize,
        reg: &RegularCall,
        args: &[Variable],
        needle_operand: Option<&Operand>,
        second_arg_ty: Option<&TyRef>,
        second_const_arg_ty: Option<&TyRef>,
        dest_local: usize,
        dest_ty: &TyRef,
        target: usize,
    ) -> Result<bool, LowerError> {
        if args.len() != 2 {
            return Ok(false);
        }
        let Some(method) = self.is_str_findlike_call(reg) else {
            return Ok(false);
        };
        let Some(kind) = self.str_contains_needle_kind(reg, second_arg_ty, second_const_arg_ty)
        else {
            return Ok(false);
        };
        if !crate::front::result_exc::tyref_is_option(dest_ty, self.llbc) {
            return Ok(false);
        }
        let niche = self.tyref_is_niche_option_ptr(dest_ty);
        let tagged_owners = if niche {
            None
        } else {
            match self.resolve_option_dest_owners(dest_ty) {
                Some(owners) => Some(owners),
                None => return Ok(false),
            }
        };
        let needle = match kind {
            StrContainsNeedleKind::Char => {
                self.emit_codepoint_as_utf8(mir_bb, &args[1], needle_operand)?
            }
            StrContainsNeedleKind::Str => args[1].clone(),
        };
        let bb_id = self.emit_bb(mir_bb);
        let idx = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(idx.clone()),
            kind: OpKind::Call {
                target: CallTarget::method(method, Some("str".into())),
                args: crate::model::call_args(vec![args[0].clone(), needle]),
                result_ty: ValueType::Int,
            },
        });
        self.close_find_result_option(
            mir_bb,
            target,
            dest_local,
            dest_ty,
            idx,
            niche,
            tagged_owners,
        )?;
        Ok(true)
    }

    /// `core::str::<Impl>::strip_prefix` / `strip_suffix` and the free
    /// `core::str::{strip_prefix,strip_suffix}` spellings. Returns the
    /// leaf `core_str_leaf` matched. The haystack place type is not
    /// consulted — the same Dedup-id caveat as [`Self::is_str_contains_call`].
    pub(in crate::front::mir) fn is_str_strip_affix(
        &self,
        reg: &RegularCall,
    ) -> Option<&'static str> {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return None;
        };
        let Some(fd) = self.llbc.fn_by_id(*id) else {
            return None;
        };
        let path = fd.item_meta.name_path();
        match core_str_leaf(&path) {
            Some("strip_prefix") => Some("strip_prefix"),
            Some("strip_suffix") => Some("strip_suffix"),
            _ => None,
        }
    }

    /// `str::strip_prefix(s, pat)` is `Some(s[len(pat):])` when
    /// `s.startswith(pat)`, else `None` (`rstr.py` `ll_startswith` +
    /// `ll_stringslice_startonly`). `str::strip_suffix(s, pat)` is
    /// `Some(s[:len(s)-len(pat)])` when `s.endswith(pat)`, else `None`
    /// (`rtype_method_endswith` / `ll_endswith` +
    /// `ll_stringslice_startstop`). A `char` Pattern becomes a
    /// one-code-point UTF-8 string (`rutf8.py unichr_as_utf8`) so the
    /// startswith / endswith pairtype is String+String and `len(pat)` is
    /// `pat.len_utf8()`. Any other Pattern keeps the residual
    /// FunctionPath.
    #[expect(
        clippy::too_many_arguments,
        reason = "Needle typing and dest Option wiring match the contains / from_bytes_checked intercepts"
    )]
    pub(in crate::front::mir) fn try_lower_str_strip_affix(
        &mut self,
        mir_bb: usize,
        reg: &RegularCall,
        args: &[Variable],
        needle_operand: Option<&Operand>,
        second_arg_ty: Option<&TyRef>,
        second_const_arg_ty: Option<&TyRef>,
        dest_local: usize,
        dest_ty: &TyRef,
        target: usize,
    ) -> Result<bool, LowerError> {
        if args.len() != 2 {
            return Ok(false);
        }
        let Some(affix) = self.is_str_strip_affix(reg) else {
            return Ok(false);
        };
        let is_suffix = affix == "strip_suffix";
        let (method, slice_marker) = if is_suffix {
            ("endswith", "__getslice_rangeto")
        } else {
            ("startswith", "__getslice_rangefrom")
        };
        let Some(kind) = self.str_contains_needle_kind(reg, second_arg_ty, second_const_arg_ty)
        else {
            return Ok(false);
        };
        if !crate::front::result_exc::tyref_is_option(dest_ty, self.llbc) {
            return Ok(false);
        }
        let niche = self.tyref_is_niche_option_ptr(dest_ty);
        let tagged_owners = if niche {
            None
        } else {
            match self.resolve_option_dest_owners(dest_ty) {
                Some(owners) => Some(owners),
                None => return Ok(false),
            }
        };
        let some_vsid = self.stamp_variant_vsid(dest_ty, "Some")?;
        let none_vsid = self.stamp_variant_vsid(dest_ty, "None")?;
        let needle = match kind {
            StrContainsNeedleKind::Char => {
                self.emit_codepoint_as_utf8(mir_bb, &args[1], needle_operand)?
            }
            StrContainsNeedleKind::Str => args[1].clone(),
        };
        let bb_id = self.emit_bb(mir_bb);
        let disc = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(disc.clone()),
            kind: OpKind::Call {
                target: CallTarget::method(method, Some("str".into())),
                args: crate::model::call_args(vec![args[0].clone(), needle.clone()]),
                result_ty: ValueType::Bool,
            },
        });
        let option_owner = tagged_owners.as_ref().map(|(o, _, _)| o.clone());
        let some_owner = tagged_owners.as_ref().map(|(_, s, _)| s.clone());
        let payload_ty = tagged_owners
            .as_ref()
            .map(|(_, _, t)| t.clone())
            .unwrap_or(ValueType::Str);
        let haystack = args[0].clone();
        let mut suffix_fixup: Option<StripSuffixGeFixup> = None;
        self.close_call_diamond(
            mir_bb,
            target,
            dest_local,
            disc,
            niche,
            false,
            &[haystack, needle],
            &[],
            |this, some_bb, mapped| {
                let hay = mapped[0].clone();
                let pat = mapped[1].clone();
                let plen = emit_str_marker_call(
                    &mut this.graph,
                    some_bb,
                    "__strlen",
                    vec![pat],
                    ValueType::Int,
                );
                let (arm_bb, hay, bound) = if is_suffix {
                    let hlen = emit_str_marker_call(
                        &mut this.graph,
                        some_bb,
                        "__strlen",
                        vec![hay.clone()],
                        ValueType::Int,
                    );
                    let stop = this
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    this.graph
                        .block_mut(some_bb)
                        .operations
                        .push(SpaceOperation {
                            result: Some(stop.clone()),
                            kind: OpKind::BinOp {
                                op: "sub".to_string(),
                                lhs: hlen,
                                rhs: plen,
                                result_ty: ValueType::Int,
                            },
                        });
                    // `stop = len(s) - len(pat)`; `sub` drops `nonneg`
                    // (`binaryop.py` integer `sub`). `endswith` being
                    // true implies `stop >= 0`, but that is not
                    // knowntypedata on `stop`: `splice_assert_stop_nonneg`.
                    let zero = this
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Signed);
                    this.graph
                        .block_mut(some_bb)
                        .operations
                        .push(SpaceOperation {
                            result: Some(zero.clone()),
                            kind: OpKind::ConstInt(0),
                        });
                    let ge_disc = this
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    this.graph
                        .block_mut(some_bb)
                        .operations
                        .push(SpaceOperation {
                            result: Some(ge_disc.clone()),
                            kind: OpKind::BinOp {
                                op: "ge".to_string(),
                                lhs: stop.clone(),
                                rhs: zero,
                                result_ty: ValueType::Bool,
                            },
                        });
                    let some_inputs = this.graph.block(some_bb).inputargs.clone();
                    let mut ok_sources = some_inputs.clone();
                    ok_sources.push(stop);
                    let (ok_bb, ok_inputs) =
                        this.graph.create_block_with_arg_vars(ok_sources.len());
                    for (src, dst) in ok_sources.iter().zip(ok_inputs.iter()) {
                        copy_concretetype(src, dst);
                    }
                    let hay_on_ok = some_inputs
                        .iter()
                        .position(|v| v == &hay)
                        .map(|i| ok_inputs[i].clone())
                        .expect("hay is a some-arm extra");
                    stamp_as_rstr_str(&hay_on_ok);
                    let stop_on_ok = ok_inputs
                        .last()
                        .expect("stop is the last ok-arm inputarg")
                        .clone();
                    suffix_fixup = Some(StripSuffixGeFixup {
                        some_bb,
                        ok_bb,
                        ge_disc,
                        ok_sources,
                        some_inputs,
                        ok_inputs,
                    });
                    (ok_bb, hay_on_ok, stop_on_ok)
                } else {
                    (some_bb, hay, plen)
                };
                let sliced = emit_str_marker_call(
                    &mut this.graph,
                    arm_bb,
                    slice_marker,
                    vec![hay, bound],
                    ValueType::Str,
                );
                stamp_as_rstr_str(&sliced);
                if niche {
                    sliced
                } else {
                    crate::front::option_variant::emit_option_variant(
                        &mut this.graph,
                        arm_bb,
                        option_owner.as_ref().expect("tagged Option owner"),
                        1,
                        Some((
                            some_owner.as_ref().expect("tagged Some owner").as_str(),
                            sliced,
                            payload_ty.clone(),
                        )),
                        some_vsid,
                    )
                }
            },
            |this, none_bb, _| {
                if niche {
                    let cast = this.option_niche_null_cast(dest_ty);
                    this.graph.push_niche_null(none_bb, cast.as_ref())
                } else {
                    crate::front::option_variant::emit_option_variant(
                        &mut this.graph,
                        none_bb,
                        option_owner.as_ref().expect("tagged Option owner"),
                        0,
                        None,
                        none_vsid,
                    )
                }
            },
        )?;
        if let Some(fixup) = suffix_fixup {
            self.splice_assert_stop_nonneg(fixup);
        }
        Ok(true)
    }

    /// `assert end >= 0` of `descr_removesuffix` (`stringmethods.py`) in the
    /// `endswith` arm: the true link of the test marks `stop` `nonneg=True`
    /// (`binaryop.py` `_compare_helper`), and the false one raises. The
    /// exception is built by `exc_from_raise`, as for every `assert`
    /// statement; `remove_assertion_errors` deletes only a link that raises
    /// the constant class.
    fn splice_assert_stop_nonneg(&mut self, fixup: StripSuffixGeFixup) {
        let StripSuffixGeFixup {
            some_bb,
            ok_bb,
            ge_disc,
            ok_sources,
            some_inputs,
            ok_inputs,
        } = fixup;
        let exit = self
            .graph
            .block(some_bb)
            .exits
            .first()
            .cloned()
            .expect("strip_suffix some arm goto");
        let ok_args: Vec<Variable> = exit
            .args
            .iter()
            .map(|arg| {
                let v = arg.expect_variable();
                some_inputs
                    .iter()
                    .position(|s| s == v)
                    .map(|i| ok_inputs[i].clone())
                    .unwrap_or_else(|| v.clone())
            })
            .collect();
        let (fail_bb, _) = self.graph.create_block_with_arg_vars(0);
        crate::front::exc_from_raise::lower_exc_from_raise(
            &mut self.graph,
            fail_bb,
            "AssertionError",
            Vec::new(),
        );
        self.graph
            .set_branch(some_bb, ge_disc, ok_bb, ok_sources, fail_bb, Vec::new());
        self.graph.set_goto(ok_bb, exit.target, ok_args);
    }

    /// `str::split_once(s, pat)` / `str::rsplit_once(s, pat)` is
    /// `Some((s[:i], s[i+len(pat):]))` when `i = s.find(pat)` /
    /// `s.rfind(pat)` satisfies `i >= 0`, else `None` (`rstr.py`
    /// `rtype_method_find` / `ll_find_char` / `ll_rfind_char` /
    /// `ll_stringslice_startstop` / `ll_stringslice_startonly`). The
    /// `ge` against 0 is what `binaryop.py` `_compare_helper` uses to
    /// mark `i` `nonneg=True` on the true branch, so `s[:i]` has a
    /// proven non-negative stop. A `char` Pattern becomes a
    /// one-code-point UTF-8 string (`rutf8.py unichr_as_utf8`) so the
    /// find pairtype is String+String and `len(pat)` is
    /// `pat.len_utf8()`. Any other Pattern keeps the residual
    /// FunctionPath.
    #[expect(
        clippy::too_many_arguments,
        reason = "Needle typing and dest Option wiring match the findlike / strip_prefix intercepts"
    )]
    pub(in crate::front::mir) fn try_lower_str_split_once(
        &mut self,
        mir_bb: usize,
        reg: &RegularCall,
        args: &[Variable],
        needle_operand: Option<&Operand>,
        second_arg_ty: Option<&TyRef>,
        second_const_arg_ty: Option<&TyRef>,
        dest_local: usize,
        dest_ty: &TyRef,
        target: usize,
    ) -> Result<bool, LowerError> {
        if args.len() != 2 {
            return Ok(false);
        }
        let Some(method) = self.is_str_split_once_call(reg) else {
            return Ok(false);
        };
        let Some(kind) = self.str_contains_needle_kind(reg, second_arg_ty, second_const_arg_ty)
        else {
            return Ok(false);
        };
        if !crate::front::result_exc::tyref_is_option(dest_ty, self.llbc) {
            return Ok(false);
        }
        if self.tyref_is_niche_option_ptr(dest_ty) {
            return Ok(false);
        }
        let Some((option_owner, some_owner, payload_value_ty)) =
            self.resolve_option_dest_owners(dest_ty)
        else {
            return Ok(false);
        };
        let Some(payload_tuple_ty) = self.tyref_option_payload_tyref(dest_ty) else {
            return Ok(false);
        };
        let Some(elem0) = tyref_tuple_element(&payload_tuple_ty, 0, self.llbc) else {
            return Ok(false);
        };
        let Some(elem1) = tyref_tuple_element(&payload_tuple_ty, 1, self.llbc) else {
            return Ok(false);
        };
        if tyref_tuple_element(&payload_tuple_ty, 2, self.llbc).is_some() {
            return Ok(false);
        }
        let kind_json = serde_json::json!({ "Tuple": serde_json::Value::Null });
        let AggregateShape::Ctor(ctor) = self.aggregate_shape(&kind_json, &payload_tuple_ty, 2)?
        else {
            return Ok(false);
        };
        let some_vsid = self.stamp_variant_vsid(dest_ty, "Some")?;
        let none_vsid = self.stamp_variant_vsid(dest_ty, "None")?;
        let needle = match kind {
            StrContainsNeedleKind::Char => {
                self.emit_codepoint_as_utf8(mir_bb, &args[1], needle_operand)?
            }
            StrContainsNeedleKind::Str => args[1].clone(),
        };
        let bb_id = self.emit_bb(mir_bb);
        let idx = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(idx.clone()),
            kind: OpKind::Call {
                target: CallTarget::method(method, Some("str".into())),
                args: crate::model::call_args(vec![args[0].clone(), needle.clone()]),
                result_ty: ValueType::Int,
            },
        });
        let zero = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Signed);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(zero.clone()),
            kind: OpKind::ConstInt(0),
        });
        let found = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(found.clone()),
            kind: OpKind::BinOp {
                op: "ge".to_string(),
                lhs: idx.clone(),
                rhs: zero,
                result_ty: ValueType::Bool,
            },
        });
        let haystack = args[0].clone();
        self.close_call_diamond(
            mir_bb,
            target,
            dest_local,
            found,
            false,
            false,
            &[haystack, needle, idx],
            &[],
            |this, some_bb, mapped| {
                let hay = mapped[0].clone();
                let pat = mapped[1].clone();
                let i = mapped[2].clone();
                let head = this
                    .graph
                    .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                stamp_as_rstr_str(&head);
                this.graph
                    .block_mut(some_bb)
                    .operations
                    .push(SpaceOperation {
                        result: Some(head.clone()),
                        kind: OpKind::Call {
                            target: CallTarget::FunctionPath {
                                segments: vec!["__getslice_rangeto".to_string()],
                                resolved_path: None,
                                fun_decl_id: None,
                                specialization: crate::parse::GraphSpecialization::Regular,
                                generic_rust_args: Vec::new(),
                                is_closure_body: false,
                            },
                            args: crate::model::call_args(vec![hay.clone(), i.clone()]),
                            result_ty: ValueType::Str,
                        },
                    });
                let plen = this
                    .graph
                    .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                this.graph
                    .block_mut(some_bb)
                    .operations
                    .push(SpaceOperation {
                        result: Some(plen.clone()),
                        kind: OpKind::Call {
                            target: CallTarget::FunctionPath {
                                segments: vec!["__strlen".to_string()],
                                resolved_path: None,
                                fun_decl_id: None,
                                specialization: crate::parse::GraphSpecialization::Regular,
                                generic_rust_args: Vec::new(),
                                is_closure_body: false,
                            },
                            args: crate::model::call_args(vec![pat]),
                            result_ty: ValueType::Int,
                        },
                    });
                let start = this
                    .graph
                    .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                this.graph
                    .block_mut(some_bb)
                    .operations
                    .push(SpaceOperation {
                        result: Some(start.clone()),
                        kind: OpKind::BinOp {
                            op: "add".to_string(),
                            lhs: i,
                            rhs: plen,
                            result_ty: ValueType::Int,
                        },
                    });
                let tail = this
                    .graph
                    .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                stamp_as_rstr_str(&tail);
                this.graph
                    .block_mut(some_bb)
                    .operations
                    .push(SpaceOperation {
                        result: Some(tail.clone()),
                        kind: OpKind::Call {
                            target: CallTarget::FunctionPath {
                                segments: vec!["__getslice_rangefrom".to_string()],
                                resolved_path: None,
                                fun_decl_id: None,
                                specialization: crate::parse::GraphSpecialization::Regular,
                                generic_rust_args: Vec::new(),
                                is_closure_body: false,
                            },
                            args: crate::model::call_args(vec![hay, start]),
                            result_ty: ValueType::Str,
                        },
                    });
                let tuple = this.emit_tuple_ctor_with_typed_fields(
                    some_bb,
                    &ctor,
                    &[head, tail],
                    &[elem0, elem1],
                );
                crate::front::option_variant::emit_option_variant(
                    &mut this.graph,
                    some_bb,
                    &option_owner,
                    1,
                    Some((&some_owner, tuple, payload_value_ty)),
                    some_vsid,
                )
            },
            |this, none_bb, _| {
                crate::front::option_variant::emit_option_variant(
                    &mut this.graph,
                    none_bb,
                    &option_owner,
                    0,
                    None,
                    none_vsid,
                )
            },
        )?;
        Ok(true)
    }

    /// `<[T]>::len` / `Vec::len` — the container element count.  Lowered
    /// to the `__len` operation so the receiver's list annotation
    /// supplies the length through the rtyper's `len` op, the same
    /// routing [`is_concrete_iter_constructor`] gives the container
    /// `iter`.
    ///
    /// The length-prefixed container `IntArray`
    /// (`pyre-object/src/int_array.rs`) exposes the same
    /// inherent `len()` whose body reads the LIST `length` word
    /// (`rlist.py` `("length", Signed)`).  The receiver is the
    /// `{ block, len }` struct, not a `SomeList`, so the read is that
    /// field ([`Self::typed_array_len_owner`]), not `ListRepr.rtype_len`.
    /// Entering the body dead-ends at `AtomicUsize::load`; recognising
    /// the call emits a `FieldRead` of `len`
    /// (`jtransform.py` `_handle_list_call` `list.int_len`).
    ///
    /// `FixedObjectArray::len` is *not* here: it goes to [`OpKind::ArrayLen`]
    /// via [`Self::is_object_array_len`], because its receiver is the
    /// virtualizable array and a `__len` call would pass that array as a
    /// call argument. `Vec::len` stays here: `rlist.ll_length` reads
    /// `l.length`, and a field named `"len"` is not that attribute.
    ///
    /// The FunDecl path is the container (`alloc::vec::<Impl>::len` /
    /// `IntArray`). `rordereddict::RDict::len` is a
    /// different declaration, so it cannot take this arm;
    /// `rordereddict.rtype_len` / `ll_dict_len` records
    /// `d.num_live_items` from its own body.
    pub(in crate::front::mir) fn is_container_len(&self, reg: &RegularCall) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        self.llbc.fn_by_id(*id).is_some_and(|fd| {
            matches!(
                fd.item_meta.name_path_str(),
                "alloc::vec::<Impl>::len" | "pyre_object::int_array::<Impl>::len"
            )
        })
    }

    /// `Vec::is_empty` — `len(l) == 0` (`rlist.py` `ll_length`). RPython
    /// has no `is_empty` callee; `not l` / `len(l) == 0` is that length
    /// read compared with zero. Residual `alloc::vec::<Impl>::is_empty`
    /// would share one unique graph across `SomeList` and `SomeRustVec`
    /// receivers. `<[T]>::is_empty` is [`Self::is_slice_is_empty`].
    pub(in crate::front::mir) fn is_container_is_empty(&self, reg: &RegularCall) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        self.llbc
            .fn_by_id(*id)
            .is_some_and(|fd| fd.item_meta.name_path_str() == "alloc::vec::<Impl>::is_empty")
    }

    /// `Vec::set_len(v, n)` — `l.length = n` (`ll_set_length`).
    pub(in crate::front::mir) fn is_vec_set_len(&self, reg: &RegularCall) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        self.llbc.fn_by_id(*id).is_some_and(|fd| {
            let np = fd.item_meta.name_path_str();
            np.rsplit("::").next() == Some("set_len")
                && np.split("::").any(|seg| seg == "vec" || seg == "Vec")
        })
    }

    /// `items_block_capacity` — the `ItemsBlock` capacity header read,
    /// `len(l.items)` of the GcArray.
    pub(in crate::front::mir) fn is_items_block_capacity(&self, reg: &RegularCall) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        self.llbc.fn_by_id(*id).is_some_and(|fd| {
            fd.item_meta.name_path_str() == "pyre_object::object_array::items_block_capacity"
        })
    }

    /// Object-strategy `ListStrategy.unerase` of an `ItemsBlock`
    /// (`rerased.py`). The field stays erased; the use site narrows it
    /// to the type-derived items list (`rlist.py` `ll_setitem_fast`).
    pub(in crate::front::mir) fn unerase_object_strategy_items_block(
        &mut self,
        bb_id: BlockId,
        block: Variable,
        root: &str,
    ) -> Variable {
        self.narrow_value_to_instance_root(bb_id, block.into(), root)
            .as_variable()
            .expect("ListStrategy.unerase of object items stays a Variable")
            .clone()
    }

    /// `items_block_items_base` — the `ItemsBlock` items pointer. On a
    /// fixed list the operand is already that array (`ll_fixed_items`).
    pub(in crate::front::mir) fn is_items_block_items_base(&self, reg: &RegularCall) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        self.llbc.fn_by_id(*id).is_some_and(|fd| {
            fd.item_meta.name_path_str() == "pyre_object::object_array::items_block_items_base"
        })
    }

    /// The operand's lowleveltype is a fixed-list GcArray
    /// (`[*mut PyObject]` / `FixedObjectArray`), so `len` of it is
    /// `ll_fixed_length`. Follows copies to the producing place; the
    /// decision is [`type_spelling_is_fixed_object_array`] on that
    /// place's published type, not the field it was read from.
    pub(in crate::front::mir) fn local_is_fixed_object_array(
        &self,
        mut local: usize,
    ) -> Result<bool, LowerError> {
        for _ in 0..8 {
            let mut producers = 0usize;
            let mut followed: Option<usize> = None;
            let mut is_fixed = false;
            for (bb_idx, bb) in self.body.body().iter().enumerate() {
                if !self.forward_reached[bb_idx] {
                    continue;
                }
                for stmt in &bb.statements {
                    let Ok(StmtKind::Assign(place, rvalue)) = stmt.stmt_kind_ref() else {
                        continue;
                    };
                    if !matches!(&place.kind, PlaceKind::Local(i) if *i as usize == local) {
                        continue;
                    }
                    producers += 1;
                    let Rvalue::Use(Operand::Copy(src) | Operand::Move(src), _) = rvalue else {
                        continue;
                    };
                    if let PlaceKind::Local(i) = &src.kind {
                        followed = Some(*i as usize);
                    } else if self.place_lowlevel_is_fixed_object_array(src)? {
                        is_fixed = true;
                    }
                }
            }
            if producers != 1 {
                return Ok(false);
            }
            if is_fixed {
                return Ok(true);
            }
            match followed {
                Some(next) => local = next,
                None => return Ok(false),
            }
        }
        Ok(false)
    }

    /// Published lowleveltype of `place`. A field uses
    /// [`published_struct_field_layout`]; any other place uses its own
    /// layout spelling.
    pub(in crate::front::mir) fn place_lowlevel_is_fixed_object_array(
        &self,
        place: &Place,
    ) -> Result<bool, LowerError> {
        let spelling = if let PlaceKind::Projection(base, ProjectionElem::Tagged(field)) =
            &place.kind
            && let Some(payload) = field.as_object().and_then(|obj| obj.get("Field"))
            && let Some((_, name, ty, _, _)) = self.resolve_adt_field(&base.ty, payload)?
            && let Some(type_path) = self.field_decl_path(&base.ty)
        {
            let owner_is_closure_env = self
                .field_base_adt(&base.ty)
                .and_then(type_decl_ref_adt_id)
                .and_then(|id| self.llbc.type_by_id(id))
                .is_some_and(type_decl_is_closure_env);
            published_struct_field_layout(
                &type_path,
                &name,
                &ty,
                owner_is_closure_env,
                self.llbc,
                self.gc_struct_ids,
                &self.raw_alloc_flavor_structs,
                no_tombstoned_leaves(),
                self.struct_fields,
            )
        } else {
            tyref_to_field_layout_string(
                &place.ty,
                self.llbc,
                self.gc_struct_ids,
                &self.raw_alloc_flavor_structs,
                self.struct_fields,
            )
        };
        Ok(type_spelling_is_fixed_object_array(&spelling))
    }

    pub(in crate::front::mir) fn field_decl_path(&self, base_ty: &TyRef) -> Option<String> {
        let type_id = type_decl_ref_adt_id(self.field_base_adt(base_ty)?)?;
        Some(self.llbc.type_by_id(type_id)?.item_meta.name_path())
    }

    /// `FixedObjectArray::len` (`pyre-object/src/object_array.rs`) — the
    /// `PyFrame.locals_cells_stack_w` `Ptr(GcArray(PyObjectRef))` accessor.
    /// Its body reads the array's own length header, so the call *is*
    /// `arraylen_gc`; see the `ArrayLen` emission site for why this one
    /// cannot share `is_container_len`'s `__len` routing.
    pub(in crate::front::mir) fn is_object_array_len(&self, reg: &RegularCall) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        self.llbc.fn_by_id(*id).is_some_and(|fd| {
            fd.item_meta.name_path_str() == "pyre_object::object_array::<Impl>::len"
        })
    }

    /// Owner leaf of `IntArray::len` — the
    /// LIST `length` field (`rlist.py` `GcStruct("list", ("length", Signed),
    /// …)`).  `None` for `Vec::len`, which stays on `__len`.
    pub(in crate::front::mir) fn typed_array_len_owner(
        &self,
        reg: &RegularCall,
    ) -> Option<&'static str> {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return None;
        };
        match self.llbc.fn_by_id(*id)?.item_meta.name_path_str() {
            "pyre_object::int_array::<Impl>::len" => Some("IntArray"),
            _ => None,
        }
    }

    pub(in crate::front::mir) fn alias_dest_to_arg0(
        &mut self,
        dest_local: usize,
        arg: Variable,
        inherit_byte_view: bool,
    ) {
        if inherit_byte_view {
            if !self.string_byte_view_locals.contains(&dest_local) {
                self.string_byte_view_locals.push(dest_local);
            }
        } else {
            self.string_byte_view_locals
                .retain(|&local| local != dest_local);
        }
        self.local_var[dest_local] = Some(LocalValue::One(arg));
    }

    pub(in crate::front::mir) fn alias_dest_to_arg0_inherit(
        &mut self,
        dest_local: usize,
        arg: Variable,
        arg_locals: &[Option<usize>],
    ) {
        let inherit = arg_locals
            .first()
            .copied()
            .flatten()
            .is_some_and(|local| self.string_byte_view_locals.contains(&local));
        self.alias_dest_to_arg0(dest_local, arg, inherit);
    }

    /// `&str` / `str` view of `arg`. An already-STR word is identity
    /// (`rstr.py` one string type). A rust-heap `{cap, ptr, len}` header is
    /// not `Ptr(STR)`: `Repr.rtype_str` copies it (`UnaryOp str` →
    /// `jit_ll_str_from_rust_string`) so a later residual `&str` trampoline
    /// (`codepoints_in_utf8`) rebuilds via `rstr_payload` from the same
    /// lltype. Prefer the SSA interpolant. A loop-carried borrow may not have
    /// an emitted incoming link yet; there the `String` TyRef is sufficient
    /// only while the value is not already `Ptr(STR)`. A marked exception
    /// field has that concrete type and remains identity.
    ///
    /// Framestate Pass 1 lowers a use before Pass 2 fills link args
    /// (`framestate.py` `_copy`), so the interpolant's inputarg walk sees
    /// empty placeholders. [`Self::copied_input_is_rust_heap_string`]
    /// follows the same pairing Pass 2 writes.
    pub(in crate::front::mir) fn bind_str_view_of_receiver(
        &mut self,
        dest_local: usize,
        arg: Variable,
        arg_ty: Option<&TyRef>,
        arg_locals: &[Option<usize>],
        dest_ty: &TyRef,
        bb_id: crate::model::BlockId,
    ) {
        let dest_is_str =
            tyref_strips_to_str(dest_ty, self.llbc) || tyref_is_string_value(dest_ty, self.llbc);
        let typed_heap_string = arg_ty.is_some_and(|ty| tyref_is_rust_heap_string(ty, self.llbc))
            && arg.concretetype().as_ref()
                != Some(&*crate::translator::rtyper::lltypesystem::rstr::STRPTR);
        if dest_is_str
            && (typed_heap_string
                || crate::front::mir::interpolant_is_rust_heap_string(&self.graph, &arg)
                || self.copied_input_is_rust_heap_string(&arg))
        {
            let res = self
                .graph
                .alloc_value_var_with_type(crate::model::ConcreteType::GcRef);
            stamp_as_rstr_str(&res);
            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: Some(res.clone()),
                kind: OpKind::UnaryOp {
                    op: "str".to_string(),
                    operand: arg,
                    result_ty: ValueType::Str,
                },
            });
            self.string_byte_view_locals
                .retain(|&local| local != dest_local);
            self.local_var[dest_local] = Some(LocalValue::One(res));
        } else {
            self.alias_dest_to_arg0_inherit(dest_local, arg, arg_locals);
        }
    }

    /// Follow `FrameState.copy` identities (`input_copied_from`) to a
    /// rust-heap `String` producer. Any origin that satisfies
    /// [`crate::front::mir::strformat::producer_is_rust_heap_string`] is
    /// `Repr.rtype_str` (`rstr.py` one string type).
    fn copied_input_is_rust_heap_string(&self, arg: &Variable) -> bool {
        let mut id = arg.id();
        let mut visited: Vec<u64> = Vec::new();
        for _ in 0..65 {
            if visited.contains(&id) {
                return false;
            }
            visited.push(id);
            let Some(next) = self.input_copied_from.get(id) else {
                return false;
            };
            id = next;
            let Some(origin) = graph_var_with_id(&self.graph, id) else {
                continue;
            };
            if crate::front::mir::strformat::producer_is_rust_heap_string(&self.graph, &origin) {
                return true;
            }
        }
        false
    }

    pub(in crate::front::mir) fn operand_is_string_byte_view(&self, op: &Operand) -> bool {
        match op {
            Operand::Copy(place) | Operand::Move(place) => self
                .string_byte_view_locals
                .iter()
                .any(|&local| place_references_local(place, local)),
            Operand::Const(_) => false,
        }
    }

    /// Length word already in this frame for window data `data`, or a
    /// FatLen sibling of the FatData / `cast_int_to_ptr` producer.
    /// Window length is `rffi.get_nonmovingbuffer`'s integer
    /// (`jtransform.py` `rewrite_op_getarraysize` is the GcArray rewrite).
    pub(in crate::front::mir) fn window_len_of_data_word(
        &mut self,
        bb_id: BlockId,
        data: &Variable,
    ) -> Option<Variable> {
        if let Some(len) = self.window_len_companion(data) {
            return Some(len);
        }
        if let Some(len) = self.fat_component(bb_id, data, crate::model::VecFieldPart::FatLen) {
            return Some(len);
        }
        if let Some(len) =
            self.window_fat_component(bb_id, data, crate::model::VecFieldPart::FatLen)
        {
            return Some(len);
        }
        if let Some((owner, field)) = crate::front::mir::vec_buf_length_field(&self.graph, data) {
            let len = self
                .graph
                .alloc_value_var_with_type(crate::model::ConcreteType::Signed);
            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: Some(len.clone()),
                kind: OpKind::FieldRead {
                    base: owner,
                    field,
                    ty: ValueType::Int,
                    pure: false,
                },
            });
            return Some(len);
        }
        let owner = self.fat_owner_of_window_data(data)?;
        if let Some(len) = self.window_len_companion(&owner) {
            return Some(len);
        }
        let len = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Signed);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(len.clone()),
            kind: OpKind::FieldRead {
                base: owner,
                field: FieldDescriptor::new("len", None)
                    .with_vec_part(crate::model::VecFieldPart::FatLen)
                    .with_owner_declared_gc(Some(false)),
                ty: ValueType::Int,
                pure: false,
            },
        });
        Some(len)
    }

    /// Fat SSA whose data word is `data` (a FatData read, or CCHARP from
    /// `cast_int_to_ptr` of one).
    fn fat_owner_of_window_data(&self, data: &Variable) -> Option<Variable> {
        let mut current = data.clone();
        let mut visited: Vec<u64> = Vec::new();
        for _ in 0..8 {
            if visited.contains(&current.id()) {
                return None;
            }
            visited.push(current.id());
            if let Some(orig) = self.cast_ptr_to_int_src.get(&current) {
                current = orig.clone();
                continue;
            }
            let (block_id, idx) = crate::front::mir::resolve_to_producer_op(&self.graph, &current)?;
            let op = self
                .graph
                .blocks
                .iter()
                .find(|block| block.id == block_id)
                .and_then(|block| block.operations.get(idx))?;
            match &op.kind {
                OpKind::UnaryOp {
                    op: name, operand, ..
                } if name == "same_as" => {
                    current = operand.clone();
                }
                OpKind::FieldRead { base, field, .. }
                    if field.vec_part == Some(crate::model::VecFieldPart::FatData) =>
                {
                    return Some(base.clone());
                }
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    args,
                    ..
                } if segments.last().map(String::as_str) == Some("cast_int_to_ptr")
                    || segments.last().map(String::as_str) == Some("cast_ptr_to_int") =>
                {
                    let src = args
                        .iter()
                        .rev()
                        .find_map(crate::model::LinkArg::as_variable)?;
                    current = src.clone();
                }
                _ => return None,
            }
        }
        None
    }

    /// Length of a slice that is not a fat `Box<[T]>` field. A string-byte
    /// view is `__strlen`; a list view is `__len`; a window data word is
    /// the pair length (`rffi.get_nonmovingbuffer`); a declared
    /// virtualizable array is `arraylen_vable` (the field read must be
    /// unmarked); every other slice is `ArrayLen` (`jtransform.py`
    /// `rewrite_op_getarraysize`).
    pub(in crate::front::mir) fn emit_slice_len(
        &mut self,
        bb_id: BlockId,
        base: &Variable,
        is_string_byte_view: bool,
        is_list_view: bool,
        array_type_id: Option<String>,
    ) -> Result<Variable, LowerError> {
        self.release_declared_vable_array_address(base);
        // Object-pointer slices keep `ArrayLen` of the `[PyObject]`
        // GcArray (`slice_object_array_type_id`). A CCHARP / FatData
        // receiver is the window data word.
        if !is_string_byte_view && !is_list_view && array_type_id.is_none() {
            if let Some(len) = self.window_len_of_data_word(bb_id, base) {
                return Ok(len);
            }
            // Leftover F1 data is Address (`history.py` `getkind` →
            // `'int'`). `arraylen_gc` is a GcArray header read
            // (`jtransform.py` `rewrite_op_getarraysize`).
            if crate::model::FunctionGraph::concretetype_of(base)
                == crate::model::ConcreteType::Signed
            {
                return Err(LowerError::Unsupported(format!(
                    "block {bb_id:?}: leftover F1 length without a length word"
                )));
            }
        }
        let res = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Signed);
        let kind = if is_string_byte_view {
            OpKind::Call {
                target: CallTarget::FunctionPath {
                    segments: vec!["__strlen".to_string()],
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    is_closure_body: false,
                    specialization: crate::parse::GraphSpecialization::Regular,
                },
                args: crate::model::call_args(vec![base.clone()]),
                result_ty: ValueType::Int,
            }
        } else if is_list_view {
            OpKind::Call {
                target: CallTarget::FunctionPath {
                    segments: vec!["__len".to_string()],
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    is_closure_body: false,
                    specialization: crate::parse::GraphSpecialization::Regular,
                },
                args: crate::model::call_args(vec![base.clone()]),
                result_ty: ValueType::Int,
            }
        } else {
            // `<[PyObject]>::len` sees the list (`AbstractListRepr.rtype_len`),
            // so an object-pointer slice base narrows to the list root.
            let base = if array_type_id.is_some() {
                self.narrow_value_to_instance_root(
                    bb_id,
                    crate::model::LinkArg::Value(base.clone()),
                    "[PyObject]",
                )
                .as_variable()
                .expect("an object-pointer slice base stays a Variable")
                .clone()
            } else {
                base.clone()
            };
            OpKind::ArrayLen {
                base,
                array_type_id,
                array: None,
                nolength: false,
                gckind: crate::model::ArrayGcKind::Gc,
            }
        };
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(res.clone()),
            kind,
        });
        Ok(res)
    }

    /// ARRAY identity of a `<[T]>::len` / `is_empty` receiver whose `T` is
    /// an object pointer. Every other slice keeps the identity-less length
    /// read. The identity string itself comes from [`slice_array_type_id`].
    pub(in crate::front::mir) fn slice_object_array_type_id(
        &self,
        reg: &RegularCall,
    ) -> Option<String> {
        self.slice_swap_elem_tyref(reg)
            .is_some_and(|ty| output_type_is_objectptr(&ty, self.llbc))
            .then(|| {
                slice_array_type_id("*mut PyObject")
                    .expect("object-pointer slice names the object gcarray")
            })
    }

    pub(in crate::front::mir) fn is_slice_len(&self, reg: &RegularCall) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        self.llbc
            .fn_by_id(*id)
            .is_some_and(|fd| fd.item_meta.name_path_str() == "core::slice::<Impl>::len")
    }

    pub(in crate::front::mir) fn is_slice_is_empty(&self, reg: &RegularCall) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        self.llbc
            .fn_by_id(*id)
            .is_some_and(|fd| fd.item_meta.name_path_str() == "core::slice::<Impl>::is_empty")
    }

    /// [`u8_slice_eq_call`] that is not already `ll_streq`: two STR views
    /// are one word each and compare as strings.
    pub(in crate::front::mir) fn u8_window_eq_call(
        &self,
        reg: &RegularCall,
        args: &[Operand],
    ) -> Option<bool> {
        let negate = u8_slice_eq_call(reg, args, self.llbc)?;
        (!args.iter().all(|op| self.operand_is_string_byte_view(op))).then_some(negate)
    }

    /// Both words of one side of [`Self::u8_window_eq_call`]. An owner
    /// converted to a raw pointer here is pushed on `owners`.
    fn u8_window_eq_operand(
        &mut self,
        mir_bb: usize,
        op: &Operand,
        owners: &mut Vec<Variable>,
    ) -> Result<(Variable, Variable), LowerError> {
        let (ptr, len) = if let Some(words) = self.pair_or_window_operand(mir_bb, op)? {
            words
        } else if self.operand_is_string_byte_view(op) {
            let owner = self.resolve_operand(mir_bb, op.clone())?;
            owners.push(owner.clone());
            self.owner_to_window(mir_bb, owner, operand_tyref(op))?
        } else if self.operand_is_list_view(op) {
            let owner = self.resolve_operand(mir_bb, op.clone())?;
            owners.push(owner.clone());
            self.emit_list_view_to_window(mir_bb, owner)?
        } else if let Some(words) = self.u8_array_eq_operand(mir_bb, op) {
            owners.push(self.resolve_operand(mir_bb, op.clone())?);
            words
        } else {
            return Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: [u8] comparison operand without a length word"
            )));
        };
        Ok((self.ensure_window_ccharp(mir_bb, ptr), len))
    }

    /// The window of a `[u8; N]` behind one or two references. `&a` of a
    /// local that holds a reference is the same word.
    fn u8_array_eq_operand(&mut self, mir_bb: usize, op: &Operand) -> Option<(Variable, Variable)> {
        let (Operand::Copy(place) | Operand::Move(place)) = op else {
            return None;
        };
        let pointee = ref_pointee_ty(&place.ty, self.llbc)?;
        let ty = if ref_pointee_ty(&pointee, self.llbc).is_some() {
            pointee
        } else {
            clone_tyref(&place.ty)
        };
        let array = Place {
            kind: place.kind.clone(),
            ty,
        };
        self.u8_array_unsize_source(mir_bb, &array)
    }

    /// Two windows compare by length and bytes (`rstr.py`
    /// `LLHelpers.ll_streq`; `AbstractStringRepr.rtype_ne` negates it). A
    /// `BinOp` on the data words would be `rptr.py` `ptr_eq`.
    pub(in crate::front::mir) fn lower_u8_window_eq(
        &mut self,
        mir_bb: usize,
        args: &[Operand],
        negate: bool,
        dest_local: usize,
    ) -> Result<(), LowerError> {
        let mut owners = Vec::new();
        let mut words = Vec::with_capacity(4);
        for op in args {
            let (ptr, len) = self.u8_window_eq_operand(mir_bb, op, &mut owners)?;
            words.extend([ptr, len]);
        }
        let equal = self.emit_path_call(mir_bb, majit_ir::rvec::SLICE_EQ_C, words, ValueType::Bool);
        self.emit_converted_window_owner_keepalives(mir_bb, owners);
        let result = if negate {
            let bb_id = self.emit_bb(mir_bb);
            self.int_eq_zero(bb_id, equal)
        } else {
            equal
        };
        if self.is_cell_local(dest_local) {
            self.emit_cell_store(mir_bb, dest_local, result)?;
        } else {
            self.local_var[dest_local] = Some(LocalValue::One(result));
        }
        Ok(())
    }

    /// `len == 0`. `<[T]>::is_empty` and `Vec::is_empty` share this tail
    /// (`rlist.py` `ll_length` compared with zero). The dest is the bool.
    pub(in crate::front::mir) fn emit_int_eq_zero(
        &mut self,
        bb_id: BlockId,
        dest_local: usize,
        len: Variable,
    ) {
        let res = self.int_eq_zero(bb_id, len);
        self.local_var[dest_local] = Some(LocalValue::One(res));
    }

    fn int_eq_zero(&mut self, bb_id: BlockId, value: Variable) -> Variable {
        let zero = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(zero.clone()),
            kind: OpKind::ConstInt(0),
        });
        let res = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(res.clone()),
            kind: OpKind::BinOp {
                op: "eq".to_string(),
                lhs: value,
                rhs: zero,
                result_ty: ValueType::Int,
            },
        });
        res
    }

    /// `Vec::as_slice` / `<[T]>::as_slice` — a borrowed slice view of the
    /// same elements over shared storage, so it is an identity on the list
    /// model and the callsite aliases its receiver instead of leaving the
    /// unregistered method callee.
    ///
    /// `FixedObjectArray::as_slice` is the same view over a receiver
    /// that is already the object list, so the alias applies.
    /// `IntArray` is a `{ block, len }` struct
    /// (`rlist.py` `("length", Signed)` plus `items`). Its `len` stays
    /// the `FieldRead` in [`Self::is_container_len`]
    /// ([`Self::typed_array_len_owner`]); the view is
    /// [`Self::numeric_array_slice_view_owner`] (`block`), not an alias
    /// of the struct — aliasing it makes the following index
    /// `getitem_SomeInstance`. Entering `from_raw_parts` dead-ends:
    /// that intrinsic is unregistered.
    ///
    /// `as_mut_slice` is matched alongside `as_slice`: the mutable view
    /// addresses the receiver's own storage, so a write through the alias
    /// *is* a write to the receiver, which is exactly what the list model
    /// wants.
    ///
    /// `<[T]>::to_vec` is deliberately NOT matched: it allocates an
    /// independent list, so aliasing it to the receiver would let a later
    /// mutation of the copy (or of the original) be observed through the
    /// other — `let mut c = s.to_vec(); c.push(x)` must not touch `s`.  It
    /// needs a real copy lowering (alloc + element copy), not an alias.
    pub(in crate::front::mir) fn is_container_slice_identity(&self, reg: &RegularCall) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        self.llbc.fn_by_id(*id).is_some_and(|fd| {
            let path = fd.item_meta.name_path_str();
            matches!(
                path,
                "core::slice::<Impl>::as_slice"
                    | "core::slice::<Impl>::as_mut_slice"
                    | "pyre_object::object_array::<Impl>::as_slice"
                    | "pyre_object::object_array::<Impl>::as_mut_slice"
            ) || rust_vec_slice_view(&path).is_some_and(RustVecSliceView::is_as_slice)
        })
    }

    /// `IntArray::as_slice` — the array pointer, narrowed to `[i64]`.
    pub(in crate::front::mir) fn numeric_array_slice_view_owner(
        &self,
        reg: &RegularCall,
    ) -> Option<(&'static str, &'static str)> {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return None;
        };
        match self.llbc.fn_by_id(*id)?.item_meta.name_path_str() {
            "pyre_object::int_array::<Impl>::as_slice"
            | "pyre_object::int_array::<Impl>::as_mut_slice" => Some(("IntArray", "[i64]")),
            _ => None,
        }
    }

    /// `core::ptr::copy_nonoverlapping` / `std::ptr::copy_nonoverlapping`.
    pub(in crate::front::mir) fn is_ptr_copy_nonoverlapping(&self, reg: &RegularCall) -> bool {
        regular_call_name_path(reg, self.llbc).is_some_and(|path| {
            matches!(
                path.as_str(),
                "core::ptr::copy_nonoverlapping" | "std::ptr::copy_nonoverlapping"
            )
        })
    }

    /// `core::ptr::null_mut` / `null` (`rbuiltin.py` `rtype_const_result`
    /// of `lltype.nullptr`). FunDecl identity, not a residual path leaf.
    pub(in crate::front::mir) fn is_ptr_null_mut(&self, reg: &RegularCall) -> bool {
        regular_call_name_path(reg, self.llbc).is_some_and(|path| {
            matches!(
                path.as_str(),
                "core::ptr::null_mut" | "std::ptr::null_mut" | "core::ptr::null" | "std::ptr::null"
            )
        })
    }

    /// Logical `[str]` view of a GCREF-backed string-list items block.
    ///
    /// `rmodel.externalvsinternal(..., gcref=True)` stores `Ptr(STR)` as
    /// `GcArray(GCREF)`. The high-level list is still `[str]`
    /// (`STRING_GCREF_GCARRAY_TYPE_ID`); `rlist.py`
    /// `AbstractBaseListRepr.recast` / `rgcref.py`
    /// `GCRefRepr.convert_from_to` (`cast_opaque_ptr`) is the
    /// STRPTR↔GCREF boundary.
    ///
    /// `__cast_instance_intrinsic` of a list root pass-throughs an operand
    /// that is already `SomeList` (`cast_instance_intrinsic` list arm).
    /// `ItemsBlock` intern is `SomeList` of `PyObject`
    /// (`FixedSizeListRepr`), so a direct `[str]` narrow would keep that
    /// ListDef and `getitem` would return `Instance(PyObject)`. Erase to
    /// GCREF first (`annlowlevel.py` `cast_instance_to_gcref`) so the
    /// list-root arm uses the projected `[str]` ListDef (`SomeString`
    /// items). `rstr.STRPTR` and `rclass.OBJECTPTR` never share a ListDef.
    pub(in crate::front::mir) fn narrow_gcref_items_to_str_list(
        &mut self,
        bb_id: BlockId,
        block: Variable,
    ) -> Variable {
        let (kind, gcref) = self.recast_instance_to_gcref(&block);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(gcref.clone()),
            kind,
        });
        self.narrow_value_to_instance_root(
            bb_id,
            LinkArg::Value(gcref),
            STRING_GCREF_GCARRAY_TYPE_ID,
        )
        .as_variable()
        .expect("a string-items view stays a Variable")
        .clone()
    }

    pub(in crate::front::mir) fn record_numeric_array_view_len(
        &mut self,
        dest_local: usize,
        logical_len: Variable,
    ) {
        if !self
            .numeric_array_view_locals
            .iter()
            .any(|(local, _)| *local == dest_local)
        {
            self.numeric_array_view_locals
                .push((dest_local, logical_len));
        }
    }

    /// Remember `(ll_vec_as_ptr, ll_vec_as_len)` of a native Vec header.
    pub(in crate::front::mir) fn record_native_vec_window(
        &mut self,
        owner: Variable,
        ptr: Variable,
        len: Variable,
    ) {
        if !self
            .native_vec_windows
            .iter()
            .any(|(existing, _, _)| existing == &owner)
        {
            self.native_vec_windows
                .push((owner.clone(), ptr.clone(), len.clone()));
        }
        for (i, slot) in self.local_var.iter().enumerate() {
            let holds = match slot.as_ref() {
                Some(LocalValue::One(v) | LocalValue::Impossible(v)) => v == &owner,
                Some(LocalValue::Pair(_, _, Some(o), _)) => o == &owner,
                _ => false,
            };
            if holds
                && !self
                    .native_vec_window_locals
                    .iter()
                    .any(|(local, _, _)| *local == i)
            {
                self.native_vec_window_locals
                    .push((i, ptr.clone(), len.clone()));
            }
        }
    }

    /// Window already emitted for this native Vec header, if any.
    pub(in crate::front::mir) fn window_of_native_vec(
        &self,
        owner: &Variable,
    ) -> Option<(Variable, Variable)> {
        if let Some((_, ptr, len)) = self
            .native_vec_windows
            .iter()
            .find(|(existing, _, _)| existing == owner)
        {
            return Some((ptr.clone(), len.clone()));
        }
        for (i, slot) in self.local_var.iter().enumerate() {
            let holds = match slot.as_ref() {
                Some(LocalValue::One(v) | LocalValue::Impossible(v)) => v == owner,
                Some(LocalValue::Pair(_, _, Some(o), _)) => o == owner,
                _ => false,
            };
            if holds
                && let Some((_, ptr, len)) = self
                    .native_vec_window_locals
                    .iter()
                    .find(|(local, _, _)| *local == i)
            {
                return Some((ptr.clone(), len.clone()));
            }
        }
        None
    }

    pub(in crate::front::mir) fn array_view_logical_len_for_place(
        &self,
        place: &Place,
    ) -> Option<Variable> {
        self.numeric_array_view_locals
            .iter()
            .find(|(local, _)| place_references_local(place, *local))
            .map(|(_, len)| len.clone())
    }

    pub(in crate::front::mir) fn array_view_logical_len_for_var(
        &self,
        arg: &Variable,
    ) -> Option<Variable> {
        self.numeric_array_view_locals
            .iter()
            .find(|(local, _)| {
                self.local_var
                    .get(*local)
                    .and_then(Option::as_ref)
                    .and_then(|current| current.one().ok())
                    .is_some_and(|current| current == *arg)
            })
            .map(|(_, len)| len.clone())
    }

    /// `l.length` as a value defined in `bb_id`.
    ///
    /// View creation records that word outside `local_var`, so
    /// `FrameState.getoutputargs` / `flowcontext.py` `make_next_block`
    /// do not carry it. A later `.len()` / `Rvalue::Len` must not name
    /// the predecessor Variable on a link (`checkgraph` `definevar`).
    pub(in crate::front::mir) fn bind_array_view_len_in_block(
        &mut self,
        bb_id: BlockId,
        len_var: Variable,
    ) -> Variable {
        bind_array_view_len_in_block(&mut self.graph, bb_id, len_var)
    }

    pub(in crate::front::mir) fn is_from_raw_parts_call(&self, reg: &RegularCall) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        self.llbc.fn_by_id(*id).is_some_and(|fd| {
            matches!(
                fd.item_meta.name_path_str(),
                "core::slice::raw::from_raw_parts" | "core::slice::raw::from_raw_parts_mut"
            )
        })
    }

    /// Body-side `from_raw_parts` of [`Self::numeric_array_slice_view_owner`].
    pub(in crate::front::mir) fn numeric_array_view_from_raw_parts_root(
        &self,
        reg: &RegularCall,
    ) -> Option<&'static str> {
        if !self.is_from_raw_parts_call(reg) {
            return None;
        }
        (self.graph.name.ends_with("int_array::<Impl>::as_slice")
            || self.graph.name.ends_with("int_array::<Impl>::as_mut_slice"))
        .then_some("[i64]")
    }

    /// Items pointer of an `IntArray` record.
    pub(in crate::front::mir) fn emit_numeric_array_items_read(
        &mut self,
        bb_id: BlockId,
        base: Variable,
        owner: &str,
    ) -> Variable {
        let result = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        let (canonical_owner, items, _) = list_storage_record(owner);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(result.clone()),
            kind: OpKind::FieldRead {
                base,
                field: FieldDescriptor::new(items, Some(owner.to_string())).with_owner_id(Some(
                    majit_ir::descr::StructId::from_canonical(canonical_owner),
                )),
                ty: ValueType::Ref(None),
                pure: false,
            },
        });
        result
    }

    /// The logical `l.length` of an `IntArray` record. Upstream reads it as the list's own field (`ll_length`),
    /// strictly apart from `ll_fixed_length` / `arraylen_gc`.
    pub(in crate::front::mir) fn emit_numeric_array_len_read(
        &mut self,
        bb_id: BlockId,
        base: Variable,
        owner: &str,
    ) -> Variable {
        let result = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        let (canonical_owner, _, length) = list_storage_record(owner);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(result.clone()),
            kind: OpKind::FieldRead {
                base,
                field: FieldDescriptor::new(length, Some(owner.to_string())).with_owner_id(Some(
                    majit_ir::descr::StructId::from_canonical(canonical_owner),
                )),
                ty: ValueType::Int,
                pure: false,
            },
        });
        result
    }

    /// `UnsafeCell::{new, into_inner, get, get_mut}`: the cell word itself.
    pub(in crate::front::mir) fn is_unsafecell_word_identity(&self, reg: &RegularCall) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        let Some(fd) = self.llbc.fn_by_id(*id) else {
            return false;
        };
        // `UnsafeCell<T>` is `#[repr(transparent)]`. `new`, `into_inner`,
        // `get`, and `get_mut` are the cell word — the same identity as
        // `<[T]>::as_ptr`. A bare `core::cell::get_mut`, which Charon
        // produces when it drops the type, is not enough: `RefCell::get_mut`
        // spells the same and is not the cell word. `RefCell` carries a
        // borrow counter ahead of the value, so aliasing it would skip that
        // field. The owner has to be `UnsafeCell`, either as a path segment
        // or as the inherent-impl ADT (`core::cell::<Impl>::new`, whose
        // `name_path` drops `UnsafeCell`).
        let leaf_is_word = |leaf: &str| matches!(leaf, "new" | "into_inner" | "get" | "get_mut");
        let owner_is_cell = |owner: &str| owner == "UnsafeCell" || owner.ends_with("::UnsafeCell");
        let path = fd.item_meta.name_path_str();
        if let Some((owner, leaf)) = path.rsplit_once("::")
            && leaf_is_word(leaf)
            && owner_is_cell(owner)
        {
            return true;
        }
        impl_method_owner_for_fundecl(self.llbc, fd)
            .is_some_and(|(owner, leaf)| leaf_is_word(&leaf) && owner_is_cell(&owner))
    }

    /// `Cell::set(&self, val)`: store of the inner word.
    pub(in crate::front::mir) fn is_cell_word_set(&self, reg: &RegularCall) -> bool {
        self.is_std_cell_word_method(reg, "set")
    }

    pub(in crate::front::mir) fn is_std_cell_word_method(
        &self,
        reg: &RegularCall,
        leaf: &str,
    ) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        let Some(fd) = self.llbc.fn_by_id(*id) else {
            return false;
        };
        let owner_is_cell = |owner: &str| {
            owner == "cell::Cell"
                || owner == "core::cell::Cell"
                || owner == "std::cell::Cell"
                || owner.ends_with("::cell::Cell")
        };
        let path = fd.item_meta.name_path();
        if let Some((owner, path_leaf)) = path.rsplit_once("::")
            && path_leaf == leaf
            && owner_is_cell(owner)
        {
            return true;
        }
        impl_method_owner_for_fundecl(self.llbc, fd)
            .is_some_and(|(owner, path_leaf)| path_leaf == leaf && owner_is_cell(&owner))
    }

    /// `<[T]>::as_ptr` — the data-pointer projection of a slice receiver.  In
    /// the erased value-model a `&[T]` collapses to a single GC array pointer
    /// (its length is read from the array header by `ArrayLen`, not a companion
    /// fat-pointer word), so the slice's data pointer IS the receiver value.
    /// Alias the result to the receiver — the same identity fold as
    /// `NonNull::as_ptr` (`nonnull_new_identity_alias`) and `as_slice` above —
    /// instead of leaving an unregistered `core::slice::<Impl>::as_ptr`
    /// residual whose only prior handling was a `FOREIGN_STDLIB_EXTERNALS`
    /// `Address` annotation with no host address.
    ///
    /// This is a fixed-array identity ONLY: it mirrors `ll_fixed_items(l) = l`
    /// (`rlist.py`, a `FixedSizeListRepr` IS its items array).  A resized
    /// list / `Vec` reaches its items buffer through `ll_items(l) = l.items`
    /// (`rlist.py` `ll_items`, a `getfield`), so `alloc::vec::<Impl>::as_ptr`
    /// is NOT an identity on the receiver and must not fold here —
    /// `rust_vec_std_call` lowers it to `ll_vec_items_*` / `ll_vec_as_ptr`.
    /// `core::ptr::{const_ptr,mut_ptr}::<Impl>::is_null` — Charon's name
    /// for `<*const T>::is_null` / `<*mut T>::is_null`.  The impl module
    /// leaf is `const_ptr` or `mut_ptr` and the method leaf is `is_null`;
    /// the `Impl` segment sits between them.  Mutability does not change
    /// the null test.
    ///
    /// Spelling follows intern of the pointer, not layout gckind alone:
    /// - SomePtr (word-storage ADT, flavor-raw, Address, GCREF, scalar,
    ///   GcArray wrapper / `TypedItemsBlock`):
    ///   `eq(bool(p), Constant(False))` (`llannotation.py` `SomePtr.bool`,
    ///   `rptr.py` `PtrRepr.rtype_bool` → `ptr_nonzero`, `raddress.py`
    ///   `AddressRepr.rtype_bool` → `adr_ne`). `SomePtr.can_be_none` is
    ///   False, so `is_(p, None)` would fold. Flowspace has no `not_` op
    ///   (`from_opname("not_")` is None); `operator.not_` is `bool` plus
    ///   inversion.
    /// - SomeInstance / SomeString (GC string, registered GC instance, or
    ///   classed T that is not word-storage): `is_(p, Constant(None))`
    ///   (`rnone.py` `rtype_is_None` → `ptr_iszero`). Classed T stays
    ///   `InstanceRepr` even when layout gckind is not GC (`rclass.py`
    ///   `getgcflavor`); a type object is this case
    ///   (`raw_struct_ptr_from_layout`).
    pub(in crate::front::mir) fn is_raw_ptr_is_null(&self, reg: &RegularCall) -> bool {
        self.is_raw_ptr_method(reg, "is_null")
    }

    /// Keep `is_(p, None)` when intern of the pointer is a nullable
    /// `SomeInstance` / `SomeString`. `rnone.py` `rtype_is_None` then
    /// emits `ptr_iszero`, which `optimize_goto_if_not` fuses to
    /// `goto_if_not_ptr_iszero`.
    ///
    /// Intern of a raw pointer:
    /// - GC string / registered GC instance: SomeString / SomeInstance
    ///   ([`Self::ptr_pointee_is_gc`]).
    /// - Classed T ([`tyref_raw_ptr_to_classed_instance_spelling`]) that
    ///   is not a word-storage ADT: SomeInstance (`rclass.py`
    ///   `getgcflavor` / `InstanceRepr`). A type object is this case.
    /// - Word-storage ADT ([`adt_def_is_raw_storage`] /
    ///   `note_raw_word_owner`), flavor-raw (`getgcflavor` `'raw'`),
    ///   Address, GCREF, scalar, primitive/struct-item GcArray wrapper (`TypedItemsBlock`):
    ///   SomePtr (`llannotation.py` `lltype_to_annotation`).
    ///   `SomePtr.can_be_none` is False so `is_` would fold; spelling
    ///   stays `eq(bool(p), False)` (`SomePtr.bool` /
    ///   `PtrRepr.rtype_bool`). A declared-GC wrapper still intern's as
    ///   SomePtr; [`Self::ptr_pointee_is_gc`] is true and must not win.
    pub(in crate::front::mir) fn is_raw_ptr_is_null_keeps_is_none(
        &self,
        ptr_ty: Option<&TyRef>,
    ) -> bool {
        // `d.indexes.is_null()` is `*mut TypedItemsBlock`. Intern is
        // SomePtr(GcArray) (`llannotation.py` `lltype_to_annotation`).
        // `is_(SomePtr, ConstNone)` folds (`lltype.py` `SomePtr.can_be_none`
        // is False; `binaryop.py` `is__default`) and `transform.py`
        // `transform_dead_code` cuts the null arm, so
        // `CollectAnalyzer.analyze_simple_operation` never sees the
        // `install_index_block` malloc. Keep `ptr_iszero` via
        // `eq(bool(p), False)`.
        if self.raw_ptr_intern_is_someptr(ptr_ty) {
            return false;
        }
        if self.ptr_pointee_is_gc(ptr_ty) {
            return true;
        }
        let Some(ty) = ptr_ty else {
            return false;
        };
        if flavor_raw_pointer_class_root(
            ty,
            self.llbc,
            self.tombstoned_leaves,
            &self.raw_alloc_flavor_structs,
        )
        .is_some()
        {
            return false;
        }
        if tyref_raw_ptr_to_classed_instance_spelling(ty, self.llbc).is_none() {
            return false;
        }
        !self.raw_ptr_pointee_is_word_storage(ty)
    }

    /// SomePtr intern of a declared-GC pointer (`llannotation.py`
    /// `lltype_to_annotation` of `Ptr(GcArray)` / GCREF). Layout gckind
    /// is GC, so [`Self::ptr_pointee_is_gc`] is true; intern is still
    /// SomePtr, not SomeInstance.
    /// Only the wrappers the bookkeeper interns as SomePtr count; an
    /// object-item `ItemsBlock` is the `FixedSizeListRepr` list, whose
    /// `bool` is list truth (`rlist.py` `ll_list_is_true`), so its nullity
    /// stays `is_(p, None)` (`rnone.py` `rtype_is_None` -> `ptr_iszero`).
    fn raw_ptr_intern_is_someptr(&self, ptr_ty: Option<&TyRef>) -> bool {
        let Some(ty) = ptr_ty else {
            return false;
        };
        if tyref_is_gcref_spelling(ty, self.llbc) {
            return true;
        }
        if self.tyref_is_scalar_flexible_gcarray(ty) {
            return true;
        }
        tyref_class_root_with(ty, self.llbc, self.tombstoned_leaves).is_some_and(|root| {
            crate::annotator::bookkeeper::gcarray_wrapper_interns_as_someptr(
                &root,
                self.struct_fields,
            ) || crate::front::mir::type_spelling_is_typed_items_block(&root)
        })
    }

    /// Word-storage ADT pointee (`note_raw_word_owner` /
    /// `adt_def_is_raw_storage`). Harvested `raw_word_owners` is that
    /// set; a unit-test lowering has no harvest and asks the
    /// declaration.
    fn raw_ptr_pointee_is_word_storage(&self, ty: &TyRef) -> bool {
        let Some(node) = tyref_node(ty, self.llbc) else {
            return false;
        };
        let Some(pointee) = one_level_pointer_pointee(node, self.llbc) else {
            return false;
        };
        let Some(pointee) = strip_ty_wrappers(pointee.as_ref(), self.llbc) else {
            return false;
        };
        if let Some(root) = adt_node_class_root_with(pointee, self.llbc, self.tombstoned_leaves)
            && let Some(reg) = self.struct_fields
            && !reg.raw_word_owners.is_empty()
        {
            return reg.raw_word_owner_contains(&root);
        }
        let Some(def_id) = adt_node_def_id(pointee) else {
            return false;
        };
        let mut stack = Vec::new();
        adt_def_is_raw_storage(
            def_id,
            self.llbc,
            self.gc_struct_ids,
            self.immutable_fields,
            &self.raw_alloc_flavor_structs,
            &mut stack,
        )
    }

    /// A Rust pointer's gckind is the pointee type's declaration: T is GC
    /// iff T implements `GcType` or is a first-field ancestor of one
    /// (`PyObject`). Dest-GCREF splits on this; [`Self::is_raw_ptr_is_null_keeps_is_none`]
    /// is a superset that also keeps `is_(p, None)` for classed T.
    /// STR / registered-GC only: GCREF and list/`GcArray` wrappers are
    /// [`ptr_pointee_is_declared_gc`].
    pub(in crate::front::mir) fn ptr_pointee_is_gc(&self, ptr_ty: Option<&TyRef>) -> bool {
        ptr_pointee_is_str_or_registered_gc(
            ptr_ty,
            self.llbc,
            self.tombstoned_leaves,
            self.gc_struct_ids,
            self.immutable_fields,
            &self.raw_alloc_flavor_structs,
        )
    }

    /// `history.py getkind` of `Ptr(T)`: T is a declared GC struct.
    pub(in crate::front::mir) fn ptr_pointee_is_declared_gc(&self, ptr_ty: Option<&TyRef>) -> bool {
        ptr_pointee_is_declared_gc(
            ptr_ty,
            self.llbc,
            self.tombstoned_leaves,
            self.gc_struct_ids,
            self.immutable_fields,
            &self.raw_alloc_flavor_structs,
        )
    }

    /// `<*const T>::as_ref` / `<*mut T>::as_ref` / `as_mut`.
    ///
    /// The return is `Option<&T>` with the null niche: the pointer word is
    /// the option. Same alias as [`Self::is_noop_ptr_cast`]. A null test
    /// stays on the `Option` match (`p is None`), not on a residual call
    /// into `core::ptr`.
    pub(in crate::front::mir) fn is_raw_ptr_as_ref(&self, reg: &RegularCall) -> bool {
        self.is_raw_ptr_method(reg, "as_ref") || self.is_raw_ptr_method(reg, "as_mut")
    }

    pub(in crate::front::mir) fn is_raw_ptr_method(
        &self,
        reg: &RegularCall,
        leaf_name: &str,
    ) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        let Some(fd) = self.llbc.fn_by_id(*id) else {
            return false;
        };
        let segs = &fd.item_meta.name;
        let Some(last_idx) = segs
            .iter()
            .rposition(|s| matches!(s, NameSeg::Ident { .. }))
        else {
            return false;
        };
        let leaf = match &segs[last_idx] {
            NameSeg::Ident { ident: (s, _) } => s.as_str(),
            _ => return false,
        };
        if leaf != leaf_name || last_idx < 2 {
            return false;
        }
        let module_leaf = match &segs[last_idx - 2] {
            NameSeg::Ident { ident: (s, _) } => s.as_str(),
            _ => return false,
        };
        matches!(module_leaf, "const_ptr" | "mut_ptr") && segs[last_idx - 1].is_impl()
    }

    pub(in crate::front::mir) fn is_container_as_ptr_identity(&self, reg: &RegularCall) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        self.llbc.fn_by_id(*id).is_some_and(|fd| {
            matches!(
                fd.item_meta.name_path_str(),
                "core::slice::<Impl>::as_ptr"
                    | "core::slice::<Impl>::as_mut_ptr"
                    // `FixedObjectArray::items_ptr` is `ll_fixed_items(l) = l`
                    // (`rlist.py`): the receiver is already the object list.
                    | "pyre_object::object_array::<Impl>::items_ptr"
                    | "pyre_object::object_array::<Impl>::items_mut_ptr"
            )
        })
    }

    /// Window `as_ptr` / `as_mut_ptr` of a raw `*u8` dest is CCHARP
    /// (`rffi.py` `CCHARP`). A one-word STR view stays STR
    /// (`__string_byte_getitem`).
    pub(in crate::front::mir) fn stamp_pair_window_as_ptr_ccharp(
        &self,
        dest_ty: &TyRef,
        value: &Variable,
    ) {
        if !tyref_is_raw_u8_ptr(dest_ty, self.llbc) {
            return;
        }
        let untyped = !value.has_concretetype();
        if !(untyped || self.var_is_int_kind(value)) {
            return;
        }
        if !self.local_var.iter().any(
            |slot| matches!(slot.as_ref(), Some(LocalValue::Pair(ptr, _, _, _)) if ptr == value),
        ) {
            return;
        }
        stamp_as_ccharp(value);
    }

    /// `<[T]>::as_ptr` / `as_mut_ptr` dest is `*mut T`. `history.py`
    /// `getkind` of a raw `Ptr` (`*mut u8` / `rffi.CCHARP`) is `'int'`;
    /// of a GCREF is `'ref'`. A GC slice in the erased array-pointer
    /// model is the array itself (`'ref'`). Crossing into the address
    /// bank is `rbuiltin.py` `rtype_cast_ptr_to_int`.
    ///
    /// `unknown_is_gc_array` is the identity-path receiver (`<[T]>` in
    /// that erased model). An untyped cell there is still the array;
    /// `rewrite_op_cast_ptr_to_int` keeps a Ref/Unknown source as
    /// `cast_ptr_to_int/r>i` so the FieldWrite names a fresh Signed
    /// result across `same_as` identity folding. A pair-path pointer
    /// word may already be an untyped int, so it stays GcRef-only.
    pub(in crate::front::mir) fn slice_as_ptr_word(
        &mut self,
        mir_bb: usize,
        dest_ty: &TyRef,
        data: Variable,
        unknown_is_gc_array: bool,
    ) -> Variable {
        let dest_kind = tyref_to_value_type_with(
            dest_ty,
            self.llbc,
            self.tombstoned_leaves,
            self.gc_struct_ids,
            &self.raw_alloc_flavor_structs,
            self.struct_fields,
        );
        if !matches!(dest_kind, ValueType::Int | ValueType::Unsigned) {
            return data;
        }
        let src_kind = crate::model::FunctionGraph::concretetype_of(&data);
        let needs_cast = src_kind == crate::model::ConcreteType::GcRef
            || (unknown_is_gc_array && src_kind == crate::model::ConcreteType::Unknown);
        if !needs_cast {
            return data;
        }
        let bb_id = self.emit_bb(mir_bb);
        let word = push_cast_ptr_to_int(&mut self.graph, bb_id, data.clone());
        self.cast_ptr_to_int_src.insert(word.clone(), data);
        word
    }

    /// `core::hint::must_use(value)` — the identity wrapper
    /// (`pub const fn must_use<T>(value: T) -> T`) the compiler inserts to
    /// carry an `unused_must_use` lint through macro-generated code.  It
    /// returns its argument unchanged and `core` has no graph body for it
    /// (an unregistered callee), so the callsite aliases its argument
    /// instead of calling the missing identity body.
    /// `core::mem::forget(value)` deliberately suppresses destructor glue.
    /// `core::mem::drop(value)` is [`Self::is_mem_drop`]: a `Move` of a local
    /// lowers as the [`TermKind::Drop`] of that place, and a type with no
    /// drop glue is a no-op.  A type whose glue this front end cannot lower
    /// stays a residual call.
    pub(in crate::front::mir) fn is_mem_forget(&self, reg: &RegularCall) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        self.llbc
            .fn_by_id(*id)
            .is_some_and(|fd| fd.item_meta.name_path_str() == "core::mem::forget")
    }

    /// `majit_ir::icf::icf_identity_token::<ID>()` /
    /// `majit_ir::icf::icf_identity_token_of::<T>()` — empty `nomem` asm
    /// natively / a volatile const read on wasm32, returning `()`.
    /// `ItemMeta::name_path` is the template path, so every const generic
    /// instance is this one item. genc `FunctionCodeGenerator` never
    /// merges graphs, and the flow graph has no operation for it.
    pub(in crate::front::mir) fn is_icf_identity_token(&self, reg: &RegularCall) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        self.llbc.fn_by_id(*id).is_some_and(|fd| {
            let path = fd.item_meta.name_path_str();
            path == "majit_ir::icf::icf_identity_token"
                || path == "majit_ir::icf::icf_identity_token_of"
        })
    }

    /// `core::mem::drop(value)` runs `value`'s destructor at the call.
    pub(in crate::front::mir) fn is_mem_drop(&self, reg: &RegularCall) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        self.llbc
            .fn_by_id(*id)
            .is_some_and(|fd| fd.item_meta.name_path_str() == "core::mem::drop")
    }

    pub(in crate::front::mir) fn is_hint_must_use(&self, reg: &RegularCall) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        self.llbc
            .fn_by_id(*id)
            .is_some_and(|fd| fd.item_meta.name_path_str() == "core::hint::must_use")
    }

    /// `RBigInt::translated_alias(self)` is the Rust ownership spelling of an
    /// RPython reference assignment. The host shallow-clones the two-word
    /// handle, while the translated representation is already one GC
    /// reference and must reuse that exact reference (`x + 0`, `x << 0`,
    /// nonnegative `abs`, and the other upstream `return self` fast paths).
    ///
    /// Keep this separate from ordinary `Clone::clone`: `rbigint.neg` uses
    /// that operation to construct a fresh handle before changing `_size`.
    pub(in crate::front::mir) fn is_rbigint_translated_alias(
        &self,
        reg: &RegularCall,
        receiver_ty: Option<&TyRef>,
    ) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        self.llbc.fn_by_id(*id).is_some_and(|fd| {
            let path = fd.item_meta.name_path_str();
            // Charon spells an inherent impl method owned by another crate
            // either `rbigint::RBigInt::translated_alias` or
            // `rbigint::<Impl>::translated_alias`, depending on which LLBC
            // contains the callsite.  The receiver's exact nominal type is
            // the stable identity across both forms.  Do not use the output:
            // dependent-crate LLBC represents that foreign return as an
            // opaque projection, which is precisely why the marker used to
            // escape as a classdef-less method call.
            path.ends_with("::translated_alias")
                && receiver_ty.is_some_and(|ty| tyref_is_rbigint(ty, self.llbc))
        })
    }

    /// `bitflags` `bits()` on a linked transparent scalar is the inner word.
    ///
    /// Bound to the generated accessor FunDecl (`Flags::bits` /
    /// `InternalBitFlags::bits` / the inherent `bits` of the flags type),
    /// not to every function whose leaf is `bits`. `PyCode.co_flags` is an
    /// int field (`sourcetools.py has_varargs_flags`). The wrapper is the
    /// row `external_transparent_scalar_kinds` publishes; `get_type_flag`
    /// and the assembler already type that field as the unsigned word, and
    /// a `CodeFlags` borrow is the word (`place_borrow_takes_address`).
    /// `bits()` is the unwrap `const_eval_opaque_bitflag_call` already
    /// folds on constants. A residual call would pass the word as a borrow
    /// (`refuse_borrowed_transparent_scalar_residual`) or abort the helper
    /// walk on a compiler-core symbolic fnaddr.
    pub(in crate::front::mir) fn is_transparent_scalar_word_identity(
        &self,
        reg: &RegularCall,
        src_ty: Option<&TyRef>,
        dest_ty: &TyRef,
    ) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        let Some(fd) = self.llbc.fn_by_id(*id) else {
            return false;
        };
        let src_ty = src_ty.or_else(|| fd.signature.inputs.first());
        let Some(src_ty) = src_ty else {
            return false;
        };
        if !fun_decl_is_generated_bitflags_bits_accessor(fd, self.llbc, src_ty) {
            return false;
        }
        let Some(inner) = self.tyref_linked_transparent_scalar_inner(src_ty) else {
            return false;
        };
        if self
            .tyref_linked_transparent_scalar_inner(dest_ty)
            .is_some()
        {
            return false;
        }
        let dest_vt = tyref_to_value_type_with(
            dest_ty,
            self.llbc,
            self.tombstoned_leaves,
            self.gc_struct_ids,
            &self.raw_alloc_flavor_structs,
            self.struct_fields,
        );
        matches!(
            (inner, dest_vt),
            (ValueType::Unsigned, ValueType::Unsigned)
                | (ValueType::Unsigned, ValueType::Int)
                | (ValueType::Int, ValueType::Int)
                | (ValueType::Int, ValueType::Unsigned)
                | (ValueType::Bool, ValueType::Bool)
                | (ValueType::Float, ValueType::Float)
        )
    }

    fn tyref_linked_transparent_scalar_inner(&self, ty: &TyRef) -> Option<ValueType> {
        let path = adt_path_of_tyref(ty, self.llbc)?;
        crate::front::mir::transparent_scalar_inner_value_for_path(&path, self.llbc)
    }

    /// A callsite of the reflexive `impl<T> From<T> for T`
    /// (`core::convert::<Impl>::from`), whose whole conversion is a
    /// `T -> T` identity.  `core` carries no graph body, so without this
    /// the callsite skips as an unregistered `FunctionPath`; aliasing the
    /// destination to the argument is the `From` direction of the
    /// identity [`Self::blanket_into_devirt`] already reports for `Into`
    /// through [`IntoDevirt::Identity`].
    ///
    /// The gate is the *declared* signature rather than the instantiated
    /// one: the reflexive impl declares `from(T) -> T`, so its input and
    /// output resolve to the same type expression whatever `T` is bound
    /// to at the callsite, and no generic substitution has to be walked.
    /// A conversion between two distinct types declares two distinct
    /// expressions and keeps the ordinary call — it has a body worth
    /// entering, or crosses a repr boundary the carrier models.
    ///
    /// The live callsite is `pyopcode`'s `u32::from(format.get(op_arg))`:
    /// [`Self::oparg_value_alias`] already binds `Arg::<T>::get` to its
    /// `OpArg` argument, so the `From` sees a `u32` on both sides and
    /// rustc selects the reflexive impl.
    pub(in crate::front::mir) fn is_reflexive_from(&self, reg: &RegularCall) -> bool {
        match &reg.kind {
            CallKind::Fun(FunId::Regular { id }) => {
                let Some(fd) = self.llbc.fn_by_id(*id) else {
                    return false;
                };
                if fun_decl_is_reflexive_from(self.llbc, fd) {
                    return true;
                }
                // Inherent `From::from` fixtures have no TraitImpl id; the
                // declared `from(T) -> T` signature is the same identity.
                if fd.item_meta.name_path_str() != "core::convert::<Impl>::from" {
                    return false;
                }
                let Some(src) = fd.signature.inputs.first() else {
                    return false;
                };
                match (self.tyref_body(src), self.tyref_body(&fd.signature.output)) {
                    (Some(src_ty), Some(dst_ty)) => src_ty == dst_ty,
                    _ => false,
                }
            }
            // Blanket `Into` copies `U::from(self)` as `CallKind::Trait`.
            // The selected impl is the same `impl_trait` pair
            // `fun_decl_is_reflexive_from` reads off a Fun call
            // (`description.py` `ClassDesc.lookup`).
            CallKind::Trait(payload) => {
                crate::front::clause_spec::resolved_trait_impl_id(payload, self.llbc)
                    .is_some_and(|impl_id| trait_impl_is_reflexive_from(self.llbc, impl_id))
            }
            _ => false,
        }
    }

    /// A callsite of a numeric `From` whose source and destination are both
    /// integer-kinded (`core::convert::num::<Impl>::from`) — `u32::from(u16)`
    /// and its family.
    ///
    /// Same-signedness widening is an identity bind (`rarithmetic.widen`).
    /// A signedness change is `intmask` / `r_uint` (`rarithmetic.py`;
    /// `rffi.cast` annotates from the target), the same marker
    /// [`Lowering::materialize_int_cast`] emits for `Rvalue::Cast`.
    /// `core` carries no graph body, so the callsite would otherwise stay
    /// residual.
    ///
    /// Narrowing needs no separate rule: `From` between numerics is
    /// implemented only where the conversion is lossless, so a source that is
    /// wider than its destination never selects this impl.
    ///
    /// 128-bit is excluded on both sides. [`ValueType::Int128`] /
    /// [`ValueType::UInt128`] are not the register kind — `OpKind::ConstInt128`
    /// says so where it is declared — so aliasing across that boundary would
    /// put a value in a bank that cannot hold it.
    ///
    /// Float is excluded by the same test: `f64::from(i32)` is a real
    /// conversion (`cast_int_to_float`), not an alias.
    pub(in crate::front::mir) fn is_widening_int_from(&self, reg: &RegularCall) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        let Some(fd) = self.llbc.fn_by_id(*id) else {
            return false;
        };
        fun_decl_is_widening_int_from(self.llbc, fd)
    }

    /// Lower `core::convert::num::<Impl>::from` between register integers.
    /// Same-signedness widening aliases; a signedness change emits
    /// `intmask` / `r_uint` through [`Lowering::materialize_int_cast`].
    #[expect(
        clippy::too_many_arguments,
        reason = "The parameter order mirrors the corresponding RPython translation routine; grouping arguments into a Rust-only context object would obscure line-by-line parity and ownership"
    )]
    pub(in crate::front::mir) fn try_lower_widening_int_from(
        &mut self,
        mir_bb: usize,
        reg: &RegularCall,
        arg: Variable,
        dest_local: usize,
        src_ty: Option<&TyRef>,
        dest_ty: &TyRef,
        arg_locals: &[Option<usize>],
        target: usize,
    ) -> Result<bool, LowerError> {
        if !self.is_widening_int_from(reg) {
            return Ok(false);
        }
        let fd_src = match &reg.kind {
            CallKind::Fun(FunId::Regular { id }) => self
                .llbc
                .fn_by_id(*id)
                .and_then(|fd| fd.signature.inputs.first()),
            _ => None,
        };
        let src_ty = src_ty.or(fd_src);
        if let Some(src_ty) = src_ty
            && let (Some(src_w), Some(dst_w)) = (
                self.literal_int_width(src_ty),
                self.literal_int_width(dest_ty),
            )
            && let Some((op, res)) = self.materialize_int_cast(mir_bb, src_w, dst_w, arg.clone())
        {
            if let Some(kind) = op {
                let bb_id = self.emit_bb(mir_bb);
                self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                    result: Some(res.clone()),
                    kind,
                });
                self.local_var[dest_local] = Some(LocalValue::One(res));
            } else {
                self.alias_dest_to_arg0_inherit(dest_local, arg, arg_locals);
            }
        } else {
            self.alias_dest_to_arg0_inherit(dest_local, arg, arg_locals);
        }
        let bb_id = self.emit_bb(mir_bb);
        let target_bb = self.block_id[target];
        let link_args = self.edge_args(mir_bb, target)?;
        self.graph.set_goto(bb_id, target_bb, link_args);
        Ok(true)
    }

    /// `f64::is_nan(self)` — `core` has no graph body (Opaque), so the
    /// callsite would skip as an unregistered `FunctionPath`.  `is_nan`
    /// is `value != value` (`rfloat.isnan`), so the caller lowers it to
    /// a reflexive `ne` `BinOp`; the float operand makes the rtyper pick
    /// `float_ne`, which (unlike `int_ne`) carries no `n(x, x) => 0`
    /// reflexive fold, preserving the NaN-only truth value.
    pub(in crate::front::mir) fn is_f64_is_nan(&self, reg: &RegularCall) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        self.llbc
            .fn_by_id(*id)
            .is_some_and(|fd| fd.item_meta.name_path_str() == "core::f64::<Impl>::is_nan")
    }

    /// `f64::abs(self)` — `core` has no graph body (Opaque).  `rfloat`
    /// / `lloperation.py float_abs` is the corresponding foldable llop.
    pub(in crate::front::mir) fn is_f64_abs(&self, reg: &RegularCall) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        self.llbc
            .fn_by_id(*id)
            .is_some_and(|fd| fd.item_meta.name_path_str() == "core::f64::<Impl>::abs")
    }

    /// `core::num::<Impl>::abs` on a word-sized signed integer (`i64` /
    /// `isize`), the `Signed` repr `rint.py rtype_abs` lowers to `int_abs`.
    /// A narrower integer wraps at its own `MIN`, which the word op does
    /// not reproduce, so it is left to the generic call path.
    pub(in crate::front::mir) fn is_word_int_abs(&self, reg: &RegularCall) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        let Some(fd) = self.llbc.fn_by_id(*id) else {
            return false;
        };
        fd.item_meta.name_path_str() == "core::num::<Impl>::abs"
            && fd.signature.inputs.first().is_some_and(|src| {
                matches!(self.tyref_literal_int_atom(src), Some("I64" | "Isize"))
            })
    }

    /// Opaque `f64` math leaves that `ll_math.py` registers as C
    /// llexternals.  Returns `(arity, math_* leaf)`.
    pub(in crate::front::mir) fn f64_ll_math_leaf(
        &self,
        reg: &RegularCall,
    ) -> Option<(usize, &'static str)> {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return None;
        };
        let path = self.llbc.fn_by_id(*id)?.item_meta.name_path_str();
        let leaf = path
            .strip_prefix("core::f64::<Impl>::")
            .or_else(|| path.strip_prefix("std::f64::<Impl>::"))?;
        crate::translator::rtyper::lltypesystem::module::ll_math::f64_method_llexternal(leaf)
    }

    /// `f64::is_finite(self)` — `core` has no graph body (Opaque), so the
    /// callsite would skip as an unregistered `FunctionPath`.  `is_finite`
    /// is `(x - x) == 0.0`: finite `x` gives `0.0 == 0.0` = true, while ±inf
    /// and NaN both make `x - x` NaN so the equality is false.  The float
    /// `sub` carries no reflexive `sub(x, x) => 0` fold (unlike the integer
    /// bank), preserving the inf/NaN truth value.
    pub(in crate::front::mir) fn is_f64_is_finite(&self, reg: &RegularCall) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        self.llbc
            .fn_by_id(*id)
            .is_some_and(|fd| fd.item_meta.name_path_str() == "core::f64::<Impl>::is_finite")
    }

    /// Rust's opaque infinity predicate maps to ll_math.py ll_math_isinf.
    pub(in crate::front::mir) fn is_f64_is_infinite(&self, reg: &RegularCall) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        self.llbc
            .fn_by_id(*id)
            .is_some_and(|fd| fd.item_meta.name_path_str() == "core::f64::<Impl>::is_infinite")
    }

    /// `f64::from_bits(bits)` — `core` has no graph body (Opaque), so map the
    /// callsite to RPython's `longlong2float.longlong2float` external operation.
    /// Its rtyper specialization emits `convert_longlong_bytes_to_float`, the
    /// exact inverse of `float2longlong`.
    ///
    /// Matched as a `::`-segment suffix, not a substring: `str::contains`
    /// / `str::ends_with("::from_bits")` also accept Grain's
    /// `position_from_bits` and bitflags `from_bits`, which are not the
    /// f64 bitcast (`path_ends_with_segments`).
    pub(in crate::front::mir) fn is_f64_from_bits(&self, reg: &RegularCall) -> bool {
        self.f64_inherent_method(reg, "from_bits")
    }

    /// `f64::to_bits(self)` — the reverse of [`is_f64_from_bits`].
    pub(in crate::front::mir) fn is_f64_to_bits(&self, reg: &RegularCall) -> bool {
        self.f64_inherent_method(reg, "to_bits")
    }

    /// Inherent `f64` method at `core::f64::<Impl>::{method}` (or `std::`).
    pub(in crate::front::mir) fn f64_inherent_method(
        &self,
        reg: &RegularCall,
        method: &str,
    ) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        self.llbc.fn_by_id(*id).is_some_and(|fd| {
            let path = fd.item_meta.name_path_str();
            // Charon spells an inherent `f64` method either as
            // `core::f64::<Impl>::to_bits` or as `core::f64::to_bits`.
            path.strip_prefix("core::f64::<Impl>::")
                .or_else(|| path.strip_prefix("std::f64::<Impl>::"))
                .or_else(|| path.strip_prefix("core::f64::"))
                .or_else(|| path.strip_prefix("std::f64::"))
                == Some(method)
        })
    }

    /// `f64::to_int_unchecked::<i64>` — truncation toward zero, undefined
    /// outside the signed range, which is `cast_float_to_int`.  An i128
    /// dest, an f32 receiver, or a saturating `as` helper is not this
    /// spelling.
    pub(in crate::front::mir) fn is_f64_to_int_unchecked_i64(
        &self,
        reg: &RegularCall,
        dest_ty: &TyRef,
        first_arg_ty: Option<&TyRef>,
    ) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        let Some(fd) = self.llbc.fn_by_id(*id) else {
            return false;
        };
        if self.tyref_literal_int_atom(dest_ty) != Some("I64") {
            return false;
        }
        let path = fd.item_meta.name_path_str();
        match path {
            "core::f64::<Impl>::to_int_unchecked" | "std::f64::<Impl>::to_int_unchecked" => true,
            "core::convert::num::<Impl>::to_int_unchecked"
            | "core::convert::num::FloatToInt::to_int_unchecked" => {
                first_arg_ty.is_some_and(|ty| self.tyref_literal_float_atom(ty) == Some("F64"))
            }
            _ => false,
        }
    }

    /// `transmute::<f64, i64>` / `transmute::<i64, f64>` is the same
    /// bitcast as `float2longlong` / `longlong2float`.  Emit the llop
    /// itself so a leaf the walker descends does not residualize a
    /// typed call.
    pub(in crate::front::mir) fn emit_float_bytes_llop(
        &mut self,
        mir_bb: usize,
        dest_local: usize,
        target: usize,
        operand: crate::flowspace::model::Variable,
        to_float: bool,
    ) -> Result<(), LowerError> {
        let bb_id = self.emit_bb(mir_bb);
        let (op, result_ty) = if to_float {
            ("convert_longlong_bytes_to_float", ValueType::Float)
        } else {
            ("convert_float_bytes_to_longlong", ValueType::Int)
        };
        let res = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(res.clone()),
            kind: OpKind::UnaryOp {
                op: op.to_string(),
                operand,
                result_ty,
            },
        });
        self.local_var[dest_local] = Some(LocalValue::One(res));
        let target_bb = self.block_id[target];
        let link_args = self.edge_args(mir_bb, target)?;
        self.graph.set_goto(bb_id, target_bb, link_args);
        Ok(())
    }

    /// `core::intrinsics::saturating_add` / `saturating_sub`
    /// (`lloperation.py` `LL_OPERATIONS`; signed clamp via `rint.py`
    /// `rtype_add_ovf` / `rtype_sub_ovf`). Emit a residual intrinsic Call
    /// and record the site for the post-lowering clamp rewrite.
    ///
    /// The rewrite must not run here. `lower_framestate` unions only the
    /// just-closed exits (`flowcontext.py` `make_next_block`). Splitting
    /// the Call's goto onto fresh non-MIR diamond arms leaves the MIR
    /// `target` with an empty entry state, so Pass 1 `stub_dead_block`s
    /// it (`set_raise("mir-dead")`) and the wrapper becomes a raise-only
    /// stub. `saturating_mul` already rewrites after the body lowers;
    /// this follows that contract.
    pub(in crate::front::mir) fn emit_saturating_intrinsic(
        &mut self,
        mir_bb: usize,
        dest_local: usize,
        target: usize,
        lhs: crate::flowspace::model::Variable,
        rhs: crate::flowspace::model::Variable,
        dest_ty: &TyRef,
        is_add: bool,
    ) -> Result<(), LowerError> {
        let bb_id = self.emit_bb(mir_bb);
        let leaf = if is_add {
            "saturating_add"
        } else {
            "saturating_sub"
        };
        let result_ty = if self.tyref_literal_uint_atom(dest_ty).is_some() {
            ValueType::Unsigned
        } else {
            ValueType::Int
        };
        let res = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(res.clone()),
            kind: OpKind::Call {
                target: CallTarget::FunctionPath {
                    segments: vec!["core".into(), "intrinsics".into(), leaf.into()],
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: crate::model::call_args(vec![lhs, rhs]),
                result_ty,
            },
        });
        self.local_var[dest_local] = Some(LocalValue::One(res.clone()));
        let target_bb = self.block_id[target];
        let link_args = self.edge_args(mir_bb, target)?;
        self.graph.set_goto(bb_id, target_bb, link_args);

        let signed = self
            .tyref_literal_int_atom(dest_ty)
            .is_some_and(crate::front::checked_arith::is_ovf_width_int_atom);
        let uint_atom = self.tyref_literal_uint_atom(dest_ty);
        let word_sized =
            uint_atom.is_some_and(crate::front::checked_arith_uint::is_word_sized_uint_atom);
        if is_add {
            let unsigned_max = if signed || word_sized {
                None
            } else {
                uint_atom.and_then(|atom| {
                    crate::front::saturating_intrinsic::unsigned_atom_max(
                        atom,
                        crate::layout::target_word_size(),
                    )
                })
            };
            if signed || word_sized || unsigned_max.is_some() {
                self.saturating_add_sites.push(
                    crate::front::saturating_intrinsic::SaturatingAddSite {
                        result_var: res,
                        signed,
                        unsigned_max,
                    },
                );
            }
        } else {
            let unsigned_ok = uint_atom.is_some_and(|atom| atom != "U128");
            if signed || unsigned_ok {
                self.saturating_sub_sites.push(
                    crate::front::saturating_intrinsic::SaturatingSubSite {
                        result_var: res,
                        signed,
                    },
                );
            }
        }
        Ok(())
    }

    /// `lltype.cast_ptr_to_int` / `cast_int_to_ptr` as the host call
    /// `rtype_cast_ptr_to_int` / `rtype_cast_int_to_ptr` accept.
    /// `normalize_unary_op_name` rejects a unary op of either name.
    /// `dest_ty` is the call dest; dest-Str restore after Primitive→Ptr
    /// uses that dest's rstr layout, or keeps the plain `cast_int_to_ptr`
    /// when dest has none.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::front::mir) fn emit_host_cast_llop(
        &mut self,
        mir_bb: usize,
        dest_local: usize,
        target: usize,
        operand: crate::flowspace::model::Variable,
        op: &str,
        result_ty: ValueType,
        dest_ty: Option<&TyRef>,
    ) -> Result<(), LowerError> {
        let bb_id = self.emit_bb(mir_bb);
        if op == "cast_int_to_ptr" && matches!(result_ty, ValueType::Str) {
            let dest_root = dest_ty.and_then(|ty| self.dest_rstr_str_layout_root(ty));
            let raw =
                emit_cast_int_to_strptr(&mut self.graph, bb_id, operand, dest_root.as_deref());
            self.local_var[dest_local] = Some(LocalValue::One(raw));
            let target_bb = self.block_id[target];
            let link_args = self.edge_args(mir_bb, target)?;
            self.graph.set_goto(bb_id, target_bb, link_args);
            return Ok(());
        }
        let concretetype = if op == "cast_int_to_ptr" {
            crate::model::ConcreteType::GcRef
        } else {
            crate::model::ConcreteType::Signed
        };
        let res = self.graph.alloc_value_var_with_type(concretetype);
        FunctionGraph::set_concretetype_of_inline(
            &operand,
            if op == "cast_int_to_ptr" {
                crate::model::ConcreteType::Signed
            } else {
                crate::model::ConcreteType::GcRef
            },
        );
        if op == "cast_ptr_to_int" {
            self.cast_ptr_to_int_src
                .insert(res.clone(), operand.clone());
        }
        let kind = match op {
            "cast_int_to_ptr" => cast_int_to_ptr_call(operand),
            "cast_ptr_to_int" => cast_ptr_to_int_call(operand.clone()),
            _ => OpKind::UnaryOp {
                op: op.to_string(),
                operand: operand.clone(),
                result_ty: result_ty.clone(),
            },
        };
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(res.clone()),
            kind,
        });
        // `rbuiltin.py rtype_cast_ptr_to_int` resulttype Signed, then
        // `gen_cast` to Unsigned (`r_uint`) when the dest is usize/u64.
        let res = if op == "cast_ptr_to_int" && result_ty == ValueType::Unsigned {
            crate::front::mir::operation::push_r_uint(&mut self.graph, bb_id, res)
        } else {
            res
        };
        self.local_var[dest_local] = Some(LocalValue::One(res));
        let target_bb = self.block_id[target];
        let link_args = self.edge_args(mir_bb, target)?;
        self.graph.set_goto(bb_id, target_bb, link_args);
        Ok(())
    }

    /// `llop.threadlocalref_get(c_offset, c_loop_invariant)`
    /// (`rthread.py ThreadLocalField.getraw`). Result type is the
    /// projection's `ValueType` (`FIELDTYPE`).
    pub(in crate::front::mir) fn emit_threadlocalref_get(
        &mut self,
        mir_bb: usize,
        dest_local: usize,
        target: usize,
        offset: crate::flowspace::model::Variable,
        loop_invariant: crate::flowspace::model::Variable,
        result_ty: ValueType,
    ) -> Result<(), LowerError> {
        let bb_id = self.emit_bb(mir_bb);
        let res = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Signed);
        if let Some(shell) = crate::codewriter::annotation_state::valuetype_to_someshell(&result_ty)
        {
            *res.annotation.borrow_mut() = Some(std::rc::Rc::new(shell));
        }
        FunctionGraph::set_concretetype_of_inline(&offset, crate::model::ConcreteType::Signed);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(res.clone()),
            kind: OpKind::BinOp {
                op: "threadlocalref_get".to_string(),
                lhs: offset,
                rhs: loop_invariant,
                result_ty,
            },
        });
        self.local_var[dest_local] = Some(LocalValue::One(res));
        let target_bb = self.block_id[target];
        let link_args = self.edge_args(mir_bb, target)?;
        self.graph.set_goto(bb_id, target_bb, link_args);
        Ok(())
    }

    /// `llop.threadlocalref_store(c_offset, value)`
    /// (`rthread.py ThreadLocalField.setraw`). Upstream has no
    /// `rewrite_op_threadlocalref_store`; jtransform residualizes this
    /// as a plain call.
    pub(in crate::front::mir) fn emit_threadlocalref_store(
        &mut self,
        mir_bb: usize,
        dest_local: usize,
        target: usize,
        offset: crate::flowspace::model::Variable,
        value: crate::flowspace::model::Variable,
    ) -> Result<(), LowerError> {
        let bb_id = self.emit_bb(mir_bb);
        let res = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Void);
        *res.annotation.borrow_mut() = Some(std::rc::Rc::new(
            crate::translator::rtyper::llannotation::lltype_to_annotation(
                crate::translator::rtyper::lltypesystem::lltype::LowLevelType::Void,
            ),
        ));
        FunctionGraph::set_concretetype_of_inline(&offset, crate::model::ConcreteType::Signed);
        FunctionGraph::set_concretetype_of_inline(&value, crate::model::ConcreteType::Signed);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(res.clone()),
            kind: OpKind::BinOp {
                op: "threadlocalref_store".to_string(),
                lhs: offset,
                rhs: value,
                result_ty: ValueType::Void,
            },
        });
        self.local_var[dest_local] = Some(LocalValue::One(res));
        let target_bb = self.block_id[target];
        let link_args = self.edge_args(mir_bb, target)?;
        self.graph.set_goto(bb_id, target_bb, link_args);
        Ok(())
    }

    /// `llop.threadlocalref_addr` (`lloperation.py`; `llmodel.py`
    /// `threadlocalref_addr(llmemory.Address)`). Zero operands after
    /// `_LLOpEntry.specialize_call` skips RESULTTYPE. The result is the
    /// container base `byte_add(ofs)` and a word load/store then use.
    /// RESULTTYPE is `llmemory.Address` → `SomeAddress`
    /// (`_LLOpEntry.compute_result_annotation`); `history.getkind` of
    /// Address is `'int'`. The host function returns `*mut i64`, the
    /// same word-sized raw pointer.
    pub(in crate::front::mir) fn emit_threadlocalref_addr(
        &mut self,
        mir_bb: usize,
        dest_local: usize,
        target: usize,
    ) -> Result<(), LowerError> {
        let bb_id = self.emit_bb(mir_bb);
        let res = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Signed);
        *res.annotation.borrow_mut() = Some(std::rc::Rc::new(
            crate::translator::rtyper::llannotation::lltype_to_annotation(
                crate::translator::rtyper::lltypesystem::lltype::LowLevelType::Address,
            ),
        ));
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(res.clone()),
            kind: OpKind::LoweredBlackholeOp {
                opname: "threadlocalref_addr".to_string(),
                args: vec![],
            },
        });
        self.local_var[dest_local] = Some(LocalValue::One(res));
        let target_bb = self.block_id[target];
        let link_args = self.edge_args(mir_bb, target)?;
        self.graph.set_goto(bb_id, target_bb, link_args);
        Ok(())
    }

    /// True when `var` is a `ConstInt` / `ConstUInt` already emitted in
    /// this graph. Used to refuse `threadlocalref_get` projection when
    /// the offset is not a call-site constant.
    pub(in crate::front::mir) fn var_is_const_int(
        &self,
        var: &crate::flowspace::model::Variable,
    ) -> bool {
        self.graph.blocks.iter().any(|block| {
            block.operations.iter().any(|op| {
                op.result.as_ref() == Some(var)
                    && matches!(op.kind, OpKind::ConstInt(_) | OpKind::ConstUInt(_))
            })
        })
    }

    /// Rewrite a 64-bit float/int bitcast to the `longlong2float` pair.
    /// `to_float` is `longlong2float.longlong2float`; otherwise
    /// `longlong2float.float2longlong`.
    pub(in crate::front::mir) fn emit_longlong2float_call(
        &mut self,
        mir_bb: usize,
        dest_local: usize,
        target: usize,
        operand: crate::flowspace::model::Variable,
        to_float: bool,
    ) -> Result<(), LowerError> {
        let bb_id = self.emit_bb(mir_bb);
        let (leaf, result_ty, operand) = if to_float {
            // The bits are a `u64`; `longlong2float` takes an `r_int64`
            // (`rstruct/ieee.py`: `longlong2float(cast(LONGLONG, uint))`).
            // `LONGLONG` is `Signed`, annotated as `int`, on a 64-bit word.
            let mask = if crate::codewriter::longlong::is_64_bit() {
                "intmask"
            } else {
                "longlongmask"
            };
            let bits = self
                .graph
                .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: Some(bits.clone()),
                kind: crate::front::mir::operation::rarithmetic_mask(mask, operand, ValueType::Int),
            });
            ("longlong2float", ValueType::Float, bits)
        } else {
            ("float2longlong", ValueType::Int, operand)
        };
        let res = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(res.clone()),
            kind: OpKind::Call {
                target: CallTarget::FunctionPath {
                    segments: vec!["longlong2float".to_string(), leaf.to_string()],
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: crate::model::call_args(vec![operand]),
                result_ty,
            },
        });
        // `float2longlong` answers an `r_int64`; `to_bits` is the same word
        // as a `u64`.
        let res = if to_float {
            res
        } else {
            let mask = if crate::codewriter::longlong::is_64_bit() {
                "r_uint"
            } else {
                "r_ulonglong"
            };
            let bits = self
                .graph
                .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: Some(bits.clone()),
                kind: crate::front::mir::operation::rarithmetic_mask(
                    mask,
                    res,
                    ValueType::Unsigned,
                ),
            });
            bits
        };
        self.local_var[dest_local] = Some(LocalValue::One(res));
        let target_bb = self.block_id[target];
        let link_args = self.edge_args(mir_bb, target)?;
        self.graph.set_goto(bb_id, target_bb, link_args);
        Ok(())
    }

    /// `f64::is_sign_negative(self)` — `core` has no graph body (Opaque), so the
    /// callsite would skip as an unregistered `FunctionPath`.  `is_sign_negative`
    /// is `float2longlong(x) < 0`: reinterpreting the f64 bits as `i64`, the sign
    /// bit is the MSB, so a negative `i64` means the sign bit is set (true for
    /// negatives, `-0.0`, and sign-bit-set NaN).  A pure `x < 0.0` would miss
    /// `-0.0` and NaN, so it must be the bit reinterpret.
    pub(in crate::front::mir) fn is_f64_is_sign_negative(&self, reg: &RegularCall) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        self.llbc
            .fn_by_id(*id)
            .is_some_and(|fd| fd.item_meta.name_path_str() == "core::f64::<Impl>::is_sign_negative")
    }

    /// `f64::is_sign_positive(self)` — the positive half of the same sign-bit
    /// primitive as [`Self::is_f64_is_sign_negative`]. Reinterpret the f64 as
    /// a signed i64 and test `>= 0`; a numerical comparison with zero would
    /// incorrectly classify `-0.0` and sign-bit-set NaN.
    pub(in crate::front::mir) fn is_f64_is_sign_positive(&self, reg: &RegularCall) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        self.llbc
            .fn_by_id(*id)
            .is_some_and(|fd| fd.item_meta.name_path_str() == "core::f64::<Impl>::is_sign_positive")
    }

    /// `majit_metainterp::jit::promote(x)` / the lower-layer
    /// `majit_ir::jit::promote(x)` decorator carrier =
    /// `hint(x, promote=True)` (`rlib/jit.py`), with the `promote_string`
    /// (`:118`) and `promote_unicode` (`:124`) siblings.  All wrappers carry their
    /// flag by name (each body is a bare `hint(x)`), so the callsite is
    /// recognised by the wrapper path, not the body.  Returns the
    /// synthesised `hint_*` marker leaf for the matched wrapper so the
    /// residual `OpKind::Call` reaches the matching `jtransform`
    /// `rewrite_op_hint` arm.
    ///
    /// `promote_string`/`promote_unicode` route to their own
    /// `hint_promote_string`/`hint_promote_unicode` markers (preserving the
    /// upstream hint-kind distinction in the IR) even though `jtransform`
    /// lowers all three through the same `<kind>_guard_value` family: pyre
    /// interpreter strings are `W_UnicodeObject` GC refs, not
    /// `Ptr(rstr.STR)`, so the string `guard_value` collapses to the
    /// ref-kind `r_guard_value` (see `jtransform::rewrite_op_hint`).
    pub(in crate::front::mir) fn jit_promote_marker(
        &self,
        reg: &RegularCall,
    ) -> Option<&'static str> {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return None;
        };
        match self.llbc.fn_by_id(*id)?.item_meta.name_path_str() {
            "majit_metainterp::jit::promote" | "majit_ir::jit::promote" => Some("hint_promote"),
            "majit_metainterp::jit::promote_string" => Some("hint_promote_string"),
            "majit_metainterp::jit::promote_unicode" => Some("hint_promote_unicode"),
            _ => None,
        }
    }

    /// Devirtualize a callsite of the blanket
    /// `impl<T, U: From<T>> Into<U> for T` (`core::convert::<Impl>::into`).
    ///
    /// The callsite's `generics.trait_refs` carries the resolved
    /// `U: From<T>` obligation as a trait ref whose `trait_decl_ref`
    /// names `core::convert::From` and whose `kind` is
    /// `TraitImpl { id }` — the def_id of the selected `impl From<T>
    /// for U`.  Two outcomes:
    ///
    /// - The obligation's decl-ref type args are equal (`T == U`):
    ///   the reflexive `impl<T> From<T> for T` was selected and the
    ///   whole conversion is a `T -> T` identity —
    ///   [`IntoDevirt::Identity`].
    /// - Otherwise the impl's `methods` table binds the single `From`
    ///   method to the concrete `from` FunDecl. Its owner, trait-impl id,
    ///   and method form the devirtualized call target —
    ///   [`IntoDevirt::Target`]. The FunDecl id is load-bearing: several
    ///   `impl From<_> for Dynamic` bodies share the same owner/method pair,
    ///   and stamp uses that `from` FunDecl (`Bookkeeper.getdesc`).
    ///   `from` is an associated function (no `self` receiver), so the caller
    ///   must keep the `FunctionPath` shape (a `CallTarget::Method` hint would
    ///   bind the *argument* as a receiver).
    ///
    /// Returns `None` (caller keeps the blanket-into path) when the
    /// obligation is unresolved (`kind` is a clause/builtin rather
    /// than `TraitImpl`) or any table lookup misses.
    ///
    /// The same decision forwards the blanket
    /// `impl<T, U: TryFrom<T>> TryInto<U> for T`: `try_into` is
    /// `U::try_from(self)` (`ClassDesc.lookup`). Equal type args are
    /// not identity there — `TryFrom<T> for T` returns
    /// `Result<T, Infallible>`.
    pub(in crate::front::mir) fn blanket_into_devirt(
        &self,
        reg: &RegularCall,
    ) -> Option<IntoDevirt> {
        match &reg.kind {
            CallKind::Fun(_) => {
                let refs = reg.generics.get("trait_refs")?.as_array()?;
                if self.callee_is_blanket_into(reg) {
                    return self.from_obligation_devirt(refs);
                }
                if self.callee_is_blanket_try_into(reg) {
                    return self.try_from_obligation_devirt(refs);
                }
                None
            }
            // Blanket `TryFrom` / `impl Into<T>` copies `value.into()` as
            // `CallKind::Trait`. Same `U::from(self)` decision as the Fun
            // arm (`description.py` `ClassDesc.lookup`). A `TryInto`
            // trait ref is `U::try_from(self)` the same way.
            CallKind::Trait(payload) => self
                .into_devirt_from_trait_payload(payload)
                .or_else(|| self.try_into_devirt_from_trait_payload(payload)),
            _ => None,
        }
    }

    /// The method of trait impl `impl_id` that implements a method of
    /// trait `decl_id` (`ClassDesc.lookup` on the selected impl).
    fn impl_method_of_trait(&self, impl_id: u64, decl_id: u64) -> Option<u64> {
        self.llbc
            .trait_impl_methods(impl_id as usize)
            .iter()
            .find_map(|method| {
                let method = method.as_ref()?;
                if method.trait_id != Some(decl_id) {
                    return None;
                }
                method.fn_id
            })
    }

    /// The callee FunDecl is the blanket `TryInto` in `core::convert`.
    fn callee_is_blanket_try_into(&self, reg: &RegularCall) -> bool {
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return false;
        };
        self.llbc
            .fn_by_id(*id)
            .is_some_and(|fd| fun_decl_is_blanket_try_into(self.llbc, fd))
    }

    /// `Into<U> for T` whose type args are equal is identity; otherwise
    /// the nested `U: From<T>` obligation is [`Self::from_obligation_devirt`].
    pub(in crate::front::mir) fn into_devirt_from_trait_payload(
        &self,
        payload: &serde_json::Value,
    ) -> Option<IntoDevirt> {
        let tref = payload.as_array()?.first()?;
        let decl_id = traitref_decl_id(tref, self.llbc, 0)?;
        if !trait_decl_is_convert_into(self.llbc, decl_id) {
            return None;
        }
        let unwrapped = traitref_unwrap(tref, self.llbc, 0)?;
        if let Some(types) = crate::front::clause_spec::trait_decl_pred(unwrapped)
            .and_then(|decl| decl.get("generics"))
            .and_then(|generics| generics.get("types"))
            .and_then(serde_json::Value::as_array)
            && from_trait_args_are_reflexive(types)
        {
            return Some(IntoDevirt::Identity);
        }
        let from_refs = unwrapped
            .pointer("/kind/TraitImpl/generics/trait_refs")
            .and_then(serde_json::Value::as_array);
        from_refs.and_then(|refs| self.from_obligation_devirt(refs.as_slice()))
    }

    /// Walk `U: From<T>` trait refs: equal args are
    /// [`IntoDevirt::Identity`]; a selected impl is
    /// [`IntoDevirt::Target`] of that `from` (`spec_segments` plus its FunDecl id).
    pub(in crate::front::mir) fn from_obligation_devirt(
        &self,
        trait_refs: &[serde_json::Value],
    ) -> Option<IntoDevirt> {
        for tref in trait_refs {
            let Some(tref) = traitref_unwrap(tref, self.llbc, 0) else {
                continue;
            };
            let Some(decl) = crate::front::clause_spec::trait_decl_pred(tref) else {
                continue;
            };
            let Some(decl_id) = decl.get("id").and_then(serde_json::Value::as_u64) else {
                continue;
            };
            if !trait_decl_is_convert_from(self.llbc, decl_id) {
                continue;
            }
            // `U: From<T>` decl-ref generics carry `[U, T]`; equal
            // args select the reflexive blanket impl.  Compare by
            // hash-cons id so an inline `Value: [id, …]`
            // matches its `Deduplicated: id` reference.
            let types = decl.get("generics")?.get("types")?.as_array()?;
            if from_trait_args_are_reflexive(types) {
                return Some(IntoDevirt::Identity);
            }
            let impl_id = traitref_impl_id(tref, self.llbc, 0)?;
            let fn_id = self.impl_method_of_trait(impl_id, decl_id)?;
            let fd = self.llbc.fn_by_id(fn_id)?;
            let path = fd.item_meta.name_path_str();
            let leaf = path.rsplit("::").next().unwrap_or("from");
            return Some(IntoDevirt::Target {
                segments: spec_segments(self.llbc, fd, leaf),
                fn_id,
            });
        }
        None
    }

    /// `TryInto<U> for T` whose nested obligation is a selected
    /// `TryFrom` impl. Equal type args stay a call: the reflexive
    /// `TryFrom` returns `Result`, not `T` (`ClassDesc.lookup`).
    pub(in crate::front::mir) fn try_into_devirt_from_trait_payload(
        &self,
        payload: &serde_json::Value,
    ) -> Option<IntoDevirt> {
        let tref = payload.as_array()?.first()?;
        let decl_id = traitref_decl_id(tref, self.llbc, 0)?;
        if !trait_decl_is_convert_try_into(self.llbc, decl_id) {
            return None;
        }
        let unwrapped = traitref_unwrap(tref, self.llbc, 0)?;
        let impl_id = traitref_impl_id(unwrapped, self.llbc, 0)?;
        let method_id = self.impl_method_of_trait(impl_id, decl_id)?;
        let method = self.llbc.fn_by_id(method_id)?;
        if !fun_decl_is_blanket_try_into(self.llbc, method) {
            return None;
        }
        let refs = unwrapped
            .pointer("/kind/TraitImpl/generics/trait_refs")
            .and_then(serde_json::Value::as_array)?;
        self.try_from_obligation_devirt(refs)
    }

    /// Walk `U: TryFrom<T>` trait refs. A selected impl is
    /// [`IntoDevirt::Target`] of that `try_from`.
    ///
    /// Segments are [`identity_segments`]: the path `lib.rs` registers
    /// for the FunDecl (`Bookkeeper.getdesc`), which still carries the
    /// `<Impl>` token `num_impl_method_leaf` reads. Integer
    /// `try_from` then lowers as `rarithmetic.py` `intmask` / `r_uint`.
    /// Equal type args are not [`IntoDevirt::Identity`].
    pub(in crate::front::mir) fn try_from_obligation_devirt(
        &self,
        trait_refs: &[serde_json::Value],
    ) -> Option<IntoDevirt> {
        for tref in trait_refs {
            let Some(tref) = traitref_unwrap(tref, self.llbc, 0) else {
                continue;
            };
            let Some(decl) = crate::front::clause_spec::trait_decl_pred(tref) else {
                continue;
            };
            let Some(decl_id) = decl.get("id").and_then(serde_json::Value::as_u64) else {
                continue;
            };
            if !trait_decl_is_convert_try_from(self.llbc, decl_id) {
                continue;
            }
            let Some(impl_id) = traitref_impl_id(tref, self.llbc, 0) else {
                continue;
            };
            let fn_id = self.impl_method_of_trait(impl_id, decl_id)?;
            let fd = self.llbc.fn_by_id(fn_id)?;
            let path = fd.item_meta.name_path_str();
            let leaf = path.rsplit("::").next().unwrap_or("try_from");
            return Some(IntoDevirt::Target {
                segments: identity_segments(self.llbc, fd, leaf),
                fn_id,
            });
        }
        None
    }

    /// FunDecl of the graph [`Self::call_target_segments`] names. Blanket
    /// `Into` retargets harvest to the selected `From::from`; stamp that
    /// FunDecl, not the Into declaration still sitting on the RegularCall.
    pub(in crate::front::mir) fn call_target_fun_decl_id(&self, reg: &RegularCall) -> Option<u64> {
        match self.blanket_into_devirt(reg) {
            Some(IntoDevirt::Target { fn_id, .. }) => Some(fn_id),
            _ => regular_call_fun_decl_id(&reg.kind),
        }
    }

    /// Blanket `Into` whose instantiated source and destination are the
    /// same type — `T -> T` identity when the `U: From<T>` obligation is
    /// still a `Clause` (a copied spec body) so
    /// [`Self::from_obligation_devirt`] has nothing to read.
    pub(in crate::front::mir) fn into_place_types_identity(
        &self,
        reg: &RegularCall,
        first_arg_ty: Option<&TyRef>,
        dest_ty: &TyRef,
    ) -> bool {
        if !self.call_is_convert_into(reg) {
            return false;
        }
        let Some(src) = first_arg_ty.and_then(|ty| self.tyref_body(ty)) else {
            return false;
        };
        let Some(dst) = self.tyref_body(dest_ty) else {
            return false;
        };
        from_trait_args_are_reflexive(&[src.clone(), dst.clone()])
    }

    fn call_is_convert_into(&self, reg: &RegularCall) -> bool {
        match &reg.kind {
            CallKind::Fun(_) => self.callee_is_blanket_into(reg),
            CallKind::Trait(payload) => payload
                .as_array()
                .and_then(|arr| arr.first())
                .and_then(|tref| traitref_decl_id(tref, self.llbc, 0))
                .is_some_and(|decl_id| trait_decl_is_convert_into(self.llbc, decl_id)),
            _ => false,
        }
    }

    /// `msg.into()` on a generic parameter bound `T: Into<String>` or
    /// `T: Into<Wtf8Buf>` — a `CallKind::Trait` whose trait ref is a
    /// *clause* (no resolved impl for [`Self::blanket_into_devirt`] to
    /// read).  The blanket `impl<T, U: From<T>> Into<U> for T` makes the
    /// result `U::from(self)`; for a string-family or os-path-family
    /// target the conversion is identity in the lifted value model
    /// (`String`, `&str`, `Wtf8`, `Wtf8Buf`, `PathBuf` all lower to the
    /// immutable rpy_string / `rpath.py` `s_Str0`), so the caller may
    /// alias the destination to the argument.  The callsite's `dest`
    /// type *is* the trait ref's target type argument, so it is the
    /// only payload field consulted besides the trait identity.
    pub(in crate::front::mir) fn trait_clause_into_string_identity(
        &self,
        reg: &RegularCall,
        dest_ty: &TyRef,
    ) -> bool {
        let CallKind::Trait(v) = &reg.kind else {
            return false;
        };
        let Some(traitref) = v.as_array().and_then(|a| a.first()) else {
            return false;
        };
        let Some(trait_id) = traitref_decl_id(traitref, self.llbc, 0) else {
            return false;
        };
        let is_into = self
            .llbc
            .trait_by_id(trait_id)
            .is_some_and(|td| td.item_meta.name_path_str() == "core::convert::Into");
        is_into && tyref_is_string_or_os_path_family(dest_ty, self.llbc)
    }

    /// Opaque `From::from` whose source and destination are both the
    /// string/path family. The blanket `Into::into` is `U::from(self)`
    /// (`core::convert::<Impl>::into`); std's `From<&str> for String` and
    /// `From<String> for PathBuf` are Opaque in the LLBC, so the Trait
    /// call residualizes as `["From","from"]`. At annotation they are
    /// identity (`rstr.py` one string type; `rpath.py` `_posix_rnormpath`
    /// `s_Str0`). `From<Vec<u8>> for OsString` has a non-string source
    /// and keeps the Call.
    pub(in crate::front::mir) fn from_string_path_identity(
        &self,
        reg: &RegularCall,
        first_arg_ty: Option<&TyRef>,
        dest_ty: &TyRef,
    ) -> bool {
        if !self.callee_is_from_from(reg) {
            return false;
        }
        let Some(src) = first_arg_ty else {
            return false;
        };
        tyref_is_string_or_os_path_family(src, self.llbc)
            && tyref_is_string_or_os_path_family(dest_ty, self.llbc)
    }

    /// Whether the FunDecl's first signature input is the given ADT,
    /// possibly behind reference / raw-pointer layers (`self: Owner`,
    /// `&Owner`, `&mut Owner`, `*const/mut Owner`).  Distinguishes a
    /// real method from an associated function of the same impl block.
    pub(in crate::front::mir) fn first_input_is_adt(&self, fd: &FunDecl, adt_def_id: u64) -> bool {
        let Some(first) = fd.signature.inputs.first() else {
            return false;
        };
        let Some(mut v) = self.tyref_body(first) else {
            return false;
        };
        loop {
            let Some(obj) = v.as_object() else {
                return false;
            };
            if let Some(id) = obj.get("Deduplicated").and_then(serde_json::Value::as_u64) {
                match self.llbc.dedup_body(id) {
                    Some(b) => {
                        v = b;
                        continue;
                    }
                    None => return false,
                }
            }
            if let Some(arr) = obj.get("Value").and_then(serde_json::Value::as_array)
                && arr.len() == 2
            {
                v = &arr[1];
                continue;
            }
            // `{"Ref": [region, ty, kind]}` / `{"RawPtr": [ty, kind]}`.
            if let Some(arr) = obj.get("Ref").and_then(serde_json::Value::as_array) {
                match arr.get(1) {
                    Some(inner) => {
                        v = inner;
                        continue;
                    }
                    None => return false,
                }
            }
            if let Some(arr) = obj.get("RawPtr").and_then(serde_json::Value::as_array) {
                match arr.first() {
                    Some(inner) => {
                        v = inner;
                        continue;
                    }
                    None => return false,
                }
            }
            return inline_adt_def_id(v)
                .is_some_and(|id| same_nominal_adt(self.llbc, id, adt_def_id));
        }
    }

    /// Decode the receiver type's ADT `def_id` from an `Impl` NameSeg
    /// payload.  Two shapes:
    ///
    /// - **InherentImplBlock**: `{"Ty": {"skip_binder": <TyExpr>}}` where
    ///   `<TyExpr>` is the type expression of `Self` in the impl block.
    ///   It can be inline (`Value: [id, body]`) or
    ///   deduplicated (`Deduplicated: id`).  When inline, the body
    ///   carries the ADT def_id directly (`{"Adt": {"id": <def_id>}}`);
    ///   when deduplicated, we consult [`Self::dedup_to_adt_def_id`]
    ///   which lazy-builds a per-LLBC `dedup_id → adt_def_id` index
    ///   from the inline forms scattered across the LLBC.
    ///
    /// - **TraitImplBlock**: `{"Trait": <trait_impl_id>}` — indirect
    ///   through the opaque `trait_impls` array to find the impl's
    ///   first concrete type argument, then resolve through the same
    ///   inline-or-dedup path.
    pub(in crate::front::mir) fn resolve_impl_owner_adt_def_id(
        &self,
        impl_seg: &NameSeg,
    ) -> Option<u64> {
        resolve_impl_owner_adt_def_id_free(self.llbc, impl_seg)
    }

    /// Resolve a Charon type expression to the underlying ADT
    /// `def_id`, whether the expression is inline
    /// (`Value: [_, body]`) or deduplicated
    /// (`Deduplicated: id`).  Returns `None` for non-ADT shapes
    /// (primitives, references, tuples).
    pub(in crate::front::mir) fn resolve_tyexpr_to_adt_def_id(
        &self,
        ty: &serde_json::Value,
    ) -> Option<u64> {
        resolve_tyexpr_to_adt_def_id_free(self.llbc, ty)
    }

    /// Alias `Arg::<T>::get(self, arg: OpArg) -> T`
    /// (`rustpython_compiler_core::bytecode::instruction`, instruction.rs)
    /// to its `OpArg` argument.  `Arg<T>` is the zero-sized oparg marker
    /// ([`tyref_is_bytecode_arg_marker`]) and `OpArg` is the transparent
    /// `struct OpArg(u32)` newtype, both modeled as a plain integer (the
    /// raw operand) — see [`tyref_is_oparg`].
    /// The body is `T::try_from(u32::from(arg)).unwrap()`, and every
    /// `OpArgType` (`VarNum` / `VarNums` / `u32`) is a transparent newtype
    /// over `u32`, so the result's bits equal `u32::from(arg)` — the
    /// argument's own integer value.  Returning `arg` (`args[1]`) directly
    /// is the identity the marker `self` is dropped around.
    /// The leaf is compared through [`crate::front::clause_spec::unspecialized_leaf`]
    /// so a `get__spec_*` copy (`FunctionDesc.cachedgraph`) aliases the same way.
    ///
    /// Without this the `.get` method call lowers to `getattr(Integer,
    /// "get")` on the integer `self` marker — an attribute the annotator
    /// cannot type (the dominant `Cannot find attribute "get" on Integer`
    /// wall behind `complete_pending_blocks` for the opcode-dispatch
    /// handler family, which all read their operand via `<field>.get(op_arg)`).
    ///
    /// Identified by the second input being the `oparg::OpArg` type: no
    /// other `.get` (slice / `Vec` / map) takes an `OpArg`, and the
    /// concrete `OpArg` resolves robustly where the generic `self: Arg<T>`
    /// marker would not.  Returns `None` for any other `.get` so those
    /// keep the `Call` form.
    pub(in crate::front::mir) fn oparg_arg_get_alias(
        &self,
        kind: &CallKind,
        segments: &[String],
        args: &[Variable],
        dest_ty: &TyRef,
    ) -> Option<Variable> {
        if call_template_leaf(segments) != Some("get") {
            return None;
        }
        let CallKind::Fun(FunId::Regular { id }) = kind else {
            return None;
        };
        let fd = self.llbc.fn_by_id(*id)?;
        // The `OpArg` argument (`inputs[1]` — `args[1]`, after the
        // `self` receiver) is the operand value.
        let oparg_ty = fd.signature.inputs.get(1)?;
        // `OpArg` is `Opaque` in the LLBC (external crate), so resolve it
        // by qualified name rather than structural shape.
        if !adt_path_of_tyref(oparg_ty, self.llbc).is_some_and(|p| p.ends_with("oparg::OpArg")) {
            return None;
        }
        // A fieldless-enum result (`Arg::<SpecialMethod>::get`) must keep
        // its `Ref` enum shape.  Aliasing to the bare integer operand
        // would make the downstream `match`'s `Rvalue::Discriminant` read
        // a `__discriminant` field off an integer base — a
        // `getfield_gc_i_pure/id>i` opname no blackhole handler covers.
        // The generic `fd.signature.output` is the type parameter `T`, so
        // key off the call's concrete destination type instead.  Only the
        // int-newtype results (`VarNum` / `u32`, whose bits *are* the
        // operand) alias; the enum keeps the canonical `…/rd>i` read.
        // A record result (`Arg::<UnpackExArgs>::get`) is split out of the
        // operand by its `From<u32>`, so it keeps the call as well.
        if self.tyref_is_fieldless_enum(dest_ty) || tyref_is_oparg_record(dest_ty, self.llbc) {
            return None;
        }
        args.get(1).cloned()
    }

    /// `Arg::<T>::try_get` is `T::try_from(u32::from(arg))` with `T` a
    /// `newtype_oparg!` wrapper. The blanket `From` impl is always-`Ok`
    /// identity on that integer (`objectmodel` has no such call; RPython
    /// opcode dispatch reads the operand word). Unique look-inside of the
    /// spec copy residualizes `CallKind::Trait` `TryFrom::try_from` until
    /// this rewrite materializes `Ok(arg)`.
    pub(in crate::front::mir) fn try_lower_oparg_try_from(
        &mut self,
        mir_bb: usize,
        segments: &[String],
        args: &[Variable],
        dest_local: usize,
        dest_ty: &TyRef,
        target: usize,
    ) -> Result<bool, LowerError> {
        let Some(leaf) = segments.last() else {
            return Ok(false);
        };
        if crate::front::clause_spec::unspecialized_leaf(leaf) != "try_from" {
            return Ok(false);
        }
        let is_trait_try_from = matches!(
            segments,
            [trait_leaf, method]
                if crate::front::clause_spec::unspecialized_leaf(trait_leaf) == "TryFrom"
                    && crate::front::clause_spec::unspecialized_leaf(method) == "try_from"
        );
        let is_core_try_from = segments.first().is_some_and(|s| s == "core");
        if !is_trait_try_from && !is_core_try_from {
            return Ok(false);
        }
        let [arg] = args else {
            return Ok(false);
        };
        if !crate::front::result_exc::tyref_is_result(dest_ty, self.llbc) {
            return Ok(false);
        }
        let Some(ok_ty) = self.tyref_adt_type_arg(dest_ty, 0) else {
            return Ok(false);
        };
        if !tyref_is_oparg(&ok_ty, self.llbc) {
            return Ok(false);
        }
        let Some(def_id) = self.tyref_adt_def_id(dest_ty) else {
            return Ok(false);
        };
        let Some(td) = self.llbc.type_by_id(def_id) else {
            return Ok(false);
        };
        let owner = format!(
            "{}{}",
            td.item_meta.name_path(),
            tyref_enum_instantiation_suffix(dest_ty, self.llbc, self.tombstoned_leaves)
        );
        let bb_id = self.emit_bb(mir_bb);
        let disc = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(disc.clone()),
            kind: OpKind::ConstInt(0),
        });
        let payload_owner =
            Self::tagged_pair_payload_owner(td, &owner, 0).unwrap_or_else(|| owner.clone());
        self.emit_tagged_pair_aggregate(
            mir_bb,
            &owner,
            &payload_owner,
            disc,
            arg.clone(),
            dest_local,
            target,
        )?;
        Ok(true)
    }

    /// Alias the transparent `OpArgType` conversions to their single
    /// argument.  Each oparg newtype is `#[repr(transparent)]` over
    /// `u32` and the fieldless oparg enums carry their operand as the
    /// discriminant, so — once the operand is modeled as an integer
    /// ([`tyref_is_oparg`], [`oparg_arg_get_alias`]) — every conversion
    /// below is the identity on that integer:
    ///   * the inherent `as_u32` / `as_usize` extractors and the
    ///     `from_u32` constructor (`newtype_oparg!`), and
    ///   * the `From` conversions (`u32::from(oparg)` for a newtype, the
    ///     `__discriminant` read for a fieldless enum).
    ///     Gated on the defining impl living in `bytecode::oparg` so the
    ///     generic `from` / `as_u32` / `as_usize` names cannot match
    ///     unrelated types. A conversion from or to a record
    ///     ([`tyref_is_oparg_record`]) is not an identity.
    pub(in crate::front::mir) fn oparg_value_alias(
        &self,
        segments: &[String],
        args: &[Variable],
        arg_ty: Option<&TyRef>,
        dest_ty: &TyRef,
    ) -> Option<Variable> {
        let [arg] = args else {
            return None;
        };
        if arg_ty
            .into_iter()
            .chain([dest_ty])
            .any(|ty| tyref_is_oparg_record(ty, self.llbc))
        {
            return None;
        }
        let [first, .., module, impl_seg, leaf] = segments else {
            return None;
        };
        if first.as_str() != "rustpython_compiler_core"
            || module.as_str() != "oparg"
            || impl_seg.as_str() != "<Impl>"
            || !matches!(
                crate::front::clause_spec::template_callable_leaf(leaf),
                "as_u32" | "as_usize" | "from_u32" | "from"
            )
        {
            return None;
        }
        Some(arg.clone())
    }

    /// Identity-passthrough stdlib wrappers that return their sole
    /// argument unchanged: `core::hint::must_use` (the `#[must_use]` lint
    /// shim, `must_use<T>(x: T) -> T { x }`) and `core::convert::identity`.
    /// Aliasing the destination to the argument keeps the result kind
    /// following the operand — both are generic over `T` — where a
    /// residual `Call` Skips "not registered" and a fixed-type stub would
    /// mistype a non-ref argument.  Mirrors the `Rvalue::Use` no-copy
    /// alias.  `must_use` is the immediate consumer of every
    /// `alloc::fmt::format` result, so leaving it residual blocks the
    /// whole error-message helper from rtyping.
    pub(in crate::front::mir) fn identity_passthrough_alias(
        &self,
        segments: &[String],
        args: &[Variable],
    ) -> Option<Variable> {
        let [arg] = args else {
            return None;
        };
        // `fmt::Arguments::from_str(s)` is the no-placeholder `format_args!`
        // — the constructed `Arguments` renders to exactly its `&str`
        // argument, so the rendered value *is* that string.  Alias it to
        // `s`, dropping the graph-less `Arguments::from_str` extern: the
        // literal-message chains it heads dead-end in synthetic panic
        // `Option`s pyre replaces with host exception constants, or thread
        // into `Write::write_fmt` (whose own graph-less extern keeps those
        // subjects residual) — no `alloc::fmt::format` consumes one.  This
        // is the same transparent passthrough `must_use` / `identity` take.
        // `from_str_nonconst(s) { Arguments::from_str(s) }` is the identical
        // constructor emitted for a no-placeholder `format_args!` in a
        // non-`const` body (the C-module `#[new]`/setter gateways), so it
        // aliases the same way.
        if call_path_ends_with(segments, &["Arguments", "from_str"])
            || call_path_ends_with(segments, &["Arguments", "from_str_nonconst"])
        {
            return Some(arg.clone());
        }
        // `rlib/debug.py check_not_access_directly` — upstream's
        // `specialize_call` is `hop.inputarg(hop.args_r[0], arg=0)`, i.e. the
        // identity once the annotator's assert has run. The assert half is
        // registered in `annotator/builtin.rs`; this is the other half, and
        // without it the marker would sit as a residual call on the caller's
        // path instead of vanishing the way it does upstream.
        if call_path_ends_with(segments, &["debug", "check_not_access_directly"]) {
            return Some(arg.clone());
        }
        if call_path_ends_with(segments, &["core", "hint", "must_use"])
            || call_path_ends_with(segments, &["core", "convert", "identity"])
        {
            return Some(arg.clone());
        }
        None
    }

    /// The `NonNull<T>` niche identities.  A `NonNull<T>` modelling an object
    /// pointer is represented by its raw `*mut T`, so both constructors and
    /// the pointer accessor are the identity on their single operand:
    ///
    /// - `NonNull::new(p) -> Option<NonNull<T>>` — the niche `Option`
    ///   represents `None` as null and `Some(p)` as the pointer, so the
    ///   constructed value *is* `p`.  Gated on the destination being that
    ///   niche `Option<NonNull>` (`tyref_is_niche_option_ptr`).
    /// - `NonNull::new_unchecked(p) -> NonNull<T>` — the same word as `p`.
    ///   RPython has no `NonNull`; this is `same_as` / `cast_pointer`.
    /// - `NonNull::as_ptr(self) -> *mut T` — reads the pointer back out, which
    ///   is the receiver itself.
    ///
    /// Aliasing drops the graph-less `NonNull` externs (otherwise "not
    /// registered" in the rtyper census), mirroring the payload/discriminant
    /// niche folds.
    pub(in crate::front::mir) fn nonnull_new_identity_alias(
        &self,
        segments: &[String],
        args: &[Variable],
        dest_ty: &TyRef,
    ) -> Option<Variable> {
        let [arg] = args else {
            return None;
        };
        if call_path_ends_with(segments, &["non_null", "NonNull", "new"])
            && self.tyref_is_niche_option_ptr(dest_ty)
        {
            return Some(arg.clone());
        }
        if call_path_ends_with(segments, &["non_null", "NonNull", "new_unchecked"])
            || call_path_ends_with(segments, &["non_null", "NonNull", "as_ptr"])
        {
            return Some(arg.clone());
        }
        None
    }
}

/// Live values for splicing `ge(stop, 0)` after `close_call_diamond`
/// overwrites the Some-arm terminator.
struct StripSuffixGeFixup {
    some_bb: BlockId,
    ok_bb: BlockId,
    ge_disc: Variable,
    ok_sources: Vec<Variable>,
    some_inputs: Vec<Variable>,
    ok_inputs: Vec<Variable>,
}

fn emit_str_marker_call(
    graph: &mut crate::model::FunctionGraph,
    bb: BlockId,
    marker: &str,
    args: Vec<Variable>,
    result_ty: ValueType,
) -> Variable {
    let result = graph.alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
    graph.block_mut(bb).operations.push(SpaceOperation {
        result: Some(result.clone()),
        kind: OpKind::Call {
            target: CallTarget::FunctionPath {
                segments: vec![marker.to_string()],
                resolved_path: None,
                fun_decl_id: None,
                specialization: crate::parse::GraphSpecialization::Regular,
                generic_rust_args: Vec::new(),
                is_closure_body: false,
            },
            args: crate::model::call_args(args),
            result_ty,
        },
    });
    result
}

/// `core::str::<Impl>::<leaf>` (an inherent `str` method; the LLBC name is
/// `core` / `str` / inherent impl block / leaf, rendered by `name_path_str`)
/// or the free `core::str::<leaf>`. The owner is matched by the whole path,
/// so a user module named `str` is not taken for the standard library.
fn core_str_leaf(path: &str) -> Option<&str> {
    let segs: Vec<&str> = path.split("::").collect();
    match segs.as_slice() {
        ["core", "str", "<Impl>", leaf] | ["core", "str", leaf] => {
            Some(crate::front::clause_spec::unspecialized_leaf(leaf))
        }
        _ => None,
    }
}

/// `<core::sync::atomic::Atomic*>::<method>(&self, ..)` — an inherent
/// method of a std atomic, keyed on the receiver's type so a user type
/// with a `load` / `store` method of its own does not match.
pub(in crate::front::mir) fn is_atomic_method(
    llbc: &Llbc,
    reg: &RegularCall,
    method: &str,
) -> bool {
    let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
        return false;
    };
    let Some(fd) = llbc.fn_by_id(*id) else {
        return false;
    };
    let name = fd.item_meta.name_path_str();
    if name.rsplit("::").next() != Some(method) {
        return false;
    }
    fd.signature.inputs.first().is_some_and(|t| {
        adt_path_of_tyref(t, llbc).is_some_and(|p| {
            p.contains("::sync::atomic::")
                && p.rsplit("::")
                    .next()
                    .is_some_and(|leaf| leaf.starts_with("Atomic"))
        })
    })
}

pub(in crate::front::mir) fn is_atomic_load(llbc: &Llbc, reg: &RegularCall) -> bool {
    is_atomic_method(llbc, reg, "load")
}

pub(in crate::front::mir) fn is_atomic_store(llbc: &Llbc, reg: &RegularCall) -> bool {
    is_atomic_method(llbc, reg, "store")
}

/// `core::sync::atomic::Atomic*::from_ptr(p)` is a layout-transparent
/// pointer view.  Match the exact core associated function and require an
/// atomic output wrapper so unrelated `from_ptr` constructors (notably
/// `CStr::from_ptr`) keep their own semantics.
pub(in crate::front::mir) fn is_atomic_from_ptr_identity(
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    reg: &RegularCall,
) -> bool {
    let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
        return false;
    };
    llbc.fn_by_id(*id).is_some_and(|fd| {
        fd.item_meta.name_path_str() == "core::sync::atomic::<Impl>::from_ptr"
            && tyref_atomic_inner_value_type(
                &fd.signature.output,
                llbc,
                gc_struct_ids,
                raw_alloc_flavor_structs,
            )
            .is_some()
    })
}

/// Whole-local `copy` / `move` source of an rvalue, or `None`.
pub(in crate::front::mir) fn whole_local_copy_source(rvalue: &Rvalue) -> Option<usize> {
    match rvalue {
        Rvalue::Use(Operand::Copy(place) | Operand::Move(place), _) => match place.kind {
            PlaceKind::Local(src) => Some(src as usize),
            _ => None,
        },
        _ => None,
    }
}

/// `d = &(*s)` / `&raw (*s)`: exactly one `Deref` of a whole local `s`.
pub(in crate::front::mir) fn atomic_pure_reborrow_source(rvalue: &Rvalue) -> Option<usize> {
    place_pure_reborrow_source(&borrowed_place_referent(rvalue)?)
}

fn place_pure_reborrow_source(place: &Place) -> Option<usize> {
    match &place.kind {
        PlaceKind::Projection(inner, ProjectionElem::Atom(name)) if name == "Deref" => {
            match inner.kind {
                PlaceKind::Local(src) => Some(src as usize),
                _ => None,
            }
        }
        _ => None,
    }
}

/// `Deref(Local(s))` under trailing Field / Index projections. The trailing
/// vec is outer-first (the outermost projection first).
pub(in crate::front::mir) fn split_deref_local_projections(
    place: &Place,
) -> Option<(usize, Vec<(ProjectionElem, TyRef)>)> {
    let mut current = place;
    let mut trailing = Vec::new();
    loop {
        match &current.kind {
            PlaceKind::Projection(inner, elem)
                if elem.field_payload().is_some() || atomic_projection_elem_is_index(elem) =>
            {
                trailing.push((clone_projection_elem(elem), clone_tyref(&current.ty)));
                current = inner;
            }
            _ => break,
        }
    }
    match &current.kind {
        PlaceKind::Projection(inner, ProjectionElem::Atom(name)) if name == "Deref" => {
            match inner.kind {
                PlaceKind::Local(src) => Some((src as usize, trailing)),
                _ => None,
            }
        }
        _ => None,
    }
}

pub(in crate::front::mir) fn append_projections(
    base: &Place,
    trailing: &[(ProjectionElem, TyRef)],
) -> Place {
    let mut result = clone_place(base);
    for (elem, ty) in trailing.iter().rev() {
        result = Place {
            kind: PlaceKind::Projection(Box::new(result), clone_projection_elem(elem)),
            ty: clone_tyref(ty),
        };
    }
    result
}

/// Borrow of `place` as an interior-pointer contribution
/// (`rptr.py InteriorPtrRepr`).
pub(in crate::front::mir) enum ParsedBorrow {
    /// `&(*s)` / `&raw (*s)`.
    PureReborrow {
        src: usize,
    },
    /// `Deref(Local(s))` plus one or more Field / Index projections.
    DerefLocal {
        src: usize,
        path: Vec<ShapeElem>,
        trailing: Vec<(ProjectionElem, TyRef)>,
    },
    PinnedStatic {
        id: u64,
        path: Vec<ShapeElem>,
    },
    PinnedLocal {
        local: usize,
        path: Vec<ShapeElem>,
    },
    Invalid,
}

/// Classify a borrowed place. `gc_mut_ref_params` rejects a pinned local
/// that is a GC `&mut` param.
pub(in crate::front::mir) fn parse_borrow_place(
    place: &Place,
    gc_mut_ref_params: &std::collections::HashSet<usize>,
) -> ParsedBorrow {
    let mut current = place;
    let mut path_rev = Vec::new();
    let mut trailing = Vec::new();
    loop {
        match &current.kind {
            PlaceKind::Projection(inner, elem) if elem.field_payload().is_some() => {
                let Some(payload) = elem.field_payload() else {
                    return ParsedBorrow::Invalid;
                };
                path_rev.push(ShapeElem::Field(payload.clone()));
                trailing.push((clone_projection_elem(elem), clone_tyref(&current.ty)));
                current = inner;
            }
            PlaceKind::Projection(inner, elem) if atomic_projection_elem_is_index(elem) => {
                match shape_elem_from_index(elem) {
                    Some(elem_shape) => path_rev.push(elem_shape),
                    None => return ParsedBorrow::Invalid,
                }
                trailing.push((clone_projection_elem(elem), clone_tyref(&current.ty)));
                current = inner;
            }
            _ => break,
        }
    }
    path_rev.reverse();
    let path = path_rev;
    match &current.kind {
        PlaceKind::Projection(inner, ProjectionElem::Atom(name)) if name == "Deref" => {
            match inner.kind {
                PlaceKind::Local(src) => {
                    if path.is_empty() {
                        ParsedBorrow::PureReborrow { src: src as usize }
                    } else {
                        ParsedBorrow::DerefLocal {
                            src: src as usize,
                            path,
                            trailing,
                        }
                    }
                }
                _ => ParsedBorrow::Invalid,
            }
        }
        PlaceKind::Global { id, .. } => ParsedBorrow::PinnedStatic { id: *id, path },
        PlaceKind::Local(local) => {
            let local = *local as usize;
            if gc_mut_ref_params.contains(&local) {
                ParsedBorrow::Invalid
            } else {
                ParsedBorrow::PinnedLocal { local, path }
            }
        }
        _ => ParsedBorrow::Invalid,
    }
}

fn shape_elem_from_index(elem: &ProjectionElem) -> Option<ShapeElem> {
    let ProjectionElem::Tagged(value) = elem else {
        return None;
    };
    let index = value.as_object().and_then(|obj| obj.get("Index"))?;
    let offset = index.get("offset")?;
    match serde_json::from_value::<Operand>(offset.clone()) {
        Ok(Operand::Const(_)) => Some(ShapeElem::ConstIndex(index.clone())),
        Ok(Operand::Copy(place) | Operand::Move(place)) => match place.kind {
            PlaceKind::Local(_) => Some(ShapeElem::DynIndex),
            _ => None,
        },
        _ => None,
    }
}

/// Dynamic `Index` operand locals of the Field / Index suffix of `place`,
/// inner-first (`rptr.py rtype_getitem`).
pub(in crate::front::mir) fn dyn_index_locals_inner_first(place: &Place) -> Vec<usize> {
    let mut current = place;
    let mut locals = Vec::new();
    loop {
        match &current.kind {
            PlaceKind::Projection(inner, elem) if elem.field_payload().is_some() => {
                current = inner;
            }
            PlaceKind::Projection(inner, elem) if atomic_projection_elem_is_index(elem) => {
                if let Some(local) = atomic_index_operand_local(elem) {
                    locals.push(local);
                }
                current = inner;
            }
            _ => break,
        }
    }
    locals.reverse();
    locals
}

/// `Deref` root local of a representative interior template.
pub(in crate::front::mir) fn interior_deref_root_local(place: &Place) -> Option<usize> {
    let mut current = place;
    loop {
        match &current.kind {
            PlaceKind::Projection(inner, elem)
                if elem.field_payload().is_some() || atomic_projection_elem_is_index(elem) =>
            {
                current = inner;
            }
            PlaceKind::Projection(inner, ProjectionElem::Atom(name)) if name == "Deref" => {
                match inner.kind {
                    PlaceKind::Local(root) => return Some(root as usize),
                    _ => return None,
                }
            }
            _ => return None,
        }
    }
}

/// Rewrite each `DynIndex` operand of `place` to `Copy(Local(slot))` in
/// path order (`rptr.py rtype_getitem`).
pub(in crate::front::mir) fn rewrite_interior_index_slots(place: Place, slots: &[usize]) -> Place {
    let mut next = 0;
    rewrite_interior_index_slots_rec(place, slots, &mut next)
}

fn rewrite_interior_index_slots_rec(place: Place, slots: &[usize], next: &mut usize) -> Place {
    match place.kind {
        PlaceKind::Projection(inner, elem) => {
            let inner = rewrite_interior_index_slots_rec(*inner, slots, next);
            let elem = if atomic_index_operand_local(&elem).is_some() {
                match slots.get(*next) {
                    Some(&slot) => {
                        *next += 1;
                        match rewrite_index_elem_to_local(&elem, slot) {
                            Some(rewritten) => rewritten,
                            None => elem,
                        }
                    }
                    None => elem,
                }
            } else {
                elem
            };
            Place {
                kind: PlaceKind::Projection(Box::new(inner), elem),
                ty: place.ty,
            }
        }
        kind => Place { kind, ty: place.ty },
    }
}

fn rewrite_index_elem_to_local(elem: &ProjectionElem, slot: usize) -> Option<ProjectionElem> {
    let ProjectionElem::Tagged(value) = elem else {
        return None;
    };
    let mut value = value.clone();
    let index = value.get_mut("Index")?.as_object_mut()?;
    let offset = index.get_mut("offset")?;
    let inner = majit_charon_reader::ullbc::operand_json_place(offset)?.clone();
    let mut place = inner;
    place["kind"] = serde_json::json!({"Local": slot as u64});
    *offset = serde_json::json!({"Read": place});
    Some(ProjectionElem::Tagged(value))
}

fn atomic_index_operand_local(elem: &ProjectionElem) -> Option<usize> {
    let ProjectionElem::Tagged(value) = elem else {
        return None;
    };
    let index = value.as_object().and_then(|obj| obj.get("Index"))?;
    let offset = index.get("offset")?;
    let op: Operand = serde_json::from_value(offset.clone()).ok()?;
    operand_local(Some(&op))
}

fn atomic_projection_elem_is_index(elem: &ProjectionElem) -> bool {
    matches!(
        elem,
        ProjectionElem::Tagged(value)
            if value.as_object().is_some_and(|obj| obj.contains_key("Index"))
    )
}

pub(in crate::front::mir) fn tyrefs_equal(a: &TyRef, b: &TyRef) -> bool {
    match (a, b) {
        (TyRef::Dedup { id: left }, TyRef::Dedup { id: right }) => left == right,
        (TyRef::Inline { value: left }, TyRef::Inline { value: right }) => left == right,
        (TyRef::Other(left), TyRef::Other(right)) => left == right,
        _ => false,
    }
}

pub(in crate::front::mir) fn shapes_equal(a: &Shape, b: &Shape) -> bool {
    if !shape_roots_equal(&a.root, &b.root) || a.path.len() != b.path.len() {
        return false;
    }
    a.path.iter().zip(b.path.iter()).all(|(l, r)| l == r)
}

fn shape_roots_equal(a: &ShapeRoot, b: &ShapeRoot) -> bool {
    match (a, b) {
        (ShapeRoot::Deref { ty: left }, ShapeRoot::Deref { ty: right }) => {
            tyrefs_equal(left, right)
        }
        (ShapeRoot::PinnedStatic { id: left }, ShapeRoot::PinnedStatic { id: right }) => {
            left == right
        }
        (ShapeRoot::PinnedLocal { local: left }, ShapeRoot::PinnedLocal { local: right }) => {
            left == right
        }
        _ => false,
    }
}

pub(in crate::front::mir) fn atomic_classes_equal(a: &AtomicClass, b: &AtomicClass) -> bool {
    match (a, b) {
        (AtomicClass::Unknown, AtomicClass::Unknown)
        | (AtomicClass::Plain, AtomicClass::Plain)
        | (AtomicClass::Invalid, AtomicClass::Invalid) => true,
        (AtomicClass::Interior(left), AtomicClass::Interior(right)) => shapes_equal(left, right),
        _ => false,
    }
}

pub(in crate::front::mir) fn join_atomic_class(
    a: AtomicClass,
    a_template: Option<Place>,
    b: AtomicClass,
    b_template: Option<Place>,
) -> (AtomicClass, Option<Place>) {
    match (&a, &b) {
        (AtomicClass::Unknown, _) => (b, b_template),
        (_, AtomicClass::Unknown) => (a, a_template),
        (AtomicClass::Invalid, _) | (_, AtomicClass::Invalid) => (AtomicClass::Invalid, None),
        (AtomicClass::Plain, AtomicClass::Plain) => (AtomicClass::Plain, None),
        (AtomicClass::Interior(left), AtomicClass::Interior(right))
            if shapes_equal(left, right) =>
        {
            (a, a_template.or(b_template))
        }
        _ => (AtomicClass::Invalid, None),
    }
}

#[cfg(test)]
mod tests;

/// [`Lowering::is_string_family_default`] of a call no lowering owns.
pub(in crate::front::mir) fn regular_call_is_string_family_default(
    llbc: &Llbc,
    reg: &RegularCall,
    dest_ty: &TyRef,
) -> bool {
    let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
        return false;
    };
    let Some(fd) = llbc.fn_by_id(*id) else {
        return false;
    };
    let path = fd.item_meta.name_path();
    (is_core_default_path(path.as_str())
        || is_alloc_string_default_path(path.as_str())
        || is_alloc_string_new_path(path.as_str()))
        && tyref_is_string_family(dest_ty, llbc)
}
