//! Low-level list/str views (pair/window/str-view/list-view; `rlist.py` / `rstr.py` reprs).
//!
//! A shaped tuple whose item is a nested `(ptr, len)` 2-tuple stores that
//! item as a pointer to the inner tuple's own GcStruct
//! (`rtuple.py` `TupleRepr.getitem_internal` / `newtuple`).

use super::*;
use crate::fat_ptr_layout::{f1_slice_item, object_pointer_item_spelling};

/// Transfer of a whole-owner fact for one `&mut [u8]` slot local.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::front::mir) enum WholeOwnerClass {
    Set,
    Clear,
    Inherit(usize),
}

/// Inherent `[T]` method FunDecl `name_path`. Template
/// `core::slice::<Impl>::{leaf}`; FUN_DECL_IDENT `core::slice::[v0]::{leaf}`.
pub(in crate::front::mir) fn core_slice_inherent_leaf(path: &str) -> Option<&str> {
    let rest = path.strip_prefix("core::slice::")?;
    let (owner, leaf) = rest.rsplit_once("::")?;
    matches!(owner, "<Impl>" | "[v0]").then_some(leaf)
}

/// Leftover F1 `&[T]`: two-word F1 storage that is not a harvested
/// pair-slice item (`PAIR_SLICE_ITEM_KINDS`). The representation is the
/// declared type (`rmodel.py` `Repr`; `callparse.py` `getrinputs` /
/// `getrresult`).
pub(in crate::front::mir) fn tyref_is_leftover_f1_pair(ty: &TyRef, llbc: &Llbc) -> bool {
    use crate::fat_ptr_layout::{SliceRepr, slice_repr};
    tyref_is_f1_shared_fat_slice(ty, llbc)
        && tyref_slice_item(ty, llbc)
            .is_some_and(|item| slice_repr(item, true) == SliceRepr::AddressPair)
}

/// [`crate::fat_ptr_layout::SliceItem`] of a one-level slice pointer, the
/// type-node reading of [`crate::fat_ptr_layout::spelling_slice_item`].
fn tyref_slice_item(ty: &TyRef, llbc: &Llbc) -> Option<crate::fat_ptr_layout::SliceItem> {
    use crate::fat_ptr_layout::SliceItem;
    let item = tyref_f1_shared_slice_item_node(ty, llbc)?;
    Some(
        if node_is_str_repr_item(&item, llbc) || node_holds_gc_pointer(&item, llbc) {
            SliceItem::ListInterned
        } else if json_ty_scalar_element_spelling(&item, llbc).as_deref() == Some("u8") {
            SliceItem::Byte
        } else if pair_item_kind_of_node(&item, llbc).is_some() {
            SliceItem::Word
        } else {
            SliceItem::Raw
        },
    )
}

/// Whether a value of type `node` is or contains a GC pointer
/// (`llmemory.GCREF` / `OBJECTPTR`). The GC traces no pointer inside raw
/// memory, so a list of such items is a GcArray of instances (`rlist.py`
/// `FixedSizeListRepr`), never a `CArrayPtr`. A pointer to other storage
/// (`&T`, `*const T`, `Vec<T>`) contains none.
fn node_holds_gc_pointer(node: &serde_json::Value, llbc: &Llbc) -> bool {
    if slice_item_node_is_object_pointer(node, llbc) {
        return true;
    }
    let ty = TyRef::Other(node.clone().into());
    if tyref_decl_names_gcref(&ty, llbc) {
        return true;
    }
    let Some(node) = type_node_peel_aliases_subst(node, llbc) else {
        return false;
    };
    let node = node.as_ref();
    if slice_item_node_is_object_pointer(node, llbc)
        || tyref_decl_names_gcref(&TyRef::Other(node.clone().into()), llbc)
    {
        return true;
    }
    if let Some(item) = node.get("Array").and_then(|array| array.get(0)) {
        return node_holds_gc_pointer(item, llbc);
    }
    if let Some(items) = tuple_node_items(node) {
        return items.iter().any(|item| node_holds_gc_pointer(item, llbc));
    }
    let Some(decl) = adt_node_def_id(node).and_then(|id| llbc.type_by_id(id)) else {
        return false;
    };
    let fields: Vec<&FieldDecl> = match &decl.kind {
        TypeDeclKind::Struct(fields) => fields.iter().collect(),
        TypeDeclKind::Enum(variants) => variants.iter().flat_map(|v| &v.fields).collect(),
        _ => return false,
    };
    fields.into_iter().any(|field| {
        let field_ty = substitute_spill_typevars(&field.ty, node, llbc)
            .unwrap_or_else(|| clone_tyref(&field.ty));
        tyref_node(&field_ty, llbc).is_some_and(|node| node_holds_gc_pointer(node, llbc))
    })
}

fn tuple_node_items(node: &serde_json::Value) -> Option<&Vec<serde_json::Value>> {
    let adt = node.get("Adt")?;
    if adt.get("builtin").and_then(serde_json::Value::as_str) != Some("Tuple") {
        return None;
    }
    adt.get("generics")?.get("types")?.as_array()
}

/// Whether `ty` is a slice field whose items contain a GC pointer that its
/// field spelling does not show (`&[(Wtf8Buf, PyObjectRef)]`). The annotator
/// types a field from that spelling, so it would read the list word as an
/// address (`rtyper.py` `getrepr`: one annotation, one Repr).
pub(in crate::front::mir) fn tyref_slice_field_hides_gc_items(ty: &TyRef, llbc: &Llbc) -> bool {
    if let Some(inner) = tyref_cell_payload(ty, llbc)
        .or_else(|| crate::front::result_exc::tyref_option_payload(ty, llbc))
    {
        return tyref_slice_field_hides_gc_items(&inner, llbc);
    }
    // Exclusive `&mut [T]` is the list header, not a pair with an address word.
    if tyref_is_fat_ref(ty, llbc) && ref_kind_is_mut(ty, llbc) {
        return false;
    }
    let Some(node) = tyref_node(ty, llbc).and_then(|node| strip_ty_indirections(node, llbc)) else {
        return false;
    };
    let pointee = type_node_box_pointee(node, llbc)
        .or_else(|| node.get("Ref")?.get(1))
        .or_else(|| node.get("RawPtr")?.get(0))
        .unwrap_or(node);
    let Some(item) =
        strip_ty_indirections(pointee, llbc).and_then(|pointee| pointee.get("Slice")?.get(0))
    else {
        return false;
    };
    let spelling = format!("&[{}]", charon_type_value_to_ast_string(item, llbc, 0));
    !node_is_str_repr_item(item, llbc)
        && node_holds_gc_pointer(item, llbc)
        && crate::fat_ptr_layout::spelling_slice_item(&spelling)
            != Some(crate::fat_ptr_layout::SliceItem::ListInterned)
}

/// Declared result whose data word is an address and whose length goes
/// through the caller's slot. [`dont_look_inside_return_token`] and
/// [`dont_look_inside_return_container_root`] answer one stub for it.
pub(in crate::front::mir) fn tyref_returns_address_pair(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_is_leftover_f1_slice_value(ty, llbc) || tyref_option_payload_is_leftover_f1(ty, llbc)
}

/// Leftover F1 slice value: `&[T]`, or Charon's peeled `[T]` referent.
/// A field `&[T]` peels to `[T]` (`spelling_pair_field_kind`); that
/// referent is `two_word_fat_struct` (`rtuple.py` `TupleRepr`), so the
/// data word is Address even when `&[T]` itself is a harvested pair.
pub(in crate::front::mir) fn tyref_is_leftover_f1_slice_value(ty: &TyRef, llbc: &Llbc) -> bool {
    if tyref_is_leftover_f1_pair(ty, llbc) {
        return true;
    }
    tyref_is_bare_unsized_slice(ty, llbc)
        && !tyref_is_bare_object_pointer_slice(ty, llbc)
        && !tyref_is_bare_u8_slice(ty, llbc)
        && tyref_pair_slice_item_kind(ty, llbc).is_none()
        && tyref_is_f1_two_word_field(ty, llbc)
        && !tyref_f1_slice_item_is_str_repr(ty, llbc)
        && !tyref_node(ty, llbc)
            .and_then(|node| strip_ty_indirections(node, llbc)?.get("Slice")?.get(0))
            .is_some_and(|item| node_holds_gc_pointer(item, llbc))
}

/// `core::slice::iter::Iter<T>`, or a reference to one, whose `&[T]` is
/// leftover F1.
pub(in crate::front::mir) fn tyref_is_leftover_f1_slice_iter(ty: &TyRef, llbc: &Llbc) -> bool {
    slice_iter_node(ty, llbc)
        .filter(|(path, _)| *path == "core::slice::iter::Iter")
        .is_some_and(|(_, item)| {
            let slice = serde_json::json!({"Ref": ["Erased", {"Slice": [item, null]}, "Shared"]});
            tyref_is_leftover_f1_pair(&TyRef::Other(slice.into()), llbc)
        })
}

/// Body-local `Box<[T]>` of leftover F1 items: two-word storage
/// (`fat_box_field_lltype`; `rtuple.py` `TupleRepr`). Not a FunDecl
/// pair formal (`callparse.py` `getrinputs` stays on leftover `&[T]`).
/// `Box<[T; N]>` is a sized array (thin in layout; `json_ty_is_statically_sized`
/// Array). `Box<str>` / `Box<[u8]>` / `Box<[PyObjectRef]>` are other reprs.
pub(in crate::front::mir) fn tyref_is_leftover_f1_fat_box(ty: &TyRef, llbc: &Llbc) -> bool {
    if let Some(inner) = tyref_cell_payload(ty, llbc) {
        return tyref_is_leftover_f1_fat_box(&inner, llbc);
    }
    if !tyref_is_inline_fat_box(ty, llbc) {
        return false;
    }
    if tyref_is_object_pointer_slice_storage(ty, llbc) {
        return false;
    }
    let Some(node) = tyref_node(ty, llbc) else {
        return false;
    };
    let Some(pointee) = type_node_box_pointee(node, llbc) else {
        return false;
    };
    let peeled = strip_ty_indirections(pointee, llbc).unwrap_or(pointee);
    tyref_is_leftover_f1_slice_value(&TyRef::Other(peeled.clone().into()), llbc)
}

/// Leftover F1 storage whose data word is Address
/// (`two_word_fat_struct` item 0; `history.py` `getkind` → `'int'`).
/// A `Box<[String]>` interned as `SomeList` of `Ptr(STR)` (`rlist.py`)
/// is two-word F1 layout and still that list (`raw_owner_boxed_slice_annotation`).
pub(in crate::front::mir) fn tyref_leftover_f1_address_data(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_is_leftover_f1_slice_value(ty, llbc)
        || tyref_is_leftover_f1_fat_box(ty, llbc)
        || tyref_option_payload_is_leftover_f1(ty, llbc)
}

/// A list of str / object-pointer items interned as `SomeList` /
/// GcArray (`rlist.py` `FixedSizeListRepr`). FatData of every other
/// `two_word_fat_struct` field is Address (`annotator/bookkeeper.rs`
/// `two_word_fat_struct` item 0), including a harvested pair `&[usize]`
/// whose item kind is Int (`PAIR_SLICE_ITEM_KINDS`). Classifier, ctor,
/// assignment and read share this predicate with
/// [`spelling_f1_fat_data_keeps_list_ref`].
///
/// Peels the same wrappers [`tyref_is_f1_fat_field_from_node`] peels
/// (`Option` payload, `Cell` / `UnsafeCell`, `Box`) so a boxed
/// object-pointer slice and `Option<Box<[String]>>` keep the interned
/// list, matching [`spelling_f1_fat_data_keeps_list_ref`].
pub(in crate::front::mir) fn tyref_f1_fat_data_keeps_list_ref(ty: &TyRef, llbc: &Llbc) -> bool {
    // Same Cell / UnsafeCell peel as `tyref_is_f1_fat_field_from_node`.
    if let Some(inner) = tyref_cell_payload(ty, llbc) {
        return tyref_f1_fat_data_keeps_list_ref(&inner, llbc);
    }
    if let Some(payload) = crate::front::result_exc::tyref_option_payload(ty, llbc) {
        return tyref_f1_fat_data_keeps_list_ref(&payload, llbc);
    }
    if tyref_f1_slice_item_is_str_repr(ty, llbc)
        || tyref_is_object_pointer_slice_storage(ty, llbc)
        || tyref_slice_item(ty, llbc) == Some(crate::fat_ptr_layout::SliceItem::ListInterned)
    {
        return true;
    }
    // `Box<[PyObjectRef]>` is F1 (`fat_box_field_lltype`);
    // `tyref_is_object_pointer_slice_storage` excludes Box.
    let Some(node) = tyref_node(ty, llbc) else {
        return false;
    };
    let Some(pointee) = type_node_box_pointee(node, llbc) else {
        return false;
    };
    let peeled = strip_ty_indirections(pointee, llbc).unwrap_or(pointee);
    tyref_f1_fat_data_keeps_list_ref(&TyRef::Other(peeled.clone().into()), llbc)
}

/// Spelling of a list-interned F1 field (`Box<[String]>`,
/// `Box<[PyObjectRef]>`). The length lives on that list
/// (`rlist.py` `FixedSizeListRepr`); ctor / store must not demand a
/// separate `FatLen`.
pub(crate) fn spelling_f1_fat_data_keeps_list_ref(s: &str) -> bool {
    crate::fat_ptr_layout::spelling_slice_item(s)
        == Some(crate::fat_ptr_layout::SliceItem::ListInterned)
}

/// `Option<&[T]>` / Charon `Option<[T]>` whose payload is leftover F1.
/// Both words of the payload (`rtuple.py` `TupleRepr.getitem_internal`).
pub(in crate::front::mir) fn tyref_option_payload_is_leftover_f1(ty: &TyRef, llbc: &Llbc) -> bool {
    crate::front::result_exc::tyref_option_payload(ty, llbc)
        .is_some_and(|payload| tyref_is_leftover_f1_slice_value(&payload, llbc))
}

/// `Result<&[T], carrier>` whose Ok payload is leftover F1. After
/// `result_exc` projects `Result` → `T`, `T` is that pair
/// (`exceptiontransform.py` `gen_exc_check`).
pub(in crate::front::mir) fn tyref_result_ok_is_leftover_f1(
    ty: &TyRef,
    llbc: &Llbc,
    spec: crate::ErrorCarrierSpec<'_>,
) -> bool {
    crate::front::result_exc::tyref_is_result_of_carrier(ty, llbc, spec)
        && crate::front::result_exc::tyref_result_ok(ty, llbc)
            .is_some_and(|ok| tyref_is_leftover_f1_slice_value(&ok, llbc))
}

/// FunDecl slots that take the two-word pair/window ABI
/// (`callparse.py` `getrinputs` / `InputArg::{Whole, Data, Length}`).
/// `substituted` is true when the FunDecl has an unstructured body whose
/// signature was rewritten at the call's generic arguments.
pub(in crate::front::mir) fn is_pair_or_window(
    ty: &TyRef,
    llbc: &Llbc,
    error_carrier: crate::ErrorCarrierSpec<'_>,
    substituted: bool,
) -> bool {
    if tyref_is_u8_window(ty, llbc) {
        return true;
    }
    // `&[[u8; N]]` is the same two-word ABI as a window: rustc
    // fat pointer (`ll_fixed_items` + `ll_fixed_length`).
    if tyref_u8_array_slice_n(ty, llbc).is_some() {
        return true;
    }
    if tyref_fat_dyn_takes_pair_abi(ty, llbc) {
        return true;
    }
    if !substituted && tyref_slice_item_is_generic_param(ty, llbc) {
        return false;
    }
    tyref_pair_slice_item_kind(ty, llbc).is_some_and(|kind| PAIR_SLICE_ITEM_KINDS.contains(&kind))
        || tyref_result_pair_slice_item_kind(ty, llbc, error_carrier).is_some()
        || tyref_is_leftover_f1_slice_value(ty, llbc)
        || tyref_option_payload_is_leftover_f1(ty, llbc)
}

/// `ControlFlow<B, C>` whose Continue payload `C` (type argument 1) is
/// leftover F1. The enum stays tagged; the payload field is `{data, len}`
/// (`rtuple.py` `TupleRepr.getitem_internal`).
pub(in crate::front::mir) fn tyref_control_flow_continue_is_leftover_f1(
    ty: &TyRef,
    llbc: &Llbc,
) -> bool {
    adt_path_of_tyref(ty, llbc)
        .is_some_and(|p| path_ends_with_segments(&p, "ops::control_flow::ControlFlow"))
        && tyref_adt_generics_type_arg(ty, 1, llbc)
            .is_some_and(|payload| tyref_is_leftover_f1_slice_value(&payload, llbc))
}

/// Variant index of `name` on enum `ty`. Charon Field of an enum payload
/// is often `[null, field]`; `resolve_adt_field` needs the variant
/// (`TypeDeclKind::Enum` + `Some(vidx)`).
fn tagged_enum_variant_index(ty: &TyRef, llbc: &Llbc, name: &str) -> Option<u64> {
    let node = tyref_node(ty, llbc).and_then(|n| strip_ty_wrappers(n, llbc))?;
    let td = llbc.type_by_id(adt_node_def_id(node)?)?;
    let TypeDeclKind::Enum(variants) = &td.kind else {
        return None;
    };
    variants
        .iter()
        .position(|v| v.name == name)
        .map(|i| i as u64)
}

/// Tagged-enum owner of a leftover-F1 payload Field (`ControlFlow::Continue`
/// / `Result::Ok`): the place itself, or the `Downcast` inner when Charon
/// projects Field of a downcast. The enum stays tagged; the payload field
/// is `{data, len}` (`rtuple.py` `TupleRepr.getitem_internal`).
fn leftover_f1_tagged_enum_owner<'a>(
    inner: &'a Place,
    llbc: &Llbc,
    spec: crate::ErrorCarrierSpec<'_>,
) -> Option<(&'a Place, &'static str)> {
    if tyref_control_flow_continue_is_leftover_f1(&inner.ty, llbc) {
        return Some((inner, "Continue"));
    }
    if tyref_result_ok_is_leftover_f1(&inner.ty, llbc, spec) {
        return Some((inner, "Ok"));
    }
    if let PlaceKind::Projection(base, ProjectionElem::Tagged(v)) = &inner.kind
        && v.get("Downcast").is_some()
    {
        if tyref_control_flow_continue_is_leftover_f1(&base.ty, llbc) {
            return Some((base.as_ref(), "Continue"));
        }
        if tyref_result_ok_is_leftover_f1(&base.ty, llbc, spec) {
            return Some((base.as_ref(), "Ok"));
        }
    }
    None
}

/// Slice methods that thread a shared F1 fat `&[T]` pair. Item-kind
/// helpers (`ll_slice_reverse_*`) stay off this arm. Vec / array `index`
/// keep their own list-header ABI (`rlist.py` `ll_getitem_fast`).
pub(in crate::front::mir) fn f1_fat_slice_pair_method(path: &str) -> bool {
    if core_slice_inherent_leaf(path)
        .is_some_and(|leaf| matches!(leaf, "len" | "is_empty" | "as_ptr" | "as_mut_ptr"))
    {
        return true;
    }
    matches!(
        path,
        "core::slice::index::<Impl>::index"
            | "core::slice::index::<Impl>::index_mut"
            | "core::ops::index::<Impl>::index"
            | "core::ops::index::<Impl>::index_mut"
            | "core::slice::raw::from_raw_parts"
            | "core::slice::raw::from_raw_parts_mut"
    ) || is_slice_from_ref_name(path)
}

/// Slice methods that have a CHAR/u8 arm in [`Lowering::lower_pair_call`].
/// [`Lowering::is_pair_call`] admits a mut-u8 receiver only for these.
pub(in crate::front::mir) fn pair_method_has_mut_u8_handler(path: &str) -> bool {
    if core_slice_inherent_leaf(path).is_some_and(|leaf| {
        matches!(
            leaf,
            "len" | "is_empty" | "as_ptr" | "as_mut_ptr" | "reverse" | "copy_from_slice"
        )
    }) {
        return true;
    }
    matches!(
        path,
        "core::slice::index::<Impl>::index"
            | "core::slice::index::<Impl>::index_mut"
            | "core::ops::index::<Impl>::index"
            | "core::ops::index::<Impl>::index_mut"
    )
}

/// Standard `Index` / `IndexMut` impls recognized by FunDecl
/// `name_path` (`flowcontext.py` `FlowContext.call_function` calls the
/// function object). FUN_DECL_IDENT
/// `alloc::vec::<Impl>::<impl core::ops::index::Index<alloc::vec::Vec<v0,v2>,v1>>::index`
/// renders as `alloc::vec::<Impl>::index`.
pub(in crate::front::mir) fn is_std_index_impl_name(path: &str) -> bool {
    matches!(
        path,
        "core::slice::index::<Impl>::index"
            | "core::slice::index::<Impl>::index_mut"
            | "core::ops::index::<Impl>::index"
            | "core::ops::index::<Impl>::index_mut"
            | "alloc::vec::<Impl>::index"
            | "alloc::vec::<Impl>::index_mut"
            | "core::array::<Impl>::index"
            | "core::array::<Impl>::index_mut"
    )
}

impl<'a> Lowering<'a> {
    /// Resolve an [`Operand`] to the Variable the IR should reference.
    /// The item kind of `ty` when it is a pair slice of an enabled kind.
    pub(in crate::front::mir) fn pair_slice_kind(
        &self,
        ty: &TyRef,
    ) -> Option<majit_ir::rvec::VecItemKind> {
        tyref_pair_slice_item_kind(ty, self.llbc)
            .filter(|kind| PAIR_SLICE_ITEM_KINDS.contains(kind))
    }

    /// A place that holds a pair in this frame: a pair-slice type, or an
    /// origin dest whose length slot is the one source.
    pub(in crate::front::mir) fn place_holds_pair(&self, place: &Place) -> bool {
        self.pair_slice_kind(&place.ty).is_some()
            || matches!(
                &place.kind,
                PlaceKind::Local(local) if self.len_shadow[*local as usize].is_some()
            )
    }

    /// The item kind of `ty` when it is a slice iterator of an enabled kind.
    pub(in crate::front::mir) fn pair_iter_kind(
        &self,
        ty: &TyRef,
    ) -> Option<majit_ir::rvec::VecItemKind> {
        tyref_pair_slice_iter_item_kind(ty, self.llbc)
            .filter(|kind| PAIR_SLICE_ITEM_KINDS.contains(kind))
    }

    /// The item kind of pair-slice MIR local `local`, or of pair-slice
    /// iterator local `local`.
    pub(in crate::front::mir) fn pair_local_kind(
        &self,
        local: usize,
    ) -> Option<majit_ir::rvec::VecItemKind> {
        let ty = &self.body.locals.locals.get(local)?.ty;
        self.pair_slice_kind(ty)
            .or_else(|| self.pair_iter_kind(ty))
            .or_else(|| {
                tyref_u8_array_slice_n(ty, self.llbc).map(|_| majit_ir::rvec::VecItemKind::Int)
            })
            .or_else(|| {
                self.len_shadow
                    .get(local)
                    .copied()
                    .flatten()
                    .is_some()
                    .then_some(())
                    .and_then(|_| {
                        tyref_u8_array_iter_n(ty, self.llbc)
                            .map(|_| majit_ir::rvec::VecItemKind::Int)
                            .or_else(|| {
                                tyref_is_u8_slice_iter(ty, self.llbc)
                                    .then_some(majit_ir::rvec::VecItemKind::Int)
                            })
                    })
            })
    }

    /// Whether MIR local `local` is a pair-slice iterator.
    pub(in crate::front::mir) fn pair_local_is_iter(&self, local: usize) -> bool {
        self.body.locals.locals.get(local).is_some_and(|loc| {
            self.pair_iter_kind(&loc.ty).is_some()
                || (self.len_shadow.get(local).copied().flatten().is_some()
                    && (tyref_u8_array_iter_n(&loc.ty, self.llbc).is_some()
                        || tyref_is_u8_slice_iter(&loc.ty, self.llbc)
                        || tyref_is_byte_window_enumerate(&loc.ty, self.llbc)))
        })
    }

    /// The pair-slice iterator `place` names: `it` itself, or `*r` when `r`
    /// holds that iterator.
    pub(in crate::front::mir) fn pair_iter_referent(&self, place: &Place) -> Option<Place> {
        let local = match &place.kind {
            PlaceKind::Local(local) => *local as usize,
            PlaceKind::Projection(inner, ProjectionElem::Atom(atom)) if atom == "Deref" => {
                let PlaceKind::Local(local) = inner.kind else {
                    return None;
                };
                local as usize
            }
            _ => return None,
        };
        if !self.pair_local_is_iter(local)
            && !matches!(
                self.local_var.get(local).and_then(|slot| slot.as_ref()),
                Some(LocalValue::SliceIter { .. })
            )
        {
            return None;
        }
        Some(Place {
            kind: PlaceKind::Local(local as u64),
            ty: clone_tyref(&self.body.locals.locals[local].ty),
        })
    }

    /// `core::slice::iter::<Impl>::next` on a slice `Iter` / `IterMut`
    /// receiver, or any `next` whose receiver MIR type is that iterator.
    /// The suffix alone is not enough.
    pub(in crate::front::mir) fn slice_iter_next_value(
        &self,
        call: &CallPayload,
    ) -> Option<LocalValue> {
        let CallFunc::Regular(reg) = &call.func else {
            return None;
        };
        let path = regular_call_name_path(reg, self.llbc)?;
        let operand = call.args.first()?;
        let (Operand::Copy(place) | Operand::Move(place)) = operand else {
            return None;
        };
        let local = match &place.kind {
            PlaceKind::Local(local) => *local as usize,
            PlaceKind::Projection(inner, ProjectionElem::Atom(atom)) if atom == "Deref" => {
                let PlaceKind::Local(local) = inner.kind else {
                    return None;
                };
                local as usize
            }
            _ => return None,
        };
        let value = self.local_var.get(local)?.clone()?;
        if !matches!(value, LocalValue::SliceIter { .. }) {
            return None;
        }
        let recv_ty = operand_tyref(operand).unwrap_or(&self.body.locals.locals.get(local)?.ty);
        let recv_is_iter = self.pair_iter_kind(recv_ty).is_some() || self.pair_local_is_iter(local);
        let path_ok =
            path == "core::slice::iter::<Impl>::next" || (recv_is_iter && path.ends_with("::next"));
        path_ok.then_some(value)
    }

    /// The `(ptr, len)` words a pair-slice local holds, or the `(index, items)`
    /// words of a slice iterator.
    pub(in crate::front::mir) fn pair_local_parts(
        &self,
        mir_bb: usize,
        local: usize,
    ) -> Result<(Variable, Variable), LowerError> {
        let uninit = || {
            LowerError::Unsupported(format!(
                "bb{mir_bb}: read of pair slice local {local} before any Assign"
            ))
        };
        self.local_var
            .get(local)
            .and_then(|slot| slot.as_ref())
            .ok_or_else(uninit)?
            .pair()
            .map_err(|_| uninit())
    }

    /// Bind a fat dyn `{data, vtable}` without a GC owner word.
    /// `rtuple.py` `TupleRepr`; `rclass.py` `ClassRepr.getvtable`.
    /// A window's `owner == None` plants `ConstRefNull`; a dyn pair has
    /// no string/list header, so the third word stays absent.
    pub(in crate::front::mir) fn bind_fat_dyn_pair(
        &mut self,
        local: usize,
        data: Variable,
        meta: Variable,
    ) {
        let len_slot = self.len_shadow[local].expect("fat dyn local has a metadata slot");
        self.local_var[local] = Some(LocalValue::Pair(data, meta.clone(), None, None));
        self.local_var[len_slot] = Some(LocalValue::One(meta));
        self.positional_aggregate_locals.remove(&local);
        self.string_byte_view_locals.retain(|&l| l != local);
        self.list_view_locals.retain(|&l| l != local);
    }

    /// Bind a pair window's `(ptr, len)` and GC owner. `owner == None` is a
    /// defined GC null (`emit_gc_null` / `ConstRefNull`): `framestate.py`
    /// `union` kills the other path's value when a local is undefined; a
    /// defined null keeps a phi.
    pub(in crate::front::mir) fn bind_pair_local(
        &mut self,
        mir_bb: usize,
        local: usize,
        ptr: Variable,
        len: Variable,
        owner: Option<Variable>,
        start: Option<Variable>,
    ) {
        let owner = match owner {
            Some(owner) => owner,
            None => self.emit_gc_null(mir_bb),
        };
        let len_slot = self.len_shadow[local].expect("pair slice local has a length slot");
        let start = match start {
            Some(start) => Some(start),
            None if self.start_shadow.get(local).copied().flatten().is_some() => {
                Some(self.emit_const_uint(mir_bb, 0))
            }
            None => None,
        };
        self.local_var[local] = Some(LocalValue::Pair(
            ptr,
            len.clone(),
            Some(owner.clone()),
            start.clone(),
        ));
        self.local_var[len_slot] = Some(LocalValue::One(len));
        if let Some(owner_slot) = self.owner_shadow.get(local).copied().flatten() {
            self.local_var[owner_slot] = Some(LocalValue::One(owner));
        }
        if let Some(start_slot) = self.start_shadow.get(local).copied().flatten() {
            let start = start.expect("Repeat view start_shadow has a start word");
            self.local_var[start_slot] = Some(LocalValue::One(start));
        }
        self.positional_aggregate_locals.remove(&local);
        self.string_byte_view_locals.retain(|&l| l != local);
        self.list_view_locals.retain(|&l| l != local);
    }

    /// GC owner of a pair window whose data word is `ptr`, if this frame
    /// still holds one (`rffi.get_raw_address_of_string` / list header).
    pub(in crate::front::mir) fn pair_owner_of_ptr(&self, ptr: &Variable) -> Option<Variable> {
        self.local_var.iter().find_map(|slot| match slot.as_ref() {
            Some(LocalValue::Pair(data, _, owner, _)) if data == ptr => owner.clone(),
            _ => None,
        })
    }

    pub(in crate::front::mir) fn bind_window_owner_shadow(
        &mut self,
        local: usize,
        owner: Option<Variable>,
    ) {
        if let Some(LocalValue::Pair(_, _, slot, _)) =
            self.local_var.get_mut(local).and_then(Option::as_mut)
        {
            *slot = owner.clone();
        }
        if let Some(owner_slot) = self.owner_shadow.get(local).copied().flatten() {
            self.local_var[owner_slot] = owner.map(LocalValue::One);
        }
    }

    /// GC owner of a pair window local `local`, if any.
    /// A one-word STR/list view is the header itself (`ll_stritem_nonneg`)
    /// and has no owner (`keepalive_until_here` protects a raw `char *`).
    pub(in crate::front::mir) fn window_owner_of_local(&self, local: usize) -> Option<Variable> {
        match self.local_var.get(local).and_then(|slot| slot.as_ref()) {
            Some(LocalValue::Pair(_, _, Some(owner), _)) => Some(owner.clone()),
            _ => self
                .owner_shadow
                .get(local)
                .copied()
                .flatten()
                .and_then(|slot| {
                    self.local_var
                        .get(slot)
                        .and_then(|entry| entry.as_ref())
                        .and_then(|value| value.one().ok())
                }),
        }
    }

    /// Owner of a window source word: the Pair's third field, a STR/list
    /// header, or the owner_shadow of the local that holds `source`.
    pub(in crate::front::mir) fn owner_for_window_source(
        &self,
        source: &Variable,
    ) -> Option<Variable> {
        if let Some(owner) = self.pair_owner_of_ptr(source) {
            return Some(owner);
        }
        for (i, slot) in self.local_var.iter().enumerate() {
            if let Some(LocalValue::One(v) | LocalValue::Impossible(v)) = slot.as_ref()
                && v == source
                && let Some(owner) = self.window_owner_of_local(i)
            {
                return Some(owner);
            }
        }
        if self.var_is_str_repr(source) || self.list_view_local_of_var(source).is_some() {
            Some(source.clone())
        } else {
            None
        }
    }

    /// Stamp `owner` onto every pair window whose data word is `source`.
    pub(in crate::front::mir) fn capture_window_owner_of_var(
        &mut self,
        source: &Variable,
        owner: Option<Variable>,
    ) {
        let locals: Vec<usize> = self
            .local_var
            .iter()
            .enumerate()
            .filter_map(|(i, slot)| match slot.as_ref() {
                Some(LocalValue::Pair(data, _, _, _)) if data == source => Some(i),
                _ => None,
            })
            .collect();
        for local in locals {
            self.bind_window_owner_shadow(local, owner.clone());
        }
    }

    /// One-word `Ptr(STR)` view (`space.bytes_w`). No window, no
    /// `emit_str_to_window` at the definition.
    pub(in crate::front::mir) fn bind_str_view_local(
        &mut self,
        dest_local: usize,
        value: Variable,
    ) {
        stamp_as_rstr_str(&value);
        self.alias_dest_to_arg0(dest_local, value, true);
    }

    /// A W1 STR source into a window dest (`len_shadow`) borrows
    /// `{chars, length}` here. A STR-view dest stays one `Ptr(STR)` word.
    pub(in crate::front::mir) fn bind_str_source_to_dest(
        &mut self,
        mir_bb: usize,
        dest_local: usize,
        header: Variable,
    ) {
        let window_dest = self.len_shadow.get(dest_local).copied().flatten().is_some()
            && self
                .body
                .locals
                .locals
                .get(dest_local)
                .is_some_and(|loc| tyref_is_u8_window(&loc.ty, self.llbc));
        if window_dest {
            let (ptr, len, owner) = self.emit_str_to_window(mir_bb, header);
            let ptr = self.ensure_window_ccharp(mir_bb, ptr);
            self.bind_pair_local(mir_bb, dest_local, ptr, len, Some(owner), None);
        } else {
            self.bind_str_view_local(dest_local, header);
        }
    }

    pub(in crate::front::mir) fn local_holds_str_view(&self, local: usize) -> bool {
        self.string_byte_view_locals.contains(&local)
            && matches!(
                self.local_var.get(local).and_then(Option::as_ref),
                Some(LocalValue::One(_) | LocalValue::Impossible(_))
            )
    }

    /// Declared `&str` / `Ptr(STR)` / a W1 STR owner. One word; it never
    /// joins a `&[u8]` window.
    pub(in crate::front::mir) fn local_ty_is_str_view(&self, local: usize) -> bool {
        self.body.locals.locals.get(local).is_some_and(|loc| {
            tyref_strips_to_str(&loc.ty, self.llbc) || tyref_is_w1_str(&loc.ty, self.llbc)
        })
    }

    /// One-word list view of a W2 owner. No window, no
    /// `emit_list_to_window` at the definition.
    ///
    /// A copy of an already-split window keeps that window's length
    /// (`rlist.py` `ll_length`) so a later boundary does not pair the
    /// items word as a native `{cap, ptr, len}` header.
    pub(in crate::front::mir) fn bind_list_view_local(
        &mut self,
        dest_local: usize,
        list: Variable,
    ) {
        let list = if let Some(len) = self.window_len_companion(&list) {
            self.record_numeric_array_view_len(dest_local, len);
            list
        } else if let Some((ptr, len)) = self.window_of_native_vec(&list) {
            self.record_numeric_array_view_len(dest_local, len);
            ptr
        } else {
            list
        };
        self.string_byte_view_locals
            .retain(|&local| local != dest_local);
        if !self.list_view_locals.contains(&dest_local) {
            self.list_view_locals.push(dest_local);
        }
        self.local_var[dest_local] = Some(LocalValue::One(list));
    }

    pub(in crate::front::mir) fn local_holds_list_view(&self, local: usize) -> bool {
        self.list_view_locals.contains(&local)
            && matches!(
                self.local_var.get(local).and_then(Option::as_ref),
                Some(LocalValue::One(_) | LocalValue::Impossible(_))
            )
    }

    pub(in crate::front::mir) fn operand_is_list_view(&self, op: &Operand) -> bool {
        match op {
            Operand::Copy(place) | Operand::Move(place) => self
                .list_view_locals
                .iter()
                .any(|&local| place_references_local(place, local)),
            Operand::Const(_) => false,
        }
    }

    pub(in crate::front::mir) fn place_is_list_view(&self, place: &Place) -> bool {
        self.list_view_locals
            .iter()
            .any(|&local| place_references_local(place, local))
    }

    pub(in crate::front::mir) fn list_view_local_of_var(&self, var: &Variable) -> Option<usize> {
        self.list_view_locals.iter().copied().find(|&local| {
            self.local_var
                .get(local)
                .and_then(Option::as_ref)
                .and_then(|value| value.one().ok())
                .is_some_and(|current| current == *var)
        })
    }

    /// Window-boundary conversion of a list view (`rlist.py` `ll_length` /
    /// `ll_getitem_nonneg` keep the list until this point). A fixed-size
    /// owner has no `nonmoving_raw_ptr_for_resizable_list`
    /// (`rgc._check_resizable_list_of_chars`).
    pub(in crate::front::mir) fn emit_list_view_to_window(
        &mut self,
        mir_bb: usize,
        list: Variable,
    ) -> Result<(Variable, Variable), LowerError> {
        let fixed = self
            .list_view_local_of_var(&list)
            .is_some_and(|local| self.list_view_fixed.get(local).copied().unwrap_or(false));
        if fixed {
            return Err(LowerError::Unsupported(
                "fixed-size list has no nonmoving raw ptr (rgc._check_resizable_list_of_chars)"
                    .to_string(),
            ));
        }
        self.emit_list_to_window(mir_bb, list, None)
    }

    /// A one-word owner (STR or list) assigned into a window dest becomes
    /// `{CCHARP, len}` here. The owner word is the list header itself when
    /// no prior shadow exists (`w_bytearray_data_mut` CALL dest). A
    /// `&mut [u8]` dest is exactly that whole owner (`rlist.py` `ll_items`
    /// / `ll_length` stay helper-local).
    pub(in crate::front::mir) fn convert_one_word_owner_to_window_dest(
        &mut self,
        mir_bb: usize,
        dest: usize,
        var: Variable,
        src_ty: Option<&TyRef>,
    ) -> Result<(), LowerError> {
        if self.local_holds_str_view(dest) {
            self.bind_str_source_to_dest(mir_bb, dest, var);
            return Ok(());
        }
        let owner = self
            .owner_for_window_source(&var)
            .unwrap_or_else(|| var.clone());
        let (ptr, len) = self.owner_to_window(mir_bb, var, src_ty)?;
        let ptr = self.ensure_window_ccharp(mir_bb, ptr);
        self.bind_pair_local(mir_bb, dest, ptr, len, Some(owner), None);
        Ok(())
    }

    /// Record or clear the whole-owner fact of a `&mut [u8]` pair local.
    pub(in crate::front::mir) fn set_whole_owner(&mut self, local: usize, whole: bool) {
        if local < self.whole_owner.len() {
            self.whole_owner[local] = whole;
        }
    }

    /// Body-local `&mut [u8]` with a length slot.
    fn is_mut_u8_pair_slot(&self, local: usize) -> bool {
        self.len_shadow.get(local).copied().flatten().is_some()
            && self
                .body
                .locals
                .locals
                .get(local)
                .is_some_and(|loc| tyref_is_mut_u8_slice(&loc.ty, self.llbc))
    }

    /// One-word `&mut [u8]` parameter (`1..=arg_count`).
    fn is_one_word_mut_u8_param(&self, local: usize) -> bool {
        local > 0
            && local <= self.body.locals.arg_count as usize
            && self.len_shadow.get(local).copied().flatten().is_none()
            && self
                .body
                .locals
                .locals
                .get(local)
                .is_some_and(|loc| tyref_is_mut_u8_slice(&loc.ty, self.llbc))
    }

    /// Move/copy of a `&mut [u8]` local, or a full reborrow `&mut *src` /
    /// `&raw mut *src`.
    fn mut_u8_full_rebind_source(&self, rvalue: &Rvalue) -> Option<usize> {
        let src =
            whole_local_copy_source(rvalue).or_else(|| atomic_pure_reborrow_source(rvalue))?;
        self.body
            .locals
            .locals
            .get(src)
            .is_some_and(|loc| tyref_is_mut_u8_slice(&loc.ty, self.llbc))
            .then_some(src)
    }

    /// Shared classifier: how an assignment affects dest's whole-owner bit.
    pub(in crate::front::mir) fn classify_whole_owner_assign(
        &self,
        dest: usize,
        rvalue: &Rvalue,
    ) -> Option<WholeOwnerClass> {
        if !self.is_mut_u8_pair_slot(dest) {
            return None;
        }
        match self.mut_u8_full_rebind_source(rvalue) {
            Some(src) if self.is_one_word_mut_u8_param(src) => Some(WholeOwnerClass::Set),
            Some(src) => Some(WholeOwnerClass::Inherit(src)),
            None => Some(WholeOwnerClass::Clear),
        }
    }

    /// Shared classifier: how a Call dest affects dest's whole-owner bit.
    pub(in crate::front::mir) fn classify_whole_owner_call(
        &self,
        call: &CallPayload,
        dest: usize,
    ) -> Option<WholeOwnerClass> {
        if !self.is_mut_u8_pair_slot(dest) {
            return None;
        }
        let from_raw_parts = matches!(&call.func, CallFunc::Regular(reg) if {
            matches!(
                regular_call_name_path(reg, self.llbc).as_deref(),
                Some("core::slice::raw::from_raw_parts")
                    | Some("core::slice::raw::from_raw_parts_mut")
            )
        });
        if from_raw_parts || self.is_pair_call(call, dest) {
            Some(WholeOwnerClass::Clear)
        } else {
            Some(WholeOwnerClass::Set)
        }
    }

    pub(in crate::front::mir) fn apply_whole_owner_class(
        &mut self,
        dest: usize,
        class: WholeOwnerClass,
    ) {
        match class {
            WholeOwnerClass::Set => self.set_whole_owner(dest, true),
            WholeOwnerClass::Clear => self.set_whole_owner(dest, false),
            WholeOwnerClass::Inherit(src) => {
                let whole = self.whole_owner.get(src).copied().unwrap_or(false);
                self.set_whole_owner(dest, whole);
            }
        }
    }

    fn apply_whole_owner_class_to_set(set: &mut LocalSet, dest: usize, class: WholeOwnerClass) {
        match class {
            WholeOwnerClass::Set => set.insert(dest),
            WholeOwnerClass::Clear => set.remove(dest),
            WholeOwnerClass::Inherit(src) => {
                if set.contains(src) {
                    set.insert(dest);
                } else {
                    set.remove(dest);
                }
            }
        }
    }

    /// Apply the Call-dest classifier of `from_bb`'s terminator, if any.
    pub(in crate::front::mir) fn apply_terminator_whole_owner(&mut self, from_bb: usize) {
        let class_and_dest = match self
            .body
            .body()
            .get(from_bb)
            .and_then(|bb| bb.term_ref(self.llbc).ok())
        {
            Some(TermKind::Call { call, .. }) => match call.dest.kind {
                PlaceKind::Local(i) => {
                    let dest = i as usize;
                    self.classify_whole_owner_call(call, dest)
                        .map(|class| (dest, class))
                }
                _ => None,
            },
            _ => None,
        };
        if let Some((dest, class)) = class_and_dest {
            self.apply_whole_owner_class(dest, class);
        }
    }

    fn transfer_whole_owner_block(&self, bb: usize, entry: &LocalSet) -> LocalSet {
        let mut set = entry.clone();
        let Some(block) = self.body.body().get(bb) else {
            return set;
        };
        for st in &block.statements {
            let Ok(StmtKind::Assign(place, rvalue)) = st.stmt_kind_ref() else {
                continue;
            };
            let PlaceKind::Local(i) = place.kind else {
                continue;
            };
            let dest = i as usize;
            if let Some(class) = self.classify_whole_owner_assign(dest, rvalue) {
                Self::apply_whole_owner_class_to_set(&mut set, dest, class);
            }
        }
        if let Ok(TermKind::Call { call, .. }) = block.term_ref(self.llbc)
            && let PlaceKind::Local(i) = call.dest.kind
        {
            let dest = i as usize;
            if let Some(class) = self.classify_whole_owner_call(call, dest) {
                Self::apply_whole_owner_class_to_set(&mut set, dest, class);
            }
        }
        set
    }

    /// Forward MUST whole-owner facts at each lowered block entry.
    ///
    /// Meet is intersection over predecessors, including backedges.
    /// Function entry is empty. Unreachable predecessors are ignored.
    pub(in crate::front::mir) fn compute_block_entry_whole_owner(&self) -> Vec<LocalSet> {
        let n_mir = self.body.body().len();
        let nrows = self.block_id.nrows();
        let mut universe = LocalSet::new();
        for (i, loc) in self.body.locals.locals.iter().enumerate() {
            if self.len_shadow.get(i).copied().flatten().is_some()
                && tyref_is_mut_u8_slice(&loc.ty, self.llbc)
            {
                universe.insert(i);
            }
        }
        let mut entry = vec![universe.clone(); n_mir];
        if n_mir > 0 {
            entry[0] = LocalSet::new();
        }
        let mut changed = true;
        while changed {
            changed = false;
            for bb in 0..n_mir {
                if !self.forward_reached.get(bb).copied().unwrap_or(false)
                    || !self.block_id.is_lowered(bb)
                {
                    continue;
                }
                let out = self.transfer_whole_owner_block(bb, &entry[bb]);
                for succ in block_successors(self.llbc, self.body, bb) {
                    if !self.forward_reached.get(succ).copied().unwrap_or(false)
                        || !self.block_id.is_lowered(succ)
                    {
                        continue;
                    }
                    let before = entry[succ].clone();
                    entry[succ].intersect_with(&out);
                    if entry[succ] != before {
                        changed = true;
                    }
                }
            }
        }
        let mut by_row = empty_block_local_sets(nrows);
        for bb in 0..n_mir {
            if self.block_id.is_lowered(bb) {
                by_row[self.block_id.row(bb)] = std::mem::take(&mut entry[bb]);
            }
        }
        by_row
    }

    /// MIR local of a `&mut [u8]` operand: a plain local, or `*p` of one.
    pub(in crate::front::mir) fn mut_u8_pair_operand_local(&self, op: &Operand) -> Option<usize> {
        match op {
            Operand::Copy(place) | Operand::Move(place) => self.mut_u8_place_local(place),
            Operand::Const(_) => None,
        }
    }

    /// MIR local of a `&mut [u8]` place: a plain local, or `*p` of one.
    pub(in crate::front::mir) fn mut_u8_place_local(&self, place: &Place) -> Option<usize> {
        let local = match &place.kind {
            PlaceKind::Local(i) => *i as usize,
            PlaceKind::Projection(inner, ProjectionElem::Atom(atom)) if atom == "Deref" => {
                match inner.kind {
                    PlaceKind::Local(i) => i as usize,
                    _ => return None,
                }
            }
            _ => return None,
        };
        self.body
            .locals
            .locals
            .get(local)
            .is_some_and(|loc| tyref_is_mut_u8_slice(&loc.ty, self.llbc))
            .then_some(local)
    }

    /// One-word ABI of a `&mut [u8]` local. A whole-owner pair is the list
    /// header (`rlist.py` `ll_items` / `ll_length` stay helper-local). An
    /// interior view cannot be stored, passed, or returned.
    pub(in crate::front::mir) fn one_word_of_mut_u8_pair(
        &self,
        mir_bb: usize,
        local: usize,
    ) -> Result<Variable, LowerError> {
        let interior = || {
            LowerError::Unsupported(format!(
                "bb{mir_bb}: &mut [u8] interior view reaches a one-word position (stored/passed/returned)"
            ))
        };
        match self.local_var.get(local).and_then(|slot| slot.as_ref()) {
            Some(LocalValue::One(header) | LocalValue::Impossible(header)) => Ok(header.clone()),
            Some(LocalValue::Pair(_, _, _, _))
                if self.whole_owner.get(local).copied().unwrap_or(false) =>
            {
                self.window_owner_of_local(local).ok_or_else(interior)
            }
            _ => Err(interior()),
        }
    }

    pub(in crate::front::mir) fn var_is_str_repr(&self, var: &Variable) -> bool {
        if var.concretetype().as_ref()
            == Some(&*crate::translator::rtyper::lltypesystem::rstr::STRPTR)
        {
            return true;
        }
        self.string_byte_view_locals.iter().any(|&local| {
            self.local_var
                .get(local)
                .and_then(Option::as_ref)
                .and_then(|value| value.one().ok())
                .is_some_and(|current| current == *var)
        })
    }

    /// Producer `ValueType::Str` or a `STRPTR` concretetype. Used when the
    /// place's static type is a window but the bound value is already a
    /// string (`rstr.py` `STR`).
    pub(in crate::front::mir) fn var_has_str_value_type(&self, var: &Variable) -> bool {
        if var.concretetype().as_ref()
            == Some(&*crate::translator::rtyper::lltypesystem::rstr::STRPTR)
        {
            return true;
        }
        self.var_producer_has_str_value_type(var)
    }

    /// Whether the SSA producer publishes `SomeString`, independently of a
    /// low-level StringRepr stamp. Call-argument conversion uses this form:
    /// a rust-heap header may already carry its destination concretetype but
    /// still needs the annotation-level `Repr.rtype_str` operation.
    pub(in crate::front::mir) fn var_producer_has_str_value_type(&self, var: &Variable) -> bool {
        let Some((block_id, idx)) = resolve_to_producer_op(&self.graph, var) else {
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
        matches!(
            &op.kind,
            OpKind::FieldRead {
                ty: ValueType::Str,
                ..
            } | OpKind::Call {
                result_ty: ValueType::Str,
                ..
            } | OpKind::Input {
                ty: ValueType::Str,
                ..
            }
        )
    }

    /// Length receiver whose annotation is rstr `STR` (`SomeString`),
    /// not a GcArray / object list. `rstr.py` `LLHelpers.ll_strlen`
    /// (`len(s.chars)` / getarraysize). Decides from the bound value and
    /// the receiver's declared type, never a function or field name. A
    /// shared `&[u8]` window is not this family on its own — that is a
    /// byte view only when already bound as STR
    /// (`string_byte_view_locals` / [`Self::var_is_str_repr`]).
    pub(in crate::front::mir) fn var_is_str_family_len_receiver(
        &self,
        var: &Variable,
        recv_ty: Option<&TyRef>,
    ) -> bool {
        if self.var_is_str_repr(var) || self.var_has_str_value_type(var) {
            return true;
        }
        let Some(ty) = recv_ty else {
            return false;
        };
        if tyref_is_string_value(ty, self.llbc)
            || tyref_raw_ptr_pointee_is_string_value(ty, self.llbc)
        {
            return true;
        }
        tyref_class_root_with(ty, self.llbc, self.tombstoned_leaves)
            .is_some_and(|root| is_str_family_class_root(&root))
    }

    pub(in crate::front::mir) fn rvalue_is_str_view_source(&self, rvalue: &Rvalue) -> bool {
        match rvalue {
            Rvalue::Use(op, _) | Rvalue::Cast(_, op, _) => {
                self.operand_is_string_byte_view(op)
                    || operand_tyref(op).is_some_and(|ty| tyref_is_w1_str(ty, self.llbc))
            }
            Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. } => {
                self.string_byte_view_locals
                    .iter()
                    .any(|&local| place_references_local(place, local))
                    || tyref_is_w1_str(&place.ty, self.llbc)
            }
            _ => false,
        }
    }

    pub(in crate::front::mir) fn bind_slice_iter(
        &mut self,
        local: usize,
        index: Variable,
        items: Variable,
        start: Option<Variable>,
    ) {
        let len_slot = self.len_shadow[local].expect("slice iterator local has a shadow slot");
        self.local_var[local] = Some(LocalValue::SliceIter {
            items: items.clone(),
            index,
        });
        self.local_var[len_slot] = Some(LocalValue::One(items));
        if let Some(start_slot) = self.start_shadow.get(local).copied().flatten() {
            if let Some(start) = start {
                self.local_var[start_slot] = Some(LocalValue::One(start));
            }
        }
        self.positional_aggregate_locals.remove(&local);
    }

    /// Window length carried on a byte-window iterator. Repeat views use
    /// `start_shadow` for the view start, so only `Iter<u8>` /
    /// `Iter<[u8; N]>` / their enumerate adapter read this slot as length.
    pub(in crate::front::mir) fn u8_window_iter_len_of_local(
        &self,
        local: usize,
    ) -> Option<Variable> {
        let loc = self.body.locals.locals.get(local)?;
        if !tyref_is_u8_window_iter_dest(&loc.ty, self.llbc) {
            return None;
        }
        self.pair_start_of_local(local)
    }

    /// Index cursor and item pointer of a byte-window slice iterator local.
    /// `hydrate_words` rebuilds `SliceIter` when the dest has a shadow; a
    /// `Pair` of the same two words is that rebuild when the local's type
    /// is the iterator (the shadow still holds the item pointer).
    pub(in crate::front::mir) fn slice_iter_words_of_local(
        &self,
        local: usize,
    ) -> Option<(Variable, Variable)> {
        let is_window_iter = self.body.locals.locals.get(local).is_some_and(|loc| {
            tyref_is_u8_slice_iter(&loc.ty, self.llbc)
                || tyref_u8_array_iter_n(&loc.ty, self.llbc).is_some()
                || tyref_is_byte_window_enumerate(&loc.ty, self.llbc)
        });
        match self.local_var.get(local).and_then(|slot| slot.as_ref()) {
            Some(LocalValue::SliceIter { index, items }) => Some((index.clone(), items.clone())),
            Some(LocalValue::Pair(index, items, _, _)) if is_window_iter => {
                Some((index.clone(), items.clone()))
            }
            Some(LocalValue::One(index) | LocalValue::Impossible(index)) if is_window_iter => {
                let shadow = self.len_shadow.get(local).copied().flatten()?;
                let items = match self.local_var.get(shadow).and_then(|slot| slot.as_ref()) {
                    Some(
                        LocalValue::One(v) | LocalValue::Impossible(v) | LocalValue::ItemAddr(v),
                    ) => v.clone(),
                    Some(LocalValue::SliceIter { items, .. }) => items.clone(),
                    Some(LocalValue::Pair(ptr, _, _, _)) => ptr.clone(),
                    _ => return None,
                };
                Some((index.clone(), items))
            }
            _ => None,
        }
    }

    /// `Iterator::enumerate` / `IntoIterator::into_iter` of a Repeat
    /// object-array iterator. The dest is the same slice iterator
    /// (`ListIteratorRepr` / `ll_listnext`): index word plus the traced
    /// GC array in the length slot. Binding it as a pair would drop the
    /// array (`SliceIter::pair`).
    fn enumerate_adapter_pair_call(&self, call: &CallPayload, dest_local: usize) -> bool {
        if self.len_shadow.get(dest_local).copied().flatten().is_none() {
            return false;
        }
        let Some(dest_loc) = self.body.locals.locals.get(dest_local) else {
            return false;
        };
        if !tyref_is_object_enumerate_value(&dest_loc.ty, self.llbc) {
            return false;
        }
        let CallFunc::Regular(reg) = &call.func else {
            return false;
        };
        let Some(name) = regular_call_name_path(reg, self.llbc) else {
            return false;
        };
        if !(name.ends_with("::enumerate") || name.ends_with("::into_iter")) {
            return false;
        }
        let Some(recv) = operand_local(call.args.first()) else {
            return false;
        };
        if self.len_shadow.get(recv).copied().flatten().is_none() {
            return false;
        }
        let recv_is_iter = self.pair_local_is_iter(recv);
        let recv_is_enum = self
            .body
            .locals
            .locals
            .get(recv)
            .is_some_and(|loc| tyref_is_object_enumerate_value(&loc.ty, self.llbc));
        recv_is_iter || recv_is_enum
    }

    /// `Enumerate::next` over a Repeat object-array iterator.
    ///
    /// The adapter stays a slice iterator, so the call is
    /// `IterMut::next` of the index word (`range_iter` `slice_iter_call`).
    /// Dest is that index (`ll_getnextindex`) so `rewire_next_call_sites`
    /// still sees a recast-clean `next` result. The `(index, item)` tuple
    /// (`EnumerateIteratorRepr.rtype_next`) is a normal block op at the
    /// entry of the Some-arm target. A `Vec` enumerate
    /// (`rewrite_enumerate_to_builtin`) has no Enumerate-typed `SliceIter`
    /// and stays residual.
    pub(in crate::front::mir) fn try_lower_repeat_enumerate_next(
        &mut self,
        mir_bb: usize,
        call: &CallPayload,
        dest_local: usize,
        target: usize,
    ) -> Result<bool, LowerError> {
        let CallFunc::Regular(reg) = &call.func else {
            return Ok(false);
        };
        let Some(name) = regular_call_name_path(reg, self.llbc) else {
            return Ok(false);
        };
        if !name_path_is_enumerate_next(&name) {
            return Ok(false);
        }
        let Some(start) = operand_local(call.args.first()) else {
            return Ok(false);
        };
        let Some(index) = self.repeat_enumerate_index_word(start) else {
            return Ok(false);
        };
        let bb_id = self.emit_bb(mir_bb);
        let result = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(result.clone()),
            kind: OpKind::Call {
                target: CallTarget::FunctionPath {
                    segments: ["core", "slice", "iter", "IterMut", "next"]
                        .into_iter()
                        .map(str::to_string)
                        .collect(),
                    resolved_path: None,
                    fun_decl_id: None,
                    specialization: crate::parse::GraphSpecialization::Regular,
                    generic_rust_args: Vec::new(),
                    is_closure_body: false,
                },
                args: crate::model::call_args(vec![index]),
                result_ty: ValueType::Ref(None),
            },
        });
        self.next_call_results
            .push((result.clone(), ValueType::Unsigned));
        self.local_var[dest_local] = Some(LocalValue::One(result));
        let target_bb = self.block_id[target];
        let link_args = self.edge_args(mir_bb, target)?;
        self.graph.set_goto(bb_id, target_bb, link_args);
        Ok(true)
    }

    /// Index word of the Enumerate-typed slice iterator `start` names.
    ///
    /// A borrow of that adapter (`&mut Enumerate`, including a two-phase
    /// reborrow) copies the `SliceIter` (`pair_iter_referent`) but its
    /// type is still the reference. Accept a `SliceIter` only when the
    /// local's own type is the Enumerate value, then walk `Ref` / `Use`.
    fn repeat_enumerate_index_word(&self, start: usize) -> Option<Variable> {
        let mut local = start;
        for _ in 0..32 {
            let ty = &self.body.locals.locals.get(local)?.ty;
            if tyref_is_object_enumerate_value(ty, self.llbc) {
                return match self.local_var.get(local).and_then(|slot| slot.clone()) {
                    Some(LocalValue::SliceIter { index, .. }) => Some(index),
                    _ => None,
                };
            }
            let next = match defining_assign(self.llbc, self.body, local)? {
                Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. } => {
                    place_view_base_local(place)?
                }
                Rvalue::Use(op, _) => match op {
                    Operand::Copy(place) | Operand::Move(place) => place_view_base_local(place)?,
                    Operand::Const(_) => return None,
                },
                _ => return None,
            };
            if next == local {
                return None;
            }
            local = next;
        }
        None
    }

    /// `(usize, &mut T)` payload of `Enumerate::next`.
    ///
    /// `EnumerateIteratorRepr.rtype_next` builds both components
    /// (`ll_getnextindex` plus `r_baseiter.rtype_next`, then `newtuple`).
    /// The Some-arm entry binds that tuple on the option local
    /// ([`Self::emit_repeat_enumerate_payloads`]). Field 0 of `Some` is
    /// that binding; later `__pos_N` reads use the tuple lltype
    /// (`rtuple.py` `TupleRepr.getitem_internal`). A plain `IterMut`
    /// `Option<&mut T>` stays on [`Self::pair_iter_item`].
    pub(in crate::front::mir) fn try_resolve_repeat_enumerate_tuple_field(
        &mut self,
        _mir_bb: usize,
        place: &Place,
    ) -> Result<Option<Variable>, LowerError> {
        let PlaceKind::Projection(inner, ProjectionElem::Tagged(outer)) = &place.kind else {
            return Ok(None);
        };
        let Some((Some(_), 0)) = outer.get("Field").and_then(indexed_field_parts) else {
            return Ok(None);
        };
        let PlaceKind::Local(opt) = inner.kind else {
            return Ok(None);
        };
        let opt = opt as usize;
        if self.repeat_enumerate_option_iter(opt).is_none() {
            return Ok(None);
        }
        Ok(self.bound_local_var(opt))
    }

    fn repeat_enumerate_option_iter(&self, opt: usize) -> Option<usize> {
        let iter = self.slice_next_iter.get(opt).copied().flatten()?;
        let iter_loc = self.body.locals.locals.get(iter)?;
        tyref_is_object_enumerate_value(&iter_loc.ty, self.llbc).then_some(iter)
    }

    /// `newtuple(index, interior)` at the Some-arm entry, then bind the
    /// option local to that tuple (`EnumerateIteratorRepr.rtype_next`).
    pub(in crate::front::mir) fn emit_repeat_enumerate_payloads(
        &mut self,
        mir_bb: usize,
    ) -> Result<(), LowerError> {
        let opts = self.repeat_enumerate_payload_locals_in_block(mir_bb);
        for opt in opts {
            self.emit_repeat_enumerate_tuple_for_opt(mir_bb, opt)?;
        }
        Ok(())
    }

    fn repeat_enumerate_payload_locals_in_block(&self, mir_bb: usize) -> Vec<usize> {
        let mut opts = Vec::new();
        let bb = &self.body.body()[mir_bb];
        for stmt in &bb.statements {
            let Ok(StmtKind::Assign(_, rvalue)) = stmt.stmt_kind_ref() else {
                continue;
            };
            let Rvalue::Use(Operand::Copy(place) | Operand::Move(place), _) = rvalue else {
                continue;
            };
            if let Some(opt) = self.repeat_enumerate_payload_opt(place)
                && !opts.contains(&opt)
            {
                opts.push(opt);
            }
        }
        opts
    }

    fn repeat_enumerate_payload_opt(&self, place: &Place) -> Option<usize> {
        let PlaceKind::Projection(inner, ProjectionElem::Tagged(outer)) = &place.kind else {
            return None;
        };
        let Some((variant, field_idx)) = outer.get("Field").and_then(indexed_field_parts) else {
            return None;
        };
        if let PlaceKind::Local(opt) = inner.kind {
            let opt = opt as usize;
            self.repeat_enumerate_option_iter(opt)?;
            return (variant.is_some() && field_idx == 0).then_some(opt);
        }
        let PlaceKind::Projection(inner2, ProjectionElem::Tagged(inner_elem)) = &inner.kind else {
            return None;
        };
        let Some((Some(_), 0)) = inner_elem.get("Field").and_then(indexed_field_parts) else {
            return None;
        };
        let PlaceKind::Local(opt) = inner2.kind else {
            return None;
        };
        let opt = opt as usize;
        self.repeat_enumerate_option_iter(opt)?;
        Some(opt)
    }

    fn emit_repeat_enumerate_tuple_for_opt(
        &mut self,
        mir_bb: usize,
        opt: usize,
    ) -> Result<(), LowerError> {
        let iter = self.repeat_enumerate_option_iter(opt).ok_or_else(|| {
            LowerError::Unsupported(format!(
                "bb{mir_bb}: enumerate option local {opt} has no iterator"
            ))
        })?;
        let items = match self.local_var.get(iter).and_then(|slot| slot.as_ref()) {
            Some(LocalValue::SliceIter { items, .. }) => items.clone(),
            _ => {
                return Err(LowerError::Unsupported(format!(
                    "bb{mir_bb}: enumerate iterator local {iter} has no array"
                )));
            }
        };
        stamp_gcref_gcarray(&items);
        let index = self.enumerate_option_pos0(mir_bb, opt)?;
        let item_index = self.repeat_backing_index(mir_bb, iter, index.clone());
        let opt_ty = clone_tyref(
            &self
                .body
                .locals
                .locals
                .get(opt)
                .ok_or_else(|| {
                    LowerError::Unsupported(format!(
                        "bb{mir_bb}: enumerate option local {opt} has no type"
                    ))
                })?
                .ty,
        );
        let payload = crate::front::result_exc::tyref_option_payload(&opt_ty, self.llbc)
            .ok_or_else(|| {
                LowerError::Unsupported(format!(
                    "bb{mir_bb}: enumerate option local {opt} has no payload type"
                ))
            })?;
        if !tyref_is_tuple(&payload, self.llbc) {
            return Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: enumerate option local {opt} payload is not a tuple"
            )));
        }
        let item_ty = tyref_tuple_element(&payload, 1, self.llbc).ok_or_else(|| {
            LowerError::Unsupported(format!(
                "bb{mir_bb}: enumerate option local {opt} has no item type"
            ))
        })?;
        let bb_id = self.emit_bb(mir_bb);
        let interior = self.emit_item_interior(bb_id, items, item_index, &item_ty);
        let usize_ty =
            TyRef::Other(serde_json::json!({"Scalar": {"Integer": {"Unsigned": "Usize"}}}).into());
        let kind = serde_json::json!({ "Tuple": serde_json::Value::Null });
        let shape = self
            .aggregate_shape(&kind, &payload, 2)
            .map_err(|msg| LowerError::Unsupported(format!("bb{mir_bb}: {msg}")))?;
        let AggregateShape::Ctor(ctor) = shape else {
            return Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: enumerate next tuple is not a constructor"
            )));
        };
        let tuple = self.emit_tuple_ctor_with_typed_fields(
            bb_id,
            &ctor,
            &[index, interior],
            &[usize_ty, item_ty],
        );
        self.local_var[opt] = Some(LocalValue::One(tuple));
        Ok(())
    }

    /// The one `__pos_0` read of enumerate-next option `opt`.
    fn enumerate_option_pos0(&mut self, mir_bb: usize, opt: usize) -> Result<Variable, LowerError> {
        let base = match self.local_var.get(opt).and_then(|slot| slot.clone()) {
            Some(LocalValue::One(var) | LocalValue::Impossible(var)) => var,
            Some(LocalValue::SliceIter { index, .. }) => index,
            _ => {
                return Err(LowerError::Unsupported(format!(
                    "bb{mir_bb}: enumerate option local {opt} has no index word"
                )));
            }
        };
        let bb_id = self.emit_bb(mir_bb);
        if let Some(existing) = self.graph.block(bb_id).operations.iter().find_map(|op| {
            let OpKind::FieldRead {
                base: read_base,
                field,
                ty,
                ..
            } = &op.kind
            else {
                return None;
            };
            (*read_base == base && field.name == "__pos_0" && *ty == ValueType::Unsigned)
                .then(|| op.result.clone())
                .flatten()
        }) {
            stamp_enumerate_counter(&existing);
            return Ok(existing);
        }
        let res = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(res.clone()),
            kind: OpKind::FieldRead {
                base,
                field: FieldDescriptor::new("__pos_0", Some("Option".into())),
                ty: ValueType::Unsigned,
                pure: false,
            },
        });
        stamp_enumerate_counter(&res);
        Ok(res)
    }

    /// The pair-slice local a `*s` place dereferences.
    pub(in crate::front::mir) fn pair_deref_local(&self, place: &Place) -> Option<usize> {
        let PlaceKind::Projection(inner, ProjectionElem::Atom(atom)) = &place.kind else {
            return None;
        };
        let PlaceKind::Local(local) = inner.kind else {
            return None;
        };
        let local = local as usize;
        (atom == "Deref"
            && self.len_shadow[local].is_some()
            && self
                .pair_slice_kind(&self.body.locals.locals[local].ty)
                .is_some())
        .then_some(local)
    }

    /// `(ptr, len, kind)` of an operand whose type is a pair slice, or
    /// `None` for any other operand.  A pair slice held anywhere but a
    /// local has no lowering yet. A constant pair slice has no prebuilt
    /// storage (`rlist.py` `convert_const`); `len` / `is_empty` take the
    /// length from [`Self::resolved_trait_const_slice_items`] before
    /// calling this.
    pub(in crate::front::mir) fn pair_operand(
        &mut self,
        mir_bb: usize,
        op: &Operand,
    ) -> Result<Option<(Variable, Variable, majit_ir::rvec::VecItemKind)>, LowerError> {
        let place = match op {
            Operand::Copy(place) | Operand::Move(place) => place,
            Operand::Const(_) => {
                if const_operand_tyref(op, self.llbc)
                    .is_some_and(|ty| self.pair_slice_kind(&ty).is_some())
                {
                    return Err(LowerError::Unsupported(format!(
                        "bb{mir_bb}: pair slice constant"
                    )));
                }
                return Ok(None);
            }
        };
        let Some(kind) = self
            .pair_slice_kind(&place.ty)
            .or_else(|| self.pair_iter_kind(&place.ty))
            .or_else(|| self.result_pair_slice_kind(&place.ty))
            .or_else(|| {
                tyref_u8_array_slice_n(&place.ty, self.llbc)
                    .or_else(|| tyref_u8_array_iter_n(&place.ty, self.llbc))
                    .map(|_| majit_ir::rvec::VecItemKind::Int)
            })
            .or_else(|| {
                tyref_is_u8_slice_iter(&place.ty, self.llbc)
                    .then_some(majit_ir::rvec::VecItemKind::Int)
            })
            .or_else(|| match &place.kind {
                PlaceKind::Local(local) if self.len_shadow[*local as usize].is_some() => {
                    // Origin dest of a non-word `Vec` slice view (`Vec<u8>`
                    // deref). The length slot is the one source; Charon's
                    // stored local ty may be a Deduplicated node the Slice
                    // recognizer misses. Dummy Int selects header-word
                    // Items/Length; stride-sensitive methods refuse this
                    // kind later.
                    Some(majit_ir::rvec::VecItemKind::Int)
                }
                _ => None,
            })
        else {
            return Ok(None);
        };
        match self.pair_place_parts(mir_bb, place)? {
            Some((ptr, len)) => Ok(Some((ptr, len, kind))),
            // A pair-shaped type with no length slot in this frame is the
            // one-word helper ABI (an object-pointer `&mut [T]` parameter).
            None if matches!(place.kind, PlaceKind::Local(_)) => Ok(None),
            None => Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: pair slice read through a projection"
            ))),
        }
    }

    fn local_is_repeat_view(&self, local: usize) -> bool {
        self.repeat_view.get(local).copied().unwrap_or(false)
    }

    /// Backing-array index of a Repeat view: `start + i` (`ll_getitem_fast`).
    fn repeat_backing_index(
        &mut self,
        mir_bb: usize,
        local: usize,
        view_index: Variable,
    ) -> Variable {
        let Some(start) = self.pair_start_of_local(local) else {
            return view_index;
        };
        let start = self.retype_word(mir_bb, start, &ValueType::Unsigned, &ValueType::Unsigned);
        let view_index = self.retype_word(
            mir_bb,
            view_index,
            &ValueType::Unsigned,
            &ValueType::Unsigned,
        );
        self.emit_uint_binop(mir_bb, "add", start, view_index)
    }

    /// `getarrayitem_gc` of a Repeat object-pointer array
    /// (`rlist.py` `ll_fixed_getitem_fast`).
    fn emit_repeat_array_read(
        &mut self,
        mir_bb: usize,
        array: Variable,
        index: Variable,
        item_ty: &ValueType,
    ) -> Variable {
        stamp_gcref_gcarray(&array);
        let bb_id = self.emit_bb(mir_bb);
        let loaded = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        let array_type_id = Some(OBJECT_REF_GCARRAY_TYPE_ID.to_string());
        let nolength = crate::front::typestr::nolength_from_array_type_id(array_type_id.as_deref());
        let gckind = crate::front::typestr::gckind_from_array_type_id(array_type_id.as_deref());
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(loaded.clone()),
            kind: OpKind::ArrayRead {
                base: array,
                index,
                item_ty: item_ty.clone(),
                array_type_id,
                array: None,
                nolength,
                gckind,
                pure: false,
                taken_by_address: false,
            },
        });
        loaded
    }

    /// `setarrayitem_gc` of a Repeat object-pointer array
    /// (`rlist.py` `ll_fixed_setitem_fast`).
    fn emit_repeat_array_write(
        &mut self,
        mir_bb: usize,
        array: Variable,
        index: Variable,
        value: Variable,
        value_ty: &ValueType,
    ) {
        stamp_gcref_gcarray(&array);
        let bb_id = self.emit_bb(mir_bb);
        let array_type_id = Some(OBJECT_REF_GCARRAY_TYPE_ID.to_string());
        let nolength = crate::front::typestr::nolength_from_array_type_id(array_type_id.as_deref());
        let gckind = crate::front::typestr::gckind_from_array_type_id(array_type_id.as_deref());
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: None,
            kind: OpKind::ArrayWrite {
                base: array,
                index,
                value: crate::model::LinkArg::Value(value),
                item_ty: value_ty.clone(),
                array_type_id,
                array: None,
                nolength,
                gckind,
            },
        });
    }

    /// `Option<&T>` / `Option<&mut T>` of a Repeat view: in-bounds item
    /// at `start + i` (`rlist.py` `ll_fixed_getitem_fast`; `rptr.py`
    /// `InteriorPtrRepr`). Out of bounds is typed GC null (the
    /// Option-of-ref niche).
    fn emit_repeat_view_option_item(
        &mut self,
        mir_bb: usize,
        recv: usize,
        array: Variable,
        view_len: Variable,
        view_index: Variable,
        payload_ty: &TyRef,
        mutable: bool,
    ) -> Result<Variable, LowerError> {
        let index = self.repeat_backing_index(mir_bb, recv, view_index.clone());
        let in_bounds = self.emit_uint_binop(mir_bb, "lt", view_index, view_len);
        self.emit_repeat_option_diamond(mir_bb, in_bounds, array, index, payload_ty, mutable)
    }

    /// Some-arm reads or interiors at `index`; None-arm is `ConstRefNull`.
    /// The ArrayRead / Interior must not run out of bounds
    /// (`slice_get.rs` Option-of-ref diamond).
    fn emit_repeat_option_diamond(
        &mut self,
        mir_bb: usize,
        cond: Variable,
        array: Variable,
        index: Variable,
        payload_ty: &TyRef,
        mutable: bool,
    ) -> Result<Variable, LowerError> {
        let head = self.emit_bb(mir_bb);
        for word in [&array, &index, &cond] {
            if !self.graph.variable_defined_in_block(head, word) {
                return Err(LowerError::Unsupported(format!(
                    "bb{mir_bb}: Repeat Option join carries a word defined outside the block"
                )));
            }
        }
        let forwarded = self.forwarded_head_words(head, &[array.clone(), index.clone()]);
        let array_at = forwarded
            .iter()
            .position(|word| word.id() == array.id())
            .expect("array is forwarded");
        let index_at = forwarded
            .iter()
            .position(|word| word.id() == index.id())
            .expect("index is forwarded");
        let then_bb = self.graph.create_block();
        let else_bb = self.graph.create_block();
        let join = self.graph.create_block();
        let then_copies: Vec<Variable> = forwarded.iter().map(Variable::copy).collect();
        let else_copies: Vec<Variable> = forwarded.iter().map(Variable::copy).collect();
        let join_copies: Vec<Variable> = forwarded.iter().map(Variable::copy).collect();
        let payload_phi = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::GcRef);
        for copy in &then_copies {
            self.graph.push_inputarg_var(then_bb, copy.clone());
        }
        for copy in &else_copies {
            self.graph.push_inputarg_var(else_bb, copy.clone());
        }
        for copy in &join_copies {
            self.graph.push_inputarg_var(join, copy.clone());
        }
        self.graph.push_inputarg_var(join, payload_phi.clone());
        self.graph.set_branch(
            head,
            cond,
            then_bb,
            forwarded.clone(),
            else_bb,
            forwarded.clone(),
        );
        self.emit_block.set(mir_bb, then_bb);
        let then_array = then_copies[array_at].clone();
        let then_index = then_copies[index_at].clone();
        let then_payload = if mutable {
            stamp_gcref_gcarray(&then_array);
            let bb_id = self.emit_bb(mir_bb);
            self.emit_item_interior(bb_id, then_array, then_index, payload_ty)
        } else {
            let item_ty = tyref_ref_pointee_value_type(
                payload_ty,
                self.llbc,
                self.tombstoned_leaves,
                self.gc_struct_ids,
                &self.raw_alloc_flavor_structs,
                self.struct_fields,
            )
            .ok_or_else(|| {
                LowerError::Unsupported(format!(
                    "bb{mir_bb}: Repeat Option payload is not a reference"
                ))
            })?;
            let item_ty = self.with_item_class_root(item_ty, payload_ty);
            self.emit_repeat_array_read(mir_bb, then_array, then_index, &item_ty)
        };
        let mut then_args = then_copies;
        then_args.push(then_payload);
        self.graph.set_goto(then_bb, join, then_args);
        self.emit_block.set(mir_bb, else_bb);
        let null = self.emit_gc_null(mir_bb);
        let mut else_args = else_copies;
        else_args.push(null);
        self.graph.set_goto(else_bb, join, else_args);
        let remap: std::collections::HashMap<u64, Variable> = forwarded
            .iter()
            .zip(join_copies.iter())
            .map(|(orig, copy)| (orig.id(), copy.clone()))
            .collect();
        for value in self.local_var.iter_mut().flatten() {
            value.remap_words(&remap);
        }
        self.remap_forwarded_provenance(&remap);
        self.emit_block.set(mir_bb, join);
        Ok(payload_phi)
    }

    pub(in crate::front::mir) fn pair_start_of_local(&self, local: usize) -> Option<Variable> {
        match self.local_var.get(local).and_then(|slot| slot.as_ref()) {
            Some(LocalValue::Pair(_, _, _, Some(start))) => Some(start.clone()),
            _ => self
                .start_shadow
                .get(local)
                .copied()
                .flatten()
                .and_then(
                    |slot| match self.local_var.get(slot).and_then(|s| s.as_ref()) {
                        Some(LocalValue::One(v) | LocalValue::Impossible(v)) => Some(v.clone()),
                        _ => None,
                    },
                ),
        }
    }

    fn pair_start_of_place(&self, place: &Place) -> Option<Variable> {
        match &place.kind {
            PlaceKind::Local(local) => self.pair_start_of_local(*local as usize),
            PlaceKind::Projection(inner, ProjectionElem::Atom(atom)) if atom == "Deref" => {
                match &inner.kind {
                    PlaceKind::Local(local) => self.pair_start_of_local(*local as usize),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    fn pair_start_of_rvalue(&self, rvalue: &Rvalue) -> Option<Variable> {
        match rvalue {
            Rvalue::Use(op, _) | Rvalue::Cast(_, op, _) | Rvalue::UnaryOp(_, op) => {
                operand_local(Some(op)).and_then(|local| self.pair_start_of_local(local))
            }
            Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. } => {
                self.pair_start_of_place(place)
            }
            _ => None,
        }
    }

    /// Repeat view start after a subslice: receiver start plus the
    /// forked range start (`ListIteratorRepr`).
    fn combine_repeat_view_start(
        &mut self,
        mir_bb: usize,
        recv: Option<usize>,
        range_start: Option<Variable>,
    ) -> Option<Variable> {
        let recv_start = recv.and_then(|local| self.pair_start_of_local(local));
        match (recv_start, range_start) {
            (None, None) => None,
            (Some(start), None) | (None, Some(start)) => Some(start),
            (Some(lhs), Some(rhs)) => Some(self.emit_uint_binop(mir_bb, "add", lhs, rhs)),
        }
    }

    /// Length of a constant pair slice for `len` / `is_empty` only.
    fn const_slice_len_word(&mut self, mir_bb: usize, op: &Operand) -> Option<Variable> {
        match op {
            Operand::Const(value) => {
                let items = self.resolved_trait_const_slice_items(value)?;
                Some(self.emit_const_uint(mir_bb, items.len() as u64))
            }
            Operand::Copy(place) | Operand::Move(place) => {
                let PlaceKind::Local(local) = place.kind else {
                    return None;
                };
                if self.pair_slice_kind(&place.ty).is_none() {
                    return None;
                }
                match self
                    .local_var
                    .get(local as usize)
                    .and_then(|slot| slot.as_ref())
                {
                    Some(LocalValue::One(len) | LocalValue::Impossible(len)) => Some(len.clone()),
                    _ => None,
                }
            }
        }
    }

    /// `(ptr, len)` of a pair-slice or window operand.
    ///
    /// A fat `&dyn Trait` / `*const dyn Trait` is a call-site pair only
    /// when the callee's declared formal at that position is itself fat
    /// dyn ([`Self::pair_or_window_fun_inputs`]). A trait-method receiver
    /// is the data word: the vtable word selects the function and is not
    /// an argument (`rclass.py` `ClassRepr.getvtable`; `rpbc.py`
    /// `MethodsPBCRepr` / `indirect_call`).
    pub(in crate::front::mir) fn pair_or_window_operand(
        &mut self,
        mir_bb: usize,
        op: &Operand,
    ) -> Result<Option<(Variable, Variable)>, LowerError> {
        if operand_tyref(op).is_some_and(|ty| tyref_is_fat_dyn(ty, self.llbc)) {
            return Ok(None);
        }
        // `&&[T]` / `&mut &[T]` is one pointer word at a one-word dest
        // (`rclass.py` `InstanceRepr.getfield` / `setfield`). Pair
        // shadowing of a body local does not change that dest.
        if operand_tyref(op)
            .is_some_and(|ty| tyref_ref_to_pair_slice_item_kind(ty, self.llbc).is_some())
        {
            return Ok(None);
        }
        if let Some((ptr, len, _)) = self.pair_operand(mir_bb, op)? {
            return Ok(Some((ptr, len)));
        }
        if let Some(parts) = self.pair_value_operand(mir_bb, op)? {
            return Ok(Some(parts));
        }
        if let Some(parts) = self.window_operand(mir_bb, op)? {
            return Ok(Some(parts));
        }
        // Body-local `&mut [u8]` with a length shadow is the same two-word
        // view as a window (`rlist.py` `ll_listsetslice`).
        let place = match op {
            Operand::Copy(place) | Operand::Move(place) => place,
            Operand::Const(_) => return Ok(None),
        };
        if tyref_is_mut_u8_slice(&place.ty, self.llbc)
            && let Some((ptr, len)) = self.pair_place_parts(mir_bb, place)?
        {
            return Ok(Some((self.ccharp_memcopy_operand(mir_bb, ptr), len)));
        }
        if (tyref_is_leftover_f1_slice_value(&place.ty, self.llbc)
            || tyref_option_payload_is_leftover_f1(&place.ty, self.llbc)
            || tyref_result_ok_is_leftover_f1(
                &place.ty,
                self.llbc,
                self.static_addrs.error_carrier,
            )
            || tyref_is_leftover_f1_fat_box(&place.ty, self.llbc))
            && let Some(parts) = self.pair_place_parts(mir_bb, place)?
        {
            return Ok(Some(parts));
        }
        Ok(None)
    }

    /// `(ptr, len)` of an aggregate operand or assigned value that holds a
    /// pair slice: a `&[T]`, or a reference to one, which aliases its
    /// referent.  `None` for any other operand.
    pub(in crate::front::mir) fn pair_value_operand(
        &mut self,
        mir_bb: usize,
        op: &Operand,
    ) -> Result<Option<(Variable, Variable)>, LowerError> {
        let place = match op {
            Operand::Copy(place) | Operand::Move(place) => place,
            Operand::Const(_) => {
                return Ok(self
                    .pair_operand(mir_bb, op)?
                    .map(|(ptr, len, _)| (ptr, len)));
            }
        };
        if tyref_pair_field_kind(&place.ty, self.llbc).is_none()
            && tyref_ref_to_pair_slice_item_kind(&place.ty, self.llbc).is_none()
            && !tyref_is_fat_dyn(&place.ty, self.llbc)
            && tyref_u8_array_slice_n(&place.ty, self.llbc).is_none()
            && !(tyref_is_f1_two_word_field(&place.ty, self.llbc)
                && !tyref_is_u8_window(&place.ty, self.llbc)
                && !tyref_is_mut_u8_slice(&place.ty, self.llbc)
                && !tyref_f1_fat_data_keeps_list_ref(&place.ty, self.llbc))
        {
            return Ok(None);
        }
        match self.pair_place_parts(mir_bb, place)? {
            Some(parts) => Ok(Some(parts)),
            None if tyref_is_fat_dyn(&place.ty, self.llbc)
                || tyref_is_f1_two_word_field(&place.ty, self.llbc) =>
            {
                Ok(None)
            }
            None => Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: pair slice read through a projection"
            ))),
        }
    }

    /// A body-local `&&[T]` whose Variable holds the inner slice
    /// `{data, len}` (`bind_pair_local`), not the address of a `&[T]`
    /// cell. `pair_len_shadows_of` peels via
    /// [`tyref_ref_to_pair_slice_item_kind`].
    pub(in crate::front::mir) fn operand_is_pair_shadowed_nested_slice_ref(
        &self,
        op: &Operand,
    ) -> bool {
        let place = match op {
            Operand::Copy(place) | Operand::Move(place) => place,
            Operand::Const(_) => return false,
        };
        match &place.kind {
            PlaceKind::Local(local)
                if self
                    .len_shadow
                    .get(*local as usize)
                    .copied()
                    .flatten()
                    .is_some() =>
            {
                tyref_ref_to_pair_slice_item_kind(&place.ty, self.llbc).is_some()
                    || tyref_is_shared_ref_to_u8_window(&place.ty, self.llbc)
            }
            _ => false,
        }
    }

    /// `(ptr, len)` of a place holding a pair slice: a pair local, a
    /// dereference of a reference to one, or an aggregate field that stores
    /// the two words (`FatData` / `FatLen` of the same field). `None` for
    /// any other place.
    pub(in crate::front::mir) fn pair_place_parts(
        &mut self,
        mir_bb: usize,
        place: &Place,
    ) -> Result<Option<(Variable, Variable)>, LowerError> {
        match &place.kind {
            PlaceKind::Local(local) if self.len_shadow[*local as usize].is_some() => {
                match self
                    .local_var
                    .get(*local as usize)
                    .and_then(|slot| slot.as_ref())
                {
                    Some(LocalValue::One(_) | LocalValue::Impossible(_))
                        if self.local_holds_str_view(*local as usize)
                            || self.local_holds_list_view(*local as usize)
                            || tyref_is_mut_u8_slice(&place.ty, self.llbc)
                            || tyref_is_u8_window(&place.ty, self.llbc)
                            || tyref_is_shared_ref_to_u8_window(&place.ty, self.llbc) =>
                    {
                        Ok(None)
                    }
                    Some(LocalValue::One(data) | LocalValue::Impossible(data))
                        if tyref_is_fat_dyn(&place.ty, self.llbc) =>
                    {
                        match self
                            .len_shadow
                            .get(*local as usize)
                            .copied()
                            .flatten()
                            .and_then(|slot| {
                                self.local_var
                                    .get(slot)
                                    .and_then(|entry| entry.as_ref())
                                    .and_then(|value| value.one().ok())
                            }) {
                            Some(meta) => Ok(Some((data.clone(), meta))),
                            None => self.dyn_fat_one_word_local_parts(mir_bb, *local as usize),
                        }
                    }
                    Some(LocalValue::One(_) | LocalValue::Impossible(_))
                        if self.pair_slice_kind(&place.ty).is_some() =>
                    {
                        Err(LowerError::Unsupported(format!(
                            "bb{mir_bb}: pair slice constant"
                        )))
                    }
                    _ => {
                        let (ptr, len) = self.pair_local_parts(mir_bb, *local as usize)?;
                        let data = if tyref_is_u8_window(&place.ty, self.llbc)
                            || tyref_is_mut_u8_slice(&place.ty, self.llbc)
                            || tyref_is_shared_ref_to_u8_window(&place.ty, self.llbc)
                        {
                            self.ensure_window_ccharp(mir_bb, ptr)
                        } else {
                            ptr
                        };
                        Ok(Some((data, len)))
                    }
                }
            }
            PlaceKind::Local(local) if self.local_holds_str_view(*local as usize) => Ok(None),
            PlaceKind::Local(local) if self.local_holds_list_view(*local as usize) => Ok(None),
            PlaceKind::Local(local) if tyref_is_fat_dyn(&place.ty, self.llbc) => {
                self.dyn_fat_one_word_local_parts(mir_bb, *local as usize)
            }
            // `*s` of a window / pair slice is the fat value `s` already
            // holds: the referent is unsized, so the borrow is the pair.
            // `*r` of a `&&[u8]` is the window `r` aliases.
            PlaceKind::Projection(inner, ProjectionElem::Atom(atom))
                if atom == "Deref"
                    && (tyref_is_u8_window(&inner.ty, self.llbc)
                        || tyref_is_shared_ref_to_u8_window(&inner.ty, self.llbc)
                        || tyref_is_mut_u8_slice(&inner.ty, self.llbc)
                        || self.pair_slice_kind(&inner.ty).is_some()
                        || tyref_is_fat_dyn(&inner.ty, self.llbc)
                        || tyref_is_f1_shared_fat_slice(&inner.ty, self.llbc)) =>
            {
                self.pair_place_parts(mir_bb, inner)
            }
            // `*r` for a reference `r` to a pair is the pair `r` aliases.
            // The projection is Deref, so `place.ty` is the referent
            // (`&[T]`). Field storage of `&&[T]` is one pointer word
            // (`symbolic.py` `get_size`); [`tyref_pair_field_kind`] does
            // not peel that extra `Ref`.
            PlaceKind::Projection(inner, ProjectionElem::Atom(atom))
                if atom == "Deref"
                    && self.pair_slice_kind(&inner.ty).is_none()
                    && self.pair_slice_kind(&place.ty).is_some() =>
            {
                self.pair_place_parts(mir_bb, inner)
            }
            // Deref of leftover F1 `[T]` / `&[T]` from a two-word owner
            // (`Box<[T]>`, `UnsafeCell<Box<[T]>>`, leftover `&[T]`):
            // the referent is the same `{data, len}`
            // (`rtuple.py` `TupleRepr.getitem_internal`).
            PlaceKind::Projection(inner, ProjectionElem::Atom(atom))
                if atom == "Deref"
                    && (tyref_is_leftover_f1_slice_value(&place.ty, self.llbc)
                        || tyref_is_leftover_f1_fat_box(&place.ty, self.llbc))
                    && (tyref_is_leftover_f1_slice_value(&inner.ty, self.llbc)
                        || tyref_is_leftover_f1_fat_box(&inner.ty, self.llbc)
                        || tyref_is_f1_two_word_field(&inner.ty, self.llbc)
                        || tyref_is_f1_shared_fat_slice(&inner.ty, self.llbc)) =>
            {
                self.leftover_f1_deref_parts(mir_bb, inner)
            }
            // `*p` of a thin pointer to leftover `&[T]` (`&&[u32]` /
            // `*const &[u32]`): the referent is `two_word_fat_struct`
            // (`rtuple.py` `TupleRepr.getitem_internal`). Field storage
            // of the thin pointer is one word (`symbolic.py` `get_size`).
            PlaceKind::Projection(inner, ProjectionElem::Atom(atom))
                if atom == "Deref"
                    && tyref_is_leftover_f1_slice_value(&place.ty, self.llbc)
                    && self.pair_slice_kind(&place.ty).is_none()
                    && !tyref_is_leftover_f1_slice_value(&inner.ty, self.llbc)
                    && !tyref_is_f1_two_word_field(&inner.ty, self.llbc)
                    && !tyref_is_f1_shared_fat_slice(&inner.ty, self.llbc)
                    && !tyref_is_u8_window(&inner.ty, self.llbc)
                    && !tyref_is_mut_u8_slice(&inner.ty, self.llbc) =>
            {
                self.f1_fat_from_thin_ptr(mir_bb, inner, &place.ty)
            }
            // `Some(w)` of a niche u8-window Option is `w`: the payload
            // `Field` (and a `Downcast` onto `Some`) is the Option's
            // `{data, len}`, the same pair `Discriminant` reads. A
            // tagged-instance `__pos_0` would rebuild a list.
            PlaceKind::Projection(inner, ProjectionElem::Tagged(v))
                if (v.get("Field").is_some() || v.get("Downcast").is_some())
                    && tyref_is_u8_window(&inner.ty, self.llbc) =>
            {
                self.pair_place_parts(mir_bb, inner)
            }
            // `Some(s)` of leftover F1 `Option<&[T]>` is `s`: the payload
            // `Field` / `Downcast` is the Option's `{data, len}`
            // (`rtuple.py` `TupleRepr.getitem_internal`). A tagged
            // `__pos_0` would drop the length word.
            PlaceKind::Projection(inner, ProjectionElem::Tagged(v))
                if (v.get("Field").is_some() || v.get("Downcast").is_some())
                    && tyref_is_leftover_f1_slice_value(&place.ty, self.llbc)
                    && tyref_option_payload_is_leftover_f1(&inner.ty, self.llbc) =>
            {
                self.pair_place_parts(mir_bb, inner)
            }
            // `Continue(s)` / `Ok(s)` of leftover F1 `ControlFlow` /
            // `Result` is the payload field's `{data, len}`, not the
            // tagged enum as one word (`rtuple.py`
            // `TupleRepr.getitem_internal`).
            PlaceKind::Projection(inner, ProjectionElem::Tagged(v))
                if v.get("Field").is_some()
                    && tyref_is_leftover_f1_slice_value(&place.ty, self.llbc)
                    && leftover_f1_tagged_enum_owner(
                        inner,
                        self.llbc,
                        self.static_addrs.error_carrier,
                    )
                    .is_some() =>
            {
                self.emit_f1_payload_field_pair(mir_bb, place)
            }
            PlaceKind::Projection(inner, ProjectionElem::Tagged(v))
                if v.get("Field").is_some()
                    && (tyref_pair_field_kind(&place.ty, self.llbc).is_some()
                        || tyref_u8_array_slice_n(&place.ty, self.llbc).is_some()
                        || (tyref_is_u8_window(&place.ty, self.llbc)
                            && tyref_tuple_arity(&inner.ty, self.llbc) > 0)) =>
            {
                if let PlaceKind::Local(i) = &inner.kind
                    && self
                        .len_shadow
                        .get(*i as usize)
                        .copied()
                        .flatten()
                        .is_some()
                    && self.result_pair_slice_kind(&inner.ty).is_some()
                    && self.pair_slice_kind(&place.ty).is_some()
                {
                    return self.pair_local_parts(mir_bb, *i as usize).map(Some);
                }
                // `as_chunks` dest items are nested 2-tuples `(ptr, len)`
                // (`emit_aggregate_ctor_with_pairs`). `{__pos_N, __pos_N.len}`
                // on the parent would be getattr `__pos_N.len` of SomeTuple.
                // A data tuple whose item is a word-item pair slice still
                // stores `{__pos_N, __pos_N.len}` on the parent.
                // `getitem_internal` reads that item with the inner
                // tuple's own lltype (`rtuple.py` `TupleRepr`).
                if tyref_is_tuple(&inner.ty, self.llbc)
                    && let Some(payload) = v.get("Field")
                    && let Some(idx) = self.positional_field_index(payload)
                    && tuple_carries_nested_byte_pairs(&inner.ty, self.llbc)
                {
                    return self.tuple_item_pair_parts(mir_bb, inner, idx, place);
                }
                // The constructor stores a window item as `FatData` /
                // `FatLen` of the one field (`ctor_emit_fat_pair_field`).
                if tyref_is_u8_window(&place.ty, self.llbc) {
                    return self.f1_fat_field_parts(mir_bb, place);
                }
                self.pair_field_parts(mir_bb, place)
            }
            // Fat `&dyn Trait` / `Box<dyn Trait>` / `*const dyn Trait`
            // field: `{data, vtable}` of the same field the ordinary
            // field read resolves (`dyn_fat_field_parts`; `rtuple.py`
            // `TupleRepr`; `rclass.py` `ClassRepr.getvtable`).
            PlaceKind::Projection(_, ProjectionElem::Tagged(v))
                if v.get("Field").is_some()
                    && tyref_fat_dyn_takes_pair_abi(&place.ty, self.llbc) =>
            {
                self.dyn_fat_field_parts(mir_bb, place)
            }
            // F1 fat field that is not a pair-slice / window / dyn place
            // and not a one-word `Option<&str>` (`tyref_is_f1_two_word_field`).
            // `{data, len}` of the same field (`rtuple.py`
            // `TupleRepr.getitem_internal`). A list-interned field is one
            // FatData word (`rlist.py` `FixedSizeListRepr`).
            PlaceKind::Projection(_, ProjectionElem::Tagged(v))
                if v.get("Field").is_some()
                    && tyref_is_f1_two_word_field(&place.ty, self.llbc)
                    && !tyref_is_u8_window(&place.ty, self.llbc)
                    && !tyref_is_mut_u8_slice(&place.ty, self.llbc)
                    && !tyref_f1_fat_data_keeps_list_ref(&place.ty, self.llbc) =>
            {
                self.f1_fat_field_parts(mir_bb, place)
            }
            _ if (tyref_is_u8_window(&place.ty, self.llbc)
                || tyref_is_mut_u8_slice(&place.ty, self.llbc))
                && !matches!(place.kind, PlaceKind::Local(_)) =>
            {
                let var = self.resolve_place(mir_bb, place.clone())?;
                Ok(Some(self.split_window_value(mir_bb, var)?))
            }
            _ => Ok(None),
        }
    }

    /// The two words of the pair slice aggregate field `place`: the field
    /// read the projection lowers to becomes `FatData`, and the length is
    /// the harvested `{field}.len` row (`pair_len_field_name`).
    /// `rtuple.py` `TupleRepr.getitem_internal` / `rtype_getitem` emits
    /// one `getfield` per item of `two_word_fat_struct`.
    pub(in crate::front::mir) fn pair_field_parts(
        &mut self,
        mir_bb: usize,
        place: &Place,
    ) -> Result<Option<(Variable, Variable)>, LowerError> {
        self.split_f1_field_read(mir_bb, place, true)
    }

    /// `{data, len}` of an F1 `two_word_fat_struct` field (`Box<[T]>`).
    /// Data uses [`f1_field_fat_data_value_type`]; length is Int.
    pub(in crate::front::mir) fn f1_fat_field_parts(
        &mut self,
        mir_bb: usize,
        place: &Place,
    ) -> Result<Option<(Variable, Variable)>, LowerError> {
        self.split_f1_field_read(mir_bb, place, false)
    }

    /// FatData then FatLen of a leftover F1 payload field on a tagged
    /// owner (`ControlFlow` Continue). The owner is one word; the
    /// payload is `two_word_fat_struct` (`rtuple.py`
    /// `TupleRepr.getitem_internal`).
    fn emit_f1_payload_field_pair(
        &mut self,
        mir_bb: usize,
        place: &Place,
    ) -> Result<Option<(Variable, Variable)>, LowerError> {
        let PlaceKind::Projection(inner, ProjectionElem::Tagged(v)) = &place.kind else {
            return Ok(None);
        };
        let Some(field_payload) = v.get("Field") else {
            return Ok(None);
        };
        let Some((owner, variant_name)) =
            leftover_f1_tagged_enum_owner(inner, self.llbc, self.static_addrs.error_carrier)
        else {
            return Ok(None);
        };
        let Some((variant_idx, field_idx)) = indexed_field_parts(field_payload) else {
            return Ok(None);
        };
        // Charon Field of a Continue / Ok payload is `[null, field]`.
        // Enum resolution needs the variant (`resolve_adt_field`).
        let variant_idx = match variant_idx {
            Some(idx) => idx,
            None => {
                let Some(idx) = tagged_enum_variant_index(&owner.ty, self.llbc, variant_name)
                else {
                    return Ok(None);
                };
                idx
            }
        };
        let field_payload = serde_json::json!([variant_idx, field_idx]);
        let Some((owner_root, field_name, _, owner_id, host_index)) =
            self.resolve_adt_field(&owner.ty, &field_payload)?
        else {
            return Ok(None);
        };
        let base = self.resolve_place(mir_bb, clone_place(owner))?;
        let bb_id = self.emit_bb(mir_bb);
        let data_ty = f1_field_fat_data_value_type(false);
        let data = self
            .graph
            .alloc_value_var_with_type(fat_part_concretetype(&data_ty));
        FunctionGraph::set_concretetype_of_inline(&data, fat_part_concretetype(&data_ty));
        let data_field = FieldDescriptor::new(field_name.clone(), Some(owner_root.clone()))
            .with_owner_id(owner_id)
            .with_host_index(host_index)
            .with_vec_part(crate::model::VecFieldPart::FatData);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(data.clone()),
            kind: OpKind::FieldRead {
                base: base.clone(),
                field: data_field,
                ty: data_ty,
                pure: false,
            },
        });
        let len_ty = fat_part_value_type(crate::model::VecFieldPart::FatLen, None);
        let len = self
            .graph
            .alloc_value_var_with_type(fat_part_concretetype(&len_ty));
        FunctionGraph::set_concretetype_of_inline(&len, fat_part_concretetype(&len_ty));
        let len_field = FieldDescriptor::new(field_name, Some(owner_root))
            .with_owner_id(owner_id)
            .with_host_index(host_index)
            .with_vec_part(crate::model::VecFieldPart::FatLen);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(len.clone()),
            kind: OpKind::FieldRead {
                base,
                field: len_field,
                ty: len_ty,
                pure: false,
            },
        });
        Ok(Some((data, len)))
    }

    /// `{data, len}` of leftover F1 Deref through a two-word owner.
    /// The owner may already be a pair, or a `FatData` field read whose
    /// length is the sibling `FatLen` (`fat_box_vars`).
    fn leftover_f1_deref_parts(
        &mut self,
        mir_bb: usize,
        inner: &Place,
    ) -> Result<Option<(Variable, Variable)>, LowerError> {
        if let Some(parts) = self.pair_place_parts(mir_bb, inner)? {
            return Ok(Some(parts));
        }
        let data = self.resolve_place(mir_bb, inner.clone())?;
        let bb_id = self.emit_bb(mir_bb);
        match self.window_len_of_data_word(bb_id, &data) {
            Some(len) => Ok(Some((data, len))),
            None => Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: leftover F1 Deref without a length word"
            ))),
        }
    }

    /// Length word of leftover F1 `&[T]` / `[T]`. `None` when `place` is
    /// not leftover F1. A leftover F1 place with no length is
    /// [`LowerError`] (`rmodel.py` `Repr`).
    pub(in crate::front::mir) fn leftover_f1_len_word(
        &mut self,
        mir_bb: usize,
        place: &Place,
    ) -> Result<Option<Variable>, LowerError> {
        if !(tyref_is_leftover_f1_slice_value(&place.ty, self.llbc)
            || tyref_option_payload_is_leftover_f1(&place.ty, self.llbc)
            || tyref_is_leftover_f1_fat_box(&place.ty, self.llbc))
        {
            return Ok(None);
        }
        if let Some((_, len)) = self.pair_place_parts(mir_bb, place)? {
            return Ok(Some(len));
        }
        let data = self.resolve_place(mir_bb, place.clone())?;
        let bb_id = self.emit_bb(mir_bb);
        match self.window_len_of_data_word(bb_id, &data) {
            Some(len) => Ok(Some(len)),
            None => Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: leftover F1 length without a length word"
            ))),
        }
    }

    /// `{data, len}` stored at a thin pointer to leftover `&[T]`.
    fn f1_fat_from_thin_ptr(
        &mut self,
        mir_bb: usize,
        ptr_place: &Place,
        fat_ty: &TyRef,
    ) -> Result<Option<(Variable, Variable)>, LowerError> {
        let addr = self.resolve_place(mir_bb, ptr_place.clone())?;
        let bb_id = self.emit_bb(mir_bb);
        if let Some(data) = self.fat_component(bb_id, &addr, crate::model::VecFieldPart::FatData)
            && let Some(len) = self.fat_component(bb_id, &addr, crate::model::VecFieldPart::FatLen)
        {
            return Ok(Some((data, len)));
        }
        Ok(Some(self.split_f1_fat_at_address(mir_bb, addr, fat_ty)))
    }

    /// Two `getfield`s of `two_word_fat_struct` at `addr`
    /// (`rtuple.py` `TupleRepr.getitem_internal`).
    fn split_f1_fat_at_address(
        &mut self,
        mir_bb: usize,
        addr: Variable,
        _ty: &TyRef,
    ) -> (Variable, Variable) {
        let bb_id = self.emit_bb(mir_bb);
        let data_ty = f1_field_fat_data_value_type(false);
        let data = self
            .graph
            .alloc_value_var_with_type(fat_part_concretetype(&data_ty));
        FunctionGraph::set_concretetype_of_inline(&data, fat_part_concretetype(&data_ty));
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(data.clone()),
            kind: OpKind::FieldRead {
                base: addr.clone(),
                field: FieldDescriptor::new("data", None)
                    .with_vec_part(crate::model::VecFieldPart::FatData),
                ty: data_ty,
                pure: false,
            },
        });
        let len_ty = fat_part_value_type(crate::model::VecFieldPart::FatLen, None);
        let len = self
            .graph
            .alloc_value_var_with_type(fat_part_concretetype(&len_ty));
        FunctionGraph::set_concretetype_of_inline(&len, fat_part_concretetype(&len_ty));
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(len.clone()),
            kind: OpKind::FieldRead {
                base: addr,
                field: FieldDescriptor::new("len", None)
                    .with_vec_part(crate::model::VecFieldPart::FatLen),
                ty: len_ty,
                pure: false,
            },
        });
        (data, len)
    }

    fn split_f1_field_read(
        &mut self,
        mir_bb: usize,
        place: &Place,
        harvested_pair: bool,
    ) -> Result<Option<(Variable, Variable)>, LowerError> {
        let bb_id = self.emit_bb(mir_bb);
        let data = self.resolve_place_as(mir_bb, place.clone(), true, true, true)?;
        let (base, mut field, pure) = {
            let block = self.graph.block(bb_id);
            let Some(SpaceOperation {
                kind:
                    OpKind::FieldRead {
                        base, field, pure, ..
                    },
                ..
            }) = block.operations.iter().rev().find(|op| {
                op.result.as_ref() == Some(&data) && matches!(op.kind, OpKind::FieldRead { .. })
            })
            else {
                return Ok(None);
            };
            (base.clone(), field.clone(), *pure)
        };
        field = field.with_vec_part(crate::model::VecFieldPart::FatData);
        field.inline_vec = false;
        // Harvested-pair `&[usize]` is still `two_word_fat_struct` Address
        // data (`rtuple.py` `TupleRepr.getitem_internal`). A list of str
        // items keeps the interned Ref (`rlist.py`).
        let list_ref = tyref_f1_fat_data_keeps_list_ref(&place.ty, self.llbc);
        if !list_ref {
            let data_ty = f1_field_fat_data_value_type(false);
            FunctionGraph::set_concretetype_of_inline(&data, fat_part_concretetype(&data_ty));
            if let Some(SpaceOperation {
                kind:
                    OpKind::FieldRead {
                        field: data_field,
                        ty,
                        ..
                    },
                ..
            }) = self
                .graph
                .block_mut(bb_id)
                .operations
                .iter_mut()
                .rev()
                .find(|op| {
                    op.result.as_ref() == Some(&data) && matches!(op.kind, OpKind::FieldRead { .. })
                })
            {
                *data_field = field.clone();
                *ty = data_ty;
            }
        } else if let Some(SpaceOperation {
            kind: OpKind::FieldRead {
                field: data_field, ..
            },
            ..
        }) = self
            .graph
            .block_mut(bb_id)
            .operations
            .iter_mut()
            .rev()
            .find(|op| {
                op.result.as_ref() == Some(&data) && matches!(op.kind, OpKind::FieldRead { .. })
            })
        {
            *data_field = field.clone();
        }
        // Pair-slice harvest is two one-word rows (`register_ref_enum_instantiation_rows`):
        // `{field}` and `{field}.len`. `FatLen` of `{field}` would add
        // `two_word_fat_struct` len_offset onto the pointer word.
        // Window / Box / Option<&str> keep `FatLen` of the same name
        // (`fielddescrof` suffixes `.len` inside the two-word field).
        let (len_field, len_ty) = if harvested_pair {
            let mut len_field = field.clone();
            len_field.name = pair_len_field_name(&field.name);
            len_field.vec_part = None;
            len_field.inline_vec = false;
            (len_field, ValueType::Int)
        } else {
            let mut len_field = field.with_vec_part(crate::model::VecFieldPart::FatLen);
            len_field.inline_vec = false;
            let len_ty = fat_part_value_type(
                crate::model::VecFieldPart::FatLen,
                len_field.owner_declared_gc,
            );
            (len_field, len_ty)
        };
        let len = self
            .graph
            .alloc_value_var_with_type(fat_part_concretetype(&len_ty));
        FunctionGraph::set_concretetype_of_inline(&len, fat_part_concretetype(&len_ty));
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(len.clone()),
            kind: OpKind::FieldRead {
                base,
                field: len_field,
                ty: len_ty,
                pure,
            },
        });
        Ok(Some((data, len)))
    }

    /// `(ptr, len)` of tuple item `idx`: the item is a nested 2-tuple,
    /// so `__pos_0` / `__pos_1` of that item
    /// (`rtuple.py` `TupleRepr.getitem_internal`).
    fn tuple_item_pair_parts(
        &mut self,
        mir_bb: usize,
        inner: &Place,
        idx: usize,
        place: &Place,
    ) -> Result<Option<(Variable, Variable)>, LowerError> {
        let base = self.resolve_place(mir_bb, inner.clone())?;
        let owner = if let PlaceKind::Local(i) = inner.kind {
            self.positional_aggregate_locals.get(&(i as usize)).cloned()
        } else {
            None
        };
        let owner = owner.unwrap_or_else(|| {
            let suffix = tyref_tuple_suffix(&inner.ty, self.llbc);
            if suffix.is_empty() {
                "Tuple".to_string()
            } else {
                format!("Tuple{suffix}")
            }
        });
        let inner_owner = nested_ptr_len_tuple_owner();
        let item = self.emit_pos_field_read(
            mir_bb,
            base,
            format!("__pos_{idx}"),
            owner,
            ValueType::Ref(Some(inner_owner.clone())),
        );
        let ptr = self.emit_pos_field_read(
            mir_bb,
            item.clone(),
            "__pos_0".to_string(),
            inner_owner.clone(),
            ValueType::Unsigned,
        );
        let len = self.emit_pos_field_read(
            mir_bb,
            item,
            "__pos_1".to_string(),
            inner_owner,
            ValueType::Unsigned,
        );
        let ptr = if tyref_is_u8_window(&place.ty, self.llbc)
            || tyref_is_mut_u8_slice(&place.ty, self.llbc)
        {
            self.ensure_window_ccharp(mir_bb, ptr)
        } else {
            ptr
        };
        Ok(Some((ptr, len)))
    }

    fn emit_pos_field_read(
        &mut self,
        mir_bb: usize,
        base: Variable,
        name: String,
        owner: String,
        ty: ValueType,
    ) -> Variable {
        let bb_id = self.emit_bb(mir_bb);
        let res = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(res.clone()),
            kind: OpKind::FieldRead {
                base,
                field: FieldDescriptor::new(name, Some(owner)),
                ty,
                pure: false,
            },
        });
        res
    }

    /// `{data, vtable}` of a fat `&dyn Trait` field place.
    /// `rclass.py` `ClassRepr.getvtable`; `rtuple.py` `TupleRepr`.
    /// The projection's FieldRead becomes the data word; a sibling
    /// read is the metadata word. A one-word dest of the same field
    /// is unchanged (`dyn_trait_field_vtable_slot_reads_the_metadata_word`).
    pub(in crate::front::mir) fn dyn_fat_field_parts(
        &mut self,
        mir_bb: usize,
        place: &Place,
    ) -> Result<Option<(Variable, Variable)>, LowerError> {
        let bb_id = self.emit_bb(mir_bb);
        let data = self.resolve_place_as(mir_bb, place.clone(), true, true, true)?;
        let (base, mut field, pure) = {
            let block = self.graph.block_mut(bb_id);
            let Some(SpaceOperation {
                result: Some(result),
                kind:
                    OpKind::FieldRead {
                        base, field, pure, ..
                    },
            }) = block.operations.last_mut()
            else {
                return Ok(None);
            };
            if *result != data {
                return Ok(None);
            }
            (base.clone(), field.clone(), *pure)
        };
        field = field.with_vec_part(crate::model::VecFieldPart::FatData);
        field.inline_vec = false;
        let data_ty =
            fat_part_value_type(crate::model::VecFieldPart::FatData, field.owner_declared_gc);
        FunctionGraph::set_concretetype_of_inline(&data, fat_part_concretetype(&data_ty));
        if let Some(SpaceOperation {
            kind:
                OpKind::FieldRead {
                    field: last_field,
                    ty,
                    ..
                },
            ..
        }) = self.graph.block_mut(bb_id).operations.last_mut()
        {
            *last_field = field.clone();
            *ty = data_ty;
        }
        let mut meta_field = field.with_vec_part(crate::model::VecFieldPart::FatMeta);
        meta_field.inline_vec = false;
        let meta_ty = fat_part_value_type(
            crate::model::VecFieldPart::FatMeta,
            meta_field.owner_declared_gc,
        );
        let meta = self
            .graph
            .alloc_value_var_with_type(fat_part_concretetype(&meta_ty));
        FunctionGraph::set_concretetype_of_inline(&meta, fat_part_concretetype(&meta_ty));
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(meta.clone()),
            kind: OpKind::FieldRead {
                base,
                field: meta_field,
                ty: meta_ty,
                pure,
            },
        });
        Ok(Some((data, meta)))
    }

    /// `{data, vtable}` of a one-word fat `&dyn` local whose producer
    /// is a fat field. New reads; the original one-word FieldRead
    /// stays for its other uses (`rclass.py` `ClassRepr.getvtable`).
    fn dyn_fat_one_word_local_parts(
        &mut self,
        mir_bb: usize,
        local: usize,
    ) -> Result<Option<(Variable, Variable)>, LowerError> {
        let Some(LocalValue::One(data) | LocalValue::Impossible(data)) = self
            .local_var
            .get(local)
            .and_then(|slot| slot.as_ref())
            .cloned()
        else {
            return Ok(None);
        };
        let Some((base, field, pure)) = fat_field_producer_of(&self.graph, &data) else {
            return Ok(None);
        };
        let bb_id = self.emit_bb(mir_bb);
        let base = self
            .graph
            .try_ensure_variable_at_block_local(bb_id, &base)
            .unwrap_or(base);
        let data_word = self.emit_fat_part_field_read(
            bb_id,
            base.clone(),
            field.clone(),
            crate::model::VecFieldPart::FatData,
            pure,
        );
        let meta_word = self.emit_fat_part_field_read(
            bb_id,
            base,
            field,
            crate::model::VecFieldPart::FatMeta,
            pure,
        );
        Ok(Some((data_word, meta_word)))
    }

    fn emit_fat_part_field_read(
        &mut self,
        bb_id: crate::model::BlockId,
        base: Variable,
        mut field: crate::model::FieldDescriptor,
        part: crate::model::VecFieldPart,
        pure: bool,
    ) -> Variable {
        field = field.with_vec_part(part);
        field.inline_vec = false;
        let ty = fat_part_value_type(part, field.owner_declared_gc);
        let concretetype = fat_part_concretetype(&ty);
        let res = self.graph.alloc_value_var_with_type(concretetype);
        FunctionGraph::set_concretetype_of_inline(&res, concretetype);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(res.clone()),
            kind: OpKind::FieldRead {
                base,
                field,
                ty,
                pure,
            },
        });
        res
    }

    /// Bind `dest_local` to the object array copied from a `Vec<PyObjectRef>`.
    pub(in crate::front::mir) fn emit_object_vec_gcarray(
        &mut self,
        mir_bb: usize,
        dest_local: usize,
        header: Variable,
        target: usize,
    ) -> Result<(), LowerError> {
        let list = self.emit_object_vec_gcarray_value(mir_bb, dest_local, header)?;
        self.local_var[dest_local] = Some(LocalValue::One(list));
        let target_bb = self.block_id[target];
        let link_args = self.edge_args(mir_bb, target)?;
        self.graph
            .set_goto(self.emit_bb(mir_bb), target_bb, link_args);
        Ok(())
    }

    /// The shared whole-list object GcArray this tree already uses for
    /// `&vec` / `&vec[..]` / `as_slice` (`gcarray_from_pyobject_vec`,
    /// narrowed through the destination `[Class]` ListDef).
    fn emit_object_vec_gcarray_value(
        &mut self,
        mir_bb: usize,
        dest_local: usize,
        header: Variable,
    ) -> Result<Variable, LowerError> {
        let bb_id = self.emit_bb(mir_bb);
        // `InteriorPtrRepr` keeps a GC field view as its parent plus path.
        // The native residual ABI needs a raw Vec header, so spill its words
        // into a temporary raw cell; never expose an address into the GC owner.
        // This is the same native-ABI spill as `address.rs` raw scalar borrows.
        let spill = inline_vec_field_producer(&self.graph, &header, false)
            .filter(|(_, field, _)| {
                field.owner_declared_gc == Some(true) && !field_owner_is_option_some(field)
            })
            .map(|(base, field, _)| spill_gc_header(&mut self.graph, bb_id, &base, &field));
        // The formal is `&Vec<PyObjectRef>`: every call site passes the
        // `RustVec` header.
        let header = match &spill {
            Some(raw) => push_spilled_object_vec_header(&mut self.graph, bb_id, raw),
            None => header,
        };
        let view = self.emit_path_call(
            mir_bb,
            "pyre_object::gc_roots::gcarray_from_pyobject_vec",
            vec![header],
            ValueType::Ref(None),
        );
        if let Some(raw) = spill {
            let bb = self.emit_bb(mir_bb);
            super::address::emit_raw_cell_free(&mut self.graph, bb, raw);
        }
        // The residual copies the vec into a length-prefixed object
        // GcArray (`ll_fixed_items`). A list that is never resized is
        // `FixedSizeListRepr`; its annotation is the position ListDef
        // (`Bookkeeper.getlistdef`). Narrow through the destination
        // slice's `[Class]` root so `cast_instance_intrinsic` reuses
        // that ListDef (`Bookkeeper.newlist`). The helper's stub body
        // returns `null_mut`, which would otherwise bind
        // `SomeInstance(classdef=None)` and fail `union` with List.
        let dest_ty = {
            let local = self.body.locals.locals.get(dest_local).ok_or_else(|| {
                LowerError::Unsupported(format!(
                    "bb{mir_bb}: object vec gcarray dest local {dest_local} is missing"
                ))
            })?;
            clone_tyref(&local.ty)
        };
        let list_root = object_pointer_slice_list_root(&dest_ty, self.llbc).ok_or_else(|| {
            LowerError::Unsupported(format!(
                "bb{mir_bb}: object vec gcarray dest is not an object-pointer slice"
            ))
        })?;
        let list = self.narrow_value_to_instance_root(bb_id, LinkArg::Value(view), &list_root);
        Ok(list
            .as_variable()
            .expect("cast_instance of a Variable stays a Variable")
            .clone())
    }

    /// `result` is a registered native header tag site, and the host layout
    /// stores a None niche for it (`host_tag_value_for_variant` of variant 0).
    fn is_native_header_tag(&self, result: &Variable) -> Result<bool, LowerError> {
        let Some((_, ty)) = self
            .native_header_tag_sites
            .iter()
            .find(|(site, _)| site == result)
        else {
            return Ok(false);
        };
        Ok(self.raw_enum_host_tag(ty)?.is_some_and(|tag| {
            crate::front::host_layout::host_tag_value_for_variant(&tag, 0).is_some()
        }))
    }

    /// Close field-only interior views once all SSI edges exist. Tuple
    /// construction and phi inputs preserve the field's Repr (`rtuple.py`,
    /// `rptr.py InteriorPtrRepr`); they must not turn a native header into a
    /// standalone tagged Option or expose a GC interior address.
    pub(in crate::front::mir) fn finish_gc_header_views(&mut self) -> Result<(), LowerError> {
        enum Fix {
            Tag {
                base: Variable,
                field: FieldDescriptor,
            },
            IsNone {
                base: Variable,
                field: FieldDescriptor,
            },
            Part {
                base: Variable,
                field: FieldDescriptor,
                part: crate::model::VecFieldPart,
            },
            Copy {
                base: Variable,
                field: FieldDescriptor,
            },
        }
        let mut fixes = Vec::new();
        for block in &self.graph.blocks {
            for (index, op) in block.operations.iter().enumerate() {
                let (operand, is_tag) = match &op.kind {
                    OpKind::FieldRead { base, field, .. } if field.name == "__discriminant" => {
                        let Some(result) = op.result.as_ref() else {
                            continue;
                        };
                        if !self.is_native_header_tag(result)? {
                            continue;
                        }
                        (base.clone(), true)
                    }
                    OpKind::FieldRead { base, field, .. }
                        if field_owner_is_option_some(field) && field.vec_part.is_some() =>
                    {
                        (base.clone(), false)
                    }
                    // `x is None` (`push_niche_is_some`; `set_branch` may
                    // have peeled the `eq(is_none, False)` that read it). A
                    // GC parent's inline header is None by its cap word.
                    OpKind::BinOp {
                        op: name, lhs, rhs, ..
                    } if name == "is_" && is_null_constant(&self.graph, rhs) => {
                        let Some(header) = gc_parent_inline_vec_field_var(&self.graph, lhs) else {
                            continue;
                        };
                        let Some((base, field, _)) = field_read_parts(&self.graph, &header) else {
                            continue;
                        };
                        fixes.push((block.id, index, Fix::IsNone { base, field }));
                        continue;
                    }
                    OpKind::Call { target, args, .. } => {
                        let Some(parts) = target.path_segments() else {
                            continue;
                        };
                        let path = parts.join("::");
                        let is_copy = path == "pyre_object::gc_roots::gcarray_from_pyobject_vec";
                        let is_len = majit_ir::rvec::vec_helper_for_path(&path)
                            .is_some_and(|(op, _)| op == majit_ir::rvec::VecOp::Length);
                        if !is_copy && !is_len {
                            continue;
                        }
                        let Some(operand) = args.first().and_then(LinkArg::as_variable) else {
                            continue;
                        };
                        let Some(header) = gc_parent_inline_vec_field_var(&self.graph, operand)
                        else {
                            continue;
                        };
                        let Some((base, field, _)) = field_read_parts(&self.graph, &header) else {
                            continue;
                        };
                        fixes.push((
                            block.id,
                            index,
                            if is_copy {
                                Fix::Copy { base, field }
                            } else {
                                Fix::Part {
                                    base,
                                    field,
                                    part: crate::model::VecFieldPart::Len,
                                }
                            },
                        ));
                        continue;
                    }
                    _ => continue,
                };
                let Some(header) = gc_parent_inline_vec_field_var(&self.graph, &operand) else {
                    continue;
                };
                let Some((base, field, _)) = field_read_parts(&self.graph, &header) else {
                    continue;
                };
                let fix = if is_tag {
                    Fix::Tag { base, field }
                } else {
                    let OpKind::FieldRead { field: old, .. } = &op.kind else {
                        unreachable!()
                    };
                    Fix::Part {
                        base,
                        field,
                        part: old.vec_part.expect("header part"),
                    }
                };
                fixes.push((block.id, index, fix));
            }
        }
        // Splice from the end so each recorded operation index remains valid.
        for (bb, index, fix) in fixes.into_iter().rev() {
            let original_len = self.graph.block(bb).operations.len();
            let mut op = self.graph.block(bb).operations[index].clone();
            let mut free = None;
            match fix {
                Fix::Tag { base, field } => {
                    let result = op.result.clone().expect("tag site has a result");
                    push_option_field_is_some(
                        &mut self.graph,
                        bb,
                        base,
                        field,
                        crate::model::VecFieldPart::OptionCap,
                        false,
                        result,
                    );
                    op = self
                        .graph
                        .block_mut(bb)
                        .operations
                        .pop()
                        .expect("is_some defines the tag");
                }
                Fix::IsNone { base, field } => {
                    let cap = push_option_field_part_read(
                        &mut self.graph,
                        bb,
                        base,
                        field,
                        crate::model::VecFieldPart::OptionCap,
                        false,
                    );
                    let none = self.graph.push_const_none(bb);
                    op.kind = OpKind::BinOp {
                        op: "is_".to_string(),
                        lhs: cap,
                        rhs: none,
                        result_ty: ValueType::Int,
                    };
                }
                Fix::Part { base, field, part } => {
                    let mut field = field.with_taken_by_address(false).with_vec_part(part);
                    if part == crate::model::VecFieldPart::Cap {
                        field.inline_vec = false;
                    }
                    op.kind = OpKind::FieldRead {
                        base,
                        field,
                        ty: ValueType::Int,
                        pure: false,
                    };
                }
                Fix::Copy { base, field } => {
                    let raw = spill_gc_header(&mut self.graph, bb, &base, &field);
                    let header = push_spilled_object_vec_header(&mut self.graph, bb, &raw);
                    let OpKind::Call { args, .. } = &mut op.kind else {
                        unreachable!()
                    };
                    args[0] = LinkArg::Value(header);
                    free = Some(raw);
                }
            }
            let mut replacement = self.graph.block_mut(bb).operations.split_off(original_len);
            replacement.push(op);
            if let Some(ptr) = free {
                replacement.push(SpaceOperation {
                    result: None,
                    kind: OpKind::RawFree { ptr },
                });
            }
            self.graph
                .block_mut(bb)
                .operations
                .splice(index..=index, replacement);
        }
        Ok(())
    }

    /// `&vec`, `&mut vec`, `&vec[..]`, `&mut vec[..]` of a `Vec<PyObjectRef>`
    /// are the same `SomeList` value. RPython has no borrow wrapper.
    ///
    /// Shared views copy the items into one length-prefixed object array
    /// (`gcarray_from_pyobject_vec`). Mutable views keep the header address
    /// so a write, or `shadow_stack_copy_range`, updates that vec.
    pub(in crate::front::mir) fn try_lower_object_vec_whole_list_view(
        &mut self,
        mir_bb: usize,
        call: &CallPayload,
        dest_local: usize,
        target: usize,
        reg: &RegularCall,
    ) -> Result<bool, LowerError> {
        let Some(view) = object_vec_whole_list_view(reg, call.args.len(), self.llbc) else {
            return Ok(false);
        };
        let Some(first_ty) = call.args.first().and_then(operand_tyref) else {
            return Ok(false);
        };
        if !tyref_is_object_pointer_rust_vec(first_ty, self.llbc) {
            return Ok(false);
        }
        let header = self.resolve_operand(mir_bb, call.args[0].clone())?;
        let inherit = operand_local(call.args.first())
            .is_some_and(|local| self.string_byte_view_locals.contains(&local));
        self.bind_object_vec_whole_list_view(mir_bb, dest_local, header, target, view, inherit)?;
        Ok(true)
    }

    /// `RangeFrom.start` already written for `range`, or a field read of it.
    ///
    /// Construction sites key the ctor result. A copy of that result into
    /// the `index` argument misses the identity match; the FieldWrite of
    /// `start` still names the live word. A parameter RangeFrom has no
    /// write in this body, so the read is the struct field.
    pub(in crate::front::mir) fn rangefrom_start_of(&self, range: &Variable) -> Option<Variable> {
        if let Some(site) = self
            .slice_index_rangefrom_sites
            .iter()
            .find(|site| site.range_result == *range)
        {
            return Some(site.start.clone());
        }
        for op in self.graph.blocks.iter().flat_map(|block| &block.operations) {
            if let OpKind::FieldWrite {
                base, field, value, ..
            } = &op.kind
                && base == range
                && field.name == "start"
            {
                return value.as_variable().cloned();
            }
        }
        None
    }

    pub(in crate::front::mir) fn emit_rangefrom_start(
        &mut self,
        mir_bb: usize,
        range: Variable,
    ) -> Variable {
        if let Some(start) = self.rangefrom_start_of(&range) {
            return start;
        }
        let start = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        let bb_id = self.emit_bb(mir_bb);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(start.clone()),
            kind: OpKind::FieldRead {
                base: range,
                field: crate::model::FieldDescriptor::new(
                    "start",
                    Some("core::ops::range::RangeFrom".to_string()),
                ),
                ty: ValueType::Unsigned,
                pure: true,
            },
        });
        start
    }

    /// `&vec[k..]` of a `Vec<PyObjectRef>` is `l[start:]`
    /// (`ll_listslice_startonly`). The getslice rewrite declines an
    /// Int-banked Vec header (`arraylen_gc` of the header); copy into a
    /// GcArray first, then plant the existing marker. Taken before
    /// `is_pair_call`: a shared object-pointer dest is one list word, not
    /// a `{ptr, len}` pair.
    pub(in crate::front::mir) fn try_lower_object_vec_rangefrom(
        &mut self,
        mir_bb: usize,
        call: &CallPayload,
        dest_local: usize,
        target: usize,
        reg: &RegularCall,
    ) -> Result<bool, LowerError> {
        if call.args.len() != 2 || !is_vec_rangefrom_index_regular(reg, self.llbc) {
            return Ok(false);
        }
        if vec_index_regular_unchecked_leaf(reg, self.llbc) != Some("index") {
            return Ok(false);
        }
        let Some(first_ty) = call.args.first().and_then(operand_tyref) else {
            return Ok(false);
        };
        if !tyref_is_object_pointer_rust_vec(first_ty, self.llbc) {
            return Ok(false);
        }
        let Some(dest_ty) = self
            .body
            .locals
            .locals
            .get(dest_local)
            .map(|local| clone_tyref(&local.ty))
        else {
            return Ok(false);
        };
        let Some(list_root) = object_pointer_slice_list_root(&dest_ty, self.llbc)
            .or_else(|| object_pointer_slice_list_root(&call.dest.ty, self.llbc))
            .or_else(|| object_vec_item_as_list_root(first_ty, self.llbc))
        else {
            return Ok(false);
        };
        let header = self.resolve_operand(mir_bb, call.args[0].clone())?;
        let range = self.resolve_operand(mir_bb, call.args[1].clone())?;
        let start = self.emit_rangefrom_start(mir_bb, range);
        let view = self.emit_path_call(
            mir_bb,
            "pyre_object::gc_roots::gcarray_from_pyobject_vec",
            vec![header],
            ValueType::Ref(None),
        );
        let bb_id = self.emit_bb(mir_bb);
        let list = self.narrow_value_to_instance_root(
            bb_id,
            crate::model::LinkArg::Value(view),
            &list_root,
        );
        let list_var = list
            .as_variable()
            .expect("cast_instance of a Variable stays a Variable")
            .clone();
        let sliced = self.emit_object_vec_getslice_rangefrom(bb_id, list_var, start);
        self.local_var[dest_local] = Some(LocalValue::One(sliced));
        let target_bb = self.block_id[target];
        let link_args = self.edge_args(mir_bb, target)?;
        self.graph.set_goto(bb_id, target_bb, link_args);
        Ok(true)
    }

    /// `l[start:]` of the object gcarray `gcarray_from_pyobject_vec` built.
    /// The marker carries the ref / `OBJECT_REF_GCARRAY_TYPE_ID` suffix so
    /// jtransform can mint `ll_listslice_startonly` without a sibling
    /// `ArrayRead` on this new view.
    pub(in crate::front::mir) fn emit_object_vec_getslice_rangefrom(
        &mut self,
        bb_id: crate::model::BlockId,
        list_var: Variable,
        start: Variable,
    ) -> Variable {
        let sliced = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::GcRef);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(sliced.clone()),
            kind: OpKind::Call {
                target: CallTarget::FunctionPath {
                    segments: object_vec_rangefrom_marker_segments(),
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: crate::model::call_args(vec![list_var, start]),
                result_ty: ValueType::Ref(None),
            },
        });
        sliced
    }

    /// The shared object-vec whole-list arm. [`Self::try_lower_object_vec_whole_list_view`]
    /// is the only caller; Deref and RangeFull both reach it.
    pub(in crate::front::mir) fn bind_object_vec_whole_list_view(
        &mut self,
        mir_bb: usize,
        dest_local: usize,
        header: Variable,
        target: usize,
        view: ObjectVecWholeListView,
        inherit_byte_view: bool,
    ) -> Result<(), LowerError> {
        if view == ObjectVecWholeListView::Shared
            && !rust_vec_deref_feeds_only_reverse(self.body, self.llbc, dest_local)
        {
            return self.emit_object_vec_gcarray(mir_bb, dest_local, header, target);
        }
        if view == ObjectVecWholeListView::Mut {
            self.note_object_vec_header(&header);
        }
        self.alias_dest_to_arg0(dest_local, header, inherit_byte_view);
        let target_bb = self.block_id[target];
        let link_args = self.edge_args(mir_bb, target)?;
        self.graph
            .set_goto(self.emit_bb(mir_bb), target_bb, link_args);
        Ok(())
    }

    /// Shared `&vec[start:]` / `&vec[..end]` / `&vec[start..end]` of an
    /// object-pointer `Vec`. The dest is the one-word object GcArray this
    /// tree already uses for a whole-list view (`scope_w` / `args_w`);
    /// `rlist.py` `rtype_getslice` then copies via `ll_listslice_startonly`
    /// / `ll_listslice_rangeto` / `ll_listslice_startstop`, which
    /// jtransform mints once the base is that GcArray.
    ///
    /// `&mut` dests stay the aliasing `{ptr, len}` view
    /// (`objectptr_pair_view_locals` / `pair_subslice`). A non-object Vec
    /// keeps that pair path too.
    pub(in crate::front::mir) fn try_lower_object_vec_shared_subslice(
        &mut self,
        mir_bb: usize,
        call: &CallPayload,
        dest_local: usize,
        target: usize,
        reg: &RegularCall,
    ) -> Result<bool, LowerError> {
        if call.args.len() != 2 {
            return Ok(false);
        }
        let path = regular_call_name_path(reg, self.llbc).unwrap_or_default();
        let leaf = path.rsplit("::").next().unwrap_or("");
        if leaf != "index" {
            return Ok(false);
        }
        if !(path.starts_with("alloc::vec::")
            || vec_index_regular_unchecked_leaf(reg, self.llbc) == Some("index"))
        {
            return Ok(false);
        }
        let Some(first_ty) = call.args.first().and_then(operand_tyref) else {
            return Ok(false);
        };
        if !tyref_is_object_pointer_rust_vec(first_ty, self.llbc) {
            return Ok(false);
        }
        let dest_ty = &call.dest.ty;
        if ref_kind_is_mut(dest_ty, self.llbc) {
            return Ok(false);
        }
        if object_pointer_slice_list_root(dest_ty, self.llbc).is_none() {
            return Ok(false);
        }
        let range = self.resolve_operand(mir_bb, call.args[1].clone())?;
        let (marker_leaf, extra) = if let Some(site) = self
            .slice_index_rangefrom_sites
            .iter()
            .find(|site| site.range_result == range)
        {
            ("__getslice_rangefrom", vec![site.start.clone()])
        } else if let Some(site) = self
            .slice_index_rangeto_sites
            .iter()
            .find(|site| site.range_result == range)
        {
            ("__getslice_rangeto", vec![site.end.clone()])
        } else if let Some(site) = self
            .slice_index_range_sites
            .iter()
            .find(|site| site.range_result == range)
        {
            (
                "__getslice_range",
                vec![site.start.clone(), site.end.clone()],
            )
        } else {
            return Ok(false);
        };
        let header = self.resolve_operand(mir_bb, call.args[0].clone())?;
        let list = self.emit_object_vec_gcarray_value(mir_bb, dest_local, header)?;
        let mut args = vec![list.clone()];
        args.extend(extra);
        let suffix = crate::codewriter::getslice::listslice_marker_suffix(
            &ValueType::Ref(None),
            Some(OBJECT_REF_GCARRAY_TYPE_ID),
        )
        .expect("OBJECT_REF_GCARRAY_TYPE_ID sanitizes for listslice_marker_suffix");
        let segments = vec![marker_leaf.to_string(), suffix];
        let bb_id = self.emit_bb(mir_bb);
        let dest = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(dest.clone()),
            kind: OpKind::Call {
                target: CallTarget::FunctionPath {
                    segments,
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    is_closure_body: false,
                    specialization: crate::parse::GraphSpecialization::Regular,
                },
                args: crate::model::call_args(args),
                result_ty: ValueType::Ref(None),
            },
        });
        self.local_var[dest_local] = Some(LocalValue::One(dest));
        let target_bb = self.block_id[target];
        let link_args = self.edge_args(mir_bb, target)?;
        self.graph.set_goto(bb_id, target_bb, link_args);
        Ok(true)
    }

    /// `llmemory.cast_ptr_to_adr` (`llmemory.py`). The front emits this
    /// conversion before `raw_memcopy` so `ann_raw_memcopy` sees
    /// `SomeAddress` (`llmemory.py`). DualGate maps Address to Signed,
    /// same as Unsigned, so the Call result is an Unsigned word with
    /// Address concretetype.
    pub(in crate::front::mir) fn emit_cast_ptr_to_adr(
        &mut self,
        mir_bb: usize,
        ptr: Variable,
    ) -> Variable {
        let adr = self.emit_path_call(
            mir_bb,
            "rpython::rtyper::lltypesystem::llmemory::cast_ptr_to_adr",
            vec![ptr],
            ValueType::Unsigned,
        );
        adr.set_concretetype(Some(
            crate::translator::rtyper::lltypesystem::lltype::LowLevelType::Address,
        ));
        adr
    }

    /// Emit a call of the helper at `path` and return its result.
    pub(in crate::front::mir) fn emit_path_call(
        &mut self,
        mir_bb: usize,
        path: &str,
        args: Vec<Variable>,
        result_ty: ValueType,
    ) -> Variable {
        let bb_id = self.emit_bb(mir_bb);
        let result = self.alloc_legacy_result(&result_ty);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(result.clone()),
            kind: OpKind::Call {
                target: CallTarget::FunctionPath {
                    segments: path.split("::").map(str::to_string).collect(),
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: crate::model::call_args(args),
                result_ty,
            },
        });
        result
    }

    /// Class root of a one-word Copy struct item. Locals stay instances.
    fn one_word_struct_class_root(
        &self,
        item: &OneWordStructItem,
        item_ty: Option<&TyRef>,
    ) -> Option<String> {
        if let Some(ty) = item_ty
            && let Some(root) = tyref_class_root_with(ty, self.llbc, self.tombstoned_leaves)
        {
            return Some(root);
        }
        self.llbc
            .type_by_id(item.adt_id)
            .map(|td| class_identity_spelling(td.item_meta.name_path_str(), self.tombstoned_leaves))
    }

    /// Word → fresh instance after an element load (`objectmodel.instantiate`
    /// then `FieldWrite`, the `Aggregate(Adt)` constructor chain).
    pub(in crate::front::mir) fn wrap_one_word_struct_item(
        &mut self,
        mir_bb: usize,
        word_var: Variable,
        item: &OneWordStructItem,
        item_ty: &TyRef,
    ) -> Result<Variable, LowerError> {
        let owner = self
            .one_word_struct_class_root(item, Some(item_ty))
            .ok_or_else(|| {
                LowerError::Unsupported("one-word Copy struct item has no class root".to_string())
            })?;
        let (owner_path, ctor_name) = match owner.rsplit_once("::") {
            Some((path, leaf)) => (
                path.split("::").map(str::to_string).collect::<Vec<_>>(),
                leaf.to_string(),
            ),
            None => (Vec::new(), owner.clone()),
        };
        let target =
            CallTarget::synthetic_transparent_struct_ctor(owner_path.clone(), ctor_name.clone());
        let ctor = AggregateCtor {
            target,
            result_owner: owner.clone(),
            owner_id: None,
            owner_path,
            ctor_name,
            fields: vec![AggregateField {
                name: item.field_name.clone(),
                void: false,
                harvested_llptr: None,
                narrow_root: None,
                window: false,
                dyn_fat: false,
                pair_slice: false,
                fat_struct: false,
                tagged_raw_option: false,
                tagged_int_option: None,
                raw_u8: false,
                str_value: false,
                list_of_str: false,
                list_ref: false,
                raw_owned_root: None,
                owner_root: Some(owner),
                cell_address: false,
                peeled_shared_primitive: false,
                by_value_struct: None,
                rust_vec_null: None,
                declared_value_type: Some(item.word_value_type()),
                ty: item.word_value_type(),
                skip_signed_paint: false,
            }],
            raw: false,
        };
        let bb_id = self.emit_bb(mir_bb);
        emit_aggregate_ctor(&mut self.graph, bb_id, &ctor, &[word_var])
    }

    /// The field a `Vec` of one-word `Copy` structs stores per item.
    pub(in crate::front::mir) fn rust_vec_item_word_field(
        &self,
        vec_ty: &TyRef,
    ) -> Option<(FieldDescriptor, ValueType)> {
        let item = rust_vec_one_word_copy_struct_item(vec_ty, self.llbc)?;
        let owner = self.one_word_struct_class_root(&item, None);
        let word_ty = item.word_value_type();
        let field = FieldDescriptor::new(item.field_name, owner).with_base_is_deref(true);
        Some((field, word_ty))
    }

    /// Instance → field word before an element store (`FieldRead` of the
    /// unique non-ZST field).
    pub(in crate::front::mir) fn unwrap_one_word_struct_item(
        &mut self,
        mir_bb: usize,
        instance_var: Variable,
        item: &OneWordStructItem,
    ) -> Variable {
        let owner = self.one_word_struct_class_root(item, None);
        let bb_id = self.emit_bb(mir_bb);
        let result = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(result.clone()),
            kind: OpKind::FieldRead {
                base: instance_var,
                field: FieldDescriptor::new(item.field_name.clone(), owner)
                    .with_base_is_deref(true),
                ty: item.word_value_type(),
                pure: false,
            },
        });
        result
    }

    /// Re-type a word between `Signed` and `Unsigned`: `intmask` one way,
    /// `r_uint` the other, the identity on the machine word. A `Ref` to
    /// Unsigned is `lltype.cast_ptr_to_int` then `r_uint`
    /// (`rbuiltin.py` `gen_cast` of a Ptr origin to Unsigned).
    pub(in crate::front::mir) fn retype_word(
        &mut self,
        mir_bb: usize,
        value: Variable,
        from: &ValueType,
        to: &ValueType,
    ) -> Variable {
        let path = match (from, to) {
            (ValueType::Unsigned, ValueType::Int) => "rpython::rlib::rarithmetic::intmask",
            (ValueType::Int, ValueType::Unsigned) => "rpython::rlib::rarithmetic::r_uint",
            // A reference item enters a `_r` helper as `GCREF` and leaves it
            // narrowed back to the item's instance root, the `cast_opaque_ptr`
            // pair `GcArray(GCREF)` items take (`rgcref.py`).
            (ValueType::Ref(_), ValueType::Ref(None)) => {
                return self.cast_ref_word(mir_bb, value, "GCREF");
            }
            (ValueType::Ref(None), ValueType::Ref(Some(root))) => {
                let root = root.clone();
                return self.cast_ref_word(mir_bb, value, &root);
            }
            // A string item is stored in a reference-word slice as GCREF and
            // recast to StringRepr at the external list boundary
            // (`rlist.py` `AbstractBaseListRepr.recast`).
            (ValueType::Ref(None), ValueType::Str) => {
                let bb_id = self.emit_bb(mir_bb);
                let cast = self
                    .graph
                    .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                    result: Some(cast.clone()),
                    kind: crate::model::cast_instance_call_result("str", value, ValueType::Str),
                });
                return cast;
            }
            (ValueType::Ref(Some(from_root)), ValueType::Ref(Some(to_root)))
                if from_root != to_root =>
            {
                let root = to_root.clone();
                return self.cast_ref_word(mir_bb, value, &root);
            }
            (ValueType::Ref(_), ValueType::Unsigned) => {
                // Host pair pointer: `cast_ptr_to_int` then `r_uint`.
                // Not recorded in `cast_ptr_to_int_src`: that table folds
                // `p as usize as *mut T` back to a GC pointer
                // (`jtransform.py rewrite_op_cast_opaque_ptr`), and the
                // pair word is an item address (`pair_unsize_source`,
                // `emit_array_tail_item_ptr`).
                let bb_id = self.emit_bb(mir_bb);
                let (retype, result) = push_ptr_to_unsigned_cast(&mut self.graph, bb_id, value);
                self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                    result: Some(result.clone()),
                    kind: retype,
                });
                return result;
            }
            _ => return value,
        };
        let bb_id = self.emit_bb(mir_bb);
        let value = address_word(&mut self.graph, bb_id, value);
        self.emit_path_call(mir_bb, path, vec![value], to.clone())
    }

    /// `item_ty` carrying the class root of `ty` (an item, or a reference
    /// to one) when it is a reference, the root a `_r` helper's result is
    /// narrowed back to.
    pub(in crate::front::mir) fn with_item_class_root(
        &self,
        item_ty: ValueType,
        ty: &TyRef,
    ) -> ValueType {
        if tyref_raw_ptr_pointee_is_string_value(ty, self.llbc) {
            return ValueType::Str;
        }
        match item_ty {
            ValueType::Ref(None) => ValueType::Ref(
                registered_gc_ptr_class_root_with(
                    ty,
                    self.llbc,
                    self.tombstoned_leaves,
                    self.gc_struct_ids,
                    &self.raw_alloc_flavor_structs,
                )
                .or_else(|| tyref_class_root_with(ty, self.llbc, self.tombstoned_leaves)),
            ),
            other => other,
        }
    }

    /// `__cast_instance_intrinsic(value, root)` in the current block.
    pub(in crate::front::mir) fn cast_ref_word(
        &mut self,
        mir_bb: usize,
        value: Variable,
        root: &str,
    ) -> Variable {
        let bb_id = self.emit_bb(mir_bb);
        let cast = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(cast.clone()),
            kind: if crate::annotator::bookkeeper::is_gcref_type_spelling(root) {
                // Dest-GCREF (`rerased.py` `_some_erased` / `llmemory.GCREF`):
                // ByteStr `"GCREF"` + `Ref(Some("GCREF"))`.
                crate::model::cast_instance_call("GCREF", value)
            } else {
                crate::model::cast_instance_call(root, value)
            },
        });
        cast
    }

    /// The address of item 0 of the items block whose header `block` holds:
    /// `cast_ptr_to_int(block) + <items offset>`, as an Unsigned pair
    /// pointer.  `offset_path` names the block's items-offset constant.
    pub(in crate::front::mir) fn items_block_item_address(
        &mut self,
        mir_bb: usize,
        block: Variable,
        offset_path: &[&str],
    ) -> Variable {
        let offset_path: Vec<String> = offset_path.iter().map(|s| s.to_string()).collect();
        let offset_op =
            known_array_layout_const(&offset_path).expect("items block offset is known");
        self.header_displaced_address(mir_bb, block, offset_op)
    }

    /// The address of the first character of the STR `s`:
    /// `cast_ptr_to_adr(s) + offsetof(STR, 'chars')` (`rstr.py`
    /// `_get_raw_buf`), as an Unsigned pair pointer.
    pub(in crate::front::mir) fn string_chars_address(
        &mut self,
        mir_bb: usize,
        s: Variable,
    ) -> Variable {
        let offset = crate::front::from_raw_parts::str_chars_offset() as i64;
        self.header_displaced_address(mir_bb, s, OpKind::ConstInt(offset))
    }

    /// `cast_ptr_to_int(block) + offset`, as an Unsigned pair pointer.
    fn header_displaced_address(
        &mut self,
        mir_bb: usize,
        block: Variable,
        offset_op: OpKind,
    ) -> Variable {
        let bb_id = self.emit_bb(mir_bb);
        // A word with no known producer is `cast_ptr_to_int`.
        let header = if self.orig_is_integer(&block) {
            block
        } else {
            push_cast_ptr_to_int(&mut self.graph, bb_id, block)
        };
        let offset = self
            .graph
            .push_op_var(bb_id, offset_op, true)
            .expect("offset constant");
        let addr = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(addr.clone()),
            kind: OpKind::BinOp {
                op: "add".to_string(),
                lhs: header,
                rhs: offset,
                result_ty: ValueType::Int,
            },
        });
        self.retype_word(mir_bb, addr, &ValueType::Int, &ValueType::Unsigned)
    }

    /// Pair / window pointer word (`rbuiltin.py` `gen_cast`). Only a proven
    /// integer ORIG is `r_uint` alone. An `Address` is `cast_adr_to_int`
    /// then `r_uint`; a raw `Ptr` (`rffi.CCHARP`) and a word with no known
    /// producer are `cast_ptr_to_int` then `r_uint`.
    pub(in crate::front::mir) fn emit_gen_cast_ptr_to_unsigned(
        &mut self,
        mir_bb: usize,
        ptr: Variable,
    ) -> Variable {
        // ORIG is `v_value.concretetype`, not the declared pointee: a
        // `*const T` field of a GC struct is read as its Signed address word.
        let orig_is_signed = matches!(
            ptr.concretetype(),
            Some(crate::translator::rtyper::lltypesystem::lltype::LowLevelType::Signed)
        );
        if orig_is_signed || self.orig_is_integer(&ptr) {
            return self.retype_word(mir_bb, ptr, &ValueType::Int, &ValueType::Unsigned);
        }
        let bb_id = self.emit_bb(mir_bb);
        let (retype, result) = push_ptr_to_unsigned_cast(&mut self.graph, bb_id, ptr);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(result.clone()),
            kind: retype,
        });
        result
    }

    /// Whether MIR local `base` holds an `ItemsBlock` header: the result of
    /// `items_block_items_base`. Item 0 is `ITEMS_BLOCK_ITEMS_OFFSET` past it.
    fn local_is_items_block_header(&self, base: usize) -> bool {
        base_traces_to_items_block_accessor(self.body, base, self.llbc)
    }

    /// Item address for `ptr::copy_nonoverlapping`. A
    /// `typed_items_block_items_base` / `items_block_items_base` result is
    /// the array header (`l.items`); `raw_memcopy` wants `items[0]`, so
    /// add `itemoffsetof`. A pair-slice `as_ptr` is already that address.
    pub(in crate::front::mir) fn copy_nonoverlapping_item_addr(
        &mut self,
        mir_bb: usize,
        value: Variable,
        local: Option<usize>,
        ty: Option<&TyRef>,
    ) -> Option<Variable> {
        self.copy_nonoverlapping_items_block_addr(mir_bb, value.clone(), local)
            .or_else(|| {
                let ty = ty?;
                raw_ptr_one_word_item_kind(ty, self.llbc)?;
                // `<[T]>::as_ptr` of a `&[T]` pair is the pair's data word,
                // already the int-kind item address `lower_pair_call` hands
                // the slice helpers. `rbuiltin.py rtype_cast_ptr_to_int`
                // takes only a `Ptr`, so that word does not take the cast a
                // pointer word takes.
                if local.is_some_and(|base| {
                    base_traces_to_items_block_accessor_matching(
                        self.body,
                        base,
                        self.llbc,
                        regular_call_is_core_slice_as_ptr,
                    )
                }) {
                    return Some(value);
                }
                let from = self.value_type_of(ty);
                Some(self.retype_word(mir_bb, value, &from, &ValueType::Unsigned))
            })
    }

    /// `cast_ptr_to_adr` of a `copy_nonoverlapping` pointer
    /// (`rtype_copy_nonoverlapping`). An items-block header is still
    /// `itemoffsetof` to `items[0]`.
    pub(in crate::front::mir) fn copy_nonoverlapping_raw_addr(
        &mut self,
        mir_bb: usize,
        value: Variable,
        local: Option<usize>,
        ty: Option<&TyRef>,
    ) -> Option<Variable> {
        // Every operand of the helper is a signed word, the form the casts
        // below produce.
        if let Some(addr) = self.copy_nonoverlapping_items_block_addr(mir_bb, value.clone(), local)
        {
            return Some(self.retype_word(mir_bb, addr, &ValueType::Unsigned, &ValueType::Int));
        }
        let from = ty.map(|ty| self.value_type_of(ty));
        // A `*const u8` maps to a word type, but `<*const u8>::add` answers a
        // `Ptr` (`lltype.direct_ptradd`), which needs the cast.
        let is_ptr = matches!(
            value.concretetype.borrow().as_ref(),
            Some(crate::translator::rtyper::lltypesystem::lltype::LowLevelType::Ptr(_))
        );
        if !is_ptr && matches!(from, Some(ValueType::Int | ValueType::Unsigned)) {
            let from = from?;
            return Some(self.retype_word(mir_bb, value, &from, &ValueType::Int));
        }
        let bb_id = self.emit_bb(mir_bb);
        Some(push_cast_ptr_to_int(&mut self.graph, bb_id, value))
    }

    fn copy_nonoverlapping_items_block_addr(
        &mut self,
        mir_bb: usize,
        value: Variable,
        local: Option<usize>,
    ) -> Option<Variable> {
        if local.is_some_and(|base| {
            base_traces_to_typed_items_block_accessor(self.body, base, self.llbc)
        }) {
            return Some(self.items_block_item_address(
                mir_bb,
                value,
                &[
                    "majit_rlib",
                    "lltypesystem",
                    "rlist",
                    "TYPED_ITEMS_BLOCK_ITEMS_OFFSET",
                ],
            ));
        }
        if local.is_some_and(|base| self.local_is_items_block_header(base)) {
            return Some(self.items_block_item_address(
                mir_bb,
                value,
                &["pyre_object", "object_array", "ITEMS_BLOCK_ITEMS_OFFSET"],
            ));
        }
        None
    }

    /// `rgc.ll_arraycopy`: `raw_memcopy(..., sizeof(TP.OF) * length)`.
    /// `count` is an element count; the llop takes a byte count.
    pub(in crate::front::mir) fn scale_copy_count_to_nbytes(
        &mut self,
        mir_bb: usize,
        count: Variable,
        count_ty: Option<&TyRef>,
        itemsize: u64,
    ) -> Variable {
        let count_from = count_ty
            .map(|ty| self.value_type_of(ty))
            .unwrap_or(ValueType::Unsigned);
        let count = self.retype_word(mir_bb, count, &count_from, &ValueType::Int);
        if itemsize == 1 {
            return count;
        }
        let bb_id = self.emit_bb(mir_bb);
        let size = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Signed);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(size.clone()),
            kind: OpKind::ConstInt(itemsize as i64),
        });
        let nbytes = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Signed);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(nbytes.clone()),
            kind: OpKind::BinOp {
                op: "mul".to_string(),
                lhs: count,
                rhs: size,
                result_ty: ValueType::Int,
            },
        });
        nbytes
    }

    /// Residual of `llmemory.raw_memcopy`. That llop is not a jitcode
    /// op (`misc.py _raw_memcopy_opaque`); the helper is
    /// `dont_look_inside_cannot_raise`.
    pub(in crate::front::mir) fn emit_raw_memcopy(
        &mut self,
        mir_bb: usize,
        src: Variable,
        dst: Variable,
        nbytes: Variable,
    ) {
        let _ = self.emit_path_call(
            mir_bb,
            "pyre_object::lowlevel_string::jit_raw_memcopy",
            vec![src, dst, nbytes],
            ValueType::Void,
        );
    }

    /// Expand a length-prefixed object GcArray to the `(items, length)`
    /// pair a residual `(ptr, len)` helper takes (`rlist.py ll_extend` /
    /// `build_list_from_refs_jit_abi`).
    pub(in crate::front::mir) fn expand_object_gcarray_header_to_items_len(
        &mut self,
        mir_bb: usize,
        gcarray: Variable,
    ) -> (Variable, Variable) {
        let bb_id = self.block_id[mir_bb];
        let length = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(length.clone()),
            kind: OpKind::ArrayLen {
                base: gcarray.clone(),
                array_type_id: Some(OBJECT_REF_GCARRAY_TYPE_ID.to_string()),
                array: None,
                nolength: false,
                gckind: crate::model::ArrayGcKind::Gc,
            },
        });
        let items = self.items_block_item_address(
            mir_bb,
            gcarray,
            &["pyre_object", "object_array", "ITEMS_BLOCK_ITEMS_OFFSET"],
        );
        (items, length)
    }

    /// Expand a length-prefixed object GcArray argument of
    /// `Vec::extend_from_slice` to the `(items, length)` pair
    /// `ll_vec_extend_from_slice_*` takes (`rlist.py ll_extend`).
    pub(in crate::front::mir) fn expand_object_gcarray_to_items_len(
        &mut self,
        mir_bb: usize,
        args: Vec<Variable>,
    ) -> Vec<Variable> {
        let vec = args[0].clone();
        let gcarray = args[1].clone();
        let (items, length) = self.expand_object_gcarray_header_to_items_len(mir_bb, gcarray);
        vec![vec, items, length]
    }

    /// The pair's item word type for a slice helper: the helpers take and
    /// return `usize` for an int item.
    pub(in crate::front::mir) fn pair_helper_item_ty(
        kind: majit_ir::rvec::VecItemKind,
    ) -> ValueType {
        match kind {
            majit_ir::rvec::VecItemKind::Int => ValueType::Unsigned,
            majit_ir::rvec::VecItemKind::Ref => ValueType::Ref(None),
            majit_ir::rvec::VecItemKind::Float => ValueType::Float,
        }
    }

    /// One-word Copy struct item of `seq`, plus the logical item `TyRef`.
    fn seq_one_word_copy_struct_item(&self, seq: ItemSeq) -> Option<(OneWordStructItem, TyRef)> {
        match seq {
            ItemSeq::Pair(local) => {
                let ty = &self.body.locals.locals.get(local)?.ty;
                let item = pair_slice_one_word_copy_struct_item(ty, self.llbc)?;
                let item_ty = pair_slice_item_tyref(ty, self.llbc)?;
                Some((item, item_ty))
            }
            ItemSeq::RawArray(local) => {
                let ty = &self.body.locals.locals.get(local)?.ty;
                let (item_node, _) = tyref_raw_array_parts(ty, self.llbc)?;
                let item = one_word_copy_struct_item(item_node, self.llbc)?;
                Some((item, TyRef::Other(item_node.clone().into())))
            }
        }
    }

    /// The item sequence `place` denotes: `*s` over a pair slice local, or
    /// a raw-buffer array spelled `a` or `*b`.
    pub(in crate::front::mir) fn item_seq_of_place(&self, place: &Place) -> Option<ItemSeq> {
        if let Some(local) = self.pair_deref_local(place) {
            return Some(ItemSeq::Pair(local));
        }
        match &place.kind {
            PlaceKind::Local(a) => match self.raw_array[*a as usize] {
                Some(RawArrayRole::Storage { .. }) => Some(ItemSeq::RawArray(*a as usize)),
                _ => None,
            },
            PlaceKind::Projection(inner, ProjectionElem::Atom(atom)) if atom == "Deref" => {
                match inner.kind {
                    PlaceKind::Local(b) => match self.raw_array[b as usize] {
                        Some(RawArrayRole::Borrow(a)) => Some(ItemSeq::RawArray(a)),
                        _ => None,
                    },
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// The item pointer and item kind of `seq`.
    pub(in crate::front::mir) fn item_seq_ptr(
        &self,
        mir_bb: usize,
        seq: ItemSeq,
    ) -> Result<(Variable, majit_ir::rvec::VecItemKind), LowerError> {
        match seq {
            ItemSeq::Pair(local) => {
                let (ptr, _) = self.pair_local_parts(mir_bb, local)?;
                Ok((ptr, self.pair_local_kind(local).expect("pair slice local")))
            }
            ItemSeq::RawArray(storage) => {
                let Some(RawArrayRole::Storage { kind, .. }) = self.raw_array[storage] else {
                    unreachable!("raw array storage local");
                };
                let ptr = self.local_var[storage]
                    .as_ref()
                    .and_then(|value| value.one().ok())
                    .expect("a raw array buffer is bound in every block");
                Ok((ptr, kind))
            }
        }
    }

    /// The length word of `seq`.
    pub(in crate::front::mir) fn item_seq_len(
        &mut self,
        mir_bb: usize,
        seq: ItemSeq,
    ) -> Result<Variable, LowerError> {
        match seq {
            ItemSeq::Pair(local) => Ok(self.pair_local_parts(mir_bb, local)?.1),
            ItemSeq::RawArray(storage) => {
                let Some(RawArrayRole::Storage { len, .. }) = self.raw_array[storage] else {
                    unreachable!("raw array storage local");
                };
                Ok(self.emit_const_uint(mir_bb, len))
            }
        }
    }

    /// Field literals of `rvalue` when it copies a multi-field integer
    /// `NamedConst`, or a local already bound to one.
    pub(in crate::front::mir) fn take_const_struct_fields(
        &self,
        rvalue: &Rvalue,
    ) -> Option<Vec<u64>> {
        let Rvalue::Use(Operand::Copy(place) | Operand::Move(place), _) = rvalue else {
            return None;
        };
        match &place.kind {
            PlaceKind::Global { id, .. } => const_struct_field_lits(self.llbc, *id),
            PlaceKind::Local(src) => self
                .const_struct_fields
                .get(*src as usize)
                .and_then(|fields| fields.clone()),
            _ => None,
        }
    }

    /// `Const*` of one integer field of a const-struct local or global.
    /// `Ok(None)` leaves the projection to the ordinary field read.
    pub(in crate::front::mir) fn folded_const_struct_field(
        &mut self,
        mir_bb: usize,
        inner: &Place,
        elem: &ProjectionElem,
        place_ty: &TyRef,
    ) -> Result<Option<Variable>, LowerError> {
        let ProjectionElem::Tagged(tagged) = elem else {
            return Ok(None);
        };
        let Some(payload) = tagged.as_object().and_then(|map| map.get("Field")) else {
            return Ok(None);
        };
        let Some((variant, index)) = indexed_field_parts(payload) else {
            return Ok(None);
        };
        if variant.is_some() {
            return Ok(None);
        }
        let fields = match &inner.kind {
            PlaceKind::Local(local) => self
                .const_struct_fields
                .get(*local as usize)
                .and_then(|fields| fields.clone()),
            PlaceKind::Global { id, .. } => const_struct_field_lits(self.llbc, *id),
            _ => None,
        };
        let Some(fields) = fields else {
            return Ok(None);
        };
        let Some(bits) = fields.get(index).copied() else {
            return Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: const struct field {index} out of range"
            )));
        };
        let ty = self.value_type_of(place_ty);
        let kind = match ty {
            ValueType::Unsigned => OpKind::ConstUInt(bits),
            ValueType::Int => {
                let Some(value) = i64::try_from(bits).ok() else {
                    return Ok(None);
                };
                OpKind::ConstInt(value)
            }
            ValueType::Bool => OpKind::ConstBool(bits != 0),
            _ => return Ok(None),
        };
        let bb_id = self.emit_bb(mir_bb);
        let var = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(var.clone()),
            kind,
        });
        Ok(Some(var))
    }

    /// A `ConstUInt(value)` in `mir_bb`.
    pub(in crate::front::mir) fn emit_const_uint(&mut self, mir_bb: usize, value: u64) -> Variable {
        let bb_id = self.emit_bb(mir_bb);
        let var = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(var.clone()),
            kind: OpKind::ConstUInt(value),
        });
        var
    }

    /// Unsigned `lhs op rhs` in `mir_bb`.
    pub(in crate::front::mir) fn emit_uint_binop(
        &mut self,
        mir_bb: usize,
        op: &str,
        lhs: Variable,
        rhs: Variable,
    ) -> Variable {
        let bb_id = self.emit_bb(mir_bb);
        let res = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(res.clone()),
            kind: OpKind::BinOp {
                op: op.to_string(),
                lhs,
                rhs,
                result_ty: ValueType::Unsigned,
            },
        });
        res
    }

    /// `cond ? then_word : else_word` for a 0/1 unsigned `cond`, as
    /// `cond * then + (1 - cond) * else`.
    pub(in crate::front::mir) fn emit_uint_select(
        &mut self,
        mir_bb: usize,
        cond: Variable,
        then_word: Variable,
        else_word: Variable,
    ) -> Variable {
        let one = self.emit_const_uint(mir_bb, 1);
        let not_cond = self.emit_uint_binop(mir_bb, "sub", one, cond.clone());
        let then_part = self.emit_uint_binop(mir_bb, "mul", cond, then_word);
        let else_part = self.emit_uint_binop(mir_bb, "mul", not_cond, else_word);
        self.emit_uint_binop(mir_bb, "add", then_part, else_part)
    }

    /// The index an `Index` projection over `seq` selects: `offset`, or
    /// `len - offset` when it counts from the end.
    pub(in crate::front::mir) fn item_seq_index(
        &mut self,
        mir_bb: usize,
        seq: ItemSeq,
        index_payload: &serde_json::Value,
    ) -> Result<Variable, LowerError> {
        let offset = self.index_offset_var(mir_bb, index_payload)?;
        if index_payload
            .get("from_end")
            .and_then(serde_json::Value::as_bool)
            != Some(true)
        {
            return Ok(offset);
        }
        let len = self.item_seq_len(mir_bb, seq)?;
        Ok(self.emit_index_from_end(mir_bb, len, offset))
    }

    /// `len - offset`, the index a `from_end` projection names.
    pub(in crate::front::mir) fn emit_index_from_end(
        &mut self,
        mir_bb: usize,
        len: Variable,
        offset: Variable,
    ) -> Variable {
        let bb_id = self.emit_bb(mir_bb);
        let index = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(index.clone()),
            kind: OpKind::BinOp {
                op: "sub".to_string(),
                lhs: len,
                rhs: offset,
                result_ty: ValueType::Unsigned,
            },
        });
        index
    }

    /// Graph block that currently receives operations for `mir_bb`.
    pub(in crate::front::mir) fn emit_bb(&self, mir_bb: usize) -> BlockId {
        self.emit_block[mir_bb]
    }

    /// Copy variable-keyed provenance onto the in-bounds tail's fresh
    /// inputargs. Locals are remapped separately through [`LocalValue::remap_words`].
    pub(in crate::front::mir) fn remap_forwarded_provenance(
        &mut self,
        remap: &std::collections::HashMap<u64, Variable>,
    ) {
        if remap.is_empty() {
            return;
        }
        let rewrite = |var: &Variable| remap.get(&var.id()).cloned().unwrap_or_else(|| var.clone());
        let ptr_src = std::mem::take(&mut self.cast_ptr_to_int_src);
        self.cast_ptr_to_int_src = ptr_src
            .into_iter()
            .map(|(k, v)| (rewrite(&k), rewrite(&v)))
            .collect();
        let raw_src = std::mem::take(&mut self.raw_address_uint_src);
        self.raw_address_uint_src = raw_src
            .into_iter()
            .map(|(k, v)| (rewrite(&k), rewrite(&v)))
            .collect();
        let pointer_word = std::mem::take(&mut self.pointer_word_vars);
        self.pointer_word_vars = pointer_word.into_iter().map(|v| rewrite(&v)).collect();
        let guard_word = std::mem::take(&mut self.guard_word_vars);
        self.guard_word_vars = guard_word.into_iter().map(|v| rewrite(&v)).collect();
        let pointer_arrays = std::mem::take(&mut self.pointer_word_arrays);
        self.pointer_word_arrays = pointer_arrays.into_iter().map(|v| rewrite(&v)).collect();
        let unsize = std::mem::take(&mut self.unsize_vtable_impl);
        self.unsize_vtable_impl = unsize
            .into_iter()
            .map(|(id, impl_id)| (remap.get(&id).map(Variable::id).unwrap_or(id), impl_id))
            .collect();
        let niche = std::mem::take(&mut self.niche_disc_vars);
        self.niche_disc_vars = niche
            .into_iter()
            .map(|id| remap.get(&id).map(Variable::id).unwrap_or(id))
            .collect();
        let discs = std::mem::take(&mut self.exception_disc_vars);
        let mut kept = std::collections::HashMap::new();
        for (id, info) in discs {
            if let Some(copy) = remap.get(&id) {
                kept.insert(copy.id(), info.clone());
            }
            kept.insert(id, info);
        }
        self.exception_disc_vars = kept;
        for (_, var) in &mut self.numeric_array_view_locals {
            if let Some(copy) = remap.get(&var.id()) {
                *var = copy.clone();
            }
        }
        for (owner, ptr, len) in &mut self.native_vec_windows {
            if let Some(copy) = remap.get(&owner.id()) {
                *owner = copy.clone();
            }
            if let Some(copy) = remap.get(&ptr.id()) {
                *ptr = copy.clone();
            }
            if let Some(copy) = remap.get(&len.id()) {
                *len = copy.clone();
            }
        }
        for (_, ptr, len) in &mut self.native_vec_window_locals {
            if let Some(copy) = remap.get(&ptr.id()) {
                *ptr = copy.clone();
            }
            if let Some(copy) = remap.get(&len.id()) {
                *len = copy.clone();
            }
        }
        for site in &mut self.range_iter_new_sites {
            if let Some(copy) = remap.get(&site.result_var.id()) {
                site.result_var = copy.clone();
            }
        }
        for (var, _) in &mut self.next_call_results {
            if let Some(copy) = remap.get(&var.id()) {
                *var = copy.clone();
            }
        }
        for (orig, copy) in remap {
            self.input_copied_from.insert(copy.id(), *orig);
            if self.object_vec_headers.contains(orig) {
                self.object_vec_headers.insert(copy.id());
            }
            if self.guard_word_vars.iter().any(|known| known.id() == *orig) {
                self.guard_word_vars.insert(copy.clone());
            }
            for site in &mut self.range_iter_new_sites {
                site.note_alias_id(*orig, copy);
            }
        }
    }

    /// Split the current block on `cond`. The true arm is in bounds and
    /// becomes the emit cursor for `mir_bb`; the false arm calls
    /// `ll_slice_bounds_panic`. Incoming edges still target [`Self::block_id`].
    /// Locals defined in the head, and every `carry` word, are forwarded
    /// onto the true arm. Returns `carry` as those forwarded copies.
    pub(in crate::front::mir) fn fork_in_bounds(
        &mut self,
        mir_bb: usize,
        cond: Variable,
        carry: &[Variable],
    ) -> Result<Vec<Variable>, LowerError> {
        let head = self.emit_bb(mir_bb);
        for word in carry {
            if !self.graph.variable_defined_in_block(head, word) {
                return Err(LowerError::Unsupported(format!(
                    "bb{mir_bb}: slice bounds guard carries a word defined outside the block"
                )));
            }
        }
        let forwarded = self.forwarded_head_words(head, carry);
        let copies: Vec<Variable> = forwarded.iter().map(Variable::copy).collect();
        let tail = self.graph.create_block();
        for copy in &copies {
            self.graph.push_inputarg_var(tail, copy.clone());
        }
        let remap: std::collections::HashMap<u64, Variable> = forwarded
            .iter()
            .zip(copies.iter())
            .map(|(orig, copy)| (orig.id(), copy.clone()))
            .collect();
        for value in self.local_var.iter_mut().flatten() {
            value.remap_words(&remap);
        }
        self.remap_forwarded_provenance(&remap);
        let fail = self.graph.create_block();
        let panic = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(fail).operations.push(SpaceOperation {
            result: Some(panic),
            kind: OpKind::Call {
                target: CallTarget::FunctionPath {
                    segments: majit_ir::rvec::SLICE_BOUNDS_PANIC
                        .split("::")
                        .map(str::to_string)
                        .collect(),
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: crate::model::call_args(vec![]),
                result_ty: ValueType::Void,
            },
        });
        self.graph.set_raise_implicit(fail, "IndexError");
        self.graph
            .set_branch(head, cond, tail, forwarded, fail, Vec::new());
        self.emit_block.set(mir_bb, tail);
        Ok(carry
            .iter()
            .map(|word| {
                remap
                    .get(&word.id())
                    .cloned()
                    .expect("carried word was forwarded")
            })
            .collect())
    }

    /// Words defined in `head` that a mid-statement fork must forward,
    /// plus `carry`. Same collection [`Self::fork_in_bounds`] uses.
    fn forwarded_head_words(&self, head: BlockId, carry: &[Variable]) -> Vec<Variable> {
        let mut forwarded: Vec<Variable> = Vec::new();
        let mut seen: std::collections::HashSet<u64> = std::collections::HashSet::new();
        for slot in &self.local_var {
            let Some(value) = slot else {
                continue;
            };
            for word in value.words() {
                if self.graph.variable_defined_in_block(head, &word) && seen.insert(word.id()) {
                    forwarded.push(word);
                }
            }
        }
        for word in carry {
            if seen.insert(word.id()) {
                forwarded.push(word.clone());
            }
        }
        forwarded
    }

    /// Select a GC pointer with the same runtime `cond` as `emit_uint_select`.
    /// A GC ref cannot go through that arithmetic select; RPython's
    /// `x if cond else y` is `set_branch` plus a join phi
    /// (`rbuiltin.rtype_keepalive_until_here`,
    /// `rffi.get_raw_address_of_string`). Locals defined in the head, and
    /// every `carry` word, are forwarded like [`Self::fork_in_bounds`].
    /// Incoming edges still target [`Self::block_id`].
    pub(in crate::front::mir) fn select_gc_join(
        &mut self,
        mir_bb: usize,
        cond: Variable,
        then_gc: Variable,
        else_gc: Variable,
        carry: &[Variable],
    ) -> Result<(Variable, Vec<Variable>), LowerError> {
        let head = self.emit_bb(mir_bb);
        for word in carry
            .iter()
            .chain(std::iter::once(&then_gc))
            .chain(std::iter::once(&else_gc))
        {
            if !self.graph.variable_defined_in_block(head, word) {
                return Err(LowerError::Unsupported(format!(
                    "bb{mir_bb}: GC select carries a word defined outside the block"
                )));
            }
        }
        let forwarded = self.forwarded_head_words(head, carry);
        let copies: Vec<Variable> = forwarded.iter().map(Variable::copy).collect();
        let owner_phi = then_gc.copy();
        let join = self.graph.create_block();
        for copy in &copies {
            self.graph.push_inputarg_var(join, copy.clone());
        }
        self.graph.push_inputarg_var(join, owner_phi.clone());
        let remap: std::collections::HashMap<u64, Variable> = forwarded
            .iter()
            .zip(copies.iter())
            .map(|(orig, copy)| (orig.id(), copy.clone()))
            .collect();
        for value in self.local_var.iter_mut().flatten() {
            value.remap_words(&remap);
        }
        self.remap_forwarded_provenance(&remap);
        let mut true_args = forwarded.clone();
        true_args.push(then_gc);
        let mut false_args = forwarded;
        false_args.push(else_gc);
        self.graph
            .set_branch(head, cond, join, true_args, join, false_args);
        self.emit_block.set(mir_bb, join);
        Ok((
            owner_phi,
            carry
                .iter()
                .map(|word| {
                    remap
                        .get(&word.id())
                        .cloned()
                        .expect("carried word was forwarded")
                })
                .collect(),
        ))
    }

    /// `index < len`, then the in-bounds copies of `ptr` and `index`.
    pub(in crate::front::mir) fn guard_item_index(
        &mut self,
        mir_bb: usize,
        len: Variable,
        ptr: Variable,
        index: Variable,
    ) -> Result<(Variable, Variable), LowerError> {
        let in_bounds = self.emit_uint_binop(mir_bb, "lt", index.clone(), len);
        let carried = self.fork_in_bounds(mir_bb, in_bounds, &[ptr, index])?;
        Ok((carried[0].clone(), carried[1].clone()))
    }

    /// Fat-box FieldRead `var` is a data/len word of, peeling lltype
    /// pointer casts. `None` when `var` is not that box or a part of one.
    pub(in crate::front::mir) fn fat_box_origin_of(&self, var: &Variable) -> Option<Variable> {
        let var = self
            .cast_ptr_to_int_src
            .get(var)
            .cloned()
            .unwrap_or_else(|| var.clone());
        resolve_fat_box_origin(&self.graph, &self.fat_box_vars, &var)
    }

    /// `from_raw_parts(p, n)` of a fat box's own FatData and FatLen is
    /// that box. A subslice (different `n`) stays `None`.
    pub(in crate::front::mir) fn fat_box_whole_slice_from_raw_parts(
        &self,
        ptr: &Variable,
        len: &Variable,
    ) -> Option<Variable> {
        let origin = self.fat_box_origin_of(ptr)?;
        fat_len_is_of_box(&self.graph, &self.fat_box_vars, &origin, len).then_some(origin)
    }

    /// `seq[i]`: `ll_slice_getitem_fast` after `index < len`.
    pub(in crate::front::mir) fn pair_getitem(
        &mut self,
        mir_bb: usize,
        seq: ItemSeq,
        index_payload: &serde_json::Value,
        item_ty: &ValueType,
    ) -> Result<Variable, LowerError> {
        let (ptr, kind) = self.item_seq_ptr(mir_bb, seq)?;
        let index = self.item_seq_index(mir_bb, seq, index_payload)?;
        let len = self.item_seq_len(mir_bb, seq)?;
        let (ptr, index) = self.guard_item_index(mir_bb, len, ptr, index)?;
        if let ItemSeq::Pair(local) = seq
            && self.local_is_repeat_view(local)
        {
            let index = self.repeat_backing_index(mir_bb, local, index);
            return Ok(self.emit_repeat_array_read(mir_bb, ptr, index, item_ty));
        }
        let helper_ty = Self::pair_helper_item_ty(kind);
        let item = self.emit_path_call(
            mir_bb,
            majit_ir::rvec::slice_helper_path(majit_ir::rvec::SliceOp::GetItem, kind),
            vec![ptr, index],
            helper_ty.clone(),
        );
        if let Some((one_word, item_tyref)) = self.seq_one_word_copy_struct_item(seq) {
            return self.wrap_one_word_struct_item(mir_bb, item, &one_word, &item_tyref);
        }
        Ok(self.retype_word(mir_bb, item, &helper_ty, item_ty))
    }

    /// The `Some` payload of a pair-slice `next`, typed as the index it
    /// holds (`rrange.py` `ll_rangenext_*` returns a Signed). A one-word
    /// struct item would otherwise cast that index to the item's class.
    fn pair_iter_index_place(&self, payload: &Place) -> Place {
        let mut place = payload.clone();
        let is_one_word_struct = ref_pointee_ty(&payload.ty, self.llbc)
            .is_some_and(|item| tyref_one_word_copy_struct_item(&item, self.llbc).is_some());
        if !is_one_word_struct {
            return place;
        }
        let PlaceKind::Projection(option, _) = &mut place.kind else {
            return place;
        };
        let Some(mut node) = tyref_node(&option.ty, self.llbc)
            .and_then(|node| strip_ty_indirections(node, self.llbc))
            .cloned()
        else {
            return place;
        };
        let index = serde_json::json!({"Scalar": {"Integer": {"Signed": "Isize"}}});
        let Some(item) = node.pointer_mut("/Adt/generics/types/0") else {
            return place;
        };
        *item = index.clone();
        option.ty = TyRef::Other(node.into());
        place.ty = TyRef::Other(index.into());
        place
    }

    /// The item `next` over pair-slice iterator `iter` yielded into `opt`:
    /// `ll_slice_getitem_fast(ptr, index)`.
    pub(in crate::front::mir) fn pair_iter_item(
        &mut self,
        mir_bb: usize,
        payload: &Place,
        opt: usize,
        payload_ty: &TyRef,
    ) -> Result<Variable, LowerError> {
        let iter = self
            .slice_next_iter
            .get(opt)
            .copied()
            .flatten()
            .ok_or_else(|| {
                LowerError::Unsupported(format!(
                    "bb{mir_bb}: slice iterator step local {opt} has no iterator"
                ))
            })?;
        let ptr = match self.local_var.get(iter).and_then(|slot| slot.as_ref()) {
            Some(LocalValue::SliceIter { items, .. }) => items.clone(),
            Some(value) => {
                value
                    .pair()
                    .map_err(|_| {
                        LowerError::Unsupported(format!(
                            "bb{mir_bb}: slice iterator local {iter} has no item pointer"
                        ))
                    })?
                    .1
            }
            None => {
                return Err(LowerError::Unsupported(format!(
                    "bb{mir_bb}: slice iterator local {iter} has no item pointer"
                )));
            }
        };
        let kind = self.pair_local_kind(iter).ok_or_else(|| {
            LowerError::Unsupported(format!(
                "bb{mir_bb}: slice iterator payload is not Option<&T>"
            ))
        })?;
        // The payload read itself is the index: the `Some` payload the range
        // iterator's `next` yields. Hide the step so this field read is the
        // option word, not another item load.
        let saved = self.local_var[opt].clone();
        if let Some(LocalValue::SliceIter { index: cursor, .. }) = &saved {
            self.local_var[opt] = Some(LocalValue::One(cursor.clone()));
        }
        let saved_iter = self.slice_next_iter[opt];
        self.slice_next_iter[opt] = None;
        let index = self.resolve_place(mir_bb, self.pair_iter_index_place(payload));
        self.slice_next_iter[opt] = saved_iter;
        self.local_var[opt] = saved;
        let index = index?;
        let index = self.retype_word(mir_bb, index, &ValueType::Int, &ValueType::Unsigned);
        let iter_ty = self.body.locals.locals.get(iter).map(|loc| &loc.ty);
        // Shared `Iter<[u8; N]>` yields the element's address in the byte
        // buffer: `from_le_bytes` ArrayReads that pointer. `Iter<u8>`
        // yields the loaded byte, as word-item `Iter` does below: a shared
        // `&u8` is the value word and its `Deref` reads nothing.
        if let Some(n) = iter_ty.and_then(|ty| tyref_u8_array_iter_n(ty, self.llbc)) {
            let size = self.emit_const_uint(mir_bb, n);
            let offset = self.emit_uint_binop(mir_bb, "mul", index, size);
            return Ok(self.window_ptr_add(mir_bb, ptr, offset));
        }
        if iter_ty.is_some_and(|ty| tyref_is_u8_slice_iter(ty, self.llbc)) {
            return Ok(if ref_kind_is_mut(payload_ty, self.llbc) {
                self.window_ptr_add(mir_bb, ptr, index)
            } else {
                self.emit_window_raw_load(mir_bb, ptr, index)
            });
        }
        // `IterMut` yields `&mut T`: the item's address in the slice buffer,
        // so a later `*slot = v` writes through `ptr`. Shared `Iter` yields
        // the loaded item, the list-iteration value. A Repeat object array
        // yields an interior pointer (`InteriorPtrRepr`).
        if ref_kind_is_mut(payload_ty, self.llbc) {
            if self.local_is_repeat_view(iter) {
                stamp_gcref_gcarray(&ptr);
                let index = self.repeat_backing_index(mir_bb, iter, index);
                let bb_id = self.emit_bb(mir_bb);
                return Ok(self.emit_item_interior(bb_id, ptr, index, payload_ty));
            }
            let (size, _) = kind.size_align(crate::layout::target_word_size());
            let size = self.emit_const_uint(mir_bb, size as u64);
            let offset = self.emit_uint_binop(mir_bb, "mul", index, size);
            return Ok(self.emit_uint_binop(mir_bb, "add", ptr, offset));
        }
        let item_ty = tyref_ref_pointee_value_type(
            payload_ty,
            self.llbc,
            self.tombstoned_leaves,
            self.gc_struct_ids,
            &self.raw_alloc_flavor_structs,
            self.struct_fields,
        )
        .ok_or_else(|| {
            LowerError::Unsupported(format!(
                "bb{mir_bb}: slice iterator payload is not a reference"
            ))
        })?;
        let item_ty = self.with_item_class_root(item_ty, payload_ty);
        if self.local_is_repeat_view(iter) {
            let index = self.repeat_backing_index(mir_bb, iter, index);
            return Ok(self.emit_repeat_array_read(mir_bb, ptr, index, &item_ty));
        }
        let helper_ty = Self::pair_helper_item_ty(kind);
        let item = self.emit_path_call(
            mir_bb,
            majit_ir::rvec::slice_helper_path(majit_ir::rvec::SliceOp::GetItem, kind),
            vec![ptr, index],
            helper_ty.clone(),
        );
        if let Some(pointee) = ref_pointee_ty(payload_ty, self.llbc)
            && let Some(one_word) = tyref_one_word_copy_struct_item(&pointee, self.llbc)
        {
            return self.wrap_one_word_struct_item(mir_bb, item, &one_word, &pointee);
        }
        Ok(self.retype_word(mir_bb, item, &helper_ty, &item_ty))
    }

    /// `seq[i] = value`: `ll_slice_setitem_fast`.
    pub(in crate::front::mir) fn pair_setitem(
        &mut self,
        mir_bb: usize,
        seq: ItemSeq,
        index_payload: &serde_json::Value,
        value: Variable,
        value_ty: &ValueType,
    ) -> Result<(), LowerError> {
        let (ptr, kind) = self.item_seq_ptr(mir_bb, seq)?;
        let index = self.item_seq_index(mir_bb, seq, index_payload)?;
        if let ItemSeq::Pair(local) = seq
            && self.local_is_repeat_view(local)
        {
            let index = self.repeat_backing_index(mir_bb, local, index);
            self.emit_repeat_array_write(mir_bb, ptr, index, value, value_ty);
            return Ok(());
        }
        if let Some((one_word, _)) = self.seq_one_word_copy_struct_item(seq) {
            let store_ty = one_word.word_value_type();
            let value = self.unwrap_one_word_struct_item(mir_bb, value, &one_word);
            self.emit_slice_setitem(mir_bb, ptr, index, kind, value, &store_ty);
        } else {
            self.emit_slice_setitem(mir_bb, ptr, index, kind, value, value_ty);
        }
        Ok(())
    }

    /// `ll_slice_setitem_fast(ptr, index, value)`.
    pub(in crate::front::mir) fn emit_slice_setitem(
        &mut self,
        mir_bb: usize,
        ptr: Variable,
        index: Variable,
        kind: majit_ir::rvec::VecItemKind,
        value: Variable,
        value_ty: &ValueType,
    ) {
        let helper_ty = Self::pair_helper_item_ty(kind);
        let value = self.retype_word(mir_bb, value, value_ty, &helper_ty);
        self.emit_path_call(
            mir_bb,
            majit_ir::rvec::slice_helper_path(majit_ir::rvec::SliceOp::SetItem, kind),
            vec![ptr, index, value],
            ValueType::Void,
        );
    }

    /// `a = [x, y, ..]` / `a = [x; N]` into raw-buffer array `a`: item stores
    /// into its buffer.
    pub(in crate::front::mir) fn lower_raw_array_assign(
        &mut self,
        mir_bb: usize,
        storage: usize,
        rvalue: Rvalue,
    ) -> Result<(), LowerError> {
        let Some(RawArrayRole::Storage { kind, len }) = self.raw_array[storage] else {
            unreachable!("raw array storage local");
        };
        let item_ty = tyref_raw_array_parts(&self.body.locals.locals[storage].ty, self.llbc)
            .map(|(item, _)| self.value_type_of(&TyRef::Other(item.clone().into())))
            .expect("raw array local has an array type");
        let ptr = self.local_var[storage]
            .as_ref()
            .and_then(|value| value.one().ok())
            .expect("a raw array buffer is bound in every block");
        let one_word = self.seq_one_word_copy_struct_item(ItemSeq::RawArray(storage));
        match rvalue {
            Rvalue::Aggregate(_, ops) => {
                let values = ops
                    .into_iter()
                    .map(|op| self.resolve_operand(mir_bb, op))
                    .collect::<Result<Vec<_>, _>>()?;
                for (at, value) in values.into_iter().enumerate() {
                    let index = self.emit_const_uint(mir_bb, at as u64);
                    if let Some((ref one_word, _)) = one_word {
                        let store_ty = one_word.word_value_type();
                        let value = self.unwrap_one_word_struct_item(mir_bb, value, one_word);
                        self.emit_slice_setitem(mir_bb, ptr.clone(), index, kind, value, &store_ty);
                    } else {
                        self.emit_slice_setitem(mir_bb, ptr.clone(), index, kind, value, &item_ty);
                    }
                }
            }
            Rvalue::Repeat { operand: op, .. } => {
                let value = self.resolve_operand(mir_bb, op)?;
                let helper_ty = Self::pair_helper_item_ty(kind);
                let value = if let Some((ref one_word, _)) = one_word {
                    self.unwrap_one_word_struct_item(mir_bb, value, one_word)
                } else {
                    self.retype_word(mir_bb, value, &item_ty, &helper_ty)
                };
                let length = self.emit_const_uint(mir_bb, len);
                self.emit_path_call(
                    mir_bb,
                    majit_ir::rvec::slice_helper_path(majit_ir::rvec::SliceOp::BufferFill, kind),
                    vec![ptr, length, value],
                    ValueType::Void,
                );
            }
            other => {
                return Err(LowerError::Unsupported(format!(
                    "bb{mir_bb}: raw array local {storage} from {}",
                    rvalue_variant_name(&other)
                )));
            }
        }
        Ok(())
    }

    /// Bind `dest` to a constant pair slice: the length alone, in place of
    /// the `{ptr, len}` pair.
    fn bind_const_slice_len(&mut self, dest: usize, len: Variable) {
        self.local_var[dest] = Some(LocalValue::One(len.clone()));
        if let Some(len_slot) = self.len_shadow[dest] {
            self.local_var[len_slot] = Some(LocalValue::One(len));
        }
        self.positional_aggregate_locals.remove(&dest);
        self.string_byte_view_locals.retain(|&l| l != dest);
        self.list_view_locals.retain(|&l| l != dest);
    }

    /// `dest = rvalue` into pair slice local `dest`. A copy or reborrow of
    /// another pair takes both words. An `Unsize` of `&[T; N]` binds the
    /// array address and `N`.
    pub(in crate::front::mir) fn lower_pair_assign(
        &mut self,
        mir_bb: usize,
        dest: usize,
        rvalue: Rvalue,
    ) -> Result<(), LowerError> {
        let dest_ty = clone_tyref(&self.body.locals.locals[dest].ty);
        // `Option<&[T]>` is the pair of its payload, with a null data word
        // for `None` (`rnone.py` `pairtype(NoneRepr, Repr)`
        // `convert_from_to`: `inputconst(r_to, None)`). `Some(w)` is `w`.
        if let Rvalue::Aggregate(kind, operands) = &rvalue
            && crate::front::result_exc::tyref_option_payload(&dest_ty, self.llbc).is_some()
        {
            match (adt_aggregate_variant_index(kind), operands.as_slice()) {
                (Some(1), [payload]) => {
                    let payload = payload.clone();
                    return self.lower_pair_assign(
                        mir_bb,
                        dest,
                        Rvalue::Use(payload, serde_json::json!("No").into()),
                    );
                }
                (Some(0), []) => {
                    let len = self.emit_const_uint(mir_bb, 0);
                    let ptr = if tyref_is_u8_window(&dest_ty, self.llbc) {
                        let bb_id = self.emit_bb(mir_bb);
                        emit_ccharp_nullptr(&mut self.graph, bb_id)
                    } else {
                        len.clone()
                    };
                    self.bind_pair_local(mir_bb, dest, ptr, len, None, None);
                    return Ok(());
                }
                _ => {}
            }
        }
        // A constant pair slice has no prebuilt storage
        // (`rlist.py` `convert_const`). Bind the length only;
        // `len` / `is_empty` read it from this `One`. Item-reading
        // consumers stay `Unsupported` (`pair_place_parts`).
        if let Rvalue::Use(Operand::Const(value), _) = &rvalue
            && self.pair_slice_kind(&dest_ty).is_some()
        {
            // A local another write gives a `{ptr, len}` pair is a pair at
            // the merge (`length_only_locals`); the constant has no data
            // word for it.
            if self.length_only[dest]
                && let Some(items) = self.resolved_trait_const_slice_items(value)
            {
                let len = self.emit_const_uint(mir_bb, items.len() as u64);
                self.bind_const_slice_len(dest, len);
                return Ok(());
            }
            return Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: pair slice constant"
            )));
        }
        // A copy or `&*s` reborrow of that constant is the same constant.
        if self.length_only[dest]
            && let Some(src) = pair_slice_alias_source(&rvalue)
            && let Some(LocalValue::One(len) | LocalValue::Impossible(len)) =
                self.local_var.get(src).and_then(|slot| slot.clone())
        {
            self.bind_const_slice_len(dest, len);
            return Ok(());
        }
        // A copy of an enumerate adapter or Repeat `IterMut` carries the
        // slice iterator's index and item pointer (`ListIteratorRepr`).
        // `pair()` would publish those as a `(ptr, len)` window and the
        // later store would miss the buffer.
        if (tyref_is_object_enumerate_value(&dest_ty, self.llbc)
            || self.pair_iter_kind(&dest_ty).is_some()
            || tyref_u8_array_iter_n(&dest_ty, self.llbc).is_some()
            || tyref_is_u8_slice_iter(&dest_ty, self.llbc)
            || tyref_is_byte_window_enumerate(&dest_ty, self.llbc))
            && let Rvalue::Use(Operand::Copy(place) | Operand::Move(place), _) = &rvalue
            && let PlaceKind::Local(src) = place.kind
            && let Some(LocalValue::SliceIter { index, items }) = self
                .local_var
                .get(src as usize)
                .and_then(|slot| slot.clone())
        {
            if self.len_shadow.get(dest).copied().flatten().is_some() {
                self.bind_slice_iter(dest, index, items, self.pair_start_of_local(src as usize));
            } else {
                self.local_var[dest] = Some(LocalValue::SliceIter { index, items });
            }
            return Ok(());
        }
        if matches!(
            self.classify_whole_owner_assign(dest, &rvalue),
            Some(WholeOwnerClass::Set)
        ) && let Some(src) = self.mut_u8_full_rebind_source(&rvalue)
            && self.is_one_word_mut_u8_param(src)
        {
            let header = match self.local_var.get(src).and_then(|slot| slot.as_ref()) {
                Some(LocalValue::One(header) | LocalValue::Impossible(header)) => header.clone(),
                _ => {
                    return Err(LowerError::Unsupported(format!(
                        "bb{mir_bb}: &mut [u8] param {src} is not one word"
                    )));
                }
            };
            return self.convert_one_word_owner_to_window_dest(
                mir_bb,
                dest,
                header,
                Some(&self.body.locals.locals[src].ty),
            );
        }
        if self.rvalue_is_str_view_source(&rvalue) && tyref_is_u8_window(&dest_ty, self.llbc) {
            // Dest has a length shadow: it is a window. Convert on this
            // write (`rffi.get_nonmovingbuffer` / `ll_chars`), not at the
            // STR-view definition.
            let header = match &rvalue {
                Rvalue::Use(op, _) | Rvalue::Cast(_, op, _) => {
                    self.resolve_operand(mir_bb, op.clone())?
                }
                Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. } => {
                    self.resolve_place(mir_bb, place.clone())?
                }
                _ => {
                    return Err(LowerError::Unsupported(format!(
                        "bb{mir_bb}: STR view local {dest} from {}",
                        rvalue_variant_name(&rvalue)
                    )));
                }
            };
            let (ptr, len, owner) = self.emit_str_to_window(mir_bb, header);
            let ptr = self.ensure_window_ccharp(mir_bb, ptr);
            self.bind_pair_local(mir_bb, dest, ptr, len, Some(owner), None);
            return Ok(());
        }
        // A reference to a pair slice aliases the pair it borrows.
        // Host `&[u8]` is a pair (`pair_slice_kind`); a ref-to-pair is not.
        // Origin `Vec<u8>` dests are fat slices whose stored ty may miss
        // `pair_slice_kind`; a length slot is the pair this frame holds.
        let dest_is_pair_ref = self.pair_slice_kind(&dest_ty).is_none()
            && self.pair_iter_kind(&dest_ty).is_none()
            && !tyref_is_fat_slice(&dest_ty, self.llbc);
        let dest_is_leftover_f1 = tyref_is_leftover_f1_slice_value(&dest_ty, self.llbc)
            || tyref_option_payload_is_leftover_f1(&dest_ty, self.llbc)
            || tyref_result_ok_is_leftover_f1(&dest_ty, self.llbc, self.static_addrs.error_carrier)
            || tyref_is_leftover_f1_fat_box(&dest_ty, self.llbc);
        let source = match &rvalue {
            Rvalue::Use(op, _) => match self.pair_value_operand(mir_bb, op)? {
                Some(pair) => Some(pair),
                None => self
                    .pair_operand(mir_bb, op)?
                    .map(|(ptr, len, _)| (ptr, len)),
            },
            Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. } if dest_is_pair_ref => {
                self.pair_place_parts(mir_bb, place)?
            }
            // `&*s` reborrows the pair / window `s` holds. Origin dests have a
            // length slot even when Charon's stored ty misses Slice.
            Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. } => match &place.kind {
                PlaceKind::Projection(inner, ProjectionElem::Atom(atom))
                    if atom == "Deref"
                        && (self.pair_slice_kind(&inner.ty).is_some()
                            || tyref_is_u8_window(&inner.ty, self.llbc)
                            || tyref_is_mut_u8_slice(&inner.ty, self.llbc)
                            || tyref_is_f1_shared_fat_slice(&inner.ty, self.llbc)
                            || tyref_is_leftover_f1_slice_value(&inner.ty, self.llbc)
                            || tyref_is_f1_two_word_field(&inner.ty, self.llbc)
                            || self.place_holds_pair(inner)) =>
                {
                    self.pair_place_parts(mir_bb, inner)?
                }
                _ => self.pair_place_parts(mir_bb, place)?,
            },
            Rvalue::UnaryOp(cast, Operand::Copy(src) | Operand::Move(src))
                if cast_kind_is_unsize(cast) =>
            {
                match self.pair_unsize_source(mir_bb, src) {
                    Some((ptr, len, _)) => Some((ptr, len)),
                    None if dest_is_leftover_f1 => self
                        .leftover_f1_pair_source(mir_bb, src)?
                        .or_else(|| self.leftover_f1_array_unsize_source(mir_bb, src)),
                    None => None,
                }
            }
            // `CastKind::RawPtr` of an already-fat `*const dyn Trait`
            // is the same `{data, vtable}` (`rtuple.py` `TupleRepr`).
            Rvalue::UnaryOp(_, Operand::Copy(src) | Operand::Move(src))
                if tyref_is_fat_dyn(&src.ty, self.llbc) =>
            {
                self.pair_place_parts(mir_bb, src)?
            }
            // Leftover F1 `&[T]` identity through a non-Unsize UnaryOp
            // (`RawPtr` / `PtrToPtr`): both words
            // (`rtuple.py` `TupleRepr`).
            Rvalue::UnaryOp(_, Operand::Copy(src) | Operand::Move(src)) if dest_is_leftover_f1 => {
                self.leftover_f1_pair_source(mir_bb, src)?
            }
            Rvalue::Cast(cast, op, _) => match op {
                Operand::Copy(src) | Operand::Move(src) if cast_kind_is_unsize(cast) => {
                    match self.pair_unsize_source(mir_bb, src) {
                        Some((ptr, len, _)) => Some((ptr, len)),
                        None if dest_is_leftover_f1 => self
                            .leftover_f1_pair_source(mir_bb, src)?
                            .or_else(|| self.leftover_f1_array_unsize_source(mir_bb, src)),
                        None => self
                            .pair_operand(mir_bb, op)?
                            .map(|(ptr, len, _)| (ptr, len)),
                    }
                }
                _ => self
                    .pair_operand(mir_bb, op)?
                    .map(|(ptr, len, _)| (ptr, len)),
            },
            _ => None,
        };
        let source = match source {
            Some(pair) => Some(pair),
            None if dest_is_leftover_f1 => None,
            None => self.window_rvalue_parts(mir_bb, &rvalue)?,
        };
        let source = match source {
            Some(pair) => Some(pair),
            None => self.dyn_fat_rvalue_parts(mir_bb, &rvalue, &dest_ty)?,
        };
        let Some((ptr, len)) = source else {
            let detail = match &rvalue {
                Rvalue::Cast(kind, ..) => format!("Cast {kind}"),
                other => rvalue_variant_name(other).to_string(),
            };
            return Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: pair slice local {dest} from {detail}"
            )));
        };
        // Fat-dyn dest is `{data, vtable}` without a GC owner word
        // (`rtuple.py` `TupleRepr`; `rclass.py` `ClassRepr.getvtable`).
        if tyref_is_fat_dyn(&dest_ty, self.llbc) {
            self.bind_fat_dyn_pair(dest, ptr, len);
            return Ok(());
        }
        let ptr = if tyref_is_u8_window(&dest_ty, self.llbc)
            || tyref_is_mut_u8_slice(&dest_ty, self.llbc)
        {
            self.ensure_window_ccharp(mir_bb, ptr)
        } else {
            ptr
        };
        if tyref_is_fat_dyn(&dest_ty, self.llbc) {
            self.bind_fat_dyn_pair(dest, ptr, len);
            return Ok(());
        }
        let owner = self
            .owner_for_window_source(&ptr)
            .or_else(|| match &rvalue {
                Rvalue::Use(op, _) | Rvalue::Cast(_, op, _) | Rvalue::UnaryOp(_, op) => {
                    operand_local(Some(op)).and_then(|l| self.window_owner_of_local(l))
                }
                Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. } => match &place.kind {
                    PlaceKind::Local(l) => self.window_owner_of_local(*l as usize),
                    PlaceKind::Projection(inner, _) => match &inner.kind {
                        PlaceKind::Local(l) => self.window_owner_of_local(*l as usize),
                        _ => None,
                    },
                    _ => None,
                },
                _ => None,
            });
        let start = self.pair_start_of_rvalue(&rvalue);
        self.bind_pair_local(mir_bb, dest, ptr, len, owner, start);
        Ok(())
    }

    /// Item kind of MIR local `local` when it is `Option<&T>` or `Option<T>`
    /// and `T` is a one-word slice item. `by_ref` is the `&` in `Option<&T>`.
    pub(in crate::front::mir) fn option_pair_item(
        &self,
        local: usize,
    ) -> Option<(majit_ir::rvec::VecItemKind, bool)> {
        let ty = &self.body.locals.locals.get(local)?.ty;
        let payload = crate::front::result_exc::tyref_option_payload(ty, self.llbc)?;
        // Only a `&T` payload is an item address (`Option<&T>` from `get` /
        // `first`). A raw pointer payload is the stored item itself
        // (`rlist.py ll_getitem_fast` reads the item, not its slot).
        let reference_item = tyref_node(&payload, self.llbc)
            .and_then(|node| strip_ty_indirections(node, self.llbc))
            .and_then(|node| node.get("Ref"))
            .and_then(serde_json::Value::as_array)
            .and_then(|args| args.get(1));
        let (item, by_ref) = match reference_item {
            Some(inner) => (TyRef::Other(inner.clone().into()), true),
            None => (payload, false),
        };
        // Host `&[u8]` items are `Int`; `rust_slice_item_kind_for_spelling("[u8]")`
        // does not name `u8` because `Vec<u8>` is not a word-item list.
        let kind = if tyref_is_u8_scalar(&item, self.llbc)
            || tyref_one_word_copy_struct_item(&item, self.llbc).is_some()
        {
            majit_ir::rvec::VecItemKind::Int
        } else {
            tyref_node(&item, self.llbc)
                .and_then(|node| rust_vec_item_kind_of_item_node(node, self.llbc))
                .or_else(|| {
                    let spelling = tyref_to_ast_string(&item, self.llbc);
                    majit_ir::rvec::rust_slice_item_kind_for_spelling(
                        &format!("[{spelling}]"),
                        crate::layout::target_word_size(),
                    )
                })?
        };
        PAIR_SLICE_ITEM_KINDS
            .contains(&kind)
            .then_some((kind, by_ref))
    }

    /// Item kind and pointee bank of a `&mut T` / `&T` local that holds a
    /// pair-slice item address. `None` for an `Option<&T>` address (the
    /// `first` / `get` result), which is not a store slot.
    pub(in crate::front::mir) fn item_addr_slot_kind(
        &self,
        local: usize,
    ) -> Option<(majit_ir::rvec::VecItemKind, ValueType)> {
        let ty = &self.body.locals.locals.get(local)?.ty;
        if crate::front::result_exc::tyref_is_option(ty, self.llbc) {
            return None;
        }
        let pointee = ref_pointee_ty(ty, self.llbc)?;
        let spelling = tyref_to_ast_string(&pointee, self.llbc);
        let kind = if tyref_is_u8_scalar(&pointee, self.llbc)
            || tyref_one_word_copy_struct_item(&pointee, self.llbc).is_some()
        {
            majit_ir::rvec::VecItemKind::Int
        } else {
            majit_ir::rvec::rust_slice_item_kind_for_spelling(
                &format!("[{spelling}]"),
                crate::layout::target_word_size(),
            )?
        };
        PAIR_SLICE_ITEM_KINDS.contains(&kind).then(|| {
            (
                kind,
                self.with_item_class_root(self.value_type_of(&pointee), &pointee),
            )
        })
    }

    /// The address word when `local` holds a slice-item option.
    pub(in crate::front::mir) fn item_addr_var(
        &self,
        mir_bb: usize,
        local: usize,
    ) -> Result<Variable, LowerError> {
        match self.local_var.get(local).and_then(|slot| slot.as_ref()) {
            Some(LocalValue::ItemAddr(addr)) => Ok(addr.clone()),
            _ => Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: read of slice item reference local {local} before any Assign"
            ))),
        }
    }

    /// A rustc promoted-const / NamedConst accessor is a `FunDecl` whose
    /// `src` is `GlobalInitializer` (`FunDecl::is_global_initializer`).
    /// The body copies an existing `Place::Global` and returns a reference;
    /// `Place::Global` already folds that inner item (`Constant` for a
    /// `NamedConst`, `ConstRefAddr` for a prebuilt JitDriver). A body that
    /// is pure constant construction (a fieldless-enum `Aggregate`, a
    /// literal) is the same translation-time `flowspace` `Constant`. Emitting
    /// the accessor as `residual_call` would keep a `symbolic_fnaddr_for_path`
    /// that `getfunctionptr` never binds (`jtransform.py`
    /// `Transformer.handle_residual_call`).
    pub(in crate::front::mir) fn lower_global_initializer_call(
        &mut self,
        mir_bb: usize,
        call: &CallPayload,
        dest_local: usize,
        target: usize,
    ) -> Result<bool, LowerError> {
        let CallFunc::Regular(reg) = &call.func else {
            return Ok(false);
        };
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return Ok(false);
        };
        let Some(fd) = self.llbc.fn_by_id(*id) else {
            return Ok(false);
        };
        let gid = fd.is_global_initializer();
        if gid.is_none() && !fundecl_is_promoted_const(fd) {
            return Ok(false);
        }
        if !call.args.is_empty() {
            return Ok(false);
        }
        let Some(body) = fd.unstructured() else {
            return Ok(false);
        };
        if let Some(inner) = promoted_const_copied_global(&body)
            && gid != Some(inner_global_id(&inner))
        {
            let value = self.resolve_place(mir_bb, inner)?;
            self.bind_initializer_result(mir_bb, dest_local, target, value)?;
            return Ok(true);
        }
        // `_1 = Aggregate(E::V); _0 = &_1; return` — rustc's promoted
        // form of a fieldless-enum constant. The by-value model is the
        // discriminant integer (`tyref_to_value_type` Int / `ConstInt`).
        if let Some(op) = const_eval_init_body(self.llbc, &body) {
            let bb_id = self.block_id[mir_bb];
            let res = self
                .graph
                .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: Some(res.clone()),
                kind: op,
            });
            self.bind_initializer_result(mir_bb, dest_local, target, res)?;
            return Ok(true);
        }
        // `_1 = const C; _0 = &_1; return` — rustc's promoted form of a
        // `&str` / integer / fn-item literal. The by-value model is the
        // same op `build_rvalue` emits for `C` (`__str_const`, `ConstInt`,
        // `fn_const`).
        if let Some(value) = promoted_const_copied_const(&body) {
            let decoded = if let Some(decoded) = self.fn_item_const_segments(&value)? {
                decoded
            } else {
                match decode_constant(self.llbc, &value) {
                    Ok(decoded) => decoded,
                    Err(_) => return Ok(false),
                }
            };
            let bb_id = self.block_id[mir_bb];
            let res = self.emit_decoded_const(bb_id, decoded);
            self.bind_initializer_result(mir_bb, dest_local, target, res)?;
            return Ok(true);
        }
        // An immutable `static`'s accessor is the static's address, not a
        // residual call to the static's symbolic path. Interior-mut
        // (`Cell` / `UnsafeCell` / atomic) statics are not prebuilt
        // values; they still have an address to load through. A class
        // singleton still goes through `__cast_instance_intrinsic`.
        if let Some(gid) = gid
            && let Some(op) = self
                .immutable_static_prebuilt_op(gid)
                .or_else(|| self.immutable_static_addr_op(gid))
        {
            let res = if let Some(place_ty) = self.llbc.global_by_id(gid).and_then(global_tyref) {
                self.emit_const_ref_addr_maybe_instance(mir_bb, gid, op, &place_ty)
            } else {
                let bb_id = self.emit_bb(mir_bb);
                let res = self
                    .graph
                    .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                    result: Some(res.clone()),
                    kind: op,
                });
                res
            };
            self.bind_initializer_result(mir_bb, dest_local, target, res)?;
            return Ok(true);
        }
        Ok(false)
    }

    pub(in crate::front::mir) fn bind_initializer_result(
        &mut self,
        mir_bb: usize,
        dest_local: usize,
        target: usize,
        value: Variable,
    ) -> Result<(), LowerError> {
        self.local_var[dest_local] = Some(LocalValue::One(value));
        let bb_id = self.block_id[mir_bb];
        let target_bb = self.block_id[target];
        let link_args = self.edge_args(mir_bb, target)?;
        self.graph.set_goto(bb_id, target_bb, link_args);
        Ok(())
    }

    /// An `Option` method over a slice item reference local: `copied` /
    /// `cloned` keep the address, `unwrap_or` loads the item or takes the
    /// default, `is_some` / `is_none` test the address. The item kind comes
    /// from the receiver local's MIR type. Answers whether the call was one
    /// of these.
    pub(in crate::front::mir) fn lower_item_addr_call(
        &mut self,
        mir_bb: usize,
        call: &CallPayload,
        dest_local: usize,
        target: usize,
    ) -> Result<bool, LowerError> {
        let CallFunc::Regular(reg) = &call.func else {
            return Ok(false);
        };
        let Some(Operand::Copy(opt) | Operand::Move(opt)) = call.args.first() else {
            return Ok(false);
        };
        let PlaceKind::Local(opt) = opt.kind else {
            return Ok(false);
        };
        let opt = opt as usize;
        if !matches!(
            self.local_var.get(opt).and_then(|slot| slot.as_ref()),
            Some(LocalValue::ItemAddr(_))
        ) {
            return Ok(false);
        }
        let Some((kind, by_ref)) = self.option_pair_item(opt) else {
            return Ok(false);
        };
        let name = regular_call_name_path(reg, self.llbc).unwrap_or_default();
        let addr = self.item_addr_var(mir_bb, opt)?;
        let dest_ty = self.with_item_class_root(self.value_type_of(&call.dest.ty), &call.dest.ty);
        let (result, keep_addr) = match name.as_str() {
            "core::option::<Impl>::copied" | "core::option::<Impl>::cloned" if by_ref => {
                (addr, true)
            }
            "core::option::<Impl>::unwrap_or" if !by_ref && call.args.len() == 2 => {
                let default = self.resolve_operand(mir_bb, call.args[1].clone())?;
                let helper_ty = Self::pair_helper_item_ty(kind);
                let default = self.retype_word(mir_bb, default, &dest_ty, &helper_ty);
                let item = self.emit_path_call(
                    mir_bb,
                    majit_ir::rvec::slice_helper_path(majit_ir::rvec::SliceOp::LoadOr, kind),
                    vec![addr, default],
                    helper_ty.clone(),
                );
                (self.retype_word(mir_bb, item, &helper_ty, &dest_ty), false)
            }
            "core::option::<Impl>::is_some" | "core::option::<Impl>::is_none" => {
                let zero = self.emit_const_uint(mir_bb, 0);
                let op = if name.ends_with("is_some") {
                    "ne"
                } else {
                    "eq"
                };
                let res = self
                    .graph
                    .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                let bb_id = self.emit_bb(mir_bb);
                self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                    result: Some(res.clone()),
                    kind: OpKind::BinOp {
                        op: op.to_string(),
                        lhs: addr,
                        rhs: zero,
                        result_ty: dest_ty,
                    },
                });
                (res, false)
            }
            _ => return Ok(false),
        };
        self.local_var[dest_local] = Some(if keep_addr {
            LocalValue::ItemAddr(result)
        } else {
            LocalValue::One(result)
        });
        let bb_id = self.emit_bb(mir_bb);
        let target_bb = self.block_id[target];
        let link_args = self.edge_args(mir_bb, target)?;
        self.graph.set_goto(bb_id, target_bb, link_args);
        Ok(true)
    }

    /// `(ptr, N, kind)` of `&a as &[T]` over raw-buffer array `a` borrowed
    /// by `src`.
    pub(in crate::front::mir) fn raw_array_unsize_source(
        &mut self,
        mir_bb: usize,
        src: &Place,
    ) -> Option<(Variable, Variable, majit_ir::rvec::VecItemKind)> {
        let PlaceKind::Local(b) = src.kind else {
            return None;
        };
        let Some(RawArrayRole::Borrow(storage)) = self.raw_array[b as usize] else {
            return None;
        };
        let Some(RawArrayRole::Storage { kind, len }) = self.raw_array[storage] else {
            return None;
        };
        let ptr = self.local_var[storage]
            .as_ref()
            .and_then(|value| value.one().ok())?;
        let len = self.emit_const_uint(mir_bb, len);
        Some((ptr, len, kind))
    }

    /// `Unsize` of an object-pointer array literal to a read-only
    /// object slice (`&[T]` / `*const [T]`) is `newlist` of those items.
    ///
    /// RPython `[a, b, c]` is `newlist` (`rtype_newlist`); a list that is
    /// never resized is `FixedSizeListRepr`, whose `LIST` becomes the
    /// `GcArray` itself (`ll_fixed_items`). The slice parameter is that
    /// same one-word `Ptr(GcArray(Ptr(PyObject)))`, so the unsize must
    /// produce the list, not the `Array<T;N>` synthetic struct. Indexed
    /// reads of the array itself keep the positional aggregate: only the
    /// slice value is the list.
    ///
    /// A `&mut [T]` / `*mut [T]` destination is not rewritten: a callee
    /// may write the slice, and those stores must land in the same
    /// aggregate later indexed reads of the array observe.
    pub(in crate::front::mir) fn object_array_unsize_newlist(
        &mut self,
        dest_ty: &TyRef,
        array_var: &Variable,
    ) -> Option<(OpKind, Variable)> {
        match tyref_object_pointer_slice_mutability(dest_ty, self.llbc) {
            Some("Shared" | "Const") => {}
            _ => return None,
        }
        let items = read_array_literal_elements(&self.graph, array_var)?;
        let res = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        // `do_fixed_newlist` reads `ARRAY = op.result.concretetype.TO`.
        // The slice is `Ptr(GcArray(Ptr(PyObject)))`.
        use crate::translator::rtyper::lltypesystem::lltype::{
            Array, GCREF, LowLevelType, Ptr, PtrTarget,
        };
        res.set_concretetype(Some(LowLevelType::Ptr(Box::new(Ptr {
            TO: PtrTarget::Array(Array::gc(GCREF.clone())),
        }))));
        Some((OpKind::NewList { args: items }, res))
    }

    /// Already-fat leftover F1 source: both words of the local
    /// (`rtuple.py` `TupleRepr`).
    pub(in crate::front::mir) fn leftover_f1_pair_source(
        &mut self,
        mir_bb: usize,
        src: &Place,
    ) -> Result<Option<(Variable, Variable)>, LowerError> {
        if tyref_is_leftover_f1_slice_value(&src.ty, self.llbc)
            || tyref_is_leftover_f1_fat_box(&src.ty, self.llbc)
            || tyref_option_payload_is_leftover_f1(&src.ty, self.llbc)
        {
            return self.pair_place_parts(mir_bb, src);
        }
        Ok(None)
    }

    /// `Unsize` of `[T; N]` / `&[T; N]` / `Box<[T; N]>` to leftover F1
    /// `&[T]` / `Box<[T]>`: the array address and `N`
    /// (`rffi.ptradd` / `item_lltype_for_size`). Missing `N` or item
    /// stride is `None` so the assignment fails loud. The storage behind
    /// the address is checked by [`Self::note_moving_f1_array_storage`].
    pub(in crate::front::mir) fn leftover_f1_array_unsize_source(
        &mut self,
        mir_bb: usize,
        src: &Place,
    ) -> Option<(Variable, Variable)> {
        let array_ty = leftover_f1_unsize_array_ty(&src.ty, self.llbc)?;
        let (item, n) = tyref_raw_array_parts(&array_ty, self.llbc)?;
        json_ty_byte_size(item, self.llbc)?;
        let PlaceKind::Local(local) = src.kind else {
            return None;
        };
        let array = self
            .local_var
            .get(local as usize)
            .and_then(|slot| slot.as_ref())
            .and_then(|value| value.one().ok())?;
        let bb_id = self.emit_bb(mir_bb);
        let address = push_cast_ptr_to_int(&mut self.graph, bb_id, array);
        self.f1_array_addresses.push(address.clone());
        let ptr = push_r_uint(&mut self.graph, bb_id, address);
        let len = self.emit_const_uint(mir_bb, n);
        Some((ptr, len))
    }

    /// Mark the finished graph [`crate::decline::MOVING_ARRAY_ADDRESS`] when
    /// it takes the address of storage the GC may move for a leftover F1 data
    /// word. The word is an integer, which is no root: a collection in the
    /// callee would leave it dangling. `rffi.py` `get_nonmovingbuffer_ll`
    /// hands out the address of a GC object only while it is pinned and kept
    /// alive.
    pub(in crate::front::mir) fn note_moving_f1_array_storage(&mut self) {
        let moving = self
            .graph
            .iterblocks()
            .into_iter()
            .flat_map(|block| &block.operations)
            .filter(|op| {
                op.result
                    .as_ref()
                    .is_some_and(|result| self.f1_array_addresses.contains(result))
            })
            .any(|cast| {
                let OpKind::Call { args, .. } = &cast.kind else {
                    return false;
                };
                !args
                    .first()
                    .and_then(crate::model::LinkArg::as_variable)
                    .is_some_and(|array| self.word_is_raw_address(array, &mut Vec::new()))
            });
        if moving {
            self.graph
                .notes
                .push(crate::decline::MOVING_ARRAY_ADDRESS.to_string());
        }
    }

    /// Whether `word` is an address on every path that defines it: an
    /// integer-banked word (`history.py` `getkind` of a raw `Ptr`), a
    /// global, a `Box` read from its field, or an inline field of one of
    /// these. Any other word is a `Ref`: an array
    /// built in this frame, and a `&[T; N]` parameter or call result, which
    /// may be the array the other frame built.
    fn word_is_raw_address(&self, word: &Variable, seen: &mut Vec<Variable>) -> bool {
        if FunctionGraph::concretetype_of(word) == crate::model::ConcreteType::Signed {
            return true;
        }
        // A back edge brings the word itself: the other links decide.
        if seen.contains(word) {
            return true;
        }
        seen.push(word.clone());
        match producer_op(&self.graph, word).map(|op| &op.kind) {
            Some(OpKind::ConstRefAddr(_)) => true,
            // A global with no registered address is read as a nullary call
            // of its own path (`resolve_place`).
            Some(OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                args,
                ..
            }) if args.is_empty()
                && self
                    .llbc
                    .iter_global_decls()
                    .any(|global| static_key_segments(&global.item_meta.name) == *segments) =>
            {
                true
            }
            Some(OpKind::Input { ty, .. }) => matches!(ty, ValueType::Int | ValueType::Unsigned),
            Some(OpKind::FieldRead { base, field, .. }) => {
                self.field_is_declared_box(field)
                    || (field.taken_by_address && self.word_is_raw_address(base, seen))
            }
            Some(kind) => crate::front::result_exc::identity_predecessor(kind)
                .is_some_and(|source| self.word_is_raw_address(&source, seen)),
            None => {
                let mut sources = self
                    .graph
                    .iterblocks()
                    .into_iter()
                    .flat_map(|block| &block.exits)
                    .filter_map(|link| {
                        let inputs = &self.graph.block(link.target).inputargs;
                        let pos = inputs.iter().position(|input| input == word)?;
                        link.args.get(pos)
                    })
                    .peekable();
                sources.peek().is_some()
                    && sources.all(|source| {
                        source
                            .as_variable()
                            .is_some_and(|source| self.word_is_raw_address(source, seen))
                    })
            }
        }
    }

    /// Whether `field` is declared `Box<T>`. The word it holds is the
    /// address of a Rust heap allocation.
    fn field_is_declared_box(&self, field: &FieldDescriptor) -> bool {
        let Some(owner_id) = field.owner_id else {
            return false;
        };
        let declares_box = |path: &str, fields: &[FieldDecl]| {
            majit_ir::descr::StructId::from_canonical(path) == owner_id
                && fields.iter().enumerate().any(|(index, decl)| {
                    field_decl_name(index, decl) == field.name
                        && tyref_node(&decl.ty, self.llbc)
                            .and_then(|node| type_node_box_pointee(node, self.llbc))
                            .is_some()
                })
        };
        self.llbc
            .file
            .translated
            .type_decls
            .iter()
            .flatten()
            .any(|td| {
                let path =
                    decl_path_for_tombstone(td.item_meta.name_path_str(), self.tombstoned_leaves);
                match &td.kind {
                    TypeDeclKind::Struct(fields) => declares_box(&path, fields),
                    TypeDeclKind::Enum(variants) => variants.iter().any(|variant| {
                        declares_box(&format!("{path}::{}", variant.name), &variant.fields)
                    }),
                    _ => false,
                }
            })
    }

    /// `(ptr, N, kind)` of `&a as &[T]`. A raw-buffer array local is
    /// [`Self::raw_array_unsize_source`]. Otherwise `src` is a reference to
    /// a fixed `[T; N]` of an enabled pair-item kind, or to `[[u8; K]; M]`
    /// unsized onto `&[[u8; K]]`. The pointer word is that array's unsigned
    /// address: `cast_ptr_to_int` then `r_uint`, the same word a `&[T]`
    /// parameter arrives in (`rlist.py` `ll_fixed_items`). Length is N or
    /// M (`ll_fixed_length`; `lltype.py` `Array`).
    pub(in crate::front::mir) fn pair_unsize_source(
        &mut self,
        mir_bb: usize,
        src: &Place,
    ) -> Option<(Variable, Variable, majit_ir::rvec::VecItemKind)> {
        if let Some(pair) = self.raw_array_unsize_source(mir_bb, src) {
            return Some(pair);
        }
        let PlaceKind::Local(local) = src.kind else {
            return None;
        };
        let array_ty = ref_pointee_ty(&src.ty, self.llbc)?;
        // `[u8; N]` is not a word-sized raw buffer; window Unsize of
        // `&[u8; N]` (including `b""`) is `u8_array_unsize_source`.
        // `[[u8; K]; M]` is the nested byte-array buffer whose slice is
        // `&[[u8; K]]` (`tyref_u8_array_slice_n`).
        let (kind, len) = tyref_raw_array_item_kind(&array_ty, self.llbc).or_else(|| {
            let (item, len) = tyref_raw_array_parts(&array_ty, self.llbc)?;
            json_ty_is_u8_array(item, self.llbc).then_some((majit_ir::rvec::VecItemKind::Int, len))
        })?;
        let ptr = self
            .local_var
            .get(local as usize)
            .and_then(|slot| slot.as_ref())
            .and_then(|value| value.one().ok())?;
        let bb_id = self.emit_bb(mir_bb);
        let (retype, ptr) = push_ptr_to_unsigned_cast(&mut self.graph, bb_id, ptr);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(ptr.clone()),
            kind: retype,
        });
        let len = self.emit_const_uint(mir_bb, len);
        Some((ptr, len, kind))
    }

    /// `{data, vtable}` of an rvalue whose dest type is fat `&dyn Trait`
    /// / `*const dyn Trait` / `*mut dyn Trait`. `Unsize` of a thin
    /// instance pointer is the source pointer plus the `impl Trait for Src`
    /// vtable constant (`rclass.py` `getvtable`).
    pub(in crate::front::mir) fn dyn_fat_rvalue_parts(
        &mut self,
        mir_bb: usize,
        rvalue: &Rvalue,
        dest_ty: &TyRef,
    ) -> Result<Option<(Variable, Variable)>, LowerError> {
        if !tyref_is_fat_dyn(dest_ty, self.llbc) {
            return Ok(None);
        }
        match rvalue {
            Rvalue::UnaryOp(cast, Operand::Copy(src) | Operand::Move(src))
                if cast_kind_is_unsize(cast) =>
            {
                self.dyn_fat_unsize_source(mir_bb, src, dest_ty)
            }
            Rvalue::Cast(cast, Operand::Copy(src) | Operand::Move(src), _)
                if cast_kind_is_unsize(cast) =>
            {
                self.dyn_fat_unsize_source(mir_bb, src, dest_ty)
            }
            Rvalue::UnaryOp(_, op) | Rvalue::Use(op, _) | Rvalue::Cast(_, op, _) => match op {
                Operand::Copy(place) | Operand::Move(place)
                    if tyref_is_fat_dyn(&place.ty, self.llbc) =>
                {
                    self.pair_place_parts(mir_bb, place)
                }
                _ => Ok(None),
            },
            Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. } => match &place.kind {
                PlaceKind::Projection(inner, ProjectionElem::Atom(atom))
                    if atom == "Deref" && tyref_is_fat_dyn(&inner.ty, self.llbc) =>
                {
                    self.pair_place_parts(mir_bb, inner)
                }
                _ if tyref_is_fat_dyn(&place.ty, self.llbc) => self.pair_place_parts(mir_bb, place),
                _ => Ok(None),
            },
            _ => Ok(None),
        }
    }

    /// `(ptr, len)` of an F1 fat value stored into a field. Window dests
    /// already take [`Self::emit_window_field_write`]; this covers `Box<[T]>`
    /// and a pair slice that is not a u8 window. `Option<&str>` stays one
    /// word (`tyref_is_f1_two_word_field`).
    pub(in crate::front::mir) fn f1_rvalue_parts(
        &mut self,
        mir_bb: usize,
        rvalue: &Rvalue,
        dest_ty: &TyRef,
    ) -> Result<Option<(Variable, Variable)>, LowerError> {
        if !tyref_is_f1_two_word_field(dest_ty, self.llbc) {
            return Ok(None);
        }
        match rvalue {
            Rvalue::Use(op, _) => self.pair_value_operand(mir_bb, op),
            Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. } => {
                self.pair_place_parts(mir_bb, place)
            }
            Rvalue::UnaryOp(cast, Operand::Copy(src) | Operand::Move(src))
                if cast_kind_is_unsize(cast) =>
            {
                match self.pair_unsize_source(mir_bb, src) {
                    Some((ptr, len, _)) => Ok(Some((ptr, len))),
                    None => self.pair_place_parts(mir_bb, src),
                }
            }
            Rvalue::Cast(cast, op, _) => match op {
                Operand::Copy(src) | Operand::Move(src) if cast_kind_is_unsize(cast) => {
                    match self.pair_unsize_source(mir_bb, src) {
                        Some((ptr, len, _)) => Ok(Some((ptr, len))),
                        None => self.pair_place_parts(mir_bb, src),
                    }
                }
                _ => self.pair_value_operand(mir_bb, op),
            },
            _ => Ok(None),
        }
    }

    fn dyn_fat_unsize_source(
        &mut self,
        mir_bb: usize,
        src: &Place,
        dest_ty: &TyRef,
    ) -> Result<Option<(Variable, Variable)>, LowerError> {
        if tyref_is_fat_dyn(&src.ty, self.llbc) {
            return self.pair_place_parts(mir_bb, src);
        }
        let data = self.resolve_place(mir_bb, src.clone())?;
        let meta = self.emit_dyn_unsize_vtable(mir_bb, src, dest_ty)?;
        Ok(Some((data, meta)))
    }

    /// Vtable word of `impl Trait for Src`: a [`OpKind::ConstVtable`]
    /// of the registered `(impl_key, trait_leaf)` pair. The assembler
    /// records [`crate::jitcode::ConstIRelocKind::Vtable`]; the runtime
    /// resolves it through `dyn_impl_vtables` (`rclass.py` `getvtable` /
    /// `OBJECT.typeptr`). An unregistered Unsize declines rather than
    /// emitting a zero word.
    fn emit_dyn_unsize_vtable(
        &mut self,
        mir_bb: usize,
        src: &Place,
        dest_ty: &TyRef,
    ) -> Result<Variable, LowerError> {
        let Some((impl_key, trait_leaf)) = dyn_unsize_vtable_const_path(src, dest_ty, self.llbc)
        else {
            let (src_name, trait_name) = dyn_unsize_src_trait_names(src, dest_ty, self.llbc);
            return Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: Unsize vtable of {src_name} as dyn {trait_name} is not registered"
            )));
        };
        let bb_id = self.emit_bb(mir_bb);
        let var = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(var.clone()),
            kind: OpKind::ConstVtable {
                impl_key,
                trait_leaf,
            },
        });
        Ok(var)
    }

    /// Field name of a dyn-fat store (`InstanceRepr.setfield`). Used
    /// when the source is not a `{data, vtable}` pair so the decline
    /// names the field rather than writing one word into a two-word slot.
    pub(in crate::front::mir) fn dyn_fat_write_field_name(
        &self,
        inner: &Place,
        elem: &ProjectionElem,
    ) -> Result<String, LowerError> {
        let ProjectionElem::Tagged(v) = elem else {
            return Ok("field".to_string());
        };
        let Some(payload) = v.as_object().and_then(|m| m.get("Field")) else {
            return Ok("field".to_string());
        };
        Ok(match self.resolve_adt_field(&inner.ty, payload)? {
            Some((_, name, _, _, _)) => name,
            None => "field".to_string(),
        })
    }

    /// Whether a call is one [`Self::lower_pair_call`] lowers: it defines a
    /// pair slice, or it is a slice method that reads one.
    pub(in crate::front::mir) fn is_pair_call(
        &self,
        call: &CallPayload,
        dest_local: usize,
    ) -> bool {
        // `Vec::reverse` is `as_mut_slice` then `<[T]>::reverse`. That
        // dest is a pair-shaped `&mut [T]`, but the only consumer is
        // reverse, which `rlist.py ll_reverse` wants on the vec header
        // (`ll_vec_reverse`). Leave the dest for the identity-deref
        // arm rather than binding a pair that reverse then reads as
        // one word.
        if rust_vec_deref_feeds_only_reverse(self.body, self.llbc, dest_local) {
            return false;
        }
        // A W2 list dest stays the list (`rlist.py` `ll_length` /
        // `ll_getitem_nonneg`). The dest is still unbound here, so the
        // mark is `list_view_locals`, not `local_holds_list_view`. A
        // length shadow on that dest is the function-boundary window;
        // converting here splits `ll_items` from `ll_length` and a later
        // `__len` sees only the CCHARP.
        if self.list_view_locals.contains(&dest_local) {
            return false;
        }
        let dest_is_window_slot = self.len_shadow.get(dest_local).copied().flatten().is_some()
            && self.body.locals.locals.get(dest_local).is_some_and(|loc| {
                tyref_is_u8_window(&loc.ty, self.llbc)
                    || (tyref_is_mut_u8_slice(&loc.ty, self.llbc)
                        && mut_u8_pair_dest_call(call, self.llbc))
            });
        // A W1 STR view stays one `Ptr(STR)` word. Index / `len` / `eq`
        // take the HEAD STR-view lowering (`string_byte_view_locals`).
        // A mixed STR/list dest has a length shadow and converts here.
        if !dest_is_window_slot {
            if call_dest_is_w1_str_source(call, self.llbc) {
                return false;
            }
            if operand_local(call.args.first())
                .is_some_and(|local| self.string_byte_view_locals.contains(&local))
            {
                return false;
            }
            if self.local_holds_list_view(dest_local)
                || operand_local(call.args.first())
                    .is_some_and(|local| self.local_holds_list_view(local))
            {
                return false;
            }
        }
        // `Option::ok_or_else` / `ok_or` are combinators
        // (`DiscCombinator::OptionOkOrElse`; `exceptiontransform.py`
        // `gen_exc_check`). A leftover-F1 Result dest has a length
        // shadow, but the callee is generic and unsubstituted: the pair
        // arm's `pair_callee_decl` disagrees with the call-site pair
        // operand. Regular lowering records the combinator so
        // `rewire_option_ok_or_else_try_sites` fuses `ok_or_else()?`.
        if let CallFunc::Regular(reg) = &call.func
            && self.is_option_ok_or(reg)
        {
            return false;
        }
        // Object GcArray `to_vec` into a rust-vec header is
        // `ll_newemptylist` then `ll_extend` (`desugar/call`
        // `regular_call_is_slice_to_vec`). A `&[PyObjectRef]` parameter
        // may still carry a length shadow; taking the pair arm residualizes
        // the helper and the walk `raw_load`s a null window pointer.
        if let CallFunc::Regular(reg) = &call.func
            && regular_call_is_slice_to_vec(reg, self.llbc)
            && tyref_rust_vec_item_kind(&call.dest.ty, self.llbc)
                == Some(majit_ir::rvec::VecItemKind::Ref)
        {
            return false;
        }
        // A length slot means this dest is a pair in this frame only when
        // its MIR type is a pair slice, an option of one, a slice
        // iterator, or a u8 window. `IterMut::next` writes `Option<&mut T>`,
        // which is an item address, not a slice.
        if self.len_shadow[dest_local].is_some()
            && self.body.locals.locals.get(dest_local).is_some_and(|loc| {
                if tyref_is_u8_window(&loc.ty, self.llbc) {
                    return true;
                }
                // Body-local `&mut [u8]` is a pair dest only when the
                // producer populates `{ptr, len}`: `index` / `index_mut`
                // (`rlist.py` `ll_listsetslice`), `from_raw_parts_mut`
                // (`slice::from_raw_parts_mut`), or `slice::from_mut`
                // (`lower_window_dest_call` `(p, 1)`). Other constructors
                // stay residual so a usize / `*u8` data word is not stamped
                // CCHARP in one predecessor (`Ptr(Array) ∪ Integer`).
                if tyref_is_mut_u8_slice(&loc.ty, self.llbc) {
                    return mut_u8_pair_dest_call(call, self.llbc);
                }
                if tyref_is_leftover_f1_slice_value(&loc.ty, self.llbc)
                    || tyref_option_payload_is_leftover_f1(&loc.ty, self.llbc)
                    || tyref_result_ok_is_leftover_f1(
                        &loc.ty,
                        self.llbc,
                        self.static_addrs.error_carrier,
                    )
                {
                    return true;
                }
                let pair_dest = self.pair_slice_kind(&loc.ty).is_some()
                    || self.pair_iter_kind(&loc.ty).is_some()
                    || self.option_pair_slice_kind(&loc.ty).is_some()
                    || self.result_pair_slice_kind(&loc.ty).is_some()
                    || tyref_u8_array_slice_n(&loc.ty, self.llbc).is_some()
                    || tyref_u8_array_iter_n(&loc.ty, self.llbc).is_some()
                    || tyref_is_u8_slice_iter(&loc.ty, self.llbc);
                if !pair_dest {
                    return false;
                }
                // An object-pointer `&mut [T]` dest is the aliasing view
                // when the receiver is a `Vec` (`pair_of_vec`) or a
                // `Repeat` `[T; N]` (`FixedSizeListRepr` / `ll_fixed_items`).
                // `IterMut` of those items is the iterator of that view and
                // keeps the dest-shadow path.
                if slice_ty_item_is_object_pointer(&loc.ty, self.llbc)
                    && (ref_kind_is_mut(&loc.ty, self.llbc)
                        || raw_ptr_kind_is_mut(&loc.ty, self.llbc))
                {
                    call.args
                        .first()
                        .and_then(operand_tyref)
                        .is_some_and(|ty| tyref_rust_vec_item_kind(ty, self.llbc).is_some())
                        || call_indexes_repeat_object_array(self.body, self.llbc, call)
                } else {
                    true
                }
            })
        {
            return true;
        }
        if self.enumerate_adapter_pair_call(call, dest_local) {
            return true;
        }
        let CallFunc::Regular(reg) = &call.func else {
            return false;
        };
        // `from_raw_parts_mut(p, n)` already takes both words. A body-local
        // `&mut [u8]` dest with a length slot is the same `{ptr, len}` bind
        // a `Vec<u8>`-derived window is (`rffi.ptradd` / `rgc.ll_arraycopy`
        // / `rlist.py` `ll_listsetslice`). Dest-shadow stays shared-window
        // / pair: this is the constructor, not a pair-return ABI. The
        // return local has no slot, so a pair is never returned.
        if self.len_shadow[dest_local].is_some()
            && self
                .body
                .locals
                .locals
                .get(dest_local)
                .is_some_and(|loc| tyref_is_mut_u8_slice(&loc.ty, self.llbc))
            && regular_call_name_path(reg, self.llbc).as_deref()
                == Some("core::slice::raw::from_raw_parts_mut")
        {
            return true;
        }
        // The receiver must be a pair in this frame (a length slot), not
        // merely a pair-shaped type. An object-pointer `&mut [T]` parameter
        // keeps the one-word helper ABI; only a body local of that type is
        // the `{ptr, len}` view. A whole-list `&mut vec` aliases the vec
        // header ([`Self::try_lower_object_vec_whole_list_view`]) and has
        // no length slot; slice methods on that view still take this arm,
        // which splits the header with [`Self::pair_of_vec`].
        // `<[T]>::reverse` of the header stays `ll_vec_reverse` in the
        // regular call arm (`rlist.py` `ll_reverse`).
        operand_deref_or_local(call.args.first()).is_some_and(|local| {
            self.len_shadow[local].is_some()
                || (self.local_is_object_vec_header(local)
                    && regular_call_name_path(reg, self.llbc)
                        .as_deref()
                        .is_none_or(|p| core_slice_inherent_leaf(p) != Some("reverse")))
        }) && call.args.first().and_then(operand_tyref).is_some_and(|ty| {
            self.pair_slice_kind(ty).is_some()
                || tyref_is_u8_window(ty, self.llbc)
                || tyref_is_mut_u8_slice(ty, self.llbc)
                || tyref_u8_array_slice_n(ty, self.llbc).is_some()
                || tyref_is_f1_shared_fat_slice(ty, self.llbc)
                || (tyref_is_fat_slice(ty, self.llbc)
                    && operand_local(call.args.first())
                        .is_some_and(|local| self.len_shadow[local].is_some()))
        }) && regular_call_name_path(reg, self.llbc).is_some_and(|path| {
            let recv_ty = call.args.first().and_then(operand_tyref);
            let window_recv = recv_ty.is_some_and(|ty| tyref_is_u8_window(ty, self.llbc));
            let mut_u8_recv = recv_ty.is_some_and(|ty| tyref_is_mut_u8_slice(ty, self.llbc));
            let f1_recv = recv_ty.is_some_and(|ty| tyref_is_leftover_f1_pair(ty, self.llbc));
            if mut_u8_recv {
                return pair_method_has_mut_u8_handler(path.as_str());
            }
            if f1_recv {
                return f1_fat_slice_pair_method(path.as_str());
            }
            match path.as_str() {
                "core::slice::<Impl>::len"
                | "core::slice::[v0]::len"
                | "core::slice::<Impl>::is_empty"
                | "core::slice::[v0]::is_empty" => true,
                "core::slice::<Impl>::iter"
                | "core::slice::[v0]::iter"
                | "core::slice::<Impl>::iter_mut"
                | "core::slice::[v0]::iter_mut"
                | "core::slice::iter::<Impl>::into_iter" => self.len_shadow[dest_local].is_some(),
                // `as_ptr` of a window is CCHARP (`rffi.py`). `&mut [u8]`
                // stays residual so a usize / `*u8` data word is not
                // stamped in place (`stamp_pair_window_as_ptr_ccharp`).
                "core::slice::<Impl>::as_ptr"
                | "core::slice::[v0]::as_ptr"
                | "core::slice::<Impl>::as_mut_ptr"
                | "core::slice::[v0]::as_mut_ptr" => !mut_u8_recv,
                "core::slice::index::<Impl>::index"
                | "core::slice::index::<Impl>::index_mut"
                | "core::ops::index::<Impl>::index"
                | "core::ops::index::<Impl>::index_mut" => {
                    window_recv
                        || mut_u8_recv
                        || recv_ty.is_some_and(|ty| {
                            pair_slice_one_word_copy_struct_item(ty, self.llbc).is_some()
                        })
                }
                // `copy_from_slice` of a body-local `&mut [u8]` is
                // `ll_slice_arraycopy_u8` (`rlist.py` `ll_listsetslice`).
                // Word-item reverse/rotate stay `ll_slice_*` and do not
                // admit `&mut [u8]` (u8 is not a pair item).
                "core::slice::<Impl>::copy_from_slice" | "core::slice::[v0]::copy_from_slice" => {
                    !window_recv
                }
                "core::slice::<Impl>::reverse"
                | "core::slice::<Impl>::rotate_left"
                | "core::slice::<Impl>::rotate_right"
                | "core::slice::<Impl>::fill"
                | "core::slice::<Impl>::first"
                | "core::slice::<Impl>::last"
                | "alloc::slice::<Impl>::to_vec" => !window_recv && !mut_u8_recv,
                // A shared `&[u8]` window is `ll_slice_contains_c`.
                "core::slice::<Impl>::contains" => true,
                // FUN_DECL_IDENT spelling. Non-Repeat first/last stay the
                // residual `slice_first` diamond (`desugar/call.rs`).
                "core::slice::[v0]::first" | "core::slice::[v0]::last" => {
                    !window_recv
                        && !mut_u8_recv
                        && operand_deref_or_local(call.args.first())
                            .is_some_and(|local| self.local_is_repeat_view(local))
                }
                // Only the scalar `SliceIndex` instantiation yields one item.
                "core::slice::<Impl>::get" | "core::slice::[v0]::get" => {
                    !window_recv
                        && !mut_u8_recv
                        && call
                            .args
                            .get(1)
                            .and_then(|op| {
                                operand_tyref(op)
                                    .map(clone_tyref)
                                    .or_else(|| const_operand_tyref(op, self.llbc))
                            })
                            .is_some_and(|ty| tyref_to_ast_string(&ty, self.llbc) == "usize")
                }
                "core::slice::<Impl>::first_mut" | "core::slice::<Impl>::last_mut" => {
                    !window_recv
                        && !mut_u8_recv
                        && operand_deref_or_local(call.args.first())
                            .is_some_and(|local| self.local_is_repeat_view(local))
                }
                "core::slice::<Impl>::get_mut" | "core::slice::[v0]::get_mut" => {
                    !window_recv
                        && !mut_u8_recv
                        && operand_deref_or_local(call.args.first())
                            .is_some_and(|local| self.local_is_repeat_view(local))
                        && call
                            .args
                            .get(1)
                            .and_then(|op| {
                                operand_tyref(op)
                                    .map(clone_tyref)
                                    .or_else(|| const_operand_tyref(op, self.llbc))
                            })
                            .is_some_and(|ty| tyref_to_ast_string(&ty, self.llbc) == "usize")
                }
                "core::slice::<Impl>::swap" => {
                    !window_recv
                        && !mut_u8_recv
                        && operand_deref_or_local(call.args.first())
                            .is_some_and(|local| self.local_is_repeat_view(local))
                }
                other => {
                    let segs: Vec<String> = other.split("::").map(str::to_string).collect();
                    is_core_slice_reverse(&segs)
                }
            }
        })
    }

    /// A call that defines a pair slice, or a slice method over one.
    ///
    /// - `<[T]>::len` is the length word, `is_empty` compares it with 0 and
    ///   `reverse` is `ll_slice_reverse`. `rotate_left` / `rotate_right` are
    ///   `ll_slice_rotate_*` of the pair plus the count. `fill` is
    ///   `ll_slice_buffer_fill_*` of the pair plus the item. `copy_from_slice` is
    ///   `ll_slice_arraycopy` of the destination length. `as_ptr` and
    ///   `as_mut_ptr` are the pointer word.
    /// - `Vec::deref` / `deref_mut` / `as_slice` / `as_mut_slice` and
    ///   `Vec::index(RangeFull)` of a one-word item vec are
    ///   `(ll_vec_items(v), ll_vec_length(v))`. `Vec<PyObjectRef>`
    ///   whole-list views are one `SomeList` word
    ///   ([`Self::try_lower_object_vec_whole_list_view`]); a slice method
    ///   on a mut view splits that header with [`Self::pair_of_vec`] and
    ///   uses the same `ll_slice_*` helpers.
    /// - `slice::from_raw_parts(p, n)` is `(p, n)`.
    /// - `slice::from_ref(p)` / `from_mut(p)` is `(p, 1)`.
    /// - Any other callee returning a pair slice takes the address of a
    ///   one-word length slot as a trailing argument, stores the length
    ///   there and returns the pointer.
    pub(in crate::front::mir) fn lower_pair_call(
        &mut self,
        mir_bb: usize,
        call: CallPayload,
        dest_local: usize,
        target: usize,
    ) -> Result<(), LowerError> {
        let CallFunc::Regular(reg) = &call.func else {
            return Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: pair slice through a dynamic call"
            )));
        };
        let name = regular_call_name_path(reg, self.llbc).unwrap_or_default();
        if self.try_lower_pair_unwrap_or(mir_bb, &call, &name, dest_local, target)? {
            return Ok(());
        }
        let arg_tys: Vec<Option<TyRef>> = call
            .args
            .iter()
            .map(|op| operand_tyref(op).map(clone_tyref))
            .collect();
        let dest_ty = clone_tyref(&call.dest.ty);
        let mut args: Vec<Variable> = Vec::with_capacity(call.args.len() + 1);
        let mut pair_lens: Vec<(usize, Variable)> = Vec::new();
        let host_dict = is_rdict_host_rewritten_call(reg, self.llbc);
        let input_flags = regular_call_fun_decl_id(&reg.kind)
            .and_then(|id| self.llbc.fn_by_id(id))
            .map(|fd| self.pair_or_window_fun_inputs(fd, &reg.generics).0)
            .unwrap_or_default();
        let length_only = matches!(core_slice_inherent_leaf(&name), Some("len" | "is_empty"));
        for op in &call.args {
            let index = args.len();
            if length_only && let Some(len) = self.const_slice_len_word(mir_bb, op) {
                pair_lens.push((index, len.clone()));
                args.push(len);
                continue;
            }
            // `copy_from_slice` is an opaque std helper: its unsubstituted
            // `&[T]` does not set `input_flags`. The dest pair (index /
            // from_raw_parts_mut) is already marked; the source must be
            // populated too (`rlist.py` `ll_listsetslice`).
            let wants_window = input_flags.get(index).copied().unwrap_or(false)
                || (core_slice_inherent_leaf(&name) == Some("copy_from_slice") && index == 1);
            if let Some((ptr, len)) = self.pair_or_window_operand(mir_bb, op)? {
                if host_dict && index != 0 {
                    return Err(LowerError::Unsupported(format!(
                        "bb{mir_bb}: window argument of {name}"
                    )));
                }
                pair_lens.push((index, len));
                args.push(ptr);
            } else if !host_dict
                && input_flags.get(index).copied().unwrap_or(false)
                && operand_tyref(op).is_some_and(|ty| tyref_is_fat_dyn(ty, self.llbc))
                && let Some((ptr, len)) = self.pair_value_operand(mir_bb, op)?
            {
                // Callee formal is a registered fat dyn: pass `{data, metadata}`.
                // A trait-method receiver is not this (`getvtable`).
                pair_lens.push((index, len));
                args.push(ptr);
            } else if !host_dict
                && wants_window
                && self.operand_is_string_byte_view(op)
                && !self.is_wtf8_from_bytes_identity(reg, &dest_ty)
                && !tyref_is_u8_window(&dest_ty, self.llbc)
                && !tyref_is_string_value(&dest_ty, self.llbc)
            {
                let var = self.resolve_operand(mir_bb, op.clone())?;
                let (ptr, len) = self.owner_to_window(mir_bb, var, operand_tyref(op))?;
                pair_lens.push((index, len));
                args.push(self.ensure_window_ccharp(mir_bb, ptr));
            } else if !host_dict && wants_window && self.operand_is_list_view(op) {
                let var = self.resolve_operand(mir_bb, op.clone())?;
                let (ptr, len) = self.emit_list_view_to_window(mir_bb, var)?;
                pair_lens.push((index, len));
                args.push(self.ensure_window_ccharp(mir_bb, ptr));
            } else {
                args.push(self.resolve_operand(mir_bb, op.clone())?);
            }
        }
        // Whole-list `&mut vec` / `&mut vec[..]` of `Vec<PyObjectRef>` is
        // the header word, so it has no length slot. Slice methods on that
        // view (`rotate_left` / `rotate_right`, `copy_from_slice`, ...) and
        // `iter_mut` still walk the item buffer: split the header the way
        // `pair_of_vec` splits a `Vec` (`ll_vec_items` / `ll_vec_length`).
        if !pair_lens.iter().any(|(at, _)| *at == 0)
            && args
                .first()
                .is_some_and(|v| self.var_is_object_vec_header(v))
        {
            let kind = arg_tys
                .first()
                .and_then(Option::as_ref)
                .and_then(|ty| self.pair_slice_kind(ty))
                .unwrap_or(majit_ir::rvec::VecItemKind::Ref);
            let (ptr, len) = self.pair_of_vec(mir_bb, kind, args[0].clone());
            args[0] = ptr;
            pair_lens.insert(0, (0, len));
        }
        let vec_kind = arg_tys
            .first()
            .and_then(Option::as_ref)
            .and_then(|ty| tyref_rust_vec_item_kind(ty, self.llbc));
        let name_segs: Vec<String> = path_segments_respecting_angles(&name);
        let vec_view = rust_vec_slice_view(&name);
        // One-word-item rust-vec header deref / as_slice. `pair_of_vec` is
        // `(ll_vec_items, ll_vec_length)` (`rlist.py` `ll_getitem_fast`).
        // A byte item (`Vec<u8>`) has no helper kind and is the list model.
        let vec_header_view = args.len() == 1
            && vec_kind.is_some()
            && (vec_view.is_some() || is_deref_call(reg, self.llbc));
        let arg_is_range_full = arg_tys
            .get(1)
            .and_then(Option::as_ref)
            .is_some_and(|ty| tyref_to_ast_string(ty, self.llbc) == "RangeFull");
        let arg_is_pair_iter = arg_tys
            .first()
            .and_then(Option::as_ref)
            .is_some_and(|ty| self.pair_iter_kind(ty).is_some());
        // `Iterator::enumerate` / `IntoIterator::into_iter` of a Repeat
        // slice iterator keeps the `(index, items)` words. Binding the
        // adapter as a pair would drop the item pointer (`SliceIter::pair`).
        let enumerate_alias = self.len_shadow[dest_local].is_some()
            && self
                .body
                .locals
                .locals
                .get(dest_local)
                .is_some_and(|loc| tyref_is_object_enumerate_value(&loc.ty, self.llbc))
            && (name.ends_with("::enumerate") || name.ends_with("::into_iter"));
        if enumerate_alias {
            let Some(recv) = operand_local(call.args.first()) else {
                return Err(LowerError::Unsupported(format!(
                    "bb{mir_bb}: enumerate adapter from {name}"
                )));
            };
            let Some(LocalValue::SliceIter { index, items }) =
                self.local_var.get(recv).and_then(|slot| slot.clone())
            else {
                return Err(LowerError::Unsupported(format!(
                    "bb{mir_bb}: enumerate adapter from {name}"
                )));
            };
            self.bind_slice_iter(dest_local, index, items, self.pair_start_of_local(recv));
        } else if self.pair_local_is_iter(dest_local)
            && arg_is_pair_iter
            && name == "core::iter::traits::collect::<Impl>::into_iter"
            && let Some((0, item_ptr)) = pair_lens.first().cloned()
        {
            // The reflexive `into_iter` of an iterator is the iterator.
            let start =
                operand_local(call.args.first()).and_then(|local| self.pair_start_of_local(local));
            self.bind_slice_iter(dest_local, args[0].clone(), item_ptr, start);
        } else if self.pair_local_is_iter(dest_local) {
            // `for x in s` / `s.iter()`: a range iterator over `0..len`
            // with the item pointer beside it.  `for x in &v` over a `Vec`
            // iterates the pair the `Vec` derefs to.
            let vec_pair = match (name.as_str(), vec_kind) {
                ("alloc::vec::<Impl>::into_iter", Some(kind)) if args.len() == 1 => {
                    Some(self.pair_of_vec(mir_bb, kind, args[0].clone()))
                }
                _ => None,
            };
            let from_vec = vec_pair.is_some();
            if let Some((ptr, len)) = vec_pair {
                args[0] = ptr;
                pair_lens = vec![(0, len)];
            }
            let Some((0, len)) = pair_lens.first().cloned() else {
                return Err(LowerError::Unsupported(format!(
                    "bb{mir_bb}: slice iterator from {name}"
                )));
            };
            let dest_fed_from_window = self.body.locals.locals.get(dest_local).is_some_and(|loc| {
                arg_tys
                    .first()
                    .and_then(Option::as_ref)
                    .is_some_and(|recv_ty| recv_feeds_u8_window_iter(recv_ty, &loc.ty, self.llbc))
                    || operand_deref_or_local(call.args.first())
                        .and_then(|recv| self.body.locals.locals.get(recv))
                        .is_some_and(|recv_loc| {
                            recv_feeds_u8_window_iter(&recv_loc.ty, &loc.ty, self.llbc)
                        })
            });
            if !from_vec
                && !matches!(
                    name.as_str(),
                    "core::slice::iter::<Impl>::into_iter"
                        | "core::slice::<Impl>::iter"
                        | "core::slice::<Impl>::iter_mut"
                )
                && !dest_fed_from_window
            {
                return Err(LowerError::Unsupported(format!(
                    "bb{mir_bb}: slice iterator from {name}"
                )));
            }
            let bb_id = self.emit_bb(mir_bb);
            let len_int =
                self.retype_word(mir_bb, len.clone(), &ValueType::Unsigned, &ValueType::Int);
            // `ListIteratorRepr.ll_listiter` starts `index` at 0; the Repeat
            // view's start is a separate coordinate (`rrange.py`
            // `EnumerateIteratorRepr.rtype_next`).
            let view_start = if self.local_is_repeat_view(dest_local) {
                stamp_gcref_gcarray(&args[0]);
                operand_local(call.args.first()).and_then(|local| self.pair_start_of_local(local))
            } else {
                None
            };
            let start = self.emit_int_zero(mir_bb);
            let stop = len_int;
            let range = self.graph.alloc_value_var();
            let iter = self.graph.alloc_value_var();
            let ops = &mut self.graph.block_mut(bb_id).operations;
            ops.push(crate::front::range_iter::range_builtin_call(
                range.clone(),
                start,
                stop,
            ));
            ops.push(crate::front::range_iter::slice_iter_call(
                iter.clone(),
                range,
            ));
            // A byte-window iterator's `start_shadow` carries the window
            // length so a later `fold` in another block still sees it
            // after the source pair is no longer live-in. A Repeat view
            // already has `view_start` in that slot.
            self.bind_slice_iter(
                dest_local,
                iter,
                args[0].clone(),
                view_start.or(Some(len.clone())),
            );
        } else if self.len_shadow[dest_local].is_some()
            && (tyref_is_u8_window(&dest_ty, self.llbc)
                || tyref_is_mut_u8_slice(&dest_ty, self.llbc))
        {
            // A builder byte view whose dest keeps a length shadow is still
            // the built STR (`AbstractStringBuilderRepr.rtype_method_build` /
            // `ll_build`).
            let arg_locals: Vec<Option<usize>> =
                call.args.iter().map(|op| operand_local(Some(op))).collect();
            let built = if call.args.len() == 1 {
                self.builder_identity_string(mir_bb, &arg_locals)?
            } else {
                None
            };
            if let Some(built) = built {
                self.bind_str_source_to_dest(mir_bb, dest_local, built);
            } else if call_dest_is_w1_str_source(&call, self.llbc)
                || call_dest_is_format_str_view(&call, self.llbc, &self.accum)
            {
                let header = if self.is_w_bytes_data(reg) || self.is_w_bytes_block(reg) {
                    let bb_id = self.emit_bb(mir_bb);
                    self.emit_w_bytes_data_str_read(bb_id, args[0].clone())
                } else if self.is_w_str_storage(reg) {
                    let bb_id = self.emit_bb(mir_bb);
                    self.emit_w_str_utf8_read(bb_id, args[0].clone())
                } else {
                    args[0].clone()
                };
                self.bind_str_source_to_dest(mir_bb, dest_local, header);
            } else if vec_header_view {
                let (ptr, len) = self.pair_of_vec(
                    mir_bb,
                    vec_kind.expect("vec_header_view is one-word item kind"),
                    args[0].clone(),
                );
                let ptr = self.ensure_window_ccharp(mir_bb, ptr);
                let owner = args.first().and_then(|v| self.owner_for_window_source(v));
                self.bind_pair_local(mir_bb, dest_local, ptr, len, owner, None);
            } else {
                let (ptr, len) = self.lower_window_dest_call(
                    mir_bb,
                    &name,
                    &args,
                    &arg_tys,
                    &pair_lens,
                    reg,
                    &dest_ty,
                    arg_is_range_full,
                    call.args.first().is_some_and(|op| {
                        operand_is_string_header_chars_ptr(self.body, self.llbc, op)
                    }),
                )?;
                let ptr = if tyref_is_mut_u8_slice(&dest_ty, self.llbc) {
                    self.ccharp_memcopy_operand(mir_bb, ptr)
                } else {
                    self.ensure_window_ccharp(mir_bb, ptr)
                };
                let owner = self
                    .owner_for_window_source(&ptr)
                    .or_else(|| args.first().and_then(|v| self.owner_for_window_source(v)));
                self.bind_pair_local(mir_bb, dest_local, ptr, len, owner, None);
            }
        } else if self.len_shadow[dest_local].is_some() {
            // `<[T; N]>::index(&a, range)` over a raw-buffer array.
            let array_receiver = match (name.as_str(), call.args.first()) {
                (
                    "core::array::<Impl>::index" | "core::array::<Impl>::index_mut",
                    Some(Operand::Copy(place) | Operand::Move(place)),
                ) if args.len() == 2 => self.raw_array_unsize_source(mir_bb, place),
                _ => None,
            };
            let repeat_len = if array_receiver.is_none()
                && name == "core::array::<Impl>::index_mut"
                && args.len() == 2
            {
                operand_local(call.args.first())
                    .and_then(|local| repeat_object_array_len(self.body, self.llbc, local))
            } else {
                None
            };
            let mut repeat_header = None;
            let src_owner = args.first().and_then(|v| self.owner_for_window_source(v));
            let mut range_start = None;
            let vec_index = matches!(rust_vec_std_leaf(&name_segs), Some("index" | "index_mut"));
            let (ptr, len) = match (name.as_str(), vec_kind) {
                _ if let Some((ptr, len, kind)) = array_receiver => {
                    let (ptr, len, _) = self.pair_subslice(
                        mir_bb,
                        kind,
                        ptr,
                        len,
                        &args[1],
                        arg_is_range_full,
                        true,
                        true,
                    )?;
                    (ptr, len)
                }
                // `Repeat` of an object-pointer `[T; N]` is
                // `__array_repeat`: the GcArray itself
                // (`rlist.py` `FixedSizeListRepr.ll_fixed_items`).
                // Items are `(array, index)`, never an integer address.
                ("core::array::<Impl>::index_mut", _) if repeat_len.is_some() => {
                    let len_n = repeat_len.expect("repeat length");
                    let header = args[0].clone();
                    stamp_gcref_gcarray(&header);
                    repeat_header = Some(header.clone());
                    let len = self.emit_const_uint(mir_bb, len_n);
                    let (ptr, len, start) = self.pair_subslice(
                        mir_bb,
                        majit_ir::rvec::VecItemKind::Ref,
                        header,
                        len,
                        &args[1],
                        arg_is_range_full,
                        true,
                        false,
                    )?;
                    range_start = start;
                    (ptr, len)
                }
                // Inherent `alloc::vec::<Impl>::deref` and the trait-impl
                // residual `vec::Vec::<impl Deref<Vec<…>>>::deref` (and
                // `deref_mut` / `as_slice` / `as_mut_slice`) are one view of
                // the same list. `pair_of_vec` is `(ll_vec_items, ll_vec_length)`
                // (`rlist.py` `ll_getitem_fast` reads that list; nothing is copied).
                _ if vec_header_view => self.pair_of_vec(
                    mir_bb,
                    vec_kind.expect("vec_header_view is one-word item kind"),
                    args[0].clone(),
                ),
                (_, Some(kind)) if vec_index && args.len() == 2 => {
                    let (ptr, len) = self.pair_of_vec(mir_bb, kind, args[0].clone());
                    let (ptr, len, _) = self.pair_subslice(
                        mir_bb,
                        kind,
                        ptr,
                        len,
                        &args[1],
                        arg_is_range_full,
                        true,
                        true,
                    )?;
                    (ptr, len)
                }
                ("alloc::vec::<Impl>::index" | "alloc::vec::<Impl>::index_mut", _)
                    if args.len() == 2 && tyref_is_leftover_f1_slice_value(&dest_ty, self.llbc) =>
                {
                    let item_bytes = tyref_f1_shared_slice_item_bytes(&dest_ty, self.llbc)
                        .or_else(|| {
                            tyref_slice_elem(&dest_ty, self.llbc)
                                .and_then(|item| json_ty_byte_size(item, self.llbc))
                        })
                        .ok_or_else(|| {
                            LowerError::Unsupported(format!(
                                "bb{mir_bb}: leftover F1 Vec index without a known item stride"
                            ))
                        })?;
                    let (ptr, len) = self.pair_of_leftover_f1_vec(mir_bb, args[0].clone());
                    self.fat_ref_subslice(
                        mir_bb,
                        ptr,
                        len,
                        &args[1],
                        arg_is_range_full,
                        true,
                        item_bytes,
                    )?
                }
                (_, _)
                    if args.len() == 1
                        && rust_vec_slice_view(&name).is_some()
                        && tyref_is_leftover_f1_slice_value(&dest_ty, self.llbc) =>
                {
                    self.pair_of_leftover_f1_vec(mir_bb, args[0].clone())
                }
                ("core::slice::<Impl>::get" | "core::slice::[v0]::get", _)
                    if args.len() == 2 && matches!(pair_lens.as_slice(), [(0, _)]) =>
                {
                    // `ll_slice_offset` strides by one word, so only a
                    // word-item receiver has a subslice here.
                    let recv_kind = arg_tys[0].as_ref().and_then(|ty| self.pair_slice_kind(ty));
                    let dest_kind = self.option_pair_slice_kind(&dest_ty);
                    let Some(recv_kind) = recv_kind.filter(|kind| dest_kind == Some(*kind)) else {
                        return Err(LowerError::Unsupported(format!(
                            "bb{mir_bb}: pair slice passed to or returned from {name}"
                        )));
                    };
                    let len = pair_lens[0].1.clone();
                    let index_ty = arg_tys
                        .get(1)
                        .and_then(Option::as_ref)
                        .cloned()
                        .or_else(|| {
                            const_operand_tyref(call.args.get(1).expect("range"), self.llbc)
                        });
                    self.pair_get_option(
                        mir_bb,
                        recv_kind,
                        args[0].clone(),
                        len,
                        &args[1],
                        index_ty.as_ref(),
                        arg_is_range_full,
                    )?
                }
                (
                    "core::slice::index::<Impl>::index"
                    | "core::slice::index::<Impl>::index_mut"
                    | "core::ops::index::<Impl>::index"
                    | "core::ops::index::<Impl>::index_mut",
                    _,
                ) if args.len() == 2
                    && (matches!(pair_lens.as_slice(), [(0, _)])
                        || tyref_is_leftover_f1_pair(&dest_ty, self.llbc)
                        || arg_tys[0]
                            .as_ref()
                            .is_some_and(|ty| tyref_is_leftover_f1_pair(ty, self.llbc))) =>
                {
                    let leftover_f1 = tyref_is_leftover_f1_pair(&dest_ty, self.llbc)
                        || arg_tys[0]
                            .as_ref()
                            .is_some_and(|ty| tyref_is_leftover_f1_pair(ty, self.llbc));
                    let (ptr, len) =
                        if let Some((_, len)) = pair_lens.iter().find(|(index, _)| *index == 0) {
                            (args[0].clone(), len.clone())
                        } else {
                            let bb_id = self.emit_bb(mir_bb);
                            match self.fat_component(
                                bb_id,
                                &args[0],
                                crate::model::VecFieldPart::FatLen,
                            ) {
                                Some(len) => (args[0].clone(), len),
                                None if leftover_f1 => {
                                    return Err(LowerError::Unsupported(format!(
                                        "bb{mir_bb}: F1 fat slice index without a pair receiver"
                                    )));
                                }
                                None => {
                                    return Err(LowerError::Unsupported(format!(
                                        "bb{mir_bb}: pair slice passed to or returned from {name}"
                                    )));
                                }
                            }
                        };
                    let recv_ty = arg_tys[0].as_ref();
                    if let Some(kind) = recv_ty.and_then(|ty| self.pair_slice_kind(ty)) {
                        let offset_items = operand_local(call.args.first())
                            .is_none_or(|local| !self.local_is_repeat_view(local));
                        let (ptr, len, start) = self.pair_subslice(
                            mir_bb,
                            kind,
                            ptr,
                            len,
                            &args[1],
                            arg_is_range_full,
                            true,
                            offset_items,
                        )?;
                        range_start = start;
                        (ptr, len)
                    } else if let Some(item_bytes) = recv_ty
                        .and_then(|ty| tyref_f1_shared_slice_item_bytes(ty, self.llbc))
                        .or_else(|| tyref_f1_shared_slice_item_bytes(&dest_ty, self.llbc))
                    {
                        self.fat_ref_subslice(
                            mir_bb,
                            ptr,
                            len,
                            &args[1],
                            arg_is_range_full,
                            true,
                            item_bytes,
                        )?
                    } else {
                        return Err(LowerError::Unsupported(format!(
                            "bb{mir_bb}: F1 fat slice index without a known item stride"
                        )));
                    }
                }
                _ if is_slice_from_ref_name(&name) && args.len() == 1 => {
                    let ptr_ty = arg_tys[0].as_ref().map(|ty| self.value_type_of(ty));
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
                    (ptr, len)
                }
                (
                    "core::slice::raw::from_raw_parts" | "core::slice::raw::from_raw_parts_mut",
                    _,
                ) if args.len() == 2 => {
                    let ptr_ty = arg_tys[0].as_ref().map(|ty| self.value_type_of(ty));
                    let ptr = match ptr_ty {
                        // `s.chars` of a STR lowers to the STR, so the
                        // address of its first character is
                        // `cast_ptr_to_adr(s) + offsetof(STR, 'chars')`.
                        _ if call.args.first().is_some_and(|op| {
                            operand_is_string_header_chars_ptr(self.body, self.llbc, op)
                        }) =>
                        {
                            self.string_chars_address(mir_bb, args[0].clone())
                        }
                        Some(ty @ (ValueType::Int | ValueType::Unsigned)) => {
                            self.retype_word(mir_bb, args[0].clone(), &ty, &ValueType::Unsigned)
                        }
                        // `typed_items_block_items_base(block)` lowers to the
                        // block header (the array descr re-adds `base_size`),
                        // so the item address is
                        // `cast_ptr_to_adr(block) + itemoffsetof(ITEMS, 0)`.
                        Some(ValueType::Ref(_))
                            if operand_local(call.args.first()).is_some_and(|base| {
                                base_traces_to_typed_items_block_accessor(
                                    self.body, base, self.llbc,
                                )
                            }) =>
                        {
                            self.items_block_item_address(
                                mir_bb,
                                args[0].clone(),
                                &[
                                    "majit_rlib",
                                    "lltypesystem",
                                    "rlist",
                                    "TYPED_ITEMS_BLOCK_ITEMS_OFFSET",
                                ],
                            )
                        }
                        // `items_block_items_base(block)` and the string-array
                        // `base()` likewise lower to the `ItemsBlock` header.
                        Some(ValueType::Ref(_))
                            if operand_local(call.args.first())
                                .is_some_and(|base| self.local_is_items_block_header(base)) =>
                        {
                            self.items_block_item_address(
                                mir_bb,
                                args[0].clone(),
                                &["pyre_object", "object_array", "ITEMS_BLOCK_ITEMS_OFFSET"],
                            )
                        }
                        Some(ValueType::Ref(_)) => {
                            self.emit_gen_cast_ptr_to_unsigned(mir_bb, args[0].clone())
                        }
                        None => args[0].clone(),
                        other => {
                            return Err(LowerError::Unsupported(format!(
                                "bb{mir_bb}: from_raw_parts over a {other:?} pointer"
                            )));
                        }
                    };
                    // W3 is only a `u8` window (`tyref_is_u8_window`).
                    // `from_raw_parts` of `*mut i64` / `*mut PyObjectRef`
                    // keeps the window-commit pair `(ptr, n)`. A STR
                    // chars view is CCHARP (`direct_arrayitems`).
                    let data = if tyref_is_u8_window(&dest_ty, self.llbc)
                        || tyref_is_mut_u8_slice(&dest_ty, self.llbc)
                    {
                        self.emit_window_from_raw_parts_ptr(
                            mir_bb,
                            ptr,
                            arg_tys.first().and_then(Option::as_ref),
                        )
                    } else {
                        ptr
                    };
                    (data, args[1].clone())
                }
                _ => {
                    let pair_is_f1 = arg_tys
                        .iter()
                        .flatten()
                        .chain([&dest_ty])
                        .any(|ty| self.is_f1_slice_or_option(ty));
                    let fd =
                        self.pair_callee_decl(mir_bb, reg, &name, &pair_lens, true, pair_is_f1)?;
                    // A `dont_look_inside` method has no generated pair-return
                    // shim (`MethodReceiver`). A free DLI helper takes the
                    // extra length slot the macros emit; a look-inside
                    // callee uses the same slot so `inline_call` sees both
                    // words.
                    if fun_decl_is_dont_look_inside(self.llbc, fd, self.dont_look_inside)
                        && impl_method_owner_for_fundecl(self.llbc, fd).is_some()
                    {
                        return Err(LowerError::Unsupported(format!(
                            "bb{mir_bb}: residual {name} returns a pair slice"
                        )));
                    }
                    let slot = self.emit_return_len_slot(mir_bb, fd);
                    let target_op = self.pair_call_target(
                        mir_bb,
                        reg,
                        &args,
                        &pair_lens,
                        &crate::front::repr_binding::BindingKey::all_one(),
                    )?;
                    let mut call_args = splice_pair_lens(args, pair_lens);
                    call_args.push(slot.clone());
                    let ptr = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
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
                    (ptr, len)
                }
            };
            if crate::front::result_exc::tyref_is_result_of_carrier(
                &dest_ty,
                self.llbc,
                self.static_addrs.error_carrier,
            ) {
                let suffix = crate::front::result_exc::tyref_result_instantiation_suffix(
                    &dest_ty,
                    self.llbc,
                    self.tombstoned_leaves,
                );
                self.result_exc_call_results.push(
                    crate::front::result_exc::ResultExcCall::new(
                        ptr.clone(),
                        suffix,
                        ValueType::Unsigned,
                    )
                    .with_ok_len(len.clone()),
                );
            }
            let owner = self
                .owner_for_window_source(&ptr)
                .or(src_owner)
                .or(repeat_header);
            let view_start = if self.local_is_repeat_view(dest_local) {
                self.combine_repeat_view_start(
                    mir_bb,
                    operand_local(call.args.first()),
                    range_start,
                )
            } else {
                None
            };
            self.bind_pair_local(mir_bb, dest_local, ptr, len, owner, view_start);
        } else {
            let Some((0, len)) = pair_lens.first().cloned() else {
                return Err(LowerError::Schema(format!(
                    "bb{mir_bb}: slice method {name} without a pair receiver"
                )));
            };
            let mut_u8_recv = arg_tys
                .first()
                .and_then(Option::as_ref)
                .is_some_and(|ty| tyref_is_mut_u8_slice(ty, self.llbc));
            if mut_u8_recv && !pair_method_has_mut_u8_handler(&name) {
                return Err(LowerError::Schema(format!(
                    "bb{mir_bb}: {name} has no mut-u8 pair handler"
                )));
            }
            let recv_local = operand_deref_or_local(call.args.first());
            let repeat_recv = recv_local.is_some_and(|local| self.local_is_repeat_view(local));
            if repeat_recv {
                let raw_items_addr = matches!(
                    core_slice_inherent_leaf(&name),
                    Some(
                        "as_ptr"
                            | "as_mut_ptr"
                            | "reverse"
                            | "rotate_left"
                            | "rotate_right"
                            | "fill"
                            | "contains"
                            | "copy_from_slice"
                    )
                ) || name == "alloc::slice::<Impl>::to_vec";
                if raw_items_addr {
                    return Err(LowerError::Unsupported(format!(
                        "bb{mir_bb}: {name} of a Repeat GC array: no raw address into a GC array (`FixedSizeListRepr` / `ll_fixed_items`)"
                    )));
                }
            }
            let stride_kind = arg_tys
                .first()
                .and_then(Option::as_ref)
                .and_then(|ty| self.pair_slice_kind(ty));
            let result = match name.as_str() {
                "core::slice::<Impl>::len" | "core::slice::[v0]::len" => len,
                "core::slice::<Impl>::is_empty" | "core::slice::[v0]::is_empty" => {
                    // `operation.py` `PureOperation.constfold`: the length
                    // of a constant is a constant, and so is its
                    // comparison with 0.
                    let kind = if let Some(items) = self.unique_int_const_of(&len) {
                        OpKind::ConstBool(items == 0)
                    } else {
                        OpKind::BinOp {
                            op: "eq".to_string(),
                            lhs: len,
                            rhs: self.emit_const_uint(mir_bb, 0),
                            result_ty: self.value_type_of(&dest_ty),
                        }
                    };
                    let bb_id = self.emit_bb(mir_bb);
                    let res = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(res.clone()),
                        kind,
                    });
                    res
                }
                "core::slice::<Impl>::reverse" => {
                    let recv_ty = arg_tys[0].as_ref().expect("pair receiver");
                    // CHAR window reverse is `ll_slice_reverse_u8`
                    // (`rlist.py` `ll_reverse` of a byte list). `u8` is not
                    // a [`PAIR_SLICE_ITEM_KINDS`] item, so the word-item
                    // `ll_slice_reverse_*` row does not apply.
                    let helper = if tyref_is_mut_u8_slice(recv_ty, self.llbc)
                        || tyref_is_u8_window(recv_ty, self.llbc)
                    {
                        majit_ir::rvec::SLICE_REVERSE_U8
                    } else {
                        let kind = stride_kind.ok_or_else(|| {
                            LowerError::Unsupported(format!(
                                "bb{mir_bb}: {name} of a non-word pair slice"
                            ))
                        })?;
                        majit_ir::rvec::slice_helper_path(majit_ir::rvec::SliceOp::Reverse, kind)
                    };
                    self.emit_path_call(mir_bb, helper, vec![args[0].clone(), len], ValueType::Void)
                }
                "core::slice::<Impl>::rotate_left" | "core::slice::<Impl>::rotate_right" => {
                    let kind = stride_kind.ok_or_else(|| {
                        LowerError::Unsupported(format!(
                            "bb{mir_bb}: {name} of a non-word pair slice"
                        ))
                    })?;
                    let Some(count) = args.get(1).cloned() else {
                        return Err(LowerError::Schema(format!(
                            "bb{mir_bb}: {name} without a count"
                        )));
                    };
                    let op = if name == "core::slice::<Impl>::rotate_left" {
                        majit_ir::rvec::SliceOp::RotateLeft
                    } else {
                        majit_ir::rvec::SliceOp::RotateRight
                    };
                    self.emit_path_call(
                        mir_bb,
                        majit_ir::rvec::slice_helper_path(op, kind),
                        vec![args[0].clone(), len, count],
                        ValueType::Void,
                    )
                }
                // `rgc.ll_arrayfill` of the pair.
                "core::slice::<Impl>::fill" => {
                    let kind = stride_kind.ok_or_else(|| {
                        LowerError::Unsupported(format!(
                            "bb{mir_bb}: {name} of a non-word pair slice"
                        ))
                    })?;
                    let Some(item) = args.get(1).cloned() else {
                        return Err(LowerError::Schema(format!(
                            "bb{mir_bb}: {name} without an item"
                        )));
                    };
                    self.emit_path_call(
                        mir_bb,
                        majit_ir::rvec::slice_helper_path(
                            majit_ir::rvec::SliceOp::BufferFill,
                            kind,
                        ),
                        vec![args[0].clone(), len, item],
                        ValueType::Void,
                    )
                }
                "core::slice::<Impl>::copy_from_slice" | "core::slice::[v0]::copy_from_slice" => {
                    let recv_ty = arg_tys[0].as_ref().expect("pair receiver");
                    let Some(src_ptr) = args.get(1).cloned() else {
                        return Err(LowerError::Schema(format!(
                            "bb{mir_bb}: copy_from_slice without a source slice"
                        )));
                    };
                    let src_ty = arg_tys.get(1).and_then(Option::as_ref);
                    let (src_ptr, src_len) = if let Some(src_len) = pair_lens
                        .iter()
                        .find(|(at, _)| *at == 1)
                        .map(|(_, src_len)| src_len.clone())
                    {
                        (src_ptr, src_len)
                    } else if src_ty.is_some_and(|ty| {
                        tyref_is_u8_list(ty, self.llbc) || tyref_is_u8_window(ty, self.llbc)
                    }) || self.list_view_local_of_var(&src_ptr).is_some()
                    {
                        // A W2 `Vec<u8>` / list-view `&[u8]` source is the
                        // `{ptr, len}` window at this use (`rgc.ll_arraycopy`
                        // / `rlist.py` `ll_listsetslice`). Opaque
                        // `copy_from_slice` keeps unsubstituted `&[T]`
                        // formals, so the arg loop does not convert it.
                        self.owner_to_window(mir_bb, src_ptr, src_ty)?
                    } else {
                        return Err(LowerError::Schema(format!(
                            "bb{mir_bb}: copy_from_slice source is not a pair slice"
                        )));
                    };
                    let same_len = self.emit_uint_binop(mir_bb, "eq", src_len, len.clone());
                    let carried =
                        self.fork_in_bounds(mir_bb, same_len, &[src_ptr, args[0].clone(), len])?;
                    let src_ptr = carried[0].clone();
                    let dest_ptr = carried[1].clone();
                    let dst_len = carried[2].clone();
                    let zero = self.emit_const_uint(mir_bb, 0);
                    // CHAR window copy is `ll_slice_arraycopy_u8`
                    // (`rffi.ptradd` / `rgc.ll_arraycopy` /
                    // `rlist.py` `ll_listsetslice`). `u8` is not a
                    // [`PAIR_SLICE_ITEM_KINDS`] item, so the word-item
                    // `ll_slice_arraycopy_*` row does not apply. The
                    // window data word is Int-kind `CCHARP`;
                    // `rgc.ll_arraycopy` is the list-header Ref form.
                    let helper = if tyref_is_mut_u8_slice(recv_ty, self.llbc)
                        || tyref_is_u8_window(recv_ty, self.llbc)
                    {
                        majit_ir::rvec::SLICE_ARRAYCOPY_U8
                    } else {
                        let kind = stride_kind.ok_or_else(|| {
                            LowerError::Unsupported(format!(
                                "bb{mir_bb}: {name} of a non-word pair slice"
                            ))
                        })?;
                        majit_ir::rvec::slice_helper_path(majit_ir::rvec::SliceOp::ArrayCopy, kind)
                    };
                    self.emit_path_call(
                        mir_bb,
                        helper,
                        vec![src_ptr, dest_ptr, zero.clone(), zero, dst_len],
                        ValueType::Void,
                    )
                }
                "core::slice::<Impl>::as_ptr"
                | "core::slice::[v0]::as_ptr"
                | "core::slice::<Impl>::as_mut_ptr"
                | "core::slice::[v0]::as_mut_ptr" => {
                    let first_ty = arg_tys.first().and_then(Option::as_ref);
                    if is_as_view_noop(self.llbc, &reg, first_ty, &dest_ty) {
                        args[0].clone()
                    } else {
                        let data = self.slice_as_ptr_word(mir_bb, &dest_ty, args[0].clone(), false);
                        self.stamp_pair_window_as_ptr_ccharp(&dest_ty, &data);
                        data
                    }
                }
                "core::slice::index::<Impl>::index"
                | "core::slice::index::<Impl>::index_mut"
                | "core::ops::index::<Impl>::index"
                | "core::ops::index::<Impl>::index_mut"
                    if args.len() == 2 =>
                {
                    let recv_ty = arg_tys[0].as_ref().expect("pair receiver");
                    if let Some(one_word) = pair_slice_one_word_copy_struct_item(recv_ty, self.llbc)
                    {
                        let item_tyref = pair_slice_item_tyref(recv_ty, self.llbc)
                            .expect("one-word pair slice has an item TyRef");
                        let kind = self.pair_slice_kind(recv_ty).expect("pair receiver");
                        if name.ends_with("index_mut") {
                            let addr = self.emit_path_call(
                                mir_bb,
                                majit_ir::rvec::slice_helper_path(
                                    majit_ir::rvec::SliceOp::GetAddr,
                                    kind,
                                ),
                                vec![args[0].clone(), len, args[1].clone()],
                                ValueType::Unsigned,
                            );
                            self.local_var[dest_local] = Some(LocalValue::ItemAddr(addr.clone()));
                            addr
                        } else {
                            let (ptr, index) = self.guard_item_index(
                                mir_bb,
                                len,
                                args[0].clone(),
                                args[1].clone(),
                            )?;
                            let helper_ty = Self::pair_helper_item_ty(kind);
                            let word = self.emit_path_call(
                                mir_bb,
                                majit_ir::rvec::slice_helper_path(
                                    majit_ir::rvec::SliceOp::GetItem,
                                    kind,
                                ),
                                vec![ptr, index],
                                helper_ty,
                            );
                            self.wrap_one_word_struct_item(mir_bb, word, &one_word, &item_tyref)?
                        }
                    } else {
                        // Scalar `s[i]` of a window is `&u8` at `data + i`
                        // after `index < len` (`ll_getitem_nonneg`). Leftover
                        // F1 `&[T]` is `data + i*sizeof(T)` (`jtransform.py`
                        // `rewrite_op_direct_ptradd`; `rlist.py`
                        // `ll_getitem_fast`).
                        let (ptr, index) =
                            self.guard_item_index(mir_bb, len, args[0].clone(), args[1].clone())?;
                        if let Some(item_bytes) =
                            tyref_f1_shared_slice_item_bytes(recv_ty, self.llbc)
                                .filter(|_| tyref_is_leftover_f1_pair(recv_ty, self.llbc))
                        {
                            self.leftover_f1_item_ptr_add(mir_bb, ptr, index, item_bytes)
                        } else {
                            self.window_ptr_add(mir_bb, ptr, index)
                        }
                    }
                }
                "core::slice::<Impl>::contains" => {
                    let item_ty = arg_tys[1]
                        .as_ref()
                        .and_then(|ty| {
                            tyref_ref_pointee_value_type(
                                ty,
                                self.llbc,
                                self.tombstoned_leaves,
                                self.gc_struct_ids,
                                &self.raw_alloc_flavor_structs,
                                self.struct_fields,
                            )
                        })
                        .ok_or_else(|| {
                            LowerError::Unsupported(format!(
                                "bb{mir_bb}: slice contains of a non-reference item"
                            ))
                        })?;
                    let dest_ty = self.value_type_of(&dest_ty);
                    if arg_tys[0].as_ref().is_some_and(|ty| {
                        tyref_is_shared_u8_slice(ty, self.llbc)
                            || tyref_is_bare_u8_slice(ty, self.llbc)
                    }) || stride_kind.is_none()
                    {
                        // Byte stride (`rlist.py` `ll_listcontains` over
                        // `Array(Char)`). The Int helper uses word stride.
                        // A missing one-word kind is the origin `Vec<u8>`
                        // view; Charon's stored slice ty may not parse.
                        let item = self.retype_word(
                            mir_bb,
                            args[1].clone(),
                            &item_ty,
                            &ValueType::Unsigned,
                        );
                        self.emit_path_call(
                            mir_bb,
                            majit_ir::rvec::SLICE_CONTAINS_C,
                            vec![args[0].clone(), len, item],
                            dest_ty,
                        )
                    } else {
                        let kind =
                            self.pair_slice_kind(arg_tys[0].as_ref().expect("pair receiver"));
                        let kind = kind.ok_or_else(|| {
                            LowerError::Unsupported(format!(
                                "bb{mir_bb}: slice contains of a non-word pair"
                            ))
                        })?;
                        let helper_ty = Self::pair_helper_item_ty(kind);
                        let item = if let Some(one_word) = arg_tys[0]
                            .as_ref()
                            .and_then(|ty| pair_slice_one_word_copy_struct_item(ty, self.llbc))
                        {
                            self.unwrap_one_word_struct_item(mir_bb, args[1].clone(), &one_word)
                        } else {
                            self.retype_word(mir_bb, args[1].clone(), &item_ty, &helper_ty)
                        };
                        self.emit_path_call(
                            mir_bb,
                            majit_ir::rvec::slice_helper_path(
                                majit_ir::rvec::SliceOp::Contains,
                                kind,
                            ),
                            vec![args[0].clone(), len, item],
                            dest_ty,
                        )
                    }
                }
                "alloc::slice::<Impl>::to_vec" => {
                    let kind = stride_kind.ok_or_else(|| {
                        LowerError::Unsupported(format!(
                            "bb{mir_bb}: {name} of a non-word pair slice"
                        ))
                    })?;
                    let item = tyref_rust_vec_item_spelling(&dest_ty, self.llbc);
                    let signed_word = matches!(item.as_deref(), Some("isize" | "i64"));
                    let result = self.emit_path_call(
                        mir_bb,
                        majit_ir::rvec::slice_to_vec_helper_path(kind, signed_word),
                        vec![args[0].clone(), len],
                        self.value_type_of(&dest_ty),
                    );
                    stamp_rust_vec_header(
                        &result,
                        &dest_ty,
                        self.llbc,
                        self.struct_fields,
                        &self.struct_layouts,
                    );
                    result
                }
                "core::slice::<Impl>::swap" if repeat_recv => {
                    let idx_a = args.get(1).cloned().ok_or_else(|| {
                        LowerError::Schema(format!("bb{mir_bb}: {name} without indexes"))
                    })?;
                    let idx_b = args.get(2).cloned().ok_or_else(|| {
                        LowerError::Schema(format!("bb{mir_bb}: {name} without indexes"))
                    })?;
                    let recv = recv_local.expect("repeat receiver");
                    let idx_a = self.repeat_backing_index(mir_bb, recv, idx_a);
                    let idx_b = self.repeat_backing_index(mir_bb, recv, idx_b);
                    let item_ty = ValueType::Ref(None);
                    let item_a = self.emit_repeat_array_read(
                        mir_bb,
                        args[0].clone(),
                        idx_a.clone(),
                        &item_ty,
                    );
                    let item_b = self.emit_repeat_array_read(
                        mir_bb,
                        args[0].clone(),
                        idx_b.clone(),
                        &item_ty,
                    );
                    self.emit_repeat_array_write(mir_bb, args[0].clone(), idx_a, item_b, &item_ty);
                    self.emit_repeat_array_write(mir_bb, args[0].clone(), idx_b, item_a, &item_ty);
                    let bb_id = self.emit_bb(mir_bb);
                    self.emit_unit(bb_id)
                }
                "core::slice::<Impl>::first"
                | "core::slice::[v0]::first"
                | "core::slice::<Impl>::last"
                | "core::slice::[v0]::last"
                | "core::slice::<Impl>::get"
                | "core::slice::[v0]::get"
                | "core::slice::<Impl>::first_mut"
                | "core::slice::<Impl>::last_mut"
                | "core::slice::<Impl>::get_mut"
                | "core::slice::[v0]::get_mut" => {
                    let leaf = core_slice_inherent_leaf(&name);
                    let index = match leaf {
                        Some("first" | "first_mut") => self.emit_const_uint(mir_bb, 0),
                        Some("last" | "last_mut") => {
                            // `len - 1` wraps to the largest index for an
                            // empty slice, which is out of bounds.
                            let one = self.emit_const_uint(mir_bb, 1);
                            let index = self
                                .graph
                                .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                            let bb_id = self.emit_bb(mir_bb);
                            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                                result: Some(index.clone()),
                                kind: OpKind::BinOp {
                                    op: "sub".to_string(),
                                    lhs: len.clone(),
                                    rhs: one,
                                    result_ty: ValueType::Unsigned,
                                },
                            });
                            index
                        }
                        _ => args.get(1).cloned().ok_or_else(|| {
                            LowerError::Schema(format!("bb{mir_bb}: {name} without an index"))
                        })?,
                    };
                    if repeat_recv {
                        let recv = recv_local.expect("repeat receiver");
                        let payload_ty =
                            crate::front::result_exc::tyref_option_payload(&dest_ty, self.llbc)
                                .ok_or_else(|| {
                                    LowerError::Unsupported(format!(
                                        "bb{mir_bb}: Repeat {name} dest is not Option<&T>"
                                    ))
                                })?;
                        let mutable = matches!(leaf, Some("first_mut" | "last_mut" | "get_mut"));
                        self.emit_repeat_view_option_item(
                            mir_bb,
                            recv,
                            args[0].clone(),
                            len,
                            index,
                            &payload_ty,
                            mutable,
                        )?
                    } else if matches!(leaf, Some("first_mut" | "last_mut" | "get_mut")) {
                        return Err(LowerError::Schema(format!(
                            "bb{mir_bb}: {name} is not a pair slice method"
                        )));
                    } else if let Some(one_word) = arg_tys[0]
                        .as_ref()
                        .and_then(|ty| pair_slice_one_word_copy_struct_item(ty, self.llbc))
                    {
                        let recv_ty = arg_tys[0].as_ref().expect("pair receiver");
                        let item_tyref = pair_slice_item_tyref(recv_ty, self.llbc)
                            .expect("one-word pair slice has an item TyRef");
                        let kind = self.pair_slice_kind(recv_ty).expect("pair receiver");
                        let (ptr, index) =
                            self.guard_item_index(mir_bb, len, args[0].clone(), index)?;
                        let helper_ty = Self::pair_helper_item_ty(kind);
                        let word = self.emit_path_call(
                            mir_bb,
                            majit_ir::rvec::slice_helper_path(
                                majit_ir::rvec::SliceOp::GetItem,
                                kind,
                            ),
                            vec![ptr, index],
                            helper_ty,
                        );
                        self.wrap_one_word_struct_item(mir_bb, word, &one_word, &item_tyref)?
                    } else {
                        let kind = stride_kind.ok_or_else(|| {
                            LowerError::Unsupported(format!(
                                "bb{mir_bb}: {name} of a non-word pair slice"
                            ))
                        })?;
                        let addr = self.emit_path_call(
                            mir_bb,
                            majit_ir::rvec::slice_helper_path(
                                majit_ir::rvec::SliceOp::GetAddr,
                                kind,
                            ),
                            vec![args[0].clone(), len, index],
                            ValueType::Unsigned,
                        );
                        self.local_var[dest_local] = Some(LocalValue::ItemAddr(addr.clone()));
                        addr
                    }
                }
                _ => {
                    return Err(LowerError::Schema(format!(
                        "bb{mir_bb}: {name} is not a pair slice method"
                    )));
                }
            };
            if !matches!(
                self.local_var
                    .get(dest_local)
                    .and_then(|slot| slot.as_ref()),
                Some(LocalValue::ItemAddr(_))
            ) {
                self.local_var[dest_local] = Some(LocalValue::One(result));
            }
        }
        let bb_id = self.emit_bb(mir_bb);
        let target_bb = self.block_id[target];
        let link_args = self.edge_args(mir_bb, target)?;
        self.graph.set_goto(bb_id, target_bb, link_args);
        Ok(())
    }

    /// `&s[range]` over pair `(ptr, len)`: `(ptr + start, end - start)`.
    ///
    /// `checked` panics when the range is outside the slice. `RangeFull` is
    /// the whole slice. `RangeTo` panics when `end > len` and does not move
    /// the pointer. `RangeFrom` panics when `start > len`. `Range` panics
    /// when `start > end` or `end > len`. `start == end == len` is in bounds.
    /// `slice.get` passes `checked = false` and selects a null pointer.
    ///
    /// `offset_items` is the raw-buffer path (`ll_slice_offset`). A Repeat
    /// GC array keeps the array pointer (`FixedSizeListRepr`); the iterator
    /// carries the start index (`ListIteratorRepr`).
    pub(in crate::front::mir) fn pair_subslice(
        &mut self,
        mir_bb: usize,
        kind: majit_ir::rvec::VecItemKind,
        ptr: Variable,
        len: Variable,
        range: &Variable,
        range_is_full: bool,
        checked: bool,
        offset_items: bool,
    ) -> Result<(Variable, Variable, Option<Variable>), LowerError> {
        if range_is_full {
            return Ok((ptr, len, None));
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
                "bb{mir_bb}: pair subslice by a range this body did not build"
            )));
        };
        let Some(start) = start else {
            if !checked {
                return Ok((ptr, end, None));
            }
            let in_bounds = self.emit_uint_binop(mir_bb, "le", end.clone(), len);
            let carried = self.fork_in_bounds(mir_bb, in_bounds, &[ptr, end])?;
            return Ok((carried[0].clone(), carried[1].clone(), None));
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
        let ptr = if offset_items && !var_is_gcarray_ptr(&ptr) {
            self.emit_path_call(
                mir_bb,
                majit_ir::rvec::slice_helper_path(majit_ir::rvec::SliceOp::Offset, kind),
                vec![ptr, start.clone()],
                ValueType::Unsigned,
            )
        } else {
            ptr
        };
        let len = self.emit_uint_binop(mir_bb, "sub", end, start.clone());
        Ok((ptr, len, Some(start)))
    }

    /// Item kind of `Option<&[T]>` / `Option<&mut [T]>` when `&[T]` is a pair.
    pub(in crate::front::mir) fn option_pair_slice_kind(
        &self,
        ty: &TyRef,
    ) -> Option<majit_ir::rvec::VecItemKind> {
        tyref_option_pair_slice_item_kind(ty, self.llbc)
    }

    /// `Option<&[T]>` / Charon `Option<[T]>` whose intern is the nullable
    /// list (`project_struct_field_type` Option arm). Includes non-word
    /// items such as `[u32]`; the payload must resolve to a slice behind
    /// its reference (`tyref_strips_to_slice`). The u8 window and
    /// `Vec`/`VecDeque` stay out.
    pub(in crate::front::mir) fn option_nullable_list_slice(&self, ty: &TyRef) -> bool {
        if tyref_is_option_of_shared_u8_slice(ty, self.llbc) {
            return false;
        }
        let Some(payload) = crate::front::result_exc::tyref_option_payload(ty, self.llbc) else {
            return false;
        };
        !tyref_is_shared_u8_slice(&payload, self.llbc)
            && !tyref_is_bare_u8_slice(&payload, self.llbc)
            && tyref_strips_to_slice(&payload, self.llbc)
    }

    /// Item kind of `Result<&[T], PyError>` when the Ok payload is a pair.
    pub(in crate::front::mir) fn result_pair_slice_kind(
        &self,
        ty: &TyRef,
    ) -> Option<majit_ir::rvec::VecItemKind> {
        tyref_result_pair_slice_item_kind(ty, self.llbc, self.static_addrs.error_carrier)
    }

    /// `(ptr, len)` of an `Option<&[T]>` operand carried as a pair, `None`
    /// when `op` is not that option.
    pub(in crate::front::mir) fn option_pair_operand(
        &mut self,
        mir_bb: usize,
        op: &Operand,
    ) -> Result<Option<(Variable, Variable)>, LowerError> {
        let place = match op {
            Operand::Copy(place) | Operand::Move(place) => place,
            Operand::Const(_) => return Ok(None),
        };
        if self.option_pair_slice_kind(&place.ty).is_none() {
            return Ok(None);
        }
        match self.pair_place_parts(mir_bb, place)? {
            Some(parts) => Ok(Some(parts)),
            None => Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: pair slice read through a projection"
            ))),
        }
    }

    /// `slice.get(range)` into `Option<&[T]>`: `None` is a null item pointer.
    /// The in-bounds pair is [`Self::pair_subslice`]; both words are then
    /// kept only when `start <= end && end <= len`.
    pub(in crate::front::mir) fn pair_get_option(
        &mut self,
        mir_bb: usize,
        kind: majit_ir::rvec::VecItemKind,
        ptr: Variable,
        len: Variable,
        range: &Variable,
        index_ty: Option<&TyRef>,
        range_is_full: bool,
    ) -> Result<(Variable, Variable), LowerError> {
        let spelling = index_ty
            .map(|ty| tyref_to_ast_string(ty, self.llbc))
            .unwrap_or_default();
        let zero = self.emit_const_uint(mir_bb, 0);
        let (start, end) = if range_is_full || spelling == "RangeFull" {
            (zero.clone(), len.clone())
        } else if spelling == "RangeFrom<usize>" {
            let start = self
                .slice_index_rangefrom_sites
                .iter()
                .find(|site| site.range_result == *range)
                .map(|site| site.start.clone())
                .ok_or_else(|| {
                    LowerError::Unsupported(format!(
                        "bb{mir_bb}: pair subslice by a range this body did not build"
                    ))
                })?;
            (start, len.clone())
        } else if spelling == "RangeTo<usize>" {
            let end = self
                .slice_index_rangeto_sites
                .iter()
                .find(|site| site.range_result == *range)
                .map(|site| site.end.clone())
                .ok_or_else(|| {
                    LowerError::Unsupported(format!(
                        "bb{mir_bb}: pair subslice by a range this body did not build"
                    ))
                })?;
            (zero.clone(), end)
        } else if spelling == "Range<usize>" {
            let site = self
                .slice_index_range_sites
                .iter()
                .find(|site| site.range_result == *range)
                .ok_or_else(|| {
                    LowerError::Unsupported(format!(
                        "bb{mir_bb}: pair subslice by a range this body did not build"
                    ))
                })?;
            (site.start.clone(), site.end.clone())
        } else {
            return Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: pair slice passed to or returned from core::slice::<Impl>::get"
            )));
        };
        let start_le_end = self.emit_uint_binop(mir_bb, "le", start, end.clone());
        let end_le_len = self.emit_uint_binop(mir_bb, "le", end, len.clone());
        let in_bounds = self.emit_uint_binop(mir_bb, "bitand", start_le_end, end_le_len);
        let full = range_is_full || spelling == "RangeFull";
        let offset_items = !var_is_gcarray_ptr(&ptr);
        let (sub_ptr, sub_len, _) =
            self.pair_subslice(mir_bb, kind, ptr, len, range, full, false, offset_items)?;
        let ptr = self.emit_uint_select(mir_bb, in_bounds.clone(), sub_ptr, zero.clone());
        let len = self.emit_uint_select(mir_bb, in_bounds, sub_len, zero);
        Ok((ptr, len))
    }

    /// `unwrap_or` on an `Option<&[T]>` pair: both words of the option when
    /// its item pointer is non-null, otherwise both words of the default.
    /// Pointer and length are selected arithmetically; the GC owner is
    /// selected with the same runtime `is_some` via [`Self::select_gc_join`]
    /// (`rffi.get_raw_address_of_string` / `rbuiltin.rtype_keepalive_until_here`).
    pub(in crate::front::mir) fn try_lower_pair_unwrap_or(
        &mut self,
        mir_bb: usize,
        call: &CallPayload,
        name: &str,
        dest_local: usize,
        target: usize,
    ) -> Result<bool, LowerError> {
        if name != "core::option::<Impl>::unwrap_or"
            || call.args.len() != 2
            || self.len_shadow[dest_local].is_none()
        {
            return Ok(false);
        }
        let dest_is_u8 = tyref_is_u8_window(&call.dest.ty, self.llbc)
            || self
                .body
                .locals
                .locals
                .get(dest_local)
                .is_some_and(|loc| tyref_is_u8_window(&loc.ty, self.llbc));
        let dest_kind = self.pair_slice_kind(&call.dest.ty);
        if dest_kind.is_none() && !dest_is_u8 {
            return Ok(false);
        }
        let opt_ty = operand_tyref(&call.args[0]).map(clone_tyref);
        if dest_is_u8 {
            if !opt_ty
                .as_ref()
                .is_some_and(|ty| tyref_is_u8_window(ty, self.llbc))
            {
                return Ok(false);
            }
        } else {
            let Some(opt_kind) = opt_ty
                .as_ref()
                .and_then(|ty| self.option_pair_slice_kind(ty))
            else {
                return Ok(false);
            };
            if Some(opt_kind) != dest_kind {
                return Ok(false);
            }
        }
        let pair_msg = format!("bb{mir_bb}: pair slice passed to or returned from {name}");
        let (opt_ptr, opt_len) = if dest_is_u8 {
            self.window_operand(mir_bb, &call.args[0])?
                .ok_or_else(|| LowerError::Unsupported(pair_msg.clone()))?
        } else {
            self.option_pair_operand(mir_bb, &call.args[0])?
                .ok_or_else(|| LowerError::Unsupported(pair_msg.clone()))?
        };
        let (def_ptr, def_len) = if dest_is_u8 {
            self.window_operand(mir_bb, &call.args[1])?
                .ok_or_else(|| LowerError::Unsupported(pair_msg.clone()))?
        } else {
            let (ptr, len, def_kind) = self
                .pair_operand(mir_bb, &call.args[1])?
                .ok_or_else(|| LowerError::Unsupported(pair_msg.clone()))?;
            if Some(def_kind) != dest_kind {
                return Err(LowerError::Unsupported(pair_msg));
            }
            (ptr, len)
        };
        let zero = self.emit_const_uint(mir_bb, 0);
        let is_some = self.emit_uint_binop(mir_bb, "ne", opt_ptr.clone(), zero);
        let mut ptr =
            self.emit_uint_select(mir_bb, is_some.clone(), opt_ptr.clone(), def_ptr.clone());
        let mut len = self.emit_uint_select(mir_bb, is_some.clone(), opt_len, def_len);
        let opt_owner = self
            .owner_for_window_source(&opt_ptr)
            .unwrap_or_else(|| self.emit_gc_null(mir_bb));
        let def_owner = self
            .owner_for_window_source(&def_ptr)
            .unwrap_or_else(|| self.emit_gc_null(mir_bb));
        let head = self.emit_bb(mir_bb);
        let opt_owner = self.bind_array_view_len_in_block(head, opt_owner);
        let def_owner = self.bind_array_view_len_in_block(head, def_owner);
        let owner = if opt_owner == def_owner {
            opt_owner
        } else {
            let (owner, carried) =
                self.select_gc_join(mir_bb, is_some, opt_owner, def_owner, &[ptr, len])?;
            ptr = carried[0].clone();
            len = carried[1].clone();
            owner
        };
        self.bind_pair_local(mir_bb, dest_local, ptr, len, Some(owner), None);
        let bb_id = self.emit_bb(mir_bb);
        let target_bb = self.block_id[target];
        let link_args = self.edge_args(mir_bb, target)?;
        self.graph.set_goto(bb_id, target_bb, link_args);
        Ok(true)
    }

    /// `(ll_vec_items(v), ll_vec_length(v))`: the pair a `Vec` derefs to.
    pub(in crate::front::mir) fn pair_of_vec(
        &mut self,
        mir_bb: usize,
        kind: majit_ir::rvec::VecItemKind,
        vec: Variable,
    ) -> (Variable, Variable) {
        let ptr = self.emit_path_call(
            mir_bb,
            majit_ir::rvec::vec_helper_path(majit_ir::rvec::VecOp::Items, kind),
            vec![vec.clone()],
            ValueType::Unsigned,
        );
        let len = self.emit_path_call(
            mir_bb,
            majit_ir::rvec::vec_helper_path(majit_ir::rvec::VecOp::Length, kind),
            vec![vec],
            ValueType::Int,
        );
        let len = self.retype_word(mir_bb, len, &ValueType::Int, &ValueType::Unsigned);
        (ptr, len)
    }

    /// Header word of a native `{cap, ptr, len}` `Vec`: `cast_ptr_to_int`
    /// then `r_uint` (`pair_rustvec_integer_convert_from_to` / `gen_cast`).
    pub(in crate::front::mir) fn native_vec_header_word(
        &mut self,
        mir_bb: usize,
        vec: Variable,
    ) -> Variable {
        let bb_id = self.emit_bb(mir_bb);
        let signed = push_cast_ptr_to_int(&mut self.graph, bb_id, vec);
        push_r_uint(&mut self.graph, bb_id, signed)
    }

    /// `(ll_vec_as_ptr, ll_vec_as_len)` of a kind-None native Vec
    /// (`rlist.py` `ll_items` / `ll_length`, `rrustvec.rs`
    /// `RustVecRepr::rtype_len` `kind.is_none()`). Byte windows wrap the
    /// items word as `CCHARP` (`rlist.py` `ll_items`, `rgc.py`
    /// `ll_nonmovable_raw_ptr_for_resizable_list`).
    pub(in crate::front::mir) fn pair_of_native_vec(
        &mut self,
        mir_bb: usize,
        vec: Variable,
        wrap_ccharp: bool,
    ) -> (Variable, Variable) {
        let header = self.native_vec_header_word(mir_bb, vec);
        let ptr = self.emit_path_call(
            mir_bb,
            &rust_vec_as_ptr_helper_segments().join("::"),
            vec![header.clone()],
            ValueType::Unsigned,
        );
        let ptr = if wrap_ccharp {
            let bb_id = self.emit_bb(mir_bb);
            emit_cast_int_to_ccharp(&mut self.graph, bb_id, ptr)
        } else {
            ptr
        };
        let len = self.emit_native_vec_as_len_of_header(mir_bb, header);
        let len = self.retype_word(mir_bb, len, &ValueType::Int, &ValueType::Unsigned);
        (ptr, len)
    }

    /// `ll_vec_as_len` of a kind-None native Vec (`rvec.rs` `VEC_AS_LEN`,
    /// `rlist.py` `ll_length`).
    pub(in crate::front::mir) fn emit_native_vec_as_len(
        &mut self,
        mir_bb: usize,
        vec: Variable,
    ) -> Variable {
        let header = self.native_vec_header_word(mir_bb, vec);
        self.emit_native_vec_as_len_of_header(mir_bb, header)
    }

    fn emit_native_vec_as_len_of_header(&mut self, mir_bb: usize, header: Variable) -> Variable {
        self.emit_path_call(
            mir_bb,
            &rust_vec_as_len_helper_segments().join("::"),
            vec![header],
            ValueType::Int,
        )
    }

    pub(in crate::front::mir) fn var_is_native_vec_header_local(&self, var: &Variable) -> bool {
        self.native_vec_header_locals
            .iter()
            .enumerate()
            .any(|(local, marked)| {
                *marked
                    && self
                        .local_var
                        .get(local)
                        .and_then(Option::as_ref)
                        .and_then(|value| value.one().ok())
                        .is_some_and(|current| current == *var)
            })
    }

    /// Kind-None native `{cap, ptr, len}` `Vec` header (`*mut Vec<u8>`,
    /// `&*ptr` deref/reborrow, `&Vec<u8>`/`&mut Vec<u8>` parameter or call
    /// return, or propagated `list_view_native_vec`). Owned by-value
    /// `Vec<u8>` locals (and borrows `&owned_local`) lower as GC `ListRepr`
    /// and return `false` (`rgc.nonmoving_raw_ptr_for_resizable_list` + `__len`).
    pub(in crate::front::mir) fn var_or_ty_is_native_kind_none_vec_with_local(
        &self,
        var: &Variable,
        src_ty: Option<&TyRef>,
        arg_local: Option<usize>,
    ) -> bool {
        if src_ty.is_some_and(|ty| tyref_is_raw_ptr_native_kind_none_vec(ty, self.llbc)) {
            return true;
        }
        if let Some(local) = arg_local
            && (self
                .native_vec_header_locals
                .get(local)
                .copied()
                .unwrap_or(false)
                || self
                    .list_view_native_vec
                    .get(local)
                    .copied()
                    .unwrap_or(false))
        {
            return true;
        }
        if self.var_is_native_vec_header_local(var) {
            return true;
        }
        self.list_view_local_of_var(var).is_some_and(|local| {
            self.list_view_native_vec
                .get(local)
                .copied()
                .unwrap_or(false)
        })
    }

    /// Kind-None native Vec header check without a known MIR operand local.
    pub(in crate::front::mir) fn var_or_ty_is_native_kind_none_vec(
        &self,
        var: &Variable,
        src_ty: Option<&TyRef>,
    ) -> bool {
        self.var_or_ty_is_native_kind_none_vec_with_local(var, src_ty, None)
    }

    /// `(ptr, len)` of a `Vec<T>` whose item is leftover F1: the
    /// kind-independent header words of [`Self::pair_of_native_vec`]
    /// (`rlist.py` `ll_items` / `ll_length`; `ll_vec_as_ptr` /
    /// `ll_vec_as_len`). One-word items keep [`Self::pair_of_vec`].
    pub(in crate::front::mir) fn pair_of_leftover_f1_vec(
        &mut self,
        mir_bb: usize,
        vec: Variable,
    ) -> (Variable, Variable) {
        self.pair_of_native_vec(mir_bb, vec, false)
    }

    /// FunDecl slots that take the two-word pair/window ABI.
    ///
    /// A generic translation subject (`hash_of<Q>` with `Q = [u8]`)
    /// declares `&Q`; the specialized body sees `&[u8]` and gets a
    /// length slot (`pair_len_shadows_of`). The call site substitutes
    /// the same `generics.types` so the argument list matches that
    /// body. An opaque std helper (`core::slice::<Impl>::get`) has no
    /// body to specialize: its unsubstituted `&[T]` stays one word and
    /// the length stays in the caller frame.
    ///
    /// A fat `&dyn Trait` / `*const dyn Trait` formal of a registered
    /// trait is the same pair ABI (`rclass.py` `ClassRepr.getvtable`).
    /// A trait-method receiver is not this: `Dynamic` / `Trait` calls
    /// have no FunDecl, and an impl method takes a thin `&self`
    /// (`rpbc.py` `MethodsPBCRepr` / `indirect_call`). An unregistered
    /// fat-dyn formal stays one word, matching an unregistered Unsize dest.
    pub(in crate::front::mir) fn pair_or_window_fun_inputs(
        &self,
        fd: &FunDecl,
        generics: &serde_json::Value,
    ) -> (Vec<bool>, bool) {
        let substituted = crate::front::clause_spec::decl_has_unstructured_body(fd)
            .then(|| crate::front::clause_spec::concrete_type_args(generics, self.llbc))
            .flatten()
            .map(|(types, consts)| {
                crate::front::clause_spec::substituted_signature(
                    &fd.signature,
                    self.llbc,
                    &types,
                    &consts,
                )
            });
        let inputs = substituted
            .as_ref()
            .map(|sig| sig.inputs.as_slice())
            .unwrap_or(fd.signature.inputs.as_slice());
        let output = substituted
            .as_ref()
            .map(|sig| &sig.output)
            .unwrap_or(&fd.signature.output);
        // A specialized body substitutes `&[T]` to a concrete item; that
        // slot is the two-word ABI. An opaque helper keeps unsubstituted
        // `TypeVar` / `TraitType` as one word (`core::slice::<Impl>::get`)
        // so the length stays in the caller frame.
        // The body this front lowers takes the window. A host body takes
        // one pointer to it (`symbolic.py` `get_size`).
        let lowers_ref_to_window = crate::front::clause_spec::decl_has_unstructured_body(fd)
            && !fun_decl_is_dont_look_inside(self.llbc, fd, self.dont_look_inside);
        let error_carrier = self.static_addrs.error_carrier;
        let substituted_sig = substituted.is_some();
        (
            inputs
                .iter()
                .map(|ty| {
                    if tyref_is_shared_ref_to_u8_window(ty, self.llbc) {
                        lowers_ref_to_window
                    } else {
                        is_pair_or_window(ty, self.llbc, error_carrier, substituted_sig)
                    }
                })
                .collect(),
            is_pair_or_window(output, self.llbc, error_carrier, substituted_sig)
                || tyref_result_ok_is_leftover_f1(output, self.llbc, error_carrier),
        )
    }

    /// Residual `dont_look_inside` formals that are host-tagged
    /// `Option<*mut T>`: two ABI words (tag, payload). Look-inside
    /// keeps one niched overlay word.
    ///
    /// Charon may collapse `Option<*mut T>` to the payload `RawPtr`
    /// (`*mut T` has no niche in rustc; Charon still records a
    /// pointer-niche overlay). The `__majit_call_target_*` trampoline
    /// keeps `__majit_arg_{i}_payload` names for those formals, the
    /// same two-word ABI `descr.py get_call_descr` gives one register
    /// per lltype word.
    pub(in crate::front::mir) fn tagged_raw_option_fun_inputs(
        &self,
        fd: &FunDecl,
        generics: &serde_json::Value,
    ) -> Vec<bool> {
        if !self.callee_is_dont_look_inside(fd) {
            return Vec::new();
        }
        let substituted = crate::front::clause_spec::decl_has_unstructured_body(fd)
            .then(|| crate::front::clause_spec::concrete_type_args(generics, self.llbc))
            .flatten()
            .map(|(types, consts)| {
                crate::front::clause_spec::substituted_signature(
                    &fd.signature,
                    self.llbc,
                    &types,
                    &consts,
                )
            });
        let inputs = substituted
            .as_ref()
            .map(|sig| sig.inputs.as_slice())
            .unwrap_or(fd.signature.inputs.as_slice());
        let from_types: Vec<bool> = inputs
            .iter()
            .map(|ty| tyref_is_host_tagged_option_of_raw_ptr(ty, self.llbc))
            .collect();
        if from_types.iter().any(|tagged| *tagged) {
            return from_types;
        }
        let from_trampoline =
            tagged_formals_from_dont_look_inside_trampoline(self.llbc, fd, inputs.len());
        if from_trampoline.iter().any(|tagged| *tagged) {
            return from_trampoline;
        }
        // Startblock recovery keys the trampoline by leaf; sibling-path
        // lookup misses when Charon nests the helper under a different
        // impl Ident than the FunDecl.
        tagged_formals_from_call_target_trampoline_leaf(
            self.llbc,
            fd.item_meta.name_path_str(),
            inputs.len(),
        )
    }

    /// Home-crate `dont_look_inside` is unioned into `self.dont_look_inside`
    /// (`CrateLoweringState` / `with_merged_func_hints`).
    fn callee_is_dont_look_inside(&self, fd: &FunDecl) -> bool {
        fun_decl_is_dont_look_inside(self.llbc, fd, self.dont_look_inside)
    }

    /// `Option::ok_or` / `ok_or_else`, the combinators
    /// `rewire_option_ok_or_else_try_sites` rebuilds as an if/else.
    pub(in crate::front::mir) fn is_option_ok_or(&self, reg: &RegularCall) -> bool {
        regular_call_name_path(reg, self.llbc).is_some_and(|path| {
            is_core_option_method(&path, "ok_or_else") || is_core_option_method(&path, "ok_or")
        })
    }

    /// `&[T]` / `Option<&[T]>` of an address-pair slice.
    pub(in crate::front::mir) fn is_f1_slice_or_option(&self, ty: &TyRef) -> bool {
        tyref_is_leftover_f1_slice_value(ty, self.llbc)
            || tyref_option_payload_is_leftover_f1(ty, self.llbc)
    }

    /// Whether this front lowers `reg` from the data word of a leftover F1
    /// operand of type `ty`: the container iterator of a `&[T]`
    /// ([`Self::is_concrete_iter_constructor`]), and an `Option::ok_or` /
    /// `ok_or_else` whose length stays in the Option's shadow.
    pub(in crate::front::mir) fn f1_callee_lowers_from_data_word(
        &self,
        reg: &RegularCall,
        ty: Option<&TyRef>,
    ) -> bool {
        ty.is_some_and(|ty| {
            (tyref_is_leftover_f1_slice_value(ty, self.llbc)
                && self.is_concrete_iter_constructor(reg))
                || (tyref_option_payload_is_leftover_f1(ty, self.llbc) && self.is_option_ok_or(reg))
        })
    }

    /// Mark the graph [`crate::decline::ADDRESS_PAIR_WITHOUT_REPR`] when a residual
    /// call hands the iterator of a leftover F1 slice to a formal that is not
    /// declared as that iterator. The
    /// adapters of `Iterator` take an unsubstituted `Self`, whose Repr has
    /// no pair (`callparse.py` `getrinputs`). `next` (`rlist.py`
    /// `ll_listnext`) and `enumerate` (`builtin.py` `builtin_enumerate`)
    /// are lowered to iterator operations and are not residual.
    pub(in crate::front::mir) fn note_f1_slice_iter_residual(
        &mut self,
        segments: &[String],
        arg_tys: &[Option<TyRef>],
        formals: &[TyRef],
    ) {
        let undeclared = arg_tys.iter().enumerate().any(|(index, ty)| {
            ty.as_ref()
                .is_some_and(|ty| tyref_is_leftover_f1_slice_iter(ty, self.llbc))
                && !formals
                    .get(index)
                    .is_some_and(|formal| tyref_is_leftover_f1_slice_iter(formal, self.llbc))
        });
        let lowered = crate::front::iter_next::is_slice_iter_next_segments(segments)
            || crate::front::iter_next::is_slice_iter_enumerate_segments(segments);
        if undeclared && !lowered {
            self.note_address_pair_without_repr();
        }
    }

    pub(in crate::front::mir) fn note_address_pair_without_repr(&mut self) {
        self.graph
            .notes
            .push(crate::decline::ADDRESS_PAIR_WITHOUT_REPR.to_string());
    }

    /// Whether a call of the import `fd` names the one graph its defining
    /// crate has for every instantiation: `enqueue_spec` makes no graph per
    /// type argument for an item of `rlib/jit.py`
    /// (`loop_unrolling_heuristic`). An unsubstituted `&T` of that graph is
    /// one word.
    pub(in crate::front::mir) fn takes_the_generic_body(&self, fd: &FunDecl) -> bool {
        !crate::front::clause_spec::decl_has_unstructured_body(fd)
            && fun_decl_has_body_in_loaded_crate(fd, self.struct_fields, self.llbc)
            && self.callee_is_host_builtin(fd)
    }

    /// Which formals of a bodyless generic `fd` are leftover F1 slices once
    /// `T` is the call's own type argument. `<[T]>::get` of `[SlotValue]`
    /// takes `&[SlotValue]`, two words (`callparse.py` `getrinputs`).
    /// [`Self::pair_or_window_fun_inputs`] reads a body's formals the same
    /// way. A callee that returns a tuple (`align_to`, `split_at`) has none:
    /// a residual call returns one word.
    ///
    /// `first` / `last` / a scalar `get` bound an item read by the length, so
    /// a byte window is two words there too. Every other generic callee
    /// lowers from the data word of a byte window.
    fn opaque_f1_slice_inputs(&self, fd: &FunDecl, reg: &RegularCall) -> Vec<bool> {
        if crate::front::clause_spec::decl_has_unstructured_body(fd)
            || self.takes_the_generic_body(fd)
        {
            return Vec::new();
        }
        let Some((types, consts)) =
            crate::front::clause_spec::concrete_type_args(&reg.generics, self.llbc)
        else {
            return Vec::new();
        };
        if tyref_tuple_arity(&fd.signature.output, self.llbc) > 0 {
            return Vec::new();
        }
        let inputs = crate::front::clause_spec::substituted_signature(
            &fd.signature,
            self.llbc,
            &types,
            &consts,
        )
        .inputs;
        let reads_item = self.is_slice_item_option_call(reg, inputs.get(1));
        inputs
            .iter()
            .map(|ty| {
                tyref_is_leftover_f1_slice_value(ty, self.llbc)
                    || (reads_item && tyref_is_u8_window(ty, self.llbc))
            })
            .collect()
    }

    /// The one-word slot a two-word result's length comes back through
    /// (`callparse.py` `getrresult`). The slot is uninitialised memory, so
    /// the callee must write it: its own body does, and a residual entry
    /// does for the results [`residual_result_stores_ret_len`] names. The
    /// policy does not look inside a caller of a callee with neither.
    ///
    /// [`residual_result_stores_ret_len`]: crate::codewriter::fnaddr_publication::residual_result_stores_ret_len
    pub(in crate::front::mir) fn emit_return_len_slot(
        &mut self,
        mir_bb: usize,
        fd: &FunDecl,
    ) -> Variable {
        let look_inside = crate::front::clause_spec::decl_has_unstructured_body(fd)
            && !fun_decl_is_dont_look_inside(self.llbc, fd, self.dont_look_inside);
        if !look_inside
            && !crate::codewriter::fnaddr_publication::residual_result_stores_ret_len(
                &crate::ty_shape_of(&fd.signature.output, self.llbc, self.gc_struct_ids),
            )
        {
            self.note_address_pair_without_repr();
        }
        self.emit_path_call(
            mir_bb,
            majit_ir::rvec::SLICE_LEN_SLOT_NEW,
            vec![],
            ValueType::Unsigned,
        )
    }

    /// The declaration of a callee that takes or returns pair slices: its
    /// parameters, at the call's type arguments, must be pair slices exactly
    /// where the call passes one, and its result one when `returns_pair`.
    ///
    /// A bodyless callee that declares none for an address-pair slice
    /// (`Option::map` of an `Option<&[usize]>`) has no Repr for the two
    /// words. `pair_is_f1` marks the caller for the policy instead of
    /// refusing it.
    pub(in crate::front::mir) fn pair_callee_decl(
        &mut self,
        mir_bb: usize,
        reg: &RegularCall,
        name: &str,
        pair_lens: &[(usize, Variable)],
        returns_pair: bool,
        pair_is_f1: bool,
    ) -> Result<&'a FunDecl, LowerError> {
        let mismatch = || {
            LowerError::Unsupported(format!(
                "bb{mir_bb}: pair slice passed to or returned from {name}"
            ))
        };
        let fd = regular_call_fun_decl_id(&reg.kind)
            .and_then(|id| self.llbc.fn_by_id(id))
            .ok_or_else(mismatch)?;
        let (input_flags, output_is_pair) = self.pair_or_window_fun_inputs(fd, &reg.generics);
        let opaque_f1 = self.opaque_f1_slice_inputs(fd, reg);
        let params_match = input_flags.iter().enumerate().all(|(index, declared)| {
            let wants = *declared || opaque_f1.get(index).copied().unwrap_or(false);
            wants == pair_lens.iter().any(|(at, _)| *at == index)
        });
        let result_matches = (output_is_pair
            || self.result_pair_slice_kind(&fd.signature.output).is_some()
            || tyref_result_ok_is_leftover_f1(
                &fd.signature.output,
                self.llbc,
                self.static_addrs.error_carrier,
            ))
            == returns_pair;
        if abstract_trait_call_target(reg, self.llbc).is_some() {
            return Err(mismatch());
        }
        if !params_match || !result_matches {
            if !pair_is_f1 || crate::front::clause_spec::decl_has_unstructured_body(fd) {
                return Err(mismatch());
            }
            self.note_address_pair_without_repr();
        }
        Ok(fd)
    }

    /// The call target of a monomorphic callee taking pair slices.  A
    /// method target keeps its receiver in `args[0]`, so a pair receiver
    /// names the function by path instead.  A pair or window argument
    /// that is not the receiver is the same: the host method rewrite
    /// (`getattr` + `simple_call`) keeps the unspliced arity
    /// (`RDict::get` is receiver + key; `OrderedDictRepr.rtype_method_get`
    /// → `ll_dict_get`), while the specialized body takes the two-word ABI.
    ///
    /// `FunctionReprBase.call` selects one graph (`getgraph`); `bindings`
    /// is that selection so `enqueue_spec` publishes the same BindingKey
    /// graph the Call names.
    pub(in crate::front::mir) fn pair_call_target(
        &self,
        mir_bb: usize,
        reg: &RegularCall,
        args: &[Variable],
        pair_lens: &[(usize, Variable)],
        bindings: &crate::front::repr_binding::BindingKey,
    ) -> Result<CallTarget, LowerError> {
        let (segments, method_hint) = self.call_target_segments(mir_bb, reg, None, bindings)?;
        let fun_decl_id = regular_call_fun_decl_id(&reg.kind);
        let receiver_is_pair = fun_decl_id
            .and_then(|id| self.llbc.fn_by_id(id))
            .and_then(|fd| fd.signature.inputs.first())
            .is_some_and(|ty| {
                self.pair_slice_kind(ty).is_some()
                    || tyref_is_u8_window(ty, self.llbc)
                    || tyref_u8_array_slice_n(ty, self.llbc).is_some()
                    || tyref_fat_dyn_takes_pair_abi(ty, self.llbc)
                    || tyref_is_leftover_f1_pair(ty, self.llbc)
            })
            || pair_lens.iter().any(|(at, _)| *at == 0);
        let non_receiver_pair = pair_lens.iter().any(|(at, _)| *at != 0);
        Ok(match method_hint {
            Some((owner_root, leaf, _))
                if !args.is_empty() && !receiver_is_pair && !non_receiver_pair =>
            {
                let mut target = CallTarget::method(leaf, Some(owner_root));
                if let Some(id) = fun_decl_id {
                    target = target.with_fun_decl_id(id);
                    if let Some(fd) = self.llbc.fn_by_id(id) {
                        target = stamp_call_target_fun_decl(target, self.llbc, fd);
                    }
                }
                target
            }
            _ => {
                let mut target = CallTarget::FunctionPath {
                    segments,
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                };
                if let Some(id) = self.call_target_fun_decl_id(reg) {
                    target = target.with_fun_decl_id(id);
                    if let Some(fd) = self.llbc.fn_by_id(id) {
                        target = stamp_call_target_fun_decl(target, self.llbc, fd);
                        target = self.attach_call_generics(target, fd, &reg.generics, None);
                    }
                }
                target
            }
        })
    }
}

/// The field-read variable of a declared virtualizable array that `var`
/// was loaded from, if any. That variable is the one `vable_array_vars`
/// keys, so the array op has to name it rather than a later deref.
pub(in crate::front::mir) fn declared_vable_array_var(
    graph: &FunctionGraph,
    var: &Variable,
) -> Option<Variable> {
    let mut current = var.clone();
    for _ in 0..6 {
        let mut base = None;
        let mut declared = false;
        for block in &graph.blocks {
            for op in &block.operations {
                if op.result.as_ref() != Some(&current) {
                    continue;
                }
                match &op.kind {
                    OpKind::FieldRead {
                        base: field_base,
                        field,
                        ..
                    } => {
                        if crate::virtualizable_decl::is_declared_array_field(
                            field.owner_root.as_deref(),
                            &field.name,
                        ) {
                            declared = true;
                        }
                        base = Some(field_base.clone());
                    }
                    OpKind::UnaryOp { operand, .. } => {
                        base = Some(operand.clone());
                    }
                    _ => {}
                }
            }
        }
        if declared {
            return Some(current);
        }
        {
            let next = base?;
            current = next
        }
    }
    None
}

pub(in crate::front::mir) fn reaches_declared_vable_array(
    graph: &FunctionGraph,
    var: &Variable,
) -> bool {
    declared_vable_array_var(graph, var).is_some()
}

/// Fat-pointer DATA word of `recv`, or `None` when `recv` is not a fat field.
pub(in crate::front::mir) fn emit_dyn_receiver_data_word(
    graph: &mut FunctionGraph,
    bb_id: crate::model::BlockId,
    recv: &Variable,
) -> Option<Variable> {
    let (base, mut field, pure) = fat_field_producer_of(graph, recv)?;
    field.vec_part = Some(crate::model::VecFieldPart::FatData);
    field.taken_by_address = false;
    field.inline_vec = false;
    // Same typing as every other FatData read (`fat_part_value_type`):
    // a GC host's data word is Ref (the strategy instance);
    // a raw host's data word is Int (`llmemory.Address`).
    let ty = fat_part_value_type(crate::model::VecFieldPart::FatData, field.owner_declared_gc);
    let concretetype = fat_part_concretetype(&ty);
    // `try_ensure` mints a `Variable.copy()` and `Block.renamevariables`
    // rewrites existing uses (`ssa.py` `SSA_to_SSI`). The new FatData
    // read has to name that local; binding the producer would leave a
    // base with no definition in this block.
    let base = graph
        .try_ensure_variable_at_block_local(bb_id, &base)
        .unwrap_or(base);
    let res = graph.alloc_value_var_with_type(concretetype);
    graph.block_mut(bb_id).operations.push(SpaceOperation {
        result: Some(res.clone()),
        kind: OpKind::FieldRead {
            base,
            field,
            ty,
            pure,
        },
    });
    Some(res)
}

/// `(base, field, pure)` of a fat-pointer FieldRead that produced
/// `recv`, walking `same_as` / `cast_int_to_ptr`. The vec_part tag
/// (`FatVtable` / `FatData` / `FatMeta` / `FatLen`) identifies the
/// field; a name test is not used.
pub(in crate::front::mir) fn fat_field_producer_of(
    graph: &FunctionGraph,
    recv: &Variable,
) -> Option<(Variable, crate::model::FieldDescriptor, bool)> {
    let mut current = recv.clone();
    for _ in 0..8 {
        let mut next = None;
        for block in &graph.blocks {
            for op in &block.operations {
                if op.result.as_ref() != Some(&current) {
                    continue;
                }
                match &op.kind {
                    OpKind::FieldRead {
                        base, field, pure, ..
                    } if matches!(
                        field.vec_part,
                        Some(
                            crate::model::VecFieldPart::FatVtable
                                | crate::model::VecFieldPart::FatData
                                | crate::model::VecFieldPart::FatMeta
                                | crate::model::VecFieldPart::FatLen
                        )
                    ) =>
                    {
                        return Some((base.clone(), field.clone(), *pure));
                    }
                    OpKind::UnaryOp { operand, .. } => {
                        next = Some(operand.clone());
                    }
                    OpKind::Call {
                        target: CallTarget::FunctionPath { segments, .. },
                        args,
                        ..
                    } if segments.last().map(|s| s.as_str()) == Some("cast_int_to_ptr")
                        || segments.last().map(|s| s.as_str()) == Some("cast_ptr_to_int")
                        || segments.last().map(|s| s.as_str()) == Some("same_as") =>
                    {
                        next = args
                            .first()
                            .and_then(crate::model::LinkArg::as_variable)
                            .cloned();
                    }
                    _ => {}
                }
            }
        }
        current = next?;
    }
    None
}

fn emit_gc_header_word(
    graph: &mut FunctionGraph,
    bb: BlockId,
    base: &Variable,
    field: &FieldDescriptor,
    part: crate::model::VecFieldPart,
) -> Variable {
    let mut field = field
        .clone()
        .with_taken_by_address(false)
        .with_vec_part(part);
    if part == crate::model::VecFieldPart::Cap {
        field.inline_vec = false;
    }
    graph
        .push_op_var(
            bb,
            OpKind::FieldRead {
                base: base.clone(),
                field,
                ty: ValueType::Int,
                pure: false,
            },
            true,
        )
        .expect("GC header word")
}

fn spill_gc_header(
    graph: &mut FunctionGraph,
    bb: BlockId,
    base: &Variable,
    field: &FieldDescriptor,
) -> Variable {
    let layout = crate::vec_layout::probe();
    let word = crate::layout::target_word_size();
    let mut words = Vec::new();
    for (part, offset) in [
        (crate::model::VecFieldPart::Cap, layout.cap_offset),
        (crate::model::VecFieldPart::Buf, layout.ptr_offset),
        (crate::model::VecFieldPart::Len, layout.len_offset),
    ] {
        let mut value = emit_gc_header_word(graph, bb, base, field, part);
        if part == crate::model::VecFieldPart::Buf {
            // The cell holds machine words; the buffer is a pointer.
            value = crate::front::mir::push_cast_ptr_to_int(graph, bb, value);
        }
        words.push((value, offset));
    }
    let raw = super::address::emit_raw_cell_malloc(graph, bb, 3 * word);
    for (value, offset) in words {
        let offset = graph
            .push_op_var(bb, OpKind::ConstUInt(offset as u64), true)
            .expect("header offset");
        graph.block_mut(bb).operations.push(SpaceOperation {
            result: None,
            kind: OpKind::RawStore {
                base: raw.clone(),
                offset,
                value,
                item_ty: ValueType::Unsigned,
                itemsize: word,
                is_item_signed: false,
            },
        });
    }
    raw
}

/// `var` is `None` or a typed null (`push_const_none`, `NicheIntNull::push`).
fn is_null_constant(graph: &FunctionGraph, var: &Variable) -> bool {
    match producer_op(graph, var).map(|op| &op.kind) {
        Some(OpKind::ConstNone) => true,
        Some(OpKind::Call { target, .. }) => {
            target.path_segments().as_deref() == Some(&["core", "ptr", "null_raw"][..])
        }
        _ => false,
    }
}

/// The words [`spill_gc_header`] stored, as the `RustVec` header of
/// `PyObjectRef` items they are (`lltype.py` `cast_int_to_ptr`).
fn push_spilled_object_vec_header(
    graph: &mut FunctionGraph,
    bb: BlockId,
    raw: &Variable,
) -> Variable {
    let address = crate::front::mir::push_cast_ptr_to_int(graph, bb, raw.clone());
    let header = graph.alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
    graph.block_mut(bb).operations.push(SpaceOperation {
        result: Some(header.clone()),
        kind: crate::model::cast_instance_call("Vec<*mut PyObject>", address),
    });
    header.set_concretetype(Some(crate::translator::rtyper::rrustvec::rust_vec_lltype(
        &crate::translator::rtyper::lltypesystem::lltype::GCREF,
    )));
    header
}

fn producer_op<'a>(graph: &'a FunctionGraph, var: &Variable) -> Option<&'a SpaceOperation> {
    graph.blocks.iter().find_map(|block| {
        block
            .operations
            .iter()
            .find(|op| op.result.as_ref() == Some(var))
    })
}

fn call_forwards_one_operand(target: &CallTarget) -> bool {
    let CallTarget::FunctionPath { segments, .. } = target else {
        return false;
    };
    matches!(
        segments.last().map(|s| s.as_str()),
        Some("__cast_instance_intrinsic" | "cast_int_to_ptr" | "same_as" | "cast_pointer")
    )
}

fn field_owner_is_option_some(field: &FieldDescriptor) -> bool {
    field.owner_root.as_deref().is_some_and(|owner| {
        owner.rsplit("::").next() == Some("Some")
            && (owner.contains("option::Option")
                || owner.contains("::Option")
                || owner.contains("Option<"))
    })
}

// Tuple construction transports an interior view unchanged. Recover the
// unique stored value, as `rtuple.py` transports its field's Repr; this is
// not a read of an arbitrary mutable object's field.
fn tuple_field_source(
    graph: &FunctionGraph,
    base: &Variable,
    field: &FieldDescriptor,
) -> Option<Variable> {
    if !field
        .owner_root
        .as_deref()
        .is_some_and(|root| root.starts_with("Tuple<"))
    {
        return None;
    }
    // During construction the tuple's allocation op may not be emitted yet;
    // stores and reads still share the same value. Follow a completed SSI
    // edge when available, and otherwise inspect that value directly.
    let allocation = super::resolve_to_producer_op(graph, base)
        .and_then(|(bb, index)| graph.block(bb).operations[index].result.as_ref())
        .unwrap_or(base);
    let mut source: Option<Variable> = None;
    for op in graph.blocks.iter().flat_map(|block| &block.operations) {
        if let OpKind::FieldWrite {
            base: written,
            field: slot,
            value,
            ..
        } = &op.kind
            && written == allocation
            && slot.name == field.name
        {
            let value = value.as_variable()?;
            if source.as_ref().is_some_and(|seen| seen != value) {
                return None;
            }
            source = Some(value.clone());
        }
    }
    source
}

fn is_gc_parent_inline_vec_field(field: &FieldDescriptor) -> bool {
    // `Option::Some.__pos_0` can be `inline_vec` + `owner_declared_gc`
    // after `__cast_instance_intrinsic`; that payload is not the parent
    // GC field (`InteriorPtrRepr` `parentptrtype` is Arguments, not the
    // niched variant).
    field.vec_part.is_none()
        && field.owner_declared_gc == Some(true)
        && field.inline_vec
        && !field_owner_is_option_some(field)
}

/// Result of a GC `Vec` / `Option<Vec>` parent-field FieldRead, walking
/// `__cast_instance_intrinsic`, `same_as` / `cast_pointer`,
/// `Option::Some.__pos_0`, and `Block.inputargs` phis.
///
/// `InteriorPtrRepr` field-only (`rptr.py` `numitemoffsets == 0`):
/// the payload is the parent field, not a getfield of the niched cap
/// word as a GCREF (`rewrite_op_getsubstruct` is raw-only).
/// `match &self.keyword_names_w { Some(names) => names.len() }` passes
/// the FieldRead through a successor phi (`flowcontext.py` `mergeblock`);
/// `rptr.py` `InteriorPtrRepr.rtype_getattr` of a non-container field
/// is still `getinteriorfield` of that parent path.
pub(in crate::front::mir) fn gc_parent_inline_vec_field_var(
    graph: &FunctionGraph,
    start: &Variable,
) -> Option<Variable> {
    gc_parent_inline_vec_field_var_walk(graph, start, 16)
}

fn gc_parent_inline_vec_field_var_walk(
    graph: &FunctionGraph,
    start: &Variable,
    depth: u32,
) -> Option<Variable> {
    if depth == 0 {
        return None;
    }
    if let Some(op) = producer_op(graph, start) {
        return match &op.kind {
            OpKind::FieldRead { field, .. } if is_gc_parent_inline_vec_field(field) => {
                Some(start.clone())
            }
            OpKind::FieldRead { base, field, .. }
                if field.name == "__pos_0" && field_owner_is_option_some(field) =>
            {
                gc_parent_inline_vec_field_var_walk(graph, base, depth - 1)
            }
            OpKind::FieldRead { base, field, .. } => {
                let source = tuple_field_source(graph, base, field)?;
                gc_parent_inline_vec_field_var_walk(graph, &source, depth - 1)
            }
            OpKind::Call { target, args, .. } if call_forwards_one_operand(target) => {
                let arg = args.first().and_then(LinkArg::as_variable)?;
                gc_parent_inline_vec_field_var_walk(graph, arg, depth - 1)
            }
            // `IDENTITY_OPS` (`same_as`, `cast_pointer`). Negation / not
            // are not parent-pointer casts.
            OpKind::UnaryOp { op, operand, .. } if op == "same_as" || op == "cast_pointer" => {
                gc_parent_inline_vec_field_var_walk(graph, operand, depth - 1)
            }
            _ => None,
        };
    }
    // `Block.inputargs` phi: every predecessor must agree
    // (`malloc.py` `compute_lifetimes` unions link args / inputargs).
    let (target_id, slot) = graph.blocks.iter().find_map(|block| {
        block
            .inputargs
            .iter()
            .position(|arg| arg == start)
            .map(|slot| (block.id, slot))
    })?;
    let mut found: Option<Variable> = None;
    let mut saw_pred = false;
    for block in &graph.blocks {
        for link in &block.exits {
            if link.target != target_id {
                continue;
            }
            saw_pred = true;
            let arg = link.args.get(slot).and_then(LinkArg::as_variable)?;
            let header = gc_parent_inline_vec_field_var_walk(graph, arg, depth - 1)?;
            match &found {
                None => found = Some(header),
                Some(seen) if seen == &header => {}
                Some(_) => return None,
            }
        }
    }
    if saw_pred { found } else { None }
}

fn field_read_parts(
    graph: &FunctionGraph,
    var: &Variable,
) -> Option<(Variable, FieldDescriptor, bool)> {
    let op = producer_op(graph, var)?;
    match &op.kind {
        OpKind::FieldRead {
            base, field, pure, ..
        } => Some((base.clone(), field.clone(), *pure)),
        _ => None,
    }
}

/// `(base, field, pure)` of an inline `Vec` field read that produced `vec_var`.
///
/// `admit_plain_int_len` is the look-inside-length arm: a one-word Int
/// field that is not stamped `inline_vec` is still the header `len`
/// (`rlist.py` `ll_length`). A GC `Option<Vec>` Some payload peels to
/// the parent field (`InteriorPtrRepr` `parentptrtype`) so `.len()` is
/// `{field}.len`, not a getfield of the niched cap word.
pub(in crate::front::mir) fn inline_vec_field_producer(
    graph: &FunctionGraph,
    vec_var: &Variable,
    admit_plain_int_len: bool,
) -> Option<(Variable, FieldDescriptor, bool)> {
    if let Some(header) = gc_parent_inline_vec_field_var(graph, vec_var)
        && let Some(parts) = field_read_parts(graph, &header)
    {
        return Some(parts);
    }
    graph.blocks.iter().find_map(|block| {
        block.operations.iter().find_map(|op| {
            if op.result.as_ref() != Some(vec_var) {
                return None;
            }
            match &op.kind {
                OpKind::FieldRead {
                    base,
                    field,
                    pure,
                    ty,
                    ..
                } if field.vec_part.is_none()
                    && (field.inline_vec
                        || (admit_plain_int_len
                            && matches!(ty, ValueType::Int | ValueType::Unsigned))) =>
                {
                    Some((base.clone(), field.clone(), *pure))
                }
                _ => None,
            }
        })
    })
}

/// `l.length = n` (`rlist.py` `ll_set_length`). An inline `Vec` field keeps
/// the containing STRUCT as owner (`vec_part` Len). A standalone receiver
/// is not a LIST header: leave `Vec::set_len` for the generic call path.
pub(in crate::front::mir) fn vec_set_len_write(
    graph: &FunctionGraph,
    vec_var: &Variable,
    new_len: Variable,
) -> Option<OpKind> {
    let (base, mut field, _) = inline_vec_field_producer(graph, vec_var, true)?;
    field.vec_part = Some(crate::model::VecFieldPart::Len);
    field.taken_by_address = false;
    Some(OpKind::FieldWrite {
        base,
        field,
        value: new_len.into(),
        ty: ValueType::Int,
    })
}

/// The `(base, field)` read of one header word of an inline `Vec` field,
/// when `vec_var` is that field's read; `None` otherwise.  `buf_ty` is the
/// buffer word's type: the `Vec` of one-word items is a raw buffer (`Int`).
///
/// One inline field read can feed both `.len()` and an index. Mutating
/// that shared read into the first component makes the second use load a
/// Vec word from the component. Keep the field read and emit a distinct
/// component read for this use.
pub(in crate::front::mir) fn inline_vec_field_part(
    graph: &mut FunctionGraph,
    bb_id: BlockId,
    vec_var: &Variable,
    part: crate::model::VecFieldPart,
    buf_ty: ValueType,
) -> Option<Variable> {
    let (base, mut field, pure) =
        inline_vec_field_producer(graph, vec_var, part == crate::model::VecFieldPart::Len)?;
    field.vec_part = Some(part);
    field.taken_by_address = false;
    // Do not stamp `inline_vec` on a one-word-item Len. getattr of that
    // field as a list (`flowspace_adapter` getattr+len) unions Integer
    // with RustVec at `ll_vec_alloc_and_set_*`. `rlist.py` `ll_length`
    // is `return l.length`, a Signed word of the parent; the assembler
    // already suffixes `.len`. Keep the original flag so wide-item
    // fields still take getattr+len and one-word fields take the
    // Signed `{name}.len` getattr.
    // A GC Option/Vec Some-arm peels the parent field across a phi
    // (`gc_parent_inline_vec_field_var`). Minting an inputarg here,
    // while later predecessors still `set_goto`, disagrees with
    // `Link.args` (`encode_code_points`). `thread_undefined_field_bases`
    // after the CFG closes is `ssa.py` `SSA_to_SSI`.
    let ty = match part {
        crate::model::VecFieldPart::Buf => buf_ty,
        crate::model::VecFieldPart::FatData => fat_part_value_type(part, field.owner_declared_gc),
        crate::model::VecFieldPart::FatVtable => ValueType::Ref(None),
        crate::model::VecFieldPart::Cap
        | crate::model::VecFieldPart::Len
        | crate::model::VecFieldPart::FatLen
        | crate::model::VecFieldPart::FatMeta
        | crate::model::VecFieldPart::HostNicheWord
        | crate::model::VecFieldPart::OptionCap => ValueType::Int,
    };
    let res = graph.alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
    graph.block_mut(bb_id).operations.push(SpaceOperation {
        result: Some(res.clone()),
        kind: OpKind::FieldRead {
            base,
            field,
            ty,
            pure,
        },
    });
    Some(res)
}

/// `v[i]` / `v.len()` on a `Vec<T>`, wherever the `Vec` was reached:
/// an inline field, a `&mut Vec` local, or a pointer already loaded
/// from `Box<Vec<_>>`. An inline field is retargeted in place. Every
/// other receiver is a getfield of the buffer or length word from that
/// pointer. The buffer word is the `rffi.CArray` item buffer address
/// (`jtransform.py` `_handle_raw_resizable_list_call`, `VEC_PTR_WORD`).
pub(in crate::front::mir) fn retarget_vec_operand(
    graph: &mut FunctionGraph,
    bb_id: BlockId,
    vec_var: &Variable,
    part: crate::model::VecFieldPart,
) -> Variable {
    if reaches_declared_vable_array(graph, vec_var) {
        return vec_var.clone();
    }
    let buf_ty = ValueType::Int;
    if let Some(res) = inline_vec_field_part(graph, bb_id, vec_var, part, buf_ty) {
        return res;
    }
    let name = match part {
        crate::model::VecFieldPart::Cap => "cap",
        crate::model::VecFieldPart::Buf => "buf",
        crate::model::VecFieldPart::Len => "len",
        // A fat box is not a `Vec`. Loading `len` off the already-loaded
        // word is the `arraylen_gc` fault this path exists to avoid.
        crate::model::VecFieldPart::FatData
        | crate::model::VecFieldPart::FatLen
        | crate::model::VecFieldPart::FatMeta
        | crate::model::VecFieldPart::FatVtable
        | crate::model::VecFieldPart::HostNicheWord
        | crate::model::VecFieldPart::OptionCap => {
            return vec_var.clone();
        }
    };
    let ty = match part {
        crate::model::VecFieldPart::FatData | crate::model::VecFieldPart::FatVtable => {
            ValueType::Ref(None)
        }
        crate::model::VecFieldPart::Buf
        | crate::model::VecFieldPart::Cap
        | crate::model::VecFieldPart::Len
        | crate::model::VecFieldPart::FatLen
        | crate::model::VecFieldPart::FatMeta
        | crate::model::VecFieldPart::HostNicheWord
        | crate::model::VecFieldPart::OptionCap => ValueType::Int,
    };
    let res = graph.alloc_value_var_with_type(if part == crate::model::VecFieldPart::Buf {
        crate::model::ConcreteType::Signed
    } else {
        crate::model::ConcreteType::Unknown
    });
    graph.block_mut(bb_id).operations.push(SpaceOperation {
        result: Some(res.clone()),
        kind: OpKind::FieldRead {
            base: vec_var.clone(),
            field: FieldDescriptor::new(name, Some("alloc::vec::Vec".to_string()))
                .with_vec_part(part),
            ty,
            pure: false,
        },
    });
    res
}

/// Length-word FieldRead of a `VecFieldPart::Buf` producer.
///
/// `rlist.ll_length` of that owner. `jtransform.py` `rewrite_op_getarraysize`
/// is the GcArray rewrite; a native buffer pointer is never that op.
pub(in crate::front::mir) fn vec_buf_length_field(
    graph: &FunctionGraph,
    data: &Variable,
) -> Option<(Variable, FieldDescriptor)> {
    let mut current = data.clone();
    let mut visited: Vec<u64> = Vec::new();
    for _ in 0..8 {
        if visited.contains(&current.id()) {
            return None;
        }
        visited.push(current.id());
        let (block_id, idx) = resolve_to_producer_op(graph, &current)?;
        let op = graph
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
                if field.vec_part == Some(crate::model::VecFieldPart::Buf) =>
            {
                let mut len_field = field.clone().with_vec_part(crate::model::VecFieldPart::Len);
                if len_field.name == "buf" {
                    len_field.name = "len".to_string();
                }
                return Some((base.clone(), len_field));
            }
            _ => return None,
        }
    }
    None
}

/// Field read of an inline fat pointer (`Box<[T]>`), if `var` is that
/// read or a single phi of it. The component read is a new op: one field
/// feeds both `.len()` and an index, so the shared read stays whole.
pub(in crate::front::mir) fn retarget_fat_operand(
    graph: &mut FunctionGraph,
    fat_box_vars: &[Variable],
    bb_id: BlockId,
    var: &Variable,
    part: crate::model::VecFieldPart,
) -> Option<Variable> {
    if fat_box_vars.is_empty()
        || !matches!(
            part,
            crate::model::VecFieldPart::FatData
                | crate::model::VecFieldPart::FatLen
                | crate::model::VecFieldPart::FatMeta
                | crate::model::VecFieldPart::FatVtable
        )
    {
        return None;
    }
    let (base, mut field, pure) = fat_field_producer(graph, fat_box_vars, var)?;
    field.vec_part = Some(part);
    field.taken_by_address = false;
    field.inline_vec = false;
    let ty = match part {
        crate::model::VecFieldPart::FatLen | crate::model::VecFieldPart::FatMeta => ValueType::Int,
        crate::model::VecFieldPart::FatData => {
            fat_part_value_type(crate::model::VecFieldPart::FatData, field.owner_declared_gc)
        }
        crate::model::VecFieldPart::FatVtable => ValueType::Ref(None),
        _ => return None,
    };
    let res = graph.alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
    graph.block_mut(bb_id).operations.push(SpaceOperation {
        result: Some(res.clone()),
        kind: OpKind::FieldRead {
            base,
            field,
            ty,
            pure,
        },
    });
    Some(res)
}

/// Window pair `{data, len}` split of an inline fat box. Data is `CCHARP`
/// (`Address` / int-kind), even when the owner is a GC `Box<[u8]>`: the
/// pair ABI is two integers, not a GC fat-ref plus a length.
pub(in crate::front::mir) fn retarget_window_fat_operand(
    graph: &mut FunctionGraph,
    fat_box_vars: &[Variable],
    bb_id: BlockId,
    var: &Variable,
    part: crate::model::VecFieldPart,
) -> Option<Variable> {
    if fat_box_vars.is_empty()
        || !matches!(
            part,
            crate::model::VecFieldPart::FatData | crate::model::VecFieldPart::FatLen
        )
    {
        return None;
    }
    let (base, mut field, pure) = fat_field_producer(graph, fat_box_vars, var)?;
    field.vec_part = Some(part);
    field.taken_by_address = false;
    field.inline_vec = false;
    field.owner_declared_gc = Some(false);
    let ty = match part {
        crate::model::VecFieldPart::FatLen => ValueType::Int,
        crate::model::VecFieldPart::FatData => ValueType::Unsigned,
        _ => return None,
    };
    let res = graph.alloc_value_var_with_type(crate::model::ConcreteType::Signed);
    graph.block_mut(bb_id).operations.push(SpaceOperation {
        result: Some(res.clone()),
        kind: OpKind::FieldRead {
            base,
            field,
            ty,
            pure,
        },
    });
    Some(res)
}

/// Data word of one F1 field. `two_word_fat_struct` item 0 is
/// `LowLevelType::Address` (`annotator/bookkeeper.rs`
/// `two_word_fat_struct`); `history.py` `getkind` maps Address to `'int'`.
pub(crate) fn f1_stored_data_value_type() -> ValueType {
    ValueType::Unsigned
}

/// FatData of one F1 field (`descr.py` `get_field_descr`). A list of
/// str / object-pointer items is the interned list (`rlist.py`
/// `FixedSizeListRepr`). Every other F1 field's data word is Address
/// (`annotator/bookkeeper.rs` `two_word_fat_struct` item 0;
/// `history.py` `getkind` → `'int'` / `FLAG_UNSIGNED`).
pub(crate) fn f1_field_fat_data_value_type(list_ref: bool) -> ValueType {
    if list_ref {
        fat_part_value_type(crate::model::VecFieldPart::FatData, None)
    } else {
        f1_stored_data_value_type()
    }
}

/// A raw owner's fat data word is an address (`Int`). A GC owner's
/// data word stays a reference. Length is always an int.
pub(crate) fn fat_part_value_type(
    part: crate::model::VecFieldPart,
    owner_declared_gc: Option<bool>,
) -> ValueType {
    match part {
        crate::model::VecFieldPart::FatData if owner_declared_gc == Some(false) => ValueType::Int,
        crate::model::VecFieldPart::FatData | crate::model::VecFieldPart::FatVtable => {
            ValueType::Ref(None)
        }
        crate::model::VecFieldPart::Buf
        | crate::model::VecFieldPart::Cap
        | crate::model::VecFieldPart::Len
        | crate::model::VecFieldPart::FatLen
        | crate::model::VecFieldPart::FatMeta
        | crate::model::VecFieldPart::HostNicheWord
        | crate::model::VecFieldPart::OptionCap => ValueType::Int,
    }
}

pub(crate) fn fat_part_concretetype(ty: &ValueType) -> crate::model::ConcreteType {
    match ty {
        ValueType::Int | ValueType::Unsigned => crate::model::ConcreteType::Signed,
        _ => crate::model::ConcreteType::GcRef,
    }
}

pub(in crate::front::mir) fn peel_copy_var(graph: &FunctionGraph, var: &Variable) -> Variable {
    let mut current = var.clone();
    for _ in 0..6 {
        let Some(op) = graph.blocks.iter().find_map(|block| {
            block
                .operations
                .iter()
                .find(|op| op.result.as_ref() == Some(&current))
        }) else {
            break;
        };
        match &op.kind {
            OpKind::UnaryOp { op, operand, .. } if op == "same_as" => current = operand.clone(),
            _ => break,
        }
    }
    current
}

pub(in crate::front::mir) fn constants_field_read(
    graph: &FunctionGraph,
    var: &Variable,
) -> Option<(Variable, FieldDescriptor, bool)> {
    for block in &graph.blocks {
        for op in &block.operations {
            if op.result.as_ref() != Some(var) {
                continue;
            }
            if let OpKind::FieldRead {
                base, field, pure, ..
            } = &op.kind
                && field.name == "constants"
                && field.vec_part.is_none()
            {
                return Some((base.clone(), field.clone(), *pure));
            }
        }
    }
    None
}

pub(in crate::front::mir) fn direct_fat_field_read(
    graph: &FunctionGraph,
    fat_box_vars: &[Variable],
    var: &Variable,
) -> Option<(Variable, FieldDescriptor, bool)> {
    if !fat_box_vars.iter().any(|marked| marked == var) {
        return None;
    }
    for block in &graph.blocks {
        for op in &block.operations {
            if op.result.as_ref() != Some(var) {
                continue;
            }
            if let OpKind::FieldRead {
                base, field, pure, ..
            } = &op.kind
                // A `&dyn` field read tagged `FatVtable` (`DictStrategyRef.imp`)
                // is the same two-word slot; its data and metadata words are
                // read like any fat field's.
                && matches!(
                    field.vec_part,
                    None
                        | Some(crate::model::VecFieldPart::FatData)
                        | Some(crate::model::VecFieldPart::FatVtable)
                )
                && !field.inline_vec
            {
                return Some((base.clone(), field.clone(), *pure));
            }
        }
    }
    None
}

/// `var` is one hop away from a marked fat-box field: a call argument
/// that produced the struct the field was read from, or a further field
/// read of the data word. The owner itself is not that hop —
/// `code.varnames` does not make `code` a `Box<[T]>`. The length stays
/// on the box.
pub(in crate::front::mir) fn fat_len_through_data_word(
    graph: &FunctionGraph,
    fat_box_vars: &[Variable],
    var: &Variable,
) -> Option<(Variable, FieldDescriptor, bool)> {
    for marked in fat_box_vars {
        let Some((base, field, pure)) =
            direct_fat_field_read(graph, std::slice::from_ref(marked), marked)
        else {
            continue;
        };
        if call_first_arg_is(graph, &base, var) || field_read_base_is(graph, var, marked) {
            return Some((base, field, pure));
        }
    }
    None
}

pub(in crate::front::mir) fn field_read_base_is(
    graph: &FunctionGraph,
    var: &Variable,
    base: &Variable,
) -> bool {
    graph.blocks.iter().any(|block| {
        block.operations.iter().any(|op| {
            op.result.as_ref() == Some(var)
                && matches!(&op.kind, OpKind::FieldRead { base: got, .. } if got == base)
        })
    })
}

pub(in crate::front::mir) fn call_first_arg_is(
    graph: &FunctionGraph,
    result: &Variable,
    arg: &Variable,
) -> bool {
    graph.blocks.iter().any(|block| {
        block.operations.iter().any(|op| {
            op.result.as_ref() == Some(result)
                && matches!(
                    &op.kind,
                    OpKind::Call { args, .. } if args.first().and_then(crate::model::LinkArg::as_variable) == Some(arg)
                )
        })
    })
}

pub(in crate::front::mir) fn fat_field_producer(
    graph: &FunctionGraph,
    fat_box_vars: &[Variable],
    var: &Variable,
) -> Option<(Variable, FieldDescriptor, bool)> {
    let var = peel_copy_var(graph, var);
    if let Some(found) = direct_fat_field_read(graph, fat_box_vars, &var) {
        return Some(found);
    }
    // `CodeObject.constants` is `Constants<C>(Box<[C]>)`. Its length is the
    // fat metadata word even when the deref was not pushed into `fat_box_vars`.
    if let Some(found) = constants_field_read(graph, &var) {
        return Some(found);
    }
    // `<[T]>::len` often sees the data word (or the address the word was
    // loaded from), not the fat field read itself. The length is still
    // the box's metadata word.
    if let Some(found) = fat_len_through_data_word(graph, fat_box_vars, &var) {
        return Some(found);
    }
    let phis: Vec<(BlockId, usize)> = graph
        .blocks
        .iter()
        .filter_map(|block| {
            block
                .inputargs
                .iter()
                .position(|arg| arg == &var)
                .map(|index| (block.id, index))
        })
        .collect();
    if phis.is_empty() {
        return None;
    }
    let mut agreed: Option<(Variable, FieldDescriptor, bool)> = None;
    for (block_id, index) in phis {
        let preds = graph.predecessors(block_id);
        if preds.is_empty() {
            return None;
        }
        for pred_id in preds {
            let sources: Vec<Option<Variable>> = graph
                .block(pred_id)
                .exits
                .iter()
                .filter(|link| link.target == block_id)
                .map(|link| {
                    link.args
                        .get(index)
                        .and_then(crate::model::LinkArg::as_variable)
                        .cloned()
                })
                .collect();
            if sources.is_empty() {
                return None;
            }
            for src in sources {
                let src = src?;
                let prod = direct_fat_field_read(graph, fat_box_vars, &src)?;
                if let Some((base, field, _)) = &agreed {
                    if base != &prod.0
                        || field.name != prod.1.name
                        || field.owner_root != prod.1.owner_root
                    {
                        return None;
                    }
                } else {
                    agreed = Some(prod);
                }
            }
        }
    }
    agreed
}

/// Fat-box FieldRead `var` is a data/len word of, or `var` itself when it
/// is that box. Walks `same_as` / lltype pointer casts and a residual
/// `from_raw_parts` that rebuilt the whole slice from those parts.
/// Each step is a strictly earlier producer; a repeated variable ends
/// the walk.
pub(in crate::front::mir) fn resolve_fat_box_origin(
    graph: &FunctionGraph,
    fat_box_vars: &[Variable],
    var: &Variable,
) -> Option<Variable> {
    let mut visited: Vec<Variable> = Vec::new();
    resolve_fat_box_origin_visited(graph, fat_box_vars, var, &mut visited)
}

fn resolve_fat_box_origin_visited(
    graph: &FunctionGraph,
    fat_box_vars: &[Variable],
    var: &Variable,
    visited: &mut Vec<Variable>,
) -> Option<Variable> {
    if visited.iter().any(|seen| seen == var) {
        return None;
    }
    visited.push(var.clone());
    if let Some(src) = fat_box_same_as_or_cast_src(graph, var) {
        return resolve_fat_box_origin_visited(graph, fat_box_vars, &src, visited);
    }
    if fat_box_vars.iter().any(|marked| marked == var) {
        return Some(var.clone());
    }
    if constants_field_read(graph, var).is_some() {
        return Some(var.clone());
    }
    if let Some((base, field, _)) = fat_field_producer_of(graph, var)
        && matches!(
            field.vec_part,
            Some(
                crate::model::VecFieldPart::FatData
                    | crate::model::VecFieldPart::FatLen
                    | crate::model::VecFieldPart::FatMeta
                    | crate::model::VecFieldPart::FatVtable
            )
        )
    {
        if let Some(found) = find_marked_fat_box(graph, fat_box_vars, &base, &field) {
            return Some(found);
        }
        if let Some(found) = sibling_whole_field_read(graph, &base, &field) {
            return Some(found);
        }
    }
    if let Some((ptr, len)) = from_raw_parts_result_args(graph, var) {
        let origin = resolve_fat_box_origin_visited(graph, fat_box_vars, &ptr, visited)?;
        if fat_len_is_of_box(graph, fat_box_vars, &origin, &len) {
            return Some(origin);
        }
    }
    None
}

fn fat_box_same_as_or_cast_src(graph: &FunctionGraph, var: &Variable) -> Option<Variable> {
    for block in &graph.blocks {
        for op in &block.operations {
            if op.result.as_ref() != Some(var) {
                continue;
            }
            return match &op.kind {
                OpKind::UnaryOp {
                    op: name, operand, ..
                } if name == "same_as" => Some(operand.clone()),
                OpKind::Call {
                    target: CallTarget::FunctionPath { segments, .. },
                    args,
                    ..
                } if matches!(
                    segments.last().map(|s| s.as_str()),
                    Some("same_as" | "cast_int_to_ptr" | "cast_ptr_to_int")
                ) =>
                {
                    args.first()
                        .and_then(crate::model::LinkArg::as_variable)
                        .cloned()
                }
                _ => None,
            };
        }
    }
    None
}

fn find_marked_fat_box(
    graph: &FunctionGraph,
    fat_box_vars: &[Variable],
    base: &Variable,
    field: &FieldDescriptor,
) -> Option<Variable> {
    for marked in fat_box_vars {
        let Some((got_base, got_field, _)) =
            direct_fat_field_read(graph, std::slice::from_ref(marked), marked)
                .or_else(|| constants_field_read(graph, marked))
        else {
            continue;
        };
        if &got_base == base
            && got_field.name == field.name
            && got_field.owner_root == field.owner_root
        {
            return Some(marked.clone());
        }
    }
    None
}

fn sibling_whole_field_read(
    graph: &FunctionGraph,
    base: &Variable,
    field: &FieldDescriptor,
) -> Option<Variable> {
    for block in &graph.blocks {
        for op in &block.operations {
            if let OpKind::FieldRead {
                base: got_base,
                field: got_field,
                ..
            } = &op.kind
                && got_base == base
                && got_field.name == field.name
                && got_field.owner_root == field.owner_root
                && got_field.vec_part.is_none()
            {
                return op.result.clone();
            }
        }
    }
    None
}

pub(in crate::front::mir) fn fat_len_is_of_box(
    graph: &FunctionGraph,
    fat_box_vars: &[Variable],
    box_var: &Variable,
    len_var: &Variable,
) -> bool {
    let len_var = peel_copy_var(graph, len_var);
    let Some((len_base, len_field, _)) = fat_field_producer_of(graph, &len_var) else {
        return false;
    };
    if len_field.vec_part != Some(crate::model::VecFieldPart::FatLen) {
        return false;
    }
    let Some((box_base, box_field, _)) = fat_field_producer(graph, fat_box_vars, box_var)
        .or_else(|| constants_field_read(graph, box_var))
        .or_else(|| {
            sibling_whole_field_read(graph, &len_base, &len_field).and_then(|whole| {
                fat_field_producer(graph, fat_box_vars, &whole)
                    .or_else(|| constants_field_read(graph, &whole))
            })
        })
    else {
        return false;
    };
    len_base == box_base
        && len_field.name == box_field.name
        && len_field.owner_root == box_field.owner_root
}

fn from_raw_parts_result_args(
    graph: &FunctionGraph,
    dest: &Variable,
) -> Option<(Variable, Variable)> {
    for block in &graph.blocks {
        for op in &block.operations {
            if op.result.as_ref() != Some(dest) {
                continue;
            }
            let OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                args,
                ..
            } = &op.kind
            else {
                continue;
            };
            if !call_segments_are_slice_from_raw_parts(segments) {
                continue;
            }
            let ptr = args.first().and_then(crate::model::LinkArg::as_variable)?;
            let len = args.get(1).and_then(crate::model::LinkArg::as_variable)?;
            return Some((ptr.clone(), len.clone()));
        }
    }
    None
}

fn call_segments_are_slice_from_raw_parts(segments: &[String]) -> bool {
    let Some(leaf) = segments.last() else {
        return false;
    };
    (leaf == "from_raw_parts" || leaf == "from_raw_parts_mut")
        && segments.iter().any(|s| s == "slice")
        && segments.iter().any(|s| s == "raw")
}

/// `<[T]>::to_vec` — Rust MIR `alloc::slice::<Impl>::to_vec`, a slice→owned-Vec
/// copy. Retargeted to the `list` builtin (`rtype_bltn_list` -> `ll_copy`).
pub(in crate::front::mir) fn is_slice_to_vec(segments: &[String]) -> bool {
    matches!(segments, [a, b, c, d]
        if a == "alloc" && b == "slice" && c == "<Impl>" && d == "to_vec")
}

pub(in crate::front::mir) fn regular_call_is_slice_to_vec(reg: &RegularCall, llbc: &Llbc) -> bool {
    regular_call_name_path(reg, llbc)
        .as_deref()
        .is_some_and(|name| {
            let segs: Vec<String> = name
                .split("::")
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .collect();
            is_slice_to_vec(&segs)
        })
}

/// `core::slice::from_ref` / `from_mut` and the `raw` / `<Impl>`
/// spellings. rustc `slice::from_ref` is `from_raw_parts(s, 1)`.
pub(in crate::front::mir) fn is_slice_from_ref_path(segments: &[String]) -> bool {
    let Some(leaf) = segments.last() else {
        return false;
    };
    if leaf != "from_ref" && leaf != "from_mut" {
        return false;
    }
    let Some(first) = segments.first() else {
        return false;
    };
    (first == "core" || first == "std") && segments.iter().any(|s| s == "slice")
}

pub(in crate::front::mir) fn is_slice_from_ref_name(name: &str) -> bool {
    let leaf = name.rsplit("::").next().unwrap_or(name);
    (leaf == "from_ref" || leaf == "from_mut")
        && name.contains("::slice::")
        && (name.starts_with("core::") || name.starts_with("std::"))
}

pub(in crate::front::mir) fn is_vec_extend_segments(segments: &[String]) -> bool {
    rust_vec_std_leaf(segments) == Some("extend")
}

/// Whether a call operand is a concrete `Vec<T>` value (possibly borrowed).
/// A `Vec::IntoIter<T>` is deliberately excluded: it is an iterator repr, may
/// already be partially consumed, and therefore cannot be treated as the
/// complete source list merely because it originated from one.  An arbitrary
/// `IntoIterator<Item=T>` has no list-representation proof either.
pub(in crate::front::mir) fn tyref_is_vec_value(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_is_rust_vec_header(ty, llbc)
}

/// `Vec<T>` whose `Clone` is `rlist.py` `ll_copy` (`ll_arraycopy`).
/// `<[T]>::to_vec` specialises `T: Copy` to `copy_nonoverlapping` and
/// never calls `T::clone`. That is this lowering only when the list
/// item word is the value ([`json_ty_is_copy_element_bitwise_to_vec`],
/// including a one-word `Copy` struct as its physical integer).
/// Nested `Vec` and `String` stay residual.
pub(in crate::front::mir) fn tyref_vec_clone_is_ll_copy(ty: &TyRef, llbc: &Llbc) -> bool {
    if !tyref_is_vec_value(ty, llbc) {
        return false;
    }
    let Some(node) = tyref_node(ty, llbc).and_then(|node| strip_ty_wrappers(node, llbc)) else {
        return false;
    };
    let Some(elem) = node
        .pointer("/Adt/generics/types")
        .and_then(serde_json::Value::as_array)
        .and_then(|types| types.first())
    else {
        return false;
    };
    json_ty_is_copy_element_bitwise_to_vec(elem, llbc)
}

/// One `&` / `&mut` / `*const` / `*mut` whose pointee is `alloc::vec::Vec`.
/// The value is the header address (`RustVecRepr`); `as usize` is a
/// pointer-to-integer cast, not an integer retype. A `Vec` by value is the
/// header itself and is not this shape.
pub(in crate::front::mir) fn tyref_ptr_pointee_is_vec(ty: &TyRef, llbc: &Llbc) -> bool {
    matches!(
        tyref_rust_vec_layout(ty, llbc),
        Some(RustVecLayout::HeaderPtr)
    )
}

/// `alloc::vec::Vec` TypeDecl id, harvested once by the defining
/// `name_path`. Walkers compare this id (`rrustvec.rs rust_vec_lltype`).
pub(in crate::front::mir) fn alloc_vec_type_decl_id(llbc: &Llbc) -> Option<u64> {
    *super::lltype::llbc_derived(llbc)
        .alloc_vec_type_decl_id
        .get_or_init(|| {
            llbc.iter_type_decls()
                .find(|td| td.item_meta.name_path_str() == "alloc::vec::Vec")
                .map(|td| td.def_id)
        })
}

/// Field layout of a `Vec<T>`: the inline three-word value, or a stored
/// header pointer (`*mut Vec<T>` / `&Vec<T>`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::front::mir) enum RustVecLayout {
    ByValue,
    HeaderPtr,
}

/// Walk `TypeDeclKind::Alias` and one `Ref` / `RawPtr` to the `Vec`
/// TypeDecl id. No iteration cap; a seen-id set breaks alias cycles.
pub(in crate::front::mir) fn tyref_rust_vec_layout(
    ty: &TyRef,
    llbc: &Llbc,
) -> Option<RustVecLayout> {
    tyref_rust_vec_adt_node_and_layout(ty, llbc).map(|(_, layout)| layout)
}

/// `Ptr(Struct(raw) "RustVec")` for `kind` (`rrustvec.rs rust_vec_lltype`).
///
/// An integer item's lltype follows the Rust spelling: `usize` / `u64` are
/// `Unsigned` (`rint.py` `unsigned_repr`), `isize` / `i64` stay `Signed`.
/// The register kind stays `Int` either way. No spelling keeps `Signed`.
/// A one-word `Copy` struct item ([`one_word_copy_struct_item`]) records
/// the physical spelling, so `usize` selects `Unsigned` here.
pub(crate) fn rust_vec_header_lltype(
    kind: majit_ir::rvec::VecItemKind,
    item_spelling: Option<&str>,
    struct_fields: Option<&crate::front::StructFieldRegistry>,
    struct_layouts: &crate::codewriter::call::StructLayoutTable,
) -> crate::translator::rtyper::lltypesystem::lltype::LowLevelType {
    use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
    use crate::translator::rtyper::rrustvec::rust_vec_lltype;
    let item = match kind {
        majit_ir::rvec::VecItemKind::Int => match item_spelling {
            Some("usize" | "u64") => LowLevelType::Unsigned,
            Some(spelling) => crate::annotator::bookkeeper::raw_pointer_lltype(
                struct_fields,
                struct_layouts,
                spelling,
            )
            .unwrap_or(LowLevelType::Signed),
            None => LowLevelType::Signed,
        },
        majit_ir::rvec::VecItemKind::Float => LowLevelType::Float,
        majit_ir::rvec::VecItemKind::Ref => {
            crate::translator::rtyper::lltypesystem::lltype::GCREF.clone()
        }
    };
    rust_vec_lltype(&item)
}

/// Stamp `rust_vec_lltype` on `var` when `ty` is a one-word `Vec`.
///
/// `rtyper.py` `setconcretetype` writes `v.concretetype =
/// bindingrepr(v).lowleveltype` from `FUNC.RESULT`. `annlowlevel.py`
/// `MixLevelHelperAnnotator.getgraph` binds `graph.getreturnvar()` from
/// the helper signature (`llannotation.py` `lltype_to_annotation`). The
/// lowering first writes the kind-collapsed `Signed` (`getkind` of the
/// raw header is `'int'`). A graph that skips specialization keeps that
/// collapsed integer, so replace it with `RustVecRepr.lowleveltype`
/// (`rrustvec.rs` `rust_vec_lltype`). A richer pointer already on the
/// cell is left alone.
pub(in crate::front::mir) fn stamp_rust_vec_header(
    var: &crate::flowspace::model::Variable,
    ty: &TyRef,
    llbc: &Llbc,
    struct_fields: Option<&crate::front::StructFieldRegistry>,
    struct_layouts: &crate::codewriter::call::StructLayoutTable,
) {
    let Some(proj) = tyref_rust_vec_projection(ty, llbc) else {
        return;
    };
    if !rust_vec_stamp_may_replace(var.concretetype().as_ref()) {
        return;
    }
    var.set_concretetype(Some(rust_vec_header_lltype(
        proj.kind,
        Some(&proj.annotation_item),
        struct_fields,
        struct_layouts,
    )));
}

/// Same stamp as [`stamp_rust_vec_header`], replacing a GC pointer as well.
///
/// A residual `Vec` dest is an Int-bank header (`RustVecRepr`). Intern may
/// have written a list-row GCREF onto the same cell; that layout is the
/// Dual a by-value native formal cannot consume. `_handle_list_call` still
/// uses [`stamp_rust_vec_header`], which leaves an existing GC pointer.
pub(in crate::front::mir) fn stamp_rust_vec_header_force(
    var: &crate::flowspace::model::Variable,
    ty: &TyRef,
    llbc: &Llbc,
    struct_fields: Option<&crate::front::StructFieldRegistry>,
    struct_layouts: &crate::codewriter::call::StructLayoutTable,
) {
    let Some(kind) = tyref_rust_vec_item_kind(ty, llbc) else {
        return;
    };
    let spelling = tyref_rust_vec_item_spelling(ty, llbc);
    var.set_concretetype(Some(rust_vec_header_lltype(
        kind,
        spelling.as_deref(),
        struct_fields,
        struct_layouts,
    )));
}

/// RegularCall dest of a by-value object `Vec`: force the raw header when
/// `FUNC.RESULT` is already the Int bank. A dest intern recast to Ref keeps
/// the list-row GCREF [`stamp_rust_vec_header`] leaves alone.
pub(in crate::front::mir) fn stamp_by_value_object_vec_call_dest(
    var: &crate::flowspace::model::Variable,
    dest_class_ty: &TyRef,
    dest_ty: &TyRef,
    result_ty: &crate::model::ValueType,
    llbc: &Llbc,
    struct_fields: Option<&crate::front::StructFieldRegistry>,
    struct_layouts: &crate::codewriter::call::StructLayoutTable,
) {
    let object_vec = tyref_is_by_value_object_pointer_vec(dest_class_ty, llbc)
        || tyref_is_by_value_object_pointer_vec(dest_ty, llbc);
    if object_vec
        && matches!(
            result_ty,
            crate::model::ValueType::Int | crate::model::ValueType::Unsigned
        )
    {
        stamp_rust_vec_header_force(var, dest_class_ty, llbc, struct_fields, struct_layouts);
        stamp_rust_vec_header_force(var, dest_ty, llbc, struct_fields, struct_layouts);
    } else {
        stamp_rust_vec_header(var, dest_class_ty, llbc, struct_fields, struct_layouts);
        stamp_rust_vec_header(var, dest_ty, llbc, struct_fields, struct_layouts);
    }
}

/// Jitcode register bank of `var` is `'int'` (`history.py` `getkind`).
pub(in crate::front::mir) fn var_jitcode_kind_is_int(
    var: &crate::flowspace::model::Variable,
) -> bool {
    matches!(
        crate::model::FunctionGraph::concretetype_of(var),
        crate::model::ConcreteType::Signed
    )
}

/// Kind-collapsed `Signed` / `Unsigned` is the `alloc_value_var_with_type`
/// seed (`concrete_to_canonical_lltype`). `FUNC.RESULT` of a `Vec` is the
/// richer raw header of the same `'int'` kind.
fn rust_vec_stamp_may_replace(
    existing: Option<&crate::translator::rtyper::lltypesystem::lltype::LowLevelType>,
) -> bool {
    use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
    match existing {
        None => true,
        Some(LowLevelType::Signed | LowLevelType::Unsigned) => true,
        Some(_) => false,
    }
}

/// The `alloc::vec::Vec` ADT node of `ty`, by value, behind a borrow, or
/// behind a raw pointer. All three are the address of the raw
/// `{ptr, len, cap}` header (`RustVecRepr`).
///
/// A `type T = Vec<U>` / `type T = *mut Vec<U>` TypeDecl (`TypeDeclKind::Alias`)
/// is the same header: Charon names the alias at the field, not `Vec`.
pub(in crate::front::mir) fn tyref_rust_vec_adt_node<'a>(
    ty: &'a TyRef,
    llbc: &'a Llbc,
) -> Option<&'a serde_json::Value> {
    tyref_rust_vec_adt_node_and_layout(ty, llbc).map(|(node, _)| node)
}

pub(in crate::front::mir) fn tyref_rust_vec_adt_node_and_layout<'a>(
    ty: &'a TyRef,
    llbc: &'a Llbc,
) -> Option<(&'a serde_json::Value, RustVecLayout)> {
    use std::sync::atomic::{AtomicU8, Ordering};
    let cache_slot = match ty {
        TyRef::Dedup { id } | TyRef::Inline { value: (id, _) } => {
            let table = super::lltype::llbc_derived(llbc)
                .rust_vec_adt_state
                .get_or_init(|| {
                    let len = llbc.dedup_body_table_len();
                    std::iter::repeat_with(|| AtomicU8::new(0))
                        .take(len)
                        .collect::<Vec<_>>()
                        .into_boxed_slice()
                });
            usize::try_from(*id).ok().and_then(|idx| table.get(idx))
        }
        TyRef::Other(_) => None,
    };
    if let Some(slot) = cache_slot
        && slot.load(Ordering::Relaxed) == 1
    {
        return None;
    }
    let result = (|| {
        let vec_id = alloc_vec_type_decl_id(llbc)?;
        let mut node = tyref_node(ty, llbc)?;
        let mut saw_ptr = false;
        let mut seen: Vec<u64> = Vec::new();
        loop {
            let stripped = strip_ty_indirections(node, llbc)?;
            if let Some(pointee) = stripped
                .get("RawPtr")
                .and_then(serde_json::Value::as_array)
                .and_then(|arr| arr.first())
            {
                node = pointee;
                saw_ptr = true;
                continue;
            }
            if let Some(pointee) = stripped
                .get("Ref")
                .and_then(serde_json::Value::as_array)
                .and_then(|arr| arr.get(1))
            {
                node = pointee;
                saw_ptr = true;
                continue;
            }
            let def_id = adt_node_def_id(stripped)?;
            let td = llbc.type_by_id(def_id)?;
            match &td.kind {
                TypeDeclKind::Alias(aliased) => {
                    if seen.contains(&def_id) {
                        return None;
                    }
                    seen.push(def_id);
                    node = aliased.get("aliased_ty").unwrap_or(aliased);
                }
                _ if def_id == vec_id => {
                    let layout = if saw_ptr {
                        RustVecLayout::HeaderPtr
                    } else {
                        RustVecLayout::ByValue
                    };
                    return Some((stripped, layout));
                }
                _ => return None,
            }
        }
    })();
    if let Some(slot) = cache_slot {
        slot.store(if result.is_some() { 2 } else { 1 }, Ordering::Relaxed);
    }
    result
}

/// Logical item of a `Vec` whose item is a one-word `Copy` struct
/// ([`one_word_copy_struct_item`]). Locals stay instances; the buffer
/// stores [`OneWordStructItem::physical`].
pub(in crate::front::mir) fn rust_vec_one_word_copy_struct_item(
    ty: &TyRef,
    llbc: &Llbc,
) -> Option<OneWordStructItem> {
    let node = tyref_rust_vec_adt_node(ty, llbc)?;
    let item = adt_node_type_subst(node, llbc).into_iter().next()?;
    one_word_copy_struct_item(&item, llbc)
}

/// [`rust_vec_one_word_copy_struct_item`] from a borrowed Charon `Adt` map,
/// without allocating or serializing a wrapper `{"Adt": ...}` `Value`.
pub(in crate::front::mir) fn adt_map_one_word_copy_struct_vec_item(
    adt: &serde_json::Map<String, serde_json::Value>,
    llbc: &Llbc,
) -> Option<OneWordStructItem> {
    let vec_id = alloc_vec_type_decl_id(llbc)?;
    let def_id = adt.get("id")?.as_u64()?;
    if def_id == vec_id {
        let item = super::type_decl_ref_generics(adt, llbc)
            .and_then(|g| g.get("types"))
            .and_then(serde_json::Value::as_array)
            .and_then(|types| types.first())?;
        return one_word_copy_struct_item(item, llbc);
    }
    let td = llbc.type_by_id(def_id)?;
    let TypeDeclKind::Alias(aliased) = &td.kind else {
        return None;
    };
    let mut node = aliased.get("aliased_ty").unwrap_or(aliased);
    let mut seen: Vec<u64> = vec![def_id];
    loop {
        let stripped = strip_ty_indirections(node, llbc)?;
        if let Some(pointee) = stripped
            .get("RawPtr")
            .and_then(serde_json::Value::as_array)
            .and_then(|arr| arr.first())
        {
            node = pointee;
            continue;
        }
        if let Some(pointee) = stripped
            .get("Ref")
            .and_then(serde_json::Value::as_array)
            .and_then(|arr| arr.get(1))
        {
            node = pointee;
            continue;
        }
        let next_id = adt_node_def_id(stripped)?;
        let next_td = llbc.type_by_id(next_id)?;
        match &next_td.kind {
            TypeDeclKind::Alias(aliased) => {
                if seen.contains(&next_id) {
                    return None;
                }
                seen.push(next_id);
                node = aliased.get("aliased_ty").unwrap_or(aliased);
            }
            _ if next_id == vec_id => {
                let item = adt_node_type_subst(stripped, llbc).into_iter().next()?;
                return one_word_copy_struct_item(&item, llbc);
            }
            _ => return None,
        }
    }
}

/// Item `TyRef` of an `alloc::vec::Vec<T>` by value or behind a pointer.
pub(in crate::front::mir) fn rust_vec_item_tyref(ty: &TyRef, llbc: &Llbc) -> Option<TyRef> {
    let node = tyref_rust_vec_adt_node(ty, llbc)?;
    let item = adt_node_type_subst(node, llbc).into_iter().next()?;
    Some(TyRef::Other(item.into()))
}

/// Physical item spelling of a `Vec` whose item is a one-word `Copy`
/// struct ([`one_word_copy_struct_item`]). The spelling tables in
/// `majit_ir::rvec` see this word, not the ADT name.
fn rust_vec_one_word_copy_struct_physical(ty: &TyRef, llbc: &Llbc) -> Option<String> {
    Some(rust_vec_one_word_copy_struct_item(ty, llbc)?.physical)
}

/// `*mut T` spelling of a `Vec` item that points to a raw
/// struct or enum (`Llbc::is_raw_pointee_path`) or is `void *`, with the declaring crate and the
/// type arguments of `T`. `history.py` `getkind` of a `Ptr`
/// whose `TO._gckind` is `'raw'` is `'int'`; the pointee's declaration
/// answers that, the item spelling does not.
///
/// `*const T` and `*mut T` are one spelling. A Rust `*mut T` coerces to
/// `*const T` without a cast, and `rffi.py` `CONST_VOIDP` differs from
/// `VOIDP` only in how C renders it.
fn rust_vec_raw_struct_ptr_item(ty: &TyRef, llbc: &Llbc) -> Option<String> {
    let item = rust_vec_item_tyref(ty, llbc)?;
    let item = tyref_node(&item, llbc).and_then(|node| strip_ty_indirections(node, llbc))?;
    let pointee = strip_ty_indirections(item.get("RawPtr")?.as_array()?.first()?, llbc)
        .and_then(|node| type_node_peel_aliases_subst(node, llbc))?;
    let pointee = pointee.as_ref();
    let path = llbc
        .type_by_id(adt_node_def_id(pointee)?)?
        .item_meta
        .name_path_str();
    if !llbc.is_raw_pointee_path(path)
        && !crate::annotator::bookkeeper::is_c_void_leaf_spelling(path)
    {
        return None;
    }
    Some(format!(
        "*mut {}",
        instantiated_decl_spelling(pointee, path, llbc)
    ))
}

/// Logical item of a `&[T]` / `&mut [T]` whose item is a one-word `Copy`
/// struct ([`one_word_copy_struct_item`]).
pub(in crate::front::mir) fn pair_slice_one_word_copy_struct_item(
    ty: &TyRef,
    llbc: &Llbc,
) -> Option<OneWordStructItem> {
    one_word_copy_struct_item(tyref_slice_elem(ty, llbc)?, llbc)
}

/// Element `TyRef` of a `&[T]` / `&mut [T]` / `*const [T]` / `*mut [T]`.
pub(in crate::front::mir) fn pair_slice_item_tyref(ty: &TyRef, llbc: &Llbc) -> Option<TyRef> {
    let item = tyref_slice_elem(ty, llbc)?;
    Some(TyRef::Other(item.clone().into()))
}

/// `OpKind::Input.class_root` of a one-word-item `Vec`. A one-word
/// Copy struct item is `Vec<{physical}>` (`one_word_copy_struct_item`);
/// every other one-word item keeps [`tyref_to_ast_string`].
pub(in crate::front::mir) fn tyref_rust_vec_class_root(ty: &TyRef, llbc: &Llbc) -> Option<String> {
    // `Option<Vec<T>>`, also behind a shared borrow, is the same nullable
    // header (`SomeList.can_be_none`).
    let borrowed = tyref_shared_borrow_option_pointee(ty, llbc);
    let option = borrowed.as_ref().unwrap_or(ty);
    if crate::front::result_exc::tyref_is_option(option, llbc) {
        return tyref_option_of_rust_vec_projection(option, llbc)
            .map(|proj| format!("Vec<{}>", proj.annotation_item));
    }
    tyref_one_word_vec_ast(ty, llbc)
        .or_else(|| tyref_rust_vec_item_kind(ty, llbc).map(|_| tyref_to_ast_string(ty, llbc)))
}

/// AST spelling of a one-word `alloc::vec::Vec<T>`, by value, behind a
/// borrow, or behind a raw pointer. `None` when the items are not one word.
/// A one-word `Copy` struct item is recorded as `Vec<{physical}>`, a raw
/// struct pointer item under the registered owner path of its pointee.
pub(in crate::front::mir) fn tyref_one_word_vec_ast(ty: &TyRef, llbc: &Llbc) -> Option<String> {
    if let Some(item) = rust_vec_one_word_copy_struct_physical(ty, llbc)
        .or_else(|| rust_vec_raw_struct_ptr_item(ty, llbc))
    {
        return Some(format!("Vec<{item}>"));
    }
    let node = tyref_rust_vec_adt_node(ty, llbc)?;
    let ast = charon_type_value_to_ast_string(node, llbc, 0);
    majit_ir::rvec::rust_vec_item_kind_for_spelling(&ast, crate::layout::target_word_size())?;
    Some(ast)
}

/// Header item kind plus the canonical annotation item of a one-word
/// `alloc::vec::Vec<T>`. Integer signedness, `f64`, and GC-reference /
/// thin-pointer spellings keep their source item; a one-word STR view
/// (`&str` / `&Wtf8` / `&[u8]`) is `Ref` with annotation item `GCREF`,
/// the word actually stored in the header (`ll_vec_newemptylist_r`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::front::mir) struct RustVecProjection {
    pub kind: majit_ir::rvec::VecItemKind,
    pub annotation_item: String,
}

/// Whether `ty` is an `alloc::vec::Vec<T>` header — by value, behind a
/// borrow, or behind a raw pointer — regardless of the item type T.
/// The translator's value is that header address (`RustVecRepr`, kind
/// `int`). Item kind ([`tyref_rust_vec_item_kind`]) only selects the
/// `ll_vec_*` helper.
pub(in crate::front::mir) fn tyref_is_rust_vec_header(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_rust_vec_layout(ty, llbc).is_some()
}

/// By-value `alloc::vec::Vec<_>`. `tyref_is_vec_value` peels `Ref` via
/// `strip_ty_wrappers` / `adt_path_of_tyref`; this checks the node's own
/// top-level Adt (`vec_layout::field_layout_is_inline_vec`). A borrowed
/// Vec is a one-word nullable pointer, not the inline header.
fn tyref_is_by_value_vec_adt(ty: &TyRef, llbc: &Llbc) -> bool {
    let Some(node) = tyref_node(ty, llbc).and_then(|n| strip_ty_indirections(n, llbc)) else {
        return false;
    };
    if node
        .as_object()
        .is_some_and(|obj| obj.contains_key("Ref") || obj.contains_key("RawPtr"))
    {
        return false;
    }
    adt_node_def_id(node)
        .and_then(|id| llbc.type_by_id(id))
        .is_some_and(|td| td.item_meta.name_path_str() == "alloc::vec::Vec")
}

/// `Option<Cow<str-family>>` or by-value `Option<Vec<T>>` of any item:
/// native residual ABI is the payload's 24-byte header with a scalar
/// niche in word 0 (`host_tag.rs` / `vec_header_layout` cap niche;
/// `GcRef::NO_CONCRETE` for Cow). JIT-local `Option<Vec<T>>` stays a
/// tagged enum (`tyref_is_niche_option` is false). Discriminant of a GC
/// field peels to the parent first word as Int (`signature.py`
/// `has_kwarg`). The Option tag is the cap niche
/// (`vec_layout::option_none_cap_niche`). A borrowed Vec is a one-word
/// nullable pointer, not the inline header.
pub(in crate::front::mir) fn tyref_is_option_of_header_niche(ty: &TyRef, llbc: &Llbc) -> bool {
    crate::front::result_exc::tyref_option_payload(ty, llbc).is_some_and(|payload| {
        tyref_is_cow_str(&payload, llbc) || tyref_is_by_value_vec_adt(&payload, llbc)
    })
}

/// The word of a [`tyref_is_option_of_header_niche`] field that holds the
/// Option's niche.
pub(in crate::front::mir) fn option_field_niche_part(
    ty: &TyRef,
    llbc: &Llbc,
) -> crate::model::VecFieldPart {
    if tyref_is_option_of_inline_vec(ty, llbc) {
        crate::model::VecFieldPart::OptionCap
    } else {
        crate::model::VecFieldPart::HostNicheWord
    }
}

/// `getattr` of a header-niched Option field, then `is not None`
/// (`rnone.py` `rtype_is_None` of a nullable `StringRepr` / `ListRepr`).
/// `part` names the niche word: jtransform loads it as an integer and turns
/// the `is_` into equality with its None value.
pub(in crate::front::mir) fn push_option_field_is_some(
    graph: &mut FunctionGraph,
    bb: BlockId,
    base: Variable,
    field: FieldDescriptor,
    part: crate::model::VecFieldPart,
    pure: bool,
    res: Variable,
) {
    let value = push_option_field_part_read(graph, bb, base, field, part, pure);
    graph.push_niche_is_some(bb, value, None, None, res);
}

/// The nullable value an `Option` field's niche word decides.
fn push_option_field_part_read(
    graph: &mut FunctionGraph,
    bb: BlockId,
    base: Variable,
    field: FieldDescriptor,
    part: crate::model::VecFieldPart,
    pure: bool,
) -> Variable {
    let ty = match part {
        crate::model::VecFieldPart::OptionCap => ValueType::Ref(None),
        _ => ValueType::Str,
    };
    let value = graph.alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
    graph.block_mut(bb).operations.push(SpaceOperation {
        result: Some(value.clone()),
        kind: OpKind::FieldRead {
            base,
            field: field
                .with_taken_by_address(false)
                .with_inline_vec(false)
                .with_vec_part(part),
            ty,
            pure,
        },
    });
    value
}

/// By-value `Option<Vec<T>>` of any item. Native layout is the Vec
/// header itself (`field_layout_is_inline_vec` of the payload); the
/// Option tag is the cap niche (`vec_layout::option_none_cap_niche`),
/// not a separate `__discriminant` word. A borrowed Vec is a one-word
/// nullable pointer, not the inline header.
pub(in crate::front::mir) fn tyref_is_option_of_inline_vec(ty: &TyRef, llbc: &Llbc) -> bool {
    crate::front::result_exc::tyref_option_payload(ty, llbc)
        .is_some_and(|payload| tyref_is_by_value_vec_adt(&payload, llbc))
}

/// Item kind of an `alloc::vec::Vec<T>` whose items are one word — by value,
/// behind a borrow, or behind a raw pointer, all of which the translator
/// represents as the address of the raw `{ptr, len, cap}` header
/// (`RustVecRepr`). A `Vec` of one-word STR views (`&str` / `&Wtf8` /
/// `&[u8]`, [`tyref_is_one_word_str_view`]) is the same header of `GCREF`
/// items (`ll_vec_newemptylist_r`); the host fat pointer is one rstr word.
/// A by-value `Vec<String>` / `Vec<Wtf8Buf>` is `RPY_LIST_OF_STR`, not this
/// header. `None` for every other type.
pub(in crate::front::mir) fn tyref_option_of_rust_vec_projection(
    ty: &TyRef,
    llbc: &Llbc,
) -> Option<RustVecProjection> {
    crate::front::result_exc::tyref_option_payload(ty, llbc)
        .filter(|payload| !tyref_reaches_raw_pointer(payload, llbc))
        .and_then(|payload| tyref_rust_vec_projection(&payload, llbc))
}

/// `Option<*mut Vec<T>>` / `Option<&*mut Vec<T>>`. The payload value is a raw
/// pointer, which can be null under `Some`, so the Option keeps its tag
/// (`Bookkeeper::project_struct_field_type`).
pub(in crate::front::mir) fn tyref_is_option_of_raw_vec_pointer(ty: &TyRef, llbc: &Llbc) -> bool {
    crate::front::result_exc::tyref_option_payload(ty, llbc).is_some_and(|payload| {
        tyref_rust_vec_adt_node(&payload, llbc).is_some()
            && tyref_reaches_raw_pointer(&payload, llbc)
    })
}

/// Null `RustVec` header of `Option<Vec<T>>` / `Option<&Vec<T>>` with
/// one-word items: `None` of a nullable list is the null pointer of the
/// list's own repr (`rlist.py` `AbstractBaseListRepr.convert_const`).
pub(in crate::front::mir) fn option_of_rust_vec_null(
    ty: &TyRef,
    llbc: &Llbc,
) -> Option<crate::model::NicheIntNull> {
    tyref_option_of_rust_vec_projection(ty, llbc).map(|proj| {
        crate::model::NicheIntNull::RawAddress(Some(format!("Vec<{}>", proj.annotation_item)))
    })
}

/// [`option_of_rust_vec_null`] of a field row's spelling.
pub(in crate::front::mir) fn option_of_rust_vec_spelling_null(
    ty: &str,
) -> Option<crate::model::NicheIntNull> {
    majit_ir::rvec::option_of_rust_vec_item_kind_for_spelling(
        ty,
        crate::layout::target_word_size(),
    )?;
    let item = majit_ir::rvec::vec_item_spelling(majit_ir::descr::option_payload_spelling(ty)?)?;
    Some(crate::model::NicheIntNull::RawAddress(Some(format!(
        "Vec<{}>",
        item.trim()
    ))))
}

pub(in crate::front::mir) fn tyref_option_of_rust_vec_item_kind(
    ty: &TyRef,
    llbc: &Llbc,
) -> Option<majit_ir::rvec::VecItemKind> {
    tyref_option_of_rust_vec_projection(ty, llbc).map(|proj| proj.kind)
}

pub(in crate::front::mir) fn tyref_rust_vec_projection(
    ty: &TyRef,
    llbc: &Llbc,
) -> Option<RustVecProjection> {
    if let Some(physical) = rust_vec_one_word_copy_struct_physical(ty, llbc) {
        return Some(RustVecProjection {
            kind: majit_ir::rvec::VecItemKind::Int,
            annotation_item: physical,
        });
    }
    if let Some(annotation_item) = rust_vec_raw_struct_ptr_item(ty, llbc) {
        return Some(RustVecProjection {
            kind: majit_ir::rvec::VecItemKind::Int,
            annotation_item,
        });
    }
    if let Some(ast) = tyref_one_word_vec_ast(ty, llbc) {
        let kind = majit_ir::rvec::rust_vec_item_kind_for_spelling(
            &ast,
            crate::layout::target_word_size(),
        )?;
        let annotation_item = majit_ir::rvec::vec_item_spelling(&ast)?.trim().to_string();
        return Some(RustVecProjection {
            kind,
            annotation_item,
        });
    }
    tyref_vec_one_word_str_view_item_kind(ty, llbc).map(|kind| RustVecProjection {
        kind,
        annotation_item: "GCREF".to_string(),
    })
}

/// `Option<Vec<one-word>>` by value or behind one shared borrow.
///
/// `option_nonzero_word_kind_inner` peels `&Option<Vec>` the same way
/// (`tyref_shared_borrow_option_pointee`) before the FLAG_UNSIGNED overlay.
pub(in crate::front::mir) fn option_of_rust_vec_including_shared_borrow(
    ty: &TyRef,
    llbc: &Llbc,
) -> bool {
    let peeled = tyref_shared_borrow_option_pointee(ty, llbc);
    tyref_option_of_rust_vec_item_kind(peeled.as_ref().unwrap_or(ty), llbc).is_some()
}

/// Value type of an `Option<Vec<one-word>>` field.
///
/// A named field is the FLAG_UNSIGNED header overlay
/// (`rrustvec.rs rust_vec_lltype`). A tuple item of that Option is a
/// boxed GCREF (`rtuple.py` `TUPLE_TYPE`); `tyref_to_value_type_with`
/// still paints the Charon `Option<Vec>` as Int.
pub(in crate::front::mir) fn option_of_rust_vec_field_value_type(
    place_ty: &TyRef,
    field_ty: &TyRef,
    owner_root: &str,
    llbc: &Llbc,
) -> Option<ValueType> {
    if !option_of_rust_vec_including_shared_borrow(place_ty, llbc)
        && !option_of_rust_vec_including_shared_borrow(field_ty, llbc)
    {
        return None;
    }
    if majit_ir::descr::is_shaped_tuple_name(owner_root)
        || majit_ir::descr::is_ll_tuple_name(owner_root)
    {
        Some(ValueType::Ref(None))
    } else {
        Some(ValueType::Unsigned)
    }
}

pub(in crate::front::mir) fn tyref_rust_vec_item_kind(
    ty: &TyRef,
    llbc: &Llbc,
) -> Option<majit_ir::rvec::VecItemKind> {
    tyref_rust_vec_projection(ty, llbc).map(|proj| proj.kind)
}

/// Native `{cap, ptr, len}` `Vec` whose item is not one word, and not
/// by-value `Vec<String>` (`RPY_LIST_OF_STR`). By value, behind a
/// borrow, or behind a raw pointer (`tyref_rust_vec_adt_node`).
/// Length is `ll_vec_as_len` / `getfield "len"` (`rlist.py` `ll_length`,
/// `rrustvec.rs` `RustVecRepr::rtype_len`), never `getarraysize`.
/// Fast structural reject for [`tyref_is_native_kind_none_vec`] so non-`Vec`
/// locals skip AST rendering and `tyref_input_class_root`.
fn tyref_can_be_native_kind_none_vec(ty: &TyRef, llbc: &Llbc) -> bool {
    let Some(mut node) = tyref_node(ty, llbc) else {
        return false;
    };
    for _ in 0..24 {
        let Some(obj) = node.as_object() else {
            return false;
        };
        let Some((tag, payload)) = super::type_node_entry(obj) else {
            return true;
        };
        match tag {
            "Deduplicated" => {
                let Some(id) = payload.as_u64() else {
                    return true;
                };
                let Some(body) = llbc.dedup_body(id) else {
                    return false;
                };
                node = body;
            }
            "Value" | "HashConsedValue" => {
                let Some(arr) = payload.as_array().filter(|a| a.len() == 2) else {
                    return true;
                };
                node = &arr[1];
            }
            "Ref" => {
                let Some(inner) = payload.as_array().and_then(|a| a.get(1)) else {
                    return false;
                };
                node = inner;
            }
            "RawPtr" => {
                let Some(inner) = payload.as_array().and_then(|a| a.first()) else {
                    return false;
                };
                node = inner;
            }
            "Scalar" | "Literal" | "FnPtr" | "FnDef" | "DynTrait" | "TypeVar" | "Array"
            | "Slice" | "Tuple" => return false,
            "Adt" => {
                let Some(adt) = payload.as_object() else {
                    return true;
                };
                if adt.get("builtin").is_some_and(|b| !b.is_null()) {
                    return false;
                }
                if let Some(def_id) = adt.get("id").and_then(serde_json::Value::as_u64) {
                    let Some(td) = llbc.type_by_id(def_id) else {
                        return false;
                    };
                    if matches!(td.kind, TypeDeclKind::Alias(_)) {
                        return true;
                    }
                    let path = td.item_meta.name_path_str();
                    return path == "Vec"
                        || path.ends_with("::Vec")
                        || path == "Option"
                        || path.ends_with("::Option")
                        || crate::front::std_identity::is_std_cell_wrapper_path(path);
                }
                if let Some(path) = adt
                    .get("id")
                    .and_then(|i| i.get("Path"))
                    .and_then(serde_json::Value::as_str)
                {
                    return path == "Vec"
                        || path.ends_with("::Vec")
                        || path == "Option"
                        || path.ends_with("::Option")
                        || crate::front::std_identity::is_std_cell_wrapper_path(path);
                }
                return true;
            }
            _ => return true,
        }
    }
    true
}

pub(in crate::front::mir) fn tyref_is_native_kind_none_vec(ty: &TyRef, llbc: &Llbc) -> bool {
    if !tyref_can_be_native_kind_none_vec(ty, llbc) {
        return false;
    }
    if tyref_is_by_value_vec_string(ty, llbc) {
        return false;
    }
    if tyref_rust_vec_item_kind(ty, llbc).is_some() {
        return false;
    }
    if tyref_rust_vec_adt_node(ty, llbc).is_some() {
        return true;
    }
    if native_kind_none_vec_spelling(&tyref_to_ast_string(ty, llbc)) {
        return true;
    }
    tyref_input_class_root(ty, llbc, no_tombstoned_leaves(), None)
        .as_deref()
        .is_some_and(native_kind_none_vec_spelling)
}

/// `*mut Vec<T>` / `*const Vec<T>` (and `&*mut Vec<T>`) of a kind-None
/// native `Vec`. Bare `Vec<T>` and `&Vec<T>` return `false`.
pub(in crate::front::mir) fn tyref_is_raw_ptr_native_kind_none_vec(
    ty: &TyRef,
    llbc: &Llbc,
) -> bool {
    tyref_node(ty, llbc)
        .and_then(|n| strip_ty_wrappers(n, llbc))
        .is_some_and(|n| n.get("RawPtr").is_some())
        && tyref_is_native_kind_none_vec(ty, llbc)
}

/// `&Vec<T>` / `&mut Vec<T>` of a kind-None native `Vec` (never bare
/// `Vec<T>` or `*mut Vec<T>`).
pub(in crate::front::mir) fn tyref_is_ref_native_kind_none_vec(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_node(ty, llbc)
        .and_then(|n| strip_ty_indirections(n, llbc))
        .is_some_and(|n| {
            n.get("Ref").is_some()
                && strip_ty_wrappers(n, llbc).is_some_and(|inner| inner.get("RawPtr").is_none())
        })
        && tyref_is_native_kind_none_vec(ty, llbc)
}

fn place_is_native_vec_header(place: &Place, mark: &[bool], llbc: &Llbc) -> bool {
    if tyref_is_raw_ptr_native_kind_none_vec(&place.ty, llbc) {
        return true;
    }
    match &place.kind {
        PlaceKind::Local(i) => mark.get(*i as usize).copied().unwrap_or(false),
        PlaceKind::Projection(inner, _) => place_is_native_vec_header(inner, mark, llbc),
        PlaceKind::Global { .. } | PlaceKind::Unknown => false,
    }
}

/// Locals that hold a 24-byte native `{cap, ptr, len}` kind-None `Vec<T>`
/// header rather than a 16-byte GC `ListRepr` `Vec<T>` local: `*mut Vec<T>` /
/// `*const Vec<T>`, `&Vec<T>` / `&mut Vec<T>` parameters or call results
/// (`w_bytearray_vec_mut`, `w_array_vec_mut`), and aliases/reborrows derived
/// from them (`&*ba.data`). A `&mut [u8]` that is `Vec::as_mut_slice` /
/// `deref_mut` of such a header, or a whole copy / reborrow of one, is the
/// same header word ([`tyref_is_mut_u8_slice`]). Owned `Adt(Vec<T>)` locals
/// and `&owned_local` borrows stay `false`.
pub(in crate::front::mir) fn native_vec_header_locals(
    body: &Unstructured,
    llbc: &Llbc,
) -> Vec<bool> {
    let n = body.locals.locals.len();
    let arg_count = body.locals.arg_count as usize;
    let mut native = vec![false; n];
    for (i, local) in body.locals.locals.iter().enumerate() {
        if tyref_is_raw_ptr_native_kind_none_vec(&local.ty, llbc)
            || (i >= 1 && i <= arg_count && tyref_is_ref_native_kind_none_vec(&local.ty, llbc))
        {
            native[i] = true;
        }
    }
    for bb in body.body() {
        if let Ok(TermKind::Call { call, .. }) = bb.term_ref(llbc)
            && let PlaceKind::Local(dest) = call.dest.kind
        {
            let dest = dest as usize;
            if dest < n
                && (tyref_is_raw_ptr_native_kind_none_vec(&call.dest.ty, llbc)
                    || tyref_is_ref_native_kind_none_vec(&call.dest.ty, llbc))
            {
                native[dest] = true;
            }
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for bb in body.body() {
            if let Ok(TermKind::Call { call, .. }) = bb.term_ref(llbc)
                && let PlaceKind::Local(dest) = call.dest.kind
                && let dest = dest as usize
                && dest < n
                && !native[dest]
                && tyref_is_mut_u8_slice(&call.dest.ty, llbc)
                && let CallFunc::Regular(reg) = &call.func
                && regular_call_name_path(reg, llbc)
                    .is_some_and(|path| path_is_vec_slice_view(&path))
                && let Some(Operand::Copy(vec) | Operand::Move(vec)) = call.args.first()
                && place_is_native_vec_header(vec, &native, llbc)
            {
                native[dest] = true;
                changed = true;
            }
            for st in &bb.statements {
                let Ok(StmtKind::Assign(place, rvalue)) = st.stmt_kind_ref() else {
                    continue;
                };
                let PlaceKind::Local(dest) = place.kind else {
                    continue;
                };
                let dest = dest as usize;
                if dest >= n || native[dest] {
                    continue;
                }
                if tyref_is_mut_u8_slice(&place.ty, llbc) {
                    if whole_local_copy_source(rvalue)
                        .or_else(|| atomic_pure_reborrow_source(rvalue))
                        .is_some_and(|src| native.get(src).copied().unwrap_or(false))
                    {
                        native[dest] = true;
                        changed = true;
                    }
                    continue;
                }
                if !(tyref_is_raw_ptr_native_kind_none_vec(&place.ty, llbc)
                    || tyref_is_ref_native_kind_none_vec(&place.ty, llbc))
                {
                    continue;
                }
                let src_is_native = match rvalue {
                    Rvalue::Use(Operand::Copy(p) | Operand::Move(p), _)
                    | Rvalue::Cast(_, Operand::Copy(p) | Operand::Move(p), _) => {
                        place_is_native_vec_header(p, &native, llbc)
                    }
                    Rvalue::Ref { place: p, .. } | Rvalue::RawPtr { place: p, .. } => {
                        place_is_native_vec_header(p, &native, llbc)
                    }
                    _ => false,
                };
                if src_is_native {
                    native[dest] = true;
                    changed = true;
                }
            }
        }
    }
    native
}

/// `vec_item_spelling` of a kind-None native Vec (`Vec<u8>`,
/// `*mut Vec<u8>`). One-word items and by-value `String` / `Wtf8Buf`
/// (`RPY_LIST_OF_STR`) stay off this path.
pub(in crate::front::mir) fn native_kind_none_vec_spelling(spelling: &str) -> bool {
    let Some(item) = majit_ir::rvec::vec_item_spelling(spelling) else {
        return false;
    };
    if majit_ir::rvec::rust_vec_item_kind_for_spelling(spelling, crate::layout::target_word_size())
        .is_some()
    {
        return false;
    }
    !matches!(item, "String" | "Wtf8Buf")
        && !item.ends_with("::String")
        && !item.ends_with("::Wtf8Buf")
}

/// `Vec<&str>` and the other one-word STR-view items: the item is a `Ref`
/// whose pointee is rstr `STR` ([`tyref_is_one_word_str_view`]). Requiring
/// the `Ref` wrapper keeps by-value `String` / `Wtf8Buf` on
/// `RPY_LIST_OF_STR`.
fn tyref_vec_one_word_str_view_item_kind(
    ty: &TyRef,
    llbc: &Llbc,
) -> Option<majit_ir::rvec::VecItemKind> {
    let node = tyref_rust_vec_adt_node(ty, llbc)?;
    let item = adt_node_type_subst(node, llbc).into_iter().next()?;
    let item_ty = TyRef::Other(item.into());
    let item_node = tyref_node(&item_ty, llbc).and_then(|n| strip_ty_indirections(n, llbc))?;
    if item_node.get("Ref").is_none() {
        return None;
    }
    tyref_is_one_word_str_view(&item_ty, llbc).then_some(majit_ir::rvec::VecItemKind::Ref)
}

/// Item `TyRef` of an `alloc::vec::Vec<T>` (`rrustvec.rs` item `lowleveltype`).
pub(in crate::front::mir) fn tyref_rust_vec_item_ty(ty: &TyRef, llbc: &Llbc) -> Option<TyRef> {
    let node = tyref_rust_vec_adt_node(ty, llbc)?;
    let item = node
        .get("Adt")?
        .get("generics")?
        .get("types")?
        .as_array()?
        .first()?;
    let stripped = strip_ty_indirections(item, llbc).unwrap_or(item);
    Some(TyRef::Other(stripped.clone().into()))
}

/// Whether `ty` is `Vec<u8>` (by value, borrow, or raw pointer). The
/// producing call's item Scalar is the one source; `u8` has no one-word
/// helper kind, and a payload-enum item must not share that origin view.
pub(in crate::front::mir) fn tyref_rust_vec_item_is_u8(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_rust_vec_adt_node(ty, llbc)
        .and_then(|node| {
            node.get("Adt")?
                .get("generics")?
                .get("types")?
                .as_array()?
                .first()
        })
        .and_then(|item| json_ty_scalar_element_spelling(item, llbc))
        .as_deref()
        == Some("u8")
}

/// Register kind of a one-word `Vec` / slice item type node.
pub(in crate::front::mir) fn rust_vec_item_kind_of_item_node(
    item: &serde_json::Value,
    llbc: &Llbc,
) -> Option<majit_ir::rvec::VecItemKind> {
    let spelling = charon_type_value_to_ast_string(item, llbc, 0);
    if json_ty_is_objectptr(item, llbc)
        || object_pointer_item_spelling(&spelling)
        || spelling == "GCREF"
        || spelling.ends_with("::GCREF")
    {
        return Some(majit_ir::rvec::VecItemKind::Ref);
    }
    let item_ty = TyRef::Other(item.clone().into());
    if tyref_is_raw_pointer(&item_ty, llbc) {
        return match tyref_to_value_type(&item_ty, llbc) {
            ValueType::Ref(_) => Some(majit_ir::rvec::VecItemKind::Ref),
            ValueType::Int | ValueType::Unsigned => Some(majit_ir::rvec::VecItemKind::Int),
            ValueType::Float => Some(majit_ir::rvec::VecItemKind::Float),
            // Ptr(STR) is a reference word in the slice; recast to
            // SomeString at the list boundary (`rlist.py`
            // `AbstractBaseListRepr.recast`).
            ValueType::Str => Some(majit_ir::rvec::VecItemKind::Ref),
            _ => None,
        };
    }
    majit_ir::rvec::vec_item_kind_for_spelling(&spelling, crate::layout::target_word_size())
}

/// [`tyref_rust_vec_item_kind`] for a `Vec` held by value, whose three
/// header words live inline in the owner. A borrowed or raw-pointer `Vec`
/// is one pointer word.
pub(in crate::front::mir) fn tyref_inline_rust_vec_item_kind(
    ty: &TyRef,
    llbc: &Llbc,
) -> Option<majit_ir::rvec::VecItemKind> {
    let obj = tyref_node(ty, llbc)?.as_object()?;
    if obj.contains_key("Ref") || obj.contains_key("RawPtr") {
        return None;
    }
    tyref_rust_vec_item_kind(ty, llbc)
}

/// Item spelling of [`tyref_rust_vec_projection`]'s `Vec` (`usize`, `i64`,
/// `GCREF`, …).
pub(in crate::front::mir) fn tyref_rust_vec_item_spelling(
    ty: &TyRef,
    llbc: &Llbc,
) -> Option<String> {
    tyref_rust_vec_projection(ty, llbc).map(|proj| proj.annotation_item)
}

/// `Vec<PyObjectRef>` / `Vec<*mut PyObject>`, by value or behind one
/// borrow or raw pointer. The slice view of this vec is one object array.
pub(in crate::front::mir) fn tyref_is_object_pointer_rust_vec(ty: &TyRef, llbc: &Llbc) -> bool {
    let Some(mut node) = tyref_node(ty, llbc).and_then(|node| strip_ty_wrappers(node, llbc)) else {
        return false;
    };
    if let Some(pointee) = node
        .get("RawPtr")
        .and_then(serde_json::Value::as_array)
        .and_then(|arr| arr.first())
    {
        let Some(peeled) = strip_ty_wrappers(pointee, llbc) else {
            return false;
        };
        node = peeled;
    }
    let Some(id) = adt_node_def_id(node) else {
        return false;
    };
    if llbc
        .type_by_id(id)
        .is_none_or(|td| td.item_meta.name_path_str() != "alloc::vec::Vec")
    {
        return false;
    }
    let Some(item) = node
        .pointer("/Adt/generics/types")
        .and_then(serde_json::Value::as_array)
        .and_then(|types| types.first())
    else {
        return false;
    };
    json_ty_is_objectptr(item, llbc)
        || object_pointer_item_spelling(&charon_type_value_to_ast_string(item, llbc, 0))
}

/// By-value `Vec<PyObjectRef>` / `Vec<*mut PyObject>` formal.
///
/// `RustVecLayout::ByValue` is the native `{ptr,len,cap}` header
/// (`rrustvec.rs` `RustVecRepr`). A borrow or raw pointer of that Vec is
/// `HeaderPtr` and stays the address word. Slice formals (`&[T]`) are
/// not Vec.
pub(in crate::front::mir) fn tyref_is_by_value_object_pointer_vec(ty: &TyRef, llbc: &Llbc) -> bool {
    matches!(
        tyref_rust_vec_adt_node_and_layout(ty, llbc),
        Some((_, RustVecLayout::ByValue))
    ) && tyref_is_object_pointer_rust_vec(ty, llbc)
}

/// Call arguments with each pair slice's length right after its pointer.
pub(in crate::front::mir) fn splice_pair_lens(
    args: Vec<Variable>,
    pair_lens: Vec<(usize, Variable)>,
) -> Vec<Variable> {
    let mut lens = pair_lens.into_iter().peekable();
    let mut out = Vec::with_capacity(args.len() + lens.len());
    for (index, arg) in args.into_iter().enumerate() {
        out.push(arg);
        if let Some((_, len)) = lens.next_if(|(at, _)| *at == index) {
            out.push(len);
        }
    }
    out
}

/// Call-arg index of each MIR parameter after [`splice_pair_lens`].
/// Same walk as the splice (`callparse.getrinputs` /
/// `InputParam::{Whole, Data, Length}` / `pygraph_initial_block`).
pub(in crate::front::mir) fn spliced_param_positions(
    n_params: usize,
    pair_lens: &[(usize, Variable)],
) -> Vec<usize> {
    let mut lens = pair_lens.iter().peekable();
    let mut positions = Vec::with_capacity(n_params);
    let mut out_len = 0;
    for index in 0..n_params {
        positions.push(out_len);
        out_len += 1;
        if lens.next_if(|(at, _)| *at == index).is_some() {
            out_len += 1;
        }
    }
    positions
}

/// Insert the discriminant word before each residual tagged
/// `Option<*mut T>` payload. `discs` is `(mir_index, disc)`.
pub(in crate::front::mir) fn splice_tagged_option_discs(
    args: Vec<Variable>,
    discs: Vec<(usize, Variable)>,
) -> Vec<Variable> {
    let mut discs = discs.into_iter().peekable();
    let mut out = Vec::with_capacity(args.len() + discs.len());
    for (index, arg) in args.into_iter().enumerate() {
        if let Some((_, disc)) = discs.next_if(|(at, _)| *at == index) {
            out.push(disc);
        }
        out.push(arg);
    }
    out
}

fn shift_pair_lens_for_tagged(
    pair_lens: Vec<(usize, Variable)>,
    tagged: &[(usize, Variable)],
) -> Vec<(usize, Variable)> {
    pair_lens
        .into_iter()
        .map(|(at, len)| {
            let shift = tagged.iter().filter(|(i, _)| *i < at).count();
            (at + shift, len)
        })
        .collect()
}

/// Residual tagged-option discs, then pair-slice lengths.
pub(in crate::front::mir) fn splice_call_arg_words(
    args: Vec<Variable>,
    pair_lens: Vec<(usize, Variable)>,
    tagged_discs: Vec<(usize, Variable)>,
) -> Vec<Variable> {
    let pair_lens = shift_pair_lens_for_tagged(pair_lens, &tagged_discs);
    let args = splice_tagged_option_discs(args, tagged_discs);
    splice_pair_lens(args, pair_lens)
}

/// Item kinds whose `&[T]` / `&mut [T]` locals the front end carries as the
/// `(ptr, len)` pair: the pointer in the local itself and the length in its
/// shadow slot (see [`pair_len_shadows`]).
///
/// A shared object-pointer slice (`&[PyObjectRef]`) is the length-prefixed
/// object array, one `Ref` word (`arraylen_gc` / `getarrayitem_gc`). A
/// mutable object-pointer slice (`&mut [PyObjectRef]`) is the pair: the
/// view that aliases a `Vec`'s item buffer (`pair_of_vec`).
pub(in crate::front::mir) const PAIR_SLICE_ITEM_KINDS: &[majit_ir::rvec::VecItemKind] = &[
    majit_ir::rvec::VecItemKind::Int,
    majit_ir::rvec::VecItemKind::Ref,
];

/// The attribute holding the length word of the pair slice whose pointer
/// word an aggregate stores under `field`.
pub(crate) fn pair_len_field_name(field: &str) -> String {
    format!("{field}.len")
}

/// Discriminant word of a host-tagged `Option<*mut T>` / `Option<*const T>`
/// field. The payload keeps the original field name at `+word`.
pub(crate) fn tagged_raw_option_disc_field_name(field: &str) -> String {
    format!("{field}.__discriminant")
}

/// Generated residual trampoline (`helper_call_target_fn_name`).
const HELPER_CALL_TARGET_PREFIX: &str = "__majit_call_target_";

/// Original FunDecl formals that the trampoline splits into tag +
/// payload (`__majit_arg_{i}_payload`). `n_inputs` is the source
/// arity; trampoline locals are the word list.
pub(in crate::front::mir) fn tagged_formals_from_trampoline_arg_names(
    n_inputs: usize,
    arg_names: &[Option<&str>],
) -> Vec<bool> {
    let mut tagged = vec![false; n_inputs];
    for name in arg_names {
        let Some(name) = name else {
            continue;
        };
        let Some(rest) = name.strip_prefix("__majit_arg_") else {
            continue;
        };
        let Some(idx) = rest.strip_suffix("_payload") else {
            continue;
        };
        if let Ok(i) = idx.parse::<usize>()
            && i < n_inputs
        {
            tagged[i] = true;
        }
    }
    tagged
}

fn trampoline_arg_names(fd: &FunDecl) -> Vec<Option<String>> {
    let Some(locals) = fd.unstructured_locals() else {
        return Vec::new();
    };
    locals
        .locals
        .iter()
        .skip(1)
        .take(locals.arg_count as usize)
        .map(|local| local.name.clone())
        .collect()
}

/// `__majit_call_target_{leaf}` sibling of `fd` in the same impl or
/// module. The leaf is `fd`'s own last segment, not a helper-name
/// special case.
pub(in crate::front::mir) fn helper_call_target_trampoline<'a>(
    llbc: &'a Llbc,
    fd: &'a FunDecl,
) -> Option<&'a FunDecl> {
    let path = fd.item_meta.name_path_str();
    let leaf = path.rsplit("::").next()?;
    if leaf.starts_with(HELPER_CALL_TARGET_PREFIX) {
        return Some(fd);
    }
    let (prefix, _) = path.rsplit_once("::")?;
    llbc.helper_call_target_trampoline_for_path(prefix, leaf)
}

fn tagged_formals_from_trampoline_fun_decl(trampoline: &FunDecl, n_inputs: usize) -> Vec<bool> {
    let owned = trampoline_arg_names(trampoline);
    let names: Vec<Option<&str>> = owned.iter().map(|name| name.as_deref()).collect();
    tagged_formals_from_trampoline_arg_names(n_inputs, &names)
}

/// rustc two-word `Option<*mut T>` formals recovered from the generated
/// trampoline when Charon folded those formals to `RawPtr`.
pub(crate) fn tagged_formals_from_dont_look_inside_trampoline(
    llbc: &Llbc,
    fd: &FunDecl,
    n_inputs: usize,
) -> Vec<bool> {
    helper_call_target_trampoline(llbc, fd)
        .map(|trampoline| tagged_formals_from_trampoline_fun_decl(trampoline, n_inputs))
        .unwrap_or_else(|| vec![false; n_inputs])
}

/// Same recovery keyed by the graph name's last segment, for startblock
/// emit that has the graph but not the FunDecl.
pub(in crate::front::mir) fn tagged_formals_from_call_target_trampoline_leaf(
    llbc: &Llbc,
    graph_name: &str,
    n_inputs: usize,
) -> Vec<bool> {
    let leaf = graph_name.rsplit("::").next().unwrap_or(graph_name);
    if leaf.starts_with(HELPER_CALL_TARGET_PREFIX) {
        return vec![false; n_inputs];
    }
    let Some(trampoline) = llbc.helper_call_target_trampoline_by_leaf(leaf) else {
        return vec![false; n_inputs];
    };
    tagged_formals_from_trampoline_fun_decl(trampoline, n_inputs)
}

/// The enabled item kind of an aggregate field of type `ty` that holds a
/// pair slice: one `Ref` / `RawPtr` over `[T]`
/// ([`tyref_pair_slice_item_kind`]). `&&[T]` storage is one pointer word
/// (`symbolic.py` `get_size` of the field TYPE; `descr.py`
/// `get_field_descr`).
pub(in crate::front::mir) fn tyref_pair_field_kind(
    ty: &TyRef,
    llbc: &Llbc,
) -> Option<majit_ir::rvec::VecItemKind> {
    tyref_pair_slice_item_kind(ty, llbc)
        .filter(|kind| PAIR_SLICE_ITEM_KINDS.contains(kind))
        // A struct field of `&mut [PyObjectRef]` stays the one-word object
        // array. Body locals of that type are the `{ptr, len}` view.
        .filter(|_| !tyref_is_object_pointer_mut_slice_or_iter(ty, llbc))
}

/// One extra `Ref` whose referent is a pair slice (`&&[T]`, `&mut &[T]`).
/// Field storage of that type is one pointer word ([`tyref_pair_field_kind`]);
/// a Deref of the local aliases the pair (`pair_place_parts`).
pub(in crate::front::mir) fn tyref_ref_to_pair_slice_item_kind(
    ty: &TyRef,
    llbc: &Llbc,
) -> Option<majit_ir::rvec::VecItemKind> {
    let node = strip_ty_indirections(tyref_node(ty, llbc)?, llbc)?;
    let referent = node.get("Ref")?.as_array()?.get(1)?;
    tyref_pair_slice_item_kind(&TyRef::Other(referent.clone().into()), llbc)
        .filter(|kind| PAIR_SLICE_ITEM_KINDS.contains(kind))
}

/// [`tyref_pair_field_kind`] over a rendered field spelling, where a
/// reference renders as its referent: `[T]` is a borrowed slice, since no
/// field holds an unsized slice by value.
pub(crate) fn spelling_pair_field_kind(spelling: &str) -> Option<majit_ir::rvec::VecItemKind> {
    let spelling = spelling.trim();
    // Same shapes as [`tyref_pair_field_kind`]: one `Ref` / `RawPtr` over
    // a slice ([`tyref_pair_slice_item_kind`]). `&&[T]` / `&mut &[T]` is
    // one pointer word (`symbolic.py` `get_size`). `*const &[T]` is one
    // pointer word.
    spelling_bare_slice_pair_kind(spelling).or_else(|| spelling_one_level_pair_slice(spelling))
}

/// One `&` / `&mut` / `*const` / `*mut` over a pair slice, the spelling
/// of [`tyref_pair_slice_item_kind`].
fn spelling_one_level_pair_slice(spelling: &str) -> Option<majit_ir::rvec::VecItemKind> {
    let inner = spelling
        .strip_prefix("*const ")
        .or_else(|| spelling.strip_prefix("*mut "))
        .or_else(|| spelling.strip_prefix("&mut "))
        .or_else(|| spelling.strip_prefix('&'))?;
    spelling_bare_slice_pair_kind(inner.trim())
}

fn spelling_bare_slice_pair_kind(spelling: &str) -> Option<majit_ir::rvec::VecItemKind> {
    let spelling = spelling.trim();
    if !(spelling.starts_with('[') && spelling.ends_with(']'))
        || shaped_array_parts(spelling).is_some()
    {
        return None;
    }
    let item = spelling[1..spelling.len() - 1].trim();
    if object_pointer_item_spelling(item) {
        return None;
    }
    majit_ir::rvec::rust_slice_item_kind_for_spelling(spelling, crate::layout::target_word_size())
        .filter(|kind| PAIR_SLICE_ITEM_KINDS.contains(kind))
}

/// Peeled `[PyObjectRef]` / `Slice<*mut PyObject>`: one GcArray word.
pub(in crate::front::mir) fn peeled_slice_item_is_object_pointer(spelling: &str) -> bool {
    f1_slice_item(spelling).is_some_and(object_pointer_item_spelling)
}

/// `GCREF` / `majit_gc::GCREF`: a GC box, not a host pointer. A `[GCREF; N]`
/// is a `GcArray` or a `push_roots` livevar list (`shadowstack.py`), not a
/// raw `lltype.malloc(Array(T), N, flavor='raw')` buffer.
pub(in crate::front::mir) fn gcref_item_spelling(item: &str) -> bool {
    let item = item.trim();
    item == "GCREF" || item.ends_with("::GCREF")
}

/// The item kind of `Option<&[T]>` / `Option<&mut [T]>` when the payload
/// slice is a pair. `None` is a null item pointer; both words are the pair.
pub(in crate::front::mir) fn tyref_option_pair_slice_item_kind(
    ty: &TyRef,
    llbc: &Llbc,
) -> Option<majit_ir::rvec::VecItemKind> {
    let payload = crate::front::result_exc::tyref_option_payload(ty, llbc)?;
    tyref_pair_slice_item_kind(&payload, llbc).filter(|kind| PAIR_SLICE_ITEM_KINDS.contains(kind))
}

/// The item kind of `Result<&[T], PyError>` when the Ok payload is a pair.
/// After `result_exc` projects `Result` → `T`, `T` is the naked pair unless
/// the body is a `BytesBlock.chars` view.
fn tyref_result_pair_slice_item_kind(
    ty: &TyRef,
    llbc: &Llbc,
    spec: crate::ErrorCarrierSpec<'_>,
) -> Option<majit_ir::rvec::VecItemKind> {
    if !crate::front::result_exc::tyref_is_result_of_carrier(ty, llbc, spec) {
        return None;
    }
    let payload = crate::front::result_exc::tyref_result_ok(ty, llbc)?;
    tyref_pair_slice_item_kind(&payload, llbc).filter(|kind| PAIR_SLICE_ITEM_KINDS.contains(kind))
}

/// `&[PyObjectRef]` / `&[*mut PyObject]` (and the mut / raw-pointer
/// spellings): the length-prefixed object array, one GcArray word.
pub(in crate::front::mir) fn tyref_is_object_pointer_slice(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_object_pointer_slice_mutability(ty, llbc).is_some()
}

/// Shared / const object-pointer slice: one GcArray word. Mut slices of
/// the same items are the `{ptr, len}` pair and stay out.
pub(in crate::front::mir) fn tyref_is_object_pointer_gcarray_slice(
    ty: &TyRef,
    llbc: &Llbc,
) -> bool {
    matches!(
        tyref_object_pointer_slice_mutability(ty, llbc),
        Some("Shared" | "Const")
    )
}

/// `&mut T`: an exclusive reference, as opposed to `&T` or a raw pointer.
pub(in crate::front::mir) fn tyref_is_mut_ref(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_node(ty, llbc)
        .and_then(|node| strip_ty_indirections(node, llbc))
        .and_then(|node| node.get("Ref"))
        .and_then(serde_json::Value::as_array)
        .and_then(|arr| arr.get(2))
        .and_then(serde_json::Value::as_str)
        == Some("Mut")
}

/// `&T` whose pointee is a `PyObject` pointer — the argument of
/// `slice::from_ref` that becomes `newlist(x)`.
pub(in crate::front::mir) fn tyref_is_shared_ref_to_object_pointer(
    ty: &TyRef,
    llbc: &Llbc,
) -> bool {
    let Some(node) = tyref_node(ty, llbc).and_then(|node| strip_ty_indirections(node, llbc)) else {
        return false;
    };
    let Some(arr) = node.get("Ref").and_then(serde_json::Value::as_array) else {
        return false;
    };
    let Some(kind) = arr.get(2).and_then(serde_json::Value::as_str) else {
        return false;
    };
    if kind != "Shared" && kind != "Const" {
        return false;
    }
    let Some(pointee) = arr.get(1) else {
        return false;
    };
    let pointee = strip_ty_indirections(pointee, llbc).unwrap_or(pointee);
    json_ty_is_objectptr(pointee, llbc)
        || object_pointer_item_spelling(&charon_type_value_to_ast_string(pointee, llbc, 0))
}

/// Mutability of an object-pointer slice: `"Shared"` / `"Const"` for
/// `&[T]` / `*const [T]`, `"Mut"` for `&mut [T]` / `*mut [T]`.
pub(in crate::front::mir) fn tyref_object_pointer_slice_mutability<'l>(
    ty: &'l TyRef,
    llbc: &'l Llbc,
) -> Option<&'l str> {
    let node = tyref_node(ty, llbc).and_then(|node| strip_ty_indirections(node, llbc))?;
    let (pointee, kind) = match (node.get("Ref"), node.get("RawPtr")) {
        (Some(reference), _) => {
            let arr = reference.as_array()?;
            (arr.get(1)?, arr.get(2).and_then(serde_json::Value::as_str)?)
        }
        (None, Some(raw)) => {
            let arr = raw.as_array()?;
            (
                arr.first()?,
                arr.get(1).and_then(serde_json::Value::as_str)?,
            )
        }
        (None, None) => return None,
    };
    let pointee = strip_ty_indirections(pointee, llbc)?;
    let item = pointee
        .get("Slice")
        .and_then(serde_json::Value::as_array)
        .and_then(|arr| arr.first())?;
    (json_ty_is_objectptr(item, llbc)
        || object_pointer_item_spelling(&charon_type_value_to_ast_string(item, llbc, 0)))
    .then_some(kind)
}

/// The element node of `[T]` behind `&` / `&mut` / `*const` / `*mut` / `Box`.
/// `str` and `dyn Trait` have no `Slice` node, so they answer `None`.
pub(in crate::front::mir) fn tyref_slice_elem<'l>(
    ty: &'l TyRef,
    llbc: &'l Llbc,
) -> Option<&'l serde_json::Value> {
    let node = strip_ty_indirections(tyref_node(ty, llbc)?, llbc)?;
    let pointee = if let Some(pointee) = type_node_box_pointee(node, llbc) {
        pointee
    } else {
        match (node.get("Ref"), node.get("RawPtr")) {
            (Some(reference), _) => reference.as_array()?.get(1)?,
            (None, Some(raw)) => raw.as_array()?.first()?,
            (None, None) => return None,
        }
    };
    let pointee = strip_ty_indirections(pointee, llbc)?;
    pointee.get("Slice")?.as_array()?.first()
}

/// Unsubstituted `&[T]` / `*const [T]` whose item is still a `TypeVar`
/// or `TraitType`. An opaque std helper keeps that one-word ABI
/// (`pair_or_window_fun_inputs`); a specialized body substitutes first.
pub(in crate::front::mir) fn tyref_slice_item_is_generic_param(ty: &TyRef, llbc: &Llbc) -> bool {
    let Some(node) = tyref_node(ty, llbc).and_then(|n| strip_ty_indirections(n, llbc)) else {
        return false;
    };
    let Some(pointee) = (match (node.get("Ref"), node.get("RawPtr")) {
        (Some(reference), _) => reference.as_array().and_then(|arr| arr.get(1)),
        (None, Some(raw)) => raw.as_array().and_then(|arr| arr.first()),
        (None, None) => None,
    }) else {
        return false;
    };
    let Some(pointee) = strip_ty_indirections(pointee, llbc) else {
        return false;
    };
    let Some(item) = pointee
        .get("Slice")
        .and_then(serde_json::Value::as_array)
        .and_then(|arr| arr.first())
        .and_then(|item| strip_ty_indirections(item, llbc))
    else {
        return false;
    };
    item.get("TraitType").is_some() || item.get("TypeVar").is_some()
}

/// The item kind of a `&[T]` / `&mut [T]` / `*const [T]` / `*mut [T]` whose
/// items are one word: a fat pointer, one level over a slice.  `&str`, a
/// host `&[u8]`, and a borrow of a fixed-length array answer `None`.
pub(in crate::front::mir) fn tyref_pair_slice_item_kind(
    ty: &TyRef,
    llbc: &Llbc,
) -> Option<majit_ir::rvec::VecItemKind> {
    let node = strip_ty_indirections(tyref_node(ty, llbc)?, llbc)?;
    // `&[T]` spells `{"Ref": [region, pointee, kind]}`, `*const [T]`
    // `{"RawPtr": [pointee, kind]}`.
    let pointee = match (node.get("Ref"), node.get("RawPtr")) {
        (Some(reference), _) => reference.as_array()?.get(1)?,
        (None, Some(raw)) => raw.as_array()?.first()?,
        (None, None) => return None,
    };
    let pointee = strip_ty_indirections(pointee, llbc)?;
    // `[T]` spells `{"Slice": [elem, trait_ref]}`.
    let item = pointee.get("Slice")?.as_array()?.first()?;
    if let Some(kind) = pair_item_kind_of_node(item, llbc) {
        return Some(kind);
    }
    // Object-pointer `&mut [T]` / `*mut [T]`: the `{ptr, len}` view that
    // aliases a `Vec` item buffer. A shared `&[T]` of those items is the
    // length-prefixed object array (`gcarray_from_pyobject_vec`).
    if slice_item_node_is_object_pointer(item, llbc)
        && (ref_kind_is_mut(ty, llbc) || raw_ptr_kind_is_mut(ty, llbc))
    {
        return Some(majit_ir::rvec::VecItemKind::Ref);
    }
    None
}

/// `&[T]` / `&mut [T]` / `*const [T]` / `*mut [T]`: a fat pointer one
/// level over a slice, with no item-kind filter. `&[u8]` is a fat slice;
/// `&str` and a borrow of a fixed-length array are not.
pub(in crate::front::mir) fn tyref_is_fat_slice(ty: &TyRef, llbc: &Llbc) -> bool {
    let Some(node) = tyref_node(ty, llbc).and_then(|node| strip_ty_indirections(node, llbc)) else {
        return false;
    };
    let Some(pointee) = (match (node.get("Ref"), node.get("RawPtr")) {
        (Some(reference), _) => reference.as_array().and_then(|arr| arr.get(1)),
        (None, Some(raw)) => raw.as_array().and_then(|arr| arr.first()),
        (None, None) => None,
    }) else {
        return false;
    };
    let Some(pointee) = strip_ty_indirections(pointee, llbc) else {
        return false;
    };
    pointee.get("Slice").is_some()
}

pub(in crate::front::mir) fn slice_item_node_is_object_pointer(
    item: &serde_json::Value,
    llbc: &Llbc,
) -> bool {
    json_ty_is_objectptr(item, llbc)
        || object_pointer_item_spelling(&charon_type_value_to_ast_string(item, llbc, 0))
}

/// The item kind of a one-word slice item type node.  A reference item `&T`
/// is an address in the slice but the referent's value everywhere else in
/// the value model, so it is never an item of the pair.  An object pointer
/// is the length-prefixed object array ([`crate::fat_ptr_layout::object_pointer_item_spelling`]).
///
/// A Rust slice is the `{ptr, len}` fat pointer itself, including when
/// the item is still a `TraitType` / `TypeVar` (a Copy associated type
/// or a type parameter occupies one word). A unique-impl projection
/// that spells a one-word type keeps that kind; an unresolved
/// projection is a word in the `Ref` bank.
pub(in crate::front::mir) fn pair_item_kind_of_node(
    item: &serde_json::Value,
    llbc: &Llbc,
) -> Option<majit_ir::rvec::VecItemKind> {
    if strip_ty_indirections(item, llbc)?.get("Ref").is_some() {
        return None;
    }
    if json_ty_is_objectptr(item, llbc) {
        return None;
    }
    if one_word_copy_struct_item(item, llbc).is_some() {
        return Some(majit_ir::rvec::VecItemKind::Int);
    }
    let spelling = charon_type_value_to_ast_string(item, llbc, 0);
    if object_pointer_item_spelling(&spelling) {
        return None;
    }
    if let Some(kind) = rust_vec_item_kind_of_item_node(item, llbc) {
        return Some(kind);
    }
    let node = strip_ty_indirections(item, llbc)?;
    (node.get("TraitType").is_some() || node.get("TypeVar").is_some())
        .then_some(majit_ir::rvec::VecItemKind::Ref)
}

/// One-word item kind of `*const T` / `*mut T` for `copy_nonoverlapping`.
pub(in crate::front::mir) fn raw_ptr_one_word_item_kind(
    ty: &TyRef,
    llbc: &Llbc,
) -> Option<majit_ir::rvec::VecItemKind> {
    let pointee = type_node_raw_ptr_pointee(tyref_node(ty, llbc)?, llbc)?;
    pair_item_kind_of_node(pointee, llbc)
}

/// `sizeof` of a `*const T` / `*mut T` pointee for `raw_memcopy` scaling.
pub(in crate::front::mir) fn raw_ptr_pointee_byte_size(ty: &TyRef, llbc: &Llbc) -> Option<u64> {
    let pointee = type_node_raw_ptr_pointee(tyref_node(ty, llbc)?, llbc)?;
    let size = json_ty_byte_size(pointee, llbc).or_else(|| json_ty_literal_byte_size(pointee))?;
    if size <= 0 {
        return None;
    }
    u64::try_from(size).ok()
}

/// The item kind of a `core::slice::iter::Iter<T>` / `IterMut<T>` over one-word
/// items.  Such an iterator local is a range iterator over the indices of the
/// slice, with the slice's item pointer in its second slot.
pub(in crate::front::mir) fn tyref_pair_slice_iter_item_kind(
    ty: &TyRef,
    llbc: &Llbc,
) -> Option<majit_ir::rvec::VecItemKind> {
    let node = strip_ty_indirections(tyref_node(ty, llbc)?, llbc)?;
    let path = llbc
        .type_by_id(adt_node_def_id(node)?)?
        .item_meta
        .name_path_str();
    if path != "core::slice::iter::Iter" && path != "core::slice::iter::IterMut" {
        return None;
    }
    let item = node
        .get("Adt")?
        .get("generics")?
        .get("types")?
        .as_array()?
        .first()?;
    if let Some(kind) = pair_item_kind_of_node(item, llbc) {
        return Some(kind);
    }
    // `IterMut` over an object pointer: the iterator of the `{ptr, len}`
    // view. Shared `Iter` of those items stays the object-array walk.
    if path == "core::slice::iter::IterMut" && slice_item_node_is_object_pointer(item, llbc) {
        return Some(majit_ir::rvec::VecItemKind::Ref);
    }
    None
}

/// An object-pointer `&mut [T]` / `IterMut<T>` whose parameter form keeps
/// the one-word helper ABI. Body locals of the same type are the pair view.
pub(in crate::front::mir) fn tyref_is_object_pointer_mut_slice_or_iter(
    ty: &TyRef,
    llbc: &Llbc,
) -> bool {
    if let Some(payload) = crate::front::result_exc::tyref_option_payload(ty, llbc) {
        return tyref_is_object_pointer_mut_slice_or_iter(&payload, llbc);
    }
    slice_ty_item_is_object_pointer(ty, llbc)
        && (ref_kind_is_mut(ty, llbc) || raw_ptr_kind_is_mut(ty, llbc))
        || iter_mut_item_is_object_pointer(ty, llbc)
}

pub(in crate::front::mir) fn slice_ty_item_is_object_pointer(ty: &TyRef, llbc: &Llbc) -> bool {
    let Some(node) = tyref_node(ty, llbc).and_then(|n| strip_ty_indirections(n, llbc)) else {
        return false;
    };
    let Some(pointee) = (match (node.get("Ref"), node.get("RawPtr")) {
        (Some(reference), _) => reference.as_array().and_then(|a| a.get(1)),
        (None, Some(raw)) => raw.as_array().and_then(|a| a.first()),
        (None, None) => None,
    }) else {
        return false;
    };
    let Some(pointee) = strip_ty_indirections(pointee, llbc) else {
        return false;
    };
    pointee
        .get("Slice")
        .and_then(serde_json::Value::as_array)
        .and_then(|a| a.first())
        .is_some_and(|item| slice_item_node_is_object_pointer(item, llbc))
}

pub(in crate::front::mir) fn iter_mut_item_is_object_pointer(ty: &TyRef, llbc: &Llbc) -> bool {
    let Some(node) = tyref_node(ty, llbc).and_then(|n| strip_ty_indirections(n, llbc)) else {
        return false;
    };
    let Some(path) = adt_node_def_id(node)
        .and_then(|id| llbc.type_by_id(id))
        .map(|td| td.item_meta.name_path_str())
    else {
        return false;
    };
    if path != "core::slice::iter::IterMut" {
        return false;
    }
    node.get("Adt")
        .and_then(|adt| adt.get("generics"))
        .and_then(|g| g.get("types"))
        .and_then(serde_json::Value::as_array)
        .and_then(|types| types.first())
        .is_some_and(|item| slice_item_node_is_object_pointer(item, llbc))
}

/// `Enumerate<IterMut<T>>` by value, when `T` is an object pointer.
///
/// A `&mut Enumerate` borrow is not this value: `strip_ty_indirections`
/// leaves the `Ref` in place, and the borrow copies the slice iterator
/// without becoming the adapter (`pair_iter_referent`).
pub(in crate::front::mir) fn tyref_is_object_enumerate_value(ty: &TyRef, llbc: &Llbc) -> bool {
    let Some(node) = tyref_node(ty, llbc).and_then(|n| strip_ty_indirections(n, llbc)) else {
        return false;
    };
    if node.get("Ref").is_some() || node.get("RawPtr").is_some() {
        return false;
    }
    let Some(path) = adt_node_def_id(node)
        .and_then(|id| llbc.type_by_id(id))
        .map(|td| td.item_meta.name_path_str())
    else {
        return false;
    };
    if !crate::front::iter_adapter::is_enumerate_adapter_path(path) {
        return false;
    }
    let Some(inner) = node
        .get("Adt")
        .and_then(|adt| adt.get("generics"))
        .and_then(|generics| generics.get("types"))
        .and_then(serde_json::Value::as_array)
        .and_then(|types| types.first())
    else {
        return false;
    };
    iter_mut_item_is_object_pointer(&TyRef::Other(inner.clone().into()), llbc)
}

/// `Enumerate<Iter<u8>>` / `Enumerate<Iter<[u8; N]>>` by value: the
/// adapter of a byte-window iterator. Body locals of this type carry the
/// item pointer in a length slot, the same way `Iter<u8>` does.
pub(in crate::front::mir) fn tyref_is_byte_window_enumerate(ty: &TyRef, llbc: &Llbc) -> bool {
    let Some(node) = tyref_node(ty, llbc).and_then(|n| strip_ty_indirections(n, llbc)) else {
        return false;
    };
    if node.get("Ref").is_some() || node.get("RawPtr").is_some() {
        return false;
    }
    let Some(path) = adt_node_def_id(node)
        .and_then(|id| llbc.type_by_id(id))
        .map(|td| td.item_meta.name_path_str())
    else {
        return false;
    };
    if !crate::front::iter_adapter::is_enumerate_adapter_path(&path) {
        return false;
    }
    let Some(inner) = node
        .get("Adt")
        .and_then(|adt| adt.get("generics"))
        .and_then(|generics| generics.get("types"))
        .and_then(serde_json::Value::as_array)
        .and_then(|types| types.first())
    else {
        return false;
    };
    let inner = TyRef::Other(inner.clone().into());
    tyref_is_u8_slice_iter(&inner, llbc) || tyref_u8_array_iter_n(&inner, llbc).is_some()
}

/// Dest of a byte-window iterator or its enumerate adapter.
pub(in crate::front::mir) fn tyref_is_u8_window_iter_dest(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_is_u8_slice_iter(ty, llbc)
        || tyref_u8_array_iter_n(ty, llbc).is_some()
        || tyref_is_byte_window_enumerate(ty, llbc)
}

/// Receiver type that produces `dest_ty` as a byte-window iterator.
/// `iter` of `&[[u8; N]]` writes `Iter<[u8; N]>`; `enumerate` of either
/// iterator writes the adapter; `into_iter` of an iterator is the same
/// iterator. `Iter<u8>` of a shadowed `&[u8]` is `rest.iter()` of an
/// `as_chunks` leftover (and a reborrow of that leftover). A STR-view
/// `as_bytes()` window has no length slot, so
/// `assign_u8_window_iter_dest_shadows` still leaves its `.iter()` dest
/// one word.
fn recv_feeds_u8_window_iter(recv_ty: &TyRef, dest_ty: &TyRef, llbc: &Llbc) -> bool {
    if tyref_is_byte_window_enumerate(dest_ty, llbc) {
        return tyref_is_u8_slice_iter(recv_ty, llbc)
            || tyref_u8_array_iter_n(recv_ty, llbc).is_some();
    }
    if tyref_is_u8_slice_iter(dest_ty, llbc) {
        return tyref_is_u8_slice_iter(recv_ty, llbc) || tyref_is_u8_window(recv_ty, llbc);
    }
    if let Some(n) = tyref_u8_array_iter_n(dest_ty, llbc) {
        return tyref_u8_array_slice_n(recv_ty, llbc) == Some(n)
            || tyref_u8_array_iter_n(recv_ty, llbc) == Some(n);
    }
    false
}

/// Body locals whose `&[u8]` window is a field of a tuple: the leftover
/// slice `as_chunks` writes. A Range subslice of a parameter window is
/// not this.
fn tuple_field_u8_window_locals(body: &Unstructured, llbc: &Llbc) -> Vec<bool> {
    let n = body.locals.locals.len();
    let mut mark = vec![false; n];
    let mut changed = true;
    let forward = forward_reachable_mask(llbc, body);
    while changed {
        changed = false;
        for (bb_idx, bb) in body.body().iter().enumerate() {
            if !forward.get(bb_idx).copied().unwrap_or(false) {
                continue;
            }
            for stmt in &bb.statements {
                let Ok(StmtKind::Assign(place, rvalue)) = stmt.stmt_kind_ref() else {
                    continue;
                };
                let PlaceKind::Local(dest) = place.kind else {
                    continue;
                };
                let dest = dest as usize;
                if dest >= n || mark[dest] {
                    continue;
                }
                if !tyref_is_u8_window(&place.ty, llbc) {
                    continue;
                }
                let marked_place = |place: &Place| -> bool {
                    match &place.kind {
                        PlaceKind::Local(src_local) => {
                            mark.get(*src_local as usize).copied().unwrap_or(false)
                        }
                        PlaceKind::Projection(inner, ProjectionElem::Atom(atom))
                            if atom == "Deref" =>
                        {
                            match inner.kind {
                                PlaceKind::Local(src_local) => {
                                    mark.get(src_local as usize).copied().unwrap_or(false)
                                }
                                _ => false,
                            }
                        }
                        _ => false,
                    }
                };
                let from_tuple_field = match rvalue {
                    Rvalue::Use(Operand::Copy(src) | Operand::Move(src), _) => match &src.kind {
                        PlaceKind::Projection(inner, ProjectionElem::Tagged(v))
                            if v.get("Field").is_some() =>
                        {
                            tyref_tuple_arity(&inner.ty, llbc) > 0
                        }
                        _ => marked_place(src),
                    },
                    Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. } => marked_place(place),
                    _ => false,
                };
                if from_tuple_field {
                    mark[dest] = true;
                    changed = true;
                }
            }
        }
    }
    mark
}

/// The pointee of `&T` / `&mut T` / `*const T` / `*mut T`, if `ty` is
/// that pointer. Raw Unsize of `*const T as *const dyn Trait` reads the
/// source ADT the same way `&T as &dyn Trait` does (`rclass.py`
/// `getvtable`). `frame_anchor.rs` `ref_pointee_ty` peels both.
pub(in crate::front::mir) fn ref_pointee_ty(ty: &TyRef, llbc: &Llbc) -> Option<TyRef> {
    let node = strip_ty_indirections(tyref_node(ty, llbc)?, llbc)?;
    let obj = node.as_object()?;
    let pointee = if let Some(arr) = obj.get("Ref").and_then(serde_json::Value::as_array) {
        arr.get(1)?
    } else {
        obj.get("RawPtr")?.as_array()?.first()?
    };
    Some(TyRef::Other(pointee.clone().into()))
}

pub(in crate::front::mir) fn tyref_ref_pointee_value_type(
    ty: &TyRef,
    llbc: &Llbc,
    tombstoned: &std::collections::HashSet<String>,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    raw_alloc_flavor_structs: &std::collections::HashSet<String>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> Option<ValueType> {
    let node = strip_ty_indirections(tyref_node(ty, llbc)?, llbc)?;
    let pointee = node.get("Ref")?.as_array()?.get(1)?;
    Some(tyref_to_value_type_with(
        &TyRef::Other(pointee.clone().into()),
        llbc,
        tombstoned,
        gc_struct_ids,
        raw_alloc_flavor_structs,
        struct_fields,
    ))
}

/// The length slot of each MIR local that holds a pair slice of an enabled
/// item kind.  Slot `n_locals + k` belongs to the `k`-th such local, so the
/// frame rows, liveness sets and link arguments carry the length beside the
/// pointer without a second value space.
///
/// A body-local reference to a pair slice aliases that pair and holds it
/// too.  The return value and the parameters keep their signature's
/// words, so only a `&[T]` there is a pair.
/// Locals defined by `get` / `first` / `last` on a pair slice, plus
/// `copied` / `cloned` of such a local. The address word is what the local
/// holds; the item kind is read from the local's MIR type at the use.
/// Destination local of `next` on a pair-slice iterator, mapped to the
/// iterator local the call reads. One-shot, from the body.
pub(in crate::front::mir) fn slice_next_iters(
    body: &Unstructured,
    llbc: &Llbc,
    len_shadow: &[Option<usize>],
) -> Vec<Option<usize>> {
    let n = body.locals.locals.len();
    let view_locals = objectptr_pair_view_locals(body, llbc);
    let u8_iter_shadowed = |local: usize| {
        len_shadow.get(local).copied().flatten().is_some()
            && body.locals.locals.get(local).is_some_and(|loc| {
                tyref_u8_array_iter_n(&loc.ty, llbc).is_some()
                    || tyref_is_u8_slice_iter(&loc.ty, llbc)
            })
    };
    let is_iter_local = |local: usize| {
        body.locals.locals.get(local).is_some_and(|loc| {
            tyref_pair_slice_iter_item_kind(&loc.ty, llbc)
                .is_some_and(|kind| PAIR_SLICE_ITEM_KINDS.contains(&kind))
        }) || u8_iter_shadowed(local)
    };
    // `Enumerate::next` of a Repeat object array writes the option the
    // item address is read from. A `Vec` enumerate is not a view of the
    // adapter value (`objectptr_pair_view_locals`), so it stays unmarked
    // and `rewrite_enumerate_to_builtin` still sees the constructor.
    let is_enum_local = |local: usize| {
        view_locals.get(local).copied().unwrap_or(false)
            && body
                .locals
                .locals
                .get(local)
                .is_some_and(|loc| tyref_is_object_enumerate_value(&loc.ty, llbc))
    };
    // `&mut it` stores the iterator in the borrow local. `next` reads that
    // borrow; the items stay on `it`, which is what stays live across the
    // loop.
    let mut referent = vec![None; n];
    let mut changed = true;
    let forward_blocks = forward_reachable_mask(llbc, body);
    while changed {
        changed = false;
        for (bb_idx, bb) in body.body().iter().enumerate() {
            if !forward_blocks[bb_idx] {
                continue;
            }
            for stmt in &bb.statements {
                let Ok(StmtKind::Assign(place, rvalue)) = stmt.stmt_kind_ref() else {
                    continue;
                };
                let PlaceKind::Local(dest) = place.kind else {
                    continue;
                };
                let (Rvalue::Ref { place: src, .. } | Rvalue::RawPtr { place: src, .. }) = rvalue
                else {
                    continue;
                };
                let src_local = match &src.kind {
                    PlaceKind::Local(local) => *local as usize,
                    PlaceKind::Projection(inner, ProjectionElem::Atom(atom)) if atom == "Deref" => {
                        let PlaceKind::Local(local) = inner.kind else {
                            continue;
                        };
                        local as usize
                    }
                    _ => continue,
                };
                let iter = if is_iter_local(src_local) || is_enum_local(src_local) {
                    Some(src_local)
                } else {
                    referent
                        .get(src_local)
                        .copied()
                        .flatten()
                        .filter(|&iter| is_iter_local(iter) || is_enum_local(iter))
                };
                if let Some(iter) = iter
                    && referent[dest as usize] != Some(iter)
                {
                    referent[dest as usize] = Some(iter);
                    changed = true;
                }
            }
        }
    }
    let mut out = vec![None; n];
    for (bb_idx, bb) in body.body().iter().enumerate() {
        if !forward_blocks[bb_idx] {
            continue;
        }
        let Ok(TermKind::Call { call, .. }) = bb.term_ref(llbc) else {
            continue;
        };
        let PlaceKind::Local(dest) = call.dest.kind else {
            continue;
        };
        let CallFunc::Regular(reg) = &call.func else {
            continue;
        };
        let Some(path) = regular_call_name_path(reg, llbc) else {
            continue;
        };
        let Some(operand) = call.args.first() else {
            continue;
        };
        let (Operand::Copy(place) | Operand::Move(place)) = operand else {
            continue;
        };
        let local = match &place.kind {
            PlaceKind::Local(local) => *local as usize,
            PlaceKind::Projection(inner, ProjectionElem::Atom(atom)) if atom == "Deref" => {
                let PlaceKind::Local(local) = inner.kind else {
                    continue;
                };
                local as usize
            }
            _ => continue,
        };
        let iter = referent.get(local).copied().flatten().unwrap_or(local);
        let is_iter = tyref_pair_slice_iter_item_kind(&place.ty, llbc)
            .is_some_and(|kind| PAIR_SLICE_ITEM_KINDS.contains(&kind))
            || (len_shadow.get(iter).copied().flatten().is_some()
                && (tyref_u8_array_iter_n(&place.ty, llbc).is_some()
                    || tyref_is_u8_slice_iter(&place.ty, llbc)))
            || is_iter_local(local)
            || is_iter_local(iter)
            || is_enum_local(local)
            || is_enum_local(iter);
        // The receiver's MIR type is the slice `Iter` / `IterMut`, or the
        // borrow resolves to one. The path leaf is not enough on its own.
        let path_ok =
            is_iter && (path == "core::slice::iter::<Impl>::next" || path.ends_with("::next"));
        if path_ok && (dest as usize) < n {
            out[dest as usize] = Some(iter);
        }
    }
    out
}

/// Keep the slice iterator live in the Some-arm that reads `next`'s
/// payload (`ListIteratorRepr` / `FrameState.copy`). MIR of a
/// non-looping extract does not spell `it` there.
pub(in crate::front::mir) fn slice_iter_payload_extra_live(
    body: &Unstructured,
    slice_next_iter: &[Option<usize>],
) -> Vec<Vec<usize>> {
    let mut extra = vec![Vec::new(); body.body().len()];
    for (bb_idx, bb) in body.body().iter().enumerate() {
        for stmt in &bb.statements {
            let Ok(StmtKind::Assign(_, rvalue)) = stmt.stmt_kind_ref() else {
                continue;
            };
            let Rvalue::Use(Operand::Copy(place) | Operand::Move(place), _) = rvalue else {
                continue;
            };
            let Some(opt) = option_local_of_payload_place(place) else {
                continue;
            };
            if let Some(iter) = slice_next_iter.get(opt).copied().flatten() {
                extra[bb_idx].push(iter);
            }
        }
    }
    extra
}

fn option_local_of_payload_place(place: &Place) -> Option<usize> {
    let PlaceKind::Projection(inner, ProjectionElem::Tagged(elem)) = &place.kind else {
        return None;
    };
    if elem.get("Field").is_none() {
        return None;
    }
    match &inner.kind {
        PlaceKind::Local(opt) => Some(*opt as usize),
        PlaceKind::Projection(..) => option_local_of_payload_place(inner),
        _ => None,
    }
}

pub(in crate::front::mir) fn item_addr_locals(
    body: &Unstructured,
    llbc: &Llbc,
    slice_next_iter: &[Option<usize>],
    repeat_view: &[bool],
) -> Vec<bool> {
    let n = body.locals.locals.len();
    let mut addr = vec![false; n];
    let mut changed = true;
    let forward_blocks = forward_reachable_mask(llbc, body);
    while changed {
        changed = false;
        for (bb_idx, bb) in body.body().iter().enumerate() {
            if !forward_blocks[bb_idx] {
                continue;
            }
            for stmt in &bb.statements {
                let Ok(StmtKind::Assign(place, rvalue)) = stmt.stmt_kind_ref() else {
                    continue;
                };
                let PlaceKind::Local(dest) = place.kind else {
                    continue;
                };
                let dest = dest as usize;
                if dest >= n || addr[dest] {
                    continue;
                }
                let Rvalue::Use(Operand::Copy(src) | Operand::Move(src), _) = rvalue else {
                    continue;
                };
                let from_addr = match &src.kind {
                    PlaceKind::Local(src_local) => {
                        addr.get(*src_local as usize).copied().unwrap_or(false)
                    }
                    PlaceKind::Projection(inner, ProjectionElem::Tagged(v))
                        if v.get("Field").is_some() =>
                    {
                        if let PlaceKind::Local(opt) = inner.kind {
                            let iter = slice_next_iter.get(opt as usize).copied().flatten();
                            iter.is_some()
                                && ref_kind_is_mut(&place.ty, llbc)
                                && iter.is_some_and(|iter| {
                                    !repeat_view.get(iter).copied().unwrap_or(false)
                                        && body.locals.locals.get(iter).is_none_or(|loc| {
                                            !tyref_is_object_enumerate_value(&loc.ty, llbc)
                                        })
                                })
                        } else {
                            false
                        }
                    }
                    _ => false,
                };
                if from_addr {
                    addr[dest] = true;
                    changed = true;
                }
            }
            let Ok(TermKind::Call { call, .. }) = bb.term_ref(llbc) else {
                continue;
            };
            let PlaceKind::Local(dest) = call.dest.kind else {
                continue;
            };
            let dest = dest as usize;
            if dest >= n || addr[dest] {
                continue;
            }
            let CallFunc::Regular(reg) = &call.func else {
                continue;
            };
            let Some(name) = regular_call_name_path(reg, llbc) else {
                continue;
            };
            let recv_place = call.args.first().and_then(|op| match op {
                Operand::Copy(place) | Operand::Move(place) => Some(place),
                Operand::Const(_) => None,
            });
            let recv = operand_deref_or_local(call.args.first());
            let pair_recv = recv_place.is_some_and(|place| {
                tyref_pair_slice_item_kind(&place.ty, llbc)
                    .is_some_and(|kind| PAIR_SLICE_ITEM_KINDS.contains(&kind))
                    || tyref_pair_field_kind(&place.ty, llbc).is_some()
            });
            let mark = match name.as_str() {
                "core::slice::<Impl>::first"
                | "core::slice::[v0]::first"
                | "core::slice::<Impl>::last"
                | "core::slice::[v0]::last"
                | "core::slice::<Impl>::get"
                | "core::slice::[v0]::get" => {
                    pair_recv
                        && recv
                            .is_none_or(|local| !repeat_view.get(local).copied().unwrap_or(false))
                }
                "core::option::<Impl>::copied" | "core::option::<Impl>::cloned" => {
                    recv.is_some_and(|local| addr.get(local).copied().unwrap_or(false))
                }
                _ => false,
            };
            if mark {
                addr[dest] = true;
                changed = true;
            }
        }
    }
    addr
}

pub(in crate::front::mir) fn pair_len_shadows(
    body: &Unstructured,
    llbc: &Llbc,
    graph_name: &str,
    accum: &AccumulatorFacts,
    spec: crate::ErrorCarrierSpec<'_>,
) -> (
    Vec<Option<usize>>,
    Vec<bool>,
    Vec<bool>,
    Vec<bool>,
    Vec<bool>,
    Vec<bool>,
    Vec<bool>,
) {
    let views = objectptr_pair_view_locals(body, llbc);
    let native_headers = native_vec_header_locals(body, llbc);
    let (mut str_views, mut list_views, list_view_fixed, list_view_native_vec) =
        body_owner_view_locals(body, llbc, accum, &native_headers);
    mark_param_str_views(graph_name, &body.locals, llbc, &mut str_views);
    let dyn_fat_pairs = dyn_fat_pair_locals(body, llbc);
    let mut_u8_window = mut_u8_listsetslice_locals(body, llbc);
    let raw_vec_views = raw_vec_pair_view_locals(body, llbc);
    let block_u8 = bytes_block_chars_view_locals(body, llbc);
    // A const `[u8; N]` byte-string literal and its Ref / Unsize aliases
    // are one `Ptr(STR)` word (`rstr.py` `AbstractStringRepr.rtype_getitem`
    // / `ll_stritem_nonneg`). `body_owner_view_locals` treats Unsize of
    // `&[u8; N]` as a window def and would plant a length shadow; merge
    // after that census so the Unsize dest stays a STR view.
    for (i, marked) in const_byte_str_view_locals(body, llbc).iter().enumerate() {
        if *marked {
            str_views[i] = true;
        }
    }
    // A `Vec<u8>` `deref_mut` dest that only feeds `<[u8]>::reverse`
    // (possibly after Charon copies / reborrows) stays the list header
    // (`rlist.py` `ll_reverse`). A length slot would make that dest a
    // window and JOIN at the reverse edge. Window consumers are
    // `rffi.ptradd` / `rgc.ll_arraycopy` / `rlist.py` `ll_listsetslice`.
    if body_has_core_slice_reverse_call(body, llbc) {
        let reverse_ids = core_slice_reverse_fn_ids(llbc);
        for (i, local) in body.locals.locals.iter().enumerate() {
            if !tyref_is_mut_u8_slice(&local.ty, llbc) {
                continue;
            }
            let Some(watched) =
                rust_vec_deref_reverse_only_watched_with_ids(body, llbc, i, reverse_ids)
            else {
                continue;
            };
            for w in watched.iter() {
                if body
                    .locals
                    .locals
                    .get(w)
                    .is_some_and(|loc| tyref_is_mut_u8_slice(&loc.ty, llbc))
                {
                    list_views[w] = true;
                }
            }
        }
    }
    let mut len_shadow = pair_len_shadows_of(
        graph_name,
        &body.locals,
        llbc,
        &views,
        &str_views,
        &list_views,
        &dyn_fat_pairs,
        &raw_vec_views,
        &block_u8,
        &mut_u8_window,
        spec,
    );
    assign_u8_window_ref_shadows(body, llbc, &str_views, &list_views, &mut len_shadow);
    assign_u8_window_iter_dest_shadows(body, llbc, &mut len_shadow);
    (
        len_shadow,
        str_views,
        list_views,
        list_view_fixed,
        list_view_native_vec,
        native_headers,
        block_u8,
    )
}

/// Length slots for body-local `&&[u8]` whose every definition borrows a
/// window that carries its length, or copies such a local. A `&&[u8]` out
/// of a call or an aggregate is one host word and takes no slot.
fn assign_u8_window_ref_shadows(
    body: &Unstructured,
    llbc: &Llbc,
    str_views: &[bool],
    list_views: &[bool],
    len_shadow: &mut [Option<usize>],
) {
    let locals = &body.locals.locals;
    let arg_count = body.locals.arg_count as usize;
    let marked = |local: usize| {
        str_views.get(local).copied().unwrap_or(false)
            || list_views.get(local).copied().unwrap_or(false)
    };
    let mut slotted: Vec<bool> = len_shadow.iter().map(Option::is_some).collect();
    let mut candidates: Vec<usize> = (arg_count + 1..locals.len())
        .filter(|&local| {
            !slotted[local]
                && !marked(local)
                && tyref_is_shared_ref_to_u8_window(&locals[local].ty, llbc)
        })
        .collect();
    if candidates.is_empty() {
        return;
    }
    let forward = forward_reachable_mask(llbc, body);
    // `None`: some definition is not a window. Otherwise the locals whose
    // slots the definitions rely on.
    let mut sources: Vec<Option<Vec<usize>>> = vec![Some(Vec::new()); locals.len()];
    let mut defined = vec![false; locals.len()];
    for (bb_idx, bb) in body.body().iter().enumerate() {
        if !forward.get(bb_idx).copied().unwrap_or(false) {
            continue;
        }
        for stmt in &bb.statements {
            if majit_charon_reader::ullbc::raw_variant_name(stmt.kind.get()) != Some("Assign") {
                continue;
            }
            let Ok(StmtKind::Assign(dest, rvalue)) = stmt.stmt_kind_ref() else {
                continue;
            };
            // The address of the reference itself has no word in the pair.
            if let Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. } = rvalue
                && let PlaceKind::Local(local) = place.kind
                && candidates.contains(&(local as usize))
            {
                sources[local as usize] = None;
            }
            let PlaceKind::Local(dest) = dest.kind else {
                continue;
            };
            let dest = dest as usize;
            if !candidates.contains(&dest) {
                continue;
            }
            defined[dest] = true;
            match window_ref_source(rvalue, llbc) {
                Some(WindowRefSource::Field) => {}
                Some(WindowRefSource::Local(local)) => {
                    if let Some(list) = sources[dest].as_mut() {
                        list.push(local);
                    }
                }
                None => sources[dest] = None,
            }
        }
        if let Ok(TermKind::Call { call, .. }) = bb.term_ref(llbc)
            && let PlaceKind::Local(dest) = call.dest.kind
            && candidates.contains(&(dest as usize))
        {
            sources[dest as usize] = None;
        }
    }
    candidates.retain(|&local| defined[local] && sources[local].is_some());
    for &local in &candidates {
        slotted[local] = true;
    }
    loop {
        let before = candidates.len();
        candidates.retain(|&local| {
            let kept = sources[local]
                .as_ref()
                .is_some_and(|list| list.iter().all(|&source| slotted[source]));
            slotted[local] = kept;
            kept
        });
        if candidates.len() == before {
            break;
        }
    }
    let mut next = locals.len() + len_shadow.iter().flatten().count();
    for local in candidates {
        len_shadow[local] = Some(next);
        next += 1;
    }
}

enum WindowRefSource {
    /// A `{data, len}` field.
    Field,
    /// A local that has to hold both words itself.
    Local(usize),
}

/// What a `&&[u8]` definition takes its window from: `&window`,
/// `&owner.window`, `&*r`, or a copy of `r`.
fn window_ref_source(rvalue: &Rvalue, llbc: &Llbc) -> Option<WindowRefSource> {
    match rvalue {
        Rvalue::Use(Operand::Copy(place) | Operand::Move(place), _) => match place.kind {
            PlaceKind::Local(local) if tyref_is_shared_ref_to_u8_window(&place.ty, llbc) => {
                Some(WindowRefSource::Local(local as usize))
            }
            _ => None,
        },
        Rvalue::Ref { place, .. } if tyref_is_shared_u8_slice(&place.ty, llbc) => {
            match &place.kind {
                PlaceKind::Local(local) => Some(WindowRefSource::Local(*local as usize)),
                PlaceKind::Projection(inner, ProjectionElem::Atom(atom)) if atom == "Deref" => {
                    match inner.kind {
                        PlaceKind::Local(local)
                            if tyref_is_shared_ref_to_u8_window(&inner.ty, llbc) =>
                        {
                            Some(WindowRefSource::Local(local as usize))
                        }
                        _ => None,
                    }
                }
                PlaceKind::Projection(_, ProjectionElem::Tagged(elem))
                    if elem.get("Field").is_some() =>
                {
                    Some(WindowRefSource::Field)
                }
                _ => None,
            }
        }
        _ => None,
    }
}

/// Length slots for body-local `Iter<u8>` / `Iter<[u8; N]>` / enumerate
/// adapters whose receiver already has a slot. A STR-view `as_bytes()`
/// window has no slot, so its `.iter()` dest stays one word.
fn assign_u8_window_iter_dest_shadows(
    body: &Unstructured,
    llbc: &Llbc,
    len_shadow: &mut [Option<usize>],
) {
    let n_locals = body.locals.locals.len();
    let arg_count = body.locals.arg_count as usize;
    let mut next = n_locals + len_shadow.iter().flatten().count();
    let tuple_field_window = tuple_field_u8_window_locals(body, llbc);
    let forward = forward_reachable_mask(llbc, body);
    let mut changed = true;
    while changed {
        changed = false;
        for (bb_idx, bb) in body.body().iter().enumerate() {
            if !forward.get(bb_idx).copied().unwrap_or(false) {
                continue;
            }
            for stmt in &bb.statements {
                let Ok(StmtKind::Assign(place, rvalue)) = stmt.stmt_kind_ref() else {
                    continue;
                };
                let PlaceKind::Local(dest) = place.kind else {
                    continue;
                };
                let dest = dest as usize;
                if dest <= arg_count || dest >= n_locals || len_shadow[dest].is_some() {
                    continue;
                }
                let dest_ty = &body.locals.locals[dest].ty;
                if !tyref_is_u8_window_iter_dest(dest_ty, llbc) {
                    continue;
                }
                let Rvalue::Use(Operand::Copy(src) | Operand::Move(src), _) = rvalue else {
                    continue;
                };
                let src_local = match &src.kind {
                    PlaceKind::Local(i) => *i as usize,
                    PlaceKind::Projection(inner, ProjectionElem::Atom(atom)) if atom == "Deref" => {
                        let PlaceKind::Local(i) = inner.kind else {
                            continue;
                        };
                        i as usize
                    }
                    _ => continue,
                };
                if len_shadow.get(src_local).copied().flatten().is_none() {
                    continue;
                }
                let Some(src_ty) = body.locals.locals.get(src_local).map(|loc| &loc.ty) else {
                    continue;
                };
                if !tyref_is_u8_window_iter_dest(src_ty, llbc) {
                    continue;
                }
                next += 1;
                len_shadow[dest] = Some(next - 1);
                changed = true;
            }
            let Ok(TermKind::Call { call, .. }) = bb.term_ref(llbc) else {
                continue;
            };
            let PlaceKind::Local(dest) = call.dest.kind else {
                continue;
            };
            let dest = dest as usize;
            if dest <= arg_count || dest >= n_locals || len_shadow[dest].is_some() {
                continue;
            }
            let dest_ty = &body.locals.locals[dest].ty;
            if !tyref_is_u8_window_iter_dest(dest_ty, llbc) {
                continue;
            }
            let Some(recv) = operand_deref_or_local(call.args.first()) else {
                continue;
            };
            if len_shadow.get(recv).copied().flatten().is_none() {
                continue;
            }
            let Some(recv_ty) = body.locals.locals.get(recv).map(|loc| &loc.ty) else {
                continue;
            };
            if !recv_feeds_u8_window_iter(recv_ty, dest_ty, llbc)
                && !(tyref_is_u8_slice_iter(dest_ty, llbc)
                    && tuple_field_window.get(recv).copied().unwrap_or(false))
            {
                continue;
            }
            next += 1;
            len_shadow[dest] = Some(next - 1);
            changed = true;
        }
    }
}

/// Whether `ty` is a W1 STR owner (`rstr.py` `STR` / `space.bytes_w`).
/// A `repr(transparent)` wrapper of a STR pointer is the same word.
pub(in crate::front::mir) fn tyref_is_w1_str(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_is_string_value(ty, llbc)
        || tyref_raw_ptr_pointee_is_string_value(ty, llbc)
        || tyref_is_transparent_str_ptr_wrapper(ty, llbc)
}

/// `repr(transparent)` newtype of a STR pointer: the wrapper is the
/// same `Ptr(STR)` word as the inner block pointer.
fn tyref_is_transparent_str_ptr_wrapper(ty: &TyRef, llbc: &Llbc) -> bool {
    let Some(node) = tyref_node(ty, llbc).and_then(|n| strip_ty_wrappers(n, llbc)) else {
        return false;
    };
    let Some(id) = adt_node_def_id(node) else {
        return false;
    };
    let Some(td) = llbc.type_by_id(id) else {
        return false;
    };
    if !td.is_repr_transparent() {
        return false;
    }
    let TypeDeclKind::Struct(fields) = &td.kind else {
        return false;
    };
    let inner = if let Some((index, _)) = transparent_nonzst_field(td, llbc) {
        fields.get(index)
    } else if let [only] = fields.as_slice() {
        Some(only)
    } else {
        None
    };
    inner.is_some_and(|field| {
        tyref_is_string_value(&field.ty, llbc)
            || tyref_raw_ptr_pointee_is_string_value(&field.ty, llbc)
    })
}

/// W1 STR receiver: a W1 STR value (not a Rust-heap `String`, which is a
/// `{cap, ptr, len}` instance), or a `#[repr(transparent)]` newtype whose
/// single non-ZST field is a W1 STR.
pub(in crate::front::mir) fn tyref_is_w1_str_receiver(ty: &TyRef, llbc: &Llbc) -> bool {
    if tyref_is_w1_str(ty, llbc) {
        return true;
    }
    let Some((index, _)) = tyref_transparent_nonzst_field(ty, llbc) else {
        return false;
    };
    let Some(node) = tyref_node(ty, llbc).and_then(|n| strip_ty_wrappers(n, llbc)) else {
        return false;
    };
    let Some(decl) = adt_node_def_id(node).and_then(|id| llbc.type_by_id(id)) else {
        return false;
    };
    let TypeDeclKind::Struct(fields) = &decl.kind else {
        return false;
    };
    fields
        .get(index)
        .is_some_and(|field| tyref_is_w1_str(&field.ty, llbc))
}

/// Shared `&[u8]` / `*const [u8]` spelled as Charon ADT `builtin: "Slice"`
/// of `u8`. Distinct from the top-level `{"Slice": [u8, …]}` node that
/// [`tyref_is_shared_u8_slice`] matches; both are a W1 view dest.
pub(in crate::front::mir) fn tyref_is_adt_shared_u8_slice(ty: &TyRef, llbc: &Llbc) -> bool {
    let Some(node) = tyref_node(ty, llbc).and_then(|node| strip_ty_indirections(node, llbc)) else {
        return false;
    };
    let (pointee, kind) = match (node.get("Ref"), node.get("RawPtr")) {
        (Some(reference), _) => {
            let Some(arr) = reference.as_array() else {
                return false;
            };
            let Some(pointee) = arr.get(1) else {
                return false;
            };
            let Some(kind) = arr.get(2).and_then(serde_json::Value::as_str) else {
                return false;
            };
            (pointee, kind)
        }
        (None, Some(raw)) => {
            let Some(arr) = raw.as_array() else {
                return false;
            };
            let Some(pointee) = arr.first() else {
                return false;
            };
            let Some(kind) = arr.get(1).and_then(serde_json::Value::as_str) else {
                return false;
            };
            (pointee, kind)
        }
        (None, None) => return false,
    };
    if kind == "Mut" {
        return false;
    }
    let Some(pointee) = strip_ty_indirections(pointee, llbc) else {
        return false;
    };
    let Some(adt) = pointee.get("Adt") else {
        return false;
    };
    if type_decl_ref_builtin(adt) != Some("Slice") {
        return false;
    }
    let Some(item) = adt
        .get("generics")
        .and_then(|g| g.get("types"))
        .and_then(serde_json::Value::as_array)
        .and_then(|arr| arr.first())
    else {
        return false;
    };
    json_ty_scalar_element_spelling(item, llbc).as_deref() == Some("u8")
}

/// Shared `&[u8]` / `&str`: a W1 view dest of a STR owner.
/// Covers both Charon spellings of shared `&[u8]`: top-level `Slice` and
/// ADT `builtin: "Slice"`.
pub(in crate::front::mir) fn tyref_is_w1_str_view_dest(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_is_shared_u8_slice(ty, llbc)
        || tyref_strips_to_str(ty, llbc)
        || tyref_is_adt_shared_u8_slice(ty, llbc)
}

pub(in crate::front::mir) fn place_is_w1_str_or_marked(
    place: &Place,
    mark: &[bool],
    llbc: &Llbc,
) -> bool {
    if tyref_is_w1_str(&place.ty, llbc) {
        return true;
    }
    match &place.kind {
        PlaceKind::Local(i) => mark.get(*i as usize).copied().unwrap_or(false),
        PlaceKind::Projection(inner, _) => place_is_w1_str_or_marked(inner, mark, llbc),
        PlaceKind::Global { .. } | PlaceKind::Unknown => false,
    }
}

pub(in crate::front::mir) fn operand_is_w1_str_or_marked(
    op: &Operand,
    mark: &[bool],
    llbc: &Llbc,
) -> bool {
    match op {
        Operand::Copy(place) | Operand::Move(place) => place_is_w1_str_or_marked(place, mark, llbc),
        Operand::Const(_) => false,
    }
}

pub(in crate::front::mir) fn rvalue_copies_str_view(
    rvalue: &Rvalue,
    mark: &[bool],
    llbc: &Llbc,
) -> bool {
    match rvalue {
        Rvalue::Use(op, _) | Rvalue::Cast(_, op, _) => operand_is_w1_str_or_marked(op, mark, llbc),
        Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. } => {
            place_is_w1_str_or_marked(place, mark, llbc)
        }
        _ => false,
    }
}

pub(in crate::front::mir) fn place_is_w2_list_or_marked(
    place: &Place,
    mark: &[bool],
    llbc: &Llbc,
    arg_count: usize,
) -> bool {
    // A body-local mutable slice can be an interior raw buffer, unlike
    // a one-word parameter. Preserve address and length as in
    // rpython.rlib.buffer.LLBuffer.get_raw_address / getlength.
    if tyref_is_mut_u8_slice(&place.ty, llbc) {
        return match place.kind {
            PlaceKind::Local(i) => {
                (i > 0 && i as usize <= arg_count) || mark.get(i as usize).copied().unwrap_or(false)
            }
            _ => false,
        };
    }
    if tyref_is_u8_list(&place.ty, llbc) {
        return true;
    }
    match &place.kind {
        PlaceKind::Local(i) => mark.get(*i as usize).copied().unwrap_or(false),
        PlaceKind::Projection(inner, _) => place_is_w2_list_or_marked(inner, mark, llbc, arg_count),
        PlaceKind::Global { .. } | PlaceKind::Unknown => false,
    }
}

pub(in crate::front::mir) fn operand_is_w2_list_or_marked(
    op: &Operand,
    mark: &[bool],
    llbc: &Llbc,
    arg_count: usize,
) -> bool {
    match op {
        Operand::Copy(place) | Operand::Move(place) => {
            place_is_w2_list_or_marked(place, mark, llbc, arg_count)
        }
        Operand::Const(_) => false,
    }
}

pub(in crate::front::mir) fn rvalue_copies_list_view(
    rvalue: &Rvalue,
    mark: &[bool],
    llbc: &Llbc,
    arg_count: usize,
) -> bool {
    match rvalue {
        Rvalue::Use(op, _) | Rvalue::Cast(_, op, _) => {
            operand_is_w2_list_or_marked(op, mark, llbc, arg_count)
        }
        Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. } => {
            place_is_w2_list_or_marked(place, mark, llbc, arg_count)
        }
        _ => false,
    }
}

pub(in crate::front::mir) fn rvalue_list_view_is_fixed(rvalue: &Rvalue, llbc: &Llbc) -> bool {
    match rvalue {
        Rvalue::Use(op, _) | Rvalue::Cast(_, op, _) => {
            operand_tyref(op).is_some_and(|ty| tyref_is_fixed_u8_list(ty, llbc))
        }
        Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. } => {
            tyref_is_fixed_u8_list(&place.ty, llbc)
        }
        _ => false,
    }
}

pub(in crate::front::mir) fn place_is_native_vec_or_marked(
    place: &Place,
    native_headers: &[bool],
    mark: &[bool],
    llbc: &Llbc,
) -> bool {
    if tyref_is_raw_ptr_native_kind_none_vec(&place.ty, llbc) {
        return true;
    }
    match &place.kind {
        PlaceKind::Local(i) => {
            let idx = *i as usize;
            native_headers.get(idx).copied().unwrap_or(false)
                || mark.get(idx).copied().unwrap_or(false)
        }
        PlaceKind::Projection(inner, _) => {
            place_is_native_vec_or_marked(inner, native_headers, mark, llbc)
        }
        PlaceKind::Global { .. } | PlaceKind::Unknown => false,
    }
}

pub(in crate::front::mir) fn operand_is_native_vec_or_marked(
    op: &Operand,
    native_headers: &[bool],
    mark: &[bool],
    llbc: &Llbc,
) -> bool {
    match op {
        Operand::Copy(place) | Operand::Move(place) => {
            place_is_native_vec_or_marked(place, native_headers, mark, llbc)
        }
        Operand::Const(_) => false,
    }
}

pub(in crate::front::mir) fn rvalue_is_native_vec_or_marked(
    rvalue: &Rvalue,
    native_headers: &[bool],
    mark: &[bool],
    llbc: &Llbc,
) -> bool {
    match rvalue {
        Rvalue::Use(op, _) | Rvalue::Cast(_, op, _) => {
            operand_is_native_vec_or_marked(op, native_headers, mark, llbc)
        }
        Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. } => {
            place_is_native_vec_or_marked(place, native_headers, mark, llbc)
        }
        _ => false,
    }
}

/// A 1-arg call whose dest is a shared `&[u8]` and whose first argument
/// is a W2 list owner (`Vec<u8>` / `&mut [u8]` / `Box<[u8]>` / `*mut [u8]`).
pub(in crate::front::mir) fn call_dest_is_w2_list_source(
    call: &CallPayload,
    llbc: &Llbc,
    arg_count: usize,
) -> bool {
    if !tyref_is_u8_window(&call.dest.ty, llbc) || call.args.len() != 1 {
        return false;
    }
    call.args.first().is_some_and(|op| {
        operand_tyref(op).is_some_and(|ty| tyref_is_u8_list(ty, llbc))
            && operand_is_w2_list_or_marked(op, &[], llbc, arg_count)
    })
}

/// Callee leaf from the resolved FunDecl `name_path`, or the registered
/// path when that leaf is empty. A missing FunDecl (other-crate callee
/// not in this LLBC) is `None`, not an error.
pub(in crate::front::mir) fn callee_leaf_name(reg: &RegularCall, llbc: &Llbc) -> Option<String> {
    let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
        return None;
    };
    let fd = llbc.fn_by_id(*id)?;
    let path = fd.item_meta.name_path_str();
    if let Some(leaf) = path.rsplit("::").next().filter(|s| !s.is_empty()) {
        return Some(leaf.to_string());
    }
    registered_path_for_fun_decl(llbc, fd)
        .segments
        .last()
        .cloned()
}

/// `as_*` view no-op: the callee leaf starts with `as_` and the receiver
/// shares a representation class with the dest.
///
/// W1: receiver is a STR (`tyref_is_string_family` / `tyref_is_w1_str`)
/// or a transparent newtype over a W1 STR source pointer; dest is a
/// shared `&[u8]` / `&str` (`as_bytes`). A W1 view dest whose dest is a
/// raw `*const u8` / `*mut u8` is the same no-op: `as_bytes().as_ptr()`
/// stays the STR word (`ll_stritem_nonneg`). `str::as_ptr` of a STR
/// receiver to that raw pointer is `rffi.get_raw_address_of_string`
/// (`CCHARP`), a different class.
/// W2: receiver is a list and dest is a list view (`as_slice`). Already
/// lowered by [`Lowering::is_container_slice_identity`]; kept here so
/// `as_ptr` (list → CCHARP) is not a no-op.
pub(in crate::front::mir) fn is_as_view_noop(
    llbc: &Llbc,
    reg: &RegularCall,
    first_arg_ty: Option<&TyRef>,
    dest_ty: &TyRef,
) -> bool {
    let Some(leaf) = callee_leaf_name(reg, llbc) else {
        return false;
    };
    if !leaf.starts_with("as_") {
        return false;
    }
    let Some(first) = first_arg_ty else {
        return false;
    };
    if tyref_is_w1_str_receiver(first, llbc) && tyref_is_w1_str_view_dest(dest_ty, llbc) {
        return true;
    }
    if tyref_is_w1_str_view_dest(first, llbc) && tyref_is_raw_u8_ptr(dest_ty, llbc) {
        return true;
    }
    tyref_is_u8_list(first, llbc)
        && (tyref_is_shared_u8_slice(dest_ty, llbc) || tyref_is_adt_shared_u8_slice(dest_ty, llbc))
}

/// A 1-arg call whose dest is a shared `&[u8]` / `*const [u8]` and whose
/// defining value is a W1 STR source (`BytesDictStrategy.unwrap` /
/// `space.bytes_w`). Matches [`Lowering::lower_window_dest_call`]'s
/// `str_src` predicate.
pub(in crate::front::mir) fn call_dest_is_w1_str_source(call: &CallPayload, llbc: &Llbc) -> bool {
    if !tyref_is_u8_window(&call.dest.ty, llbc) {
        return false;
    }
    let CallFunc::Regular(reg) = &call.func else {
        return false;
    };
    if call.args.len() != 1 {
        return false;
    }
    let first_ty = call.args.first().and_then(operand_tyref);
    let w1_as_view = is_as_view_noop(llbc, reg, first_ty, &call.dest.ty)
        && first_ty.is_some_and(|ty| tyref_is_w1_str_receiver(ty, llbc));
    let Some(path) = regular_call_name_path(reg, llbc) else {
        return w1_as_view;
    };
    let leaf = path.rsplit("::").next().unwrap_or("");
    w1_as_view
        || (leaf == "bytes"
            && path.contains("str")
            && first_ty.is_some_and(|ty| tyref_is_w1_str_receiver(ty, llbc)))
        || leaf == "utf8_payload_bytes"
        || leaf == "bytes_block_chars"
        || leaf == "w_bytes_data"
        || leaf == "w_bytes_block"
        || leaf == "w_str_storage"
}

/// A 1-arg `as_*` / `str::bytes`-style identity call whose argument is the
/// identity temp of a builder-mode accumulator: `ll_build`
/// (`AbstractStringBuilderRepr.rtype_method_build`) makes the receiver a
/// `Ptr(STR)`, so the window dest is a W1 STR view of the built string.
pub(in crate::front::mir) fn call_dest_is_built_str_view(
    call: &CallPayload,
    accum: &AccumulatorFacts,
) -> bool {
    if !accum.has_builder || call.args.len() != 1 {
        return false;
    }
    let Some(rt) = operand_local(call.args.first()) else {
        return false;
    };
    let Some(&Some(c)) = accum.identity_accumulator.get(rt) else {
        return false;
    };
    accum.builder_mode.get(c).copied() == Some(true)
}

/// A string identity call ([`is_string_identity_call`]) whose argument is a
/// [`AccumulatorFacts::format_str`] local: the dest is a W1 STR view of the
/// formatted string.
pub(in crate::front::mir) fn call_dest_is_format_str_view(
    call: &CallPayload,
    llbc: &Llbc,
    accum: &AccumulatorFacts,
) -> bool {
    is_string_identity_call(llbc, call)
        && operand_local(call.args.first()).is_some_and(|l| accum.format_str.get(l) == Some(&true))
}

/// Body locals whose every window-typed def is a W1 STR source or a W2
/// list view (or a Use/Ref/Cast/reborrow of one). Parameters keep the
/// two-word window ABI, except `RDict` / `HashMap` key formals
/// (`mark_dict_method_str_view_keys`). A mixed STR/list/window local is
/// excluded so it keeps a length shadow.
pub(in crate::front::mir) fn body_owner_view_locals(
    body: &Unstructured,
    llbc: &Llbc,
    accum: &AccumulatorFacts,
    native_headers: &[bool],
) -> (Vec<bool>, Vec<bool>, Vec<bool>, Vec<bool>) {
    let n = body.locals.locals.len();
    let arg_count = body.locals.arg_count as usize;
    let mut str_view = vec![false; n];
    let mut list_view = vec![false; n];
    let mut list_view_fixed = vec![false; n];
    let mut list_view_native_vec = vec![false; n];
    let mut window_def = vec![false; n];
    let mut pending_window = vec![false; n];
    let mut w1_call_def = vec![false; n];
    let mut list_call_def = vec![false; n];
    let is_body_local = |dest: usize| dest < n && !(dest >= 1 && dest <= arg_count);
    for bb in body.body() {
        if let Ok(TermKind::Call { call, .. }) = bb.term_ref(llbc)
            && let PlaceKind::Local(dest) = call.dest.kind
        {
            let dest = dest as usize;
            if is_body_local(dest) && tyref_is_u8_window(&call.dest.ty, llbc) {
                if call_dest_is_w1_str_source(call, llbc)
                    || call_dest_is_built_str_view(call, accum)
                    || call_dest_is_format_str_view(call, llbc, accum)
                {
                    str_view[dest] = true;
                    w1_call_def[dest] = true;
                } else if call_dest_is_w2_list_source(call, llbc, arg_count) {
                    list_view[dest] = true;
                    list_call_def[dest] = true;
                    if call
                        .args
                        .first()
                        .and_then(operand_tyref)
                        .is_some_and(|ty| tyref_is_fixed_u8_list(ty, llbc))
                    {
                        list_view_fixed[dest] = true;
                    }
                    if call.args.first().is_some_and(|op| {
                        operand_is_native_vec_or_marked(
                            op,
                            native_headers,
                            &list_view_native_vec,
                            llbc,
                        )
                    }) {
                        list_view_native_vec[dest] = true;
                    }
                } else {
                    pending_window[dest] = true;
                }
            }
        }
        for st in &bb.statements {
            let Ok(StmtKind::Assign(place, rvalue)) = st.stmt_kind_ref() else {
                continue;
            };
            let PlaceKind::Local(dest) = place.kind else {
                continue;
            };
            let dest = dest as usize;
            if !is_body_local(dest) || !tyref_is_u8_window(&place.ty, llbc) {
                continue;
            }
            match rvalue {
                Rvalue::Use(_, _)
                | Rvalue::Cast(_, _, _)
                | Rvalue::Ref { .. }
                | Rvalue::RawPtr { .. } => {}
                _ => window_def[dest] = true,
            }
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for bb in body.body() {
            if let Ok(TermKind::Call { call, .. }) = bb.term_ref(llbc)
                && let PlaceKind::Local(dest) = call.dest.kind
            {
                let dest = dest as usize;
                if is_body_local(dest) && tyref_is_u8_window(&call.dest.ty, llbc) {
                    if !str_view[dest]
                        && call
                            .args
                            .first()
                            .is_some_and(|op| operand_is_w1_str_or_marked(op, &str_view, llbc))
                    {
                        str_view[dest] = true;
                        changed = true;
                    }
                    if !list_view[dest]
                        && call.args.first().is_some_and(|op| {
                            operand_is_w2_list_or_marked(op, &list_view, llbc, arg_count)
                        })
                    {
                        list_view[dest] = true;
                        if call
                            .args
                            .first()
                            .and_then(operand_tyref)
                            .is_some_and(|ty| tyref_is_fixed_u8_list(ty, llbc))
                        {
                            list_view_fixed[dest] = true;
                        }
                        if call.args.first().is_some_and(|op| {
                            operand_is_native_vec_or_marked(
                                op,
                                native_headers,
                                &list_view_native_vec,
                                llbc,
                            )
                        }) {
                            list_view_native_vec[dest] = true;
                        }
                        changed = true;
                    } else if list_view[dest]
                        && !list_view_native_vec[dest]
                        && call.args.first().is_some_and(|op| {
                            operand_is_native_vec_or_marked(
                                op,
                                native_headers,
                                &list_view_native_vec,
                                llbc,
                            )
                        })
                    {
                        list_view_native_vec[dest] = true;
                        changed = true;
                    }
                }
                // `as_ptr` dest is `*const u8`, not a window. A W1
                // `as_bytes().as_ptr()` is still the STR
                // (`is_as_view_noop`); mark it so `p.add(i)` sees the
                // header after `merge_string_byte_view_state` skips a
                // not-yet-lowered successor.
                if is_body_local(dest)
                    && tyref_is_raw_u8_ptr(&call.dest.ty, llbc)
                    && !str_view[dest]
                    && let CallFunc::Regular(reg) = &call.func
                    && is_as_view_noop(
                        llbc,
                        reg,
                        call.args.first().and_then(operand_tyref),
                        &call.dest.ty,
                    )
                    && call
                        .args
                        .first()
                        .is_some_and(|op| operand_is_w1_str_or_marked(op, &str_view, llbc))
                {
                    str_view[dest] = true;
                    changed = true;
                }
            }
            for st in &bb.statements {
                let Ok(StmtKind::Assign(place, rvalue)) = st.stmt_kind_ref() else {
                    continue;
                };
                let PlaceKind::Local(dest) = place.kind else {
                    continue;
                };
                let dest = dest as usize;
                if !is_body_local(dest) || !tyref_is_u8_window(&place.ty, llbc) {
                    continue;
                }
                if !str_view[dest] && rvalue_copies_str_view(rvalue, &str_view, llbc) {
                    str_view[dest] = true;
                    changed = true;
                }
                if !list_view[dest] && rvalue_copies_list_view(rvalue, &list_view, llbc, arg_count)
                {
                    list_view[dest] = true;
                    if rvalue_list_view_is_fixed(rvalue, llbc) {
                        list_view_fixed[dest] = true;
                    }
                    if rvalue_is_native_vec_or_marked(
                        rvalue,
                        native_headers,
                        &list_view_native_vec,
                        llbc,
                    ) {
                        list_view_native_vec[dest] = true;
                    }
                    changed = true;
                } else if list_view[dest]
                    && !list_view_native_vec[dest]
                    && rvalue_is_native_vec_or_marked(
                        rvalue,
                        native_headers,
                        &list_view_native_vec,
                        llbc,
                    )
                {
                    list_view_native_vec[dest] = true;
                    changed = true;
                }
            }
        }
    }
    for i in 0..n {
        // A local defined by both a W1-source call and a window-returning
        // call keeps a length shadow so the window arm uses the two-word
        // return ABI. A slice of a STR view is pending_window plus
        // copy-propagated str_view with no W1 call def, and stays a view.
        // A STR view on one path and a list view on another is a window.
        if str_view[i] && list_view[i] {
            window_def[i] = true;
        }
        if (w1_call_def[i] || list_call_def[i]) && pending_window[i] {
            window_def[i] = true;
        }
        if pending_window[i] && !str_view[i] && !list_view[i] {
            window_def[i] = true;
        }
    }
    for i in 0..n {
        if str_view[i] && window_def[i] {
            str_view[i] = false;
        }
        if list_view[i] && window_def[i] {
            list_view[i] = false;
            list_view_fixed[i] = false;
            list_view_native_vec[i] = false;
        }
    }
    (str_view, list_view, list_view_fixed, list_view_native_vec)
}

/// Trailing length-slot parameter of a body that returns a pair or a
/// window. A STR-view local 0 of a transparent STR-pointer wrapper is
/// one `Ptr(STR)` word and has no slot: planting one converts the
/// return through `emit_str_to_window` and can plant `strlen` on an
/// Int-kinded operand (`strlen/i>i`). A `Utf8Str` header still takes
/// the slot (STR → window at the function boundary).
pub(in crate::front::mir) fn ret_len_slot_index(
    locals: &majit_charon_reader::ullbc::Locals,
    llbc: &Llbc,
    len_shadow: &[Option<usize>],
    str_view_locals: &[bool],
    n_slots: usize,
) -> Option<usize> {
    if len_shadow.first().copied().flatten().is_some() {
        return Some(n_slots);
    }
    if str_view_locals.first().copied().unwrap_or(false)
        && locals
            .locals
            .get(1)
            .is_some_and(|local| tyref_is_transparent_str_ptr_wrapper(&local.ty, llbc))
    {
        return None;
    }
    locals
        .locals
        .first()
        .is_some_and(|local| tyref_is_u8_window(&local.ty, llbc))
        .then_some(n_slots)
}

/// Graph name of an `RDict` method whose key formal is `&Q`
/// (`rordereddict.py` `ll_dict_get` / `ll_dict_lookup`). Body formals of a
/// descended method stay STR views (`space.bytes_w`). `get_value` is the
/// Copy spelling of `.get(key, None)` (`rtype_method_get`).
pub(in crate::front::mir) fn is_rdict_borrowed_key_method(name: &str) -> bool {
    matches!(
        rdict_method_leaf_if_owner(name),
        Some("get" | "get_value" | "get_mut" | "contains_key" | "remove")
    )
}

/// Owner segment of `name` must satisfy `rdict_type_leaf`; otherwise the leaf
/// is ignored. `unspecialized_leaf` sees through a monomorphized copy.
pub(in crate::front::mir) fn rdict_method_leaf_if_owner(name: &str) -> Option<&str> {
    let mut segs = name.rsplit("::");
    let leaf = segs.next()?;
    let leaf = crate::front::clause_spec::unspecialized_leaf(leaf);
    let owner = segs.next().unwrap_or("");
    crate::translator::rtyper::flowspace_adapter::rdict_type_leaf(owner).then_some(leaf)
}

/// Parameter STR-view marks shared by the declaration header and the body.
/// `pygraph.py` has no flowed body, so this is the only STR-view the
/// startblock can name; `pair_len_shadows` then unions owner-view locals.
pub(in crate::front::mir) fn mark_param_str_views(
    graph_name: &str,
    locals: &majit_charon_reader::ullbc::Locals,
    llbc: &Llbc,
    str_views: &mut [bool],
) {
    // `RDict` / `HashMap` key parameters are `space.bytes_w` / `str`
    // (`BytesDictStrategy.unwrap`), one `Ptr(STR)` word. A window ABI on
    // those formals splices the key and harvests `equivalent` (`PartialEq::eq`).
    mark_dict_method_str_view_keys(graph_name, locals, llbc, str_views);
}

/// Key formals of [`is_rdict_borrowed_key_method`] that are a shared
/// `&[u8]` stay `Ptr(STR)` (`space.bytes_w`). Local 0 is the return; local 1
/// is the receiver.
pub(in crate::front::mir) fn mark_dict_method_str_view_keys(
    graph_name: &str,
    locals: &majit_charon_reader::ullbc::Locals,
    llbc: &Llbc,
    str_views: &mut [bool],
) {
    if !is_rdict_borrowed_key_method(graph_name) {
        return;
    }
    let arg_count = locals.arg_count as usize;
    for i in 2..=arg_count {
        if i < str_views.len()
            && locals
                .locals
                .get(i)
                .is_some_and(|local| tyref_is_u8_window(&local.ty, llbc))
        {
            str_views[i] = true;
        }
    }
}

/// `RDict::insert` / `RDict::get` / `RDict::get_value` (`rordereddict.py`
/// `ll_dict_setitem_with_hash` / `ll_dict_get` / `ll_dict_lookup`). The key
/// is one `str` word (`space.bytes_w`); never a spliced window.
pub(in crate::front::mir) fn is_rdict_host_rewritten_call(reg: &RegularCall, llbc: &Llbc) -> bool {
    regular_call_name_path(reg, llbc).is_some_and(|path| {
        matches!(
            rdict_method_leaf_if_owner(&path),
            Some("insert" | "get" | "get_value")
        )
    })
}

/// `BytesBlock` as the lowleveltype (`rstr.py` `STR` analogue): the ADT
/// leaf, not a function name.
fn adt_node_is_bytes_block(node: &serde_json::Value, llbc: &Llbc) -> bool {
    adt_node_def_id(node)
        .and_then(|id| llbc.type_by_id(id))
        .is_some_and(|td| {
            let path = td.item_meta.name_path();
            path.rsplit("::").next() == Some("BytesBlock")
                || is_lowlevel_string_header_adt_path(&path)
        })
}

fn tyref_is_bytes_block_adt(ty: &TyRef, llbc: &Llbc) -> bool {
    let Some(node) = tyref_node(ty, llbc).and_then(|n| strip_ty_indirections(n, llbc)) else {
        return false;
    };
    if node.get("Ref").is_some() || node.get("RawPtr").is_some() {
        return false;
    }
    adt_node_is_bytes_block(node, llbc)
}

pub(in crate::front::mir) fn tyref_is_bytes_block_ptr(ty: &TyRef, llbc: &Llbc) -> bool {
    if let Some(pointee) = tyref_peel_one_raw_ptr_node(ty, llbc) {
        return adt_node_is_bytes_block(pointee, llbc);
    }
    let Some(node) = tyref_node(ty, llbc).and_then(|n| strip_ty_indirections(n, llbc)) else {
        return false;
    };
    let Some(pointee) = node
        .get("Ref")
        .and_then(serde_json::Value::as_array)
        .and_then(|arr| arr.get(1))
        .and_then(|n| strip_ty_indirections(n, llbc))
    else {
        return false;
    };
    adt_node_is_bytes_block(pointee, llbc)
}

/// Header local of `(*header).field` / `header.field` when the struct is
/// a `BytesBlock` and `field` is that named field.
fn place_bytes_block_named_field_header(
    place: &Place,
    llbc: &Llbc,
    field_name: &str,
) -> Option<usize> {
    let PlaceKind::Projection(inner, elem) = &place.kind else {
        return None;
    };
    let (_, field_idx) = indexed_field_parts(elem.field_payload()?)?;
    let (header_place, struct_ty) = match &inner.kind {
        PlaceKind::Projection(base, deref) if projection_is_deref(deref) => {
            (base.as_ref(), &inner.ty)
        }
        PlaceKind::Local(_) => (inner.as_ref(), &inner.ty),
        _ => return None,
    };
    let PlaceKind::Local(header_local) = header_place.kind else {
        return None;
    };
    if !tyref_is_bytes_block_adt(struct_ty, llbc)
        && !tyref_is_bytes_block_ptr(&header_place.ty, llbc)
    {
        return None;
    }
    let expected = struct_field_index_named(struct_ty, llbc, field_name).or_else(|| {
        let pointee = tyref_peel_one_raw_ptr_node(&header_place.ty, llbc)?;
        struct_field_index_named(&TyRef::Other(pointee.clone().into()), llbc, field_name)
    })?;
    (expected == field_idx).then_some(header_local as usize)
}

fn operand_bytes_block_chars_header(
    llbc: &Llbc,
    body: &Unstructured,
    op: &Operand,
) -> Option<usize> {
    operand_bytes_block_field_header(llbc, body, op, "chars", true)
}

fn operand_bytes_block_length_header(
    llbc: &Llbc,
    body: &Unstructured,
    op: &Operand,
) -> Option<usize> {
    operand_bytes_block_field_header(llbc, body, op, "length", false)
        .or_else(|| operand_bytes_block_field_header(llbc, body, op, "len", false))
}

/// [`operand_bytes_block_length_header`] of a local that holds the length.
pub(in crate::front::mir) fn local_bytes_block_length_header(
    llbc: &Llbc,
    body: &Unstructured,
    local: usize,
) -> Option<usize> {
    local_bytes_block_field_header(llbc, body, local, "length", false)
        .or_else(|| local_bytes_block_field_header(llbc, body, local, "len", false))
}

fn operand_bytes_block_field_header(
    llbc: &Llbc,
    body: &Unstructured,
    op: &Operand,
    field_name: &str,
    address_taken: bool,
) -> Option<usize> {
    let place = operand_place(op)?;
    if let Some(header) = place_bytes_block_named_field_header(place, llbc, field_name) {
        return Some(header);
    }
    let PlaceKind::Local(local) = place.kind else {
        return None;
    };
    local_bytes_block_field_header(llbc, body, local as usize, field_name, address_taken)
}

fn local_bytes_block_field_header(
    llbc: &Llbc,
    body: &Unstructured,
    local: usize,
    field_name: &str,
    address_taken: bool,
) -> Option<usize> {
    let local = peel_copy_and_cast(llbc, body, local)?;
    match defining_assign(llbc, body, local) {
        Some(Rvalue::RawPtr { place, .. } | Rvalue::Ref { place, .. }) if address_taken => {
            place_bytes_block_named_field_header(place, llbc, field_name)
        }
        Some(Rvalue::Use(inner, _)) => {
            if let Some(header) = operand_place(inner)
                .and_then(|place| place_bytes_block_named_field_header(place, llbc, field_name))
            {
                return Some(header);
            }
            let src = operand_local(Some(inner))?;
            if src == local {
                return None;
            }
            operand_bytes_block_field_header(llbc, body, inner, field_name, address_taken)
        }
        Some(Rvalue::Cast(_, inner, _)) => {
            let src = operand_local(Some(inner))?;
            if src == local {
                return None;
            }
            operand_bytes_block_field_header(llbc, body, inner, field_name, address_taken)
        }
        Some(Rvalue::UnaryOp(kind, inner)) if unary_op_is_cast(kind) => {
            let src = operand_local(Some(inner))?;
            if src == local {
                return None;
            }
            operand_bytes_block_field_header(llbc, body, inner, field_name, address_taken)
        }
        _ => None,
    }
}

/// Locals holding a `&[u8]` that is always the `BytesBlock.chars` /
/// STR-header view: `from_raw_parts` of that projection plus the same
/// header's length, copies of those dests, dests of callees that return
/// that view, and dests of the string-family `as_bytes` identity (the
/// byte view of a STR value, typed `&[u8]`). A dest that also receives a
/// host pair (`rstr.py` `STR` is one word; a host window is `{data, len}`)
/// stays the window. Any other `&[u8]` is the host pair.
pub(in crate::front::mir) fn bytes_block_chars_view_locals(
    body: &Unstructured,
    llbc: &Llbc,
) -> Vec<bool> {
    let mut cache = std::collections::HashMap::new();
    bytes_block_chars_view_locals_with(body, llbc, &mut cache)
}

fn bytes_block_chars_view_locals_with(
    body: &Unstructured,
    llbc: &Llbc,
    cache: &mut std::collections::HashMap<u64, Option<bool>>,
) -> Vec<bool> {
    let n = body.locals.locals.len();
    if !body
        .locals
        .locals
        .iter()
        .any(|local| tyref_slice_elem_is_u8(&local.ty, llbc))
    {
        return vec![false; n];
    }
    let forward_blocks = forward_reachable_mask(llbc, body);
    let mut view_prod = vec![false; n];
    let mut non_view = vec![false; n];
    let mut copies: Vec<(usize, usize)> = Vec::new();
    for (bb_idx, bb) in body.body().iter().enumerate() {
        if !forward_blocks[bb_idx] {
            continue;
        }
        for stmt in &bb.statements {
            let Ok(StmtKind::Assign(place, rvalue)) = stmt.stmt_kind_ref() else {
                continue;
            };
            let PlaceKind::Local(dest) = place.kind else {
                continue;
            };
            let dest = dest as usize;
            if dest >= n {
                continue;
            }
            let src = match rvalue {
                Rvalue::Use(op, _) | Rvalue::UnaryOp(_, op) | Rvalue::Cast(_, op, _) => {
                    operand_local(Some(op))
                        .or_else(|| operand_place(op).and_then(place_slice_reborrow_local))
                }
                Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. } => {
                    place_slice_reborrow_local(place)
                }
                _ => None,
            };
            match src {
                Some(src) => copies.push((dest, src)),
                None => non_view[dest] = true,
            }
        }
        let Ok(TermKind::Call { call, .. }) = bb.term_ref(llbc) else {
            continue;
        };
        let PlaceKind::Local(dest) = call.dest.kind else {
            continue;
        };
        let dest = dest as usize;
        if dest >= n {
            continue;
        }
        if from_raw_parts_is_bytes_block_chars_view(llbc, body, call)
            || from_raw_parts_is_str_chars_view(llbc, body, call)
            || callee_call_returns_bytes_block_chars_view(llbc, call, cache)
            || call_dest_is_string_as_bytes_view(llbc, call)
        {
            view_prod[dest] = true;
        } else {
            non_view[dest] = true;
        }
    }
    let mut view = view_prod.clone();
    for (i, mixed) in non_view.iter().enumerate() {
        if *mixed {
            view[i] = false;
        }
    }
    let mut is_copy_dest = vec![false; n];
    for &(dest, _) in &copies {
        if dest < n {
            is_copy_dest[dest] = true;
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for &(dest, src) in &copies {
            if dest >= n {
                continue;
            }
            // A never-assigned source (parameter / unsize array) is not a
            // header view. Copy dests still waiting for a view mark stay
            // unknown so a chain `b = c; c = as_bytes` can propagate.
            let src_non = non_view.get(src).copied().unwrap_or(false)
                || (!view.get(src).copied().unwrap_or(false)
                    && !is_copy_dest.get(src).copied().unwrap_or(false)
                    && !view_prod.get(src).copied().unwrap_or(false));
            if src_non {
                if view[dest] || !non_view[dest] {
                    non_view[dest] = true;
                    view[dest] = false;
                    changed = true;
                }
                continue;
            }
            if view[dest] || non_view[dest] {
                continue;
            }
            if view.get(src).copied().unwrap_or(false) {
                view[dest] = true;
                changed = true;
            }
        }
    }
    view
}

/// Local a slice reborrow names: `s`, or `*s`.
fn place_slice_reborrow_local(place: &Place) -> Option<usize> {
    match &place.kind {
        PlaceKind::Local(i) => Some(*i as usize),
        PlaceKind::Projection(inner, elem) if projection_is_deref(elem) => match inner.kind {
            PlaceKind::Local(i) => Some(i as usize),
            _ => None,
        },
        _ => None,
    }
}

/// Dest of W1 STR `as_bytes` / `str::bytes`: the receiver is already the
/// rstr `STR` word (`tyref_is_w1_str_receiver`), so the `&[u8]` dest is
/// that same header, not a host pair. A rust-heap
/// `alloc::string::String` is `{cap, ptr, len}`: its window dest is the
/// buffer and length words of that header (`lower_window_dest_call`).
fn call_dest_is_string_as_bytes_view(llbc: &Llbc, call: &CallPayload) -> bool {
    if !tyref_slice_elem_is_u8(&call.dest.ty, llbc) {
        return false;
    }
    let CallFunc::Regular(reg) = &call.func else {
        return false;
    };
    regular_call_is_string_as_bytes_identity(reg, call.args.first().and_then(operand_tyref), llbc)
}

/// `str::bytes` is the same byte view as `as_bytes`: the iterator yields
/// `u8` and the string is already its bytes. `str::chars` yields Unicode
/// scalars (`Utf8StringIterator`), so it is not a byte view. The
/// receiver must be a W1 STR (`rstr.py` `STR`); a rust-heap `String` is
/// not that word.
fn regular_call_is_string_as_bytes_identity(
    reg: &RegularCall,
    first_arg_ty: Option<&TyRef>,
    llbc: &Llbc,
) -> bool {
    let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
        return false;
    };
    let Some(fd) = llbc.fn_by_id(*id) else {
        return false;
    };
    let path = fd.item_meta.name_path();
    let leaf = path.rsplit("::").next();
    let byte_view = leaf == Some("as_bytes") || (leaf == Some("bytes") && path.contains("str"));
    if !byte_view {
        return false;
    }
    first_arg_ty.is_some_and(|ty| tyref_is_w1_str_receiver(ty, llbc))
}

fn from_raw_parts_is_bytes_block_chars_view(
    llbc: &Llbc,
    body: &Unstructured,
    call: &CallPayload,
) -> bool {
    let CallFunc::Regular(reg) = &call.func else {
        return false;
    };
    if !regular_call_is_slice_from_raw_parts(reg, llbc) || call.args.len() != 2 {
        return false;
    }
    let Some(len_h) = operand_bytes_block_length_header(llbc, body, &call.args[1]) else {
        return false;
    };
    let ptr_h = operand_bytes_block_chars_header(llbc, body, &call.args[0])
        .or_else(|| operand_ptr_add_chars_offset_header(llbc, body, &call.args[0]));
    ptr_h == Some(len_h)
}

/// `(header as *mut u8).add(LOWLEVEL_STRING_CHARS_OFFSET)` — the same
/// chars view `str_chars_view_base` reads, without requiring
/// `bh_lowlevel_string_len` for the length word.
pub(in crate::front::mir) fn operand_ptr_add_chars_offset_header(
    llbc: &Llbc,
    body: &Unstructured,
    op: &Operand,
) -> Option<usize> {
    let ptr_local = peel_copy_and_cast(llbc, body, operand_local(Some(op))?)?;
    let add = defining_call(llbc, body, ptr_local)?;
    let CallFunc::Regular(add_reg) = &add.func else {
        return None;
    };
    if add.args.len() != 2 || !regular_call_is_ptr_add(add_reg, llbc) {
        return None;
    }
    if !operand_is_lowlevel_string_chars_offset(body, llbc, &add.args[1]) {
        return None;
    }
    peel_copy_and_cast(llbc, body, operand_local(add.args.first())?)
}

fn from_raw_parts_is_str_chars_view(llbc: &Llbc, body: &Unstructured, call: &CallPayload) -> bool {
    let CallFunc::Regular(reg) = &call.func else {
        return false;
    };
    if call.args.len() != 2 {
        return false;
    }
    let Some(ptr_local) = operand_local(call.args.first()) else {
        return false;
    };
    let Some(len_local) = operand_local(call.args.get(1)) else {
        return false;
    };
    str_chars_view_base(body, llbc, reg, ptr_local, len_local).is_some()
}

fn callee_call_returns_bytes_block_chars_view(
    llbc: &Llbc,
    call: &CallPayload,
    cache: &mut std::collections::HashMap<u64, Option<bool>>,
) -> bool {
    if !tyref_slice_elem_is_u8(&call.dest.ty, llbc) {
        return false;
    }
    let CallFunc::Regular(reg) = &call.func else {
        return false;
    };
    fun_decl_returns_bytes_block_chars_view(reg, llbc, cache)
}

fn fun_decl_returns_bytes_block_chars_view(
    reg: &RegularCall,
    llbc: &Llbc,
    cache: &mut std::collections::HashMap<u64, Option<bool>>,
) -> bool {
    let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
        return false;
    };
    fun_id_returns_bytes_block_chars_view(*id, llbc, cache)
}

fn fun_id_returns_bytes_block_chars_view(
    id: u64,
    llbc: &Llbc,
    cache: &mut std::collections::HashMap<u64, Option<bool>>,
) -> bool {
    match cache.get(&id) {
        Some(Some(v)) => return *v,
        Some(None) => return false,
        None => {}
    }
    cache.insert(id, None);
    let result = (|| {
        let fd = llbc.fn_by_id(id)?;
        if !tyref_slice_elem_is_u8(&fd.signature.output, llbc) {
            return Some(false);
        }
        let body = fd.unstructured()?;
        Some(
            bytes_block_chars_view_locals_with(&body, llbc, cache)
                .first()
                .copied()
                .unwrap_or(false),
        )
    })()
    .unwrap_or(false);
    cache.insert(id, Some(result));
    result
}

/// `core::array::<Impl>::index_mut` of a Repeat object-pointer `[T; N]`.
///
/// Integer `[T; N]` still answers [`tyref_raw_array_item_kind`] and stays
/// on the raw-array path. An array literal (`new_placed`) is not a
/// `Repeat`, so it stays residual.
fn call_indexes_repeat_object_array(body: &Unstructured, llbc: &Llbc, call: &CallPayload) -> bool {
    let CallFunc::Regular(reg) = &call.func else {
        return false;
    };
    if regular_call_name_path(reg, llbc).as_deref() != Some("core::array::<Impl>::index_mut") {
        return false;
    }
    operand_local(call.args.first())
        .and_then(|local| repeat_object_array_len(body, llbc, local))
        .is_some()
}

/// Length `N` when `local` is a `Repeat` of an object-pointer `[T; N]`,
/// or a borrow / copy of that array (`FixedSizeListRepr`).
fn repeat_object_array_len(body: &Unstructured, llbc: &Llbc, local: usize) -> Option<u64> {
    let storage = repeat_array_storage_local(body, llbc, local)?;
    let ty = &body.locals.locals.get(storage)?.ty;
    if tyref_raw_array_item_kind(ty, llbc).is_some() {
        return None;
    }
    let (item, len) = tyref_raw_array_parts(ty, llbc)?;
    slice_item_node_is_object_pointer(item, llbc).then_some(len)
}

/// The `[T; N]` local a borrow chain names, when that local is `Repeat`.
fn repeat_array_storage_local(body: &Unstructured, llbc: &Llbc, mut local: usize) -> Option<usize> {
    for _ in 0..32 {
        match defining_assign(llbc, body, local)? {
            Rvalue::Repeat { .. } => return Some(local),
            Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. } => {
                let next = place_view_base_local(place)?;
                if next == local {
                    return None;
                }
                local = next;
            }
            Rvalue::Use(op, _) => {
                let next = operand_local(Some(op))?;
                if next == local {
                    return None;
                }
                local = next;
            }
            _ => return None,
        }
    }
    None
}

/// Local under `p` or `*p`.
fn place_view_base_local(place: &Place) -> Option<usize> {
    match &place.kind {
        PlaceKind::Local(local) => Some(*local as usize),
        PlaceKind::Projection(inner, ProjectionElem::Atom(atom)) if atom == "Deref" => {
            match inner.kind {
                PlaceKind::Local(local) => Some(local as usize),
                _ => None,
            }
        }
        _ => None,
    }
}

/// `Enumerate::next`: an `Enumerate` path segment, or `adapters::enumerate`.
fn name_path_is_enumerate_next(path: &str) -> bool {
    let leaf = path.rsplit("::").next().unwrap_or(path);
    let leaf = leaf.split('<').next().unwrap_or(leaf);
    if leaf != "next" {
        return false;
    }
    let segs: Vec<&str> = path.split("::").collect();
    segs.iter()
        .any(|seg| crate::front::iter_adapter::is_enumerate_adapter_path(seg))
        || segs
            .windows(2)
            .any(|window| window[0] == "adapters" && window[1] == "enumerate")
}

/// `FixedSizeListRepr.ll_fixed_items`: the Repeat object-pointer array is
/// `Ptr(GcArray(GCREF))` (`rlist.py`). `InteriorPtrRepr` publishes that
/// ARRAY as `PARENTTYPE`.
pub(in crate::front::mir) fn stamp_gcref_gcarray(var: &Variable) {
    use crate::translator::rtyper::lltypesystem::lltype::{
        Array, GCREF, LowLevelType, Ptr, PtrTarget,
    };
    var.set_concretetype(Some(LowLevelType::Ptr(Box::new(Ptr {
        TO: PtrTarget::Array(Array::gc(GCREF.clone())),
    }))));
}

fn var_is_gcarray_ptr(var: &Variable) -> bool {
    use crate::translator::rtyper::lltypesystem::lltype::{LowLevelType, PtrTarget};
    matches!(
        var.concretetype(),
        Some(LowLevelType::Ptr(parent)) if matches!(parent.TO, PtrTarget::Array(_))
    )
}

/// Locals that hold the `{ptr, len}` view of an object-pointer buffer.
///
/// A `Vec` method that yields `&mut [T]`, and `iter_mut` over one of
/// those slices, is the `pair_of_vec` view. A `Repeat` `[T; N]`
/// (`rlist.py` `FixedSizeListRepr` / `ll_fixed_items`) indexed by
/// `core::array::<Impl>::index_mut` is the same pair. `enumerate` /
/// `into_iter` of that `IterMut` keep the view so the adapter stays a
/// slice iterator. A `Vec`'s `enumerate` stays unmarked:
/// `rewrite_enumerate_to_builtin` still needs the residual constructor.
pub(in crate::front::mir) fn objectptr_pair_view_locals(
    body: &Unstructured,
    llbc: &Llbc,
) -> Vec<bool> {
    objectptr_pair_view_and_repeat(body, llbc).0
}

pub(in crate::front::mir) fn objectptr_pair_view_and_repeat(
    body: &Unstructured,
    llbc: &Llbc,
) -> (Vec<bool>, Vec<bool>) {
    let n = body.locals.locals.len();
    let mut view = vec![false; n];
    let mut repeat_view = vec![false; n];
    // Whole-list `&mut vec` / `&mut vec[..]` is the header word, not a
    // `{ptr, len}` pair. `iter_mut` of that dest still walks the buffer.
    let mut whole_list_mut_dest = vec![false; n];
    let object_mut_slice = |ty: &TyRef| {
        slice_ty_item_is_object_pointer(ty, llbc)
            && (ref_kind_is_mut(ty, llbc) || raw_ptr_kind_is_mut(ty, llbc))
    };
    let recv_local = |call: &CallPayload| -> Option<usize> {
        match call.args.first() {
            Some(Operand::Copy(place) | Operand::Move(place)) => place_view_base_local(place),
            _ => None,
        }
    };
    for bb in body.body() {
        let Ok(TermKind::Call { call, .. }) = bb.term_ref(llbc) else {
            continue;
        };
        let PlaceKind::Local(dest) = call.dest.kind else {
            continue;
        };
        let dest = dest as usize;
        if dest >= n {
            continue;
        }
        let Some(first_ty) = call.args.first().and_then(operand_tyref) else {
            continue;
        };
        if tyref_rust_vec_item_kind(first_ty, llbc).is_some()
            && object_mut_slice(&call.dest.ty)
            // `ll_vec_reverse` consumes the header alias without a pair shadow.
            && !rust_vec_deref_feeds_only_reverse(body, llbc, dest)
        {
            // A Range / RangeFrom / RangeTo subslice stays the aliasing view.
            let whole_list_mut = matches!(&call.func, CallFunc::Regular(reg)
                if object_vec_whole_list_view(reg, call.args.len(), llbc)
                    == Some(ObjectVecWholeListView::Mut));
            if whole_list_mut {
                whole_list_mut_dest[dest] = true;
            } else {
                view[dest] = true;
            }
        }
        if object_mut_slice(&call.dest.ty) && call_indexes_repeat_object_array(body, llbc, call) {
            repeat_view[dest] = true;
            view[dest] = true;
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for bb in body.body() {
            for stmt in &bb.statements {
                let Ok(StmtKind::Assign(place, rvalue)) = stmt.stmt_kind_ref() else {
                    continue;
                };
                let PlaceKind::Local(dest) = place.kind else {
                    continue;
                };
                let dest = dest as usize;
                if dest >= n {
                    continue;
                }
                match rvalue {
                    Rvalue::Ref { place: src, .. } | Rvalue::RawPtr { place: src, .. } => {
                        if repeat_view[dest] || !object_mut_slice(&place.ty) {
                            continue;
                        }
                        let Some(src_local) = place_view_base_local(src) else {
                            continue;
                        };
                        if repeat_view.get(src_local).copied().unwrap_or(false) {
                            repeat_view[dest] = true;
                            view[dest] = true;
                            changed = true;
                        }
                    }
                    Rvalue::Use(Operand::Copy(src) | Operand::Move(src), _) => {
                        if repeat_view[dest] {
                            continue;
                        }
                        let PlaceKind::Local(src_local) = src.kind else {
                            continue;
                        };
                        let src_local = src_local as usize;
                        if !repeat_view.get(src_local).copied().unwrap_or(false) {
                            continue;
                        }
                        let src_ty = body.locals.locals.get(src_local).map(|loc| &loc.ty);
                        let dest_enum = tyref_is_object_enumerate_value(&place.ty, llbc)
                            && src_ty.is_some_and(|ty| tyref_is_object_enumerate_value(ty, llbc));
                        let dest_iter = iter_mut_item_is_object_pointer(&place.ty, llbc)
                            && src_ty.is_some_and(|ty| iter_mut_item_is_object_pointer(ty, llbc));
                        if dest_enum || dest_iter {
                            repeat_view[dest] = true;
                            view[dest] = true;
                            changed = true;
                        }
                    }
                    _ => {}
                }
            }
            let Ok(TermKind::Call { call, .. }) = bb.term_ref(llbc) else {
                continue;
            };
            let PlaceKind::Local(dest) = call.dest.kind else {
                continue;
            };
            let dest = dest as usize;
            if dest >= n {
                continue;
            }
            let CallFunc::Regular(reg) = &call.func else {
                continue;
            };
            let Some(path) = regular_call_name_path(reg, llbc) else {
                continue;
            };
            let Some(recv) = recv_local(call) else {
                continue;
            };
            if iter_mut_item_is_object_pointer(&call.dest.ty, llbc) {
                let from_repeat = repeat_view.get(recv).copied().unwrap_or(false);
                let from_view = view.get(recv).copied().unwrap_or(false)
                    || whole_list_mut_dest.get(recv).copied().unwrap_or(false);
                if from_repeat && !repeat_view[dest] {
                    repeat_view[dest] = true;
                    view[dest] = true;
                    changed = true;
                } else if from_view && !view[dest] {
                    view[dest] = true;
                    changed = true;
                }
            }
            let dest_is_enum = body
                .locals
                .locals
                .get(dest)
                .is_some_and(|loc| tyref_is_object_enumerate_value(&loc.ty, llbc));
            if !dest_is_enum || repeat_view[dest] {
                continue;
            }
            let recv_is_repeat_iter = repeat_view.get(recv).copied().unwrap_or(false)
                && body
                    .locals
                    .locals
                    .get(recv)
                    .is_some_and(|loc| iter_mut_item_is_object_pointer(&loc.ty, llbc));
            let recv_is_repeat_enum = repeat_view.get(recv).copied().unwrap_or(false)
                && body
                    .locals
                    .locals
                    .get(recv)
                    .is_some_and(|loc| tyref_is_object_enumerate_value(&loc.ty, llbc));
            let mark = (path.ends_with("::enumerate") && recv_is_repeat_iter)
                || (path.ends_with("::into_iter") && recv_is_repeat_enum);
            if mark {
                repeat_view[dest] = true;
                view[dest] = true;
                changed = true;
            }
        }
    }
    (view, repeat_view)
}

/// Registered `(impl_key, trait_leaf)` of `impl Trait for Src` when
/// that pair is a `DynImplVtableDesc` static whose `impl_key` equals
/// the Charon `name_path()` of the source ADT (`rclass.py`
/// `getvtable` / `OBJECT.typeptr`). Registration is the gate: a
/// trait whose decl is in another crate still emits the constant
/// when the impl is registered. An impl without that static stays
/// one-word.
pub(in crate::front::mir) fn dyn_unsize_vtable_const_path(
    src: &Place,
    dest_ty: &TyRef,
    llbc: &Llbc,
) -> Option<(String, String)> {
    let pointee = ref_pointee_ty(&src.ty, llbc).unwrap_or_else(|| clone_tyref(&src.ty));
    let src_id = json_ty_adt_def_id(llbc, tyref_node(&pointee, llbc)?)?;
    let trait_id = tyref_dyn_trait_decl_id(dest_ty, llbc)?;
    let trait_decl = llbc.trait_by_id(trait_id)?;
    let trait_path = trait_decl.item_meta.name_path();
    let trait_leaf = trait_path
        .rsplit("::")
        .next()
        .unwrap_or(trait_path.as_str());
    for row in llbc.trait_impls_of(trait_id) {
        let Some(self_ty) = row
            .get("impl_trait")
            .and_then(|impl_trait| impl_trait.get("generics"))
            .and_then(|generics| generics.get("types"))
            .and_then(serde_json::Value::as_array)
            .and_then(|types| types.first())
        else {
            continue;
        };
        let Some(impl_src_id) = json_ty_adt_def_id(llbc, self_ty) else {
            continue;
        };
        if same_nominal_adt(llbc, src_id, impl_src_id) {
            let src_path = llbc.type_by_id(src_id)?.item_meta.name_path();
            let (impl_key, trait_leaf) =
                dyn_impl_vtable_registered_pair(llbc, &src_path, trait_leaf)?;
            return Some((impl_key, trait_leaf));
        }
    }
    None
}

fn dyn_impl_vtable_registered_pair(
    llbc: &Llbc,
    src_path: &str,
    trait_leaf: &str,
) -> Option<(String, String)> {
    registered_dyn_impl_vtable_pairs(llbc)
        .iter()
        .find(|(key, leaf)| key == src_path && leaf == trait_leaf)
        .cloned()
}

fn registered_dyn_impl_vtable_pairs(llbc: &Llbc) -> &[(String, String)] {
    llbc_derived(llbc)
        .registered_dyn_impl_vtables
        .get_or_init(|| harvest_registered_dyn_impl_vtables(llbc))
}

/// True when `ty` is a fat `&dyn Trait` / `*const dyn Trait` that takes
/// the pair ABI (`rclass.py` `getvtable`). A trait with a registered
/// vtable is pair. An identified trait with no registration stays one
/// word, matching an unregistered Unsize dest. A `DynTrait` that does
/// not name a trait decl keeps the pair ABI.
fn tyref_fat_dyn_takes_pair_abi(ty: &TyRef, llbc: &Llbc) -> bool {
    if !tyref_is_fat_dyn(ty, llbc) {
        return false;
    }
    let Some(trait_id) = tyref_dyn_trait_decl_id(ty, llbc) else {
        return true;
    };
    let Some(trait_decl) = llbc.trait_by_id(trait_id) else {
        return true;
    };
    let path = trait_decl.item_meta.name_path();
    let trait_leaf = path.rsplit("::").next().unwrap_or(path.as_str());
    registered_dyn_impl_vtable_pairs(llbc)
        .iter()
        .any(|(_, leaf)| leaf == trait_leaf)
}

/// `(impl_key, trait_leaf, method)` of each registered dyn-impl vtable
/// slot that uses the trait's provided default body.
///
/// Charon `TraitImpl.methods` lists every slot, including provided
/// methods the impl did not override: those rows keep
/// `TraitDecl.methods[].default` as `fn_id`. An override's `fn_id` is a
/// different FunDecl (`trait_impl_id_for_fundecl` is `Some`). RPython
/// `CallControl.graphs_from` / `getfunctionptr(graph)` has no
/// per-subclass copy of an inherited method, so
/// `MetaInterpStaticData.bytecode_for_address` finds the base jitcode.
pub fn inherited_dyn_impl_methods(llbc: &Llbc) -> Vec<(String, String, String)> {
    llbc_derived(llbc)
        .inherited_dyn_impl_methods
        .get_or_init(|| harvest_inherited_dyn_impl_methods(llbc))
        .clone()
}

pub(crate) fn inherited_dyn_impl_methods_across(llbcs: &[&Llbc]) -> Vec<(String, String, String)> {
    let mut out = Vec::new();
    for llbc in llbcs {
        out.extend(inherited_dyn_impl_methods(llbc));
    }
    out.sort();
    out.dedup();
    out
}

fn harvest_inherited_dyn_impl_methods(llbc: &Llbc) -> Vec<(String, String, String)> {
    let mut out = Vec::new();
    let registered = registered_dyn_impl_vtable_pairs(llbc);
    if registered.is_empty() {
        return out;
    }
    for (impl_key, trait_leaf) in registered {
        for td in llbc.iter_trait_decls() {
            let trait_path = td.item_meta.name_path_str();
            let leaf = trait_path.rsplit("::").next().unwrap_or(trait_path);
            if leaf != trait_leaf.as_str() {
                continue;
            }
            for (row_index, row) in llbc.trait_impl_rows_of(td.def_id) {
                let Some(self_ty) = row
                    .get("impl_trait")
                    .and_then(|impl_trait| impl_trait.get("generics"))
                    .and_then(|generics| generics.get("types"))
                    .and_then(serde_json::Value::as_array)
                    .and_then(|types| types.first())
                else {
                    continue;
                };
                let Some(src_id) = json_ty_adt_def_id(llbc, self_ty) else {
                    continue;
                };
                let Some(src_path) = llbc.type_by_id(src_id).map(|t| t.item_meta.name_path())
                else {
                    continue;
                };
                if src_path != *impl_key {
                    continue;
                }
                let methods = llbc.trait_impl_methods(row_index);
                let n = td.methods.len().max(methods.len());
                for i in 0..n {
                    let Some(name) = inherited_trait_method_name(llbc, td, i) else {
                        continue;
                    };
                    if impl_method_is_inherited_default(llbc, td, methods, i, &name) {
                        out.push((impl_key.clone(), trait_leaf.clone(), name));
                    }
                }
            }
        }
    }
    out.sort();
    out.dedup();
    out
}

pub(in crate::front::mir) fn inherited_trait_method_name(
    llbc: &Llbc,
    td: &majit_charon_reader::TraitDecl,
    i: usize,
) -> Option<String> {
    td.methods
        .get(i)
        .and_then(|method| method.name.clone())
        .or_else(|| {
            llbc.trait_method_name(td.def_id, i as u64)
                .map(str::to_string)
        })
}

pub(in crate::front::mir) fn impl_method_is_inherited_default(
    llbc: &Llbc,
    td: &majit_charon_reader::TraitDecl,
    methods: &[Option<majit_charon_reader::ImplMethod>],
    i: usize,
    name: &str,
) -> bool {
    let default_id = td.methods.get(i).and_then(|method| method.default_id);
    let impl_fn = impl_method_fn_id(llbc, td.def_id, methods, i, name);
    match (impl_fn, default_id) {
        (None, Some(_)) => true,
        (None, None) => false,
        (Some(fn_id), Some(default_id)) if fn_id == default_id => true,
        (Some(fn_id), _) => llbc
            .fn_by_id(fn_id)
            .is_some_and(|fd| trait_impl_id_for_fundecl(fd).is_none()),
    }
}

fn impl_method_fn_id(
    llbc: &Llbc,
    trait_id: u64,
    methods: &[Option<majit_charon_reader::ImplMethod>],
    i: usize,
    name: &str,
) -> Option<u64> {
    if let Some(Some(method)) = methods.get(i)
        && let Some(fn_id) = method.fn_id
    {
        return Some(fn_id);
    }
    methods.iter().flatten().find_map(|method| {
        let idx = method.method_idx.unwrap_or(i as u64);
        let method_name = llbc.trait_method_name(method.trait_id.unwrap_or(trait_id), idx)?;
        (method_name == name).then_some(method.fn_id).flatten()
    })
}

/// `(impl_key, trait_leaf)` of each static whose declared type is
/// `pyre_object::lltype::DynImplVtableDesc` (`register_dyn_impl_vtable!`).
/// The static ident is caller-chosen; selection is the ADT name path
/// (`Llbc::global_ty_adt_def_id`). Reads the init body through
/// [`crate::front::llbc_hints::marker_init_fun_id`], the same path other
/// global initializers use.
fn harvest_registered_dyn_impl_vtables(llbc: &Llbc) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for gd in llbc.iter_global_decls() {
        if !global_ty_is_dyn_impl_vtable_desc(llbc, gd) {
            continue;
        }
        if let Some(pair) = dyn_impl_vtable_desc_strings(llbc, gd) {
            out.push(pair);
        }
    }
    out.sort();
    out.dedup();
    out
}

fn global_ty_is_dyn_impl_vtable_desc(
    llbc: &Llbc,
    gd: &majit_charon_reader::ullbc::GlobalDecl,
) -> bool {
    llbc.global_ty_adt_def_id(gd)
        .and_then(|id| llbc.type_by_id(id))
        .is_some_and(|td| dyn_impl_vtable_desc_adt_path(td.item_meta.name_path_str()))
}

fn dyn_impl_vtable_desc_adt_path(path: &str) -> bool {
    path == "pyre_object::lltype::DynImplVtableDesc"
}

fn dyn_impl_vtable_desc_strings(
    llbc: &Llbc,
    gd: &majit_charon_reader::ullbc::GlobalDecl,
) -> Option<(String, String)> {
    let init_id = crate::front::llbc_hints::marker_init_fun_id(gd)?;
    let body = llbc.fn_by_id(init_id)?.unstructured()?;
    let n = body.locals.locals.len();
    let mut local_strs = vec![None; n];
    for block in body.body() {
        for stmt in &block.statements {
            let Ok(StmtKind::Assign(place, rvalue)) = stmt.stmt_kind_ref() else {
                continue;
            };
            let PlaceKind::Local(dest) = &place.kind else {
                continue;
            };
            let dest = *dest as usize;
            if dest >= n {
                continue;
            }
            if let Rvalue::Use(Operand::Const(expr), _) = rvalue {
                local_strs[dest] = llbc
                    .const_expr_literal(expr)
                    .and_then(|lit| lit.get("Str")?.as_str().map(str::to_string));
            }
        }
    }
    for block in body.body() {
        for stmt in &block.statements {
            let Ok(StmtKind::Assign(_, Rvalue::Aggregate(_, operands))) = stmt.stmt_kind_ref()
            else {
                continue;
            };
            let Some(impl_key) = operands
                .first()
                .and_then(|op| operand_str_literal(llbc, op, &local_strs))
            else {
                continue;
            };
            let Some(trait_leaf) = operands
                .get(1)
                .and_then(|op| operand_str_literal(llbc, op, &local_strs))
            else {
                continue;
            };
            return Some((impl_key, trait_leaf));
        }
    }
    None
}

fn operand_str_literal(llbc: &Llbc, op: &Operand, local_strs: &[Option<String>]) -> Option<String> {
    match op {
        Operand::Const(expr) => llbc
            .const_expr_literal(expr)
            .and_then(|lit| lit.get("Str")?.as_str().map(str::to_string)),
        Operand::Copy(place) | Operand::Move(place) => match &place.kind {
            PlaceKind::Local(i) => local_strs.get(*i as usize).cloned().flatten(),
            _ => None,
        },
    }
}

pub(in crate::front::mir) fn dyn_unsize_src_trait_names(
    src: &Place,
    dest_ty: &TyRef,
    llbc: &Llbc,
) -> (String, String) {
    let pointee = ref_pointee_ty(&src.ty, llbc).unwrap_or_else(|| clone_tyref(&src.ty));
    let src_name = tyref_node(&pointee, llbc)
        .and_then(|node| json_ty_adt_def_id(llbc, node))
        .and_then(|id| llbc.type_by_id(id))
        .map(|td| td.item_meta.name_path())
        .unwrap_or_else(|| "?".to_string());
    let trait_name = tyref_dyn_trait_decl_id(dest_ty, llbc)
        .and_then(|id| llbc.trait_by_id(id))
        .map(|td| {
            let path = td.item_meta.name_path_str();
            path.rsplit("::").next().unwrap_or(path).to_string()
        })
        .unwrap_or_else(|| "Trait".to_string());
    (src_name, trait_name)
}

/// `index` / `index_mut` whose dest is a body-local `&mut [u8]` subslice
/// (`rlist.py` `ll_listsetslice`).
fn mut_u8_index_dest_call(call: &CallPayload, llbc: &Llbc) -> bool {
    let CallFunc::Regular(reg) = &call.func else {
        return false;
    };
    let Some(path) = regular_call_name_path(reg, llbc) else {
        return false;
    };
    is_std_index_impl_name(path.as_str())
}

/// `slice::from_raw_parts_mut(p, n)` whose dest is a body-local `&mut [u8]`.
/// `lower_pair_call` already emits `(ptr, len)` without stamping CCHARP.
fn mut_u8_from_raw_parts_mut_dest_call(call: &CallPayload, llbc: &Llbc) -> bool {
    let CallFunc::Regular(reg) = &call.func else {
        return false;
    };
    let Some(path) = regular_call_name_path(reg, llbc) else {
        return false;
    };
    matches!(
        path.as_str(),
        "core::slice::raw::from_raw_parts_mut" | "std::slice::from_raw_parts_mut"
    )
}

/// `slice::from_mut(&mut byte)` whose dest is a body-local `&mut [u8]`.
/// `lower_window_dest_call` fills `(ptr, 1)` for FunDecl `from_mut`.
fn mut_u8_from_mut_dest_call(call: &CallPayload, llbc: &Llbc) -> bool {
    let CallFunc::Regular(reg) = &call.func else {
        return false;
    };
    let Some(path) = regular_call_name_path(reg, llbc) else {
        return false;
    };
    is_slice_from_ref_name(&path) && path.rsplit("::").next() == Some("from_mut")
}

/// Producer that populates the `{ptr, len}` pair for a marked `&mut [u8]` dest.
fn mut_u8_pair_dest_call(call: &CallPayload, llbc: &Llbc) -> bool {
    mut_u8_index_dest_call(call, llbc)
        || mut_u8_from_raw_parts_mut_dest_call(call, llbc)
        || mut_u8_from_mut_dest_call(call, llbc)
}

/// FunDecl `name_path` of a `&mut [u8]` receiver whose length is the
/// window's second word (`rlist.py` `ll_length` / `ll_listsetslice`).
/// Template `core::slice::<Impl>::len`; FUN_DECL_IDENT
/// `core::slice::[v0]::len`. `w_bytearray_data_mut` dests that never
/// hit these stay one-word lists so
/// `rgc.nonmoving_raw_ptr_for_resizable_list` keeps the header.
pub(in crate::front::mir) fn is_mut_u8_window_recv_name(path: &str) -> bool {
    core_slice_inherent_leaf(path).is_some_and(|leaf| {
        matches!(
            leaf,
            "len" | "is_empty" | "as_ptr" | "as_mut_ptr" | "get" | "get_mut" | "copy_from_slice"
        )
    })
}

/// Body-local `&mut [u8]` used as the dest of `index` / `index_mut` /
/// `copy_from_slice` (`rlist.py` `ll_listsetslice`), or of a producer
/// [`mut_u8_pair_dest_call`] fills as `{ptr, len}`, or as the receiver of
/// [`is_mut_u8_window_recv_name`] (`WritableBuffer::acquire` `data.len()`).
/// Other `&mut [u8]` locals (`Vec::reverse`, `w_bytearray_data_mut` return)
/// stay one word so residual `slice::reverse` keeps the HEAD ABI.
fn mut_u8_listsetslice_locals(body: &Unstructured, llbc: &Llbc) -> Vec<bool> {
    let n = body.locals.locals.len();
    let mut mark = vec![false; n];
    let is_mut_u8 = |index: usize| {
        body.locals
            .locals
            .get(index)
            .is_some_and(|loc| tyref_is_mut_u8_slice(&loc.ty, llbc))
    };
    for bb in body.body() {
        let Ok(TermKind::Call { call, .. }) = bb.term_ref(llbc) else {
            continue;
        };
        let CallFunc::Regular(reg) = &call.func else {
            continue;
        };
        let Some(path) = regular_call_name_path(reg, llbc) else {
            continue;
        };
        let pair_producer = mut_u8_pair_dest_call(call, llbc);
        let window_recv = is_mut_u8_window_recv_name(path.as_str());
        if !pair_producer && !window_recv {
            continue;
        }
        if let Some(recv) = operand_deref_or_local(call.args.first())
            && recv < n
            && is_mut_u8(recv)
            && (pair_producer || window_recv)
        {
            mark[recv] = true;
        }
        if pair_producer && let PlaceKind::Local(dest) = call.dest.kind {
            let dest = dest as usize;
            if dest < n && is_mut_u8(dest) {
                mark[dest] = true;
            }
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for bb in body.body() {
            for stmt in &bb.statements {
                let Ok(StmtKind::Assign(place, rvalue)) = stmt.stmt_kind_ref() else {
                    continue;
                };
                let PlaceKind::Local(dest) = place.kind else {
                    continue;
                };
                let dest = dest as usize;
                if dest >= n || !is_mut_u8(dest) {
                    continue;
                }
                let Rvalue::Use(Operand::Copy(src) | Operand::Move(src), _) = rvalue else {
                    continue;
                };
                let from = match &src.kind {
                    PlaceKind::Local(local) => Some(*local as usize),
                    PlaceKind::Projection(inner, ProjectionElem::Atom(atom)) if atom == "Deref" => {
                        match inner.kind {
                            PlaceKind::Local(local) => Some(local as usize),
                            _ => None,
                        }
                    }
                    PlaceKind::Projection(_, _) => {
                        // `data = tuple.0` of `fileio_writebuf`'s
                        // `(&mut [u8], …)` (`rlist.py` `ll_listsetslice`
                        // dest is the extracted window, not the tuple).
                        if !mark[dest] {
                            mark[dest] = true;
                            changed = true;
                        }
                        continue;
                    }
                    _ => continue,
                };
                let Some(from) = from else {
                    continue;
                };
                if from >= n || !is_mut_u8(from) {
                    continue;
                }
                if mark[from] != mark[dest] {
                    mark[from] = true;
                    mark[dest] = true;
                    changed = true;
                }
            }
        }
    }
    mark
}

/// MIR local behind a plain local or a `*local` reborrow (`PlaceKind::Local`
/// / `Projection(Local, Deref)`). Field projections stay out: the tuple
/// is not the `&mut [u8]` window.
pub(in crate::front::mir) fn operand_deref_or_local(op: Option<&Operand>) -> Option<usize> {
    match op? {
        Operand::Copy(p) | Operand::Move(p) => {
            let mut place = p;
            for _ in 0..8 {
                match &place.kind {
                    PlaceKind::Local(i) => return Some(*i as usize),
                    PlaceKind::Projection(inner, ProjectionElem::Atom(atom)) if atom == "Deref" => {
                        place = inner;
                    }
                    _ => return None,
                }
            }
            None
        }
        Operand::Const(_) => None,
    }
}

/// Body locals that hold the two-word `{data, vtable}` of a fat dyn
/// value (`rtuple.py` `TupleRepr`; `rclass.py` `ClassRepr.getvtable`).
/// Formals, the return local, and Call dests of a registered fat-dyn
/// trait, plus a registered `Unsize` dest, a field copy of a pair-ABI
/// slot (and copies of those) take the pair ABI. That requirement
/// propagates both ways through preserving copies, reborrows, and
/// `VTableUpcast`s. A field copy outside such a pair chain stays one word
/// (`dyn_trait_field_vtable_slot_reads_the_metadata_word`). An
/// unregistered Unsize or unregistered fat-dyn formal stays one word.
fn dyn_fat_pair_locals(body: &Unstructured, llbc: &Llbc) -> Vec<bool> {
    let n = body.locals.locals.len();
    let arg_count = body.locals.arg_count as usize;
    let mut pair = vec![false; n];
    for (index, local) in body.locals.locals.iter().enumerate() {
        if index <= arg_count && tyref_fat_dyn_takes_pair_abi(&local.ty, llbc) {
            pair[index] = true;
        }
    }
    for bb in body.body() {
        for stmt in &bb.statements {
            let Ok(StmtKind::Assign(place, rvalue)) = stmt.stmt_kind_ref() else {
                continue;
            };
            let PlaceKind::Local(dest) = place.kind else {
                continue;
            };
            let dest = dest as usize;
            if dest >= n || !tyref_is_fat_dyn(&place.ty, llbc) {
                continue;
            }
            if rvalue_unsize_vtable_resolves(rvalue, &place.ty, llbc) {
                pair[dest] = true;
            }
            if tyref_fat_dyn_takes_pair_abi(&place.ty, llbc)
                && rvalue_reads_fat_dyn_pair_field(rvalue, llbc)
            {
                pair[dest] = true;
            }
        }
        if let Ok(TermKind::Call { call, .. }) = bb.term_ref(llbc)
            && let PlaceKind::Local(dest) = call.dest.kind
        {
            let dest = dest as usize;
            if dest < n && tyref_fat_dyn_takes_pair_abi(&call.dest.ty, llbc) {
                pair[dest] = true;
            }
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for bb in body.body() {
            for stmt in &bb.statements {
                let Ok(StmtKind::Assign(place, rvalue)) = stmt.stmt_kind_ref() else {
                    continue;
                };
                let PlaceKind::Local(dest) = place.kind else {
                    continue;
                };
                let dest = dest as usize;
                if dest >= n || !tyref_is_fat_dyn(&place.ty, llbc) {
                    continue;
                }
                // Pair ABI is a requirement as well as a value property.
                // Propagate it backward through fat-dyn-preserving copies,
                // reborrows and VTableUpcasts, stopping at a field origin.
                if pair[dest] {
                    if let Some(src) = rvalue_dyn_fat_src_local(rvalue)
                        && src < n
                        && !pair[src]
                        && tyref_is_fat_dyn(&body.locals.locals[src].ty, llbc)
                    {
                        pair[src] = true;
                        changed = true;
                    }
                    continue;
                }
                if rvalue_copies_dyn_fat_pair(rvalue, &pair) {
                    pair[dest] = true;
                    changed = true;
                }
            }
        }
    }
    pair
}

fn rvalue_unsize_vtable_resolves(rvalue: &Rvalue, dest_ty: &TyRef, llbc: &Llbc) -> bool {
    match rvalue_thin_unsize_src(rvalue, llbc) {
        Some(src) => dyn_unsize_vtable_const_path(src, dest_ty, llbc).is_some(),
        None => false,
    }
}

fn rvalue_thin_unsize_src<'a>(rvalue: &'a Rvalue, llbc: &Llbc) -> Option<&'a Place> {
    match rvalue {
        Rvalue::UnaryOp(cast, Operand::Copy(src) | Operand::Move(src))
        | Rvalue::Cast(cast, Operand::Copy(src) | Operand::Move(src), _)
            if cast_kind_is_unsize(cast) =>
        {
            (!tyref_is_fat_dyn(&src.ty, llbc)).then_some(src)
        }
        _ => None,
    }
}

/// Source type and trait of an unregistered thin `Unsize` that defined
/// `place` (or a copy of that dest). Field copies of a dyn-fat slot are
/// not Unsize dests.
pub(in crate::front::mir) fn unregistered_dyn_unsize_names(
    body: &Unstructured,
    llbc: &Llbc,
    place: &Place,
) -> Option<(String, String)> {
    let local = match &place.kind {
        PlaceKind::Local(local) => *local as usize,
        PlaceKind::Projection(inner, ProjectionElem::Atom(atom)) if atom == "Deref" => {
            let PlaceKind::Local(local) = inner.kind else {
                return None;
            };
            local as usize
        }
        _ => return None,
    };
    unregistered_dyn_unsize_local_names(body, llbc)
        .get(local)
        .cloned()
        .flatten()
}

fn unregistered_dyn_unsize_local_names(
    body: &Unstructured,
    llbc: &Llbc,
) -> Vec<Option<(String, String)>> {
    let n = body.locals.locals.len();
    let mut names = vec![None; n];
    for bb in body.body() {
        for stmt in &bb.statements {
            let Ok(StmtKind::Assign(place, rvalue)) = stmt.stmt_kind_ref() else {
                continue;
            };
            let PlaceKind::Local(dest) = place.kind else {
                continue;
            };
            let dest = dest as usize;
            if dest >= n || !tyref_is_fat_dyn(&place.ty, llbc) {
                continue;
            }
            let Some(src) = rvalue_thin_unsize_src(rvalue, llbc) else {
                continue;
            };
            if dyn_unsize_vtable_const_path(src, &place.ty, llbc).is_none() {
                names[dest] = Some(dyn_unsize_src_trait_names(src, &place.ty, llbc));
            }
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for bb in body.body() {
            for stmt in &bb.statements {
                let Ok(StmtKind::Assign(place, rvalue)) = stmt.stmt_kind_ref() else {
                    continue;
                };
                let PlaceKind::Local(dest) = place.kind else {
                    continue;
                };
                let dest = dest as usize;
                if dest >= n || names[dest].is_some() || !tyref_is_fat_dyn(&place.ty, llbc) {
                    continue;
                }
                let Some(src_local) = rvalue_dyn_fat_src_local(rvalue) else {
                    continue;
                };
                if let Some(src_names) = names.get(src_local).cloned().flatten() {
                    names[dest] = Some(src_names);
                    changed = true;
                }
            }
        }
    }
    names
}

fn rvalue_dyn_fat_src_local(rvalue: &Rvalue) -> Option<usize> {
    match rvalue {
        Rvalue::UnaryOp(_, op) | Rvalue::Cast(_, op, _) | Rvalue::Use(op, _) => match op {
            Operand::Copy(place) | Operand::Move(place) => place_dyn_fat_src_local(place),
            Operand::Const(_) => None,
        },
        Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. } => place_dyn_fat_src_local(place),
        _ => None,
    }
}

fn place_dyn_fat_src_local(place: &Place) -> Option<usize> {
    match &place.kind {
        PlaceKind::Local(local) => Some(*local as usize),
        PlaceKind::Projection(inner, ProjectionElem::Atom(atom)) if atom == "Deref" => {
            match inner.kind {
                PlaceKind::Local(local) => Some(local as usize),
                _ => None,
            }
        }
        _ => None,
    }
}

fn place_is_fat_dyn_pair_field(place: &Place, llbc: &Llbc) -> bool {
    match &place.kind {
        PlaceKind::Projection(_, ProjectionElem::Tagged(v)) if v.get("Field").is_some() => {
            tyref_fat_dyn_takes_pair_abi(&place.ty, llbc)
        }
        // `&*slot` / `&raw const *slot` of a fat field is the same two
        // words as a copy of `slot` (`rtuple.py` `TupleRepr`). `&slot`
        // itself is `&&dyn Trait` and stays one word: the dest type
        // check in `dyn_fat_pair_locals` refuses it.
        PlaceKind::Projection(inner, ProjectionElem::Atom(atom)) if atom == "Deref" => {
            place_is_fat_dyn_pair_field(inner, llbc)
        }
        _ => false,
    }
}

fn rvalue_reads_fat_dyn_pair_field(rvalue: &Rvalue, llbc: &Llbc) -> bool {
    match rvalue {
        Rvalue::UnaryOp(_, op) | Rvalue::Cast(_, op, _) | Rvalue::Use(op, _) => match op {
            Operand::Copy(place) | Operand::Move(place) => place_is_fat_dyn_pair_field(place, llbc),
            Operand::Const(_) => false,
        },
        Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. } => {
            place_is_fat_dyn_pair_field(place, llbc)
        }
        _ => false,
    }
}

fn rvalue_copies_dyn_fat_pair(rvalue: &Rvalue, pair: &[bool]) -> bool {
    match rvalue {
        // `RawPtr` / `VTableUpcast` of an already-fat pair is the same
        // two words (`rtuple.py` `TupleRepr`).
        Rvalue::UnaryOp(_, op) | Rvalue::Cast(_, op, _) | Rvalue::Use(op, _) => {
            operand_is_dyn_fat_pair_local(op, pair)
        }
        Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. } => {
            place_is_dyn_fat_pair_local(place, pair)
        }
        _ => false,
    }
}

fn operand_is_dyn_fat_pair_local(op: &Operand, pair: &[bool]) -> bool {
    match op {
        Operand::Copy(place) | Operand::Move(place) => place_is_dyn_fat_pair_local(place, pair),
        Operand::Const(_) => false,
    }
}

fn place_is_dyn_fat_pair_local(place: &Place, pair: &[bool]) -> bool {
    match &place.kind {
        PlaceKind::Local(local) => pair.get(*local as usize).copied().unwrap_or(false),
        PlaceKind::Projection(inner, ProjectionElem::Atom(atom)) if atom == "Deref" => {
            matches!(
                inner.kind,
                PlaceKind::Local(local) if pair.get(local as usize).copied().unwrap_or(false)
            )
        }
        _ => false,
    }
}

/// Locals that hold the `{ptr, len}` view of a byte-item `Vec` buffer:
/// dest of `deref` / `as_slice` / `as_mut_slice` on a rust-vec header
/// whose item is `u8` (`Vec<u8>`), when that dest is a fat slice and is
/// not reverse-only. A payload-enum item (`Vec<SlotValue>`) stays the
/// one-word residual dest. Copy / reborrow aliases of those dests are
/// included. Return local 0 and parameters keep the declared one-word
/// ABI.
pub(in crate::front::mir) fn raw_vec_pair_view_locals(
    body: &Unstructured,
    llbc: &Llbc,
) -> Vec<bool> {
    let n = body.locals.locals.len();
    let mut view = vec![false; n];
    for bb in body.body() {
        let Ok(TermKind::Call { call, .. }) = bb.term(llbc) else {
            continue;
        };
        let PlaceKind::Local(dest) = call.dest.kind else {
            continue;
        };
        let dest = dest as usize;
        if dest == 0 || dest >= n {
            continue;
        }
        let CallFunc::Regular(reg) = &call.func else {
            continue;
        };
        let Some(first_ty) = call.args.first().and_then(operand_tyref) else {
            continue;
        };
        if !tyref_is_rust_vec_header(first_ty, llbc) {
            continue;
        }
        // The producing call's Vec item is the one source. `u8` has no
        // one-word helper kind (`vec_item_kind_for_spelling`); a payload
        // enum also has none, and must not steal this pair view.
        if !tyref_rust_vec_item_is_u8(first_ty, llbc) {
            continue;
        }
        if !(is_rust_vec_slice_view_call(reg, llbc) || is_deref_call(reg, llbc)) {
            continue;
        }
        if !tyref_is_fat_slice(&call.dest.ty, llbc) {
            continue;
        }
        if rust_vec_deref_feeds_only_reverse(body, llbc, dest) {
            continue;
        }
        view[dest] = true;
    }
    let mut changed = true;
    while changed {
        changed = false;
        for bb in body.body() {
            for stmt in &bb.statements {
                let Ok(StmtKind::Assign(place, rvalue)) = stmt.stmt_kind_ref() else {
                    continue;
                };
                let Some(dest) = place_base_local(place) else {
                    continue;
                };
                if dest == 0 || dest >= n || view[dest] {
                    continue;
                }
                if assign_copy_source(rvalue)
                    .is_some_and(|src| view.get(src).copied().unwrap_or(false))
                {
                    view[dest] = true;
                    changed = true;
                }
            }
        }
    }
    // A dest passed whole to a residual whose `&[u8]` / `&mut [u8]` is
    // one-word (`copy_raw_to_string`, `from_bytes_le`) keeps the helper
    // ABI. Pair-slice methods (`contains`, `len`, `get`) keep the origin
    // view (`rstr.py` `ll_slice_contains_c`).
    let marked: Vec<usize> = view
        .iter()
        .enumerate()
        .filter_map(|(i, marked)| marked.then_some(i))
        .collect();
    for origin in marked {
        if !view[origin] {
            continue;
        }
        if raw_vec_pair_view_used_as_whole_arg(body, llbc, origin) {
            let mut watched = bit_set::BitSet::new();
            watched.insert(origin);
            let mut grew = true;
            while grew {
                grew = false;
                for bb in body.body() {
                    for stmt in &bb.statements {
                        let Ok(StmtKind::Assign(place, rvalue)) = stmt.stmt_kind_ref() else {
                            continue;
                        };
                        let Some(dest) = place_base_local(place) else {
                            continue;
                        };
                        if dest == 0 || dest >= n || watched.contains(dest) {
                            continue;
                        }
                        if assign_copy_source(rvalue).is_some_and(|src| watched.contains(src)) {
                            watched.insert(dest);
                            grew = true;
                        }
                    }
                }
            }
            for i in watched.iter() {
                if i < n {
                    view[i] = false;
                }
            }
        }
    }
    view
}

/// Integer kind of a pair length/metadata Input word.
///
/// Ordinary slice/str/Vec lengths are Unsigned (`usize`). Fat-dyn
/// metadata is Signed (`two_word_fat_struct` / `dyn_fat_field_annotation`;
/// `ConstVtable`; `rclass.py` `ClassRepr.getvtable`).
pub(in crate::front::mir) fn pair_len_input_value_type(ty: &TyRef, llbc: &Llbc) -> ValueType {
    if tyref_is_fat_dyn(ty, llbc) {
        fat_part_value_type(crate::model::VecFieldPart::FatMeta, None)
    } else {
        ValueType::Unsigned
    }
}

/// Out-slot store helper for a pair return. Fat-dyn metadata uses
/// `ll_dyn_meta_slot_store` (`two_word_fat_struct` item 1); slice/str/Vec
/// lengths use `ll_slice_len_slot_store`.
pub(in crate::front::mir) fn pair_out_slot_store_path(ty: &TyRef, llbc: &Llbc) -> &'static str {
    if tyref_is_fat_dyn(ty, llbc) {
        majit_ir::rvec::DYN_META_SLOT_STORE
    } else {
        majit_ir::rvec::SLICE_LEN_SLOT_STORE
    }
}

/// Out-slot take helper for a pair return. Fat-dyn metadata uses
/// `ll_dyn_meta_slot_take`; slice/str/Vec lengths use `ll_slice_len_slot_take`.
pub(in crate::front::mir) fn pair_out_slot_take_path(ty: &TyRef, llbc: &Llbc) -> &'static str {
    if tyref_is_fat_dyn(ty, llbc) {
        majit_ir::rvec::DYN_META_SLOT_TAKE
    } else {
        majit_ir::rvec::SLICE_LEN_SLOT_TAKE
    }
}

pub(in crate::front::mir) fn pair_len_shadows_of(
    name: &str,
    locals: &majit_charon_reader::ullbc::Locals,
    llbc: &Llbc,
    view_locals: &[bool],
    str_view_locals: &[bool],
    list_view_locals: &[bool],
    dyn_fat_pair_locals: &[bool],
    raw_vec_views: &[bool],
    block_u8: &[bool],
    mut_u8_window: &[bool],
    spec: crate::ErrorCarrierSpec<'_>,
) -> Vec<Option<usize>> {
    let n_locals = locals.locals.len();
    let arg_count = locals.arg_count as usize;
    let mut next = n_locals;
    let mut shadows: Vec<Option<usize>> = locals
        .locals
        .iter()
        .enumerate()
        .map(|(index, local)| {
            // A shared `&[u8]` / `*const [u8]` / `Option<&[u8]>` is the
            // two-word window `{data, len}`, independent of
            // `PAIR_SLICE_ITEM_KINDS` (`u8` is not a word item). A W1 STR
            // view (`space.bytes_w`) stays one `Ptr(STR)` word. A W2 list
            // view of a `Vec<u8>` / `Box<[u8]>` owner stays the list.
            if tyref_is_u8_window(&local.ty, llbc) {
                // A BytesBlock / STR view stays one `Ptr(STR)` word
                // (`rstr.py` `STR`). A W2 list view of a `Vec<u8>` owner
                // stays the list. `block_u8` marks the STR `as_bytes` /
                // `BytesBlock.chars` arm that is also typed `&[u8]`.
                if str_view_locals.get(index).copied().unwrap_or(false)
                    || list_view_locals.get(index).copied().unwrap_or(false)
                    || block_u8.get(index).copied().unwrap_or(false)
                {
                    return None;
                }
                next += 1;
                return Some(next - 1);
            }
            // A `&&[u8]` parameter is the window it refers to. Body locals
            // of that type take a slot in `assign_u8_window_ref_shadows`.
            if (1..=arg_count).contains(&index)
                && tyref_is_shared_ref_to_u8_window(&local.ty, llbc)
                && !str_view_locals.get(index).copied().unwrap_or(false)
                && !list_view_locals.get(index).copied().unwrap_or(false)
            {
                next += 1;
                return Some(next - 1);
            }
            // Body-local `&mut [u8]` used as `index` / `index_mut` /
            // `copy_from_slice` dest, or as a `len` / `as_ptr` / `get`
            // receiver, is the `{ptr, len}` view `rlist.py`
            // `ll_listsetslice` copies into. Parameters and other body
            // locals (`w_bytearray_data_mut` return) keep the one-word ABI.
            // A reverse-only `deref_mut` dest is marked `list_view` and
            // stays the list (`rlist.py` `ll_reverse`).
            if index > arg_count
                && tyref_is_mut_u8_slice(&local.ty, llbc)
                && mut_u8_window.get(index).copied().unwrap_or(false)
            {
                if str_view_locals.get(index).copied().unwrap_or(false)
                    || list_view_locals.get(index).copied().unwrap_or(false)
                    || block_u8.get(index).copied().unwrap_or(false)
                {
                    return None;
                }
                next += 1;
                return Some(next - 1);
            }
            // `&[[u8; N]]` / `&mut [[u8; N]]` / `*const [[u8; N]]`: the
            // `{ptr, len}` view `ll_fixed_items` / `ll_fixed_length`
            // carry, including parameters and the return local. Body
            // dests of `as_chunks` already took a slot; a residual host
            // formal is the rustc fat pointer (two words). Iterators of
            // that view take a slot only when a producer whose receiver
            // already has one defines them
            // (`assign_u8_window_iter_dest_shadows`).
            if tyref_u8_array_slice_n(&local.ty, llbc).is_some() {
                next += 1;
                return Some(next - 1);
            }
            // A fat `&dyn Trait` / `*const dyn Trait` formal, return,
            // `Unsize` dest, or field copy of a registered trait is
            // `{data, vtable}` (`rtuple.py` `TupleRepr`;
            // `rclass.py` `ClassRepr.getvtable`). An unregistered trait
            // stays one word.
            if tyref_fat_dyn_takes_pair_abi(&local.ty, llbc)
                && (index <= arg_count || dyn_fat_pair_locals.get(index).copied().unwrap_or(false))
            {
                next += 1;
                return Some(next - 1);
            }
            // A W1 STR view (`&str` / `Ptr(STR)` / rstr `STR`) is one
            // word. It never joins a `&[u8]` window at a merge.
            if str_view_locals.get(index).copied().unwrap_or(false)
                || tyref_strips_to_str(&local.ty, llbc)
                || tyref_is_w1_str(&local.ty, llbc)
            {
                return None;
            }
            // Leftover F1 `&[T]` is `{data, len}` from the declared type
            // (`rmodel.py` `Repr`; `callparse.py` `getrinputs` /
            // `getrresult`): parameters, return local 0, and body locals.
            // `Option<&[T]>` is the same two-word niche. `Result<&[T], E>`
            // stays tagged; only local 0 needs the return length slot
            // (`exceptiontransform.py` `gen_exc_check`).
            if tyref_is_leftover_f1_slice_value(&local.ty, llbc)
                || tyref_option_payload_is_leftover_f1(&local.ty, llbc)
                || (index == 0 && tyref_result_ok_is_leftover_f1(&local.ty, llbc, spec))
                || (index > arg_count && tyref_is_leftover_f1_fat_box(&local.ty, llbc))
            {
                next += 1;
                return Some(next - 1);
            }
            let kind = if index <= arg_count {
                tyref_pair_slice_item_kind(&local.ty, llbc)
            } else {
                tyref_pair_field_kind(&local.ty, llbc)
                    .or_else(|| tyref_pair_slice_item_kind(&local.ty, llbc))
                    .or_else(|| tyref_ref_to_pair_slice_item_kind(&local.ty, llbc))
            }
            .or_else(|| tyref_pair_slice_iter_item_kind(&local.ty, llbc))
            .or_else(|| tyref_option_pair_slice_item_kind(&local.ty, llbc))
            .or_else(|| {
                if index == 0 || index > arg_count {
                    tyref_result_pair_slice_item_kind(&local.ty, llbc, spec)
                } else {
                    None
                }
            })
            // `Enumerate<IterMut<T>>` of a Repeat object array is the
            // slice iterator (`ListIteratorRepr`): the length slot holds
            // the item pointer. A parameter and a `&mut Enumerate` borrow
            // stay one word. Do not teach `tyref_pair_slice_iter_item_kind`
            // this adapter — that kind also selects the parameter ABI.
            .or_else(|| {
                (index > arg_count
                    && view_locals.get(index).copied().unwrap_or(false)
                    && tyref_is_object_enumerate_value(&local.ty, llbc))
                .then_some(majit_ir::rvec::VecItemKind::Ref)
            })?;
            // Parameters keep the one-word helper ABI. Body locals of an
            // object-pointer `&mut [T]` / `IterMut<T>` are the `{ptr, len}`
            // view when they alias a `Vec` buffer (`pair_of_vec`) or a
            // `Repeat` `[T; N]` (`FixedSizeListRepr` / `ll_fixed_items`).
            if tyref_is_object_pointer_mut_slice_or_iter(&local.ty, llbc)
                && (index <= arg_count || !view_locals.get(index).copied().unwrap_or(false))
            {
                return None;
            }
            if tyref_slice_elem_is_u8(&local.ty, llbc)
                && block_u8.get(index).copied().unwrap_or(false)
            {
                return None;
            }
            PAIR_SLICE_ITEM_KINDS.contains(&kind).then(|| {
                next += 1;
                next - 1
            })
        })
        .collect();
    // Residual ABI is `(ptr, len)` (`build_*_from_refs_jit_abi` / `cpa2`).
    // Callers expand the length-prefixed object GcArray to that pair;
    // `FUNC.ARGS` has to name the same two ints or `getcalldescr` panics.
    if path_is_build_refs_pair_abi(name) {
        for (index, local) in locals.locals.iter().enumerate() {
            if index == 0 || index > arg_count || shadows[index].is_some() {
                continue;
            }
            if tyref_is_object_pointer_slice(&local.ty, llbc) {
                shadows[index] = Some(next);
                next += 1;
            }
        }
    }
    // Origin dests of a byte-item Vec slice view (`Vec<u8>::deref` → `&[u8]`).
    // Return local 0 and parameters keep the declared one-word ABI
    // (`pygraph_initial_block` has no body, so it cannot mint a
    // `ret_len_slot`).
    for (index, _) in locals.locals.iter().enumerate() {
        if shadows[index].is_some() {
            continue;
        }
        if index <= arg_count {
            continue;
        }
        if !raw_vec_views.get(index).copied().unwrap_or(false) {
            continue;
        }
        // Origin already required a fat-slice dest type on the producing
        // call. The local's stored ty can be a Deduplicated node the Slice
        // recognizer misses; the origin mark is the one source.
        shadows[index] = Some(next);
        next += 1;
    }
    shadows
}

/// Extra SSA slot for a pair window's GC owner (`objectmodel.keepalive_until_here`).
/// Same locals as `pair_len_shadows_of` that actually have a GC owner: a
/// one-word STR/list view is the header itself (`ll_stritem_nonneg`) and
/// needs no owner. Leftover F1 `{data, len}` is Address data
/// (`two_word_fat_struct`), not a GC window, so it has a length shadow
/// and no owner slot — `StorageDead` extra_live of a GC owner must not
/// keep an unassigned leftover-F1 local live (`sre_scanner_step` `code`).
pub(in crate::front::mir) fn pair_owner_shadows_of(
    locals: &majit_charon_reader::ullbc::Locals,
    llbc: &Llbc,
    len_shadow: &[Option<usize>],
    spec: crate::ErrorCarrierSpec<'_>,
    start_slot: usize,
) -> Vec<Option<usize>> {
    let mut next = start_slot;
    len_shadow
        .iter()
        .enumerate()
        .map(|(index, len)| {
            if len.is_none() {
                return None;
            }
            let Some(local) = locals.locals.get(index) else {
                return None;
            };
            if tyref_is_leftover_f1_slice_value(&local.ty, llbc)
                || tyref_option_payload_is_leftover_f1(&local.ty, llbc)
                || tyref_result_ok_is_leftover_f1(&local.ty, llbc, spec)
                || tyref_is_leftover_f1_fat_box(&local.ty, llbc)
            {
                return None;
            }
            next += 1;
            Some(next - 1)
        })
        .collect()
}

/// Extra SSA slot for a Repeat GC-array view's start index
/// (`ListIteratorRepr`). Same locals as [`pair_len_shadows_of`] that
/// are Repeat views.
pub(in crate::front::mir) fn pair_start_shadows_of(
    len_shadow: &[Option<usize>],
    repeat_view: &[bool],
    start_slot: usize,
) -> Vec<Option<usize>> {
    let mut next = start_slot;
    len_shadow
        .iter()
        .enumerate()
        .map(|(i, len)| {
            (len.is_some() && repeat_view.get(i).copied().unwrap_or(false)).then(|| {
                next += 1;
                next - 1
            })
        })
        .collect()
}

/// Local `s` of an rvalue `s` or `&*s`: both name the slice `s` borrows.
fn pair_slice_alias_source(rvalue: &Rvalue) -> Option<usize> {
    let place = match rvalue {
        Rvalue::Use(Operand::Copy(place) | Operand::Move(place), _) => place,
        Rvalue::Ref { place, .. } => match &place.kind {
            PlaceKind::Projection(inner, ProjectionElem::Atom(atom)) if atom == "Deref" => inner,
            _ => return None,
        },
        _ => return None,
    };
    match place.kind {
        PlaceKind::Local(local) => Some(local as usize),
        _ => None,
    }
}

/// Locals bound to a constant pair slice's length only
/// (`FixedSizeListRepr.prepare_const`). Copies and `&*s` reborrows keep the
/// classification. Every write has to be such a constant: a local that
/// another write gives a `{ptr, len}` pair is a pair.
pub(in crate::front::mir) fn length_only_locals(body: &Unstructured, llbc: &Llbc) -> Vec<bool> {
    let n = body.locals.locals.len();
    let is_pair_slice = |ty: &TyRef| {
        tyref_pair_slice_item_kind(ty, llbc)
            .is_some_and(|kind| PAIR_SLICE_ITEM_KINDS.contains(&kind))
    };
    let forward_blocks = forward_reachable_mask(llbc, body);
    let mut out = vec![false; n];
    let mut other_write = vec![false; n];
    // The caller writes the formals.
    for formal in other_write
        .iter_mut()
        .skip(1)
        .take(body.locals.arg_count as usize)
    {
        *formal = true;
    }
    let mut aliases: Vec<(usize, usize)> = Vec::new();
    for (bb_idx, bb) in body.body().iter().enumerate() {
        if !forward_blocks.get(bb_idx).copied().unwrap_or(false) {
            continue;
        }
        for stmt in &bb.statements {
            let Ok(StmtKind::Assign(place, rvalue)) = stmt.stmt_kind_ref() else {
                continue;
            };
            let PlaceKind::Local(dest) = place.kind else {
                continue;
            };
            let dest = dest as usize;
            if dest >= n {
                continue;
            }
            if !is_pair_slice(&place.ty) {
                other_write[dest] = true;
            } else if matches!(rvalue, Rvalue::Use(Operand::Const(_), _)) {
                out[dest] = true;
            } else if let Some(src) = pair_slice_alias_source(rvalue).filter(|&src| src < n) {
                out[dest] = true;
                aliases.push((dest, src));
            } else {
                other_write[dest] = true;
            }
        }
        if let Ok(TermKind::Call { call, .. }) = bb.term_ref(llbc)
            && let PlaceKind::Local(dest) = call.dest.kind
            && let Some(slot) = other_write.get_mut(dest as usize)
        {
            *slot = true;
        }
    }
    for (slot, other) in out.iter_mut().zip(&other_write) {
        *slot &= !other;
    }
    loop {
        let mut changed = false;
        for &(dest, src) in &aliases {
            if out[dest] && !out[src] {
                out[dest] = false;
                changed = true;
            }
        }
        if !changed {
            return out;
        }
    }
}

/// The role of a MIR local in a `[T; N]` array the lowering keeps in a raw
/// item buffer, `lltype.malloc(Array(T), N, flavor='raw')`, because the
/// array is borrowed as a pair slice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::front::mir) enum RawArrayRole {
    /// The array itself; its Variable is the buffer's item pointer.
    Storage {
        kind: majit_ir::rvec::VecItemKind,
        len: u64,
    },
    /// `&a` or `&*b` of the storage local named here; its Variable is the
    /// same item pointer.
    Borrow(usize),
}

/// A place whose items a subscript reaches through a raw item pointer.
#[derive(Clone, Copy, Debug)]
pub(in crate::front::mir) enum ItemSeq {
    /// `*s`, the slice pair slice local `s` borrows.
    Pair(usize),
    /// Raw-buffer array storage local `a`, spelled `a` or `*b`.
    RawArray(usize),
}

/// The item kind and length of a `[T; N]` whose items are one word of an
/// enabled pair-slice kind.
pub(in crate::front::mir) fn tyref_raw_array_item_kind(
    ty: &TyRef,
    llbc: &Llbc,
) -> Option<(majit_ir::rvec::VecItemKind, u64)> {
    let (item, len) = tyref_raw_array_parts(ty, llbc)?;
    let spelling = charon_type_value_to_ast_string(item, llbc, 0);
    if gcref_item_spelling(&spelling) {
        return None;
    }
    let kind = pair_item_kind_of_node(item, llbc)?;
    PAIR_SLICE_ITEM_KINDS.contains(&kind).then_some((kind, len))
}

/// Array type of an `Unsize` source that becomes leftover F1 `&[T]` /
/// `Box<[T]>`: `[T; N]`, `&[T; N]`, or `Box<[T; N]>`.
fn leftover_f1_unsize_array_ty(ty: &TyRef, llbc: &Llbc) -> Option<TyRef> {
    let node = strip_ty_indirections(tyref_node(ty, llbc)?, llbc)?;
    if node.get("Array").is_some() {
        return Some(clone_tyref(ty));
    }
    let pointee = one_level_pointer_pointee(node, llbc)
        .or_else(|| type_node_box_pointee(node, llbc).map(std::borrow::Cow::Borrowed))?;
    let pointee = strip_ty_indirections(&pointee, llbc).unwrap_or(&pointee);
    if pointee.get("Array").is_some() {
        return Some(TyRef::Other(pointee.clone().into()));
    }
    let inner = type_node_box_pointee(pointee, llbc)?;
    let inner = strip_ty_indirections(inner, llbc).unwrap_or(inner);
    inner
        .get("Array")
        .is_some()
        .then(|| TyRef::Other(inner.clone().into()))
}

/// Structural `[T; N]` parts; N can still be a const parameter.
pub(in crate::front::mir) fn tyref_array_parts<'l>(
    ty: &'l TyRef,
    llbc: &'l Llbc,
) -> Option<&'l [serde_json::Value]> {
    let node = strip_ty_indirections(tyref_node(ty, llbc)?, llbc)?;
    node.get("Array")?
        .as_array()
        .filter(|array| array.len() >= 2)
        .map(Vec::as_slice)
}

pub(in crate::front::mir) fn tyref_raw_array_parts<'l>(
    ty: &'l TyRef,
    llbc: &'l Llbc,
) -> Option<(&'l serde_json::Value, u64)> {
    let array = tyref_array_parts(ty, llbc)?;
    let len = charon_array_len_to_string(&array[1], llbc)
        .parse::<u64>()
        .ok()?;
    Some((&array[0], len))
}

/// `[T; N]` whose item is an int/uint/float register. `history.py getkind`
/// has no kind for a `FixedSizeArray` value; the items are the registers.
/// Length may be a const-generic, so this does not parse `N`.
///
/// The item must be a Charon `Scalar` of a non-pointer-width integer or
/// float (`rffi.CFixedArray` of `u8` / `i32` / `f64`). `usize` / `isize`
/// / `i64` / `u64` are pointer-width: `vec![w_none(); N]` inlines to
/// `[usize; N]` of the OnceLock word, and unrolling that Array intern's
/// a classdef-less instance that `mergeinputargs` cannot join with List
/// (`binaryop.py` has `pairtype(SomeList, SomeList)` and `obj.noneify()`,
/// not List ∪ Instance). `rlist.py` `ll_alloc_and_set` is `__array_repeat`.
pub(in crate::front::mir) fn scalar_fixed_array_item(ty: &TyRef, llbc: &Llbc) -> Option<ValueType> {
    let item = tyref_array_item(ty, llbc)?;
    let node = tyref_node(&item, llbc)?;
    let node = strip_ty_indirections(node, llbc).unwrap_or(node);
    let scalar = node.as_object()?.get("Scalar")?;
    cfixedarray_scalar_value_type(scalar)
}

/// Whether the JSON `place` is `a` or `*b` for a raw-array storage local `a`
/// or a borrow `b` of one.
pub(in crate::front::mir) fn json_place_is_raw_array_items(
    place: &serde_json::Value,
    roles: &[Option<RawArrayRole>],
) -> bool {
    let Some(kind) = place.get("kind") else {
        return false;
    };
    let role = |local: &serde_json::Value| {
        local
            .as_u64()
            .and_then(|local| roles.get(local as usize).copied().flatten())
    };
    if let Some(local) = kind.get("Local") {
        return matches!(role(local), Some(RawArrayRole::Storage { .. }));
    }
    let Some([inner, elem]) = kind
        .get("Projection")
        .and_then(serde_json::Value::as_array)
        .map(Vec::as_slice)
    else {
        return false;
    };
    elem.as_str() == Some("Deref")
        && inner
            .get("kind")
            .and_then(|kind| kind.get("Local"))
            .is_some_and(|local| matches!(role(local), Some(RawArrayRole::Borrow(_))))
}

/// Whether `v` names a local of `wanted` anywhere but as the base of an item
/// subscript `a[i]` / `(*b)[i]` over a raw-buffer array, or in an assertion's
/// panic description.
pub(in crate::front::mir) fn mentions_local_outside_raw_array_items(
    v: &serde_json::Value,
    wanted: &bit_set::BitSet,
    roles: &[Option<RawArrayRole>],
) -> bool {
    match v {
        serde_json::Value::Object(map) => {
            if let Some([base, elem]) = map
                .get("kind")
                .and_then(|kind| kind.get("Projection"))
                .and_then(serde_json::Value::as_array)
                .map(Vec::as_slice)
                && let Some(index) = elem.get("Index")
                && json_place_is_raw_array_items(base, roles)
            {
                return mentions_local_outside_raw_array_items(index, wanted, roles);
            }
            if let Some(local) = map.get("Local").and_then(serde_json::Value::as_u64)
                && wanted.contains(local as usize)
            {
                return true;
            }
            // An assertion's `check_kind` only describes the panic message;
            // the lowering strips the assertion and never reads it.
            map.iter()
                .filter(|(key, _)| key.as_str() != "check_kind")
                .any(|(_, nested)| mentions_local_outside_raw_array_items(nested, wanted, roles))
        }
        serde_json::Value::Array(items) => items
            .iter()
            .any(|nested| mentions_local_outside_raw_array_items(nested, wanted, roles)),
        _ => false,
    }
}

/// Whether operand `op` reads any local in `wanted`, through any projection.
pub(in crate::front::mir) fn operand_mentions_any_local(
    op: &Operand,
    wanted: &bit_set::BitSet,
) -> bool {
    let (Operand::Copy(place) | Operand::Move(place)) = op else {
        return false;
    };
    let mut place = place;
    loop {
        match &place.kind {
            PlaceKind::Local(local) => return wanted.contains(*local as usize),
            PlaceKind::Projection(inner, elem) => {
                if let ProjectionElem::Tagged(tagged) = elem
                    && json_mentions_any_local(tagged, wanted)
                {
                    return true;
                }
                place = inner;
            }
            _ => return false,
        }
    }
}

/// Whether serialized MIR `v` names any local in `wanted`.
pub(in crate::front::mir) fn json_mentions_any_local(
    v: &serde_json::Value,
    wanted: &bit_set::BitSet,
) -> bool {
    match v {
        serde_json::Value::Object(map) => {
            map.get("Local")
                .and_then(serde_json::Value::as_u64)
                .is_some_and(|local| wanted.contains(local as usize))
                || map
                    .values()
                    .any(|nested| json_mentions_any_local(nested, wanted))
        }
        serde_json::Value::Array(items) => items
            .iter()
            .any(|nested| json_mentions_any_local(nested, wanted)),
        _ => false,
    }
}

/// Whether `op` is an `Unsize` cast payload.
pub(in crate::front::mir) fn cast_kind_is_unsize(op: &serde_json::Value) -> bool {
    op.get("Cast").and_then(|cast| cast.get("Unsize")).is_some() || op.get("Unsize").is_some()
}

/// TraitImpl id of dest-only Unsize metadata `VTable(TraitRef, ConstExpr)`.
/// Legacy 3-element `[src, dest, meta]` forms use the last element too.
pub(in crate::front::mir) fn unsize_cast_vtable_impl_id(
    cast: &serde_json::Value,
    llbc: &Llbc,
) -> Option<u64> {
    let payload = cast
        .get("Cast")
        .and_then(|inner| inner.get("Unsize"))
        .or_else(|| cast.get("Unsize"))?;
    let meta = payload.as_array()?.last()?;
    let vtable = meta.get("VTable")?.as_array()?;
    traitref_impl_id(vtable.first()?, llbc, 0)
}

/// The raw-buffer array roles of `body`'s locals.
///
/// A non-parameter `[T; N]` local of an enabled one-word item kind is kept in
/// a raw item buffer when it is borrowed as a pair slice and every other use
/// reaches its items: its only writes are array literals `[x, y]` /
/// `[x; N]` and item stores `a[i] = v`, its borrows `&a` / `&*b` feed only
/// further such borrows and `Unsize` casts into pair slices, and every other
/// mention is an item subscript.  An array read or moved as one value keeps
/// the positional aggregate lowering.
pub(in crate::front::mir) fn raw_array_roles(
    body: &Unstructured,
    llbc: &Llbc,
) -> Vec<Option<RawArrayRole>> {
    let n_locals = body.locals.locals.len();
    let arg_count = body.locals.arg_count as usize;
    let mut roles: Vec<Option<RawArrayRole>> = body
        .locals
        .locals
        .iter()
        .enumerate()
        .map(|(local, decl)| {
            if local <= arg_count {
                return None;
            }
            let (kind, len) = tyref_raw_array_item_kind(&decl.ty, llbc)?;
            Some(RawArrayRole::Storage { kind, len })
        })
        .collect();
    if roles.iter().all(Option::is_none) {
        return roles;
    }
    let forward_blocks = forward_reachable_mask(llbc, body);
    let assigns = || {
        body.body()
            .iter()
            .enumerate()
            .filter(|(bb_idx, _)| forward_blocks[*bb_idx])
            .flat_map(|(_, bb)| {
                bb.statements
                    .iter()
                    .filter_map(|stmt| match stmt.stmt_kind_ref() {
                        Ok(StmtKind::Assign(place, rvalue)) => match place.kind {
                            PlaceKind::Local(dest) => Some((dest as usize, place, rvalue)),
                            _ => None,
                        },
                        _ => None,
                    })
            })
    };
    let mut poisoned = bit_set::BitSet::with_capacity(n_locals);
    // Borrows, to a fixpoint over `&*b` chains and moves of a borrow.
    loop {
        let mut changed = false;
        for (dest, _, rvalue) in assigns() {
            let place = match &rvalue {
                Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. } => place,
                Rvalue::Use(Operand::Copy(src) | Operand::Move(src), _) => match src.kind {
                    PlaceKind::Local(b)
                        if matches!(roles[b as usize], Some(RawArrayRole::Borrow(_))) =>
                    {
                        src
                    }
                    _ => continue,
                },
                _ => continue,
            };
            let storage = match &place.kind {
                PlaceKind::Local(b) if matches!(&rvalue, Rvalue::Use(..)) => {
                    match roles[*b as usize] {
                        Some(RawArrayRole::Borrow(a)) => Some(a),
                        _ => None,
                    }
                }
                PlaceKind::Local(a) => match roles[*a as usize] {
                    Some(RawArrayRole::Storage { .. }) => Some(*a as usize),
                    _ => None,
                },
                PlaceKind::Projection(inner, ProjectionElem::Atom(atom)) if atom == "Deref" => {
                    match inner.kind {
                        PlaceKind::Local(b) => match roles[b as usize] {
                            Some(RawArrayRole::Borrow(a)) => Some(a),
                            _ => None,
                        },
                        _ => None,
                    }
                }
                _ => None,
            };
            let Some(storage) = storage else {
                continue;
            };
            match roles[dest] {
                None if dest > arg_count => {
                    roles[dest] = Some(RawArrayRole::Borrow(storage));
                    changed = true;
                }
                Some(RawArrayRole::Borrow(other)) if other == storage => {}
                Some(RawArrayRole::Borrow(other)) => {
                    poisoned.insert(other);
                    poisoned.insert(storage);
                }
                _ => {
                    poisoned.insert(storage);
                }
            }
        }
        if !changed {
            break;
        }
    }
    let storage_of = |roles: &[Option<RawArrayRole>], local: usize| match roles[local] {
        Some(RawArrayRole::Storage { .. }) => Some(local),
        Some(RawArrayRole::Borrow(a)) => Some(a),
        None => None,
    };
    // Every mention has to be one the lowering handles.
    let mut borrowed_as_slice = bit_set::BitSet::with_capacity(n_locals);
    let group_locals = |roles: &[Option<RawArrayRole>], storage: usize| {
        let mut wanted = bit_set::BitSet::with_capacity(n_locals);
        for local in 0..n_locals {
            if storage_of(roles, local) == Some(storage) {
                wanted.insert(local);
            }
        }
        wanted
    };
    let storages: Vec<usize> = (0..n_locals)
        .filter(|&local| matches!(roles[local], Some(RawArrayRole::Storage { .. })))
        .collect();
    for &storage in &storages {
        if poisoned.contains(storage) {
            continue;
        }
        let Some(RawArrayRole::Storage { kind, .. }) = roles[storage] else {
            continue;
        };
        let wanted = group_locals(&roles, storage);
        let mut ok = true;
        'blocks: for (bb_idx, bb) in body.body().iter().enumerate() {
            if !forward_blocks[bb_idx] {
                continue;
            }
            for stmt in &bb.statements {
                let rvalue_json = stmt
                    .kind_value()
                    .get("Assign")
                    .and_then(|assign| assign.get(1));
                let allowed = match stmt.stmt_kind_ref() {
                    Ok(
                        StmtKind::StorageLive(_)
                        | StmtKind::StorageDead(_)
                        | StmtKind::PlaceMention(_)
                        | StmtKind::Borrowck(_),
                    ) => true,
                    Ok(StmtKind::Assign(place, rvalue)) => match (&place.kind, rvalue) {
                        (PlaceKind::Local(dest), Rvalue::Aggregate(agg, _))
                            if *dest as usize == storage && aggregate_ctor_name(agg) == "Array" =>
                        {
                            !rvalue_json.is_some_and(|rv| {
                                mentions_local_outside_raw_array_items(rv, &wanted, &roles)
                            })
                        }
                        (PlaceKind::Local(dest), Rvalue::Repeat { .. })
                            if *dest as usize == storage =>
                        {
                            !rvalue_json.is_some_and(|rv| {
                                mentions_local_outside_raw_array_items(rv, &wanted, &roles)
                            })
                        }
                        (PlaceKind::Local(dest), Rvalue::Ref { .. } | Rvalue::RawPtr { .. })
                            if roles[*dest as usize] == Some(RawArrayRole::Borrow(storage)) =>
                        {
                            true
                        }
                        (
                            PlaceKind::Local(dest),
                            Rvalue::Use(Operand::Copy(src) | Operand::Move(src), _),
                        ) if roles[*dest as usize] == Some(RawArrayRole::Borrow(storage))
                            && matches!(src.kind, PlaceKind::Local(b) if roles[b as usize] == Some(RawArrayRole::Borrow(storage))) =>
                        {
                            true
                        }
                        (
                            PlaceKind::Local(dest),
                            Rvalue::UnaryOp(op, Operand::Copy(src) | Operand::Move(src)),
                        ) if cast_kind_is_unsize(op)
                            && matches!(src.kind, PlaceKind::Local(b) if roles[b as usize] == Some(RawArrayRole::Borrow(storage)))
                            && tyref_pair_slice_item_kind(
                                &body.locals.locals[*dest as usize].ty,
                                llbc,
                            ) == Some(kind) =>
                        {
                            borrowed_as_slice.insert(storage);
                            true
                        }
                        (
                            PlaceKind::Local(dest),
                            Rvalue::Cast(op, Operand::Copy(src) | Operand::Move(src), _),
                        ) if (cast_kind_is_unsize(op) || op.get("Unsize").is_some())
                            && matches!(src.kind, PlaceKind::Local(b) if roles[b as usize] == Some(RawArrayRole::Borrow(storage)))
                            && tyref_pair_slice_item_kind(
                                &body.locals.locals[*dest as usize].ty,
                                llbc,
                            ) == Some(kind) =>
                        {
                            borrowed_as_slice.insert(storage);
                            true
                        }
                        _ => !mentions_local_outside_raw_array_items(
                            stmt.kind_value(),
                            &wanted,
                            &roles,
                        ),
                    },
                    _ => {
                        !mentions_local_outside_raw_array_items(stmt.kind_value(), &wanted, &roles)
                    }
                };
                if !allowed {
                    ok = false;
                    break 'blocks;
                }
            }
            // `<[T; N]>::index(&a, range)` is a subslice of the buffer.
            if let Ok(TermKind::Call { call, .. }) = bb.term_ref(llbc)
                && let CallFunc::Regular(reg) = &call.func
                && regular_call_name_path(reg, llbc).is_some_and(|path| {
                    matches!(
                        path.as_str(),
                        "core::array::<Impl>::index" | "core::array::<Impl>::index_mut"
                    )
                })
                && let [Operand::Copy(src) | Operand::Move(src), range] = call.args.as_slice()
                && matches!(src.kind, PlaceKind::Local(b) if roles[b as usize] == Some(RawArrayRole::Borrow(storage)))
                && !matches!(call.dest.kind, PlaceKind::Local(d) if wanted.contains(d as usize))
                && tyref_pair_slice_item_kind(&call.dest.ty, llbc) == Some(kind)
                && !operand_mentions_any_local(range, &wanted)
            {
                borrowed_as_slice.insert(storage);
                continue;
            }
            if mentions_local_outside_raw_array_items(bb.terminator.kind_value(), &wanted, &roles) {
                ok = false;
                break;
            }
        }
        if !ok {
            poisoned.insert(storage);
        }
    }
    // `shadowstack.py push_roots` emits `gc_push_roots` on the livevars
    // themselves. A `[T; N]` that exists only to feed `pin_roots` /
    // `publish_roots` is that livevar list, not a data array: leave it
    // off the entry-malloc buffer so the pin pass writes each GCREF.
    let mut push_roots_only = bit_set::BitSet::with_capacity(n_locals);
    for &storage in &storages {
        if poisoned.contains(storage) || !borrowed_as_slice.contains(storage) {
            continue;
        }
        if raw_array_slice_is_push_roots_only(body, llbc, &roles, storage) {
            push_roots_only.insert(storage);
        }
    }
    for local in 0..n_locals {
        if let Some(storage) = storage_of(&roles, local)
            && (poisoned.contains(storage)
                || !borrowed_as_slice.contains(storage)
                || push_roots_only.contains(storage))
        {
            roles[local] = None;
        }
    }
    roles
}

/// Whether every slice of `storage` is the argument of `pin_roots` /
/// `publish_roots` (`gc_roots`). Data slices stay on the raw-buffer path.
pub(in crate::front::mir) fn raw_array_slice_is_push_roots_only(
    body: &Unstructured,
    llbc: &Llbc,
    roles: &[Option<RawArrayRole>],
    storage: usize,
) -> bool {
    let mut slices = bit_set::BitSet::with_capacity(body.locals.locals.len());
    for (dest, _, rvalue) in body.body().iter().flat_map(|bb| {
        bb.statements
            .iter()
            .filter_map(|stmt| match stmt.stmt_kind_ref() {
                Ok(StmtKind::Assign(place, rvalue)) => match place.kind {
                    PlaceKind::Local(d) => Some((d as usize, place, rvalue)),
                    _ => None,
                },
                _ => None,
            })
    }) {
        match &rvalue {
            Rvalue::UnaryOp(op, Operand::Copy(src) | Operand::Move(src))
            | Rvalue::Cast(op, Operand::Copy(src) | Operand::Move(src), _)
                if (cast_kind_is_unsize(op) || op.get("Unsize").is_some())
                    && matches!(
                        src.kind,
                        PlaceKind::Local(b)
                            if roles[b as usize] == Some(RawArrayRole::Borrow(storage))
                    ) =>
            {
                slices.insert(dest);
            }
            _ => {}
        }
    }
    if slices.is_empty() {
        return false;
    }
    loop {
        let mut changed = false;
        for bb in body.body() {
            for stmt in &bb.statements {
                let Ok(StmtKind::Assign(place, Rvalue::Use(op, _))) = stmt.stmt_kind_ref() else {
                    continue;
                };
                let PlaceKind::Local(dest) = place.kind else {
                    continue;
                };
                if slices.contains(dest as usize) {
                    continue;
                }
                if operand_mentions_any_local(op, &slices) {
                    slices.insert(dest as usize);
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    let mut seen_push = false;
    for bb in body.body() {
        let Ok(TermKind::Call { call, .. }) = bb.term_ref(llbc) else {
            if mentions_local_outside_raw_array_items(bb.terminator.kind_value(), &slices, roles) {
                return false;
            }
            continue;
        };
        let mentions_slice = call
            .args
            .iter()
            .any(|op| operand_mentions_any_local(op, &slices));
        if !mentions_slice {
            continue;
        }
        let CallFunc::Regular(reg) = &call.func else {
            return false;
        };
        let Some(path) = regular_call_name_path(reg, llbc) else {
            return false;
        };
        let leaf = path.rsplit("::").next();
        if matches!(leaf, Some("pin_roots") | Some("publish_roots"))
            && path.split("::").any(|s| s == ROOT_SCOPE_MODULE)
        {
            seen_push = true;
            continue;
        }
        return false;
    }
    seen_push
}

/// The method name of an `alloc::vec::Vec` callee path:
/// `alloc::vec::<Impl>::<leaf>`, `alloc::vec::Vec::<leaf>`, or the short
/// `vec::Vec::<leaf>` spelling `call_target_segments` gives an impl method
/// it resolved by its owner type.
///
/// A trait-impl identity segment (`<impl core::ops::deref::Deref<…>>`, the
/// segment [`trait_impl_identity_path`] writes) is not part of the owner.
/// Dropping it makes `vec::Vec::<impl Deref<Vec<…>>>::deref` the same leaf
/// as `alloc::vec::<Impl>::deref`. [`rust_vec_std_call`] still lowers only
/// `new` / `with_capacity` / `push` / `insert` / `remove` / `as_ptr` /
/// `as_mut_ptr` / `resize` / `clone_from`; the slice-view leaves go through
/// [`rust_vec_slice_view`].
pub(in crate::front::mir) fn rust_vec_std_leaf(segments: &[String]) -> Option<&str> {
    let mut idx = [0usize; 4];
    let mut n = 0usize;
    for (i, seg) in segments.iter().enumerate() {
        if is_trait_impl_identity_segment(seg) {
            continue;
        }
        if n == idx.len() {
            return None;
        }
        idx[n] = i;
        n += 1;
    }
    let seg = |at: usize| segments[idx[at]].as_str();
    let matches = match n {
        4 => seg(0) == "alloc" && seg(1) == "vec" && (seg(2) == "<Impl>" || seg(2) == "Vec"),
        3 => seg(0) == "vec" && seg(1) == "Vec",
        _ => false,
    };
    // `call_target_segments` names a Charon instance `leaf__spec_<hash>`
    // (`spec_leaf` / `FunctionDesc.cachedgraph`). The std item is the
    // template leaf (`unspecialized_leaf`).

    matches
        .then(|| crate::front::clause_spec::template_callable_leaf(segments[idx[n - 1]].as_str()))
}

/// Std `Vec::extend_from_slice` FunDecl identity (`alloc::vec::Vec` impl).
///
/// `FlowContext.call_function` keeps that `w_function`. A user function
/// whose leaf is `extend_from_slice` is a different object.
pub(in crate::front::mir) fn is_std_vec_extend_from_slice(segments: &[String]) -> bool {
    rust_vec_std_leaf(segments) == Some("extend_from_slice")
}

/// Whether `desugar/call.rs` lowers this std `Vec` call to an rlist op
/// (`rlist.py` hl ops `newlist` / `len` / `getitem` / `append`) because
/// [`tyref_rust_vec_item_kind`] is `None`.
///
/// The leaves are `new` (`is_alloc_vec_new_segments` retargets onto
/// `vec::Vec::new`), `push` (`spec_segments` / `is_vec_push_segments` →
/// `append`), `len` (`is_container_len` → `__len`), and `index`
/// (`is_vec_index_call` / `vec_inherent_index_segments` → `getitem`).
pub(in crate::front) fn list_family_vec_call_is_lowered(
    segments: &[String],
    vec_ty: Option<&TyRef>,
    llbc: &Llbc,
) -> bool {
    let Some(leaf) = rust_vec_std_leaf(segments) else {
        return false;
    };
    if !matches!(leaf, "new" | "push" | "len" | "index") {
        return false;
    }
    let Some(ty) = vec_ty else {
        return false;
    };
    tyref_is_vec_value(ty, llbc) && tyref_rust_vec_item_kind(ty, llbc).is_none()
}

/// Which whole-buffer view of a `Vec` a callee is.
///
/// `deref` / `as_slice` borrow the items; `deref_mut` / `as_mut_slice`
/// borrow them mutably. Both are the same list (`rlist.py`
/// `ll_getitem_fast`); [`Lowering::pair_of_vec`] is
/// `(ll_vec_items, ll_vec_length)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::front::mir) enum RustVecSliceView {
    Deref,
    DerefMut,
    AsSlice,
    AsMutSlice,
}

impl RustVecSliceView {
    pub(in crate::front::mir) fn is_mut(self) -> bool {
        matches!(self, Self::DerefMut | Self::AsMutSlice)
    }

    pub(in crate::front::mir) fn is_deref(self) -> bool {
        matches!(self, Self::Deref | Self::DerefMut)
    }

    pub(in crate::front::mir) fn is_as_slice(self) -> bool {
        matches!(self, Self::AsSlice | Self::AsMutSlice)
    }
}

/// [`rust_vec_std_leaf`] restricted to `deref` / `deref_mut` / `as_slice` /
/// `as_mut_slice`.
///
/// `path` is a FunDecl `name_path` (`alloc::vec::<Impl>::deref`) or the
/// joined trait-impl residual
/// (`vec::Vec::<impl core::ops::deref::Deref<alloc::vec::Vec<v0,v1>>>::deref`).
/// The identity segment contains `::`, so the split keeps text inside `<>`.
pub(in crate::front::mir) fn rust_vec_slice_view(path: &str) -> Option<RustVecSliceView> {
    let segments = path_segments_respecting_angles(path);
    match rust_vec_std_leaf(&segments)? {
        "deref" => Some(RustVecSliceView::Deref),
        "deref_mut" => Some(RustVecSliceView::DerefMut),
        "as_slice" => Some(RustVecSliceView::AsSlice),
        "as_mut_slice" => Some(RustVecSliceView::AsMutSlice),
        _ => None,
    }
}

/// [`rust_vec_std_leaf`] restricted to `clone`.
///
/// `path` is a FunDecl `name_path` (`alloc::vec::<Impl>::clone`) or the
/// joined trait-impl residual (`vec::Vec::<impl Clone<…>>::clone`), the
/// same spellings [`rust_vec_slice_view`] accepts for `deref`.
pub(in crate::front::mir) fn rust_vec_clone_path(path: &str) -> bool {
    rust_vec_std_leaf(&path_segments_respecting_angles(path)) == Some("clone")
}

/// Split `path` on `::` outside `<...>`.
pub(in crate::front::mir) fn path_segments_respecting_angles(path: &str) -> Vec<String> {
    let bytes = path.as_bytes();
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut depth = 0i32;
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'<' => depth += 1,
            b'>' if crate::front::typestr::is_thin_arrow_gt(bytes, i) => {}
            b'>' if depth > 0 => depth -= 1,
            b':' if depth == 0 && i + 1 < bytes.len() && bytes[i + 1] == b':' => {
                out.push(path[start..i].to_string());
                i += 2;
                start = i;
                continue;
            }
            _ => {}
        }
        i += 1;
    }
    out.push(path[start..].to_string());
    out
}

/// `Vec::deref` / `deref_mut` / `as_slice` / `as_mut_slice`: the slice view
/// of a `Vec` header. Both Charon impl spellings (`<Impl>` and `Vec`)
/// and the crate-stripped residual path (`vec::Vec::…`).
#[cfg(test)]
pub(in crate::front::mir) fn rust_vec_slice_view_leaf(segments: &[String]) -> Option<&str> {
    match rust_vec_std_leaf(segments)? {
        leaf @ ("deref" | "deref_mut" | "as_slice" | "as_mut_slice") => Some(leaf),
        _ => None,
    }
}

pub(in crate::front::mir) fn path_is_vec_slice_view(path: &str) -> bool {
    rust_vec_slice_view(path).is_some()
}

pub(in crate::front::mir) fn path_is_vec_extend_from_slice(path: &str) -> bool {
    rust_vec_std_leaf(&path_segments_respecting_angles(path)) == Some("extend_from_slice")
}

pub(in crate::front::mir) fn path_is_build_refs_pair_abi(path: &str) -> bool {
    path.ends_with("::build_list_from_refs")
        || path.ends_with("::build_tuple_from_refs")
        || path == "build_list_from_refs"
        || path == "build_tuple_from_refs"
}

/// `alloc::vec::from_elem` (or Rust nightly-2026-11-25's
/// `alloc::vec::from_elem_global`), the call `vec![item; count]` lowers to.
pub(in crate::front::mir) fn is_alloc_vec_from_elem(segments: &[String]) -> bool {
    matches!(
        segments,
        [a, b, c]
            if a == "alloc"
                && b == "vec"
                && matches!(
                    crate::front::clause_spec::template_callable_leaf(c),
                    "from_elem" | "from_elem_global"
                )
    )
}

/// The `Vec` operation and item kind of a `Vec::new()` /
/// `Vec::with_capacity(n)` / `v.push(x)` / `v.insert(i, x)` / `v.remove(i)` /
/// `v.as_ptr()` / `v.as_mut_ptr()` / `v.resize(n, fill)` /
/// `v.clone_from(&src)` call on a `Vec` of one-word items: the
/// constructors read the item from the result type, `push` / `insert` /
/// `remove` / `as_ptr` / `as_mut_ptr` / `resize` / `clone_from` from the
/// receiver. `as_ptr` / `as_mut_ptr` are `ll_items` (`rlist.py`:
/// `return l.items`). `insert` is `ll_insert_nonneg`; rtyping rewrites a
/// constant-0 index to `ll_prepend`. `remove` is `ll_pop_nonneg`
/// (`l.pop(i)`); rtyping rewrites a constant-0 index to `ll_pop_zero`.
/// `Vec::set_len` is a `FieldWrite` of the header `len` word
/// (`l.length = n`), not a `VecOp` helper. `Vec::clear` rewrites to
/// `Vec::truncate(0)` (`ll_listdelslice_startonly`).
pub(in crate::front::mir) fn rust_vec_std_call(
    segments: &[String],
    nargs: usize,
    dest_ty: &TyRef,
    first_arg_ty: Option<&TyRef>,
    llbc: &Llbc,
) -> Option<(majit_ir::rvec::VecOp, majit_ir::rvec::VecItemKind)> {
    use majit_ir::rvec::VecOp;
    if nargs == 2 && is_alloc_vec_from_elem(segments) {
        return Some((VecOp::AllocAndSet, tyref_rust_vec_item_kind(dest_ty, llbc)?));
    }
    match (rust_vec_std_leaf(segments)?, nargs) {
        ("new", 0) => Some((VecOp::NewEmpty, tyref_rust_vec_item_kind(dest_ty, llbc)?)),
        ("with_capacity", 1) => Some((VecOp::NewHint, tyref_rust_vec_item_kind(dest_ty, llbc)?)),
        ("push", 2) => Some((
            VecOp::Append,
            tyref_rust_vec_item_kind(first_arg_ty?, llbc)?,
        )),
        ("insert", 3) => Some((
            VecOp::InsertNonneg,
            tyref_rust_vec_item_kind(first_arg_ty?, llbc)?,
        )),
        ("remove", 2) => Some((
            VecOp::PopNonneg,
            tyref_rust_vec_item_kind(first_arg_ty?, llbc)?,
        )),
        ("as_ptr" | "as_mut_ptr", 1) => {
            Some((VecOp::Items, tyref_rust_vec_item_kind(first_arg_ty?, llbc)?))
        }
        // `v.reverse()` — `rlist.py ll_reverse` / `ll_vec_reverse_*`.
        ("reverse", 1) => Some((
            VecOp::Reverse,
            tyref_rust_vec_item_kind(first_arg_ty?, llbc)?,
        )),
        ("resize", 3) => Some((
            VecOp::Resize,
            tyref_rust_vec_item_kind(first_arg_ty?, llbc)?,
        )),
        ("clone_from", 2) => Some((
            VecOp::CloneFrom,
            tyref_rust_vec_item_kind(first_arg_ty?, llbc)?,
        )),
        _ => None,
    }
}

/// `core::slice::<Impl>::reverse`.
pub(in crate::front::mir) fn is_core_slice_reverse(segments: &[String]) -> bool {
    matches!(
        segments,
        [a, b, c, d]
            if a == "core"
                && b == "slice"
                && c == "<Impl>"
                && crate::front::clause_spec::template_callable_leaf(d) == "reverse"
    )
}

/// The local a copy / reborrow `rvalue` reads, if it is only that.
pub(in crate::front::mir) fn assign_copy_source(rvalue: &Rvalue) -> Option<usize> {
    match rvalue {
        Rvalue::Use(op, _) => operand_local(Some(op)),
        Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. } => place_base_local(place),
        _ => None,
    }
}

pub(in crate::front::mir) fn place_base_local(place: &Place) -> Option<usize> {
    match &place.kind {
        PlaceKind::Local(i) => Some(*i as usize),
        PlaceKind::Projection(inner, _) => place_base_local(inner),
        _ => None,
    }
}

/// Item kind of the one-word `Vec` whose `Deref` / `DerefMut` / `as_mut_slice`
/// call defines MIR `local` (possibly through Charon forwarding copies /
/// reborrows matching [`rust_vec_deref_reverse_only_watched`]).
pub(in crate::front::mir) fn local_is_rust_vec_deref(
    body: &Unstructured,
    llbc: &Llbc,
    local: usize,
) -> Option<majit_ir::rvec::VecItemKind> {
    rust_vec_view_receiver(body, llbc, local, |reg| is_deref_call(reg, llbc)).map(|(kind, _)| kind)
}

/// Item kind and receiver local of the `is_view` call on a one-word `Vec`
/// that defines MIR `local`. The receiver is `None` when the operand is not
/// a local.
fn rust_vec_view_receiver(
    body: &Unstructured,
    llbc: &Llbc,
    local: usize,
    is_view: impl Fn(&RegularCall) -> bool,
) -> Option<(majit_ir::rvec::VecItemKind, Option<usize>)> {
    let forward_blocks = forward_reachable_mask(llbc, body);
    let origin = slice_forward_origin(body, &forward_blocks, local);
    body.body().iter().enumerate().find_map(|(bb_idx, bb)| {
        if !forward_blocks[bb_idx] {
            return None;
        }
        let Ok(TermKind::Call { call, .. }) = bb.term_ref(llbc) else {
            return None;
        };
        if !matches!(call.dest.kind, PlaceKind::Local(i) if i as usize == origin) {
            return None;
        }
        let CallFunc::Regular(reg) = &call.func else {
            return None;
        };
        if !is_view(reg) {
            return None;
        }
        let kind = tyref_rust_vec_item_kind(operand_tyref(call.args.first()?)?, llbc)?;
        Some((kind, operand_local(call.args.first())))
    })
}

/// The local `local` is a copy, move or reborrow of, through any number of
/// [`slice_forward_source`] assignments.
fn slice_forward_origin(body: &Unstructured, forward_blocks: &[bool], local: usize) -> usize {
    let mut origin = local;
    let mut visited = bit_set::BitSet::new();
    while visited.insert(origin) {
        match slice_forward_step(body, forward_blocks, origin) {
            Some(src) => origin = src,
            None => break,
        }
    }
    origin
}

/// One [`slice_forward_source`] assignment of `local`.
fn slice_forward_step(body: &Unstructured, forward_blocks: &[bool], local: usize) -> Option<usize> {
    body.body()
        .iter()
        .enumerate()
        .filter(|(bb_idx, _)| forward_blocks[*bb_idx])
        .flat_map(|(_, bb)| &bb.statements)
        .find_map(|stmt| match stmt.stmt_kind_ref() {
            Ok(StmtKind::Assign(place, rvalue))
                if matches!(place.kind, PlaceKind::Local(i) if i as usize == local) =>
            {
                slice_forward_source(rvalue)
            }
            _ => None,
        })
}

/// Whether `local` is written once: by its parameter, one statement or one
/// call. The definition a backward walk finds is then the value every use
/// reads.
fn local_has_one_definition(body: &Unstructured, llbc: &Llbc, local: usize) -> bool {
    let forward_blocks = forward_reachable_mask(llbc, body);
    let is_local = |place: &Place| matches!(place.kind, PlaceKind::Local(i) if i as usize == local);
    let mut definitions = usize::from((1..=body.locals.arg_count as usize).contains(&local));
    for (bb_idx, bb) in body.body().iter().enumerate() {
        if !forward_blocks[bb_idx] {
            continue;
        }
        definitions += bb
            .statements
            .iter()
            .filter(|stmt| {
                matches!(stmt.stmt_kind_ref(), Ok(StmtKind::Assign(place, _)) if is_local(place))
            })
            .count();
        if matches!(bb.term_ref(llbc), Ok(TermKind::Call { call, .. }) if is_local(&call.dest)) {
            definitions += 1;
        }
    }
    definitions == 1
}

impl Lowering<'_> {
    /// The `Vec` whose whole-slice view MIR `local` is, when that header is a
    /// value of block `bb_id`. `iter` of the view is `iter` of the list
    /// (`rlist.py` `AbstractBaseListRepr.rtype_iter`): the view's own words
    /// are an address and a length, which no iterator Repr takes. A view of
    /// a part of the `Vec` is not followed.
    pub(in crate::front::mir) fn vec_header_of_whole_slice_view(
        &self,
        bb_id: BlockId,
        local: usize,
    ) -> Option<Variable> {
        let forward_blocks = forward_reachable_mask(self.llbc, self.body);
        // `local`, then each local it is a copy or reborrow of. A local with
        // another definition ends the walk.
        let forwarded = |local: usize| {
            let mut chain = vec![local];
            while let Some(&last) = chain.last()
                && local_has_one_definition(self.body, self.llbc, last)
                && let Some(src) = slice_forward_step(self.body, &forward_blocks, last)
                && !chain.contains(&src)
            {
                chain.push(src);
            }
            chain
        };
        let view = *forwarded(local).last()?;
        if !local_has_one_definition(self.body, self.llbc, view) {
            return None;
        }
        let (_, receiver) = rust_vec_view_receiver(self.body, self.llbc, view, |reg| {
            is_deref_call(reg, self.llbc) || is_rust_vec_slice_view_call(reg, self.llbc)
        })?;
        let block = self.graph.block(bb_id);
        forwarded(receiver?)
            .into_iter()
            .rev()
            .find_map(|candidate| {
                // A reference local with another definition can name another
                // `Vec` by now. A `Vec` local cannot: it is borrowed.
                let ty = &self.body.locals.locals.get(candidate)?.ty;
                if tyref_node(ty, self.llbc)
                    .and_then(|node| strip_ty_indirections(node, self.llbc))
                    .is_none_or(|node| node.get("Ref").is_some() || node.get("RawPtr").is_some())
                    && !local_has_one_definition(self.body, self.llbc, candidate)
                {
                    return None;
                }
                let header = self.local_var.get(candidate)?.as_ref()?.one().ok()?;
                let defined = block.inputargs.contains(&header)
                    || block
                        .operations
                        .iter()
                        .any(|op| op.result.as_ref() == Some(&header));
                defined.then_some(header)
            })
    }
}

pub(in crate::front::mir) fn is_rust_vec_slice_view_call(reg: &RegularCall, llbc: &Llbc) -> bool {
    regular_call_name_path(reg, llbc)
        .as_deref()
        .is_some_and(path_is_vec_slice_view)
}

/// Whether every use of MIR `local`, the slice a `Vec` deref / `as_mut_slice`
/// defines, is the receiver of a `<[T]>::reverse` call. `Vec::reverse` is
/// `as_mut_slice` then `<[T]>::reverse`; rustc may copy or reborrow that
/// temporary and `Drop` it after the call (`rlist.py ll_reverse`).
pub(in crate::front::mir) fn rust_vec_deref_feeds_only_reverse(
    body: &Unstructured,
    llbc: &Llbc,
    local: usize,
) -> bool {
    rust_vec_deref_reverse_only_watched(body, llbc, local).is_some()
}

/// Whole-local copy / move, `&s`, or `&(*s)` / `&raw (*s)` of a watched
/// slice local.
fn slice_forward_source(rvalue: &Rvalue) -> Option<usize> {
    if let Some(src) = whole_local_copy_source(rvalue) {
        return Some(src);
    }
    if let Some(src) = atomic_pure_reborrow_source(rvalue) {
        return Some(src);
    }
    match rvalue {
        Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. } => match place.kind {
            PlaceKind::Local(src) => Some(src as usize),
            _ => None,
        },
        _ => None,
    }
}

fn rust_vec_deref_reverse_only_watched(
    body: &Unstructured,
    llbc: &Llbc,
    local: usize,
) -> Option<bit_set::BitSet> {
    if !body_has_core_slice_reverse_call(body, llbc) {
        return None;
    }
    let reverse_ids = core_slice_reverse_fn_ids(llbc);
    rust_vec_deref_reverse_only_watched_with_ids(body, llbc, local, reverse_ids)
}

/// `local` and every local that is only a copy, move or reborrow of it.
fn forwarded_locals(body: &Unstructured, forward_blocks: &[bool], local: usize) -> bit_set::BitSet {
    let mut watched = bit_set::BitSet::new();
    watched.insert(local);
    let mut changed = true;
    while changed {
        changed = false;
        for (bb_idx, bb) in body.body().iter().enumerate() {
            if !forward_blocks[bb_idx] {
                continue;
            }
            for stmt in &bb.statements {
                let Ok(StmtKind::Assign(place, rvalue)) = stmt.stmt_kind_ref() else {
                    continue;
                };
                let PlaceKind::Local(dest) = place.kind else {
                    continue;
                };
                let dest = dest as usize;
                if watched.contains(dest) {
                    continue;
                }
                if slice_forward_source(rvalue).is_some_and(|src| watched.contains(src)) {
                    watched.insert(dest);
                    changed = true;
                }
            }
        }
    }
    watched
}

/// Whether no statement of `bb` uses a `watched` local other than to
/// forward it to another watched local.
fn statements_only_forward(bb: &BasicBlock, watched: &bit_set::BitSet) -> bool {
    bb.statements.iter().all(|stmt| {
        let kind = stmt.stmt_kind_ref();
        if matches!(
            kind,
            Ok(StmtKind::StorageLive(_)
                | StmtKind::StorageDead(_)
                | StmtKind::PlaceMention(_)
                | StmtKind::Borrowck(_))
        ) {
            return true;
        }
        if let Ok(StmtKind::Assign(place, rvalue)) = kind
            && matches!(place.kind, PlaceKind::Local(d) if watched.contains(d as usize))
            && slice_forward_source(rvalue).is_some_and(|src| watched.contains(src))
        {
            return true;
        }
        !mentions_local(stmt.kind_value(), watched)
    })
}

/// Whether the iterator `Wtf8::code_points` defines in MIR `local` is read
/// by one `count` or `nth` that runs at most once per construction.
/// Such a call asks one question about the whole string
/// (`rutf8.codepoints_in_utf8`, `unicodeobject.py` `_index_to_byte`), and
/// there is no position to remember, so the iterator object is not needed.
/// A branch may skip the call; a loop that repeats it without building a
/// new iterator needs the object.
pub(in crate::front::mir) fn code_points_feed_one_index_call(
    body: &Unstructured,
    llbc: &Llbc,
    local: usize,
) -> bool {
    let forward_blocks = forward_reachable_mask(llbc, body);
    let watched = forwarded_locals(body, &forward_blocks, local);
    let mut consumer = None;
    let mut constructions = bit_set::BitSet::new();
    for (bb_idx, bb) in body.body().iter().enumerate() {
        if !forward_blocks[bb_idx] {
            continue;
        }
        if !statements_only_forward(bb, &watched) {
            return false;
        }
        if !mentions_local(bb.terminator.kind_value(), &watched) {
            continue;
        }
        match bb.term_ref(llbc) {
            Ok(TermKind::Drop { .. }) => {}
            Ok(TermKind::Call { call, .. }) => {
                let CallFunc::Regular(reg) = &call.func else {
                    return false;
                };
                let reads = call
                    .args
                    .iter()
                    .filter(|arg| operand_local(Some(arg)).is_some_and(|arg| watched.contains(arg)))
                    .count();
                let defines =
                    matches!(call.dest.kind, PlaceKind::Local(d) if watched.contains(d as usize));
                let path = regular_call_name_path(reg, llbc);
                let leaf = path.as_deref().and_then(|path| path.rsplit("::").next());
                if defines && reads == 0 && leaf == Some("code_points") {
                    constructions.insert(bb_idx);
                    continue;
                }
                let indexes = matches!(leaf, Some("count" | "nth"));
                if defines
                    || !indexes
                    || reads != 1
                    || operand_local(call.args.first()).is_none_or(|arg| !watched.contains(arg))
                    || consumer.replace(bb_idx).is_some()
                {
                    return false;
                }
            }
            _ => return false,
        }
    }
    let Some(consumer) = consumer else {
        return false;
    };
    let mut seen = constructions;
    let mut pending = block_normal_successors(llbc, body, consumer);
    while let Some(at) = pending.pop() {
        if at == consumer {
            return false;
        }
        if seen.insert(at) {
            pending.extend(block_normal_successors(llbc, body, at));
        }
    }
    true
}

/// Whether MIR `local` holds, or borrows, the string a `Wtf8::code_points`
/// call was given, in place of the iterator
/// ([`code_points_feed_one_index_call`]). Any other `Wtf8CodePoints`,
/// one received from another function included, is the iterator object.
pub(in crate::front::mir) fn local_is_code_points_string(
    body: &Unstructured,
    llbc: &Llbc,
    local: usize,
) -> bool {
    let forward_blocks = forward_reachable_mask(llbc, body);
    body.body().iter().enumerate().any(|(bb_idx, bb)| {
        if !forward_blocks[bb_idx] {
            return false;
        }
        let Ok(TermKind::Call { call, .. }) = bb.term_ref(llbc) else {
            return false;
        };
        let CallFunc::Regular(reg) = &call.func else {
            return false;
        };
        let PlaceKind::Local(dest) = call.dest.kind else {
            return false;
        };
        let dest = dest as usize;
        regular_call_name_path(reg, llbc)
            .is_some_and(|path| path.rsplit("::").next() == Some("code_points"))
            && forwarded_locals(body, &forward_blocks, dest).contains(local)
            && code_points_feed_one_index_call(body, llbc, dest)
    })
}

/// Watched set of `local` when every use is a forwarding copy / reborrow
/// or `<[T]>::reverse`. `None` when a window consumer is in the set.
fn rust_vec_deref_reverse_only_watched_with_ids(
    body: &Unstructured,
    llbc: &Llbc,
    local: usize,
    reverse_ids: &[u64],
) -> Option<bit_set::BitSet> {
    rust_vec_deref_only_used_by(
        body,
        llbc,
        local,
        |reg| matches!(&reg.kind, CallKind::Fun(FunId::Regular { id }) if reverse_ids.contains(id)),
    )
}

impl Lowering<'_> {
    /// A shared one-word slice passed to a translated function that only
    /// iterates it is still the list (rlist.py ListIteratorRepr). Check the
    /// callee's actual uses. A host call or a ptr/len ABI needs its own view.
    pub(in crate::front::mir) fn slice_formal_only_iterated(&self, reg: &RegularCall) -> bool {
        let Some(fd) = regular_call_fun_decl_id(&reg.kind).and_then(|id| self.llbc.fn_by_id(id))
        else {
            return false;
        };
        let [formal] = fd.signature.inputs.as_slice() else {
            return false;
        };
        if !tyref_is_fat_slice(formal, self.llbc)
            || ref_kind_is_mut(formal, self.llbc)
            || slice_ty_item_is_object_pointer(formal, self.llbc)
            || self.pair_or_window_fun_inputs(fd, &reg.generics).0[0]
            || fun_decl_is_dont_look_inside(self.llbc, fd, self.dont_look_inside)
        {
            return false;
        }
        fd.unstructured_shared().is_some_and(|body| {
            rust_vec_deref_only_used_by(&body, self.llbc, 1, |call| {
                self.is_concrete_iter_constructor(call)
            })
            .is_some()
        })
    }
}

/// A whole-list operation can use the Vec header only if no alias also
/// needs a window. Follow copies and reborrows up to every consuming call.
pub(in crate::front::mir) fn rust_vec_deref_only_used_by(
    body: &Unstructured,
    llbc: &Llbc,
    local: usize,
    accepts: impl Fn(&RegularCall) -> bool,
) -> Option<bit_set::BitSet> {
    let forward_blocks = forward_reachable_mask(llbc, body);
    let watched = forwarded_locals(body, &forward_blocks, local);
    // A forwarded return value escapes to a caller whose ABI is unknown.
    if watched.contains(0) {
        return None;
    }
    let mut uses = 0;
    for (bb_idx, bb) in body.body().iter().enumerate() {
        if !forward_blocks[bb_idx] {
            continue;
        }
        if !statements_only_forward(bb, &watched) {
            return None;
        }
        if !mentions_local(bb.terminator.kind_value(), &watched) {
            continue;
        }
        match bb.term_ref(llbc) {
            Ok(TermKind::Drop { place, .. }) => {
                if place_base_local(place).is_none_or(|id| !watched.contains(id)) {
                    return None;
                }
            }
            Ok(TermKind::Call { call, .. }) => {
                let CallFunc::Regular(reg) = &call.func else {
                    return None;
                };
                if matches!(call.dest.kind, PlaceKind::Local(i) if watched.contains(i as usize)) {
                    if is_deref_call(reg, llbc) || is_rust_vec_slice_view_call(reg, llbc) {
                        continue;
                    }
                    return None;
                }
                let arg_local =
                    operand_local(call.args.first()).or_else(|| match call.args.first()? {
                        Operand::Copy(place) | Operand::Move(place) => place_base_local(place),
                        Operand::Const(_) => None,
                    });
                if call.args.len() != 1 || arg_local.is_none_or(|arg| !watched.contains(arg)) {
                    return None;
                }
                if !accepts(reg) {
                    return None;
                }
                uses += 1;
            }
            _ => return None,
        }
    }
    (uses > 0).then_some(watched)
}

pub(in crate::front::mir) fn path_is_pair_slice_method(path: &str) -> bool {
    matches!(
        path,
        "core::slice::<Impl>::len"
            | "core::slice::<Impl>::is_empty"
            | "core::slice::<Impl>::reverse"
            | "core::slice::<Impl>::rotate_left"
            | "core::slice::<Impl>::rotate_right"
            | "core::slice::<Impl>::copy_from_slice"
            | "core::slice::<Impl>::as_ptr"
            | "core::slice::<Impl>::as_mut_ptr"
            | "core::slice::<Impl>::contains"
            | "core::slice::<Impl>::first"
            | "core::slice::<Impl>::last"
            | "core::slice::<Impl>::get"
            | "core::slice::index::<Impl>::index"
            | "core::slice::index::<Impl>::index_mut"
            | "alloc::slice::<Impl>::to_vec"
    ) || {
        let segs: Vec<String> = path.split("::").map(str::to_string).collect();
        is_core_slice_reverse(&segs)
    }
}

/// Whether any alias of MIR `local` (a `Vec<u8>` slice dest) is passed as
/// an argument to a callee that is not a pair-slice method. Those residuals
/// declare `&[u8]` as one word (`rstr.py` `copy_raw_to_string`).
pub(in crate::front::mir) fn raw_vec_pair_view_used_as_whole_arg(
    body: &Unstructured,
    llbc: &Llbc,
    local: usize,
) -> bool {
    let mut watched = bit_set::BitSet::new();
    watched.insert(local);
    let mut grew = true;
    while grew {
        grew = false;
        for bb in body.body() {
            for stmt in &bb.statements {
                let Ok(StmtKind::Assign(place, rvalue)) = stmt.stmt_kind_ref() else {
                    continue;
                };
                let Some(dest) = place_base_local(place) else {
                    continue;
                };
                if watched.contains(dest) {
                    continue;
                }
                if assign_copy_source(rvalue).is_some_and(|src| watched.contains(src)) {
                    watched.insert(dest);
                    grew = true;
                }
            }
        }
    }
    let forward_blocks = forward_reachable_mask(llbc, body);
    for (bb_idx, bb) in body.body().iter().enumerate() {
        if !forward_blocks[bb_idx] {
            continue;
        }
        if !mentions_local(bb.terminator.kind_value(), &watched) {
            continue;
        }
        match bb.term_ref(llbc) {
            Ok(TermKind::Drop { .. }) => {}
            Ok(TermKind::Call { call, .. }) => {
                let CallFunc::Regular(reg) = &call.func else {
                    return true;
                };
                if matches!(call.dest.kind, PlaceKind::Local(i) if watched.contains(i as usize))
                    && (is_deref_call(reg, llbc) || is_rust_vec_slice_view_call(reg, llbc))
                {
                    continue;
                }
                let path = regular_call_name_path(reg, llbc).unwrap_or_default();
                if path_is_pair_slice_method(&path) {
                    continue;
                }
                let passed = call.args.iter().any(|arg| {
                    operand_local(Some(arg))
                        .or_else(|| match arg {
                            Operand::Copy(place) | Operand::Move(place) => place_base_local(place),
                            Operand::Const(_) => None,
                        })
                        .is_some_and(|id| watched.contains(id))
                });
                if passed {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

/// The `ll_vec_*` helper path for `op` on a `Vec` of `kind` items, as call
/// segments.
pub(in crate::front::mir) fn rust_vec_helper_segments(
    op: majit_ir::rvec::VecOp,
    kind: majit_ir::rvec::VecItemKind,
) -> Vec<String> {
    majit_ir::rvec::vec_helper_path(op, kind)
        .split("::")
        .map(str::to_string)
        .collect()
}

/// `alloc::boxed::box_assume_init_into_vec_unsafe`, the `vec![e0, …]` tail.
pub(in crate::front::mir) fn is_box_assume_init_into_vec_unsafe_path(segments: &[String]) -> bool {
    segments.last().map(String::as_str) == Some("box_assume_init_into_vec_unsafe")
        && segments.iter().any(|s| s == "boxed")
}

/// MIR `alloc::boxed::Box::new_uninit` / `alloc::boxed::<Impl>::new_uninit`.
pub(in crate::front::mir) fn is_mir_box_new_uninit_segments(segments: &[String]) -> bool {
    matches!(
        segments,
        [.., b, c, d] if b == "boxed" && (c == "Box" || c == "<Impl>") && d == "new_uninit"
    )
}

/// Place of the `vec!` array store: `(*box).Field(null, 1).Field(null, 0)`
/// (`MaybeUninit.value` → `ManuallyDrop.0`).
pub(in crate::front::mir) fn vec_literal_uninit_array_place(place: &Place) -> Option<usize> {
    let PlaceKind::Projection(manually_drop, field0) = &place.kind else {
        return None;
    };
    let (None, 0) = indexed_field_parts(field0.field_payload()?)? else {
        return None;
    };
    let PlaceKind::Projection(maybe_uninit, field1) = &manually_drop.kind else {
        return None;
    };
    let (None, 1) = indexed_field_parts(field1.field_payload()?)? else {
        return None;
    };
    let PlaceKind::Projection(boxed, ProjectionElem::Atom(atom)) = &maybe_uninit.kind else {
        return None;
    };
    if atom != "Deref" {
        return None;
    }
    match boxed.kind {
        PlaceKind::Local(i) => Some(i as usize),
        _ => None,
    }
}

fn array_aggregate_operands(rvalue: &Rvalue) -> Option<&[Operand]> {
    let Rvalue::Aggregate(kind, operands) = rvalue else {
        return None;
    };
    if kind.get("Array").is_none() || operands.is_empty() {
        return None;
    }
    Some(operands.as_slice())
}

/// UTF-8 text of an all-const `[u8; N]` Array aggregate (`b"..."` inlined
/// as `Rvalue::Aggregate`). `None` when the element is not `u8`, an
/// operand is not a byte constant, or the bytes are not valid UTF-8.
///
/// The element type is read from the Aggregate kind (`{"Array": [u8, N, …]}`)
/// first so a Deduplicated dest whose array length is a const-table id
/// still folds. `tyref_raw_array_parts` is not required: a Charon array
/// length `{"Deduplicated": id}` is a const-expr id, and a failed parse of
/// `N` must not leave the literal as an uninitialised local.
/// `rstr.py` `AbstractStringRepr.rtype_getitem` / `ll_stritem_nonneg` take
/// a Constant string; `descr_repr` indexes that table with a variable `n`.
/// Only a dest whose copy-component is single-assignment and immutable
/// is marked (`lltype.py` `_ptr.__setitem__`; `framestate.py`
/// `FrameState.union`).
pub(in crate::front::mir) fn const_u8_array_aggregate_text(
    llbc: &Llbc,
    rvalue: &Rvalue,
    dest_ty: &TyRef,
) -> Option<String> {
    let Rvalue::Aggregate(kind, operands) = rvalue else {
        return None;
    };
    if aggregate_ctor_name(kind) != "Array" {
        return None;
    }
    if operands.is_empty() {
        return None;
    }
    if !const_u8_array_element_is_u8(llbc, kind, dest_ty, operands) {
        return None;
    }
    let mut bytes = Vec::with_capacity(operands.len());
    for op in operands {
        let Operand::Const(value) = op else {
            return None;
        };
        bytes.push(const_operand_u8(llbc, value)?);
    }
    String::from_utf8(bytes).ok()
}

fn json_ty_is_u8(node: &serde_json::Value, llbc: &Llbc) -> bool {
    json_ty_scalar_element_spelling(node, llbc).as_deref() == Some("u8")
}

pub(in crate::front::mir) fn tyref_is_u8_array(ty: &TyRef, llbc: &Llbc) -> bool {
    let Some(node) = tyref_node(ty, llbc).and_then(|n| strip_ty_indirections(n, llbc)) else {
        return false;
    };
    json_ty_is_u8_array(node, llbc)
}

/// `&[u8; N]` / `*const [u8; N]` / `*mut [u8; N]`: a pointer to a
/// byte array. `*p` of that type is the address `from_le_bytes` reads.
pub(in crate::front::mir) fn tyref_ref_or_ptr_to_u8_array(ty: &TyRef, llbc: &Llbc) -> bool {
    let Some(node) = tyref_node(ty, llbc).and_then(|n| strip_ty_indirections(n, llbc)) else {
        return false;
    };
    let pointee = match (node.get("Ref"), node.get("RawPtr")) {
        (Some(reference), _) => reference.as_array().and_then(|arr| arr.get(1)),
        (None, Some(raw)) => raw.as_array().and_then(|arr| arr.first()),
        (None, None) => return false,
    };
    let Some(pointee) = pointee.and_then(|p| strip_ty_indirections(p, llbc)) else {
        return false;
    };
    json_ty_is_u8_array(pointee, llbc)
}

/// Path and item type node of `core::slice::iter::{Iter,IterMut}<T>`.
fn slice_iter_node<'l>(ty: &'l TyRef, llbc: &'l Llbc) -> Option<(&'l str, &'l serde_json::Value)> {
    let node = strip_ty_indirections(tyref_node(ty, llbc)?, llbc)?;
    let path = llbc
        .type_by_id(adt_node_def_id(node)?)?
        .item_meta
        .name_path_str();
    if path != "core::slice::iter::Iter" && path != "core::slice::iter::IterMut" {
        return None;
    }
    let item = node
        .get("Adt")?
        .get("generics")?
        .get("types")?
        .as_array()?
        .first()?;
    Some((path, item))
}

/// Item type node of `core::slice::iter::{Iter,IterMut}<T>`.
fn slice_iter_item_node<'l>(ty: &'l TyRef, llbc: &'l Llbc) -> Option<&'l serde_json::Value> {
    slice_iter_node(ty, llbc).map(|(_, item)| item)
}

/// Owner of a nested `(ptr, len)` 2-tuple item.
///
/// `rtuple.py` `TupleRepr.getitem_internal` reads item `index` with
/// `resulttype = self.lltypes[index]`: an item that is itself a tuple is
/// a pointer to that inner tuple's own GcStruct. `TupleRepr.newtuple`
/// builds the inner tuple with the inner repr. A standalone
/// `(usize, usize)` 2-tuple is `Tuple<usize,usize>` (`tyref_tuple_suffix`
/// / `is_shaped_tuple_name`).
pub(in crate::front::mir) fn nested_ptr_len_tuple_owner() -> String {
    "Tuple<usize,usize>".to_string()
}

/// A tuple that carries a `&[[u8; N]]` item (`as_chunks` dest). Each
/// pair item of that tuple is a nested `(ptr, len)` 2-tuple.
pub(in crate::front::mir) fn tuple_carries_nested_byte_pairs(ty: &TyRef, llbc: &Llbc) -> bool {
    let arity = tyref_tuple_arity(ty, llbc);
    (0..arity).any(|i| {
        tyref_tuple_element(ty, i, llbc)
            .is_some_and(|el| tyref_u8_array_slice_n(&el, llbc).is_some())
    })
}

/// `&[[u8; N]]` / `&mut [[u8; N]]` / `*const [[u8; N]]`: a slice of
/// byte arrays. `as_chunks::<N>` writes this view.
pub(in crate::front::mir) fn tyref_u8_array_slice_n(ty: &TyRef, llbc: &Llbc) -> Option<u64> {
    let item = tyref_slice_elem(ty, llbc)?;
    let item = strip_ty_indirections(item, llbc)?;
    if !json_ty_is_u8_array(item, llbc) {
        return None;
    }
    let arr = item.get("Array")?.as_array()?;
    charon_array_len_to_string(arr.get(1)?, llbc).parse().ok()
}

/// `Iter<[u8; N]>` / `IterMut<[u8; N]>`: walks the `as_chunks` view.
pub(in crate::front::mir) fn tyref_u8_array_iter_n(ty: &TyRef, llbc: &Llbc) -> Option<u64> {
    let item = slice_iter_item_node(ty, llbc)?;
    let item = strip_ty_indirections(item, llbc)?;
    if !json_ty_is_u8_array(item, llbc) {
        return None;
    }
    let arr = item.get("Array")?.as_array()?;
    charon_array_len_to_string(arr.get(1)?, llbc).parse().ok()
}

/// `Iter<u8>` / `IterMut<u8>`: walks a byte window (`rest.iter()`).
pub(in crate::front::mir) fn tyref_is_u8_slice_iter(ty: &TyRef, llbc: &Llbc) -> bool {
    let Some(item) = slice_iter_item_node(ty, llbc) else {
        return false;
    };
    let Some(item) = strip_ty_indirections(item, llbc) else {
        return false;
    };
    json_ty_is_u8(item, llbc)
}

fn json_ty_is_u8_array(node: &serde_json::Value, llbc: &Llbc) -> bool {
    let Some(node) = strip_ty_indirections(node, llbc) else {
        return false;
    };
    node.get("Array")
        .and_then(serde_json::Value::as_array)
        .and_then(|array| array.first())
        .is_some_and(|item| json_ty_is_u8(item, llbc))
}

fn json_ty_is_u8_slice(node: &serde_json::Value, llbc: &Llbc) -> bool {
    node.get("Slice")
        .and_then(serde_json::Value::as_array)
        .and_then(|array| array.first())
        .is_some_and(|item| json_ty_is_u8(item, llbc))
}

/// Dest type of a member Cast that may stay in the const-byte-string copy
/// relation: the declared type still has element type `u8`.
/// `[u8; N]`, `&[u8; N]`, `&[u8]`, `*const/*mut [u8; N]`, `*const/*mut [u8]`,
/// `*const/*mut u8`. A Cast to `[i8; N]` / `*const [i8; N]` does not
/// (`rptr.py` `PtrRepr.rtype_getitem` reads the pointer's target element).
fn tyref_has_u8_element(ty: &TyRef, llbc: &Llbc) -> bool {
    let Some(node) = tyref_node(ty, llbc).and_then(|n| strip_ty_indirections(n, llbc)) else {
        return false;
    };
    if json_ty_is_u8_array(node, llbc) {
        return true;
    }
    let pointee = match (node.get("Ref"), node.get("RawPtr")) {
        (Some(reference), _) => reference.as_array().and_then(|arr| arr.get(1)),
        (None, Some(raw)) => raw.as_array().and_then(|arr| arr.first()),
        (None, None) => return false,
    };
    let Some(pointee) = pointee.and_then(|p| strip_ty_indirections(p, llbc)) else {
        return false;
    };
    json_ty_is_u8(pointee, llbc)
        || json_ty_is_u8_array(pointee, llbc)
        || json_ty_is_u8_slice(pointee, llbc)
}

fn const_expr_ty_is_u8(llbc: &Llbc, value: &serde_json::Value) -> bool {
    llbc.const_expr_ty(value)
        .is_some_and(|ty| json_ty_is_u8(ty, llbc))
}

fn const_u8_array_element_is_u8(
    llbc: &Llbc,
    kind: &serde_json::Value,
    dest_ty: &TyRef,
    operands: &[Operand],
) -> bool {
    if let Some(item) = kind
        .get("Array")
        .and_then(serde_json::Value::as_array)
        .and_then(|array| array.first())
        && json_ty_is_u8(item, llbc)
    {
        return true;
    }
    if tyref_is_u8_array(dest_ty, llbc) {
        return true;
    }
    match operands.first() {
        Some(Operand::Const(value)) => const_expr_ty_is_u8(llbc, value),
        _ => false,
    }
}

fn const_operand_u8(llbc: &Llbc, value: &serde_json::Value) -> Option<u8> {
    match decode_constant(llbc, value).ok()? {
        DecodedConst::Int(n) => u8::try_from(n).ok(),
        DecodedConst::UInt(n) => u8::try_from(n).ok(),
        _ => None,
    }
}

fn place_local_or_deref(place: &Place) -> Option<usize> {
    match &place.kind {
        PlaceKind::Local(i) => Some(*i as usize),
        PlaceKind::Projection(inner, ProjectionElem::Atom(atom)) if atom == "Deref" => {
            place_local_or_deref(inner)
        }
        _ => None,
    }
}

/// Source local of a Use / Cast / Unsize / Ref / RawPtr copy of a
/// whole local or `*local`. A `UnaryOp` is a copy only when the operator
/// is `{"Cast": ...}` and `dest_ty` still has element type `u8`
/// (`tyref_has_u8_element`); that covers Unsize of `&[u8; N]` as `&[u8]`
/// and RawPtr casts to `*const/*mut u8 | [u8; N] | [u8]`. `Not` / `Neg`
/// / `PtrMetadata` / a Cast to `[i8; N]` are not (`rptr.py`
/// `PtrRepr.rtype_getitem`). `Rvalue::Cast` uses the same dest-type
/// rule. The census grows along this relation (`rstr.py`
/// `AbstractStringRepr` aliases a Constant string).
fn rvalue_copy_source_local(llbc: &Llbc, rvalue: &Rvalue, dest_ty: &TyRef) -> Option<usize> {
    let op = match rvalue {
        Rvalue::Use(op, _) => op,
        Rvalue::UnaryOp(kind, op)
            if unary_op_is_cast(kind) && tyref_has_u8_element(dest_ty, llbc) =>
        {
            op
        }
        Rvalue::Cast(_, op, _) if tyref_has_u8_element(dest_ty, llbc) => op,
        Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. } => {
            return place_local_or_deref(place);
        }
        _ => return None,
    };
    match op {
        Operand::Copy(place) | Operand::Move(place) => place_local_or_deref(place),
        Operand::Const(_) => None,
    }
}

fn rvalue_copies_const_byte_str(
    llbc: &Llbc,
    rvalue: &Rvalue,
    dest_ty: &TyRef,
    mark: &[bool],
) -> bool {
    rvalue_copy_source_local(llbc, rvalue, dest_ty)
        .is_some_and(|src| mark.get(src).copied().unwrap_or(false))
}

fn place_is_member_whole(place: &Place, component: &[bool]) -> bool {
    place_local_or_deref(place).is_some_and(|src| component.get(src).copied().unwrap_or(false))
}

fn place_mentions_member_storage(place: &Place, component: &[bool]) -> bool {
    place_root_local(place).is_some_and(|src| component.get(src).copied().unwrap_or(false))
}

fn place_peel_deref(place: &Place) -> &Place {
    match &place.kind {
        PlaceKind::Projection(inner, ProjectionElem::Atom(atom)) if atom == "Deref" => {
            place_peel_deref(inner)
        }
        _ => place,
    }
}

fn projection_elem_index_offset(elem: &ProjectionElem) -> Option<Operand> {
    let ProjectionElem::Tagged(v) = elem else {
        return None;
    };
    let offset = v.as_object()?.get("Index")?.get("offset")?;
    serde_json::from_value(offset.clone()).ok()
}

/// Index / PtrMetadata of a whole member or `*member`, with a trailing
/// Deref of the byte element (`rstr.py` `ll_stritem_nonneg`). A
/// `ConstantIndex` is not lowered as an element read (`resolve_place_as`
/// handles tagged `Index` only), so it is not whitelisted: the use taints
/// the component and the array keeps array lowering.
fn place_is_allowed_index_or_len_read(place: &Place, component: &[bool]) -> bool {
    let peeled = place_peel_deref(place);
    match &peeled.kind {
        PlaceKind::Projection(inner, elem) if projection_elem_is_index(elem) => {
            place_is_member_whole(inner, component)
        }
        PlaceKind::Projection(inner, ProjectionElem::Atom(atom)) if atom == "PtrMetadata" => {
            place_is_member_whole(inner, component)
        }
        _ => false,
    }
}

fn place_index_offsets_disallowed(place: &Place, component: &[bool]) -> bool {
    let mut current = place;
    loop {
        match &current.kind {
            PlaceKind::Projection(inner, elem) => {
                if let Some(offset) = projection_elem_index_offset(elem)
                    && operand_has_disallowed_member_use(&offset, component)
                {
                    return true;
                }
                current = inner;
            }
            _ => return false,
        }
    }
}

fn place_has_disallowed_member_use(place: &Place, component: &[bool]) -> bool {
    if place_index_offsets_disallowed(place, component) {
        return true;
    }
    if place_is_allowed_index_or_len_read(place, component) {
        return false;
    }
    place_mentions_member_storage(place, component)
}

fn operand_has_disallowed_member_use(op: &Operand, component: &[bool]) -> bool {
    match op {
        Operand::Const(_) => false,
        Operand::Copy(place) | Operand::Move(place) => {
            place_has_disallowed_member_use(place, component)
        }
    }
}

fn unary_op_is_ptr_metadata(kind: &serde_json::Value) -> bool {
    kind.as_str() == Some("PtrMetadata") || kind.get("PtrMetadata").is_some()
}

/// `Len` / UnaryOp `PtrMetadata` of a whole member or `*member` is an
/// allowed length read; any other place through those ops taints.
fn len_place_has_disallowed_member_use(place: &Place, component: &[bool]) -> bool {
    if place_is_member_whole(place, component) {
        false
    } else {
        place_has_disallowed_member_use(place, component)
    }
}

/// Member uses that are not a copy into a member local, an index/Len
/// read, or PtrMetadata of the member. A `&` / `&raw` here is already
/// not an Assign to a member dest (`lltype.py` `_ptr.__setattr__` /
/// `_ptr.__setitem__`).
fn rvalue_has_disallowed_member_use(rvalue: &Rvalue, component: &[bool]) -> bool {
    match rvalue {
        Rvalue::Use(op, _) | Rvalue::Cast(_, op, _) | Rvalue::ShallowInitBox(op, _) => {
            operand_has_disallowed_member_use(op, component)
        }
        Rvalue::UnaryOp(kind, op) if unary_op_is_ptr_metadata(kind) => match op {
            Operand::Copy(place) | Operand::Move(place) => {
                len_place_has_disallowed_member_use(place, component)
            }
            Operand::Const(_) => false,
        },
        Rvalue::UnaryOp(_, op) => operand_has_disallowed_member_use(op, component),
        Rvalue::BinaryOp(_, lhs, rhs) => {
            operand_has_disallowed_member_use(lhs, component)
                || operand_has_disallowed_member_use(rhs, component)
        }
        Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. } => {
            place_mentions_member_storage(place, component)
                || place_index_offsets_disallowed(place, component)
        }
        Rvalue::Aggregate(_, ops) => ops
            .iter()
            .any(|op| operand_has_disallowed_member_use(op, component)),
        Rvalue::Discriminant(place) => place_has_disallowed_member_use(place, component),
        Rvalue::Len(place) => len_place_has_disallowed_member_use(place, component),
        Rvalue::Repeat { operand, .. } => operand_has_disallowed_member_use(operand, component),
        Rvalue::NullaryOp(_, _) | Rvalue::Unknown => false,
    }
}

fn assign_is_allowed_member_copy(
    llbc: &Llbc,
    dest: &Place,
    rvalue: &Rvalue,
    component: &[bool],
) -> bool {
    let PlaceKind::Local(dest_local) = dest.kind else {
        return false;
    };
    if !component.get(dest_local as usize).copied().unwrap_or(false) {
        return false;
    }
    const_u8_array_aggregate_text(llbc, rvalue, &dest.ty).is_some()
        || rvalue_copies_const_byte_str(llbc, rvalue, &dest.ty, component)
}

fn const_byte_str_component_tainted(
    body: &Unstructured,
    llbc: &Llbc,
    forward: &[bool],
    component: &[bool],
    mutably_borrowed: &[usize],
    projected: &bit_set::BitSet,
    multi: &std::collections::HashSet<usize>,
) -> bool {
    let n = component.len();
    for local in 0..n {
        if !component[local] {
            continue;
        }
        if mutably_borrowed.contains(&local)
            || projected.contains(local)
            || multi.contains(&local)
            || is_parameter_local(body, local)
        {
            return true;
        }
    }
    for (bb_idx, bb) in body.body().iter().enumerate() {
        if !forward.get(bb_idx).copied().unwrap_or(false) {
            continue;
        }
        for st in &bb.statements {
            match st.stmt_kind_ref() {
                Ok(StmtKind::Assign(dest, rvalue)) => {
                    if place_index_offsets_disallowed(dest, component) {
                        return true;
                    }
                    if let PlaceKind::Local(dest_local) = dest.kind {
                        let dest_local = dest_local as usize;
                        if component.get(dest_local).copied().unwrap_or(false)
                            && !assign_is_allowed_member_copy(llbc, dest, rvalue, component)
                        {
                            return true;
                        }
                    }
                    if assign_is_allowed_member_copy(llbc, dest, rvalue, component) {
                        continue;
                    }
                    if rvalue_has_disallowed_member_use(rvalue, component) {
                        return true;
                    }
                }
                Ok(StmtKind::Assert(assert)) => {
                    if operand_has_disallowed_member_use(&assert.cond, component) {
                        return true;
                    }
                }
                Ok(
                    StmtKind::StorageLive(_)
                    | StmtKind::StorageDead(_)
                    | StmtKind::PlaceMention(_)
                    | StmtKind::Borrowck(_)
                    | StmtKind::Unknown,
                ) => {}
                Err(_) => {}
            }
        }
        match bb.term_ref(llbc) {
            Ok(TermKind::Call { call, .. }) => {
                if place_index_offsets_disallowed(&call.dest, component) {
                    return true;
                }
                if let PlaceKind::Local(dest) = call.dest.kind
                    && component.get(dest as usize).copied().unwrap_or(false)
                {
                    return true;
                }
                // A comparison with a `[u8]` slice reads the characters and
                // keeps nothing (`rstr.py` `ll_streq`).
                let compares_slice = matches!(
                    &call.func,
                    CallFunc::Regular(reg) if u8_slice_eq_call(reg, &call.args, llbc).is_some()
                );
                if !compares_slice
                    && call
                        .args
                        .iter()
                        .any(|op| operand_has_disallowed_member_use(op, component))
                {
                    return true;
                }
            }
            Ok(TermKind::Switch { discr, .. }) => {
                if operand_has_disallowed_member_use(discr, component) {
                    return true;
                }
            }
            Ok(TermKind::Assert { assert, .. }) => {
                if operand_has_disallowed_member_use(&assert.cond, component) {
                    return true;
                }
            }
            Ok(TermKind::Return) => {
                if component.first().copied().unwrap_or(false) {
                    return true;
                }
            }
            Ok(TermKind::Drop { .. })
            | Ok(TermKind::Goto { .. })
            | Ok(TermKind::UnwindResume)
            | Ok(TermKind::UnwindTerminate)
            | Ok(TermKind::Abort(_))
            | Ok(TermKind::Panic { .. })
            | Ok(TermKind::UndefinedBehavior)
            | Ok(TermKind::Unknown)
            | Err(_) => {}
        }
    }
    false
}

/// Locals defined by a const `[u8; N]` byte-string aggregate, plus every
/// local that receives a Use / Ref / RawPtr / `*local` copy of a member,
/// or a `UnaryOp`/`Rvalue::Cast` whose operator is `{"Cast": ...}` and
/// whose dest type still has element type `u8`. The Unsize dest of
/// `&[u8; N]` as `&[u8]` is included so it does not take a window length
/// shadow. A Cast to a non-`u8` element type, and `Not` / `Neg` /
/// `PtrMetadata`, are not copies (`rptr.py` `PtrRepr.rtype_getitem`).
///
/// Promotion is decided for the whole copy-component before lowering: if
/// any member is mutably borrowed, has a projected store, is assigned
/// more than once, is the destination of a non-member copy, or has a
/// use that is not a member copy / index / Len / PtrMetadata read (a
/// field store, a Call argument other than a comparison with a `[u8]`
/// slice ([`u8_slice_eq_call`]), an Aggregate operand, a ConstantIndex,
/// a Return of the member), no member is marked (`rstr.py`
/// `AbstractStringRepr`; `lltype.py` `_ptr.__setattr__` / `_ptr.__setitem__`;
/// `framestate.py` `FrameState.union`). A value that may meet array
/// storage is never a Constant string.
pub(in crate::front::mir) fn const_byte_str_view_locals(
    body: &Unstructured,
    llbc: &Llbc,
) -> Vec<bool> {
    let n = body.locals.locals.len();
    let forward = forward_reachable_mask(llbc, body);
    let mut is_root = vec![false; n];
    let mut recv: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (bb_idx, bb) in body.body().iter().enumerate() {
        if !forward.get(bb_idx).copied().unwrap_or(false) {
            continue;
        }
        for st in &bb.statements {
            let Ok(StmtKind::Assign(place, rvalue)) = st.stmt_kind_ref() else {
                continue;
            };
            let PlaceKind::Local(dest) = place.kind else {
                continue;
            };
            let dest = dest as usize;
            if dest >= n {
                continue;
            }
            if const_u8_array_aggregate_text(llbc, rvalue, &place.ty).is_some() {
                is_root[dest] = true;
            }
            if let Some(src) = rvalue_copy_source_local(llbc, rvalue, &place.ty)
                && src < n
                && !recv[src].contains(&dest)
            {
                recv[src].push(dest);
            }
        }
    }
    let mutably_borrowed = compute_mutably_borrowed_locals(llbc, body);
    let projected = compute_projected_store_roots(llbc, body, &forward);
    let multi = compute_multi_assigned_locals(llbc, body);
    let mut clean = vec![false; n];
    let mut tainted = vec![false; n];
    for root in 0..n {
        if !is_root[root] {
            continue;
        }
        let mut component = vec![false; n];
        let mut work = vec![root];
        component[root] = true;
        let mut i = 0;
        while i < work.len() {
            let cur = work[i];
            for &dest in &recv[cur] {
                if dest < n && !component[dest] {
                    component[dest] = true;
                    work.push(dest);
                }
            }
            i += 1;
        }
        if const_byte_str_component_tainted(
            body,
            llbc,
            &forward,
            &component,
            &mutably_borrowed,
            &projected,
            &multi,
        ) {
            for local in 0..n {
                if component[local] {
                    tainted[local] = true;
                }
            }
        } else {
            for local in 0..n {
                if component[local] {
                    clean[local] = true;
                }
            }
        }
    }
    let mut mark = vec![false; n];
    for local in 0..n {
        mark[local] = clean[local] && !tainted[local];
    }
    mark
}

impl<'a> Lowering<'a> {
    /// Dest is in the const-byte-string census: its copy-component is
    /// single-assignment and immutable (`rstr.py` `AbstractStringRepr`).
    pub(in crate::front::mir) fn dest_is_const_str_storage(&self, dest_local: usize) -> bool {
        self.const_byte_str_locals
            .get(dest_local)
            .copied()
            .unwrap_or(false)
    }

    /// Bind dest as the Constant string `text`.
    /// `rstr.py` `AbstractStringRepr.rtype_getitem` / `ll_stritem_nonneg`;
    /// `descr_repr` indexes that Constant with a variable nibble.
    /// Dest must be in the census.
    pub(in crate::front::mir) fn bind_const_u8_array_str(
        &mut self,
        mir_bb: usize,
        dest_local: usize,
        text: &str,
    ) {
        if !self.dest_is_const_str_storage(dest_local) {
            return;
        }
        let bb_id = self.emit_bb(mir_bb);
        let var = emit_str_const(&mut self.graph, bb_id, text);
        if !self.string_byte_view_locals.contains(&dest_local) {
            self.string_byte_view_locals.push(dest_local);
        }
        self.local_var[dest_local] = Some(LocalValue::One(var));
        self.positional_aggregate_locals.remove(&dest_local);
    }

    /// Whole-local or Deref-of-local of a const `[u8; N]` STR view.
    /// Index / Field projections are getitem, not an alias of the Constant
    /// (`rstr.py` `ll_stritem_nonneg`).
    pub(in crate::front::mir) fn place_const_byte_str_alias(&self, place: &Place) -> Option<usize> {
        match &place.kind {
            PlaceKind::Local(i) => {
                let i = *i as usize;
                self.const_byte_str_locals
                    .get(i)
                    .copied()
                    .unwrap_or(false)
                    .then_some(i)
            }
            PlaceKind::Projection(inner, ProjectionElem::Atom(atom)) if atom == "Deref" => {
                self.place_const_byte_str_alias(inner)
            }
            _ => None,
        }
    }

    /// Source local of a Ref / Use / Unsize copy of a const byte-string STR.
    pub(in crate::front::mir) fn const_byte_str_alias_source(
        &self,
        rvalue: &Rvalue,
    ) -> Option<usize> {
        match rvalue {
            Rvalue::Use(op, _) | Rvalue::Cast(_, op, _) => match op {
                Operand::Copy(place) | Operand::Move(place) => {
                    self.place_const_byte_str_alias(place)
                }
                Operand::Const(_) => None,
            },
            Rvalue::UnaryOp(kind, op) if unary_op_is_cast(kind) => match op {
                Operand::Copy(place) | Operand::Move(place) => {
                    self.place_const_byte_str_alias(place)
                }
                Operand::Const(_) => None,
            },
            Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. } => {
                self.place_const_byte_str_alias(place)
            }
            _ => None,
        }
    }

    /// Alias dest to the bound Constant string `src`.
    /// `rstr.py` `ll_stritem_nonneg`; `&s` of a Constant string is that string.
    /// Dest must be in the census: a member of a tainted copy-component
    /// keeps array lowering (`lltype.py` `_ptr.__setitem__`).
    pub(in crate::front::mir) fn alias_const_byte_str_view(
        &mut self,
        dest_local: usize,
        src: usize,
    ) -> bool {
        if !self.dest_is_const_str_storage(dest_local) {
            return false;
        }
        let Some(value) = self.local_var.get(src).cloned().flatten() else {
            return false;
        };
        self.local_var[dest_local] = Some(value);
        if !self.string_byte_view_locals.contains(&dest_local) {
            self.string_byte_view_locals.push(dest_local);
        }
        self.positional_aggregate_locals.remove(&dest_local);
        true
    }
}

/// Whole-local copy component of `start` (undirected).
fn vec_literal_box_aliases(llbc: &Llbc, body: &Unstructured, start: usize) -> Vec<usize> {
    let forward = forward_reachable_mask(llbc, body);
    let mut edges: Vec<(usize, usize)> = Vec::new();
    for (bb_idx, bb) in body.body().iter().enumerate() {
        if !forward[bb_idx] {
            continue;
        }
        for stmt in &bb.statements {
            let Ok(StmtKind::Assign(place, rvalue)) = stmt.stmt_kind_ref() else {
                continue;
            };
            let PlaceKind::Local(dst) = place.kind else {
                continue;
            };
            let Some(src) = whole_local_copy_source(rvalue) else {
                continue;
            };
            edges.push((dst as usize, src));
        }
    }
    let mut alias = vec![start];
    let mut i = 0;
    while i < alias.len() {
        let cur = alias[i];
        for &(a, b) in &edges {
            let other = if a == cur {
                b
            } else if b == cur {
                a
            } else {
                continue;
            };
            if !alias.contains(&other) {
                alias.push(other);
            }
        }
        i += 1;
    }
    alias
}

fn call_path_segments(reg: &RegularCall, llbc: &Llbc) -> Option<Vec<String>> {
    Some(
        regular_call_name_path(reg, llbc)?
            .split("::")
            .map(str::to_string)
            .collect(),
    )
}

/// `vec![e0, …, eN-1]` cluster: Array operands and the item kind of the
/// `box_assume_init_into_vec_unsafe` destination `Vec`.
pub(in crate::front::mir) struct VecLiteralCluster<'a> {
    pub operands: &'a [Operand],
    pub item_kind: majit_ir::rvec::VecItemKind,
}

/// `vec![e0, …, eN-1]`: `new_uninit<[T; N]>` whose only uses are the Array
/// store into `(*box).Field(_,1).Field(_,0)` and the move into
/// `box_assume_init_into_vec_unsafe`. `rlist.py` `rtype_newlist` /
/// `ll_newlist` + `ll_setitem_fast`; the 2026-09-27 raw-repr decision.
pub(in crate::front::mir) fn vec_literal_cluster<'a>(
    llbc: &Llbc,
    body: &'a Unstructured,
    into_vec_arg: usize,
) -> Option<VecLiteralCluster<'a>> {
    let alias = vec_literal_box_aliases(llbc, body, into_vec_arg);
    let forward = forward_reachable_mask(llbc, body);
    let mut saw_new_uninit = false;
    let mut array_ops: Option<&[Operand]> = None;
    let mut into_vec_dest: Option<&TyRef> = None;
    for (bb_idx, bb) in body.body().iter().enumerate() {
        if !forward[bb_idx] {
            continue;
        }
        for stmt in &bb.statements {
            let Ok(kind) = stmt.stmt_kind_ref() else {
                continue;
            };
            match kind {
                StmtKind::StorageLive(_)
                | StmtKind::StorageDead(_)
                | StmtKind::Borrowck(_)
                | StmtKind::PlaceMention(_)
                | StmtKind::Unknown => {}
                StmtKind::Assert(assert) => {
                    if operand_mentions_alias(&assert.cond, &alias) {
                        return None;
                    }
                }
                StmtKind::Assign(place, rvalue) => {
                    if rvalue_is_alias_copy(rvalue, &alias)
                        && matches!(place.kind, PlaceKind::Local(_))
                    {
                        continue;
                    }
                    if let Some(box_local) = vec_literal_uninit_array_place(place)
                        && alias.contains(&box_local)
                    {
                        let Some(ops) = array_aggregate_operands(rvalue) else {
                            return None;
                        };
                        if array_ops.is_some() {
                            return None;
                        }
                        array_ops = Some(ops);
                        continue;
                    }
                    if rvalue_mentions_alias(rvalue, &alias)
                        || (place_root_in_alias(place, &alias)
                            && !matches!(place.kind, PlaceKind::Local(_)))
                    {
                        return None;
                    }
                    if matches!(place.kind, PlaceKind::Local(dst) if alias.contains(&(dst as usize)))
                    {
                        return None;
                    }
                }
            }
        }
        let Ok(term) = bb.term_ref(llbc) else {
            continue;
        };
        match term {
            TermKind::Call { call, .. } => {
                if let PlaceKind::Local(dst) = call.dest.kind
                    && alias.contains(&(dst as usize))
                    && call.args.is_empty()
                    && let CallFunc::Regular(reg) = &call.func
                    && let Some(segs) = call_path_segments(reg, llbc)
                    && is_mir_box_new_uninit_segments(&segs)
                {
                    if saw_new_uninit {
                        return None;
                    }
                    saw_new_uninit = true;
                    continue;
                }
                let into_vec_here = call.args.len() == 1
                    && operand_local(Some(&call.args[0]))
                        .is_some_and(|local| alias.contains(&local))
                    && matches!(&call.func, CallFunc::Regular(reg)
                        if call_path_segments(reg, llbc)
                            .is_some_and(|segs| is_box_assume_init_into_vec_unsafe_path(&segs)));
                if into_vec_here {
                    if into_vec_dest.is_some() {
                        return None;
                    }
                    into_vec_dest = Some(&call.dest.ty);
                    continue;
                }
                if call
                    .args
                    .iter()
                    .any(|op| operand_mentions_alias(op, &alias))
                    || place_root_in_alias(&call.dest, &alias)
                    || matches!(
                        &call.func,
                        CallFunc::Dynamic(op, _) if operand_mentions_alias(op, &alias)
                    )
                {
                    return None;
                }
            }
            TermKind::Drop { place, .. } => {
                if place_root_in_alias(place, &alias) && !matches!(place.kind, PlaceKind::Local(_))
                {
                    return None;
                }
            }
            TermKind::Switch { discr, .. } => {
                if operand_mentions_alias(discr, &alias) {
                    return None;
                }
            }
            TermKind::Assert { assert, .. } => {
                if operand_mentions_alias(&assert.cond, &alias) {
                    return None;
                }
            }
            TermKind::Return
            | TermKind::UnwindResume
            | TermKind::UnwindTerminate
            | TermKind::Abort(_)
            | TermKind::Panic { .. }
            | TermKind::UndefinedBehavior
            | TermKind::Goto { .. }
            | TermKind::Unknown => {}
        }
    }
    if !saw_new_uninit {
        return None;
    }
    let item_kind = tyref_rust_vec_item_kind(into_vec_dest?, llbc)?;
    Some(VecLiteralCluster {
        operands: array_ops?,
        item_kind,
    })
}

/// Kind-independent `ll_items`: the header's buffer pointer word, for a
/// `Vec<T>` whose item is not one word (`ll_vec_as_ptr`). The call site
/// converts the Vec with `cast_ptr_to_int` then `r_uint` before this
/// helper (`pair_rustvec_integer_convert_from_to`). Byte items wrap the
/// integer result with `cast_int_to_ptr(CCHARP)` (`rlist.py` `ll_items`,
/// `rgc.py` `ll_nonmovable_raw_ptr_for_resizable_list`).
pub(in crate::front::mir) fn rust_vec_as_ptr_helper_segments() -> Vec<String> {
    majit_ir::rvec::RVEC_MODULE
        .split("::")
        .chain(std::iter::once("ll_vec_as_ptr"))
        .map(str::to_string)
        .collect()
}

/// Kind-independent `ll_length`: the header's length word, for a
/// `Vec<T>` whose item is not one word (`ll_vec_as_len`). Twin of
/// [`rust_vec_as_ptr_helper_segments`]. `RustVecRepr::rtype_len`
/// `kind.is_none()` is `getfield "len"` (`rrustvec.rs`); this helper
/// reads `VEC_LEN_WORD` (`rlist.py` `ll_length`).
pub(in crate::front::mir) fn rust_vec_as_len_helper_segments() -> Vec<String> {
    majit_ir::rvec::RVEC_MODULE
        .split("::")
        .chain(std::iter::once("ll_vec_as_len"))
        .map(str::to_string)
        .collect()
}

#[cfg(test)]
mod tests;
