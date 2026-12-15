//! Statement / rvalue / place → SpaceOperation (`rpython/flowspace/operation.py`).

use super::desugar::std_call::{ItemInteriorWords, tyrefs_equal};
use super::*;

/// Low-level word of one `GcArray` ITEM field (`rordereddict.py`
/// `DICTENTRY`; `lltype.py` `Struct` inlined in `GcArray`).
///
/// `field_row_lltype` stores the internal word. `rdict.py` `recast_key`
/// / `recast_value` (`llops.convertvar`) is written at the read or the
/// store (`annlowlevel.py`).
pub(in crate::front::mir) enum ItemFieldWord {
    /// `rstr.STRPTR`. A read is `getfield` then `hlstr` (`HLStrEntry`):
    /// `SomePtr.getattr` (`lltype.py`) of the field stays `SomePtr`.
    /// A store is `llstr` then `setfield` (`LLStrEntry`).
    Str,
    /// `llmemory.GCREF`. Read is `cast_gcref_to_instance` through
    /// `cast_instance`; store is `cast_instance_to_gcref`.
    GcRef { class_root: String },
    /// `rclass.OBJECTPTR`. Read is `cast_base_ptr_to_instance`; store
    /// is `cast_instance_to_base_ptr`.
    ObjectPtr { class_root: String },
}

/// Whether `&place` / `&raw place` is the field's address, and whether
/// the FieldRead must restamp as a raw-enum address (`Int`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::front::mir) enum BorrowAddress {
    /// The borrow aliases the referent value.
    None,
    /// Projection borrow: `taken_by_address` on the FieldRead.
    Field,
    /// Result `&T` is a raw address and the owner is a raw-address Deref:
    /// restamp the FieldRead as Int (`BufferView::backing`).
    RawEnumField,
}

/// How a function `Input` becomes `rffi.py` `CCHARP`, from the declared
/// type of the MIR parameter it was built from (`lltype.py`
/// `ann_cast_int_to_ptr` / `ll2ctypes.py` `ForceCastEntry`). An expanded
/// length word is always an integer; a `u8` slice data word is already
/// `CCHARP`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::front::mir) enum InputCcharpKind {
    /// Declared raw `*u8`: the value already is `Ptr(Array(Char))`.
    AlreadyCcharp,
    /// Declared raw pointer to another pointee: one `rffi.cast`.
    ForceCast,
    /// Declared integer or a reference to one: `cast_int_to_ptr`.
    CastIntToPtr,
}

/// Local under zero or more `Field(k)` projections (`pair.1`, `pair.1.0`).
/// Index / Deref / anything else is `None`.
fn field_chain_root_local(place: &Place) -> Option<usize> {
    let mut cur = place;
    for _ in 0..32 {
        match &cur.kind {
            PlaceKind::Local(i) => return Some(*i as usize),
            PlaceKind::Projection(inner, ProjectionElem::Tagged(elem))
                if elem.get("Field").is_some() =>
            {
                cur = inner;
            }
            _ => return None,
        }
    }
    None
}

/// Destination local of a carrier assignment: the local the place
/// projects from, or the MutRef cell behind `*p`.
/// `flowcontext.py` `STORE_FAST` names that one local.
fn error_carrier_place_dest_local(place: &Place) -> Option<usize> {
    match &place.kind {
        PlaceKind::Local(i) => Some(*i as usize),
        PlaceKind::Projection(inner, ProjectionElem::Atom(name)) if name == "Deref" => {
            match &inner.kind {
                PlaceKind::Local(i) => Some(*i as usize),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Copy / reborrow of an InteriorPtr local: `q = p`, `&p`, `&*p`.
pub(in crate::front::mir) fn interior_alias_source_local(rvalue: &Rvalue) -> Option<usize> {
    match rvalue {
        Rvalue::Use(Operand::Copy(src) | Operand::Move(src), _) => match &src.kind {
            PlaceKind::Local(i) => Some(*i as usize),
            _ => None,
        },
        Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. } => match &place.kind {
            PlaceKind::Local(i) => Some(*i as usize),
            PlaceKind::Projection(inner, ProjectionElem::Atom(name)) if name == "Deref" => {
                match inner.kind {
                    PlaceKind::Local(i) => Some(i as usize),
                    _ => None,
                }
            }
            _ => None,
        },
        _ => None,
    }
}

/// `&mut *x` / `&mut *x.k`: Deref of a Local or of a Field chain.
fn deref_field_chain_root_local(place: &Place) -> Option<usize> {
    if let Some(local) = deref_write_base_local(place) {
        return Some(local);
    }
    let PlaceKind::Projection(inner, ProjectionElem::Atom(s)) = &place.kind else {
        return None;
    };
    if s != "Deref" {
        return None;
    }
    field_chain_root_local(inner)
}

fn call_regular_name_path(call: &CallPayload, llbc: &Llbc) -> Option<String> {
    let CallFunc::Regular(reg) = &call.func else {
        return None;
    };
    regular_call_name_path(reg, llbc)
}

fn path_is_option_or_result_unwrap_or_expect(path: &str) -> bool {
    is_core_option_method(path, "unwrap")
        || is_core_option_method(path, "expect")
        || is_core_result_method(path, "unwrap")
        || is_core_result_method(path, "expect")
}

/// Allocation that `try_lower_interior_aggregate_ptr_write` may drop
/// when moving stores (`is_fresh_aggregate_ctor`, plus `New` /
/// `NewWithVtable` from `scalar_replace_named_struct_aggregates`).
fn is_interior_ptr_write_aggregate_alloc(kind: &OpKind) -> bool {
    matches!(kind, OpKind::New { .. } | OpKind::NewWithVtable { .. })
        || crate::model::is_fresh_aggregate_ctor(kind)
}

fn interior_ptr_write_aggregate_has_alloc(graph: &FunctionGraph, aggregate: &Variable) -> bool {
    graph
        .blocks
        .iter()
        .flat_map(|block| &block.operations)
        .any(|op| {
            op.result.as_ref() == Some(aggregate) && is_interior_ptr_write_aggregate_alloc(&op.kind)
        })
}

/// `FieldWrite`s of `aggregate` already in `operations` (the current
/// emit block, before this `ptr::write`).
fn field_writes_of_aggregate(
    operations: &[SpaceOperation],
    aggregate: &Variable,
) -> Vec<(FieldDescriptor, LinkArg, ValueType)> {
    operations
        .iter()
        .filter_map(|op| match &op.kind {
            OpKind::FieldWrite {
                base,
                field,
                value,
                ty,
            } if base == aggregate => Some((field.clone(), value.clone(), ty.clone())),
            _ => None,
        })
        .collect()
}

/// Exactly one `FieldWrite` named `name`, or `Ok(None)` when none.
/// Two or more is `Err`: a later store is not a unique initializer
/// (`malloc.py` `BaseMallocRemover._try_inline_malloc`).
fn unique_named_store(
    stores: &[(FieldDescriptor, LinkArg, ValueType)],
    name: &str,
) -> Result<Option<(FieldDescriptor, LinkArg, ValueType)>, ()> {
    let mut found = None;
    for store in stores {
        if store.0.name == name {
            if found.is_some() {
                return Err(());
            }
            found = Some(store.clone());
        }
    }
    Ok(found)
}

/// One-word ITEM leaf: a primitive scalar, or a pointer word (`lltype.Ptr`).
/// A by-value struct paints `Ref` and is not this (`InteriorPtrRepr.rtype_setattr`
/// refuses `lltype.ContainerType`).
fn interior_item_field_is_one_word_leaf(ty: &ValueType, field_ty: &TyRef, llbc: &Llbc) -> bool {
    match ty {
        ValueType::Int
        | ValueType::Unsigned
        | ValueType::Bool
        | ValueType::Float
        | ValueType::SingleFloat
        | ValueType::Int128
        | ValueType::UInt128
        | ValueType::Str
        | ValueType::StringBuilder => true,
        _ => tyref_node(field_ty, llbc)
            .and_then(|n| strip_ty_indirections(n, llbc))
            .and_then(|node| node.as_object())
            .is_some_and(|o| o.contains_key("Ref") || o.contains_key("RawPtr")),
    }
}

fn interior_leaf_is_void(ty: &ValueType) -> bool {
    matches!(ty, ValueType::Void)
}

/// Stored operand of each ITEM leaf in `layout` order
/// (`malloc.py` `BaseMallocRemover._try_inline_malloc`).
///
/// Every leaf has exactly one `FieldWrite` in `operations`: on the
/// aggregate itself, or (for an inlined struct field) on the unique
/// stored inner value. A partial set of leaf stores is refused. Every
/// aggregate `FieldWrite` must be one of those initializers.
/// Void fields are not in `layout` (`lltype.py` `Struct._names_without_voids`).
///
/// Inner objects collected in the second tuple slot still need the
/// same lifetime proof as the outer aggregate before their stores
/// may be forwarded.
fn ordered_interior_leaf_stores(
    layout: &[(FieldDescriptor, ValueType, TyRef)],
    operations: &[SpaceOperation],
    aggregate: &Variable,
    expand_inline_struct: &dyn Fn(&FieldDescriptor, &TyRef) -> crate::model::InlineFieldShape,
) -> Option<(
    Vec<(FieldDescriptor, LinkArg, ValueType)>,
    Vec<(Variable, String)>,
)> {
    let stores = field_writes_of_aggregate(operations, aggregate);
    let mut ordered = Vec::new();
    let mut used = Vec::new();
    let mut inner_objects = Vec::new();
    for (field, ty, field_ty) in layout {
        if interior_leaf_is_void(ty) {
            continue;
        }
        match expand_inline_struct(field, field_ty) {
            crate::model::InlineFieldShape::Inline(expansion) => {
                let at_offset_zero = expansion.offset_zero?;
                let mut from_agg = Vec::new();
                let mut any_leaf = false;
                let mut missing_leaf = false;
                for leaf in &expansion.leaves {
                    if interior_leaf_is_void(&leaf.ty) {
                        continue;
                    }
                    let desc = crate::model::container_leaf_descriptor(field, at_offset_zero, leaf);
                    match unique_named_store(&stores, &desc.name).ok()? {
                        Some(store) => {
                            any_leaf = true;
                            from_agg.push((desc, store.1, leaf.ty.clone()));
                        }
                        None => missing_leaf = true,
                    }
                }
                if any_leaf && missing_leaf {
                    return None;
                }
                if any_leaf {
                    for (desc, _, _) in &from_agg {
                        used.push(desc.name.clone());
                    }
                    ordered.extend(from_agg);
                    continue;
                }
                let container = unique_named_store(&stores, &field.name).ok()??;
                used.push(field.name.clone());
                let inner = container.1.as_variable()?.clone();
                let inner_stores = field_writes_of_aggregate(operations, &inner);
                for leaf in &expansion.leaves {
                    if interior_leaf_is_void(&leaf.ty) {
                        continue;
                    }
                    let store = unique_named_store(&inner_stores, &leaf.field.name).ok()??;
                    ordered.push((
                        crate::model::container_leaf_descriptor(field, at_offset_zero, leaf),
                        store.1,
                        leaf.ty.clone(),
                    ));
                }
                for (store_field, _, _) in &inner_stores {
                    if !expansion
                        .leaves
                        .iter()
                        .any(|leaf| leaf.field.name == store_field.name)
                    {
                        return None;
                    }
                }
                inner_objects.push((inner, field.name.clone()));
            }
            crate::model::InlineFieldShape::NotInline | crate::model::InlineFieldShape::Unknown => {
                let store = unique_named_store(&stores, &field.name).ok()??;
                used.push(field.name.clone());
                ordered.push((store.0, store.1, ty.clone()));
            }
        }
    }
    for (field, _, _) in &stores {
        if !used.iter().any(|name| name == &field.name) {
            return None;
        }
    }
    Some((ordered, inner_objects))
}

/// True when `aggregate` appears as an op operand or link arg other
/// than `FieldWrite.base` of its own stores.
///
/// `allowed_container_store` is the one extra use an inlined inner
/// object may have: `FieldWrite(outer, field, inner)` (`malloc.py`
/// `BaseMallocRemover._try_inline_malloc`). The outer aggregate
/// passes `None`.
fn graph_uses_aggregate_besides_field_stores(
    graph: &FunctionGraph,
    aggregate: &Variable,
    allowed_container_store: Option<(&Variable, &str)>,
) -> bool {
    let mut seen_container_store = false;
    for block in &graph.blocks {
        for op in &block.operations {
            if let OpKind::FieldWrite {
                base, field, value, ..
            } = &op.kind
            {
                if base == aggregate {
                    if value.as_variable() == Some(aggregate) {
                        return true;
                    }
                    continue;
                }
                if let Some((outer, name)) = allowed_container_store
                    && base == outer
                    && field.name == name
                    && value.as_variable() == Some(aggregate)
                {
                    if seen_container_store {
                        return true;
                    }
                    seen_container_store = true;
                    continue;
                }
            }
            if crate::inline::op_variable_refs(&op.kind)
                .iter()
                .any(|var| var == aggregate)
            {
                return true;
            }
        }
        match &block.exitswitch {
            Some(ExitSwitch::Value(var)) if var == aggregate => return true,
            Some(ExitSwitch::Fused { args, .. }) if args.iter().any(|arg| arg == aggregate) => {
                return true;
            }
            Some(ExitSwitch::LastException | ExitSwitch::Value(_) | ExitSwitch::Fused { .. })
            | None => {}
        }
        for link in &block.exits {
            if link
                .args
                .iter()
                .any(|arg| arg.as_variable() == Some(aggregate))
            {
                return true;
            }
            if link.last_exception.as_ref().and_then(LinkArg::as_variable) == Some(aggregate)
                || link.last_exc_value.as_ref().and_then(LinkArg::as_variable) == Some(aggregate)
            {
                return true;
            }
        }
    }
    false
}

/// Inner object stored as a whole inlined field: same
/// `_try_inline_malloc` lifetime as the outer aggregate, plus the one
/// `FieldWrite(outer, field, inner)` that wraps it.
fn interior_inner_object_is_full_move(
    graph: &FunctionGraph,
    inner: &Variable,
    outer: &Variable,
    container_field: &str,
    link_args: &[Variable],
) -> bool {
    interior_ptr_write_aggregate_has_alloc(graph, inner)
        && !link_args.iter().any(|var| var == inner)
        && !graph_uses_aggregate_besides_field_stores(graph, inner, Some((outer, container_field)))
}

/// ARRAY stored on an interior word's concretetype.
///
/// `Ptr(Array)` is that array. `Ptr(Struct)` from
/// `Ptr._interior_ptr_type_with_index` stores it as the `ptr` field.
fn array_carried_by_concretetype(
    ct: Option<&crate::translator::rtyper::lltypesystem::lltype::LowLevelType>,
) -> Option<crate::translator::rtyper::lltypesystem::lltype::Array> {
    use crate::translator::rtyper::lltypesystem::lltype::{LowLevelType, PtrTarget};
    let ct = ct?;
    match ct {
        LowLevelType::Ptr(p) => match &p.TO {
            PtrTarget::Array(array) => Some(array.clone()),
            PtrTarget::Struct(st) => {
                let LowLevelType::Ptr(inner) = st.getattr_field_type("ptr")? else {
                    return None;
                };
                match &inner.TO {
                    PtrTarget::Array(array) => Some(array.clone()),
                    _ => None,
                }
            }
            _ => None,
        },
        LowLevelType::Array(array) => Some(array.as_ref().clone()),
        _ => None,
    }
}

/// Container lltype of field `field_name` on `previous`.
///
/// `_interior_ptr._expose` builds `_interior_ptr(T, parent, offsets + [name])`
/// where `T = typeOf(val)` is the newly exposed subcontainer.
/// `InteriorPtr.TO` is that `T`. `None` when `previous` is not a `Struct`,
/// the field is missing, or the field type is not a container
/// (`LowLevelType.is_container_type`).
fn exposed_container_field_lltype(
    previous: &crate::translator::rtyper::lltypesystem::lltype::LowLevelType,
    field_name: &str,
) -> Option<crate::translator::rtyper::lltypesystem::lltype::LowLevelType> {
    use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
    let LowLevelType::Struct(struct_t) = previous else {
        return None;
    };
    let field_t = struct_t.getattr_field_type(field_name)?;
    field_t.is_container_type().then_some(field_t)
}

/// `Variable.annotation` when it is `SomeInteriorPtr`
/// (`llannotation.py` `SomeInteriorPtr`). A concretetype hint alone is
/// not this word: item-pointer parameters are stamped
/// `Ptr(Struct(_interior_ptr_type_with_index))` with an empty annotation.
pub(in crate::front::mir) fn annotated_interior(
    var: &Variable,
) -> Option<crate::translator::rtyper::llannotation::SomeInteriorPtr> {
    let cell = var.annotation.borrow();
    match cell.as_deref() {
        Some(crate::annotator::model::SomeValue::InteriorPtr(interior)) => Some(interior.clone()),
        _ => None,
    }
}

/// `InteriorPtr.offsets` contains a `Field` (`InteriorPtrRepr.rtype_getattr`
/// of a `ContainerType`). An index-only word is the item itself.
pub(in crate::front::mir) fn interior_annotation_has_field(var: &Variable) -> bool {
    annotated_interior(var).is_some_and(|interior| {
        interior.ll_ptrtype.offsets.iter().any(|offset| {
            matches!(
                offset,
                crate::translator::rtyper::lltypesystem::lltype::InteriorOffset::Field(_)
            )
        })
    })
}

/// Field names in `InteriorPtr.offsets`, outermost first. `None` when the
/// annotation is missing or names only `Index` offsets.
pub(in crate::front::mir) fn interior_field_offset_names(var: &Variable) -> Option<Vec<String>> {
    let interior = annotated_interior(var)?;
    let mut names = Vec::new();
    for offset in &interior.ll_ptrtype.offsets {
        if let crate::translator::rtyper::lltypesystem::lltype::InteriorOffset::Field(name) = offset
        {
            names.push(name.clone());
        }
    }
    if names.is_empty() { None } else { Some(names) }
}

/// Range cursor of `EnumerateIteratorRepr.rtype_next` (`rrange.py`
/// `ll_getnextindex`). The MIR word is `usize`.
pub(in crate::front::mir) fn stamp_enumerate_counter(var: &Variable) {
    use crate::annotator::model::{SomeInteger, SomeValue};
    if var.annotation.borrow().is_some() {
        return;
    }
    *var.annotation.borrow_mut() = Some(std::rc::Rc::new(SomeValue::Integer(SomeInteger::new(
        false, true,
    ))));
}

/// `FrameState.copy` mints a fresh id and leaves `annotation` unset
/// (`Variable(v)`). A `SomeInteriorPtr` is copied into a new `Rc` so a
/// later longer path does not mutate the predecessor's handle.
pub(in crate::front::mir) fn copy_interior_annotation(from: &Variable, to: &Variable) {
    let Some(ann) = from.annotation.borrow().clone() else {
        return;
    };
    if !matches!(
        ann.as_ref(),
        crate::annotator::model::SomeValue::InteriorPtr(_)
    ) {
        return;
    }
    *to.annotation.borrow_mut() = Some(std::rc::Rc::new(ann.as_ref().clone()));
}

/// `TupleRepr.getitem_internal`: `__pos_N` is the operand `newtuple` stored.
/// The tuple box stays unannotated until the annotator (`NewTuple.consider`);
/// the FieldWrite of that item still names the interior, so `*slot = v`
/// sees `SomeInteriorPtr` (`index_only_interior_word`).
pub(in crate::front::mir) fn stamp_tuple_item_interior_from_write(
    graph: &crate::model::FunctionGraph,
    base: &Variable,
    field_name: &str,
    res: &Variable,
) {
    if !field_name.starts_with("__pos_") {
        return;
    }
    for block in &graph.blocks {
        for op in &block.operations {
            let crate::model::OpKind::FieldWrite {
                base: write_base,
                field,
                value,
                ..
            } = &op.kind
            else {
                continue;
            };
            if write_base != base || field.name != field_name {
                continue;
            }
            let Some(src) = value.as_variable() else {
                continue;
            };
            copy_interior_annotation(src, res);
            if res.annotation.borrow().is_some()
                && let Some(ct) = src.concretetype()
            {
                res.set_concretetype(Some(ct));
            }
            return;
        }
    }
}

/// A merge phi inherits `SomeInteriorPtr` when both predecessors agree
/// (`unionof` of equal annotations). Disagreement leaves it unset.
/// Independent of `concretetype`: the path lives on the annotation.
pub(in crate::front::mir) fn copy_agreed_interior_annotation(
    prev: &crate::model::FrameState,
    ex: &crate::model::FrameState,
    merged: &crate::model::FrameState,
) {
    let n = merged
        .entries
        .len()
        .min(prev.entries.len())
        .min(ex.entries.len());
    for i in 0..n {
        let (Some(dst), Some(a), Some(b)) = (&merged.entries[i], &prev.entries[i], &ex.entries[i])
        else {
            continue;
        };
        if dst.id() == a.id() || dst.id() == b.id() {
            continue;
        }
        let (Some(ann_a), Some(ann_b)) =
            (a.annotation.borrow().clone(), b.annotation.borrow().clone())
        else {
            continue;
        };
        if !matches!(
            ann_a.as_ref(),
            crate::annotator::model::SomeValue::InteriorPtr(_)
        ) {
            continue;
        }
        if ann_a.as_ref() == ann_b.as_ref() {
            *dst.annotation.borrow_mut() = Some(std::rc::Rc::new(ann_a.as_ref().clone()));
        }
    }
}

/// `SomeImpossibleValue` (`annotator/model.py`): this shared `&K` was
/// reached by a non-interior predecessor, so a later edge must not stamp
/// `SomeInteriorPtr` onto a phi the body will read as `Ptr`.
fn stamp_impossible_annotation(var: &Variable) {
    *var.annotation.borrow_mut() = Some(std::rc::Rc::new(
        crate::annotator::model::SomeValue::Impossible,
    ));
}

/// Drop a temporary `SomeImpossibleValue`. The annotator never sees it.
pub(in crate::front::mir) fn clear_impossible_annotation(var: &Variable) {
    let clear = matches!(
        var.annotation.borrow().as_deref(),
        Some(crate::annotator::model::SomeValue::Impossible)
    );
    if clear {
        *var.annotation.borrow_mut() = None;
    }
}

/// Type `tyref_by_value_struct_decl` classifies for `e.field = v`.
///
/// A concrete place type is already that struct. A trait projection is
/// the struct its impl binds (`resolve_trait_assoc_type_value`) only when
/// `v` has the place's type (`tyrefs_equal`); the returned binding is what
/// `heaptracker.py` `all_fielddescrs` flattens. Any other projection stays
/// the place type, so the store is one field (`lltype.py` `_interior_ptr`
/// stores one primitive or pointer).
fn inlined_struct_store_ty<'a>(
    dest_ty: &'a TyRef,
    value_ty: Option<&TyRef>,
    llbc: &Llbc,
) -> std::borrow::Cow<'a, TyRef> {
    let Some(node) = tyref_node(dest_ty, llbc).and_then(|n| strip_ty_indirections(n, llbc)) else {
        return std::borrow::Cow::Borrowed(dest_ty);
    };
    if trait_type_projection_args(node).is_none() {
        return std::borrow::Cow::Borrowed(dest_ty);
    }
    if !value_ty.is_some_and(|value_ty| tyrefs_equal(dest_ty, value_ty)) {
        return std::borrow::Cow::Borrowed(dest_ty);
    }
    match trait_assoc_projection_target(node, llbc) {
        Some(bound) => std::borrow::Cow::Owned(bound),
        None => std::borrow::Cow::Borrowed(dest_ty),
    }
}

fn interior_annotations_equal(a: &Variable, b: &Variable) -> bool {
    let aa = a.annotation.borrow().clone();
    let bb = b.annotation.borrow().clone();
    matches!(
        (aa.as_deref(), bb.as_deref()),
        (
            Some(crate::annotator::model::SomeValue::InteriorPtr(_)),
            Some(crate::annotator::model::SomeValue::InteriorPtr(_))
        )
    ) && aa == bb
}

impl<'a> Lowering<'a> {
    /// `ptr::add` of a named struct pointee.
    ///
    /// Same-body `(*dest).field` value uses record `interior_field_alias` and
    /// leave the dest as the item pointer; the field use emits
    /// `getinteriorfield` / `setinteriorfield` (`rewrite_op_getinteriorfield`).
    /// An element use (`&(*dest).field` / `&mut *dest`) mallocs Interior
    /// `{ptr, index}` (`rptr.py` `pairtype(PtrRepr, IntegerRepr).rtype_getitem`
    /// / `rtype_interior_getitem_malloc`). Field uses through that dest are
    /// `getinteriorfield`. A miss returns `Ok(false)` so `direct_ptradd`
    /// still owns byte, integer, and `sub` offsets. Declines without inserting
    /// the alias when the recovered header has no Variable in this block. A
    /// reborrow temporary `tmp = &*self` that Charon `StorageDead`s before
    /// `ptr::add` is followed to `self`. Whole-entry aliases of the add dest
    /// (`e = &*dest`) get the same [`InteriorFieldAlias`] so `e.f_valid` is
    /// `getinteriorfield`. A pointer that reaches return place `_0`
    /// through whole-local copies and pure `&*p` / `&mut *p` is not
    /// claimed: both sides of the call keep `InteriorPtrRepr`
    /// (`rtype_getitem`, `rtype_getattr`).
    #[allow(clippy::too_many_arguments)]
    pub(in crate::front::mir) fn try_lower_struct_field_ptr_add(
        &mut self,
        mir_bb: usize,
        reg: &RegularCall,
        args: &[Variable],
        arg_locals: &[Option<usize>],
        first_arg_ty: Option<&TyRef>,
        dest_local: usize,
        target: usize,
    ) -> Result<bool, LowerError> {
        let fusion = struct_field_ptr_add_trace(
            reg,
            args.len(),
            arg_locals.first().copied().flatten(),
            first_arg_ty,
            arg_locals.get(1).copied().flatten(),
            dest_local,
            self.body,
            self.llbc,
            self.tombstoned_leaves,
        );
        let elem = if fusion.is_none() {
            struct_elem_ptr_add_trace(
                reg,
                args.len(),
                arg_locals.first().copied().flatten(),
                first_arg_ty,
                arg_locals.get(1).copied().flatten(),
                dest_local,
                self.body,
                self.llbc,
                self.tombstoned_leaves,
            )
        } else {
            None
        };
        let Some(traced) = fusion.as_ref().or(elem.as_ref()) else {
            return Ok(false);
        };
        // Returned item pointer: `InteriorPtrRepr` on the callee and the
        // caller (`rtype_getitem` / `rtype_getattr`). `emit_interior_getitem`
        // would publish `SomeInteriorPtr`, which has no `ptr` field.
        if ptr_add_item_flows_to_return(self.llbc, self.body, dest_local) {
            return Ok(false);
        }
        let Some(alias) = self.struct_ptr_add_alias(mir_bb, args, traced, target)? else {
            return Ok(false);
        };
        if fusion.is_some() {
            // Known parent ARRAY: the result is the Interior word
            // (`InteriorPtrRepr.rtype_getitem` / `emit_item_interior`).
            // Header and index are captured here. A later `(*dest).field`
            // unpacks that word. The registry ARRAY is
            // `gcarray_of_bound_struct_item` (`interior_alias_array`, or
            // `gcarray_item_array_binding` of the dest). No registered
            // ARRAY declines; the local-keyed alias was unused on the
            // real artefacts.
            let dest_ty = self.mir_local_ty(dest_local);
            let array = self.interior_alias_array(&alias).or_else(|| {
                dest_ty
                    .as_ref()
                    .and_then(|ty| self.gcarray_item_array_binding(ty).1)
            });
            let Some((array, item_ty)) = array.zip(dest_ty.as_ref()) else {
                return Ok(false);
            };
            let bb_id = self.emit_bb(mir_bb);
            let header = self.interior_header_base(bb_id, &alias, Some(&array))?;
            let res = self.emit_item_interior(bb_id, header, alias.index_var.clone(), item_ty);
            self.local_var[dest_local] = Some(LocalValue::One(res));
        } else {
            let bb_id = self.emit_bb(mir_bb);
            let array = self.interior_alias_array(&alias);
            let base = self.interior_header_base(bb_id, &alias, array.as_ref())?;
            let mut index = self.realias_operand(Some(alias.index_local), alias.index_var.clone());
            // `hop.inputargs(r_ptr, lltype.Signed)` (`rptr.py`
            // `pairtype(PtrRepr, IntegerRepr).rtype_getitem`).
            if self
                .body
                .locals
                .locals
                .get(alias.index_local)
                .is_some_and(|loc| matches!(self.value_type_of(&loc.ty), ValueType::Unsigned))
            {
                let (kind, signed) = signedness_retype_op(&mut self.graph, index, true);
                self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                    result: Some(signed.clone()),
                    kind,
                });
                index = signed;
            }
            let res = self.emit_interior_getitem(bb_id, base, index, &alias.array_type_id);
            self.interior_elem_locals.insert(dest_local);
            self.interior_field_alias.insert(dest_local, alias.clone());
            for local in &traced.alias_locals {
                self.interior_field_alias.insert(*local, alias.clone());
            }
            self.local_var[dest_local] = Some(LocalValue::One(res));
        }
        let bb_id = self.emit_bb(mir_bb);
        let target_bb = self.block_id[target];
        let link_args = self.edge_args(mir_bb, target)?;
        self.graph.set_goto(bb_id, target_bb, link_args);
        Ok(true)
    }

    /// Recover the GcArray header and index for a traced struct-field
    /// `ptr::add`. `None` when the header has no Variable in this block,
    /// or when a watched local is reassigned on the successor.
    fn struct_ptr_add_alias(
        &mut self,
        mir_bb: usize,
        args: &[Variable],
        traced: &StructFieldPtrAdd,
        target: usize,
    ) -> Result<Option<InteriorFieldAlias>, LowerError> {
        // `realias_operand` reads the local's binding at the field use.
        // A write after `ptr::add` would name a different element or header.
        let watched = match &traced.header {
            TracedPtrAddHeader::EntriesItem { local } => [*local, traced.index_local],
            TracedPtrAddHeader::EntryPtr { recv_local, .. } => [*recv_local, traced.index_local],
        };
        if locals_assigned_reachable(self.body, self.llbc, target, &watched) {
            return Ok(None);
        }
        let index_var = args.get(1).cloned().ok_or_else(|| {
            LowerError::Unsupported(format!(
                "bb{mir_bb}: struct-field ptr::add lost its index operand"
            ))
        })?;
        let header = match &traced.header {
            TracedPtrAddHeader::EntriesItem { local } => {
                let Some((local, var)) = self.recover_interior_header_var(*local) else {
                    return Ok(None);
                };
                InteriorHeader::Local {
                    local,
                    var: var.one()?,
                }
            }
            TracedPtrAddHeader::EntryPtr {
                recv_local,
                recv_ty,
            } => {
                let Some((recv_local, var)) = self.recover_interior_header_var(*recv_local) else {
                    return Ok(None);
                };
                let Some((field, ty)) = self.entries_field_descriptor(recv_ty)? else {
                    return Ok(None);
                };
                InteriorHeader::Entries {
                    recv_local,
                    recv_var: var.one()?,
                    field,
                    ty,
                }
            }
        };
        Ok(Some(InteriorFieldAlias {
            header,
            index_local: traced.index_local,
            index_var,
            array_type_id: traced.array_type_id.clone(),
        }))
    }

    /// Live Variable for a traced interior header local.
    ///
    /// A reborrow temporary `tmp = &*self` that Charon `StorageDead`s
    /// before `ptr::add` peels to `self`. A `Use` copy of the loaded
    /// `*self.entries` peels to that live header
    /// (`rordereddict.py` `_ll_dictnext` / `entries_item_ptr`).
    fn recover_interior_header_var(&self, local: usize) -> Option<(usize, LocalValue)> {
        if let Some(var) = self.local_var.get(local).cloned().flatten() {
            return Some((local, var));
        }
        let src = follow_reborrow_receiver(self.llbc, self.body, local);
        let var = self.local_var.get(src).cloned().flatten()?;
        Some((src, var))
    }

    /// `e = &*add_dest` of a proven interior alias: skip the reborrow so
    /// field uses of `e` emit `getinteriorfield` (`InteriorPtrRepr`).
    fn whole_entry_interior_alias_var(
        &self,
        dest_local: Option<usize>,
        place: &Place,
    ) -> Option<Variable> {
        let dest = dest_local?;
        if !self.interior_field_alias.contains_key(&dest) {
            return None;
        }
        let PlaceKind::Projection(inner, ProjectionElem::Atom(name)) = &place.kind else {
            return None;
        };
        if name != "Deref" {
            return None;
        }
        let PlaceKind::Local(src) = inner.kind else {
            return None;
        };
        let src = src as usize;
        if !self.interior_field_alias.contains_key(&src) {
            return None;
        }
        self.local_var
            .get(src)
            .cloned()
            .flatten()
            .and_then(|value| value.one().ok())
    }

    /// `&*local` / `&mut *local` when `local` already holds a
    /// `SomeInteriorPtr`. The reborrow is that word
    /// (`InteriorPtrRepr.rtype_getattr` returns `hop.inputarg`).
    /// A parameter with only the interior concretetype hint is not.
    fn interior_word_reborrow(&self, place: &Place) -> Option<Variable> {
        let PlaceKind::Projection(inner, ProjectionElem::Atom(name)) = &place.kind else {
            return None;
        };
        if name != "Deref" {
            return None;
        }
        let PlaceKind::Local(local) = inner.kind else {
            return None;
        };
        let var = self.bound_local_var(local as usize)?;
        annotated_interior(&var)?;
        Some(var)
    }

    /// The one word currently bound to `local`, if any.
    pub(in crate::front::mir) fn bound_local_var(&self, local: usize) -> Option<Variable> {
        self.local_var
            .get(local)
            .and_then(Clone::clone)
            .and_then(|value| value.one().ok())
    }

    /// `SomeInteriorPtr` whose offsets are only `Index`
    /// (`emit_item_interior` / a known-ARRAY `ptr::add`).
    pub(in crate::front::mir) fn index_only_interior_word(&self, local: usize) -> Option<Variable> {
        let var = self.bound_local_var(local)?;
        if interior_annotation_has_field(&var) {
            return None;
        }
        annotated_interior(&var)?;
        Some(var)
    }

    /// `*q` of a raw nolength ARRAY of STRUCT (`lltype.py` `_ptr.__getitem__`
    /// / `rptr.py` `PtrRepr.rtype_getitem`). The high-level op is
    /// `getitem(q, Constant(0, Signed))` (`flowspace/operation.py`
    /// `GetItem`); rtyper emits `getarraysubstruct` when the result is not
    /// `InteriorPtrRepr`. A proven interior alias keeps
    /// `getinteriorfield` (`rewrite_op_getinteriorfield`).
    fn try_emit_raw_struct_array_getitem_zero(
        &mut self,
        mir_bb: usize,
        local: usize,
    ) -> Option<Variable> {
        if self.interior_field_alias.contains_key(&local) {
            return None;
        }
        let q = self.local_var.get(local).cloned().flatten()?.one().ok()?;
        let item = raw_nolength_array_struct_item(q.concretetype().as_ref())?;
        let bb_id = self.emit_bb(mir_bb);
        let index = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Signed);
        index.set_concretetype(Some(
            crate::translator::rtyper::lltypesystem::lltype::LowLevelType::Signed,
        ));
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(index.clone()),
            kind: OpKind::ConstInt(0),
        });
        let result_ty = crate::translator::rtyper::lltypesystem::lltype::LowLevelType::Ptr(
            Box::new(crate::translator::rtyper::lltypesystem::lltype::Ptr {
                TO: crate::translator::rtyper::lltypesystem::lltype::PtrTarget::Struct(
                    item.clone(),
                ),
            }),
        );
        let loaded = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Signed);
        loaded.set_concretetype(Some(result_ty));
        let array = crate::translator::rtyper::lltypesystem::rffi::CArray(
            crate::translator::rtyper::lltypesystem::lltype::LowLevelType::Struct(Box::new(item)),
        );
        let array_type_id = Some(crate::codewriter::call::array_type_id_of_lltype(&array));
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(loaded.clone()),
            kind: OpKind::ArrayRead {
                base: q,
                index,
                item_ty: ValueType::Int,
                array_type_id,
                array: Some(array),
                nolength: true,
                gckind: crate::model::ArrayGcKind::Raw,
                pure: false,
                taken_by_address: false,
            },
        });
        Some(loaded)
    }

    /// A field whose lowered type is Void (`()`, empty tuple, field-less
    /// struct, `tyref_is_void_zst`). `Struct._names_without_voids`
    /// (`lltype.py`) drops it; `rewrite_op_getfield` (`jtransform.py`)
    /// skips a Void result. Named empty classes stay instances
    /// (`InstanceRepr.getfield`).
    fn field_lowers_as_void(&self, ty: &TyRef) -> bool {
        (field_is_zst(ty, self.llbc) || tyref_is_void_zst(ty, self.llbc))
            && !tyref_keeps_empty_class_instance(ty, self.llbc, self.tombstoned_leaves)
    }

    /// `&(*alias).field` / `&raw (*alias).field` of a Void field on a
    /// proven interior alias: `Constant(None, Void)` (`VoidRepr`). No
    /// `getinteriorfield` and no header recovery
    /// (`InteriorPtrRepr.rtype_getattr` has no Void field).
    fn emit_void_interior_field_borrow(
        &mut self,
        mir_bb: usize,
        place: &Place,
    ) -> Option<Variable> {
        let src = struct_field_place_local(place)?;
        if !self.interior_field_alias.contains_key(&src) {
            return None;
        }
        if !self.field_lowers_as_void(&place.ty) {
            return None;
        }
        Some(self.emit_unit(self.emit_bb(mir_bb)))
    }

    /// `<[T]>::get(s, i)` of a Copy struct used only as `get(i)?.field`.
    ///
    /// Bounds check `i < len(s)` (`ll_getitem_nonneg`); the Option dest is
    /// that bool. The Some/Continue payload is an [`InteriorFieldAlias`]
    /// so `(*p).field` is `getinteriorfield` (`rewrite_op_getinteriorfield`).
    #[allow(clippy::too_many_arguments)]
    pub(in crate::front::mir) fn try_lower_copy_struct_slice_get(
        &mut self,
        mir_bb: usize,
        reg: &RegularCall,
        args: &[Variable],
        arg_locals: &[Option<usize>],
        index_ty: Option<&TyRef>,
        dest_local: usize,
        target: usize,
    ) -> Result<bool, LowerError> {
        if args.len() != 2
            || !self.is_slice_get_scalar_call(reg, index_ty)
            || self.is_slice_get_mut_call(reg)
        {
            return Ok(false);
        }
        let Some(element_ty) = reg
            .generics
            .get("types")
            .and_then(serde_json::Value::as_array)
            .and_then(|types| types.first())
            .and_then(|ty| serde_json::from_value::<TyRef>(ty.clone()).ok())
        else {
            return Ok(false);
        };
        let Some(element) = tyref_node(&element_ty, self.llbc) else {
            return Ok(false);
        };
        if !json_ty_is_by_value_copy_aggregate(element, self.llbc) {
            return Ok(false);
        }
        let Some(slice_local) = arg_locals.first().copied().flatten() else {
            return Ok(false);
        };
        let Some(index_local) = arg_locals.get(1).copied().flatten() else {
            return Ok(false);
        };
        if self.string_byte_view_locals.contains(&slice_local) {
            return Ok(false);
        }
        if locals_assigned_reachable(self.body, self.llbc, target, &[slice_local, index_local]) {
            return Ok(false);
        }
        if !copy_struct_slice_get_fusable(self.llbc, self.body, dest_local) {
            return Ok(false);
        }
        let spelling = tyref_to_ast_string(&element_ty, self.llbc);
        if spelling.starts_with("??") || spelling.is_empty() {
            return Ok(false);
        }
        // Place `Index` already names this ARRAY identity.
        let Some(array_type_id) = slice_array_type_id(&format!("[{spelling}]")) else {
            return Ok(false);
        };
        let bb_id = self.emit_bb(mir_bb);
        let len = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(len.clone()),
            kind: crate::front::option_variant::slice_len_op(args[0].clone(), None, false),
        });
        let cond = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(cond.clone()),
            kind: OpKind::BinOp {
                op: "lt".to_string(),
                lhs: args[1].clone(),
                rhs: len,
                result_ty: ValueType::Int,
            },
        });
        self.local_var[dest_local] = Some(LocalValue::One(cond.clone()));
        self.niche_disc_vars.insert(cond.id());
        self.fused_copy_struct_get.insert(
            dest_local,
            FusedCopyStructGet {
                slice_local,
                slice_var: args[0].clone(),
                index_local,
                index_var: args[1].clone(),
                array_type_id,
            },
        );
        let target_bb = self.block_id[target];
        let link_args = self.edge_args(mir_bb, target)?;
        self.graph.set_goto(bb_id, target_bb, link_args);
        Ok(true)
    }

    /// `<Wrapper as Deref>::deref` whose unique field wraps `UnsafeCell`
    /// and peels to the dest slice. The cell has no runtime class
    /// (`rclass.py` / `lltype.py` `getfield`); the field is the GC array
    /// Place `Index` already reads (`rlist.py` `ll_len` /
    /// `ll_getitem_nonneg`). Emit that same Field projection.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::front::mir) fn try_lower_unsafecell_slice_deref(
        &mut self,
        mir_bb: usize,
        reg: &RegularCall,
        arg_locals: &[Option<usize>],
        first_arg_ty: Option<&TyRef>,
        dest_ty: &TyRef,
        dest_local: usize,
        target: usize,
    ) -> Result<bool, LowerError> {
        if !is_deref_call(reg, self.llbc) {
            return Ok(false);
        }
        let Some(recv_ty) = first_arg_ty else {
            return Ok(false);
        };
        let Some(recv_local) = arg_locals.first().copied().flatten() else {
            return Ok(false);
        };
        let Some(field_idx) =
            unique_unsafecell_slice_deref_field_index(recv_ty, dest_ty, self.llbc)
        else {
            return Ok(false);
        };
        let pointee = self
            .tyref_peel_ref_to_pointee(recv_ty)
            .unwrap_or_else(|| clone_tyref(recv_ty));
        let field_payload = serde_json::json!([null, field_idx]);
        let Some((_, _, field_ty, _, _)) = self.resolve_adt_field(&pointee, &field_payload)? else {
            return Ok(false);
        };
        let place = Place {
            kind: PlaceKind::Projection(
                Box::new(Place {
                    kind: PlaceKind::Projection(
                        Box::new(Place {
                            kind: PlaceKind::Local(recv_local as u64),
                            ty: clone_tyref(recv_ty),
                        }),
                        ProjectionElem::Atom("Deref".to_string()),
                    ),
                    ty: pointee,
                }),
                ProjectionElem::Tagged(serde_json::json!({"Field": [null, field_idx]}).into()),
            ),
            ty: field_ty,
        };
        let res = self.resolve_place(mir_bb, place)?;
        self.local_var[dest_local] = Some(LocalValue::One(res));
        let bb_id = self.emit_bb(mir_bb);
        let target_bb = self.block_id[target];
        let link_args = self.edge_args(mir_bb, target)?;
        self.graph.set_goto(bb_id, target_bb, link_args);
        Ok(true)
    }

    /// `Try::branch` of a fused Copy-struct get dest. ControlFlow Continue=0 /
    /// Break=1 is the inverse of the Option Some=1 / None=0 bounds bool.
    pub(in crate::front::mir) fn try_lower_fused_option_try_branch(
        &mut self,
        mir_bb: usize,
        reg: &RegularCall,
        args: &[Variable],
        arg_locals: &[Option<usize>],
        dest_local: usize,
        target: usize,
    ) -> Result<bool, LowerError> {
        if args.len() != 1 || !regular_call_is_option_try_branch(reg, self.llbc) {
            return Ok(false);
        }
        let Some(opt_local) = arg_locals.first().copied().flatten() else {
            return Ok(false);
        };
        if !self.fused_copy_struct_get.contains_key(&opt_local) {
            return Ok(false);
        }
        let bb_id = self.emit_bb(mir_bb);
        let in_bounds = args[0].clone();
        let false_var = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(false_var.clone()),
            kind: OpKind::ConstBool(false),
        });
        let oob = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(oob.clone()),
            kind: OpKind::BinOp {
                op: "eq".to_string(),
                lhs: in_bounds,
                rhs: false_var,
                result_ty: ValueType::Int,
            },
        });
        self.local_var[dest_local] = Some(LocalValue::One(oob.clone()));
        self.niche_disc_vars.insert(oob.id());
        self.fused_copy_struct_get_cf.insert(dest_local, opt_local);
        let target_bb = self.block_id[target];
        let link_args = self.edge_args(mir_bb, target)?;
        self.graph.set_goto(bb_id, target_bb, link_args);
        Ok(true)
    }

    fn fused_copy_struct_get_alias(&self, local: usize) -> Option<InteriorFieldAlias> {
        let site = self.fused_copy_struct_get.get(&local).or_else(|| {
            self.fused_copy_struct_get_cf
                .get(&local)
                .and_then(|opt| self.fused_copy_struct_get.get(opt))
        })?;
        Some(InteriorFieldAlias {
            header: InteriorHeader::Local {
                local: site.slice_local,
                var: site.slice_var.clone(),
            },
            index_local: site.index_local,
            index_var: site.index_var.clone(),
            array_type_id: site.array_type_id.clone(),
        })
    }

    /// `(_r as Some).0` / `(_cf as Continue).0` of a fused get dest.
    pub(in crate::front::mir) fn fused_copy_struct_get_place_alias(
        &self,
        place: &Place,
    ) -> Option<InteriorFieldAlias> {
        let PlaceKind::Projection(inner, ProjectionElem::Tagged(v)) = &place.kind else {
            return None;
        };
        let PlaceKind::Local(local) = inner.kind else {
            return None;
        };
        let field_payload = v.as_object().and_then(|m| m.get("Field"))?;
        let (variant, field) = indexed_field_parts(field_payload)?;
        if self.fused_copy_struct_get_payload_kind(local as usize, variant, field) != Some(true) {
            return None;
        }
        self.fused_copy_struct_get_alias(local as usize)
    }

    /// Some=1 / Continue=0 is the payload; None=0 / Break=1 is the residual.
    fn fused_copy_struct_get_payload_kind(
        &self,
        local: usize,
        variant: Option<u64>,
        field: usize,
    ) -> Option<bool> {
        if field != 0 {
            return None;
        }
        if self.fused_copy_struct_get.contains_key(&local) {
            return match variant {
                Some(1) => Some(true),
                Some(0) => Some(false),
                _ => None,
            };
        }
        if self.fused_copy_struct_get_cf.contains_key(&local) {
            return match variant {
                Some(0) => Some(true),
                Some(1) => Some(false),
                _ => None,
            };
        }
        None
    }

    /// `Vec::index_mut` consumed only as `(*dest).field` / `(*dest).field[i]`
    /// on a named struct element.
    ///
    /// Records the Vec header and the index so the field use emits
    /// `setinteriorfield` (`rewrite_op_setinteriorfield`).
    /// `create_utf8_index_storage` writes `storage[current].baseindex` and
    /// `storage[current].ofs[i]` this way (`rutf8.py`). A word-stride
    /// `ArrayRead` of that element would be false, and a residual
    /// `index_mut` is not in CallRegistry.
    ///
    /// The loop increments `current` after the field writes of that
    /// iteration; [`captured_local_reaches_field_uses_on`] already requires
    /// the captured index at each field use, so a later increment does
    /// not decline the intercept.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::front::mir) fn try_lower_struct_field_vec_index(
        &mut self,
        mir_bb: usize,
        reg: &RegularCall,
        args: &[Variable],
        arg_locals: &[Option<usize>],
        second_arg_ty: Option<&TyRef>,
        dest_local: usize,
        dest_ty: &TyRef,
        target: usize,
    ) -> Result<bool, LowerError> {
        let Some(traced) = struct_field_vec_index_trace(
            reg,
            args.len(),
            arg_locals.first().copied().flatten(),
            second_arg_ty,
            arg_locals.get(1).copied().flatten(),
            dest_local,
            Some(dest_ty),
            self.body,
            self.llbc,
            self.gc_struct_ids,
            &self.raw_alloc_flavor_structs,
            self.tombstoned_leaves,
            self.struct_fields,
        ) else {
            return Ok(false);
        };
        let index_var = args.get(1).cloned().ok_or_else(|| {
            LowerError::Unsupported(format!(
                "bb{mir_bb}: struct-field Vec::index_mut lost its index operand"
            ))
        })?;
        let header_var = args.first().cloned().ok_or_else(|| {
            LowerError::Unsupported(format!(
                "bb{mir_bb}: struct-field Vec::index_mut lost its Vec operand"
            ))
        })?;
        let alias = InteriorFieldAlias {
            header: InteriorHeader::Local {
                local: traced.header_local,
                var: header_var.clone(),
            },
            index_local: traced.index_local,
            index_var,
            array_type_id: traced.array_type_id,
        };
        self.interior_field_alias.insert(dest_local, alias.clone());
        for local in traced.alias_locals {
            self.interior_field_alias.insert(local, alias.clone());
        }
        self.alias_dest_to_arg0_inherit(dest_local, header_var, arg_locals);
        let bb_id = self.emit_bb(mir_bb);
        let target_bb = self.block_id[target];
        let link_args = self.edge_args(mir_bb, target)?;
        self.graph.set_goto(bb_id, target_bb, link_args);
        Ok(true)
    }

    /// `*p.add(i)` where `p` is the data pointer of a `&[u8]` byte string.
    ///
    /// `<[u8]>::as_ptr` aliases that pointer to the string and marks it.
    /// The `.add` is the index (`rstr.py` `ll_stritem_nonneg`), so the
    /// call is `__string_byte_getitem` and the following `*p` is that
    /// byte. A pointer that escapes, a write, an `i8` pointee, or
    /// `add(LOWLEVEL_STRING_CHARS_OFFSET)` stays `direct_ptradd`.
    /// Items-block `.add`s keep their own intercepts.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::front::mir) fn try_lower_byte_view_ptr_add(
        &mut self,
        mir_bb: usize,
        reg: &RegularCall,
        args: &[Variable],
        arg_locals: &[Option<usize>],
        index_operand: Option<&Operand>,
        first_arg_ty: Option<&TyRef>,
        dest_local: usize,
        target: usize,
    ) -> Result<bool, LowerError> {
        if args.len() != 2 || !regular_call_is_ptr_add(reg, self.llbc) {
            return Ok(false);
        }
        let Some(first_ty) = first_arg_ty else {
            return Ok(false);
        };
        if !tyref_is_raw_u8_ptr(first_ty, self.llbc) {
            return Ok(false);
        }
        let Some(base_local) = arg_locals.first().copied().flatten() else {
            return Ok(false);
        };
        if !self.string_byte_view_locals.contains(&base_local) {
            return Ok(false);
        }
        if index_operand
            .is_some_and(|op| operand_is_lowlevel_string_chars_offset(self.body, self.llbc, op))
        {
            return Ok(false);
        }
        if self.ptr_add_has_later_intercept(reg, args.len(), arg_locals, first_arg_ty, dest_local) {
            return Ok(false);
        }
        if !add_dest_used_only_as_single_read_deref(self.llbc, self.body, dest_local) {
            return Ok(false);
        }
        let Some(base) = self.take_string_repr_gcref(&args[0]) else {
            return Ok(false);
        };
        let bb_id = self.emit_bb(mir_bb);
        let res = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(res.clone()),
            kind: OpKind::Call {
                target: CallTarget::FunctionPath {
                    segments: vec!["__string_byte_getitem".to_string()],
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: crate::model::call_args(vec![base.clone(), args[1].clone()]),
                result_ty: ValueType::Int,
            },
        });
        // The paired `*p` must not `RawLoad` the byte already read.
        // `array_type_id` stays unset: the read-only gate excludes a
        // store, and a string has no `setitem` (`rstr.py` `ll_str2mutable`).
        self.index_elem_alias.insert(
            dest_local,
            IndexElemAlias {
                base_local: Some(base_local),
                base_var: base,
                index_local: arg_locals.get(1).copied().flatten(),
                index_var: args[1].clone(),
                captured_operands: false,
                item_ty: ValueType::Int,
                array_type_id: None,
                rust_vec: None,
                list_root: None,
                items_owner: None,
                no_element: false,
            },
        );
        self.local_var[dest_local] = Some(LocalValue::One(res));
        let target_bb = self.block_id[target];
        let link_args = self.edge_args(mir_bb, target)?;
        self.graph.set_goto(bb_id, target_bb, link_args);
        Ok(true)
    }

    /// `FieldRead entries` descriptor for an `entry_ptr` receiver.
    ///
    /// The field is looked up by name on the struct, not taken as index 0.
    /// `resolve_adt_field` peels `&RDict`, so the result is the `*mut
    /// GcEntries` header `getinteriorfield` adds `array_items_base` to.
    pub(in crate::front::mir) fn entries_field_descriptor(
        &self,
        recv_ty: &TyRef,
    ) -> Result<Option<(FieldDescriptor, ValueType)>, LowerError> {
        let Some(index) = struct_field_index_named(recv_ty, self.llbc, "entries") else {
            return Ok(None);
        };
        let payload = serde_json::json!([null, index]);
        let Some((owner_root, field_name, field_ty, owner_id, _host_index)) =
            self.resolve_adt_field(recv_ty, &payload)?
        else {
            return Ok(None);
        };
        let field = FieldDescriptor::new(field_name, Some(owner_root))
            .with_owner_id(owner_id)
            .with_base_is_deref(true);
        let ty = self.value_type_of(&field_ty);
        Ok(Some((field, ty)))
    }

    /// Concrete `GcArray(DICTENTRY)` for `alias.array_type_id`
    /// (`get_ll_dict` one DICTENTRYARRAY per instantiation).
    pub(in crate::front::mir) fn interior_alias_array(
        &self,
        alias: &InteriorFieldAlias,
    ) -> Option<crate::translator::rtyper::lltypesystem::lltype::Array> {
        let item = crate::codewriter::call::extract_element_type_from_str(&alias.array_type_id)?;
        super::lltype::gcarray_of_bound_struct_item(self.struct_fields?, &item)
    }

    /// `getitem(array, index)` of a GcArray whose ITEM is a struct.
    ///
    /// The annotator types it `SomeInteriorPtr` of that ARRAY
    /// (`llannotation.py` `SomePtr.getitem`), so each array instantiation
    /// keeps its own pointer type. `rptr.py`
    /// `pairtype(PtrRepr, IntegerRepr).rtype_getitem` mallocs the
    /// `_interior_ptr_type_with_index` `{ptr, index}` object for it;
    /// `interior_ptr::rewrite_interior_getitem_producers` expands the
    /// published graph the same way.
    fn emit_interior_getitem(
        &mut self,
        bb_id: BlockId,
        array: Variable,
        index: Variable,
        array_type_id: &str,
    ) -> Variable {
        let res = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(res.clone()),
            kind: OpKind::ArrayRead {
                base: array,
                index,
                item_ty: ValueType::Ref(None),
                array_type_id: Some(array_type_id.to_string()),
                array: None,
                nolength: false,
                gckind: crate::model::ArrayGcKind::Gc,
                pure: false,
                taken_by_address: false,
            },
        });
        res
    }

    /// `e = &*slot` / `e = slot` keeps the Interior `{ptr, index}` alias so
    /// `(*e).field` is still `getinteriorfield`.
    pub(in crate::front::mir) fn inherit_interior_elem_alias(
        &mut self,
        dest_local: usize,
        src: usize,
    ) {
        if let Some(alias) = self.interior_field_alias.get(&src).cloned() {
            self.interior_field_alias.insert(dest_local, alias);
        }
        if self.interior_elem_locals.contains(&src) {
            self.interior_elem_locals.insert(dest_local);
        }
    }

    /// The GcArray object a recorded struct-field `ptr::add` addresses.
    ///
    /// `Local` re-resolves the header MIR local. `Entries` emits
    /// `FieldRead entries` (`pure: false`) and returns that result, which
    /// is the base the following interior op must use. When the bound
    /// ARRAY is available it is the FieldRead result's concretetype
    /// (`rewrite_op_getinteriorfield` `op.args[0].concretetype.TO`).
    pub(in crate::front::mir) fn interior_header_base(
        &mut self,
        bb_id: BlockId,
        alias: &InteriorFieldAlias,
        entries_array: Option<&crate::translator::rtyper::lltypesystem::lltype::Array>,
    ) -> Result<Variable, LowerError> {
        use crate::translator::rtyper::lltypesystem::lltype::{LowLevelType, Ptr, PtrTarget};
        // `rewrite_op_getinteriorfield` `ARRAY = op.args[0].concretetype.TO`
        // (`jtransform.py`); `get_ll_dict` (`rordereddict.py`) one
        // DICTENTRYARRAY per instantiation. Stamp Local and Entries from
        // the same pointer so the recovered header is that ARRAY too.
        let entries_ptr = entries_array.map(|arr| {
            LowLevelType::Ptr(Box::new(Ptr {
                TO: PtrTarget::Array(arr.clone()),
            }))
        });
        match &alias.header {
            InteriorHeader::Local { local, var } => {
                let base = self.realias_operand(Some(*local), var.clone());
                if let Some(ptr) = entries_ptr.clone() {
                    base.set_concretetype(Some(ptr));
                }
                Ok(base)
            }
            InteriorHeader::Entries {
                recv_local,
                recv_var,
                field,
                ty,
            } => {
                let recv = self.realias_operand(Some(*recv_local), recv_var.clone());
                let res = self
                    .graph
                    .alloc_value_var_with_type(concretetype_for_field(ty));
                if let Some(ptr) = entries_ptr {
                    res.set_concretetype(Some(ptr));
                }
                self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                    result: Some(res.clone()),
                    kind: OpKind::FieldRead {
                        base: recv,
                        field: field.clone(),
                        ty: ty.clone(),
                        pure: false,
                    },
                });
                Ok(res)
            }
        }
    }

    /// Item pointer a struct-field `ptr::add` names.
    ///
    /// The intercept aliases the destination to the unindexed pointer
    /// (`alias_dest_to_arg0_inherit`). The indexed item is `(array, index)`
    /// (`rptr.py` `InteriorPtrRepr.rtype_getitem`). `getinteriorfield`
    /// adds `array_items_base` (`jtransform.py` `rewrite_op_getinteriorfield`).
    /// The word is that `GcStruct`, not the interior address: a Ref register
    /// holding `array + offset` is not an object header.
    fn interior_alias_item_ptr(
        &mut self,
        mir_bb: usize,
        inner: &Place,
    ) -> Result<Option<Variable>, LowerError> {
        let PlaceKind::Projection(pre, ProjectionElem::Atom(atom)) = &inner.kind else {
            return Ok(None);
        };
        if atom != "Deref" {
            return Ok(None);
        }
        let PlaceKind::Local(local) = pre.kind else {
            return Ok(None);
        };
        let local = local as usize;
        // The dest is already the Interior word (`emit_item_interior`).
        // Building another one would publish a second `{ptr, index}`.
        if let Some(var) = self.bound_local_var(local)
            && annotated_interior(&var).is_some()
        {
            return Ok(Some(var));
        }
        let Some(alias) = self.interior_field_alias.get(&local).cloned() else {
            return Ok(None);
        };
        let item_ty = clone_tyref(&inner.ty);
        let bb_id = self.emit_bb(mir_bb);
        let array = self.interior_alias_array(&alias);
        let header = self.interior_header_base(bb_id, &alias, array.as_ref())?;
        let index = self.realias_operand(Some(alias.index_local), alias.index_var.clone());
        Ok(Some(
            self.emit_item_interior(bb_id, header, index, &item_ty),
        ))
    }

    /// `(*add).field` when `add` is a recorded struct-field `ptr::add`.
    ///
    /// Returns `Ok(None)` when `inner` is not exactly `*Local` of such a
    /// destination, so the ordinary `FieldRead` still runs. The interior
    /// base is the recovered header, ignoring the item-pointer binding
    /// `alias_dest_to_arg0_inherit` left on the destination.
    #[allow(clippy::too_many_arguments)]
    pub(in crate::front::mir) fn try_emit_interior_field_read(
        &mut self,
        mir_bb: usize,
        inner: &Place,
        owner_root: &str,
        field_name: &str,
        owner_id: &Option<majit_ir::descr::StructId>,
        field_ty: &TyRef,
        place_ty: &TyRef,
        container_is_enum: bool,
        owner_is_closure_env: bool,
        convert_harvested_mix_level: bool,
    ) -> Result<Option<Variable>, LowerError> {
        let PlaceKind::Projection(pre, ProjectionElem::Atom(name)) = &inner.kind else {
            return Ok(None);
        };
        if name != "Deref" {
            return Ok(None);
        }
        let PlaceKind::Local(local) = pre.kind else {
            return Ok(None);
        };
        let local = local as usize;
        let alias = self.interior_field_alias.get(&local).cloned();
        // A container borrow's annotation already names `Field` offsets.
        // The dotted path is `container_alias_access`. An index-only word
        // is the item (`emit_item_interior`); the leaf name stays bare.
        // A hint-only parameter is not this arm.
        let index_only_word = if alias.is_none() {
            self.index_only_interior_word(local)
        } else {
            None
        };
        if alias.is_none() && index_only_word.is_none() {
            return Ok(None);
        }
        // Void fields occupy no storage (`Struct._names_without_voids`).
        // `rewrite_op_getinteriorfield` is not emitted; the value is
        // `Constant(None, Void)` (`VoidRepr`) and the array header is
        // left untouched.
        if self.field_lowers_as_void(field_ty) || self.field_lowers_as_void(place_ty) {
            return Ok(Some(self.emit_unit(self.emit_bb(mir_bb))));
        }
        let bb_id = self.emit_bb(mir_bb);
        let (base, index, array_type_id, array) = if let Some(alias) = alias {
            let array = self.interior_alias_array(&alias);
            let base = self.interior_header_base(bb_id, &alias, array.as_ref())?;
            let array_type_id = Some(alias.array_type_id.clone());
            let index = self.realias_operand(Some(alias.index_local), alias.index_var);
            (base, index, array_type_id, array)
        } else {
            let word = index_only_word.expect("index-only interior word");
            let words = self.unpack_item_interior(bb_id, word, &inner.ty);
            (
                words.array_ptr,
                words.index,
                words.array_type_id,
                words.array,
            )
        };
        let owner_declared_gc = container_declared_gc(
            &inner.ty,
            self.llbc,
            self.gc_struct_ids,
            self.immutable_fields,
            &self.raw_alloc_flavor_structs,
        );
        // Stored tag is unsigned (`u8`/`u16`/`u32`/`u64`);
        // `rffi.cast(lltype.Signed, ...)` / `rarithmetic.intmask` retypes
        // it to the signed Int every other site uses (`tyref_to_value_type`).
        let enum_ty = if tyref_is_fieldless_enum_free(field_ty, self.llbc) {
            Some(field_ty)
        } else if tyref_is_fieldless_enum_free(place_ty, self.llbc) {
            Some(place_ty)
        } else {
            None
        };
        let enum_tag_unsigned =
            enum_ty.is_some_and(|ty| fieldless_enum_tag_is_unsigned(ty, self.llbc));
        let item_ty = if enum_tag_unsigned {
            ValueType::Unsigned
        } else {
            adt_field_read_value_type(
                place_ty,
                field_ty,
                container_is_enum,
                owner_is_closure_env,
                owner_declared_gc,
                self.llbc,
                self.tombstoned_leaves,
                self.gc_struct_ids,
                &self.raw_alloc_flavor_structs,
                self.struct_fields,
            )
        };
        let res = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        let mut field = FieldDescriptor::new(field_name, Some(owner_root.to_string()))
            .with_owner_id(*owner_id)
            .with_base_is_deref(true)
            .with_inline_vec(
                field_ty_is_inline_vec(field_ty, self.llbc)
                    || field_ty_is_inline_vec(place_ty, self.llbc),
            );
        if tyref_rust_vec_item_kind(field_ty, self.llbc).is_some()
            || tyref_rust_vec_item_kind(place_ty, self.llbc).is_some()
        {
            field = field.with_taken_by_address(true);
        }
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(res.clone()),
            kind: OpKind::InteriorFieldRead {
                base,
                index,
                field,
                item_ty,
                array_type_id,
                array,
            },
        });
        if enum_tag_unsigned {
            let (kind, signed) = signedness_retype_op(&mut self.graph, res, true);
            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: Some(signed.clone()),
                kind,
            });
            return Ok(Some(signed));
        }
        if let Some(converted) = self.try_harvested_mix_level_field_load(
            bb_id,
            owner_root,
            place_ty,
            Some(field_ty),
            res.clone(),
            convert_harvested_mix_level,
        ) {
            return Ok(Some(converted));
        }
        // `harvested_ll_objectptr_field` already cast an OBJECTPTR word it
        // accepts (`cast_base_ptr_to_instance`). A `GCREF` word is
        // `cast_gcref_to_instance`. An OBJECTPTR word that test misses is
        // the same `cast_instance` (`annlowlevel.py`). A harvested `STRPTR`
        // word returned above (`hlstr`). One cast. An exclusive / raw-mut
        // address-taking borrow passes `convert_harvested_mix_level` false
        // (`direct_fieldptr`): the InteriorFieldRead stays the address.
        if convert_harvested_mix_level
            && let Some(casted) = self.cast_gcarray_item_field_read(
                bb_id,
                owner_root,
                &[place_ty, field_ty],
                res.clone(),
            )
        {
            return Ok(Some(casted));
        }
        Ok(Some(res))
    }

    /// `(*interior).field` of a recorded struct-field `ptr::add`, or of a
    /// `SomeInteriorPtr` word.
    ///
    /// An alias-map local and an index-only word answer for every field
    /// (`getinteriorfield`, bare name). A word that already has a `Field`
    /// offset answers only for a non-container field; a nested container
    /// field extends the path (`lower_inline_substruct_address`). A
    /// parameter whose concretetype is the interior struct and whose
    /// annotation is empty is not this word.
    fn place_is_interior_struct_field(&self, place: &Place) -> bool {
        let PlaceKind::Projection(inner, elem) = &place.kind else {
            return false;
        };
        let Some(local) = struct_field_deref_local(inner, elem) else {
            return false;
        };
        if self.interior_field_alias.contains_key(&local) {
            return true;
        }
        let Some(var) = self.bound_local_var(local) else {
            return false;
        };
        if annotated_interior(&var).is_none() {
            return false;
        }
        if !interior_annotation_has_field(&var) {
            return true;
        }
        !self.inline_substruct_field_is_address(&place.ty)
    }

    /// Shared `&(*elem).field` is `getinteriorfield` (`InteriorPtrRepr.rtype_getattr`).
    /// Exclusive `&mut (*elem).field` keeps `_interior_ptr._expose`.
    pub(in crate::front::mir) fn try_emit_interior_field_read_from_place(
        &mut self,
        mir_bb: usize,
        place: &Place,
    ) -> Result<Option<Variable>, LowerError> {
        let PlaceKind::Projection(inner, elem) = &place.kind else {
            return Ok(None);
        };
        let Some(_local) = struct_field_deref_local(inner, elem) else {
            return Ok(None);
        };
        let Some(field_payload) = elem.field_payload() else {
            return Ok(None);
        };
        let Some((owner_root, field_name, field_ty, owner_id, _host_index)) =
            self.resolve_adt_field(&inner.ty, field_payload)?
        else {
            return Ok(None);
        };
        let field_ty = tyref_subst_bound_typevar(&field_ty, &inner.ty, self.llbc);
        let place_ty = tyref_subst_bound_typevar(&place.ty, &inner.ty, self.llbc);
        let container_is_enum = tyref_is_enum_free(&inner.ty, self.llbc);
        let owner_is_closure_env = tyref_is_closure_env(&inner.ty, self.llbc);
        self.try_emit_interior_field_read(
            mir_bb,
            inner,
            &owner_root,
            &field_name,
            &owner_id,
            &field_ty,
            &place_ty,
            container_is_enum,
            owner_is_closure_env,
            true,
        )
    }

    /// `&*_tmp` / `&mut *_tmp` when `_tmp` was bound to `(*elem).field`.
    ///
    /// rustc inserts that reborrow after the field address
    /// (`LiveIter::entry_at`: `_11 = &e.key; _10 = &*_11`). The field
    /// use is still `InteriorPtrRepr.rtype_getattr` / `_expose`; resolving
    /// `*_tmp` as a value alias of `_tmp` leaves the field op unread.
    pub(in crate::front::mir) fn try_emit_interior_field_use_of_ref_local(
        &mut self,
        mir_bb: usize,
        place: &Place,
        exclusive: bool,
    ) -> Result<Option<Variable>, LowerError> {
        let PlaceKind::Projection(inner, ProjectionElem::Atom(name)) = &place.kind else {
            return Ok(None);
        };
        if name != "Deref" {
            return Ok(None);
        }
        let PlaceKind::Local(local) = inner.kind else {
            return Ok(None);
        };
        let Some(recorded) = self.atomic_ref_place.get(&(local as usize)).cloned() else {
            return Ok(None);
        };
        if !exclusive {
            if let Some(v) = self.try_emit_interior_field_read_from_place(mir_bb, &recorded)? {
                return Ok(Some(v));
            }
            return Ok(None);
        }
        self.try_emit_interior_ptr_expose(mir_bb, &recorded)
    }

    /// `getinteriorfield` of one scalar field through an unpacked item
    /// pointer (`rptr.py` `InteriorPtrRepr.rtype_getattr`,
    /// `jtransform.py` `rewrite_op_getinteriorfield`).
    ///
    /// `convert_harvested_mix_level` is false for an exclusive / raw-mut
    /// address-taking borrow (`rbuiltin.py` `rtype_direct_fieldptr`):
    /// the InteriorFieldRead is the address, and
    /// [`Self::mark_place_address_of`] stamps `taken_by_address`. A value
    /// read still converts (`annlowlevel.py` `hlstr` /
    /// `cast_base_ptr_to_instance`).
    #[expect(
        clippy::too_many_arguments,
        reason = "the field read already resolved owner, type, and enum-tag inputs; folding them would hide the getinteriorfield arguments"
    )]
    fn emit_unpacked_item_field_read(
        &mut self,
        mir_bb: usize,
        words: &ItemInteriorWords,
        owner_root: &str,
        field_name: &str,
        owner_id: Option<majit_ir::descr::StructId>,
        host_index: Option<(u32, u32)>,
        field_ty: &TyRef,
        place_ty: &TyRef,
        container_ty: &TyRef,
        container_is_enum: bool,
        owner_is_closure_env: bool,
        convert_harvested_mix_level: bool,
    ) -> Variable {
        let bb_id = self.emit_bb(mir_bb);
        let owner_declared_gc = container_declared_gc(
            container_ty,
            self.llbc,
            self.gc_struct_ids,
            self.immutable_fields,
            &self.raw_alloc_flavor_structs,
        );
        let enum_ty = if tyref_is_fieldless_enum_free(field_ty, self.llbc) {
            Some(field_ty)
        } else if tyref_is_fieldless_enum_free(place_ty, self.llbc) {
            Some(place_ty)
        } else {
            None
        };
        let enum_tag_unsigned =
            enum_ty.is_some_and(|ty| fieldless_enum_tag_is_unsigned(ty, self.llbc));
        let item_ty = if enum_tag_unsigned {
            ValueType::Unsigned
        } else {
            adt_field_read_value_type(
                place_ty,
                field_ty,
                container_is_enum,
                owner_is_closure_env,
                owner_declared_gc,
                self.llbc,
                self.tombstoned_leaves,
                self.gc_struct_ids,
                &self.raw_alloc_flavor_structs,
                self.struct_fields,
            )
        };
        let field = FieldDescriptor::new(field_name, Some(owner_root.to_string()))
            .with_owner_id(owner_id)
            .with_base_is_deref(true)
            .with_host_index(host_index)
            .with_owner_declared_gc(owner_declared_gc)
            .with_inline_vec(
                field_ty_is_inline_vec(field_ty, self.llbc)
                    || field_ty_is_inline_vec(place_ty, self.llbc),
            );
        let res = self.push_item_interior_field_read(bb_id, words, field, item_ty);
        let res = if enum_tag_unsigned {
            let (kind, signed) = signedness_retype_op(&mut self.graph, res, true);
            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: Some(signed.clone()),
                kind,
            });
            signed
        } else {
            res
        };
        if !convert_harvested_mix_level {
            return res;
        }
        self.cast_gcarray_item_field_read(bb_id, owner_root, &[place_ty, field_ty], res.clone())
            .unwrap_or(res)
    }

    /// `(*add).field = value` for a recorded struct-field `ptr::add`.
    ///
    /// `InteriorFieldWrite.value` is a [`LinkArg`] like
    /// [`crate::model::OpKind::FieldWrite`]: `rewrite_op_setinteriorfield`
    /// passes `v_value` through, so a pooled `LinkArg::Const`
    /// (`field_write_inline_const`) stays a Constant operand.
    pub(in crate::front::mir) fn emit_interior_field_write(
        &mut self,
        mir_bb: usize,
        bb_id: BlockId,
        dest_local: usize,
        field: FieldDescriptor,
        value: LinkArg,
        item_ty: ValueType,
    ) -> Result<(), LowerError> {
        let Some(alias) = self.interior_field_alias.get(&dest_local).cloned() else {
            return Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: interior field write lost its ptr::add alias"
            )));
        };
        let array = self.interior_alias_array(&alias);
        let base = self.interior_header_base(bb_id, &alias, array.as_ref())?;
        let index = self.realias_operand(Some(alias.index_local), alias.index_var);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: None,
            kind: OpKind::InteriorFieldWrite {
                base,
                index,
                field,
                value,
                item_ty,
                array_type_id: Some(alias.array_type_id.clone()),
                array,
            },
        });
        Ok(())
    }

    /// Registered ITEM fields of `ty` (`tyref_registered_struct_fields`,
    /// the same list `lower_struct_ptr_writes_with` reads through
    /// `registered_struct_layout`). Each descriptor is the low-level
    /// value-read shape (`base_is_deref` left unset until the use).
    /// Void fields are dropped (`lltype.py` `Struct._names_without_voids`).
    /// The third slot is the substituted field type of the instantiated ITEM.
    fn interior_item_struct_fields(
        &self,
        ty: &TyRef,
    ) -> Result<Option<Vec<(FieldDescriptor, ValueType, TyRef)>>, LowerError> {
        let Some(fields) = tyref_registered_struct_fields(ty, self.llbc) else {
            return Ok(None);
        };
        let owner_declared_gc = container_declared_gc(
            ty,
            self.llbc,
            self.gc_struct_ids,
            self.immutable_fields,
            &self.raw_alloc_flavor_structs,
        );
        let mut out = Vec::with_capacity(fields.len());
        for i in 0..fields.len() {
            let payload = serde_json::json!([null, i]);
            let Some((owner_root, field_name, mut field_ty, owner_id, host_index)) =
                self.resolve_adt_field(ty, &payload)?
            else {
                return Ok(None);
            };
            if super::tyref_mentions_typevar(&field_ty, self.llbc) {
                if let Some(owner) =
                    tyref_node(ty, self.llbc).and_then(|n| strip_ty_wrappers(n, self.llbc))
                    && let Some(subst) = substitute_spill_typevars(&field_ty, owner, self.llbc)
                {
                    field_ty = subst;
                }
                if super::tyref_mentions_typevar(&field_ty, self.llbc) {
                    field_ty = tyref_subst_bound_typevar(&field_ty, ty, self.llbc);
                }
            }
            if self.field_lowers_as_void(&field_ty) {
                continue;
            }
            let vty = crate::virtualizable_decl::overlay_virtualizable_llfield_value_type(
                &owner_root,
                &field_name,
                self.value_type_of(&field_ty),
            );
            if interior_leaf_is_void(&vty) {
                continue;
            }
            out.push((
                FieldDescriptor::new(field_name, Some(owner_root))
                    .with_owner_id(owner_id)
                    .with_owner_declared_gc(owner_declared_gc)
                    .with_host_index(host_index),
                vty,
                field_ty,
            ));
        }
        Ok(Some(out))
    }

    /// Inline shape of an ITEM field against its instantiated type.
    fn expand_inline_item_field(
        &self,
        field: &FieldDescriptor,
        instantiated_field_ty: &TyRef,
    ) -> crate::model::InlineFieldShape {
        match field.owner_root.as_deref() {
            Some(owner) => inline_struct_field_leaves_for_ty(
                self.llbc,
                self.tombstoned_leaves,
                self.gc_struct_ids,
                owner,
                &field.name,
                &self.raw_alloc_flavor_structs,
                self.struct_fields,
                Some(instantiated_field_ty),
            ),
            None => crate::model::InlineFieldShape::Unknown,
        }
    }

    /// ITEM fields expanded to non-container leaves
    /// (`rptr.py InteriorPtrRepr.rtype_setattr` requires
    /// `not isinstance(FIELD_TYPE, lltype.ContainerType)`).
    /// An inlined struct with no Charon offset cannot spell
    /// `container_leaf_descriptor` and is refused rather than stored
    /// as one container word. Unknown layout of a non-leaf is the same
    /// refusal: never one write of a container.
    fn interior_item_leaf_fields(
        &self,
        layout: &[(FieldDescriptor, ValueType, TyRef)],
    ) -> Result<Vec<(FieldDescriptor, ValueType)>, LowerError> {
        let mut leaves = Vec::new();
        for (field, ty, field_ty) in layout {
            if interior_leaf_is_void(ty) {
                continue;
            }
            let shape = self.expand_inline_item_field(field, field_ty);
            if let crate::model::InlineFieldShape::Inline(expansion) = &shape
                && expansion.offset_zero.is_none()
            {
                return Err(LowerError::Unsupported(format!(
                    "interior aggregate ptr::write of inlined struct field {} has no Charon offset",
                    field.name
                )));
            }
            if matches!(shape, crate::model::InlineFieldShape::Unknown)
                && !interior_item_field_is_one_word_leaf(ty, field_ty, self.llbc)
            {
                return Err(LowerError::Unsupported(format!(
                    "interior aggregate ptr::write of field {} has unknown inline layout",
                    field.name
                )));
            }
            for (leaf, leaf_ty) in crate::model::copy_field_write_leaves(field, ty, &shape) {
                if interior_leaf_is_void(&leaf_ty) {
                    continue;
                }
                leaves.push((leaf, leaf_ty));
            }
        }
        Ok(leaves)
    }

    /// Item interior word that `ptr::write` stores through, when the
    /// destination is not an `interior_field_alias`.
    ///
    /// Known-ARRAY `ptr::add` binds `SomeInteriorPtr` and does not record
    /// the alias (`try_lower_struct_field_ptr_add` / `emit_item_interior`).
    /// A `*mut ITEM` / `&mut ITEM` is the same word
    /// (`ty_is_item_pointer`, `InteriorPtrRepr`).
    fn interior_ptr_write_word(
        &self,
        ptr_local: Option<usize>,
        arg: &Variable,
        ptr_ty: Option<&TyRef>,
    ) -> Option<Variable> {
        if annotated_interior(arg).is_some() {
            return Some(arg.clone());
        }
        if let Some(local) = ptr_local
            && let Some(var) = self.bound_local_var(local)
            && annotated_interior(&var).is_some()
        {
            return Some(var);
        }
        let declared = ptr_ty.is_some_and(|ty| self.ty_is_item_pointer(ty))
            || ptr_local
                .and_then(|local| self.mir_local_ty(local))
                .is_some_and(|ty| self.ty_is_item_pointer(&ty));
        declared.then(|| arg.clone())
    }

    /// One `setinteriorfield` leaf of an aggregate `ptr::write`.
    /// `words` is the unpacked item (`InteriorPtrRepr`). An alias-map
    /// destination still reads the header from `interior_field_alias`
    /// (`emit_interior_field_write`).
    fn emit_aggregate_interior_leaf(
        &mut self,
        mir_bb: usize,
        bb_id: BlockId,
        ptr_local: Option<usize>,
        words: Option<&ItemInteriorWords>,
        field: FieldDescriptor,
        value: LinkArg,
        item_ty: ValueType,
    ) -> Result<(), LowerError> {
        let field = field.with_base_is_deref(true);
        if let Some(words) = words {
            self.push_item_interior_field_write(bb_id, words, field, value, item_ty);
            return Ok(());
        }
        let Some(ptr_local) = ptr_local else {
            return Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: interior aggregate ptr::write lost its pointer local"
            )));
        };
        self.emit_interior_field_write(mir_bb, bb_id, ptr_local, field, value, item_ty)
    }

    /// `ptr::write(dest, T)` into a `GcArray` item.
    ///
    /// Every ITEM *leaf* is `setinteriorfield`
    /// (`jtransform.py rewrite_op_setinteriorfield` /
    /// `rptr.py InteriorPtrRepr.rtype_setattr`). The destination is
    /// either a recorded `interior_field_alias` (element arm, `Vec`
    /// index) or the interior word itself (`SomeInteriorPtr` /
    /// `ty_is_item_pointer`). An embedded container is copied through
    /// its leaves (`lower_struct_ptr_writes_with` /
    /// `copy_field_write_leaves`). A scalar store is not this write.
    ///
    /// The constructor already wrapped harvested `STRPTR` / `OBJECTPTR`
    /// fields (`annlowlevel.py` `LLStrEntry` / `CastObjectToPtrEntry`).
    /// A `FieldRead` of those words stays low-level: no `hlstr` /
    /// `cast_base_ptr_to_instance`.
    ///
    /// Stored operands are forwarded only for a full move: alloc
    /// present, every leaf written exactly once in this emit block,
    /// `graph_uses_aggregate_besides_field_stores` false, and the
    /// aggregate not a link arg (`malloc.py`
    /// `BaseMallocRemover._try_inline_malloc`). An inlined inner
    /// object is forwarded only under the same proof, with the one
    /// wrapping `FieldWrite` as its extra use. Then those allocs and
    /// `FieldWrite`s leave the graph. Any other lifetime is a
    /// `FieldRead` of each leaf (`lower_struct_ptr_writes_with`
    /// `FieldInit::Copy`); a partial move is not allowed.
    #[expect(
        clippy::too_many_arguments,
        reason = "ptr::write of an interior aggregate keeps the call, both operands, and the pointer and value types"
    )]
    pub(in crate::front::mir) fn try_lower_interior_aggregate_ptr_write(
        &mut self,
        mir_bb: usize,
        reg: &RegularCall,
        args: &[Variable],
        arg_locals: &[Option<usize>],
        dest_local: usize,
        target: usize,
        ptr_ty: Option<&TyRef>,
        value_ty: Option<&TyRef>,
    ) -> Result<bool, LowerError> {
        if args.len() != 2 || !regular_call_is_ptr_write(reg, self.llbc) {
            return Ok(false);
        }
        let ptr_local = arg_locals.first().copied().flatten();
        let alias_dest =
            ptr_local.is_some_and(|local| self.interior_field_alias.contains_key(&local));
        let word_src = if alias_dest {
            None
        } else {
            self.interior_ptr_write_word(ptr_local, &args[0], ptr_ty)
        };
        if !alias_dest && word_src.is_none() {
            return Ok(false);
        }
        let agg_local = arg_locals.get(1).copied().flatten();
        let agg_ty = agg_local
            .and_then(|local| {
                self.body
                    .locals
                    .locals
                    .get(local)
                    .map(|loc| clone_tyref(&loc.ty))
            })
            .or_else(|| value_ty.cloned());
        let Some(agg_ty) = agg_ty else {
            if alias_dest {
                return Err(LowerError::Unsupported(format!(
                    "bb{mir_bb}: interior aggregate ptr::write lost its value local"
                )));
            }
            return Ok(false);
        };
        let Some(layout) = self.interior_item_struct_fields(&agg_ty)? else {
            if alias_dest {
                return Err(LowerError::Unsupported(format!(
                    "bb{mir_bb}: interior aggregate ptr::write has no registered struct field list"
                )));
            }
            return Ok(false);
        };
        let leaves = self.interior_item_leaf_fields(&layout)?;
        let aggregate = args[1].clone();
        let bb_id = self.emit_bb(mir_bb);
        self.local_var[dest_local] = Some(LocalValue::One(self.emit_unit(bb_id)));
        let target_bb = self.block_id[target];
        let link_args = self.edge_args(mir_bb, target)?;
        let full_move = interior_ptr_write_aggregate_has_alloc(&self.graph, &aggregate)
            && !graph_uses_aggregate_besides_field_stores(&self.graph, &aggregate, None)
            && !link_args.iter().any(|var| var == &aggregate);
        let move_stores = if full_move {
            let operations = self.graph.block(bb_id).operations.clone();
            ordered_interior_leaf_stores(&layout, &operations, &aggregate, &|field, field_ty| {
                self.expand_inline_item_field(field, field_ty)
            })
        } else {
            None
        };
        let move_stores = match move_stores {
            Some((stores, inners))
                if inners.iter().all(|(inner, field_name)| {
                    interior_inner_object_is_full_move(
                        &self.graph,
                        inner,
                        &aggregate,
                        field_name,
                        &link_args,
                    )
                }) =>
            {
                Some((stores, inners))
            }
            _ => None,
        };
        // Unpack after the full-move proof. The proof reads FieldWrites
        // already in this block; `getfield` of `Interior.ptr` / `index`
        // is not one of them (`InteriorPtrRepr`).
        let words = if let Some(src) = word_src {
            let item_ty = ptr_ty
                .cloned()
                .or_else(|| ptr_local.and_then(|local| self.mir_local_ty(local)))
                .ok_or_else(|| {
                    LowerError::Unsupported(format!(
                        "bb{mir_bb}: interior aggregate ptr::write lost its item pointer type"
                    ))
                })?;
            Some(self.unpack_item_interior(bb_id, src, &item_ty))
        } else {
            None
        };
        if let Some((stores, _)) = move_stores.as_ref() {
            for (field, value, ty) in stores {
                self.emit_aggregate_interior_leaf(
                    mir_bb,
                    bb_id,
                    ptr_local,
                    words.as_ref(),
                    field.clone(),
                    value.clone(),
                    ty.clone(),
                )?;
            }
        } else {
            for (field, ty) in &leaves {
                let read = self
                    .graph
                    .alloc_value_var_with_type(concretetype_for_field(ty));
                self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                    result: Some(read.clone()),
                    kind: OpKind::FieldRead {
                        base: aggregate.clone(),
                        field: field.clone().with_base_is_deref(false),
                        ty: ty.clone(),
                        pure: false,
                    },
                });
                self.emit_aggregate_interior_leaf(
                    mir_bb,
                    bb_id,
                    ptr_local,
                    words.as_ref(),
                    field.clone(),
                    LinkArg::Value(read),
                    ty.clone(),
                )?;
            }
        }
        if let Some((_, inners)) = move_stores.as_ref() {
            for block in &mut self.graph.blocks {
                block.operations.retain(|op| {
                    let drop_alloc = op.result.as_ref().is_some_and(|res| {
                        is_interior_ptr_write_aggregate_alloc(&op.kind)
                            && (res == &aggregate || inners.iter().any(|(inner, _)| res == inner))
                    });
                    let drop_store = match &op.kind {
                        OpKind::FieldWrite { base, .. } => {
                            *base == aggregate || inners.iter().any(|(inner, _)| base == inner)
                        }
                        _ => false,
                    };
                    !drop_alloc && !drop_store
                });
            }
        }
        self.graph.set_goto(bb_id, target_bb, link_args);
        Ok(true)
    }

    /// `&mut *dest` of a getitem element is that element InteriorPtr.
    pub(in crate::front::mir) fn try_reborrow_interior_elem(
        &self,
        place: &Place,
    ) -> Result<Option<Variable>, LowerError> {
        let PlaceKind::Projection(inner, elem) = &place.kind else {
            return Ok(None);
        };
        if !matches!(elem, ProjectionElem::Atom(name) if name == "Deref") {
            return Ok(None);
        }
        let PlaceKind::Local(local) = inner.kind else {
            return Ok(None);
        };
        let local = local as usize;
        if !self.interior_elem_locals.contains(&local) {
            return Ok(None);
        }
        let v = self
            .local_var
            .get(local)
            .and_then(Clone::clone)
            .ok_or_else(|| {
                LowerError::Unsupported(format!(
                    "reborrow of GcArray element {local} before its definition"
                ))
            })?
            .one()?;
        Ok(Some(v))
    }

    /// `&(*elem).field` / `&mut (*elem).field` of a getitem element.
    ///
    /// `_interior_ptr._expose` applied to a field address: offsets carry
    /// `Field(name)` and `TO` is the field type. Rust takes the address
    /// of a GCREF/primitive field. Not a load and not `direct_ptradd`.
    pub(in crate::front::mir) fn try_emit_interior_ptr_expose(
        &mut self,
        mir_bb: usize,
        place: &Place,
    ) -> Result<Option<Variable>, LowerError> {
        let PlaceKind::Projection(inner, elem) = &place.kind else {
            return Ok(None);
        };
        let Some(local) = struct_field_deref_local(inner, elem) else {
            return Ok(None);
        };
        if !self.interior_elem_locals.contains(&local) {
            return Ok(None);
        }
        let ProjectionElem::Tagged(v) = elem else {
            return Ok(None);
        };
        let Some(field_payload) = v.as_object().and_then(|m| m.get("Field")) else {
            return Ok(None);
        };
        let Some((owner_root, field_name, _field_ty, owner_id, host_index)) =
            self.resolve_adt_field(&inner.ty, field_payload)?
        else {
            return Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: interior-ptr expose lost field of element {local}"
            )));
        };
        let base = self
            .local_var
            .get(local)
            .and_then(Clone::clone)
            .ok_or_else(|| {
                LowerError::Unsupported(format!(
                    "bb{mir_bb}: interior-ptr expose of element {local} before its definition"
                ))
            })?
            .one()?;
        let bb_id = self.emit_bb(mir_bb);
        let res = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(res.clone()),
            kind: OpKind::InteriorPtrExpose {
                base,
                field: FieldDescriptor::new(field_name, Some(owner_root))
                    .with_owner_id(owner_id)
                    .with_base_is_deref(true)
                    .with_host_index(host_index),
                ty: ValueType::Ref(None),
            },
        });
        Ok(Some(res))
    }

    /// If `elem` writes a struct field and `rvalue` is a plain pooled
    /// constant matching the field's value bank — integer / bool for an
    /// int-kind field, float for a float-kind field — return the matching
    /// [`ConstValue`] so the `FieldWrite` carries it inline
    /// (`setfield_gc_i/rcd` short form or `/rid` pool slot for an int,
    /// `setfield_gc_f/rfd` pool slot for a float) rather than forcing it
    /// into a register with a `ConstInt` / `ConstFloat` + copy.
    ///
    /// RPython keeps the `Constant` box as a `setfield_gc` argument
    /// (codewriter args are `AbstractValue`, never pre-materialised) and
    /// leaves the short-vs-pool encoding to the assembler
    /// (`assembler.py` `emit_const`).  The assembler `FieldWrite` arm derives
    /// the value kind from the constant via `constant_kind` and routes a
    /// float to a pooled `f` slot (`assembler.rs` `emit_const_f`), which
    /// the walker resolves through the constants window of `registers_f`.
    ///
    /// Ref-kind constants are not pooled at this layer: a string / char /
    /// fn-pointer constant lowers to a runtime `Call`
    /// (`build_rvalue`'s `DecodedConst::Str` / `FnPath` arms), not a
    /// poolable `ConstPtr`, so it keeps the materialised path.  A plain
    /// `Deref` (`*p = v`) also keeps it, lowering to a `__deref_write`
    /// Call whose args must be Variables; an `index_mut`-aliased `Deref`
    /// and a `[i]` subscript both lower to `setarrayitem_gc_*`, whose
    /// value operand can stay an inline `Constant` like `setfield_gc_*`
    /// (jtransform.py `rewrite_op_setarrayitem` passes `op.args[2]` verbatim).
    pub(in crate::front::mir) fn field_write_inline_const(
        &self,
        inner: &Place,
        elem: &ProjectionElem,
        rvalue: &Rvalue,
        dest_ty: &TyRef,
    ) -> Result<Option<ConstValue>, LowerError> {
        // The sole field of an integer newtype is the value itself, not a
        // setfield target. Its write is redirected to the wrapper place by
        // `emit_projection_write`; keep constants materialised for a plain
        // dereference store, whose call operands are Variables.
        if self.integer_newtype_field_projection(inner, elem) {
            return Ok(None);
        }
        // A `Field`, a `[i]` subscript, or an `index_mut`-aliased `Deref`
        // lowers to a `setfield_gc_*` / `setarrayitem_gc_*` whose value
        // operand can stay an inline `Constant`.  A plain `Deref` lowers
        // to a `__deref_write` Call (Variable args only) and is excluded.
        let inlinable_target = match elem {
            // A pair slice item write is a helper call taking a Variable.
            ProjectionElem::Tagged(v)
                if v.get("Index").is_some() && self.item_seq_of_place(inner).is_some() =>
            {
                false
            }
            ProjectionElem::Tagged(v) => v
                .as_object()
                .is_some_and(|m| m.contains_key("Field") || m.contains_key("Index")),
            ProjectionElem::Atom(s) if s == "Deref" => matches!(
                &inner.kind,
                PlaceKind::Local(i) if self.index_elem_alias.contains_key(&(*i as usize))
            ),
            _ => false,
        };
        if !inlinable_target {
            return Ok(None);
        }
        // Only a bare constant operand qualifies; a computed rvalue still
        // flows through `build_rvalue`.
        let Rvalue::Use(Operand::Const(value), _) = rvalue else {
            return Ok(None);
        };
        // Inline only a genuinely pooled constant matched to the target's
        // value bank: int / bool into an int-kind target (`setfield_gc_i`
        // / `setarrayitem_gc_i`; `getkind(Bool) == 'int'`), float into a
        // float-kind target (`setfield_gc_f`).  A `Bool`-typed target
        // (e.g. a `bool` array element) banks `i` just like an `Int`
        // field.  `Str` / `FnPath` constants lower to a `Call`, not a
        // poolable `ConstPtr`, so they fall through to the materialised
        // path.
        let Ok(decoded) = decode_constant(self.llbc, value) else {
            return Ok(None);
        };
        Ok(match (self.value_type_of(dest_ty), decoded) {
            (ValueType::Int, DecodedConst::Int(n)) => Some(ConstValue::Int(n)),
            (ValueType::Int, DecodedConst::UniChar(code)) => {
                char::from_u32(code).map(|c| ConstValue::UniStr(c.to_string()))
            }
            // Charon records a generic integer 0 as unsigned. `intmask`
            // (`rarithmetic.py`) is the signed word; `allocated: 0` on
            // `W_ListObject` is `isize` (`rlist.py` `ll_newlist`).
            (ValueType::Int, DecodedConst::UInt(n)) if n <= i64::MAX as u64 => {
                Some(ConstValue::Int(n as i64))
            }
            (ValueType::Unsigned, DecodedConst::UInt(n)) => Some(ConstValue::UInt(n)),
            (ValueType::Unsigned, DecodedConst::Int(n)) => Some(ConstValue::UInt(n as u64)),
            (ValueType::Int | ValueType::Bool, DecodedConst::Bool(b)) => Some(ConstValue::Bool(b)),
            (ValueType::Float, DecodedConst::Float(bits)) => Some(ConstValue::Float(bits)),
            // A harvested OBJECTPTR dest is a Ref, so the arms above do
            // not fire. Keep the Const so
            // `emit_harvested_llptr_store_operand` can accept `None`
            // and decline any other constant
            // (`CastObjectToPtrEntry.specialize_call`).
            (_, decoded) if self.harvested_objectptr_field_projection(inner, elem, dest_ty)? => {
                match decoded {
                    DecodedConst::Int(n) => Some(ConstValue::Int(n)),
                    DecodedConst::UInt(n) => Some(ConstValue::UInt(n)),
                    DecodedConst::Bool(b) => Some(ConstValue::Bool(b)),
                    _ => None,
                }
            }
            _ => None,
        })
    }

    fn integer_newtype_field_projection(&self, inner: &Place, elem: &ProjectionElem) -> bool {
        let ProjectionElem::Tagged(value) = elem else {
            return false;
        };
        let Some(payload) = value.as_object().and_then(|map| map.get("Field")) else {
            return false;
        };
        let Some((variant, index)) = indexed_field_parts(payload) else {
            return false;
        };
        if variant.is_some() {
            return false;
        }
        // A one-integer tuple struct is IntegerRepr (`rint.py`): the unique
        // non-ZST field is the word whether or not Charon marked
        // `repr(transparent)`. A leading ZST is not that word. The decl is
        // taken from the place type or from the `&H` / `&mut H` local under
        // Deref (`hasher_is_integer_repr`): `(*self).0` of `finish(&self)`
        // is that word.
        if let Some(decl) = self.integer_newtype_decl_of_place(inner)
            && let Some(payload) = integer_newtype_payload_index(decl, self.llbc)
        {
            return index == payload;
        }
        // The cell descr (`tyref_primitive_or_transparent_primitive_node`)
        // already admits every primitive Scalar, including Float.
        // `rewrite_op_raw_store` takes its kind from the stored type.
        // A VersionTag-style non-transparent integer newtype is still
        // `IntegerRepr` (`Int` / `Unsigned` / `Bool`). A STR pointer
        // newtype (`StrKey(*mut Utf8Str)`) is `Ptr(STR)` — `.0` is the
        // word (`rordereddict.py` `get_ll_dict`).
        let cell_primitive =
            tyref_primitive_or_transparent_primitive_node(&inner.ty, self.llbc).is_some();
        let kind = tyref_transparent_inner_value_type(
            &inner.ty,
            self.llbc,
            self.tombstoned_leaves,
            self.gc_struct_ids,
            &self.raw_alloc_flavor_structs,
            self.struct_fields,
        );
        if !cell_primitive
            && !matches!(
                kind,
                Some(ValueType::Int | ValueType::Unsigned | ValueType::Bool | ValueType::Str)
            )
        {
            return false;
        }
        if let Some((field_index, _)) = tyref_transparent_nonzst_field(&inner.ty, self.llbc) {
            return index == field_index;
        }
        let Some(node) =
            tyref_node(&inner.ty, self.llbc).and_then(|node| strip_ty_wrappers(node, self.llbc))
        else {
            return false;
        };
        self.llbc
            .type_by_id(adt_node_def_id(node).unwrap_or(u64::MAX))
            .is_some_and(|decl| matches!(&decl.kind, TypeDeclKind::Struct(fields) if fields.len() == 1 && index == 0))
    }

    /// Emit the side-effectful write op for an `Assign` whose dest is
    /// a `Projection(inner, elem)`. `value` is the freshly computed
    /// rvalue.  `dest_ty` is the projected place's own `TyRef` — the
    /// field type AFTER generic substitution, mirroring the typed
    /// `FieldRead` arm in `resolve_place` (the declaration-side field
    /// ty is the generic param for generic ADTs, which
    /// `tyref_to_value_type` can only degrade to `Ref(None)`).
    /// `heaptracker.py all_fielddescrs` flattens a by-value nested
    /// struct into dotted leaves on the outer GC owner. `W_ListObject`
    /// stores Integer/Float items as an inline `IntArray` /
    /// `FloatArray`; a read or write of `.block` / `.len` is therefore
    /// `getfield_gc` / `setfield_gc(l, int_items.block)` — the same field
    /// `_handle_list_call` and `rlist.py` `l.items` / `l.items = newitems`
    /// use. Without the flatten, Charon emits `FieldRead`/`FieldWrite(block)`
    /// on the nested `IntArray` copy, so heap CSE of `int_items.block`
    /// misses the access and a `getfield` of `IntArray.block` at offset 0
    /// loads the typed-block capacity header.
    pub(in crate::front::mir) fn flatten_list_storage_field(
        &self,
        inner: &Place,
        elem: &ProjectionElem,
    ) -> Result<Option<(String, String, Option<majit_ir::descr::StructId>)>, LowerError> {
        let Some(leaf_payload) = (match elem {
            ProjectionElem::Tagged(v) => v.as_object().and_then(|m| m.get("Field")),
            _ => return Ok(None),
        }) else {
            return Ok(None);
        };
        let Some((_, leaf_name, _, _, _)) = self.resolve_adt_field(&inner.ty, leaf_payload)? else {
            return Ok(None);
        };
        let mut cur = inner;
        loop {
            match &cur.kind {
                PlaceKind::Projection(next, ProjectionElem::Atom(s)) if s == "Deref" => {
                    cur = next;
                }
                PlaceKind::Projection(nested_base, ProjectionElem::Tagged(v)) => {
                    let Some(nested_payload) = v.as_object().and_then(|m| m.get("Field")) else {
                        return Ok(None);
                    };
                    let Some((owner, nested_name, nested_ty, owner_id, host_index)) =
                        self.resolve_adt_field(&nested_base.ty, nested_payload)?
                    else {
                        return Ok(None);
                    };
                    if is_flattened_storage_leaf(&owner, &nested_name, &leaf_name) {
                        return Ok(Some((
                            owner,
                            format!("{nested_name}.{leaf_name}"),
                            owner_id,
                        )));
                    }
                    // `heaptracker.py all_fielddescrs` recurses into an
                    // inlined `lltype.Struct`; `lltype.Struct._note_inlined_into`
                    // gives the nested field the outer `_gckind`. A
                    // `_first_struct` header (`lltype.py` `Struct._first_struct`:
                    // declared field 0 at ABI offset 0; `host_index ==
                    // Some((0, 0))` as in `gc_instance_first_struct_parent_root`)
                    // keeps the nested `FieldRead` whose base is the outer
                    // object. A later field, even at ABI offset 0, is
                    // composition. A non-first inlined struct must not intern
                    // `obj+offset` as a GCREF
                    // (`jtransform.py rewrite_op_getsubstruct`).
                    //
                    // The nested *field's* declared type is the gate. A Deref
                    // of a pointer field has `inner.ty` of the pointee STRUCT,
                    // which would flatten `(*obj.field).leaf` into
                    // `obj.field.leaf`; that second getfield is
                    // `jtransform.py rewrite_op_getfield` on the loaded
                    // pointer, not `_note_inlined_into`.
                    let Some(_) = tyref_by_value_struct_decl(
                        &nested_ty,
                        self.llbc,
                        self.tombstoned_leaves,
                        self.gc_struct_ids,
                        &self.raw_alloc_flavor_structs,
                        self.struct_fields,
                    ) else {
                        return Ok(None);
                    };
                    // `all_fielddescrs` walks a GcStruct. An enum variant
                    // payload (`Result::Err.__pos_0`) is a nested getfield
                    // on that variant, not an inlined GC substructure.
                    if tyref_is_enum_free(&nested_base.ty, self.llbc) {
                        return Ok(None);
                    }
                    if !owner_id
                        .as_ref()
                        .is_some_and(|id| self.gc_struct_ids.contains(id))
                    {
                        return Ok(None);
                    }
                    let Some(nested_off) =
                        self.struct_field_offset_from_payload(&nested_base.ty, nested_payload)?
                    else {
                        return Ok(None);
                    };
                    // `lltype.py` `Struct._first_struct`: declared field 0 at
                    // ABI offset 0. A later field at offset 0 still flattens.
                    if host_index == Some((0, 0)) && nested_off == 0 {
                        return Ok(None);
                    }
                    return Ok(Some((
                        owner,
                        format!("{nested_name}.{leaf_name}"),
                        owner_id,
                    )));
                }
                _ => return Ok(None),
            }
        }
    }

    /// `(*item).field` whose container is a `GcArray` ITEM and whose
    /// value is an inlined `lltype.Struct`.
    ///
    /// This is the decision for the leaf copy of a VALUE read
    /// ([`Self::resolve_place_as`]). `heaptracker.py`
    /// `all_interiorfielddescrs` raises `UnsupportedFieldExc` for
    /// `array(struct(struct))`, so the value is the leaves
    /// ([`Self::emit_inlined_struct_value_read`], `rordereddict.py`
    /// `DICTENTRY`). A shared or exclusive borrow of that field is the
    /// interior word ([`Self::lower_inline_substruct_address`],
    /// `InteriorPtrRepr.rtype_getattr`). The shared word is copied only
    /// where it escapes ([`Self::materialize_shared_interior_borrow`]).
    /// A shared borrow whose word could not be bound still copies here.
    fn place_is_gcarray_item_inlined_struct(&self, place: &Place) -> bool {
        let PlaceKind::Projection(inner, elem) = &place.kind else {
            return false;
        };
        if !inner.is_deref_projection() {
            return false;
        }
        let Some(field_payload) = elem.field_payload() else {
            return false;
        };
        if indexed_field_parts(field_payload).is_some_and(|(variant_idx, _)| variant_idx.is_some())
        {
            return false;
        }
        if tyref_is_enum_free(&inner.ty, self.llbc) {
            return false;
        }
        // Registry (`struct_root_template_is_gcarray_item`) or the scanned
        // two-field `GcArray` wrapper (`lltype.py` `GcArray` of `Struct`).
        // Either one copies the inlined struct as leaves.
        if !self.container_ty_is_gcarray_item(&inner.ty) && !self.ty_scan_is_item(&inner.ty) {
            return false;
        }
        let place_ty = tyref_subst_bound_typevar(&place.ty, &inner.ty, self.llbc);
        tyref_by_value_struct_decl(
            &place_ty,
            self.llbc,
            self.tombstoned_leaves,
            self.gc_struct_ids,
            &self.raw_alloc_flavor_structs,
            self.struct_fields,
        )
        .is_some()
    }

    /// The GC pointer a `p as usize` chain produced, if `var` is that
    /// address integer or an `r_uint` retype of it.
    pub(in crate::front::mir) fn address_cast_pointer(&self, var: &Variable) -> Option<Variable> {
        // Provenance is recorded at emit (`cast_ptr_to_int` /
        // `r_uint` / `Hint`) and follows `FrameState.copy` through
        // [`Self::inherit_copied_var`]. A miss after walking those
        // copies is "not an address word". Walking every op
        // (`resolve_to_producer_op`) here is O(graph) per SSA and is
        // what made production-LLBC lowering take minutes — the same
        // class as walking before `is_any_getslice_marker`.
        self.address_cast_origin_by_id(var.id())
    }

    /// `cast_ptr_to_int_src` keyed by the address word, walking
    /// `FrameState.copy` renames (`input_copied_from`). The loop body's
    /// inputarg is a fresh Variable; HashMap lookup of that copy misses
    /// without this walk.
    pub(in crate::front::mir) fn address_cast_origin_by_id(&self, start: u64) -> Option<Variable> {
        let mut id = start;
        let mut seen = std::collections::HashSet::new();
        loop {
            if let Some(orig) = self
                .cast_ptr_to_int_src
                .iter()
                .find(|(k, _)| k.id() == id)
                .map(|(_, v)| v.clone())
            {
                return Some(orig);
            }
            if let Some(orig) = self
                .raw_address_uint_src
                .iter()
                .find(|(k, _)| k.id() == id)
                .map(|(_, v)| v.clone())
            {
                return Some(orig);
            }
            if !seen.insert(id) || seen.len() > 64 {
                return None;
            }
            match self.input_copied_from.get(id) {
                Some(next) => id = next,
                None => return None,
            }
        }
    }

    /// The `rstr.py` `STR` a byte-view data pointer came from.
    ///
    /// `<[u8]>::as_ptr` is `cast_ptr_to_int` of the string
    /// (`slice_as_ptr_word`), so `p.add(i)` sees an Int. `ll_stritem_nonneg`
    /// takes the STR; recover it from `cast_ptr_to_int_src`. Walk until the
    /// GcRef header: one hop can stop on an intermediate address word, and
    /// `strgetitem` of that word assembles as `/ii>i`.
    ///
    /// A `__cast_instance_intrinsic` of a `FieldRead` / `Input` whose type
    /// is `Str` is the same header (`cast_pointer` is identity). Prefer
    /// that FieldRead so `strgetitem` names the getfield STR.
    pub(in crate::front::mir) fn string_repr_of_byte_view_ptr(&self, ptr: &Variable) -> Variable {
        let mut cur = ptr.clone();
        let mut seen = std::collections::HashSet::new();
        loop {
            if !seen.insert(cur.id()) || seen.len() > 16 {
                return cur;
            }
            if let Some(inner) = self.str_field_under_instance_cast(&cur) {
                cur = inner;
                continue;
            }
            if self.var_is_gc_string_repr(&cur) {
                return cur;
            }
            match self.address_cast_pointer(&cur) {
                Some(orig) if orig.id() != cur.id() => cur = orig,
                _ => return cur,
            }
        }
    }

    /// Operand of a `__cast_instance_intrinsic` whose producer is a STR
    /// FieldRead or `Input { ty: Str }`. A dest-is-str restore of a GCREF
    /// is not this case: that operand is not a Str-typed header.
    ///
    /// `FrameState.copy` mints a fresh Variable for extra-live (`input_copied_from`).
    /// `resolve_to_producer_op` returns none on a phi, so walk that rename
    /// the way [`Self::var_is_str_input`] does.
    fn str_field_under_instance_cast(&self, var: &Variable) -> Option<Variable> {
        let mut id = var.id();
        let mut seen = std::collections::HashSet::new();
        loop {
            if let Some(src) = self.str_field_under_instance_cast_at(id) {
                return Some(src);
            }
            if !seen.insert(id) || seen.len() > 64 {
                return None;
            }
            match self.input_copied_from.get(id) {
                Some(next) => id = next,
                None => return None,
            }
        }
    }

    fn str_field_under_instance_cast_at(&self, id: u64) -> Option<Variable> {
        let op = self.graph.blocks.iter().find_map(|block| {
            block
                .operations
                .iter()
                .find(|op| op.result.as_ref().is_some_and(|r| r.id() == id))
        })?;
        if crate::model::cast_instance_root(&op.kind).is_none() {
            return None;
        }
        let OpKind::Call { args, .. } = &op.kind else {
            return None;
        };
        let src = args.first().and_then(crate::model::LinkArg::as_variable)?;
        self.producer_is_str_header(src).then(|| src.clone())
    }

    fn producer_is_str_header(&self, var: &Variable) -> bool {
        let mut id = var.id();
        let mut seen = std::collections::HashSet::new();
        loop {
            let found = self.graph.blocks.iter().any(|block| {
                block.operations.iter().any(|op| {
                    op.result.as_ref().is_some_and(|r| r.id() == id)
                        && matches!(
                            &op.kind,
                            OpKind::FieldRead {
                                ty: ValueType::Str,
                                ..
                            } | OpKind::Input {
                                ty: ValueType::Str,
                                ..
                            }
                        )
                })
            });
            if found {
                return true;
            }
            if !seen.insert(id) || seen.len() > 64 {
                return false;
            }
            match self.input_copied_from.get(id) {
                Some(next) => id = next,
                None => return false,
            }
        }
    }

    /// `strgetitem` first operand is the STR (`history.py` `getkind` `'ref'`).
    /// A `Signed` recovery is the chars pointer (`CCHARP`); that assembles
    /// as `/ii>i`. Parameters are minted `Unknown` until
    /// [`paint_str_param_gcref`]; `Input { ty: Str }` is already the STR.
    pub(in crate::front::mir) fn var_is_gc_string_repr(&self, var: &Variable) -> bool {
        match crate::model::FunctionGraph::concretetype_of(var) {
            crate::model::ConcreteType::GcRef => true,
            crate::model::ConcreteType::Unknown => self.var_is_str_input(var),
            _ => false,
        }
    }

    pub(in crate::front::mir) fn var_is_str_input(&self, var: &Variable) -> bool {
        let mut id = var.id();
        let mut seen = std::collections::HashSet::new();
        loop {
            if self
                .graph
                .block(self.graph.startblock)
                .operations
                .iter()
                .any(|op| {
                    op.result.as_ref().is_some_and(|result| result.id() == id)
                        && matches!(
                            &op.kind,
                            OpKind::Input {
                                ty: ValueType::Str,
                                ..
                            }
                        )
                })
            {
                return true;
            }
            if !seen.insert(id) || seen.len() > 64 {
                return false;
            }
            match self.input_copied_from.get(id) {
                Some(next) => id = next,
                None => return false,
            }
        }
    }

    /// Recover the STR for a byte-view data pointer and stamp it `GcRef`
    /// so the assembler banks `strgetitem` as `/ri>i`.
    pub(in crate::front::mir) fn take_string_repr_gcref(&self, ptr: &Variable) -> Option<Variable> {
        let base = self.string_repr_of_byte_view_ptr(ptr);
        if !self.var_is_gc_string_repr(&base) {
            return None;
        }
        crate::model::FunctionGraph::set_concretetype_of_inline(
            &base,
            crate::model::ConcreteType::GcRef,
        );
        Some(base)
    }

    /// `var` is the reference `OwnerRootGuard::new` stored. A later
    /// Cast / `ptr::cast` of that word is identity, so the FieldRead
    /// stays the live value (`OwnerRootGuard::get`).
    ///
    /// `FrameState.copy` gives the successor a fresh Variable
    /// (`input_copied_from`); walk that rename the way a `FieldRead`
    /// of quasi-immutable `w_globals` does.
    pub(in crate::front::mir) fn guard_root_word(&self, var: &Variable) -> Option<Variable> {
        let mut id = var.id();
        let mut seen = std::collections::HashSet::new();
        loop {
            if self.guard_word_vars.iter().any(|known| known.id() == id) {
                return Some(var.clone());
            }
            if !seen.insert(id) || seen.len() > 64 {
                return None;
            }
            match self.input_copied_from.get(id) {
                Some(next) => id = next,
                None => return None,
            }
        }
    }

    /// `var` or the op that produced it (across one inputarg link) is a
    /// GCREF word built from an address cast.
    pub(in crate::front::mir) fn var_tracks_pointer_word(&self, var: &Variable) -> bool {
        if self.pointer_word_vars.contains(var) {
            return true;
        }
        let Some((block_id, idx)) = resolve_to_producer_op(&self.graph, var) else {
            return false;
        };
        self.graph
            .blocks
            .iter()
            .find(|block| block.id == block_id)
            .and_then(|block| block.operations.get(idx))
            .is_some_and(|op| {
                crate::model::cast_instance_root(&op.kind) == Some("GCREF")
                    || op
                        .result
                        .as_ref()
                        .is_some_and(|result| self.pointer_word_vars.contains(result))
            })
    }

    pub(in crate::front::mir) fn var_tracks_pointer_word_array(&self, var: &Variable) -> bool {
        if self.pointer_word_arrays.contains(var) {
            return true;
        }
        let Some((block_id, idx)) = resolve_to_producer_op(&self.graph, var) else {
            return false;
        };
        self.graph
            .blocks
            .iter()
            .find(|block| block.id == block_id)
            .and_then(|block| block.operations.get(idx))
            .and_then(|op| op.result.as_ref())
            .is_some_and(|result| self.pointer_word_arrays.contains(result))
    }

    /// TypeDecl of a one-integer tuple struct named by `place`, including
    /// through Deref of `&H` / `&mut H`. Same ADT test as
    /// `hasher_is_integer_repr` (`type_decl_is_by_value_integer_newtype`).
    fn integer_newtype_decl_of_place(&self, place: &Place) -> Option<&TypeDecl> {
        if let Some(node) =
            tyref_node(&place.ty, self.llbc).and_then(|node| strip_ty_wrappers(node, self.llbc))
            && let Some(decl) = self
                .llbc
                .type_by_id(adt_node_def_id(node).unwrap_or(u64::MAX))
            && type_decl_is_by_value_integer_newtype(decl, self.llbc)
        {
            return Some(decl);
        }
        self.borrowed_integer_newtype_decl(place)
    }

    fn borrowed_integer_newtype_decl(&self, place: &Place) -> Option<&TypeDecl> {
        match &place.kind {
            PlaceKind::Local(i) => tyref_borrowed_integer_newtype_def(
                &self.body.locals.locals.get(*i as usize)?.ty,
                self.llbc,
            ),
            PlaceKind::Projection(inner, _) => self.borrowed_integer_newtype_decl(inner),
            _ => None,
        }
    }

    /// Word a place aliases when it names borrowed IntegerRepr storage
    /// (`rint.py` `IntegerRepr` has no field). `&H` and `&mut H` are that
    /// word; Deref / field reborrows keep it (`mut_integer_newtype_alias_word`).
    fn borrowed_integer_newtype_place_word(&self, place: &Place) -> Option<Variable> {
        match &place.kind {
            PlaceKind::Local(i) => {
                let i = *i as usize;
                if self.is_cell_local(i) {
                    return None;
                }
                let loc = self.body.locals.locals.get(i)?;
                if !tyref_is_borrowed_integer_newtype(&loc.ty, self.llbc)
                    && self.mut_integer_newtype_alias_word(i).is_none()
                {
                    return None;
                }
                Some(self.local_var.get(i).and_then(Option::as_ref)?.link_word())
            }
            PlaceKind::Projection(inner, _) => self.borrowed_integer_newtype_place_word(inner),
            _ => None,
        }
    }

    /// Payload of a one-integer tuple struct. A `Ref` of this place
    /// aliases storage (`PtrRepr.rtype_setattr`); a Copy/Move of the
    /// payload of `&mut` IntegerRepr storage snapshots in
    /// `resolve_operand` (`rint.py` `IntegerRepr`). A shared or by-value
    /// field read is the word itself: Deref of `&H` must not load through
    /// the flattened word as an address (`SomeNone` on that load).
    fn resolve_integer_newtype_payload(
        &mut self,
        mir_bb: usize,
        inner: Place,
        _dest_ty: &TyRef,
    ) -> Result<Variable, LowerError> {
        if let Some(word) = self.borrowed_integer_newtype_place_word(&inner) {
            return Ok(word);
        }
        self.resolve_place(mir_bb, inner)
    }

    fn place_is_integer_newtype_payload_field(&self, place: &Place) -> bool {
        match &place.kind {
            PlaceKind::Projection(inner, elem) => {
                self.integer_newtype_field_projection(inner, elem)
            }
            _ => false,
        }
    }

    /// True when `place` names IntegerRepr storage a later store rebinds
    /// (`PtrRepr.rtype_setattr`). A shared or by-value wrapper is not
    /// that storage: field get is the word (`rint.py` `IntegerRepr`).
    fn place_aliases_mut_integer_newtype_storage(&self, place: &Place) -> bool {
        match &place.kind {
            PlaceKind::Local(i) => {
                let i = *i as usize;
                self.body
                    .locals
                    .locals
                    .get(i)
                    .is_some_and(|loc| tyref_is_borrowed_mut_integer_newtype(&loc.ty, self.llbc))
                    || self.mut_integer_newtype_alias_word(i).is_some()
            }
            PlaceKind::Projection(inner, _) => {
                self.place_aliases_mut_integer_newtype_storage(inner)
            }
            _ => false,
        }
    }

    fn resolve_integer_newtype_payload_use(
        &mut self,
        mir_bb: usize,
        place: Place,
    ) -> Result<Variable, LowerError> {
        if self.place_is_integer_newtype_payload_field(&place)
            && self.place_aliases_mut_integer_newtype_storage(&place)
        {
            let dest_ty = clone_tyref(&place.ty);
            let word = self.resolve_place(mir_bb, place)?;
            Ok(self.emit_integer_newtype_word_copy(mir_bb, word, &dest_ty))
        } else {
            self.resolve_place(mir_bb, place)
        }
    }

    fn emit_integer_newtype_word_copy(
        &mut self,
        mir_bb: usize,
        word: Variable,
        dest_ty: &TyRef,
    ) -> Variable {
        let result_ty = self.value_type_of(dest_ty);
        let fresh = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Signed);
        copy_concretetype(&word, &fresh);
        if fresh.concretetype().is_none() {
            crate::model::FunctionGraph::set_concretetype_of_inline(
                &fresh,
                crate::model::ConcreteType::Signed,
            );
        }
        let bb_id = self.emit_bb(mir_bb);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(fresh.clone()),
            kind: OpKind::UnaryOp {
                op: "same_as".to_string(),
                operand: word,
                result_ty,
            },
        });
        fresh
    }

    pub(in crate::front::mir) fn emit_projection_write(
        &mut self,
        mir_bb: usize,
        inner: Place,
        elem: ProjectionElem,
        mut value: LinkArg,
        dest_ty: &TyRef,
        value_ty: Option<&TyRef>,
    ) -> Result<(), LowerError> {
        // `rewrite_op_setfield` drops a void store (`getkind == 'v'`).
        // `RDict.hash_builder` is `BuildHasherDefault<H>` (`rordereddict.py`
        // has no hasher field).
        if tyref_is_void_zst(dest_ty, self.llbc) {
            return Ok(());
        }
        // Storing the interior word into a field whose type is `&K`.
        // `unionof` of `SomePtr` and `SomeInteriorPtr` raises `UnionError`
        // (`llannotation.py` `SomeInteriorPtr`, `annotator/model.py`
        // `unionof`) and specializes the callee. The copy is that
        // adaptation, at this store.
        if let LinkArg::Value(var) = &value
            && let Some(copied) = self.materialize_shared_interior_borrow(mir_bb, var, dest_ty)?
        {
            value = LinkArg::Value(copied);
        }
        // `IntegerRepr` has no field (`rint.py`): a store into the pointee's
        // only field is a store of the whole word. By-value rebinds the
        // local. A write through `&mut` rebinds that argument; the callee
        // returns the word and every caller rebinds (`ll_hash_int`).
        if self.integer_newtype_field_projection(&inner, &elem) {
            let borrowed = output_type_is_ref(&inner.ty, self.llbc);
            match &inner.kind {
                PlaceKind::Local(local) if !borrowed => {
                    let local = *local;
                    let variable = match value {
                        LinkArg::Value(variable) => variable,
                        constant @ LinkArg::Const(_) => {
                            let kind = tyref_to_value_type_with(
                                dest_ty,
                                self.llbc,
                                self.tombstoned_leaves,
                                self.gc_struct_ids,
                                &self.raw_alloc_flavor_structs,
                                self.struct_fields,
                            );
                            let op = link_arg_as_alias_op(&constant, &kind).ok_or_else(|| {
                                LowerError::Unsupported(format!(
                                    "bb{mir_bb}: integer-newtype field constant is not materialisable"
                                ))
                            })?;
                            let variable = self
                                .graph
                                .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                            let bb_id = self.emit_bb(mir_bb);
                            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                                result: Some(variable.clone()),
                                kind: op,
                            });
                            variable
                        }
                    };
                    if self.is_cell_local(local as usize) {
                        // A cell-backed wrapper local holds the address
                        // (`rdtoa.py` `strtod` `end_ptr`); the field store
                        // is `rewrite_op_raw_store` of the scalar.
                        self.emit_cell_store(mir_bb, local as usize, variable)?;
                        return Ok(());
                    }
                    self.local_var[local as usize] = Some(LocalValue::One(variable));
                    return Ok(());
                }
                PlaceKind::Projection(parent, ProjectionElem::Atom(s)) if s == "Deref" => {
                    // `IntegerRepr` has no field (`rint.py`). `(*self).0 = v`
                    // of `&mut IntKeyHasher` rebinds the hasher word
                    // (`ll_hash_int`). setfield of an Int-bank hasher would
                    // be `setfield_raw` of the hash value as an address.
                    if let PlaceKind::Local(local) = &parent.kind
                        && tyref_is_borrowed_mut_integer_newtype(&parent.ty, self.llbc)
                    {
                        let local = *local;
                        let variable = match value {
                            LinkArg::Value(variable) => variable,
                            constant @ LinkArg::Const(_) => {
                                let kind = tyref_to_value_type_with(
                                    dest_ty,
                                    self.llbc,
                                    self.tombstoned_leaves,
                                    self.gc_struct_ids,
                                    &self.raw_alloc_flavor_structs,
                                    self.struct_fields,
                                );
                                let op = link_arg_as_alias_op(&constant, &kind).ok_or_else(|| {
                                    LowerError::Unsupported(format!(
                                        "bb{mir_bb}: integer-newtype field constant is not materialisable"
                                    ))
                                })?;
                                let variable = self
                                    .graph
                                    .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                                let bb_id = self.emit_bb(mir_bb);
                                self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                                    result: Some(variable.clone()),
                                    kind: op,
                                });
                                variable
                            }
                        };
                        // `PtrRepr.rtype_setattr` writes the referenced
                        // storage. The formal and reborrows share that
                        // word; a scalar already read is a distinct
                        // Variable (`rint.py` `IntegerRepr`). A non-in-out
                        // body cannot return that word.
                        self.refuse_unsupported_mut_integer_newtype_store(mir_bb, local as usize)?;
                        self.rebind_mut_integer_newtype_local(local as usize, variable);
                        return Ok(());
                    }
                    // A `repr(transparent)` scalar borrow / cell address is
                    // the raw word (`rdtoa.py` `end_ptr`); `*p = v` is
                    // `rewrite_op_raw_store`.
                    let through_raw_cell = tyref_is_borrowed_transparent_scalar(
                        &parent.ty,
                        self.llbc,
                        self.tombstoned_leaves,
                        self.gc_struct_ids,
                        &self.raw_alloc_flavor_structs,
                        self.struct_fields,
                    ) || self.place_is_cell_address_repr(parent)?
                        || matches!(&parent.kind, PlaceKind::Local(local) if self.is_cell_local(*local as usize));
                    let next_elem = if through_raw_cell {
                        ProjectionElem::Atom("Deref".to_string())
                    } else {
                        elem
                    };
                    return self.emit_projection_write(
                        mir_bb,
                        clone_place(parent),
                        next_elem,
                        value,
                        dest_ty,
                        value_ty,
                    );
                }
                PlaceKind::Local(local) => {
                    let local = *local;
                    let through_raw_cell = tyref_is_borrowed_transparent_scalar(
                        &inner.ty,
                        self.llbc,
                        self.tombstoned_leaves,
                        self.gc_struct_ids,
                        &self.raw_alloc_flavor_structs,
                        self.struct_fields,
                    ) || self.is_cell_local(local as usize);
                    if through_raw_cell {
                        return self.emit_projection_write(
                            mir_bb,
                            Place {
                                kind: PlaceKind::Local(local),
                                ty: clone_tyref(&inner.ty),
                            },
                            ProjectionElem::Atom("Deref".to_string()),
                            value,
                            dest_ty,
                            value_ty,
                        );
                    }
                }
                PlaceKind::Projection(parent, projection) => {
                    return self.emit_projection_write(
                        mir_bb,
                        clone_place(parent),
                        clone_projection_elem(projection),
                        value,
                        dest_ty,
                        value_ty,
                    );
                }
                other => {
                    return Err(LowerError::Unsupported(format!(
                        "bb{mir_bb}: integer-newtype field write through {other:?}"
                    )));
                }
            }
        }
        // `(*s)[i] = value` over a pair slice, or `a[i] = value` over a
        // raw-buffer array, writes through the item pointer.
        if let ProjectionElem::Tagged(v) = &elem
            && let Some(index_payload) = v.get("Index")
            && let Some(seq) = self.item_seq_of_place(&inner)
        {
            let value = value.as_variable().cloned().ok_or_else(|| {
                LowerError::Schema(format!("bb{mir_bb}: pair slice item write of a constant"))
            })?;
            let value_ty = self.value_type_of(dest_ty);
            return self.pair_setitem(mir_bb, seq, &index_payload.clone(), value, &value_ty);
        }
        if let Some((owner, flat_name, owner_id)) =
            self.flatten_list_storage_field(&inner, &elem)?
        {
            let list_place = peel_nested_storage_place(inner);
            let base = self.resolve_place(mir_bb, list_place)?;
            let bb_id = self.emit_bb(mir_bb);
            let ty = self.value_type_of(dest_ty);
            let value = field_store_link_arg(value, &ty);
            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: None,
                kind: OpKind::FieldWrite {
                    base,
                    field: FieldDescriptor::new(flat_name, Some(owner)).with_owner_id(owner_id),
                    value,
                    ty,
                },
            });
            return Ok(());
        }
        // A plain `*p = v` (`__deref_write` Call below) reads a
        // materialised register: its Call args must be Variables, so a
        // constant operand must already have been forced to a Variable.
        // `field_write_inline_const` only mints a `LinkArg::Const` for the
        // setfield / setarrayitem targets (Field, `[i]`, aliased Deref),
        // never the plain-Deref Call, so this expect never trips.
        let value_var = |v: &LinkArg| {
            v.as_variable()
                .expect("__deref_write carries a materialised Variable value")
                .clone()
        };
        let inner_local = match &inner.kind {
            PlaceKind::Local(i) => Some(*i as usize),
            _ => None,
        };
        // `*pair.1 = v` is Deref of a Field place; the Call dest is the
        // tuple local under one or more Field projections.
        let provenance_local = field_chain_root_local(&inner);
        // `*slot = v` over a pair-slice item address (`IterMut` payload,
        // `first` / `get` of a mut slice): write through `ptr` at index 0.
        if matches!(elem, ProjectionElem::Atom(ref s) if s == "Deref")
            && let Some(local) = inner_local
            && matches!(
                self.local_var.get(local).and_then(|slot| slot.as_ref()),
                Some(LocalValue::ItemAddr(_))
            )
            && let Some((kind, item_ty)) = self.item_addr_slot_kind(local)
        {
            let addr = self.item_addr_var(mir_bb, local)?;
            let value = value.as_variable().cloned().ok_or_else(|| {
                LowerError::Schema(format!("bb{mir_bb}: pair slice item write of a constant"))
            })?;
            let index = self.emit_const_uint(mir_bb, 0);
            if let Some(one_word) = tyref_one_word_copy_struct_item(dest_ty, self.llbc) {
                let store_ty = one_word.word_value_type();
                let value = self.unwrap_one_word_struct_item(mir_bb, value, &one_word);
                self.emit_slice_setitem(mir_bb, addr, index, kind, value, &store_ty);
            } else {
                self.emit_slice_setitem(mir_bb, addr, index, kind, value, &item_ty);
            }
            return Ok(());
        }
        // `*slot = v` of an index-only interior (`InteriorPtrRepr` offsets
        // `[Index(0)]`): `setarrayitem_gc` on the parent array
        // (`jtransform.py` `rewrite_op_setarrayitem`).
        if matches!(elem, ProjectionElem::Atom(ref s) if s == "Deref")
            && let Some(local) = inner_local
            && let Some(interior) = self.index_only_interior_word(local)
        {
            let bb_id = self.emit_bb(mir_bb);
            let item_ty = clone_tyref(&inner.ty);
            let words = self.unpack_item_interior(bb_id, interior, &item_ty);
            let array_type_id = words
                .array_type_id
                .or_else(|| Some(OBJECT_REF_GCARRAY_TYPE_ID.to_string()));
            let nolength =
                crate::front::typestr::nolength_from_array_type_id(array_type_id.as_deref());
            let gckind = crate::front::typestr::gckind_from_array_type_id(array_type_id.as_deref());
            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: None,
                kind: OpKind::ArrayWrite {
                    base: words.array_ptr,
                    index: words.index,
                    value,
                    item_ty: ValueType::Ref(None),
                    array_type_id,
                    array: words.array,
                    nolength,
                    gckind,
                },
            });
            return Ok(());
        }
        // Container shape, captured before `inner` is consumed below —
        // the write-side counterpart of the `resolve_place` Field arm.
        let base_is_deref = inner.is_deref_projection();
        let _interior_dest = match &inner.kind {
            PlaceKind::Projection(pre, ProjectionElem::Atom(name)) if name == "Deref" => {
                match pre.kind {
                    PlaceKind::Local(local) => Some(local as usize),
                    _ => None,
                }
            }
            _ => None,
        };
        // RPython writeanalyze keys an array effect by the base box's
        // concrete ARRAY type (`op.args[0].concretetype`). Charon keeps the
        // same owner on the pre-projection Place, so preserve it before
        // consuming `inner`.
        let (value_local, index_spelling) = index_identity_inputs(&inner, self.llbc);
        let (projection_array_type_id, projection_array_nolength) =
            fixed_array_index_identity(value_local, &index_spelling);
        // `*p = v` on a `*mut T` is `raw_store` (`rewrite_op_raw_store`).
        // A `&mut T` is a field or array place, not an integer address,
        // except a borrow of an integer newtype whose pointee *is* the
        // word (`rint.py` `IntegerRepr` has no field).
        let deref_base_is_raw_ptr = tyref_node(&inner.ty, self.llbc)
            .and_then(|node| strip_ty_wrappers(node, self.llbc))
            .and_then(|node| node.as_object())
            .is_some_and(|obj| obj.contains_key("RawPtr"))
            || (self.raw_word_descr(dest_ty).is_some()
                && tyref_is_borrowed_transparent_scalar(
                    &inner.ty,
                    self.llbc,
                    self.tombstoned_leaves,
                    self.gc_struct_ids,
                    &self.raw_alloc_flavor_structs,
                    self.struct_fields,
                ));
        // `(*p).field = v` now projects `{"Field": [null, index]}` (or
        // `[variant, index]`). The read side resolves that index through
        // the base type; capture the type before `inner` is consumed.
        let field_base_ty = clone_tyref(&inner.ty);
        let cell_address_deref = matches!(&elem, ProjectionElem::Atom(s) if s == "Deref")
            && match inner_local {
                Some(local)
                    if !self.index_elem_alias.contains_key(&local)
                        && tyref_is_primitive_scalar(dest_ty, self.llbc)
                        && self.place_is_cell_address_repr(&inner)? =>
                {
                    true
                }
                _ => false,
            };
        // `*_4 = v` of `&mut (*self).0`: IntegerRepr has no field
        // (`rint.py`). The local aliases the hasher word
        // (`PtrRepr.rtype_setattr`).
        if matches!(&elem, ProjectionElem::Atom(s) if s == "Deref")
            && let Some(local) = inner_local
            && let Some(from) = self.mut_integer_newtype_alias_word(local)
        {
            let variable = match value {
                LinkArg::Value(variable) => variable,
                constant @ LinkArg::Const(_) => {
                    let kind = tyref_to_value_type_with(
                        dest_ty,
                        self.llbc,
                        self.tombstoned_leaves,
                        self.gc_struct_ids,
                        &self.raw_alloc_flavor_structs,
                        self.struct_fields,
                    );
                    let op = link_arg_as_alias_op(&constant, &kind).ok_or_else(|| {
                        LowerError::Unsupported(format!(
                            "bb{mir_bb}: integer-newtype deref constant is not materialisable"
                        ))
                    })?;
                    let variable = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    let bb_id = self.emit_bb(mir_bb);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(variable.clone()),
                        kind: op,
                    });
                    variable
                }
            };
            self.refuse_unsupported_mut_integer_newtype_store(mir_bb, local)?;
            self.rebind_locals_holding(&from, variable);
            return Ok(());
        }
        // Field-only interior: setfield on the owner Variable in `p`
        // (`InteriorPtrRepr.rtype_setattr`). Do not walk the recorded
        // Place — that names the owner MIR local, which may be dead.
        if matches!(&elem, ProjectionElem::Atom(s) if s == "Deref")
            && let Some(local) = inner_local
            && self.field_interior_store_at_use(mir_bb, local, value.clone())?
        {
            return Ok(());
        }
        if matches!(&elem, ProjectionElem::Atom(s) if s == "Deref")
            && let Some(local) = inner_local
            && self.scalar_address_store_at_use(mir_bb, local, value.clone())?
        {
            return Ok(());
        }
        // `*(tuple.1) = v` leftover of `Option<(&K, &mut V)>`
        // (`InteriorPtrRepr.rtype_setattr` field-only). Array leftover
        // falls through to `StoreThroughPtr`.
        if matches!(&elem, ProjectionElem::Atom(s) if s == "Deref")
            && let PlaceKind::Projection(base, field_elem) = &inner.kind
            && field_elem.field_payload().is_some()
            && let PlaceKind::Local(owner) = base.kind
            && self.leftover_remaining_pointer_store_at_use(
                mir_bb,
                owner as usize,
                field_elem,
                &inner.ty,
                value.clone(),
            )?
        {
            return Ok(());
        }
        // `self.0 = x` on the one-word handle. Resolving a MutRef
        // receiver FieldReads `value` into a temporary
        // (`emit_gc_mut_ref_field_read`); rebinding that temporary
        // does not write the cell. Assign the destination place
        // (`flowcontext.py` `STORE_FAST`) or the cell.
        if let ProjectionElem::Tagged(v) = &elem
            && let Some(field_payload) = v.as_object().and_then(|m| m.get("Field"))
            && self.is_error_carrier_payload_field(&inner.ty, field_payload)
        {
            let bb_id = self.emit_bb(mir_bb);
            return self.emit_error_carrier_word_store(mir_bb, bb_id, &inner, value);
        }
        let write_field_inner = match &elem {
            ProjectionElem::Tagged(v) if v.as_object().is_some_and(|m| m.contains_key("Field")) => {
                Some(clone_place(&inner))
            }
            _ => None,
        };
        let base = self.resolve_projection_base(mir_bb, inner)?;
        let bb_id = self.emit_bb(mir_bb);
        let op = match &elem {
            ProjectionElem::Atom(s) if s == "Deref" => {
                if let Some(alias) = inner_local
                    .and_then(|i| self.index_elem_alias.get(&i))
                    .cloned()
                {
                    // `*p = val` where `p` was bound by a
                    // devirtualized `index_mut` call is the write half
                    // of `arr[i] = val` — emit the array write
                    // directly (setarrayitem). Workspace / Vec
                    // consumers re-resolve through `local_var` because
                    // the index call terminates its own block and
                    // those locals may be rebound to fresh inputarg
                    // Variables here. Fixed-array `IndexMut` captured
                    // the call-time Variables (`rlist.py`
                    // `rtype_setitem` / `ll_setitem_fast`); `ssa.py`
                    // `SSA_to_SSI` threads them into this block, so a
                    // later binding of the MIR local cannot redirect
                    // the store.
                    let base_var = alias.base_var.clone();
                    let (mut arr, idx) = if alias.captured_operands {
                        (alias.base_var, alias.index_var)
                    } else {
                        (
                            self.realias_operand(alias.base_local, alias.base_var),
                            self.realias_operand(alias.index_local, alias.index_var),
                        )
                    };
                    // The read already used `ll_items` (`block`). Preferring
                    // the wrapper local here would cast `BytesArray` to
                    // `[str]` without that field (`ll_setitem_fast`).
                    if let Some(owner) = alias.items_owner
                        && alias.base_local.is_some()
                    {
                        arr = self.emit_string_array_items_read(bb_id, arr, owner);
                    }
                    if let Some(kind) = alias.rust_vec {
                        // Call.args are Variables (`emit_constant` /
                        // `resolve_operand`). `field_write_inline_const`
                        // keeps a pooled int on `setarrayitem` as
                        // `LinkArg::Const`; this helper is a Call, so
                        // materialise first (`rlist.py` `ll_setitem`).
                        let item_ty = tyref_to_value_type_with(
                            dest_ty,
                            self.llbc,
                            self.tombstoned_leaves,
                            self.gc_struct_ids,
                            &self.raw_alloc_flavor_structs,
                            self.struct_fields,
                        );
                        let value_var = match &value {
                            LinkArg::Value(var) => var.clone(),
                            LinkArg::Const(_) => {
                                let op =
                                    link_arg_as_alias_op(&value, &item_ty).ok_or_else(|| {
                                        LowerError::Unsupported(format!(
                                            "bb{mir_bb}: Vec setitem constant is not a pooled \
                                             int, bool, or float"
                                        ))
                                    })?;
                                let var = self
                                    .graph
                                    .alloc_value_var_with_type(concretetype_for_field(&item_ty));
                                self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                                    result: Some(var.clone()),
                                    kind: op,
                                });
                                var
                            }
                        };
                        let op = OpKind::Call {
                            target: CallTarget::FunctionPath {
                                segments: rust_vec_helper_segments(
                                    majit_ir::rvec::VecOp::SetItem,
                                    kind,
                                ),
                                resolved_path: None,
                                fun_decl_id: None,
                                generic_rust_args: Vec::new(),
                                specialization: crate::parse::GraphSpecialization::Regular,
                                is_closure_body: false,
                            },
                            args: crate::model::call_args(vec![arr, idx, value_var]),
                            result_ty: ValueType::Void,
                        };
                        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                            result: None,
                            kind: op,
                        });
                        return Ok(());
                    }
                    if alias.array_type_id.as_deref() == Some(STRING_GCREF_GCARRAY_TYPE_ID) {
                        // The manual Rust shadow-stack reload is the internal
                        // GCREF word. At the source graph boundary RPython's
                        // rlist recasts it to the external StringRepr before
                        // setitem; the typer lowers this marker back to the
                        // exact cast_opaque_ptr operation.
                        value = self.narrow_value_to_instance_root(bb_id, value, "str");
                    } else if let Some(item) =
                        alias.list_root.as_deref().and_then(list_spelling_item)
                    {
                        // Same external-item boundary as `FixedObjectArray::set_ref`:
                        // setitem must see the element class before the ListDef
                        // generalizes (`ll_setitem_fast`, `rlist.py`).
                        value = self.narrow_value_to_instance_root(bb_id, value, item);
                    }
                    let cast_root = if let Some(root) = alias.list_root.as_deref() {
                        Some(root)
                    } else {
                        match alias.array_type_id.as_deref() {
                            Some("[i64]" | "[f64]") => alias.array_type_id.as_deref(),
                            Some(id) if id == STRING_GCREF_GCARRAY_TYPE_ID => Some(id),
                            _ => None,
                        }
                    };
                    let arr = if let Some(root) = cast_root {
                        if root == STRING_GCREF_GCARRAY_TYPE_ID {
                            self.narrow_gcref_items_to_str_list(bb_id, arr)
                        } else {
                            self.narrow_value_to_instance_root(bb_id, LinkArg::Value(arr), root)
                                .as_variable()
                                .expect("a materialized typed-items base stays a Variable")
                                .clone()
                        }
                    } else {
                        arr
                    };
                    let stored_is_pointer_word = value
                        .as_variable()
                        .is_some_and(|var| self.var_tracks_pointer_word(var));
                    if stored_is_pointer_word {
                        self.pointer_word_arrays.insert(arr.clone());
                        self.pointer_word_arrays.insert(base_var);
                    }
                    let item_ty = if stored_is_pointer_word {
                        ValueType::Ref(None)
                    } else {
                        alias.item_ty.clone()
                    };
                    OpKind::ArrayWrite {
                        base: arr,
                        index: idx,
                        value: value.clone(),
                        item_ty,
                        array_type_id: alias.array_type_id.clone(),
                        array: None,
                        nolength: crate::front::typestr::nolength_from_array_type_id(
                            alias.array_type_id.as_deref(),
                        ),
                        gckind: crate::front::typestr::gckind_from_array_type_id(
                            alias.array_type_id.as_deref(),
                        ),
                    }
                } else if let Some(local) = inner_local
                    && !self.index_elem_alias.contains_key(&local)
                    && let Some((item_ty, array_type_id)) =
                        raw_ptr_typed_items_element(&field_base_ty, self.llbc, self.struct_fields)
                    && base_traces_to_typed_items_block_accessor(self.body, local, self.llbc)
                {
                    // `*(typed_items_block_items_base(..) as *mut i64) = v`
                    // is `setarrayitem` on `GcArray(Signed|Float)` at index 0,
                    // the write half of the `getarrayitem` the matching deref
                    // read emits. `heap.py` `emitting_operation` treats
                    // `raw_store` as having no effect on GC array caches, so
                    // a later `getarrayitem` would reuse the pre-store word.
                    // `.add(idx)` stores already take the `index_elem_alias`
                    // arm above.
                    let arr = self
                        .narrow_value_to_instance_root(
                            bb_id,
                            LinkArg::Value(base.clone()),
                            &array_type_id,
                        )
                        .as_variable()
                        .expect("a materialized typed-items base stays a Variable")
                        .clone();
                    let index = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(index.clone()),
                        kind: OpKind::ConstInt(0),
                    });
                    OpKind::ArrayWrite {
                        base: arr,
                        index,
                        value: value.clone(),
                        item_ty,
                        array_type_id: Some(array_type_id.clone()),
                        array: None,
                        nolength: crate::front::typestr::nolength_from_array_type_id(Some(
                            array_type_id.as_str(),
                        )),
                        gckind: crate::front::typestr::gckind_from_array_type_id(Some(
                            array_type_id.as_str(),
                        )),
                    }
                } else if cell_address_deref
                    && let Some((item_ty, itemsize, is_item_signed)) = self.raw_word_descr(dest_ty)
                {
                    // `let p = &mut *(*env).flag; *p = v;`: `p` is the
                    // cell address. `rewrite_op_raw_store` stores the
                    // pointee through that word.
                    emit_raw_cell_store(
                        &mut self.graph,
                        bb_id,
                        base.clone(),
                        value_var(&value),
                        item_ty,
                        itemsize,
                        is_item_signed,
                    );
                    return Ok(());
                } else if let Some(local) = inner_local
                    && !self.is_field_interior_local(local)
                    && let Some(referent) = self.atomic_ref_place.get(&local).map(clone_place)
                {
                    // `*p = v` where `p` was bound as `&mut place` is that
                    // place's store: `setfield` / `setarrayitem`
                    // (`rewrite_op_setfield`), the same place
                    // `concrete_borrow_place` recovers for `mem::replace`.
                    // Field-only interiors setattr above
                    // (`InteriorPtrRepr.rtype_setattr`); they are not
                    // recorded, and this walk must not recover the owner
                    // MIR local.
                    let place = self.concrete_borrow_place(referent);
                    match place.kind {
                        PlaceKind::Projection(field_inner, elem) => {
                            let same_deref = matches!(
                                (&field_inner.kind, &elem),
                                (PlaceKind::Local(i), ProjectionElem::Atom(name))
                                    if *i as usize == local && name == "Deref"
                            );
                            if !same_deref {
                                let ty = clone_tyref(&place.ty);
                                return self.emit_projection_write(
                                    mir_bb,
                                    *field_inner,
                                    elem,
                                    value,
                                    &ty,
                                    None,
                                );
                            }
                        }
                        PlaceKind::Local(i) => {
                            let i = i as usize;
                            if self.is_cell_local(i) {
                                self.emit_cell_store(mir_bb, i, value_var(&value))?;
                                return Ok(());
                            }
                            self.local_var[i] = Some(LocalValue::One(value_var(&value)));
                            return Ok(());
                        }
                        _ => {}
                    }
                    match self.deref_word_store_or_decline(
                        mir_bb,
                        bb_id,
                        inner_local,
                        provenance_local,
                        base,
                        value_var(&value),
                        dest_ty,
                        deref_base_is_raw_ptr,
                    )? {
                        Some(op) => op,
                        None => return Ok(()),
                    }
                } else {
                    // A store this front end cannot name as a field, an
                    // array element, or a raw word must not become a
                    // symbolic `__deref_write`: that path has no code
                    // address. Decline the graph so the caller residualizes
                    // the helper that contains the store.
                    match self.deref_word_store_or_decline(
                        mir_bb,
                        bb_id,
                        inner_local,
                        provenance_local,
                        base,
                        value_var(&value),
                        dest_ty,
                        deref_base_is_raw_ptr,
                    )? {
                        Some(op) => op,
                        None => return Ok(()),
                    }
                }
            }
            ProjectionElem::Tagged(v) => {
                if let Some(field_payload) = v.as_object().and_then(|m| m.get("Field")) {
                    // A marked exception class stores a by-value `String`
                    // as one rstr attr. The three-word rust-heap header
                    // must not be copied leaf-by-leaf, and an offset-0
                    // move must not overwrite the class word.
                    let store_rstr_attr = self.exception_disc_info_for_ty(&field_base_ty).is_some()
                        && tyref_is_by_value_alloc_string(dest_ty, self.llbc);
                    // Same seam for a by-value `Vec<String>`: one list word,
                    // not a leaf copy of `{cap, ptr, len}` over the class word.
                    let store_list_of_str =
                        self.exception_disc_info_for_ty(&field_base_ty).is_some()
                            && tyref_is_by_value_vec_string(dest_ty, self.llbc);
                    // A by-value raw-flavor struct is one `*mut T` word.
                    // The moved bytes are boxed later; copying the struct
                    // over the class word would publish the interior.
                    let store_raw_owned = self.exception_disc_info_for_ty(&field_base_ty).is_some()
                        && tyref_is_by_value_raw_flavor_struct(
                            dest_ty,
                            self.llbc,
                            &self.raw_alloc_flavor_structs,
                        );
                    // A multi-word inline field is the aggregate, not a
                    // pointer. Storing the temporary's address into the
                    // first word overwrites the discriminant.
                    if !store_rstr_attr
                        && !store_list_of_str
                        && !store_raw_owned
                        && self.struct_field_offset_from_payload(&field_base_ty, field_payload)?
                            == Some(0)
                        && let Some(plan) = self.move_plan(dest_ty)?
                        && !plan.arms.is_empty()
                        && let LinkArg::Value(src) = &value
                    {
                        self.write_aggregate_into(mir_bb, &base, &plan, src)?;
                        return Ok(());
                    }
                    // A by-value store of an inlined struct is one setfield
                    // per inner leaf (`heaptracker.py all_fielddescrs`
                    // recursion; `jtransform.py rewrite_op_getsubstruct`).
                    // The typeptr leaf stays for `rewrite_op_setfield` /
                    // `is_typeptr_getset` to drop on a vtable object.
                    // An integer newtype (`VersionTag(u64)`) is one word
                    // (`history.getkind`): leaf-copy would GETFIELD
                    // `__pos_0` with that Int as the base.
                    //
                    // `lltype.Struct._note_inlined_into` inlines a GcStruct
                    // only as the first field of another GcStruct;
                    // `heaptracker.all_fielddescrs` recurses only into
                    // `lltype.Struct` fields. An enum variant payload is a
                    // nested getfield of `__pos_0` on that variant, not an
                    // inlined Struct of the variant owner — the same skip
                    // `flatten_list_storage_field` takes via
                    // `tyref_is_enum_free`. `struct_field_offset_from_payload`
                    // returns None when `variant_idx.is_some()`; that is
                    // "not an inlined struct field", not a nonzero inlined
                    // offset for `nest_inline_leaf`.
                    // `e.field = v` copies those leaves only when `v` has
                    // the place's type (`inlined_struct_store_ty`).
                    // `lltype.py` `_interior_ptr` stores one primitive or
                    // pointer otherwise.
                    let struct_ty = inlined_struct_store_ty(dest_ty, value_ty, self.llbc);
                    if !store_rstr_attr
                        && !store_list_of_str
                        && !store_raw_owned
                        && !tyref_is_enum_free(&field_base_ty, self.llbc)
                        && indexed_field_parts(field_payload)
                            .is_none_or(|(variant_idx, _)| variant_idx.is_none())
                        && let Some(nested) = tyref_by_value_struct_decl(
                            struct_ty.as_ref(),
                            self.llbc,
                            self.tombstoned_leaves,
                            self.gc_struct_ids,
                            &self.raw_alloc_flavor_structs,
                            self.struct_fields,
                        )
                    {
                        let src = value.as_variable().cloned().ok_or_else(|| {
                            LowerError::Unsupported(format!(
                                "bb{mir_bb}: by-value store of an inlined struct field needs a variable"
                            ))
                        })?;
                        let field_offset =
                            self.struct_field_offset_from_payload(&field_base_ty, field_payload)?;
                        let container_field = match self
                            .resolve_adt_field(&field_base_ty, field_payload)?
                        {
                            Some((owner_root, field_name, _field_ty, owner_id, host_index)) => {
                                FieldDescriptor::new(field_name, Some(owner_root))
                                    .with_owner_id(owner_id)
                                    .with_owner_declared_gc(container_declared_gc(
                                        &field_base_ty,
                                        self.llbc,
                                        self.gc_struct_ids,
                                        self.immutable_fields,
                                        &self.raw_alloc_flavor_structs,
                                    ))
                                    .with_base_is_deref(base_is_deref)
                                    .with_host_index(host_index)
                            }
                            None => {
                                FieldDescriptor::new(field_label_from_payload(field_payload), None)
                                    .with_base_is_deref(base_is_deref)
                            }
                        };
                        // `lltype.py` `Struct._first_struct`: declared field 0
                        // at ABI offset 0. `gc_instance_first_struct_parent_root`
                        // uses `host_index == Some((0, 0))` for that field.
                        let is_first_struct =
                            container_field.host_index == Some((0, 0)) && field_offset == Some(0);
                        // Scanned item: leaves are `setinteriorfield`, not
                        // `setfield` of a byte address
                        // (`rptr.py` `InteriorPtrRepr.rtype_setattr`).
                        // A by-value local of the same struct has no item
                        // pointer and keeps the leaf copy.
                        if let Some(slot) = write_field_inner.as_ref() {
                            // Path from the ITEM down to the struct being
                            // copied (`rtype_setattr`). `container_alias_access`
                            // already includes the word's `Field` offsets.
                            // The index-only arm adds those offsets only
                            // when that access did not, then the fields
                            // still on the slot and this field.
                            let slot_fields = self.container_deref_fields(slot)?;
                            if let Some((path, words)) =
                                self.container_alias_access(mir_bb, slot, &container_field.name)?
                            {
                                self.store_by_value_into_item(
                                    bb_id,
                                    &words,
                                    &src,
                                    nested,
                                    struct_ty.as_ref(),
                                    container_field.owner_root.as_deref(),
                                    &path,
                                );
                                return Ok(());
                            }
                            if self.ty_scan_is_item(&field_base_ty)
                                && let Some(words) = self.item_interior_words(mir_bb, slot)?
                            {
                                let word = slot_fields
                                    .as_ref()
                                    .and_then(|(local, _, _)| self.bound_local_var(*local));
                                let mut path = word
                                    .as_ref()
                                    .and_then(interior_field_offset_names)
                                    .unwrap_or_default();
                                if let Some((_, _, extra)) = slot_fields {
                                    path.extend(extra);
                                }
                                path.push(container_field.name.clone());
                                self.store_by_value_into_item(
                                    bb_id,
                                    &words,
                                    &src,
                                    nested,
                                    struct_ty.as_ref(),
                                    container_field.owner_root.as_deref(),
                                    &path,
                                );
                                return Ok(());
                            }
                        }
                        self.emit_inlined_struct_leaf_copy(
                            mir_bb,
                            &base,
                            &src,
                            nested,
                            struct_ty.as_ref(),
                            &container_field,
                            is_first_struct,
                            field_offset.is_some(),
                        );
                        return Ok(());
                    }
                    let inner = write_field_inner
                        .as_ref()
                        .expect("Field write cloned the inner Place");
                    self.emit_resolved_adt_field_write(
                        mir_bb,
                        base,
                        inner,
                        field_payload,
                        dest_ty,
                        value,
                    )?;
                    return Ok(());
                } else if let Some(index_payload) = v.as_object().and_then(|m| m.get("Index")) {
                    if index_payload
                        .get("from_end")
                        .and_then(serde_json::Value::as_bool)
                        == Some(true)
                    {
                        return Err(LowerError::Unsupported(format!(
                            "bb{mir_bb}: suffix index store into an array with no length"
                        )));
                    }
                    let idx_var = self.index_offset_var(mir_bb, index_payload)?;
                    // The element place type of `GcRef` peels to the inner
                    // `usize`. A word built from an address cast is
                    // `Ptr(GCREF)`, same as `GcRef::NULL`, so the store's
                    // item kind has to be that pointer.
                    let stored_is_pointer_word = value
                        .as_variable()
                        .is_some_and(|var| self.var_tracks_pointer_word(var));
                    if stored_is_pointer_word {
                        self.pointer_word_arrays.insert(base.clone());
                    }
                    let item_ty = if stored_is_pointer_word {
                        ValueType::Ref(None)
                    } else {
                        self.value_type_of(dest_ty)
                    };
                    OpKind::ArrayWrite {
                        base,
                        index: idx_var,
                        value: value.clone(),
                        item_ty,
                        gckind: crate::front::typestr::gckind_from_array_type_id(
                            projection_array_type_id.as_deref(),
                        ),
                        array_type_id: projection_array_type_id.clone(),
                        array: None,
                        nolength: projection_array_nolength,
                    }
                } else {
                    return Err(LowerError::Unsupported(format!(
                        "bb{mir_bb}: ProjectionElem::Tagged write not handled: {v}"
                    )));
                }
            }
            ProjectionElem::Atom(s) => {
                return Err(LowerError::Unsupported(format!(
                    "bb{mir_bb}: ProjectionElem::Atom({s}) write not handled"
                )));
            }
        };
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: None,
            kind: op,
        });
        Ok(())
    }

    /// One-word `*p = v`: a raw pointer to a scalar, or a borrowed
    /// `&mut T` of a primitive scalar whose place `atomic_ref_place`
    /// did not recover (the pointer is a closure-env field holding a
    /// raw cell address). Multi-word pointees use `move_plan` /
    /// `rffi.py` `_get_structcopy_fn`.
    fn one_word_deref_store_descr(
        &self,
        dest_ty: &TyRef,
        deref_base_is_raw_ptr: bool,
    ) -> Option<(ValueType, usize, bool)> {
        if deref_base_is_raw_ptr {
            if let Some(descr) = self.raw_word_descr(dest_ty) {
                // `rewrite_op_raw_store` stores a raw word. A GC `Ref`
                // pointee is `setfield` of a GC struct (`rewrite_op_setfield`);
                // `gc_mut_ref_param_root` already took FieldWrite of `value`.
                if !matches!(descr.0, ValueType::Ref(_)) {
                    return Some(descr);
                }
            }
        }
        // `&mut bool` (and other primitive scalars) behind a pointer
        // field: the Deref inner is a Field, not a Local, so
        // `atomic_ref_place` does not fire. The parent allocated a
        // Char-varsize cell (`lltype.malloc` flavor='raw' / `rdtoa.py`
        // `strtod` `end_ptr`); this store is `rewrite_op_raw_store`
        // through that cell. A GC instance field of the env is
        // `rewrite_op_setfield`. A transparent GCREF newtype (`PyError`)
        // is not a primitive scalar and still declines rather than
        // `raw_store` of a GCREF.
        if !deref_base_is_raw_ptr
            && tyref_is_primitive_scalar(dest_ty, self.llbc)
            && let Some(descr) = self.raw_word_descr(dest_ty)
        {
            return Some(descr);
        }
        None
    }

    fn through_ptr_leaf_word(&self, ty: &TyRef) -> bool {
        tyref_by_value_struct_decl(
            ty,
            self.llbc,
            self.tombstoned_leaves,
            self.gc_struct_ids,
            &self.raw_alloc_flavor_structs,
            self.struct_fields,
        )
        .is_none()
            && (tyref_is_primitive_scalar(ty, self.llbc)
                || tyref_is_gcref_spelling(ty, self.llbc)
                || output_type_is_objectptr(ty, self.llbc)
                || self.through_ptr_niche_option_gc_word(ty)
                || self.through_ptr_raw_niche_option_word(ty).is_some()
                || tyref_node(ty, self.llbc).is_some_and(|n| {
                    json_ty_thin_ptr_pointee_is_declared_gc(n, self.llbc, self.gc_struct_ids)
                }))
    }

    /// A pointer-niche `Option` whose word is a GC pointer: a GC payload
    /// (`tyref_niche_option_gc_payload_spelling`), the MutRef cell of
    /// `Option<&mut T>` (`tyref_option_gc_mut_ref_cell_root`), or the
    /// remaining-pointer interior of `Option<&mut *mut T>`
    /// (`tyref_option_remaining_pointer_slot` / `rptr.py`
    /// `InteriorPtrRepr`; `lowleveltype` is parentptrtype, so
    /// `history.getkind` is `'r'`). Load is `LoadThroughPtr` then
    /// `getinteriorfield` (`InteriorPtrRepr.rtype_getattr`); store is
    /// `StoreThroughPtr` then `setinteriorfield`
    /// (`InteriorPtrRepr.rtype_setattr`).
    fn through_ptr_niche_option_gc_word(&self, ty: &TyRef) -> bool {
        tyref_niche_option_gc_payload_spelling(
            ty,
            self.llbc,
            self.gc_struct_ids,
            &self.raw_alloc_flavor_structs,
        )
        .is_some()
            || tyref_option_gc_mut_ref_cell_root(
                ty,
                self.llbc,
                self.tombstoned_leaves,
                self.gc_struct_ids,
                &self.raw_alloc_flavor_structs,
                self.struct_fields,
            )
            .is_some()
            || tyref_option_remaining_pointer_slot(ty, self.llbc)
    }

    /// A pointer-niche `Option` whose word is not a GC pointer
    /// (`through_ptr_niche_option_gc_word`) is one raw pointer word.
    /// `history.getkind` of a raw `Ptr` is `'int'`, so
    /// `rewrite_op_getinteriorfield` / `rewrite_op_setinteriorfield` move
    /// it as an integer word, like the thin pointer of
    /// `json_ty_raw_store_descr`.
    fn through_ptr_raw_niche_option_word(&self, ty: &TyRef) -> Option<RawWordDescr> {
        let node = tyref_node(ty, self.llbc)?;
        if !json_ty_is_niche_option_word(node, self.llbc)
            || self.through_ptr_niche_option_gc_word(ty)
        {
            return None;
        }
        Some(RawWordDescr {
            item_ty: ValueType::Int,
            itemsize: crate::layout::target_word_size(),
            is_item_signed: false,
        })
    }

    /// The word behind `*p` when `p` is a call-returned exclusive `&mut T`
    /// (or a field of a returned tuple/struct) of a leaf word, the pointer
    /// [`Self::deref_word_store_or_decline`] stores through. `Some(None)` is
    /// a GC word, never a `raw_load` word (`jtransform.py
    /// rewrite_op_raw_load`); `Some(Some(descr))` is a primitive word or a
    /// raw pointer word (`through_ptr_raw_niche_option_word`). The
    /// pointer's repr then picks `getinteriorfield` (`rptr.py
    /// InteriorPtrRepr.rtype_getattr`) or `raw_load`. A shared `&T` of a
    /// field is the field word itself, so it is not such a pointer.
    fn call_result_through_ptr_word(
        &self,
        inner: &Place,
        pointee: &TyRef,
    ) -> Option<Option<RawWordDescr>> {
        if let PlaceKind::Local(local) = inner.kind
            && (self.atomic_ref_place.contains_key(&(local as usize))
                || self.index_elem_alias.contains_key(&(local as usize))
                || self
                    .const_byte_str_locals
                    .get(local as usize)
                    .copied()
                    .unwrap_or(false))
        {
            return None;
        }
        if !tyref_is_mut_ref(&inner.ty, self.llbc)
            || !self.through_ptr_leaf_word(pointee)
            || !field_chain_root_local(inner)
                .is_some_and(|local| self.deref_base_is_call_result(local))
        {
            return None;
        }
        if let Some(raw) = self.through_ptr_raw_niche_option_word(pointee) {
            return Some(Some(raw));
        }
        if !tyref_is_primitive_scalar(pointee, self.llbc) {
            return Some(None);
        }
        function_local_primitive_cell_descr(pointee, self.llbc, self.gc_struct_ids).map(
            |(item_ty, itemsize, is_item_signed)| {
                Some(RawWordDescr {
                    item_ty,
                    itemsize,
                    is_item_signed,
                })
            },
        )
    }

    /// Dest-local primitive case of [`Self::call_result_through_ptr_word`].
    /// Evaluated once at the Call dest; later uses read the binding.
    ///
    /// Exclusive `&mut T` of a callee the flow space lowers
    /// (`deref_base_is_call_result`) is `Interior` (`InteriorPtrRepr` /
    /// `_interior_ptr_type_with_index`). A shared `&T` of that callee is
    /// the field word itself (`None`: not a ScalarAddress; `*dest` is the
    /// word). A host/opaque callee (`&T` or `&mut T`) is `Raw`
    /// (`cast_ptr_to_adr`). GC-word dests are outside ScalarAddress.
    pub(in crate::front::mir) fn dest_scalar_address_kind(
        &self,
        dest_local: usize,
        dest_ty: &TyRef,
    ) -> Option<ScalarAddressKind> {
        if self.deref_base_is_call_result(dest_local) {
            if tyref_is_mut_ref(dest_ty, self.llbc) {
                Some(ScalarAddressKind::Interior)
            } else {
                None
            }
        } else {
            Some(ScalarAddressKind::Raw)
        }
    }

    /// `*p = v` when `p` is not a field or array reborrow.
    ///
    /// A multi-word pointee is the field-wise move `exchange_deref_aggregate`
    /// already emits for `mem::replace` (`rffi.py` `_get_structcopy_fn`).
    /// A one-word raw pointer is `raw_store` at offset 0
    /// (`rewrite_op_raw_store`). A `TypedItemsBlock` word is `setarrayitem`
    /// and is emitted before this helper (`emit_projection_write`).
    /// Anything else declines the graph: a symbolic `__deref_write` has no
    /// code address.
    ///
    /// `Ok(None)` means the field writes were already pushed.
    pub(in crate::front::mir) fn deref_word_store_or_decline(
        &mut self,
        mir_bb: usize,
        bb_id: BlockId,
        inner_local: Option<usize>,
        provenance_local: Option<usize>,
        base: Variable,
        value: Variable,
        dest_ty: &TyRef,
        deref_base_is_raw_ptr: bool,
    ) -> Result<Option<OpKind>, LowerError> {
        // A GC reference behind `&mut` lives in a one-field GC cell for
        // the duration of the borrow. Copy-in/copy-out is exact because
        // the borrow is exclusive and does not outlive the call. Raw
        // memory cannot hold a GC reference, so `*p = v` writes the
        // cell's `value` field.
        // `*p = PyError(word)`: the handle is the GCREF local
        // (`shadowstack.py expand_pop_roots`), not a heap slot.
        // `jtransform.py is_typeptr_getset` drops typeptr because
        // `rewrite_op_malloc` / `llmodel.py bh_new_with_vtable` stamps it.
        if self.ty_is_error_carrier(dest_ty) || tyref_is_error_carrier(dest_ty, self.llbc) {
            return self.emit_error_carrier_deref_store(
                mir_bb,
                bb_id,
                inner_local,
                base,
                value,
                dest_ty,
            );
        }
        if let Some(local) = inner_local
            && self.gc_mut_ref_param_root(local).is_some()
            && self
                .body
                .locals
                .locals
                .get(local)
                .is_some_and(|local| tyref_is_nested_mut_ref(&local.ty, self.llbc))
            && tyref_mut_ref_pointee(dest_ty, self.llbc).is_some()
        {
            // `rptr.py` `PtrRepr.rtype_setattr`: writing through the outer
            // pointer replaces its pointer-valued field. The current carrier
            // has only the innermost MutRef cell, so lowering this as a write
            // to that cell's `value` would silently overwrite the pointee.
            return Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: write through nested mutable reference requires an outer cell"
            )));
        }
        if let Some(local) = inner_local
            && let Some(root) = self.gc_mut_ref_param_root(local)
        {
            return Ok(Some(OpKind::FieldWrite {
                base,
                field: FieldDescriptor::new("value", Some(root)),
                value: LinkArg::Value(value),
                ty: ValueType::Ref(None),
            }));
        }
        // `*(&obj.cell).as_ptr() = v` is `obj.cell = v`. The cell
        // address is a `taken_by_address` FieldRead; a store through it
        // would assemble `setfield_gc` on the interior
        // (`jtransform.py` `rewrite_op_setfield` barriers a gc STRUCT).
        if let Some(OpKind::FieldRead {
            base: owner,
            mut field,
            ..
        }) = self.address_field_read_of(bb_id, &base)
        {
            let ty = tyref_to_value_type_with(
                dest_ty,
                self.llbc,
                self.tombstoned_leaves,
                self.gc_struct_ids,
                &self.raw_alloc_flavor_structs,
                self.struct_fields,
            );
            let payload = tyref_is_primitive_scalar(dest_ty, self.llbc)
                || matches!(ty, ValueType::Ref(_) | ValueType::Str);
            if payload {
                field.taken_by_address = false;
                return Ok(Some(OpKind::FieldWrite {
                    base: owner,
                    field,
                    value: LinkArg::Value(value),
                    ty,
                }));
            }
        }
        if let Some(local) = inner_local {
            let place = Place {
                kind: PlaceKind::Projection(
                    Box::new(Place {
                        kind: PlaceKind::Local(local as u64),
                        ty: unit_tyref(),
                    }),
                    ProjectionElem::Atom("Deref".to_string()),
                ),
                ty: clone_tyref(dest_ty),
            };
            if self.move_plan(&place.ty)?.is_some()
                && self.store_moved_aggregate(mir_bb, &place, &value, Some(base.clone()))?
            {
                return Ok(None);
            }
        }
        // A raw pointer word is `raw_store`. A `&mut` scalar from a
        // call result is checked first below: the rtyper picks
        // `setinteriorfield` vs `raw_store` from the pointer's repr.
        let one_word = self.one_word_deref_store_descr(dest_ty, deref_base_is_raw_ptr);
        // A by-value nested struct keeps declining
        // (`deref_store_of_nested_struct_field_has_no_move_plan`).
        // `StoreThroughPtr` is setattr-on-pointer for a leaf word
        // `rewrite_op_setinteriorfield` can store: a copy scalar
        // (`json_ty_is_copy_scalar`) or a GC pointer word
        // (`json_ty_is_objectptr` / `tyref_is_gcref_spelling` /
        // a pointer-niche `Option` whose word is a GC pointer
        // (`through_ptr_niche_option_gc_word`: payload, MutRef cell, or
        // remaining-pointer `InteriorPtrRepr` parentptrtype), or a thin
        // pointer to a declared-GC struct, whose `getkind` is `'r'` and so
        // is never a `raw_store` word), or a pointer-niche `Option` of a
        // raw pointer (`through_ptr_raw_niche_option_word`, an `'int'`
        // word). A rust-heap `String`, `Vec`,
        // host enum, or fat pointer is not that leaf.
        //
        // The pointer must also be a Call result (a function returning
        // `&mut (*elem).field`, or a field of a returned tuple/struct),
        // possibly through Copy/Move or `&mut *x`. `Option`/`Result`
        // unwrap/expect are peeled to the receiver. A function argument
        // or a Field of the closure-env argument is not that pointer.
        if self.through_ptr_leaf_word(dest_ty)
            && !(deref_base_is_raw_ptr && one_word.is_some())
            && provenance_local.is_some_and(|local| self.deref_base_is_call_result(local))
        {
            let raw = one_word
                .map(|(item_ty, itemsize, is_item_signed)| RawWordDescr {
                    item_ty,
                    itemsize,
                    is_item_signed,
                })
                .or_else(|| self.through_ptr_raw_niche_option_word(dest_ty));
            return Ok(Some(OpKind::StoreThroughPtr {
                ptr: base,
                value,
                raw,
            }));
        }
        if self.deref_local_is_remaining_pointer_slot(inner_local)
            || self.deref_local_is_remaining_pointer_slot(provenance_local)
        {
            // Remaining-pointer word is InteriorPtr parentptrtype
            // (`rptr.py` `InteriorPtrRepr.__init__`, `history.getkind`
            // `'r'`). Field leftover already emitted FieldWrite
            // (`rtype_setattr`). A call-returned slot, or a leftover
            // that is not a field place, stores through the pointer
            // (`rewrite_op_setinteriorfield`). Never `raw_store` of a
            // GC word (`jtransform.py` `rewrite_op_raw_store`).
            return Ok(Some(OpKind::StoreThroughPtr {
                ptr: base,
                value,
                raw: None,
            }));
        }
        if let Some((item_ty, itemsize, is_item_signed)) = one_word {
            let offset = self
                .graph
                .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: Some(offset.clone()),
                kind: OpKind::ConstInt(0),
            });
            return Ok(Some(OpKind::RawStore {
                base,
                offset,
                value,
                item_ty,
                itemsize,
                is_item_signed,
            }));
        }
        let _ = (bb_id, base);
        Err(LowerError::Unsupported(format!(
            "bb{mir_bb}: deref store is not a field, array element, or raw word"
        )))
    }

    /// Whole-value store of the exception handle through a pointer.
    /// A MutRef cell writes `value`; otherwise `flowcontext.py`
    /// `STORE_FAST` rebinds only the destination local.
    fn emit_error_carrier_deref_store(
        &mut self,
        mir_bb: usize,
        bb_id: BlockId,
        inner_local: Option<usize>,
        base: Variable,
        value: Variable,
        dest_ty: &TyRef,
    ) -> Result<Option<OpKind>, LowerError> {
        let wrapper_ty = clone_tyref(dest_ty);
        let (op, retagged) = self.retag_error_carrier(&wrapper_ty, value);
        if let Some(kind) = op {
            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: Some(retagged.clone()),
                kind,
            });
        }
        self.emit_error_carrier_dest_assignment(mir_bb, inner_local, Some(base), retagged)
    }

    fn deref_local_is_remaining_pointer_slot(&self, local: Option<usize>) -> bool {
        local
            .and_then(|i| self.mir_local_ty(i))
            .is_some_and(|ty| tyref_remaining_mut_pointer_slot(&ty, self.llbc))
    }

    /// Walk `local` through unique Copy/Move, Field projections, and
    /// `&mut *x` reborrows to a Call destination (`defining_call` /
    /// `defining_assign`).
    ///
    /// `Option`/`Result` `unwrap`/`expect` peel to the receiver
    /// argument's origin under the same rules. The remaining callee must
    /// have a body the flow space lowers; the pointer's annotation then
    /// decides interior vs raw lowering. `Option::Some` / unique `&mut`
    /// tuple leftover is the same peel (`InteriorPtrRepr` leftover of
    /// `Option<(&K, &mut V)>`).
    pub(in crate::front::mir) fn deref_base_is_call_result(&self, mut local: usize) -> bool {
        for _ in 0..32 {
            if let Some(call) = defining_call(self.llbc, self.body, local) {
                if let Some(path) = call_regular_name_path(&call, self.llbc)
                    && path_is_option_or_result_unwrap_or_expect(&path)
                {
                    let Some(recv) = call.args.first() else {
                        return false;
                    };
                    let Some(place) = operand_place(recv) else {
                        return false;
                    };
                    let Some(next) = field_chain_root_local(place) else {
                        return false;
                    };
                    if next == local {
                        return false;
                    }
                    local = next;
                    continue;
                }
                // The callee must be a graph the flow space can build: a
                // regular function with an unstructured body. A host
                // function without one (`<[T; N]>::index_mut`) has no
                // graph to return an interior pointer from.
                let CallFunc::Regular(reg) = &call.func else {
                    return false;
                };
                let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
                    return false;
                };
                return self
                    .llbc
                    .fn_by_id(*id)
                    .is_some_and(|fd| fd.has_unstructured_body());
            }
            match defining_assign(self.llbc, self.body, local) {
                Some(Rvalue::Use(op, _)) => {
                    let Some(place) = operand_place(op) else {
                        return false;
                    };
                    let next = field_chain_root_local(place)
                        .or_else(|| option_payload_src_local(place, self.llbc));
                    let Some(next) = next else {
                        return false;
                    };
                    if next == local {
                        return false;
                    }
                    local = next;
                }
                Some(Rvalue::Ref { place, .. } | Rvalue::RawPtr { place, .. }) => {
                    let next = deref_field_chain_root_local(place)
                        .or_else(|| struct_field_place_local(place));
                    let Some(next) = next else {
                        return false;
                    };
                    if next == local {
                        return false;
                    }
                    local = next;
                }
                Some(Rvalue::Aggregate(kind, operands))
                    if adt_aggregate_variant_index(kind) == Some(1) && operands.len() == 1 =>
                {
                    let Some(next) = operand_local(operands.first()) else {
                        return false;
                    };
                    if next == local {
                        return false;
                    }
                    local = next;
                }
                Some(Rvalue::Aggregate(kind, operands)) if aggregate_kind_is_tuple(kind) => {
                    let Some(next) = unique_leftover_operand_local(operands, self.llbc) else {
                        return false;
                    };
                    if next == local {
                        return false;
                    }
                    local = next;
                }
                _ => return false,
            }
        }
        false
    }

    pub(in crate::front::mir) fn local_decl_is_primitive(&self, local: usize) -> bool {
        self.body
            .locals
            .locals
            .get(local)
            .is_some_and(|decl| tyref_is_primitive_scalar(&decl.ty, self.llbc))
    }

    /// Preserve the declared RPython reference repr of a typed field value.
    ///
    /// RPython represents an instance attribute as `SomeInstance(classdef)`;
    /// when nullable, the same annotation simply carries `can_be_None=True`.
    /// Rust spells those slots as `&NamedAdt` or `*mut/*const NamedAdt`, whose
    /// producer initially has pointer annotation.  The
    /// `_setup_repr_llfields` types the virtualizable token as GCREF, and a
    /// `Ref` / `Str` field is the same kind. A host `0` is `ConstPtr(NULL)`
    /// (`history.py` `CONST_NULL`), not `CONST_0`. A `*mut Vec<T>` field is
    /// the raw header address (`rrustvec.rs rust_vec_lltype`), kind `int`,
    /// so this coercion does not apply.
    pub(in crate::front::mir) fn coerce_gcref_null_store(
        &mut self,
        bb_id: BlockId,
        owner: &str,
        field_name: &str,
        field_ty: Option<&ValueType>,
        value: LinkArg,
    ) -> LinkArg {
        use crate::translator::rtyper::lltypesystem::lltype;
        let is_gcref = crate::virtualizable_decl::virtualizable_llfield_type(owner, field_name)
            .is_some_and(|ty| ty == *lltype::GCREF);
        let is_ref = field_ty.is_some_and(|ty| matches!(ty, ValueType::Ref(_) | ValueType::Str));
        if !(is_gcref || is_ref) || !crate::model::link_arg_is_int_zero(&self.graph, &value) {
            return value;
        }
        match self.graph.push_op_var(bb_id, OpKind::ConstRefNull, true) {
            Some(null) => LinkArg::Value(null),
            None => value,
        }
    }

    /// Unsigned 0 stored into a signed field is `intmask` (`rarithmetic.py`).
    /// Charon records a generic integer 0 as `ConstUInt`; `W_ListObject.allocated`
    /// is `isize` (`rlist.py` `ll_newlist`). Fused boxing FieldWrite can carry
    /// `Ref(None)` for that store; the field name still intmasks.
    pub(in crate::front::mir) fn coerce_signed_int_store(
        &mut self,
        bb_id: BlockId,
        dest_kind: &ValueType,
        field_name: Option<&str>,
        value: LinkArg,
    ) -> LinkArg {
        let signed_dest = matches!(dest_kind, ValueType::Int) || field_name == Some("allocated");
        if !signed_dest {
            return value;
        }
        let n = match &value {
            LinkArg::Const(c) => {
                use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
                // Charon may leave `concretetype` unset until a later stamp.
                // `intmask` is the signed word either way (`ll_newlist`).
                let already_signed = matches!(
                    c.concretetype,
                    Some(LowLevelType::Signed)
                        | Some(LowLevelType::SignedLongLong)
                        | Some(LowLevelType::SignedLongLongLong)
                );
                match &c.value {
                    crate::flowspace::model::ConstValue::Int(_) if already_signed => return value,
                    crate::flowspace::model::ConstValue::Int(n) => *n,
                    crate::flowspace::model::ConstValue::UInt(n) => *n as i64,
                    crate::flowspace::model::ConstValue::Int128(v)
                        if *v >= i64::MIN as i128 && *v <= i64::MAX as i128 =>
                    {
                        *v as i64
                    }
                    _ => return value,
                }
            }
            LinkArg::Value(var) => {
                let Some(n) = self
                    .graph
                    .blocks
                    .iter()
                    .flat_map(|block| &block.operations)
                    .find_map(|op| {
                        (op.result.as_ref() == Some(var))
                            .then_some(match &op.kind {
                                OpKind::ConstUInt(n) if *n <= i64::MAX as u64 => Some(*n as i64),
                                OpKind::ConstUInt128(n) if *n <= i64::MAX as u128 => {
                                    Some(*n as i64)
                                }
                                _ => None,
                            })
                            .flatten()
                    })
                else {
                    return value;
                };
                n
            }
        };
        match self.graph.push_op_var(bb_id, OpKind::ConstInt(n), true) {
            Some(signed) => LinkArg::Value(signed),
            None => value,
        }
    }

    /// Declared field bank of `dest_ty.name`, after wrapper peel.
    pub(in crate::front::mir) fn named_field_value_type(
        &self,
        dest_ty: &TyRef,
        field_name: &str,
    ) -> Option<ValueType> {
        let field = self.named_field_decl(dest_ty, field_name)?;
        let node =
            tyref_node(dest_ty, self.llbc).and_then(|node| strip_ty_wrappers(node, self.llbc))?;
        let id = adt_node_def_id(node)?;
        let td = self.llbc.type_by_id(id)?;
        if closure_env_field_is_cell_address(type_decl_is_closure_env(td), &field.ty, self.llbc)
            .is_some()
        {
            // Cell address. `history.getkind` of a raw Ptr is `'int'`.
            return Some(ValueType::Int);
        }
        Some(self.value_type_of(&field.ty))
    }

    fn named_field_decl<'b>(
        &'b self,
        dest_ty: &'b TyRef,
        field_name: &str,
    ) -> Option<&'b majit_charon_reader::ullbc::FieldDecl> {
        let node =
            tyref_node(dest_ty, self.llbc).and_then(|node| strip_ty_wrappers(node, self.llbc))?;
        let id = adt_node_def_id(node)?;
        let td = self.llbc.type_by_id(id)?;
        let fields = type_decl_struct_fields(td, self.llbc)?;
        fields.iter().enumerate().find_map(|(i, f)| {
            let name = f
                .name
                .clone()
                .unwrap_or_else(|| majit_charon_reader::ullbc::positional_field_name(i));
            (name == field_name).then_some(f)
        })
    }

    /// Mix-level store kind of a harvested low-level struct field from
    /// the instantiated field type and the row lltype
    /// (`annlowlevel.py` `cast_instance_to_base_ptr` / `llstr`).
    fn harvested_llptr_kind(
        &self,
        owner_root: &str,
        dest_ty: &TyRef,
    ) -> Option<HarvestedLlptrKind> {
        if self.harvested_objectptr_field(owner_root, dest_ty) {
            Some(HarvestedLlptrKind::ObjectPtr)
        } else if self.harvested_strptr_field(owner_root, dest_ty) {
            Some(HarvestedLlptrKind::StrPtr)
        } else {
            None
        }
    }

    fn harvested_objectptr_field(&self, owner_root: &str, dest_ty: &TyRef) -> bool {
        let Some(reg) = self.struct_fields else {
            return false;
        };
        super::lltype::harvested_ll_objectptr_field(
            reg,
            owner_root,
            &tyref_to_ast_string(dest_ty, self.llbc),
        )
    }

    fn harvested_strptr_field(&self, owner_root: &str, dest_ty: &TyRef) -> bool {
        let Some(reg) = self.struct_fields else {
            return false;
        };
        super::lltype::harvested_ll_strptr_field(
            reg,
            owner_root,
            &tyref_to_ast_string(dest_ty, self.llbc),
        )
    }

    /// Mix-level load of a harvested `OBJECTPTR` field onto a classed
    /// dest (`annlowlevel.py` `cast_base_ptr_to_instance` /
    /// `CastBasePtrToInstanceEntry`). `SomePtr.getattr` (`lltype.py`) of
    /// the field stays `SomePtr`; the frontend emits
    /// `__cast_instance_intrinsic` at the instance boundary. The root is
    /// [`tyref_class_root_with`] of the dest MIR type, never a class-name
    /// literal. Always emit: FieldRead.ty may already name the class, and
    /// skipping as identity would leave getattr `SomePtr` at a
    /// `SomeInstance` place.
    fn maybe_cast_harvested_objectptr_field_load(
        &mut self,
        bb_id: BlockId,
        owner_root: &str,
        dest_ty: &TyRef,
        alt_ty: Option<&TyRef>,
        value: Variable,
    ) -> Option<Variable> {
        let root = self
            .harvested_objectptr_field_load_root(owner_root, dest_ty)
            .or_else(|| {
                alt_ty.and_then(|ty| self.harvested_objectptr_field_load_root(owner_root, ty))
            })?;
        match self.narrow_value_to_instance_root(bb_id, LinkArg::Value(value), &root) {
            LinkArg::Value(narrowed) => Some(narrowed),
            _ => None,
        }
    }

    fn harvested_objectptr_field_load_root(
        &self,
        owner_root: &str,
        dest_ty: &TyRef,
    ) -> Option<String> {
        if !self.harvested_objectptr_field(owner_root, dest_ty) {
            return None;
        }
        tyref_class_root_with(dest_ty, self.llbc, self.tombstoned_leaves)
    }

    fn harvested_objectptr_field_projection(
        &self,
        inner: &Place,
        elem: &ProjectionElem,
        dest_ty: &TyRef,
    ) -> Result<bool, LowerError> {
        let ProjectionElem::Tagged(v) = elem else {
            return Ok(false);
        };
        let Some(payload) = v.get("Field") else {
            return Ok(false);
        };
        let Some((owner_root, _, _, _, _)) = self.resolve_adt_field(&inner.ty, payload)? else {
            return Ok(false);
        };
        Ok(self.harvested_objectptr_field(&owner_root, dest_ty))
    }

    /// Mix-level load of a harvested `STRPTR` field onto a high-level
    /// string dest (`annlowlevel.py` `hlstr` / `HLStrEntry`).
    /// `SomePtr.getattr` (`lltype.py`) of the field stays `SomePtr`;
    /// the frontend emits `hlstr` at the string boundary.
    fn maybe_hlstr_harvested_strptr_field_load(
        &mut self,
        bb_id: BlockId,
        owner_root: &str,
        dest_ty: &TyRef,
        alt_ty: Option<&TyRef>,
        value: Variable,
    ) -> Option<Variable> {
        if !self.harvested_strptr_field(owner_root, dest_ty)
            && !alt_ty.is_some_and(|ty| self.harvested_strptr_field(owner_root, ty))
        {
            return None;
        }
        Some(
            self.graph
                .push_op_var(bb_id, crate::model::hlstr_call(value), true)
                .expect("hlstr defines a result"),
        )
    }

    /// Mix-level load of a harvested `STRPTR` / `OBJECTPTR` field
    /// (`annlowlevel.py` `hlstr` / `HLStrEntry`, `cast_base_ptr_to_instance`
    /// / `CastBasePtrToInstanceEntry`). `SomePtr.getattr` (`lltype.py`) of
    /// the field stays `SomePtr`; a VALUE dest crosses at this boundary.
    /// An exclusive / raw-mut address-taking borrow is `direct_fieldptr`
    /// (`rbuiltin.py` `rtype_direct_fieldptr`) and keeps the FieldRead:
    /// `hlstr` converts a value, not a slot address. A shared / Fake /
    /// `&raw const` borrow is a value read (`getfield`) even when
    /// [`BorrowAddress`] is Field. `convert` is that value-read case;
    /// the row lltype is `rstr.STRPTR` / `rclass.OBJECTPTR`.
    fn try_harvested_mix_level_field_load(
        &mut self,
        bb_id: BlockId,
        owner_root: &str,
        dest_ty: &TyRef,
        alt_ty: Option<&TyRef>,
        value: Variable,
        convert: bool,
    ) -> Option<Variable> {
        if convert {
            return self
                .maybe_cast_harvested_objectptr_field_load(
                    bb_id,
                    owner_root,
                    dest_ty,
                    alt_ty,
                    value.clone(),
                )
                .or_else(|| {
                    self.maybe_hlstr_harvested_strptr_field_load(
                        bb_id, owner_root, dest_ty, alt_ty, value,
                    )
                });
        }
        if self.harvested_objectptr_field(owner_root, dest_ty)
            || alt_ty.is_some_and(|ty| self.harvested_objectptr_field(owner_root, ty))
            || self.harvested_strptr_field(owner_root, dest_ty)
            || alt_ty.is_some_and(|ty| self.harvested_strptr_field(owner_root, ty))
        {
            return Some(value);
        }
        None
    }

    /// Rust field type-check is the proof needed to narrow that producer
    /// before `setattr`; this is an identity cast for non-null values and a
    /// typed null for null values.
    pub(in crate::front::mir) fn narrow_typed_ref_field_value(
        &mut self,
        bb_id: BlockId,
        value: LinkArg,
        declared_ty: Option<&TyRef>,
    ) -> LinkArg {
        let Some(root) = self.typed_ref_field_narrow_root(declared_ty) else {
            return value;
        };
        self.narrow_value_to_instance_root(bb_id, value, &root)
    }

    /// The instance root a value stored into a field declared `declared_ty`
    /// is narrowed to, or `None` when the declaration names no class.
    pub(in crate::front::mir) fn typed_ref_field_narrow_root(
        &self,
        declared_ty: Option<&TyRef>,
    ) -> Option<String> {
        let ty = declared_ty?;
        // A fieldless enum is its discriminant integer (`tyref_to_value_type`
        // / `type_decl_is_fieldless_enum`). A store of that word — including
        // through a borrow, which is the identity on the tag — is already
        // the int; `cast_pointer` has no integer operand
        // (`rclass.py` `pairtype(InstanceRepr, InstanceRepr).convert_from_to`).
        // Same decision as [`Self::instance_narrow_for_type`].
        if tyref_fieldless_enum_pointee(ty, self.llbc).is_some() {
            return None;
        }
        // A transparent scalar is the inner word. Recasting a store onto
        // the wrapper class minted Instance and unioned Integer ∪ Instance
        // at `FrameAnchor::live` (`mergeinputargs`).
        if tyref_transparent_inner_value_type(
            ty,
            self.llbc,
            self.tombstoned_leaves,
            self.gc_struct_ids,
            &self.raw_alloc_flavor_structs,
            self.struct_fields,
        )
        .is_some()
        {
            return None;
        }
        // A one-word `Vec<T>` header is `Ptr(Struct(raw) "RustVec")`
        // (`rrustvec.rs rust_vec_lltype`), kind `int`. The pointee TypeDecl
        // is not a GC type, so the store is the header address, not a
        // `SomeList`. `Vec<u8>` is the list model.
        if tyref_rust_vec_item_kind(ty, self.llbc).is_some() {
            return None;
        }
        let node = strip_ty_indirections(tyref_node(ty, self.llbc)?, self.llbc)?;
        // Thin `Box<T>` is one pointer word to `T` (`type_node_is_thin_box`).
        // FieldWrite of `Buffer::Sub.parent` must intern the Buffer
        // pointee (`bookkeeper.py` `getuniqueclassdef`), not a
        // classdef-less Box wrapper.
        let root = if type_node_is_thin_box(node, self.llbc) {
            let pointee = type_node_box_pointee(node, self.llbc)?;
            adt_node_class_root_with(
                strip_ty_wrappers(pointee, self.llbc)?,
                self.llbc,
                self.tombstoned_leaves,
            )
        } else if let Some(reference) = node.as_object()?.get("Ref") {
            let pointee = reference.as_array()?.get(1)?;
            adt_node_class_root_with(
                strip_ty_indirections(pointee, self.llbc)?,
                self.llbc,
                self.tombstoned_leaves,
            )
        } else {
            raw_ptr_pointee_class_root_with(node, self.llbc, self.tombstoned_leaves)
                .or_else(|| raw_ptr_pointee_container_root(node, self.llbc))
        };
        root.filter(|r| {
            !self.struct_fields.is_some_and(|reg| {
                crate::annotator::bookkeeper::struct_root_template_is_gcarray_item(reg, r)
            })
        })
    }

    /// List-row root a TypedItemsBlock pointer is recast onto at a store,
    /// or `None` when the published row is not a list spelling or the
    /// declared field is not a raw `TypedItemsBlock` pointer.
    ///
    /// `FixedSizeListRepr` (`rlist.py`) has `lowleveltype` `Ptr(GcArray(ITEM))`
    /// (`get_itemarray_lowleveltype`); the ll-level block crosses back to
    /// the list at the attribute boundary, like the reader-side cast.
    /// `rbigint.__init__` (`rbigint.py`) calls `make_sure_not_resized` on
    /// `_digits`, so that field is this never-resized list.
    pub(in crate::front::mir) fn list_row_typed_items_store_root(
        &self,
        owner_root: &str,
        field_name: &str,
        declared_ty: Option<&TyRef>,
    ) -> Option<String> {
        let row = self.struct_fields?.field_type(owner_root, field_name)?;
        if !majit_ir::descr::is_list_container_spelling(row) {
            return None;
        }
        let ty = declared_ty?;
        let pointee = tyref_peel_one_raw_ptr_node(ty, self.llbc)?;
        let pointee_spelling = charon_type_value_to_ast_string(pointee, self.llbc, 0);
        if !type_spelling_is_typed_items_block(&pointee_spelling) {
            return None;
        }
        Some(row.to_string())
    }

    /// Class root of a registered-GC pointer field (`PyObjectRef` /
    /// `*mut PyObject`). `None` for flavor-raw overlays (`MapNode`),
    /// GCREF erasure, list/tuple/string owners (`rlist` / `rtuple` /
    /// `rstr`), and non-pointer types. Overlay `SomePtr.getattr` of a
    /// GCREF field (`overlay_field_lltype`) is `lltype.cast_opaque_ptr`
    /// onto this instance (`lltype.py` `ann_cast_opaque_ptr`); instance
    /// getfield of a typed pointer field is already SomeInstance.
    pub(in crate::front::mir) fn registered_gc_ptr_field_root(&self, ty: &TyRef) -> Option<String> {
        let root = registered_gc_ptr_class_root_with(
            ty,
            self.llbc,
            self.tombstoned_leaves,
            self.gc_struct_ids,
            &self.raw_alloc_flavor_structs,
        )?;
        if majit_ir::descr::is_list_container_spelling(&root)
            || majit_ir::descr::is_shaped_tuple_name(&root)
            || is_str_family_class_root(&root)
            || crate::annotator::bookkeeper::is_gcref_type_spelling(&root)
        {
            return None;
        }
        Some(root)
    }

    /// Re-express a GC-reference value at a statically-known RPython
    /// instance boundary.  A `RawPtr` of a registered GC struct is
    /// already `Ref(Some(root))` from [`tyref_to_value_type_with`];
    /// this recast is a genuine downcast (or a GCREF word narrowed
    /// onto a classdef).  The marker is a same-bank identity and rtypes
    /// to `cast_opaque_ptr`.
    pub(in crate::front::mir) fn narrow_value_to_instance_root(
        &mut self,
        bb_id: BlockId,
        value: LinkArg,
        root: &str,
    ) -> LinkArg {
        let LinkArg::Value(value) = value else {
            // Ref-kind constants are materialized calls in this frontend;
            // only scalar constants can remain inline in a FieldWrite.
            return value;
        };
        let narrowed = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(narrowed.clone()),
            kind: crate::model::cast_instance_call(root, value),
        });
        LinkArg::Value(narrowed)
    }

    /// Int → declared pointer: 1-arg `lltype.cast_int_to_ptr` then
    /// [`Self::recast_gcref_word_to_registered_dest`] (`rbuiltin.py`
    /// `rtype_cast_int_to_ptr`). A GCREF dest stays SomePtr
    /// (`ann_cast_int_to_ptr`). Shared by UnaryOp Cast and `Rvalue::Cast`.
    fn emit_int_to_declared_ptr(
        &mut self,
        mir_bb: usize,
        dest_ty: &TyRef,
        dst_kind: ValueType,
        arg: Variable,
        segments: Vec<String>,
    ) -> Variable {
        let res = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        let op = OpKind::Call {
            target: CallTarget::function_path(segments),
            args: crate::model::call_args(vec![arg]),
            result_ty: dst_kind,
        };
        let bb_id = self.emit_bb(mir_bb);
        self.graph.push_op_with_result_var(bb_id, op, res.clone());
        self.recast_gcref_word_to_registered_dest(bb_id, dest_ty, res)
    }

    /// Narrow a GCREF word onto a registered GC pointer dest (`PyObjectRef`).
    /// `cast_gcref_to_instance` (`rgc.py`) / `annotationoftype`
    /// (`signature.py`) of the class: `SomeInstance(class, can_be_None)`.
    /// A GCREF / GCREFOpaque dest stays SomePtr (`ann_cast_int_to_ptr`).
    ///
    /// An identity recast (`Ref(Some(root))` onto the same root) is
    /// omitted: `rclass.py` `getinstancerepr` of that class is already
    /// the dest, so `result_narrow_root` does not emit a second CAST.
    pub(in crate::front::mir) fn recast_gcref_word_to_registered_dest(
        &mut self,
        bb_id: BlockId,
        dest_ty: &TyRef,
        value: Variable,
    ) -> Variable {
        let Some(root) = registered_gc_ptr_class_root_with(
            dest_ty,
            self.llbc,
            self.tombstoned_leaves,
            self.gc_struct_ids,
            &self.raw_alloc_flavor_structs,
        ) else {
            return value;
        };
        if self
            .source_named_instance_root(&value)
            .is_some_and(|src| instance_roots_match(&src, &root))
        {
            return value;
        }
        match self.narrow_value_to_instance_root(bb_id, LinkArg::Value(value.clone()), &root) {
            LinkArg::Value(narrowed) => narrowed,
            _ => value,
        }
    }

    /// Named instance class of `value`, walking a `cast_int_to_ptr` to
    /// its operand so a later identity recast sees the round-trip source
    /// (`FieldRead` / call dest), not the GCREF word `ann_cast_int_to_ptr`
    /// produced. `None` for an integer, a GCREF spelling, a classdef-less
    /// `Ref`, or a raw-owner FieldRead: `SomePtr.getattr` (`lltype.py`)
    /// stays SomePtr even when the load's `ty` already names the dest
    /// class, and `cast_base_ptr_to_instance` still recasts.
    pub(in crate::front::mir) fn source_named_instance_root(
        &self,
        value: &Variable,
    ) -> Option<String> {
        let (block_id, idx) = resolve_to_producer_op(&self.graph, value)?;
        let op = self.graph.block(block_id).operations.get(idx)?;
        match &op.kind {
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                args,
                ..
            } if segments.last().map(String::as_str) == Some("cast_int_to_ptr") => args
                .first()
                .and_then(LinkArg::as_variable)
                .and_then(|src| self.source_named_instance_root(src)),
            OpKind::UnaryOp {
                op: name, operand, ..
            } if name == "cast_int_to_ptr" => self.source_named_instance_root(operand),
            OpKind::Input {
                class_root: Some(root),
                ..
            } if !root.is_empty()
                && !crate::annotator::bookkeeper::is_gcref_type_spelling(root) =>
            {
                Some(root.clone())
            }
            OpKind::FieldRead {
                field,
                ty: ValueType::Ref(Some(root)),
                ..
            } if field.owner_declared_gc != Some(false)
                && !crate::annotator::bookkeeper::is_gcref_type_spelling(root) =>
            {
                Some(root.clone())
            }
            OpKind::Call {
                result_ty: ValueType::Ref(Some(root)),
                ..
            }
            | OpKind::Input {
                ty: ValueType::Ref(Some(root)),
                ..
            } if !crate::annotator::bookkeeper::is_gcref_type_spelling(root) => Some(root.clone()),
            _ => None,
        }
    }

    /// `GcArray` ITEM field word (`field_row_lltype`), keyed on the
    /// place type and then the declared field type. `None` when
    /// `owner_root` is not an ITEM template
    /// (`struct_root_template_is_gcarray_item`), the type is not a
    /// one-level pointer (a by-value inlined struct stays the struct;
    /// a `#[repr(transparent)]` thin `RawPtr` newtype is that pointer,
    /// `transparent_rawptr_field_ty`), or a bare `GCREF` word has no
    /// class to name.
    pub(in crate::front::mir) fn gcarray_item_field_word(
        &self,
        owner_root: &str,
        tys: &[&TyRef],
    ) -> Option<ItemFieldWord> {
        let is_item = self.struct_fields.is_some_and(|reg| {
            crate::annotator::bookkeeper::struct_root_template_is_gcarray_item(reg, owner_root)
        });
        if !is_item {
            return None;
        }
        tys.iter().find_map(|ty| self.item_pointer_word(ty))
    }

    /// One candidate type of [`Self::gcarray_item_field_word`].
    ///
    /// Order matches `field_row_lltype`: `rstr.STRPTR`, a class-identity
    /// pointer (`rclass.OBJECTPTR`), then an unclassed declared-GC
    /// pointer (`llmemory.GCREF`). A by-value struct is not a
    /// pointer. A `#[repr(transparent)]` newtype whose unique non-ZST
    /// field is a thin `RawPtr` is that pointer
    /// ([`transparent_rawptr_field_ty`], `lltype.py` `Ptr`, one word;
    /// `rmodel.py` `externalvsinternal`): the place type is the newtype
    /// and the `DICTENTRY` row is the inner word. A fat pointee stays
    /// the newtype. A raw-storage pointee stays
    /// `Ptr` of that struct (`raw_word_owner_contains` before the
    /// class-identity arm).
    fn item_pointer_word(&self, ty: &TyRef) -> Option<ItemFieldWord> {
        let peeled = transparent_rawptr_field_ty(ty, self.llbc);
        let ty = peeled.as_ref().unwrap_or(ty);
        let node_cow =
            tyref_node(ty, self.llbc).and_then(|n| type_node_peel_aliases_subst(n, self.llbc))?;
        let node = node_cow.as_ref();
        let pointee_level = one_level_pointer_pointee(node, self.llbc);
        let peeled_pointee;
        let pointee = if let Some(level) = pointee_level.as_deref() {
            peeled_pointee = type_node_peel_aliases_subst(level, self.llbc);
            peeled_pointee.as_deref()
        } else {
            None
        };
        let Some(pointee) = pointee else {
            return self
                .ty_node_is_str_layout(node)
                .then_some(ItemFieldWord::Str);
        };
        if self.ty_node_is_str_layout(pointee) {
            return Some(ItemFieldWord::Str);
        }
        if tyref_is_gcref_spelling(ty, self.llbc) {
            return None;
        }
        let reg = self.struct_fields?;
        let registered_root = registered_gc_ptr_class_root_with(
            ty,
            self.llbc,
            self.tombstoned_leaves,
            self.gc_struct_ids,
            &self.raw_alloc_flavor_structs,
        );
        let is_registered_gc = registered_root.is_some();
        let root = registered_root
            .or_else(|| adt_node_class_root_with(pointee, self.llbc, self.tombstoned_leaves))?;
        if crate::annotator::bookkeeper::is_gcref_type_spelling(&root)
            || reg.raw_word_owner_contains(&root)
        {
            return None;
        }
        // Match the harvested field's representation. `externalvsinternal`
        // selects OBJECTPTR for an InstanceRepr; the value-only gcref=True
        // selection in DictRepr._setup_repr is not a generic field policy.
        if spelling_has_class_identity(reg, &root)
            && crate::annotator::bookkeeper::struct_root_has_no_classdef(&root, Some(reg)).is_none()
        {
            return Some(ItemFieldWord::ObjectPtr { class_root: root });
        }
        (is_registered_gc || self.pointee_declared_gc(reg, pointee, &root))
            .then_some(ItemFieldWord::GcRef { class_root: root })
    }

    /// `field_row_lltype`'s str-family / rstr-layout test on a type node.
    fn ty_node_is_str_layout(&self, node: &serde_json::Value) -> bool {
        if node_is_string_value(node, self.llbc) {
            return true;
        }
        if let Some(root) = adt_node_class_root_with(node, self.llbc, self.tombstoned_leaves)
            && (is_str_family_class_root(&root) || is_rstr_str_layout_declaration(&root))
        {
            return true;
        }
        adt_node_def_id(node)
            .and_then(|id| self.llbc.type_by_id(id))
            .is_some_and(|td| {
                let path = td.item_meta.name_path_str();
                is_str_family_class_root(&path) || is_rstr_str_layout_declaration(&path)
            })
    }

    /// `field_row_lltype`'s declared-GC test (`spelling_is_declared_gc`)
    /// on the class root and on the declaration path.
    fn pointee_declared_gc(
        &self,
        reg: &crate::front::StructFieldRegistry,
        pointee: &serde_json::Value,
        root: &str,
    ) -> bool {
        if spelling_is_declared_gc(&reg.gc_struct_ids, root) {
            return true;
        }
        adt_node_def_id(pointee)
            .and_then(|id| self.llbc.type_by_id(id))
            .is_some_and(|td| {
                let path = td.item_meta.name_path_str();
                spelling_is_declared_gc(&reg.gc_struct_ids, &path)
                    || spelling_path_is_declared_gc(&reg.gc_struct_ids, &path)
            })
    }

    /// Read of a `GcArray` ITEM pointer field: `getfield` /
    /// `getinteriorfield`, then `cast_gcref_to_instance` or
    /// `cast_base_ptr_to_instance` (`annlowlevel.py`). Both are
    /// `cast_instance` and annotate `SomeInstance(C)`.
    ///
    /// `STRPTR` is `hlstr` (`HLStrEntry`). `None` is not an ITEM
    /// pointer word.
    pub(in crate::front::mir) fn cast_gcarray_item_field_read(
        &mut self,
        bb_id: BlockId,
        owner_root: &str,
        tys: &[&TyRef],
        value: Variable,
    ) -> Option<Variable> {
        let class_root = match self.gcarray_item_field_word(owner_root, tys)? {
            ItemFieldWord::Str => {
                return Some(
                    self.graph
                        .push_op_var(bb_id, crate::model::hlstr_call(value), true)
                        .expect("hlstr defines a result"),
                );
            }
            ItemFieldWord::GcRef { class_root } | ItemFieldWord::ObjectPtr { class_root } => {
                class_root
            }
        };
        let narrowed = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(narrowed.clone()),
            kind: crate::model::cast_instance_call(class_root, value),
        });
        Some(narrowed)
    }

    /// Store into a `GcArray` ITEM pointer field.
    /// `GCREF` is `cast_instance_to_gcref` then `setfield`.
    /// `OBJECTPTR` is `cast_instance_to_base_ptr` then `setfield`.
    /// `STRPTR` is `llstr` then `setfield` (`annlowlevel.py`
    /// `LLStrEntry`). A constant stays inline.
    pub(in crate::front::mir) fn recast_gcarray_item_field_store(
        &mut self,
        bb_id: BlockId,
        owner_root: &str,
        tys: &[&TyRef],
        value: LinkArg,
    ) -> LinkArg {
        let Some(word) = self.gcarray_item_field_word(owner_root, tys) else {
            return value;
        };
        let LinkArg::Value(var) = &value else {
            return value;
        };
        match word {
            ItemFieldWord::Str => {
                let res = self
                    .graph
                    .push_op_var(bb_id, crate::model::llstr_call(var.clone()), true)
                    .expect("llstr defines a result");
                LinkArg::Value(res)
            }
            ItemFieldWord::GcRef { .. } => {
                let (kind, res) = self.recast_instance_to_gcref(var);
                self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                    result: Some(res.clone()),
                    kind,
                });
                LinkArg::Value(res)
            }
            ItemFieldWord::ObjectPtr { .. } => {
                let res = self
                    .graph
                    .push_op_var(
                        bb_id,
                        crate::model::cast_instance_to_base_ptr_call(var.clone()),
                        true,
                    )
                    .expect("cast_instance_to_base_ptr defines a result");
                LinkArg::Value(res)
            }
        }
    }

    /// Erase a classed GC pointer onto `llmemory.GCREF`.
    /// `rgc.cast_instance_to_gcref` / `annlowlevel.cast_instance_to_gcref`
    /// (`cast_opaque_ptr(GCREF, cast_instance_to_base_ptr)`).
    pub(in crate::front::mir) fn recast_instance_to_gcref(
        &mut self,
        arg: &Variable,
    ) -> (OpKind, Variable) {
        let res = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        (crate::model::cast_instance_call("GCREF", arg.clone()), res)
    }

    /// Reinterpret a raw (non-GC) pointer as `llmemory.GCREF`.
    /// `rffi.py` `cast` → `lltype.py` `force_cast`. `cast_opaque_ptr` /
    /// `annlowlevel.py` `cast_instance_to_gcref` take a GC pointer only.
    pub(in crate::front::mir) fn recast_raw_ptr_to_gcref(
        &mut self,
        arg: &Variable,
    ) -> (OpKind, Variable) {
        let gcref = crate::translator::rtyper::lltypesystem::lltype::GCREF.clone();
        let res = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        res.set_concretetype(Some(gcref.clone()));
        (
            rffi_cast_kind(
                gcref,
                arg.clone(),
                ValueType::Ref(Some("GCREF".to_string())),
            ),
            res,
        )
    }

    /// Dest-GCREF source gckind. Prefer the Rust pointee declaration
    /// ([`Self::ptr_pointee_is_gc`]). A recovered orig with no `TyRef`
    /// uses the classed producer; dest-GCREF `ConstRefNull` is
    /// `erase(None)` (`rerased.py` `_some_erased`).
    fn src_gcref_cast_is_gc_pointee(
        &self,
        src_ty: Option<&TyRef>,
        producer_kind: Option<&OpKind>,
        producer_ty: Option<&ValueType>,
        src_kind: Option<&ValueType>,
        src_root: Option<&str>,
    ) -> bool {
        if src_ty.is_some() {
            return self.ptr_pointee_is_gc(src_ty);
        }
        if matches!(producer_kind, Some(OpKind::ConstRefNull)) {
            return true;
        }
        let classed_gc = |ty: Option<&ValueType>, root: Option<&str>| match ty {
            Some(ValueType::Ref(Some(root))) => {
                !crate::annotator::bookkeeper::is_gcref_type_spelling(root)
            }
            Some(ValueType::Str) => true,
            Some(ValueType::Ref(_)) => {
                root.is_some_and(|r| !crate::annotator::bookkeeper::is_gcref_type_spelling(r))
            }
            _ => false,
        };
        classed_gc(producer_ty, None) || classed_gc(src_kind, src_root)
    }

    /// Extract the `offset` operand from an `Index { offset, from_end }`
    /// projection element and resolve it to a Variable. A `from_end` index
    /// names `len - offset`; callers that know the sequence length subtract
    /// it ([`Self::emit_index_from_end`]), the generic array arms decline it.
    pub(in crate::front::mir) fn index_offset_var(
        &mut self,
        mir_bb: usize,
        index_payload: &serde_json::Value,
    ) -> Result<Variable, LowerError> {
        let offset = index_payload
            .as_object()
            .and_then(|m| m.get("offset"))
            .ok_or_else(|| {
                LowerError::Schema(format!(
                    "bb{mir_bb}: Index projection missing offset: {index_payload}"
                ))
            })?
            .clone();
        let op: Operand = serde_json::from_value(offset)
            .map_err(|e| LowerError::Schema(format!("bb{mir_bb}: Index offset decode: {e}")))?;
        self.resolve_operand(mir_bb, op)
    }

    /// Recast a store into a transparent-handle field onto the carrier
    /// class (`Deref::Target`). `rclass.py` `InstanceRepr.rtype_setattr`
    /// converts through the field repr (`HighLevelOp.inputargs` /
    /// `convertvar`); the field row is `*mut {Target}`
    /// ([`transparent_handle_field_spelling`]). `binaryop.py`
    /// `pairtype(SomeInstance, SomeInstance).union` raises without a
    /// common base, so a payload-class value cannot join the carrier.
    /// Ordinary MIR Field stores use this helper. Ctor field inits
    /// convert through `AggregateField::narrow_root` (`ctor_ccharp_field_store`)
    /// on every aggregate route.
    pub(in crate::front::mir) fn recast_error_carrier_field_store(
        &mut self,
        bb_id: BlockId,
        field_base_ty: &TyRef,
        value: LinkArg,
    ) -> LinkArg {
        let Some(inner) = self.transparent_handle_field_store_root(field_base_ty) else {
            return value;
        };
        self.narrow_value_to_instance_root(bb_id, value, &inner)
    }

    /// Carrier class of a transparent-handle field store, or `None`.
    ///
    /// [`transparent_handle_field_spelling`] is the field-row predicate;
    /// the stored class is the `*mut {Target}` suffix.
    pub(in crate::front::mir) fn transparent_handle_field_store_root(
        &self,
        handle_ty: &TyRef,
    ) -> Option<String> {
        let spelling = transparent_handle_field_spelling(
            handle_ty,
            self.llbc,
            self.tombstoned_leaves,
            self.gc_struct_ids,
            &self.raw_alloc_flavor_structs,
        )?;
        spelling.strip_prefix("*mut ").map(str::to_owned)
    }

    /// Whether `ty` is the configured exception carrier (`PyError`).
    pub(in crate::front::mir) fn ty_is_error_carrier(&self, ty: &TyRef) -> bool {
        let spec = self.static_addrs.error_carrier.carrier_path;
        if spec.is_empty() {
            return false;
        }
        let Some(path) = adt_path_of_tyref(ty, self.llbc) else {
            return false;
        };
        path == spec || strip_crate_prefix(&path) == strip_crate_prefix(spec)
    }

    pub(in crate::front::mir) fn error_carrier_class_root(&self, ty: &TyRef) -> Option<String> {
        if !self.ty_is_error_carrier(ty) {
            return None;
        }
        tyref_class_root_with(ty, self.llbc, self.tombstoned_leaves)
    }

    /// Class root of the carrier's payload: `Deref::Target` (`PyErrorObject`).
    /// The declared field is `PyObjectRef` (`*mut PyObject`); projecting that
    /// class has no common annotator base with the handle, which subclasses
    /// the object class (`rclass.py` MRO through `OperationError`).
    pub(in crate::front::mir) fn error_carrier_inner_class_root(
        &self,
        ty: &TyRef,
    ) -> Option<String> {
        if !self.ty_is_error_carrier(ty) {
            return None;
        }
        transparent_deref_target_class(
            ty,
            self.llbc,
            self.tombstoned_leaves,
            self.gc_struct_ids,
            &self.raw_alloc_flavor_structs,
        )
    }

    /// `PyError(ptr)` is one pointer word. The class is the handle's
    /// own leaf (`error::PyError`), a subclass of `Deref::Target`.
    pub(in crate::front::mir) fn retag_error_carrier(
        &mut self,
        wrapper_ty: &TyRef,
        value: Variable,
    ) -> (Option<OpKind>, Variable) {
        let Some(root) = self.error_carrier_class_root(wrapper_ty) else {
            return (None, value);
        };
        let res = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        (Some(crate::model::cast_instance_call(root, value)), res)
    }

    /// Payload field of the one-word exception handle (`PyError.0`).
    /// `OperationError` is that GCREF (`rclass.py` MRO); the host field is
    /// not a heap slot. `jtransform.py is_typeptr_getset` drops `typeptr`
    /// because `rewrite_op_malloc` / `llmodel.py bh_new_with_vtable`
    /// stamps it; a store of this field at offset 0 is the same clobber.
    fn is_error_carrier_payload_field(
        &self,
        inner_ty: &TyRef,
        field_payload: &serde_json::Value,
    ) -> bool {
        if !self.ty_is_error_carrier(inner_ty) && !tyref_is_error_carrier(inner_ty, self.llbc) {
            return false;
        }
        let Some((variant, index)) = indexed_field_parts(field_payload) else {
            return false;
        };
        if variant.is_some() {
            return false;
        }
        if let Some((field_index, _)) = tyref_transparent_nonzst_field(inner_ty, self.llbc) {
            return index == field_index;
        }
        index == 0
    }

    /// Reborrow / copy of a MutRef cell that is not itself in
    /// [`Self::gc_mut_ref_params`]. The local still holds the cell.
    fn gc_mut_ref_cell_alias_root(&self, local: usize) -> Option<String> {
        let Some(LocalValue::One(v)) = self.local_var.get(local).and_then(Clone::clone) else {
            return None;
        };
        for &param in &self.gc_mut_ref_params {
            if param == local {
                continue;
            }
            let Some(LocalValue::One(pv)) = self.local_var.get(param).and_then(Clone::clone) else {
                continue;
            };
            if pv == v {
                if let Some(root) = self.gc_mut_ref_param_root(param) {
                    return Some(root);
                }
            }
        }
        None
    }

    /// Assignment of a forwarded carrier word.
    ///
    /// `flowcontext.py` `STORE_FAST` updates only `dest_local`. A MutRef
    /// cell writes `value` (`emit_error_carrier_deref_store`). Independent
    /// copies keep the old word; `shadowcolor.py` `expand_one_pop_roots`
    /// restores each live variable at its reload site (`PyError::reload`).
    fn emit_error_carrier_dest_assignment(
        &mut self,
        mir_bb: usize,
        dest_local: Option<usize>,
        mutref_cell: Option<Variable>,
        retagged: Variable,
    ) -> Result<Option<OpKind>, LowerError> {
        if let Some(local) = dest_local
            && let Some(root) = self
                .gc_mut_ref_param_root(local)
                .or_else(|| self.gc_mut_ref_cell_alias_root(local))
        {
            let base = match mutref_cell {
                Some(cell) => cell,
                None => self.defined_local(mir_bb, local)?,
            };
            return Ok(Some(OpKind::FieldWrite {
                base,
                field: FieldDescriptor::new("value", Some(root)),
                value: LinkArg::Value(retagged),
                ty: ValueType::Ref(None),
            }));
        }
        if let Some(local) = dest_local
            && local < self.local_var.len()
        {
            self.local_var[local] = Some(LocalValue::One(retagged));
        }
        Ok(None)
    }

    /// `self.0 = forwarded` on the one-word handle.
    ///
    /// The host field sits at the typeptr word (`jtransform.py
    /// is_typeptr_getset` / `rewrite_op_setfield` drops typeptr because
    /// `rewrite_op_malloc` / `llmodel.py bh_new_with_vtable` stamped it).
    /// Storing the forwarded GCREF into that word clobbers the class.
    /// Assignment updates the destination place (`flowcontext.py`
    /// `STORE_FAST`) or the MutRef cell's `value`.
    fn emit_error_carrier_word_store(
        &mut self,
        mir_bb: usize,
        bb_id: BlockId,
        inner: &Place,
        value: LinkArg,
    ) -> Result<(), LowerError> {
        if let LinkArg::Value(payload) = value {
            let (op, retagged) = self.retag_error_carrier(&inner.ty, payload);
            if let Some(kind) = op {
                self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                    result: Some(retagged.clone()),
                    kind,
                });
            }
            if let Some(kind) = self.emit_error_carrier_dest_assignment(
                mir_bb,
                error_carrier_place_dest_local(inner),
                None,
                retagged,
            )? {
                self.graph
                    .block_mut(bb_id)
                    .operations
                    .push(SpaceOperation { result: None, kind });
            }
        }
        Ok(())
    }

    /// `self.0` on the carrier: the same word, typed as the inner object.
    pub(in crate::front::mir) fn cast_off_error_carrier(
        &mut self,
        mir_bb: usize,
        wrapper_ty: &TyRef,
        base: Variable,
    ) -> Variable {
        let Some(root) = self.error_carrier_inner_class_root(wrapper_ty) else {
            return base;
        };
        let res = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        let bb_id = self.emit_bb(mir_bb);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(res.clone()),
            kind: crate::model::cast_instance_call(root, base),
        });
        res
    }

    fn data_tuple_borrowed_error_payload(&self, operand: &Operand) -> Option<(usize, Place)> {
        let local = operand_local(Some(operand))?;
        if self.gc_mut_ref_params.contains(&local) {
            return None;
        }
        let borrowed = self.atomic_ref_place.get(&local)?.clone();
        let operand_ty = operand_tyref(operand)?;
        if !tyref_is_error_carrier(&borrowed.ty, self.llbc)
            || tyref_gc_mut_ref_cell_root(
                operand_ty,
                self.llbc,
                self.tombstoned_leaves,
                self.gc_struct_ids,
                &self.raw_alloc_flavor_structs,
                self.struct_fields,
            )
            .is_none()
            || !matches!(
                self.place_borrow_takes_address(&borrowed, operand_ty),
                BorrowAddress::None
            )
        {
            return None;
        }
        Some((local, borrowed))
    }

    /// Build the IR for an Rvalue. Returns `(op, result_var)` — `op` is
    /// the `OpKind` to push onto the current block, `result_var` is the
    /// Variable the destination local should be bound to. `op` is
    /// `None` for trivial copies (no op pushed, the existing Variable
    /// is reused).
    pub(in crate::front::mir) fn build_rvalue(
        &mut self,
        mir_bb: usize,
        rvalue: Rvalue,
        dest_ty: &TyRef,
        dest_local: Option<usize>,
    ) -> Result<(Option<OpKind>, Variable), LowerError> {
        self.require_gcarray_item_ptr_producer(
            mir_bb,
            dest_ty,
            GcArrayItemPtrProducer::Rvalue(&rvalue),
        )?;
        match rvalue {
            Rvalue::Use(operand, _) => {
                let v = self.resolve_operand(mir_bb, operand)?;
                // Plain use — reuse the operand's Variable without
                // emitting a copy op. RPython does the same: a flow
                // graph never has a redundant `same_as` between two
                // Variables that already alias.
                Ok((None, v))
            }
            Rvalue::BinaryOp(op_json, lhs, rhs) => {
                // `InteriorPtrRepr` has no `rtype_eq`. Pointer identity,
                // compare, or integer add of a GC field address is
                // `direct_fieldptr` (`ann_direct_fieldptr`); `jtransform`
                // does not rewrite it. Deref of the interior is getattr.
                if self.operand_is_whole_field_interior(&lhs)
                    || self.operand_is_whole_field_interior(&rhs)
                {
                    return Err(self.refuse_direct_fieldptr_address(mir_bb));
                }
                // Peek kinds before `resolve_operand` consumes the
                // operands. Ordered pointer compares must emit
                // `lltype.cast_ptr_to_int` first (`rbuiltin.py
                // rtype_cast_ptr_to_int`); `rptr.py` has only eq/ne.
                let lhs_kind = self.operand_value_kind(&lhs);
                let rhs_kind = self.operand_value_kind(&rhs);
                let lhs_raw_addr = operand_is_declared_raw(
                    &lhs,
                    self.llbc,
                    self.gc_struct_ids,
                    &self.raw_alloc_flavor_structs,
                );
                let rhs_raw_addr = operand_is_declared_raw(
                    &rhs,
                    self.llbc,
                    self.gc_struct_ids,
                    &self.raw_alloc_flavor_structs,
                );
                // Rust `==` / `!=` on raw pointers compares addresses: the
                // flowspace `is_` (`rptr.py` `rtype_is_` → `ptr_eq`), not the
                // value `eq` a string operand would dispatch to `ll_streq`.
                let raw_ref_pointer = |op: &Operand, kind: &Option<ValueType>| {
                    matches!(op, Operand::Copy(place) | Operand::Move(place)
                        if tyref_is_raw_pointer(&place.ty, self.llbc))
                        && kind.as_ref().is_some_and(|k| value_type_bank(k) == 1)
                };
                let pointer_identity =
                    raw_ref_pointer(&lhs, &lhs_kind) && raw_ref_pointer(&rhs, &rhs_kind);
                let lhs_v = self.resolve_operand(mir_bb, lhs)?;
                let rhs_v = self.resolve_operand(mir_bb, rhs)?;
                let mut op_label = binop_label(&op_json)?;
                // Preserve the source scalar width through flow-graph
                // construction.  PyPy's rbigint `_x_divrem` performs its
                // intermediates in `LONG_TYPE` / `ULONG_TYPE`
                // (`SignedLongLongLong` / `UnsignedLongLongLong`), so
                // collapsing an i128/u128 destination to the word-sized
                // `Int` carrier here loses the exact RPython low-level type
                // before the rtyper can see it. f64 similarly stays Float.
                // Charon represents a checked arithmetic result as
                // `(numeric, bool)`, but this lowering deliberately binds the
                // destination local to the scalar `.0` value (see
                // `binop_result_locals`). Project that numeric element's Rust
                // type before choosing the annotation shell: in particular,
                // a `usize` subtraction is an unsigned/non-negative value by
                // type, even though its MIR destination is a tuple.
                let scalar_ty =
                    tyref_checked_binop_value_type(dest_ty, self.llbc, self.struct_fields)
                        .unwrap_or_else(|| self.value_type_of(dest_ty));
                let result_ty = match scalar_ty {
                    ValueType::Float => ValueType::Float,
                    ValueType::Unsigned => ValueType::Unsigned,
                    ValueType::Int128 => ValueType::Int128,
                    ValueType::UInt128 => ValueType::UInt128,
                    _ => ValueType::Int,
                };
                // Rust `/` (MIR `Div`) lowers to the `floordiv` opname
                // (`canonical_binop_label`) — the correct label for
                // integer truncating division. Over floats `/` is true
                // division; `pairtype(SomeFloat, SomeFloat)` registers
                // `truediv` but not `floordiv` (`binaryop.py`),
                // the same distinction RPython's flowspace makes by
                // emitting the `truediv` opname for `/` at graph
                // construction. Re-label the float result so the prepass
                // annotator dispatches `truediv(SomeFloat, SomeFloat)`
                // instead of walling on the unregistered `floordiv`.
                // Downstream is unchanged: `codewriter::jtransform` funnels
                // both labels to `float_truediv` and the rtyper maps
                // `(FloatRepr, "truediv")` / `(FloatRepr, "div")` to the
                // same `rtype_template("truediv")`.
                if result_ty == ValueType::Float && op_label == "floordiv" {
                    op_label = "truediv".to_string();
                }
                // `getkind` reads the result variable, not `result_ty`.
                // `Unknown` is kind `'r'`, so an `i64` add was emitted as
                // `int_add/ii>r`, a key no blackhole handler has. A scalar
                // result is Signed / Float (`history.py getkind`). A
                // non-scalar destination keeps `Unknown`.
                let result_concrete = match &scalar_ty {
                    ValueType::Float => crate::model::ConcreteType::Float,
                    ValueType::Int | ValueType::Unsigned | ValueType::Bool => {
                        crate::model::ConcreteType::Signed
                    }
                    _ => crate::model::ConcreteType::Unknown,
                };
                let res = self.graph.alloc_value_var_with_type(result_concrete);
                // Integer ops that have no pointer form (`rptr.py` is
                // only eq/ne) must see Signed addresses:
                // `cast_ptr_to_int(p) < cast_ptr_to_int(q)`, and the
                // same for `%` / `/`. Equality stays a pointer compare
                // (`ptr_eq` / `instance_ptr_eq` in jtransform).
                let (lhs_v, rhs_v) =
                    if int_binop_needs_ptr_to_int(&op_label, lhs_kind.as_ref(), rhs_kind.as_ref())
                        || (matches!(
                            op_label.as_str(),
                            "lt" | "le" | "gt" | "ge" | "mod" | "floordiv" | "div"
                        ) && (lhs_raw_addr || rhs_raw_addr))
                    {
                        let bb_id = self.emit_bb(mir_bb);
                        let lhs_v = if matches!(lhs_kind, Some(ValueType::Ref(_))) || lhs_raw_addr {
                            let orig = lhs_v.clone();
                            let v = push_cast_ptr_to_int(&mut self.graph, bb_id, lhs_v);
                            self.cast_ptr_to_int_src.insert(v.clone(), orig);
                            v
                        } else {
                            lhs_v
                        };
                        let rhs_v = if matches!(rhs_kind, Some(ValueType::Ref(_))) || rhs_raw_addr {
                            let orig = rhs_v.clone();
                            let v = push_cast_ptr_to_int(&mut self.graph, bb_id, rhs_v);
                            self.cast_ptr_to_int_src.insert(v.clone(), orig);
                            v
                        } else {
                            rhs_v
                        };
                        // Raw-pointer ordering is unsigned. `cast_ptr_to_int`
                        // is signed, so retype both words and use `uint_*`.
                        if matches!(op_label.as_str(), "lt" | "le" | "gt" | "ge")
                            && (lhs_raw_addr || rhs_raw_addr)
                        {
                            let lhs_v = push_r_uint(&mut self.graph, bb_id, lhs_v);
                            let rhs_v = push_r_uint(&mut self.graph, bb_id, rhs_v);
                            op_label = match op_label.as_str() {
                                "lt" => "uint_lt",
                                "le" => "uint_le",
                                "gt" => "uint_gt",
                                "ge" => "uint_ge",
                                other => other,
                            }
                            .to_string();
                            (lhs_v, rhs_v)
                        } else {
                            (lhs_v, rhs_v)
                        }
                    } else {
                        (lhs_v, rhs_v)
                    };
                if pointer_identity && matches!(op_label.as_str(), "eq" | "ne") {
                    // `a is not b` has no operation of its own; it is
                    // `is_(a, b) == False`, the shape `Option::is_some`
                    // lowers to.
                    if op_label == "ne" {
                        let bb_id = self.emit_bb(mir_bb);
                        let is_res = self
                            .graph
                            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                        let false_var = self
                            .graph
                            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                            result: Some(is_res.clone()),
                            kind: OpKind::BinOp {
                                op: "is_".to_string(),
                                lhs: lhs_v,
                                rhs: rhs_v,
                                result_ty: ValueType::Int,
                            },
                        });
                        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                            result: Some(false_var.clone()),
                            kind: OpKind::ConstBool(false),
                        });
                        return Ok((
                            Some(OpKind::BinOp {
                                op: "eq".to_string(),
                                lhs: is_res,
                                rhs: false_var,
                                result_ty: ValueType::Int,
                            }),
                            res,
                        ));
                    }
                    op_label = "is_".to_string();
                }
                Ok((
                    Some(OpKind::BinOp {
                        op: op_label,
                        lhs: lhs_v,
                        rhs: rhs_v,
                        result_ty,
                    }),
                    res,
                ))
            }
            // `UnaryOp(op, operand)` — `Neg`, `Not`, casts.  Arithmetic
            // `Neg` / `Not` lower to `OpKind::UnaryOp` with a canonical
            // snake_case label so the assembler reaches the wired
            // `int_neg` / `int_invert` handlers instead of inventing a
            // synthetic `int_unary.*` opname.  `Cast(...)` is handled
            // separately below: same-bank casts alias the operand, a
            // same-width Scalar signedness flip is
            // `cast_int_to_uint` / `cast_uint_to_int`, and a
            // bank-crossing cast lowers to a `simple_call` against the
            // matching host cast callable (see the in-arm comment).
            Rvalue::UnaryOp(op_json, operand) => {
                // A `Cast(..)` reinterprets the operand. When the operand
                // and the destination share a register bank (ptr→ptr,
                // int→int of any width, float→float, `Unsize`, `FnPtr` —
                // every cast that keeps the i64/f64 carrier in place) the
                // JIT models it as `same_as`, so alias the operand without
                // emitting an op.  A same-width Scalar Signed↔Unsigned
                // flip still needs the rtyper convert
                // (`rint.py` `IntegerRepr.convert_from_to`):
                // `cast_int_to_uint` / `cast_uint_to_int`. `jtransform.py`
                // `Transformer.rewrite_op_cast_int_to_uint` /
                // `rewrite_op_cast_uint_to_int` (`pass`) drop them.
                // A bank-CHANGING cast (`int↔ptr`,
                // `int↔float`) must move the value into the destination
                // bank.  The rtyper retired every typed cast opname from
                // the unary-op path (`normalize_unary_op_name` accepts only
                // `neg` / `bool` / `invert` / `same_as`), so a bank
                // crossing lowers to `simple_call(<host_callable>, v)` —
                // `lltype.cast_int_to_ptr` / `lltype.cast_ptr_to_int` for
                // `int↔ptr`, the bare `float` / `int` builtins for
                // `int↔float` — whose rtyper hooks emit the low-level
                // `cast_*` op.  The adapter maps the signedness UnaryOps
                // onto `simple_call(rarithmetic.r_uint)` /
                // `simple_call(intmask)` (`rtype_r_uint` /
                // `rtype_intmask`).  Pure-aliasing those would leave e.g. an
                // `as_usize() as *mut T` value in the Int bank where a
                // later GcRef merge expects a Ref, tripping the assembler's
                // per-bank cross-check.  The bank decision reads the
                // operand's place type and the destination type directly,
                // so it is independent of which Charon `CastKind` tag
                // encodes the conversion.  Genuine `Neg` / `Not` arithmetic
                // keeps a real scalar `OpKind::UnaryOp`.
                if unary_op_is_cast(&op_json) {
                    if self.operand_is_whole_field_interior(&operand) {
                        return Err(self.refuse_direct_fieldptr_address(mir_bb));
                    }
                    // A constant `usize as i64` (`#receiver_slots as i64`)
                    // has no place type, so the unsigned→signed arm below
                    // never sees it and the alias keeps `ConstUInt`.
                    // `gt` then mixes that unsigned constant with
                    // `rarithmetic.intmask`'s signed result
                    // (`rtype_compare_template`). Emit the wrapped signed
                    // word before the unsigned constant is materialized.
                    // Narrow integer destinations still need a mask.
                    if let Operand::Const(value) = &operand
                        && let Some(atom) = self.tyref_literal_int_atom(dest_ty)
                        && matches!(atom, "I64" | "Isize")
                        && let Ok(DecodedConst::UInt(bits)) = decode_constant(self.llbc, value)
                    {
                        let res = self
                            .graph
                            .alloc_value_var_with_type(crate::model::ConcreteType::Signed);
                        return Ok((Some(OpKind::ConstInt(bits as i64)), res));
                    }
                    // `lltype.py` `cast_int_to_ptr` returns `nullptr(PTRTYPE.TO)`
                    // for 0; a GC destination is the same null a niche None
                    // lowers to. Before `resolve_operand` materializes the
                    // integer, and before the int-source arms fall through.
                    if let Some(nullc) =
                        self.try_emit_const_zero_as_gc_null(mir_bb, &operand, dest_ty)?
                    {
                        return Ok((None, nullc));
                    }
                    // Signedness-aware source classification.  Both the
                    // value projection and the attribute projection preserve
                    // `uN` as Unsigned; the latter remains the source of
                    // truth for wrapped/field place types.
                    let arg = self.resolve_operand(mir_bb, operand.clone())?;
                    if cast_kind_is_unsize(&op_json)
                        && let Some((op, res)) = self.object_array_unsize_newlist(dest_ty, &arg)
                    {
                        return Ok((Some(op), res));
                    }
                    // `&[u8; N] as &[u8]` of a const byte-string stays the
                    // STR (`rstr.py` `AbstractStringRepr.rtype_getitem` /
                    // `ll_stritem_nonneg`). Dest `&[u8]` is a window type
                    // (`ValueType::Int`); aliasing avoids `cast_ptr_to_int`.
                    if cast_kind_is_unsize(&op_json) && self.operand_is_string_byte_view(&operand) {
                        return Ok((None, arg));
                    }
                    if cast_kind_is_unsize(&op_json) {
                        // Dest aliases this data word (`same_as`); keep the
                        // constant vtable's TraitImpl id for Path B.
                        self.record_unsize_vtable_impl(&op_json, &arg);
                    }
                    // A transparent address-cast word is a GCREF pointer even
                    // though its place type is the inner `usize`. Reading it
                    // back (`roots[i].0 as *mut _`) must not emit
                    // `cast_int_to_ptr`: that paints an integer, and
                    // `direct_ptradd` then rejects the digit base.
                    let pointer_word = self.pointer_word_vars.contains(&arg);
                    let src_attr = if pointer_word {
                        Some(ValueType::Ref(None))
                    } else {
                        match &operand {
                            Operand::Copy(p) | Operand::Move(p) => {
                                Some(tyref_to_attr_value_type_with(
                                    &p.ty,
                                    self.llbc,
                                    self.tombstoned_leaves,
                                    self.gc_struct_ids,
                                    &self.raw_alloc_flavor_structs,
                                    self.struct_fields,
                                ))
                            }
                            Operand::Const(_) => None,
                        }
                    };
                    let src_kind = if pointer_word {
                        Some(ValueType::Ref(None))
                    } else {
                        self.operand_value_kind(&operand)
                    };
                    let src_root = if pointer_word {
                        None
                    } else {
                        self.operand_class_root(&operand)
                    };
                    let src_is_prebuilt_once_value = match &operand {
                        Operand::Copy(p) | Operand::Move(p) => self
                            .prebuilt_once_value_locals
                            .iter()
                            .any(|&local| place_references_local(p, local)),
                        Operand::Const(_) => false,
                    };
                    let src_int = match &operand {
                        Operand::Copy(p) | Operand::Move(p) => {
                            int_cast_size_and_sign(&p.ty, self.llbc)
                        }
                        Operand::Const(_) => None,
                    };
                    let dst_kind = self.value_type_of(dest_ty);
                    // Dest-Str restore (`op_gc_restore_root` /
                    // `GCRefRepr.convert_from_to`) before a bank-crossing
                    // `cast_int_to_ptr` of immortal `*mut u8` onto STR
                    // (`rstr.py` `mallocstr`).
                    let src_is_pointer = pointer_word
                        || self.cast_src_is_pointer(
                            operand_tyref(&operand),
                            src_kind.as_ref(),
                            &arg,
                        );
                    if self.dest_ty_is_rstr_str(dest_ty)
                        && let Some((op, res)) = self.ptr_cast_marker(
                            src_kind.as_ref(),
                            src_root.as_deref(),
                            dest_ty,
                            &arg,
                            src_is_pointer,
                            operand_tyref(&operand),
                        )
                    {
                        return Ok((Some(op), res));
                    }
                    // `get().0 as *mut T` of an erased `OwnerRootGuard` is the
                    // loaded GCREF word (`owner_root_guard.rs`). Recast onto
                    // the registered dest (`rgc.cast_gcref_to_instance` /
                    // `cast_base_ptr_to_instance`). Aliasing would leave
                    // SomePtr(GCREF) on a `PyFrame` return. `deref_mut`
                    // retargets a `frame_ptr` call, which is not a guard word.
                    if matches!(dst_kind, ValueType::Ref(_))
                        && let Some(word) = self.guard_root_word(&arg)
                    {
                        let bb_id = self.emit_bb(mir_bb);
                        let recast =
                            self.recast_gcref_word_to_registered_dest(bb_id, dest_ty, word);
                        return Ok((None, recast));
                    }

                    // An integer cast to a narrower unsigned type keeps only
                    // the low bytes. The JIT carries every integer in one
                    // machine word, so the truncation has to be an explicit
                    // `int_and` (`jtransform.py _int_to_int_cast`); aliasing
                    // the operand would leave the high bits in place.
                    if let (Some(src), Some(dst)) =
                        (src_int, int_cast_size_and_sign(dest_ty, self.llbc))
                        && let Some(IntToIntCast::And(mask)) =
                            int_to_int_cast(src, dst, crate::layout::target_signed_size() as u64)
                    {
                        let bb_id = self.emit_bb(mir_bb);
                        // `and_(r_uint, r_uint)` keeps the Unsigned
                        // annotation the destination has; a signed operand
                        // is retyped first through the same `r_uint` marker
                        // the same-width signedness flip below uses.
                        let lhs = if src.1 {
                            arg
                        } else {
                            let unsigned = self
                                .graph
                                .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                                result: Some(unsigned.clone()),
                                kind: OpKind::Call {
                                    target: CallTarget::FunctionPath {
                                        segments: ["rpython", "rlib", "rarithmetic", "r_uint"]
                                            .into_iter()
                                            .map(str::to_string)
                                            .collect(),
                                        resolved_path: None,
                                        fun_decl_id: None,
                                        generic_rust_args: Vec::new(),
                                        specialization: crate::parse::GraphSpecialization::Regular,
                                        is_closure_body: false,
                                    },
                                    args: crate::model::call_args(vec![arg]),
                                    result_ty: ValueType::Unsigned,
                                },
                            });
                            unsigned
                        };
                        let mask_var = self
                            .graph
                            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                            result: Some(mask_var.clone()),
                            kind: OpKind::ConstUInt(mask),
                        });
                        let res = self
                            .graph
                            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                        return Ok((
                            Some(OpKind::BinOp {
                                op: "and".to_string(),
                                lhs,
                                rhs: mask_var,
                                result_ty: ValueType::Unsigned,
                            }),
                            res,
                        ));
                    }
                    // The Rust-only current-address adapter is erased as a
                    // whole GCREF identity.  Its `ptr -> usize -> ptr`
                    // round-trip exists only to call the host GC query; once
                    // that query is replaced by RPython's root-reload model,
                    // retaining either bank crossing would manufacture an
                    // address integer absent from the upstream graph.
                    if self.is_gc_current_object_address_adapter_graph() {
                        return Ok((None, arg));
                    }
                    // This adapter returns `l.items`, not its host interior
                    // address (`rlist.py ll_items`); preserve that GC pointer.
                    if graph_is_items_block_base_accessor(&self.graph.name)
                        && tyref_is_raw_u8_ptr(dest_ty, self.llbc)
                    {
                        return Ok((None, arg));
                    }
                    // A prebuilt singleton kept in a `OnceLock<usize>` reads
                    // back as the registered object itself
                    // ([`Lowering::prebuilt_once_value_locals`]). The word is
                    // a GCREF `ConstRefAddr` (`const_ref_gcref_constant`).
                    // Dest `PyObjectRef` is `lltype.cast_opaque_ptr`
                    // (`lltype.py` `ann_cast_opaque_ptr`); aliasing would
                    // keep `SomePtr(GCREF)` on a `SomeInstance(PyObject)`
                    // slot (`pairtype(SomePtr, SomeObject).union`).
                    //
                    // A fn-pointer payload (`FnPtrCell`, `OnceLock<fn>`)
                    // and a harvested `_alloc_flavor_ = "raw"` STRUCT
                    // static stamp `llmemory.Address` (`gen_cast` ORIG
                    // Address → `cast_adr_to_ptr`). A classed dest is
                    // `InstanceRepr.convert_const` of the object at
                    // that address.
                    if matches!(dst_kind, ValueType::Ref(_)) {
                        if let Some((op, res)) = self.address_to_classed_ptr(dest_ty, &arg, None) {
                            return Ok((Some(op), res));
                        }
                        if src_is_prebuilt_once_value {
                            match self.ptr_cast_marker(
                                Some(&ValueType::Ref(None)),
                                None,
                                dest_ty,
                                &arg,
                                self.cast_src_is_pointer(None, Some(&ValueType::Ref(None)), &arg),
                                None,
                            ) {
                                Some((op, res)) => return Ok((Some(op), res)),
                                None => return Ok((None, arg)),
                            }
                        }
                    }
                    let src_width = match &operand {
                        Operand::Copy(place) | Operand::Move(place) => {
                            self.literal_int_width(&place.ty)
                        }
                        Operand::Const(_) => None,
                    };
                    // Dest-only `CastKind::Scalar` has no source type, so
                    // `cast_label_from_payload` returns `same_as` for a
                    // non-float dest. A same-width Signed↔Unsigned flip
                    // whose `int_cast_action` is the word retype
                    // (`RUint` / `IntMask`) is
                    // `IntegerRepr.convert_from_to` (`rint.py`):
                    // `cast_int_to_uint` / `cast_uint_to_int`. A narrower
                    // same-width flip keeps `_int_to_int_cast`
                    // (`And` / `SignExt`).
                    if cast_kind_is_scalar(&op_json) {
                        let payload = op_json
                            .as_object()
                            .and_then(|o| o.get("Cast"))
                            .unwrap_or(&op_json);
                        let default_label = cast_label_from_payload(payload);
                        let dst_width = self.literal_int_width(dest_ty);
                        let label = if let (Some((src_bits, src_u)), Some((dst_bits, dst_u))) =
                            (src_width, dst_width)
                            && src_bits == dst_bits
                            && let Some(name) = same_width_signedness_cast_label(src_u, dst_u)
                            && matches!(
                                int_cast_action(src_bits, src_u, dst_bits, dst_u),
                                Some(IntCastAction::RUint | IntCastAction::IntMask)
                            ) {
                            name.to_string()
                        } else {
                            default_label
                        };
                        if matches!(label.as_str(), "cast_int_to_uint" | "cast_uint_to_int") {
                            let result_ty = if label == "cast_int_to_uint" {
                                ValueType::Unsigned
                            } else {
                                ValueType::Int
                            };
                            let res = self
                                .graph
                                .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                            return Ok((
                                Some(OpKind::UnaryOp {
                                    op: label,
                                    operand: arg,
                                    result_ty,
                                }),
                                res,
                            ));
                        }
                    }
                    if let (Some(src_w), Some(dst_w)) = (src_width, self.literal_int_width(dest_ty))
                        && let Some(lowered) =
                            self.materialize_int_cast(mir_bb, src_w, dst_w, arg.clone())
                    {
                        return Ok(lowered);
                    }
                    // `rbigint.py` `_widen_digit` / `_unsigned_widen_digit`
                    // are `rffi.cast(LONG_TYPE, x)` / `rffi.cast(ULONG_TYPE, x)`
                    // (`LONG_TYPE = rffi.__INT128_T`,
                    // `ULONG_TYPE = rffi.__UINT128_T`). `rffi.py` `cast` is
                    // `ll2ctypes.force_cast`; the analyzer returns
                    // `lltype_to_annotation(SignedLongLongLong /
                    // UnsignedLongLongLong)`. Rust `as` into i128/u128 has
                    // the same C-cast semantics (sign-extend a signed source,
                    // zero-extend an unsigned one). `int_cast_action`
                    // returns None when `dst_bits > 64`, so the operand
                    // would otherwise alias and keep its signed `int`
                    // annotation. Const operands have no place width and
                    // fold elsewhere.
                    if let Some((src_bits, _)) = src_width
                        && src_bits <= 64
                        && let Some((128, dst_unsigned)) = self.literal_int_width(dest_ty)
                    {
                        use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
                        let (restype, result_ty) = if dst_unsigned {
                            (LowLevelType::UnsignedLongLongLong, ValueType::UInt128)
                        } else {
                            (LowLevelType::SignedLongLongLong, ValueType::Int128)
                        };
                        let res = self
                            .graph
                            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                        return Ok((Some(rffi_cast_kind(restype, arg, result_ty)), res));
                    }
                    // Signedness-flipping int cast (`w_tuple_len(obj) as i64`)
                    // — aliasing keeps the source `r_uint` annotation on the
                    // signed destination, tripping the SomeInteger signedness
                    // `UnionError` (`binaryop.py union`) when the length
                    // meets a signed index.  Route the unsigned→signed flip
                    // through `rarithmetic.intmask` (the RPython spelling of
                    // this re-type): `rtype_intmask` coerces to `lltype.Signed`
                    // — identity on the i64 carrier — so the value is unchanged
                    // and the result re-types Signed.  Resolves via the Layer-3
                    // `HOST_ENV.import_module(rpython.rlib.rarithmetic)
                    // .module_get(intmask)` path (`flowspace_adapter.rs`).
                    // Rust `as char` is `builtin_unichr` → `SomeUnicodeCodePoint`
                    // (`IntegerRepr.rtype_unichr`); `builtin_chr` is the
                    // byte-char (`SomeChar`) path.  Reserved `__majit_unichr`
                    // like `__majit_range`: a bare `["unichr"]` binds the
                    // leaf-keyed `ctypeprim::unichr` host.
                    // The reverse, `c as u32`, is `ord(c)` then `r_uint`
                    // (`rstr.py` `AbstractUniCharRepr.rtype_ord` →
                    // `cast_unichar_to_int`). `ord` is Signed holding the
                    // code point; the scalar is 32-bit unsigned (`char` as
                    // `u32`). A narrower dest is `jtransform.py`
                    // `_int_to_int_cast` (`int_and` / `int_signext`).
                    // Same-width / wider unsigned dests still `r_uint`.
                    // Char is Int-banked (`scalar_value_type` of Char), so
                    // an unsigned dest would otherwise `r_uint` a UniChar
                    // (`IntegerRepr.convert_from`). Same-type `c as char`
                    // is the identity.
                    let src_is_char = operand_tyref(&operand)
                        .is_some_and(|ty| tyref_is_char(ty, self.llbc))
                        || const_operand_tyref(&operand, self.llbc)
                            .as_ref()
                            .is_some_and(|ty| tyref_is_char(ty, self.llbc));
                    if tyref_is_char(dest_ty, self.llbc) {
                        if src_is_char {
                            return Ok((None, arg));
                        }
                        let res = self
                            .graph
                            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                        return Ok((Some(unichr_call(arg)), res));
                    }
                    if src_is_char {
                        let bb_id = self.emit_bb(mir_bb);
                        let ord = self
                            .graph
                            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                            result: Some(ord.clone()),
                            kind: OpKind::UnaryOp {
                                op: "ord".to_string(),
                                operand: arg,
                                result_ty: ValueType::Int,
                            },
                        });
                        let dest_unsigned = matches!(
                            tyref_to_attr_value_type_with(
                                dest_ty,
                                self.llbc,
                                self.tombstoned_leaves,
                                self.gc_struct_ids,
                                &self.raw_alloc_flavor_structs,
                                self.struct_fields
                            ),
                            ValueType::Unsigned
                        );
                        let (kind, value) = self
                            .literal_int_width(dest_ty)
                            .and_then(|dst| {
                                self.materialize_int_cast(mir_bb, (32, true), dst, ord.clone())
                            })
                            .unwrap_or((None, ord));
                        if dest_unsigned && kind.is_none() {
                            let (kind, res) = signedness_retype_op(&mut self.graph, value, false);
                            return Ok((Some(kind), res));
                        }
                        return Ok((kind, value));
                    }
                    // `ann_cast_int_to_ptr(PtrT, s_int)` keeps dest PTRTYPE.
                    // Overlay `as *const T` must not alias or fold back to
                    // the GC orig (`rewrite_op_cast_opaque_ptr`); getattr
                    // terminator / w_cls resolves on that SomePtr.
                    // `history.getkind` of a raw `Ptr` is `'int'`, so this
                    // must run before the unsigned→signed `intmask` arm.
                    let overlay_bb = self.emit_bb(mir_bb);
                    if let Some(raw) = self.emit_dest_overlay_cast(
                        overlay_bb,
                        src_kind.as_ref(),
                        operand_tyref(&operand),
                        arg.clone(),
                        dest_ty,
                    ) {
                        return Ok((None, raw));
                    }
                    // Dest `*u8` / `*mut c_void` / `*mut *mut c_void` from an
                    // int is 2-arg `cast_int_to_ptr` (`rffi.py` `CCHARP` /
                    // `VOIDP` / `VOIDPP`, `lltype.py` `ann_cast_int_to_ptr`).
                    if matches!(src_kind, Some(ValueType::Int | ValueType::Unsigned))
                        && let Some(raw) = self.try_emit_int_to_c_ptr(mir_bb, dest_ty, arg.clone())
                    {
                        return Ok((None, raw));
                    }
                    // Overlay / CCHARP / VOIDP dests already returned.
                    // `getkind` of a remaining raw Ptr is `'int'`, including
                    // `*mut i64` / `*mut f64`, so an unsigned source still
                    // takes `intmask` (`rtype_intmask`) rather than aliasing
                    // `SomeInteger(unsigned=True)`.
                    if matches!(src_attr, Some(ValueType::Unsigned))
                        && matches!(
                            tyref_to_attr_value_type_with(
                                dest_ty,
                                self.llbc,
                                self.tombstoned_leaves,
                                self.gc_struct_ids,
                                &self.raw_alloc_flavor_structs,
                                self.struct_fields
                            ),
                            ValueType::Int
                        )
                    {
                        let (kind, res) = signedness_retype_op(&mut self.graph, arg, true);
                        return Ok((Some(kind), res));
                    }
                    // An Int-banked pointer — `history.getkind` of
                    // `Ptr(FuncType)`, or of `Ptr(Struct(raw) "RustVec")` —
                    // would otherwise take the signedness-flip `r_uint` arm
                    // below as a bare integer retype.  The source is still a
                    // pointer: `rbuiltin.py` `gen_cast` of a Ptr origin to
                    // an unsigned primitive is `cast_ptr_to_int` then
                    // `gen_cast(..., TGT=Unsigned)`, and a signed dest is
                    // just `cast_ptr_to_int` (`rtype_cast_ptr_to_int`
                    // resulttype=Signed).  Dest matching goes through
                    // `int_cast_size_and_sign` so an `as fn` dest
                    // (Int-banked, not a Scalar Integer) is not claimed.
                    // `cast_ptr_to_int_src` is left out: that table folds
                    // `p as usize as *mut T` back to a GC pointer
                    // (`jtransform.py rewrite_op_cast_opaque_ptr`), and
                    // neither a function pointer nor a RustVec header is a
                    // GCREF — recording one would put an Int-banked value
                    // into a Ref dest.
                    let src_is_ptr_to_int_origin = operand_tyref(&operand)
                        .is_some_and(|ty| tyref_is_ptr_to_int_cast_origin(ty, self.llbc));
                    if src_is_ptr_to_int_origin {
                        let dest_int = int_cast_size_and_sign(dest_ty, self.llbc);
                        let bb_id = self.emit_bb(mir_bb);
                        if dest_int.is_some_and(|(_, unsigned)| unsigned) {
                            let (retype, result) =
                                push_ptr_to_unsigned_cast(&mut self.graph, bb_id, arg);
                            return Ok((Some(retype), result));
                        }
                        if dest_int.is_some() {
                            let signed = push_cast_ptr_to_int(&mut self.graph, bb_id, arg);
                            return Ok((None, signed));
                        }
                    }
                    // `*mut u8 as usize` is `rbuiltin.py gen_cast` of
                    // `llmemory.Address` / `rffi.CCHARP`: Signed
                    // `cast_ptr_to_int` then `r_uint`. getkind of a raw
                    // `Ptr` is already `'int'`, so this is not the
                    // Int-banked pointer origin (`Ptr(FuncType)` /
                    // `RustVec`) and not a GC Ref.
                    // CCHARP / VOIDP only (`rffi.py`). `*const usize` is
                    // already the Unsigned word (`Rvalue::Ref` of a
                    // primitive aliases it); treating it as a raw Ptr
                    // emits `cast_ptr_to_int` of Unsigned.
                    let src_is_raw_scalar = operand_tyref(&operand).is_some_and(|ty| {
                        raw_scalar_address_value_type(ty, self.llbc).is_some()
                            && (tyref_is_raw_byte_ptr(ty, self.llbc)
                                || tyref_is_raw_c_void_ptr(ty, self.llbc))
                    });
                    if src_is_raw_scalar {
                        if let Some((op, res)) =
                            self.raw_ptr_to_unsigned(mir_bb, true, dest_ty, &arg)
                        {
                            return Ok((Some(op), res));
                        }
                        if let Some((op, res)) = self.raw_ptr_to_signed(mir_bb, true, dest_ty, &arg)
                        {
                            return Ok((Some(op), res));
                        }
                    }
                    // The opposite signedness flip is RPython's
                    // `rarithmetic.r_uint(v)`: it keeps the machine word
                    // bits but changes the annotation/repr to Unsigned.
                    if matches!(src_attr, Some(ValueType::Int))
                        && matches!(
                            tyref_to_attr_value_type_with(
                                dest_ty,
                                self.llbc,
                                self.tombstoned_leaves,
                                self.gc_struct_ids,
                                &self.raw_alloc_flavor_structs,
                                self.struct_fields
                            ),
                            ValueType::Unsigned
                        )
                    {
                        // `history.getkind` already banks `Ptr` of a Raw struct
                        // as `int`, so `p as usize` is this `r_uint` and not
                        // `cast_ptr_to_int`. `GcRef(p as usize)` still retypes
                        // that address to `Ptr(GCREF)`; record the source the
                        // same way the Ref arm does.
                        let source_is_raw_address = match &operand {
                            Operand::Copy(place) | Operand::Move(place) => ty_is_raw_address(
                                &place.ty,
                                self.llbc,
                                self.gc_struct_ids,
                                &self.raw_alloc_flavor_structs,
                            ),
                            Operand::Const(_) => false,
                        };
                        if source_is_raw_address {
                            // `r_uint` takes `Unsigned`. A raw pointer is
                            // `SomePtr`, so sign the address first.
                            if let Some((op, res)) =
                                self.raw_ptr_to_unsigned(mir_bb, true, dest_ty, &arg)
                            {
                                return Ok((Some(op), res));
                            }
                        }
                        let (kind, res) = signedness_retype_op(&mut self.graph, arg.clone(), false);
                        if let Some(orig) = self
                            .cast_ptr_to_int_src
                            .get(&arg)
                            .cloned()
                            .or_else(|| self.address_cast_origin_by_id(arg.id()))
                        {
                            self.cast_ptr_to_int_src.insert(res.clone(), orig);
                        }
                        if let Some(orig) = self.raw_address_uint_src.get(&arg).cloned() {
                            self.raw_address_uint_src.insert(res.clone(), orig);
                        }
                        return Ok((Some(kind), res));
                    }
                    // Pointer -> unsigned-word cast is two operations in
                    // RPython, not a `cast_ptr_to_int` whose result is merely
                    // labelled Unsigned.  `rbuiltin.py`'s `gen_cast` (which
                    // `rtype_cast_primitive` delegates to) first emits
                    // `cast_ptr_to_int(..., resulttype=Signed)` and then
                    // `gen_cast(..., TGT=Unsigned)`.  Rust's `p as usize`
                    // reaches this arm directly, so materialise that same
                    // sequence: the inner call produces the orthodox Signed
                    // address integer and `r_uint` performs the second,
                    // same-word retype.  Omitting it leaves `p as usize`
                    // annotated `SomeInteger()` and makes it fail to join a
                    // genuine `0usize` (`SomeInteger(unsigned=True)`).
                    if matches!(src_kind, Some(ValueType::Ref(_)))
                        && matches!(dst_kind, ValueType::Unsigned)
                    {
                        let bb_id = self.emit_bb(mir_bb);
                        let orig = arg.clone();
                        let (retype, result) =
                            push_ptr_to_unsigned_cast(&mut self.graph, bb_id, arg);
                        self.cast_ptr_to_int_src.insert(result.clone(), orig);
                        return Ok((Some(retype), result));
                    }
                    // `i64 as *mut Utf8Str` is `cast_int_to_ptr(Ptr(STR), int)`:
                    // the value is rstr `STR` (`node_is_string_value`), not
                    // the 1-arg `MAJIT_REF_OPAQUE` placeholder.
                    if matches!(src_kind, Some(ValueType::Int | ValueType::Unsigned))
                        && tyref_raw_ptr_pointee_is_string_value(dest_ty, self.llbc)
                    {
                        let bb_id = self.emit_bb(mir_bb);
                        let dest_root = self.dest_rstr_str_layout_root(dest_ty);
                        let raw = emit_cast_int_to_strptr(
                            &mut self.graph,
                            bb_id,
                            arg,
                            dest_root.as_deref(),
                        );
                        return Ok((None, raw));
                    }
                    // `ann_cast_int_to_ptr(PtrT, s_int)` keeps dest PTRTYPE.
                    // Overlay `as *const T` must not alias or fold back to
                    // the GC orig (`rewrite_op_cast_opaque_ptr`); getattr
                    // terminator / w_cls resolves on that SomePtr.
                    let overlay_bb = self.emit_bb(mir_bb);
                    if let Some(raw) = self.emit_dest_overlay_cast(
                        overlay_bb,
                        src_kind.as_ref(),
                        operand_tyref(&operand),
                        arg.clone(),
                        dest_ty,
                    ) {
                        return Ok((None, raw));
                    }
                    // An address word cast to a raw-flavored instance pointer is
                    // `cast_int_to_ptr` of the raw `InstanceRepr` lowleveltype
                    // (`rbuiltin.py` `gen_cast`); routing it through GCREF would
                    // need a GC→raw cast that `lltype.castable` forbids.
                    if matches!(src_kind, Some(ValueType::Int | ValueType::Unsigned))
                        && matches!(dst_kind, ValueType::Ref(_))
                        && let Some(root) = flavor_raw_pointer_class_root(
                            dest_ty,
                            self.llbc,
                            self.tombstoned_leaves,
                            &self.raw_alloc_flavor_structs,
                        )
                    {
                        let res = self
                            .graph
                            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                        return Ok((
                            Some(crate::model::cast_instance_call(root, arg.clone())),
                            res,
                        ));
                    }
                    // GC ref → Signed (`p as i64`): `rbuiltin.py gen_cast`
                    // Ptr→Primitive is `cast_ptr_to_int` (`rtype_cast_ptr_to_int`
                    // resulttype=Signed). `Str` / `StringBuilder` share the
                    // `'ref'` bank with `Ref` (`UnicodeValueStorage`, rstr `STR`).
                    if gc_ptr_to_signed(src_kind.as_ref(), &dst_kind) {
                        let bb_id = self.emit_bb(mir_bb);
                        let orig = arg.clone();
                        let signed = push_cast_ptr_to_int(&mut self.graph, bb_id, arg);
                        self.cast_ptr_to_int_src.insert(signed.clone(), orig);
                        return Ok((None, signed));
                    }

                    // `p as usize as *mut T` is `lltype.cast_opaque_ptr`
                    // (`lltype.py` `ann_cast_opaque_ptr`). Recover the
                    // original GC pointer so OptEarlyForce does not
                    // force_box a virtual W_IntObject
                    // (`jtransform.py rewrite_op_cast_opaque_ptr`), then
                    // narrow to the dest class: a GCREF orig used as
                    // `PyObjectRef` must become `SomeInstance(PyObject)`,
                    // not keep `SomePtr(GCREF)`. Dest GCREF of a classed
                    // orig is `cast_instance_to_gcref` (`rgc.py`). A
                    // flavor-raw dest is int-banked (`rclass.py
                    // getgcflavor`); folding would leave a GC `*const ()`
                    // actual against FUNC.ARGS Int. A true integer dest
                    // GCREF (`(raw as usize + H) as GCREF`) is not in
                    // this map: `int_add` is not `cast_ptr_to_int`, so
                    // it falls through to `emit_int_to_declared_ptr`
                    // (`rbuiltin.py` `rtype_cast_int_to_ptr`).
                    // `promote(p as usize) as *mut T` (`jit.py` `promote`,
                    // `Function.getcode`) is the same fold: the promote
                    // result is a new variable, recovered through
                    // [`Self::address_cast_pointer`]. Narrow to the
                    // destination class — a naked alias of a forwarded
                    // block inputarg has no defining op, so the offset
                    // arm of `items_block_items_base` would drop out of
                    // the return merge.
                    if matches!(dst_kind, ValueType::Ref(_) | ValueType::Str)
                        && flavor_raw_pointer_class_root(
                            dest_ty,
                            self.llbc,
                            self.tombstoned_leaves,
                            &self.raw_alloc_flavor_structs,
                        )
                        .is_none()
                        && let Some(orig) = self.cast_ptr_to_int_src.get(&arg).cloned()
                    {
                        match self.ptr_cast_marker(
                            Some(&ValueType::Ref(None)),
                            None,
                            dest_ty,
                            &orig,
                            self.cast_src_is_pointer(None, Some(&ValueType::Ref(None)), &orig),
                            None,
                        ) {
                            Some((op, res)) => return Ok((Some(op), res)),
                            None => return Ok((None, orig)),
                        }
                    }
                    // `promote(p as usize) as *mut T` (`jit.py` `promote`,
                    // `Function.getcode`). The promote result is a new
                    // variable, so the map above misses. Recover the
                    // pointer and narrow it to the destination class.
                    // Returning the pre-cast `*const ()` leaves a
                    // classdef-less instance beside `Instance(PyObject)`.
                    if matches!(dst_kind, ValueType::Ref(_) | ValueType::Str)
                        && let Some(orig) = self.address_cast_pointer(&arg)
                    {
                        match self.ptr_cast_marker(
                            Some(&ValueType::Ref(None)),
                            None,
                            dest_ty,
                            &orig,
                            self.cast_src_is_pointer(None, Some(&ValueType::Ref(None)), &orig),
                            None,
                        ) {
                            Some((op, res)) => return Ok((Some(op), res)),
                            None => return Ok((None, orig)),
                        }
                    }
                    // An integer word cast to a non-byte raw scalar stays
                    // in the int bank. `history.py` `getkind` banks a raw
                    // `Ptr` as `int`, including `*mut f64`, so
                    // `usize as *const usize` aliases that word. A `Ref`
                    // source still reaches [`Self::ptr_cast_marker`].
                    // A function that *returns* `*mut i64` (`index_words_ptr`)
                    // is `rffi.cast` onto `CArrayPtr`; aliasing would keep
                    // `__cast_address_intrinsic`'s Instance for the caller's
                    // `direct_ptradd`. The items-base call is `Ref` on the
                    // SSA result (`callee_returns_gc_block`); the place
                    // spelling `*mut u8` is CCHARP `int`. An items-base
                    // accessor or a store through the same spelling keeps
                    // the GcArray header.
                    let rffi_src = match self.ssa_value_kind(&arg) {
                        Some(kind) => Some(kind),
                        None if pointer_word => Some(ValueType::Ref(None)),
                        None => None,
                    };
                    if self.should_emit_rffi_cast_identity_to_raw_scalar(dest_ty, rffi_src.as_ref())
                    {
                        let bb_id = self.block_id[mir_bb];
                        let raw = self.emit_rffi_cast_to_raw_scalar_ptr(bb_id, arg, dest_ty);
                        return Ok((None, raw));
                    }
                    if tyref_is_raw_u8_ptr(dest_ty, self.llbc)
                        && matches!(src_kind, Some(ValueType::Ref(_)))
                        && !graph_is_items_block_base_accessor(&self.graph.name)
                    {
                        return Ok((None, self.emit_gc_ref_as_ccharp(mir_bb, arg)));
                    }
                    // Int / CCHARP used as `&str` is `rffi.charp2str`, not
                    // 1-arg `cast_int_to_ptr` (`Ptr(MAJIT_REF_OPAQUE)`). A
                    // pointer to the STR object itself is `cast_int_to_ptr`.
                    if matches!(dst_kind, ValueType::Str)
                        && matches!(src_kind, Some(ValueType::Int | ValueType::Unsigned))
                        && !tyref_raw_ptr_pointee_is_string_value(dest_ty, self.llbc)
                    {
                        return Ok((None, self.emit_int_word_as_rstr_str(mir_bb, arg)));
                    }
                    let dst_kind = if matches!(src_kind, Some(ValueType::Int | ValueType::Unsigned))
                        && let Some(raw) = raw_scalar_address_value_type(dest_ty, self.llbc)
                    {
                        raw
                    } else {
                        dst_kind
                    };
                    return Ok(
                        match src_kind
                            .as_ref()
                            .and_then(|s| cast_call_segments(s, &dst_kind))
                        {
                            Some(segments) => {
                                // 1-arg `ann_cast_int_to_ptr` is SomePtr(GCREF).
                                // A registered GC dest (`PyObjectRef`) is
                                // `cast_gcref_to_instance` / `annotationoftype`.
                                if matches!(src_kind, Some(ValueType::Int | ValueType::Unsigned))
                                    && matches!(dst_kind, ValueType::Ref(_))
                                {
                                    let recast = self.emit_int_to_declared_ptr(
                                        mir_bb,
                                        dest_ty,
                                        dst_kind.clone(),
                                        arg,
                                        segments,
                                    );
                                    return Ok((None, recast));
                                }
                                let res = self
                                    .graph
                                    .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                                if matches!(src_kind, Some(ValueType::Ref(_)))
                                    && matches!(dst_kind, ValueType::Int | ValueType::Unsigned)
                                {
                                    self.cast_ptr_to_int_src.insert(res.clone(), arg.clone());
                                }
                                let op = OpKind::Call {
                                    target: CallTarget::function_path(segments),
                                    args: crate::model::call_args(vec![arg]),
                                    result_ty: dst_kind.clone(),
                                };
                                (Some(op), res)
                            }
                            // Same bank (or a bank pair with no host cast
                            // callable): alias the operand — except a
                            // ptr→ptr cast whose destination pointee type
                            // the annotator must honour, which travels as a
                            // marker call ([`Lowering::ptr_cast_marker`],
                            // shared with the `Rvalue::Cast` arm).
                            None => {
                                match self.ptr_cast_marker(
                                    src_kind.as_ref(),
                                    src_root.as_deref(),
                                    dest_ty,
                                    &arg,
                                    src_is_pointer,
                                    operand_tyref(&operand),
                                ) {
                                    Some((op, res)) => (Some(op), res),
                                    None => match self.raw_owner_retype(
                                        src_kind.as_ref(),
                                        src_root.as_deref(),
                                        dest_ty,
                                        &arg,
                                    ) {
                                        Some((op, res)) => (Some(op), res),
                                        None => match self.raw_ptr_to_signed(
                                            mir_bb,
                                            operand_is_declared_raw(
                                                &operand,
                                                self.llbc,
                                                self.gc_struct_ids,
                                                &self.raw_alloc_flavor_structs,
                                            ),
                                            dest_ty,
                                            &arg,
                                        ) {
                                            Some((op, res)) => (Some(op), res),
                                            None => (None, arg),
                                        },
                                    },
                                }
                            }
                        },
                    );
                }
                // Rust's `!` is bitwise complement on integers (`invert`)
                // but LOGICAL negation on `bool`.  `BoolRepr` has no
                // logical invert — it inherits `IntegerRepr`'s bitwise
                // `~` — so `!bool` lowered to `invert` is an op the rtyper
                // rejects.  A value use of `!bool` is `eq(b, False)`.
                // A branch use is `flowcontext.py FlowContext.not_` /
                // `guessbool`: `set_branch` peels that eq and swaps the
                // exits, so no negation op feeds the switch. Integer `!`
                // stays on the `invert` path.
                let operand_is_bool =
                    matches!(self.operand_value_kind(&operand), Some(ValueType::Bool));
                let op_label = unary_op_label(&op_json)?;
                let arg = self.resolve_operand(mir_bb, operand)?;
                if op_label == "invert" && operand_is_bool {
                    let false_var = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    let bb_id = self.emit_bb(mir_bb);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(false_var.clone()),
                        kind: OpKind::ConstBool(false),
                    });
                    let res = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    return Ok((
                        Some(OpKind::BinOp {
                            op: "eq".to_string(),
                            lhs: arg,
                            rhs: false_var,
                            result_ty: ValueType::Int,
                        }),
                        res,
                    ));
                }
                let res = self
                    .graph
                    .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                // Preserve f64 and 128-bit arithmetic destinations exactly.
                // The latter match RPython's LONG_TYPE/ULONG_TYPE carrier
                // through annotation/rtyping even though the JIT codewriter
                // deliberately has no 128-bit register kind.
                let result_ty = match self.value_type_of(dest_ty) {
                    ValueType::Float => ValueType::Float,
                    ValueType::Unsigned => ValueType::Unsigned,
                    ValueType::Int128 => ValueType::Int128,
                    ValueType::UInt128 => ValueType::UInt128,
                    _ => ValueType::Int,
                };
                Ok((
                    Some(OpKind::UnaryOp {
                        op: op_label,
                        operand: arg,
                        result_ty,
                    }),
                    res,
                ))
            }
            // `Ref { place, ... }` — references in MIR are pointer-typed
            // aliases of the referent. The JIT does not model lifetimes,
            // and downstream consumers (codewriter, regalloc) operate on
            // the value flowing through the reference, not the reference
            // itself. Aliasing the dest local to the referent Variable
            // keeps the IR small, treating `&x` as a same-Variable copy.
            Rvalue::Ref { place, kind, .. } => {
                if let Some(v) = self.whole_entry_interior_alias_var(dest_local, &place) {
                    return Ok((None, v));
                }
                // `&*word` of a `SomeInteriorPtr` is that word
                // (`InteriorPtrRepr.rtype_getattr` returns `hop.inputarg`).
                if let Some(v) = self.interior_word_reborrow(&place) {
                    return Ok((None, v));
                }
                if let Some(v) = self.emit_void_interior_field_borrow(mir_bb, &place) {
                    return Ok((None, v));
                }
                if let Some(cell) = self.cell_local_of_address_place(&place) {
                    // A shared `&bool` is the Bool scalar (`tyref_cell_pointer_lltype`
                    // answers None), so the borrow reads the cell: `p[0]` of the
                    // `rffi.CArrayPtr` (`rptr.py` `PtrRepr.rtype_getitem`).
                    if !borrow_kind_is_exclusive(&kind)
                        && tyref_cell_pointer_lltype(dest_ty, self.llbc).is_none()
                    {
                        return Ok((None, self.emit_cell_load(mir_bb, cell)?));
                    }
                    let v = self.defined_local(mir_bb, cell)?;
                    let v = self.emit_cell_pointer_cast(mir_bb, dest_ty, v);
                    return Ok((None, v));
                }
                // `&mut *p` of a cell parameter is that cell. The reborrow
                // does not load `value`.
                if borrow_kind_is_exclusive(&kind)
                    && let Some(cell) = self.reborrow_cell_param(&place)
                {
                    let v = self
                        .local_var
                        .get(cell)
                        .and_then(Clone::clone)
                        .ok_or_else(|| {
                            LowerError::Unsupported(format!(
                                "bb{mir_bb}: reborrow of GC reference cell {cell} before its definition"
                            ))
                        })?
                        .one()?;
                    return Ok((None, v));
                }
                // `&mut *(*env).flag` of a cell-address field is that
                // field value. The reborrow does not load.
                if borrow_kind_is_exclusive(&kind)
                    && let Some(inner) = self.exclusive_reborrow_cell_address_inner(&place)?
                {
                    let v = self.resolve_place(mir_bb, inner)?;
                    return Ok((None, v));
                }
                // `&mut *p` of a call-returned `&mut` leaf word is `p`: an
                // exclusive reborrow keeps the pointer, and only a read of
                // `*p` loads through it. A ScalarAddress dest already
                // inherited that pointer in `apply_scalar_address_rvalue`.
                // This arm is the GC-word / tuple-field case
                // (`call_result_through_ptr_word`). A shared `&*p` of a
                // GC word is the field word itself, so it falls through
                // to the load.
                if borrow_kind_is_exclusive(&kind)
                    && let PlaceKind::Projection(inner, ProjectionElem::Atom(name)) = &place.kind
                    && name == "Deref"
                    && self
                        .call_result_through_ptr_word(inner, &place.ty)
                        .is_some()
                {
                    let v = self.resolve_place(mir_bb, clone_place(inner))?;
                    return Ok((None, v));
                }
                // `&mut *p` of a raw address is `p` (`cast_ptr_to_adr`).
                // Decision is `p`'s current binding: a live ScalarAddress
                // / raw primitive pointer copies the address; a later
                // `*q` is `rewrite_op_raw_load`. A recorded slot alias
                // (`atomic_ref_place`) is not an address.
                if borrow_kind_is_exclusive(&kind)
                    && let Some(inner) = self.current_raw_address_reborrow_inner(&place)?
                {
                    let v = self.scalar_address_word_of_place(mir_bb, &inner)?;
                    return Ok((None, v));
                }
                // `&*p` of a ScalarAddress is the pointee
                // (`InteriorPtrRepr.rtype_getattr`). Kind is the one on
                // `p`: Interior is `LoadThroughPtr`, Raw is
                // `rewrite_op_raw_load`.
                if !borrow_kind_is_exclusive(&kind)
                    && let Some(inner) = self.current_raw_address_reborrow_inner(&place)?
                    && let PlaceKind::Local(local) = inner.kind
                    && let Some(v) = self.scalar_address_value_at_use(mir_bb, local as usize)?
                {
                    return Ok((None, v));
                }
                // `&mut *p` of a bool / GCREF cell pointer is that address:
                // such a dest is `CArrayPtr(T)` whatever construction
                // classified. Resolving the deref would `RawLoad` the pointee.
                if tyref_cell_pointer_lltype(dest_ty, self.llbc).is_some()
                    && let Some(inner) = self.raw_primitive_reborrow_inner(&place)?
                {
                    let v = self.resolve_place(mir_bb, inner)?;
                    return Ok((None, v));
                }
                if let Some(v) = self.try_reborrow_interior_elem(&place)? {
                    return Ok((None, v));
                }
                // `&*_tmp` after `_tmp = &(*elem).field` (`LiveIter::entry_at`
                // `_11 = &e.key; _10 = &*_11`). The field use is the
                // consumer; emitting only at `_tmp` leaves getinteriorfield
                // unread (`InteriorPtrRepr.rtype_getattr`).
                if let Some(v) = self.try_emit_interior_field_use_of_ref_local(
                    mir_bb,
                    &place,
                    borrow_kind_is_exclusive(&kind),
                )? {
                    return Ok((None, v));
                }
                if !borrow_kind_is_exclusive(&kind)
                    && let Some(v) = self.try_emit_interior_field_read_from_place(mir_bb, &place)?
                {
                    return Ok((None, v));
                }
                if let Some(v) = self.try_emit_interior_ptr_expose(mir_bb, &place)? {
                    return Ok((None, v));
                }
                // A shared or exclusive borrow of an inlined struct field of
                // a `GcArray` ITEM is the interior word
                // (`InteriorPtrRepr.rtype_getattr` returns
                // `hop.inputarg(self, 0)`, `lltype.py` `_interior_ptr._expose`).
                // `ll_dict_lookup` reads the key as a value (`rordereddict.py`);
                // that copy is the value use and each escape, not this borrow.
                // A word with no Field offset (unknown ARRAY) still copies
                // the leaves here. A recorded `ptr::add` still declines
                // ([`Self::place_is_interior_struct_field`]):
                // `getinteriorfield`, not `int_add` of the Interior object.
                let shared_struct = borrow_kind_is_shared(&kind)
                    && self.place_is_gcarray_item_inlined_struct(&place);
                if !self.place_is_interior_struct_field(&place)
                    && let Some(address) = self.lower_inline_substruct_address(mir_bb, &place)?
                {
                    if !shared_struct || interior_annotation_has_field(&address) {
                        return Ok((None, address));
                    }
                }
                // Field-only `InteriorPtrRepr`: `PtrRepr.rtype_getattr` of an
                // interior result returns the parent (`hop.inputarg(self, 0)`).
                // Offsets live on the Repr; getfield is at each use
                // (`InteriorPtrRepr.rtype_getattr`). Bind the owner when
                // the dest was stamped from this rvalue
                // (`is_field_interior_local`); otherwise keep the field value.
                if dest_local.is_some_and(|local| self.is_field_interior_local(local))
                    && let Some((inner, _)) = self.scalar_gc_field_interior_parts(&place)?
                {
                    let owner = self.resolve_place(mir_bb, clone_place(inner))?;
                    return Ok((None, owner));
                }
                // A `StringBuilder` is a GC reference (`STRINGBUILDERPTR`):
                // `&mut self._s` is the `getfield` of that reference, not the
                // address of an inline substructure. A transparent scalar
                // (`CodeFlags`) borrow is the word, not an address.
                let address = if shared_struct {
                    BorrowAddress::None
                } else {
                    self.place_borrow_takes_address(&place, dest_ty)
                };
                let address = if !tyref_is_string_builder(&place.ty, self.llbc) {
                    address
                } else {
                    BorrowAddress::None
                };
                // A Deref reborrow of an existing `&[u8]` keeps the identity.
                // Not a by-value copy: the borrow aliases the field
                // (`PtrRepr.rtype_getattr` `getsubstruct`). The shared
                // inlined-struct case above is the exception: it is the
                // leaf copy, and `taken_by_address` stays unset.
                let string_item = !borrow_kind_is_exclusive(&kind)
                    && tyref_is_rust_heap_string(&place.ty, self.llbc)
                    && matches!(&place.kind,
                        PlaceKind::Projection(_, ProjectionElem::Tagged(index))
                            if index.get("Index").is_some());
                let v = self.resolve_borrowed_place(
                    mir_bb,
                    place,
                    address,
                    borrow_kind_is_exclusive(&kind),
                    shared_struct,
                )?;
                if string_item {
                    // `binaryop.py` `pairtype(SomeList, SomeInteger).getitem`
                    // yields the string item. The host array projection is
                    // its header address; convert at the shared item borrow,
                    // as `bind_str_view_of_receiver` does for `as_ref`.
                    let value = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::GcRef);
                    stamp_as_rstr_str(&value);
                    let bb = self.emit_bb(mir_bb);
                    self.graph
                        .block_mut(bb)
                        .operations
                        .push(str_render_op(&v, value.clone()));
                    return Ok((None, value));
                }
                // Remaining-pointer `&mut owner.gc_field` keeps the
                // `taken_by_address` FieldRead (`InteriorPtrRepr`
                // `numitemoffsets==0`). The leftover Variable is that
                // field; Deref store is setfield of the owner
                // (`rptr.py` `InteriorPtrRepr.rtype_setattr`).
                Ok((None, v))
            }
            // `RawPtr { place, ... }` — `&raw const x` / `&raw mut x`.
            // Same aliasing model as `Ref`: the JIT treats raw pointers
            // and references identically at the IR level (lifetime
            // tracking lives outside the JIT).
            // `&raw const *p` is the address `p`. Resolving the deref
            // would `RawLoad` the pointee (`rewrite_op_raw_load`).
            Rvalue::RawPtr { place, kind, .. } => {
                if let Some(v) = self.whole_entry_interior_alias_var(dest_local, &place) {
                    return Ok((None, v));
                }
                if let Some(v) = self.interior_word_reborrow(&place) {
                    return Ok((None, v));
                }
                if let Some(v) = self.emit_void_interior_field_borrow(mir_bb, &place) {
                    return Ok((None, v));
                }
                if let Some(cell) = self.cell_local_of_address_place(&place) {
                    let v = self.defined_local(mir_bb, cell)?;
                    let v = self.emit_cell_pointer_cast(mir_bb, dest_ty, v);
                    return Ok((None, v));
                }
                // `rffi.CArrayPtr(GCREF)` names real storage; a bare GCREF local
                // has none the GC traces (`shadowstack.py` `push_roots` roots live
                // references instead), so its raw address is not lowered.
                // `tyref_is_gcref_spelling` is `Ptr(GCREFOpaque)`;
                // `tyref_decl_names_gcref` is the `GcRef` newtype.
                if matches!(&place.kind, PlaceKind::Local(_))
                    && (tyref_is_gcref_spelling(&place.ty, self.llbc)
                        || tyref_decl_names_gcref(&place.ty, self.llbc))
                    && tyref_cell_pointer_lltype(dest_ty, self.llbc)
                        == Some(crate::translator::rtyper::lltypesystem::rffi::CArrayPtr(
                            crate::translator::rtyper::lltypesystem::lltype::GCREF.clone(),
                        ))
                {
                    return Err(LowerError::Unsupported(format!(
                        "bb{mir_bb}: raw address of a bare GCREF local has no traced cell storage"
                    )));
                }
                // `&raw const/mut *p` is the address `p` by type
                // (`cast_ptr_to_adr`), including a multiply assigned dest.
                // `*q` is `rewrite_op_raw_load` from that pointer.
                if let Some(inner) = self.raw_primitive_reborrow_inner(&place)? {
                    let v = self.scalar_address_word_of_place(mir_bb, &inner)?;
                    return Ok((None, v));
                }
                if !self.place_is_interior_struct_field(&place)
                    && let Some(address) = self.lower_inline_substruct_address(mir_bb, &place)?
                {
                    return Ok((None, address));
                }
                // A GC scalar field RawPtr is field-only `InteriorPtrRepr`
                // (`apply_field_interior_rvalue`); this arm is raw memory
                // (`cast_ptr_to_adr` / `rewrite_op_getsubstruct`).
                // `ann_direct_fieldptr` is not a jitcode address.
                // Raw borrows of pointer and transparent scalar fields
                // are `lltype.direct_fieldptr`, a raw slot address.
                // In particular, &raw of an AtomicPtr
                // field must not pass its current (possibly null) payload
                // to a residual expecting a pointer to that atomic cell.
                let address = if Self::place_ref_is_address_of(&place)
                    && (tyref_is_raw_pointer(&place.ty, self.llbc)
                        || tyref_transparent_inner_value_type(
                            &place.ty,
                            self.llbc,
                            self.tombstoned_leaves,
                            self.gc_struct_ids,
                            &self.raw_alloc_flavor_structs,
                            self.struct_fields,
                        )
                        .or_else(|| {
                            super::lltype::tyref_atomic_inner_value_type(
                                &place.ty,
                                self.llbc,
                                self.gc_struct_ids,
                                &self.raw_alloc_flavor_structs,
                            )
                        })
                        .is_some())
                {
                    BorrowAddress::RawEnumField
                } else {
                    self.place_borrow_takes_address(&place, dest_ty)
                };
                // Same as `Rvalue::Ref`: the raw borrow aliases the field.
                let v = self.resolve_borrowed_place(
                    mir_bb,
                    place,
                    address,
                    borrow_kind_is_exclusive(&kind),
                    false,
                )?;
                Ok((None, v))
            }
            // `Repeat(elem, elem_ty, count)` — `[v; N]` literal. A small
            // literal scalar `[T; N]` is `rffi.CFixedArray` initialisation
            // (`CConfig.in6_addr.s6_addr`, `rsocket.py` `INET6Address`):
            // the same empty-arg `Array<T;N>` ctor plus `__pos_i`
            // FieldWrites as `Rvalue::Aggregate` of an Array with N
            // copies of the fill. Collapsing dest to the fill, or
            // emitting the ctor with no slot stores, drops the fill
            // (`[7u8; 4]` would match `[0u8; 4]`) and unions `Unsigned`
            // with the `Array<u8;16>` a by-value `sockaddr_in6_get_addr`
            // returns. Object `[T; N]` (`[None] * BLOCKLEN`) stays
            // `__array_repeat` (`rlist.py` `ll_alloc_and_set`).
            //
            // A large or non-literal count is `rlist.py` `ll_alloc_and_set`
            // (`__array_repeat(fill, count)`): that helper fills a
            // resizable list, it does not unroll N setattr's here. The
            // result is the array / list object (`ValueType::Ref`).
            // The dest's `Array<T;N>` is the ARRAY identity
            // `fixed_repeat_identity` reads; `Ref(None)` leaves the rewrite to
            // `LinkClasses` matching a later index of the same SSA, which
            // address-of (`&mut mapping`) splits.
            Rvalue::Repeat {
                operand: elem,
                count,
                ..
            } => {
                if let Some(n) = shaped_repeat_unroll_len(dest_ty, self.llbc) {
                    let fill = self.resolve_operand(mir_bb, elem)?;
                    let n = n as usize;
                    let kind = serde_json::json!({"Array": serde_json::Value::Null});
                    let shape = self
                        .aggregate_shape(&kind, dest_ty, n)
                        .map_err(|msg| LowerError::Unsupported(format!("bb{mir_bb}: {msg}")))?;
                    let AggregateShape::Ctor(ctor) = shape else {
                        return Err(LowerError::Unsupported(format!(
                            "bb{mir_bb}: shaped Repeat of [T; {n}] did not build an Array ctor"
                        )));
                    };
                    let bb_id = self.emit_bb(mir_bb);
                    let res = emit_aggregate_ctor(&mut self.graph, bb_id, &ctor, &vec![fill; n])?;
                    return Ok((None, res));
                }
                let arg = self.resolve_operand(mir_bb, elem)?;
                let res = self
                    .graph
                    .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                let args = match self.emit_constant(mir_bb, &count) {
                    Ok(count) => vec![arg, count],
                    Err(_) => vec![arg],
                };
                Ok((
                    Some(OpKind::Call {
                        target: CallTarget::FunctionPath {
                            segments: vec!["__array_repeat".to_string()],
                            resolved_path: None,
                            fun_decl_id: None,
                            generic_rust_args: Vec::new(),
                            specialization: crate::parse::GraphSpecialization::Regular,
                            is_closure_body: false,
                        },
                        args: crate::model::call_args(args),
                        result_ty: repeat_array_result_ty(dest_ty, self.llbc),
                    }),
                    res,
                ))
            }
            // `ShallowInitBox(elem, ty)` — `Box::new` half-construction
            // marker. The MIR emits this followed by an `Assign(*box,
            // value)` that fills the box contents. Modeled as a
            // synthetic 1-arg constructor call carrying the element.
            Rvalue::ShallowInitBox(elem, _ty) => {
                let arg = self.resolve_operand(mir_bb, elem)?;
                let res = self
                    .graph
                    .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                Ok((
                    Some(OpKind::Call {
                        target: CallTarget::synthetic_transparent_ctor("Box"),
                        args: crate::model::call_args(vec![arg]),
                        result_ty: ValueType::Int,
                    }),
                    res,
                ))
            }
            // `Cast(kind, operand, target_ty)` — numeric/pointer
            // coercion. The JIT does not track narrow integer widths,
            // so reuse the alias path: the cast result Variable is the
            // same as the operand Variable. `as` casts that do not
            // change the JIT-visible kind collapse this way.
            Rvalue::Cast(kind, operand, ty) => {
                // `lltype.py` `cast_int_to_ptr` returns `nullptr(PTRTYPE.TO)`
                // for 0; a GC destination is the same null a niche None
                // lowers to. Before `resolve_operand` materializes the
                // integer, and before the int-source arms fall through.
                if let Some(nullc) =
                    self.try_emit_const_zero_as_gc_null(mir_bb, &operand, dest_ty)?
                {
                    return Ok((None, nullc));
                }
                if self.operand_is_whole_field_interior(&operand) {
                    return Err(self.refuse_direct_fieldptr_address(mir_bb));
                }
                // Classify the source BEFORE `resolve_operand` consumes
                // `operand` (mirrors the `UnaryOp::Cast` twin above). A
                // Ref source may narrow or erase; a raw scalar pointer
                // (`*mut u8`, `rffi.CCHARP`) is Int and still narrows
                // (`lltype.cast_adr_to_ptr`).
                let src_kind = self.operand_value_kind(&operand);
                let src_root = self.operand_class_root(&operand);
                let src_raw_addr = operand_is_declared_raw(
                    &operand,
                    self.llbc,
                    self.gc_struct_ids,
                    &self.raw_alloc_flavor_structs,
                );
                let src_raw_scalar = operand_tyref(&operand)
                    .is_some_and(|src| raw_scalar_address_value_type(src, self.llbc).is_some());
                let src_int = operand_tyref(&operand).and_then(|src| self.literal_int_width(src));
                let dst_int = self.literal_int_width(&ty);
                let src_ty = operand_tyref(&operand).cloned();
                let src_is_pointer_from_ty = operand_tyref(&operand).map(|src_ty| {
                    tyref_node(src_ty, self.llbc)
                        .is_some_and(|node| one_level_pointer_pointee(node, self.llbc).is_some())
                });
                let src_ty_owned = operand_tyref(&operand).cloned();
                // Classify before `resolve_operand` consumes `operand`
                // (same expression as the `UnaryOp::Cast` twin).
                let src_is_prebuilt_once_value = match &operand {
                    Operand::Copy(p) | Operand::Move(p) => self
                        .prebuilt_once_value_locals
                        .iter()
                        .any(|&local| place_references_local(p, local)),
                    Operand::Const(_) => false,
                };
                let unsize_const_byte_str =
                    cast_kind_is_unsize(&kind) && self.operand_is_string_byte_view(&operand);

                let v = self.resolve_operand(mir_bb, operand)?;
                let src_is_pointer = self.pointer_word_vars.contains(&v)
                    || src_is_pointer_from_ty
                        .unwrap_or_else(|| self.cast_src_is_pointer(None, src_kind.as_ref(), &v));
                if let Some((op, res)) = self.address_to_classed_ptr(&ty, &v, src_ty_owned.as_ref())
                {
                    return Ok((Some(op), res));
                }
                // Prebuilt OnceLock payload → classed dest: same lane as
                // `UnaryOp::Cast` (`src_is_prebuilt_once_value`).
                if src_is_prebuilt_once_value
                    && matches!(self.value_type_of(&ty), ValueType::Ref(_))
                {
                    match self.ptr_cast_marker(
                        Some(&ValueType::Ref(None)),
                        None,
                        &ty,
                        &v,
                        self.cast_src_is_pointer(None, Some(&ValueType::Ref(None)), &v),
                        None,
                    ) {
                        Some((op, res)) => return Ok((Some(op), res)),
                        None => return Ok((None, v)),
                    }
                }
                if cast_kind_is_unsize(&kind)
                    && let Some((op, res)) = self.object_array_unsize_newlist(dest_ty, &v)
                {
                    return Ok((Some(op), res));
                }
                // `get().0 as *mut T` of an erased `OwnerRootGuard` is the
                // loaded GCREF word (`owner_root_guard.rs`). Charon emits
                // this as `Rvalue::Cast`, not `UnaryOp::Cast`. Recast onto
                // the registered dest (`rgc.cast_gcref_to_instance` /
                // `cast_base_ptr_to_instance`).
                let dest_is_ref = matches!(
                    tyref_to_value_type_with(
                        &ty,
                        self.llbc,
                        self.tombstoned_leaves,
                        self.gc_struct_ids,
                        &self.raw_alloc_flavor_structs,
                        self.struct_fields,
                    ),
                    ValueType::Ref(_)
                );
                if dest_is_ref && let Some(word) = self.guard_root_word(&v) {
                    let bb_id = self.emit_bb(mir_bb);
                    let recast = self.recast_gcref_word_to_registered_dest(bb_id, dest_ty, word);
                    return Ok((None, recast));
                }
                // Twin of the UnaryOp Unsize alias: dest `&[u8]` is Int.
                if unsize_const_byte_str {
                    return Ok((None, v));
                }
                if cast_kind_is_unsize(&kind) {
                    // Dest aliases this data word (`same_as`); keep the
                    // constant vtable's TraitImpl id for Path B.
                    self.record_unsize_vtable_impl(&kind, &v);
                }
                // A same-bank ptr→ptr cast keeps the i64 pointer carrier in
                // place, so it would alias — but the pointee type it
                // reinterprets to is load-bearing for the annotator, in both
                // directions ([`Lowering::ptr_cast_marker`]). `lltype.cast_pointer`
                // (`lltype.py`) is pointer-to-pointer. UnaryOp Cast already
                // calls `ptr_cast_marker` without a Charon kind gate;
                // `ptr_cast_marker` requires a Ref source for a class
                // narrow and for dest-Str restore, so an int-to-ptr Scalar
                // still falls through. A `Str` source of an rstr dest
                // aliases. A flavor-raw
                // dest, a dest rstr `STR` (`*mut Utf8Str` /
                // `shadow_stack_get as *mut Utf8Str`), and a dest GCREF
                // (`rgc.cast_instance_to_gcref`) must reach the marker even
                // when Charon spells the kind as something other than
                // `RawPtr` (`*const () as *const CodeObject`).
                let dest_flavor_raw = flavor_raw_pointer_class_root(
                    &ty,
                    self.llbc,
                    self.tombstoned_leaves,
                    &self.raw_alloc_flavor_structs,
                )
                .is_some();
                // Same `rlist.py ll_items` normalization as the UnaryOp cast.
                if graph_is_items_block_base_accessor(&self.graph.name)
                    && tyref_is_raw_u8_ptr(&ty, self.llbc)
                {
                    return Ok((None, v));
                }

                // Dest `*u8` / `*mut c_void` / `*mut *mut c_void` from an
                // int is 2-arg `cast_int_to_ptr` (`rffi.py` `CCHARP` /
                // `VOIDP` / `VOIDPP`). Shared with the UnaryOp Cast arm.
                if matches!(src_kind, Some(ValueType::Int | ValueType::Unsigned))
                    && let Some(raw) = self.try_emit_int_to_c_ptr(mir_bb, &ty, v.clone())
                {
                    return Ok((None, raw));
                }
                // Raw overlay dest (`*mut ffi_cif`): 2-arg
                // `cast_int_to_ptr(PTRTYPE, addr)` (`lltype.py`
                // `ann_cast_int_to_ptr`). UnaryOp already calls this;
                // an int source must not alias (`SomeInteger`) or take
                // the 1-arg GCREF form (`SomeInstance`).
                let overlay_bb = self.emit_bb(mir_bb);
                if let Some(raw) = self.emit_dest_overlay_cast(
                    overlay_bb,
                    src_kind.as_ref(),
                    src_ty.as_ref(),
                    v.clone(),
                    &ty,
                ) {
                    return Ok((None, raw));
                }
                if tyref_is_raw_u8_ptr(&ty, self.llbc)
                    && matches!(src_kind, Some(ValueType::Ref(_)))
                    && !graph_is_items_block_base_accessor(&self.graph.name)
                {
                    return Ok((None, self.emit_gc_ref_as_ccharp(mir_bb, v)));
                }
                let dest_is_str = matches!(self.value_type_of(&ty), ValueType::Str)
                    || tyref_raw_ptr_pointee_is_string_value(&ty, self.llbc)
                    || self.dest_ty_is_rstr_str(&ty);
                let dest_is_gcref = tyref_is_gcref_spelling(&ty, self.llbc);
                if (cast_kind_is_raw_ptr(&kind) || dest_flavor_raw || dest_is_str || dest_is_gcref)
                    && let Some((op, res)) = self
                        .ptr_cast_marker(
                            src_kind.as_ref(),
                            src_root.as_deref(),
                            &ty,
                            &v,
                            src_is_pointer,
                            src_ty_owned.as_ref(),
                        )
                        .or_else(|| {
                            self.raw_owner_retype(src_kind.as_ref(), src_root.as_deref(), &ty, &v)
                        })
                {
                    return Ok((Some(op), res));
                }
                if let (Some(src), Some(dst)) = (src_int, dst_int)
                    && let Some(lowered) = self.materialize_int_cast(mir_bb, src, dst, v.clone())
                {
                    return Ok(lowered);
                }
                if let Some((op, res)) = self.raw_ptr_to_signed(mir_bb, src_raw_addr, &ty, &v) {
                    return Ok((Some(op), res));
                }
                if let Some((op, res)) = self.raw_ptr_to_unsigned(mir_bb, src_raw_addr, &ty, &v) {
                    return Ok((Some(op), res));
                }
                // `*mut Raw as *mut u8` / a GC pointer, and the reverse, cross
                // the int and ref banks. A scalar raw pointer (`*mut u8`,
                // `rffi.CCHARP`) is the same Address word (`history.py`
                // `getkind` of a raw `Ptr` is `'int'`). Aliasing would
                // reuse one variable in both argument lists.
                let dst_kind = self.value_type_of(&ty);
                // Int / CCHARP used as `&str` is `rffi.charp2str`, not
                // 1-arg `cast_int_to_ptr` (`Ptr(MAJIT_REF_OPAQUE)`). A pointer
                // to the STR object itself is `cast_int_to_ptr` below.
                if matches!(dst_kind, ValueType::Str)
                    && matches!(src_kind, Some(ValueType::Int | ValueType::Unsigned))
                    && !tyref_raw_ptr_pointee_is_string_value(&ty, self.llbc)
                {
                    return Ok((None, self.emit_int_word_as_rstr_str(mir_bb, v)));
                }
                let dest_raw_addr = ty_is_raw_address(
                    &ty,
                    self.llbc,
                    self.gc_struct_ids,
                    &self.raw_alloc_flavor_structs,
                );
                if matches!(src_kind, Some(ValueType::Int | ValueType::Unsigned))
                    && matches!(dst_kind, ValueType::Str)
                    && tyref_raw_ptr_pointee_is_string_value(&ty, self.llbc)
                {
                    let bb_id = self.emit_bb(mir_bb);
                    let dest_root = self.dest_rstr_str_layout_root(&ty);
                    let raw =
                        emit_cast_int_to_strptr(&mut self.graph, bb_id, v, dest_root.as_deref());
                    return Ok((None, raw));
                }
                // GC ref → Signed (`p as i64`) before the bank-crossing
                // `cast_call_segments` arm: `rbuiltin.py gen_cast` Ptr→Signed
                // is `cast_ptr_to_int`. `Str` / `StringBuilder` are the same
                // `'ref'` bank. Record `cast_ptr_to_int_src` so a later
                // `p as i64 as *mut T` folds (`rewrite_op_cast_opaque_ptr`).
                if gc_ptr_to_signed(src_kind.as_ref(), &dst_kind)
                    && self.dest_is_plain_signed_int(&ty)
                {
                    let bb_id = self.emit_bb(mir_bb);
                    let orig = v.clone();
                    let signed = push_cast_ptr_to_int(&mut self.graph, bb_id, v);
                    self.cast_ptr_to_int_src.insert(signed.clone(), orig);
                    return Ok((None, signed));
                }
                // `*mut Raw as *mut u8` / a GC pointer, and the reverse, cross
                // the int and ref banks. Aliasing would reuse one variable in
                // both argument lists.
                let dest_raw_scalar = raw_scalar_address_value_type(&ty, self.llbc).is_some();
                let src_is_raw_addr = src_raw_addr || src_raw_scalar;
                let dest_is_raw_addr = dest_raw_addr || dest_raw_scalar;
                let crosses_raw_ref = (src_is_raw_addr && matches!(dst_kind, ValueType::Ref(_)))
                    || (matches!(src_kind, Some(ValueType::Ref(_))) && dest_is_raw_addr);
                if crosses_raw_ref
                    && let Some(src) = src_kind.as_ref()
                    && let Some(segments) = cast_call_segments(src, &dst_kind)
                {
                    let converted = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    if matches!(src, ValueType::Ref(_)) {
                        self.cast_ptr_to_int_src
                            .insert(converted.clone(), v.clone());
                    }
                    let bank = OpKind::Call {
                        target: CallTarget::function_path(segments),
                        args: crate::model::call_args(vec![v]),
                        result_ty: dst_kind,
                    };
                    // `cast_ptr_to_int` is `SomeInteger`. A following field
                    // read needs `SomePtr` of the destination raw owner,
                    // still in the int bank.
                    if matches!(src, ValueType::Ref(_))
                        && let Some(dest_root) = raw_address_owner_root(
                            &ty,
                            self.llbc,
                            self.tombstoned_leaves,
                            self.gc_struct_ids,
                            &self.raw_alloc_flavor_structs,
                        )
                    {
                        self.graph.push_op_with_result_var(
                            self.emit_bb(mir_bb),
                            bank,
                            converted.clone(),
                        );
                        let res = self
                            .graph
                            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                        return Ok((
                            Some(crate::model::cast_instance_call_result(
                                dest_root,
                                converted,
                                ValueType::Int,
                            )),
                            res,
                        ));
                    }
                    // `cast_int_to_ptr` is an opaque ref. A following field
                    // read needs the destination owner's class. A scalar
                    // Address (`*mut u8` as `*mut PyFrame`) is the same
                    // `lltype.cast_adr_to_ptr` as a raw-struct pointer.
                    if src_is_raw_addr
                        && !matches!(src, ValueType::Ref(_))
                        && let Some(kind) =
                            self.instance_narrow_for_type(&ty, &converted, src_root.as_deref())
                    {
                        self.graph
                            .push_op_with_result_var(self.emit_bb(mir_bb), bank, converted);
                        let res = self
                            .graph
                            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                        return Ok((Some(kind), res));
                    }
                    return Ok((Some(bank), converted));
                }
                // Int → Ref: `lltype.cast_int_to_ptr`. UnaryOp Cast already
                // emits this (`cast_call_segments` / `rbuiltin.py`
                // `rtype_cast_int_to_ptr`). rustc `as GCREF` after integer
                // add is `Rvalue::Cast` (`PtrWithExposedProvenance`);
                // aliasing the Signed word onto the GCREF dest
                // (`Some((raw as usize + H) as GCREF)`) is the producer
                // of `real=Signed` on Option::branch `self`.
                if matches!(src_kind, Some(ValueType::Int | ValueType::Unsigned))
                    && matches!(dst_kind, ValueType::Ref(_))
                    && let Some(src) = src_kind.as_ref()
                    && let Some(segments) = cast_call_segments(src, &dst_kind)
                {
                    let recast = self.emit_int_to_declared_ptr(mir_bb, &ty, dst_kind, v, segments);
                    return Ok((None, recast));
                }
                Ok((None, v))
            }
            // `Len(place)` — slice / array length. Synthetic 1-arg
            // call; needs no descriptor for now.
            Rvalue::Len(place) => {
                // A pair slice's length is its second word, a raw-buffer
                // array's its type's length. A window's length is `FatLen`.
                if (tyref_is_u8_window(&place.ty, self.llbc)
                    || tyref_is_mut_u8_slice(&place.ty, self.llbc))
                    && let Some((_, len)) = self.pair_place_parts(mir_bb, &place)?
                {
                    return Ok((None, len));
                }
                if let Some(seq) = self.item_seq_of_place(&place) {
                    return Ok((None, self.item_seq_len(mir_bb, seq)?));
                }
                // A string-list or numeric-list items view is one word — the
                // `GcArray` header — so `__len` over it is `ll_fixed_length`
                // / `arraylen_gc`, the CAPACITY.  `ll_length` reads the
                // list's own `l.length` (`ll_length`), which the fold
                // recorded; answer with that, and keep the two apart
                // exactly as upstream does.
                if let Some(logical_len) = self.array_view_logical_len_for_place(&place) {
                    let bb_id = self.emit_bb(mir_bb);
                    return Ok((None, self.bind_array_view_len_in_block(bb_id, logical_len)));
                }
                let string_byte_view = self
                    .string_byte_view_locals
                    .iter()
                    .any(|local| place_references_local(&place, *local));
                let recv_ty = place.ty.clone();
                let base = self.resolve_place(mir_bb, place)?;
                if !string_byte_view {
                    let bb_id = self.emit_bb(mir_bb);
                    if let Some(len) = self.fat_len_of(bb_id, &base) {
                        return Ok((None, len));
                    }
                }
                let len_leaf = if string_byte_view
                    || self.var_is_str_family_len_receiver(&base, Some(&recv_ty))
                {
                    "__strlen"
                } else {
                    "__len"
                };
                let res = self
                    .graph
                    .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                Ok((
                    Some(OpKind::Call {
                        target: CallTarget::FunctionPath {
                            segments: vec![len_leaf.to_string()],
                            resolved_path: None,
                            fun_decl_id: None,
                            generic_rust_args: Vec::new(),
                            specialization: crate::parse::GraphSpecialization::Regular,
                            is_closure_body: false,
                        },
                        args: crate::model::call_args(vec![base]),
                        result_ty: ValueType::Int,
                    }),
                    res,
                ))
            }
            // `NullaryOp(op, ty)` — `SizeOf(T)`, `AlignOf(T)`, etc.
            // 0-arg synthetic Call carrying the op name.
            Rvalue::NullaryOp(op_json, _ty) => {
                let op_name = if let Some(s) = op_json.as_str() {
                    s.to_string()
                } else if let Some(obj) = op_json.as_object() {
                    obj.keys()
                        .next()
                        .cloned()
                        .unwrap_or_else(|| "nullary".into())
                } else {
                    "nullary".into()
                };
                let res = self
                    .graph
                    .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                Ok((
                    Some(OpKind::Call {
                        target: CallTarget::function_path([format!("__nullary_{op_name}")]),
                        args: crate::model::call_args(vec![]),
                        result_ty: ValueType::Int,
                    }),
                    res,
                ))
            }
            // `Aggregate(kind, operands)` — tuple / struct / enum-variant
            // / array construction. A unique, unescaped named struct is
            // `malloc(GcStruct)` plus one `setfield` per member; the
            // constructor call is a temporary marker so boxing fusion and
            // dead-aggregate sweep still see the construct-on-stack
            // spelling, then [`scalar_replace_named_struct_aggregates`]
            // replaces it with per-field SSA and a `New` per by-value
            // escape. Transparent newtype wrappers stay a no-op alias of
            // their inner operand. Enum variants, tuples, and arrays keep
            // `CallTarget::SyntheticTransparentCtor` for the later rewrites
            // that still match that shape.
            Rvalue::Aggregate(kind, operands) => {
                if aggregate_kind_is_tuple(&kind) {
                    let args_tuples = fn_family_args_tuple_operands(self.body, self.llbc);
                    let is_fn_family_args = dest_local
                        .and_then(|local| args_tuples.get(local))
                        .is_some_and(Option::is_some);
                    if !is_fn_family_args {
                        for (index, operand) in operands.iter().enumerate() {
                            if let Some((local, borrowed)) =
                                self.data_tuple_borrowed_error_payload(operand)
                            {
                                return Err(LowerError::Unsupported(format!(
                                    "bb{mir_bb}: data tuple field {index} stores GC mutable-borrow local {local} as the payload word from {:?}; place_borrow_takes_address returned BorrowAddress::None",
                                    borrowed.kind
                                )));
                            }
                        }
                    }
                }
                if frame_box::erased_tyref_lowering(dest_ty, self.llbc).is_some() {
                    let chosen =
                        frame_box::construction_operand(dest_ty, self.llbc, &operands, self.body)
                            .map_err(|err| match err {
                            LowerError::Unsupported(msg) => {
                                LowerError::Unsupported(format!("bb{mir_bb}: {msg}"))
                            }
                            other => other,
                        })?;
                    let index = chosen.index();
                    if index >= operands.len() {
                        return Err(LowerError::Unsupported(format!(
                            "bb{mir_bb}: FrameBox construction operand {index} is past the aggregate"
                        )));
                    }
                    let operand = operands
                        .into_iter()
                        .nth(index)
                        .expect("index checked against operands.len()");
                    let value = self.resolve_operand(mir_bb, operand)?;
                    return match chosen {
                        frame_box::ConstructionOperand::Ptr { .. } => {
                            Ok(self.retag_error_carrier(dest_ty, value))
                        }
                        frame_box::ConstructionOperand::OwnerRoot { .. } => {
                            // `lltype.cast_opaque_ptr`; `frame_ptr` spells
                            // `g.get().0 as *mut PyFrame`. Recast the erased
                            // OwnerRootGuard word to the PyFrame instance here,
                            // never at call sites, and never by painting
                            // OwnerRootGuard as Instance(PyFrame).
                            let res = self
                                .graph
                                .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                            Ok((
                                Some(crate::model::cast_instance_call(
                                    frame_anchor::FRAME_CLASS_ROOT,
                                    value,
                                )),
                                res,
                            ))
                        }
                    };
                }
                let shape = self.aggregate_shape(&kind, dest_ty, operands.len())?;
                match shape {
                    AggregateShape::Discriminant(tag) => {
                        let res = self
                            .graph
                            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                        Ok((Some(OpKind::ConstInt(tag)), res))
                    }
                    AggregateShape::UnsignedZero => {
                        let res = self
                            .graph
                            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                        Ok((Some(OpKind::ConstUInt(0)), res))
                    }
                    // `Constant(None, Void)`, defined as `emit_unit` defines it.
                    AggregateShape::Void => {
                        let res = self
                            .graph
                            .alloc_value_var_with_type(crate::model::ConcreteType::Void);
                        Ok((Some(OpKind::ConstNone), res))
                    }
                    AggregateShape::NicheNull => {
                        let nullc = self.push_niche_null_ptr(mir_bb, dest_ty, dest_local)?;
                        Ok((None, nullc))
                    }
                    AggregateShape::Operand { index, transparent } => {
                        let operand = operands
                            .into_iter()
                            .nth(index)
                            .expect("aggregate_shape checked the operand index");
                        let op_ty = operand_tyref(&operand).map(clone_tyref);
                        let mut value = self.resolve_operand(mir_bb, operand)?;
                        // Niche `Option<&K>` of a classed instance is that
                        // instance (`option_payload_instance_class_root`,
                        // `null_instance`). `InteriorPtrRepr.rtype_getattr`
                        // of a non-container field is `getinteriorfield`;
                        // the interior word stays only for a `ContainerType`
                        // (`_interior_ptr._expose`). Binding that word as the
                        // Some-arm unions `SomeInstance` with `SomeInteriorPtr`
                        // (`llannotation.py` `SomeInteriorPtr`,
                        // `annotator/model.py` `unionof`). The by-value read
                        // is `materialize_shared_interior_borrow`. An int-bank
                        // niche (`option_niche_is_int_bank`) stays the
                        // pointer word.
                        let niche_instance = self.tyref_is_niche_option_ptr(dest_ty)
                            && self.option_payload_instance_class_root(dest_ty).is_some();
                        if niche_instance
                            && let Some(ty) = op_ty.as_ref()
                            && let Some(copied) =
                                self.materialize_shared_interior_borrow(mir_bb, &value, ty)?
                        {
                            value = copied;
                        }
                        // `GcRef(p as usize)`: the operand is the address integer
                        // from `cast_ptr_to_int` + `r_uint`, but the list item
                        // kind is the `GcRef::NULL` `ConstRefNull`
                        // (`Ptr(GCREF)`). Keep that pointer word.
                        // `llmemory.cast_ptr_to_adr` / `cast_opaque_ptr(..., GCREF)`
                        // is the same retype; `__cast_instance_intrinsic("GCREF")`
                        // annotates `SomePtr(GCREF)`.
                        // Erasure of FrameBox is handled before this arm
                        // (`construction_operand`): Ptr is already
                        // `*mut PyFrame`, OwnerRoot recasts the guard word
                        // to `Instance(PyFrame)` at construction. Recasting
                        // either onto GCREF would union `Instance(PyFrame)`
                        // with `Ptr(GCREF)`.
                        if transparent
                            && frame_box::erased_tyref_lowering(dest_ty, self.llbc).is_none()
                            && let Some(orig) = self.address_cast_pointer(&value)
                        {
                            let res = self
                                .graph
                                .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                            self.pointer_word_vars.insert(res.clone());
                            return Ok((
                                Some(crate::model::cast_instance_call("GCREF", orig)),
                                res,
                            ));
                        }
                        // `Some` of a GC `Option<&mut T>` is the MutRef
                        // cell (`option_niche_payload_class_root`). A
                        // remaining-pointer leftover is the parent
                        // (`rptr.py` `InteriorPtrRepr.__init__`); do not
                        // recast onto `llmemory.GCREF`.
                        if let Some(root) = tyref_option_gc_mut_ref_cell_root(
                            dest_ty,
                            self.llbc,
                            self.tombstoned_leaves,
                            self.gc_struct_ids,
                            &self.raw_alloc_flavor_structs,
                            self.struct_fields,
                        ) {
                            return Ok((None, self.cast_ref_word(mir_bb, value, &root)));
                        }
                        // Overlay word: the Vec header address as int, so
                        // None (`UnsignedZero`) and Some share the int bank.
                        if tyref_option_of_rust_vec_item_kind(dest_ty, self.llbc).is_some() {
                            let bb_id = self.emit_bb(mir_bb);
                            let stored =
                                option_rust_vec_store_operand(&mut self.graph, bb_id, &value);
                            return Ok((None, stored));
                        }
                        Ok(self.retag_error_carrier(dest_ty, value))
                    }
                    AggregateShape::Ctor(mut ctor) => {
                        // A pair-slice dest field stores `{ptr, len}`; a
                        // `&&[T]` dest is one word (`rclass.py`
                        // `InstanceRepr.getfield` / `setfield`). Owner →
                        // window is only for a window field
                        // (`FmtArg::Bytes.__pos_0: &[u8]`). A `(&String,)`
                        // format interpolant stays the rust-heap header.
                        let mut operand_is_cell_addr = Vec::with_capacity(operands.len());
                        for op in &operands {
                            if !self.operand_or_borrow_tuple_cell_fields(op).is_empty() {
                                return Err(LowerError::Unsupported(format!(
                                    "bb{mir_bb}: nesting a tuple with GC MutRef cell fields inside an aggregate is unsupported"
                                )));
                            }
                            operand_is_cell_addr.push(self.operand_is_cell_address_repr(op)?);
                        }
                        let dest_is_tuple = tyref_is_tuple(dest_ty, self.llbc);
                        let tuple_cell_fields = if dest_is_tuple {
                            self.aggregate_tuple_cell_fields(&operands)
                        } else {
                            TupleCellFields::Empty
                        };
                        let mut arg_vars: Vec<Variable> = Vec::with_capacity(operands.len());
                        let mut pair_lens: Vec<Option<Variable>> =
                            Vec::with_capacity(operands.len());
                        for (i, op) in operands.into_iter().enumerate() {
                            let field_is_window =
                                ctor.fields.get(i).is_some_and(|field| field.window);
                            // Destination field storage decides pair vs one
                            // word (`rclass.py` `InstanceRepr.getfield` /
                            // `setfield`). `&&[T]` is one pointer word
                            // (`symbolic.py` `get_size`); a body-local pair
                            // shadow does not change the dest.
                            let dest_is_pair_field = ctor
                                .fields
                                .get(i)
                                .is_some_and(|field| field.pair_slice || field.dyn_fat);
                            let src_is_nested_slice_ref = operand_tyref(&op).is_some_and(|ty| {
                                tyref_ref_to_pair_slice_item_kind(ty, self.llbc).is_some()
                            });
                            // A one-word `&mut [u8]` field is the list header
                            // (`rlist.py` `ll_items` / `ll_length` stay
                            // helper-local). Do not convert the operand to
                            // `{CCHARP, len}` first: that would store the
                            // data word in a list slot.
                            if !field_is_window
                                && let Some(local) = self.mut_u8_pair_operand_local(&op)
                            {
                                arg_vars.push(self.one_word_of_mut_u8_pair(mir_bb, local)?);
                                pair_lens.push(None);
                                continue;
                            }
                            if dest_is_pair_field
                                && let Some((ptr, len)) = self.pair_value_operand(mir_bb, &op)?
                            {
                                arg_vars.push(ptr);
                                pair_lens.push(Some(len));
                                continue;
                            }
                            if !dest_is_pair_field && src_is_nested_slice_ref {
                                if self.operand_is_pair_shadowed_nested_slice_ref(&op) {
                                    return Err(LowerError::Unsupported(format!(
                                        "bb{mir_bb}: &&[T] field store of a pair-shadowed &&[T] local"
                                    )));
                                }
                                arg_vars.push(self.resolve_operand(mir_bb, op)?);
                                pair_lens.push(None);
                                continue;
                            }
                            if let Some((ptr, len)) = self.pair_value_operand(mir_bb, &op)? {
                                arg_vars.push(ptr);
                                pair_lens.push(Some(len));
                                continue;
                            }
                            if let Some((ptr, len)) = self.window_operand(mir_bb, &op)? {
                                let operand_is_shared = operand_tyref(&op)
                                    .is_some_and(|ty| tyref_is_u8_window(ty, self.llbc));
                                if field_is_window || operand_is_shared {
                                    arg_vars.push(ptr);
                                    pair_lens.push(Some(len));
                                    continue;
                                }
                                if let Some(local) = self.mut_u8_pair_operand_local(&op) {
                                    arg_vars.push(self.one_word_of_mut_u8_pair(mir_bb, local)?);
                                    pair_lens.push(None);
                                    continue;
                                }
                                arg_vars.push(ptr);
                                pair_lens.push(None);
                                continue;
                            }
                            // A STR-view `&[u8]` stored into a window field
                            // (`FmtArg::Bytes.__pos_0`) or into a Result/enum
                            // payload whose operand is that slice (`Result<[u8],
                            // PyError>::Ok`) borrows `{chars, length}` here
                            // (`rffi.get_nonmovingbuffer`). The sibling window
                            // operand already writes CCHARP + len; leaving the
                            // STR header as `__pos_0` unions Integer ∪ List.
                            if self.operand_is_string_byte_view(&op)
                                && (field_is_window
                                    || operand_tyref(&op)
                                        .is_some_and(|ty| tyref_is_u8_window(ty, self.llbc)))
                            {
                                let src_ty = operand_tyref(&op).map(clone_tyref);
                                let var = self.resolve_operand(mir_bb, op)?;
                                let (ptr, len) =
                                    self.owner_to_window(mir_bb, var, src_ty.as_ref())?;
                                arg_vars.push(self.ensure_window_ccharp(mir_bb, ptr));
                                pair_lens.push(Some(len));
                                continue;
                            }
                            if self.operand_is_list_view(&op)
                                && (field_is_window
                                    || operand_tyref(&op)
                                        .is_some_and(|ty| tyref_is_u8_window(ty, self.llbc)))
                            {
                                let var = self.resolve_operand(mir_bb, op)?;
                                let (ptr, len) = self.emit_list_view_to_window(mir_bb, var)?;
                                arg_vars.push(self.ensure_window_ccharp(mir_bb, ptr));
                                pair_lens.push(Some(len));
                                continue;
                            }
                            if field_is_window
                                && operand_tyref(&op).is_some_and(|src_ty| {
                                    tyref_is_string_value(src_ty, self.llbc)
                                        || tyref_raw_ptr_pointee_is_string_value(src_ty, self.llbc)
                                        || tyref_is_u8_list(src_ty, self.llbc)
                                })
                            {
                                let src_ty = operand_tyref(&op).map(clone_tyref);
                                let var = self.resolve_operand(mir_bb, op)?;
                                let (ptr, len) =
                                    self.owner_to_window(mir_bb, var, src_ty.as_ref())?;
                                arg_vars.push(ptr);
                                pair_lens.push(Some(len));
                                continue;
                            }
                            // Declared window field (`project_struct_field_type`
                            // `&[u8]` → `dyn_fat_window_annotation`): store
                            // `{data, len}` even when `window_operand` did not
                            // classify the value. A whole-field CCHARP setattr
                            // unions `Ptr(Array)` onto the Tuple the field
                            // already carries (`ClassDef.generalize_attr`).
                            if field_is_window {
                                let src_ty = operand_tyref(&op).map(clone_tyref);
                                let var = self.resolve_operand(mir_bb, op)?;
                                let (ptr, len) =
                                    self.owner_to_window(mir_bb, var, src_ty.as_ref())?;
                                arg_vars.push(self.ensure_window_ccharp(mir_bb, ptr));
                                pair_lens.push(Some(len));
                                continue;
                            }
                            let op_ty = operand_tyref(&op).map(clone_tyref);
                            let mut var = self.resolve_operand(mir_bb, op)?;
                            // Field of an aggregate. Same `UnionError`
                            // adaptation as [`Self::emit_projection_write`].
                            if let Some(ty) = op_ty.as_ref()
                                && let Some(copied) =
                                    self.materialize_shared_interior_borrow(mir_bb, &var, ty)?
                            {
                                var = copied;
                            }
                            arg_vars.push(var);
                            pair_lens.push(None);
                        }
                        if pair_lens.iter().any(Option::is_some)
                            && aggregate_ctor_name(&kind) == "Array"
                        {
                            return Err(LowerError::Unsupported(format!(
                                "bb{mir_bb}: pair slice item of an array aggregate"
                            )));
                        }
                        for (i, arg) in arg_vars.iter_mut().enumerate() {
                            let Some(field) = ctor.fields.get(i) else {
                                continue;
                            };
                            if field.cell_address
                                && !operand_is_cell_addr.get(i).copied().unwrap_or(false)
                                && !self.variable_is_cell_ptr(arg)
                            {
                                return Err(LowerError::Unsupported(format!(
                                    "bb{mir_bb}: closure env field {} stores a raw cell address (`rdtoa.py` `strtod` `end_ptr`) but the operand is not the address of a cell local",
                                    field.name,
                                )));
                            }
                            // `InstanceRepr.rtype_setattr`: `hop.inputargs`
                            // converts the stored value to the field repr.
                            // A peeled shared-`&T` scalar whose operand is a
                            // cell address loads the cell (`rewrite_op_raw_load`).
                            if field.peeled_shared_primitive
                                && let Some(local) = self.cell_local_of_ptr(arg)
                            {
                                *arg = self.emit_cell_load(mir_bb, local)?;
                            }
                        }
                        let bb_id = self.emit_bb(mir_bb);
                        // A host `0` stored into a GCREF virtualizable field is
                        // `ConstPtr(NULL)`, not an int (`coerce_gcref_null_store`).
                        for (i, arg) in arg_vars.iter_mut().enumerate() {
                            let Some(field) = ctor.fields.get(i) else {
                                continue;
                            };
                            let coerced = self.coerce_gcref_null_store(
                                bb_id,
                                &ctor.result_owner,
                                &field.name,
                                Some(&field.ty),
                                LinkArg::Value(arg.clone()),
                            );
                            if let Some(value) = coerced.as_variable() {
                                *arg = value.clone();
                            }
                        }
                        // `ctor_ccharp_field_store` narrows through
                        // `AggregateField::narrow_root`. A configured
                        // error-carrier dest that is not a transparent
                        // handle still needs the inner class as that root
                        // so the FieldWrite store is not recast onto the
                        // declared payload class.
                        if let Some(inner) = self.error_carrier_inner_class_root(dest_ty) {
                            for field in ctor.fields.iter_mut() {
                                field.narrow_root = Some(inner.clone());
                            }
                        }
                        for (i, arg) in arg_vars.iter_mut().enumerate() {
                            let Some(field) = ctor.fields.get(i) else {
                                continue;
                            };
                            let Some(field_ty) = self.named_field_value_type(dest_ty, &field.name)
                            else {
                                continue;
                            };
                            let field_ty =
                                crate::virtualizable_decl::overlay_virtualizable_llfield_value_type(
                                    &ctor.result_owner,
                                    &field.name,
                                    field_ty,
                                );
                            let coerced = self.coerce_signed_int_store(
                                bb_id,
                                &field_ty,
                                Some(field.name.as_str()),
                                LinkArg::Value(arg.clone()),
                            );
                            if let Some(value) = coerced.as_variable() {
                                *arg = value.clone();
                            }
                        }
                        if !tuple_cell_fields.is_empty() {
                            let suffix = tyref_tuple_suffix_with_cell_mask(
                                dest_ty,
                                self.llbc,
                                &tuple_cell_fields,
                            );
                            if !suffix.is_empty() {
                                let new_owner = format!("Tuple{suffix}");
                                ctor.result_owner = new_owner.clone();
                                ctor.ctor_name = new_owner.clone();
                                if matches!(
                                    ctor.target,
                                    CallTarget::SyntheticTransparentCtor { .. }
                                ) {
                                    ctor.target = CallTarget::synthetic_transparent_ctor(new_owner);
                                }
                                for i in 0..ctor.fields.len() {
                                    if !tuple_cell_fields.contains(i) {
                                        continue;
                                    }
                                    let Some(item_ty) = tyref_tuple_element(dest_ty, i, self.llbc)
                                    else {
                                        continue;
                                    };
                                    if let Some(root) = tyref_gc_mut_ref_cell_root(
                                        &item_ty,
                                        self.llbc,
                                        self.tombstoned_leaves,
                                        self.gc_struct_ids,
                                        &self.raw_alloc_flavor_structs,
                                        self.struct_fields,
                                    ) {
                                        ctor.fields[i].narrow_root = None;
                                        ctor.fields[i].harvested_llptr = None;
                                        ctor.fields[i].owner_root = None;
                                        ctor.fields[i].declared_value_type =
                                            Some(ValueType::Ref(Some(root)));
                                    }
                                }
                            }
                        }
                        let res = emit_aggregate_ctor_with_pairs(
                            &mut self.graph,
                            bb_id,
                            &ctor,
                            &arg_vars,
                            &pair_lens,
                            tuple_carries_nested_byte_pairs(dest_ty, self.llbc),
                        )?;
                        // Capture an exclusive int `Range` aggregate
                        // (`for _ in a..b`) so `front::range_iter`
                        // can divert it to the orthodox `range()` builtin +
                        // list-iter (`builtin.builtin_range`) — the
                        // `next`-diamond then folds the loop, instead of the
                        // union-failing shared `core.ops.range.Range` classdef.  Only
                        // int/uint element ranges are recorded; the divert itself is
                        // consumer-gated in the post-pass, so a range read by a
                        // slice-index / field read keeps this ctor + FieldWrite path.
                        // The TypeDecl is the `start`/`end` struct (alias-peeled);
                        // a Charon head that is a bare type_id still resolves.
                        if arg_vars.len() == 2
                            && let Some((narrow, unsigned)) =
                                self.aggregate_head_int_range(&kind, dest_ty)
                        {
                            // `0..n` is `Range<usize>` after the per-instantiation
                            // suffix. The for-loop divert matches the ctor result,
                            // not the leaf spelling, and replaces that value with
                            // `range()` before any consumer reads the struct.
                            self.range_iter_new_sites.push(
                                crate::front::range_iter::RangeNewSite::new(
                                    res.clone(),
                                    crate::front::range_iter::RangeSiteKind::Exclusive {
                                        narrow,
                                        unsigned,
                                    },
                                ),
                            );
                            self.slice_index_range_sites.push(
                                crate::front::slice_index::SliceIndexRangeSite {
                                    range_result: res.clone(),
                                    start: arg_vars[0].clone(),
                                    end: arg_vars[1].clone(),
                                },
                            );
                        }
                        // `Bookkeeper.getuniqueclassdef` follows the class
                        // identity, not how its qualified name was partitioned.
                        if ctor.result_owner.split('<').next() == Some("core::ops::range::RangeTo")
                            && arg_vars.len() == 1
                        {
                            self.slice_index_rangeto_sites.push(
                                crate::front::slice_index::SliceIndexRangeToSite {
                                    range_result: res.clone(),
                                    end: arg_vars[0].clone(),
                                },
                            );
                        }
                        // `Bookkeeper.getuniqueclassdef` follows the class
                        // identity, not how its qualified name was partitioned.
                        if ctor.result_owner.split('<').next()
                            == Some("core::ops::range::RangeFrom")
                            && arg_vars.len() == 1
                        {
                            self.slice_index_rangefrom_sites.push(
                                crate::front::slice_index::SliceIndexRangeFromSite {
                                    range_result: res.clone(),
                                    start: arg_vars[0].clone(),
                                },
                            );
                        }
                        Ok((None, res))
                    }
                }
            }
            // `Discriminant(place)` — read the integer tag of an enum
            // value. Modeled as a synthetic `FieldRead` of an
            // `__discriminant` field: tag access is morally a pure
            // field read at the bit level, and reusing the existing
            // `FieldRead` shape keeps the IR closed under the opkind
            // catalogue (per `front/mod.rs` rule — no new OpKinds in
            // this layer).  The read is keyed to the enum base identity
            // (`owner_root = module::Enum`, `owner_id = StructId`) so it
            // resolves at the tag's real byte position — the enum base is
            // registered in `exact_layouts` with `__discriminant` at
            // `discriminant_offset()`.  A tag at offset 0 (the common
            // case) registers 0, identical to the prior heuristic.  An
            // unresolvable place type falls back to the unowned read.
            Rvalue::Discriminant(place) => {
                if let PlaceKind::Local(i) = &place.kind {
                    let local = *i as usize;
                    if self.fused_copy_struct_get.contains_key(&local)
                        || self.fused_copy_struct_get_cf.contains_key(&local)
                    {
                        let base = self.resolve_place(mir_bb, place)?;
                        self.niche_disc_vars.insert(base.id());
                        return Ok((None, base));
                    }
                }
                // After `result_exc` a `Result<&[T], PyError>` residual is
                // the pair; Err already raised, so the tag is always Ok.
                if let PlaceKind::Local(i) = &place.kind
                    && self
                        .len_shadow
                        .get(*i as usize)
                        .copied()
                        .flatten()
                        .is_some()
                    && self.result_pair_slice_kind(&place.ty).is_some()
                {
                    let res = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    return Ok((Some(OpKind::ConstInt(0)), res));
                }
                // The `Option<&T>` a pair-slice `get` yields is the item's
                // address, 0 for `None`.
                if let PlaceKind::Local(opt) = place.kind
                    && matches!(
                        self.local_var
                            .get(opt as usize)
                            .and_then(|slot| slot.as_ref()),
                        Some(LocalValue::ItemAddr(_))
                    )
                {
                    let addr = self.item_addr_var(mir_bb, opt as usize)?;
                    let zero = self.emit_const_uint(mir_bb, 0);
                    let res = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    self.niche_disc_vars.insert(res.id());
                    return Ok((
                        Some(OpKind::BinOp {
                            op: "ne".to_string(),
                            lhs: addr,
                            rhs: zero,
                            result_ty: ValueType::Int,
                        }),
                        res,
                    ));
                }
                // `Option<&[u8]>` is a nullable window: `None` is a null
                // data word. The discriminant is that null test, not a
                // `__discriminant` field of a tagged aggregate. The data
                // word is CCHARP (`Ptr(Array Char)`); `p is None` is
                // `rnone.py` `rtype_is_None` → `ptr_iszero`, the same
                // `is_(opt, null)` then `eq(_, False)` sequence the
                // niche-pointer Discriminant arm emits (`push_niche_is_some`).
                // `Constant(None)` is Void (`pairtype(Repr, VoidRepr)`);
                // integer 0 is not a pointer null (`lltype.nullptr`).
                if tyref_is_u8_window(&place.ty, self.llbc)
                    && let Some((data, _)) = self.pair_place_parts(mir_bb, &place)?
                {
                    let res = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    let none = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Void);
                    let is_none = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    let false_var = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    let bb_id = self.emit_bb(mir_bb);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(none.clone()),
                        kind: OpKind::ConstNone,
                    });
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(is_none.clone()),
                        kind: OpKind::BinOp {
                            op: "is_".to_string(),
                            lhs: data,
                            rhs: none,
                            result_ty: ValueType::Int,
                        },
                    });
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(false_var.clone()),
                        kind: OpKind::ConstBool(false),
                    });
                    self.niche_disc_vars.insert(res.id());
                    return Ok((
                        Some(OpKind::BinOp {
                            op: "eq".to_string(),
                            lhs: is_none,
                            rhs: false_var,
                            result_ty: ValueType::Int,
                        }),
                        res,
                    ));
                }
                // `owner_root` is the annotation-side classdef key: a
                // reference-payload enum instantiation reads its tag off
                // the per-instantiation base class (`Option<Result<…>>`),
                // the same spelling the constructor / receiver / field-read
                // sites project, so the `__discriminant` read and the
                // constructor's `setattr` land on ONE classdef per
                // instantiation (`enum_variant_narrowing_knowntypedata`
                // then mints matching variant subclasses). `owner_id` is the
                // independent physical-layout identity and preserves every
                // concrete generic argument.
                let (owner_root, owner_id) = match self.tyref_adt_class_root(&place.ty) {
                    Some(class_root) => {
                        let canon = decl_path_for_tombstone(&class_root, self.tombstoned_leaves);
                        let sid = self.tyref_adt_layout_id(&place.ty).unwrap_or_else(|| {
                            let bare = majit_ir::descr::strip_instantiation_suffix(&canon);
                            majit_ir::descr::StructId::from_canonical(bare)
                        });
                        (Some(canon), Some(sid))
                    }
                    None => (None, None),
                };
                let res = self
                    .graph
                    .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                // A local bound directly to its payload by a decomposed
                // always-`Ok` conversion (`try_lower_usize_try_from`)
                // carries no runtime enum object — no `__discriminant`
                // field exists to read.  Its tag is the recorded
                // constant, so fold to `ConstInt(tag)` (mirrors
                // `expect_on_const_ok`, which aliases the payload).
                if let PlaceKind::Local(i) = &place.kind
                    && let Some(&tag) = self.const_discriminant_locals.get(&(*i as usize))
                {
                    return Ok((Some(OpKind::ConstInt(tag)), res));
                }
                // `Discriminant` of an INLINE enum field (`self.strategy`):
                // the field is stored by value, so the container holds the
                // enum's bytes directly — there is no pointer to follow.
                // Reading `&self.strategy` as a `getfield_gc_r` would load
                // the field's first word as a bogus pointer (the deref then
                // faults on the tag read).  When the tag sits at the field's
                // base (the C-like repr, `inline_enum_field_disc_offset ==
                // Some(0)`), the field's own offset already addresses the
                // tag, so read the tag in ONE getfield from the container at
                // the field offset — matching the runtime `strategy` field
                // descr (offset 32, size 1, Int) the production fold uses.
                // A non-zero tag offset falls through to the generic read.
                let inline_enum_field =
                    if let PlaceKind::Projection(f_base, ProjectionElem::Tagged(v)) = &place.kind
                        && let Some(field_payload) = v.as_object().and_then(|m| m.get("Field"))
                        && let Some((f_owner_root, f_name, f_ty, f_owner_id, f_host_index)) =
                            self.resolve_adt_field(&f_base.ty, field_payload)?
                        && self.inline_fieldless_enum_field_tag0(&f_ty)?
                    {
                        Some((f_owner_root, f_name, f_owner_id, f_host_index))
                    } else {
                        None
                    };
                if let Some((f_owner_root, f_name, f_owner_id, f_host_index)) = inline_enum_field {
                    let PlaceKind::Projection(inner, _) = place.kind else {
                        unreachable!("inline_enum_field implies a Projection place")
                    };
                    let base = self.resolve_place(mir_bb, *inner)?;
                    return Ok((
                        Some(OpKind::FieldRead {
                            base,
                            field: FieldDescriptor::new(f_name, Some(f_owner_root))
                                .with_owner_id(f_owner_id)
                                .with_host_index(f_host_index),
                            ty: ValueType::Int,
                            pure: true,
                        }),
                        res,
                    ));
                }
                // `Option<Cow<str>>` is a 24-byte host niche: None's first
                // word is `usize::MAX - 1` (`GcRef::NO_CONCRETE`), not a
                // null pointer. The annotator models `x is None` on a
                // nullable string (`signature.py` `has_kwarg`); integer
                // tag-decode of a `SomeString` getattr is a blocked
                // block. Emit `getattr` (Str) + `is_` here, stamp
                // `HostNicheWord` so jtransform loads the first word as
                // `GETFIELD_RAW_I` of an `_immutable_fields_` slot
                // (`getfield_raw_i_pure` folds on a constant Signature).
                // Peel `Discriminant(*(&field))` to the Field.
                let cow_field_place: &Place = match &place.kind {
                    PlaceKind::Projection(inner, ProjectionElem::Atom(name)) if name == "Deref" => {
                        inner.as_ref()
                    }
                    _ => &place,
                };
                let cow_option_field =
                    if let PlaceKind::Projection(f_base, ProjectionElem::Tagged(v)) =
                        &cow_field_place.kind
                        && let Some(field_payload) = v.as_object().and_then(|m| m.get("Field"))
                        && crate::front::result_exc::tyref_option_payload(&place.ty, self.llbc)
                            .is_some_and(|payload| tyref_is_cow_str(&payload, self.llbc))
                        && self.raw_enum_host_tag(&place.ty)?.is_some()
                        && let Some((f_owner_root, f_name, _f_ty, f_owner_id, f_host_index)) =
                            self.resolve_adt_field(&f_base.ty, field_payload)?
                    {
                        let owner_gc = container_declared_gc(
                            &f_base.ty,
                            self.llbc,
                            self.gc_struct_ids,
                            self.immutable_fields,
                            &self.raw_alloc_flavor_structs,
                        );
                        // `STRUCT._immutable_field(fieldname)` decides `_pure`
                        // (`jtransform.py` `rewrite_op_getfield`).
                        let pure = self.owner_path_field_declared_immutable(&f_owner_root, &f_name);
                        Some((
                            f_base.as_ref().clone(),
                            f_owner_root,
                            f_name,
                            f_owner_id,
                            f_host_index,
                            owner_gc,
                            pure,
                        ))
                    } else {
                        None
                    };
                if let Some((
                    f_base,
                    f_owner_root,
                    f_name,
                    f_owner_id,
                    f_host_index,
                    owner_gc,
                    pure,
                )) = cow_option_field
                {
                    let base = self.resolve_place(mir_bb, f_base)?;
                    let field = FieldDescriptor::new(f_name, Some(f_owner_root))
                        .with_owner_id(f_owner_id)
                        .with_host_index(f_host_index)
                        .with_owner_declared_gc(owner_gc)
                        .with_vec_part(crate::model::VecFieldPart::HostNicheWord);
                    return self.emit_string_option_field_is_some(mir_bb, base, field, pure, res);
                }
                // `match &field` is `Discriminant(*(&field))`.
                // The `&field` is a `taken_by_address` FieldRead that
                // `mark_place_address_of` restamps as `RawEnumField`
                // (`int_add`). Recover that field so jtransform still
                // loads `GETFIELD_RAW_I` of the `_immutable_` slot.
                let cow_addr_field =
                    if crate::front::result_exc::tyref_option_payload(&place.ty, self.llbc)
                        .is_some_and(|payload| tyref_is_cow_str(&payload, self.llbc))
                        && self.raw_enum_host_tag(&place.ty)?.is_some()
                        && let PlaceKind::Projection(inner, ProjectionElem::Atom(name)) =
                            &place.kind
                        && name == "Deref"
                        && let PlaceKind::Local(i) = &inner.kind
                        && let Some(addr) = self
                            .local_var
                            .get(*i as usize)
                            .and_then(|slot| slot.as_ref())
                            .and_then(|v| v.one().ok())
                        && let Some((base, field)) =
                            Self::address_taken_field_producer(&self.graph, &addr)
                    {
                        Some((base, field))
                    } else {
                        None
                    };
                if let Some((base, mut field)) = cow_addr_field {
                    field.taken_by_address = false;
                    if field.owner_declared_gc.is_none() {
                        field.owner_declared_gc = Some(false);
                    }
                    field.vec_part = Some(crate::model::VecFieldPart::HostNicheWord);
                    let pure = field.owner_root.as_deref().is_some_and(|owner| {
                        self.owner_path_field_declared_immutable(owner, &field.name)
                    });
                    return self.emit_string_option_field_is_some(mir_bb, base, field, pure, res);
                }
                // A standalone fieldless (C-like) enum is represented
                // by-value as its discriminant integer, so
                // `Discriminant(enum)` is the identity on that value — alias
                // the place value with no field read (mirroring `Rvalue::Use`
                // / the const-tag fold above).  Modelling the value as the
                // int is the orthodox representation (RPython has no enum
                // type; a fieldless enum is a named `int`), and it means the
                // downstream switch reads the int directly rather than a
                // `__discriminant` field off an aggregate base that carries
                // no rtype clsfield.  The INLINE-field case is handled above
                // (the tag is read from the container at the field offset),
                // so this only fires for a standalone enum value.
                //
                // This identity must win over `lower_raw_pointer_discriminant`:
                // a borrow of a fieldless enum is the same tag
                // (`tyref_is_borrowed_fieldless_enum`), and loading the tag
                // *from* that word treats the integer as an address
                // (`rewrite_op_raw_load`).
                if self.tyref_is_fieldless_enum(&place.ty)
                    || self.tyref_is_borrowed_fieldless_enum(&place.ty)
                {
                    let base = self.resolve_place(mir_bb, place)?;
                    return Ok((None, base));
                }
                // Void `Option<uninhabited>` has only `None`. Discriminant
                // is that inhabitant's declared tag (`const_discriminant_locals`
                // / fieldless identity), not a `__discriminant` getfield of
                // a missing aggregate (`rewrite_op_getfield` of Void).
                // A pointer-niche Option is the payload word
                // (`aggregate_shape` checks niche before void); Charon's
                // size-0 generic Option decl must not ConstInt the tag
                // without reading `self`.
                if tyref_is_void_zst(&place.ty, self.llbc)
                    && !self.tyref_is_niche_option_ptr(&place.ty)
                    && (crate::front::result_exc::tyref_is_option(&place.ty, self.llbc)
                        || crate::front::result_exc::tyref_is_option_ref(&place.ty, self.llbc))
                {
                    let tag = option_none_discriminant(&place.ty, self.llbc).unwrap_or(0);
                    return Ok((Some(OpKind::ConstInt(tag)), res));
                }
                // A marked exception class is the scrutinee. There is no
                // `__discriminant` field. Record the alias so `SwitchInt`
                // emits an exact isinstance cascade on this variable.
                if let Some(info) = self.exception_disc_info_for_ty(&place.ty) {
                    let base = self.resolve_place(mir_bb, place)?;
                    self.exception_disc_vars.insert(base.id(), info);
                    return Ok((None, base));
                }
                // A data-carrying enum's host tag word is not the variant
                // index when rustc niched it. Load that word (raw address
                // or GC-ref) and decode it to the index `host_variant_index`
                // returns; `SwitchInt` on this `Discriminant` compares that
                // index. `jtransform.py` / `flatten.py` switch on the rtyped
                // integer `exitswitch` produces — value and switchdict keys
                // stay in one domain.
                if let Some(decoded) = self.lower_raw_pointer_discriminant(mir_bb, &place)? {
                    return Ok((None, decoded));
                }
                // A one-word niche `Option` is represented by its payload
                // pointer: `None`
                // = null, `Some(p)` = the non-null pointer.  Its
                // discriminant is the pointer-null test `base != null`
                // (`None` = 0, `Some` = 1), not a `__discriminant` field off
                // a two-word aggregate base (there is none).  An instance
                // `Ref` is-None is `Constant(None)` compared with `is_`
                // (`rnone.py` `rtype_is_None`;
                // `pairtype(NoneRepr, Repr).convert_from_to` is
                // `inputconst(r_to, None)`), via
                // [`FunctionGraph::push_niche_is_some`]. Int-bank
                // (`null_raw` / `null_fn`) and string / list windows emit
                // a typed null through `push_niche_null_ptr`, then `is_` /
                // `eq(..., False)`.
                if self.tyref_is_niche_option_ptr(&place.ty) {
                    let option_ty = clone_tyref(&place.ty);
                    let option_local = place_root_local(&place);
                    let mut base = self.resolve_place(mir_bb, place)?;
                    // GCREF payload: the flow op is `bool` (`lltype.py`
                    // `SomePtr.bool`, rtyped by `rptr.py`
                    // `PtrRepr.rtype_bool` to `ptr_nonzero`).
                    // `is_(SomePtr, ConstNone)` folds
                    // (`SomePtr.can_be_none` is False; `binaryop.py`
                    // `is__default`), so `transform.py`
                    // `transform_dead_code` would cut the None arm. Do
                    // not flip `can_be_none`. The operand is typed
                    // GCREF so the legacy `bool` lowering reads a ref
                    // register, not the int bank.
                    if crate::front::result_exc::tyref_option_payload(&option_ty, self.llbc)
                        .is_some_and(|payload| {
                            tyref_is_gcref_spelling(&payload, self.llbc)
                                || crate::annotator::bookkeeper::is_gcref_type_spelling(
                                    &tyref_to_ast_string(&payload, self.llbc),
                                )
                        })
                    {
                        if !matches!(
                            crate::model::FunctionGraph::concretetype_of(&base),
                            crate::model::ConcreteType::GcRef
                        ) {
                            base.set_concretetype(Some(
                                crate::translator::rtyper::lltypesystem::lltype::GCREF.clone(),
                            ));
                        }
                        let bb_id = self.emit_bb(mir_bb);
                        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                            result: Some(res.clone()),
                            kind: OpKind::UnaryOp {
                                op: "bool".to_string(),
                                operand: base,
                                result_ty: ValueType::Bool,
                            },
                        });
                        self.niche_disc_vars.insert(res.id());
                        return Ok((None, res));
                    }
                    let null_cast = self.option_niche_null_cast(&option_ty);
                    if self.option_niche_int_null(&option_ty).is_none()
                        && crate::model::niche_is_none_uses_const_none(null_cast.as_ref())
                    {
                        let bb_id = self.emit_bb(mir_bb);
                        self.graph.push_niche_is_some(
                            bb_id,
                            base,
                            None,
                            null_cast.as_ref(),
                            res.clone(),
                        );
                        self.niche_disc_vars.insert(res.id());
                        return Ok((None, res));
                    }
                    let nullc = self.push_niche_null_ptr(mir_bb, &option_ty, option_local)?;
                    // Preserve PyPy's identity test: first compute
                    // `base is None`, then negate that bool for the Rust
                    // discriminant (`Some` = 1). `ne` would dispatch to value
                    // inequality on StringRepr/ListRepr, which is not a null
                    // test (and FixedSizeListRepr deliberately has no such
                    // operation). The final bool must close a `SwitchInt`
                    // with `ExitCase::Bool`, so record its result id.
                    let is_none = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    let false_var = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    let bb_id = self.emit_bb(mir_bb);
                    // `null_raw(T)` is `lltype.nullptr(T)` (`SomePtr`).
                    // `is_` of that null against the Address word is
                    // IntegerRepr vs PtrRepr (`pairtype.py` `rtype_is_`).
                    // Enum: retype the Address word as `Ptr(T)` the same
                    // way `Some.__pos_0` does (`lltype.py` `cast_int_to_ptr`).
                    // Struct: the Option overlay is already that
                    // `Ptr(Struct Raw)` (`tyref_niche_option_payload_paint`
                    // int-bank SomePtr). Stamp both sides so `rtype_is_`
                    // sees one lltype; `_rewrite_cmp_ptrs` then emits
                    // `int_eq` / `int_is_zero` (`history.py` `getkind` of
                    // a raw Ptr). Recasting a GCREF overlay through
                    // `__cast_instance_intrinsic` identity-folds and
                    // leaves `is_/ri`.
                    if let Some(ptr_ty) = self.payload_storage_raw_ptr_lltype(&option_ty) {
                        if self.payload_storage_raw_pointee_is_struct(&option_ty) {
                            base.set_concretetype(Some(ptr_ty.clone()));
                            nullc.set_concretetype(Some(ptr_ty));
                        } else {
                            base = emit_dest_typed_cast_int_to_ptr(
                                &mut self.graph,
                                bb_id,
                                base,
                                ptr_ty,
                            );
                        }
                    }
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(is_none.clone()),
                        kind: OpKind::BinOp {
                            op: "is_".to_string(),
                            lhs: base,
                            rhs: nullc,
                            result_ty: ValueType::Int,
                        },
                    });
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(false_var.clone()),
                        kind: OpKind::ConstBool(false),
                    });
                    self.niche_disc_vars.insert(res.id());
                    return Ok((
                        Some(OpKind::BinOp {
                            op: "eq".to_string(),
                            lhs: is_none,
                            rhs: false_var,
                            result_ty: ValueType::Int,
                        }),
                        res,
                    ));
                }
                // `Option<E>` where `E` is a densely numbered fieldless enum
                // is also a one-word niche value.  Rust stores `Some(e)` as
                // `e` and reserves one invalid scalar for `None`
                // ([`fieldless_option_none_tag`]); there is no aggregate
                // whose `__discriminant` can be read.  Keep the physical
                // scalar in the graph and turn the source-level discriminant
                // into the same boolean shape as the nullable-pointer Option
                // above (`Some` = scalar != niche).
                if let Some(niche) = tyref_option_fieldless_niche(&place.ty, self.llbc) {
                    let base = self.resolve_place(mir_bb, place)?;
                    let bb_id = self.emit_bb(mir_bb);
                    let none = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(none.clone()),
                        kind: OpKind::ConstInt(niche.none_tag),
                    });
                    self.niche_disc_vars.insert(res.id());
                    return Ok((
                        Some(OpKind::BinOp {
                            op: "ne".to_string(),
                            lhs: base,
                            rhs: none,
                            result_ty: ValueType::Int,
                        }),
                        res,
                    ));
                }
                // `Option<NonZero*>`: `None` is the zero the payload forbids.
                // The class root is the spelling `tyref_adt_class_root` already
                // resolved (`core::option::Option<NonZero<usize>>`). The
                // payload walk misses some hash-consed generics that this
                // suffix still names.
                let nonzero_kind = option_nonzero_word_kind_deref_receiver(&place.ty, self.llbc);
                if let Some(kind) = nonzero_kind {
                    let unsigned = kind == ValueType::Unsigned;
                    let base = self.resolve_place(mir_bb, place)?;
                    let bb_id = self.emit_bb(mir_bb);
                    let none = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(none.clone()),
                        kind: if unsigned {
                            OpKind::ConstUInt(0)
                        } else {
                            OpKind::ConstInt(0)
                        },
                    });
                    self.niche_disc_vars.insert(res.id());
                    return Ok((
                        Some(OpKind::BinOp {
                            op: "ne".to_string(),
                            lhs: base,
                            rhs: none,
                            result_ty: ValueType::Int,
                        }),
                        res,
                    ));
                }
                let disc_owner_gc = self.container_owner_declared_gc(&place, true);
                if self.place_is_raw_pointer_discriminant(&place)
                    && let Some(reason) = self.raw_enum_layout_unknown(&place.ty)?
                {
                    return Err(LowerError::Unsupported(format!(
                        "bb{mir_bb}: raw Discriminant of a host enum with unknown instantiated layout: {reason}"
                    )));
                }
                let recast_tagged_sum =
                    crate::front::result_exc::tyref_is_option(&place.ty, self.llbc)
                        && disc_owner_gc != Some(false);
                let mut base = self.resolve_place(mir_bb, place)?;
                // A tagged split Option intern's a BASE class with
                // `__discriminant` (`register_ref_enum_instantiation_rows`).
                // Spec-copy inputargs can still be classdef-less
                // (`adt_node_class_root_identity` paint-None of the caller).
                // `getattr __discriminant` then fails rtype
                // (`rclass.py` `InstanceRepr.getclsfield`). Recast to the
                // interned class the same way a variant FieldRead recasts
                // (`cast_instance_call` of `owner_root`). ControlFlow of a
                // `?` diamond and a Result match are not that interned
                // Option class: recasting them inserts a `cast_instance`
                // the Result-match rewriter does not
                // attribute to the forwarded scrutinee.
                // A raw-address `&Enum` stays in the int bank; recasting
                // that word to a GC instance restamps `getfield_gc`.
                if let Some(root) = owner_root.as_ref()
                    && root.contains('<')
                    && recast_tagged_sum
                {
                    let bb_id = self.emit_bb(mir_bb);
                    let narrowed = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(narrowed.clone()),
                        kind: crate::model::cast_instance_call(root.clone(), base),
                    });
                    base = narrowed;
                }
                Ok((
                    Some(OpKind::FieldRead {
                        base,
                        field: crate::model::FieldDescriptor {
                            name: "__discriminant".to_string(),
                            owner_root,
                            owner_id,
                            base_is_deref: None,
                            taken_by_address: false,
                            inline_vec: false,
                            vec_part: None,
                            owner_declared_gc: disc_owner_gc,
                            owner_typeptr_hint: false,
                            host_index: None,
                            scalar_word: None,
                        },
                        ty: ValueType::Int,
                        pure: true,
                    }),
                    res,
                ))
            }
            other => Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: Rvalue::{} not yet supported",
                rvalue_variant_name(&other)
            ))),
        }
    }

    /// Declared gckind of a field/discriminant owner.
    ///
    /// `*p` of a raw-address `&Enum` / `*const Enum` (`ty_is_raw_address`)
    /// is an interior of a raw container (`rewrite_op_getsubstruct`
    /// `int_add`). An integer/discriminant read off that address is
    /// `getfield_raw_i`; `promote_gc_field_bases` must not restamp the
    /// int base. A GC-pointer payload load keeps [`container_declared_gc`]
    /// of the pointee so `getfield_gc_r` still restamps.
    pub(in crate::front::mir) fn container_owner_declared_gc(
        &self,
        container: &Place,
        field_is_int_bank: bool,
    ) -> Option<bool> {
        if field_is_int_bank
            && let PlaceKind::Projection(pre, ProjectionElem::Atom(name)) = &container.kind
            && name == "Deref"
            && ty_is_raw_address(
                &pre.ty,
                self.llbc,
                self.gc_struct_ids,
                &self.raw_alloc_flavor_structs,
            )
        {
            return Some(false);
        }
        container_declared_gc(
            &container.ty,
            self.llbc,
            self.gc_struct_ids,
            self.immutable_fields,
            &self.raw_alloc_flavor_structs,
        )
    }

    /// Address of `*p` when `p` is one raw pointer. `None` for any other place.
    pub(in crate::front::mir) fn raw_deref_address(
        &mut self,
        mir_bb: usize,
        place: &Place,
    ) -> Result<Option<Variable>, LowerError> {
        let PlaceKind::Projection(inner, ProjectionElem::Atom(elem)) = &place.kind else {
            return Ok(None);
        };
        if elem != "Deref"
            || !ty_is_raw_address(
                &inner.ty,
                self.llbc,
                self.gc_struct_ids,
                &self.raw_alloc_flavor_structs,
            )
        {
            return Ok(None);
        }
        Ok(Some(self.resolve_place(mir_bb, (**inner).clone())?))
    }

    /// `Rvalue::Ref` of a field that `mark_place_address_of` flagged
    /// `taken_by_address`. The result Variable is the field address.
    fn address_taken_field_producer(
        graph: &crate::model::FunctionGraph,
        addr: &Variable,
    ) -> Option<(Variable, FieldDescriptor)> {
        for block in &graph.blocks {
            for op in &block.operations {
                if op.result.as_ref() == Some(addr)
                    && let OpKind::FieldRead { base, field, .. } = &op.kind
                    && field.taken_by_address
                {
                    return Some((base.clone(), field.clone()));
                }
            }
        }
        None
    }

    /// `getattr` of a host-niche string-option field, then `is None`
    /// (`rnone.py` `rtype_is_None` of a nullable `StringRepr`). jtransform
    /// turns that `is_` into `GETFIELD_RAW_I` of the first word plus
    /// equality with `GcRef::NO_CONCRETE`.
    fn emit_string_option_field_is_some(
        &mut self,
        mir_bb: usize,
        base: Variable,
        field: FieldDescriptor,
        pure: bool,
        res: Variable,
    ) -> Result<(Option<OpKind>, Variable), LowerError> {
        let field_val = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        let bb_id = self.emit_bb(mir_bb);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(field_val.clone()),
            kind: OpKind::FieldRead {
                base,
                field,
                ty: ValueType::Str,
                pure,
            },
        });
        self.graph
            .push_niche_is_some(bb_id, field_val, None, None, res.clone());
        self.niche_disc_vars.insert(res.id());
        Ok((None, res))
    }

    /// `Discriminant(*p)` / `Discriminant((*p).field)` on a raw address, and
    /// `Discriminant` of a GC-ref data-carrying enum. Loads the host tag
    /// word and decodes it to the variant index `host_variant_index`
    /// returns. `None` leaves the explicit-shell read (or a later one-word
    /// Option niche test).
    fn lower_raw_pointer_discriminant(
        &mut self,
        mir_bb: usize,
        place: &Place,
    ) -> Result<Option<Variable>, LowerError> {
        let Some(tag) = self.raw_enum_host_tag(&place.ty)? else {
            return Ok(None);
        };
        let raw = match &place.kind {
            PlaceKind::Projection(inner, ProjectionElem::Atom(elem))
                if elem == "Deref"
                    && ty_is_raw_address(
                        &inner.ty,
                        self.llbc,
                        self.gc_struct_ids,
                        &self.raw_alloc_flavor_structs,
                    ) =>
            {
                let base = self.resolve_place(mir_bb, (**inner).clone())?;
                let Some(total) = i64::try_from(tag.offset).ok() else {
                    return Ok(None);
                };
                let offset = self.emit_i64(mir_bb, total);
                self.emit_raw_tag_load(mir_bb, base, offset, (tag.bits / 8) as usize)
            }
            PlaceKind::Projection(inner, ProjectionElem::Tagged(v))
                if let Some(field_payload) = v.as_object().and_then(|m| m.get("Field"))
                    && let Some(field_off) =
                        self.struct_field_offset_from_payload(&inner.ty, field_payload)?
                    && let Some(addr) = self.raw_deref_address(mir_bb, inner)? =>
            {
                let Some(total) = field_off.checked_add(tag.offset) else {
                    return Ok(None);
                };
                let Some(total) = i64::try_from(total).ok() else {
                    return Ok(None);
                };
                let offset = self.emit_i64(mir_bb, total);
                self.emit_raw_tag_load(mir_bb, addr, offset, (tag.bits / 8) as usize)
            }
            _ => {
                // One-word Option niches are a null / scalar test on the
                // payload word, not an aggregate `__discriminant` load.
                // Those arms run after this helper returns `None`.
                if self.tyref_is_niche_option_ptr(&place.ty)
                    || tyref_option_fieldless_niche(&place.ty, self.llbc).is_some()
                    || option_nonzero_word_kind_deref_receiver(&place.ty, self.llbc).is_some()
                {
                    return Ok(None);
                }
                // A non-dereferenced GC enum place is the translated
                // `InstanceRepr` sum shell. Its synthetic field already
                // contains the logical variant index (`rclass.py
                // InstanceRepr.rtype_getattr`); the Rust host layout
                // describes the source value, not that shell. A dereferenced
                // enum still names host storage (`match *p`), so it keeps the
                // decoder below. Raw inline fields were handled above.
                let deref_host_storage = matches!(
                    &place.kind,
                    PlaceKind::Projection(_, ProjectionElem::Atom(elem)) if elem == "Deref"
                );
                if !deref_host_storage
                    && container_declared_gc(
                        &place.ty,
                        self.llbc,
                        self.gc_struct_ids,
                        self.immutable_fields,
                        &self.raw_alloc_flavor_structs,
                    ) == Some(true)
                {
                    return Ok(None);
                }
                // A tag computed from the instantiated field types describes
                // the host bytes behind a raw address. A value here is the
                // explicit shell, whose `__discriminant` is the variant
                // index unless Charon recorded the layout.
                if self.charon_enum_host_tag(&place.ty)?.is_none() {
                    return Ok(None);
                }
                // GC-ref or `&Enum`: the host tag sits on that object at
                // `discriminant_offset`. `CodeLocations` is Copy and not a
                // GC type, so the match subject is a `Ref` to the value
                // (`HashMap::get`); the tag load is still a field read of
                // `__discriminant`, then `emit_host_variant_index` maps a
                // Niche encoding (tag 0 = Deferred, anything else =
                // Decoded) to the variant index SwitchInt compares.
                let base = self.resolve_place(mir_bb, place.clone())?;
                self.emit_gc_tag_load(mir_bb, base, &place.ty)
            }
        };
        Ok(Some(self.emit_host_variant_index(mir_bb, raw, &tag)))
    }

    /// Host tag of the enum `ty` names, when it fits in one int-bank load.
    ///
    /// A Charon-recorded `Branch` (Direct or Niche) wins. Otherwise a Niche
    /// computed from the instantiated field types. A computed Direct tag is
    /// `None` so the explicit-shell `__discriminant` FieldRead stays.
    pub(in crate::front::mir) fn raw_enum_host_tag(
        &self,
        ty: &TyRef,
    ) -> Result<Option<majit_charon_reader::ullbc::TagLayout>, LowerError> {
        if let Some(tag) = self.charon_enum_host_tag(ty)? {
            return Ok(Some(tag));
        }
        match super::host_tag::instantiated_enum_host_tag(self.llbc, ty) {
            Ok(Some(tag))
                if matches!(
                    &tag.encoding,
                    majit_charon_reader::ullbc::TagEncoding::Niche { .. }
                ) =>
            {
                Ok(self.loadable_host_tag(tag))
            }
            Ok(_) => Ok(None),
            Err(super::host_tag::HostLayoutError::AbsentOnTarget(name)) => {
                Err(LowerError::AbsentOnTarget(name))
            }
            Err(super::host_tag::HostLayoutError::Other(_)) => Ok(None),
        }
    }

    fn charon_enum_host_tag(
        &self,
        ty: &TyRef,
    ) -> Result<Option<majit_charon_reader::ullbc::TagLayout>, LowerError> {
        let Some(body) = self.tyref_adt_body(ty) else {
            return Ok(None);
        };
        let Some(def_id) = inline_adt_def_id(body) else {
            return Ok(None);
        };
        let Some(td) = self.llbc.type_by_id(def_id) else {
            return Ok(None);
        };
        if !matches!(&td.kind, TypeDeclKind::Enum(_)) {
            return Ok(None);
        }
        let target = std::env::var("TARGET").unwrap_or_default();
        let Some(layout) = td.layout_for_target(self.llbc, &target)? else {
            return Ok(None);
        };
        let Some(tag) = layout.tag() else {
            return Ok(None);
        };
        Ok(self.loadable_host_tag(tag))
    }

    fn loadable_host_tag(
        &self,
        tag: majit_charon_reader::ullbc::TagLayout,
    ) -> Option<majit_charon_reader::ullbc::TagLayout> {
        let word_bits = (crate::layout::target_signed_size() * 8) as u32;
        if tag.bits == 0 || tag.bits > word_bits || tag.bits % 8 != 0 {
            return None;
        }
        i64::try_from(tag.offset).ok()?;
        Some(tag)
    }

    /// `Some` when `ty` is a host enum whose instantiated tag cannot be
    /// determined: a raw Discriminant must not fall through to a
    /// `__discriminant` FieldRead of word 0.
    fn raw_enum_layout_unknown(&self, ty: &TyRef) -> Result<Option<String>, LowerError> {
        let Some(body) = self.tyref_adt_body(ty) else {
            return Ok(None);
        };
        let Some(def_id) = inline_adt_def_id(body) else {
            return Ok(None);
        };
        let Some(td) = self.llbc.type_by_id(def_id) else {
            return Ok(None);
        };
        if !matches!(&td.kind, TypeDeclKind::Enum(_)) {
            return Ok(None);
        }
        if self.charon_enum_host_tag(ty)?.is_some() {
            return Ok(None);
        }
        match super::host_tag::instantiated_enum_host_tag(self.llbc, ty) {
            Ok(Some(tag)) => {
                if self.loadable_host_tag(tag).is_none() {
                    Ok(Some(format!(
                        "{} host tag width is not an int-bank load",
                        td.item_meta.name_path()
                    )))
                } else {
                    Ok(None)
                }
            }
            Ok(None) => Ok(None),
            Err(super::host_tag::HostLayoutError::AbsentOnTarget(name)) => {
                Err(LowerError::AbsentOnTarget(name))
            }
            Err(super::host_tag::HostLayoutError::Other(reason)) => Ok(Some(reason)),
        }
    }

    fn place_is_raw_pointer_discriminant(&self, place: &Place) -> bool {
        match &place.kind {
            PlaceKind::Projection(inner, ProjectionElem::Atom(elem))
                if elem == "Deref"
                    && ty_is_raw_address(
                        &inner.ty,
                        self.llbc,
                        self.gc_struct_ids,
                        &self.raw_alloc_flavor_structs,
                    ) =>
            {
                true
            }
            PlaceKind::Projection(inner, ProjectionElem::Tagged(v))
                if v.as_object().and_then(|m| m.get("Field")).is_some()
                    && self.raw_deref_address_place(inner) =>
            {
                true
            }
            _ => false,
        }
    }

    fn raw_deref_address_place(&self, place: &Place) -> bool {
        let PlaceKind::Projection(inner, ProjectionElem::Atom(elem)) = &place.kind else {
            return false;
        };
        elem == "Deref"
            && ty_is_raw_address(
                &inner.ty,
                self.llbc,
                self.gc_struct_ids,
                &self.raw_alloc_flavor_structs,
            )
    }

    pub(in crate::front::mir) fn emit_i64(&mut self, mir_bb: usize, value: i64) -> Variable {
        let bb_id = self.emit_bb(mir_bb);
        self.graph
            .push_op_var(bb_id, OpKind::ConstInt(value), true)
            .expect("ConstInt produces a value")
    }

    pub(in crate::front::mir) fn emit_binop(
        &mut self,
        mir_bb: usize,
        op: &str,
        lhs: Variable,
        rhs: Variable,
    ) -> Variable {
        let bb_id = self.emit_bb(mir_bb);
        self.graph
            .push_op_var(
                bb_id,
                OpKind::BinOp {
                    op: op.to_string(),
                    lhs,
                    rhs,
                    result_ty: ValueType::Int,
                },
                true,
            )
            .expect("BinOp produces a value")
    }

    /// Host tag word of a pointer-to-enum (GC-ref or `&Enum`). The
    /// synthetic `__discriminant` field is that word at
    /// `discriminant_offset`; `getfield_gc_i` / `getfield_raw_i` loads
    /// it. `emit_host_variant_index` then maps the niche encoding to the
    /// variant index.
    fn emit_gc_tag_load(&mut self, mir_bb: usize, base: Variable, ty: &TyRef) -> Variable {
        let (owner_root, owner_id) = match self.tyref_adt_class_root(ty) {
            Some(class_root) => {
                let canon = decl_path_for_tombstone(&class_root, self.tombstoned_leaves);
                let sid = self.tyref_adt_layout_id(ty).unwrap_or_else(|| {
                    let bare = majit_ir::descr::strip_instantiation_suffix(&canon);
                    majit_ir::descr::StructId::from_canonical(bare)
                });
                (Some(canon), Some(sid))
            }
            None => (None, None),
        };
        let disc_owner_gc = container_declared_gc(
            ty,
            self.llbc,
            self.gc_struct_ids,
            self.immutable_fields,
            &self.raw_alloc_flavor_structs,
        );
        let bb_id = self.emit_bb(mir_bb);
        self.graph
            .push_op_var(
                bb_id,
                OpKind::FieldRead {
                    base,
                    field: crate::model::FieldDescriptor {
                        name: "__discriminant".to_string(),
                        owner_root,
                        owner_id,
                        base_is_deref: None,
                        taken_by_address: false,
                        inline_vec: false,
                        vec_part: None,
                        owner_declared_gc: disc_owner_gc,
                        owner_typeptr_hint: false,
                        host_index: None,
                        scalar_word: None,
                    },
                    ty: ValueType::Int,
                    pure: true,
                },
                true,
            )
            .expect("gc tag load produces a value")
    }

    /// Zero-extending load of the tag word. `host_variant_index` masks to
    /// `tag.bits` before the niche subtract, so the read is unsigned.
    pub(in crate::front::mir) fn emit_raw_tag_load(
        &mut self,
        mir_bb: usize,
        base: Variable,
        offset: Variable,
        itemsize: usize,
    ) -> Variable {
        let bb_id = self.emit_bb(mir_bb);
        self.graph
            .push_op_var(
                bb_id,
                OpKind::RawLoad {
                    base,
                    offset,
                    item_ty: ValueType::Int,
                    itemsize,
                    is_item_signed: false,
                },
                true,
            )
            .expect("raw tag load produces a value")
    }

    /// `mask(bits, raw)` from `host_variant_index`. A full int-bank word
    /// needs no mask.
    pub(in crate::front::mir) fn mask_to_tag_width(
        &mut self,
        mir_bb: usize,
        raw: Variable,
        bits: u32,
    ) -> Variable {
        if bits >= 64 {
            return raw;
        }
        let mask = self.emit_i64(mir_bb, (1i64 << bits) - 1);
        self.emit_binop(mir_bb, "and", raw, mask)
    }

    /// Variant index of a raw tag word. Direct tags that are already
    /// `0..n` are the masked word. Any other direct list is an equality
    /// sum. A niche is `host_variant_index`'s unsigned compare:
    /// `relative = mask(raw - niche_start)`, then
    /// `untagged + in_span * ((start + relative) - untagged)` where
    /// `in_span` is `uint_le(relative, end - start)` (0 or 1).
    pub(in crate::front::mir) fn emit_host_variant_index(
        &mut self,
        mir_bb: usize,
        raw: Variable,
        tag: &majit_charon_reader::ullbc::TagLayout,
    ) -> Variable {
        use majit_charon_reader::ullbc::TagEncoding;

        let masked = self.mask_to_tag_width(mir_bb, raw, tag.bits);
        match &tag.encoding {
            TagEncoding::Direct { tags } if Self::tag_words_are_variant_indices(tags) => masked,
            TagEncoding::Direct { tags } => {
                self.emit_direct_tag_index(mir_bb, masked, tag.bits, tags)
            }
            TagEncoding::Niche {
                untagged_variant,
                niche_variants,
                niche_start,
            } => self.emit_niche_tag_index(
                mir_bb,
                masked,
                tag.bits,
                *untagged_variant,
                niche_variants,
                *niche_start,
            ),
        }
    }

    pub(in crate::front::mir) fn emit_direct_tag_index(
        &mut self,
        mir_bb: usize,
        masked: Variable,
        bits: u32,
        tags: &[u128],
    ) -> Variable {
        let mut acc = self.emit_i64(mir_bb, 0);
        for (index, known) in tags.iter().enumerate() {
            if index == 0 {
                continue;
            }
            let known_c = self.emit_i64(mir_bb, Self::tag_word_const(bits, *known));
            let is_here = self.emit_binop(mir_bb, "eq", masked.clone(), known_c);
            let term = if index == 1 {
                is_here
            } else {
                let index_c = self.emit_i64(mir_bb, index as i64);
                self.emit_binop(mir_bb, "mul", is_here, index_c)
            };
            acc = self.emit_binop(mir_bb, "add", acc, term);
        }
        acc
    }

    pub(in crate::front::mir) fn emit_niche_tag_index(
        &mut self,
        mir_bb: usize,
        masked: Variable,
        bits: u32,
        untagged_variant: usize,
        niche_variants: &std::ops::RangeInclusive<usize>,
        niche_start: u128,
    ) -> Variable {
        let start_c = self.emit_i64(mir_bb, Self::tag_word_const(bits, niche_start));
        let diff = self.emit_binop(mir_bb, "sub", masked, start_c);
        let relative = self.mask_to_tag_width(mir_bb, diff, bits);
        let start = *niche_variants.start();
        let end = *niche_variants.end();
        let span = self.emit_i64(mir_bb, (end - start) as i64);
        let in_span = self.emit_binop(mir_bb, "uint_le", relative.clone(), span);
        let index_base = self.emit_i64(mir_bb, start as i64);
        let niche_index = self.emit_binop(mir_bb, "add", index_base, relative);
        let untagged = self.emit_i64(mir_bb, untagged_variant as i64);
        let delta = self.emit_binop(mir_bb, "sub", niche_index, untagged.clone());
        let scaled = self.emit_binop(mir_bb, "mul", in_span, delta);
        self.emit_binop(mir_bb, "add", untagged, scaled)
    }

    pub(in crate::front::mir) fn tag_words_are_variant_indices(tags: &[u128]) -> bool {
        tags.iter()
            .enumerate()
            .all(|(index, word)| *word == index as u128)
    }

    /// Low `bits` of `raw` as an int-bank constant. The niche subtract and
    /// the direct equality both run on that bit pattern.
    pub(in crate::front::mir) fn tag_word_const(bits: u32, raw: u128) -> i64 {
        let masked = if bits >= 64 {
            raw
        } else {
            raw & ((1u128 << bits) - 1)
        };
        masked as u64 as i64
    }

    pub(in crate::front::mir) fn resolve_operand(
        &mut self,
        mir_bb: usize,
        op: Operand,
    ) -> Result<Variable, LowerError> {
        // A function item is a zero-sized constant (`bookkeeper.py`
        // `immutablevalue` of a function, `description.py` `FunctionDesc`).
        // Copy/Move of a `FnDef`-typed local is that same value; resolving
        // the place would bind an unspelled Input (`valuetype_to_someshell`
        // of `Ref(None)`), which cannot union a function PBC.
        if let Some(decoded) = self.operand_fn_item_decoded(&op) {
            let bb_id = self.emit_bb(mir_bb);
            return Ok(self.emit_decoded_const(bb_id, decoded));
        }
        match op {
            Operand::Copy(place) => self.resolve_integer_newtype_payload_use(mir_bb, place),
            Operand::Move(place) => {
                // A `move c` of a builder-mode accumulator is its single
                // `ll_build` materialisation point
                // (`accumulator_materialization_site_count == 1`). Emit the
                // `__majit_stringbuilder_build` marker
                // (`flowspace_adapter` → getattr("build") + simple_call →
                // `SomeString`) instead of moving the concat accumulator out.
                // Only a bare `Local(c)` move qualifies; a projection falls
                // through. Inert unless this function selected builder mode and
                // the local is an accumulator (read from the per-body table).
                if let PlaceKind::Local(i) = place.kind
                    && self.builder_mode
                    && self.accumulator_is_builder_mode(i as usize)
                {
                    return self.resolve_builder_build(mir_bb, i as usize);
                }
                self.resolve_integer_newtype_payload_use(mir_bb, place)
            }
            Operand::Const(value) => self.emit_constant(mir_bb, &value),
        }
    }

    /// Emit the `__majit_stringbuilder_build(c)` marker for the terminal
    /// `move c` of a builder-mode accumulator, returning the built
    /// `SomeString` Variable.  The builder Ref was minted at the ctor and
    /// mutated in place by the appends, so it is read (not rebound) here.
    pub(in crate::front::mir) fn resolve_builder_build(
        &mut self,
        mir_bb: usize,
        c: usize,
    ) -> Result<Variable, LowerError> {
        let bb_id = self.emit_bb(mir_bb);
        let builder = self.local_var[c]
            .as_ref()
            .ok_or_else(|| {
                LowerError::Unsupported(format!(
                    "builder-mode accumulator local {c} unbound at its build site"
                ))
            })?
            .one()?;
        let result = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(result.clone()),
            kind: OpKind::Call {
                target: CallTarget::FunctionPath {
                    segments: vec![crate::runtime_names::shims::STRINGBUILDER_BUILD.to_string()],
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: crate::model::call_args(vec![builder]),
                // `AbstractStringBuilderRepr.rtype_method_build`.
                result_ty: ValueType::Str,
            },
        });
        Ok(result)
    }

    /// Encode a `String::push` / `Wtf8Buf::push` code-point piece as a
    /// one-code-point UTF-8 string (`rutf8.py unichr_as_utf8`,
    /// `allow_surrogates=True`).  An ASCII / Unicode-scalar constant
    /// becomes `__str_const`; a variable code point becomes
    /// `__majit_unichr_as_utf8`.
    pub(in crate::front::mir) fn emit_codepoint_as_utf8(
        &mut self,
        mir_bb: usize,
        piece: &Variable,
        piece_operand: Option<&Operand>,
    ) -> Result<Variable, LowerError> {
        let bb_id = self.emit_bb(mir_bb);
        if let Some(Operand::Const(value)) = piece_operand
            && let Ok(decoded) = decode_constant(self.llbc, value)
        {
            let code = match decoded {
                DecodedConst::Int(n) => Some(n),
                DecodedConst::UInt(n) => i64::try_from(n).ok(),
                DecodedConst::UniChar(code) => Some(i64::from(code)),
                _ => None,
            };
            if let Some(code) = code
                && let Some(text) = unichr_as_utf8_text(code)
            {
                return Ok(emit_str_const(&mut self.graph, bb_id, &text));
            }
        }
        let result = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::GcRef);
        stamp_as_rstr_str(&result);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(result.clone()),
            kind: OpKind::Call {
                target: CallTarget::FunctionPath {
                    segments: vec![crate::runtime_names::shims::UNICHAR_AS_UTF8.to_string()],
                    resolved_path: None,
                    fun_decl_id: None,
                    generic_rust_args: Vec::new(),
                    specialization: crate::parse::GraphSpecialization::Regular,
                    is_closure_body: false,
                },
                args: crate::model::call_args(vec![piece.clone()]),
                result_ty: ValueType::Str,
            },
        });
        Ok(result)
    }

    /// If `arg_locals[0]` is the sole identity argument of a builder-mode
    /// accumulator (`as_bytes` / `deref` / `as_str` on that builder), emit
    /// `ll_build` (`AbstractStringBuilderRepr.rtype_method_build`) and
    /// return the finished `SomeString`.  The identity arm then aliases
    /// dest to that string.  `None` keeps the existing identity alias.
    pub(in crate::front::mir) fn builder_identity_string(
        &mut self,
        mir_bb: usize,
        arg_locals: &[Option<usize>],
    ) -> Result<Option<Variable>, LowerError> {
        if self.builder_mode
            && let Some(c) = arg_locals
                .first()
                .copied()
                .flatten()
                .and_then(|rt| self.accumulator_of_identity_arg(rt))
            && self.accumulator_is_builder_mode(c)
        {
            return self.resolve_builder_build(mir_bb, c).map(Some);
        }
        Ok(None)
    }

    /// SSA `getkind` of a lowered value (`rtyper.py` `setconcretetype`
    /// / `v.concretetype`). The place `TyRef` can disagree (CCHARP
    /// `*mut u8` is `int` while the items-base call result is `ref`).
    /// `Unknown` is missing, not a bank.
    pub(in crate::front::mir) fn ssa_value_kind(&self, var: &Variable) -> Option<ValueType> {
        match FunctionGraph::concretetype_of(var) {
            crate::model::ConcreteType::GcRef => Some(ValueType::Ref(None)),
            crate::model::ConcreteType::Signed => Some(ValueType::Int),
            crate::model::ConcreteType::Float => Some(ValueType::Float),
            crate::model::ConcreteType::Void => Some(ValueType::Void),
            crate::model::ConcreteType::Unknown => None,
        }
    }

    /// The [`ValueType`] of a `Copy` / `Move` operand, read from the
    /// operand place's post-projection type.  Used by the `Cast`
    /// lowering to decide whether the cast crosses a register bank.
    /// A raw owner's address field takes the bank
    /// [`adt_field_read_value_type`] gave the read.  Returns `None` for
    /// `Const` operands (a constant carries no place type here; a
    /// const-source cast aliases its operand).
    pub(in crate::front::mir) fn operand_value_kind(&self, op: &Operand) -> Option<ValueType> {
        match op {
            Operand::Copy(place) | Operand::Move(place) => {
                if let PlaceKind::Projection(inner, ProjectionElem::Tagged(v)) = &place.kind
                    && v.as_object().and_then(|m| m.get("Field")).is_some()
                {
                    let owner_gc = container_declared_gc(
                        &inner.ty,
                        self.llbc,
                        self.gc_struct_ids,
                        self.immutable_fields,
                        &self.raw_alloc_flavor_structs,
                    );
                    if let Some(raw) =
                        raw_field_address_value_type(&place.ty, &place.ty, owner_gc, self.llbc)
                    {
                        return Some(raw);
                    }
                }
                Some(self.value_type_of(&place.ty))
            }
            Operand::Const(_) => None,
        }
    }

    /// The monomorphic-ADT class root of a `Copy` / `Move` operand's
    /// place type, or `None` for a `Const` operand / a pointee-less
    /// pointer.  Read by [`Self::ptr_cast_marker`] to tell a genuine
    /// type erasure (`*mut PyFrame` → `*mut u8`) apart from a cast whose
    /// source already carries no pointee class.
    pub(in crate::front::mir) fn operand_class_root(&self, op: &Operand) -> Option<String> {
        match op {
            Operand::Copy(place) | Operand::Move(place) => {
                tyref_class_root_with(&place.ty, self.llbc, self.tombstoned_leaves)
            }
            Operand::Const(_) => None,
        }
    }

    /// `__cast_instance_intrinsic` for `raw as *mut T`.
    ///
    /// The constant is the class root: input `class_root`,
    /// `getuniqueclassdef_for_struct_root`, and the virtualizable set all
    /// key that leaf. The layout map and a constructor owner are the
    /// crate-relative declaration path of the same ADT. That path rides
    /// on the result type, so a later `ptr::write` compares owners by
    /// path. A class root that is already qualified, or that carries an
    /// instantiation suffix, stays the result type too.
    ///
    /// A GCREF source recast onto a tuple or list container is
    /// `KwargsDictStrategy.copy` unerase (`kwargsdict.py`):
    /// `lltype.cast_opaque_ptr` from GCREF to the tuple of two lists.
    /// Aliasing would leave `SomePtr(GCREF)` for a later `dstorage[0]`
    /// getitem (`rtuple.py` `rtype_getitem`). Named-struct dests keep
    /// the classdef arm regardless of source.
    pub(in crate::front::mir) fn instance_narrow_for_type(
        &self,
        dest_ty: &TyRef,
        arg: &Variable,
        src_root: Option<&str>,
    ) -> Option<OpKind> {
        // Fieldless enums are ints. A classdef here is the
        // `pair(rtype_eq) (InstanceRepr, IntegerRepr)` wall: the tag
        // compare becomes `eq` of a minted empty instance with `ConstInt`.
        if tyref_fieldless_enum_pointee(dest_ty, self.llbc).is_some() {
            return None;
        }
        // A transparent scalar dest is the inner word. A classdef recast
        // here is the same Integer ∪ Instance wall as a fieldless-enum
        // tag compare (`pair(rtype_eq) (InstanceRepr, IntegerRepr)`).
        if tyref_transparent_inner_value_type(
            dest_ty,
            self.llbc,
            self.tombstoned_leaves,
            self.gc_struct_ids,
            &self.raw_alloc_flavor_structs,
            self.struct_fields,
        )
        .is_some()
        {
            return None;
        }
        // A one-word by-value `Vec<T>` dest is the three-word header, not
        // an instance classdef. Narrowing it would paint `SomeInstance`
        // onto a later `getitem` that must stay a list. `Vec<u8>` is that
        // list model and keeps the classdef walk off this skip.
        if tyref_rust_vec_item_kind(dest_ty, self.llbc).is_some() {
            return None;
        }
        if let Some(root) = flavor_raw_pointer_class_root(
            dest_ty,
            self.llbc,
            self.tombstoned_leaves,
            &self.raw_alloc_flavor_structs,
        ) {
            return Some(crate::model::cast_instance_call(root, arg.clone()));
        }
        if let Some(root) = tyref_class_root_with(dest_ty, self.llbc, self.tombstoned_leaves) {
            // `lltype.GCREF` is SomePtr (`llannotation.py` `lltype_to_annotation`).
            // Dest-GCREF is `_some_erased` / `cast_instance_to_gcref`
            // (`annlowlevel.py`): ByteStr `"GCREF"` + `Ref(Some("GCREF"))`.
            if crate::annotator::bookkeeper::is_gcref_type_spelling(&root) {
                return Some(crate::model::cast_instance_call("GCREF", arg.clone()));
            }
            // ByteStr is the intern leaf (`Function`, `PyObject`):
            // `bookkeeper.py` `getuniqueclassdef`, `stamp_named_ref_call_dests`.
            // `result_ty` is the crate-relative layout owner when that path
            // is longer (`function::Function`): `cast_instance_layout_owner`
            // / `registered_struct_layout` (`heaptracker.py` `all_fielddescrs`).
            // Same-root source is already `getinstancerepr` of that class
            // (`rclass.py`); do not emit a second CAST.
            if src_root.is_some_and(|src| instance_roots_match(src, &root))
                || self
                    .source_named_instance_root(arg)
                    .is_some_and(|src| instance_roots_match(&src, &root))
            {
                return None;
            }
            // `rordereddict.py` `DICTENTRY` is `lltype.Struct` inlined in
            // `GcArray`. `llannotation.py` `lltype_to_annotation` of that
            // Ptr is SomePtr. A classdef recast here is Instance ∪ Ptr
            // at `RDict::entry_at` (`mergeinputargs`).
            if self.struct_fields.is_some_and(|reg| {
                crate::annotator::bookkeeper::struct_root_template_is_gcarray_item(reg, &root)
            }) {
                return None;
            }
            let result_ty = match self.cast_dest_layout_owner(dest_ty) {
                Some(owner) if owner != root => ValueType::Ref(Some(owner)),
                _ => ValueType::Ref(Some(root.clone())),
            };
            return Some(crate::model::cast_instance_call_result(
                root,
                arg.clone(),
                result_ty,
            ));
        }
        if src_root.is_some_and(crate::annotator::bookkeeper::is_gcref_type_spelling) {
            let node = strip_ty_wrappers(tyref_node(dest_ty, self.llbc)?, self.llbc)?;
            if let Some(root) = raw_ptr_pointee_container_root(node, self.llbc) {
                return Some(crate::model::cast_instance_call(root, arg.clone()));
            }
        }
        None
    }

    /// Layout owner of `dest_ty`. A crate-relative path
    /// (`crate_relative_struct_owner`) is the usual spelling; a withdrawn
    /// crate-relative spelling (`function::Method` declared in two crates)
    /// yields the full-path class identity, the key the layout is registered
    /// under. The intern leaf stays on the CAST ByteStr; this spelling is
    /// `result_ty`.
    pub(in crate::front::mir) fn cast_dest_layout_owner(&self, dest_ty: &TyRef) -> Option<String> {
        let node = strip_ty_indirections(tyref_node(dest_ty, self.llbc)?, self.llbc)?;
        let pointee_cow = one_level_pointer_pointee(node, self.llbc);
        let pointee = pointee_cow
            .as_deref()
            .and_then(|p| strip_ty_indirections(p, self.llbc))
            .unwrap_or(node);
        let id = adt_node_def_id(pointee)?;
        let decl = self.llbc.type_by_id(id)?;
        let name_path = decl.item_meta.name_path_str();
        // A crate-relative spelling withdrawn as ambiguous (`function::Method`
        // declared in two crates) keeps the crate in the class identity
        // (`tombstoned_owner_spelling`), and the layout is registered under
        // that identity, so the crate-relative path names no layout.
        let identity =
            crate::front::mir::class_identity_spelling(&name_path, self.tombstoned_leaves);
        if identity == name_path {
            return Some(identity);
        }
        let owner = crate::model::crate_relative_struct_owner(
            &name_path,
            self.graph.name.split("::").next(),
        );
        (!owner.is_empty()).then_some(owner)
    }

    /// Dest PTRTYPE for an overlay struct (`as *const Overlay`). The
    /// overlay body's `_gckind` is the source pointer's (`lltype.py`
    /// `castable`). A dest whose pointee is not overlay-eligible
    /// (`declared_raw_adt_node`) stays on [`Self::instance_narrow_for_type`].
    pub(in crate::front::mir) fn dest_overlay_ptr_lltype(
        &self,
        dest_ty: &TyRef,
        gckind: crate::translator::rtyper::lltypesystem::lltype::GcKind,
    ) -> Option<crate::translator::rtyper::lltypesystem::lltype::LowLevelType> {
        // `ann_cast_int_to_ptr` of `Ptr(STR)` is the string itself
        // (`node_is_string_value`). Overlay would recast that header as a
        // raw `SomePtr` and merge `Ptr ∪ String` with a field-load STR.
        if tyref_raw_ptr_pointee_is_string_value(dest_ty, self.llbc) {
            return None;
        }
        let pointee = tyref_peel_one_raw_ptr_node(dest_ty, self.llbc)?;
        // `ann_cast_int_to_ptr(PTRTYPE, s_int)` keeps PTRTYPE; whether that
        // is a raw `Ptr(Struct)` or a GC pointer is `PTRTYPE.TO._gckind`.
        let node = declared_raw_adt_node(
            pointee,
            self.llbc,
            self.gc_struct_ids,
            self.immutable_fields,
            &self.raw_alloc_flavor_structs,
        )?;
        let id = adt_node_def_id(node)?;
        let decl = self.llbc.type_by_id(id)?;
        let TypeDeclKind::Struct(_) = &decl.kind else {
            return None;
        };
        self.raw_struct_ptr_lltype(decl, gckind)
    }

    /// `Ptr(Struct)` of a storage-raw overlay (`lltype.py`
    /// `ann_cast_int_to_ptr`). Shared by dest overlay (`*const MapNode`)
    /// and a pointer-niche Option whose payload is `&RawStruct`.
    pub(in crate::front::mir) fn raw_struct_ptr_lltype(
        &self,
        decl: &TypeDecl,
        gckind: crate::translator::rtyper::lltypesystem::lltype::GcKind,
    ) -> Option<crate::translator::rtyper::lltypesystem::lltype::LowLevelType> {
        use crate::flowspace::model::ConstValue;
        use crate::translator::rtyper::lltypesystem::lltype::{
            LowLevelType, Ptr, Struct, frozendict,
        };
        let TypeDeclKind::Struct(fields) = &decl.kind else {
            return None;
        };
        let name = crate::model::crate_relative_struct_owner(
            decl.item_meta.name_path_str(),
            self.graph.name.split("::").next(),
        );
        let mut ll_fields = Vec::with_capacity(fields.len());
        for (i, field) in fields.iter().enumerate() {
            let fname = field_decl_name(i, field);
            let fty =
                overlay_field_lltype(&field.ty, self.llbc, self.gc_struct_ids, self.struct_fields);
            ll_fields.push((fname, fty));
        }
        let mut body = Struct::registry_fields(&name, ll_fields, gckind);
        // `_immutable_fields_` from the table harvested once for this
        // artefact (`harvest_immutable_fields_from_llbcs`), the same
        // source GC struct schemas use (`program.immutable_fields`).
        // `with_hints` rejects underscore names; overlay has `_discriminant`.
        if let Some(ranks) = type_decl_immutable_fields(decl, self.immutable_fields) {
            let mut dict = indexmap::IndexMap::new();
            for (fname, _) in ranks {
                dict.insert(ConstValue::byte_str(fname), ConstValue::Bool(true));
            }
            body._hints = frozendict::new(vec![(
                "immutable_fields".into(),
                ConstValue::Dict(std::sync::Arc::new(dict)),
            )]);
        }
        let ptr = Ptr::from_container_type(LowLevelType::Struct(Box::new(body))).ok()?;
        Some(LowLevelType::Ptr(Box::new(ptr)))
    }

    /// PTRTYPE of a niche-Option payload that is a pointer to a storage-raw
    /// ADT (`Option<&OwnedFd>`, `rffi.py` `CStruct`). `lltype.cast_int_to_ptr(PTRTYPE, addr)`
    /// returns `SomePtr(PTRTYPE)` (`lltype.py` `ann_cast_int_to_ptr`). The
    /// Option word itself stays the Address `rnone.py` `rtype_is_None`
    /// compares for an int-bank enum; a raw-struct borrow Option is already
    /// `Ptr(Struct)` (`tyref_niche_option_payload_paint`) and Discriminant
    /// stamps the null to that PTRTYPE. A fn-ptr
    /// niche has no ADT pointee and yields `None`. Enum PTRTYPE is
    /// `raw_enum_base_ptr_lltype` of the harvest enum-base row, gated by
    /// `ty_is_raw_address`. Struct PTRTYPE is the overlay `Ptr(Struct)` of
    /// a pointee whose declared `_gckind` is Raw (`declared_raw_adt_node` /
    /// `history.getkind` of `Ptr(TO)` from `TO._gckind`). A GcType seed
    /// stays Instance (`rclass.py` `getinstancerepr`).
    pub(in crate::front::mir) fn payload_storage_raw_ptr_lltype(
        &self,
        option_ty: &TyRef,
    ) -> Option<crate::translator::rtyper::lltypesystem::lltype::LowLevelType> {
        let payload = self.payload_storage_raw_payload(option_ty)?;
        let decl = self.payload_storage_raw_pointee_decl(option_ty)?;
        match &decl.kind {
            TypeDeclKind::Enum(_) => {
                if !ty_is_raw_address(
                    &payload,
                    self.llbc,
                    self.gc_struct_ids,
                    &self.raw_alloc_flavor_structs,
                ) {
                    return None;
                }
                let name = raw_address_owner_root(
                    &payload,
                    self.llbc,
                    self.tombstoned_leaves,
                    self.gc_struct_ids,
                    &self.raw_alloc_flavor_structs,
                )?;
                crate::annotator::bookkeeper::raw_enum_base_ptr_lltype(self.struct_fields?, &name)
            }
            TypeDeclKind::Struct(_) => self.raw_struct_ptr_lltype(
                decl,
                crate::translator::rtyper::lltypesystem::lltype::GcKind::Raw,
            ),
            _ => None,
        }
    }

    fn payload_storage_raw_payload(&self, option_ty: &TyRef) -> Option<TyRef> {
        if tyref_option_payload_is_fn_ptr(option_ty, self.llbc) {
            return None;
        }
        crate::front::result_exc::tyref_option_payload(option_ty, self.llbc)
    }

    fn payload_storage_raw_pointee_decl(&self, option_ty: &TyRef) -> Option<&TypeDecl> {
        let payload = self.payload_storage_raw_payload(option_ty)?;
        let payload_node = tyref_node(&payload, self.llbc)?;
        let pointee_cow = one_level_pointer_pointee(payload_node, self.llbc)?;
        let pointee =
            strip_ty_indirections(pointee_cow.as_ref(), self.llbc).unwrap_or(pointee_cow.as_ref());
        let adt = declared_raw_adt_node(
            pointee,
            self.llbc,
            self.gc_struct_ids,
            self.immutable_fields,
            &self.raw_alloc_flavor_structs,
        )?;
        let id = adt_node_def_id(adt)?;
        let decl = self.llbc.type_by_id(id)?;
        if type_decl_is_fieldless_enum(decl, self.llbc) {
            return None;
        }
        Some(decl)
    }

    /// Declared pointee of a pointer-niche Option is a raw `Struct`
    /// (`TypeDeclKind`), so Discriminant stamps both `is_` operands to
    /// that `Ptr(Struct)` bank. An Enum pointee keeps the int-bank 2-cast shape.
    pub(in crate::front::mir) fn payload_storage_raw_pointee_is_struct(
        &self,
        option_ty: &TyRef,
    ) -> bool {
        self.payload_storage_raw_pointee_decl(option_ty)
            .is_some_and(|decl| matches!(decl.kind, TypeDeclKind::Struct(_)))
    }

    /// `lltype.py` `cast_int_to_ptr` returns `nullptr(PTRTYPE.TO)` for 0;
    /// a GC destination is the same null a niche None lowers to.
    ///
    /// Int-bank destinations (`*mut u8`, `*mut c_void`, raw-flavor
    /// structs, CCHARP/VOIDP) stay on the existing int-source arms:
    /// this fires only for a `ValueType::Ref(_)` destination that is
    /// not a raw scalar address or a flavor-raw instance pointer.
    pub(in crate::front::mir) fn try_emit_const_zero_as_gc_null(
        &mut self,
        mir_bb: usize,
        operand: &Operand,
        dest_ty: &TyRef,
    ) -> Result<Option<Variable>, LowerError> {
        if !const_operand_is_zero(operand, self.llbc) {
            return Ok(None);
        }
        if !matches!(self.value_type_of(dest_ty), ValueType::Ref(_)) {
            return Ok(None);
        }
        if raw_scalar_address_value_type(dest_ty, self.llbc).is_some()
            || flavor_raw_pointer_class_root(
                dest_ty,
                self.llbc,
                self.tombstoned_leaves,
                &self.raw_alloc_flavor_structs,
            )
            .is_some()
        {
            return Ok(None);
        }
        Ok(Some(self.push_niche_null_ptr(mir_bb, dest_ty, None)?))
    }

    /// Class-root spelling of a storage-raw struct pointee (`Ptr(Struct)._name`),
    /// the same leaf `null_raw` takes
    /// (`raw_ptr_null_constant` / `raw_struct_ptr_annotation`).
    pub(in crate::front::mir) fn payload_storage_raw_struct_root(
        &self,
        option_ty: &TyRef,
    ) -> Option<String> {
        use crate::translator::rtyper::lltypesystem::lltype::{LowLevelType, PtrTarget};
        match self.payload_storage_raw_ptr_lltype(option_ty)? {
            LowLevelType::Ptr(p) => match p.TO {
                PtrTarget::Struct(st) if !st._name.is_empty() => Some(st._name),
                _ => None,
            },
            _ => None,
        }
    }

    /// `lltype.py` `cast_int_to_ptr` returns `nullptr(PTRTYPE.TO)` for 0;
    /// a GC destination is the same null a niche None lowers to.
    ///
    /// Int-bank destinations (`*mut u8`, `*mut c_void`, raw-flavor
    /// structs, CCHARP/VOIDP) stay on the existing int-source arms:
    /// this fires only for a `ValueType::Ref(_)` destination that is
    /// not a raw scalar address or a flavor-raw instance pointer.
    pub(in crate::front::mir) fn try_emit_const_zero_as_gc_null(
        &mut self,
        mir_bb: usize,
        operand: &Operand,
        dest_ty: &TyRef,
    ) -> Result<Option<Variable>, LowerError> {
        if !const_operand_is_zero(operand, self.llbc) {
            return Ok(None);
        }
        if !matches!(self.value_type_of(dest_ty), ValueType::Ref(_)) {
            return Ok(None);
        }
        if raw_scalar_address_value_type(dest_ty, self.llbc).is_some()
            || flavor_raw_pointer_class_root(
                dest_ty,
                self.llbc,
                self.tombstoned_leaves,
                &self.raw_alloc_flavor_structs,
            )
            .is_some()
        {
            return Ok(None);
        }
        Ok(Some(self.push_niche_null_ptr(mir_bb, dest_ty, None)?))
    }

    /// Int-kind source to CCHARP / VOIDP / VOIDPP (`rffi.py`,
    /// `lltype.py` `ann_cast_int_to_ptr`). A matching overlay already on
    /// the source aliases.
    pub(in crate::front::mir) fn try_emit_int_to_c_ptr(
        &mut self,
        mir_bb: usize,
        dest_ty: &TyRef,
        arg: Variable,
    ) -> Option<Variable> {
        use crate::translator::rtyper::lltypesystem::rffi::{CCHARP, VOIDP, VOIDPP};
        if tyref_is_raw_u8_ptr(dest_ty, self.llbc) {
            // `lltype_is_ccharp` is OF==Char, so VOIDP / CONST_VOIDP match
            // the shape. Alias only an exact `CCHARP` (`rffi.py` `CCHARP`);
            // a VOIDP source recasts (`ann_cast_int_to_ptr`).
            if arg.concretetype().as_ref().is_some_and(|t| t == &*CCHARP) {
                return Some(arg);
            }
            let bb_id = self.emit_bb(mir_bb);
            return Some(emit_cast_int_to_ccharp(&mut self.graph, bb_id, arg));
        }
        if tyref_is_raw_c_void_ptr(dest_ty, self.llbc) {
            if arg.concretetype().as_ref().is_some_and(|t| t == &*VOIDP) {
                return Some(arg);
            }
            let bb_id = self.emit_bb(mir_bb);
            return Some(emit_cast_int_to_voidp(&mut self.graph, bb_id, arg));
        }
        if tyref_is_raw_c_void_pp(dest_ty, self.llbc) {
            if arg.concretetype().as_ref().is_some_and(|t| t == &*VOIDPP) {
                return Some(arg);
            }
            let bb_id = self.emit_bb(mir_bb);
            return Some(emit_cast_int_to_voidpp(&mut self.graph, bb_id, arg));
        }
        None
    }

    /// Overlay dest `as *const T`. A Ref source is `lltype.cast_pointer`
    /// (`jtransform.py` `rewrite_op_cast_pointer` → `same_as`); the overlay
    /// `Ptr`'s `_gckind` is the source pointee's (`lltype.py` `castable`).
    /// A flavor-raw `Ref` (`flavor_raw_pointer_class_root`) stays Raw.
    /// Any other source is 2-arg `cast_int_to_ptr` of a raw overlay
    /// (`ann_cast_int_to_ptr`).
    pub(in crate::front::mir) fn emit_dest_overlay_cast(
        &mut self,
        bb_id: BlockId,
        src_kind: Option<&ValueType>,
        src_ty: Option<&TyRef>,
        arg: Variable,
        dest_ty: &TyRef,
    ) -> Option<Variable> {
        use crate::translator::rtyper::lltypesystem::lltype::GcKind;
        if matches!(src_kind, Some(ValueType::Ref(_))) {
            let gckind = overlay_source_gckind(
                src_kind,
                src_ty,
                self.llbc,
                self.tombstoned_leaves,
                &self.raw_alloc_flavor_structs,
            );
            let ptr_ty = self.dest_overlay_ptr_lltype(dest_ty, gckind)?;
            Some(emit_dest_typed_cast_pointer(
                &mut self.graph,
                bb_id,
                arg,
                ptr_ty,
            ))
        } else {
            let ptr_ty = self.dest_overlay_ptr_lltype(dest_ty, GcKind::Raw)?;
            Some(emit_dest_typed_cast_int_to_ptr(
                &mut self.graph,
                bb_id,
                arg,
                ptr_ty,
            ))
        }
    }

    /// GC object start as `*u8` is `rffi.cast` onto CCHARP (`rffi.py`
    /// `CCHARP`): `cast_ptr_to_int` then `cast_int_to_ptr`.
    pub(in crate::front::mir) fn emit_gc_ref_as_ccharp(
        &mut self,
        mir_bb: usize,
        ptr: Variable,
    ) -> Variable {
        // Already CCHARP (`rffi.py` `CCHARP`): `ensure_window_ccharp` aliases.
        // A GC start still `rffi.cast`s (`cast_ptr_to_int` then `cast_int_to_ptr`).
        if ptr.concretetype().as_ref().is_some_and(lltype_is_ccharp)
            && !self.var_is_gc_ref_value(&ptr)
        {
            return ptr;
        }
        let bb_id = self.emit_bb(mir_bb);
        let ccharp = emit_rffi_cast_to_carray_ptr(
            &mut self.graph,
            bb_id,
            ptr,
            &crate::translator::rtyper::lltypesystem::lltype::LowLevelType::Char,
        );
        stamp_as_ccharp(&ccharp);
        ccharp
    }

    /// Dest `*u8` is CCHARP (`rffi.py` `CCHARP`). An int-kind source is
    /// already that word. Anything else (GC start or raw `*c_char`)
    /// `rffi.cast`s except inside an items-base accessor (`cast_ptr_to_adr`).
    pub(in crate::front::mir) fn bind_raw_u8_dest(
        &mut self,
        mir_bb: usize,
        dest_local: usize,
        dest_ty: &TyRef,
    ) {
        if !tyref_is_raw_u8_ptr(dest_ty, self.llbc) {
            return;
        }
        let dest_var = self
            .local_var
            .get(dest_local)
            .and_then(|slot| slot.as_ref().and_then(|value| value.one().ok()));
        if let Some(var) = dest_var {
            if graph_is_items_block_base_accessor(&self.graph.name)
                || var.concretetype().as_ref().is_some_and(lltype_is_ccharp)
            {
                return;
            }
            if self.var_is_int_kind(&var) {
                // `rbuiltin.py rtype_cast_int_to_ptr` creates a result with
                // the destination repr; do not change the source Variable's type.
                let bb_id = self.emit_bb(mir_bb);
                let ccharp = emit_cast_int_to_ccharp(&mut self.graph, bb_id, var);
                self.local_var[dest_local] = Some(LocalValue::One(ccharp));
            } else {
                let ccharp = self.emit_gc_ref_as_ccharp(mir_bb, var);
                self.local_var[dest_local] = Some(LocalValue::One(ccharp));
            }
        }
    }

    /// Result cell stamped through `valuetype_to_concrete_for_legacy`.
    pub(in crate::front::mir) fn alloc_legacy_result(&mut self, ty: &ValueType) -> Variable {
        let concrete = crate::codewriter::type_state::valuetype_to_concrete_for_legacy(
            ty,
            &self.raw_alloc_flavor_structs,
        );
        self.graph.alloc_value_var_with_type(concrete)
    }

    /// `flatten.py make_return` reads `getkind(returnblock.inputargs[0].concretetype)`.
    /// Stamp that cell (and the returned value) from the declared output type,
    /// the same `FUNC.RESULT` step `valuetype_to_concrete_for_legacy` owns.
    pub(in crate::front::mir) fn stamp_declared_return(&mut self, ret: &Variable) {
        let Some(local0) = self.body.locals.locals.first() else {
            return;
        };
        let declared_ty = tyref_to_value_type_with(
            &local0.ty,
            self.llbc,
            self.tombstoned_leaves,
            self.gc_struct_ids,
            &self.raw_alloc_flavor_structs,
            self.struct_fields,
        );
        // Items-base adapters return PyPy's GcArray header (`rlist.py ll_items`).
        // The host's `*u8` spelling describes the interior address it replaces.
        // `history.py getkind` of a by-value raw struct is `'int'`, the
        // same kind FUNC.RESULT and the caller's result use.
        let declared_ty = if graph_is_items_block_base_accessor(&self.graph.name) {
            ValueType::Ref(None)
        } else if tyref_call_signature_raw_value(
            &local0.ty,
            self.llbc,
            self.tombstoned_leaves,
            self.gc_struct_ids,
            &self.raw_alloc_flavor_structs,
        ) {
            // Looked-inside by-value raw overlay (`lltype.malloc` flavor raw):
            // `flatten.py` `make_return` reads getkind of the returnblock.
            // An interned GC instance (`InstanceRepr.lowleveltype`) stays Ref.
            raw_value_getkind(
                declared_ty,
                &[&local0.ty],
                self.llbc,
                self.gc_struct_ids,
                &self.raw_alloc_flavor_structs,
            )
        } else {
            declared_ty
        };
        // Flavor-raw `Ref(Some(name))` is Signed at the CFG
        // (`valuetype_to_concrete_for_legacy` / `history.getkind` int).
        // A looked-inside overlay that stayed `Ref(None)` is GcRef.
        let concrete = crate::codewriter::type_state::valuetype_to_concrete_for_legacy(
            &declared_ty,
            &self.raw_alloc_flavor_structs,
        );
        // Looked-inside scalar FUNC.RESULT (`history.py` getkind int /
        // float). A ConstRefAddr of a FnPtrCell / OnceLock<fn> is
        // already Address; painting the declared ADT as GCREF would
        // overwrite that (`bookkeeper.py` immutablevalue of a module
        // object is the cell's address). A refs-row OnceLock<T>
        // ConstRefAddr is already Unknown; painting the declared ADT
        // as Signed would overwrite that (adapter last arm is GCREF).
        if !matches!(
            concrete,
            crate::model::ConcreteType::Signed | crate::model::ConcreteType::Float
        ) {
            return;
        }
        if self.graph.blocks.iter().any(|block| {
            block.operations.iter().any(|op| {
                matches!(&op.kind, crate::model::OpKind::ConstRefAddr(_))
                    && op.result.as_ref() == Some(ret)
            })
        }) {
            return;
        }
        FunctionGraph::set_concretetype_of_inline(ret, concrete);
        if let Some(returnvar) = self.graph.blocks[self.graph.returnblock.0]
            .inputargs
            .first()
        {
            FunctionGraph::set_concretetype_of_inline(returnvar, concrete);
        }
    }

    /// The marker call a same-bank pointer-to-pointer reinterpret lowers
    /// to, or `None` when the cast simply aliases its operand.
    ///
    /// Three shapes share this decision, so both `Cast` lowering arms route
    /// through here:
    ///
    /// * **erase** — `p as *mut u8` drops the pointee class.  Aliasing
    ///   would keep `SomeInstance(PyFrame)` on a value whose declared type
    ///   is a bare byte pointer, so a callee taking `*mut u8` from
    ///   heterogeneous heap blocks (`gc_hook::try_gc_owns_object`,
    ///   `try_gc_write_barrier`) unions `PyFrame ∪ ItemsBlock` at its slot
    ///   0 and blocks with "cannot unify instances with no common base
    ///   class".  `llmemory.cast_ptr_to_adr` is the upstream erasure: a
    ///   GC ownership / write-barrier hook operates on a type-erased
    ///   `Address`, never on `Ptr(instance)`.  `__cast_address_intrinsic` is
    ///   that erasure — its annotator drops the classdef, which is the
    ///   annotation a pointee-less raw pointer already carries here, so
    ///   the erased callers and the callers that pass an untyped `*mut u8`
    ///   straight through agree on one annotation.
    /// * **narrow** — `obj as *const RegisteredStruct`; see
    ///   `__cast_instance_intrinsic` below.
    /// * **dest-Str** — `shadow_stack_get(slot) as *mut Utf8Str` (or the
    ///   `{hash, len}` overlay), a GCREF / `PyObjectRef` recast, or
    ///   immortal `alloc_varsize_with_gc_header_immortal` `*mut u8` as
    ///   STR (`rstr.py` `mallocstr`). Dest layout is rstr `STR`
    ///   (`is_rstr_str_layout_declaration`) even when dest_kind is
    ///   `Ref(Utf8Str)` (registered GC ptr) or src is an int-banked
    ///   pointer (`*mut u8`). `Ref` and `Str` share bank 1, so aliasing
    ///   keeps `SomePtr(GCREF)` on a `*mut Utf8Str` local and
    ///   `mergeinputargs` panics `Ptr ∪ String`. Upstream
    ///   `op_gc_restore_root` recasts with the livevar's own lltype
    ///   (`cast_adr_to_ptr` → `Ptr(STR)` / `SomeString`);
    ///   `GCRefRepr.convert_from_to` is `cast_opaque_ptr` onto
    ///   `r_to.lowleveltype`. Stamp `__cast_instance_intrinsic` with
    ///   `ValueType::Str`, not
    ///   [`Self::instance_narrow_for_type`]'s default `Ref(Some(root))`.
    /// * **dest-GCREF** — `p as *mut GCREFOpaque`. Split on the source
    ///   pointee's gckind ([`Self::ptr_pointee_is_gc`]): a GC pointee is
    ///   `annlowlevel.py` `cast_instance_to_gcref` /
    ///   `lltype.py` `cast_opaque_ptr` ([`Self::recast_instance_to_gcref`]);
    ///   a raw pointer (tuple storage, `*mut u8`, VOIDP) is `rffi.py`
    ///   `cast` → `lltype.py` `force_cast` ([`Self::recast_raw_ptr_to_gcref`]).
    ///   Both annotate `lltype_to_annotation(GCREF)` (`SomePtr`).
    ///   GCREF→GCREF stays an alias. A genuine integer keeps
    ///   `cast_int_to_ptr`.
    /// * **recast GCREF** — a value-model word occupying a GCREF slot
    ///   (`*mut GCREFOpaque` / `pin_root`'s last argument). RPython
    ///   recasts a typed GC pointer into that slot with `cast_opaque_ptr`
    ///   (`rgcref.py` `pairtype(Repr, GCRefRepr).convert_from_to`).
    ///   `as PyObjectRef` of a `Str` aliases: the pin helper recasts its
    ///   last argument when the call survives (`desugar/call.rs`
    ///   `callee_pin_gcref_arg`). Recasting the body's SSA to GCREF
    ///   makes `is_(p, None)` of that word fold False (`binaryop.py`
    ///   `is__default`, `SomePtr.can_be_none` is false).
    ///
    /// A `Ref` source is required for the narrow / address arms. A
    /// Primitive `usize as *const Struct` is `cast_int_to_ptr`. An
    /// Address-stamped word (`llmemory.Address`) is `gen_cast`
    /// `cast_adr_to_ptr` ([`Self::address_to_classed_ptr`]). Dest-Str is
    /// the STR exception for a pointer source (`rbuiltin.py` `gen_cast`).
    /// Dest-Str restore is `Ref → Str` only (`op_gc_restore_root` /
    /// `GCRefRepr.convert_from_to`). A `Str` source is already the
    /// string representation; an rstr dest aliases that word. A GCREF
    /// dest still recasts a `Str` source ([`Self::cast_src_is_pointer`]).
    pub(in crate::front::mir) fn dest_ty_is_rstr_str(&self, dest_ty: &TyRef) -> bool {
        self.dest_rstr_str_layout_root(dest_ty).is_some()
            || tyref_is_string_value(dest_ty, self.llbc)
            || tyref_raw_ptr_pointee_is_string_value(dest_ty, self.llbc)
    }

    /// Dest class root when dest is an rstr `STR` layout
    /// (`ptr_cast_marker` dest-Str first arm: `tyref_class_root_with`
    /// + `is_rstr_str_layout_declaration`). Wrappers (`StrKey`) and
    /// string-valued dests without that layout yield `None`.
    pub(in crate::front::mir) fn dest_rstr_str_layout_root(
        &self,
        dest_ty: &TyRef,
    ) -> Option<String> {
        tyref_class_root_with(dest_ty, self.llbc, self.tombstoned_leaves)
            .filter(|root| is_rstr_str_layout_declaration(root))
    }

    /// Pointer-ness of a dest-STR restore source (`rbuiltin.py` `gen_cast`:
    /// Ptr→Ptr is `cast_pointer`; Primitive→Ptr is `cast_int_to_ptr`).
    /// When the source Rust type is available, [`one_level_pointer_pointee`]
    /// (`*mut`/`*const`, `&`/`&mut`, thin `Box`, `NonNull`) or a
    /// string-family value (`tyref_is_string_value`: rstr `STR` is
    /// `Ptr(STR)`). Otherwise `Ref(_)` / `Str` or a stamped CCHARP /
    /// GCREF concretetype (`<*mut T>::cast`). A `Str` source is that
    /// same pointer: dest-Str restore aliases it, and a GCREF dest
    /// recasts it.
    pub(in crate::front::mir) fn cast_src_is_pointer(
        &self,
        src_ty: Option<&TyRef>,
        src_kind: Option<&ValueType>,
        arg: &Variable,
    ) -> bool {
        if let Some(ty) = src_ty {
            return tyref_node(ty, self.llbc)
                .is_some_and(|node| one_level_pointer_pointee(node, self.llbc).is_some())
                || tyref_is_string_value(ty, self.llbc);
        }
        matches!(src_kind, Some(ValueType::Ref(_) | ValueType::Str))
            || arg.concretetype().as_ref().is_some_and(|ct| {
                lltype_is_ccharp(ct)
                    || ct == &*crate::translator::rtyper::lltypesystem::lltype::GCREF
            })
    }

    /// `rbuiltin.py` `gen_cast` when `ORIG == llmemory.Address` and `TGT`
    /// is a `Ptr` of a classed struct: `cast_adr_to_ptr` of a prebuilt
    /// address is that object's `ConstPtr` (`bookkeeper.py`
    /// `Bookkeeper.immutablevalue` / `rclass.py`
    /// `InstanceRepr.convert_const`). Same shape as a STRUCT OnceLock
    /// payload: `__cast_instance_intrinsic[<T>]` of the Address word.
    /// A Primitive integer keeps `cast_int_to_ptr`.
    pub(in crate::front::mir) fn address_to_classed_ptr(
        &mut self,
        dest_ty: &TyRef,
        arg: &Variable,
        src_ty: Option<&TyRef>,
    ) -> Option<(OpKind, Variable)> {
        if !matches!(
            arg.concretetype(),
            Some(crate::translator::rtyper::lltypesystem::lltype::LowLevelType::Address)
        ) {
            return None;
        }
        if !matches!(self.value_type_of(dest_ty), ValueType::Ref(_)) {
            return None;
        }
        self.ptr_cast_marker(
            Some(&ValueType::Ref(None)),
            None,
            dest_ty,
            arg,
            true,
            src_ty,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::front::mir) fn ptr_cast_marker(
        &mut self,
        src_kind: Option<&ValueType>,
        src_root: Option<&str>,
        dest_ty: &TyRef,
        arg: &Variable,
        src_is_pointer: bool,
        src_ty: Option<&TyRef>,
    ) -> Option<(OpKind, Variable)> {
        // `get().0 as *mut T` of an erased guard is the loaded word.
        // A dest-class narrow would hide that FieldRead; `deref_mut`
        // retargets the word to the pointee class.
        if self.guard_root_word(arg).is_some() {
            return None;
        }

        let dest_kind = self.value_type_of(dest_ty);
        // Dest-Str restore first: GCREF / FieldRead Str / immortal
        // `*mut u8` → rstr `STR` (`op_gc_restore_root` /
        // `GCRefRepr.convert_from_to`). Dest layout is rstr `STR`
        // (`is_rstr_str_layout_declaration`) even when dest_kind is
        // `Ref(Utf8Str)` or src is not `Ref`. Wrappers around a STR
        // pointer (`celldict::StrKey` / `dictmultiobject::BytesKey`)
        // are not this layout.
        // `rbuiltin.py` `gen_cast`: Ptr→Ptr is `cast_pointer`;
        // Primitive→Ptr is `cast_int_to_ptr`. A genuine integer never
        // takes the pointer-only instance cast.
        // `__cast_instance_intrinsic` of a string root (`builtin.py`)
        // requires a pointer operand; `i64 as *mut Utf8Str`
        // (`alloc_utf8_payload`) stays the identity alias.
        // Dest-Str restore is `Ref → Str` only. A `Str` source is
        // already the string representation (`ValueType::Str`);
        // recasting it onto rstr `STR` manufactures a Wtf8 instance
        // view (`rewrite_wtf8_view_strlen`).
        if matches!(src_kind, Some(ValueType::Str))
            && self.dest_rstr_str_layout_root(dest_ty).is_some()
        {
            return None;
        }
        if let Some(root) = tyref_class_root_with(dest_ty, self.llbc, self.tombstoned_leaves)
            && is_rstr_str_layout_declaration(&root)
            && matches!(src_kind, Some(ValueType::Ref(_)))
        {
            if !src_is_pointer {
                return None;
            }
            let res = self
                .graph
                .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
            // `op_gc_restore_root` / `GCRefRepr.convert_from_to` yields
            // `Ptr(STR)` (`rstr.py` `STRPTR`). Same stamp as a same-type
            // `cast_pointer` (`stamp_as_rstr_str` on the aliased word).
            stamp_as_rstr_str(&res);
            return Some((
                crate::model::cast_instance_call_result(root, arg.clone(), ValueType::Str),
                res,
            ));
        }
        // `pairtype(Repr, GCRefRepr).convert_from_to` (`rgcref.py`): the
        // dest is a GCREF slot (`pin_root` / `gc_root_pin_path`). The
        // annotator already accepts the source value on a GCREF root
        // (`cast_instance_intrinsic` `root == "GCREF"`). After dest-Str
        // so a dest rstr `STR` with dest_kind `Ref(Utf8Str)` is not
        // stolen into GCREF. A `Str` source is a pointer under
        // [`Self::cast_src_is_pointer`]; dest-Str aliases an rstr dest
        // and only a GCREF dest recasts here. `as PyObjectRef` of a `Str`
        // aliases so `is_(s, None)` keeps `SomeString.can_be_none`
        // (`binaryop.py` `is__default`). `cast_instance_call("GCREF")`
        // is `Ref(Some("GCREF"))`, the same dest as
        // [`Self::recast_instance_to_gcref`].
        if matches!(src_kind, Some(ValueType::Str)) && tyref_is_gcref_spelling(dest_ty, self.llbc) {
            let res = self
                .graph
                .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
            return Some((crate::model::cast_instance_call("GCREF", arg.clone()), res));
        }
        // dest-GCREF (`*mut GCREFOpaque` / `llmemory.GCREF`). Split on
        // the source pointee's gckind (`ptr_pointee_is_gc`):
        // GC → `annlowlevel.py` `cast_instance_to_gcref` /
        // `lltype.py` `cast_opaque_ptr`; raw → `rffi.py` `cast` /
        // `lltype.py` `force_cast`. Run before the `Ref` gate so a
        // classdef-less raw pointer (`*mut (Vec, Vec)` kwargs storage)
        // still annotates `lltype_to_annotation(GCREF)` (`SomePtr`).
        // GCREF→GCREF stays an alias (`same_as`). An int source is
        // `cast_int_to_ptr`, not this erase.
        if tyref_is_gcref_spelling(dest_ty, self.llbc) {
            let producer = resolve_to_producer_op(&self.graph, arg).and_then(|(block_id, idx)| {
                self.graph
                    .blocks
                    .iter()
                    .find(|block| block.id == block_id)
                    .and_then(|block| block.operations.get(idx))
            });
            let producer_ty = producer.and_then(|op| match &op.kind {
                OpKind::Call { result_ty, .. }
                | OpKind::UnaryOp { result_ty, .. }
                | OpKind::BinOp { result_ty, .. }
                | OpKind::Input { ty: result_ty, .. }
                | OpKind::FieldRead { ty: result_ty, .. }
                | OpKind::LoadStatic { ty: result_ty, .. } => Some(result_ty),
                _ => None,
            });
            let src_already_gcref = match producer_ty {
                Some(ValueType::Ref(Some(root))) => {
                    crate::annotator::bookkeeper::is_gcref_type_spelling(root)
                }
                _ => match src_kind {
                    Some(ValueType::Ref(Some(root))) => {
                        crate::annotator::bookkeeper::is_gcref_type_spelling(root)
                    }
                    Some(ValueType::Ref(_)) => {
                        src_root.is_some_and(crate::annotator::bookkeeper::is_gcref_type_spelling)
                    }
                    _ => false,
                },
            };
            if src_already_gcref {
                return None;
            }
            if src_is_pointer || matches!(src_kind, Some(ValueType::Ref(_))) {
                if self.src_gcref_cast_is_gc_pointee(
                    src_ty,
                    producer.map(|op| &op.kind),
                    producer_ty,
                    src_kind,
                    src_root,
                ) {
                    return Some(self.recast_instance_to_gcref(arg));
                }
                return Some(self.recast_raw_ptr_to_gcref(arg));
            }
            return None;
        }
        if !matches!(src_kind, Some(ValueType::Ref(_))) {
            return None;
        }
        if !matches!(dest_kind, ValueType::Ref(_)) {
            return None;
        }
        let (segments, result_ty) =
            if src_root.is_some() && tyref_is_raw_byte_ptr(dest_ty, self.llbc) {
                (
                    vec![crate::runtime_names::shims::CAST_ADDRESS.to_string()],
                    ValueType::Ref(None),
                )
            } else {
                let kind = self.instance_narrow_for_type(dest_ty, arg, src_root)?;
                let res_ty = match &kind {
                    OpKind::Call { result_ty, .. } => result_ty.clone(),
                    _ => tyref_to_value_type_with(
                        dest_ty,
                        self.llbc,
                        self.tombstoned_leaves,
                        self.gc_struct_ids,
                        &self.raw_alloc_flavor_structs,
                        self.struct_fields,
                    ),
                };
                let res = self.alloc_legacy_result(&res_ty);
                return Some((kind, res));
            };
        let res = self.alloc_legacy_result(&result_ty);
        Some((
            OpKind::Call {
                target: CallTarget::function_path(segments),
                args: crate::model::call_args(vec![arg.clone()]),
                result_ty,
            },
            res,
        ))
    }

    /// `*mut A as *mut B` when both owners are declared Raw. Both words are
    /// `ValueType::Int`, so [`Self::ptr_cast_marker`] declines and an alias
    /// would keep `SomePtr(A)` on a value whose fields are B's. The marker
    /// result stays in the int bank; the annotator replaces the pointee.
    pub(in crate::front::mir) fn raw_owner_retype(
        &mut self,
        src_kind: Option<&ValueType>,
        src_root: Option<&str>,
        dest_ty: &TyRef,
        arg: &Variable,
    ) -> Option<(OpKind, Variable)> {
        if !matches!(src_kind, Some(ValueType::Int | ValueType::Unsigned)) {
            return None;
        }
        let dest_root = raw_address_owner_root(
            dest_ty,
            self.llbc,
            self.tombstoned_leaves,
            self.gc_struct_ids,
            &self.raw_alloc_flavor_structs,
        )?;
        if src_root == Some(dest_root.as_str()) {
            return None;
        }
        let res = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        Some((
            crate::model::cast_instance_call_result(dest_root, arg.clone(), ValueType::Int),
            res,
        ))
    }

    /// `*mut Raw as isize` stays in the int bank, but the annotation must
    /// become `SomeInteger`. Aliasing would leave `SomePtr` on a signed op.
    pub(in crate::front::mir) fn raw_ptr_to_signed(
        &mut self,
        mir_bb: usize,
        src_is_raw: bool,
        dest_ty: &TyRef,
        arg: &Variable,
    ) -> Option<(OpKind, Variable)> {
        if !src_is_raw || !self.dest_is_plain_signed_int(dest_ty) {
            return None;
        }
        let word = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Signed);
        self.cast_ptr_to_int_src.insert(word.clone(), arg.clone());
        let word_op = OpKind::Call {
            target: CallTarget::FunctionPath {
                segments: [
                    "rpython",
                    "rtyper",
                    "lltypesystem",
                    "lltype",
                    "cast_ptr_to_int",
                ]
                .into_iter()
                .map(str::to_string)
                .collect(),
                resolved_path: None,
                fun_decl_id: None,
                generic_rust_args: Vec::new(),
                specialization: crate::parse::GraphSpecialization::Regular,
                is_closure_body: false,
            },
            args: crate::model::call_args(vec![arg.clone()]),
            result_ty: ValueType::Int,
        };
        Some(self.narrow_raw_ptr_word(mir_bb, word_op, word, false, dest_ty))
    }

    pub(in crate::front::mir) fn dest_is_plain_signed_int(&self, ty: &TyRef) -> bool {
        if tyref_is_raw_pointer(ty, self.llbc)
            || ty_is_raw_address(
                ty,
                self.llbc,
                self.gc_struct_ids,
                &self.raw_alloc_flavor_structs,
            )
            || raw_scalar_address_value_type(ty, self.llbc).is_some()
        {
            return false;
        }
        matches!(self.value_type_of(ty), ValueType::Int | ValueType::Int128)
    }

    /// `*mut Raw as usize`. The word stays in the int bank; `r_uint` changes
    /// the annotation from `SomePtr` to unsigned. Same call the `UnaryOp::Cast`
    /// arm emits.
    pub(in crate::front::mir) fn raw_ptr_to_unsigned(
        &mut self,
        mir_bb: usize,
        src_is_raw: bool,
        dest_ty: &TyRef,
        arg: &Variable,
    ) -> Option<(OpKind, Variable)> {
        if !src_is_raw || !self.dest_is_plain_unsigned(dest_ty) {
            return None;
        }
        let bb_id = self.emit_bb(mir_bb);
        let signed = push_cast_ptr_to_int(&mut self.graph, bb_id, arg.clone());
        self.cast_ptr_to_int_src.insert(signed.clone(), arg.clone());
        let word = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.raw_address_uint_src.insert(word.clone(), arg.clone());
        let word_op = OpKind::Call {
            target: CallTarget::FunctionPath {
                segments: ["rpython", "rlib", "rarithmetic", "r_uint"]
                    .into_iter()
                    .map(str::to_string)
                    .collect(),
                resolved_path: None,
                fun_decl_id: None,
                generic_rust_args: Vec::new(),
                specialization: crate::parse::GraphSpecialization::Regular,
                is_closure_body: false,
            },
            args: crate::model::call_args(vec![signed]),
            result_ty: ValueType::Unsigned,
        };
        Some(self.narrow_raw_ptr_word(mir_bb, word_op, word, true, dest_ty))
    }

    /// A pointer-to-integer cast yields the machine word. A narrower
    /// destination then takes the same mask or sign-extend as
    /// [`Self::materialize_int_cast`].
    pub(in crate::front::mir) fn narrow_raw_ptr_word(
        &mut self,
        mir_bb: usize,
        word_op: OpKind,
        word: Variable,
        src_unsigned: bool,
        dest_ty: &TyRef,
    ) -> (OpKind, Variable) {
        let src_bits = (crate::layout::target_word_size() * 8) as u32;
        let Some((dst_bits, dst_unsigned)) = self.literal_int_width(dest_ty) else {
            return (word_op, word);
        };
        // On a 32-bit target the address is a machine word. `i64` /
        // `u64` are longlong, so the 64-bit box identity does not apply.
        // `longlongmask` / `ulonglongmask` coerce through `inputargs`.
        if dst_bits > 64 {
            let bb_id = self.emit_bb(mir_bb);
            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: Some(word.clone()),
                kind: word_op,
            });
            // `cast_ptr_to_int` yields `Signed`. `ulonglonglongmask` on
            // `Signed` sign-extends, so a wasm32 address at or above
            // `0x80000000` becomes negative. `r_uint` first, matching the
            // 64-bit widen below.
            let address = if src_unsigned {
                word
            } else {
                let unsigned_word = self
                    .graph
                    .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                    result: Some(unsigned_word.clone()),
                    kind: rarithmetic_mask("r_uint", word, ValueType::Unsigned),
                });
                unsigned_word
            };
            let res = self
                .graph
                .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
            if dst_unsigned {
                return (
                    rarithmetic_mask("ulonglonglongmask", address, ValueType::UInt128),
                    res,
                );
            }
            // Zero-extend to `UnsignedLongLongLong`, then retype to signed i128.
            let widened = self
                .graph
                .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: Some(widened.clone()),
                kind: rarithmetic_mask("ulonglonglongmask", address, ValueType::UInt128),
            });
            return (
                rarithmetic_mask("longlonglongmask", widened, ValueType::Int128),
                res,
            );
        }
        if dst_bits > src_bits {
            let bb_id = self.emit_bb(mir_bb);
            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: Some(word.clone()),
                kind: word_op,
            });
            let res = self
                .graph
                .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
            if dst_unsigned {
                return (
                    rarithmetic_mask("ulonglongmask", word, ValueType::Unsigned),
                    res,
                );
            }
            // The address is an unsigned bit pattern. `cast_ptr_to_int`
            // yields `Signed`, and `ulonglongmask` on `Signed` selects
            // `cast_int_to_ulonglong` (`ullong_from_int`), which
            // sign-extends. `r_uint` first so the widen is
            // `ullong_from_uint`, then retype to signed longlong.
            let masked = if src_unsigned {
                word
            } else {
                let unsigned_word = self
                    .graph
                    .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                    result: Some(unsigned_word.clone()),
                    kind: rarithmetic_mask("r_uint", word, ValueType::Unsigned),
                });
                unsigned_word
            };
            let widened = self
                .graph
                .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: Some(widened.clone()),
                kind: rarithmetic_mask("ulonglongmask", masked, ValueType::Unsigned),
            });
            return (
                rarithmetic_mask("longlongmask", widened, ValueType::Int),
                res,
            );
        }
        let Some(action) = int_cast_action(src_bits, src_unsigned, dst_bits, dst_unsigned) else {
            return (word_op, word);
        };
        if !matches!(action, IntCastAction::And(_) | IntCastAction::SignExt(_)) {
            return (word_op, word);
        }
        let bb_id = self.emit_bb(mir_bb);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(word.clone()),
            kind: word_op,
        });
        match self.materialize_int_cast(
            mir_bb,
            (src_bits, src_unsigned),
            (dst_bits, dst_unsigned),
            word.clone(),
        ) {
            Some((Some(op), res)) => (op, res),
            _ => (
                OpKind::UnaryOp {
                    op: "same_as".to_string(),
                    operand: word.clone(),
                    result_ty: if src_unsigned {
                        ValueType::Unsigned
                    } else {
                        ValueType::Int
                    },
                },
                word,
            ),
        }
    }

    pub(in crate::front::mir) fn dest_is_plain_unsigned(&self, ty: &TyRef) -> bool {
        if tyref_is_raw_pointer(ty, self.llbc)
            || ty_is_raw_address(
                ty,
                self.llbc,
                self.gc_struct_ids,
                &self.raw_alloc_flavor_structs,
            )
            || raw_scalar_address_value_type(ty, self.llbc).is_some()
        {
            return false;
        }
        matches!(
            self.value_type_of(ty),
            ValueType::Unsigned | ValueType::UInt128
        )
    }

    /// rmodel.py::pairtype(Repr, VoidRepr).convert_from_to returns an actual
    /// Constant(None, Void). Keep its definition in the input graph until the
    /// flowspace adapter inlines it; an undefined Void variable is not a
    /// constant and framestate must not propagate it as an initialized local.
    pub(in crate::front::mir) fn emit_unit(&mut self, bb_id: BlockId) -> Variable {
        let unit = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Void);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(unit.clone()),
            kind: OpKind::ConstNone,
        });
        unit
    }

    /// Keep a dyn-call / ICT-method receiver as a pointer-valued word.
    ///
    /// `resolve_operand` of `&ZST` yields `emit_unit` (Void). rustc still
    /// passes that pointer; RPython method `indirect_call` always has self
    /// (`FunctionReprBase.call`). `same_as` cannot recast Void: the
    /// flowspace adapter discards `result_ty`, the annotator preserves the
    /// operand annotation, and `rtype_same_as` emits the operand's original
    /// Void representation.
    ///
    /// Dyn call: the receiver is the fat pointer's DATA word, read from
    /// the same fat field the vtable word (`FatMeta`) is read from.
    /// Direct call to a ZST impl: a non-null aligned pointer constant
    /// (`ConstRefAddr`). Kind is Ref for the whole family: RPython
    /// `class DictStrategy(object)` and every subclass is a GC instance,
    /// so `history.getkind` of that Ptr is `'ref'`. rustc mixes ZST
    /// unit-struct impls with GC `ModuleDictStrategy`; one
    /// `indirect_call` has one FUNC type, so the family is one kind.
    /// A GC strategy stays a GC root (`walk_bh_regs` / `drag_out_root`).
    /// A ZST dummy in `registers_r` is a non-nursery constant
    /// (`walk_bh_regs` passes those through).
    pub(in crate::front::mir) fn keep_dyn_call_receiver(
        &mut self,
        mir_bb: usize,
        args: &mut [Variable],
    ) {
        let Some(recv) = args.first_mut() else {
            return;
        };
        let bb_id = self.emit_bb(mir_bb);
        if let Some(data) = self.dyn_receiver_data_word(bb_id, recv) {
            *recv = data;
            return;
        }
        if crate::model::FunctionGraph::concretetype_of(recv) == crate::model::ConcreteType::Void {
            *recv = self.emit_zst_self_address(bb_id);
        }
    }

    /// Record a dest-only Unsize `VTable(TraitImpl { id }, _)` against the
    /// data-word Variable the dest aliases.
    fn record_unsize_vtable_impl(&mut self, cast: &serde_json::Value, data_word: &Variable) {
        if let Some(impl_id) = unsize_cast_vtable_impl_id(cast, self.llbc) {
            self.unsize_vtable_impl.insert(data_word.id(), impl_id);
        }
    }

    /// TraitImpl id recorded for `recv`, following block-input copies.
    fn unsize_impl_id_of(&self, recv: &Variable) -> Option<u64> {
        let mut id = recv.id();
        let mut seen = std::collections::HashSet::new();
        loop {
            if let Some(&impl_id) = self.unsize_vtable_impl.get(&id) {
                return Some(impl_id);
            }
            if !seen.insert(id) || seen.len() > 64 {
                return None;
            }
            match self.input_copied_from.get(id) {
                Some(next) => id = next,
                None => return None,
            }
        }
    }

    /// Direct `Call` of the Unsize-named impl method (or the trait default
    /// the impl inherits). Same `OpKind::Call` [`trait_method_on_known_receiver`]
    /// feeds the concrete-receiver path.
    ///
    /// `rpbc.py FunctionReprBase.call`: a Constant funcptr is a direct_call;
    /// an Unsize vtable is a constant.
    pub(in crate::front::mir) fn unsize_constant_vtable_direct_call(
        &self,
        reg: &RegularCall,
        args: &[Variable],
        result_ty: ValueType,
    ) -> Option<OpKind> {
        let recv = args.first()?;
        let impl_id = self.unsize_impl_id_of(recv)?;
        let CallKind::Trait(payload) = &reg.kind else {
            return None;
        };
        let method_idx = payload.as_array()?.get(1)?.as_u64()?;
        let (fn_id, segments) = impl_method_call_segments(self.llbc, impl_id, method_idx)?;
        Some(OpKind::Call {
            target: CallTarget::function_path(segments).with_fun_decl_id(fn_id),
            args: crate::model::call_args(args.to_vec()),
            result_ty,
        })
    }

    /// `ClassRepr.getclsfield`: the method slot is a field read off the
    /// vtable word. Path B's Trait-on-dyn call has no MIR `Field[Adt({vtable}),
    /// slot]` operand, so this synthesizes the same `FieldRead` Path A's
    /// `resolve_operand` of that projection already emits.
    pub(in crate::front::mir) fn emit_vtable_method_slot_read(
        &mut self,
        mir_bb: usize,
        receiver: &Variable,
        trait_decl_path: &str,
        method_name: &str,
    ) -> Variable {
        let vtable_path = format!("{trait_decl_path}::{{vtable}}");
        let owner_root =
            tombstoned_owner_spelling(&vtable_path, "{vtable}", self.tombstoned_leaves);
        let owner_id = majit_ir::descr::StructId::from_canonical(&owner_root);
        let funcptr = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        let bb_id = self.emit_bb(mir_bb);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(funcptr.clone()),
            kind: OpKind::FieldRead {
                base: receiver.clone(),
                field: FieldDescriptor::new(format!("method_{method_name}"), Some(owner_root))
                    .with_owner_id(Some(owner_id))
                    .with_base_is_deref(true),
                ty: ValueType::Int,
                pure: true,
            },
        });
        funcptr
    }

    /// Fat-pointer DATA word of `recv`, or `None` when `recv` is not a
    /// fat field (direct ZST `&self` uses [`Self::emit_zst_self_address`]).
    pub(in crate::front::mir) fn dyn_receiver_data_word(
        &mut self,
        bb_id: crate::model::BlockId,
        recv: &Variable,
    ) -> Option<Variable> {
        emit_dyn_receiver_data_word(&mut self.graph, bb_id, recv)
    }

    /// Direct call to a ZST impl method: rustc `&ZST` is any non-null
    /// address aligned to `align_of::<T>()`. The callee never
    /// dereferences it. Word alignment is valid for every unit-struct
    /// strategy (`EmptyDictStrategy` is align-1). Emitted as
    /// `ConstRefAddr` so the first inputarg kind matches the GC impls
    /// in the same `indirect_call` family (`history.getkind` of a Gc
    /// Ptr is `'ref'`).
    pub(in crate::front::mir) fn emit_zst_self_address(
        &mut self,
        bb_id: crate::model::BlockId,
    ) -> Variable {
        let var = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::GcRef);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(var.clone()),
            kind: OpKind::ConstRefAddr(std::mem::size_of::<usize>() as i64),
        });
        var
    }

    /// Fold a `TraitConst` whose trait ref is one selected impl.
    ///
    /// `FunctionDesc.cachedgraph` builds one graph per instantiation and
    /// the copy substitutes the `Clause`, so the const names that impl.
    /// The impl's `consts[index]` is the `NamedConst` global;
    /// `const_eval_init_body` (and the `size_of` lane beside it) folds
    /// a `usize` initializer to `ConstUInt` (`r_uint` /
    /// `SomeInteger(unsigned=True)`), matching the `usize` parameter.
    /// A `Clause` that still names no impl returns `None`:
    /// one shared template has no single value, and `decode_constant`
    /// keeps the opaque-string path. A zero-arg `__trait_const` call is
    /// not a registered graph, so `translate_op` would Skip the copy.
    /// NamedConst global a selected `TraitConst` names.
    ///
    /// `FunctionDesc.cachedgraph` copies substitute the clause with that
    /// impl; a template `Clause` has no id.
    pub(in crate::front::mir) fn resolved_trait_const_global_id(
        &self,
        value: &serde_json::Value,
    ) -> Option<u64> {
        let kind = self.llbc.const_expr_kind(value)?;
        let pair = kind.as_object()?.get("TraitConst")?.as_array()?;
        let trait_ref = pair.first()?;
        let index = usize::try_from(pair.get(1)?.as_u64()?).ok()?;
        let impl_id = traitref_impl_id(trait_ref, self.llbc, 0)?;
        self.llbc
            .trait_impl_by_id(impl_id)?
            .get("consts")?
            .as_array()?
            .get(index)?
            .get("id")?
            .as_u64()
    }

    pub(in crate::front::mir) fn resolved_trait_const_op(
        &self,
        value: &serde_json::Value,
    ) -> Result<Option<OpKind>, LowerError> {
        let Some(global_id) = self.resolved_trait_const_global_id(value) else {
            return Ok(None);
        };
        let op = match self.const_eval_global(global_id) {
            Some(op) => Some(op),
            None => self.fold_size_const_global(global_id)?,
        };
        let Some(op) = op.or_else(|| self.fold_transparent_int_const_global(global_id)) else {
            return Ok(None);
        };
        match op {
            OpKind::ConstInt(_)
            | OpKind::ConstFnAddr { .. }
            | OpKind::ConstVtable { .. }
            | OpKind::ConstUInt(_)
            | OpKind::ConstInt128(_)
            | OpKind::ConstUInt128(_)
            | OpKind::ConstBool(_)
            | OpKind::ConstFloat(_)
            | OpKind::ConstSingleFloat(_) => Ok(Some(op)),
            _ => Ok(None),
        }
    }

    /// Integer items of a selected `TraitConst` whose NamedConst init is
    /// `&[integer]` (`rgc.py copy_struct_item` reads `is_empty` of that
    /// associated slice as the length). A `Clause` that names no impl
    /// returns `None`.
    pub(in crate::front::mir) fn resolved_trait_const_slice_items(
        &self,
        value: &serde_json::Value,
    ) -> Option<Vec<i64>> {
        self.eval_named_const_int_array(self.resolved_trait_const_global_id(value)?)
    }

    /// Decode a Charon `Operand::Const` value and emit the matching
    /// `OpKind::Const*` (or synthetic `Call` for non-primitive
    /// constants) operation on the current block, returning the fresh
    /// Variable that holds it.
    pub(in crate::front::mir) fn emit_constant(
        &mut self,
        mir_bb: usize,
        value: &serde_json::Value,
    ) -> Result<Variable, LowerError> {
        // A selected impl's associated const is that impl's literal.
        // `history.getkind` of the folded word matches the parameter;
        // a string sentinel would be `Ref` and `CallControl.getcalldescr`
        // would reject the call.
        if let Some(op) = self.resolved_trait_const_op(value)? {
            let var = self
                .graph
                .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
            let bb_id = self.emit_bb(mir_bb);
            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: Some(var.clone()),
                kind: op,
            });
            return Ok(var);
        }
        if let Some(decoded) = self.fn_item_const_segments(value) {
            let bb_id = self.emit_bb(mir_bb);
            return Ok(self.emit_decoded_const(bb_id, decoded));
        }
        let decoded = decode_constant(self.llbc, value)?;
        let bb_id = self.emit_bb(mir_bb);
        Ok(self.emit_decoded_const(bb_id, decoded))
    }

    /// Path a `FnDef` constant names: `FunctionDesc.cachedgraph` of the
    /// instantiation a call to the same item names (`description.py`
    /// `getuniquegraph` / `specialize`, `bookkeeper.py` `getdesc`).
    /// `enqueue_spec` registers that `__spec_` graph, so the value and a
    /// direct call resolve to one callee. A reflexive `impl<T> From<T> for T`
    /// gets its identity body this way; direct calls of the same impl alias
    /// (`is_reflexive_from`), a fn-item value cannot.
    pub(in crate::front::mir) fn fn_item_const_segments(
        &self,
        value: &serde_json::Value,
    ) -> Option<DecodedConst> {
        let reg = fn_def_of_const(self.llbc, value)?;
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return None;
        };
        let fd = self.llbc.fn_by_id(*id)?;
        let segments = self.enqueue_spec(
            fd,
            &reg.generics,
            crate::front::repr_binding::BindingKey::all_one(),
        )?;
        Some(decoded_fn_item_const(self.llbc, fd, segments))
    }

    /// Function constant named by a `FnDef` Const or a Copy/Move of a
    /// `FnDef`-typed place. `enqueue_spec` matches
    /// [`Self::fn_item_const_segments`] when the item is generic
    /// (`description.py` `FunctionDesc.cachedgraph` /
    /// `getuniquegraph`); otherwise harvest (`fundecl_fn_item_segments`).
    pub(in crate::front::mir) fn operand_fn_item_decoded(
        &self,
        op: &Operand,
    ) -> Option<DecodedConst> {
        let reg = operand_fn_item_call(self.llbc, Some(op))?;
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return None;
        };
        let fd = self.llbc.fn_by_id(*id)?;
        let segments = self.fn_item_segments_from_instantiation(fd, &reg.generics)?;
        Some(decoded_fn_item_const(self.llbc, fd, segments))
    }

    /// Direct-call segments of a function item given its FunDecl and the
    /// instantiation `generics` on the `FnDef` / call. Generic items name
    /// `FunctionDesc.cachedgraph` (`description.py` `specialize` /
    /// `getuniquegraph`); a miss — unreadable args, no spec queue, an
    /// Opaque template — is `None`, never the unspecialized harvest.
    /// Non-generic items harvest (`fundecl_fn_item_segments`).
    pub(in crate::front::mir) fn fn_item_segments_from_instantiation(
        &self,
        fd: &FunDecl,
        generics: &serde_json::Value,
    ) -> Option<Vec<String>> {
        if crate::front::clause_spec::decl_is_generic(fd) {
            self.enqueue_spec(
                fd,
                generics,
                crate::front::repr_binding::BindingKey::all_one(),
            )
        } else {
            let segments = fundecl_fn_item_segments(self.llbc, fd);
            (!segments.is_empty()).then_some(segments)
        }
    }

    /// [`Self::fn_item_segments_from_instantiation`] of a `FnDef` TYPE:
    /// FunDecl id and the generic arguments on the type node
    /// (`regular_call_from_fn_def`). `None` when that node cannot be read
    /// as a `RegularCall` — the map-adapter capture then declines rather
    /// than naming the unspecialized template.
    pub(in crate::front::mir) fn tyref_fn_item_segments(&self, ty: &TyRef) -> Option<Vec<String>> {
        let fn_def = type_node_fn_def(tyref_node(ty, self.llbc)?, self.llbc)?;
        let reg = regular_call_from_fn_def(fn_def)?;
        let CallKind::Fun(FunId::Regular { id }) = &reg.kind else {
            return None;
        };
        let fd = self.llbc.fn_by_id(*id)?;
        self.fn_item_segments_from_instantiation(fd, &reg.generics)
    }

    /// Emit `decoded` onto `bb_id`. A Unicode scalar is
    /// `bookkeeper.py` `immutablevalue` `SomeUnicodeCodePoint`: the
    /// integer code point plus `unichr`.
    pub(in crate::front::mir) fn emit_decoded_const(
        &mut self,
        bb_id: crate::model::BlockId,
        decoded: DecodedConst,
    ) -> Variable {
        if let DecodedConst::UniChar(code) = decoded {
            let code_v = self
                .graph
                .alloc_value_var_with_type(crate::model::ConcreteType::Signed);
            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: Some(code_v.clone()),
                kind: OpKind::ConstInt(i64::from(code)),
            });
            let var = self
                .graph
                .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: Some(var.clone()),
                kind: unichr_call(code_v),
            });
            return var;
        }
        if let DecodedConst::Str(s) = decoded {
            return emit_str_const(&mut self.graph, bb_id, &s);
        }
        let op = decoded_const_to_op(decoded);
        let var = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(var.clone()),
            kind: op,
        });
        var
    }

    /// A safe `Index` / `IndexMut` / `.len()` of a `Vec` or slice takes the
    /// field's address (`&frame.items`). For a declared virtualizable array
    /// that address is the array the codewriter pairs with `getarrayitem`:
    /// clear the address mark so the field read enters `vable_array_vars`.
    /// An address taken for any other consumer keeps the mark.
    ///
    /// Returns whether `base` is that declared array field.
    pub(in crate::front::mir) fn release_declared_vable_array_address(
        &mut self,
        base: &Variable,
    ) -> bool {
        release_declared_vable_array_address(&mut self.graph, base)
    }

    /// `v[i]` / `v.len()` on a `Vec<T>`, wherever the `Vec` was reached:
    /// an inline field, a `&mut Vec` local, or a pointer already loaded
    /// from `Box<Vec<_>>`. An inline field is retargeted in place. Every
    /// other receiver is a getfield of the buffer or length word from that
    /// pointer. The buffer word is the `rffi.CArray` item buffer address
    /// (`jtransform.py` `_handle_raw_resizable_list_call`, `VEC_PTR_WORD`).
    pub(in crate::front::mir) fn retarget_vec_part(
        &mut self,
        bb_id: BlockId,
        vec_var: &Variable,
        part: crate::model::VecFieldPart,
    ) -> Variable {
        retarget_vec_operand(&mut self.graph, bb_id, vec_var, part)
    }

    /// Data or length word of a fat `Box<[T]>` field read. `None` when
    /// `var` is not one of those reads (or a copy of one).
    pub(in crate::front::mir) fn fat_component(
        &mut self,
        bb_id: BlockId,
        var: &Variable,
        part: crate::model::VecFieldPart,
    ) -> Option<Variable> {
        if self.fat_box_vars.is_empty() {
            return None;
        }
        let marked = self.fat_box_vars.clone();
        retarget_fat_operand(&mut self.graph, &marked, bb_id, var, part)
    }

    /// FatLen of `var`, or of the fat box `var` is a data/len word of.
    /// `<[T]>::len` / `Rvalue::Len` of a FatData word still answers with
    /// the sibling metadata word (`rlist.py` `ll_length`).
    pub(in crate::front::mir) fn fat_len_of(
        &mut self,
        bb_id: BlockId,
        var: &Variable,
    ) -> Option<Variable> {
        if let Some(len) = self.fat_component(bb_id, var, crate::model::VecFieldPart::FatLen) {
            return Some(len);
        }
        let origin = self.fat_box_origin_of(var)?;
        if &origin == var {
            return None;
        }
        self.fat_component(bb_id, &origin, crate::model::VecFieldPart::FatLen)
    }

    /// Window `{data, len}` words of a fat box. Data is `CCHARP`.
    pub(in crate::front::mir) fn window_fat_component(
        &mut self,
        bb_id: BlockId,
        var: &Variable,
        part: crate::model::VecFieldPart,
    ) -> Option<Variable> {
        if self.fat_box_vars.is_empty() {
            return None;
        }
        let marked = self.fat_box_vars.clone();
        retarget_window_fat_operand(&mut self.graph, &marked, bb_id, var, part)
    }

    pub(in crate::front::mir) fn is_fat_box_var(&self, var: &Variable) -> bool {
        let peeled = peel_copy_var(&self.graph, var);
        self.fat_box_vars
            .iter()
            .any(|marked| marked == var || marked == &peeled)
    }

    /// True when `var` is a GC pointer / string, so a window pair must
    /// `cast_ptr_to_int` it into `CCHARP`. An `Input` of `Unsigned` is
    /// already the pair data word.
    pub(in crate::front::mir) fn var_is_gc_ref_value(&self, var: &Variable) -> bool {
        if crate::model::FunctionGraph::concretetype_of(var) == crate::model::ConcreteType::GcRef {
            return true;
        }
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
                ty: ValueType::Ref(_) | ValueType::Str,
                ..
            } | OpKind::Call {
                result_ty: ValueType::Ref(_) | ValueType::Str | ValueType::StringBuilder,
                ..
            } | OpKind::Input {
                ty: ValueType::Ref(_) | ValueType::Str | ValueType::StringBuilder,
                ..
            }
        )
    }

    /// True when `var` is already the CCHARP int word: the producer
    /// `result_ty` is Int/Unsigned, or else `getkind(concretetype)` is
    /// Signed (`rffi.py` `CCHARP`). A Ref-banked producer (`*c_char` /
    /// GC start) stays false even with a CCHARP stamp, so a dest `*u8`
    /// still `rffi.cast`s (`lltype.py` `cast_ptr_to_int`).
    pub(in crate::front::mir) fn var_is_int_kind(&self, var: &Variable) -> bool {
        if let Some((block_id, idx)) = resolve_to_producer_op(&self.graph, var) {
            let op = self
                .graph
                .blocks
                .iter()
                .find(|block| block.id == block_id)
                .and_then(|block| block.operations.get(idx));
            if let Some(op) = op {
                let result_ty = match &op.kind {
                    OpKind::FieldRead { ty, .. } => Some(ty),
                    OpKind::Call { result_ty, .. }
                    | OpKind::Input { ty: result_ty, .. }
                    | OpKind::UnaryOp { result_ty, .. }
                    | OpKind::BinOp { result_ty, .. }
                    | OpKind::LoadStatic { ty: result_ty, .. } => Some(result_ty),
                    OpKind::ConstInt(_)
                    | OpKind::ConstUInt(_)
                    | OpKind::ConstBool(_)
                    | OpKind::ConstFnAddr { .. }
                    | OpKind::ConstVtable { .. } => return true,
                    _ => None,
                };
                if let Some(ty) = result_ty {
                    if matches!(ty, ValueType::Int | ValueType::Unsigned) {
                        return true;
                    }
                    if matches!(
                        ty,
                        ValueType::Ref(_) | ValueType::Str | ValueType::StringBuilder
                    ) {
                        return false;
                    }
                }
            }
        }
        matches!(
            var.concretetype().as_ref().map(crate::model::getkind),
            Some(crate::model::ConcreteType::Signed)
        )
    }

    /// Type-only inner of `&*p` / `&raw *p` when that deref would
    /// `RawLoad` a primitive (`cast_ptr_to_adr`). Does not consult
    /// `atomic_ref_place`; [`Self::current_raw_address_reborrow_inner`]
    /// adds the live-binding gate.
    pub(in crate::front::mir) fn raw_primitive_deref_inner(&self, place: &Place) -> Option<Place> {
        let PlaceKind::Projection(inner, ProjectionElem::Atom(name)) = &place.kind else {
            return None;
        };
        if name != "Deref" {
            return None;
        }
        // `cast_ptr_to_adr` keeps pointer identity. The Deref load arm
        // admits a `repr(transparent)` primitive wrapper through
        // `function_local_primitive_cell_descr` /
        // `tyref_primitive_or_transparent_primitive_node`; the reborrow
        // uses that same descr so `&raw mut *p` of `*mut Wrap(i64)` is
        // `p`, not a RawLoad of the integer.
        if !tyref_is_raw_pointer(&inner.ty, self.llbc)
            || function_local_primitive_cell_descr(&place.ty, self.llbc, self.gc_struct_ids)
                .is_none()
        {
            return None;
        }
        Some(clone_place(inner))
    }

    /// True when `var` is already `rffi.py` `CCHARP`: a stamped
    /// `Ptr(Array(Char))`, an Input whose `class_root` is `CCHARP`, a
    /// byte-window `FatData` word, or `rffi.get_raw_address_of_string`.
    /// `cast_int_to_ptr` / `rffi.cast` results carry that stamp on the
    /// producer; `ann_cast_int_to_ptr` of an already-`SomePtr` cell is
    /// rejected, so those producers must not be recast.
    ///
    /// A `FatData` word is already `CCHARP` only when the FieldRead is
    /// the window data word (`retarget_window_fat_operand`): raw owner
    /// (`owner_declared_gc == Some(false)`), `Unsigned` (the `u8` /
    /// `str` window bank), and not a GC reference. `fat_part_value_type`
    /// types a GC FatData as `Ref`; that producer falls through to
    /// `var_is_gc_ref_value` (`ll2ctypes.py` `ForceCastEntry` /
    /// `rffi.cast`).
    pub(in crate::front::mir) fn var_already_ccharp(&self, var: &Variable) -> bool {
        if var.concretetype().as_ref().is_some_and(lltype_is_ccharp) {
            return true;
        }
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
        if op
            .result
            .as_ref()
            .is_some_and(|result| result.concretetype().as_ref().is_some_and(lltype_is_ccharp))
        {
            return true;
        }
        match &op.kind {
            OpKind::Input {
                class_root: Some(root),
                ..
            } if root == "CCHARP" => true,
            OpKind::FieldRead { field, ty, .. }
                if field.vec_part == Some(crate::model::VecFieldPart::FatData)
                    && field.owner_declared_gc == Some(false)
                    && matches!(ty, ValueType::Unsigned)
                    && op.result.as_ref().is_some_and(|result| {
                        crate::model::FunctionGraph::concretetype_of(result)
                            != crate::model::ConcreteType::GcRef
                    }) =>
            {
                true
            }
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } => matches!(
                segments.last().map(String::as_str),
                Some(crate::runtime_names::shims::GET_RAW_ADDRESS_OF_STRING)
                    | Some(crate::codewriter::get_raw_address::LL_GET_RAW_ADDRESS_OF_STRING)
            ),
            _ => false,
        }
    }

    /// Parameter local and expanded part recorded on the producer `Input`
    /// (`HighLevelOp.inputarg` reads `args_v[arg]` by position).
    fn input_param_origin(&self, var: &Variable) -> Option<crate::model::InputParam> {
        let Some((block_id, idx)) = resolve_to_producer_op(&self.graph, var) else {
            return None;
        };
        let Some(op) = self
            .graph
            .blocks
            .iter()
            .find(|block| block.id == block_id)
            .and_then(|block| block.operations.get(idx))
        else {
            return None;
        };
        match &op.kind {
            OpKind::Input { param, .. } => *param,
            _ => None,
        }
    }

    /// How an `Input` becomes `rffi.py` `CCHARP`, from the declared type
    /// of the MIR parameter it was built from. A raw `*u8` is already
    /// `CCHARP`; any other raw pointer is one `rffi.cast`
    /// (`ll2ctypes.py` `ForceCastEntry`); a declared integer or a
    /// reference to one is `cast_int_to_ptr` (`lltype.py`
    /// `ann_cast_int_to_ptr`, `rbuiltin.py` `rtype_cast_int_to_ptr`).
    /// An expanded length word is always an integer. An expanded data
    /// word of a `u8` slice is already `CCHARP`.
    pub(in crate::front::mir) fn input_ccharp_kind(
        &self,
        var: &Variable,
    ) -> Option<InputCcharpKind> {
        match self.input_param_origin(var)? {
            crate::model::InputParam::Length(_) => Some(InputCcharpKind::CastIntToPtr),
            crate::model::InputParam::TaggedOptionDisc(_) => None,
            crate::model::InputParam::Data(local) => {
                let ty = clone_tyref(&self.body.locals.locals.get(local)?.ty);
                tyref_slice_elem_is_u8(&ty, self.llbc).then_some(InputCcharpKind::AlreadyCcharp)
            }
            crate::model::InputParam::Whole(local)
            | crate::model::InputParam::TaggedOptionPayload(local) => {
                let ty = clone_tyref(&self.body.locals.locals.get(local)?.ty);
                self.ccharp_kind_of_declared_ty(&ty)
            }
        }
    }

    fn ccharp_kind_of_declared_ty(&self, ty: &TyRef) -> Option<InputCcharpKind> {
        if tyref_peel_one_raw_ptr_through_aliases(ty, self.llbc).is_some() {
            if tyref_is_raw_u8_ptr_through_aliases(ty, self.llbc) {
                return Some(InputCcharpKind::AlreadyCcharp);
            }
            return Some(InputCcharpKind::ForceCast);
        }
        tyref_is_integer_or_ref_to_integer(ty, self.llbc).then_some(InputCcharpKind::CastIntToPtr)
    }

    /// `rffi.cast(CArrayPtr(T), addr)` of a Char-varsize cell address
    /// (`lltype.py` `ann_cast_int_to_ptr`). The allocation stays
    /// `CArray(Char)` (`emit_raw_cell_malloc`). Raw `*mut bool` /
    /// `*mut GCREF` and `&mut bool` take the cast; `tyref_cell_pointer_lltype`
    /// fails closed for shared `&bool` and references to GCREF.
    fn emit_cell_pointer_cast(
        &mut self,
        mir_bb: usize,
        dest_ty: &TyRef,
        addr: Variable,
    ) -> Variable {
        let Some(ptr_ty) = tyref_cell_pointer_lltype(dest_ty, self.llbc) else {
            return addr;
        };
        let Some(item) = raw_array_ptr_item(&ptr_ty) else {
            return addr;
        };
        let item = item.clone();
        let bb_id = self.emit_bb(mir_bb);
        emit_cast_int_to_carray_ptr(&mut self.graph, bb_id, addr, &item)
    }

    /// Inner place of `&raw const *p` / `&raw mut *p` when that deref
    /// would `RawLoad` a primitive.
    ///
    /// The rvalue's value is the address. A pointer recorded on
    /// `atomic_ref_place` is a scalar alias, and resolving its deref
    /// already yields that scalar, so this returns `None`.
    pub(in crate::front::mir) fn raw_primitive_reborrow_inner(
        &self,
        place: &Place,
    ) -> Result<Option<Place>, LowerError> {
        let inner = match self.raw_primitive_deref_inner(place) {
            Some(inner) => inner,
            // `&*r` of a `&bool` / `&mut bool` / GCREF cell reference: `r` is
            // the cell address (`CArrayPtr(T)`), so its deref is a raw load too.
            None => {
                let PlaceKind::Projection(inner, ProjectionElem::Atom(name)) = &place.kind else {
                    return Ok(None);
                };
                if name != "Deref"
                    || tyref_cell_pointer_lltype(&inner.ty, self.llbc).is_none()
                    || function_local_primitive_cell_descr(&place.ty, self.llbc, self.gc_struct_ids)
                        .is_none()
                {
                    return Ok(None);
                }
                clone_place(inner)
            }
        };
        // A closure-env cell-address field is the raw Array(Char)
        // address (`rdtoa.py` `strtod` `end_ptr`). Treating it as a
        // typed cell pointer would skip `atomic_ref_place` and the
        // inner env would not see the forwarded address.
        if self
            .closure_env_cell_address_field_pointee(&inner)?
            .is_some()
        {
            return Ok(None);
        }
        if let PlaceKind::Local(local) = inner.kind
            && self.atomic_ref_place.contains_key(&(local as usize))
        {
            return Ok(None);
        }
        Ok(Some(inner))
    }

    /// Inner of `q = &*p` when `p`'s current binding is a raw scalar
    /// address (`cast_ptr_to_adr`). A live `atomic_ref_place` alias is
    /// a slot, not an address. A typed-items accessor Deref is
    /// `PtrRepr.rtype_getitem` (ArrayRead), not `rewrite_op_raw_load`.
    pub(in crate::front::mir) fn current_raw_address_reborrow_inner(
        &self,
        place: &Place,
    ) -> Result<Option<Place>, LowerError> {
        if let Some(inner) = self.raw_primitive_reborrow_inner(place)? {
            if let PlaceKind::Local(local) = inner.kind
                && raw_ptr_typed_items_element(&inner.ty, self.llbc, self.struct_fields).is_some()
                && base_traces_to_typed_items_block_accessor(self.body, local as usize, self.llbc)
            {
                return Ok(None);
            }
            return Ok(Some(inner));
        }
        let PlaceKind::Projection(inner, ProjectionElem::Atom(name)) = &place.kind else {
            return Ok(None);
        };
        if name != "Deref" {
            return Ok(None);
        }
        let PlaceKind::Local(local) = inner.kind else {
            return Ok(None);
        };
        let local = local as usize;
        if !self.is_scalar_address_local(local)
            || self.atomic_ref_place.contains_key(&local)
            || function_local_primitive_cell_descr(&place.ty, self.llbc, self.gc_struct_ids)
                .is_none()
        {
            return Ok(None);
        }
        Ok(Some(clone_place(inner)))
    }

    /// Address word of a ScalarAddress local, else `resolve_place`.
    fn scalar_address_word_of_place(
        &mut self,
        mir_bb: usize,
        place: &Place,
    ) -> Result<Variable, LowerError> {
        if let PlaceKind::Local(local) = place.kind
            && self.is_scalar_address_local(local as usize)
        {
            return self.defined_local(mir_bb, local as usize);
        }
        self.resolve_place(mir_bb, clone_place(place))
    }

    /// Whether `&<place>` / `&raw [mut] <place>` takes the address of a
    /// place, as opposed to reading the value one holds.
    ///
    /// `&*(*p).f` — a projection whose outermost element is `Deref` — yields
    /// the value the pointer in `(*p).f` holds, so the underlying read stays
    /// a value read and keeps its lowering.  `&(*p).f`, Field-last, is the
    /// real place-address and stays marked.
    ///
    /// The `Deref` test is spelled as `resolve_place` and
    /// `emit_projection_write` already spell it, applied one level out.
    /// Byte offset of `(*p).f` inside `*p` when `f` is a by-value struct
    /// stored inline, so `&(*p).f` is an interior address rather than a word
    /// the container holds.
    ///
    /// `jtransform.py rewrite_op_getsubstruct` lowers that access to
    /// `int_add(p, offsetof(STRUCT, f))`.  The generic `Rvalue::Ref` arm
    /// aliases a borrow to its referent's value, which for an inline struct
    /// reads the substructure's first word and hands it on as the address.
    /// The offset is Charon's layout for the build target, the same one the
    /// descr layer records.  `None` leaves the place to the generic arm: a
    /// non-deref container (a local aggregate), an enum payload, a field that
    /// is itself a pointer or scalar, a `core`/`alloc`/`std` type the front
    /// models by value, or a container without a resolved layout.
    pub(in crate::front::mir) fn inline_substruct_field_offset(
        &self,
        place: &Place,
    ) -> Result<Option<u64>, LowerError> {
        let PlaceKind::Projection(inner, ProjectionElem::Tagged(elem)) = &place.kind else {
            return Ok(None);
        };
        let PlaceKind::Projection(_, ProjectionElem::Atom(deref)) = &inner.kind else {
            return Ok(None);
        };
        if deref != "Deref" {
            return Ok(None);
        }
        let Some(payload) = elem.as_object().and_then(|m| m.get("Field")) else {
            return Ok(None);
        };
        let Some(owner_node) =
            tyref_node(&inner.ty, self.llbc).and_then(|node| strip_ty_wrappers(node, self.llbc))
        else {
            return Ok(None);
        };
        let Some(owner_id) = adt_node_def_id(owner_node) else {
            return Ok(None);
        };
        let Some(owner) = self.llbc.type_by_id(owner_id) else {
            return Ok(None);
        };
        if !matches!(owner.kind, TypeDeclKind::Struct(_)) {
            return Ok(None);
        }
        // A classdef-less `repr(C)` pointee is `rewrite_op_getsubstruct`
        // (`int_add(p, offsetof)`). Index pair `[null, i]`
        // (`indexed_field_parts`) and named `{"Adt": ...}` both name
        // field `i`. A GC inline struct keeps the named-Adt path: an
        // index pair on a class is a `FieldRead`; treating it as
        // `getsubstruct` would alias the field to the parent. An Opaque
        // field is the exception (`inline_substruct_named_adt_offset`).
        let classdef_less =
            adt_node_class_root_identity(owner_node, self.llbc, self.tombstoned_leaves).is_none();
        if classdef_less {
            // A GC intern field is a pointer the container holds
            // (`InstanceRepr.getfield`), not `rewrite_op_getsubstruct`.
            // Offset 0 of that field is the parent address, so
            // `&(*tuple).0` of a boxed Result would alias the Tuple as
            // the Result (`cast_ptr_to_int` of a GC pointer).
            if container_declared_gc(
                &place.ty,
                self.llbc,
                self.gc_struct_ids,
                self.immutable_fields,
                &self.raw_alloc_flavor_structs,
            ) == Some(true)
            {
                return Ok(None);
            }
            let Some(field_idx) = field_projection_index(payload) else {
                return Ok(None);
            };
            let subst = adt_node_type_subst(owner_node, self.llbc);
            let subst = subst_bind_projected_field(
                self.llbc,
                owner,
                &subst,
                field_idx,
                &tyref_json(&place.ty),
            );
            Ok(repr_c_struct_field_offset(
                self.llbc, owner, &subst, field_idx,
            ))
        } else {
            self.inline_substruct_named_adt_offset(place, payload)
        }
    }

    /// Named `{"Adt": ...}` field container, or Charon's `[null, i]` index
    /// pair (`&(*p).f` of a GC class) when field `i` is Opaque. `None` when
    /// the payload names an enum variant or the field is not an inline
    /// aggregate address (`rewrite_op_getsubstruct` / `lltype.OpaqueType`).
    pub(in crate::front::mir) fn inline_substruct_named_adt_offset(
        &self,
        place: &Place,
        payload: &serde_json::Value,
    ) -> Result<Option<u64>, LowerError> {
        let Some(payload) = payload.as_array() else {
            return Ok(None);
        };
        let [container, field_idx] = payload.as_slice() else {
            return Ok(None);
        };
        let owner = if container.is_null() {
            // An index pair on a class keeps the `FieldRead` alias for a
            // harvested inline struct. An Opaque field has no harvested
            // fields to alias and is not a word, so its borrow can only be
            // the address.
            if !self.field_type_decl_is_opaque(&place.ty) {
                return Ok(None);
            }
            let PlaceKind::Projection(inner, _) = &place.kind else {
                return Ok(None);
            };
            let Some(owner) = tyref_node(&inner.ty, self.llbc)
                .and_then(|node| strip_ty_wrappers(node, self.llbc))
                .and_then(adt_node_def_id)
                .and_then(|id| self.llbc.type_by_id(id))
            else {
                return Ok(None);
            };
            owner
        } else {
            let Some(adt) = container
                .as_object()
                .and_then(|obj| obj.get("Adt"))
                .and_then(serde_json::Value::as_array)
            else {
                return Ok(None);
            };
            if adt.get(1).is_some_and(|variant| !variant.is_null()) {
                return Ok(None);
            }
            let Some(head) = adt.first() else {
                return Ok(None);
            };
            let owner_id = match head.as_u64() {
                Some(id) => Some(id),
                None => head.as_object().and_then(type_decl_ref_adt_id),
            };
            let Some(owner) = owner_id.and_then(|id| self.llbc.type_by_id(id)) else {
                return Ok(None);
            };
            owner
        };
        if !matches!(owner.kind, TypeDeclKind::Struct(_)) {
            return Ok(None);
        }
        if !self.inline_substruct_field_is_address(&place.ty) {
            return Ok(None);
        }
        let target = std::env::var("TARGET").unwrap_or_default();
        let Some(layout) = owner.layout_for_target(self.llbc, &target)? else {
            return Ok(None);
        };
        let Some(field_idx) = field_idx.as_u64() else {
            return Ok(None);
        };
        let Some(offset) = layout.struct_field_offset(field_idx as usize) else {
            return Ok(None);
        };
        // An Opaque declaration does not say whether the field is an
        // aggregate or one scalar word: a dependency's fieldless enum
        // reaches another crate as Opaque too. Its size does: a field wider
        // than a word is not a word the owner holds. The declaration's own
        // layout gives that size; without one, the owner's field span is the
        // bound (it includes the padding up to the next field).
        if let Some(decl) = self.opaque_field_type_decl(&place.ty) {
            let size = match decl
                .layout_for_target(self.llbc, &target)?
                .and_then(|own| own.size)
            {
                Some(size) => size,
                None => {
                    let Some(first) = layout.variant_layouts.first() else {
                        return Ok(None);
                    };
                    let Some(end) = first
                        .field_offsets
                        .iter()
                        .copied()
                        .filter(|&other| other > offset)
                        .min()
                        .or(layout.size)
                    else {
                        return Ok(None);
                    };
                    end.saturating_sub(offset)
                }
            };
            if size <= crate::layout::target_word_size() as u64 {
                return Ok(None);
            }
        }
        Ok(Some(offset))
    }

    /// The field's type declaration, when it is `TypeDeclKind::Opaque`.
    fn opaque_field_type_decl(&self, field_ty: &TyRef) -> Option<&TypeDecl> {
        let node = tyref_node(field_ty, self.llbc)?;
        adt_node_def_id(node)
            .or_else(|| strip_ty_wrappers(node, self.llbc).and_then(adt_node_def_id))
            .and_then(|id| self.llbc.type_by_id(id))
            .filter(|decl| matches!(decl.kind, TypeDeclKind::Opaque))
    }

    /// The field's type declaration is `TypeDeclKind::Opaque`.
    fn field_type_decl_is_opaque(&self, field_ty: &TyRef) -> bool {
        self.opaque_field_type_decl(field_ty).is_some()
    }

    /// The borrowed field is a by-value aggregate, so its address is an
    /// interior pointer rather than a word the container holds.
    ///
    /// A non-empty `TypeDeclKind::Struct` is that aggregate. An Opaque
    /// declaration can be one too: Charon dropped the field list of an
    /// external type, but the value still occupies memory, so `&p.f` is
    /// `rewrite_op_getsubstruct` rather than a `getfield` of
    /// `lltype.OpaqueType`. [`Self::inline_substruct_named_adt_offset`]
    /// admits an Opaque field only when the owner's layout gives it more
    /// than a word.
    pub(in crate::front::mir) fn inline_substruct_field_is_address(
        &self,
        field_ty: &TyRef,
    ) -> bool {
        let Some(node) = tyref_node(field_ty, self.llbc) else {
            return false;
        };
        let decl_id = adt_node_def_id(node)
            .or_else(|| strip_ty_wrappers(node, self.llbc).and_then(adt_node_def_id));
        let Some(field_decl) = decl_id.and_then(|id| self.llbc.type_by_id(id)) else {
            return false;
        };
        match &field_decl.kind {
            TypeDeclKind::Struct(fields) if !fields.is_empty() => {}
            TypeDeclKind::Opaque => {}
            _ => return false,
        }
        if field_decl.is_repr_transparent() {
            return false;
        }
        // A linked transparent scalar (`CodeFlags`) is the inner word.
        // `published_struct_copy` leaves `repr.transparent` false, so the
        // flag above does not catch it; the same table as
        // `tyref_transparent_inner_value_type` does.
        if tyref_transparent_inner_value_type(
            field_ty,
            self.llbc,
            self.tombstoned_leaves,
            self.gc_struct_ids,
            &self.raw_alloc_flavor_structs,
            self.struct_fields,
        )
        .is_some()
        {
            return false;
        }
        let field_path = field_decl.item_meta.name_path_str();
        // A str-family field is one `Ptr(STR)` word (`rstr.py`
        // `StringRepr`; `Bookkeeper.project_struct_field_type`), even
        // when Charon dropped the dependency's field list (`Wtf8Buf`).
        // Its borrow is a getfield of that word, not
        // `rewrite_op_getsubstruct` of a multi-word Rust struct.
        if is_str_family_class_root(&field_path) {
            return false;
        }
        !["core::", "alloc::", "std::"]
            .iter()
            .any(|prefix| field_path.starts_with(prefix))
    }

    /// LLBC `TypeDecl::is_repr_transparent` of the destination ADT.
    pub(in crate::front::mir) fn dest_is_repr_transparent(&self, dest_ty: &TyRef) -> bool {
        let dest = self
            .tyref_peel_ref_to_pointee(dest_ty)
            .unwrap_or_else(|| dest_ty.clone());
        let Some(node) = tyref_node(&dest, self.llbc) else {
            return false;
        };
        let decl_id = adt_node_def_id(node)
            .or_else(|| strip_ty_wrappers(node, self.llbc).and_then(adt_node_def_id));
        decl_id
            .and_then(|id| self.llbc.type_by_id(id))
            .is_some_and(|td| td.is_repr_transparent())
    }

    /// `(*alias).field` is an identity-word field of a recorded interior
    /// alias (`add_dest_used_only_as_struct_field`).
    ///
    /// That borrow is `rewrite_op_getinteriorfield`, not
    /// `rewrite_op_getsubstruct`. Offset zero would return the pointer
    /// `alias_dest_to_arg0_inherit` bound, which is the array header.
    fn interior_alias_field_place(&self, place: &Place) -> bool {
        let PlaceKind::Projection(inner, elem) = &place.kind else {
            return false;
        };
        if elem.field_payload().is_none() {
            return false;
        }
        let PlaceKind::Projection(pre, ProjectionElem::Atom(name)) = &inner.kind else {
            return false;
        };
        if name != "Deref" {
            return false;
        }
        let PlaceKind::Local(local) = pre.kind else {
            return false;
        };
        self.interior_field_alias.contains_key(&(local as usize))
    }

    /// `ty` is one shared `Ref` of a by-value struct.
    fn is_shared_by_value_struct_ty(&self, ty: &TyRef) -> bool {
        let Some(pointee) = self.shared_ref_pointee(ty) else {
            return false;
        };
        tyref_by_value_struct_decl(
            &pointee,
            self.llbc,
            self.tombstoned_leaves,
            self.gc_struct_ids,
            &self.raw_alloc_flavor_structs,
            self.struct_fields,
        )
        .is_some()
    }

    /// One shared `Ref` peeled to its pointee. Exclusive and raw pointers
    /// are not this shape.
    fn shared_ref_pointee(&self, ty: &TyRef) -> Option<TyRef> {
        let mut node: &serde_json::Value = match ty {
            TyRef::Inline { value: (_, v) } => v.as_ref(),
            TyRef::Other(v) => v.as_ref(),
            TyRef::Dedup { id } => self.llbc.dedup_body(*id)?,
        };
        for _ in 0..24 {
            let obj = node.as_object()?;
            if let Some(id) = obj.get("Deduplicated").and_then(|v| v.as_u64()) {
                node = self.llbc.dedup_body(id)?;
                continue;
            }
            if let Some(arr) = obj.get("Value").and_then(|v| v.as_array())
                && arr.len() == 2
            {
                node = arr.get(1)?;
                continue;
            }
            let arr = obj.get("Ref")?.as_array()?;
            if !borrow_kind_is_shared(arr.get(2)?) {
                return None;
            }
            return Some(TyRef::Other(arr.get(1)?.clone().into()));
        }
        None
    }

    /// Shared `&K` of a by-value struct bound to a field-annotated
    /// interior word. That is the operand `materialize_shared_interior_borrow`
    /// copies. A look-inside call does not: `lowlevelspecialize` passes
    /// the word.
    pub(in crate::front::mir) fn shared_interior_borrow_is_value_copy(
        &self,
        var: &Variable,
        shared_ty: &TyRef,
    ) -> bool {
        interior_annotation_has_field(var) && self.is_shared_by_value_struct_ty(shared_ty)
    }

    /// ITEM Struct named by this word's parent ARRAY
    /// (`InteriorPtr.PARENTTYPE`, `Array.OF`).
    ///
    /// `recast_key` / `recast_value` (`rdict.py`) cast a pointer leaf of
    /// that ITEM (`struct_root_template_is_gcarray_item`). The by-value
    /// field struct is not the array element, so its name is not an
    /// owner. `None` leaves the caller's owner in place.
    fn interior_gcarray_item_owner(&self, var: &Variable) -> Option<String> {
        use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
        let interior = annotated_interior(var)?;
        let LowLevelType::Array(array) = interior.ll_ptrtype.PARENTTYPE.as_ref() else {
            return None;
        };
        let LowLevelType::Struct(item) = &array.OF else {
            return None;
        };
        let name = item._name.as_str();
        if name.is_empty() {
            return None;
        }
        let reg = self.struct_fields?;
        crate::annotator::bookkeeper::struct_root_template_is_gcarray_item(reg, name)
            .then(|| name.to_string())
    }

    /// Leaf copy of a shared `&K` whose binding is a field-annotated
    /// interior word (`emit_inlined_struct_value_read`).
    ///
    /// `Ok(None)` when `var` has no Field offset or `shared_ty` is not a
    /// shared reference of a by-value struct. An escape copies here:
    /// `unionof` of `SomePtr` and `SomeInteriorPtr` raises `UnionError`
    /// (`llannotation.py` `SomeInteriorPtr`, `annotator/model.py`
    /// `unionof`) and specializes the callee. A by-value `*r` is the
    /// value read (`heaptracker.py` `all_interiorfielddescrs`).
    pub(in crate::front::mir) fn materialize_shared_interior_borrow(
        &mut self,
        mir_bb: usize,
        var: &Variable,
        shared_ty: &TyRef,
    ) -> Result<Option<Variable>, LowerError> {
        if !interior_annotation_has_field(var) {
            return Ok(None);
        }
        let Some(pointee) = self.shared_ref_pointee(shared_ty) else {
            return Ok(None);
        };
        let Some(nested) = tyref_by_value_struct_decl(
            &pointee,
            self.llbc,
            self.tombstoned_leaves,
            self.gc_struct_ids,
            &self.raw_alloc_flavor_structs,
            self.struct_fields,
        ) else {
            return Ok(None);
        };
        // `InteriorPtr.offsets` already names the field
        // (`bind_extended_interior_word`). The owner is the GcArray ITEM
        // (`interior_gcarray_item_owner`): `recast_key` / `recast_value`
        // key the cast on that template. The by-value struct's own name
        // is not an ITEM, so a pointer leaf would stay the
        // `getinteriorfield` word (`Ptr`) and `setattr` of the instance
        // field would `unionof` it with `SomeInstance`.
        let owner = self
            .interior_gcarray_item_owner(var)
            .unwrap_or_else(|| nested.item_meta.name_path_str().to_string());
        let container_field = FieldDescriptor::new("", Some(owner)).with_base_is_deref(true);
        let container_path = interior_field_offset_names(var).unwrap_or_default();
        let copied = self.emit_inlined_struct_value_read(
            mir_bb,
            var,
            nested,
            &pointee,
            &pointee,
            &serde_json::Value::Null,
            &container_field,
            &container_path,
        )?;
        Ok(Some(copied))
    }

    /// Leaf copy of a shared `&K` returned from this function.
    ///
    /// The borrow bound the interior word (`InteriorPtrRepr.rtype_getattr`).
    /// Returning it is an escape: `unionof` of `SomePtr` and
    /// `SomeInteriorPtr` raises `UnionError` (`llannotation.py`
    /// `SomeInteriorPtr`, `annotator/model.py` `unionof`) and specializes
    /// the callee. The copy is that adaptation, at the Return.
    /// `Ok(None)` leaves the bound return word in place.
    pub(in crate::front::mir) fn materialize_returned_shared_borrow(
        &mut self,
        mir_bb: usize,
    ) -> Result<Option<Variable>, LowerError> {
        let Some(var) = self.bound_local_var(0) else {
            return Ok(None);
        };
        let Some(ty) = self.mir_local_ty(0) else {
            return Ok(None);
        };
        self.materialize_shared_interior_borrow(mir_bb, &var, &ty)
    }

    /// Loop-header seed for a shared `&K` of a by-value struct.
    ///
    /// Forward edges reach the header before its body. Equal
    /// `SomeInteriorPtr` values stay on the seed (`unionof` of equal
    /// annotations, `InteriorPtrRepr.rtype_getattr`). A non-interior
    /// predecessor stamps `SomeImpossibleValue` (`annotator/model.py`)
    /// so a later edge cannot put a path on a phi the body reads as
    /// `Ptr`. That bottom is cleared before the annotator
    /// ([`clear_impossible_annotation`]). A back edge into a header
    /// whose body already unpacked a field interior, carrying a value
    /// whose annotation is not that word, is
    /// `InteriorPtrRepr.convert_from_to`: equal representations return
    /// the original value, and unequal representations return
    /// `NotImplemented`. `Err(slot)` is that local.
    pub(in crate::front::mir) fn fold_loop_header_shared_interior(
        &self,
        seed: &crate::model::FrameState,
        incoming: &crate::model::FrameState,
        allow_new_stamp: bool,
    ) -> Result<(), usize> {
        let n = seed.entries.len().min(incoming.entries.len());
        for slot in 0..n {
            let (Some(dst), Some(src)) = (&seed.entries[slot], &incoming.entries[slot]) else {
                continue;
            };
            let Some(ty) = self.mir_local_ty(slot) else {
                continue;
            };
            if !self.is_shared_by_value_struct_ty(&ty) {
                continue;
            }
            let seed_impossible = matches!(
                dst.annotation.borrow().as_deref(),
                Some(crate::annotator::model::SomeValue::Impossible)
            );
            if seed_impossible {
                continue;
            }
            let seed_has = interior_annotation_has_field(dst);
            let src_has = interior_annotation_has_field(src);
            if seed_has {
                if src_has && interior_annotations_equal(dst, src) {
                    continue;
                }
                if allow_new_stamp {
                    stamp_impossible_annotation(dst);
                    continue;
                }
                return Err(slot);
            }
            if !allow_new_stamp {
                continue;
            }
            if src_has {
                copy_interior_annotation(src, dst);
            } else {
                stamp_impossible_annotation(dst);
            }
        }
        Ok(())
    }

    /// Phi link where one predecessor's shared `&K` is an interior word
    /// and the phi is not that same word.
    ///
    /// `unionof` of `SomePtr` and `SomeInteriorPtr` raises `UnionError`
    /// (`llannotation.py` `SomeInteriorPtr`, `annotator/model.py`
    /// `unionof`) and specializes the callee. The copy is that
    /// adaptation, on the disagreeing edge, and only when the target
    /// does not already carry a field interior. A target that does is
    /// `InteriorPtrRepr.convert_from_to`: unequal representations return
    /// `NotImplemented`, and this boundary does not substitute a copied
    /// aggregate or a plain pointer. Agreeing words stay the interior
    /// pointer (`copy_agreed_interior_annotation`).
    pub(in crate::front::mir) fn materialize_disagreeing_shared_phi(
        &mut self,
        mir_bb: usize,
        target: &crate::model::FrameState,
        mut args: Vec<LinkArg>,
    ) -> Result<Vec<LinkArg>, LowerError> {
        let plan: Vec<(usize, usize, Variable)> = {
            let target_locals = target.locals_w_view(&self.graph);
            let mut arg_i = 0usize;
            let mut out = Vec::new();
            for (slot, w_target) in target_locals.iter().enumerate() {
                let Some(crate::flowspace::model::Hlvalue::Variable(tgt_var)) = w_target else {
                    continue;
                };
                let idx = arg_i;
                arg_i += 1;
                out.push((idx, slot, tgt_var.clone()));
            }
            out
        };
        for (idx, slot, tgt_var) in plan {
            let Some(LinkArg::Value(src_var)) = args.get(idx).cloned() else {
                continue;
            };
            if interior_annotations_equal(&src_var, &tgt_var) {
                continue;
            }
            if interior_annotation_has_field(&tgt_var) {
                continue;
            }
            let Some(ty) = self.mir_local_ty(slot) else {
                continue;
            };
            if let Some(copied) = self.materialize_shared_interior_borrow(mir_bb, &src_var, &ty)? {
                args[idx] = LinkArg::Value(copied);
            }
        }
        Ok(args)
    }

    /// ARRAY carried by an interior word's concretetype.
    ///
    /// A `Ptr(Array)` is that array. A `Ptr(Struct(_interior_ptr_type_with_index))`
    /// carries it on the `ptr` field (`Ptr._interior_ptr_type_with_index`).
    /// Cloning that ARRAY keeps two diamond arms `PartialEq`.
    fn known_container_array(
        &self,
        parent: &Variable,
        item_ty: &TyRef,
    ) -> Option<crate::translator::rtyper::lltypesystem::lltype::Array> {
        if let Some(array) = array_carried_by_concretetype(parent.concretetype().as_ref()) {
            return Some(array);
        }
        self.gcarray_item_array_binding(item_ty).1
    }

    /// `&(*item).nested` is a new word: `same_as` of `parent`, with a new
    /// `SomeInteriorPtr` whose offsets are the parent's plus this field
    /// (`InteriorPtrRepr.rtype_getattr` of a `ContainerType`).
    ///
    /// `TO` is the lltype of `field_name` on the previous target
    /// (`_interior_ptr._expose`, `InteriorPtr.TO`). A previous target that
    /// is not a `Struct`, a missing field, or a non-container field type
    /// returns `None`. The parent's `Rc<SomeValue>` is not mutated. An
    /// unknown parent ARRAY returns `None` before any op.
    fn bind_extended_interior_word(
        &mut self,
        mir_bb: usize,
        parent: Variable,
        field_name: &str,
        item_ty: &TyRef,
    ) -> Option<Variable> {
        use crate::annotator::model::SomeValue;
        use crate::translator::rtyper::llannotation::SomeInteriorPtr;
        use crate::translator::rtyper::lltypesystem::lltype::{
            GcKind, InteriorOffset, InteriorPtr, LowLevelType, Ptr, PtrTarget,
        };

        let existing = annotated_interior(&parent);
        let ll = if let Some(interior) = existing {
            let field_t =
                exposed_container_field_lltype(interior.ll_ptrtype.TO.as_ref(), field_name)?;
            let mut offsets = interior.ll_ptrtype.offsets.clone();
            offsets.push(InteriorOffset::Field(field_name.to_string()));
            InteriorPtr {
                PARENTTYPE: interior.ll_ptrtype.PARENTTYPE.clone(),
                TO: Box::new(field_t),
                offsets,
            }
        } else {
            let Some(array) = self.known_container_array(&parent, item_ty) else {
                return None;
            };
            if array._gckind != GcKind::Gc {
                return None;
            }
            let field_t = exposed_container_field_lltype(&array.OF, field_name)?;
            InteriorPtr {
                PARENTTYPE: Box::new(LowLevelType::Array(Box::new(array.clone()))),
                TO: Box::new(field_t),
                offsets: vec![
                    InteriorOffset::Index(0),
                    InteriorOffset::Field(field_name.to_string()),
                ],
            }
        };
        let parent_has_struct = matches!(
            parent.concretetype(),
            Some(LowLevelType::Ptr(ref p)) if matches!(&p.TO, PtrTarget::Struct(_))
        );
        let stamp = if parent_has_struct {
            None
        } else {
            match ll.PARENTTYPE.as_ref() {
                LowLevelType::Array(array) if array._gckind == GcKind::Gc => {
                    let parent_ptr = Ptr {
                        TO: PtrTarget::Array(array.as_ref().clone()),
                    };
                    Some(parent_ptr._interior_ptr_type_with_index(&array.OF))
                }
                _ => return None,
            }
        };
        let bb_id = self.emit_bb(mir_bb);
        let res = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::GcRef);
        copy_concretetype(&parent, &res);
        if let Some(interior) = stamp {
            res.set_concretetype(Some(LowLevelType::Ptr(Box::new(Ptr {
                TO: PtrTarget::Struct(interior),
            }))));
        }
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(res.clone()),
            kind: OpKind::UnaryOp {
                op: "same_as".to_string(),
                operand: parent,
                result_ty: ValueType::Ref(None),
            },
        });
        *res.annotation.borrow_mut() = Some(std::rc::Rc::new(SomeValue::InteriorPtr(
            SomeInteriorPtr::new(ll),
        )));
        Some(res)
    }

    /// `Field*` then `Deref` of one local. Field names are outermost
    /// first (`InteriorPtr.offsets`). The pointer type is the deref
    /// local's type (`*mut ITEM` / `&mut SUB`).
    fn container_deref_fields(
        &self,
        place: &Place,
    ) -> Result<Option<(usize, TyRef, Vec<String>)>, LowerError> {
        let mut names_outside_in = Vec::new();
        let mut owned = clone_place(place);
        loop {
            let PlaceKind::Projection(pre, elem) = owned.kind else {
                return Ok(None);
            };
            if let Some(payload) = elem.field_payload() {
                let name = match self.resolve_adt_field(&pre.ty, payload)? {
                    Some((_, name, _, _, _)) => name,
                    None => field_label_from_payload(payload),
                };
                names_outside_in.push(name);
                owned = *pre;
                continue;
            }
            let is_deref = matches!(elem, ProjectionElem::Atom(ref atom) if atom == "Deref");
            if !is_deref {
                return Ok(None);
            }
            let PlaceKind::Local(local) = pre.kind else {
                return Ok(None);
            };
            names_outside_in.reverse();
            return Ok(Some((
                local as usize,
                clone_tyref(&pre.ty),
                names_outside_in,
            )));
        }
    }

    /// Path relative to the array ITEM for one access through an
    /// exclusive container borrow (`InteriorPtrRepr.rtype_setattr`).
    ///
    /// The names are `InteriorPtr.offsets` on the bound word, then any
    /// fields still on `slot` (`container_deref_fields`), then `leaf`.
    /// That sequence already starts at the ITEM. The caller does not
    /// add the word's offsets again. A direct `*item` has no field
    /// offsets and stays on `item_interior_words`.
    fn container_alias_access(
        &mut self,
        mir_bb: usize,
        slot: &Place,
        leaf: &str,
    ) -> Result<Option<(Vec<String>, ItemInteriorWords)>, LowerError> {
        let Some((local, ptr_ty, extra)) = self.container_deref_fields(slot)? else {
            return Ok(None);
        };
        let Some(var) = self.bound_local_var(local) else {
            return Ok(None);
        };
        let names = interior_field_offset_names(&var).unwrap_or_default();
        if names.is_empty() && extra.is_empty() {
            return Ok(None);
        }
        // An index-only Interior still needs the field projections that
        // remain on the MIR base (`(*item).sub.n`).
        if annotated_interior(&var).is_none() {
            return Ok(None);
        }
        let mut parts = names;
        parts.extend(extra);
        parts.push(leaf.to_string());
        let bb_id = self.emit_bb(mir_bb);
        let words = self.unpack_item_interior(bb_id, var, &ptr_ty);
        Ok(Some((parts, words)))
    }

    /// `&(*item).nested` / `&mut (*sub).inner` is the item word.
    /// `&(*item).a.b` is that word only while each field extends it.
    ///
    /// `InteriorPtrRepr.rtype_getattr` of a `ContainerType` returns the
    /// word whose offsets already include the new field
    /// (`_interior_ptr._expose` appends one offset). A field that is not
    /// a `ContainerType` is `getinteriorfield`, not a shorter offset list
    /// used as the address of the longer path. The first field keeps the
    /// word reached so far when the extend fails (unknown ARRAY, or the
    /// field is not a container). A later field that fails the extend
    /// declines, and the generic path emits the access.
    fn interior_container_borrow_word(
        &mut self,
        mir_bb: usize,
        place: &Place,
    ) -> Result<Option<Variable>, LowerError> {
        if !self.inline_substruct_field_is_address(&place.ty) {
            return Ok(None);
        }
        let Some((local, ptr_ty, names)) = self.container_deref_fields(place)? else {
            return Ok(None);
        };
        if names.is_empty() {
            return Ok(None);
        }
        // Nested `&mut (*sub).inner` extends the borrow already bound
        // to this local. The captured word is not re-resolved.
        let mut word = if let Some(var) = self.bound_local_var(local)
            && annotated_interior(&var).is_some()
        {
            var
        } else if self.ty_is_item_pointer(&ptr_ty) {
            self.resolve_place(
                mir_bb,
                Place {
                    kind: PlaceKind::Local(local as u64),
                    ty: ptr_ty.clone(),
                },
            )?
        } else {
            return Ok(None);
        };
        for (field_index, field_name) in names.iter().enumerate() {
            if let Some(extended) =
                self.bind_extended_interior_word(mir_bb, word.clone(), field_name, &ptr_ty)
            {
                word = extended;
            } else if field_index == 0 {
                // Unknown ARRAY, or a target that is not a container:
                // the word reached so far is still the address
                // (`InteriorPtrRepr.rtype_getattr` of a container).
                return Ok(Some(word));
            } else {
                // A later non-container is not this prefix.
                // `InteriorPtrRepr.rtype_getattr` emits `getinteriorfield`.
                // `_interior_ptr._expose` appends the offset only for a
                // `ContainerType`.
                return Ok(None);
            }
        }
        Ok(Some(word))
    }

    /// Lower `&(*p).f` / `&raw (*p).f` for an inline struct field as
    /// `rewrite_op_getsubstruct` does. Offset zero is `p` itself. A
    /// nonzero offset on a classdef-less `repr(C)` pointee is
    /// `int_add(p, offsetof)` (`_gckind == 'raw'`). A GC interior address
    /// still takes the deferred `RawAddr` refusal: it cannot enter the
    /// Ref bank. A container field of a `GcArray` item is the interior
    /// word (`InteriorPtrRepr.rtype_getattr`). A scalar field of a
    /// recorded `ptr::add` alias declines: the generic arm emits
    /// `rewrite_op_getinteriorfield`.
    pub(in crate::front::mir) fn lower_inline_substruct_address(
        &mut self,
        mir_bb: usize,
        place: &Place,
    ) -> Result<Option<Variable>, LowerError> {
        // A raw-owned exception attr is the pointer word the instance
        // holds (`PyCode._signature`), not an interior address of the
        // by-value struct.
        if self.place_is_raw_owned_exception_field(place) {
            return Ok(None);
        }
        // Before the layout offset. A `[null, i]` field of a classed
        // item has no `rewrite_op_getsubstruct` offset, and the word
        // is still the item (`InteriorPtrRepr.rtype_getattr`).
        if let Some(word) = self.interior_container_borrow_word(mir_bb, place)? {
            return Ok(Some(word));
        }
        // Identity-word `&(*alias).field` is the field value
        // (`rewrite_op_getinteriorfield`). `rewrite_op_getsubstruct` at
        // offset zero returns the header pointer.
        if self.interior_alias_field_place(place) {
            return Ok(None);
        }
        let Some(offset) = self.inline_substruct_field_offset(place)? else {
            return Ok(None);
        };
        let PlaceKind::Projection(inner, _) = &place.kind else {
            unreachable!("inline_substruct_field_offset matched a projection");
        };
        // `&(*item).nested` of a `GcArray` item is the same interior word
        // (`rptr.py` `InteriorPtrRepr.rtype_getattr` of a container).
        // `jtransform.py` `rewrite_op_direct_ptradd` is raw-only.
        if let PlaceKind::Projection(ptr_place, ProjectionElem::Atom(name)) = &inner.kind
            && name == "Deref"
            && self.ty_is_item_pointer(&ptr_place.ty)
        {
            return Ok(Some(self.resolve_place(mir_bb, clone_place(ptr_place))?));
        }
        let base = self.resolve_place(mir_bb, clone_place(inner))?;
        if offset == 0 {
            return Ok(Some(base));
        }
        let classdef_less = tyref_node(&inner.ty, self.llbc)
            .and_then(|node| strip_ty_wrappers(node, self.llbc))
            .is_some_and(|node| {
                adt_node_class_root_identity(node, self.llbc, self.tombstoned_leaves).is_none()
            });
        if classdef_less {
            return Ok(Some(
                self.emit_raw_substruct_address(mir_bb, base, offset, &place.ty),
            ));
        }
        let bb_id = self.emit_bb(mir_bb);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: None,
            kind: OpKind::Abort {
                kind: crate::model::UnknownKind::UnsupportedExpr {
                    variant: crate::model::UnsupportedExprKind::RawAddr,
                },
            },
        });
        Ok(Some(base))
    }

    /// `rewrite_op_getsubstruct` for a raw pointee: `int_add(p, offset)`.
    ///
    /// A field whose declared type is a GC class is an interior pointer
    /// into the allocation — the same `cast_ptr_to_int` + add +
    /// `cast_int_to_ptr` + `cast_instance` sequence
    /// [`Self::emit_array_tail_item_ptr`] emits for a class living at a
    /// byte offset. An inlined `GcArray` item (`lltype.py`
    /// `direct_arrayitems`, `_subarray._makeptr`) is that function's
    /// 2-arg `ann_cast_int_to_ptr`. Index 0 is `_ptr._expose`:
    /// `Ptr(ITEM)`. A
    /// classdef-less field stays in the int bank
    /// (`rewrite_raw_substruct_address`,
    /// [`Self::items_block_item_address`]).
    pub(in crate::front::mir) fn emit_raw_substruct_address(
        &mut self,
        mir_bb: usize,
        base: Variable,
        offset: u64,
        field_ty: &TyRef,
    ) -> Variable {
        let bb_id = self.emit_bb(mir_bb);
        if let Some(root) = tyref_class_root_with(field_ty, self.llbc, self.tombstoned_leaves) {
            return self.emit_array_tail_item_ptr(bb_id, base, offset, &root, field_ty);
        }
        let addr = push_cast_ptr_to_int(&mut self.graph, bb_id, base);
        let off = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Signed);
        let off_n = i64::try_from(offset).expect("substruct offset fits in Signed");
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

    pub(in crate::front::mir) fn place_ref_is_address_of(place: &Place) -> bool {
        match &place.kind {
            PlaceKind::Projection(_, ProjectionElem::Atom(s)) if s == "Deref" => false,
            PlaceKind::Projection(..) => true,
            _ => false,
        }
    }

    /// Field of a marked exception class whose type is a by-value
    /// raw-flavor struct. `&field` is the stored `*mut T`, the same
    /// word a declared pointer field yields from `&*ptr`.
    pub(in crate::front::mir) fn place_is_raw_owned_exception_field(&self, place: &Place) -> bool {
        let PlaceKind::Projection(inner, ProjectionElem::Tagged(elem)) = &place.kind else {
            return false;
        };
        if elem.as_object().and_then(|map| map.get("Field")).is_none() {
            return false;
        }
        self.exception_disc_info_for_ty(&inner.ty).is_some()
            && tyref_is_by_value_raw_flavor_struct(
                &place.ty,
                self.llbc,
                &self.raw_alloc_flavor_structs,
            )
    }

    /// Field-only `InteriorPtrRepr` (`rptr.py` `InteriorPtrRepr.__init__`
    /// `numitemoffsets == 0`): a primitive scalar or GC-ref field of a GC
    /// owner reference. `lowleveltype = parentptrtype`, so the flow
    /// variable is the parent pointer. Enum variant fields, array items
    /// (`numitemoffsets != 0`, Deref of a RawPtr), transparent
    /// IntegerRepr wrappers, and cell-address fields stay on their existing
    /// paths.
    pub(in crate::front::mir) fn scalar_gc_field_interior_parts<'p>(
        &self,
        place: &'p Place,
    ) -> Result<Option<(&'p Place, &'p serde_json::Value)>, LowerError> {
        let PlaceKind::Projection(inner, ProjectionElem::Tagged(elem)) = &place.kind else {
            return Ok(None);
        };
        let Some(field_payload) = elem.as_object().and_then(|m| m.get("Field")) else {
            return Ok(None);
        };
        let Some((variant_idx, _)) = indexed_field_parts(field_payload) else {
            return Ok(None);
        };
        if variant_idx.is_some() {
            return Ok(None);
        }
        // Field-only parent is a GC object reference (`&mut Obj.field`,
        // `InteriorPtrRepr` `numitemoffsets == 0`). A RawPtr parent is an
        // array-item interior (`(*p.add(i)).y`) and stays on
        // `getinteriorfield`.
        let PlaceKind::Projection(ptr_place, ProjectionElem::Atom(label)) = &inner.kind else {
            return Ok(None);
        };
        if label != "Deref" {
            return Ok(None);
        }
        if tyref_peel_one_ref_node(&ptr_place.ty, self.llbc).is_none() {
            return Ok(None);
        }
        // `e = &*ptr.add(i)` reborrows the item as `&Entry`. `e.field` is
        // still array-item `InteriorPtrRepr` (`numitemoffsets != 0` /
        // `rewrite_op_getinteriorfield`), not a GC-object field address
        // (`ann_direct_fieldptr`). The recorded alias and an index-only
        // `SomeInteriorPtr` (`emit_item_interior`) are that item.
        if let PlaceKind::Local(local) = ptr_place.kind {
            let local = local as usize;
            if self.interior_field_alias.contains_key(&local) {
                return Ok(None);
            }
            if self.index_only_interior_word(local).is_some() {
                return Ok(None);
            }
        }
        let gc_ref_field = tyref_peel_one_raw_ptr_node(&place.ty, self.llbc).is_some()
            && self.registered_gc_ptr_field_root(&place.ty).is_some();
        if !tyref_is_primitive_scalar(&place.ty, self.llbc) && !gc_ref_field {
            return Ok(None);
        }
        if tyref_transparent_inner_value_type(
            &inner.ty,
            self.llbc,
            self.tombstoned_leaves,
            self.gc_struct_ids,
            &self.raw_alloc_flavor_structs,
            self.struct_fields,
        )
        .is_some()
        {
            return Ok(None);
        }
        if container_declared_gc(
            &inner.ty,
            self.llbc,
            self.gc_struct_ids,
            self.immutable_fields,
            &self.raw_alloc_flavor_structs,
        ) != Some(true)
        {
            // Opaque owners have no Struct/Enum field list
            // (`declared_adt_struct_id`); the shared getattr still
            // emits their layout word (`opaque_scalar_field`).
            let Some(_) = self.opaque_scalar_field(&inner.ty, &place.ty, field_payload)? else {
                return Ok(None);
            };
        }
        Ok(Some((inner.as_ref(), field_payload)))
    }

    /// Field-only interior identity: the Repr's Field place, its inner
    /// (GC owner), and field payload (`scalar_gc_field_interior_parts`).
    /// The dest local holds the parent (`InteriorPtrRepr` `parentptrtype`).
    /// Dest may be `&T` / `&mut T` or `*const T` / `*mut T` of the scalar;
    /// load/store is getattr/setattr. An address of that dest is
    /// `direct_fieldptr`, declined at the use.
    pub(in crate::front::mir) fn field_interior_access(
        &self,
        local: usize,
    ) -> Result<Option<(Place, Place, serde_json::Value, TyRef)>, LowerError> {
        let Some(recorded) = self.field_interior_place(local) else {
            return Ok(None);
        };
        let recorded = clone_place(recorded);
        let Some(dest_ty) = self.mir_local_ty(local) else {
            return Ok(None);
        };
        if tyref_peel_one_ref_node(&dest_ty, self.llbc).is_none()
            && tyref_peel_one_raw_ptr_node(&dest_ty, self.llbc).is_none()
        {
            return Ok(None);
        }
        let Some((inner, field_payload)) = self.scalar_gc_field_interior_parts(&recorded)? else {
            return Ok(None);
        };
        let inner = clone_place(inner);
        let field_payload = field_payload.clone();
        let place_ty = clone_tyref(&recorded.ty);
        Ok(Some((recorded, inner, field_payload, place_ty)))
    }

    /// Parent class root of a field-0 inlined parent read of a GC class
    /// instance.
    ///
    /// `lltype.py` `Struct._first_struct` is the by-value first field of
    /// the same gckind. `rclass.py` `InstanceRepr.upcast` /
    /// `pairtype(InstanceRepr, InstanceRepr).convert_from_to` is
    /// `cast_pointer` of the instance pointer onto that parent; the child
    /// address is the parent address. A FieldRead/getattr of the prefix
    /// would walk `allinstancefields` and load an ancestor slot of the
    /// same name. Enums, closures, integer newtypes, Raw owners, and
    /// local (non-deref) aggregates are not that parent. A nested
    /// field-0 parent (`(*p).base.base`) is still that address: the
    /// container is a Deref, or is itself this parent read.
    fn gc_instance_first_struct_parent_root(
        &self,
        field_ty: &TyRef,
        place_ty: &TyRef,
        host_index: Option<(u32, u32)>,
        container_is_enum: bool,
        owner_is_closure_env: bool,
        owner_id: Option<&majit_ir::descr::StructId>,
        owner_root: &str,
        container: &Place,
    ) -> Result<Option<String>, LowerError> {
        if container_is_enum || owner_is_closure_env {
            return Ok(None);
        }
        if !(container.is_deref_projection()
            || self
                .gc_instance_first_struct_parent_root_of_place(container)?
                .is_some())
        {
            return Ok(None);
        }
        if host_index != Some((0, 0)) {
            return Ok(None);
        }
        let owner_gc = match owner_id {
            Some(id) => struct_id_is_declared_gc(self.gc_struct_ids, *id, owner_root),
            None => spelling_path_is_declared_gc(self.gc_struct_ids, owner_root),
        };
        if !owner_gc {
            return Ok(None);
        }
        let Some(parent_td) = tyref_by_value_struct_decl(
            field_ty,
            self.llbc,
            self.tombstoned_leaves,
            self.gc_struct_ids,
            &self.raw_alloc_flavor_structs,
            self.struct_fields,
        )
        .or_else(|| {
            tyref_by_value_struct_decl(
                place_ty,
                self.llbc,
                self.tombstoned_leaves,
                self.gc_struct_ids,
                &self.raw_alloc_flavor_structs,
                self.struct_fields,
            )
        }) else {
            return Ok(None);
        };
        if type_decl_is_by_value_integer_newtype(parent_td, self.llbc) {
            return Ok(None);
        }
        let Some(parent_root) = tyref_class_root_with(place_ty, self.llbc, self.tombstoned_leaves)
            .or_else(|| tyref_class_root_with(field_ty, self.llbc, self.tombstoned_leaves))
        else {
            return Ok(None);
        };
        let parent_id = struct_id_for_type_decl(parent_td);
        if !struct_id_is_declared_gc(self.gc_struct_ids, parent_id, &parent_root) {
            return Ok(None);
        }
        Ok(Some(parent_root))
    }

    /// [`Self::gc_instance_first_struct_parent_root`] of a Field place.
    fn gc_instance_first_struct_parent_root_of_place(
        &self,
        place: &Place,
    ) -> Result<Option<String>, LowerError> {
        let PlaceKind::Projection(inner, elem) = &place.kind else {
            return Ok(None);
        };
        let Some(payload) = elem.field_payload() else {
            return Ok(None);
        };
        let Some((owner_root, _, field_ty, owner_id, host_index)) =
            self.resolve_adt_field(&inner.ty, payload)?
        else {
            return Ok(None);
        };
        let field_ty = tyref_subst_bound_typevar(&field_ty, &inner.ty, self.llbc);
        let place_ty = tyref_subst_bound_typevar(&place.ty, &inner.ty, self.llbc);
        self.gc_instance_first_struct_parent_root(
            &field_ty,
            &place_ty,
            host_index,
            tyref_is_enum_free(&inner.ty, self.llbc),
            tyref_is_closure_env(&inner.ty, self.llbc),
            owner_id.as_ref(),
            &owner_root,
            inner,
        )
    }

    /// Ordinary Adt `Field` getattr after the base Variable is known
    /// (`PtrRepr.rtype_getattr` / `InstanceRepr.rtype_getattr`). Field-only
    /// interior uses this with the owner Variable as base
    /// (`InteriorPtrRepr.rtype_getattr`). Length headers and opaque
    /// scalar words share this emission (`PtrRepr.rtype_len` /
    /// `opaque_scalar_field`).
    fn emit_resolved_adt_field_read(
        &mut self,
        mir_bb: usize,
        base: Variable,
        inner: &Place,
        field_payload: &serde_json::Value,
        place_ty: &TyRef,
        convert_harvested_mix_level: bool,
    ) -> Result<Variable, LowerError> {
        // rptr.py InteriorPtrRepr.rtype_getattr: an element reference is
        // the parent/index pair even when a reborrow bypasses the alias arm.
        // A multi-field by-value field is the leaf copy
        // (`all_interiorfielddescrs` refuses `array(struct(struct))`).
        // Every other field of a recorded `ptr::add` is
        // [`Self::try_emit_interior_field_read`]. An item pointer that
        // is not that alias unpacks (`emit_unpacked_item_field_read`).
        if self.ty_scan_is_item(&inner.ty)
            && let Some((owner, name, field_ty, owner_id, host_index)) =
                self.resolve_adt_field(&inner.ty, field_payload)?
        {
            let field_ty = tyref_subst_bound_typevar(&field_ty, &inner.ty, self.llbc);
            let place_ty = tyref_subst_bound_typevar(place_ty, &inner.ty, self.llbc);
            if let Some(nested) = tyref_by_value_struct_decl(
                &place_ty,
                self.llbc,
                self.tombstoned_leaves,
                self.gc_struct_ids,
                &self.raw_alloc_flavor_structs,
                self.struct_fields,
            ) {
                if let Some(words) = self.item_interior_words(mir_bb, inner)? {
                    let bb_id = self.emit_bb(mir_bb);
                    let base =
                        self.emit_item_interior(bb_id, words.array_ptr, words.index, &inner.ty);
                    // `emit_item_interior` stamps only `Index`. This read
                    // peels `name` between that word and the struct.
                    let mut container_path = interior_field_offset_names(&base).unwrap_or_default();
                    container_path.push(name.clone());
                    let field = FieldDescriptor::new(name, Some(owner))
                        .with_owner_id(owner_id)
                        .with_base_is_deref(true)
                        .with_host_index(host_index);
                    return Ok(self.emit_inlined_struct_value_read(
                        mir_bb,
                        &base,
                        nested,
                        &place_ty,
                        &inner.ty,
                        field_payload,
                        &field,
                        &container_path,
                    )?);
                }
            } else if let Some(res) = self.try_emit_interior_field_read(
                mir_bb,
                inner,
                &owner,
                &name,
                &owner_id,
                &field_ty,
                &place_ty,
                tyref_is_enum_free(&inner.ty, self.llbc),
                tyref_is_closure_env(&inner.ty, self.llbc),
                convert_harvested_mix_level,
            )? {
                return Ok(res);
            } else if let Some(words) = self.item_interior_words(mir_bb, inner)? {
                return Ok(self.emit_unpacked_item_field_read(
                    mir_bb,
                    &words,
                    &owner,
                    &name,
                    owner_id,
                    host_index,
                    &field_ty,
                    &place_ty,
                    &inner.ty,
                    false,
                    false,
                    convert_harvested_mix_level,
                ));
            }
        }
        // Length header of a declared two-field `GcArray`
        // wrapper (`lltype.py`): offset-0 integer immediately
        // before the `[T; 0]` tail. That word is `getarraysize`
        // / `ll_fixed_length` (`rlist.py`), not `getattr` of a
        // named field. Found by the `GcType` declaration plus
        // the two-field layout, never by the Rust field name
        // (`capacity` / `length`). A `GcStruct` with extra
        // prefix fields, and an ordinary struct with an
        // `_arrayfld` tail, keep those as `getattr`.
        let immutable_static_id = self.place_peels_to_immutable_static_id(inner);
        if let Some(gid) = immutable_static_id
            && let Some((_, field_idx)) = indexed_field_parts(field_payload)
            && let Some(op) = fold_immutable_static_field(self.llbc, gid, field_idx)
        {
            let res = self
                .graph
                .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
            let bb_id = self.emit_bb(mir_bb);
            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: Some(res.clone()),
                kind: op,
            });
            return Ok(res);
        }
        let field_pure = immutable_static_id.is_some();
        if let Some(array_type_id) =
            self.flexible_gcarray_header_array_type_id(&inner.ty, field_payload)?
        {
            let bb_id = self.emit_bb(mir_bb);
            let res = self
                .graph
                .alloc_value_var_with_type(crate::model::ConcreteType::Signed);
            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: Some(res.clone()),
                kind: OpKind::ArrayLen {
                    base,
                    array_type_id: Some(array_type_id),
                    array: None,
                    nolength: false,
                    gckind: crate::model::ArrayGcKind::Gc,
                },
            });
            return Ok(res);
        }
        let Some((owner_root, field_name, field_ty, owner_id, host_index)) =
            self.resolve_adt_field(&inner.ty, field_payload)?
        else {
            if let Some((owner, name, ty, word)) =
                self.opaque_scalar_field(&inner.ty, place_ty, field_payload)?
            {
                let base_is_deref = inner.is_deref_projection();
                let bb_id = self.emit_bb(mir_bb);
                let res = self
                    .graph
                    .alloc_value_var_with_type(concretetype_for_field(&ty));
                self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                    result: Some(res.clone()),
                    kind: OpKind::FieldRead {
                        base,
                        field: FieldDescriptor::new(name, Some(owner))
                            .with_base_is_deref(base_is_deref)
                            .with_scalar_word(word),
                        ty,
                        pure: false,
                    },
                });
                return Ok(res);
            }
            return Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: Field projection has no Adt field"
            )));
        };
        let field_ty = tyref_subst_bound_typevar(&field_ty, &inner.ty, self.llbc);
        let place_ty = tyref_subst_bound_typevar(place_ty, &inner.ty, self.llbc);
        // Whether this read projects an enum variant's payload.
        // It selects the payload projection below.
        let container_is_enum = tyref_is_enum_free(&inner.ty, self.llbc);
        // A reference-typed Result/Option shells classdef-less;
        // the payload read casts to the variant class below.
        // Carrier `Result<T, PyError>` is the exception transform.
        // `owner_root` is the class identity (`result::Result<String,E>::Ok`).
        // A leading `Result::` / `Result<` is that class; `::Result`
        // covers a qualified spelling.
        let enum_payload_owner = owner_root.starts_with("Result::")
            || owner_root.starts_with("Result<")
            || owner_root.starts_with("Option::")
            || owner_root.starts_with("Option<")
            || owner_root.contains("::Result::")
            || owner_root.contains("::Result<")
            || owner_root.contains("::Option::")
            || owner_root.contains("::Option<");
        let enum_payload_class = container_is_enum
            && enum_payload_owner
            && !crate::front::result_exc::tyref_is_result_of_carrier(
                &inner.ty,
                self.llbc,
                self.static_addrs.error_carrier,
            );
        // A closure env is identified from the type decl's
        // `src: Closure` origin, not from the `closure` name
        // leaf.
        let owner_is_closure_env = tyref_is_closure_env(&inner.ty, self.llbc);
        // Narrow a raw-pointer-deref base to
        // `SomeInstance(<pointee root>)` before the field read.
        // A `(*p).field` where `p: *mut/*const <Struct>` now
        // carries `Ref(Some(pointee))` from `tyref_to_value_type`.
        // Recast only a genuine downcast; identity when the base
        // already names that class — the same
        // `__cast_instance_intrinsic` narrow the
        // ptr-identity-cast arm applies before its own field reads.
        let narrow_root: Option<String> = match &inner.kind {
            PlaceKind::Projection(pre, ProjectionElem::Atom(s)) if s == "Deref" => {
                // A `*mut Utf8Str` is rstr `Ptr(STR)`
                // (`rpython/rtyper/lltypesystem/rstr.py` `STR`),
                // already painted `ValueType::Str`. It is not a
                // `SomeInstance` of a class (`LLHelpers.ll_strlen`).
                if tyref_raw_ptr_pointee_is_string_value(&pre.ty, self.llbc) {
                    None
                } else {
                    let stripped = tyref_node(&pre.ty, self.llbc)
                        .and_then(|n| strip_ty_wrappers(n, self.llbc));
                    // `(*p).f` on a raw address is `getfield_raw` at the
                    // host offset. A cast onto the gc shell is the Gc
                    // pointee's narrow.
                    if stripped.as_ref().is_some_and(|n| {
                        raw_ptr_node_is_declared_raw(
                            n,
                            self.llbc,
                            self.gc_struct_ids,
                            &self.raw_alloc_flavor_structs,
                        )
                    }) {
                        None
                    } else {
                        // `from_obj` yields `&'static mut Self`
                        // (`pyre_class`). Deref of that borrow is
                        // the same instance narrow as `*mut Self`;
                        // leaving it uncast reads `maxlen` /
                        // `size` / `ptr` off `PyObject`.
                        // A RawPtr ADT that is not declared Gc
                        // (`rordereddict.py` `DICTENTRY` /
                        // `lltype.py` `Struct` inlined in
                        // `GcArray`) stays SomePtr
                        // (`llannotation.py`
                        // `lltype_to_annotation`). Emitting
                        // `__cast_instance_intrinsic` onto that
                        // ITEM merges Instance ∪ Ptr at
                        // `RDict::entry_at`.
                        self.registered_gc_ptr_field_root(&pre.ty)
                                .filter(|root| {
                                    !self.struct_fields.is_some_and(|reg| {
                                        crate::annotator::bookkeeper::struct_root_template_is_gcarray_item(
                                            reg, root,
                                        )
                                    })
                                })
                                .or_else(|| {
                                stripped.and_then(|n| {
                                    raw_ptr_pointee_class_root_with(
                                        n,
                                        self.llbc,
                                        self.tombstoned_leaves,
                                    )
                                    .filter(|root| {
                                        spelling_path_is_declared_gc(
                                            self.gc_struct_ids,
                                            root,
                                        )
                                    })
                                })
                            })
                    }
                }
            }
            _ => None,
        };
        // Whether the container was reached through a pointer.
        // Distinct from `narrow_root`, which is only `Some` for
        // a *raw-pointer* deref whose pointee class resolves —
        // a `&self` deref leaves it `None`, so it cannot stand
        // in for this test.
        let base_is_deref = inner.is_deref_projection();
        let first_struct_parent_root = self.gc_instance_first_struct_parent_root(
            &field_ty,
            &place_ty,
            host_index,
            container_is_enum,
            owner_is_closure_env,
            owner_id.as_ref(),
            &owner_root,
            inner,
        )?;
        let field_vt = if tyref_option_of_rust_vec_item_kind(&place_ty, self.llbc).is_some()
            || tyref_option_of_rust_vec_item_kind(&field_ty, self.llbc).is_some()
        {
            ValueType::Unsigned
        } else {
            tyref_to_value_type_with(
                &place_ty,
                self.llbc,
                self.tombstoned_leaves,
                self.gc_struct_ids,
                &self.raw_alloc_flavor_structs,
                self.struct_fields,
            )
        };
        let owner_declared_gc =
            self.container_owner_declared_gc(inner, value_type_is_int_bank(&field_vt));
        // Captured before `resolve_place` moves `inner`. A
        // by-value `String` attr of a marked exception class
        // is rstr `Ptr(STR)` at the read, same as the row
        // registered for the class.
        let read_rstr_attr = self.exception_disc_info_for_ty(&inner.ty).is_some()
            && (tyref_is_by_value_alloc_string(&field_ty, self.llbc)
                || tyref_is_by_value_alloc_string(&place_ty, self.llbc));
        // A by-value `Vec<String>` attr is the list pointer.
        // `inline_vec` would make `missing.len()` read the rust
        // header's length word (`inline_vec_field_part`).
        let read_list_of_str = self.exception_disc_info_for_ty(&inner.ty).is_some()
            && (tyref_is_by_value_vec_string(&field_ty, self.llbc)
                || tyref_is_by_value_vec_string(&place_ty, self.llbc));
        // A by-value raw-flavor struct attr is the `*mut T`
        // word. `inline_vec` would treat that pointer as a
        // rust header.
        let read_raw_owned = self.exception_disc_info_for_ty(&inner.ty).is_some()
            && (tyref_is_by_value_raw_flavor_struct(
                &field_ty,
                self.llbc,
                &self.raw_alloc_flavor_structs,
            ) || tyref_is_by_value_raw_flavor_struct(
                &place_ty,
                self.llbc,
                &self.raw_alloc_flavor_structs,
            ));
        // Overlay raw storage (`declared_raw_adt_node`):
        // `SomePtr.getattr` of a GCREF field is
        // `lltype.cast_opaque_ptr` onto the instance
        // (`lltype.py` `ann_cast_opaque_ptr`). A GC
        // instance's typed pointer field is already
        // SomeInstance; a second
        // `__cast_instance_intrinsic` is the double
        // narrow `jtransform.py`
        // `rewrite_op_cast_opaque_ptr` aliases away.
        let overlay_gcref_getattr = tyref_node(&inner.ty, self.llbc)
            .and_then(|n| {
                declared_raw_adt_node(
                    n,
                    self.llbc,
                    self.gc_struct_ids,
                    self.immutable_fields,
                    &self.raw_alloc_flavor_structs,
                )
            })
            .is_some();
        let scalar_word = self.llbc_scalar_field_word(&inner.ty, host_index, &field_ty, &place_ty);
        let bb_id = self.emit_bb(mir_bb);
        let base = if let Some(root) = narrow_root {
            let narrowed = self
                .graph
                .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: Some(narrowed.clone()),
                kind: crate::model::cast_instance_call(root, base),
            });
            narrowed
        } else {
            base
        };
        if let Some(parent_root) = first_struct_parent_root {
            let res = self
                .graph
                .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: Some(res.clone()),
                kind: crate::model::cast_instance_call(parent_root, base),
            });
            return Ok(res);
        }
        let base = if enum_payload_class {
            let narrowed = self
                .graph
                .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: Some(narrowed.clone()),
                kind: crate::model::cast_instance_call(owner_root.clone(), base),
            });
            narrowed
        } else {
            base
        };
        // The field's DECLARED ty is the polymorphic decl's
        // (monomorphize=false): for a generic container
        // (`ControlFlow<B, C>`, `Result<T, E>`) it is a bare
        // type variable, which projects to the `Ref`
        // fallback even when the instantiated payload is an
        // `i64`.  The place's post-projection type carries
        // the substituted use-site type, so prefer it; keep
        // the decl ty for the rare place shapes whose
        // post-projection type the reader cannot resolve.
        //
        // A shell variant's payload takes the shell projection:
        // the `&P` a slice accessor hands back through
        // `Option`/`Result`/`ControlFlow` is the primitive, not
        // a pointer the program stores.  A closure-env field
        // whose declared type is a shared borrow of a primitive
        // is the same integer: the body reads the capture
        // through that borrow as a scalar (`Rvalue::Ref`
        // aliases the referent).  An ordinary struct's `&P`
        // field is a pointer the program stores and compares.
        let mut ty = crate::virtualizable_decl::overlay_virtualizable_llfield_value_type(
            &owner_root,
            &field_name,
            adt_field_read_value_type(
                &place_ty,
                &field_ty,
                container_is_enum,
                owner_is_closure_env,
                owner_declared_gc,
                self.llbc,
                self.tombstoned_leaves,
                self.gc_struct_ids,
                &self.raw_alloc_flavor_structs,
                self.struct_fields,
            ),
        );
        if tyref_option_of_rust_vec_item_kind(&place_ty, self.llbc).is_some()
            || tyref_option_of_rust_vec_item_kind(&field_ty, self.llbc).is_some()
        {
            // FLAG_UNSIGNED overlay (`rrustvec.rs rust_vec_lltype`). The
            // matching store already uses Unsigned
            // (`emit_resolved_adt_field_write`). A Ref load is
            // `getfield_gc_r` of that int word; `as_deref` then
            // `raw_load`s None=0.
            ty = ValueType::Unsigned;
        }
        if read_rstr_attr {
            ty = ValueType::Str;
        } else if read_list_of_str {
            ty = ValueType::Ref(Some(crate::front::mir::RPY_LIST_OF_STR.to_string()));
        } else if read_raw_owned {
            let raw_ty = if tyref_is_by_value_raw_flavor_struct(
                &place_ty,
                self.llbc,
                &self.raw_alloc_flavor_structs,
            ) {
                &place_ty
            } else {
                &field_ty
            };
            let raw = exception_class_raw_owned_attr(
                raw_ty,
                self.llbc,
                self.tombstoned_leaves,
                self.gc_struct_ids,
                &self.raw_alloc_flavor_structs,
                no_tombstoned_leaves(),
                self.struct_fields,
            )
            .expect("raw-owned exception attr has a pointer row");
            ty = ValueType::Ref(Some(raw.class_root));
        }
        // `rewrite_op_getfield`: kind is `getkind(RESULT)`, the
        // dest register. Unknown banks as `'r'`, so an Int field
        // of a raw owner becomes `getfield_raw_r`.
        let res = self
            .graph
            .alloc_value_var_with_type(concretetype_for_field(&ty));
        // `W_BytesObject.data: *const BytesBlock` is `Ptr(STR)`
        // from the pointee declaration (`rstr.py` `STR`).
        stamp_rstr_str_ptr_from_pointee(&res, &place_ty, self.llbc);
        stamp_rstr_str_ptr_from_pointee(&res, &field_ty, self.llbc);
        let narrow_instance_class = container_is_enum
            && field_name == majit_charon_reader::ullbc::positional_field_name(0)
            && self.enum_payload_is_nullable_instance_ptr(&place_ty);
        // `Constants<C>(Box<[C]>)` is opaque in the interpreter
        // snapshot, so the field ty is not a visible `Box<[T]>`.
        // The length is still the fat metadata word.
        let constants_box = field_name == majit_charon_reader::ullbc::positional_field_name(0)
            && (owner_root == "Constants" || owner_root.ends_with("::Constants"));
        // `SetStrategyRef::deref` / `DictStrategyRef::deref` is
        // `self.imp` (`&dyn SetStrategy` / `&dyn DictStrategy`).
        // The caller reads `method_*` off that returned word as
        // the vtable. Trait-impl paths render as `<Impl>::deref`,
        // so the field's owner is what identifies the read. The
        // data word is the unit strategy; the vtable is next.
        let dyn_vtable = field_name == "imp"
            && (owner_root == "SetStrategyRef"
                || owner_root.ends_with("::SetStrategyRef")
                || owner_root == "DictStrategyRef"
                || owner_root.ends_with("::DictStrategyRef"))
            && (tyref_is_dyn_pointer(&field_ty, self.llbc)
                || tyref_is_dyn_pointer(&place_ty, self.llbc));
        // The ITEM recast and the general harvested-field recast use
        // the same declared owner (`rdict.py recast_key/recast_value`).
        let item_owner = owner_root.clone();
        let mut field = FieldDescriptor::new(field_name, Some(owner_root.clone()))
            .with_owner_id(owner_id)
            .with_owner_declared_gc(owner_declared_gc)
            .with_base_is_deref(base_is_deref)
            .with_host_index(host_index)
            .with_inline_vec(
                !read_list_of_str
                    && !read_raw_owned
                    && (field_ty_is_inline_vec(&field_ty, self.llbc)
                        || field_ty_is_inline_vec(&place_ty, self.llbc)),
            );
        // `RustVecRepr`: a one-word-item `Vec` is the header
        // address (`rewrite_op_getsubstruct`). `with_vec_part`
        // later clears this for Buf/Len so `.len()` stays a load.
        if tyref_rust_vec_item_kind(&field_ty, self.llbc).is_some()
            || tyref_rust_vec_item_kind(&place_ty, self.llbc).is_some()
        {
            field = field.with_taken_by_address(true);
        }
        if let Some(word) = scalar_word {
            field = field.with_scalar_word(word);
        }
        if dyn_vtable {
            field = field.with_vec_part(crate::model::VecFieldPart::FatVtable);
        }
        let field_base = base.clone();
        let field_name_for_ann = field.name.clone();
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(res.clone()),
            kind: OpKind::FieldRead {
                base,
                field,
                ty: ty.clone(),
                pure: field_pure,
            },
        });
        stamp_tuple_item_interior_from_write(&self.graph, &field_base, &field_name_for_ann, &res);
        if read_rstr_attr {
            stamp_as_rstr_str(&res);
            self.exception_rstr_attr_vars.push(res.clone());
        }
        if read_list_of_str {
            stamp_as_rpy_list_of_str(&res);
        }
        stamp_raw_u8_ccharp(&res, &place_ty, self.llbc);
        stamp_raw_u8_ccharp(&res, &field_ty, self.llbc);
        stamp_fn_ptr(
            &res,
            &place_ty,
            self.llbc,
            self.static_addrs.error_carrier,
            self.struct_fields,
        );
        stamp_fn_ptr(
            &res,
            &field_ty,
            self.llbc,
            self.static_addrs.error_carrier,
            self.struct_fields,
        );
        stamp_cell_pointer(&res, &place_ty, self.llbc);
        stamp_cell_pointer(&res, &field_ty, self.llbc);
        if tyref_is_inline_fat_ptr(&field_ty, self.llbc)
            || tyref_is_inline_fat_ptr(&place_ty, self.llbc)
            || tyref_is_u8_window(&field_ty, self.llbc)
            || tyref_is_u8_window(&place_ty, self.llbc)
            || tyref_transparent_inner_is_inline_fat_ptr(&field_ty, self.llbc)
            || tyref_transparent_inner_is_inline_fat_ptr(&place_ty, self.llbc)
            || constants_box
        {
            self.fat_box_vars.push(res.clone());
        }
        // The option (or the guard itself) is the reference
        // `OwnerRootGuard::new` stored. A later `.0 as *mut T`
        // has to return this read, not an integer cast of it.
        // `(*self).owner_root` types the place as a borrow of
        // the option; `tyref_is_erased_drop` peels that ref
        // (`owner_root_guard.rs`).
        if owner_root_guard::tyref_is_erased_drop(&place_ty, self.llbc)
            || owner_root_guard::tyref_is_erased_drop(&field_ty, self.llbc)
            || frame_anchor::tyref_is_anchor(&place_ty, self.llbc)
            || frame_anchor::tyref_is_option_of_anchor(&place_ty, self.llbc)
        {
            self.guard_word_vars.insert(res.clone());
        }
        if narrow_instance_class {
            // Dest-Str restore on the Managed STR payload
            // (`op_gc_restore_root` / `GCRefRepr.convert_from_to`)
            // before W_ROOT paints `PyObject` onto a `Ptr(STR)`
            // the BlockRoute phi then unions (`rstr.py`
            // `mallocstr`). A rust-heap `String` / `PathBuf`
            // paints `Ref` of a str-family class root so
            // `ll_strconcat` does not consume the owned header
            // (`rpath.py` `_posix_rnormpath` `s_Str0`; `rstr.py`
            // one string type); that Ref is still SomeString.
            if matches!(ty, ValueType::Str)
                || matches!(
                    &ty,
                    ValueType::Ref(Some(root))
                        if crate::front::mir::is_str_family_class_root(root)
                )
                || self.dest_ty_is_rstr_str(&place_ty)
                || self.dest_ty_is_rstr_str(&field_ty)
            {
                if let Some((kind, narrowed)) = self.ptr_cast_marker(
                    Some(&ty),
                    None,
                    &place_ty,
                    &res,
                    self.cast_src_is_pointer(Some(&field_ty), Some(&ty), &res),
                    Some(&field_ty),
                ) {
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(narrowed.clone()),
                        kind,
                    });
                    return Ok(narrowed);
                }
                return Ok(res);
            }
            // An instance pointer keeps that class's classdef
            // (`bookkeeper.py` `getuniqueclassdef`; `rclass.py`
            // `InstanceRepr`). Only an explicit upcast goes to
            // the base (`annlowlevel.py`
            // `cast_base_ptr_to_instance`). The payload type is
            // the post-projection place, then the substituted
            // declared field.
            let dest_root = self
                .nullable_instance_payload_class_root(&place_ty)
                .or_else(|| self.nullable_instance_payload_class_root(&field_ty));
            if let Some(dest_root) = dest_root {
                let narrowed = self
                    .graph
                    .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                    result: Some(narrowed.clone()),
                    kind: crate::model::cast_instance_call(dest_root, res),
                });
                return Ok(narrowed);
            }
            return Ok(res);
        }
        // `GcArray` ITEM pointer field (`rordereddict.py` `DICTENTRY`,
        // `lltype.py` Struct in `GcArray`). `rdict.py` `recast_key` /
        // `recast_value` is this op: `cast_gcref_to_instance` or
        // `cast_base_ptr_to_instance` (`annlowlevel.py`, both
        // `cast_instance`). `STRPTR` is `hlstr` (`HLStrEntry`); the
        // harvested load and the raw-owner recast below must not run as
        // well.
        if let Some(out) = self.cast_gcarray_item_field_read(
            bb_id,
            &item_owner,
            &[&place_ty, &field_ty],
            res.clone(),
        ) {
            return Ok(out);
        }
        // Mix-level load: harvested `OBJECTPTR` field stays
        // SomePtr (`lltype.py` `SomePtr.getattr`); recast onto
        // the dest instance (`annlowlevel.py`
        // `cast_base_ptr_to_instance`). A harvested `STRPTR`
        // field is `hlstr`. Return before the overlay /
        // raw-owner GCREF recasts so those paths cannot skip
        // as identity or emit a second cast. An exclusive
        // address-taking borrow keeps the FieldRead
        // (`direct_fieldptr`).
        if let Some(converted) = self.try_harvested_mix_level_field_load(
            bb_id,
            &owner_root,
            &place_ty,
            Some(&field_ty),
            res.clone(),
            convert_harvested_mix_level,
        ) {
            return Ok(converted);
        }
        // Overlay `w_cls` is GCREF (`overlay_field_lltype`).
        // Recast that SomePtr getattr onto the instance so
        // `instance_getclass` can merge it with
        // `(*obj).w_class` (`llannotation.py`
        // `pairtype(SomePtr, SomeObject).union`). Flavor-raw
        // overlay pointers (`terminator`) stay `SomePtr`.
        // Instance getfield of a typed `*const ClassObject` /
        // `*mut PyFrame` is already SomeInstance: one cast
        // at the GCREF → instance boundary
        // (`jtransform.py` `rewrite_op_cast_opaque_ptr`).
        if overlay_gcref_getattr
            && !dyn_vtable
            && !tyref_is_dyn_pointer(&field_ty, self.llbc)
            && !tyref_is_dyn_pointer(&place_ty, self.llbc)
            && !tyref_is_inline_fat_ptr(&field_ty, self.llbc)
            && !tyref_is_inline_fat_ptr(&place_ty, self.llbc)
            && let Some(root) = self
                .registered_gc_ptr_field_root(&place_ty)
                .or_else(|| self.registered_gc_ptr_field_root(&field_ty))
        {
            let narrowed = self
                .graph
                .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: Some(narrowed.clone()),
                kind: crate::model::cast_instance_call(root, res),
            });
            return Ok(narrowed);
        }
        // `W_BytesObject.data` is the `rstr.py` `STR` owner.
        // `SomePtr.getattr` (`lltype.py`) of a pointer field stays
        // SomePtr. A registered GC pointer dest is
        // `cast_base_ptr_to_instance`.
        if owner_declared_gc == Some(false) {
            return Ok(self.recast_gcref_word_to_registered_dest(bb_id, &place_ty, res));
        }
        return Ok(res);
    }

    /// Ordinary Adt `Field` setattr after the base Variable is known
    /// (`PtrRepr.rtype_setattr` / `InstanceRepr.rtype_setattr`). Field-only
    /// interior uses this with the owner Variable as base
    /// (`InteriorPtrRepr.rtype_setattr`). Length headers are not a
    /// settable field (`PtrRepr.rtype_len` / `ll_fixed_length`).
    fn emit_resolved_adt_field_write(
        &mut self,
        mir_bb: usize,
        base: Variable,
        inner: &Place,
        field_payload: &serde_json::Value,
        dest_ty: &TyRef,
        mut value: LinkArg,
    ) -> Result<(), LowerError> {
        // Length header of a declared two-field `GcArray` wrapper
        // (`lltype.py` `Array.getlength`; `rlist.py` `ll_fixed_length`).
        // The word is not a settable field. Ordinary projection writes
        // and field-only interior stores share this rejection.
        if self
            .flexible_gcarray_header_array_type_id(&inner.ty, field_payload)?
            .is_some()
        {
            return Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: write of a GcArray length header (immutable after allocation)"
            )));
        }
        let bb_id = self.emit_bb(mir_bb);
        if self.is_error_carrier_payload_field(&inner.ty, field_payload) {
            return self.emit_error_carrier_word_store(mir_bb, bb_id, inner, value);
        }
        let field_base_ty = clone_tyref(&inner.ty);
        let base_is_deref = inner.is_deref_projection();
        let interior_dest = match &inner.kind {
            PlaceKind::Projection(pre, ProjectionElem::Atom(name)) if name == "Deref" => {
                match pre.kind {
                    PlaceKind::Local(local) => Some(local as usize),
                    _ => None,
                }
            }
            _ => None,
        };
        let store_rstr_attr = self.exception_disc_info_for_ty(&field_base_ty).is_some()
            && tyref_is_by_value_alloc_string(dest_ty, self.llbc);
        let store_list_of_str = self.exception_disc_info_for_ty(&field_base_ty).is_some()
            && tyref_is_by_value_vec_string(dest_ty, self.llbc);
        let store_raw_owned = self.exception_disc_info_for_ty(&field_base_ty).is_some()
            && tyref_is_by_value_raw_flavor_struct(
                dest_ty,
                self.llbc,
                &self.raw_alloc_flavor_structs,
            );
        let (mut field, ty) = match self.resolve_adt_field(&field_base_ty, field_payload)? {
            Some((owner_root, field_name, field_ty, owner_id, host_index)) => {
                // Rust type-checks every assignment against the
                // projected place's substituted field type.  A
                // reference or raw pointer to a named ADT is
                // therefore the same instance slot as a field
                // initialized by an aggregate: preserve that
                // class on ordinary `self.field = value` writes
                // too.  Otherwise one pointer-shaped value
                // generalizes the session-global ClassDef attr to
                // the raw-pointer repr before a later getattr is
                // rtyped.  RPython keeps the declared
                // SomeInstance class on every assignment (and a
                // nullable pointer merely sets `can_be_None`).
                //
                // A harvested low-level struct whose field row is
                // `OBJECTPTR` (`field_row_lltype`) annotates as
                // `SomePtr` (`gcarray_item_struct_ptr_annotation` /
                // `raw_struct_ptr_annotation`). `SomePtr.setattr`
                // (`lltype.py`) has no SomeInstance case, so mix-level
                // code writes `cast_instance_to_base_ptr` first
                // (`annlowlevel.py`; `rclass.py` `ll_cast_to_object`).
                // An ITEM `STRPTR` / `GCREF` word is `llstr` /
                // `cast_instance_to_gcref` (`rdict.py` `recast_key` /
                // `recast_value`), not that OBJECTPTR cast. An OBJECTPTR
                // word `harvested_ll_objectptr_field` does not accept
                // stays on the ITEM recast. One cast per store.
                let item_word = self.gcarray_item_field_word(&owner_root, &[dest_ty, &field_ty]);
                let harvested_kind =
                    self.harvested_llptr_kind(&owner_root, dest_ty)
                        .filter(|kind| {
                            !(matches!(kind, HarvestedLlptrKind::ObjectPtr)
                                && matches!(
                                    item_word,
                                    Some(ItemFieldWord::Str) | Some(ItemFieldWord::GcRef { .. })
                                ))
                        });
                if let Some(kind) = harvested_kind {
                    value = emit_harvested_llptr_store_operand(
                        &mut self.graph,
                        bb_id,
                        value,
                        &field_name,
                        kind,
                    )?;
                } else if item_word.is_none() {
                    if let Some(root) = self.list_row_typed_items_store_root(
                        &owner_root,
                        &field_name,
                        Some(dest_ty),
                    ) {
                        value = self.narrow_value_to_instance_root(bb_id, value, &root);
                    } else {
                        value = self.narrow_typed_ref_field_value(bb_id, value, Some(dest_ty));
                    }
                }
                // `PyError.0 = pin_root(...)`: the declared field
                // is `PyObjectRef`, the class row is the inner
                // object (`*mut PyErrorObject`). Reads of
                // `self.0` already recast through
                // `cast_off_error_carrier`; the store must land
                // on that same inner class, or setattr unions
                // `PyObject ∪ PyErrorObject`.
                value = self.recast_error_carrier_field_store(bb_id, &field_base_ty, value);
                // `GcArray` ITEM store (`rordereddict.py` `DICTENTRY`).
                // `rdict.py` `recast_key` / `recast_value`
                // (`llops.convertvar`): `cast_instance_to_gcref`,
                // `cast_instance_to_base_ptr`, or `llstr` (`annlowlevel.py`
                // `LLStrEntry`) before `setfield` / `setinteriorfield`. Runs
                // before the interior-write return so both stores see the
                // cast.
                // The harvested OBJECTPTR / STRPTR conversion above already
                // cast. Running `recast_key` / `recast_value` as well would
                // convert the same operand twice.
                if harvested_kind.is_none() {
                    value = self.recast_gcarray_item_field_store(
                        bb_id,
                        &owner_root,
                        &[dest_ty, &field_ty],
                        value,
                    );
                }
                let owner_declared_gc = container_declared_gc(
                    &field_base_ty,
                    self.llbc,
                    self.gc_struct_ids,
                    self.immutable_fields,
                    &self.raw_alloc_flavor_structs,
                );
                let field_dest_ty = tyref_subst_bound_typevar(dest_ty, &field_base_ty, self.llbc);
                let overlaid = crate::virtualizable_decl::overlay_virtualizable_llfield_value_type(
                    &owner_root,
                    &field_name,
                    raw_field_address_value_type(
                        &field_dest_ty,
                        &field_dest_ty,
                        owner_declared_gc,
                        self.llbc,
                    )
                    .or_else(|| {
                        tyref_positional_aggregate_root(dest_ty, self.llbc)
                            .map(|root| ValueType::Ref(Some(root)))
                    })
                    .unwrap_or_else(|| {
                        // Annotator SomePtr on overlay
                        // FieldWrites. `history.py` getkind
                        // `'int'` is FUNC.RESULT / stamp,
                        // not this lltype.
                        self.value_type_of(&field_dest_ty)
                    }),
                );
                let ty = if store_rstr_attr {
                    ValueType::Str
                } else if store_list_of_str {
                    ValueType::Ref(Some(crate::front::mir::RPY_LIST_OF_STR.to_string()))
                } else if store_raw_owned {
                    // The row is one raw `*mut T`. `history.py
                    // getkind` of that `Ptr` (`rclass.py
                    // getgcflavor`) is `'int'`. `descr.py
                    // get_type_flag` is `FLAG_UNSIGNED`.
                    exception_class_raw_owned_attr(
                        dest_ty,
                        self.llbc,
                        self.tombstoned_leaves,
                        self.gc_struct_ids,
                        &self.raw_alloc_flavor_structs,
                        no_tombstoned_leaves(),
                        self.struct_fields,
                    )
                    .expect("raw-owned exception attr has a pointer row");
                    ValueType::Unsigned
                } else {
                    overlaid
                };
                if let Some(dest) = interior_dest
                    && self.interior_field_alias.contains_key(&dest)
                {
                    let mut field =
                        FieldDescriptor::new(field_name.clone(), Some(owner_root.clone()))
                            .with_owner_id(owner_id)
                            .with_owner_declared_gc(owner_declared_gc)
                            .with_base_is_deref(true)
                            .with_host_index(host_index);
                    if let Some(word) =
                        self.llbc_scalar_field_word(&field_base_ty, host_index, &field_ty, dest_ty)
                    {
                        field = field.with_scalar_word(word);
                    }
                    self.emit_interior_field_write(
                        mir_bb,
                        bb_id,
                        dest,
                        field,
                        value.clone(),
                        ty.clone(),
                    )?;
                    return Ok(());
                }
                // `(*item).field = value` when the pointer is an interior
                // word rather than a same-function alias
                // (`rptr.py` `InteriorPtrRepr.rtype_setattr`,
                // `jtransform.py` `rewrite_op_setinteriorfield`).
                // A by-value struct store is the leaf copy above this
                // function.
                let mut field = FieldDescriptor::new(field_name, Some(owner_root))
                    .with_owner_id(owner_id)
                    .with_owner_declared_gc(owner_declared_gc)
                    .with_base_is_deref(base_is_deref)
                    .with_host_index(host_index);
                if let Some(word) =
                    self.llbc_scalar_field_word(&field_base_ty, host_index, &field_ty, dest_ty)
                {
                    field = field.with_scalar_word(word);
                }
                if tyref_by_value_struct_decl(
                    dest_ty,
                    self.llbc,
                    self.tombstoned_leaves,
                    self.gc_struct_ids,
                    &self.raw_alloc_flavor_structs,
                    self.struct_fields,
                )
                .is_none()
                    && let Some(words) = self.item_interior_words(mir_bb, inner)?
                {
                    self.push_item_interior_field_write(
                        bb_id,
                        &words,
                        field.clone().with_base_is_deref(true),
                        value,
                        ty,
                    );
                    return Ok(());
                }
                (field, ty)
            }
            None => {
                if let Some((owner, name, ty, word)) =
                    self.opaque_scalar_field(&field_base_ty, dest_ty, field_payload)?
                {
                    (
                        FieldDescriptor::new(name, Some(owner))
                            .with_base_is_deref(base_is_deref)
                            .with_scalar_word(word),
                        ty,
                    )
                } else {
                    (
                        FieldDescriptor::new(field_label_from_payload(field_payload), None),
                        ValueType::Int,
                    )
                }
            }
        };
        if let Some(owner) = field.owner_root.as_deref() {
            value = self.coerce_gcref_null_store(bb_id, owner, &field.name, Some(&ty), value);
        }
        if let LinkArg::Value(var) = &value {
            stamp_cell_pointer(var, dest_ty, self.llbc);
        }
        value = self.coerce_signed_int_store(bb_id, &ty, Some(field.name.as_str()), value);
        value = field_store_link_arg(value, &ty);

        // `(*sub).field = value` through an exclusive container borrow.
        // The word is still the item pointer
        // (`InteriorPtrRepr.rtype_getattr`); the store is
        // `setinteriorfield` on the parent array
        // (`InteriorPtrRepr.rtype_setattr`), with `InteriorPtr.offsets`
        // in the field name.
        if tyref_by_value_struct_decl(
            dest_ty,
            self.llbc,
            self.tombstoned_leaves,
            self.gc_struct_ids,
            &self.raw_alloc_flavor_structs,
            self.struct_fields,
        )
        .is_none()
            && let Some((path, words)) = self.container_alias_access(mir_bb, inner, &field.name)?
        {
            field.name = path.join(".");
            field.base_is_deref = Some(true);
            self.push_item_interior_field_write(bb_id, &words, field, value, ty);
            return Ok(());
        }

        if tyref_is_charon_tagged_option_of_raw_ptr(dest_ty, self.llbc) {
            emit_tagged_raw_option_field_writes(&mut self.graph, bb_id, base, field, value)?;
            return Ok(());
        }
        let (value, ty) = if tyref_option_of_rust_vec_item_kind(dest_ty, self.llbc).is_some() {
            let stored = match value {
                LinkArg::Value(var) => option_rust_vec_store_operand(&mut self.graph, bb_id, &var),
                LinkArg::Const(constant) => match &constant.value {
                    crate::flowspace::model::ConstValue::None
                    | crate::flowspace::model::ConstValue::Int(0)
                    | crate::flowspace::model::ConstValue::UInt(0) => self
                        .graph
                        .push_op_var(bb_id, OpKind::ConstInt(0), true)
                        .expect("ConstInt"),
                    _ => {
                        return Err(LowerError::Unsupported(
                            "Option<Vec> field store of a non-null constant".to_string(),
                        ));
                    }
                },
            };
            (LinkArg::Value(stored), ValueType::Unsigned)
        } else {
            (value, ty)
        };
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: None,
            kind: OpKind::FieldWrite {
                base,
                field,
                value,
                ty,
            },
        });
        Ok(())
    }

    /// `InteriorPtrRepr.rtype_getattr` at a use of a field-only interior:
    /// getfield of the owner Variable bound into `local`. Does not
    /// `resolve_place` the recorded owner MIR local.
    pub(in crate::front::mir) fn field_interior_value_at_use(
        &mut self,
        mir_bb: usize,
        local: usize,
    ) -> Result<Option<Variable>, LowerError> {
        let Some((_, inner, field_payload, place_ty)) = self.field_interior_access(local)? else {
            return Ok(None);
        };
        let owner = self.defined_local(mir_bb, local)?;
        let res = self.emit_resolved_adt_field_read(
            mir_bb,
            owner,
            &inner,
            &field_payload,
            &place_ty,
            true,
        )?;
        Ok(Some(res))
    }

    fn scalar_address_pointee_descr(&self, local: usize) -> Option<(ValueType, usize, bool)> {
        let ty = self.mir_local_ty(local)?;
        if let Some(descr) = function_local_primitive_cell_descr(&ty, self.llbc, self.gc_struct_ids)
        {
            return Some(descr);
        }
        if let Some(descr) = tyref_mut_raw_pointer_slot_descr(&ty, self.llbc, self.gc_struct_ids) {
            return Some(descr);
        }
        // Dest of a raw reborrow is `*mut T` / `*const T`.
        let pointee = tyref_peel_one_ref_node(&ty, self.llbc)
            .or_else(|| tyref_peel_one_raw_ptr_node(&ty, self.llbc))?;
        function_local_primitive_cell_descr(
            &TyRef::Other(pointee.clone().into()),
            self.llbc,
            self.gc_struct_ids,
        )
        .or_else(|| {
            json_ty_is_thin_pointer_element(pointee, self.llbc)
                .then(|| json_ty_raw_store_descr(pointee, self.llbc, self.gc_struct_ids))
                .flatten()
        })
    }

    /// Load the pointee of a scalar-address binding. Kind is the one
    /// stamped on the Call dest: exposed interior is `LoadThroughPtr`
    /// (`InteriorPtrRepr.rtype_getattr`), a raw address is
    /// `rewrite_op_raw_load`. Uses the address word in `local`, not
    /// `resolve_place` of that local. Whole-local escapes use
    /// [`Self::scalar_address_escape_value`].
    pub(in crate::front::mir) fn scalar_address_value_at_use(
        &mut self,
        mir_bb: usize,
        local: usize,
    ) -> Result<Option<Variable>, LowerError> {
        let Some(kind) = self
            .local_var
            .get(local)
            .and_then(Option::as_ref)
            .and_then(LocalValue::scalar_address_kind)
        else {
            return Ok(None);
        };
        let Some((item_ty, itemsize, is_item_signed)) = self.scalar_address_pointee_descr(local)
        else {
            return Ok(None);
        };
        let base = self.defined_local(mir_bb, local)?;
        let bb = self.emit_bb(mir_bb);
        Ok(Some(emit_scalar_address_load(
            &mut self.graph,
            bb,
            base,
            item_ty,
            itemsize,
            is_item_signed,
            kind,
        )))
    }

    /// Whole-local escape of a scalar-address binding: return, call
    /// argument, aggregate field, cast. Kind is the one on the binding.
    /// Exposed interior passes the pointer word (`RETURN_VALUE` of the
    /// existing flow value / `InteriorPtrRepr`). A raw address still
    /// loads the pointee (`rewrite_op_raw_load`). Deref is
    /// [`Self::scalar_address_value_at_use`].
    pub(in crate::front::mir) fn scalar_address_escape_value(
        &mut self,
        mir_bb: usize,
        local: usize,
    ) -> Result<Option<Variable>, LowerError> {
        match self
            .local_var
            .get(local)
            .and_then(Option::as_ref)
            .and_then(LocalValue::scalar_address_kind)
        {
            Some(ScalarAddressKind::Interior) => Ok(Some(self.defined_local(mir_bb, local)?)),
            Some(ScalarAddressKind::Raw) => self.scalar_address_value_at_use(mir_bb, local),
            None => Ok(None),
        }
    }

    /// Store through a scalar-address binding. Kind is the one stamped
    /// on the Call dest: exposed interior is `StoreThroughPtr`, a raw
    /// address is `rewrite_op_raw_store`.
    pub(in crate::front::mir) fn scalar_address_store_at_use(
        &mut self,
        mir_bb: usize,
        local: usize,
        value: LinkArg,
    ) -> Result<bool, LowerError> {
        let Some(kind) = self
            .local_var
            .get(local)
            .and_then(Option::as_ref)
            .and_then(LocalValue::scalar_address_kind)
        else {
            return Ok(false);
        };
        let Some((item_ty, itemsize, is_item_signed)) = self.scalar_address_pointee_descr(local)
        else {
            return Ok(false);
        };
        let base = self.defined_local(mir_bb, local)?;
        let value = value.as_variable().cloned().ok_or_else(|| {
            LowerError::Schema(format!(
                "bb{mir_bb}: scalar-address store of a constant through local {local}"
            ))
        })?;
        let bb = self.emit_bb(mir_bb);
        emit_scalar_address_store(
            &mut self.graph,
            bb,
            base,
            value,
            item_ty,
            itemsize,
            is_item_signed,
            kind,
        );
        Ok(true)
    }

    /// `InteriorPtrRepr.rtype_setattr` at a use: setfield on the owner
    /// Variable in `local`.
    pub(in crate::front::mir) fn field_interior_store_at_use(
        &mut self,
        mir_bb: usize,
        local: usize,
        value: LinkArg,
    ) -> Result<bool, LowerError> {
        let Some((_, inner, field_payload, place_ty)) = self.field_interior_access(local)? else {
            return Ok(false);
        };
        let owner = self.defined_local(mir_bb, local)?;
        self.emit_resolved_adt_field_write(
            mir_bb,
            owner,
            &inner,
            &field_payload,
            &place_ty,
            value,
        )?;
        Ok(true)
    }

    /// `*(tuple.1) = v` leftover of a remaining-pointer field
    /// (`InteriorPtrRepr.rtype_setattr`). The tuple dest stays `One`;
    /// store through component `idx` (`rtuple.py`
    /// `TupleRepr.getitem_internal`).
    fn leftover_remaining_pointer_store_at_use(
        &mut self,
        mir_bb: usize,
        owner: usize,
        field_elem: &ProjectionElem,
        inner_ty: &TyRef,
        value: LinkArg,
    ) -> Result<bool, LowerError> {
        if !tyref_remaining_mut_pointer_slot(inner_ty, self.llbc) {
            return Ok(false);
        }
        let Some((_, idx)) = field_elem.field_payload().and_then(indexed_field_parts) else {
            return Ok(false);
        };
        if let Some(src) = self.tuple_src_operand(owner, idx)
            && self.field_interior_store_at_use(mir_bb, src, value.clone())?
        {
            return Ok(true);
        }
        let Some(place) = self.tuple_src_operand_place(owner, idx) else {
            return Ok(false);
        };
        if tyref_remaining_mut_pointer_slot(&place.ty, self.llbc) {
            let ptr = self.resolve_place(mir_bb, clone_place(&place))?;
            let stored = value.as_variable().cloned().ok_or_else(|| {
                LowerError::Schema(format!(
                    "bb{mir_bb}: remaining-pointer leftover store of a constant"
                ))
            })?;
            let bb_id = self.emit_bb(mir_bb);
            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: None,
                kind: OpKind::StoreThroughPtr {
                    ptr,
                    value: stored,
                    raw: None,
                },
            });
            return Ok(true);
        }
        let Some(repr) = self.field_interior_repr_from_place(&place)? else {
            return Ok(false);
        };
        let Some((inner, field_payload)) = self.scalar_gc_field_interior_parts(&repr.place)? else {
            return Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: remaining-pointer leftover lost InteriorPtrRepr parent \
                 (`rptr.py` `InteriorPtrRepr.__init__`)"
            )));
        };
        let owner_var = self.resolve_place(mir_bb, clone_place(inner))?;
        self.emit_resolved_adt_field_write(
            mir_bb,
            owner_var,
            inner,
            field_payload,
            &repr.place.ty,
            value,
        )?;
        Ok(true)
    }

    /// `&T` of a transparent scalar is the word, so the field read stays a
    /// value. Any other projection borrow is the place address.
    ///
    /// An erased `OwnerRootGuard` is that one reference. Borrowing the
    /// option to match on it reads the word `new` stored; marking the
    /// read as an address would hand the consumer the slot instead.
    ///
    /// A fieldless enum is the same scalar case: `tyref_to_value_type`
    /// colors it `Int`, and `Rvalue::Ref` is identity
    /// (`tyref_is_borrowed_fieldless_enum_free`). Marking `&(*p).kind`
    /// as an address would hand PartialEq the slot instead of the tag.
    ///
    /// A borrow whose result `&T` is a raw address (`ty_is_raw_address`)
    /// and whose owner is reached through a raw-address Deref is also
    /// the field's address (`rewrite_op_getsubstruct` `int_add`). The
    /// field *value* of a tagged enum intern's `Ref` (`SomeInstance`);
    /// `&Enum` intern's `Int`. `container_owner_declared_gc` only
    /// stamps a raw owner for an int-bank field value, so this arm
    /// covers the borrow of a Ref-bank field off a raw-address Deref
    /// (`BufferView::backing` `&self.backing`).
    pub(in crate::front::mir) fn place_borrow_takes_address(
        &self,
        place: &Place,
        dest_ty: &TyRef,
    ) -> BorrowAddress {
        if owner_root_guard::tyref_is_guard(&place.ty, self.llbc)
            || owner_root_guard::tyref_is_option_of_guard(&place.ty, self.llbc)
            || frame_anchor::tyref_is_anchor(&place.ty, self.llbc)
            || frame_anchor::tyref_is_option_of_anchor(&place.ty, self.llbc)
            || rbigint_gc_root::tyref_is_root(&place.ty, self.llbc)
            || rbigint_gc_root::tyref_is_option_of_root(&place.ty, self.llbc)
            || frame_box::erased_tyref_lowering(&place.ty, self.llbc).is_some()
            || tyref_is_error_carrier(&place.ty, self.llbc)
        {
            return BorrowAddress::None;
        }
        // A raw-owned exception attr is the pointer word the instance holds,
        // not the field's address.
        if self.place_is_raw_owned_exception_field(place) {
            return BorrowAddress::None;
        }
        if self.tyref_is_fieldless_enum(&place.ty) {
            return BorrowAddress::None;
        }
        let raw_enum_field = ty_is_raw_address(
            dest_ty,
            self.llbc,
            self.gc_struct_ids,
            &self.raw_alloc_flavor_structs,
        ) && self.place_owner_reached_through_raw_address_deref(place);
        if raw_enum_field {
            return BorrowAddress::RawEnumField;
        }
        if !Self::place_ref_is_address_of(place) {
            return BorrowAddress::None;
        }
        // `UnsafeCell<T>` and a transparent wrapper whose payload is
        // `UnsafeCell` (`Cell<T>`). Included `Cell<T>` peels to the inner
        // word for value paint, the same way `CodeFlags` does; a field
        // borrow is still the cell address so `Cell::get` rewrites to
        // that field's getfield.
        if tyref_is_unsafecell(&place.ty, self.llbc)
            || tyref_transparent_instantiated_inner_ty(&place.ty, self.llbc)
                .is_some_and(|inner| tyref_is_unsafecell(&inner, self.llbc))
        {
            return BorrowAddress::Field;
        }
        if tyref_transparent_inner_value_type(
            &place.ty,
            self.llbc,
            self.tombstoned_leaves,
            self.gc_struct_ids,
            &self.raw_alloc_flavor_structs,
            self.struct_fields,
        )
        .is_none()
        {
            return BorrowAddress::Field;
        }
        BorrowAddress::None
    }

    /// Walk Field / Downcast projections to the Deref that reaches the
    /// field's owner. `true` when that owner's type is a raw address
    /// (`&BufferView`, `*mut Signature`). A by-value local or a Deref of
    /// a GC / Ref-bank owner is `false`.
    pub(in crate::front::mir) fn place_owner_reached_through_raw_address_deref(
        &self,
        place: &Place,
    ) -> bool {
        match &place.kind {
            PlaceKind::Projection(inner, elem) => {
                if matches!(elem, ProjectionElem::Atom(s) if s == "Deref") {
                    return ty_is_raw_address(
                        &inner.ty,
                        self.llbc,
                        self.gc_struct_ids,
                        &self.raw_alloc_flavor_structs,
                    );
                }
                self.place_owner_reached_through_raw_address_deref(inner)
            }
            _ => false,
        }
    }

    /// Resolve a `Ref` / `RawPtr` place. `hlstr` /
    /// `cast_base_ptr_to_instance` (`annlowlevel.py` `HLStrEntry` /
    /// `CastBasePtrToInstanceEntry`) convert a `SomePtr.getattr` VALUE
    /// (`lltype.py`). A shared / Fake / `&raw const` borrow is that
    /// value read even when [`BorrowAddress`] is Field. An exclusive /
    /// raw-mut address-taking borrow is `direct_fieldptr`
    /// (`rbuiltin.py` `rtype_direct_fieldptr`) and keeps the FieldRead
    /// so [`Self::mark_place_address_of`] stamps `taken_by_address`.
    /// Decision is [`BorrowAddress`] plus exclusive vs shared, and the
    /// harvested row lltype (`rstr.STRPTR` / `rclass.OBJECTPTR`).
    fn resolve_borrowed_place(
        &mut self,
        mir_bb: usize,
        place: Place,
        address: BorrowAddress,
        exclusive: bool,
        copy_inlined_struct: bool,
    ) -> Result<Variable, LowerError> {
        let convert_harvested_mix_level = matches!(address, BorrowAddress::None) || !exclusive;
        let before = self.graph.block(self.emit_bb(mir_bb)).operations.len();
        let place_ty = clone_tyref(&place.ty);
        let v = self.resolve_place_as(
            mir_bb,
            place,
            false,
            convert_harvested_mix_level,
            copy_inlined_struct,
        )?;
        self.mark_place_address_of(mir_bb, address, before, &v, &place_ty);
        Ok(v)
    }

    /// Record that the `Variable` just resolved for a place is the
    /// **address** of a field, not its value.
    ///
    /// The `Ref` / `RawPtr` arms alias the reference to its referent, so
    /// `&raw mut (*p).f` leaves an ordinary `FieldRead` behind.  A
    /// virtualizable field read is not kept as a value — the codewriter
    /// records the array in `vable_array_vars` and drops the op — so the
    /// address's consumer would be handed an undefined operand.  Flagging
    /// the descriptor lets the codewriter decline the virtualizable path
    /// for exactly this projection.
    ///
    /// Only the **outermost** projection is marked: it is the one whose
    /// result is the Variable the address stands for.  An inner step of
    /// `&(*p).a.b` is a genuine value read of `a` and keeps its lowering,
    /// so a nested read of a virtualizable field is not collaterally
    /// suppressed.
    ///
    /// Both guards are load-bearing, because a local's Variable *is* the
    /// Variable of whatever op produced it:
    ///
    /// - `BorrowAddress::None` — `&mut x` on a bare local resolves to that
    ///   local's Variable with nothing emitted.  Matching on the last op's
    ///   result alone would then mark the op that produced `x`, which may
    ///   be an unrelated earlier field read.  Autoref makes this the
    ///   common case, not a corner: `self.method()` on `&mut self` is a
    ///   `Rvalue::Ref` over a local at every call site.
    /// - `before` — a projection that emits nothing (a bare `Deref`, or a
    ///   field the front resolves without a read) leaves the preceding op
    ///   as `last`, with the same false-marking risk.
    ///
    /// A false mark here is not inert: on a virtualizable field it would
    /// silently disable the protocol for a genuine access, which is the
    /// failure the `Option` default on `base_is_deref` exists to prevent.
    pub(in crate::front::mir) fn mark_place_address_of(
        &mut self,
        mir_bb: usize,
        address: BorrowAddress,
        before: usize,
        v: &Variable,
        place_ty: &TyRef,
    ) {
        if matches!(address, BorrowAddress::None) {
            return;
        }
        let bb_id = self.emit_bb(mir_bb);
        if self.graph.block(bb_id).operations.len() <= before {
            return;
        }
        let mark_array = match self.graph.block(bb_id).operations.last() {
            Some(op) if op.result.as_ref() == Some(v) => match &op.kind {
                OpKind::ArrayRead { .. } => tyref_is_container_type(place_ty, self.llbc),
                _ => false,
            },
            _ => false,
        };
        let block = self.graph.block_mut(bb_id);
        let Some(op) = block.operations.last_mut() else {
            return;
        };
        if op.result.as_ref() != Some(v) {
            return;
        }
        match &mut op.kind {
            OpKind::FieldRead { field, ty, .. } => {
                field.taken_by_address = true;
                // Annotator copies `FieldRead.ty` (`legacy_annotator` FieldRead
                // arm). A value read of a tagged enum intern's `Ref`; the
                // borrow's result `&Enum` is `Int`. Stamping the address
                // kind here joins that borrow with a recursive `&Enum` Call
                // dest. `owner_declared_gc = Some(false)` is the same raw
                // owner `container_owner_declared_gc` records for an
                // int-bank field off a raw-address Deref, so
                // `jtransform.rewrite_op_getfield` emits `int_add`.
                if matches!(address, BorrowAddress::RawEnumField) {
                    field.owner_declared_gc = Some(false);
                    *ty = ValueType::Int;
                }
            }
            OpKind::ArrayRead {
                taken_by_address, ..
            } if mark_array => {
                *taken_by_address = true;
            }
            // Item pointer: `(*entry).key` is `getinteriorfield`
            // (`InteriorPtrRepr.rtype_getattr`), not `getfield` of the
            // `{ptr, index}` word. `rtype_direct_fieldptr` is defined for
            // `PtrRepr`; the address-taking borrow still stamps
            // `taken_by_address` on this read.
            OpKind::InteriorFieldRead { field, item_ty, .. } => {
                field.taken_by_address = true;
                if matches!(address, BorrowAddress::RawEnumField) {
                    field.owner_declared_gc = Some(false);
                    *item_ty = ValueType::Int;
                }
            }
            _ => {}
        }
    }

    /// Resolve the inner place of a Field/Index projection as a later
    /// projection base (`field_read_result_is_later_base` for FieldRead).
    /// Decrements even when the inner resolve fails.
    pub(in crate::front::mir) fn resolve_projection_base(
        &mut self,
        mir_bb: usize,
        inner: Place,
    ) -> Result<Variable, LowerError> {
        self.projection_base_depth = self.projection_base_depth.saturating_add(1);
        let result = self.resolve_place_as(mir_bb, inner, false, true, false);
        self.projection_base_depth = self.projection_base_depth.saturating_sub(1);
        result
    }

    /// Charon `ProjectionElem::Offset`: `ptr.offset(n)` is `&raw (*ptr).offset(bytes)`
    /// with `bytes` already `n * size_of::<T>()` (`offset_projection`).
    /// The old `BinOp::Offset` result was that address; emit unscaled
    /// `direct_ptradd` (Char item, byte shift) of the pointer plus `bytes`.
    pub(in crate::front::mir) fn resolve_offset_place(
        &mut self,
        mir_bb: usize,
        inner: Place,
        offset: &serde_json::Value,
    ) -> Result<Variable, LowerError> {
        let bytes_v = offset.get("bytes").ok_or_else(|| {
            LowerError::Schema(format!(
                "bb{mir_bb}: Offset projection missing bytes: {offset}"
            ))
        })?;
        let bytes_op: Operand = serde_json::from_value(bytes_v.clone())
            .map_err(|e| LowerError::Schema(format!("bb{mir_bb}: Offset bytes decode: {e}")))?;
        let bytes = self.resolve_operand(mir_bb, bytes_op)?;
        let ptr = match inner.kind {
            PlaceKind::Projection(ptr_place, ProjectionElem::Atom(ref s)) if s == "Deref" => {
                self.resolve_place(mir_bb, *ptr_place)?
            }
            _ => self.resolve_place(mir_bb, inner)?,
        };
        let bb_id = self.emit_bb(mir_bb);
        let entry_ty = ptr.concretetype();
        let result =
            push_direct_ptradd(&mut self.graph, bb_id, ptr, bytes, &item_lltype_for_size(1));
        Ok(restore_offset_pointer_type(
            &mut self.graph,
            bb_id,
            entry_ty,
            result,
        ))
    }

    /// Interior pointer to `items[i]` of a host rust-heap `String` array.
    ///
    /// `n` is an unscaled item count (`ann_direct_ptradd`). Recast the
    /// address into the Ref bank: `UnaryOp str` of an Int operand is
    /// `IntegerRepr.rtype_str` (`ll_int2dec`), not `Repr.rtype_str` of
    /// the `{ptr, cap, len}` header.
    pub(in crate::front::mir) fn emit_rust_heap_string_interior_ptr(
        &mut self,
        bb_id: BlockId,
        data: Variable,
        index: Variable,
        place_ty: &TyRef,
    ) -> Variable {
        let item = item_lltype_for_size(3 * crate::layout::target_word_size() as i64);
        let addr = push_direct_ptradd(&mut self.graph, bb_id, data, index, &item);
        let root = tyref_class_root_with(place_ty, self.llbc, self.tombstoned_leaves)
            .filter(|root| is_rust_heap_string_root(root))
            .unwrap_or_else(|| "String".to_string());
        let res = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::GcRef);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(res.clone()),
            kind: OpKind::Call {
                target: CallTarget::function_path([
                    "rpython",
                    "rtyper",
                    "lltypesystem",
                    "lltype",
                    "cast_int_to_ptr",
                ]),
                args: crate::model::call_args(vec![addr]),
                result_ty: ValueType::Ref(Some(root)),
            },
        });
        res
    }

    pub(in crate::front::mir) fn resolve_place(
        &mut self,
        mir_bb: usize,
        place: Place,
    ) -> Result<Variable, LowerError> {
        self.resolve_place_as(mir_bb, place, false, true, true)
    }

    /// [`Self::resolve_place`].  A projection whose value is a pair slice
    /// is two words, so it resolves only for `pair_field`, the pointer-word
    /// read [`Self::pair_field_parts`] builds on. `convert_harvested_mix_level`
    /// is a VALUE dest of a harvested `STRPTR` / `OBJECTPTR` field
    /// (`annlowlevel.py` `hlstr` / `cast_base_ptr_to_instance`); an
    /// exclusive / raw-mut address-taking borrow passes false so the
    /// FieldRead stays the last op [`Self::mark_place_address_of`] stamps.
    ///
    /// `copy_inlined_struct` asks for the leaf copy of an inlined struct
    /// field. The copy runs only when the container is a `GcArray` ITEM
    /// ([`Self::place_is_gcarray_item_inlined_struct`]): `heaptracker.py`
    /// `all_interiorfielddescrs` refuses `array(struct(struct))`. A value
    /// use passes it. A shared borrow passes it only when that field's
    /// interior word was not bound (`InteriorPtrRepr.rtype_getattr`).
    /// An exclusive borrow and `Rvalue::RawPtr` pass `false`: `&mut` /
    /// `&raw` stay the address (`PtrRepr.rtype_getattr` `getsubstruct`,
    /// [`Self::lower_inline_substruct_address`]). Copying an exclusive
    /// borrow would drop a write through the referent.
    pub(in crate::front::mir) fn resolve_place_as(
        &mut self,
        mir_bb: usize,
        place: Place,
        pair_field: bool,
        convert_harvested_mix_level: bool,
        copy_inlined_struct: bool,
    ) -> Result<Variable, LowerError> {
        let place_ty = clone_tyref(&place.ty);
        // Decided once, before `place` is moved. The copy arm below and
        // a shared `Rvalue::Ref` both use
        // [`Self::place_is_gcarray_item_inlined_struct`].
        let copy_item_struct =
            copy_inlined_struct && self.place_is_gcarray_item_inlined_struct(&place);
        // A pair slice's `PtrMetadata` is its length word. A window's is
        // the same length word (`FatLen`). A fat `&dyn Trait` pair's is
        // the vtable word (`FatMeta`).
        if let PlaceKind::Projection(inner, ProjectionElem::Atom(atom)) = &place.kind
            && atom == "PtrMetadata"
            && (self.pair_slice_kind(&inner.ty).is_some()
                || tyref_is_u8_window(&inner.ty, self.llbc)
                || tyref_is_mut_u8_slice(&inner.ty, self.llbc)
                || tyref_is_fat_dyn(&inner.ty, self.llbc))
            && let Some((_, len)) = self.pair_place_parts(mir_bb, inner)?
        {
            return Ok(len);
        }
        if !pair_field
            && matches!(place.kind, PlaceKind::Projection(..))
            && tyref_pair_field_kind(&place_ty, self.llbc).is_some()
        {
            return Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: pair slice projection read as one value"
            )));
        }
        // `(usize, &mut T)` inside `Enumerate::next`'s `Some`. One
        // `__pos_0` read is the index; field 1 is the item address.
        // A direct `Option<&mut T>` field stays on `pair_iter_item`.
        if let Some(var) = self.try_resolve_repeat_enumerate_tuple_field(mir_bb, &place)? {
            return Ok(var);
        }
        // The `Some` payload of a pair-slice iterator's `next` is the item at
        // the index the range iterator yielded. The option local holds that
        // iterator's items and the `next` result.
        if let PlaceKind::Projection(inner, ProjectionElem::Tagged(v)) = &place.kind
            && v.get("Field").is_some()
            && let PlaceKind::Local(opt) = inner.kind
            && self
                .slice_next_iter
                .get(opt as usize)
                .and_then(|iter| *iter)
                .is_some()
        {
            return self.pair_iter_item(mir_bb, &place, opt as usize, &place_ty);
        }
        // The `Some` payload of a pair-slice `get` is the item at the address
        // the `Option` holds.
        if let PlaceKind::Projection(inner, ProjectionElem::Tagged(v)) = &place.kind
            && v.get("Field").is_some()
            && let PlaceKind::Local(opt) = inner.kind
            && matches!(
                self.local_var
                    .get(opt as usize)
                    .and_then(|slot| slot.as_ref()),
                Some(LocalValue::ItemAddr(_))
            )
            && let Some((kind, by_ref)) = self.option_pair_item(opt as usize)
        {
            let addr = self.item_addr_var(mir_bb, opt as usize)?;
            let item_ty = if by_ref {
                tyref_ref_pointee_value_type(
                    &place_ty,
                    self.llbc,
                    self.tombstoned_leaves,
                    self.gc_struct_ids,
                    &self.raw_alloc_flavor_structs,
                    self.struct_fields,
                )
                .ok_or_else(|| {
                    LowerError::Unsupported(format!(
                        "bb{mir_bb}: slice item reference payload is not a reference"
                    ))
                })?
            } else {
                self.value_type_of(&place_ty)
            };
            let item_ty = self.with_item_class_root(item_ty, &place_ty);
            let zero = self.emit_const_uint(mir_bb, 0);
            let helper_ty = Self::pair_helper_item_ty(kind);
            let item = self.emit_path_call(
                mir_bb,
                majit_ir::rvec::slice_helper_path(majit_ir::rvec::SliceOp::GetItem, kind),
                vec![addr, zero],
                helper_ty.clone(),
            );
            let item_tyref = if by_ref {
                ref_pointee_ty(&place_ty, self.llbc).unwrap_or_else(|| clone_tyref(&place_ty))
            } else {
                clone_tyref(&place_ty)
            };
            if let Some(one_word) = tyref_one_word_copy_struct_item(&item_tyref, self.llbc) {
                return self.wrap_one_word_struct_item(mir_bb, item, &one_word, &item_tyref);
            }
            return Ok(self.retype_word(mir_bb, item, &helper_ty, &item_ty));
        }
        // `(*f)[i]` over a pair slice an aggregate field holds reads through
        // the field's item pointer.
        if let PlaceKind::Projection(inner, ProjectionElem::Tagged(v)) = &place.kind
            && let Some(index_payload) = v.get("Index")
            && let PlaceKind::Projection(slice, ProjectionElem::Atom(atom)) = &inner.kind
            && atom == "Deref"
            && !matches!(slice.kind, PlaceKind::Local(_))
            && let Some(kind) = self.pair_slice_kind(&slice.ty)
            && let Some((ptr, len)) = self.pair_place_parts(mir_bb, slice)?
        {
            let offset = self.index_offset_var(mir_bb, index_payload)?;
            let index = if index_payload
                .get("from_end")
                .and_then(serde_json::Value::as_bool)
                == Some(true)
            {
                self.emit_index_from_end(mir_bb, len, offset)
            } else {
                offset
            };
            let item_ty = self.with_item_class_root(self.value_type_of(&place_ty), &place_ty);
            let helper_ty = Self::pair_helper_item_ty(kind);
            let item = self.emit_path_call(
                mir_bb,
                majit_ir::rvec::slice_helper_path(majit_ir::rvec::SliceOp::GetItem, kind),
                vec![ptr, index],
                helper_ty.clone(),
            );
            if let Some(one_word) = pair_slice_one_word_copy_struct_item(&slice.ty, self.llbc) {
                let item_tyref = pair_slice_item_tyref(&slice.ty, self.llbc)
                    .unwrap_or_else(|| clone_tyref(&place_ty));
                return self.wrap_one_word_struct_item(mir_bb, item, &one_word, &item_tyref);
            }
            return Ok(self.retype_word(mir_bb, item, &helper_ty, &item_ty));
        }
        // `(*s)[i]` over a pair slice, or `a[i]` over a raw-buffer array,
        // reads through the item pointer.
        if let PlaceKind::Projection(inner, ProjectionElem::Tagged(v)) = &place.kind
            && let Some(index_payload) = v.get("Index")
            && let Some(seq) = self.item_seq_of_place(inner)
        {
            let item_ty = self.with_item_class_root(self.value_type_of(&place_ty), &place_ty);
            return self.pair_getitem(mir_bb, seq, &index_payload.clone(), &item_ty);
        }
        match place.kind {
            // A pair slice is two words; only the pair-aware paths read it.
            PlaceKind::Local(i)
                if matches!(
                    self.local_var
                        .get(i as usize)
                        .and_then(|slot| slot.as_ref()),
                    Some(LocalValue::Pair(_, _, _, _))
                ) =>
            {
                // A window's one-word consumer sees the `CCHARP` data
                // word; the length stays in the shadow (`link_word`).
                // A fat `&dyn Trait` pair's one-word consumer sees the
                // data word the same way. `Result<&[T], E>` local 0 is
                // the same shape. Word-sized pair slices still refuse a
                // one-word read.
                let local = i as usize;
                if self
                    .body
                    .locals
                    .locals
                    .get(local)
                    .is_some_and(|loc| tyref_is_mut_u8_slice(&loc.ty, self.llbc))
                {
                    self.one_word_of_mut_u8_pair(mir_bb, local)
                } else if self.body.locals.locals.get(local).is_some_and(|loc| {
                    tyref_is_u8_window(&loc.ty, self.llbc)
                        || tyref_is_fat_dyn(&loc.ty, self.llbc)
                        || self.result_pair_slice_kind(&loc.ty).is_some()
                }) {
                    Ok(self.local_var[local]
                        .as_ref()
                        .expect("pair local is bound")
                        .link_word())
                } else {
                    self.local_var[local]
                        .as_ref()
                        .unwrap()
                        .one()
                        .map_err(|err| match err {
                            LowerError::Unsupported(msg) => {
                                LowerError::Unsupported(format!("bb{mir_bb}: {msg}"))
                            }
                            other => other,
                        })
                }
            }
            // A reference-item `Option<&T>` is one word: the item itself,
            // since a reference aliases its referent, or the null pointer
            // for `None`. Passing that Option as a value is
            // `ll_slice_load_or_r` of the item address. `Try::branch` /
            // a copy of a non-niche option still reads the address word.
            PlaceKind::Local(i)
                if matches!(
                    self.local_var
                        .get(i as usize)
                        .and_then(|slot| slot.as_ref()),
                    Some(LocalValue::ItemAddr(_))
                ) && self
                    .option_pair_item(i as usize)
                    .is_some_and(|(kind, _)| kind == majit_ir::rvec::VecItemKind::Ref)
                    && self.tyref_is_niche_option_ptr(&place_ty) =>
            {
                let addr = self.item_addr_var(mir_bb, i as usize)?;
                let value_ty = self.with_item_class_root(self.value_type_of(&place_ty), &place_ty);
                let helper_ty = Self::pair_helper_item_ty(majit_ir::rvec::VecItemKind::Ref);
                let null = self.push_niche_null_ptr(mir_bb, &place_ty, Some(i as usize))?;
                let null = self.retype_word(mir_bb, null, &value_ty, &helper_ty);
                let item = self.emit_path_call(
                    mir_bb,
                    majit_ir::rvec::slice_helper_path(
                        majit_ir::rvec::SliceOp::LoadOr,
                        majit_ir::rvec::VecItemKind::Ref,
                    ),
                    vec![addr, null],
                    helper_ty.clone(),
                );
                Ok(self.retype_word(mir_bb, item, &helper_ty, &value_ty))
            }
            PlaceKind::Local(i)
                if matches!(
                    self.local_var
                        .get(i as usize)
                        .and_then(|slot| slot.as_ref()),
                    Some(LocalValue::ItemAddr(_))
                ) && self.option_pair_item(i as usize).is_some() =>
            {
                // Niche `Option<&T>`: the Option is the item address, 0
                // for `None`. `Try::branch` / a copy reads that word.
                self.item_addr_var(mir_bb, i as usize)
            }
            PlaceKind::Local(i)
                if matches!(
                    self.local_var
                        .get(i as usize)
                        .and_then(|slot| slot.as_ref()),
                    Some(LocalValue::ItemAddr(_))
                ) =>
            {
                let kind = self
                    .option_pair_item(i as usize)
                    .and_then(|(kind, by_ref)| {
                        (by_ref || self.tyref_is_niche_option_ptr(&place_ty)).then_some(kind)
                    })
                    .or_else(|| {
                        self.tyref_is_niche_option_ptr(&place_ty)
                            .then_some(majit_ir::rvec::VecItemKind::Ref)
                    });
                let Some(kind) = kind else {
                    return Err(LowerError::Unsupported(format!(
                        "bb{mir_bb}: slice item reference local {i} read as one value"
                    )));
                };
                let addr = self.item_addr_var(mir_bb, i as usize)?;
                let value_ty = self.with_item_class_root(self.value_type_of(&place_ty), &place_ty);
                let helper_ty = Self::pair_helper_item_ty(kind);
                let null = self.push_niche_null_ptr(mir_bb, &place_ty, Some(i as usize))?;
                let null = self.retype_word(mir_bb, null, &value_ty, &helper_ty);
                let item = self.emit_path_call(
                    mir_bb,
                    majit_ir::rvec::slice_helper_path(majit_ir::rvec::SliceOp::LoadOr, kind),
                    vec![addr, null],
                    helper_ty.clone(),
                );
                Ok(self.retype_word(mir_bb, item, &helper_ty, &value_ty))
            }
            PlaceKind::Local(i)
                if self
                    .const_struct_fields
                    .get(i as usize)
                    .and_then(|slot| slot.as_ref())
                    .is_some() =>
            {
                Err(LowerError::Unsupported(format!(
                    "bb{mir_bb}: const struct local {i} read as one word"
                )))
            }
            PlaceKind::Local(i) if self.is_cell_local(i as usize) => {
                self.emit_cell_load(mir_bb, i as usize)
            }
            // Escape ABI until later commits inherit the interior through
            // calls / aggregates / residual `&mut Scalar`: getattr of the
            // live parent (`InteriorPtrRepr.rtype_getattr`). Copies skip
            // this path (`apply_field_interior_rvalue` binds the parent).
            // A remaining-pointer leftover (`&mut *mut T`) is parentptrtype
            // (`rptr.py` `InteriorPtrRepr.__init__`); the Variable is the
            // owner, not the field value.
            PlaceKind::Local(i)
                if self.is_field_interior_local(i as usize)
                    && self
                        .mir_local_ty(i as usize)
                        .is_some_and(|ty| tyref_remaining_mut_pointer_slot(&ty, self.llbc)) =>
            {
                self.defined_local(mir_bb, i as usize)
            }
            PlaceKind::Local(i) if self.is_field_interior_local(i as usize) => self
                .field_interior_value_at_use(mir_bb, i as usize)?
                .ok_or_else(|| {
                    LowerError::Unsupported(format!(
                        "bb{mir_bb}: field-interior local {i} lost its owner"
                    ))
                }),
            PlaceKind::Local(i) if self.is_scalar_address_local(i as usize) => self
                .scalar_address_escape_value(mir_bb, i as usize)?
                .ok_or_else(|| {
                    LowerError::Unsupported(format!(
                        "bb{mir_bb}: scalar-address local {i} lost its pointee"
                    ))
                }),
            PlaceKind::Local(i) => self
                .local_var
                .get(i as usize)
                .and_then(|slot| slot.as_ref())
                .ok_or_else(|| {
                    LowerError::Unsupported(format!(
                        "bb{mir_bb}: read of MIR local {i} before any Assign — \
                         uninitialised local, not yet supported"
                    ))
                })?
                .one(),
            PlaceKind::Projection(inner, elem) => {
                if let Some(var) =
                    self.folded_const_struct_field(mir_bb, &inner, &elem, &place_ty)?
                {
                    return Ok(var);
                }
                // `IntegerRepr` has no field (`rint.py`). The projection
                // is the word; a `Ref` of it aliases storage
                // (`PtrRepr.rtype_setattr`).
                if self.integer_newtype_field_projection(&inner, &elem) {
                    return self.resolve_integer_newtype_payload(mir_bb, *inner, &place_ty);
                }
                // Adt-container `Field` projections emit a typed
                // `OpKind::FieldRead` carrying the field name and
                // `owner_root` so downstream consumers (codewriter
                // inlining + annotator GetAttr dispatch on
                // cross-procedural callers) get a resolvable
                // field/owner_root shape.
                //
                // Tuple-container `Field` projections split three ways.
                // A local bound by a positional `Rvalue::Aggregate`
                // (`positional_aggregate_locals`) carries a synthetic
                // ctor base with a `__pos_<N>` `FieldWrite` chain, so
                // its `.N` reads emit a symmetric `FieldRead __pos_<N>`.
                // A genuine Ref tuple (`__pos_<N>` block below) likewise
                // emits a typed `FieldRead`.  The `straight_line_add` /
                // AddChecked `(value, bool)` shape is the exception: it
                // lowers to a scalar `BinOp` (not an Aggregate), so its
                // `.0` collapses to the base Variable while the paired
                // `.1` Assert is dropped in `lower_statement` (a live
                // `.1` read fails loud — the overflow bit is unmodeled).
                //
                // Atom projections (`Deref` and others) still
                // collapse. `Deref` of a reference is a no-op: the
                // referent is already the value, and any other Atom
                // variant has no typed analogue today. A cell
                // parameter is the exception: `*p` reads the cell's
                // `value` field. `Deref` of a raw pointer to a
                // primitive is `raw_load` (below), not that alias.
                if let ProjectionElem::Tagged(v) = &elem
                    && let Some(field_payload) = v.as_object().and_then(|m| m.get("Field"))
                    && let PlaceKind::Local(local) = &inner.kind
                    && let Some((variant, field)) = indexed_field_parts(field_payload)
                    && self
                        .fused_copy_struct_get_payload_kind(*local as usize, variant, field)
                        .is_some()
                {
                    let bb_id = self.emit_bb(mir_bb);
                    return Ok(self.emit_unit(bb_id));
                }
                if let ProjectionElem::Tagged(v) = &elem
                    && let Some(field_payload) = v.as_object().and_then(|m| m.get("Field"))
                    && let Some((owner_root, field_name, field_ty, owner_id, host_index)) =
                        self.resolve_adt_field(&inner.ty, field_payload)?
                {
                    // Decl field / Charon Field `place.ty` stay the binder
                    // TypeVar (`Result<T,E>::Ok.0`). Substitute from the
                    // container's `Adt.generics.types` so a `*mut u8`
                    // payload is `rffi.py` `CCHARP`, not `Ref(None)`.
                    let field_ty = tyref_subst_bound_typevar(&field_ty, &inner.ty, self.llbc);
                    let place_ty = tyref_subst_bound_typevar(&place_ty, &inner.ty, self.llbc);
                    // `IntegerRepr` has no field (`rint.py`). Field 0 of
                    // `&H` / `&mut H` is the hasher word (`hasher_is_integer_repr`),
                    // including `(*self).0` of `finish(&self)`.
                    if let Some(word) = self.borrowed_integer_newtype_place_word(&inner)
                        && let Some(decl) = self.borrowed_integer_newtype_decl(&inner)
                        && integer_newtype_payload_index(decl, self.llbc).is_some_and(|payload| {
                            indexed_field_parts(field_payload).is_some_and(|(variant, index)| {
                                variant.is_none() && index == payload
                            })
                        })
                    {
                        return Ok(word);
                    }
                    // Whether this read projects an enum variant's payload,
                    // read off the container before a base resolve consumes
                    // a clone of `inner`.
                    let container_is_enum = tyref_is_enum_free(&inner.ty, self.llbc);
                    // A closure env is identified from the type decl's
                    // `src: Closure` origin, not from the `closure` name
                    // leaf.
                    let owner_is_closure_env = tyref_is_closure_env(&inner.ty, self.llbc);
                    // `(*entry).key` copied out of the `GcArray` ITEM. The
                    // value is the leaves (`heaptracker.py`
                    // `all_interiorfielddescrs` refuses
                    // `array(struct(struct))`), not one `getfield` of
                    // `key`. [`Self::place_is_gcarray_item_inlined_struct`]
                    // is that decision. A shared borrow passes
                    // `copy_inlined_struct` only when the interior word
                    // was not bound (`InteriorPtrRepr.rtype_getattr`). A
                    // further `.hash` does not take this arm: its field
                    // is the leaf. A `ptr::add` interior alias bound the
                    // dest to the unindexed pointer
                    // (`alias_dest_to_arg0_inherit`); the leaves are
                    // `getinteriorfield` of `(array, index)`
                    // (`rptr.py` `InteriorPtrRepr.rtype_getitem`). A base
                    // that is already that interior word resolves it.
                    // This wins over [`Self::try_emit_interior_field_read`]:
                    // one `getinteriorfield` of a multi-field struct is
                    // `array(struct(struct))`.
                    if copy_item_struct
                        && let Some(nested) = tyref_by_value_struct_decl(
                            &place_ty,
                            self.llbc,
                            self.tombstoned_leaves,
                            self.gc_struct_ids,
                            &self.raw_alloc_flavor_structs,
                            self.struct_fields,
                        )
                    {
                        let base =
                            if let Some(item) = self.interior_alias_item_ptr(mir_bb, &inner)? {
                                item
                            } else {
                                self.resolve_place(mir_bb, clone_place(&inner))?
                            };
                        let container_field =
                            FieldDescriptor::new(field_name.clone(), Some(owner_root.clone()))
                                .with_owner_id(owner_id)
                                .with_owner_declared_gc(container_declared_gc(
                                    &inner.ty,
                                    self.llbc,
                                    self.gc_struct_ids,
                                    self.immutable_fields,
                                    &self.raw_alloc_flavor_structs,
                                ))
                                .with_base_is_deref(true)
                                .with_host_index(host_index);
                        let container_ty = clone_tyref(&inner.ty);
                        let instantiated = clone_tyref(&place_ty);
                        // `base` contributes its `Field` offsets. This
                        // projection peels `field_name` after that word.
                        let mut container_path =
                            interior_field_offset_names(&base).unwrap_or_default();
                        container_path.push(field_name.clone());
                        return Ok(self.emit_inlined_struct_value_read(
                            mir_bb,
                            &base,
                            nested,
                            &instantiated,
                            &container_ty,
                            field_payload,
                            &container_field,
                            &container_path,
                        )?);
                    }
                    // InteriorPtr getattr is getinteriorfield
                    // (`InteriorPtrRepr.rtype_getattr`) before the
                    // transparent / Void folds below. Those folds alias a
                    // wrapper word or drop a ZST; they must not swallow
                    // `(*entries[i]).key` of a GcArray struct element.
                    // Pointer-word casts live in
                    // [`Self::try_emit_interior_field_read`]: harvested
                    // OBJECTPTR first, then a `GCREF` / missed OBJECTPTR
                    // word. One cast.
                    if let Some(res) = self.try_emit_interior_field_read(
                        mir_bb,
                        &inner,
                        &owner_root,
                        &field_name,
                        &owner_id,
                        &field_ty,
                        &place_ty,
                        container_is_enum,
                        owner_is_closure_env,
                        convert_harvested_mix_level,
                    )? {
                        return Ok(res);
                    }
                    // Scalar `(*item).field` of a `GcArray` item pointer
                    // that was not a same-function `ptr::add` alias.
                    // `rptr.py` `InteriorPtrRepr.rtype_getattr` emits
                    // `getinteriorfield`. A by-value struct field is the
                    // leaf copy above (`all_interiorfielddescrs` refuses
                    // `array(struct(struct))`).
                    if tyref_by_value_struct_decl(
                        &place_ty,
                        self.llbc,
                        self.tombstoned_leaves,
                        self.gc_struct_ids,
                        &self.raw_alloc_flavor_structs,
                        self.struct_fields,
                    )
                    .is_none()
                    {
                        if let Some((path, words)) =
                            self.container_alias_access(mir_bb, &inner, &field_name)?
                        {
                            let name = path.join(".");
                            return Ok(self.emit_unpacked_item_field_read(
                                mir_bb,
                                &words,
                                &owner_root,
                                &name,
                                owner_id,
                                host_index,
                                &field_ty,
                                &place_ty,
                                &inner.ty,
                                container_is_enum,
                                owner_is_closure_env,
                                convert_harvested_mix_level,
                            ));
                        }
                        if let Some(words) = self.item_interior_words(mir_bb, &inner)? {
                            return Ok(self.emit_unpacked_item_field_read(
                                mir_bb,
                                &words,
                                &owner_root,
                                &field_name,
                                owner_id,
                                host_index,
                                &field_ty,
                                &place_ty,
                                &inner.ty,
                                container_is_enum,
                                owner_is_closure_env,
                                convert_harvested_mix_level,
                            ));
                        }
                    }
                    // `Option<&mut T>` of a GC handle is already the MutRef
                    // cell (`gc_mut_ref_input_stamp`). Some.`__pos_0` / `_0`
                    // is that word; peeling it as a transparent handle
                    // field would recast the cell to `T` and
                    // `inherit_gc_mut_ref_provenance` would still mark the
                    // dest a cell (`expand_pop_roots`).
                    if matches!(field_name.as_str(), "__pos_0" | "_0" | "0") {
                        let niche = self.tyref_is_niche_option_ptr(&inner.ty);
                        let cell = tyref_option_gc_mut_ref_cell_root(
                            &inner.ty,
                            self.llbc,
                            self.tombstoned_leaves,
                            self.gc_struct_ids,
                            &self.raw_alloc_flavor_structs,
                            self.struct_fields,
                        );
                        if niche && cell.is_some() {
                            return self.resolve_place(mir_bb, *inner);
                        }
                    }
                    // Projecting the sized field of a `repr(transparent)`
                    // wrapper is the identity on its low-level value, including
                    // through a borrow: the borrow carries no representation of
                    // its own, the same way [`Self::tyref_is_borrowed_fieldless_enum`]
                    // treats a fieldless enum. A zero-sized marker in the same
                    // struct still has no bytes. Emitting a FieldRead would
                    // try to dereference that word as an aggregate base.
                    //
                    // A one-word std handle that is not `repr(transparent)`
                    // (a pointer plus ZST markers) is the same declared
                    // layout: the unique sized field *is* the word
                    // (`lltype.Ptr` of a one-field struct). [`deref_cast_root`]
                    // refuses to reinterpret that word as `T` — it addresses
                    // the refcount header — so this projection is the header
                    // pointer, not a `getfield` of a classdef-less instance.
                    if let Some((_, name)) = tyref_transparent_nonzst_field(&inner.ty, self.llbc)
                        .or_else(|| {
                            tyref_one_word_handle_payload_field(
                                &inner.ty,
                                self.llbc,
                                self.tombstoned_leaves,
                            )
                        })
                    {
                        if field_name == name {
                            let wrapper_ty = clone_tyref(&inner.ty);
                            let base = self.resolve_place(mir_bb, *inner)?;
                            // `GcRef.0` of an erased guard is the stored
                            // reference (`owner_root_guard.rs`), same as the
                            // opaque-wrapper arm below.
                            if let Some(word) = self.guard_root_word(&base) {
                                return Ok(word);
                            }
                            // The carrier word stays one pointer. Projecting
                            // its inner `PyObjectRef` has to name that class,
                            // or the handle and the object merge.
                            return Ok(self.cast_off_error_carrier(mir_bb, &wrapper_ty, base));
                        }
                        return Ok(self.emit_unit(self.emit_bb(mir_bb)));
                    }
                    // `ptr` and `owner_root` are the PyFrame instance
                    // (`createframe`'s `W_Root`). Applying FrameBox field
                    // offsets to that object would read `locals_cells_stack_w`.
                    if frame_box::erased_tyref_lowering(&inner.ty, self.llbc).is_some()
                        && frame_box::field_is_frame_gcref(&field_name)
                    {
                        let wrapper_ty = clone_tyref(&inner.ty);
                        let base = self.resolve_place(mir_bb, *inner)?;
                        // `frame_ptr` is `get().0 as *mut PyFrame`. The
                        // handle is the instance; a later `cast_int_to_ptr`
                        // of this word would take the integer bank.
                        self.guard_word_vars.insert(base.clone());
                        return Ok(self.cast_off_error_carrier(mir_bb, &wrapper_ty, base));
                    }
                    // An opaque dependency view has no field list, but the
                    // linked scalar bank still types the wrapper as its inner
                    // word. Charon spells the positional field `_0`
                    // (`is_positional`); the front names it `__pos_0`. A
                    // registry-linked scalar whose layout omitted
                    // `repr(transparent)` names its one word `.bits` / `.0`.
                    // A by-value integer newtype (`VersionTag(u64)`) is
                    // the same word (`history.getkind`). A borrow of that
                    // newtype is the word too (`IntegerRepr` has no field):
                    // `(*self).0` aliases the Int receiver.
                    // `GcRef.0` is that word (`owner_root_guard.rs`).
                    if is_transparent_scalar_payload_field_name(&field_name)
                        && tyref_transparent_inner_value_type(
                            &inner.ty,
                            self.llbc,
                            self.tombstoned_leaves,
                            self.gc_struct_ids,
                            &self.raw_alloc_flavor_structs,
                            self.struct_fields,
                        )
                        .is_some()
                    {
                        let load_from_address = match &inner.kind {
                            PlaceKind::Projection(pre, ProjectionElem::Atom(atom))
                                if atom == "Deref" =>
                            {
                                // A borrow of a one-integer tuple struct is
                                // the word (`tyref_to_value_type` /
                                // `IntegerRepr` has no field). `(*self).0`
                                // aliases that Int receiver. A raw pointer
                                // to the same ADT still loads.
                                tyref_transparent_inner_value_type(
                                    &pre.ty,
                                    self.llbc,
                                    self.tombstoned_leaves,
                                    self.gc_struct_ids,
                                    &self.raw_alloc_flavor_structs,
                                    self.struct_fields,
                                )
                                .is_none()
                                    && !tyref_is_borrowed_integer_newtype(&pre.ty, self.llbc)
                            }
                            _ => false,
                        };
                        if !load_from_address {
                            let wrapper_ty = clone_tyref(&inner.ty);
                            let base = self.resolve_place(mir_bb, *inner)?;
                            // `GcRef.0` of an erased guard is the stored
                            // reference, not the usize field
                            // (`owner_root_guard.rs`).
                            if let Some(word) = self.guard_root_word(&base) {
                                return Ok(word);
                            }
                            return Ok(self.cast_off_error_carrier(mir_bb, &wrapper_ty, base));
                        }
                    }
                    // A one-word niche `Option` is represented by its payload
                    // pointer, so the
                    // `Some` payload IS the base pointer — reading `Some.__pos_0`
                    // is the identity on it, not a field off a two-word
                    // aggregate (there is none, and its `__pos_0` attr has no
                    // rtype clsfield).  Alias the base value with no field read,
                    // mirroring the fieldless-enum discriminant collapse and the
                    // `Discriminant` niche fold above.
                    //
                    // A GC-instance payload still needs the ordinary
                    // `__cast_instance_intrinsic` so `f(t)` / a closure
                    // `call_once` Args tuple sees `SomeInstance(T)` rather
                    // than a classdef-less word (`rclass.py`
                    // `InstanceRepr._setup_repr`). An int-bank raw-address
                    // niche (`Option<&OwnedFd>`, `Option<fn>`,
                    // `Option<&CStruct>`) keeps the Address / SomePtr
                    // word for Discriminant / `is_` / `null_raw`
                    // (`rnone.py` `rtype_is_None`). The Some payload of a
                    // storage-raw enum pointer is that same word retyped as
                    // `Ptr(T)` (`lltype.py` `cast_int_to_ptr` /
                    // `ann_cast_int_to_ptr`); a fn-ptr niche and a
                    // storage-raw struct overlay stay identity.
                    // Promoting the Address to Instance is the
                    // `Ptr ∪ Instance` union `project_struct_rows` refuses.
                    // Inverse of `option_rust_vec_store_operand`. `rlist.py`
                    // `AbstractBaseListRepr.convert_const` of None is
                    // `null_const` (`lltypesystem/rlist.py`
                    // `BaseListRepr.null_const` / `nullptr(self.LIST)`).
                    // `annotator/model.py` `SomeList` is that nullable list
                    // pointer. A one-word-item `Option<Vec<T>>` overlay is
                    // the header address as Signed; `Some.__pos_0` recasts
                    // it to the `SomeRustVec` header so `VecOp::Items` can
                    // read `items`.
                    if field_name == "__pos_0"
                        && let Some(proj) =
                            tyref_option_of_rust_vec_projection(&inner.ty, self.llbc)
                    {
                        let base = self.resolve_place(mir_bb, *inner)?;
                        let ptr_ty = rust_vec_header_lltype(proj.kind, Some(&proj.annotation_item));
                        let bb_id = self.emit_bb(mir_bb);
                        let ptr =
                            emit_dest_typed_cast_int_to_ptr(&mut self.graph, bb_id, base, ptr_ty);
                        let root = format!("Vec<{}>", proj.annotation_item);
                        return Ok(self.cast_ref_word(mir_bb, ptr, &root));
                    }
                    if field_name == majit_charon_reader::ullbc::positional_field_name(0)
                        && self.tyref_is_niche_option_ptr(&inner.ty)
                    {
                        let option_ty = clone_tyref(&inner.ty);
                        let base = self.resolve_place(mir_bb, *inner)?;
                        // Storage-raw ADT pointer first (`lltype.py`
                        // `cast_int_to_ptr`): a Struct overlay is already
                        // `Ptr(Struct Raw)` (`tyref_niche_option_payload_paint`),
                        // so identity wins over the `cast_instance`
                        // class-root arm. Enum keeps the Address → Ptr 2-cast.
                        if let Some(ptr_ty) = self.payload_storage_raw_ptr_lltype(&option_ty) {
                            if self.payload_storage_raw_pointee_is_struct(&option_ty) {
                                return Ok(base);
                            }
                            let bb_id = self.emit_bb(mir_bb);
                            return Ok(emit_dest_typed_cast_int_to_ptr(
                                &mut self.graph,
                                bb_id,
                                base,
                                ptr_ty,
                            ));
                        }
                        if self.option_niche_is_int_bank(&option_ty) {
                            return Ok(base);
                        }
                        // `Option<&mut T>` of a GC handle is already the
                        // MutRef cell (`gc_mut_ref_input_stamp`). Recasting
                        // `__pos_0` to `T` would make the Some dest the
                        // payload while inherit still marks it a cell.
                        if tyref_option_gc_mut_ref_cell_root(
                            &option_ty,
                            self.llbc,
                            self.tombstoned_leaves,
                            self.gc_struct_ids,
                            &self.raw_alloc_flavor_structs,
                            self.struct_fields,
                        )
                        .is_some()
                        {
                            return Ok(base);
                        }
                        if let Some(root) = self.option_niche_payload_class_root(&option_ty) {
                            return Ok(self.cast_ref_word(mir_bb, base, &root));
                        }
                        return Ok(base);
                    }
                    // A niche u8-window `Option` (`Option<&[u8]>` / Charon
                    // `Option<[u8]>`) is the window itself: `None` is a null
                    // data word, `Some(w)` is `w` (`rnone.py` / `rclass.py`:
                    // a nullable value's non-None payload is the same word).
                    // `Some.__pos_0` is therefore the Option's data word, not
                    // a tagged-instance field. The `Discriminant` arm uses
                    // the same `tyref_is_u8_window` gate. The Option is a
                    // `{data, len}` pair, so the one-word projection is
                    // `data` via `pair_place_parts`, not `LocalValue::one`.
                    if field_name == "__pos_0" && tyref_is_u8_window(&inner.ty, self.llbc) {
                        if let Some((data, _)) = self.pair_place_parts(mir_bb, inner.as_ref())? {
                            return Ok(data);
                        }
                        return self.resolve_place(mir_bb, *inner);
                    }
                    // The payload of `Option<fieldless-enum>` is likewise the
                    // niche scalar itself.  A `Some.__pos_0` projection must
                    // therefore alias the Option value instead of treating
                    // that byte as an aggregate pointer and dereferencing it.
                    if field_name == majit_charon_reader::ullbc::positional_field_name(0)
                        && tyref_option_fieldless_niche(&inner.ty, self.llbc).is_some()
                    {
                        return self.resolve_place(mir_bb, *inner);
                    }
                    // `Option<NonZero*>` is that same integer word. `Some.0`
                    // is the word, not a field of an aggregate.
                    if field_name == majit_charon_reader::ullbc::positional_field_name(0)
                        && tyref_option_nonzero_scalar(&inner.ty, self.llbc)
                    {
                        return self.resolve_place(mir_bb, *inner);
                    }
                    // A zero-sized field has no runtime representation.
                    // `rclass.py InstanceRepr.getfield` emits `getfield`
                    // with `resulttype=r` where `r.lowleveltype is Void`
                    // for a void attribute, and `jtransform.py
                    // rewrite_op_getfield` drops a getfield whose result
                    // is Void. The read is a Void value for every base.
                    // Give the projected value the `Void` kind rather than
                    // materialising it in a value bank.  `getkind(lltype.Void)`
                    // is `'void'`, and both `call.py NON_VOID_ARGS` and
                    // `jtransform.py add_in_correct_list` drop a void argument, so the value
                    // takes neither a calldescr `arg_classes` slot nor an
                    // argument-bank entry.  That is what the callee's machine
                    // ABI expects: a zero-sized parameter occupies no argument
                    // register, so declaring a slot for it would shift every
                    // later argument by one register at the residual-call
                    // boundary.  A bank-classified value would take that slot —
                    // `Ref` is what an opaque zero-sized ADT falls back to.
                    // rmodel.py::pairtype(Repr, VoidRepr).convert_from_to
                    // returns an actual Constant(None, lltype.Void). Spell
                    // that constant with the legacy graph's ConstNone define
                    // so the adapter can preserve its identity through phi
                    // simplification; a fresh undefined Void variable loses
                    // the constant representative on outgoing links.
                    // A named empty class field is still an instance
                    // (`tyref_keeps_empty_class_instance`); the read is
                    // `InstanceRepr.getfield`, not Void.
                    if (tyref_is_void_zst(&place_ty, self.llbc)
                        && !tyref_keeps_empty_class_instance(
                            &place_ty,
                            self.llbc,
                            self.tombstoned_leaves,
                        ))
                        || (tyref_is_void_zst(&inner.ty, self.llbc)
                            && !tyref_keeps_empty_class_instance(
                                &inner.ty,
                                self.llbc,
                                self.tombstoned_leaves,
                            ))
                        || self.tyref_is_fieldless_enum(&inner.ty)
                        || self.tyref_is_borrowed_fieldless_enum(&inner.ty)
                    {
                        return Ok(self.emit_unit(self.emit_bb(mir_bb)));
                    }
                    if let Some((owner, flat_name, owner_id)) =
                        self.flatten_list_storage_field(&inner, &elem)?
                    {
                        let list_place = peel_nested_storage_place(clone_place(&inner));
                        let base = self.resolve_place(mir_bb, list_place)?;
                        let bb_id = self.emit_bb(mir_bb);
                        let ty = self.value_type_of(&place_ty);
                        let res = self
                            .graph
                            .alloc_value_var_with_type(concretetype_for_field(&ty));
                        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                            result: Some(res.clone()),
                            kind: OpKind::FieldRead {
                                base,
                                field: FieldDescriptor::new(flat_name, Some(owner))
                                    .with_owner_id(owner_id)
                                    .with_base_is_deref(true),
                                ty,
                                pure: false,
                            },
                        });
                        return Ok(res);
                    }
                    let inner_place = clone_place(&inner);
                    // A further projection is `getfield` of this leaf
                    // (`PtrRepr.rtype_getattr`), not a by-value copy of
                    // the container field and not the address of that
                    // field. A `GcArray` ITEM is `(array, index)`
                    // (`rptr.py` `InteriorPtrRepr.rtype_getattr`).
                    // `getarraysubstruct` plus `direct_ptradd` is
                    // `jtransform.py` `rewrite_op_direct_ptradd`, raw-only;
                    // the interior address is not a Ref. Copying the
                    // container (`emit_inlined_struct_value_read`) would
                    // rebuild it, and
                    // `scalar_replace_named_struct_aggregates` would
                    // forward this leaf onto that fresh value.
                    let base = self.resolve_projection_base(mir_bb, *inner)?;
                    return self.emit_resolved_adt_field_read(
                        mir_bb,
                        base,
                        &inner_place,
                        field_payload,
                        &place_ty,
                        convert_harvested_mix_level,
                    );
                }
                // `xs[i]` element read — the symmetric counterpart of
                // the `ArrayWrite` Index arm in
                // `emit_projection_write`.  Collapsing to the base
                // (the previous behaviour for every non-Field Tagged
                // projection) aliased the element to the sequence
                // itself, so a method call on the element resolved
                // against the list annotation.
                if let ProjectionElem::Tagged(v) = &elem
                    && let Some(index_payload) = v.as_object().and_then(|m| m.get("Index"))
                {
                    if index_payload
                        .get("from_end")
                        .and_then(serde_json::Value::as_bool)
                        == Some(true)
                    {
                        return Err(LowerError::Unsupported(format!(
                            "bb{mir_bb}: suffix index read from an array with no length"
                        )));
                    }
                    let mut idx_var = self.index_offset_var(mir_bb, index_payload)?;
                    let copied_bytes = self.graph.name.ends_with("::copied_byte_vec");
                    let string_byte_view = copied_bytes
                        || self.place_const_byte_str_alias(inner.as_ref()).is_some()
                        || self
                            .string_byte_view_locals
                            .iter()
                            .any(|&local| place_references_local(&inner, local));
                    let list_view = self.place_is_list_view(inner.as_ref());
                    let window_index = !string_byte_view
                        && !list_view
                        && self.place_is_window_index_base(inner.as_ref());
                    let string_array_view = self
                        .string_array_view_locals
                        .iter()
                        .any(|(local, _)| place_references_local(&inner, *local));
                    let (value_local, index_spelling) = index_identity_inputs(&inner, self.llbc);
                    let (mut array_type_id, mut nolength) =
                        fixed_array_index_identity(value_local, &index_spelling);
                    if string_array_view {
                        array_type_id = Some(STRING_GCREF_GCARRAY_TYPE_ID.to_string());
                        nolength = crate::front::typestr::nolength_from_array_type_id(
                            array_type_id.as_deref(),
                        );
                    }
                    if window_index {
                        let data = if let Some((ptr, _)) =
                            self.pair_place_parts(mir_bb, inner.as_ref())?
                        {
                            ptr
                        } else {
                            let base = self.resolve_place(mir_bb, *inner)?;
                            let bb_id = self.emit_bb(mir_bb);
                            self.fat_component(bb_id, &base, crate::model::VecFieldPart::FatData)
                                .unwrap_or(base)
                        };
                        let loaded = self.emit_window_raw_load(mir_bb, data, idx_var);
                        return Ok(loaded);
                    }
                    let base = self.resolve_projection_base(mir_bb, *inner)?;
                    let bb_id = self.emit_bb(mir_bb);
                    let container_item = tyref_is_container_type(&place_ty, self.llbc);
                    let res = self.graph.alloc_value_var_with_type(if container_item {
                        crate::model::ConcreteType::Signed
                    } else {
                        crate::model::ConcreteType::Unknown
                    });
                    let element_is_pointer_word = self.var_tracks_pointer_word_array(&base);
                    if element_is_pointer_word {
                        self.pointer_word_vars.insert(res.clone());
                    }
                    // `Box<[T]>`'s data word has no length header. `[u8]` is
                    // the length-prefixed byte block, so only this base is
                    // remapped onto `Vec<T>`. Every item type uses that
                    // raw-items identity.
                    let fat_owner = if string_byte_view || list_view {
                        None
                    } else {
                        Some(
                            self.fat_box_origin_of(&base)
                                .unwrap_or_else(|| base.clone()),
                        )
                    };
                    let fat_data = fat_owner.as_ref().and_then(|owner| {
                        self.fat_component(bb_id, owner, crate::model::VecFieldPart::FatData)
                    });
                    let fat_len = fat_data.as_ref().and_then(|_| {
                        self.fat_component(
                            bb_id,
                            fat_owner.as_ref().expect("fat_data implies fat_owner"),
                            crate::model::VecFieldPart::FatLen,
                        )
                    });
                    let is_fat_items = fat_data.is_some();
                    let base = if let Some(data) = fat_data {
                        if !string_array_view {
                            let remapped = crate::front::typestr::fat_box_array_id(&index_spelling)
                                .or_else(|| {
                                    array_type_id
                                        .as_deref()
                                        .and_then(crate::front::typestr::fat_box_array_id)
                                });
                            if let Some(id) = remapped {
                                array_type_id = Some(id);
                                nolength = crate::front::typestr::nolength_from_array_type_id(
                                    array_type_id.as_deref(),
                                );
                            }
                        }
                        data
                    } else {
                        base
                    };
                    // An object-pointer index is `ll_getitem_fast` on a list
                    // of `PyObject`. That slice arrives as a classdef-less
                    // instance, and `getitem_SomeInstance` rewrites the
                    // index to `getattr("__getitem__")`. `[PyObject]` is
                    // the spelling `project_struct_field_type` projects to
                    // `SomeList` (`rtyper_makerepr`). The ARRAY identity
                    // already names that list; every graph with this type
                    // takes the same path.
                    let base = if !string_byte_view
                        && array_type_id.as_deref() == Some(OBJECT_REF_GCARRAY_TYPE_ID)
                    {
                        self.narrow_value_to_instance_root(
                            bb_id,
                            crate::model::LinkArg::Value(base),
                            "[PyObject]",
                        )
                        .as_variable()
                        .expect("an object-pointer slice base stays a Variable")
                        .clone()
                    } else {
                        base
                    };
                    let (mut base, string_byte_view) = if string_byte_view {
                        match self.take_string_repr_gcref(&base) {
                            Some(recovered) => (recovered, true),
                            None => (base, false),
                        }
                    } else {
                        (base, false)
                    };
                    if is_fat_items && !string_byte_view {
                        let Some(len) = fat_len else {
                            return Err(LowerError::Unsupported(format!(
                                "bb{mir_bb}: fat-box Index resolved FatData via \
                                 fat_component (retarget_fat_operand of a marked \
                                 fat_box_var) but the sibling FatLen part is not \
                                 in reach"
                            )));
                        };
                        if fat_item_is_one_word_gc_ref(
                            &place_ty,
                            self.llbc,
                            self.gc_struct_ids,
                            self.immutable_fields,
                            &self.raw_alloc_flavor_structs,
                        ) {
                            return Err(LowerError::Unsupported(format!(
                                "bb{mir_bb}: raw items region of one-word GC \
                                 pointer {}; RPython has no \
                                 getarrayitem_raw_r",
                                tyref_to_ast_string(&place_ty, self.llbc)
                            )));
                        }
                        let (ptr, index) = self.guard_item_index(mir_bb, len, base, idx_var)?;
                        base = ptr;
                        idx_var = index;
                    }
                    let bb_id = self.emit_bb(mir_bb);
                    // Host `Box<[String]>` / `&[String]` items are three-word
                    // `{ptr, cap, len}` headers. `ArrayRead` loads one word
                    // (`get_type_flag("String")` is FLAG_POINTER), which is
                    // the UTF-8 data pointer. `rptr.py` InteriorPtrRepr of
                    // an array of structs is `direct_ptradd` by
                    // `sizeof(item)`; `Repr.rtype_str` then copies that
                    // header so a residual `&str` trampoline
                    // (`codepoints_in_utf8`) rebuilds via `rstr_payload`.
                    if !string_byte_view
                        && !string_array_view
                        && !list_view
                        && tyref_is_rust_heap_string(&place_ty, self.llbc)
                    {
                        return Ok(self
                            .emit_rust_heap_string_interior_ptr(bb_id, base, idx_var, &place_ty));
                    }
                    let kind = if string_byte_view {
                        OpKind::Call {
                            target: CallTarget::FunctionPath {
                                segments: vec!["__string_byte_getitem".to_string()],
                                resolved_path: None,
                                fun_decl_id: None,
                                generic_rust_args: Vec::new(),
                                specialization: crate::parse::GraphSpecialization::Regular,
                                is_closure_body: false,
                            },
                            args: crate::model::call_args(vec![base, idx_var]),
                            result_ty: if copied_bytes {
                                ValueType::Unsigned
                            } else {
                                ValueType::Int
                            },
                        }
                    } else {
                        // ContainerType `rtype_getitem` is `getarraysubstruct`
                        // at any projection depth, including a top-level
                        // `names[idx]` of `Vec<String>` / `Box<[String]>`.
                        let taken_by_address = container_item;
                        OpKind::ArrayRead {
                            base,
                            index: idx_var,
                            item_ty: if string_array_view {
                                ValueType::Str
                            } else if element_is_pointer_word {
                                ValueType::Ref(None)
                            } else {
                                self.value_type_of(&place_ty)
                            },
                            gckind: crate::front::typestr::gckind_from_array_type_id(
                                array_type_id.as_deref(),
                            ),
                            array: None,
                            array_type_id,
                            nolength,
                            pure: false,
                            taken_by_address,
                        }
                    };
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(res.clone()),
                        kind,
                    });
                    if string_array_view {
                        return Ok(self
                            .narrow_value_to_instance_root(
                                bb_id,
                                crate::model::LinkArg::Value(res),
                                "str",
                            )
                            .as_variable()
                            .expect("a string-list getitem recast stays a Variable")
                            .clone());
                    }
                    return Ok(res);
                }
                // Positional aggregate `.N` read: the base local was
                // bound by a non-Adt `Rvalue::Aggregate`, so emit the
                // `FieldRead __pos_<N>` that pairs with the
                // construction-side `FieldWrite __pos_<N>` instead of
                // aliasing the base.
                if let ProjectionElem::Tagged(v) = &elem
                    && let PlaceKind::Local(i) = inner.kind
                    && let Some(owner_root) =
                        self.positional_aggregate_locals.get(&(i as usize)).cloned()
                    && let Some(field_payload) = v.as_object().and_then(|m| m.get("Field"))
                    && let Some(idx) = self.positional_field_index(field_payload)
                {
                    let base = self.local_var[i as usize]
                        .as_ref()
                        .ok_or_else(|| {
                            LowerError::Unsupported(format!(
                                "bb{mir_bb}: read of MIR local {i} before any Assign — \
                             uninitialised local, not yet supported"
                            ))
                        })?
                        .one()?;
                    let bb_id = self.emit_bb(mir_bb);
                    // Element type, not `Ref(None)`: `place_ty` is the
                    // post-projection type, the same source the genuine-Ref
                    // tuple read below uses.  A `(FieldlessEnum, bool)`
                    // scrutinee is built as a positional aggregate and its
                    // `.0` read back to feed the `match` switch, so a blanket
                    // `Ref` here types that switch value as a pointer and
                    // `flatten.py assert kind == 'int'` rejects the graph.
                    // An unresolved projected type (a closure's `tupled_args`
                    // typed as the trait's `Args` parameter) falls back to
                    // the tuple's own element generics.
                    let ty = self.tuple_item_value_type_for_place(&inner, idx, &place_ty);
                    let res = self
                        .graph
                        .alloc_value_var_with_type(concretetype_for_field(&ty));
                    let elem_ty = tyref_tuple_element(&inner.ty, idx, self.llbc);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(res.clone()),
                        kind: OpKind::FieldRead {
                            base,
                            field: FieldDescriptor::new(format!("__pos_{idx}"), Some(owner_root))
                                .with_inline_vec(
                                    elem_ty
                                        .as_ref()
                                        .is_some_and(|ty| field_ty_is_inline_vec(ty, self.llbc))
                                        || field_ty_is_inline_vec(&place_ty, self.llbc),
                                ),
                            ty,
                            pure: false,
                        },
                    });
                    stamp_raw_u8_ccharp(&res, &place_ty, self.llbc);
                    stamp_fn_ptr(
                        &res,
                        &place_ty,
                        self.llbc,
                        self.static_addrs.error_carrier,
                        self.struct_fields,
                    );
                    return Ok(res);
                }
                // A `Field` projection whose base is a genuine Ref tuple
                // (`inner`'s post-projection type is a non-unit
                // `(A, B, ...)`) extracts element N: emit a typed
                // `FieldRead __pos_<N>` carrying the element type, the
                // same shape the positional-aggregate read above
                // produces.  This covers tuples the lowering does not
                // build inline — function-return tuples, enum-variant
                // payloads read through an `Option`/`Result` downcast —
                // whose base is an opaque Ref rather than a
                // transparent-ctor aggregate, so the base flows through
                // `inner` as a Ref while element N may be an `Int`.
                // Without it, `tuple.1` aliases the whole tuple (Ref) and
                // a later merge with an `Int`-typed sibling value trips
                // the assembler's kind cross-check.
                //
                // The `*Checked (value, bool)` local is field-dependent.
                // It lowered to a scalar `BinOp` (`binop_result_locals`):
                // field `.0` is that scalar, so it collapses to the base
                // Variable below.  Field `.1` is the Rust overflow bit,
                // which the JIT IR does not model — the paired overflow
                // `Assert` is dropped in `lower_statement`, and ovfcheck
                // is carried by separate `int_*_ovf` + guard ops, never a
                // boolean tuple field.  A live read of `.1` therefore has
                // no lowering: fail loud rather than silently alias the
                // overflow bool to the arithmetic value.
                if let ProjectionElem::Tagged(v) = &elem
                    && let Some(field_payload) = v.as_object().and_then(|m| m.get("Field"))
                    && let Some(idx) = self.positional_field_index(field_payload)
                {
                    if self.place_is_binop_scalar(&inner) {
                        if idx != 0 {
                            return Err(LowerError::Unsupported(format!(
                                "bb{mir_bb}: live read of field .{idx} of a \
                                 checked-binop `(value, bool)` local — the \
                                 overflow bit is not modeled (ovfcheck uses \
                                 separate guard ops, not a tuple field)"
                            )));
                        }
                        // idx == 0: fall through to the base-collapse below.
                    } else if !self.tuple_suffix_for_place(&inner).is_empty() {
                        // Same spelling the construction-side FieldWrite
                        // chain records for builtin tuple aggregates
                        // (`aggregate_ctor_name` id atom + the per-shape
                        // `<…>` suffix rendered from this tuple's element
                        // types), so read and write attrs key under one
                        // owner. An unresolved suffix is the bare `Tuple`
                        // lattice, not a class named `Tuple`.
                        let owner = format!("Tuple{}", self.tuple_suffix_for_place(&inner));
                        let ty = self.tuple_item_value_type_for_place(&inner, idx, &place_ty);
                        // The element type as the tuple type spells it.  A
                        // closure's `call_once` body reads its `tupled_args`
                        // through a place whose projected type Charon leaves
                        // as the trait's `Args` parameter, which projects to
                        // `Ref(None)`; the tuple's own generics still name the
                        // concrete element (`(char,)`).
                        let element_ty = tyref_tuple_element(&inner.ty, idx, self.llbc);
                        let inline_vec = element_ty
                            .as_ref()
                            .is_some_and(|ty| field_ty_is_inline_vec(ty, self.llbc))
                            || field_ty_is_inline_vec(&place_ty, self.llbc);
                        // A tuple reached through a pointer/reference deref
                        // (a residual call returning `&(A, B)`, a
                        // `*mut (A, B)` field) resolves its base to a
                        // classdef-less `SomeInstance`: pyre's pointer
                        // erasure drops the tuple shape, so the annotator
                        // Blocks the `__pos_<N>` read (dispatched as
                        // `getattr`) on a classdef-less instance.  Narrow the
                        // base to this tuple's `Tuple{suffix}` classdef first
                        // — identity when it already carries it — the same
                        // `__cast_instance_intrinsic` downcast the raw-ptr-deref
                        // Adt field arm applies (see `narrow_root` above).  A
                        // by-value tuple base is not deref-shaped and keeps
                        // its concrete classdef, so it is left untouched.
                        let base_is_deref = matches!(
                            &inner.kind,
                            PlaceKind::Projection(_, ProjectionElem::Atom(s)) if s == "Deref"
                        );
                        let base = self.resolve_projection_base(mir_bb, *inner)?;
                        let bb_id = self.emit_bb(mir_bb);
                        let base = if base_is_deref {
                            let narrowed = self
                                .graph
                                .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                                result: Some(narrowed.clone()),
                                kind: crate::model::cast_instance_call(owner.clone(), base),
                            });
                            narrowed
                        } else {
                            base
                        };
                        // The role-sensitive item type was computed before consuming inner.
                        let res = self
                            .graph
                            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                        let field_name = format!("__pos_{idx}");
                        let field_base = base.clone();
                        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                            result: Some(res.clone()),
                            kind: OpKind::FieldRead {
                                base,
                                field: FieldDescriptor::new(field_name.clone(), Some(owner))
                                    .with_inline_vec(inline_vec),
                                ty,
                                pure: false,
                            },
                        });
                        stamp_tuple_item_interior_from_write(
                            &self.graph,
                            &field_base,
                            &field_name,
                            &res,
                        );
                        stamp_raw_u8_ccharp(&res, &place_ty, self.llbc);
                        stamp_fn_ptr(
                            &res,
                            &place_ty,
                            self.llbc,
                            self.static_addrs.error_carrier,
                            self.struct_fields,
                        );
                        return Ok(res);
                    }
                }
                // `*(&[u8; N])` is the array's address: `from_le_bytes`
                // ArrayReads that pointer. A value copy of the array is
                // not a scalar load.
                if let ProjectionElem::Atom(name) = &elem
                    && name == "Deref"
                    && tyref_is_u8_array(&place_ty, self.llbc)
                    && tyref_ref_or_ptr_to_u8_array(&inner.ty, self.llbc)
                {
                    return self.resolve_place(mir_bb, *inner);
                }
                // `*_r` of a whole-local / cell alias reads the place
                // recorded when `_r` was bound, the same place a later
                // write updates. A field-only interior getattrs the dest's
                // parent (`InteriorPtrRepr.rtype_getattr`). A cell
                // parameter reads the cell's `value` field instead of
                // collapsing to the cell pointer.
                if let ProjectionElem::Atom(name) = &elem
                    && name == "Deref"
                    && let PlaceKind::Local(local) = &inner.kind
                {
                    let local = *local as usize;
                    if let Some(root) = self.gc_mut_ref_param_root(local) {
                        let base = self.defined_local(mir_bb, local)?;
                        return Ok(self.emit_gc_mut_ref_field_read(mir_bb, base, &root));
                    }
                    if matches!(
                        self.local_var.get(local).and_then(|slot| slot.as_ref()),
                        Some(LocalValue::ItemAddr(_))
                    ) && let Some((kind, item_ty)) = self.item_addr_slot_kind(local)
                    {
                        let addr = self.item_addr_var(mir_bb, local)?;
                        let index = self.emit_const_uint(mir_bb, 0);
                        let helper_ty = Self::pair_helper_item_ty(kind);
                        let item = self.emit_path_call(
                            mir_bb,
                            majit_ir::rvec::slice_helper_path(
                                majit_ir::rvec::SliceOp::GetItem,
                                kind,
                            ),
                            vec![addr, index],
                            helper_ty.clone(),
                        );
                        if let Some(one_word) =
                            tyref_one_word_copy_struct_item(&place_ty, self.llbc)
                        {
                            return self
                                .wrap_one_word_struct_item(mir_bb, item, &one_word, &place_ty);
                        }
                        return Ok(self.retype_word(mir_bb, item, &helper_ty, &item_ty));
                    }
                    // `let p = &mut *(*env).flag; let r = *p;`: `p` is the
                    // cell address (`place_is_cell_address_repr` follows
                    // an exclusive recorded borrow). `rewrite_op_raw_load`
                    // loads the pointee; the projection-cache arm below
                    // would return the address. A GC mut-ref cell is
                    // `getfield` of `value` above (`gc_mut_ref_param_root`).
                    // A `repr(transparent)` primitive wrapper is the inner
                    // word (`tyref_primitive_or_transparent_primitive_node`).
                    if !self.index_elem_alias.contains_key(&local)
                        && self.place_is_cell_address_repr(inner.as_ref())?
                        && let Some((item_ty, itemsize, is_item_signed)) =
                            function_local_primitive_cell_descr(
                                &place_ty,
                                self.llbc,
                                self.gc_struct_ids,
                            )
                    {
                        let base = self.resolve_place(mir_bb, *inner)?;
                        let bb = self.emit_bb(mir_bb);
                        return Ok(emit_raw_cell_load(
                            &mut self.graph,
                            bb,
                            base,
                            item_ty,
                            itemsize,
                            is_item_signed,
                        ));
                    }
                    // Field-only interior: getfield on the owner Variable in
                    // `p`, not `resolve_place` of the recorded owner local
                    // (`InteriorPtrRepr.rtype_getattr`).
                    if let Some(value) = self.field_interior_value_at_use(mir_bb, local)? {
                        return Ok(value);
                    }
                    if let Some(value) = self.scalar_address_value_at_use(mir_bb, local)? {
                        return Ok(value);
                    }
                    // `*r` of a shared `&K` bound to an interior word is the
                    // leaf copy (`heaptracker.py` `all_interiorfielddescrs`
                    // refuses `array(struct(struct))`). The borrow itself
                    // stays the word (`InteriorPtrRepr.rtype_getattr`).
                    // Exclusive `*b` is that word: `shared_ref_pointee`
                    // answers only for the shared shape.
                    if let Some(var) = self.bound_local_var(local)
                        && let Some(ty) = self.mir_local_ty(local)
                        && let Some(copied) =
                            self.materialize_shared_interior_borrow(mir_bb, &var, &ty)?
                    {
                        return Ok(copied);
                    }
                    // Field-only interiors getattr above
                    // (`InteriorPtrRepr.rtype_getattr`). A recorded Field
                    // place would recover the owner MIR local.
                    if !self.is_field_interior_local(local)
                        && let Some(recorded) = self.atomic_ref_place.get(&local).cloned()
                    {
                        // Const byte-string STR: `&s` aliases the Constant
                        // (`rstr.py` `ll_stritem_nonneg`). Peeling to the
                        // array local would read it after it is dead
                        // (`descr_repr` nibble index).
                        if !self
                            .const_byte_str_locals
                            .get(local)
                            .copied()
                            .unwrap_or(false)
                        {
                            let followed = self.concrete_borrow_place(recorded);
                            // A local is the slot `mem::replace` writes. A projection
                            // stays the borrowed value: re-resolving it would emit a
                            // fresh field or index read for every borrow.
                            if let PlaceKind::Local(_) = followed.kind {
                                return self.resolve_place(mir_bb, followed);
                            }
                            if let Some(cell) = self.deref_cell_param_local(&followed) {
                                let root = self.gc_mut_ref_param_root(cell).ok_or_else(|| {
                                    LowerError::Unsupported(format!(
                                        "bb{mir_bb}: GC reference cell {cell} has no root"
                                    ))
                                })?;
                                let base = self.defined_local(mir_bb, cell)?;
                                return Ok(self.emit_gc_mut_ref_field_read(mir_bb, base, &root));
                            }
                        }
                    }
                }
                // `*(p as *const i64)` and `*guard` where `guard: &bool`
                // came back from a call (`MutexGuard::deref`) read one
                // primitive at that address. `jtransform.py`
                // `rewrite_op_raw_load` emits `raw_load_<kind>` and
                // `history.py` `getkind` banks the loaded word as `int`
                // (signed), `int` (unsigned / bool) or `float`. Aliasing
                // `p` returns the pointer, which this front end banks as
                // `Ref`, so a function declared to return the word
                // disagrees with its CFG. A reference `Rvalue::Ref` already
                // aliased is that word, and loading through it would treat
                // the word as an address — those locals sit on
                // `atomic_ref_place` and are excluded. A call-returned
                // `&T` is a `LocalValue::ScalarAddress` binding whose kind
                // was decided at the Call dest: exposed interior is
                // `LoadThroughPtr`, a raw address is `RawLoad`. `&raw const
                // *p` of an address is not recorded as an alias.
                //
                // A `TypedItemsBlock` word is `GcArray(Signed|Float)`
                // `getarrayitem`, the same op [`Self::typed_items_elem_ptr_add`]
                // emits for `.add(idx)`. That arm binds the element on
                // `index_elem_alias`, so the following `*p` is the element
                // already read. A primitive deref is `rewrite_op_raw_load`;
                // `translate_op` carries that op as `raw_load` and `flowin`
                // binds `item_ty`. A deref with no `.add`
                // (`sizehint_state_value`) is that array at index 0.
                //
                // The object-ref twin: `*items_block_items_base(block)` is
                // `l.items[0]` (`rlist.py ll_getitem_fast`). A length-2
                // `tupleobject.py wraptuple` reads that slot then
                // `*base.add(1)`; without this ArrayRead the header alias
                // is the value itself and the second item never becomes a
                // Ref.
                let scalar_kind = match inner.kind {
                    PlaceKind::Local(local) => self
                        .local_var
                        .get(local as usize)
                        .and_then(Option::as_ref)
                        .and_then(LocalValue::scalar_address_kind),
                    _ => None,
                };
                let scalar_address = scalar_kind.is_some();
                let deref_local = match &inner.kind {
                    PlaceKind::Local(local) => Some(*local as usize),
                    _ => None,
                };
                if let ProjectionElem::Atom(name) = &elem
                    && name == "Deref"
                    && let Some(local) = deref_local
                    && !self.index_elem_alias.contains_key(&local)
                    && let Some((item_ty, array_type_id)) =
                        raw_ptr_typed_items_element(&inner.ty, self.llbc, self.struct_fields)
                    && base_traces_to_typed_items_block_accessor(self.body, local, self.llbc)
                {
                    let ptr = self.resolve_place(mir_bb, *inner)?;
                    let bb_id = self.emit_bb(mir_bb);
                    let base = self
                        .narrow_value_to_instance_root(bb_id, ptr.into(), &array_type_id)
                        .as_variable()
                        .expect("a materialized typed-items base stays a Variable")
                        .clone();
                    let index = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(index.clone()),
                        kind: OpKind::ConstInt(0),
                    });
                    let loaded = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(loaded.clone()),
                        kind: OpKind::ArrayRead {
                            base,
                            index,
                            item_ty,
                            array_type_id: Some(array_type_id.clone()),
                            array: None,
                            nolength: crate::front::typestr::nolength_from_array_type_id(Some(
                                array_type_id.as_str(),
                            )),
                            gckind: crate::front::typestr::gckind_from_array_type_id(Some(
                                array_type_id.as_str(),
                            )),
                            pure: false,
                            taken_by_address: false,
                        },
                    });
                    return Ok(loaded);
                }
                if let ProjectionElem::Atom(name) = &elem
                    && name == "Deref"
                    && let Some(local) = deref_local
                    && !self.index_elem_alias.contains_key(&local)
                    && is_object_ref_items_ptr(&inner.ty, self.llbc)
                    && base_traces_to_items_block_accessor(self.body, local, self.llbc)
                {
                    let ptr = self.resolve_place(mir_bb, *inner)?;
                    let bb_id = self.emit_bb(mir_bb);
                    // Twin of the typed-items Deref arm and of brick 3's
                    // `*base.add(idx)` Index: `*items_block_items_base(block)`
                    // is `l.items[0]`. Annotate the base as `[PyObject]`
                    // before the ArrayRead so `getitem` uses ListRepr.
                    let base = self
                        .narrow_value_to_instance_root(bb_id, ptr.into(), "[PyObject]")
                        .as_variable()
                        .expect("a materialized object-items base stays a Variable")
                        .clone();
                    let index = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(index.clone()),
                        kind: OpKind::ConstInt(0),
                    });
                    let loaded = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(loaded.clone()),
                        kind: OpKind::ArrayRead {
                            base,
                            index,
                            item_ty: ValueType::Ref(None),
                            array_type_id: Some(OBJECT_REF_GCARRAY_TYPE_ID.to_string()),
                            array: None,
                            nolength: false,
                            gckind: crate::model::ArrayGcKind::Gc,
                            pure: false,
                            taken_by_address: false,
                        },
                    });
                    return Ok(loaded);
                }
                if let ProjectionElem::Atom(name) = &elem
                    && name == "Deref"
                    && let Some(local) = deref_local
                    && let Some(loaded) = self.try_emit_raw_struct_array_getitem_zero(mir_bb, local)
                {
                    return Ok(loaded);
                }
                if let ProjectionElem::Atom(name) = &elem
                    && name == "PtrMetadata"
                {
                    // A fat pointer's metadata word (`ClassRepr.getclsfield`'s
                    // vtable pointer, or a slice's length). Dyn metadata is
                    // `FatMeta` (`two_word_fat_struct` item 1); a slice is
                    // `FatLen` (`ListRepr.rtype_len`). `tyref_is_fat_dyn`
                    // covers `Box<dyn T>` as well as one-level `&dyn T`.
                    let is_dyn = tyref_is_fat_dyn(&inner.ty, self.llbc);
                    if is_dyn {
                        let names_place = inner.as_ref().clone();
                        let base = self.resolve_place(mir_bb, *inner)?;
                        let bb_id = self.emit_bb(mir_bb);
                        if let Some(meta) =
                            self.fat_component(bb_id, &base, crate::model::VecFieldPart::FatMeta)
                        {
                            return Ok(meta);
                        }
                        if let Some((src_name, trait_name)) =
                            unregistered_dyn_unsize_names(self.body, self.llbc, &names_place)
                        {
                            return Err(LowerError::Unsupported(format!(
                                "bb{mir_bb}: PtrMetadata vtable of {src_name} as dyn {trait_name} is not registered"
                            )));
                        }
                        // Field copy of a dyn-fat slot is the metadata word
                        // itself (`ClassRepr.getclsfield`).
                        return Ok(base);
                    }
                    let slice_elem = tyref_slice_elem(&inner.ty, self.llbc);
                    let is_string_byte_view = self
                        .string_byte_view_locals
                        .iter()
                        .any(|&local| place_references_local(&inner, local));
                    let is_list_view = self
                        .list_view_locals
                        .iter()
                        .any(|&local| place_references_local(&inner, local));
                    let array_type_id = slice_elem.and_then(|elem| {
                        json_ty_is_objectptr(elem, self.llbc).then(|| {
                            slice_array_type_id("*mut PyObject")
                                .expect("object-pointer slice names the object gcarray")
                        })
                    });
                    let is_slice = slice_elem.is_some();
                    let base = self.resolve_place(mir_bb, *inner)?;
                    let bb_id = self.emit_bb(mir_bb);
                    if let Some(meta) =
                        self.fat_component(bb_id, &base, crate::model::VecFieldPart::FatLen)
                    {
                        return Ok(meta);
                    }
                    if is_slice {
                        return Ok(self.emit_slice_len(
                            bb_id,
                            &base,
                            is_string_byte_view,
                            is_list_view,
                            array_type_id,
                        ));
                    }
                    return Ok(base);
                }
                // A ScalarAddress dest already classified at the Call
                // (`dest_scalar_address_kind`). GC words and tuple/struct
                // fields of a Call result are not ScalarAddress and stay
                // on `call_result_through_ptr_word`.
                if let ProjectionElem::Atom(name) = &elem
                    && name == "Deref"
                    && !scalar_address
                    && let Some(raw) = self.call_result_through_ptr_word(&inner, &place_ty)
                {
                    let base = self.resolve_place(mir_bb, *inner)?;
                    let bb_id = self.emit_bb(mir_bb);
                    let loaded_ct = match crate::model::load_through_ptr_item_ty(raw.as_ref()) {
                        ValueType::Int | ValueType::Unsigned => crate::model::ConcreteType::Signed,
                        ValueType::Ref(_) => crate::model::ConcreteType::GcRef,
                        _ => crate::model::ConcreteType::Unknown,
                    };
                    let loaded = self.graph.alloc_value_var_with_type(loaded_ct);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(loaded.clone()),
                        kind: OpKind::LoadThroughPtr { ptr: base, raw },
                    });
                    return Ok(loaded);
                }
                if let ProjectionElem::Atom(name) = &elem
                    && name == "Deref"
                    && (tyref_is_raw_pointer(&inner.ty, self.llbc)
                        || tyref_cell_pointer_lltype(&inner.ty, self.llbc).is_some()
                        || scalar_address
                        || self
                            .closure_env_cell_address_field_pointee(&inner)?
                            .is_some())
                    && !matches!(inner.kind, PlaceKind::Local(local)
                        if self.atomic_ref_place.contains_key(&(local as usize))
                            || self.index_elem_alias.contains_key(&(local as usize))
                            || self
                                .const_byte_str_locals
                                .get(local as usize)
                                .copied()
                                .unwrap_or(false))
                    // Primitive or `repr(transparent)` primitive wrapper
                    // (`tyref_primitive_or_transparent_primitive_node`).
                    && let Some((item_ty, itemsize, is_item_signed)) =
                        function_local_primitive_cell_descr(&place_ty, self.llbc, self.gc_struct_ids)
                {
                    let base = if let Some(local) = deref_local.filter(|_| scalar_address) {
                        self.defined_local(mir_bb, local)?
                    } else {
                        self.resolve_place(mir_bb, *inner)?
                    };
                    let bb_id = self.emit_bb(mir_bb);
                    // Integer pointee (`u8` window byte, `CCHARP`) is `CHAR`.
                    // `Unknown` banks as `'r'` and `rewrite_op_raw_load`
                    // wraps the loaded word in `cast_int_to_ptr`.
                    let loaded_ct = if matches!(item_ty, ValueType::Int | ValueType::Unsigned) {
                        crate::model::ConcreteType::Signed
                    } else {
                        crate::model::ConcreteType::Unknown
                    };
                    let loaded = self.graph.alloc_value_var_with_type(loaded_ct);
                    if scalar_kind == Some(ScalarAddressKind::Interior) {
                        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                            result: Some(loaded.clone()),
                            kind: OpKind::LoadThroughPtr {
                                ptr: base,
                                raw: Some(RawWordDescr {
                                    item_ty,
                                    itemsize,
                                    is_item_signed,
                                }),
                            },
                        });
                        return Ok(loaded);
                    }
                    let offset = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(offset.clone()),
                        kind: OpKind::ConstInt(0),
                    });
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
                    return Ok(loaded);
                }
                if let ProjectionElem::Tagged(v) = &elem
                    && let Some(field_payload) = v.as_object().and_then(|m| m.get("Field"))
                    && tyref_transparent_inner_value_type(
                        &inner.ty,
                        self.llbc,
                        self.tombstoned_leaves,
                        self.gc_struct_ids,
                        &self.raw_alloc_flavor_structs,
                        self.struct_fields,
                    )
                    .is_some()
                    && indexed_field_parts(field_payload)
                        .is_some_and(|(variant, idx)| variant.is_none() && idx == 0)
                    && self.resolve_adt_field(&inner.ty, field_payload)?.is_none()
                {
                    // Opaque registered scalar: no field list, so the
                    // `resolve_adt_field` peel above does not run. The
                    // only projection is the payload word.
                    let wrapper_ty = clone_tyref(&inner.ty);
                    let base = self.resolve_place(mir_bb, *inner)?;
                    return Ok(self.cast_off_error_carrier(mir_bb, &wrapper_ty, base));
                }
                if let ProjectionElem::Tagged(v) = &elem
                    && let Some(field_payload) = v.as_object().and_then(|m| m.get("Field"))
                    && self
                        .opaque_scalar_field(&inner.ty, &place_ty, field_payload)?
                        .is_some()
                {
                    // `(*p).field` of an opaque dependency struct. The
                    // declaration has no field list, and the place type is
                    // the scalar, so the load is that layout word.
                    let inner_place = clone_place(&inner);
                    let base = self.resolve_place(mir_bb, *inner)?;
                    return self.emit_resolved_adt_field_read(
                        mir_bb,
                        base,
                        &inner_place,
                        field_payload,
                        &place_ty,
                        convert_harvested_mix_level,
                    );
                }
                if let ProjectionElem::Tagged(v) = &elem
                    && let Some(offset) = v.get("Offset")
                {
                    return self.resolve_offset_place(mir_bb, *inner, offset);
                }
                match elem {
                    ProjectionElem::Tagged(_) | ProjectionElem::Atom(_) => {
                        self.resolve_place(mir_bb, *inner)
                    }
                }
            }
            // `Global { id, .. }` — static/const item reference.
            // The production trace supplies host addresses for the
            // object-space singletons pyre reads from statics. Preserve
            // those as constants; a synthetic 0-arg call would invent a
            // callable that neither Rust nor RPython has.
            PlaceKind::Global { id, .. } => {
                // A `NamedConst` (Rust `const`, not `static`) has no
                // address — the value is inlined at every use site.
                // Charon still emits a `Global` read, so fold the
                // trivial literal initializer to a constant rather than
                // calling a non-existent accessor.  Statics keep the
                // address/`FunctionPath` path.
                if let Some(res) = self.emit_named_const_value(mir_bb, id, &place_ty) {
                    return Ok(res);
                }
                // `lltype.nullptr(T)` held in a const: the same value the inline
                // `null_mut()` spelling lowers to.
                if let Some(ptr_ty) = self.named_const_null_ptr_ty(id)
                    && self.raw_adt_ptr_null_spelling(&ptr_ty).is_some()
                    && let Some((_bb, res)) =
                        self.raw_adt_ptr_null_value(mir_bb, &ptr_ty, "core::ptr::null_mut")
                {
                    return Ok(res);
                }
                // rustc promotes `(a..=b)` to an `AnonConst` whose init is
                // `RangeInclusive::new(const, const)` plus a `&` return.
                // `promoted_init_from_body` requires a 1-BB assign+return,
                // so the 3-BB Call+Ref+Unwind shape is not spliced, and
                // the Global read would residualize a 0-arg Call on the
                // static's path (`…::is_primitive::promoted`). That path
                // is not a function: `symbolic_fnaddr_for_path` hashes it
                // to `SYMBOLIC_FNADDR_BASE` and the walker aborts.
                //
                // RPython constants are live host values at translation
                // time (`const_eval_init_body`); un-promote the range back
                // into the caller as the inline `new(lo, hi)`. PyPy's
                // `isinstance(ct, W_CTypePrimitive)` on a promoted ctype
                // is a constant-folded class check
                // (`ctypeprim.W_CTypePrimitive`); a helper with a graph is
                // `guess_call_kind` → `'regular'` (`call.py`) → `inline_call`.
                if let Some((lo, hi)) = promoted_int_range_inclusive_bounds(self.llbc, id)
                    && tyref_is_int_range_inclusive(&place_ty, self.llbc)
                {
                    return Ok(self.emit_promoted_int_range_inclusive(mir_bb, lo, hi, &place_ty));
                }
                // rustc promotes a `NamedConst` use to an `AnonConst` whose
                // initializer FunDecl copies the real global
                // (`PromotedConst`). Fold through that wrapper so the
                // NamedConst lanes below see `pypyjitdriver` rather than a
                // nullary residual of `eval_loop_jit::promoted#N`
                // (`getfunctionptr` / `handle_residual_call`).
                if let Some(inner) = self.anon_const_copied_global(id) {
                    return self.resolve_place(mir_bb, inner);
                }
                // rustc promotes a `&str` (or other by-value literal) to
                // an `AnonConst` whose initializer copies the constant
                // and returns a borrow (`promoted_const#N`). Fold to the
                // same op `build_rvalue` emits for that literal.
                if let Some(const_op) = self.anon_const_literal_op(id) {
                    let res = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    let bb_id = self.block_id[mir_bb];
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(res.clone()),
                        kind: const_op,
                    });
                    return Ok(res);
                }
                let segments = self.global_segments(mir_bb, id)?;
                // `pyre_object::pyobject::PY_NULL` is the Rust spelling of
                // the `None` stored in PyPy's `locals_cells_stack_w` slots
                // (`pyframe.py`: `[None] * size`, plus the pop/drop clears).
                // Preserve the high-level W_Root boundary: construct the
                // repr-adaptive nullable pointer, then narrow it to the
                // declared `PyObjectRef` pointee class.  Leaving the computed
                // const to `const_eval_global` produces a bare nullable
                // `SomeInstance(None)`; unioning that into the fixed object
                // array erases its `PyObject` external item repr, whereas
                // upstream's `SomeNone ∪ SomeInstance(W_Root)` keeps W_Root
                // and only sets `can_be_None`.
                if fmt_path_ends_with(&segments, &["pyobject", "PY_NULL"])
                    && tyref_class_root_with(&place_ty, self.llbc, self.tombstoned_leaves)
                        .as_deref()
                        == Some(W_ROOT_CLASS_ROOT)
                {
                    let bb_id = self.emit_bb(mir_bb);
                    let raw = self.graph.push_null_mut_ptr(bb_id);
                    let res = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(res.clone()),
                        kind: crate::model::cast_instance_call(W_ROOT_CLASS_ROOT, raw),
                    });
                    return Ok(res);
                }
                // A class-singleton static (`&SLICE_TYPE`, `&CEL_INT_CLASS`):
                // narrow the raw address through
                // `__cast_instance_intrinsic[<root>]` so the read types
                // `SomeInstance(<root>)`, matching the `(*obj).ob_type`
                // field-read.  The bare `ConstInt` address would pair
                // `IntegerRepr` against that field's `InstanceRepr` and
                // block `rtype_is_` on the `ob_type == &TYPE`
                // pointer-identity chain — the same narrow
                // `obj as *const RegisteredStruct` already uses.
                //
                // The root is the static's own declared type, read off the
                // `Global` place, not a fixed name: a prebuilt instance is
                // annotated with the class of the object itself
                // (`rpython/annotator/bookkeeper.py` `immutablevalue`
                // `SomeInstance(self.getuniqueclassdef(x.__class__))`).
                // pyre's whole `pytypes` bucket is declared `PyType`
                // (`pyre-object/src/pyobject.rs`, and the
                // `#[pyre_class]`-minted statics at
                // `pyre-macros/src/lib.rs`), so it derives `"PyType"`
                // exactly as the fixed name did; a host crate with its own
                // class root (`charon-corpus` `CelClass`) derives that root
                // instead of being stamped with pyre's.
                //
                // A `pytypes` row whose static is not a named ADT has no
                // class root to narrow to and is not a class singleton at
                // all — a mis-bucketed key.  Declining here drops it to the
                // ordinary global handling below (`refs` / `int_values` /
                // initialiser fold / residual call), which is what any other
                // static of that shape gets.  Measured empty for pyre: all
                // 7362 `pyre-object` local functions lower with an identical
                // `__cast_instance_intrinsic` root histogram either way.
                //
                // The identity route runs first and the path route is the
                // fallback, not the other way round: a `PyreClassPyTypeOf`
                // associated const has a path, and that path names its
                // siblings too, so letting the key matcher answer first
                // would let the label decide a question the identity can
                // answer exactly.
                if let Some(addr) = self
                    .pytype_addr_by_impl_identity(id)
                    .or_else(|| self.pytype_static_addr(&segments))
                    && let Some(root) =
                        tyref_class_root_with(&place_ty, self.llbc, self.tombstoned_leaves)
                {
                    let bb_id = self.emit_bb(mir_bb);
                    let raw = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(raw.clone()),
                        kind: OpKind::ConstRefAddr(addr),
                    });
                    let res = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(res.clone()),
                        kind: crate::model::cast_instance_call(root, raw),
                    });
                    return Ok(res);
                }
                // An Identity refs row is the object's own address
                // (the cell/static itself, never a payload). It does
                // not return early: the constant takes the same typed
                // path any place of this type uses (raw-allocation
                // Address / class-root instance wrap). The OnceLock /
                // FnPtrCell payload lane below is gated off Identity
                // (`bookkeeper.py Bookkeeper.immutablevalue`).
                // A `FnPtrCell<F>` static (`global_hook!`) or a
                // `OnceLock<T>` static (`oncelock_fn_static!`,
                // `define_prebuilt_dict_strategy_ref`) is a prebuilt
                // constant (`bookkeeper.py Bookkeeper.immutablevalue`).
                // The refs row is the initialized payload, not the
                // container (`cache.py Cache.getorbuild` specialize:memo,
                // `baseobjspace.py fromcache`). Payload kind only:
                // Identity rows skip this lane and keep the cell.
                //
                // A STRUCT payload is the prebuilt instance of `T`
                // (`immutablevalue` →
                // `SomeInstance(getuniqueclassdef(cls))` /
                // `rclass.py InstanceRepr.convert_const`). Same shape
                // as the pytypes lane: `ConstRefAddr` +
                // `__cast_instance_intrinsic[<T>]`. `OnceLock` itself
                // is never the class root (`refs_static_struct_root`
                // returns None for it).
                //
                // A function-pointer payload (`FnPtrCell<F>`,
                // `OnceLock<fn>`) is a raw host function address
                // (`llmemory.Address`): `raw_load` of that word is
                // int-kinded, so the ConstRefAddr result is Address.
                //
                // Any other refs-row `OnceLock<T>` (`OnceLock<usize>`
                // singletons: `define_prebuilt_dict_strategy_ref`,
                // `w_none`) is the prebuilt GC object itself; there is
                // never an integer stage. Leave the result typed as the
                // ordinary refs-row ConstRefAddr (Unknown): the adapter
                // last arm (`const_ref_addr_define_hlvalue`) then
                // produces the GCREF constant.
                //
                // The cell is not a class instance: wrapping it in
                // `__cast_instance_intrinsic[OnceLock]` would mint
                // `SomeInstance(OnceLock)` and drop the subsequent
                // `get` / `get_or_init`.
                // `refs_static_struct_root` already returns None for
                // OnceLock; this lane must run before
                // `tyref_class_root_with` re-wraps a harvested
                // `std`/`core` Struct (`foreign_body_generic_struct`).
                // Emit the bare `ConstRefAddr`, keyed on the
                // GlobalDecl's type. Refs-row is `static_addr_op`;
                // fn payload is `tyref_is_fnptrcell` /
                // `tyref_is_oncelock_fn`.
                if (tyref_is_fnptrcell(&place_ty, self.llbc)
                    || tyref_is_oncelock(&place_ty, self.llbc))
                    && self.static_ref_kind_of(&segments) != Some(crate::StaticRefKind::Identity)
                    && let Some(op @ OpKind::ConstRefAddr(_)) =
                        self.static_addr_op(&segments).or_else(|| {
                            tyref_is_oncelock(&place_ty, self.llbc)
                                .then(|| self.immutable_static_addr_op(id))
                                .flatten()
                        })
                {
                    let bb_id = self.emit_bb(mir_bb);
                    if let Some(root) = self.oncelock_payload_struct_root(&place_ty) {
                        let raw = self
                            .graph
                            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                            result: Some(raw.clone()),
                            kind: op,
                        });
                        let res = self
                            .graph
                            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                            result: Some(res.clone()),
                            kind: crate::model::cast_instance_call(root, raw),
                        });
                        return Ok(res);
                    }
                    let stamp_fn_address = tyref_is_fnptrcell(&place_ty, self.llbc)
                        || tyref_is_oncelock_fn(&place_ty, self.llbc);
                    let res = self.graph.alloc_value_var_with_type(if stamp_fn_address {
                        crate::model::ConcreteType::Signed
                    } else {
                        crate::model::ConcreteType::Unknown
                    });
                    if stamp_fn_address {
                        res.set_concretetype(Some(
                            crate::translator::rtyper::lltypesystem::lltype::LowLevelType::Address,
                        ));
                    }
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(res.clone()),
                        kind: op,
                    });
                    return Ok(res);
                }
                // A harvested `_alloc_flavor_ = "raw"` STRUCT static
                // (`rclass.py getgcflavor`) is a prebuilt raw instance
                // (`bookkeeper.immutablevalue`). The address word is
                // `llmemory.Address`; `__cast_instance_intrinsic` onto
                // the class root makes getattr of named fields annotate
                // (`llmemory.SomeAddress.getattr` only accepts
                // `signed`/`char`/… access types). `descr.py
                // get_type_flag` of a raw `Ptr` is `FLAG_UNSIGNED`, so
                // the instance pointer is int-kinded.
                if tyref_is_raw_alloc_flavor(&place_ty, self.llbc, &self.raw_alloc_flavor_structs)
                    && let Some(op @ OpKind::ConstRefAddr(_)) = self.static_addr_op(&segments)
                {
                    let bb_id = self.emit_bb(mir_bb);
                    let raw = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Signed);
                    raw.set_concretetype(Some(
                        crate::translator::rtyper::lltypesystem::lltype::LowLevelType::Address,
                    ));
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(raw.clone()),
                        kind: op,
                    });
                    if let Some(root) = self.raw_flavor_static_struct_root(&place_ty) {
                        let res = self
                            .graph
                            .alloc_value_var_with_type(crate::model::ConcreteType::Signed);
                        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                            result: Some(res.clone()),
                            kind: crate::model::cast_instance_call_result(
                                root,
                                raw,
                                crate::model::ValueType::Int,
                            ),
                        });
                        return Ok(res);
                    }
                    return Ok(raw);
                }
                // Bookkeeper.immutablevalue annotates a prebuilt instance
                // with its class regardless of whether that class has fields.
                // Preserve that owner on both unit strategy implementations
                // and field-bearing strategy holders, whose address is stored
                // in W_DictObject.dstrategy. A bare ConstRefAddr would instead
                // annotate the latter as SomePtr and lose its instance repr.
                // `FnPtrCell` hook statics are Opaque in the consuming
                // crate's LLBC (`majit_gc::hook_cell::FnPtrCell`), so
                // `refs_static_struct_root` is empty; `immutablevalue`
                // still annotates the prebuilt with its class.
                //
                // A `repr(transparent)` pointer wrapper (`boolobject::SyncObj`
                // over `*mut PyObject`) intern's as the payload class
                // (`bookkeeper.py immutablevalue` of `space.w_True`). The
                // wrapper has no common base with `PyObject`
                // (`binaryop.py` `pairtype(SomeInstance, SomeInstance)`).
                if let Some(root) = self
                    .transparent_gc_ptr_wrapper_payload_class(&place_ty)
                    .or_else(|| {
                        if self.transparent_raw_ptr_field_ty(&place_ty).is_some() {
                            None
                        } else {
                            self.refs_static_struct_root(&place_ty).or_else(|| {
                                tyref_class_root_with(&place_ty, self.llbc, self.tombstoned_leaves)
                            })
                        }
                    })
                    && let Some(op @ OpKind::ConstRefAddr(_)) = self.static_addr_op(&segments)
                {
                    let bb_id = self.emit_bb(mir_bb);
                    let raw = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(raw.clone()),
                        kind: op,
                    });
                    let res = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(res.clone()),
                        kind: crate::model::cast_instance_call(root, raw),
                    });
                    return Ok(res);
                }
                // A prebuilt JitDriver `const` has no registered address. Its
                // value exists in the flow graph only as operand zero of a
                // marker method: `ExtEnterLeaveMarker.specialize_call` makes
                // it a receiver Constant. `rpbc.py SingleFrozenPBCRepr`
                // gives a frozen PBC with no attributes `lltype.Void`; stamp
                // that here so pre-rtyper `split_block` rematerialises
                // `same_as(Constant(None, Void))` (`unsimplify.py`).
                // `Transformer.try_handle_jit_marker` discards the receiver.
                // Keep the producer constant-shaped so `split_block` can
                // rematerialise it, without turning the const path into a
                // nullary residual call. The declared ADT is matched against
                // the same configured receiver roots the codewriter uses; the
                // global's own name is deliberately irrelevant.
                if self.is_jitdriver_named_const(id, &place_ty) {
                    let res = self
                        .graph
                        .alloc_value_var_with_type(crate::model::ConcreteType::Void);
                    let bb_id = self.emit_bb(mir_bb);
                    self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                        result: Some(res.clone()),
                        kind: OpKind::ConstRefAddr(JITDRIVER_NAMEDCONST_SENTINEL_ADDR),
                    });
                    return Ok(res);
                }
                let mut op = self
                    .static_addr_op(&segments)
                    .or_else(|| self.static_int_value_op(&segments))
                    .or_else(|| known_array_layout_const(&segments))
                    .or_else(|| self.const_eval_global(id));
                if op.is_none() {
                    op = self.fold_size_const_global(id)?;
                }
                let op = op
                    .or_else(|| self.fold_transparent_int_const_global(id))
                    .or_else(|| self.fold_named_const_int_array_global(id))
                    .or_else(|| self.fold_named_const_str_array_global(id))
                    .or_else(|| self.fold_const_fn_int_array_global(id))
                    .or_else(|| primitive_float_const(&segments))
                    .or_else(|| code_flags_const(&segments))
                    .or_else(|| co_fast_flags_const(&segments))
                    .or_else(|| encoding_name_const(&segments))
                    .or_else(|| gc_ref_null_const(&segments))
                    .or_else(|| bitflags_trait_empty_const(&segments))
                    .or_else(|| self.immutable_static_prebuilt_op(id))
                    .or_else(|| self.immutable_static_addr_op(id));
                // No lane produced a value for this static.  The synthetic
                // nullary call below targets the static's own path, which is
                // not a function, so the failure only becomes visible two
                // stages later as `not registered in CallRegistry` against
                // that path — indistinguishable from a genuinely unregistered
                // callee.  Record the lane failure here, where the reason
                // still exists, so the census can tell the two apart.
                let op = op.unwrap_or_else(|| {
                    crate::decline::record_named(
                        crate::decline::gate::GLOBAL_PLACE,
                        "no-lane-produced-a-value",
                        &segments.join("::"),
                    );
                    OpKind::Call {
                        target: CallTarget::function_path(segments),
                        args: crate::model::call_args(vec![]),
                        result_ty: self.value_type_of(&place_ty),
                    }
                });
                Ok(self.emit_const_ref_addr_maybe_instance(mir_bb, id, op, &place_ty))
            }
            PlaceKind::Unknown => Err(LowerError::Unsupported(format!(
                "bb{mir_bb}: Place::Unknown"
            ))),
        }
    }

    pub(in crate::front::mir) fn tuple_place_cell_fields(&self, place: &Place) -> TupleCellFields {
        let prov = self.place_tuple_cell_provenance(place);
        if prov.borrow_depth == 0 {
            prov.fields
        } else {
            TupleCellFields::Empty
        }
    }

    fn tuple_suffix_for_place(&self, place: &Place) -> String {
        let fields = self.tuple_place_cell_fields(place);
        if !fields.is_empty() {
            tyref_tuple_suffix_with_cell_mask(&place.ty, self.llbc, &fields)
        } else {
            tyref_tuple_suffix(&place.ty, self.llbc)
        }
    }

    fn tuple_item_value_type_for_place(
        &self,
        tuple: &Place,
        index: usize,
        place_ty: &TyRef,
    ) -> ValueType {
        let element_ty = tyref_tuple_element(&tuple.ty, index, self.llbc);
        let fields = self.tuple_place_cell_fields(tuple);
        if fields.contains(index)
            && let Some(root) = element_ty
                .as_ref()
                .and_then(|ty| {
                    tyref_gc_mut_ref_cell_root(
                        ty,
                        self.llbc,
                        self.tombstoned_leaves,
                        self.gc_struct_ids,
                        &self.raw_alloc_flavor_structs,
                        self.struct_fields,
                    )
                })
                .or_else(|| {
                    tyref_gc_mut_ref_cell_root(
                        place_ty,
                        self.llbc,
                        self.tombstoned_leaves,
                        self.gc_struct_ids,
                        &self.raw_alloc_flavor_structs,
                        self.struct_fields,
                    )
                })
        {
            return ValueType::Ref(Some(root));
        }
        tuple_element_field_value_type(
            place_ty,
            element_ty,
            self.llbc,
            self.tombstoned_leaves,
            self.gc_struct_ids,
            &self.raw_alloc_flavor_structs,
            self.struct_fields,
        )
    }

    /// Extra ConstRefAddr lanes (`immutable_static_prebuilt_op` /
    /// `immutable_static_addr_op`) must still stamp a class singleton the
    /// way the pytype / `refs_static_struct_root` arms do
    /// (`bookkeeper.py immutablevalue` `SomeInstance`). A bare ConstRefAddr
    /// is `dest_ct=None` and `rewrite_op_ptr_eq_or_ne` panics on
    /// `instance_getclass`'s `ptr::eq(tp, &INSTANCE_USER_TYPE)`.
    /// A `Cell` / `UnsafeCell` / `Atomic*` binding stays the address word
    /// (`rptr.py InteriorPtrRepr`); a class that merely contains one of
    /// those (`PyType`) is still an instance. Prebuilt integer/fnptr
    /// tables stay the address word. A `OnceLock<T>` static is the cell
    /// address (`bookkeeper.py immutablevalue`), not
    /// `SomeInstance(OnceLock)`: wrapping it dropped `get` /
    /// `get_or_init` of a ConstRefAddr receiver.
    ///
    /// The class root is [`Lowering::value_type_of`]: a transparent
    /// pointer wrapper (`boolobject::SyncObj` over `*mut PyObject`) peels
    /// to the payload class (`rclass.py` `InstanceRepr` of the prebuilt
    /// bool), while a Deref handle (`error::PyError`) keeps the wrapper.
    /// `tyref_class_root_with` / `refs_static_struct_root` keep the
    /// wrapper identity when the payload is a `RawPtr`, so TRUE_SINGLETON
    /// would intern as `SyncObj` and `mergeinputargs` with `PyObject`
    /// would fail (`binaryop.py` `pairtype(SomeInstance, SomeInstance)`).
    pub(in crate::front::mir) fn emit_const_ref_addr_maybe_instance(
        &mut self,
        mir_bb: usize,
        gid: u64,
        op: OpKind,
        place_ty: &TyRef,
    ) -> Variable {
        let bb_id = self.emit_bb(mir_bb);
        if matches!(&op, OpKind::ConstRefAddr(_))
            && !tyref_is_interior_mut_constructor(place_ty, self.llbc)
            && !tyref_is_fnptrcell(place_ty, self.llbc)
            && !tyref_is_oncelock(place_ty, self.llbc)
            && self
                .llbc
                .global_by_id(gid)
                .is_some_and(|g| !immutable_static_is_prebuilt_table(self.llbc, g))
            && let Some(root) = {
                if let Some(payload) = self.transparent_gc_ptr_wrapper_payload_class(place_ty) {
                    Some(payload)
                } else if self.transparent_raw_ptr_field_ty(place_ty).is_some() {
                    // Wrapper class (`boolobject::SyncObj`) must not intern:
                    // `mergeinputargs` with `PyObject` has no common base
                    // (`binaryop.py` `pairtype(SomeInstance, SomeInstance)`).
                    None
                } else {
                    match self.value_type_of(place_ty) {
                        ValueType::Ref(Some(root)) if !root.is_empty() => Some(root),
                        _ => tyref_class_root_with(place_ty, self.llbc, self.tombstoned_leaves)
                            .or_else(|| self.refs_static_struct_root(place_ty)),
                    }
                }
            }
        {
            let raw = self
                .graph
                .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: Some(raw.clone()),
                kind: op,
            });
            let res = self
                .graph
                .alloc_value_var_with_type(crate::model::ConcreteType::GcRef);
            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: Some(res.clone()),
                kind: crate::model::cast_instance_call(root, raw),
            });
            // `InstanceRepr.lowleveltype` (`rclass.py`): a GC class
            // singleton is `OBJECTPTR`. `rewrite_op_ptr_eq_or_ne`
            // `_is_rclass_instance` reads this cell.
            res.set_concretetype(Some(crate::translator::rtyper::rclass::OBJECTPTR.clone()));
            return res;
        }
        let res = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(res.clone()),
            kind: op,
        });
        res
    }

    /// Inner `RawPtr` field of a `repr(transparent)` pointer wrapper
    /// (`boolobject::SyncObj(*mut PyObject)`). Deref handles
    /// (`error::PyError`) stay on the wrapper
    /// ([`transparent_deref_target_class`]).
    pub(in crate::front::mir) fn transparent_raw_ptr_field_ty(
        &self,
        place_ty: &TyRef,
    ) -> Option<TyRef> {
        if transparent_deref_target_class(
            place_ty,
            self.llbc,
            self.tombstoned_leaves,
            self.gc_struct_ids,
            &self.raw_alloc_flavor_structs,
        )
        .is_some()
        {
            return None;
        }
        let node = strip_ty_wrappers(tyref_node(place_ty, self.llbc)?, self.llbc)?;
        let def_id = adt_node_def_id(node)?;
        let decl = self.llbc.type_by_id(def_id)?;
        if !decl.is_repr_transparent() {
            return None;
        }
        let TypeDeclKind::Struct(fields) = &decl.kind else {
            return None;
        };
        let field = if let Some((index, _)) = transparent_nonzst_field(decl, self.llbc) {
            fields.get(index)?
        } else if let [only] = fields.as_slice() {
            only
        } else {
            return None;
        };
        let field_node = tyref_node(&field.ty, self.llbc)?;
        if type_node_raw_ptr_pointee(field_node, self.llbc).is_none()
            && one_level_pointer_pointee(field_node, self.llbc).is_none()
        {
            return None;
        }
        Some(field.ty.clone())
    }

    /// Payload class of a `repr(transparent)` wrapper around a GC pointer
    /// (`boolobject::SyncObj(*mut PyObject)`). `bookkeeper.py`
    /// `immutablevalue` intern's the prebuilt object as that class
    /// (`rclass.py` `InstanceRepr`), not the rustc Sync wrapper.
    ///
    /// [`tyref_class_root_with`] keeps the wrapper: the field is a
    /// `RawPtr` so [`transparent_by_value_inner_fields`] returns None.
    /// The pointee class does not need this crate's `gc_struct_ids`
    /// (`raw_ptr_pointee_class_root_with`): a cross-crate `PyObject`
    /// still intern's as `pyobject::PyObject`.
    pub(in crate::front::mir) fn transparent_gc_ptr_wrapper_payload_class(
        &self,
        place_ty: &TyRef,
    ) -> Option<String> {
        let field_ty = self.transparent_raw_ptr_field_ty(place_ty)?;
        let field_node = tyref_node(&field_ty, self.llbc)?;
        let pointee = type_node_raw_ptr_pointee(field_node, self.llbc)
            .or_else(|| one_level_pointer_pointee(field_node, self.llbc));
        if let Some(pointee) = pointee {
            let pointee = strip_ty_wrappers(pointee, self.llbc).unwrap_or(pointee);
            if let Some(root) = adt_node_class_root_with(pointee, self.llbc, self.tombstoned_leaves)
            {
                if !root.is_empty() && !crate::annotator::bookkeeper::is_gcref_type_spelling(&root)
                {
                    return Some(root);
                }
            }
        }
        tyref_class_root_with(&field_ty, self.llbc, self.tombstoned_leaves).or_else(|| {
            registered_gc_ptr_class_root_with(
                &field_ty,
                self.llbc,
                self.tombstoned_leaves,
                self.gc_struct_ids,
                &self.raw_alloc_flavor_structs,
            )
        })
    }

    /// Resolve a Charon `Field` projection payload to the
    /// `(owner_root_leaf, field_name, field_ty)` triple suitable for
    /// `OpKind::FieldRead` emission.
    ///
    /// Charon encodes a Field as `[variant_idx, idx]` where
    /// `variant_idx` is `null` for structs and the variant position for
    /// enums; the owning ADT is the base place's type.  Returns `None` when:
    ///
    /// - the base type is not a nominal `Adt` (Tuple etc. — caller falls
    ///   back to the existing collapse-to-base behaviour);
    /// - the `type_id` is missing from the LLBC's type table
    ///   (forward-decl / opaque);
    /// - the resolved TypeDecl is not `Struct(_)` / `Enum(_)`;
    /// - the field index is out of range for the resolved variant.
    ///
    /// Resolve a Charon `AggregateKind::Adt` payload to the
    /// `(owner_path, ctor_leaf, field_rows)` triple suitable for a
    /// transparent-ctor + FieldWrite chain emission.  Each row carries the
    /// field's name and its rendered type, so the emission site can tell a
    /// zero-sized field (which gets no slot and therefore no write) from a
    /// stored one.
    ///
    /// Charon encodes `Aggregate(AggregateKind::Adt(type_id,
    /// variant_idx, ..), operands)` as `{"Adt": [type_id, variant_idx,
    /// ..]}`.  Struct aggregates use `variant_idx = null` and pull
    /// field names and types straight from the
    /// `TypeDeclKind::Struct(fields)` list; enum aggregates use a
    /// non-null `variant_idx` to select
    /// the right `VariantDecl` and emit the qualified ctor leaf
    /// (`Variant`) under the enum's `owner_path` (everything up to but
    /// not including the leaf in the resolved `name_path()`).
    ///
    /// Returns `None` when the kind is not Adt or the LLBC has no
    /// `TypeDecl` for `type_id`; the caller then falls back to the
    /// generic-tag ctor name with positional `__pos_<i>` fields.
    /// The construction-side `owner_root` when `rvalue` is an
    /// [`Rvalue::Aggregate`] that the lowering models as a synthetic
    /// transparent-ctor + positional `__pos_<i>` `FieldWrite` chain —
    /// i.e. a non-Adt aggregate (tuple / array / closure) for which
    /// [`Self::resolve_aggregate_adt`] returns `None`.  The owner is
    /// exactly what the [`Rvalue::Aggregate`] arm uses as
    /// `result_ty_owner` (`aggregate_ctor_name` plus its per-shape suffix,
    /// since `owner_path` is empty for the unresolved branch), so storing it
    /// lets `.N` reads emit a `FieldRead __pos_<N>` with the matching
    /// `owner_root`.
    /// Returns `None` for Adt aggregates: their `.field` reads already
    /// take the typed [`Self::resolve_adt_field`] path and never reach
    /// the collapse fallback.
    pub(in crate::front::mir) fn positional_aggregate_owner(
        &self,
        rvalue: &Rvalue,
        dest_ty: &TyRef,
    ) -> Result<Option<String>, LowerError> {
        match rvalue {
            Rvalue::Aggregate(kind, _) if self.resolve_aggregate_adt(kind, None)?.is_none() => {
                // Suffix from `dest_ty` (the positional aggregate's
                // `place.ty`, element types present), matching the
                // construction-side `build_rvalue` owner and the projection
                // read; the `AggregateKind` head carries no element `types`.
                Ok(Some(format!(
                    "{}{}",
                    aggregate_ctor_name(kind),
                    tyref_positional_aggregate_suffix(dest_ty, self.llbc)
                )))
            }
            // A small literal `[T; N]` Repeat emits the same Array ctor +
            // `__pos_i` writes as Aggregate, so `.N` reads use that owner.
            Rvalue::Repeat { .. } => Ok(shaped_repeat_unroll_len(dest_ty, self.llbc)
                .and_then(|_| tyref_positional_aggregate_root(dest_ty, self.llbc))),
            _ => Ok(None),
        }
    }

    /// True when `place`'s post-projection type is a non-unit tuple
    /// `(A, B, ...)` — a genuine Ref tuple whose `.N` reads extract
    /// element N rather than aliasing the base.
    pub(in crate::front::mir) fn place_is_tuple(&self, place: &Place) -> bool {
        tyref_is_tuple(&place.ty, self.llbc)
    }

    /// True when `place` is a bare local bound by a scalar
    /// [`Rvalue::BinaryOp`] (a `*Checked (value, bool)` result lowered to
    /// a single scalar Variable): its `.0` read must collapse to that
    /// scalar, not extract a tuple element.  See
    /// [`Lowering::binop_result_locals`].
    pub(in crate::front::mir) fn place_is_binop_scalar(&self, place: &Place) -> bool {
        matches!(
            &place.kind,
            PlaceKind::Local(i) if self.binop_result_locals.contains(&(*i as usize))
        )
    }

    /// The field index of a `Field` projection payload `[variant, idx]`.
    /// `None` for a malformed payload.
    pub(in crate::front::mir) fn positional_field_index(
        &self,
        payload: &serde_json::Value,
    ) -> Option<usize> {
        indexed_field_parts(payload).map(|(_, idx)| idx)
    }

    /// The discriminant integer of a fieldless-enum `AggregateKind::Adt`
    /// construction, or `None` for any non-fieldless-enum aggregate
    /// (struct / tuple / array / payload-enum variant).  Charon encodes
    /// `AggregateKind::Adt(type_id, variant_idx, ..)` as `{"Adt":
    /// [type_id, variant_idx, ..]}` (same head shapes `resolve_aggregate_adt`
    /// decodes); a fieldless enum's variant carries zero fields, so the
    /// whole value is its `discriminant_i64()`.
    pub(in crate::front::mir) fn aggregate_fieldless_enum_discriminant(
        &self,
        kind: &serde_json::Value,
    ) -> Result<Option<i64>, LowerError> {
        let Some(adt) = kind
            .as_object()
            .and_then(|obj| obj.get("Adt"))
            .and_then(serde_json::Value::as_array)
        else {
            return Ok(None);
        };
        let Some(head) = adt.first() else {
            return Ok(None);
        };
        let type_id = match head.as_u64() {
            Some(id) => id,
            None => {
                let Some(id) = head.as_object().and_then(type_decl_ref_adt_id) else {
                    return Ok(None);
                };
                id
            }
        };
        let Some(variant_idx) = adt.get(1).and_then(serde_json::Value::as_u64) else {
            return Ok(None);
        };
        let variant_idx = variant_idx as usize;
        let Some(td) = self.llbc.type_by_id(type_id) else {
            return Ok(None);
        };
        match &td.kind {
            TypeDeclKind::Enum(variants) if type_decl_is_fieldless_enum(td, self.llbc) => {
                Ok(variants
                    .get(variant_idx)
                    .and_then(|variant| variant.discriminant_i64()))
            }
            TypeDeclKind::Opaque => Ok(opaque_fieldless_enum_tags(self.llbc, td)?
                .and_then(|tags| tags.get(variant_idx).copied())),
            _ => Ok(None),
        }
    }

    /// The trailing `bool` is `true` when the decl is a `TypeDeclKind::Struct`.
    /// A struct's value is its fields; a variant additionally carries a tag
    /// Charon does not spell as an operand, and the two must stay
    /// distinguishable downstream — see `CallTarget::SyntheticTransparentCtor`'s
    /// `is_struct`.
    /// How `Rvalue::Aggregate(kind, ..)` with `n_operands` operands builds
    /// a value of `dest_ty`.  Decided before any operand is resolved, so a
    /// constructor function item (`Result::map(Some)`) builds the same shape
    /// from values it already holds.
    pub(in crate::front::mir) fn aggregate_shape(
        &self,
        kind: &serde_json::Value,
        dest_ty: &TyRef,
        n_operands: usize,
    ) -> Result<AggregateShape, LowerError> {
        // A fieldless (C-like) enum variant carries no payload, so
        // constructing it is just naming its discriminant integer
        // — the by-value representation of the whole enum (RPython
        // has no enum type; a fieldless enum is a named `int`).
        // Fold to `ConstInt(discriminant)` so the constructed value
        // is an int end-to-end, matching the int-modeled param /
        // field read / `Discriminant` sites.  Emitting the
        // transparent ctor (a `Ref` result) here would disagree
        // with the int coloring `tyref_to_value_type` gives the
        // destination and re-introduce the classdef-less base.
        if let Some(tag) = self.aggregate_fieldless_enum_discriminant(kind)? {
            return Ok(AggregateShape::Discriminant(tag));
        }
        // A one-word niche `Option` is represented by its payload
        // pointer, so constructing it names either the null pointer
        // (`None`) or the wrapped non-null pointer (`Some(p)`) directly
        // — not a two-word aggregate with a `__discriminant` tag, and
        // not `lltype.Void`. Charon may record a size-0 layout on the
        // generic Option decl (the empty `None` variant); `tyref_is_void_zst`
        // would then win and emit Void `ConstNone` (`rnone.py` `NoneRepr`)
        // for `Option<PyObjectRef>::None`. That None is
        // `bookkeeper.py` `immutablevalue(None)` = `s_None`, converted
        // through `pairtype(NoneRepr, Repr).convert_from_to` to the null
        // of the payload repr — `push_niche_null_ptr`, the same helper
        // `option_try` `return_niche` uses. Pointer and string niches
        // both go through `tyref_is_niche_option_ptr`.
        if self.tyref_is_niche_option_ptr(dest_ty) {
            return Ok(if n_operands == 0 {
                AggregateShape::NicheNull
            } else {
                AggregateShape::Operand {
                    index: 0,
                    transparent: false,
                }
            });
        }
        // A fieldless struct, unit `()`, or a borrow of one is
        // `lltype.Void` (`getkind == 'void'`): no constructor and no
        // register, only the `Constant(None, Void)` definition.
        // Fieldless enums stay discriminant integers and are handled
        // above. A named empty class is still an instance
        // (`Bookkeeper.immutablevalue` / `InstanceRepr.convert_const`);
        // the constructor is interned to that prebuilt constant.
        if tyref_is_void_zst(dest_ty, self.llbc)
            && !tyref_keeps_empty_class_instance(dest_ty, self.llbc, self.tombstoned_leaves)
        {
            return Ok(AggregateShape::Void);
        }
        // `Option<E>` over a dense fieldless enum E is the same
        // scalar plus one reserved `None` value.  Constructing
        // `Some(e)` therefore aliases e; constructing `None` emits
        // the reserved niche.  No aggregate allocation or tag write
        // exists in Rust's physical representation.
        if let Some(niche) = tyref_option_fieldless_niche(dest_ty, self.llbc) {
            return match n_operands {
                0 => Ok(AggregateShape::Discriminant(niche.none_tag)),
                1 => Ok(AggregateShape::Operand {
                    index: 0,
                    transparent: false,
                }),
                n => Err(LowerError::Unsupported(format!(
                    "Option<fieldless-enum> aggregate has {n} operands"
                ))),
            };
        }
        // `Option<NonZero<_>>`: `None` is the integer 0 and `Some` is the
        // nonzero word. A transparent ctor would be a Ref, which cannot
        // meet the int bank `tyref_option_nonzero_scalar` assigns.
        if let Some(kind) = option_nonzero_word_kind(dest_ty, self.llbc) {
            return match n_operands {
                0 => Ok(match kind {
                    ValueType::Unsigned => AggregateShape::UnsignedZero,
                    _ => AggregateShape::Discriminant(0),
                }),
                1 => Ok(AggregateShape::Operand {
                    index: 0,
                    transparent: false,
                }),
                n => Err(LowerError::Unsupported(format!(
                    "Option<NonZero> aggregate has {n} operands"
                ))),
            };
        }
        // `Option<Vec<T>>` is the nullable `RustVec` header address
        // (`rrustvec.rs rust_vec_lltype`; FLAG_UNSIGNED overlay). None is
        // integer 0; Some is that header. A tagged Option instance is a
        // GC object; `as_deref`'s `ne(header, 0)` would then treat the
        // object as a live header (`gcarray_from_pyobject_vec`).
        if tyref_option_of_rust_vec_item_kind(dest_ty, self.llbc).is_some() {
            return match n_operands {
                0 => Ok(AggregateShape::Discriminant(0)),
                1 => Ok(AggregateShape::Operand {
                    index: 0,
                    transparent: false,
                }),
                n => Err(LowerError::Unsupported(format!(
                    "Option<Vec> aggregate has {n} operands"
                ))),
            };
        }
        // A `repr(transparent)` aggregate is its one sized field.
        // Zero-sized markers are not stored, so the operand is that
        // field rather than whichever single operand arrived. An
        // opaque newtype, or a wrapper whose only field is zero-sized,
        // still has one operand and stays the identity. Constructing
        // a separate instance would split one machine word into
        // incompatible scalar and reference annotations at later
        // merges. The bank comes from the tombstoned classifier.
        // `UnsafeCell<T>` is `#[repr(transparent)]` but the foreign decl
        // is `Opaque`, so the scalar-transparent table never records
        // it. One operand is the cell word.
        // A transparent GC handle wrapping `*mut registered` keeps the
        // wrapper class for value typing (`tyref_transparent_inner_value_type`
        // is None). Construction is still that one pointer word; the
        // Operand arm recasts it through `retag_error_carrier`.
        if n_operands == 1 && tyref_is_unsafecell(dest_ty, self.llbc) {
            return Ok(AggregateShape::Operand {
                index: 0,
                transparent: false,
            });
        }
        // `PyError(ptr)` is one pointer word (`retag_error_carrier`).
        // `tyref_transparent_inner_value_type` returns None for a
        // transparent GC handle so the wrapper class is kept; that
        // would emit Ctor + New + setfield. Projection (`self.0` /
        // `cast_off_error_carrier`) is identity on the same word, so a
        // New handle is not the residual dest the next call reads
        // (`pyjitpl.py` `_record_helper` / `make_result_of_lastop`).
        if n_operands == 1 && self.ty_is_error_carrier(dest_ty) {
            return Ok(AggregateShape::Operand {
                index: 0,
                transparent: true,
            });
        }
        // `createframe` returns the GC `PyFrame`. Construction is decided
        // by `frame_box::construction_operand` in the Aggregate arm, from
        // the `owner_root` operand's Some/None syntax.
        // `OperationError` is the exception instance. The host `PyError`
        // handle is that GCREF (`rclass.py` MRO through the carrier).
        if tyref_is_error_carrier(dest_ty, self.llbc) && n_operands > 0 {
            let index = tyref_transparent_nonzst_field(dest_ty, self.llbc)
                .map(|(index, _)| index)
                .filter(|&index| index < n_operands)
                .unwrap_or(0);
            return Ok(AggregateShape::Operand {
                index,
                transparent: true,
            });
        }
        if tyref_transparent_inner_value_type(
            dest_ty,
            self.llbc,
            self.tombstoned_leaves,
            self.gc_struct_ids,
            &self.raw_alloc_flavor_structs,
            self.struct_fields,
        )
        .is_some()
            || self.ty_is_error_carrier(dest_ty)
        {
            if let Some((index, _)) = tyref_transparent_nonzst_field(dest_ty, self.llbc) {
                if index >= n_operands {
                    return Err(LowerError::Unsupported(format!(
                        "transparent aggregate missing field {index}"
                    )));
                }
                return Ok(AggregateShape::Operand {
                    index,
                    transparent: true,
                });
            } else if n_operands == 1 {
                return Ok(AggregateShape::Operand {
                    index: 0,
                    transparent: true,
                });
            }
        }
        // `Cow<str-family>` is rstr (`unicodehelper.py str_decode_utf8`).
        // Both `Cow::Borrowed` and `Cow::Owned` carry one payload field;
        // constructing the ADT would seed `SomeInstance(borrow::Cow)` and
        // disagree with `tyref_to_value_type` painting the dest `Str`.
        // `Cow<[u8]>` and any non-string payload keep the enum ctor.
        if n_operands == 1 && tyref_is_cow_str(dest_ty, self.llbc) {
            return Ok(AggregateShape::Operand {
                index: 0,
                transparent: true,
            });
        }
        // The error carrier is one pointer word (`retag_error_carrier`).
        // `tyref_transparent_inner_value_type` returns None so the handle
        // keeps the wrapper class (`PyError.0` stays a field of that
        // class); construction is still the operand, not a named-struct
        // malloc of `__pos_0`. A residual that takes the object pointer
        // then receives that word.
        if n_operands == 1 && self.ty_is_error_carrier(dest_ty) {
            return Ok(AggregateShape::Operand {
                index: 0,
                transparent: true,
            });
        }
        // Resolve the user-defined owner + field names and types from the
        // Adt kind's `type_id` when possible.  Charon encodes
        // `AggregateKind::Adt(type_id, variant_idx, ..)` as
        // `{"Adt": [type_id, variant_idx, ..]}`; struct variants
        // use `variant_idx = null`, enum variants index into the
        // `TypeDeclKind::Enum` variant list.
        let resolved = self.resolve_aggregate_adt(kind, Some(dest_ty))?;
        // A positional `Tuple` / `Array` item is the nullable pointer
        // (`positional_field_type`), not the host tag + payload pair of a
        // declared `Option<*mut T>` field.
        let positional_rows = resolved.is_none();
        let (owner_path, ctor_name, field_rows, owner_id, adt_is_struct, enum_variant_tag) =
            match resolved {
                Some((owner_path, ctor_name, field_rows, owner_id, is_struct, tag)) => (
                    owner_path,
                    ctor_name,
                    field_rows,
                    Some(owner_id),
                    is_struct,
                    tag,
                ),
                None => {
                    // Synthetic placeholders for non-Adt aggregates
                    // (`Tuple`, `Array`) — they have no user-defined
                    // class to resolve into.  A closure env is a
                    // `TypeDeclKind::Struct` with `src: Closure` and
                    // resolves in the Struct arm above.  A non-empty
                    // tuple or array carries its per-shape `<…>` suffix
                    // so its `__pos_N` attrs do not collide with other
                    // shapes on one global class; the suffix matches
                    // `positional_aggregate_owner` (Site-A reads) and
                    // `tyref_positional_aggregate_suffix` (Site-B reads).
                    // Prefer `dest_ty` (`place.ty`). A hash-consed dest
                    // whose body is not in this LLBC still has the
                    // TypeDeclRef generics on a Tuple head
                    // (`LiveIter::entry_at` `(&K, &V)`).
                    let suffix = {
                        let from_dest = tyref_positional_aggregate_suffix(dest_ty, self.llbc);
                        if !from_dest.is_empty() {
                            from_dest
                        } else {
                            kind.as_object()
                                .and_then(|obj| obj.get("Adt"))
                                .and_then(serde_json::Value::as_array)
                                .and_then(|arr| arr.first())
                                .and_then(serde_json::Value::as_object)
                                .map(|head| {
                                    tuple_shape_suffix(head, self.llbc, self.tombstoned_leaves)
                                })
                                .unwrap_or_default()
                        }
                    };
                    let leaf = format!("{}{}", aggregate_ctor_name(kind), suffix);
                    // `getkind` comes from the field lltype (`history.py`).
                    // Empty spellings made every positional item `Ref`
                    // (`tuple_field_value_type`), so an `(i64, i64)` store
                    // of `1` became `CONST_NULL` in `rewrite_op_setfield`
                    // and the minted null had no register class.
                    let positional =
                        positional_aggregate_field_rows(dest_ty, n_operands, self.llbc);
                    // Not an Adt at all, so there is no struct decl to
                    // stand behind an allocation rewrite.
                    (Vec::new(), leaf, positional, None, false, None)
                }
            };
        let result_owner = if owner_path.is_empty() {
            ctor_name.clone()
        } else {
            format!("{}::{}", owner_path.join("::"), ctor_name)
        };
        // Emit the transparent ctor with empty args so the
        // annotator's `ClassDesc::pycall` `args.fixedunpack(0)`
        // check (`classdesc.rs`, mirroring upstream
        // `classdesc.py`) succeeds for classes whose
        // `__init__` is not registered with the bookkeeper —
        // the operand values flow through the FieldWrite chain
        // instead.  A named struct's constructor is the
        // malloc marker; [`scalar_replace_named_struct_aggregates`]
        // replaces it with per-field SSA after boxing fusion.
        let mut target = if owner_path.is_empty() {
            CallTarget::synthetic_transparent_ctor(ctor_name.clone())
        } else if adt_is_struct {
            // Resolved to a `TypeDeclKind::Struct`, so the value is
            // its field writes and nothing else; `jtransform` may
            // lower the constructor to a bare allocation.
            let target = CallTarget::synthetic_transparent_struct_ctor(
                owner_path.clone(),
                ctor_name.clone(),
            );
            if self.dest_is_repr_transparent(dest_ty) {
                target.with_repr_transparent()
            } else {
                target
            }
        } else if let Some(tag) = enum_variant_tag {
            // A resolved enum variant records its declaration
            // index so a payload-less variant folded to a
            // prebuilt singleton keeps its discriminant.
            CallTarget::synthetic_transparent_enum_variant_ctor(
                owner_path.clone(),
                ctor_name.clone(),
                tag,
            )
        } else {
            CallTarget::synthetic_transparent_ctor_with_owner(owner_path.clone(), ctor_name.clone())
        };
        // Every operand is surfaced through a separate FieldWrite so
        // the field-to-value binding survives into the
        // codewriter / annotator.  Field names default to
        // `__pos_<i>` when the resolver could not project a real
        // schema entry (tuple aggregates, deduplicated types
        // not in the LLBC's local table).
        // `rclass.py` `InstanceRepr.rtype_setattr`:
        // `HighLevelOp.inputargs(..., r_value)` / `convertvar` converts
        // a field init through the field repr on every setattr,
        // including constructor-fn-item `emit_aggregate_ctor`.
        // A transparent-handle field row is `*mut {Deref::Target}`;
        // `ctor_ccharp_field_store` emits `cast_instance_call` of that
        // carrier. `typed_ref_field_narrow_root` of the declared
        // payload would recast onto that payload class.
        let handle_store_root = self.transparent_handle_field_store_root(dest_ty);
        // A closure-env capture declared as `&P` / `&mut P` for a
        // primitive `P` is `P`: `lltype.py` `Ptr.__new__` refuses
        // `Ptr(Signed)`, so `Rvalue::Ref` aliases the referent and
        // `history.py` `getkind` of the field lltype is `'int'`. Harvest
        // FORCE and FieldRead already peel
        // (`tyref_to_attr_value_type_for_struct_field`,
        // `adt_field_read_value_type`); the constructor store is the
        // same field lltype.
        let owner_is_closure_env = tyref_is_closure_env(dest_ty, self.llbc)
            || kind
                .as_object()
                .and_then(|m| m.get("Adt")?.as_array()?.first())
                .and_then(|head| {
                    head.as_u64()
                        .or_else(|| head.as_object().and_then(type_decl_ref_adt_id))
                })
                .and_then(|id| self.llbc.type_by_id(id))
                .is_some_and(type_decl_is_closure_env);
        let owner_declared_gc = container_declared_gc(
            dest_ty,
            self.llbc,
            self.gc_struct_ids,
            self.immutable_fields,
            &self.raw_alloc_flavor_structs,
        );
        let fields: Vec<AggregateField> = (0..n_operands)
            .map(|i| {
                let (name, field_ty) = field_rows
                    .get(i)
                    .map(|(name, field_ty, _)| (name.clone(), field_ty.clone()))
                    .unwrap_or_else(|| {
                        (
                            majit_charon_reader::ullbc::positional_field_name(i),
                            String::new(),
                        )
                    });
                let declared_ty = field_rows.get(i).and_then(|(_, _, ty)| ty.as_ref());
                // `_names_without_voids()` (`lltype.py`) /
                // `heaptracker.py get_fielddescr_index_in`: a
                // zero-sized field occupies no storage and gets no slot,
                // so no write is generated for it. Unit `()` / unsuffixed
                // `Array` have no `__pos_N` member (`getattr(Tuple, __pos_0)`
                // raises). Never ask. A declared TyRef uses
                // `tyref_is_void_zst` as the Void answer
                // (`Struct._names_without_voids` drops a field whose
                // lowered type IS Void).
                let spelling_void = crate::codewriter::call::get_type_flag(
                    &field_ty,
                    &self.raw_alloc_flavor_structs,
                )
                .1 == majit_ir::value::Type::Void
                    || crate::front::result_exc::type_spelling_is_uninhabited(&field_ty);
                let void = declared_ty
                    .map(|ty| tyref_is_void_zst(ty, self.llbc))
                    .unwrap_or(spelling_void)
                    || ((result_owner == "Tuple" || result_owner == "Array")
                        && name.starts_with("__pos_"));
                // `InstanceRepr.setfield` / `ClassDef.get_owner`: a marked
                // variant stores an inherited field on the declaring
                // ancestor. A struct, a tuple, and an unmarked enum keep
                // the constructor's result class (`owner_root: None`).
                let owner_root = if adt_is_struct {
                    None
                } else {
                    self.exception_class_aggregate_field_owner(dest_ty, &ctor_name, &name)
                };
                // The field's TyRef is the kind source (`history.getkind`):
                // a fieldless enum is `Int`. The rendered spelling is the
                // kind source for primitives (`i64` → `Int`) when the
                // TyRef still carries a wrapper `tyref_to_value_type`
                // does not peel. `tuple_field_value_type` of an unknown
                // name is `Ref`, so `Ok(CallableKind::Builtin)`
                // (discriminant 0) would become `CONST_NULL` from the
                // spelling alone.
                let ty = match declared_ty {
                    Some(declared) => {
                        if let Some(item_ty) = scalar_fixed_array_item(declared, self.llbc) {
                            item_ty
                        } else if owner_is_closure_env {
                            adt_field_read_value_type(
                                declared,
                                declared,
                                false,
                                true,
                                owner_declared_gc,
                                self.llbc,
                                self.tombstoned_leaves,
                                self.gc_struct_ids,
                                &self.raw_alloc_flavor_structs,
                                self.struct_fields,
                            )
                        } else {
                            tyref_aggregate_field_value_type_with(
                                declared,
                                self.llbc,
                                &field_ty,
                                self.tombstoned_leaves,
                                self.gc_struct_ids,
                                &self.raw_alloc_flavor_structs,
                            )
                        }
                    }
                    None => tuple_field_value_type(&field_ty),
                };
                let skip_signed_paint = declared_ty.is_some_and(|declared| {
                    flavor_raw_pointer_class_root(
                        declared,
                        self.llbc,
                        self.tombstoned_leaves,
                        &self.raw_alloc_flavor_structs,
                    )
                    .is_some()
                        || (owner_is_closure_env
                            && tyref_is_raw_alloc_flavor_adt(declared, self.llbc))
                });
                // Error-carrier field 0 stores the inner object class
                // (`PyErrorObject`), matching `recast_error_carrier_field_store`.
                // A harvested `OBJECTPTR` field is `cast_instance_to_base_ptr`
                // at the FieldWrite (`annlowlevel.py`); a harvested `STRPTR`
                // field is `llstr`. Classify from the substituted field
                // type (the same `declared_ty` `_names_without_voids`
                // sees), never the TypeDecl TypeVar spelling. Skip the
                // instance recast so setattr sees `SomePtr`.
                let field_owner = owner_root.as_deref().unwrap_or(result_owner.as_str());
                let harvested_llptr =
                    declared_ty.and_then(|ty| self.harvested_llptr_kind(field_owner, ty));
                let list_store_root =
                    self.list_row_typed_items_store_root(field_owner, &name, declared_ty);
                AggregateField {
                    name,
                    void,
                    harvested_llptr,
                    narrow_root: if harvested_llptr.is_some() {
                        None
                    } else {
                        list_store_root
                            .or_else(|| handle_store_root.clone())
                            .or_else(|| self.error_carrier_inner_class_root(dest_ty))
                            .or_else(|| self.typed_ref_field_narrow_root(declared_ty))
                    },
                    window: declared_ty.is_some_and(|ty| tyref_is_u8_window(ty, self.llbc))
                        || majit_ir::descr::is_shared_u8_slice_spelling(&field_ty)
                        || majit_ir::descr::is_option_of_u8_window_spelling(&field_ty),
                    dyn_fat: declared_ty.is_some_and(|ty| tyref_is_fat_dyn(ty, self.llbc))
                        || crate::fat_ptr_layout::spelling_is_dyn_fat_ptr(&field_ty),
                    pair_slice: declared_ty
                        .is_some_and(|ty| tyref_pair_field_kind(ty, self.llbc).is_some()),
                    tagged_raw_option: !positional_rows
                        && declared_ty.is_some_and(|ty| {
                            tyref_is_charon_tagged_option_of_raw_ptr(ty, self.llbc)
                        }),
                    raw_u8: declared_ty.is_some_and(|ty| tyref_is_raw_u8_ptr(ty, self.llbc))
                        || field_ty == "*mut u8"
                        || field_ty == "*const u8",
                    str_value: declared_ty.is_some_and(|ty| {
                        tyref_is_by_value_alloc_string(ty, self.llbc)
                            && self.exception_disc_info_for_ty(dest_ty).is_some()
                    }),
                    list_of_str: declared_ty.is_some_and(|ty| {
                        tyref_is_by_value_vec_string(ty, self.llbc)
                            && self.exception_disc_info_for_ty(dest_ty).is_some()
                    }),
                    raw_owned_root: if self.exception_disc_info_for_ty(dest_ty).is_some() {
                        declared_ty.and_then(|ty| {
                            exception_class_raw_owned_attr(
                                ty,
                                self.llbc,
                                self.tombstoned_leaves,
                                self.gc_struct_ids,
                                &self.raw_alloc_flavor_structs,
                                no_tombstoned_leaves(),
                                self.struct_fields,
                            )
                            .map(|raw| raw.class_root)
                        })
                    } else {
                        None
                    },
                    owner_root,
                    cell_address: declared_ty.is_some_and(|ty| {
                        closure_env_field_is_cell_address(
                            tyref_is_closure_env(dest_ty, self.llbc),
                            ty,
                            self.llbc,
                        )
                        .is_some()
                    }),
                    peeled_shared_primitive: declared_ty.is_some_and(|ty| {
                        tyref_is_closure_env(dest_ty, self.llbc)
                            && tyref_shared_borrow_primitive_value(
                                ty,
                                self.llbc,
                                self.struct_fields,
                            )
                            .is_some()
                    }),
                    // `FIELDTYPE = S._flds[name]` (`LLTypeMallocRemover.flatten`).
                    // A by-value struct keeps its class identity on the
                    // `setfield` so `flowin_op` `getsubstruct` can retarget
                    // `prefix.rest` onto that stored value.
                    by_value_struct: declared_ty.and_then(|ty| {
                        tyref_by_value_struct_decl(
                            ty,
                            self.llbc,
                            self.tombstoned_leaves,
                            self.gc_struct_ids,
                            &self.raw_alloc_flavor_structs,
                            self.struct_fields,
                        )
                        .map(|nested| struct_copy_owner_keys(nested, self.tombstoned_leaves).0)
                    }),
                    option_of_rust_vec: declared_ty.is_some_and(|ty| {
                        tyref_option_of_rust_vec_item_kind(ty, self.llbc).is_some()
                    })
                        || majit_ir::rvec::option_of_rust_vec_item_kind_for_spelling(
                            &field_ty,
                            crate::layout::target_word_size(),
                        )
                        .is_some(),
                    // Same stamp as `emit_resolved_adt_field_write`:
                    // `raw_field_address_value_type` then `value_type_of`
                    // of the substituted field TyRef (`FieldDecl.ty` via
                    // `resolve_aggregate_adt`).
                    declared_value_type: declared_ty.map(|ty| {
                        let field_dest_ty = tyref_subst_bound_typevar(ty, dest_ty, self.llbc);
                        raw_field_address_value_type(
                            &field_dest_ty,
                            &field_dest_ty,
                            container_declared_gc(
                                dest_ty,
                                self.llbc,
                                self.gc_struct_ids,
                                self.immutable_fields,
                                &self.raw_alloc_flavor_structs,
                            ),
                            self.llbc,
                        )
                        .unwrap_or_else(|| self.value_type_of(&field_dest_ty))
                    }),
                    ty,
                    skip_signed_paint,
                }
            })
            .collect();
        // `lltype.py` `Struct._names_without_voids` drops a Void field;
        // stamp that drop on a Result `Ok` ctor so `result_exc` does not
        // re-parse the owner spelling.
        if ctor_name == "Ok"
            && crate::front::result_exc::result_ctor_kind(&target) == Some(false)
            && fields.first().is_some_and(|field| field.void)
        {
            target = target.with_payload_void();
        }
        intern_positional_ctor_field_kinds(
            &result_owner,
            fields
                .iter()
                .filter(|field| !field.void)
                .map(|field| (field.name.as_str(), &field.ty)),
        );
        Ok(AggregateShape::Ctor(AggregateCtor {
            target,
            result_owner,
            owner_id,
            owner_path,
            ctor_name,
            fields,
            raw: !tyref_interned_as_gc_instance(
                dest_ty,
                self.llbc,
                self.gc_struct_ids,
                &self.raw_alloc_flavor_structs,
            ) && tyref_is_raw_struct_value(dest_ty, self.llbc, self.gc_struct_ids),
        }))
    }

    /// The shape a call of the constructor function item `fd` builds, for a
    /// call whose result type is `dest_ty` (the instantiated ADT).  `None`
    /// when `fd` is not a constructor Charon synthesised, or its ADT or
    /// variant does not resolve.
    pub(in crate::front::mir) fn constructor_fn_item_shape(
        &self,
        fd: &FunDecl,
        dest_ty: &TyRef,
    ) -> Result<Option<AggregateShape>, LowerError> {
        if !fd.is_adt_constructor() {
            return Ok(None);
        }
        let dest = self
            .tyref_peel_ref_to_pointee(dest_ty)
            .unwrap_or_else(|| dest_ty.clone());
        let Some(node) =
            tyref_node(&dest, self.llbc).and_then(|n| strip_ty_indirections(n, self.llbc))
        else {
            return Ok(None);
        };
        let Some(head) = node.as_object().and_then(|obj| obj.get("Adt")).cloned() else {
            return Ok(None);
        };
        let Some(td) = head
            .as_object()
            .and_then(type_decl_ref_adt_id)
            .and_then(|id| self.llbc.type_by_id(id))
        else {
            return Ok(None);
        };
        // `rclass.py InstanceRepr.new_instance` / `setfield` use the
        // defining class's fields for initialization as well as projection.
        // Published fields retain that owner's identity across crates.
        // Charon names a tuple-variant constructor `<Enum>::<Variant>` and a
        // tuple-struct constructor `<Struct>`.
        let variant_idx = match &td.kind {
            TypeDeclKind::Enum(variants) => {
                let Some(leaf) = fd.item_meta.name_path_str().rsplit("::").next() else {
                    return Ok(None);
                };
                let Some(idx) = variants.iter().position(|v| v.name == leaf) else {
                    return Ok(None);
                };
                Some(idx)
            }
            TypeDeclKind::Struct(_) => None,
            _ => return Ok(None),
        };
        let kind = serde_json::json!({ "Adt": [head, variant_idx, null] });
        match self.aggregate_shape(&kind, &dest, fd.signature.inputs.len()) {
            Ok(shape) => Ok(Some(shape)),
            Err(LowerError::AbsentOnTarget(name)) => Err(LowerError::AbsentOnTarget(name)),
            Err(_) => Ok(None),
        }
    }

    /// A generic ADT field is a `TypeVar` on the template (`Result::Ok`'s
    /// payload is `T`). Substitute from the destination place first: it is
    /// the instantiated ADT (`Result<Vec<*mut PyObject>, PyError>`). The
    /// aggregate head is a bare `type_id`, or a `TypeDeclRef` whose
    /// `generics` are still the template TypeVars
    /// (`type_decl_ref_generics` falls back to `item_meta.instantiation()`).
    /// Left as `TypeVar`, `tuple_field_value_type` answers `Ref` while a
    /// `Vec<T>` is the raw header (`RustVecRepr.lowleveltype` is
    /// `Ptr(Struct(raw) "RustVec")`, `history.py` `getkind` `'int'`).
    pub(in crate::front::mir) fn instantiate_adt_field_ty(
        &self,
        field_ty: &TyRef,
        head: &serde_json::Value,
        dest_ty: Option<&TyRef>,
    ) -> TyRef {
        let peel_substituted = |substituted: TyRef| -> TyRef {
            // Generic arguments keep `Deduplicated` / `Value` wrappers.
            // `tyref_to_value_type` and `tyref_fieldless_enum_def` read the
            // inner `Adt` / `Scalar` node, so peel those wrappers and leave
            // a `Ref` in place (`strip_ty_indirections`).
            match tyref_node(&substituted, self.llbc)
                .and_then(|node| strip_ty_indirections(node, self.llbc))
            {
                Some(node) => TyRef::Other(node.clone().into()),
                None => substituted,
            }
        };
        let try_owner = |owner: serde_json::Value| -> Option<TyRef> {
            substitute_field_typevars(field_ty, &owner, self.llbc).map(peel_substituted)
        };
        if let Some(node) = dest_ty
            .and_then(|ty| tyref_node(ty, self.llbc))
            .and_then(|node| strip_ty_wrappers(node, self.llbc))
        {
            let adt = node.get("Adt").unwrap_or(node);
            if adt.is_object() {
                if let Some(ty) = try_owner(serde_json::json!({ "Adt": adt })) {
                    return ty;
                }
            }
        }
        if head.is_object() {
            if let Some(ty) = try_owner(serde_json::json!({ "Adt": head })) {
                return ty;
            }
        }
        clone_tyref(field_ty)
    }

    pub(in crate::front::mir) fn resolve_aggregate_adt(
        &self,
        kind: &serde_json::Value,
        dest_ty: Option<&TyRef>,
    ) -> Result<
        Option<(
            Vec<String>,
            String,
            Vec<(String, String, Option<TyRef>)>,
            majit_ir::descr::StructId,
            bool,
            Option<i64>,
        )>,
        LowerError,
    > {
        let Some(adt) = kind.as_object().and_then(|o| o.get("Adt")?.as_array()) else {
            return Ok(None);
        };
        // `AggregateKind::Adt` head: either a bare `type_id` u64 or a
        // full `TypeDeclRef` object `{"generics": …, "id": // <type_id> | "Tuple" | {"Builtin": …}}` (the object shape is
        // what Charon emits for generic-instantiated types such as
        // `Result<T, E>`).  The bare-u64 read alone made every generic
        // aggregate fall through to the `"Adt"` ctor-name fallback,
        // collapsing all such constructors onto one identity (variant +
        // owner lost).  A `"Tuple"` / builtin atom `id` has no
        // user-defined class and falls through to `None` (the
        // Tuple/Array placeholder).
        let Some(head) = adt.first() else {
            return Ok(None);
        };
        let type_id = match head.as_u64() {
            Some(id) => id,
            None => {
                let Some(id) = head.as_object().and_then(type_decl_ref_adt_id) else {
                    return Ok(None);
                };
                id
            }
        };
        let variant_idx = adt.get(1).and_then(serde_json::Value::as_u64);
        let Some(td) = self.llbc.type_by_id(type_id) else {
            return Ok(None);
        };
        let name_path = td.item_meta.name_path_str();
        let head_adt = head.as_object();
        let type_leaf = class_identity_spelling(&name_path, self.tombstoned_leaves);
        // Struct intern keys a dotted `owner_path.join(".")` path
        // (`flowspace_adapter` struct-ctor arm). Keep the crate segment
        // so that join still yields the declaration path. A crate-root
        // tombstone keeps the crate in the identity, so the prefix is
        // empty. Enum variant intern does not use this prefix: it spells
        // [`enum_ctor_class_identity`] alone (harvested `canon_base`).
        let owner_path = if name_path == type_leaf {
            Vec::new()
        } else if let Some(prefix) = name_path
            .strip_suffix(type_leaf.as_str())
            .and_then(|p| p.strip_suffix("::"))
        {
            if prefix.is_empty() {
                Vec::new()
            } else {
                prefix.split("::").map(str::to_string).collect()
            }
        } else {
            let mut segs: Vec<String> = name_path.split("::").map(str::to_string).collect();
            segs.pop();
            segs
        };
        match (&td.kind, variant_idx) {
            (TypeDeclKind::Struct(fields), None) | (TypeDeclKind::Struct(fields), Some(_)) => {
                // Substitute dest_ty / head generics so a field whose
                // declaration is a type variable (`RDict.hash_builder: S`)
                // sees `BuildHasherDefault<H>` and `_names_without_voids`
                // can drop the ZST (`rordereddict.py` has no hasher field).
                let dest_adt = dest_ty.and_then(|ty| tyref_adt_map(ty, self.llbc));
                let spelling_adt = match head_adt {
                    Some(h)
                        if !render_adt_type_args(h, self.llbc, 0, self.tombstoned_leaves)
                            .is_empty() =>
                    {
                        Some(h)
                    }
                    _ => dest_adt.or(head_adt),
                };
                let inst_args = spelling_adt
                    .map(|h| render_adt_type_args(h, self.llbc, 0, self.tombstoned_leaves))
                    .unwrap_or_default();
                // Instantiated field TyRef (`substitute_spill_typevars`):
                // `_names_without_voids` sees `BuildHasherDefault<H>`
                // on `RDict.hash_builder: S`, not the type-var `S`.
                // `concrete_instantiation_adt` prefers a fully-substituted
                // dest/head so a generic dest does not hide a concrete head.
                let intern_adt = concrete_instantiation_adt(head_adt, dest_adt, self.llbc);
                let subst = spelling_adt
                    .map(|h| adt_map_type_args(h, self.llbc))
                    .unwrap_or_default();
                let field_rows: Vec<(String, String, Option<TyRef>)> = fields
                    .iter()
                    .enumerate()
                    .map(|(i, f)| {
                        let ty = self.instantiate_adt_field_ty(&f.ty, head, dest_ty);
                        let field_ty = if inst_args.is_empty() {
                            tyref_to_ast_string(&ty, self.llbc)
                        } else {
                            substitute_field_type(
                                &ty,
                                &inst_args,
                                &subst,
                                self.llbc,
                                self.gc_struct_ids,
                                &self.raw_alloc_flavor_structs,
                                self.tombstoned_leaves,
                            )
                        };
                        (
                            f.name.clone().unwrap_or_else(|| {
                                majit_charon_reader::ullbc::positional_field_name(i)
                            }),
                            field_ty,
                            Some(ty),
                        )
                    })
                    .collect();
                let template = majit_ir::descr::StructId::from_canonical(&decl_path_for_tombstone(
                    &name_path,
                    self.tombstoned_leaves,
                ));
                // One class per instantiation (`bookkeeper.py`
                // `getuniqueclassdef`, `objectmodel.specialize`). An
                // unsuffixed template unions field annotations across
                // monomorphs (`classdesc.py` `generalize_attr`).
                //
                // The aggregate head is often a bare type_id (same as the
                // enum arm below). Prefer the destination place's
                // TypeDeclRef when the head has no type arguments.
                let inst_adt = intern_adt;
                let type_leaf = inst_adt
                    .and_then(|h| {
                        struct_instantiation_suffix(
                            &name_path,
                            h,
                            self.llbc,
                            self.tombstoned_leaves,
                        )
                    })
                    .map(|suffix| majit_ir::descr::with_instantiation_suffix(&type_leaf, &suffix))
                    .unwrap_or(type_leaf);

                Ok(Some((
                    owner_path,
                    type_leaf,
                    field_rows,
                    concrete_adt_struct_id(template, inst_adt, self.llbc, self.tombstoned_leaves),
                    true,
                    None,
                )))
            }
            (TypeDeclKind::Enum(variants), Some(idx)) => {
                let Some(v) = variants.get(idx as usize) else {
                    return Ok(None);
                };
                // A reference-payload workspace enum instantiation
                // constructs into its per-instantiation variant class
                // (`Result<Tuple>::Ok`), the same spelling the receiver
                // type projects and the discriminant narrowing mints, so
                // the constructor's `setattr` and the narrowing land on
                // one classdef per instantiation (no cross-instantiation
                // payload union).
                //
                // The aggregate head is often a bare type_id, or a
                // TypeDeclRef whose `generics` were dropped. The
                // destination place type still carries the instantiated
                // ADT (TyRef generics / `item_meta.instantiation`). Prefer
                // that TypeDeclRef when the head has no type arguments,
                // rather than intern the bare template (`Option::Some`)
                // and union every payload onto one `__pos_0`.
                //
                // Owner identity is [`enum_ctor_class_identity`] — the
                // harvested `canon_base` / `variant_canon` spelling
                // (`class_identity_spelling` plus suffix). Do not re-prefix
                // the crate: that would intern a second class for one
                // TypeDecl (`bookkeeper.py` `getuniqueclassdef(cls)`).
                let dest_adt = dest_ty.and_then(|ty| tyref_adt_map(ty, self.llbc));
                let inst_adt = concrete_instantiation_adt(head_adt, dest_adt, self.llbc);
                let suffix = inst_adt.and_then(|h| {
                    adt_head_instantiation_suffix(h, self.llbc, self.tombstoned_leaves)
                });
                let leaf =
                    enum_ctor_class_identity(&name_path, suffix.as_deref(), self.tombstoned_leaves);
                let variant_owner = vec![leaf];
                // Same dest/head substitution as the Struct arm: a field
                // whose declaration is a type variable (`Option<T>::Some`
                // `__pos_0: T`) has to see `()` / `i64` / … so
                // `_names_without_voids` can drop a ZST payload
                // (`widen_unit_return_to_void`) and a niche payload can
                // intern as the pointer word rather than the template
                // `??TypeVar`.
                let inst_args = inst_adt
                    .map(|h| render_adt_type_args(h, self.llbc, 0, self.tombstoned_leaves))
                    .unwrap_or_default();
                let subst = inst_adt
                    .map(|h| adt_map_type_args(h, self.llbc))
                    .unwrap_or_default();
                // Instantiated field type (`collect_by_value_struct_leaves`
                // `substitute_spill_typevars`): `_names_without_voids` sees
                // a user ZST via `tyref_is_void_zst`, not the type-var `T`.
                let owner_node = dest_ty
                    .and_then(|ty| tyref_node(ty, self.llbc))
                    .and_then(|n| strip_ty_wrappers(n, self.llbc));
                let field_rows: Vec<(String, String, Option<TyRef>)> = v
                    .fields
                    .iter()
                    .enumerate()
                    .map(|(i, f)| {
                        let ty = self.instantiate_adt_field_ty(&f.ty, head, dest_ty);
                        let field_ty = if inst_args.is_empty() {
                            tyref_to_ast_string(&ty, self.llbc)
                        } else {
                            substitute_field_type(
                                &ty,
                                &inst_args,
                                &subst,
                                self.llbc,
                                self.gc_struct_ids,
                                &self.raw_alloc_flavor_structs,
                                self.tombstoned_leaves,
                            )
                        };
                        let declared_ty = owner_node
                            .and_then(|owner| substitute_spill_typevars(&f.ty, owner, self.llbc))
                            .unwrap_or_else(|| clone_tyref(&f.ty));
                        (
                            f.name.clone().unwrap_or_else(|| {
                                majit_charon_reader::ullbc::positional_field_name(i)
                            }),
                            field_ty,
                            Some(declared_ty),
                        )
                    })
                    .collect();
                let template = majit_ir::descr::StructId::from_canonical(&format!(
                    "{}::{}",
                    decl_path_for_tombstone(&name_path, self.tombstoned_leaves),
                    v.name
                ));
                let vsid =
                    concrete_adt_struct_id(template, inst_adt, self.llbc, self.tombstoned_leaves);
                ensure_enum_variant_instance_layout(
                    self.llbc,
                    td,
                    idx as usize,
                    &inst_args,
                    inst_adt,
                    vsid,
                    self.tombstoned_leaves,
                    self.gc_struct_ids,
                    &self.raw_alloc_flavor_structs,
                    &self.struct_layouts,
                )?;
                Ok(Some((
                    variant_owner,
                    v.name.clone(),
                    field_rows,
                    vsid,
                    false,
                    Some(idx as i64),
                )))
            }
            _ => Ok(None),
        }
    }

    /// Integer width/sign class of the single type argument of `head` when
    /// `head` names `type_path` (`core::ops::range::Range` / `RangeInclusive`)
    /// over an integer scalar.  `Some((narrow, unsigned))`: `narrow` is true
    /// when the element is narrower than 64 bits; `unsigned` is true for an
    /// unsigned integer element. Threaded to `RangeSiteKind::Inclusive` next
    /// to `narrow`; do not re-derive signedness from path names later.
    pub(in crate::front::mir) fn int_range_head_narrow(
        &self,
        head: &serde_json::Map<String, serde_json::Value>,
        type_path: &str,
    ) -> Option<(bool, bool)> {
        let is_match = type_decl_ref_adt_id(head)
            .and_then(|id| self.llbc.type_by_id(id))
            .is_some_and(|td| td.item_meta.name_path_str() == type_path);
        if !is_match {
            return None;
        }
        let lit = type_decl_ref_generics(head, self.llbc)
            .and_then(|g| g.as_object())
            .and_then(|g| g.get("types"))
            .and_then(|t| t.as_array())
            .and_then(|t| t.first())
            .and_then(|n| strip_ty_wrappers(n, self.llbc))
            .and_then(|e| e.as_object())
            .and_then(|m| m.get("Scalar"))
            .and_then(|l| l.as_object())?;
        let int = lit.get("Integer").and_then(serde_json::Value::as_object)?;
        match (
            int.get("Signed").and_then(serde_json::Value::as_str),
            int.get("Unsigned").and_then(serde_json::Value::as_str),
        ) {
            (Some("I8" | "I16" | "I32"), _) => Some((true, false)),
            (_, Some("U8" | "U16" | "U32")) => Some((true, true)),
            (Some("I64" | "Isize"), _) => Some((false, false)),
            (_, Some("U64" | "Usize")) => Some((false, true)),
            _ => None,
        }
    }

    /// `Some((narrow, unsigned))` when the `AggregateKind::Adt` head
    /// constructs an exclusive int `Range { start, end }` whose element type
    /// is an integer that fits a machine word (anything but `i128` /
    /// `u128`) — the `for _ in a..b` shape `front::range_iter` diverts to
    /// the orthodox `range()` builtin. The TypeDecl is the two-field struct
    /// (alias peeled). A Charon head that is a bare type_id still resolves;
    /// the element then comes from the dest `TyRef` or the decl
    /// instantiation, and its class is the wide signed one, which the
    /// `.rev()` underflow gate declines.
    pub(in crate::front::mir) fn aggregate_head_int_range(
        &self,
        kind: &serde_json::Value,
        dest_ty: &TyRef,
    ) -> Option<(bool, bool)> {
        let head = kind
            .as_object()
            .and_then(|m| m.get("Adt"))
            .and_then(|v| v.as_array())
            .and_then(|a| a.first())?;
        let type_id = head
            .as_u64()
            .or_else(|| head.as_object().and_then(type_decl_ref_adt_id));
        let td = type_id.and_then(|id| self.llbc.type_by_id(id))?;
        if !type_decl_is_exclusive_range(td, self.llbc) {
            return None;
        }
        if let Some(head) = head.as_object()
            && let Some(int) = type_decl_ref_generics(head, self.llbc)
                .and_then(|g| g.as_object())
                .and_then(|g| g.get("types"))
                .and_then(|t| t.as_array())
                .and_then(|t| t.first())
                .and_then(|n| strip_ty_wrappers(n, self.llbc))
                .and_then(|e| e.as_object())
                .and_then(|m| m.get("Scalar"))
                .and_then(|l| l.get("Integer"))
                .and_then(|l| l.as_object())
        {
            return self
                .int_range_head_narrow(head, "core::ops::range::Range")
                .or_else(|| integer_scalar_is_word_int(Some(int)).then_some((false, false)));
        }
        (tyref_adt_element_is_word_int(dest_ty, self.llbc)
            || type_decl_instantiation_element_is_word_int(td, self.llbc))
        .then_some((false, false))
    }

    /// The `TypeDeclRef` (`{"id", "generics", "builtin"}`) of a field
    /// projection's base type, behind the dedup / hash-cons indirections.
    pub(in crate::front::mir) fn field_base_adt<'s>(
        &'s self,
        base_ty: &'s TyRef,
    ) -> Option<&'s serde_json::Map<String, serde_json::Value>> {
        // Type aliases are transparent: `IdentityDictStorage` is
        // `RDict<IdentityKey, PyObjectRef, RandomState>`, and the field
        // descr is keyed by that instantiated STRUCT
        // (`descr.py` `get_field_descr`). Peel after stripping `&` so a
        // borrowed alias still projects the aliased ADT's generics.
        let node = strip_ty_wrappers(tyref_node(base_ty, self.llbc)?, self.llbc)?;
        type_node_peel_aliases(node, self.llbc)?
            .as_object()?
            .get("Adt")?
            .as_object()
    }

    /// Field-base Adt, also peeling one `RawPtr`. `(*p).f` is Deref+Adt;
    /// `p.f` on `*mut Block` is the pointee Adt (`strip_ty_wrappers`
    /// does not peel `RawPtr`).
    fn flexible_gcarray_field_base_adt<'s>(
        &'s self,
        base_ty: &'s TyRef,
    ) -> Option<&'s serde_json::Map<String, serde_json::Value>> {
        if let Some(adt) = self.field_base_adt(base_ty) {
            return Some(adt);
        }
        let node = tyref_node(base_ty, self.llbc)?;
        let stripped = strip_ty_wrappers(node, self.llbc)?;
        let pointee = type_node_raw_ptr_pointee(stripped, self.llbc)?;
        strip_ty_wrappers(pointee, self.llbc)?
            .as_object()?
            .get("Adt")?
            .as_object()
    }

    /// ARRAY identity for a `GcArray` length-header read
    /// (`ll_fixed_length` / `arraylen_gc`). The header is the offset-0
    /// integer word of a declared two-field `{integer, [T; 0]}` wrapper
    /// (`lltype.py` `GcArray`). A `GcStruct` with `_arrayfld` keeps
    /// prefix fields (`Struct.__init__`); those reads stay `getattr`.
    /// Shape alone is not enough: an ordinary two-field struct is not
    /// a `GcArray`.
    pub(in crate::front::mir) fn flexible_gcarray_header_array_type_id(
        &self,
        base_ty: &TyRef,
        payload: &serde_json::Value,
    ) -> Result<Option<String>, LowerError> {
        let Some((variant_idx, field_idx)) = indexed_field_parts(payload) else {
            return Ok(None);
        };
        if variant_idx.is_some() {
            return Ok(None);
        }
        let offset = self.struct_field_offset_from_payload(base_ty, payload)?;
        let is_length_header = match offset {
            Some(0) => true,
            Some(_) => false,
            None => field_idx == 0,
        };
        if !is_length_header {
            return Ok(None);
        }
        let Some(type_id) = self
            .flexible_gcarray_field_base_adt(base_ty)
            .and_then(type_decl_ref_adt_id)
        else {
            return Ok(None);
        };
        let Some(td) = self.llbc.type_by_id(type_id) else {
            return Ok(None);
        };
        if !self.type_decl_is_declared_gc(td) {
            return Ok(None);
        }
        let Some(fields) = type_decl_struct_fields(td, self.llbc) else {
            return Ok(None);
        };
        if fields.len() != 2 {
            return Ok(None);
        }
        let Some(last) = fields.last() else {
            return Ok(None);
        };
        let last_spelling = tyref_to_field_layout_string(
            &last.ty,
            self.llbc,
            self.gc_struct_ids,
            &self.raw_alloc_flavor_structs,
            self.struct_fields,
        );
        let Some((item, 0)) = shaped_array_parts(&last_spelling) else {
            return Ok(None);
        };
        let Some(header) = fields.get(field_idx) else {
            return Ok(None);
        };
        if !tyref_is_integer_scalar(&header.ty, self.llbc) {
            return Ok(None);
        }
        Ok(Some(flexible_gcarray_array_type_id(item)))
    }

    fn type_decl_is_declared_gc(&self, td: &TypeDecl) -> bool {
        struct_id_is_declared_gc(
            self.gc_struct_ids,
            super::struct_id_for_type_decl(td),
            td.item_meta.name_path_stripped(),
        )
    }

    /// ITEM of a declared two-field `{integer, scalar [T; 0]}` wrapper
    /// (`TypedItemsBlock`). The translated value is the GcArray itself
    /// (`rlist.py` `ll_fixed_items`). Requires a declared `GcType`; the
    /// two-field shape is not enough. ITEM follows
    /// [`crate::annotator::bookkeeper::flexible_gcarray_primitive_item`].
    ///
    /// A foreign-crate Opaque TypeDecl has no fields in this artefact; the
    /// defining crate's rows reach `struct_fields` through
    /// `absorb_struct_field_registry`.
    pub(in crate::front::mir) fn tyref_scalar_flexible_gcarray_item(
        &self,
        ty: &TyRef,
    ) -> Option<crate::translator::rtyper::lltypesystem::lltype::LowLevelType> {
        let from_type_decl = (|| {
            let adt = self.flexible_gcarray_field_base_adt(ty)?;
            let type_id = type_decl_ref_adt_id(adt)?;
            let td = self.llbc.type_by_id(type_id)?;
            if !self.type_decl_is_declared_gc(td) {
                return None;
            }
            let fields = type_decl_struct_fields(td, self.llbc)?;
            if fields.len() != 2 {
                return None;
            }
            if !tyref_is_integer_scalar(&fields[0].ty, self.llbc) {
                return None;
            }
            let last = fields.last()?;
            let last_spelling = tyref_to_field_layout_string(
                &last.ty,
                self.llbc,
                self.gc_struct_ids,
                &self.raw_alloc_flavor_structs,
                self.struct_fields,
            );
            crate::annotator::bookkeeper::flexible_gcarray_primitive_item(&last_spelling)
        })();
        from_type_decl.or_else(|| {
            let root = tyref_class_root_with(ty, self.llbc, self.tombstoned_leaves)?;
            let (_, items_ty) = crate::annotator::bookkeeper::gcarray_wrapper_items_field(
                &root,
                self.struct_fields,
            )?;
            crate::annotator::bookkeeper::flexible_gcarray_primitive_item(&items_ty)
        })
    }

    /// Two-field `{integer, scalar [T; 0]}` wrapper (`TypedItemsBlock`).
    /// The translated value is the GcArray itself (`ll_fixed_items`).
    /// Requires a declared `GcType`; the two-field shape is not enough.
    pub(in crate::front::mir) fn tyref_is_scalar_flexible_gcarray(&self, ty: &TyRef) -> bool {
        self.tyref_scalar_flexible_gcarray_item(ty).is_some()
    }

    /// Resolve a `Field` projection `[variant, index]` off the place whose
    /// type is `base_ty`.  The projection names only the variant and the
    /// field index; the owning ADT, with the generic arguments of this use,
    /// is the base place's type.
    ///
    /// For a struct the owner_root is the LLBC TypeDecl's leaf name
    /// (`PyFrame` from `pyre_interpreter::pyframe::PyFrame`) so the
    /// downstream `struct_fields` registry resolves with the same leaf
    /// key.  For an enum the read is a variant downcast, so the
    /// owner_root is the variant-qualified `{enum_leaf}::{variant}` key
    /// (the variant subclass carries its own fields at the exact
    /// per-variant offset).
    /// `STRUCT._immutable_field(name)` for an owner named by its
    /// `FieldDescriptor::owner_root` spelling.
    pub(in crate::front::mir) fn owner_path_field_declared_immutable(
        &self,
        owner_root: &str,
        field_name: &str,
    ) -> bool {
        harvest_immutable_fields_for_owner_root(owner_root, self.immutable_fields)
            .is_some_and(|fields| fields.iter().any(|(name, _)| name == field_name))
    }

    pub(in crate::front::mir) fn resolve_adt_field(
        &self,
        base_ty: &TyRef,
        payload: &serde_json::Value,
    ) -> Result<
        Option<(
            String,
            String,
            TyRef,
            Option<majit_ir::descr::StructId>,
            Option<(u32, u32)>,
        )>,
        LowerError,
    > {
        let Some((variant_idx, field_idx)) = indexed_field_parts(payload) else {
            return Ok(None);
        };
        let host_index = host_field_index(variant_idx, field_idx);
        let Some(head) = self.field_base_adt(base_ty) else {
            return Ok(None);
        };
        // Same dest/head choice as `resolve_aggregate_adt`: the place type
        // still carries use-site generics when alias peel / a bare TypeDeclRef
        // dropped them (`ItemMeta::instantiation`, `getinstancerepr`).
        let dest_adt = tyref_adt_map(base_ty, self.llbc);
        let inst_adt = concrete_instantiation_adt(Some(head), dest_adt, self.llbc);
        let Some(type_id) = type_decl_ref_adt_id(head) else {
            return Ok(None);
        };
        let Some(td) = self.llbc.type_by_id(type_id) else {
            return Ok(None);
        };
        // The full `name_path()` is in hand here, so mint the owning
        // type's object-identity token from the crate-stripped qualified
        // path (`module::Type` / `module::Enum::Variant`) — the same key
        // the layout layer is registered under. `owner_id` carries the
        // collision-free identity for the layout layer.
        let name_path = td.item_meta.name_path_str();
        // `owner_root` is the annotation-side class identity (crate-stripped
        // `module::Type`): a reference-payload workspace enum instantiation
        // reads its field off the per-instantiation variant class
        // (`option::Option<Tuple>::Some` / `result::Result<Tuple>::Ok`),
        // matching the receiver / constructor projection. `owner_id` is the
        // independent layout-side identity and preserves every concrete type
        // argument, including primitive payloads for which the annotator does
        // not split classdefs.
        // Duplicate-leaf hardening drops the shared `closure` /
        // `closure#N` alias from the field registry. Field reads of a
        // capture key the env with [`closure_env_class_identity`] — the
        // same spelling [`tyref_input_class_root`] intern's. Identify by
        // `TypeDeclSrc::Closure`.
        let owner_base = class_identity_spelling(&name_path, self.tombstoned_leaves);
        let owner_root = if type_decl_is_closure_env(td) {
            closure_env_class_identity(td, self.tombstoned_leaves)
        } else {
            match inst_adt.and_then(|adt| {
                adt_head_instantiation_suffix(adt, self.llbc, self.tombstoned_leaves)
            }) {
                Some(suffix) => majit_ir::descr::with_instantiation_suffix(&owner_base, &suffix),
                None => match struct_instantiation_suffix(
                    &name_path,
                    inst_adt.unwrap_or(head),
                    self.llbc,
                    self.tombstoned_leaves,
                ) {
                    Some(suffix) => {
                        majit_ir::descr::with_instantiation_suffix(&owner_base, &suffix)
                    }
                    None => owner_base,
                },
            }
        };
        if variant_idx.is_none()
            && let Some(fields) = type_decl_struct_fields(td, self.llbc)
        {
            // `type Alias = Struct<…>` is transparent: `field_base_adt`
            // already peeled to the aliased ADT, so `owner_id` is the
            // instance STRUCT (`descr.py` `get_field_descr`).
            let Some(f) = fields.get(field_idx) else {
                return Ok(None);
            };
            let name = f
                .name
                .clone()
                .unwrap_or_else(|| majit_charon_reader::ullbc::positional_field_name(field_idx));
            let ty = tyref_subst_bound_typevar(&f.ty, base_ty, self.llbc);
            let template = majit_ir::descr::StructId::from_canonical(&decl_path_for_tombstone(
                &name_path,
                self.tombstoned_leaves,
            ));
            let owner_id = Some(concrete_adt_struct_id(
                template,
                inst_adt,
                self.llbc,
                self.tombstoned_leaves,
            ));
            return Ok(Some((owner_root, name, ty, owner_id, host_index)));
        }
        match (&td.kind, variant_idx) {
            (TypeDeclKind::Enum(variants), Some(vidx)) => {
                let Some(variant) = variants.get(vidx as usize) else {
                    return Ok(None);
                };
                let Some(f) = variant.fields.get(field_idx) else {
                    return Ok(None);
                };
                let name = f.name.clone().unwrap_or_else(|| {
                    majit_charon_reader::ullbc::positional_field_name(field_idx)
                });
                let ty = tyref_subst_bound_typevar(&f.ty, base_ty, self.llbc);
                if let Some(class_name) =
                    self.exception_class_attr_owner(&name_path, variants, &variant.name, &name)
                {
                    return Ok(Some((class_name, name, ty, None, host_index)));
                }
                // owner_root = the variant subclass `{enum_leaf}::{variant}`
                // — the read resolves the variant's own field at its exact
                // enum-relative offset (`variant_layouts[vidx].field_offsets`,
                // registered under this key).  The downcast statically fixes
                // the variant.
                let variant_owner = format!("{owner_root}::{}", variant.name);
                let template = majit_ir::descr::StructId::from_canonical(&format!(
                    "{}::{}",
                    decl_path_for_tombstone(&name_path, self.tombstoned_leaves),
                    variant.name
                ));
                let owner_id =
                    concrete_adt_struct_id(template, inst_adt, self.llbc, self.tombstoned_leaves);
                let inst_args = inst_adt
                    .map(|adt| render_adt_type_args(adt, self.llbc, 0, self.tombstoned_leaves))
                    .unwrap_or_default();
                ensure_enum_variant_instance_layout(
                    self.llbc,
                    td,
                    vidx as usize,
                    &inst_args,
                    inst_adt,
                    owner_id,
                    self.tombstoned_leaves,
                    self.gc_struct_ids,
                    &self.raw_alloc_flavor_structs,
                    &self.struct_layouts,
                )?;
                Ok(Some((variant_owner, name, ty, Some(owner_id), host_index)))
            }
            _ => Ok(None),
        }
    }

    /// Marked-enum discriminant table for `ty`, or `None` when `ty` is
    /// not that enum. Fieldless enums stay the tag integer.
    pub(in crate::front::mir) fn exception_disc_info_for_ty(
        &self,
        ty: &TyRef,
    ) -> Option<ExceptionDiscInfo> {
        if tyref_is_fieldless_enum_free(ty, self.llbc)
            || tyref_is_borrowed_fieldless_enum_free(ty, self.llbc)
            || !tyref_is_enum_free(ty, self.llbc)
        {
            return None;
        }
        let path = adt_path_of_tyref(ty, self.llbc)?;
        let canon = strip_crate_prefix(&path);
        let hint =
            exception_class_hint_for_paths(llbc_exception_class_hints(self.llbc), &path, &canon)?;
        let node = tyref_node(ty, self.llbc).and_then(|node| strip_ty_wrappers(node, self.llbc))?;
        let id = adt_node_def_id(node)?;
        let td = self.llbc.type_by_id(id)?;
        let TypeDeclKind::Enum(variants) = &td.kind else {
            return None;
        };
        let mut by_discr = Vec::new();
        for variant in variants {
            if let Some(discr) = variant.discriminant_i64() {
                by_discr.push((discr, variant.name.clone()));
            }
        }
        let enum_name = crate::front::llbc_hints::exception_class_leaf(&hint.enum_path);
        let parent_of = crate::front::llbc_hints::parse_exception_class_overrides(
            enum_name,
            &hint.overrides,
            &hint.variants,
        );
        Some(ExceptionDiscInfo {
            enum_path: hint.enum_path.clone(),
            by_discr,
            parent_of,
        })
    }

    /// Farthest declaring ancestor, same walk as registration.
    ///
    /// [`crate::front::llbc_hints::exception_class_field_owner`] continues
    /// through a parent that does not declare the field.
    /// `ClassDef.get_owner` (`classdesc.py`) returns the class in
    /// `getmro()` that holds the attr; after `_generalize_attr` that
    /// class is the topmost declarer. No declarer names this variant's
    /// own class. `None` when the enum is not marked.
    fn exception_class_attr_owner(
        &self,
        name_path: &str,
        variants: &[majit_charon_reader::ullbc::VariantDecl],
        variant: &str,
        field: &str,
    ) -> Option<String> {
        let canon = strip_crate_prefix(name_path);
        let hint = exception_class_hint_for_paths(
            llbc_exception_class_hints(self.llbc),
            name_path,
            &canon,
        )?;
        let enum_name = crate::front::llbc_hints::exception_class_leaf(&hint.enum_path);
        let links = crate::front::llbc_hints::parse_exception_class_overrides(
            enum_name,
            &hint.overrides,
            &hint.variants,
        );
        let owner =
            crate::front::llbc_hints::exception_class_field_owner(&links, variant, |name| {
                variants.iter().any(|candidate| {
                    candidate.name == name
                        && candidate
                            .fields
                            .iter()
                            .enumerate()
                            .any(|(index, field_decl)| {
                                let spelling = field_decl.name.clone().unwrap_or_else(|| {
                                    majit_charon_reader::ullbc::positional_field_name(index)
                                });
                                spelling == field
                            })
                })
            });
        Some(crate::front::llbc_hints::exception_class_key(
            &hint.enum_path,
            Some(owner),
        ))
    }
    /// Layout word of a named copy-scalar field, from the owner's LLBC
    /// layout. `fielddescrof` takes Parent / Layout first; this word is
    /// the empty-CallControl fallback (`resolve_field_layout` ScalarWord).
    /// Kind classifiers do not read it.
    pub(in crate::front::mir) fn llbc_scalar_field_word(
        &self,
        base_ty: &TyRef,
        host_index: Option<(u32, u32)>,
        field_ty: &TyRef,
        place_ty: &TyRef,
    ) -> Option<crate::model::ScalarFieldWord> {
        let (variant_idx, field_idx) = host_index?;
        let head = self.field_base_adt(base_ty)?;
        let type_id = type_decl_ref_adt_id(head)?;
        let td = self.llbc.type_by_id(type_id)?;
        let target = std::env::var("TARGET").unwrap_or_default();
        let layout = harvest_layout_for_target(td, self.llbc, &target)?;
        let offset = usize::try_from(layout.field_offset(
            usize::try_from(variant_idx).ok()?,
            usize::try_from(field_idx).ok()?,
        )?)
        .ok()?;
        let place = tyref_node(place_ty, self.llbc)
            .and_then(|n| strip_ty_indirections(n, self.llbc))
            .or_else(|| {
                tyref_node(field_ty, self.llbc).and_then(|n| strip_ty_indirections(n, self.llbc))
            })?;
        let (ty, size, signed) = if json_ty_is_copy_scalar(place, self.llbc) {
            json_ty_raw_store_descr(place, self.llbc, self.gc_struct_ids)?
        } else {
            fieldless_enum_raw_store_descr(place_ty, self.llbc)
                .ok()
                .flatten()
                .or_else(|| {
                    fieldless_enum_raw_store_descr(field_ty, self.llbc)
                        .ok()
                        .flatten()
                })?
        };
        let width = match (&ty, signed, size) {
            (ValueType::Int, true, 1 | 2 | 4 | 8) => crate::model::ScalarFieldWidth::Signed,
            (ValueType::Int | ValueType::Unsigned, false, 1 | 2 | 4 | 8) => {
                crate::model::ScalarFieldWidth::Unsigned
            }
            (ValueType::Float, _, 8) => crate::model::ScalarFieldWidth::Float,
            _ => return None,
        };
        Some(crate::model::ScalarFieldWord {
            offset,
            size,
            width,
        })
    }

    /// Declaring class of field `field` on enum variant `variant`, when
    /// `dest_ty` is that marked enum.
    ///
    /// Peels `dest_ty` the same way [`Self::exception_disc_info_for_ty`]
    /// does, then reuses [`Self::exception_class_attr_owner`]. The result
    /// is the class key, including when the declarer is `variant` itself.
    /// `None` when `dest_ty` is not this enum or the enum is unmarked.
    fn exception_class_aggregate_field_owner(
        &self,
        dest_ty: &TyRef,
        variant: &str,
        field: &str,
    ) -> Option<String> {
        let node =
            tyref_node(dest_ty, self.llbc).and_then(|node| strip_ty_wrappers(node, self.llbc))?;
        let id = adt_node_def_id(node)?;
        let td = self.llbc.type_by_id(id)?;
        let TypeDeclKind::Enum(variants) = &td.kind else {
            return None;
        };
        if !variants.iter().any(|candidate| candidate.name == variant) {
            return None;
        }
        self.exception_class_attr_owner(td.item_meta.name_path_str(), variants, variant, field)
    }

    /// Scalar field of an opaque dependency struct.
    ///
    /// The declaration keeps a layout and drops the field list, so
    /// [`Self::resolve_adt_field`] returns `None`. A copy scalar of one,
    /// two, four, or eight bytes still has a byte offset. Pointer fields
    /// stay on the alias: their place type is a reference, not a scalar.
    /// `i128` / `u128` / `f32` have no word-sized field load.
    pub(in crate::front::mir) fn opaque_scalar_field(
        &self,
        base_ty: &TyRef,
        place_ty: &TyRef,
        payload: &serde_json::Value,
    ) -> Result<Option<(String, String, ValueType, crate::model::ScalarFieldWord)>, LowerError>
    {
        let Some((variant_idx, field_idx)) = indexed_field_parts(payload) else {
            return Ok(None);
        };
        if variant_idx.is_some() {
            return Ok(None);
        }
        let Some(head) = self.field_base_adt(base_ty) else {
            return Ok(None);
        };
        let Some(type_id) = type_decl_ref_adt_id(head) else {
            return Ok(None);
        };
        let Some(td) = self.llbc.type_by_id(type_id) else {
            return Ok(None);
        };
        if !matches!(td.kind, TypeDeclKind::Opaque) {
            return Ok(None);
        }
        let target = std::env::var("TARGET").unwrap_or_default();
        let Some(layout) = td.layout_for_target(self.llbc, &target)? else {
            return Ok(None);
        };
        if layout.variant_layouts.len() != 1 || layout.discriminant_offset().is_some() {
            return Ok(None);
        }
        let Some(offset) = layout
            .struct_field_offset(field_idx)
            .and_then(|off| usize::try_from(off).ok())
        else {
            return Ok(None);
        };
        let Some(place) =
            tyref_node(place_ty, self.llbc).and_then(|node| strip_ty_indirections(node, self.llbc))
        else {
            return Ok(None);
        };
        // A fieldless (C-like) enum is the discriminant integer — RPython
        // has no enum type — including when the defining crate is Opaque
        // here.  Leaving the projection to collapse onto the parent struct
        // makes `eq` compare that instance with a `ConstInt` tag
        // (`pair(rtype_eq) not implemented for (InstanceRepr, IntegerRepr)`).
        let (ty, size, signed) = if json_ty_is_copy_scalar(place, self.llbc) {
            let Some(descr) = json_ty_raw_store_descr(place, self.llbc, self.gc_struct_ids) else {
                return Ok(None);
            };
            descr
        } else {
            let Some(descr) = fieldless_enum_raw_store_descr(place_ty, self.llbc)? else {
                return Ok(None);
            };
            descr
        };
        let width = match (&ty, signed, size) {
            (ValueType::Int, true, 1 | 2 | 4 | 8) => crate::model::ScalarFieldWidth::Signed,
            (ValueType::Int | ValueType::Unsigned, false, 1 | 2 | 4 | 8) => {
                crate::model::ScalarFieldWidth::Unsigned
            }
            (ValueType::Float, _, 8) => crate::model::ScalarFieldWidth::Float,
            _ => return Ok(None),
        };
        let owner = td.item_meta.name_path();
        if owner.is_empty() {
            return Ok(None);
        }
        let name = self.struct_fields.map_or_else(
            || format!("__pos_{field_idx}"),
            |reg| opaque_struct_field_name(&owner, field_idx, reg),
        );
        Ok(Some((
            owner,
            name,
            ty,
            crate::model::ScalarFieldWord {
                offset,
                size,
                width,
            },
        )))
    }

    /// Decode an inline-Field `dyn Trait` call operand into the
    /// `(trait_root, method_name)` pair carried as the `family_key` of the
    /// [`OpKind::IndirectCall`] this lowers to.  `rpbc::lower_indirect_calls`
    /// consumes that key to attach the same `c_graphs` PBC family
    /// `FunctionReprBase.call` appends, then clears it.
    ///
    /// The inline dispatch reads the method fn-ptr straight out of the
    /// receiver's vtable — the operand's terminal projection is
    /// `Field[Adt(vtable_id), slot]` off `(*recv).vtable`, where the
    /// vtable type is the `<Trait>::{vtable}` struct and the slot field
    /// is named `method_<name>`.  Returns `None` for any other operand
    /// shape (the one-hop `Option<fn-ptr>` deref and `call_once` closure
    /// shims are bare locals / non-`Field[Adt]` projections), which keeps
    /// those on the synthetic `__dyn_call` path.
    pub(in crate::front::mir) fn dyn_indirect_target(
        &self,
        dyn_operand: &Operand,
    ) -> Result<Option<(String, String)>, LowerError> {
        let place = match dyn_operand {
            Operand::Copy(p) | Operand::Move(p) => p,
            Operand::Const(_) => return Ok(None),
        };
        let PlaceKind::Projection(base, elem) = &place.kind else {
            return Ok(None);
        };
        let ProjectionElem::Tagged(v) = elem else {
            return Ok(None);
        };
        let Some(field_payload) = v.as_object().and_then(|m| m.get("Field")) else {
            return Ok(None);
        };
        // The terminal container must be an `Adt` (the vtable struct).
        let Some(vtable_id) = self.field_base_adt(&base.ty).and_then(type_decl_ref_adt_id) else {
            return Ok(None);
        };
        // `resolve_adt_field` names the slot `method_<name>`; strip the
        // prefix for the trait method leaf.
        let Some((_owner, field_name, _ty, _id, _)) =
            self.resolve_adt_field(&base.ty, field_payload)?
        else {
            return Ok(None);
        };
        let Some(method_name) = field_name.strip_prefix("method_").map(str::to_string) else {
            return Ok(None);
        };
        // The vtable type is spelled `<path>::<Trait>::{vtable}`; the
        // trait_root the family lookup keys on is the bare trait leaf
        // (matching `register_trait_method`, which registers under
        // `SemanticFunction.trait_root` = the trait's leaf name).
        let Some(vtable_path) = self
            .llbc
            .type_by_id(vtable_id)
            .map(|td| td.item_meta.name_path_str())
        else {
            return Ok(None);
        };
        let trait_path = vtable_path
            .strip_suffix("::{vtable}")
            .unwrap_or(&vtable_path);
        let Some(trait_root) = trait_path.rsplit("::").next().map(str::to_string) else {
            return Ok(None);
        };
        Ok(Some((trait_root, method_name)))
    }

    /// Decode a Dynamic call through a struct FnPtr field into the
    /// `(struct_path, field)` pair carried as `family_key`.
    ///
    /// `ClassRepr.getclsfield` then `FunctionReprBase.call` is an
    /// `indirect_call` with `c_graphs` the closed set of FunDefs assigned
    /// to that field (`descs = list(s_pbc.descriptions)`). A field whose
    /// harvested family is empty is a runtime-installed pointer and stays
    /// on the residual path.
    pub(in crate::front::mir) fn fnptr_struct_field_target(
        &self,
        dyn_operand: &Operand,
    ) -> Option<(String, String)> {
        let place = operand_place(dyn_operand)?;
        super::fnptr_struct_field_target(self.llbc, self.body, place)
    }

    /// The unwrapped ADT body `Value` a [`TyRef`] resolves to, following
    /// `Deduplicated` / `Value` wrapper layers.  The returned
    /// object carries the `{"Adt": {"id": …, "generics": …}}` shape both
    /// [`inline_adt_def_id`] and [`adt_head_instantiation_suffix`] decode.
    /// `None` for non-ADT shapes.
    pub(in crate::front::mir) fn tyref_adt_body<'t>(
        &self,
        ty: &'t TyRef,
    ) -> Option<&'t serde_json::Value>
    where
        'a: 't,
    {
        let mut v = self.tyref_body(ty)?;
        loop {
            let obj = v.as_object()?;
            if let Some(id) = obj.get("Deduplicated").and_then(serde_json::Value::as_u64) {
                v = self.llbc.dedup_body(id)?;
                continue;
            }
            if let Some(arr) = obj.get("Value").and_then(serde_json::Value::as_array)
                && arr.len() == 2
            {
                v = &arr[1];
                continue;
            }
            break;
        }
        Some(v)
    }

    /// The canonical owner of a prebuilt ref whose declared type is a known
    /// struct. Mirrors Bookkeeper.immutablevalue's SomeInstance classification
    /// and InstanceRepr.convert_const_exact's per-instance representation.
    /// Field-bearing instances need the same owner as zero-field ones.
    ///
    /// Opaque declarations do not prove the pointed-to layout. In particular,
    /// the OnceLock globals used to initialize Python singletons — Opaque
    /// or Struct — have refs that identify the initialized Python objects,
    /// not the OnceLock containers (`bookkeeper.immutablevalue`). Keep
    /// those on their existing raw-ref path so `get_or_init` still aliases
    /// to the registered object.
    ///
    /// The name is crate-stripped ([`strip_crate_prefix`]) so it matches
    /// the canonical `module::Leaf` spelling every other classdef path keys
    /// on (`STRUCT_ORIGIN_REGISTRY` / `canonical_struct_name`, the struct
    /// field registry, and the `register_trait_family` impl subclasses).
    /// The raw `name_path()` carries the crate segment (`pyre_object::…`),
    /// which `canonical_struct_name` passes through verbatim, minting a
    /// SEPARATE `ClassDef` from the trait-family subclass — so the singleton
    /// instance would have no `basedef` and two sibling strategy singletons
    /// (`EmptyDictStrategy` / `EmptyKwargsDictStrategy`) `commonbase` to
    /// nothing at a `mergeinputargs` join (`UnionError: no common base`).
    pub(in crate::front::mir) fn refs_static_struct_root(&self, ty: &TyRef) -> Option<String> {
        let v = self.tyref_adt_body(ty)?;
        let def_id = inline_adt_def_id(v)?;
        let td = self.llbc.type_by_id(def_id)?;
        if td.published_struct_copy {
            return None;
        }
        let path = td.item_meta.name_path_str();
        if path_ends_with_segments(&path, "sync::once_lock::OnceLock") {
            return None;
        }
        // `rclass.py getgcflavor` of `_alloc_flavor_ = "raw"` is a raw
        // STRUCT address, not a GC `SomeInstance`. Wrapping it here
        // would bank `gil.py GILThreadLocals.gil_ready` as a GCREF.
        if crate::front::llbc_hints::alloc_flavor_raw_contains(
            &self.raw_alloc_flavor_structs,
            &path,
        ) {
            return None;
        }
        match &td.kind {
            TypeDeclKind::Struct(_) => Some(strip_crate_prefix(&path)),
            _ => None,
        }
    }

    /// Class root of `OnceLock<T>`'s payload `T` when `T` is a STRUCT.
    /// A refs-keyed OnceLock is the initialized memo (`cache.py`
    /// `Cache.getorbuild`); `immutablevalue` of a prebuilt instance is
    /// `SomeInstance(getuniqueclassdef(cls))` (`bookkeeper.py
    /// Bookkeeper.immutablevalue` / `rclass.py InstanceRepr.convert_const`).
    /// Scalar payloads (`OnceLock<usize>` / `OnceLock<bool>`) have no
    /// class root and keep the Address stamp.
    ///
    /// The root is the instantiated spelling ordinary value/input
    /// lowering uses for `T`: [`tyref_std_cell_class_root`] for a
    /// layout-present cell, [`tyref_class_root_with`] otherwise.
    /// `InstanceRepr.convert_const` converts with the object's actual
    /// class.
    pub(in crate::front::mir) fn oncelock_payload_struct_root(&self, ty: &TyRef) -> Option<String> {
        if !tyref_is_oncelock(ty, self.llbc) {
            return None;
        }
        let payload = tyref_adt_generics_type_arg(ty, 0, self.llbc)?;
        let _ = self.refs_static_struct_root(&payload)?;
        tyref_std_cell_class_root(
            &payload,
            self.llbc,
            self.tombstoned_leaves,
            self.struct_fields,
        )
        .or_else(|| tyref_class_root_with(&payload, self.llbc, self.tombstoned_leaves))
    }

    /// Class root of a harvested `_alloc_flavor_ = "raw"` STRUCT static
    /// (`rclass.py getgcflavor` / `bookkeeper.immutablevalue`). A
    /// `static mut` place is often `*mut STRUCT`; peel one pointer like
    /// [`tyref_is_raw_alloc_flavor`].
    pub(in crate::front::mir) fn raw_flavor_static_struct_root(
        &self,
        ty: &TyRef,
    ) -> Option<String> {
        if !tyref_is_raw_alloc_flavor(ty, self.llbc, &self.raw_alloc_flavor_structs) {
            return None;
        }
        let node = tyref_node(ty, self.llbc).and_then(|n| strip_ty_indirections(n, self.llbc))?;
        let pointee_cow;
        let adt = if flavor_raw_adt_node(node, self.llbc, &self.raw_alloc_flavor_structs) {
            node
        } else {
            pointee_cow = one_level_pointer_pointee(node, self.llbc)?;
            let p = strip_ty_indirections(pointee_cow.as_ref(), self.llbc)?;
            if !flavor_raw_adt_node(p, self.llbc, &self.raw_alloc_flavor_structs) {
                return None;
            }
            p
        };
        let def_id = adt_node_def_id(adt)?;
        let td = self.llbc.type_by_id(def_id)?;
        if td.published_struct_copy {
            return None;
        }
        match &td.kind {
            TypeDeclKind::Struct(_) => Some(td.item_meta.name_path_stripped().to_string()),
            _ => None,
        }
    }

    /// The per-instantiation classdef root of the ADT a [`TyRef`]
    /// resolves to: the fully-qualified `name_path()` plus the `<…>`
    /// instantiation suffix ([`adt_head_instantiation_suffix`]) when the
    /// ADT is a reference-payload enum whose args all split.  This is the
    /// same spelling the receiver-type ([`adt_node_class_root_with`]),
    /// constructor ([`resolve_aggregate_adt`]) and field-read
    /// ([`resolve_adt_field`]) sites project, so a `Discriminant` read
    /// keys the SAME per-instantiation base class the constructor wrote
    /// (`Option<Result<…>>` rather than the bare `Option`) and the
    /// discriminant narrowing mints matching variant subclasses.  Bare
    /// leaf (no suffix) for non-enum / primitive-payload heads.  `None`
    /// for non-ADT shapes.
    pub(in crate::front::mir) fn tyref_adt_class_root(&self, ty: &TyRef) -> Option<String> {
        let v = self.tyref_adt_body(ty)?;
        let def_id = inline_adt_def_id(v)?;
        let name_path = self.llbc.type_by_id(def_id)?.item_meta.name_path();
        let adt = v.as_object()?.get("Adt")?.as_object()?;
        match adt_head_instantiation_suffix(adt, self.llbc, self.tombstoned_leaves) {
            Some(suffix) => Some(majit_ir::descr::with_instantiation_suffix(
                &name_path, &suffix,
            )),
            None => match struct_instantiation_suffix(
                &name_path,
                adt,
                self.llbc,
                self.tombstoned_leaves,
            ) {
                Some(suffix) => Some(majit_ir::descr::with_instantiation_suffix(
                    &name_path, &suffix,
                )),
                None => Some(name_path),
            },
        }
    }

    /// Concrete physical-layout identity of an ADT type. Unlike
    /// [`Self::tyref_adt_class_root`], this always preserves generic arguments:
    /// annotator class splitting is selective, while Rust monomorphization is
    /// not. A `type T = Struct<…>` alias peels to that instance STRUCT.
    pub(in crate::front::mir) fn tyref_adt_layout_id(
        &self,
        ty: &TyRef,
    ) -> Option<majit_ir::descr::StructId> {
        let value = self.tyref_adt_body(ty)?;
        let peeled = type_node_peel_aliases(value, self.llbc)?;
        let def_id = inline_adt_def_id(peeled)?;
        let name_path = self.llbc.type_by_id(def_id)?.item_meta.name_path_str();
        let template = majit_ir::descr::StructId::from_canonical(&decl_path_for_tombstone(
            &name_path,
            self.tombstoned_leaves,
        ));
        let adt = peeled.as_object()?.get("Adt")?.as_object();
        Some(concrete_adt_struct_id(
            template,
            adt,
            self.llbc,
            self.tombstoned_leaves,
        ))
    }

    /// `true` when `ty` resolves to a FIELDLESS enum whose discriminant
    /// tag sits at the value's base (byte 0).  Mirrors the
    /// [`Lowering::tyref_adt_name_path`] resolution (dedup / hash-consed
    /// bodies), then checks the enum layout's tag position.  The
    /// `Discriminant` lowering folds the tag read of such an inline enum
    /// field directly into the container at the field offset: a
    /// fieldless enum's whole value IS the tag, so reading the field's
    /// bytes (sized to the enum at `disc_ty` above) yields the
    /// discriminant.  A data-carrying enum or a non-zero tag offset is
    /// rejected so the read never picks up variant payload bytes.
    pub(in crate::front::mir) fn inline_fieldless_enum_field_tag0(
        &self,
        ty: &TyRef,
    ) -> Result<bool, LowerError> {
        let Some(mut v) = self.tyref_body(ty) else {
            return Ok(false);
        };
        loop {
            let Some(obj) = v.as_object() else {
                return Ok(false);
            };
            if let Some(id) = obj.get("Deduplicated").and_then(serde_json::Value::as_u64) {
                let Some(next) = self.llbc.dedup_body(id) else {
                    return Ok(false);
                };
                v = next;
                continue;
            }
            if let Some(arr) = obj.get("Value").and_then(serde_json::Value::as_array)
                && arr.len() == 2
            {
                v = &arr[1];
                continue;
            }
            break;
        }
        let Some(def_id) = inline_adt_def_id(v) else {
            return Ok(false);
        };
        let Some(td) = self.llbc.type_by_id(def_id) else {
            return Ok(false);
        };
        let target = std::env::var("TARGET").unwrap_or_default();
        Ok(type_decl_is_fieldless_enum(td, self.llbc)
            && td
                .layout_for_target(self.llbc, &target)?
                .and_then(|l| l.discriminant_offset())
                == Some(0))
    }

    /// The resolved JSON body of a [`TyRef`], following the dedup
    /// table.  Two `TyRef`s denote the same type iff their bodies are
    /// structurally equal (the dedup table only dedupes identical
    /// bodies, so mixed inline/dedup spellings still compare equal).
    pub(in crate::front::mir) fn tyref_body<'t>(
        &self,
        ty: &'t TyRef,
    ) -> Option<&'t serde_json::Value>
    where
        'a: 't,
    {
        match ty {
            TyRef::Inline { value: (_, v) } => Some(v.as_ref()),
            TyRef::Other(v) => Some(v.as_ref()),
            TyRef::Dedup { id } => self.llbc.dedup_body(*id),
        }
    }

    /// Bit width and unsignedness of a literal integer `TyRef`.
    /// `I128` / `U128` stay `None` so the 128-bit carrier is left alone.
    ///
    /// `Isize` / `Usize` are the pointer width, not the i64 box. A 4-byte
    /// pointer is 32 bits so `as usize` truncates (`jtransform.py`
    /// `_int_to_int_cast` when `size2 < sizeof(Signed)`).
    pub(in crate::front::mir) fn literal_int_width(&self, ty: &TyRef) -> Option<(u32, bool)> {
        let word_bytes = crate::layout::target_word_size();
        if let Some(atom) = self.tyref_literal_uint_atom(ty) {
            let bits = crate::front::checked_arith_uint::literal_int_atom_bits(atom, word_bytes)?;
            return Some((bits, true));
        }
        if let Some(atom) = self.tyref_literal_int_atom(ty) {
            let bits = crate::front::checked_arith_uint::literal_int_atom_bits(atom, word_bytes)?;
            return Some((bits, false));
        }
        None
    }

    /// `jtransform.py` `_int_to_int_cast` / `rewrite_op_cast_primitive`.
    /// A word-sized target is an identity retype (`r_uint` / `intmask`).
    /// A narrower unsigned target is `int_and` with the low-byte mask; a
    /// narrower signed target is `int_signext(v, nbytes)`.
    pub(in crate::front::mir) fn materialize_int_cast(
        &mut self,
        mir_bb: usize,
        src: (u32, bool),
        dst: (u32, bool),
        arg: Variable,
    ) -> Option<(Option<OpKind>, Variable)> {
        let action = int_cast_action(src.0, src.1, dst.0, dst.1)?;
        let bb_id = self.emit_bb(mir_bb);
        Some(match action {
            IntCastAction::Alias => (None, arg),
            IntCastAction::RUint => {
                let (kind, res) = signedness_retype_op(&mut self.graph, arg, false);
                (Some(kind), res)
            }
            IntCastAction::IntMask => {
                let (kind, res) = signedness_retype_op(&mut self.graph, arg, true);
                (Some(kind), res)
            }
            IntCastAction::And(mask) => {
                let mask_var = self
                    .graph
                    .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                    result: Some(mask_var.clone()),
                    kind: OpKind::ConstUInt(mask),
                });
                let res = self
                    .graph
                    .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                (
                    Some(OpKind::BinOp {
                        op: "and".to_string(),
                        lhs: arg,
                        rhs: mask_var,
                        result_ty: ValueType::Unsigned,
                    }),
                    res,
                )
            }
            IntCastAction::SignExt(nbytes) => {
                let width = self
                    .graph
                    .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                    result: Some(width.clone()),
                    kind: OpKind::ConstInt(nbytes),
                });
                let res = self
                    .graph
                    .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
                (
                    Some(OpKind::BinOp {
                        op: "signext".to_string(),
                        lhs: arg,
                        rhs: width,
                        result_ty: ValueType::Int,
                    }),
                    res,
                )
            }
        })
    }

    /// The `UInt` width atom (`"U8"` / `"U32"` / `"Usize"` …) of a
    /// scalar-typed [`TyRef`], `None` for any non-`UInt` shape.
    pub(in crate::front::mir) fn tyref_literal_uint_atom<'t>(
        &self,
        ty: &'t TyRef,
    ) -> Option<&'t str>
    where
        'a: 't,
    {
        let value = match ty {
            TyRef::Inline { value: (_, v) } => v,
            TyRef::Other(v) => v,
            TyRef::Dedup { id } => self.llbc.dedup_body(*id)?,
        };
        value
            .as_object()?
            .get("Scalar")?
            .as_object()?
            .get("Integer")?
            .as_object()?
            .get("Unsigned")?
            .as_str()
    }

    /// The variant-qualified owner key `{owner}::{variant}` for the
    /// SUCCESS variant a tagged-pair `__pos_0` payload belongs to
    /// (`Option::Some` at disc 1, `Result::Ok` at disc 0).
    ///
    /// Resolution prefers the variant carrying the declared discriminant.
    /// When that is absent, the variant at `disc` as a source index is
    /// next: `Result::Ok` / `Option::None` occupy 0, `Result::Err` /
    /// `Option::Some` occupy 1. A unit Ok (`Result<(), E>`) has no
    /// payload field, so jumping to the sole payload-carrying sibling
    /// would attribute Err's `__pos_0` to Ok and merge Tuple ∪ OsError
    /// (`result_exc` `unit_ok`, `exceptiontransform.py`).
    ///
    /// For a niche-optimised layout where even the index is out of
    /// range, it falls back to the SOLE payload-carrying variant — the
    /// `__pos_0` payload belongs to it by definition, never to the empty
    /// `None`/`Err` sibling or the enum root (whose only field after the
    /// base/variant split is `__discriminant`).  Resolving to the variant
    /// keeps the write owner in agreement with the variant-qualified
    /// read owner (`resolve_adt_field`).  `None` only when `td` is not
    /// an enum or no single payload variant can be identified.
    pub(in crate::front::mir) fn tagged_pair_payload_owner(
        td: &TypeDecl,
        owner: &str,
        disc: i64,
    ) -> Option<String> {
        let TypeDeclKind::Enum(variants) = &td.kind else {
            return None;
        };
        let v = variants
            .iter()
            .find(|v| v.discriminant_i64() == Some(disc))
            .or_else(|| {
                let idx = usize::try_from(disc).ok()?;
                variants.get(idx)
            })
            .or_else(|| {
                let mut payload_variants = variants.iter().filter(|v| !v.fields.is_empty());
                match (payload_variants.next(), payload_variants.next()) {
                    (Some(only), None) => Some(only),
                    _ => None,
                }
            })?;
        Some(format!("{owner}::{}", v.name))
    }

    /// The `Int` width atom (`"I8"` / `"I32"` / `"Isize"` …) of a
    /// signed-integer literal type, mirroring [`tyref_literal_uint_atom`]
    /// for the `{"Scalar": {"Integer": {"Signed": "Isize"}}}` shell.  `None` for any
    /// non-signed-literal type.
    pub(in crate::front::mir) fn tyref_literal_int_atom<'t>(&self, ty: &'t TyRef) -> Option<&'t str>
    where
        'a: 't,
    {
        self.tyref_literal_atom(ty, "Int")
    }

    /// The `Float` width atom (`"F32"` / `"F64"`) of a float literal type.
    /// `None` for any non-float-literal type.
    pub(in crate::front::mir) fn tyref_literal_float_atom<'t>(
        &self,
        ty: &'t TyRef,
    ) -> Option<&'t str>
    where
        'a: 't,
    {
        self.tyref_literal_atom(ty, "Float")
    }

    pub(in crate::front::mir) fn tyref_literal_atom<'t>(
        &self,
        ty: &'t TyRef,
        kind: &str,
    ) -> Option<&'t str>
    where
        'a: 't,
    {
        let value = match ty {
            TyRef::Inline { value: (_, v) } => v,
            TyRef::Other(v) => v,
            TyRef::Dedup { id } => self.llbc.dedup_body(*id)?,
        };
        let scalar = value.as_object()?.get("Scalar")?.as_object()?;
        if kind == "Float" {
            return scalar.get("Float").and_then(serde_json::Value::as_str);
        }
        let sign = if kind == "Int" { "Signed" } else { "Unsigned" };
        scalar.get("Integer")?.as_object()?.get(sign)?.as_str()
    }

    /// Shared tail for the decomposed checked-arithmetic /
    /// infallible-conversion call lowerings: write `disc` and
    /// `payload` into the destination `Option`/`Result` local as a
    /// synthetic aggregate — the same transparent-ctor + `FieldWrite`
    /// chain [`Rvalue::Aggregate`] emits — then bind the destination
    /// local and close the block toward the call's success target.
    ///
    /// This is temporary MIR input for TaggedPairAggregateSite. `finish`
    /// replaces the entire tail with concrete variant construction before
    /// simplification/annotation; a runtime tag requires a branch, not an
    /// enum-base instance carrying subclass fields. Deferring the split until
    /// then preserves lower_framestate's original MIR-successor mapping.
    ///
    /// **Precondition on the caller.** Every caller fails with no live payload —
    /// `Option::None` carries none, and `i32::try_from`'s
    /// `TryFromIntError(())` is the unit. A caller with live failure data must
    /// provide a constructor for that data rather than reuse this tail.
    #[expect(
        clippy::too_many_arguments,
        reason = "The parameter order mirrors the corresponding RPython translation routine; grouping arguments into a Rust-only context object would obscure line-by-line parity and ownership"
    )]
    pub(in crate::front::mir) fn emit_tagged_pair_aggregate(
        &mut self,
        mir_bb: usize,
        owner: &str,
        payload_owner: &str,
        disc: Variable,
        payload: Variable,
        dest_local: usize,
        target: usize,
    ) -> Result<(), LowerError> {
        self.emit_tagged_pair_aggregate_typed(
            mir_bb,
            owner,
            payload_owner,
            disc,
            payload,
            ValueType::Int,
            dest_local,
            target,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "The parameter order mirrors the corresponding RPython translation routine; grouping arguments into a Rust-only context object would obscure line-by-line parity and ownership"
    )]
    pub(in crate::front::mir) fn emit_tagged_pair_aggregate_typed(
        &mut self,
        mir_bb: usize,
        owner: &str,
        payload_owner: &str,
        disc: Variable,
        payload: Variable,
        payload_ty: ValueType,
        dest_local: usize,
        target: usize,
    ) -> Result<(), LowerError> {
        let bb_id = self.emit_bb(mir_bb);
        let operation_index = self.graph.block(bb_id).operations.len();
        let mut owner_path = crate::model::split_qualified_path(owner);
        let ctor_name = owner_path.pop().unwrap_or_default();
        let ctor_target = if owner_path.is_empty() {
            CallTarget::synthetic_transparent_ctor(ctor_name.clone())
        } else {
            CallTarget::synthetic_transparent_ctor_with_owner(owner_path, ctor_name)
        };
        let res = self
            .graph
            .alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
        let dest_ty = self.mir_local_ty(dest_local);
        let variant_ids = match dest_ty.as_ref() {
            Some(ty) if crate::front::result_exc::tyref_is_option(ty, self.llbc) => [
                self.stamp_variant_vsid(ty, "None")?,
                self.stamp_variant_vsid(ty, "Some")?,
            ],
            Some(ty) => [
                self.stamp_variant_vsid(ty, "Ok")?,
                self.stamp_variant_vsid(ty, "Err")?,
            ],
            None => [None, None],
        };
        self.tagged_pair_aggregate_sites
            .push(TaggedPairAggregateSite {
                block: bb_id,
                operation_index,
                result: res.clone(),
                owner: owner.to_string(),
                payload_owner: payload_owner.to_string(),
                disc: disc.clone(),
                payload: payload.clone(),
                payload_ty: payload_ty.clone(),
                variant_ids,
            });
        self.graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(res.clone()),
            kind: OpKind::Call {
                target: ctor_target,
                args: Vec::new(),
                // Temporary native carrier only. `finish` consumes this
                // recorded tail before any annotator or codewriter sees it;
                // each replacement constructor has its actual variant type.
                result_ty: ValueType::Ref(Some(payload_owner.to_string())),
            },
        });
        // The `__discriminant` tag is always an `i64` (matching the
        // `Rvalue::Discriminant` `FieldRead` and field registration).
        // The success payload keeps the producer's actual low-level type:
        // integer for checked arithmetic / widening, string for the
        // `Wtf8::as_str` validity decomposition.  `__discriminant` keys the
        // root (tag offset 0); `__pos_0` keys the success variant so its exact
        // offset and type match the read.
        let success_vsid = if payload_owner.ends_with("::Some") {
            variant_ids[1]
        } else {
            variant_ids[0]
        };
        for (name, value, field_owner, ty, owner_id) in [
            (
                "__discriminant",
                disc,
                owner,
                ValueType::Int,
                variant_ids[0].or(variant_ids[1]),
            ),
            ("__pos_0", payload, payload_owner, payload_ty, success_vsid),
        ] {
            self.graph.block_mut(bb_id).operations.push(SpaceOperation {
                result: None,
                kind: OpKind::FieldWrite {
                    base: res.clone(),
                    field: crate::model::FieldDescriptor {
                        name: name.to_string(),
                        owner_root: Some(field_owner.to_string()),
                        owner_id: owner_id
                            .or_else(|| struct_id_from_enum_owner_spelling(field_owner)),
                        base_is_deref: None,
                        taken_by_address: false,
                        inline_vec: false,
                        vec_part: None,
                        owner_declared_gc: None,
                        owner_typeptr_hint: false,
                        host_index: None,
                        scalar_word: None,
                    },
                    value: LinkArg::Value(value),
                    ty,
                },
            });
        }
        self.local_var[dest_local] = Some(LocalValue::One(res));
        let target_bb = self.block_id[target];
        let link_args = self.edge_args(mir_bb, target)?;
        self.graph.set_goto(bb_id, target_bb, link_args);
        Ok(())
    }
}

/// Canonicalise a Charon `BinaryOp` tag (PascalCase + JSON-tagged
/// variants) to the RPython-style snake_case label the codewriter
/// expects.  After this the assembler's `op_kind_to_opname` reaches the
/// already-wired `int_{label}` / `ptr_{label}` keys instead of inventing
/// `int_AddChecked` / `int_BitAnd` shapes that have no blackhole handler.
///
/// Mapping reflects RPython's `jtransform` / `rint` /  `rptr` rewrites:
///   - `Add` / `Sub` / `Mul` plain → `add`/`sub`/`mul` (wrapping arith).
///   - `*Checked` variants → `*_ovf` (overflow-guarded arith, paired
///     with `guard_no_overflow` downstream).
///   - Shift `*Wrap` / `*Checked` collapse onto the canonical
///     `lshift`/`rshift` (RPython treats them identically because
///     shifts cannot overflow into a different repr).
///   - `BitAnd` / `BitOr` / `BitXor` → `and`/`or`/`xor` to match
///     `blackhole.py` canonical bitwise opnames.
///   - Comparisons `Eq` / `Ne` / `Lt` / `Le` / `Gt` / `Ge` pass through
///     as lowercase; the assembler later branches on operand kind
///     (`ii` → `int_eq`, `rr` → `ptr_eq`, …).
pub(in crate::front::mir) fn binop_label(v: &serde_json::Value) -> Result<String, LowerError> {
    if let Some(s) = v.as_str() {
        return Ok(canonical_binop_label(s, None));
    }
    if let Some(obj) = v.as_object()
        && let Some((k, payload)) = obj.iter().next()
    {
        let suffix = match payload {
            serde_json::Value::String(s) => Some(s.as_str()),
            _ => None,
        };
        return Ok(canonical_binop_label(k, suffix));
    }
    Err(LowerError::Schema(format!(
        "BinaryOp op label has unexpected shape: {v}"
    )))
}

/// `true` when a `Rvalue::UnaryOp` op payload is a `Cast` (the JSON
/// object `{"Cast": ..}`) rather than `Neg` / `Not`. Same-bank casts
/// alias the operand; a same-width signedness flip emits
/// `OpKind::UnaryOp` `cast_int_to_uint` / `cast_uint_to_int`.
pub(in crate::front::mir) fn unary_op_is_cast(v: &serde_json::Value) -> bool {
    v.as_object()
        .and_then(|o| o.keys().next())
        .is_some_and(|k| k == "Cast")
}

/// Charon's `UnaryOp` tag → canonical RPython unary opname.  Plain
/// atoms (`"Neg"`, `"Not"`) share `binop_label`'s mapping; tagged
/// `{"Cast": {...}}` payloads encode the dest-only CastKind and
/// project onto `cast_int_to_float` / `cast_float_to_int` /
/// `cast_int_to_ptr` / `cast_ptr_to_int` per `blackhole.py bhimpl_cast_ptr_to_int`.
/// Cast shapes the JIT models as identity (RawPtr→RawPtr, Unsize)
/// collapse to `same_as` so the assembler emits the per-kind copy op
/// instead of an unwired `int_unary.*` shape. Same-width Scalar
/// Int↔UInt is `cast_int_to_uint` / `cast_uint_to_int` in the UnaryOp
/// Cast arm (`rint.py` `IntegerRepr.convert_from_to`).
pub(in crate::front::mir) fn unary_op_label(v: &serde_json::Value) -> Result<String, LowerError> {
    if let Some(s) = v.as_str() {
        return Ok(canonical_binop_label(s, None));
    }
    let Some(obj) = v.as_object() else {
        return Err(LowerError::Schema(format!(
            "UnaryOp op label has unexpected shape: {v}"
        )));
    };
    let Some((tag, payload)) = obj.iter().next() else {
        return Err(LowerError::Schema("UnaryOp object is empty".into()));
    };
    match tag.as_str() {
        "Cast" => Ok(cast_label_from_payload(payload)),
        _ => {
            let suffix = payload.as_str();
            Ok(canonical_binop_label(tag, suffix))
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(in crate::front::mir) enum IntCastAction {
    Alias,
    RUint,
    IntMask,
    And(u64),
    SignExt(i64),
}

pub(in crate::front::mir) fn integer_bounds(bits: u32, unsigned: bool) -> (i128, i128) {
    if unsigned {
        (0, (1i128 << bits) - 1)
    } else {
        let half = 1i128 << (bits - 1);
        (-half, half - 1)
    }
}

/// `jtransform.py` `_int_to_int_cast`. `None` for a width the word-sized
/// JIT carrier does not narrow (128-bit).
///
/// The comparison word is the Int box (`Value::Int(i64)`), 64 bits on every
/// target, not the pointer width: on wasm32 an `i64 -> u32` still has to
/// mask and a `u32 -> i32` still has to sign-extend inside that box.
pub(in crate::front::mir) fn int_cast_action(
    src_bits: u32,
    src_unsigned: bool,
    dst_bits: u32,
    dst_unsigned: bool,
) -> Option<IntCastAction> {
    let word_bits = i64::BITS;
    if src_bits == 0 || dst_bits == 0 || src_bits > word_bits || dst_bits > word_bits {
        return None;
    }
    if dst_bits == word_bits {
        return Some(if src_unsigned == dst_unsigned {
            IntCastAction::Alias
        } else if dst_unsigned {
            IntCastAction::RUint
        } else {
            IntCastAction::IntMask
        });
    }
    let (min1, max1) = integer_bounds(src_bits, src_unsigned);
    let (min2, max2) = integer_bounds(dst_bits, dst_unsigned);
    if min2 <= min1 && max1 <= max2 {
        return Some(if src_unsigned == dst_unsigned {
            IntCastAction::Alias
        } else if dst_unsigned {
            IntCastAction::RUint
        } else {
            IntCastAction::IntMask
        });
    }
    if dst_unsigned {
        let mask = if dst_bits == 64 {
            u64::MAX
        } else {
            (1u64 << dst_bits) - 1
        };
        Some(IntCastAction::And(mask))
    } else {
        Some(IntCastAction::SignExt(i64::from(dst_bits / 8)))
    }
}

/// Translate a Charon `CastKind` JSON payload into a canonical RPython
/// cast opname.  Dest-only `Scalar(Float)` drives `cast_int_to_float`;
/// the float-to-int reverse is recovered from the assign destination in
/// the UnaryOp Cast arm.  Ptr casts go through
/// `bhimpl_cast_{int_to_ptr,ptr_to_int}`.  Same-repr casts (RawPtr→RawPtr,
/// Unsize) are JIT-no-ops → `same_as` (the assembler's per-kind copy
/// fallback). Dest-only Scalar integer stays `same_as` here because the
/// payload has no source type; the UnaryOp Cast arm rewrites a
/// same-width signedness flip to `cast_int_to_uint` /
/// `cast_uint_to_int` (`rint.py` `IntegerRepr.convert_from_to`).
/// `jtransform.py` `Transformer.rewrite_op_cast_int_to_uint` /
/// `rewrite_op_cast_uint_to_int` (`pass`) drop those ops.  Variants the
/// JIT does not model remain identifiable in the unwired diagnostic via
/// the lower-cased default.
pub(in crate::front::mir) fn cast_label_from_payload(payload: &serde_json::Value) -> String {
    let Some(obj) = payload.as_object() else {
        return "same_as".into();
    };
    let Some((kind, inner)) = obj.iter().next() else {
        return "same_as".into();
    };
    match kind.as_str() {
        // Dest-only `CastKind::Scalar(ScalarTy)` — int↔float crossings
        // surface as the canonical RPython cast opnames. A non-float dest
        // is `same_as` here (no source type). Same-width Signed↔Unsigned
        // is `cast_int_to_uint` / `cast_uint_to_int` in the UnaryOp Cast
        // arm (`IntegerRepr.convert_from_to`).
        "Scalar" => {
            // Dest-only `CastKind::Scalar(ScalarTy)`. Int↔float uses the
            // destination: a float dest is `cast_int_to_float`; a float
            // source with an integer dest is recovered from the assign
            // destination in the UnaryOp Cast arm.
            if scalar_is_float(inner) {
                "cast_int_to_float".into()
            } else {
                "same_as".into()
            }
        }
        // `RawPtr(Ty)` — pointer-to-pointer reinterpret; same i64
        // machine repr, so the JIT copies through `same_as`.
        "RawPtr" => "same_as".into(),
        // `Unsize` produces a fat pointer at the source level; the JIT
        // models the array head as a single Ref so this is a no-op.
        "Unsize" => "same_as".into(),
        // `FnPtr` / `Transmute` / `VTable*` etc. — preserve a stable
        // identifier so the unwired diagnostic surfaces the shape.
        _ => kind.to_lowercase(),
    }
}

/// `true` for the Charon `CastKind::RawPtr` payload (atom or
/// single-key object form) — the pointer-to-pointer reinterpret
/// `expr as *const T` / `as *mut T`.
pub(in crate::front::mir) fn cast_kind_is_raw_ptr(kind: &serde_json::Value) -> bool {
    kind.as_str() == Some("RawPtr") || kind.as_object().is_some_and(|o| o.contains_key("RawPtr"))
}

/// `true` for Charon `CastKind::Scalar` — dest-only
/// `{"Cast": {"Scalar": …}}` or a bare `{"Scalar": …}` payload.
pub(in crate::front::mir) fn cast_kind_is_scalar(op: &serde_json::Value) -> bool {
    op.get("Cast").and_then(|cast| cast.get("Scalar")).is_some() || op.get("Scalar").is_some()
}

/// Word-sized Signed ↔ Unsigned retype (`rint.py`
/// `IntegerRepr.convert_from_to`). `jtransform.py`
/// `Transformer.rewrite_op_cast_int_to_uint` /
/// `rewrite_op_cast_uint_to_int` (`pass`) drop the op.
pub(in crate::front::mir) fn same_width_signedness_cast_label(
    src_unsigned: bool,
    dst_unsigned: bool,
) -> Option<&'static str> {
    if src_unsigned == dst_unsigned {
        None
    } else if dst_unsigned {
        Some("cast_int_to_uint")
    } else {
        Some("cast_uint_to_int")
    }
}

pub(in crate::front::mir) fn scalar_is_float(v: &serde_json::Value) -> bool {
    if let Some(s) = v.as_str() {
        return matches!(s, "F32" | "F64");
    }
    if let Some(obj) = v.as_object()
        && obj.contains_key("Float")
    {
        return true;
    }
    false
}

pub(in crate::front::mir) fn canonical_binop_label(tag: &str, subkind: Option<&str>) -> String {
    // Charon emits `*Checked` (Rust debug-mode trap-on-overflow) and
    // `*Wrap` (release-mode wrapping) variants either as single
    // PascalCase atoms (`"AddChecked"`, `"ShrWrap"`) or as tagged
    // objects (`{"Add": "Checked"}`); both forms collapse onto the
    // plain RPython opname because the JIT does not model Rust's
    // debug-trap semantics — overflow guarding belongs to the
    // optimizer / `guard_no_overflow` level (`pure.rs:int_add_ovf`)
    // and is not emitted from MIR rvalues.
    match (tag, subkind) {
        // Arithmetic (atomic + tagged).
        ("Add" | "AddChecked" | "AddWrap", _) => "add".into(),
        ("Sub" | "SubChecked" | "SubWrap", _) => "sub".into(),
        ("Mul" | "MulChecked" | "MulWrap", _) => "mul".into(),
        ("Div", _) => "floordiv".into(),
        ("Rem", _) => "mod".into(),
        // Bitwise.  The canonical pyre labels carry the `bit` prefix so
        // `codewriter::jtransform` (`bitand`/`bitor`/`bitxor` arm) and
        // the rtyper adapter `normalize_binop_name` (`bitand`->`and_`,
        // `bitor`->`or_`, `bitxor`->`xor`) recognise them.  Bare `and`/`or`
        // are reserved for short-circuit control flow, which never reaches
        // here: rustc lowers `&&`/`||` to branches before charon.
        ("BitAnd", _) => "bitand".into(),
        ("BitOr", _) => "bitor".into(),
        ("BitXor", _) => "bitxor".into(),
        // Shifts.
        ("Shl" | "ShlChecked" | "ShlWrap", _) => "lshift".into(),
        ("Shr" | "ShrChecked" | "ShrWrap", _) => "rshift".into(),
        // Comparisons.
        ("Eq", _) => "eq".into(),
        ("Ne", _) => "ne".into(),
        ("Lt", _) => "lt".into(),
        ("Le", _) => "le".into(),
        ("Gt", _) => "gt".into(),
        ("Ge", _) => "ge".into(),
        // Unary tags surface here through `Rvalue::UnaryOp`.
        ("Neg", _) => "neg".into(),
        ("Not", _) => "invert".into(),
        // Default: lower-case the tag + subkind so unknown shapes
        // remain identifiable in `unwired` diagnostics.
        _ => match subkind {
            Some(s) => format!("{}_{}", tag.to_lowercase(), s.to_lowercase()),
            None => tag.to_lowercase(),
        },
    }
}

/// Small literal `[T; N]` Repeat is `rffi.CFixedArray` initialisation
/// (`CConfig.in6_addr.s6_addr` is N=16): unroll as `Rvalue::Aggregate` of
/// an Array with N copies of the fill. A larger or non-literal count is
/// `rlist.py` `ll_alloc_and_set` (`__array_repeat(fill, count)`), which
/// fills a resizable list rather than emitting N setattr's here.
/// Object `[W_Root; N]` (`interp_deque.py` `Block.data = [None] * BLOCKLEN`)
/// is that list helper: unrolling it as an Array ctor intern's a
/// classdef-less instance that `mergeinputargs` cannot join with List
/// (`binaryop.py` has `pairtype(SomeList, SomeList)` and `obj.noneify()`,
/// not List ∪ Instance).
const SHAPED_REPEAT_UNROLL_LIMIT: u64 = 64;

/// Literal length of a shaped `[T; N]` Repeat that unrolls as Aggregate.
/// Uses [`tyref_raw_array_parts`] (the Array node's length), not the
/// `Array<T;N>` owner spelling. Item must be a non-pointer-width scalar
/// ([`scalar_fixed_array_item`]): `rffi.CFixedArray` of bytes / 16-32-bit
/// ints / floats. A pointer-width `[usize; N]` of `w_none()` stays
/// `__array_repeat`.
fn shaped_repeat_unroll_len(dest_ty: &TyRef, llbc: &Llbc) -> Option<u64> {
    let (_, n) = tyref_raw_array_parts(dest_ty, llbc)?;
    if n == 0 || n > SHAPED_REPEAT_UNROLL_LIMIT {
        return None;
    }
    scalar_fixed_array_item(dest_ty, llbc)?;
    tyref_positional_aggregate_root(dest_ty, llbc)?;
    Some(n)
}

/// Best-effort name for an [`Rvalue::Aggregate`]'s constructor, used as
/// the [`CallTarget::SyntheticTransparentCtor::name`] string.  Shape is
/// either an enum-tag object (`{"Adt": {...}}`, `{"Tuple": null}`,
/// `{"Array": null}`) or a bare string.  We project a stable label per
/// kind so debug output is readable; the codewriter does not yet route
/// on these names.
pub(in crate::front::mir) fn aggregate_ctor_name(kind: &serde_json::Value) -> String {
    if let Some(s) = kind.as_str() {
        return s.to_string();
    }
    if let Some(obj) = kind.as_object() {
        // `{"Adt": [{"id": N, "builtin": "Tuple"}, ...]}` — an aggregate
        // of a builtin container rather than a nominal ADT.  Name the
        // placeholder after the builtin tag so every tuple site shares one
        // spelling; the wrapper key "Adt" would mint a fresh same-named
        // class per site (the adapter's bare-leaf arm does not intern), and
        // two `()` values meeting at a join then fail to union ("RPython
        // cannot unify instances with no common base class").
        if let Some(builtin) = obj
            .get("Adt")
            .and_then(serde_json::Value::as_array)
            .and_then(|arr| arr.first())
            .and_then(type_decl_ref_builtin)
        {
            return builtin.to_string();
        }
        if let Some(k) = obj.keys().next() {
            return k.clone();
        }
    }
    "ctor".to_string()
}

/// Project a `Value` body to the underlying ADT
/// `def_id` when the body has shape `{"Adt": {"id": <def_id>}}`.
/// Mirrors the reader's private helper used to build
/// `Llbc::dedup_to_adt_def_id`; reproduced here because the inline
/// arm of [`Lowering::resolve_tyexpr_to_adt_def_id`] decodes the
/// same body shape without going through the dedup cache.
pub(in crate::front::mir) fn inline_adt_def_id(body: &serde_json::Value) -> Option<u64> {
    adt_node_def_id(body)
}

/// An inline `Vec<T, A>` value, not `Box<Vec<_>>` and not `&Vec<_>`.
///
/// A one-word-item `Vec` local or field stays the address of its raw
/// `{ptr, len, cap}` header (`RustVecRepr`, kind `int` /
/// `ll_vec_length` / `gcarray_from_pyobject_vec`). Marking that field
/// `inline_vec` makes getattr of it a `RustVec` and unions Integer with
/// that object (`ll_vec_alloc_and_set_*`). `Vec::len` of such a field
/// still retargets through `inline_vec_field_part` (`VecFieldPart::Len`,
/// `rlist.py` `ll_length` = parent `{name}.len` Signed word) from the
/// Int FieldRead producer, without flipping `inline_vec`.
///
/// The ADT is the type decl whose name segments are `alloc::vec::Vec`
/// (that decl's identity). The use site's type-argument count is the
/// decl's generic arity: one (`T`) or two (`T` and the allocator).
pub(in crate::front::mir) fn field_ty_is_inline_vec(ty: &TyRef, llbc: &Llbc) -> bool {
    let body = match tyref_node(ty, llbc) {
        Some(body) => body,
        None => return false,
    };
    let Some(obj) = body.as_object() else {
        return false;
    };
    if obj.contains_key("Ref") || obj.contains_key("RawPtr") {
        return false;
    }
    let Some(id) = inline_adt_def_id(body) else {
        return false;
    };
    let Some(td) = llbc.type_by_id(id) else {
        return false;
    };
    if td.item_meta.template_name().count() != 3 {
        return false;
    }
    let idents: Vec<&str> = td
        .item_meta
        .template_name()
        .filter_map(|seg| match seg {
            NameSeg::Ident { ident: (s, _) } => Some(s.as_str()),
            _ => None,
        })
        .collect();
    if idents != ["alloc", "vec", "Vec"] {
        return false;
    }
    let arity = obj
        .get("Adt")
        .and_then(|adt| adt.as_object())
        .and_then(|adt| type_decl_ref_generics(adt, llbc))
        .and_then(|generics| generics.get("types"))
        .and_then(|types| types.as_array())
        .map(|types| types.len());
    if !matches!(arity, Some(1 | 2)) {
        return false;
    }
    tyref_rust_vec_item_kind(ty, llbc).is_none()
}

/// Project a Charon [`TyRef`] to the JIT-visible [`ValueType`].
///
/// Numeric scalars → `Int` / `Unsigned` / `Float`, bool → `Bool`, unit → `Void`,
/// everything else (structs, pointers, references) → `Ref`.  The
/// TyRef's serialized form is the source of truth —
/// `TyRef::label()` produces a compact short form
/// (`"ty#170"`, `"ty<Adt>"`) for opaque IDs, while the underlying
/// JSON carries the primitive name for literal types.
///
/// For `TyRef::Deduplicated{id}`, the projection consults
/// `llbc.dedup_body(id)` to recover the inline body shape and runs
/// the same primitive-pattern match.  A nested `{"Deduplicated": id}`
/// inside `TyRef::Other` (a Ref pointee of `&i64`) is followed the
/// same way.  Required so FunDecl return types serialized as
/// `Deduplicated` (≈92% in `pyre-interpreter.ullbc`) resolve to
/// `Int` / `Bool` / `Float` instead of falling back to `Ref`.
/// The JIT register bank a [`ValueType`] occupies, mirroring
/// `flatten.py getkind`: the integer family (`Int` / `Unsigned` /
/// `Bool`) shares the `'int'` bank, `Ref` the `'ref'` bank, `Float` the
/// `'float'` bank.  Non-value kinds (`Void` / `State` / `Unknown`) get a
/// distinct discriminant so they never compare equal to a real bank.
pub(crate) fn value_type_bank(ty: &ValueType) -> u8 {
    match ty {
        ValueType::Int | ValueType::Unsigned | ValueType::Bool => 0,
        ValueType::Ref(_) | ValueType::Str | ValueType::StringBuilder => 1,
        ValueType::Float => 2,
        ValueType::Void => 3,
        ValueType::State => 4,
        ValueType::Unknown => 5,
        ValueType::Int128 => 6,
        ValueType::UInt128 => 7,
        // Its own bank, not the integer one `getkind` would give it: a
        // same-bank pair is aliased without an op, and an `f32` that
        // aliased an `i64` is what let Rust's native `f32` arithmetic
        // lower to integer arithmetic over the float's bit pattern.
        ValueType::SingleFloat => 8,
    }
}

/// GC pointer kinds that occupy the `'ref'` bank (`flatten.py getkind` of
/// a `Ptr` whose `TO` is a GC struct). `Ref` is an `rclass` instance;
/// `Str` is rstr `STR` (`UnicodeValueStorage` / `Utf8Str` / `Wtf8`);
/// `StringBuilder` is `rstring.StringBuilder`. `lltype_is_gc` is true
/// for all three, so `rewrite_op_cast_ptr_to_adr` raises.
pub(crate) fn value_type_is_gc_ptr(ty: &ValueType) -> bool {
    matches!(
        ty,
        ValueType::Ref(_) | ValueType::Str | ValueType::StringBuilder
    )
}

/// `p as i64` of a GC pointer (`rbuiltin.py gen_cast` Ptr→Signed):
/// operand bank `'ref'`, result `Signed`. Keyed on [`ValueType`], never
/// a callee or variable name.
pub(in crate::front::mir) fn gc_ptr_to_signed(src: Option<&ValueType>, dst: &ValueType) -> bool {
    src.is_some_and(value_type_is_gc_ptr) && matches!(dst, ValueType::Int)
}

/// Whether `transmute::<A, B>` is an ordinary copy in the lowered graph.
///
/// The predicate is deliberately the conjunction of two independent facts:
///
/// * `A` and `B` occupy the same real JIT register bank (`Int`/`Unsigned`/
///   `Bool`, `Ref`/`Str`/`StringBuilder`, or `Float`); and
/// * the exact sizes recovered from Charon's serialized scalar type or the
///   target-selected `TypeDecl` layout are both known and equal.
///
/// Unknown layouts decline.  In particular, matching `ValueType`s alone is
/// insufficient because that projection intentionally erases scalar widths
/// and aggregate sizes.
pub(in crate::front::mir) fn transmute_is_same_layout_bank(
    src: &TyRef,
    dst: &TyRef,
    llbc: &Llbc,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> bool {
    let inputs = value_type_inputs(llbc);
    let src_bank = value_type_bank(&tyref_to_value_type_with(
        src,
        llbc,
        no_tombstoned_leaves(),
        &inputs.gc_struct_ids,
        &inputs.raw_alloc_flavor_structs,
        struct_fields,
    ));
    let dst_bank = value_type_bank(&tyref_to_value_type_with(
        dst,
        llbc,
        no_tombstoned_leaves(),
        &inputs.gc_struct_ids,
        &inputs.raw_alloc_flavor_structs,
        struct_fields,
    ));
    matches!((src_bank, dst_bank), (0, 0) | (1, 1) | (2, 2))
        && matches!(
            (tyref_exact_layout_size(src, llbc), tyref_exact_layout_size(dst, llbc)),
            (Some(src_size), Some(dst_size)) if src_size == dst_size
        )
}

/// Exact byte size encoded by a Charon [`TyRef`].
///
/// Named ADTs use the target-selected LLBC layout.  Primitive widths are part
/// of the serialized LLBC type itself; references/raw pointers/function
/// pointers have the target word size when their representation is known to
/// be thin.  Every other shape returns `None`, keeping the transmute residual.
pub(in crate::front::mir) fn tyref_exact_layout_size(ty: &TyRef, llbc: &Llbc) -> Option<u64> {
    tyref_exact_layout_size_inner(ty, llbc, 0)
}

fn tyref_exact_layout_size_inner(ty: &TyRef, llbc: &Llbc, depth: u8) -> Option<u64> {
    if depth < 8
        && let Some(inner) = tyref_transparent_instantiated_inner_ty(ty, llbc)
        && let Some(size) = tyref_exact_layout_size_inner(&inner, llbc, depth + 1)
    {
        return Some(size);
    }
    let node = strip_ty_indirections(tyref_node(ty, llbc)?, llbc)?;
    let obj = node.as_object()?;

    if let Some(scalar) = obj.get("Scalar") {
        if let Some(atom) = scalar.as_str() {
            return match atom {
                "Bool" => Some(1),
                "Char" => Some(4),
                _ => None,
            };
        }
        let scalar = scalar.as_object()?;
        let scalar_size = |kind: &str| match kind {
            "I8" | "U8" => Some(1),
            "I16" | "U16" | "F16" => Some(2),
            "I32" | "U32" | "F32" => Some(4),
            "I64" | "U64" | "F64" => Some(8),
            "I128" | "U128" | "F128" => Some(16),
            "Isize" | "Usize" => Some(crate::layout::target_word_size() as u64),
            _ => None,
        };
        if let Some(int) = scalar.get("Integer").and_then(serde_json::Value::as_object)
            && let Some(kind) = int
                .get("Signed")
                .or_else(|| int.get("Unsigned"))
                .and_then(serde_json::Value::as_str)
        {
            return scalar_size(kind);
        }
        if let Some(kind) = scalar.get("Float").and_then(serde_json::Value::as_str) {
            return scalar_size(kind);
        }
        return None;
    }

    // `lltype.Ptr` is `WORD` (`descr.py` `get_type_flag`). A transparent
    // handle (`PyError` / `NonNull<T>`) is that Ptr; the TypeDecl layout
    // on a cross-target prepass can still be the host extraction's word
    // (`layout_for_target` sole-entry fallback).
    if json_ty_peels_to_thin_pointer(node, llbc) {
        return Some(crate::layout::target_word_size() as u64);
    }

    if let Some(def_id) = adt_node_def_id(node) {
        let target = std::env::var("TARGET").unwrap_or_default();
        return harvest_layout_for_target(llbc.type_by_id(def_id)?, llbc, &target)?.size;
    }

    let pointee = obj
        .get("Ref")
        .and_then(serde_json::Value::as_array)
        .and_then(|parts| parts.get(1))
        .or_else(|| {
            obj.get("RawPtr")
                .and_then(serde_json::Value::as_array)
                .and_then(|parts| parts.first())
        });
    if pointee.is_some_and(|pointee| json_ty_is_statically_sized(pointee, llbc))
        || obj.contains_key("FnPtr")
    {
        return Some(crate::layout::target_word_size() as u64);
    }

    None
}

/// Own byte size of a field's declared type.
///
/// `descr.py` `get_field_descr` takes `(offset, size)` from
/// `symbolic.get_field_token` of the field lltype, then `get_type_flag`
/// classifies that lltype. Padding between fields is not the size. A
/// `fn` pointer, a thin `Box<T>`, or a thin reference or raw pointer to
/// a sized `T` is one word by the Charon type kind. A nominal ADT uses
/// the target layout size, including `TypeDecl::size_align_for_target`
/// when field offsets are still unresolved. `None` is unknown.
pub(in crate::front::mir) fn field_declared_type_size(ty: &TyRef, llbc: &Llbc) -> Option<u64> {
    let node = strip_ty_indirections(tyref_node(ty, llbc)?, llbc)?;
    let word = crate::layout::target_word_size() as u64;
    if type_node_is_fn_ptr(node, llbc) || type_node_is_thin_box(node, llbc) {
        return Some(word);
    }
    // `symbolic.get_field_token` of a Ptr / GCREF is WORD. A transparent
    // handle over `NonNull<T>` is that same word (`rclass.py`
    // `InstanceRepr` lowleveltype). A host-only TypeDecl layout
    // (`select_target_layout` sole-entry fallback) is a foreign triple
    // and must not become the slot size.
    if type_node_is_thin_gcref_word(node, llbc, 0) {
        return Some(word);
    }
    // A fat `Box<T>` is not the generic `Box` template's layout, and it
    // is not one word. Unknown fat boxes stay the fallback pointer.
    if type_node_box_pointee(node, llbc).is_some() {
        return None;
    }
    if let Some(size) = tyref_exact_layout_size(ty, llbc) {
        if tyref_adt_has_target_layout(ty, llbc).unwrap_or(true) || size == word {
            return Some(size);
        }
    }
    recorded_adt_size_when_offsets_unresolved(node, llbc)
}

/// Layout-table size of a nominal ADT whose field offsets did not
/// resolve. `layout_for_target` refuses that decl; `size_align_for_target`
/// still answers the two words. References, raw pointers, and `fn`
/// pointers are not the pointee's size.
fn recorded_adt_size_when_offsets_unresolved(node: &serde_json::Value, llbc: &Llbc) -> Option<u64> {
    let obj = node.as_object()?;
    if obj.contains_key("Ref") || obj.contains_key("RawPtr") || obj.contains_key("FnPtr") {
        return None;
    }
    let def_id = obj.get("Adt")?.as_object()?.get("id")?.as_u64()?;
    let td = llbc.type_by_id(def_id)?;
    let target = std::env::var("TARGET").unwrap_or_default();
    harvest_size_align_for_target(td, llbc, &target).and_then(|(size, _)| size)
}

/// The fully-qualified host-callable path for a bank-crossing cast, or
/// `None` when `src` and `dst` share a bank (a JIT no-op aliased to the
/// operand) or the bank pair has no host cast callable.  A bank crossing
/// lowers to `simple_call(<host_callable>, v)`, never an `OpKind::UnaryOp`:
/// the rtyper retired every typed cast opname from the unary-op path
/// (`flowspace_adapter::normalize_unary_op_name` accepts only
/// `neg` / `bool` / `invert` / `same_as`), so the only surface that reaches
/// `rtype_cast_int_to_ptr` / `rtype_cast_ptr_to_int` (rbuiltin.py)
/// and `rtype_builtin_float` / `rtype_builtin_int` (rbuiltin.py,
/// which delegate to `rtype_float` / `rtype_int` and emit the low-level
/// `cast_int_to_float` / `cast_float_to_int`) is a `simple_call`.  `int →
/// ptr` / `ptr → int` resolve the `lltype.cast_*` module attr
/// (`["rpython", "rtyper", "lltypesystem", "lltype", …]` per
/// `flowspace_adapter` Branch 3b); `int → float` / `float → int` resolve
/// the `__builtin__.float` / `__builtin__.int` objects.  Keeping the builtin
/// owner in the path preserves the callable identity that keys
/// `rbuiltin.py::BUILTIN_TYPER`; a bare leaf can collide with an unrelated
/// Rust function named `float` or `int` in the flat call registry.
/// `rffi.size_and_sign(T)` of a Rust integer literal type: its byte size and
/// whether it is unsigned. `None` for anything but a
/// `{"Integer": {"Signed" | "Unsigned": _}}` scalar (`bool` and `char` included, which do not reach an
/// integer `and_` without their own conversion first).
pub(in crate::front::mir) fn int_cast_size_and_sign(
    ty: &TyRef,
    llbc: &Llbc,
) -> Option<(u64, bool)> {
    let int = tyref_node(ty, llbc)?
        .as_object()?
        .get("Scalar")?
        .as_object()?
        .get("Integer")?
        .as_object()?;
    let (atom, unsigned) =
        if let Some(atom) = int.get("Unsigned").and_then(serde_json::Value::as_str) {
            (atom, true)
        } else {
            (
                int.get("Signed").and_then(serde_json::Value::as_str)?,
                false,
            )
        };
    let size = match atom {
        "I8" | "U8" => 1,
        "I16" | "U16" => 2,
        "I32" | "U32" => 4,
        "I64" | "U64" => 8,
        "I128" | "U128" => 16,
        "Isize" | "Usize" => crate::layout::target_word_size() as u64,
        _ => return None,
    };
    Some((size, unsigned))
}

/// Two class-root spellings name one class when they are equal, or when one of them is the bare leaf spelling
/// (no `::` before any generic suffix) of the other (`PyFrame` / `pyframe::PyFrame`). Two qualified spellings with
/// the same leaf (`a::Foo` / `b::Foo`) are distinct classes (`rclass.py` `InstanceRepr.convert_from_to`).
/// A raw-pointer Input stamp (`*mut T` / `PyObjectRef`) is the same
/// instance class as `T`.
fn instance_roots_match(left: &str, right: &str) -> bool {
    let left = peel_raw_ptr_instance_root(left);
    let right = peel_raw_ptr_instance_root(right);
    if left == right {
        return true;
    }
    let qualified = |root: &str| root[..root.find('<').unwrap_or(root.len())].contains("::");
    if qualified(left) && qualified(right) {
        return false;
    }
    majit_ir::descr::class_root_leaf(left) == majit_ir::descr::class_root_leaf(right)
}

fn peel_raw_ptr_instance_root(root: &str) -> &str {
    let t = root.trim();
    if t == "PyObjectRef" || t.ends_with("::PyObjectRef") {
        return "PyObject";
    }
    t.strip_prefix("*const ")
        .or_else(|| t.strip_prefix("*mut "))
        .map(str::trim)
        .unwrap_or(t)
}

/// `usize` / `isize` / `u64` / `i64` whose width is the target pointer size.
fn tyref_is_machine_word_int(ty: &TyRef, llbc: &Llbc) -> bool {
    int_cast_size_and_sign(ty, llbc)
        .is_some_and(|(size, _)| size == crate::layout::target_word_size() as u64)
}

/// Charon `TyKind` of a data pointer: `RawPtr` or `Ref`, after alias peel.
fn tyref_is_data_pointer_type(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_node(ty, llbc)
        .and_then(|node| type_node_peel_aliases(node, llbc))
        .and_then(serde_json::Value::as_object)
        .is_some_and(|obj| obj.contains_key("RawPtr") || obj.contains_key("Ref"))
}

/// Charon `TyKind` of a function pointer (`FnPtr`), after alias peel.
fn tyref_is_fn_pointer_type(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_node(ty, llbc).is_some_and(|node| type_node_is_fn_ptr(node, llbc))
}

/// Pointer TYPE: raw pointer, reference, or `fn` pointer. Decided from
/// the Charon constructor, not `history.getkind`'s register bank.
fn tyref_is_pointer_type(ty: &TyRef, llbc: &Llbc) -> bool {
    tyref_is_data_pointer_type(ty, llbc) || tyref_is_fn_pointer_type(ty, llbc)
}

/// Host cast for an equal-size `transmute` that `rbuiltin.py`
/// `rtype_cast_ptr_to_int` / `rtype_cast_int_to_ptr` cover: a pointer
/// TYPE (`RawPtr` / `Ref` / `FnPtr`) and a machine-word integer, or a
/// data pointer ↔ `fn` pointer pair (`_cffi_backend::cglob`). `None`
/// keeps the residual intrinsic.
pub(in crate::front::mir) fn transmute_ptr_int_host_cast(
    src: &TyRef,
    dst: &TyRef,
    llbc: &Llbc,
) -> Option<(&'static str, ValueType)> {
    let src_size = tyref_exact_layout_size(src, llbc)?;
    let dst_size = tyref_exact_layout_size(dst, llbc)?;
    if src_size != dst_size {
        return None;
    }
    let src_ptr = tyref_is_pointer_type(src, llbc);
    let dst_ptr = tyref_is_pointer_type(dst, llbc);
    let src_word = tyref_is_machine_word_int(src, llbc);
    let dst_word = tyref_is_machine_word_int(dst, llbc);
    if src_ptr && dst_word {
        let unsigned = int_cast_size_and_sign(dst, llbc).is_some_and(|(_, unsigned)| unsigned);
        Some((
            "cast_ptr_to_int",
            if unsigned {
                ValueType::Unsigned
            } else {
                ValueType::Int
            },
        ))
    } else if dst_ptr && src_word {
        Some(("cast_int_to_ptr", ValueType::Ref(None)))
    } else if tyref_is_data_pointer_type(src, llbc) && tyref_is_fn_pointer_type(dst, llbc) {
        Some(("cast_ptr_to_int", ValueType::Int))
    } else if tyref_is_fn_pointer_type(src, llbc) && tyref_is_data_pointer_type(dst, llbc) {
        Some(("cast_int_to_ptr", ValueType::Ref(None)))
    } else {
        None
    }
}

/// The operation `jtransform.py _int_to_int_cast` rewrites an integer
/// `force_cast` into.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(in crate::front::mir) enum IntToIntCast {
    /// The destination holds every source value: no operation.
    Noop,
    /// `int_and(v, mask)` — narrowing to an unsigned type.
    And(u64),
    /// `int_signext(v, numbytes)` — narrowing to a signed type.
    Signext(u64),
}

/// `jtransform.py _int_to_int_cast` for a cast between two integer types of
/// at most `word` bytes, given as `(size, unsigned)` pairs
/// (`rffi.size_and_sign`). `None` for a longlong operand, whose
/// `truncate_longlong_to_int` / `cast_*_to_*longlong` legs this does not
/// cover.
pub(in crate::front::mir) fn int_to_int_cast(
    src: (u64, bool),
    dst: (u64, bool),
    word: u64,
) -> Option<IntToIntCast> {
    let (size1, unsigned1) = src;
    let (size2, unsigned2) = dst;
    if size1 > word || size2 > word {
        return None;
    }
    // the target type is LONG or ULONG
    if size2 == word {
        return Some(IntToIntCast::Noop);
    }
    // `rarithmetic.integer_bounds`
    let integer_bounds = |size: u64, unsigned: bool| -> (i128, i128) {
        let bits = 8 * size as u32;
        if unsigned {
            (0, (1i128 << bits) - 1)
        } else {
            (-(1i128 << (bits - 1)), (1i128 << (bits - 1)) - 1)
        }
    };
    let (min1, max1) = integer_bounds(size1, unsigned1);
    let (min2, max2) = integer_bounds(size2, unsigned2);
    // the target type includes the source range
    if min2 <= min1 && max1 <= max2 {
        return Some(IntToIntCast::Noop);
    }
    Some(if min2 != 0 {
        IntToIntCast::Signext(size2)
    } else {
        IntToIntCast::And(((1u128 << (8 * size2)) - 1) as u64)
    })
}

/// `lltype.cast_int_to_ptr` as the host call the rtyper accepts.
/// `normalize_unary_op_name` rejects a unary op of this name.
pub(crate) fn cast_int_to_ptr_call(operand: crate::flowspace::model::Variable) -> OpKind {
    OpKind::Call {
        target: CallTarget::function_path([
            "rpython",
            "rtyper",
            "lltypesystem",
            "lltype",
            "cast_int_to_ptr",
        ]),
        args: crate::model::call_args(vec![operand]),
        result_ty: ValueType::Ref(None),
    }
}

/// `lltype.cast_ptr_to_int` as the host call the rtyper accepts.
/// `normalize_unary_op_name` rejects a unary op of this name.
pub(crate) fn cast_ptr_to_int_call(operand: crate::flowspace::model::Variable) -> OpKind {
    OpKind::Call {
        target: CallTarget::function_path([
            "rpython",
            "rtyper",
            "lltypesystem",
            "lltype",
            "cast_ptr_to_int",
        ]),
        args: crate::model::call_args(vec![operand]),
        result_ty: ValueType::Int,
    }
}

pub(in crate::front::mir) fn cast_call_segments(
    src: &ValueType,
    dst: &ValueType,
) -> Option<Vec<String>> {
    let (s, d) = (value_type_bank(src), value_type_bank(dst));
    let lltype = |name: &str| -> Vec<String> {
        ["rpython", "rtyper", "lltypesystem", "lltype", name]
            .into_iter()
            .map(str::to_string)
            .collect()
    };
    match (s, d) {
        _ if s == d => None,
        // int → ptr / ptr → int — `lltype.cast_int_to_ptr` /
        // `lltype.cast_ptr_to_int`.
        (0, 1) => Some(lltype("cast_int_to_ptr")),
        (1, 0) => Some(lltype("cast_ptr_to_int")),
        // int → float / float → int — `float(v)` / `int(v)`, whose
        // rtyper delegates to `rtype_float` / `rtype_int`.  The explicit
        // `__builtin__` owner is the flowspace Constant's host identity, not
        // a new namespace: `HOST_ENV.import_module("__builtin__")` returns
        // the same singleton objects that key `BUILTIN_TYPER`.
        (0, 2) => Some(vec!["__builtin__".to_string(), "float".to_string()]),
        (2, 0) => Some(vec!["__builtin__".to_string(), "int".to_string()]),
        // No host callable for the remaining pairs (e.g. ref↔float, or any
        // pair touching Void/State/Unknown): alias the operand.
        _ => None,
    }
}

/// `true` when an integer binop has a pointer operand and no pointer
/// form of that op exists.
///
/// `rptr.py` registers only `rtype_eq` / `rtype_ne`. There is no
/// `ptr_lt` / `ptr_mod` / `ptr_floordiv`. The RPython spelling is
/// `lltype.cast_ptr_to_int` then the integer op (`rbuiltin.py
/// rtype_cast_ptr_to_int`). Equality is excluded on purpose.
pub(in crate::front::mir) fn int_binop_needs_ptr_to_int(
    op: &str,
    lhs: Option<&ValueType>,
    rhs: Option<&ValueType>,
) -> bool {
    matches!(op, "lt" | "le" | "gt" | "ge" | "mod" | "floordiv" | "div")
        && (matches!(lhs, Some(ValueType::Ref(_))) || matches!(rhs, Some(ValueType::Ref(_))))
}

/// Overlay field lltype. A raw pointer to a declared-GC ADT is GCREF
/// (`pointer_field_lltype` of a GC pointee; `history.getkind` of
/// `Ptr(TO)` follows `TO._gckind`). A raw pointer to a non-GC ADT is
/// `_NONGCREF` (`llmemory.py`): `SomePtr.getattr` then returns
/// `SomePtr`, so a later dest-overlay recast can
/// `rtype_cast_ptr_to_int` (`rbuiltin.py` requires `PtrRepr`).
/// `tyref_to_external_lltype` maps every raw pointer to Address (the
/// residual-call ABI); Address annotates as `SomeAddress` and that
/// recast Skips. Scalars keep `tyref_to_external_lltype`.
pub(in crate::front::mir) fn overlay_field_lltype(
    ty: &TyRef,
    llbc: &Llbc,
    gc_struct_ids: &std::collections::HashSet<majit_ir::descr::StructId>,
    struct_fields: Option<&crate::front::semantic::StructFieldRegistry>,
) -> crate::translator::rtyper::lltypesystem::lltype::LowLevelType {
    use crate::translator::rtyper::lltypesystem::lltype::{GCREF, LowLevelType, NONGCREF};
    if let Some(inner) = tyref_transparent_instantiated_inner_ty(ty, llbc) {
        // `identitydict.py` `IdentityKey` is `repr(transparent)` over
        // `PyObjectRef`. Overlay storage in `DICTENTRY` is GCREF
        // (`annlowlevel.py` `cast_instance_to_gcref`). A str-family
        // wrapper (`BytesKey` / `StrKey`) keeps the STR overlay.
        let spelling = tyref_to_ast_string(&inner, llbc);
        if !(is_str_family_class_root(&spelling)
            || is_raw_ptr_to_str_family_spelling(&spelling)
            || is_str_family_class_root(
                spelling
                    .strip_prefix("*mut ")
                    .or_else(|| spelling.strip_prefix("*const "))
                    .unwrap_or(&spelling),
            ))
        {
            return overlay_field_lltype(&inner, llbc, gc_struct_ids, struct_fields);
        }
    }
    let Some(node) = tyref_node(ty, llbc)
        .and_then(|n| strip_ty_wrappers(n, llbc))
        .and_then(|n| type_node_peel_aliases(n, llbc))
    else {
        return tyref_to_external_lltype(ty, llbc, struct_fields);
    };
    let pointee = node
        .as_object()
        .and_then(|obj| {
            obj.get("RawPtr")
                .and_then(serde_json::Value::as_array)
                .and_then(|arr| arr.first())
                .or_else(|| {
                    obj.get("Ref")
                        .and_then(serde_json::Value::as_array)
                        .and_then(|arr| arr.get(1))
                })
        })
        .and_then(|p| strip_ty_wrappers(p, llbc))
        .and_then(|p| type_node_peel_aliases(p, llbc));
    if let Some(pointee) = pointee
        && let Some(id) = adt_node_def_id(pointee)
        && let Some(td) = llbc.type_by_id(id)
    {
        if struct_id_is_declared_gc(
            gc_struct_ids,
            struct_id_for_type_decl(td),
            td.item_meta.name_path_stripped(),
        ) {
            return (*GCREF).clone();
        }
        return LowLevelType::Ptr(Box::new(NONGCREF.clone()));
    }
    tyref_to_external_lltype(ty, llbc, struct_fields)
}

/// `lltype.cast_int_to_ptr(Ptr(STR), int)` then dest-Str restore for an
/// integer word that is already an rstr `STR` (`alloc_utf8_payload` /
/// `bh_alloc_str_nofill`).
///
/// `rbuiltin.py` `gen_cast` Primitive→Ptr is the 2-arg form. The 1-arg
/// form annotates as `SomePtr(MAJIT_REF_OPAQUE)`. `ann_cast_int_to_ptr`
/// of `Ptr(STR)` is still `SomePtr` (`lltype.py`); a field-load of the
/// same payload is `SomeString` (`w_str_storage`). Dest-Str restore
/// (`op_gc_restore_root` / `GCRefRepr.convert_from_to`) recasts that
/// `SomePtr` onto the destination rstr layout so `mergeinputargs` at
/// `module_dict_key_block` sees one string. `dest_root` is that layout
/// (`tyref_class_root_with` + `is_rstr_str_layout_declaration`); a
/// missing or non-rstr dest keeps the plain `cast_int_to_ptr` result.
pub(in crate::front::mir) fn emit_cast_int_to_strptr(
    graph: &mut FunctionGraph,
    bb_id: BlockId,
    addr: Variable,
    dest_root: Option<&str>,
) -> Variable {
    use crate::flowspace::model::ConstValue;
    use crate::translator::rtyper::lltypesystem::rstr::STRPTR;
    let ptr_ty = STRPTR.clone();
    let raw = graph.alloc_value_var_with_type(crate::model::ConcreteType::GcRef);
    stamp_as_rstr_str(&raw);
    graph.block_mut(bb_id).operations.push(SpaceOperation {
        result: Some(raw.clone()),
        kind: OpKind::Call {
            target: CallTarget::function_path([
                "rpython",
                "rtyper",
                "lltypesystem",
                "lltype",
                "cast_int_to_ptr",
            ]),
            args: vec![
                crate::model::LinkArg::from(ConstValue::LowLevelType(Box::new(ptr_ty))),
                crate::model::LinkArg::from(addr),
            ],
            result_ty: ValueType::Str,
        },
    });
    let Some(root) = dest_root.filter(|root| is_rstr_str_layout_declaration(root)) else {
        return raw;
    };
    // `cast_instance_intrinsic` of the dest rstr layout projects
    // `SomePtr` onto `SomeString` (`lltype.py` `ann_cast_opaque_ptr`
    // / `rgcref.py` `GCRefRepr.convert_from_to`).
    let restored = graph.alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
    graph.block_mut(bb_id).operations.push(SpaceOperation {
        result: Some(restored.clone()),
        kind: crate::model::cast_instance_call_result(root, raw, ValueType::Str),
    });
    restored
}

/// `lltype.cast_pointer(PTRTYPE, ptr)` (`lltype.py` `cast_pointer` /
/// `rbuiltin.py` `rtype_cast_pointer`). Same 2-arg shape as
/// [`emit_dest_typed_cast_int_to_ptr`]: constant PTRTYPE then the Ref
/// operand. `PTRTYPE.TO._gckind` is the source pointee's (`castable`).
fn emit_dest_typed_cast_pointer(
    graph: &mut FunctionGraph,
    bb_id: BlockId,
    arg: Variable,
    ptr_ty: crate::translator::rtyper::lltypesystem::lltype::LowLevelType,
) -> Variable {
    use crate::flowspace::model::ConstValue;
    let result = graph.alloc_value_var_with_type(crate::model::ConcreteType::GcRef);
    result.set_concretetype(Some(ptr_ty.clone()));
    graph.block_mut(bb_id).operations.push(SpaceOperation {
        result: Some(result.clone()),
        kind: OpKind::Call {
            target: CallTarget::function_path([
                "rpython",
                "rtyper",
                "lltypesystem",
                "lltype",
                "cast_pointer",
            ]),
            args: vec![
                crate::model::LinkArg::from(ConstValue::LowLevelType(Box::new(ptr_ty))),
                crate::model::LinkArg::from(arg),
            ],
            result_ty: ValueType::Ref(None),
        },
    });
    result
}

/// `lltype.cast_int_to_ptr(PTRTYPE, int)` (`lltype.py` `ann_cast_int_to_ptr`).
/// Same 2-arg shape as [`emit_rffi_cast_to_carray_ptr`]; dest is the overlay
/// `Ptr`. Raw `Ptr` `getkind` is `'int'` (`history.py`).
pub(in crate::front::mir) fn emit_dest_typed_cast_int_to_ptr(
    graph: &mut FunctionGraph,
    bb_id: BlockId,
    addr: Variable,
    ptr_ty: crate::translator::rtyper::lltypesystem::lltype::LowLevelType,
) -> Variable {
    use crate::flowspace::model::ConstValue;
    let raw = graph.alloc_value_var_with_type(crate::model::ConcreteType::Signed);
    raw.set_concretetype(Some(ptr_ty.clone()));
    graph.block_mut(bb_id).operations.push(SpaceOperation {
        result: Some(raw.clone()),
        kind: OpKind::Call {
            target: CallTarget::function_path([
                "rpython",
                "rtyper",
                "lltypesystem",
                "lltype",
                "cast_int_to_ptr",
            ]),
            args: vec![
                crate::model::LinkArg::from(ConstValue::LowLevelType(Box::new(ptr_ty))),
                crate::model::LinkArg::from(addr),
            ],
            result_ty: ValueType::Int,
        },
    });
    raw
}

/// `rffi.cast(CArrayPtr(T), p)` (`rffi.py` `cast`): `cast_ptr_to_int` then
/// `cast_int_to_ptr(PTRTYPE, int)` (`lltype.py` `ann_cast_int_to_ptr`).
/// `__cast_address_intrinsic` (`p as *mut u8`) and a classdef-less
/// `*mut u8` input annotate as `SomeInstance`; `ann_direct_ptradd`
/// needs `SomePtr`. The 2-arg form supplies `PtrT.const` so the
/// analyzer returns a raw `CArrayPtr` (`getkind` Signed), not the
/// 1-arg Gc-Opaque placeholder (GcRef).
pub(in crate::front::mir) fn emit_rffi_cast_to_carray_ptr(
    graph: &mut FunctionGraph,
    bb_id: BlockId,
    ptr: Variable,
    item: &crate::translator::rtyper::lltypesystem::lltype::LowLevelType,
) -> Variable {
    let addr = push_cast_ptr_to_int(graph, bb_id, ptr);
    emit_cast_int_to_carray_ptr(graph, bb_id, addr, item)
}

/// 2-arg `lltype.cast_int_to_ptr(PtrT, int)` (`lltype.py`
/// `ann_cast_int_to_ptr`). The result is a raw `CArrayPtr` / `CCHARP`.
pub(in crate::front::mir) fn emit_cast_int_to_carray_ptr(
    graph: &mut FunctionGraph,
    bb_id: BlockId,
    addr: Variable,
    item: &crate::translator::rtyper::lltypesystem::lltype::LowLevelType,
) -> Variable {
    use crate::flowspace::model::ConstValue;
    let ptr_ty = lltype_for_direct_ptradd_pointer(None, item);
    let raw = graph.alloc_value_var_with_type(crate::model::ConcreteType::Signed);
    raw.set_concretetype(Some(ptr_ty.clone()));
    graph.block_mut(bb_id).operations.push(SpaceOperation {
        result: Some(raw.clone()),
        kind: OpKind::Call {
            target: CallTarget::function_path([
                "rpython",
                "rtyper",
                "lltypesystem",
                "lltype",
                "cast_int_to_ptr",
            ]),
            args: vec![
                crate::model::LinkArg::from(ConstValue::LowLevelType(Box::new(ptr_ty))),
                crate::model::LinkArg::from(addr),
            ],
            result_ty: ValueType::Int,
        },
    });
    raw
}

/// `cast_int_to_ptr(CCHARP, int)` so a window data word is `CCHARP` rather
/// than a bare `Integer`.
pub(in crate::front::mir) fn emit_cast_int_to_ccharp(
    graph: &mut FunctionGraph,
    bb_id: BlockId,
    addr: Variable,
) -> Variable {
    emit_cast_int_to_carray_ptr(
        graph,
        bb_id,
        addr,
        &crate::translator::rtyper::lltypesystem::lltype::LowLevelType::Char,
    )
}

/// `cast_int_to_ptr(VOIDP, int)` (`rffi.py` `VOIDP` / `lltype.py`
/// `ann_cast_int_to_ptr`). Same 2-arg body as overlay CCHARP.
pub(in crate::front::mir) fn emit_cast_int_to_voidp(
    graph: &mut FunctionGraph,
    bb_id: BlockId,
    addr: Variable,
) -> Variable {
    emit_dest_typed_cast_int_to_ptr(
        graph,
        bb_id,
        addr,
        (*crate::translator::rtyper::lltypesystem::rffi::VOIDP).clone(),
    )
}

/// `cast_int_to_ptr(VOIDPP, int)` (`rffi.py` `VOIDPP` /
/// `lltype.py` `ann_cast_int_to_ptr`).
pub(in crate::front::mir) fn emit_cast_int_to_voidpp(
    graph: &mut FunctionGraph,
    bb_id: BlockId,
    addr: Variable,
) -> Variable {
    emit_dest_typed_cast_int_to_ptr(
        graph,
        bb_id,
        addr,
        (*crate::translator::rtyper::lltypesystem::rffi::VOIDPP).clone(),
    )
}

/// `Ptr(GcArray(ITEM))` (`lltype.py` `GcArray`).
pub(in crate::front::mir) fn ptr_gcarray_lltype(
    item: crate::translator::rtyper::lltypesystem::lltype::LowLevelType,
) -> crate::translator::rtyper::lltypesystem::lltype::LowLevelType {
    use crate::translator::rtyper::lltypesystem::lltype::{Array, LowLevelType, Ptr, PtrTarget};
    LowLevelType::Ptr(Box::new(Ptr {
        TO: PtrTarget::Array(Array::gc(item)),
    }))
}

/// Typed nullptr: `lltype.cast_int_to_ptr(PTRTYPE, 0)`.
/// `cast_int_to_ptr` when `oddint == 0` is `nullptr(PTRTYPE.TO)`;
/// `ann_cast_int_to_ptr` returns `SomePtr(PTRTYPE)`.
/// `history.getkind` of a raw Ptr is `'int'`; a GC Ptr is `'r'`.
pub(in crate::front::mir) fn emit_typed_nullptr(
    graph: &mut FunctionGraph,
    bb_id: BlockId,
    ptr_ty: crate::translator::rtyper::lltypesystem::lltype::LowLevelType,
) -> Variable {
    use crate::flowspace::model::ConstValue;
    use crate::translator::rtyper::lltypesystem::lltype::{GcKind, LowLevelType};
    let raw = graph.alloc_value_var_with_type(crate::model::ConcreteType::Signed);
    raw.set_concretetype(Some(ptr_ty.clone()));
    let result_ty = match &ptr_ty {
        LowLevelType::Ptr(p) if p._gckind() == GcKind::Gc => ValueType::Ref(None),
        _ => ValueType::Int,
    };
    graph.block_mut(bb_id).operations.push(SpaceOperation {
        result: Some(raw.clone()),
        kind: OpKind::Call {
            target: CallTarget::function_path([
                "rpython",
                "rtyper",
                "lltypesystem",
                "lltype",
                "cast_int_to_ptr",
            ]),
            args: vec![
                crate::model::LinkArg::from(ConstValue::LowLevelType(Box::new(ptr_ty))),
                crate::model::LinkArg::from(ConstValue::Int(0)),
            ],
            result_ty,
        },
    });
    raw
}

/// Null CCHARP: [`emit_typed_nullptr`] of `rffi.CCHARP`.
/// `cast_int_to_ptr` when `oddint == 0` is `nullptr(PTRTYPE.TO)`;
/// `ann_cast_int_to_ptr` returns `SomePtr(CCHARP)`.
pub(in crate::front::mir) fn emit_ccharp_nullptr(
    graph: &mut FunctionGraph,
    bb_id: BlockId,
) -> Variable {
    use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
    let ptr_ty = lltype_for_direct_ptradd_pointer(None, &LowLevelType::Char);
    emit_typed_nullptr(graph, bb_id, ptr_ty)
}

/// Null VOIDP: [`emit_typed_nullptr`] of `rffi.VOIDP`.
/// `cast_int_to_ptr` when `oddint == 0` is `nullptr(PTRTYPE.TO)`;
/// `ann_cast_int_to_ptr` returns `SomePtr(VOIDP)`.
pub(in crate::front::mir) fn emit_voidp_nullptr(
    graph: &mut FunctionGraph,
    bb_id: BlockId,
) -> Variable {
    emit_typed_nullptr(
        graph,
        bb_id,
        (*crate::translator::rtyper::lltypesystem::rffi::VOIDP).clone(),
    )
}

/// Null VOIDPP: [`emit_typed_nullptr`] of `rffi.VOIDPP`.
/// `ann_cast_int_to_ptr` returns `SomePtr(VOIDPP)`.
pub(in crate::front::mir) fn emit_voidpp_nullptr(
    graph: &mut FunctionGraph,
    bb_id: BlockId,
) -> Variable {
    emit_typed_nullptr(
        graph,
        bb_id,
        (*crate::translator::rtyper::lltypesystem::rffi::VOIDPP).clone(),
    )
}

/// Emit `simple_call(lltype.direct_ptradd, p, n)` and return the raw
/// pointer.  `ann_direct_ptradd` returns `s_p`.  `n` is an unscaled item
/// count.  `item` is `TO.OF`: a `Char` builds `CCHARP` (byte shift);
/// anything else is what `rewrite_op_direct_ptradd` multiplies by.
/// The result kind is int.
pub(in crate::front::mir) fn push_direct_ptradd(
    graph: &mut FunctionGraph,
    bb_id: BlockId,
    ptr: Variable,
    count: Variable,
    item: &crate::translator::rtyper::lltypesystem::lltype::LowLevelType,
) -> Variable {
    // A Rust `*const T` / `*mut T` is `rffi.CArrayPtr(T)` (`Ptr(Array)` with
    // `nolength`), and a byte pointer is `CCHARP`. An earlier cast may have
    // stamped `Signed` or a GC pointer; `rewrite_op_direct_ptradd` scales
    // from `TO.OF`, so the operand has to carry the array pointer.
    // Stamp the array pointer on an int-kind value. A GC / classdef-less
    // Instance is not `SomePtr`: peel `__cast_address_intrinsic` and
    // `rffi.cast` onto `CArrayPtr` (`lltype.py` `ann_direct_ptradd`,
    // `rffi.py` `ptradd`). `cast_ptr_to_int` alone would make the operand
    // `Integer`; `cast_int_to_ptr` after it is the pointer.
    let already_int = ptr
        .concretetype()
        .as_ref()
        .is_some_and(|ty| crate::model::getkind(ty) == crate::model::ConcreteType::Signed);
    let ptr = if already_int {
        ptr
    } else {
        let peeled = direct_ptradd_pointer_operand(graph, ptr);
        let peeled_int = peeled
            .concretetype()
            .as_ref()
            .is_some_and(|ty| crate::model::getkind(ty) == crate::model::ConcreteType::Signed);
        if peeled_int {
            peeled
        } else {
            emit_rffi_cast_to_carray_ptr(graph, bb_id, peeled, item)
        }
    };
    let ptr_ty = lltype_for_direct_ptradd_pointer(ptr.concretetype(), item);
    let ptr = if ptr.concretetype().as_ref() == Some(&ptr_ty) {
        ptr
    } else {
        // `clone` shares the concretetype cell. A fresh `same_as` result
        // carries `TO.OF` without rewriting the caller's variable.
        let fresh = graph.alloc_value_var_with_type(crate::model::ConcreteType::Signed);
        fresh.set_concretetype(Some(ptr_ty.clone()));
        graph.block_mut(bb_id).operations.push(SpaceOperation {
            result: Some(fresh.clone()),
            kind: OpKind::UnaryOp {
                op: "same_as".to_string(),
                operand: ptr,
                result_ty: ValueType::Int,
            },
        });
        fresh
    };
    // An unstamped count reads as ref (`Unknown` → `'r'`), and
    // `rewrite_op_direct_ptradd` then refuses the scale. The count is
    // an item index: `lltype.Signed`.
    if FunctionGraph::concretetype_of(&count) == crate::model::ConcreteType::Unknown {
        FunctionGraph::set_concretetype_of_inline(&count, crate::model::ConcreteType::Signed);
    }
    let result = graph.alloc_value_var_with_type(crate::model::ConcreteType::Signed);
    result.set_concretetype(Some(ptr_ty));
    graph.block_mut(bb_id).operations.push(SpaceOperation {
        result: Some(result.clone()),
        kind: OpKind::Call {
            target: CallTarget::FunctionPath {
                segments: [
                    "rpython",
                    "rtyper",
                    "lltypesystem",
                    "lltype",
                    "direct_ptradd",
                ]
                .into_iter()
                .map(str::to_string)
                .collect(),
                resolved_path: None,
                fun_decl_id: None,
                generic_rust_args: Vec::new(),
                specialization: crate::parse::GraphSpecialization::Regular,
                is_closure_body: false,
            },
            args: crate::model::call_args(vec![ptr, count]),
            result_ty: ValueType::Int,
        },
    });
    result
}

/// `rffi.cast(PTRTYPE, v)` (`rffi.py` `cast` = `ll2ctypes.force_cast`).
/// `ForceCastEntry` (`ll2ctypes.py`) → `genop('force_cast', [v_arg], RESTYPE)`.
pub(in crate::front::mir) fn rffi_cast_kind(
    restype: crate::translator::rtyper::lltypesystem::lltype::LowLevelType,
    v: Variable,
    result_ty: ValueType,
) -> OpKind {
    use crate::flowspace::model::ConstValue;
    OpKind::Call {
        target: CallTarget::function_path(["rpython", "rtyper", "lltypesystem", "rffi", "cast"]),
        args: vec![
            crate::model::LinkArg::from(ConstValue::LowLevelType(Box::new(restype))),
            crate::model::LinkArg::from(v),
        ],
        result_ty,
    }
}

/// `rffi.cast(PTRTYPE, v)` (`rffi.py` `cast` = `ll2ctypes.force_cast`).
/// `ForceCastEntry` (`ll2ctypes.py`) → `genop('force_cast', [v_arg], RESTYPE)`.
pub(in crate::front::mir) fn emit_rffi_cast(
    graph: &mut FunctionGraph,
    bb: BlockId,
    v: Variable,
    ptr_ty: crate::translator::rtyper::lltypesystem::lltype::LowLevelType,
) -> Variable {
    let raw = graph.alloc_value_var_with_type(crate::model::ConcreteType::Signed);
    raw.set_concretetype(Some(ptr_ty.clone()));
    graph.block_mut(bb).operations.push(SpaceOperation {
        result: Some(raw.clone()),
        kind: rffi_cast_kind(ptr_ty, v, ValueType::Int),
    });
    raw
}

/// Restore the raw entry pointer type after a byte `direct_ptradd`.
/// `ann_direct_ptradd` returns `s_p`; the byte offset runs on CCHARP, so
/// the result is reinterpreted back to the raw entry type with `rffi.cast`
/// (`ll2ctypes.py ForceCastEntry` → `force_cast`). A checked
/// `lltype.cast_pointer` would reject two unrelated array pointer types
/// (`lltype.py castable`).
pub(in crate::front::mir) fn restore_offset_pointer_type(
    graph: &mut FunctionGraph,
    bb: BlockId,
    entry_ty: Option<crate::translator::rtyper::lltypesystem::lltype::LowLevelType>,
    result: Variable,
) -> Variable {
    use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
    if let Some(t) = entry_ty
        && matches!(&t, LowLevelType::Ptr(p) if !p._needsgc())
        && result.concretetype().as_ref() != Some(&t)
    {
        return emit_rffi_cast(graph, bb, result, t);
    }
    // Int-kind (`getkind` Signed) or None: no pointer annotation to restore.
    // A GC pointer plus a byte offset is an interior address, which stays CCHARP.
    result
}

pub(in crate::front::mir) fn direct_ptradd_pointer_operand(
    graph: &FunctionGraph,
    ptr: Variable,
) -> Variable {
    let Some((block_id, idx)) = resolve_to_producer_op(graph, &ptr) else {
        return ptr;
    };
    let Some(op) = graph
        .blocks
        .iter()
        .find(|block| block.id == block_id)
        .and_then(|block| block.operations.get(idx))
    else {
        return ptr;
    };
    let OpKind::Call { target, args, .. } = &op.kind else {
        return ptr;
    };
    let CallTarget::FunctionPath { segments, .. } = target else {
        return ptr;
    };
    if segments.last().map(String::as_str) != Some(crate::runtime_names::shims::CAST_ADDRESS) {
        return ptr;
    }
    args.first()
        .and_then(crate::model::LinkArg::as_variable)
        .cloned()
        .unwrap_or(ptr)
}

pub(in crate::front::mir) fn is_raw_array_ptr(
    ty: &crate::translator::rtyper::lltypesystem::lltype::LowLevelType,
) -> bool {
    raw_array_ptr_item(ty).is_some()
}

pub(in crate::front::mir) fn lltype_is_ccharp(
    ty: &crate::translator::rtyper::lltypesystem::lltype::LowLevelType,
) -> bool {
    raw_array_ptr_item(ty).is_some_and(|of| {
        *of == crate::translator::rtyper::lltypesystem::lltype::LowLevelType::Char
    })
}

pub(in crate::front::mir) fn raw_array_ptr_item(
    ty: &crate::translator::rtyper::lltypesystem::lltype::LowLevelType,
) -> Option<&crate::translator::rtyper::lltypesystem::lltype::LowLevelType> {
    use crate::translator::rtyper::lltypesystem::lltype::{LowLevelType, PtrTarget};
    let LowLevelType::Ptr(ptr) = ty else {
        return None;
    };
    let PtrTarget::Array(arr) = &ptr.TO else {
        return None;
    };
    Some(&arr.OF)
}

/// Item STRUCT of `Ptr(Array(OF: Struct, Raw, nolength))`
/// (`rffi.py` `CArrayPtr`; `rptr.py` `PtrRepr.rtype_getitem`).
fn raw_nolength_array_struct_item(
    ty: Option<&crate::translator::rtyper::lltypesystem::lltype::LowLevelType>,
) -> Option<crate::translator::rtyper::lltypesystem::lltype::Struct> {
    use crate::flowspace::model::ConstValue;
    use crate::translator::rtyper::lltypesystem::lltype::{GcKind, LowLevelType, PtrTarget};
    let LowLevelType::Ptr(ptr) = ty? else {
        return None;
    };
    let PtrTarget::Array(arr) = &ptr.TO else {
        return None;
    };
    if arr._gckind != GcKind::Raw {
        return None;
    }
    if !matches!(arr._hints.get("nolength"), Some(ConstValue::Bool(true))) {
        return None;
    }
    match &arr.OF {
        LowLevelType::Struct(st) => Some((**st).clone()),
        _ => None,
    }
}

/// `CArrayPtr(item)`, or `CCHARP` when the item is a byte (`lltype.Char`).
/// An existing `Ptr(Array)` whose `OF` is `item` is already that shape
/// and is kept. An existing `Ptr(FixedSizeArray)` is `direct_arrayitems`
/// (`_subarray._makeptr`). `ann_direct_ptradd` returns that pointer, and
/// `rewrite_op_direct_ptradd` sizes `concretetype.TO.OF`.
pub(crate) fn lltype_for_direct_ptradd_pointer(
    existing: Option<crate::translator::rtyper::lltypesystem::lltype::LowLevelType>,
    item: &crate::translator::rtyper::lltypesystem::lltype::LowLevelType,
) -> crate::translator::rtyper::lltypesystem::lltype::LowLevelType {
    use crate::translator::rtyper::lltypesystem::lltype::{LowLevelType, PtrTarget};
    use crate::translator::rtyper::lltypesystem::rffi::{CArrayPtr, CCHARP};
    if let Some(existing) = existing.as_ref()
        && let LowLevelType::Ptr(ptr) = existing
        && matches!(&ptr.TO, PtrTarget::FixedSizeArray(array) if array.OF == *item)
    {
        return existing.clone();
    }
    if let Some(existing) = existing.as_ref()
        && is_raw_array_ptr(existing)
        && raw_array_ptr_item(existing).is_some_and(|of| of == item)
    {
        return existing.clone();
    }
    if *item == LowLevelType::Char {
        return (*CCHARP).clone();
    }
    CArrayPtr(item.clone())
}

/// Item type whose `llmemory.sizeof` is `n` bytes, so
/// `rewrite_op_direct_ptradd` can read `TO.OF`.  One byte is `Char`
/// (`CCHARP` skips the multiply). `n == sizeof(Signed)` is `Signed`.
pub(in crate::front::mir) fn item_lltype_for_size(
    n: i64,
) -> crate::translator::rtyper::lltypesystem::lltype::LowLevelType {
    use crate::translator::rtyper::lltypesystem::lltype::{FixedSizeArray, LowLevelType};
    let signed = crate::layout::target_signed_size() as i64;
    if n == 1 {
        LowLevelType::Char
    } else if n == signed {
        LowLevelType::Signed
    } else if n == 4 {
        LowLevelType::UniChar
    } else if n == 16 {
        LowLevelType::SignedLongLongLong
    } else {
        LowLevelType::FixedSizeArray(Box::new(FixedSizeArray::new(
            LowLevelType::Char,
            n as usize,
        )))
    }
}

/// Emit `simple_call(lltype.cast_ptr_to_int, p)` and return the Signed
/// address integer. Shared by `p as usize` (`push_ptr_to_unsigned_cast`)
/// and integer binops over a Ref. The result is stamped Signed —
/// `rbuiltin.py rtype_cast_ptr_to_int` uses `resulttype=lltype.Signed`.
/// Leaving it `Unknown` makes `get_value_kind_var` report `'r'` and
/// jtransform re-inserts a second cast.
/// Last path segment of a direct call, stripping a trailing turbofish
/// and a `__spec_` specialization marker.
pub(in crate::front::mir) fn call_target_leaf_is(target: &CallTarget, leaf: &str) -> bool {
    let Some(name) = (match target {
        CallTarget::Method { name, .. } => Some(name.as_str()),
        CallTarget::FunctionPath { segments, .. } => segments.last().map(String::as_str),
        _ => None,
    }) else {
        return false;
    };
    let base = name.split("::<").next().unwrap_or(name);
    let base = match base.split_once("__spec_") {
        Some((name, _)) => name,
        None => base,
    };
    base == leaf
}

/// The FunctionPath still names this FunDecl: the path's resolved
/// `fun_decl_id` is that declaration. A rewritten helper (`ll_vec_*`,
/// a blanket-`Into` `from`) has a different id, or none.
pub(in crate::front::mir) fn function_path_names_fun_decl(
    path_fun_decl_id: Option<u64>,
    fd_id: u64,
) -> bool {
    path_fun_decl_id == Some(fd_id)
}

pub(in crate::front::mir) fn tyref_to_spec_json(ty: &TyRef) -> serde_json::Value {
    match ty {
        TyRef::Dedup { id } => serde_json::json!({ "Deduplicated": id }),
        TyRef::Inline { value: (id, body) } => serde_json::json!({ "Value": [id, body] }),
        TyRef::Other(v) => v.as_ref().clone(),
    }
}

/// Call-site `generics.types` spelled as Rust paths. `None` when the
/// callee is not generic or a type argument is still a TypeVar.
pub(in crate::front::mir) fn call_site_generic_rust_args(
    fd: &FunDecl,
    generics: &serde_json::Value,
    llbc: &Llbc,
) -> Option<Vec<String>> {
    if !crate::front::clause_spec::decl_is_generic(fd) {
        return None;
    }
    let types = generics.get("types")?.as_array()?;
    if types.is_empty() {
        return None;
    }
    let names: Vec<String> = types
        .iter()
        .map(|ty| crate::front::clause_spec::spec_type_name(ty, llbc, 0, false))
        .collect();
    if names
        .iter()
        .any(|n| n.is_empty() || n.starts_with('?') || n.starts_with('v'))
    {
        return None;
    }
    Some(names)
}

/// Stamp call-site type arguments on a FunctionPath. Segments stay the
/// template/spec path so Regular `graphs_from` still resolves; the residual
/// shim path is instantiated later in `handle_residual_call`.
pub(in crate::front::mir) fn attach_call_generic_instance(
    target: CallTarget,
    fd: &FunDecl,
    generics: &serde_json::Value,
    llbc: &Llbc,
) -> CallTarget {
    match call_site_generic_rust_args(fd, generics, llbc) {
        Some(args) => target.with_generic_rust_args(args),
        None => target,
    }
}

/// By-value multi-word ADT: `'i'` raw address, `'r'` if the type is `Gc`.
pub(in crate::front::mir) fn pass_by_value_multiword_kind(
    ty: &TyRef,
    llbc: &Llbc,
) -> Option<ValueType> {
    let node = strip_ty_indirections(tyref_node(ty, llbc)?, llbc)?;
    let obj = node.as_object()?;
    if obj.contains_key("Ref") || obj.contains_key("RawPtr") || obj.contains_key("Slice") {
        return None;
    }
    let adt_id = adt_node_def_id(node)?;
    let td = llbc.type_by_id(adt_id)?;
    // A struct that the value model paints as a classed instance (RBigInt,
    // ObjectKey) keeps the Ref bank. A multi-word enum is a raw payload
    // (`DisplayMessage`); RPython passes that as `Ptr` (`'i'`).
    if !matches!(td.kind, TypeDeclKind::Enum(_)) {
        return None;
    }
    let target = std::env::var("TARGET").unwrap_or_default();
    let (size, _) = harvest_size_align_for_target(td, llbc, &target)?;
    let size = size?;
    if size <= 8 {
        return None;
    }
    if type_decl_is_declared_gc(td, llbc) {
        Some(ValueType::Ref(None))
    } else {
        Some(ValueType::Int)
    }
}

pub(in crate::front::mir) fn type_decl_is_declared_gc(td: &TypeDecl, llbc: &Llbc) -> bool {
    let want = td.def_id;
    for row in llbc.trait_impls_raw() {
        let Some(impl_trait) = row.get("impl_trait") else {
            continue;
        };
        let Some(trait_id) = impl_trait.get("id").and_then(serde_json::Value::as_u64) else {
            continue;
        };
        let Some(decl) = llbc.trait_by_id(trait_id) else {
            continue;
        };
        if !trait_path_is_majit_gc_gctype(&decl.item_meta.name_path()) {
            continue;
        }
        let Some(self_ty) = impl_trait
            .get("generics")
            .and_then(|generics| generics.get("types"))
            .and_then(serde_json::Value::as_array)
            .and_then(|types| types.first())
        else {
            continue;
        };
        if resolve_tyexpr_to_adt_def_id_free(llbc, self_ty) == Some(want) {
            return true;
        }
    }
    false
}

pub(in crate::front::mir) fn push_cast_ptr_to_int(
    graph: &mut FunctionGraph,
    bb_id: BlockId,
    arg: Variable,
) -> Variable {
    let result = graph.alloc_value_var_with_type(crate::model::ConcreteType::Signed);
    graph.block_mut(bb_id).operations.push(SpaceOperation {
        result: Some(result.clone()),
        kind: OpKind::Call {
            target: CallTarget::FunctionPath {
                segments: [
                    "rpython",
                    "rtyper",
                    "lltypesystem",
                    "lltype",
                    "cast_ptr_to_int",
                ]
                .into_iter()
                .map(str::to_string)
                .collect(),
                resolved_path: None,
                fun_decl_id: None,
                generic_rust_args: Vec::new(),
                specialization: crate::parse::GraphSpecialization::Regular,
                is_closure_body: false,
            },
            args: crate::model::call_args(vec![arg]),
            result_ty: ValueType::Int,
        },
    });
    result
}

pub(in crate::front::mir) fn push_r_uint(
    graph: &mut FunctionGraph,
    bb_id: BlockId,
    arg: Variable,
) -> Variable {
    let result = graph.alloc_value_var_with_type(crate::model::ConcreteType::Signed);
    graph.block_mut(bb_id).operations.push(SpaceOperation {
        result: Some(result.clone()),
        kind: rarithmetic_mask("r_uint", arg, ValueType::Unsigned),
    });
    result
}

pub(in crate::front::mir) fn rarithmetic_mask(
    name: &str,
    arg: Variable,
    result_ty: ValueType,
) -> OpKind {
    OpKind::Call {
        target: CallTarget::FunctionPath {
            segments: ["rpython", "rlib", "rarithmetic", name]
                .into_iter()
                .map(str::to_string)
                .collect(),
            resolved_path: None,
            fun_decl_id: None,
            generic_rust_args: Vec::new(),
            specialization: crate::parse::GraphSpecialization::Regular,
            is_closure_body: false,
        },
        args: crate::model::call_args(vec![arg]),
        result_ty,
    }
}

/// `rarithmetic.intmask` (`result_ty: Int`) or `r_uint` (`result_ty: Unsigned`).
/// `rarithmetic.py` `intmask` / `r_uint`; `rffi.cast` annotates from the target.
pub(crate) fn signedness_retype_op(
    graph: &mut FunctionGraph,
    arg: Variable,
    dest_signed: bool,
) -> (OpKind, Variable) {
    let result = graph.alloc_value_var_with_type(crate::model::ConcreteType::Unknown);
    let kind = if dest_signed {
        rarithmetic_mask("intmask", arg, ValueType::Int)
    } else {
        rarithmetic_mask("r_uint", arg, ValueType::Unsigned)
    };
    (kind, result)
}

/// Emit RPython's pointer-to-Unsigned primitive cast sequence.
///
/// `rbuiltin.py`'s `gen_cast` first produces a Signed address integer with
/// `cast_ptr_to_int`, then applies `gen_cast(..., Unsigned)`.  The caller
/// appends the returned `r_uint` operation after the Signed producer pushed
/// here, preserving that ordering while fitting [`Lowering::build_rvalue`]'s
/// one-returned-operation interface.
pub(in crate::front::mir) fn push_ptr_to_unsigned_cast(
    graph: &mut FunctionGraph,
    bb_id: BlockId,
    arg: Variable,
) -> (OpKind, Variable) {
    let signed = push_cast_ptr_to_int(graph, bb_id, arg);
    // `r_uint` is still the integer bank (`getkind(Unsigned) == 'int'`).
    let result = graph.alloc_value_var_with_type(crate::model::ConcreteType::Signed);
    let retype = OpKind::Call {
        target: CallTarget::FunctionPath {
            segments: ["rpython", "rlib", "rarithmetic", "r_uint"]
                .into_iter()
                .map(str::to_string)
                .collect(),
            resolved_path: None,
            fun_decl_id: None,
            generic_rust_args: Vec::new(),
            specialization: crate::parse::GraphSpecialization::Regular,
            is_closure_body: false,
        },
        args: crate::model::call_args(vec![signed]),
        result_ty: ValueType::Unsigned,
    };
    (retype, result)
}

#[cfg(test)]
mod tests;
