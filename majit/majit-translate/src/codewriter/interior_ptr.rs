//! `StoreThroughPtr` → `InteriorFieldWrite` and Interior ARRAY.OF
//! `FieldRead` → `InteriorFieldRead` from published Variable facts.
//!
//! `rewrite_fixed_newlist` / `do_fixed_newlist` re-derive `new_array` from
//! `result.concretetype`; this pass re-derives `setinteriorfield`
//! (`rewrite_op_setinteriorfield`) from a leaf-TO `SomeInteriorPtr`
//! annotation plus the `Ptr(Interior)` words (`getinteriorfieldargs`).
//! `InteriorPtrRepr.rtype_store_through_ptr` already did that expansion on
//! the flowspace copy; jtransform walks the model graph, so the facts are
//! read here — the same call site and ordering as
//! `rewrite_fixed_list_to_vec`. A leftover `StoreThroughPtr` or
//! `InteriorPtrExpose` is a lowering error.

use std::collections::{HashMap, HashSet};

use crate::annotator::model::SomeValue;
use crate::flowspace::model::{ConstValue, Variable};
use crate::model::{
    CallTarget, ConcreteType, ExitSwitch, FieldDescriptor, FunctionGraph, LinkArg, OpKind,
    RawWordDescr, SpaceOperation, ValueType,
};
use crate::translator::rtyper::flowspace_adapter::{LegacyToTyped, opkind_variant_name};
use crate::translator::rtyper::llannotation::SomeInteriorPtr;
use crate::translator::rtyper::lltypesystem::lltype::{
    GcKind, InteriorOffset, InteriorPtr, LowLevelType, Ptr, PtrTarget, Struct,
};
use crate::translator::rtyper::rmodel::ptr_from_container_lowleveltype;

fn interior_word_field(name: &str, owner_id: Option<majit_ir::descr::StructId>) -> FieldDescriptor {
    FieldDescriptor::new(name, Some("Interior".into())).with_owner_id(owner_id)
}

fn interior_owner_id(var: &Variable) -> Option<majit_ir::descr::StructId> {
    crate::codewriter::call::interior_struct_id_of_var(var).or_else(|| {
        interior_struct_parent(var)
            .as_ref()
            .and_then(crate::codewriter::call::interior_struct_id_from_container)
    })
}

/// `interior_owner_id`, or the `SomeInteriorPtr.PARENTTYPE` when the
/// variable has no concretetype yet (`InteriorPtrRepr`).
fn interior_noted_owner(
    var: &Variable,
    value_to_var: &LegacyToTyped,
) -> Option<majit_ir::descr::StructId> {
    interior_owner_id(var).or_else(|| {
        let ip = interior_ptr_annotation(value_to_var, var)?;
        crate::codewriter::call::interior_struct_id_from_container(&ip.ll_ptrtype.PARENTTYPE)
    })
}

fn interior_ptr_annotation(map: &LegacyToTyped, var: &Variable) -> Option<SomeInteriorPtr> {
    for src in map.get(var).into_iter().chain(std::iter::once(var)) {
        let cell = src.annotation.borrow();
        if let Some(SomeValue::InteriorPtr(ip)) = cell.as_ref().map(|rc| rc.as_ref()) {
            return Some(ip.clone());
        }
    }
    None
}

fn published_annotation(map: &LegacyToTyped, var: &Variable) -> Option<SomeValue> {
    for src in map.get(var).into_iter().chain(std::iter::once(var)) {
        if let Some(ann) = src.annotation.borrow().as_ref() {
            return Some((**ann).clone());
        }
    }
    None
}

fn integer_address_annotation(map: &LegacyToTyped, var: &Variable) -> bool {
    matches!(published_annotation(map, var), Some(SomeValue::Integer(_)))
}

/// `InteriorPtrRepr.getinteriorfieldargs` walks every offset in order
/// (`None` = Index unpacked from `{ptr,index}`, `Constant` = Field name).
/// `rewrite_op_setinteriorfield` then asserts the store is a GcArray of
/// Struct plus one field: `offsets == [Index(_), Field(name)]` and `name`
/// is a field of that struct.
fn setinteriorfield_field_name(
    parent: &LowLevelType,
    offsets: &[InteriorOffset],
) -> Result<String, String> {
    let struct_t = gcarray_of_struct(parent).ok_or_else(|| {
        format!(
            "PARENTTYPE is not a GcArray of Struct (rewrite_op_setinteriorfield); parent={parent:?} offsets={offsets:?}"
        )
    })?;
    let mut seen_index = false;
    let mut field_name: Option<String> = None;
    for offset in offsets {
        match offset {
            InteriorOffset::Index(_) if !seen_index && field_name.is_none() => {
                seen_index = true;
            }
            InteriorOffset::Field(name) if seen_index && field_name.is_none() => {
                if struct_t.getattr_field_type(name).is_none() {
                    return Err(format!(
                        "struct {} has no field {name:?} (rewrite_op_setinteriorfield); offsets={offsets:?}",
                        struct_t._name
                    ));
                }
                field_name = Some(name.clone());
            }
            _ => {
                return Err(format!(
                    "offsets {offsets:?} is not [Index(_), Field(name)] (rewrite_op_setinteriorfield)"
                ));
            }
        }
    }
    match (seen_index, field_name) {
        (true, Some(name)) => Ok(name),
        _ => Err(format!(
            "offsets {offsets:?} is not [Index(_), Field(name)] (rewrite_op_setinteriorfield)"
        )),
    }
}

fn gcarray_of_struct(parent: &LowLevelType) -> Option<&Struct> {
    let arr = match parent {
        LowLevelType::Array(arr) => arr.as_ref(),
        LowLevelType::Ptr(ptr) => match &ptr.TO {
            PtrTarget::Array(arr) => arr,
            _ => return None,
        },
        _ => return None,
    };
    if arr._gckind != GcKind::Gc {
        return None;
    }
    match &arr.OF {
        LowLevelType::Struct(st) => Some(st.as_ref()),
        _ => None,
    }
}

fn array_type_id_from_parent(parent: &LowLevelType) -> Option<String> {
    match parent {
        LowLevelType::Array(arr) => Some(crate::codewriter::call::array_type_id_of_lltype(arr)),
        LowLevelType::Ptr(ptr) => match &ptr.TO {
            PtrTarget::Array(arr) => Some(crate::codewriter::call::array_type_id_of_lltype(arr)),
            _ => None,
        },
        _ => None,
    }
}

/// ARRAY lltype `rewrite_op_getinteriorfield` reads off
/// `v_inst.concretetype.TO`.
fn parent_array(
    parent: &LowLevelType,
) -> Option<crate::translator::rtyper::lltypesystem::lltype::Array> {
    match parent {
        LowLevelType::Array(arr) => Some(arr.as_ref().clone()),
        LowLevelType::Ptr(ptr) => match &ptr.TO {
            PtrTarget::Array(arr) => Some(arr.clone()),
            _ => None,
        },
        _ => None,
    }
}

/// The `ptr` field type of an `_interior_ptr_type_with_index` struct:
/// `Ptr(ARRAY)` (`InteriorPtrRepr.getinteriorfieldargs`).
fn interior_struct_parent(var: &Variable) -> Option<LowLevelType> {
    let Some(LowLevelType::Ptr(ptr)) = var.concretetype() else {
        return None;
    };
    let PtrTarget::Struct(struct_t) = &ptr.TO else {
        return None;
    };
    struct_t.getattr_field_type("ptr")
}

fn value_type_from_concrete(kind: ConcreteType) -> ValueType {
    match kind {
        ConcreteType::Signed | ConcreteType::Unknown => ValueType::Int,
        ConcreteType::GcRef => ValueType::Ref(None),
        ConcreteType::Float => ValueType::Float,
        ConcreteType::Void => ValueType::Void,
    }
}

fn item_ty_of(value: &Variable, ip: &SomeInteriorPtr) -> ValueType {
    match FunctionGraph::concretetype_of(value) {
        ConcreteType::Unknown | ConcreteType::Void => {
            crate::model::try_getkind(&ip.ll_ptrtype.TO, true, true, true)
                .map(value_type_from_concrete)
                .unwrap_or(ValueType::Ref(None))
        }
        kind => value_type_from_concrete(kind),
    }
}

/// Array ITEM for `rtype_getitem` (`ARRAY.OF`).
///
/// Index-only `TO` is that item. A `Field` offset means `TO` is the
/// exposed subcontainer (`_interior_ptr._expose`), so the item is read
/// from `PARENTTYPE` (`Array.OF` / `FixedSizeArray.OF`).
fn interior_getitem_item_type(ip: &SomeInteriorPtr) -> Option<LowLevelType> {
    if !ip
        .ll_ptrtype
        .offsets
        .iter()
        .any(|offset| matches!(offset, InteriorOffset::Index(_)))
    {
        return None;
    }
    let has_field = ip
        .ll_ptrtype
        .offsets
        .iter()
        .any(|offset| matches!(offset, InteriorOffset::Field(_)));
    if !has_field && ip.ll_ptrtype.TO.is_container_type() {
        return Some((*ip.ll_ptrtype.TO).clone());
    }
    match ip.ll_ptrtype.PARENTTYPE.as_ref() {
        LowLevelType::Array(arr) if arr.OF.is_container_type() => Some(arr.OF.clone()),
        LowLevelType::FixedSizeArray(arr) if arr.OF.is_container_type() => Some(arr.OF.clone()),
        _ => None,
    }
}

fn interior_ptr_field(name: &str) -> bool {
    name == "ptr" || name == "index"
}

fn interior_base_struct(base: &Variable) -> Option<Struct> {
    match base.concretetype()? {
        LowLevelType::Ptr(ptr) => match ptr.TO {
            PtrTarget::Struct(s) => Some(s),
            _ => None,
        },
        _ => None,
    }
}

/// `emit_item_interior` / `unpack_item_interior` write the wrapper
/// `ptr` and `index` words before `setconcretetype` has the parent
/// ARRAY (`Ptr._interior_ptr_type_with_index`). This pass runs after
/// that concretetype is published. `note_interior_var` reads the same
/// STRUCT. `descr.py` `get_field_descr` keys the descr by STRUCT, so
/// an unkeyed descriptor cannot be resolved when both this STRUCT and
/// the item STRUCT have the name. The item is `ARRAY.OF` of a GcArray
/// parent (`gcarray_of_struct` on the `ptr` field). The producer must
/// stamp `owner_id`. A descriptor that already has `owner_id` names
/// its STRUCT and stays an element field when that STRUCT is
/// `ARRAY.OF` (`InteriorPtrRepr.rtype_getattr` /
/// `getinteriorfieldargs`). A parent that is not a GcArray of Struct
/// has no such item field, so the word is stamped.
fn stamp_known_interior_wrapper_words(graph: &mut FunctionGraph) {
    let block_ids: Vec<_> = graph.iter_blocks().map(|b| b.id).collect();
    for id in block_ids {
        let n = graph.block(id).operations.len();
        for index in 0..n {
            let (base, name, owner_id) = match &graph.block(id).operations[index].kind {
                OpKind::FieldRead { base, field, .. } | OpKind::FieldWrite { base, field, .. } => {
                    (base.clone(), field.name.clone(), field.owner_id)
                }
                _ => continue,
            };
            if owner_id.is_some() || !interior_ptr_field(&name) {
                continue;
            }
            let Some(s) = interior_base_struct(&base) else {
                continue;
            };
            if !matches!(
                s._hints.get("interior_ptr_type"),
                Some(ConstValue::Bool(true))
            ) {
                continue;
            }
            // `Ptr._interior_ptr_type_with_index` stores the parent
            // pointer in `ptr`. `gcarray_of_struct` is the ARRAY.OF
            // walk `rewrite_op_setinteriorfield` already uses.
            if let Some(ptr_ty) = s.getattr_field_type("ptr")
                && let Some(item) = gcarray_of_struct(&ptr_ty)
                && item._names.contains(&name)
            {
                panic!(
                    "graph {}: unstamped field {} is also a field of item struct {}; the producer must stamp owner_id",
                    graph.name, name, item._name
                );
            }
            let Some(owner_id) = crate::codewriter::call::interior_struct_id(&s) else {
                continue;
            };
            match &mut graph.block_mut(id).operations[index].kind {
                OpKind::FieldRead { field, .. } | OpKind::FieldWrite { field, .. } => {
                    field.owner_id = Some(owner_id);
                }
                _ => {}
            }
        }
    }
}

/// `getfield` of this interior GcStruct's own `ptr` or `index`
/// (`InteriorPtrRepr.getinteriorfieldargs` walks `INTERIOR_TYPE._names`).
/// `rtype_getattr` still emits `getinteriorfield` for an `ARRAY.OF`
/// field of the same name. `descr.py` `get_field_descr` keys the
/// wrapper word by this STRUCT (`owner_id`).
fn is_interior_wrapper_field(base: &Variable, field: &FieldDescriptor) -> bool {
    if !interior_ptr_field(&field.name) {
        return false;
    }
    let Some(s) = interior_base_struct(base) else {
        return false;
    };
    if !matches!(
        s._hints.get("interior_ptr_type"),
        Some(ConstValue::Bool(true))
    ) {
        return false;
    }
    field.owner_id.is_some() && field.owner_id == crate::codewriter::call::interior_struct_id(&s)
}

/// `rptr.py` `pairtype(PtrRepr, IntegerRepr).rtype_getitem`
/// `hop.inputargs(r_ptr, lltype.Signed)`: an Unsigned index becomes
/// `cast_uint_to_int` (`rint.py` `IntegerRepr.convert_from_to`).
fn signed_interior_index(
    graph: &mut FunctionGraph,
    index: Variable,
) -> (Option<SpaceOperation>, Variable) {
    if !matches!(index.concretetype(), Some(LowLevelType::Unsigned)) {
        return (None, index);
    }
    let signed = graph.alloc_value_var_with_type(ConcreteType::Signed);
    (
        Some(SpaceOperation {
            result: Some(signed.clone()),
            kind: OpKind::UnaryOp {
                op: "cast_uint_to_int".to_string(),
                operand: index,
                result_ty: ValueType::Int,
            },
        }),
        signed,
    )
}

/// Item-word `SomeInteriorPtr` on the expanded malloc result
/// (`InteriorPtrRepr`: `PARENTTYPE` the ARRAY, `TO` the item,
/// offsets `[Index(0)]`). A longer offset list is the field path
/// `rewrite_op_setinteriorfield` reads; replacing it would change the
/// store. A parent that is not an ARRAY is left unstamped.
fn stamp_expanded_malloc_result(result: &Variable, parent: &LowLevelType) {
    let Some(array) = parent_array(parent) else {
        return;
    };
    let replace = match result.annotation.borrow().as_ref().map(|rc| rc.as_ref()) {
        None => true,
        Some(SomeValue::InteriorPtr(ip)) => ip.ll_ptrtype.offsets == [InteriorOffset::Index(0)],
        Some(_) => false,
    };
    if !replace {
        return;
    }
    *result.annotation.borrow_mut() = Some(std::rc::Rc::new(SomeValue::InteriorPtr(
        SomeInteriorPtr::new(InteriorPtr {
            PARENTTYPE: Box::new(LowLevelType::Array(Box::new(array.clone()))),
            TO: Box::new(array.OF.clone()),
            offsets: vec![InteriorOffset::Index(0)],
        }),
    )));
}

/// `rptr.py` `pairtype(PtrRepr, IntegerRepr).rtype_getitem`.
fn interior_getitem_malloc_ops(
    graph: &mut FunctionGraph,
    result: Variable,
    array: Variable,
    index: Variable,
    item_ty: &LowLevelType,
    ip: &SomeInteriorPtr,
) -> Vec<SpaceOperation> {
    let parent = ptr_from_container_lowleveltype(&ip.ll_ptrtype);
    let interior_struct = parent._interior_ptr_type_with_index(item_ty);
    let owner_id = crate::codewriter::call::interior_struct_id(&interior_struct);
    result.set_concretetype(Some(LowLevelType::Ptr(Box::new(Ptr {
        TO: PtrTarget::Struct(interior_struct),
    }))));
    stamp_expanded_malloc_result(&result, &ip.ll_ptrtype.PARENTTYPE);
    let (cast, index) = signed_interior_index(graph, index);
    let mut ops = Vec::with_capacity(3 + usize::from(cast.is_some()));
    if let Some(cast) = cast {
        ops.push(cast);
    }
    ops.push(SpaceOperation {
        result: Some(result.clone()),
        kind: OpKind::New {
            owner: "Interior".into(),
            owner_id,
        },
    });
    ops.push(SpaceOperation {
        result: None,
        kind: OpKind::FieldWrite {
            base: result.clone(),
            field: interior_word_field("ptr", owner_id),
            value: LinkArg::Value(array),
            ty: ValueType::Ref(None),
        },
    });
    ops.push(SpaceOperation {
        result: None,
        kind: OpKind::FieldWrite {
            base: result,
            field: interior_word_field("index", owner_id),
            value: LinkArg::Value(index),
            ty: ValueType::Int,
        },
    });
    ops
}

/// RPython `pairtype(PtrRepr, IntegerRepr).rtype_getitem`: a getitem of a
/// GC array whose item is a container has `SomeInteriorPtr`, even when the
/// dual-gate graph has no published annotation map.
fn array_read_interior_from_shape(op: &SpaceOperation) -> Option<SomeInteriorPtr> {
    let OpKind::ArrayRead { base, array, .. } = &op.kind else {
        return None;
    };
    let array = array.clone().or_else(|| {
        crate::codewriter::call::array_from_concretetype(base.concretetype().as_ref())
    })?;
    if array._gckind != GcKind::Gc || !array.OF.is_container_type() {
        return None;
    }
    let item = array.OF.clone();
    Some(SomeInteriorPtr::new(InteriorPtr {
        PARENTTYPE: Box::new(LowLevelType::Array(Box::new(array))),
        TO: Box::new(item),
        offsets: vec![InteriorOffset::Index(0)],
    }))
}

fn array_read_interior_annotation(
    graph: &FunctionGraph,
    value_to_var: &LegacyToTyped,
    op: &SpaceOperation,
    array_read_result: &Variable,
) -> Option<SomeInteriorPtr> {
    if let Some(ip) = interior_ptr_annotation(value_to_var, array_read_result)
        && interior_getitem_item_type(&ip).is_some()
    {
        return Some(ip);
    }
    for (_, expose) in graph.iter_block_ops() {
        let OpKind::InteriorPtrExpose { base, .. } = &expose.kind else {
            continue;
        };
        if base != array_read_result {
            continue;
        }
        let Some(exposed) = expose.result.as_ref() else {
            continue;
        };
        if let Some(ip) = interior_ptr_annotation(value_to_var, exposed)
            && interior_getitem_item_type(&ip).is_some()
        {
            return Some(ip);
        }
    }
    array_read_interior_from_shape(op)
}

pub(crate) fn rewrite_interior_getitem_producers(
    graph: &mut FunctionGraph,
    value_to_var: &LegacyToTyped,
) {
    let mut rewrite: Vec<(Variable, SomeInteriorPtr)> = Vec::new();
    for (_, op) in graph.iter_block_ops() {
        let (OpKind::ArrayRead { .. }, Some(result)) = (&op.kind, op.result.as_ref()) else {
            continue;
        };
        if let Some(ip) = array_read_interior_annotation(graph, value_to_var, op, result) {
            rewrite.push((result.clone(), ip));
        }
    }
    if rewrite.is_empty() {
        return;
    }
    let block_ids: Vec<_> = graph.iter_blocks().map(|b| b.id).collect();
    for id in block_ids {
        let ops = std::mem::take(&mut graph.block_mut(id).operations);
        let mut new_ops = Vec::with_capacity(ops.len());
        for op in ops {
            match (&op.kind, op.result.as_ref()) {
                (OpKind::ArrayRead { base, index, .. }, Some(result)) => {
                    if let Some((_, ip)) = rewrite.iter().find(|(var, _)| var == result)
                        && let Some(item_ty) = interior_getitem_item_type(ip)
                    {
                        new_ops.extend(interior_getitem_malloc_ops(
                            graph,
                            result.clone(),
                            base.clone(),
                            index.clone(),
                            &item_ty,
                            ip,
                        ));
                        continue;
                    }
                    new_ops.push(op);
                }
                _ => new_ops.push(op),
            }
        }
        graph.block_mut(id).operations = new_ops;
    }
}

/// `rtyper.rs` `"raw_store"` at offset 0: the address-word lowering of
/// a store through a call-returned scalar reference.
fn raw_store_ops(
    graph: &mut FunctionGraph,
    ptr: &Variable,
    value: &Variable,
    descr: &RawWordDescr,
) -> Vec<SpaceOperation> {
    let offset = graph.alloc_value_var_with_type(ConcreteType::Signed);
    vec![
        SpaceOperation {
            result: Some(offset.clone()),
            kind: OpKind::ConstInt(0),
        },
        SpaceOperation {
            result: None,
            kind: OpKind::RawStore {
                base: ptr.clone(),
                offset,
                value: value.clone(),
                item_ty: descr.item_ty.clone(),
                itemsize: descr.itemsize,
                is_item_signed: descr.is_item_signed,
            },
        },
    ]
}

/// `rtyper.rs` `"raw_load"` at offset 0: the address-word lowering of a
/// load through a call-returned scalar reference.
fn raw_load_ops(
    graph: &mut FunctionGraph,
    result: Option<Variable>,
    ptr: &Variable,
    raw: &RawWordDescr,
) -> Vec<SpaceOperation> {
    let offset = graph.alloc_value_var_with_type(ConcreteType::Signed);
    vec![
        SpaceOperation {
            result: Some(offset.clone()),
            kind: OpKind::ConstInt(0),
        },
        SpaceOperation {
            result,
            kind: OpKind::RawLoad {
                base: ptr.clone(),
                offset,
                item_ty: raw.item_ty.clone(),
                itemsize: raw.itemsize,
                is_item_signed: raw.is_item_signed,
            },
        },
    ]
}

/// Address-word through-pointer: an int-kind word, including a missing
/// concretetype on the skip path. An Interior `{ptr,index}` object is a
/// GC struct (`InteriorPtrRepr.lowleveltype`) and is not an address word.
fn through_ptr_is_int_kind_address(ptr: &Variable) -> bool {
    !concretetype_is_interior_struct(ptr)
        && matches!(
            FunctionGraph::concretetype_of(ptr),
            ConcreteType::Signed | ConcreteType::Unknown
        )
}

/// A graph the two-phase prepass did not annotate (the legacy walker
/// owns it) has no repr to pick interior vs raw lowering. Remaining
/// int-kind pointer words are address words, so a load / store through a
/// call-returned scalar reference is the offset-0 `raw_load` /
/// `raw_store`. An Interior concretetype is left for the Interior rewrite.
/// A load or store without a raw word descr is left for the leftover check.
pub(crate) fn lower_through_ptr_without_annotation(graph: &mut FunctionGraph) {
    let block_ids: Vec<_> = graph.iter_blocks().map(|b| b.id).collect();
    for id in block_ids {
        let ops = std::mem::take(&mut graph.block_mut(id).operations);
        let mut new_ops = Vec::with_capacity(ops.len());
        for op in ops {
            match &op.kind {
                OpKind::LoadThroughPtr {
                    ptr,
                    raw: Some(raw),
                } if through_ptr_is_int_kind_address(ptr) => {
                    new_ops.extend(raw_load_ops(graph, op.result.clone(), ptr, raw))
                }
                OpKind::StoreThroughPtr {
                    ptr,
                    value,
                    raw: Some(descr),
                } if through_ptr_is_int_kind_address(ptr) => {
                    new_ops.extend(raw_store_ops(graph, ptr, value, descr))
                }
                _ => new_ops.push(op),
            }
        }
        graph.block_mut(id).operations = new_ops;
    }
}

fn interior_element_leaf_field(ptr: &Variable) -> Option<FieldDescriptor> {
    let parent = interior_struct_parent(ptr)?;
    let item = gcarray_of_struct(&parent)?;
    // `rptr.py` `InteriorPtrRepr` takes the field from `v_offsets`. A
    // pointer to the element is a pointer to that field at offset 0
    // only when the struct has exactly one field and it is not a
    // container — representation identity, not "the unique scalar
    // among several fields".
    if item._names.len() != 1 {
        return None;
    }
    let name = item._names.first()?;
    let ty = item.getattr_field_type(name)?;
    if ty.is_container_type() {
        return None;
    }
    Some(FieldDescriptor::new(name.clone(), Some(item._name.clone())))
}

#[expect(
    clippy::mutable_key_type,
    reason = "Eq and Hash use immutable identity/value data; interior mutation is excluded, matching RPython identity-keyed dict semantics"
)]
fn interior_base_and_field(
    ptr: &Variable,
    interiors: &HashSet<Variable>,
    exposes: &HashMap<Variable, (Variable, FieldDescriptor)>,
) -> Option<(Variable, FieldDescriptor)> {
    if interiors.contains(ptr) || concretetype_is_interior_struct(ptr) {
        let field = interior_element_leaf_field(ptr)?;
        return Some((ptr.clone(), field));
    }
    exposes.get(ptr).cloned()
}

#[expect(
    clippy::too_many_arguments,
    reason = "mirrors rewrite_one_field_write: interiors set, expose map, and repr-transparent predicate stay explicit"
)]
#[expect(
    clippy::mutable_key_type,
    reason = "Eq and Hash use immutable identity/value data; interior mutation is excluded, matching RPython identity-keyed dict semantics"
)]
fn rewrite_one_store(
    graph: &mut FunctionGraph,
    ptr: &Variable,
    value: &Variable,
    raw: Option<&RawWordDescr>,
    value_to_var: &LegacyToTyped,
    interiors: &HashSet<Variable>,
    exposes: &HashMap<Variable, (Variable, FieldDescriptor)>,
    struct_is_repr_transparent: &dyn Fn(&str) -> bool,
) -> Result<Option<Vec<SpaceOperation>>, String> {
    if let Some(ip) = interior_ptr_annotation(value_to_var, ptr) {
        if ip.ll_ptrtype.TO.is_container_type() {
            return Err(format!(
                "store_through_ptr requires a leaf-TO interior pointer, got {:?}",
                ip.ll_ptrtype.TO
            ));
        }
        // `rewrite_op_setinteriorfield` drops a Void value before the
        // GcArray-of-Struct assert.
        if FunctionGraph::concretetype_of(value) == ConcreteType::Void {
            return Ok(Some(Vec::new()));
        }
        let field = setinteriorfield_field_name(&ip.ll_ptrtype.PARENTTYPE, &ip.ll_ptrtype.offsets)?;
        let item_ty = item_ty_of(value, &ip);
        let array_type_id = array_type_id_from_parent(&ip.ll_ptrtype.PARENTTYPE);
        // `Ptr._interior_ptr_type_with_index` is the `{ptr, index}` GcStruct;
        // `InteriorPtrRepr.getinteriorfieldargs` unpacks those fields.
        let owner_id = interior_noted_owner(ptr, value_to_var);
        let v_ptr = graph.alloc_value_var_with_type(ConcreteType::GcRef);
        let v_index = graph.alloc_value_var_with_type(ConcreteType::Signed);
        return Ok(Some(vec![
            SpaceOperation {
                result: Some(v_ptr.clone()),
                kind: OpKind::FieldRead {
                    base: ptr.clone(),
                    field: interior_word_field("ptr", owner_id),
                    ty: ValueType::Ref(None),
                    pure: false,
                },
            },
            SpaceOperation {
                result: Some(v_index.clone()),
                kind: OpKind::FieldRead {
                    base: ptr.clone(),
                    field: interior_word_field("index", owner_id),
                    ty: ValueType::Int,
                    pure: false,
                },
            },
            SpaceOperation {
                result: None,
                kind: OpKind::InteriorFieldWrite {
                    base: v_ptr,
                    index: v_index,
                    field: FieldDescriptor::new(field, None),
                    value: LinkArg::Value(value.clone()),
                    item_ty,
                    array_type_id,
                    array: parent_array(&ip.ll_ptrtype.PARENTTYPE),
                },
            },
        ]));
    }
    if let Some((base, field)) = interior_base_and_field(ptr, interiors, exposes) {
        // `rewrite_op_setinteriorfield` drops a Void value before the
        // GcArray-of-Struct assert.
        if FunctionGraph::concretetype_of(value) == ConcreteType::Void {
            return Ok(Some(Vec::new()));
        }
        let ty = raw
            .map(|descr| descr.item_ty.clone())
            .unwrap_or_else(|| value_type_from_concrete(FunctionGraph::concretetype_of(value)));
        if let Some(ops) = rewrite_one_field_write(
            graph,
            &base,
            &field,
            &LinkArg::Value(value.clone()),
            &ty,
            interiors,
            struct_is_repr_transparent,
        ) {
            return Ok(Some(ops));
        }
    }
    if let Some(descr) = raw
        && integer_address_annotation(value_to_var, ptr)
    {
        return Ok(Some(raw_store_ops(graph, ptr, value, descr)));
    }
    Ok(None)
}

/// `rewrite_op_getinteriorfield` emits nothing for a Void result, before
/// it asks for the interior field descr.
fn interior_read_result_is_void(result: Option<&Variable>) -> bool {
    result.is_some_and(|v| FunctionGraph::concretetype_of(v) == ConcreteType::Void)
}

#[expect(
    clippy::too_many_arguments,
    reason = "mirrors rewrite_one_field_read: interiors set, expose map, and repr-transparent predicate stay explicit"
)]
#[expect(
    clippy::mutable_key_type,
    reason = "Eq and Hash use immutable identity/value data; interior mutation is excluded, matching RPython identity-keyed dict semantics"
)]
fn rewrite_one_load(
    graph: &mut FunctionGraph,
    result: Option<Variable>,
    ptr: &Variable,
    raw: Option<&RawWordDescr>,
    value_to_var: &LegacyToTyped,
    interiors: &HashSet<Variable>,
    exposes: &HashMap<Variable, (Variable, FieldDescriptor)>,
    struct_is_repr_transparent: &dyn Fn(&str) -> bool,
) -> Result<Option<Vec<SpaceOperation>>, String> {
    if let Some(ip) = interior_ptr_annotation(value_to_var, ptr)
        && !ip.ll_ptrtype.TO.is_container_type()
    {
        if interior_read_result_is_void(result.as_ref()) {
            return Ok(Some(Vec::new()));
        }
        let field =
            match setinteriorfield_field_name(&ip.ll_ptrtype.PARENTTYPE, &ip.ll_ptrtype.offsets) {
                Ok(name) => name,
                Err(msg) => panic!("rewrite_op_getinteriorfield: graph {} {msg}", graph.name),
            };
        let owner_id = interior_noted_owner(ptr, value_to_var);
        let v_ptr = graph.alloc_value_var_with_type(ConcreteType::GcRef);
        let v_index = graph.alloc_value_var_with_type(ConcreteType::Signed);
        return Ok(Some(vec![
            SpaceOperation {
                result: Some(v_ptr.clone()),
                kind: OpKind::FieldRead {
                    base: ptr.clone(),
                    field: interior_word_field("ptr", owner_id),
                    ty: ValueType::Ref(None),
                    pure: false,
                },
            },
            SpaceOperation {
                result: Some(v_index.clone()),
                kind: OpKind::FieldRead {
                    base: ptr.clone(),
                    field: interior_word_field("index", owner_id),
                    ty: ValueType::Int,
                    pure: false,
                },
            },
            SpaceOperation {
                result,
                kind: OpKind::InteriorFieldRead {
                    base: v_ptr,
                    index: v_index,
                    field: FieldDescriptor::new(field, None),
                    item_ty: crate::model::load_through_ptr_item_ty(raw),
                    array_type_id: array_type_id_from_parent(&ip.ll_ptrtype.PARENTTYPE),
                    array: parent_array(&ip.ll_ptrtype.PARENTTYPE),
                },
            },
        ]));
    }
    if let Some((base, field)) = interior_base_and_field(ptr, interiors, exposes) {
        let ty = crate::model::load_through_ptr_item_ty(raw);
        if let Some(ops) = rewrite_one_field_read(
            graph,
            result.clone(),
            &base,
            &field,
            &ty,
            interiors,
            struct_is_repr_transparent,
        ) {
            return Ok(Some(ops));
        }
    }
    if let Some(raw) = raw
        && integer_address_annotation(value_to_var, ptr)
    {
        return Ok(Some(raw_load_ops(graph, result, ptr, raw)));
    }
    Ok(None)
}

fn reject_container_valued_element_field(
    graph: &FunctionGraph,
    parent: Option<&LowLevelType>,
    field: &FieldDescriptor,
    struct_is_repr_transparent: &dyn Fn(&str) -> bool,
) {
    let Some(parent) = parent else {
        return;
    };
    let Some(item) = gcarray_of_struct(parent) else {
        return;
    };
    let Some(field_ty) = item.getattr_field_type(&field.name) else {
        return;
    };
    // A `#[repr(transparent)]` one-field struct stored by value in
    // ARRAY.OF has that field's layout, so the interior access is a
    // leaf load of the wrapped word. This is a Rust layout adaptation.
    // `heaptracker.py all_interiorfielddescrs` raises
    // `UnsupportedFieldExc("unexpected array(struct(struct))")` for
    // every other nested struct, including a one-field wrapper that is
    // not `repr(transparent)`.
    if let LowLevelType::Struct(inner) = &field_ty
        && let [only] = inner._names.as_slice()
        && inner
            .getattr_field_type(only)
            .is_some_and(|leaf| !matches!(leaf, LowLevelType::Struct(_) | LowLevelType::Array(_)))
        && struct_is_repr_transparent(&inner._name)
    {
        return;
    }
    if matches!(field_ty, LowLevelType::Struct(_) | LowLevelType::Array(_)) {
        panic!(
            "unexpected array(struct(struct)) (all_interiorfielddescrs): graph {} field {}",
            graph.name, field.name
        );
    }
}

/// `InteriorPtrRepr.rtype_getattr` / `getinteriorfieldargs`: unpack
/// Interior `{ptr,index}` then `getinteriorfield`.
fn rewrite_one_field_read(
    graph: &mut FunctionGraph,
    result: Option<Variable>,
    base: &Variable,
    field: &FieldDescriptor,
    ty: &ValueType,
    interiors: &HashSet<Variable>,
    struct_is_repr_transparent: &dyn Fn(&str) -> bool,
) -> Option<Vec<SpaceOperation>> {
    if is_interior_wrapper_field(base, field)
        || (!interiors.contains(base) && !concretetype_is_interior_struct(base))
    {
        return None;
    }
    if interior_read_result_is_void(result.as_ref()) {
        return Some(Vec::new());
    }
    let parent = interior_struct_parent(base);
    reject_container_valued_element_field(
        graph,
        parent.as_ref(),
        field,
        struct_is_repr_transparent,
    );
    let owner_id = interior_owner_id(base);
    let v_ptr = graph.alloc_value_var_with_type(ConcreteType::GcRef);
    let v_index = graph.alloc_value_var_with_type(ConcreteType::Signed);
    Some(vec![
        SpaceOperation {
            result: Some(v_ptr.clone()),
            kind: OpKind::FieldRead {
                base: base.clone(),
                field: interior_word_field("ptr", owner_id),
                ty: ValueType::Ref(None),
                pure: false,
            },
        },
        SpaceOperation {
            result: Some(v_index.clone()),
            kind: OpKind::FieldRead {
                base: base.clone(),
                field: interior_word_field("index", owner_id),
                ty: ValueType::Int,
                pure: false,
            },
        },
        SpaceOperation {
            result,
            kind: OpKind::InteriorFieldRead {
                base: v_ptr,
                index: v_index,
                field: field.clone(),
                item_ty: ty.clone(),
                array_type_id: parent.as_ref().and_then(array_type_id_from_parent),
                array: parent.as_ref().and_then(parent_array),
            },
        },
    ])
}

/// `InteriorPtrRepr.rtype_setattr` / `getinteriorfieldargs`: unpack
/// Interior `{ptr,index}` then `setinteriorfield`.
fn rewrite_one_field_write(
    graph: &mut FunctionGraph,
    base: &Variable,
    field: &FieldDescriptor,
    value: &LinkArg,
    ty: &ValueType,
    interiors: &HashSet<Variable>,
    struct_is_repr_transparent: &dyn Fn(&str) -> bool,
) -> Option<Vec<SpaceOperation>> {
    if is_interior_wrapper_field(base, field)
        || (!interiors.contains(base) && !concretetype_is_interior_struct(base))
    {
        return None;
    }
    let parent = interior_struct_parent(base);
    reject_container_valued_element_field(
        graph,
        parent.as_ref(),
        field,
        struct_is_repr_transparent,
    );
    let owner_id = interior_owner_id(base);
    let v_ptr = graph.alloc_value_var_with_type(ConcreteType::GcRef);
    let v_index = graph.alloc_value_var_with_type(ConcreteType::Signed);
    Some(vec![
        SpaceOperation {
            result: Some(v_ptr.clone()),
            kind: OpKind::FieldRead {
                base: base.clone(),
                field: interior_word_field("ptr", owner_id),
                ty: ValueType::Ref(None),
                pure: false,
            },
        },
        SpaceOperation {
            result: Some(v_index.clone()),
            kind: OpKind::FieldRead {
                base: base.clone(),
                field: interior_word_field("index", owner_id),
                ty: ValueType::Int,
                pure: false,
            },
        },
        SpaceOperation {
            result: None,
            kind: OpKind::InteriorFieldWrite {
                base: v_ptr,
                index: v_index,
                field: field.clone(),
                value: value.clone(),
                item_ty: ty.clone(),
                array_type_id: parent.as_ref().and_then(array_type_id_from_parent),
                array: parent.as_ref().and_then(parent_array),
            },
        },
    ])
}

#[expect(
    clippy::mutable_key_type,
    reason = "Eq and Hash use immutable identity/value data; interior mutation is excluded, matching RPython identity-keyed dict semantics"
)]
fn interior_ptr_exposes(
    graph: &FunctionGraph,
    interiors: &HashSet<Variable>,
) -> HashMap<Variable, (Variable, FieldDescriptor)> {
    let mut exposes = HashMap::new();
    for (_, op) in graph.iter_block_ops() {
        let OpKind::InteriorPtrExpose { base, field, .. } = &op.kind else {
            continue;
        };
        let Some(result) = op.result.as_ref() else {
            continue;
        };
        if interiors.contains(base) || concretetype_is_interior_struct(base) {
            exposes.insert(result.clone(), (base.clone(), field.clone()));
        }
    }
    exposes
}

fn rewrite_block_stores(
    graph: &mut FunctionGraph,
    value_to_var: &LegacyToTyped,
    struct_is_repr_transparent: &dyn Fn(&str) -> bool,
) {
    stamp_known_interior_wrapper_words(graph);
    let interiors = interior_malloc_results(graph);
    let exposes = interior_ptr_exposes(graph, &interiors);
    let block_ids: Vec<_> = graph.iter_blocks().map(|b| b.id).collect();
    for id in block_ids {
        let ops = std::mem::take(&mut graph.block_mut(id).operations);
        let mut new_ops = Vec::with_capacity(ops.len());
        for op in ops {
            match &op.kind {
                OpKind::StoreThroughPtr { ptr, value, raw } => {
                    match rewrite_one_store(
                        graph,
                        ptr,
                        value,
                        raw.as_ref(),
                        value_to_var,
                        &interiors,
                        &exposes,
                        struct_is_repr_transparent,
                    ) {
                        Ok(Some(rewritten)) => new_ops.extend(rewritten),
                        Ok(None) => new_ops.push(op),
                        Err(msg) => {
                            panic!("rewrite_op_setinteriorfield: graph {} {msg}", graph.name)
                        }
                    }
                }
                OpKind::LoadThroughPtr { ptr, raw } => {
                    match rewrite_one_load(
                        graph,
                        op.result.clone(),
                        ptr,
                        raw.as_ref(),
                        value_to_var,
                        &interiors,
                        &exposes,
                        struct_is_repr_transparent,
                    ) {
                        Ok(Some(rewritten)) => new_ops.extend(rewritten),
                        Ok(None) => new_ops.push(op),
                        Err(msg) => {
                            panic!("rewrite_op_getinteriorfield: graph {} {msg}", graph.name)
                        }
                    }
                }
                OpKind::FieldRead {
                    base, field, ty, ..
                } => {
                    if let Some(rewritten) = rewrite_one_field_read(
                        graph,
                        op.result.clone(),
                        base,
                        field,
                        ty,
                        &interiors,
                        struct_is_repr_transparent,
                    ) {
                        new_ops.extend(rewritten);
                    } else {
                        new_ops.push(op);
                    }
                }
                OpKind::FieldWrite {
                    base,
                    field,
                    value,
                    ty,
                } => {
                    if let Some(rewritten) = rewrite_one_field_write(
                        graph,
                        base,
                        field,
                        value,
                        ty,
                        &interiors,
                        struct_is_repr_transparent,
                    ) {
                        new_ops.extend(rewritten);
                    } else {
                        new_ops.push(op);
                    }
                }
                _ => new_ops.push(op),
            }
        }
        graph.block_mut(id).operations = new_ops;
    }
}

fn lltype_is_interior_ptr(ty: &LowLevelType) -> bool {
    match ty {
        LowLevelType::Ptr(ptr) => match &ptr.TO {
            PtrTarget::Struct(struct_t) => matches!(
                struct_t._hints.get("interior_ptr_type"),
                Some(ConstValue::Bool(true))
            ),
            _ => false,
        },
        _ => false,
    }
}

fn concretetype_is_interior_struct(var: &Variable) -> bool {
    var.concretetype()
        .as_ref()
        .is_some_and(lltype_is_interior_ptr)
}

/// `InteriorPtrRepr.lowleveltype`: `Ptr(_interior_ptr_type_with_index(TO))`
/// when the interior pointer has an index offset (`rptr.py`).
fn interior_object_lltype(ip: &SomeInteriorPtr) -> Option<LowLevelType> {
    let item_ty = interior_getitem_item_type(ip)?;
    let parent = ptr_from_container_lowleveltype(&ip.ll_ptrtype);
    Some(LowLevelType::Ptr(Box::new(Ptr {
        TO: PtrTarget::Struct(parent._interior_ptr_type_with_index(&item_ty)),
    })))
}

/// Values the graph returns: the returnblock phi and each predecessor
/// link argument (`FunctionGraph.returnblock` / `Link.args`).
fn returned_values(graph: &FunctionGraph) -> Vec<Variable> {
    let mut out = Vec::new();
    if let Some(phi) = graph.block(graph.returnblock).inputargs.first() {
        out.push(phi.clone());
    }
    for block in graph.iter_blocks() {
        for link in &block.exits {
            if link.target != graph.returnblock {
                continue;
            }
            if let Some(LinkArg::Value(v)) = link.args.first() {
                out.push(v.clone());
            }
        }
    }
    out
}

#[expect(
    clippy::mutable_key_type,
    reason = "Eq and Hash use immutable identity/value data; interior mutation is excluded, matching RPython identity-keyed dict semantics"
)]
fn interior_type_of_value(
    graph: &FunctionGraph,
    var: &Variable,
    visiting: &mut HashSet<Variable>,
) -> Option<LowLevelType> {
    if !visiting.insert(var.clone()) {
        return None;
    }
    if let Some(ct) = var.concretetype()
        && lltype_is_interior_ptr(&ct)
    {
        return Some(ct);
    }
    if let Some(ann) = var.annotation.borrow().as_ref()
        && let SomeValue::InteriorPtr(ip) = ann.as_ref()
        && let Some(ty) = interior_object_lltype(ip)
    {
        return Some(ty);
    }
    for (_, op) in graph.iter_block_ops() {
        if op.result.as_ref() != Some(var) {
            continue;
        }
        return match &op.kind {
            OpKind::UnaryOp {
                op: name, operand, ..
            } if name == "same_as" => interior_type_of_value(graph, operand, visiting),
            OpKind::ArrayRead { .. } => {
                array_read_interior_from_shape(op).and_then(|ip| interior_object_lltype(&ip))
            }
            OpKind::New { owner, .. } if owner == "Interior" => {
                var.concretetype().filter(|ct| lltype_is_interior_ptr(ct))
            }
            _ => None,
        };
    }
    None
}

/// Callee `FUNC.RESULT` when that result is an Interior `{ptr, index}`
/// object (`InteriorPtrRepr.lowleveltype`).
pub(crate) fn graph_interior_return_type(graph: &FunctionGraph) -> Option<LowLevelType> {
    let mut visiting = HashSet::new();
    for var in returned_values(graph) {
        visiting.clear();
        if let Some(ty) = interior_type_of_value(graph, &var, &mut visiting) {
            return Some(ty);
        }
    }
    None
}

/// `rtyper.py` `translate_hl_to_ll`: `op.result.concretetype =
/// hop.r_result.lowleveltype`. `HighLevelOp.setup` sets `r_result` from
/// the callee return annotation; for an Interior that is
/// `InteriorPtrRepr.lowleveltype`.
fn stamp_call_results_from_callee_interior(
    graph: &FunctionGraph,
    callee_return_type: &dyn Fn(&CallTarget) -> Option<LowLevelType>,
) {
    for (_, op) in graph.iter_block_ops() {
        let OpKind::Call { target, .. } = &op.kind else {
            continue;
        };
        let Some(result) = op.result.as_ref() else {
            continue;
        };
        if concretetype_is_interior_struct(result) {
            continue;
        }
        let Some(ty) = callee_return_type(target) else {
            continue;
        };
        if !lltype_is_interior_ptr(&ty) {
            continue;
        }
        result.set_concretetype(Some(ty));
    }
}

fn producer_is_interior_object(graph: &FunctionGraph, var: &Variable) -> bool {
    for (_, op) in graph.iter_block_ops() {
        if op.result.as_ref() != Some(var) {
            continue;
        }
        return match &op.kind {
            OpKind::New { .. } if concretetype_is_interior_struct(var) => true,
            OpKind::UnaryOp {
                op: name, operand, ..
            } if name == "same_as" => producer_is_interior_object(graph, operand),
            OpKind::ArrayRead { .. } => false,
            _ => concretetype_is_interior_struct(var),
        };
    }
    concretetype_is_interior_struct(var)
}

/// A use of an `InteriorPtrExpose` result that needs the field address
/// itself.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct EscapingFieldAddress {
    pub(crate) field: String,
    pub(crate) used_by: String,
}

/// The first exposed field address of `graph` that reaches a use other than
/// `StoreThroughPtr.ptr`, `LoadThroughPtr.ptr` or a nested expose.
///
/// `InteriorPtrRepr.lowleveltype` is the `{ptr, index}` object. The field
/// name is in the static type, `getinteriorfieldargs` reads it there, and no
/// word of the object carries it. A load or store through the address keeps
/// the name; a call argument, a returned value, a stored value or a
/// comparison gets the element pair in place of `&entries[i].field`, and a
/// callee entered through its native address reads that pair as the field.
/// `same_as` results and link arguments are followed.
pub(crate) fn escaping_field_address(graph: &FunctionGraph) -> Option<EscapingFieldAddress> {
    for (_, op) in graph.iter_block_ops() {
        let (OpKind::InteriorPtrExpose { field, .. }, Some(result)) =
            (&op.kind, op.result.as_ref())
        else {
            continue;
        };
        if let Some(used_by) = field_address_escape(graph, result) {
            return Some(EscapingFieldAddress {
                field: field.name.clone(),
                used_by,
            });
        }
    }
    None
}

fn field_address_escape(graph: &FunctionGraph, address: &Variable) -> Option<String> {
    let mut aliases = vec![address.clone()];
    let mut next = 0;
    while next < aliases.len() {
        let alias = aliases[next].clone();
        next += 1;
        let mut reached = Vec::new();
        for (_, op) in graph.iter_block_ops() {
            if !crate::inline::op_variable_refs(&op.kind).contains(&alias) {
                continue;
            }
            match &op.kind {
                OpKind::LoadThroughPtr { .. } | OpKind::InteriorPtrExpose { .. } => {}
                OpKind::StoreThroughPtr { value, .. } if *value != alias => {}
                OpKind::UnaryOp { op: name, .. } if name == "same_as" => {
                    reached.extend(op.result.clone());
                }
                OpKind::Call { target, .. } => return Some(format!("argument of {target}")),
                kind => return Some(opkind_variant_name(kind).to_string()),
            }
        }
        for block in graph.iter_blocks() {
            let switched = match &block.exitswitch {
                Some(ExitSwitch::Value(var)) => *var == alias,
                Some(ExitSwitch::Fused { args, .. }) => args.contains(&alias),
                Some(ExitSwitch::LastException) | None => false,
            };
            if switched {
                return Some("exitswitch".to_string());
            }
            for link in &block.exits {
                for (position, arg) in link.args.iter().enumerate() {
                    if arg.as_variable() != Some(&alias) {
                        continue;
                    }
                    if link.target == graph.returnblock {
                        return Some("return value".to_string());
                    }
                    if link.target == graph.exceptblock {
                        return Some("raised value".to_string());
                    }
                    reached.extend(graph.block(link.target).inputargs.get(position).cloned());
                }
            }
        }
        for var in reached {
            if !aliases.contains(&var) {
                aliases.push(var);
            }
        }
    }
    None
}

fn identity_exposes_after_stores(graph: &mut FunctionGraph) {
    let mut to_identity: Vec<(crate::model::BlockId, usize)> = Vec::new();
    for (block_id, ops) in graph
        .iter_blocks()
        .map(|b| (b.id, b.operations.clone()))
        .collect::<Vec<_>>()
    {
        for (index, op) in ops.iter().enumerate() {
            let OpKind::InteriorPtrExpose { base, .. } = &op.kind else {
                continue;
            };
            if !producer_is_interior_object(graph, base) {
                panic!(
                    "InteriorPtrExpose of a non-Interior base in graph {}; \
                     PtrRepr.rtype_getitem must malloc the Interior {{ptr,index}} object first",
                    graph.name
                );
            }
            to_identity.push((block_id, index));
        }
    }
    for (id, index) in to_identity {
        let op = &mut graph.block_mut(id).operations[index];
        let OpKind::InteriorPtrExpose { base, ty, .. } = &op.kind else {
            continue;
        };
        // `InteriorPtrRepr.rtype_interior_ptr_expose` is identity of the
        // `{ptr, index}` words; the base is the Interior object.
        let operand = base.clone();
        let result_ty = ty.clone();
        op.kind = OpKind::UnaryOp {
            op: "same_as".to_string(),
            operand,
            result_ty,
        };
    }
}

fn reject_leftover_interior_ops(graph: &FunctionGraph, through_ptr: bool) {
    for (_, op) in graph.iter_block_ops() {
        match &op.kind {
            OpKind::StoreThroughPtr { .. } if through_ptr => panic!(
                "leftover StoreThroughPtr in graph {}; the rtyper must lower \
                 this store-through to setinteriorfield \
                 (InteriorPtrRepr.rtype_store_through_ptr)",
                graph.name
            ),
            OpKind::LoadThroughPtr { .. } if through_ptr => panic!(
                "leftover LoadThroughPtr in graph {}; the rtyper must lower \
                 this load-through to getinteriorfield \
                 (InteriorPtrRepr.rtype_load_through_ptr)",
                graph.name
            ),
            OpKind::InteriorPtrExpose { .. } => panic!(
                "leftover InteriorPtrExpose in graph {}; the rtyper must lower \
                 _interior_ptr._expose before codewriter emission (InteriorPtrRepr)",
                graph.name
            ),
            _ => {}
        }
    }
}

fn remap_graph_uses(graph: &mut FunctionGraph, remap: &impl Fn(&Variable) -> Variable) {
    let block_ids: Vec<_> = graph.iter_blocks().map(|b| b.id).collect();
    for id in block_ids {
        let block = graph.block_mut(id);
        for op in &mut block.operations {
            op.kind = crate::inline::remap_op_kind(&op.kind, remap);
        }
        match &mut block.exitswitch {
            Some(ExitSwitch::Value(var)) => *var = remap(var),
            Some(ExitSwitch::Fused { args, .. }) => {
                for arg in args {
                    *arg = remap(arg);
                }
            }
            Some(ExitSwitch::LastException) | None => {}
        }
        for link in &mut block.exits {
            for arg in &mut link.args {
                *arg = arg.map_value(remap);
            }
            if let Some(arg) = &mut link.last_exception {
                *arg = arg.map_value(remap);
            }
            if let Some(arg) = &mut link.last_exc_value {
                *arg = arg.map_value(remap);
            }
        }
    }
}

#[expect(
    clippy::mutable_key_type,
    reason = "Eq and Hash use immutable identity/value data; interior mutation is excluded, matching RPython identity-keyed dict semantics"
)]
fn resolve_alias(var: &Variable, aliases: &HashMap<Variable, Variable>) -> Variable {
    let mut cur = var.clone();
    let mut seen = HashSet::new();
    while let Some(next) = aliases.get(&cur) {
        if !seen.insert(cur.clone()) {
            break;
        }
        cur = next.clone();
    }
    cur
}

/// `removenoops.remove_same_as`.
#[expect(
    clippy::mutable_key_type,
    reason = "Eq and Hash use immutable identity/value data; interior mutation is excluded, matching RPython identity-keyed dict semantics"
)]
fn remove_same_as_ops(graph: &mut FunctionGraph) {
    let mut aliases: HashMap<Variable, Variable> = HashMap::new();
    for (_, op) in graph.iter_block_ops() {
        let OpKind::UnaryOp {
            op: name, operand, ..
        } = &op.kind
        else {
            continue;
        };
        if name != "same_as" {
            continue;
        }
        if let Some(result) = op.result.as_ref() {
            aliases.insert(result.clone(), operand.clone());
        }
    }
    if aliases.is_empty() {
        return;
    }
    remap_graph_uses(graph, &|var| resolve_alias(var, &aliases));
    let block_ids: Vec<_> = graph.iter_blocks().map(|b| b.id).collect();
    for id in block_ids {
        graph.block_mut(id).operations.retain(|op| {
            !matches!(
                &op.kind,
                OpKind::UnaryOp { op: name, .. } if name == "same_as"
            )
        });
    }
}

#[expect(
    clippy::mutable_key_type,
    reason = "Eq and Hash use immutable identity/value data; interior mutation is excluded, matching RPython identity-keyed dict semantics"
)]
fn interior_malloc_results(graph: &FunctionGraph) -> HashSet<Variable> {
    graph
        .iter_block_ops()
        .filter_map(|(_, op)| match (&op.kind, op.result.as_ref()) {
            (OpKind::New { .. }, Some(result)) if concretetype_is_interior_struct(result) => {
                Some(result.clone())
            }
            _ => None,
        })
        .collect()
}

/// `malloc.py remove_simple_mallocs` / leftover `removenoops.remove_same_as`
/// (`malloc.py remove_mallocs`). Wrapper `getfield` of Interior.ptr /
/// Interior.index becomes the SSA values last stored (or the field's
/// zero default); the Interior malloc is dropped when it does not escape.
fn cleanup_virtual_interior_mallocs(
    graph: &mut FunctionGraph,
    layout: &dyn Fn(&str) -> Option<crate::translator::backendopt::malloc::MallocStructLayout>,
    is_raw_flavor: &dyn Fn(&str) -> bool,
) {
    remove_same_as_ops(graph);
    // `malloc.py remove_mallocs`: when mallocs were removed, drop the typical
    // leftovers with `removenoops.remove_same_as` and
    // `simplify.eliminate_empty_blocks`; the codewriter's later
    // `transform_dead_op_vars` is the third step.
    if crate::translator::backendopt::malloc::remove_simple_mallocs(graph, layout, is_raw_flavor)
        > 0
    {
        remove_same_as_ops(graph);
        crate::model::eliminate_empty_blocks(graph);
    }
}

/// Replace Interior-typed element `getitem` with malloc + `setfield`
/// `ptr` / `index` (`rptr.py` `rtype_getitem`), rewrite each
/// `StoreThroughPtr` whose `ptr` publishes a leaf-TO `SomeInteriorPtr`
/// or an Interior `{ptr,index}` concretetype, rewrite ARRAY.OF field
/// reads of an Interior object to `getinteriorfield`
/// (`InteriorPtrRepr.rtype_getattr`), then identity-rename
/// `InteriorPtrExpose` of an Interior object.
pub(crate) fn rewrite_store_through_ptr(
    graph: &mut FunctionGraph,
    value_to_var: &LegacyToTyped,
    struct_is_repr_transparent: &dyn Fn(&str) -> bool,
    struct_layout: &dyn Fn(
        &str,
    )
        -> Option<crate::translator::backendopt::malloc::MallocStructLayout>,
    is_raw_flavor: &dyn Fn(&str) -> bool,
) {
    rewrite_interior_accesses(
        graph,
        value_to_var,
        struct_is_repr_transparent,
        struct_layout,
        is_raw_flavor,
        true,
    );
}

fn rewrite_interior_accesses(
    graph: &mut FunctionGraph,
    value_to_var: &LegacyToTyped,
    struct_is_repr_transparent: &dyn Fn(&str) -> bool,
    struct_layout: &dyn Fn(
        &str,
    )
        -> Option<crate::translator::backendopt::malloc::MallocStructLayout>,
    is_raw_flavor: &dyn Fn(&str) -> bool,
    reject_through_ptr: bool,
) {
    rewrite_interior_getitem_producers(graph, value_to_var);
    rewrite_block_stores(graph, value_to_var, struct_is_repr_transparent);
    identity_exposes_after_stores(graph);
    reject_leftover_interior_ops(graph, reject_through_ptr);
    cleanup_virtual_interior_mallocs(graph, struct_layout, is_raw_flavor);
}

/// Skip-path scheduling: stamp Call results whose callee returns an
/// Interior object (`rtype_direct_call` / `hop.r_result.lowleveltype`),
/// rewrite Interior-typed load/store-through-pointer and field accesses
/// into interior field operations with an empty `LegacyToTyped`, then
/// lower remaining int-kind address words. `InteriorPtrRepr` is a
/// representation rewrite and does not depend on which annotation route
/// published the graph.
pub(crate) fn lower_unannotated_interior_accesses(
    graph: &mut FunctionGraph,
    struct_is_repr_transparent: &dyn Fn(&str) -> bool,
    struct_layout: &dyn Fn(
        &str,
    )
        -> Option<crate::translator::backendopt::malloc::MallocStructLayout>,
    is_raw_flavor: &dyn Fn(&str) -> bool,
    callee_return_type: &dyn Fn(&CallTarget) -> Option<LowLevelType>,
) {
    stamp_call_results_from_callee_interior(graph, callee_return_type);
    rewrite_interior_accesses(
        graph,
        &LegacyToTyped::new(),
        struct_is_repr_transparent,
        struct_layout,
        is_raw_flavor,
        false,
    );
    lower_through_ptr_without_annotation(graph);
    reject_leftover_interior_ops(graph, true);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::rc::Rc;

    use crate::annotator::model::{SomeInteger, SomeValue};
    use crate::model::{RawWordDescr, ValueType};
    use crate::translator::rtyper::lltypesystem::lltype::{
        Array, GCREF, InteriorOffset, InteriorPtr, Ptr, PtrTarget, Struct, VOID,
    };

    fn gcarray_of_entry(fields: Vec<(String, LowLevelType)>) -> LowLevelType {
        let entry_struct = Struct::new("Entry", fields);
        LowLevelType::Array(Box::new(Array::gc(LowLevelType::Struct(Box::new(
            entry_struct,
        )))))
    }

    fn leaf_interior_ptr_annotation() -> SomeValue {
        SomeValue::InteriorPtr(SomeInteriorPtr::new(InteriorPtr {
            PARENTTYPE: Box::new(gcarray_of_entry(vec![("value".into(), GCREF.clone())])),
            TO: Box::new(GCREF.clone()),
            offsets: vec![
                InteriorOffset::Index(0),
                InteriorOffset::Field("value".into()),
            ],
        }))
    }

    fn store_through_graph(annotation: Option<SomeValue>) -> (FunctionGraph, Variable, Variable) {
        let mut graph = FunctionGraph::new("caller_store");
        let entry = graph.startblock;
        let ptr = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "p".to_string(),
                    ty: ValueType::Ref(None),
                    class_root: None,
                    param: None,
                },
                true,
            )
            .unwrap();
        let value = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "v".to_string(),
                    ty: ValueType::Ref(None),
                    class_root: None,
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.push_inputarg_var(entry, ptr.clone());
        graph.push_inputarg_var(entry, value.clone());
        graph.push_op_var(
            entry,
            OpKind::StoreThroughPtr {
                ptr: ptr.clone(),
                value: value.clone(),
                raw: None,
            },
            false,
        );
        graph.set_return(entry, None);
        if let Some(annotation) = annotation {
            *ptr.annotation.borrow_mut() = Some(Rc::new(annotation));
        }
        (graph, ptr, value)
    }

    fn rewrite_annotated(annotation: SomeValue) {
        let (mut graph, ptr, _value) = store_through_graph(Some(annotation));
        let mut value_to_var = HashMap::new();
        value_to_var.insert(ptr.clone(), ptr.clone());
        rewrite_store_through_ptr(&mut graph, &value_to_var, &|_| false, &|_| None, &|_| false);
    }

    #[test]
    fn rewrite_store_through_ptr_from_leaf_someinteriorptr_emits_interior_field_write() {
        let (mut graph, ptr, _value) = store_through_graph(Some(leaf_interior_ptr_annotation()));
        let mut value_to_var = HashMap::new();
        value_to_var.insert(ptr.clone(), ptr.clone());
        rewrite_store_through_ptr(&mut graph, &value_to_var, &|_| false, &|_| None, &|_| false);
        let writes: Vec<_> = graph
            .iter_block_ops()
            .filter_map(|(_, op)| match &op.kind {
                OpKind::InteriorFieldWrite { item_ty, field, .. } => {
                    Some((item_ty.clone(), field.name.clone()))
                }
                _ => None,
            })
            .collect();
        assert_eq!(writes, vec![(ValueType::Ref(None), "value".to_string())]);
        assert!(
            graph.iter_block_ops().any(|(_, op)| matches!(
                &op.kind,
                OpKind::FieldRead { field, .. } if field.name == "ptr"
            )) && graph.iter_block_ops().any(|(_, op)| matches!(
                &op.kind,
                OpKind::FieldRead { field, .. } if field.name == "index"
            )),
            "unpack Interior.ptr / Interior.index; ops={:?}",
            graph
                .iter_block_ops()
                .map(|(_, op)| format!("{:?}", op.kind))
                .collect::<Vec<_>>()
        );
        assert!(graph.iter_block_ops().all(|(_, op)| !matches!(
            op.kind,
            OpKind::StoreThroughPtr { .. } | OpKind::RawStore { .. }
        )));
    }

    fn signed_word_descr() -> RawWordDescr {
        RawWordDescr {
            item_ty: ValueType::Int,
            itemsize: 8,
            is_item_signed: true,
        }
    }

    fn integer_address_annotation_value() -> SomeValue {
        SomeValue::Integer(SomeInteger::new(false, false))
    }

    fn load_through_graph(
        annotation: SomeValue,
        raw: Option<RawWordDescr>,
    ) -> (FunctionGraph, Variable) {
        let mut graph = FunctionGraph::new("caller_load");
        let entry = graph.startblock;
        let ptr = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "p".to_string(),
                    ty: ValueType::Ref(None),
                    class_root: None,
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.push_inputarg_var(entry, ptr.clone());
        graph
            .push_op_var(
                entry,
                OpKind::LoadThroughPtr {
                    ptr: ptr.clone(),
                    raw,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, None);
        *ptr.annotation.borrow_mut() = Some(Rc::new(annotation));
        (graph, ptr)
    }

    #[test]
    fn load_through_leaf_interior_ptr_is_getinteriorfield() {
        let (mut graph, ptr) =
            load_through_graph(leaf_interior_ptr_annotation(), Some(signed_word_descr()));
        let mut value_to_var = HashMap::new();
        value_to_var.insert(ptr.clone(), ptr.clone());
        rewrite_store_through_ptr(&mut graph, &value_to_var, &|_| false, &|_| None, &|_| false);
        let reads: Vec<_> = graph
            .iter_block_ops()
            .filter_map(|(_, op)| match &op.kind {
                OpKind::InteriorFieldRead { item_ty, field, .. } => {
                    Some((item_ty.clone(), field.name.clone()))
                }
                _ => None,
            })
            .collect();
        assert_eq!(reads, vec![(ValueType::Int, "value".to_string())]);
        assert!(graph.iter_block_ops().all(|(_, op)| !matches!(
            op.kind,
            OpKind::LoadThroughPtr { .. } | OpKind::RawLoad { .. }
        )));
    }

    #[test]
    fn load_through_gc_leaf_interior_ptr_is_getinteriorfield() {
        let (mut graph, ptr) = load_through_graph(leaf_interior_ptr_annotation(), None);
        let mut value_to_var = HashMap::new();
        value_to_var.insert(ptr.clone(), ptr.clone());
        rewrite_store_through_ptr(&mut graph, &value_to_var, &|_| false, &|_| None, &|_| false);
        let reads: Vec<_> = graph
            .iter_block_ops()
            .filter_map(|(_, op)| match &op.kind {
                OpKind::InteriorFieldRead { item_ty, field, .. } => {
                    Some((item_ty.clone(), field.name.clone()))
                }
                _ => None,
            })
            .collect();
        assert_eq!(reads, vec![(ValueType::Ref(None), "value".to_string())]);
        assert!(graph.iter_block_ops().all(|(_, op)| !matches!(
            op.kind,
            OpKind::LoadThroughPtr { .. } | OpKind::RawLoad { .. }
        )));
    }

    /// `rewrite_op_getinteriorfield` returns before the descr for a Void
    /// result, so the load leaves no `getinteriorfield` and no wrapper reads.
    #[test]
    fn load_through_leaf_interior_ptr_with_void_result_emits_nothing() {
        let (mut graph, ptr) =
            load_through_graph(leaf_interior_ptr_annotation(), Some(signed_word_descr()));
        let result = graph
            .iter_block_ops()
            .find_map(|(_, op)| match op.kind {
                OpKind::LoadThroughPtr { .. } => op.result.clone(),
                _ => None,
            })
            .expect("load result");
        FunctionGraph::set_concretetype_of_inline(&result, ConcreteType::Void);
        let mut value_to_var = HashMap::new();
        value_to_var.insert(ptr.clone(), ptr.clone());
        rewrite_store_through_ptr(&mut graph, &value_to_var, &|_| false, &|_| None, &|_| false);
        assert!(graph.iter_block_ops().all(|(_, op)| !matches!(
            op.kind,
            OpKind::LoadThroughPtr { .. }
                | OpKind::InteriorFieldRead { .. }
                | OpKind::FieldRead { .. }
                | OpKind::RawLoad { .. }
        )));
    }

    #[test]
    fn load_through_integer_address_is_raw_load() {
        let (mut graph, ptr) = load_through_graph(
            integer_address_annotation_value(),
            Some(signed_word_descr()),
        );
        let mut value_to_var = HashMap::new();
        value_to_var.insert(ptr.clone(), ptr.clone());
        rewrite_store_through_ptr(&mut graph, &value_to_var, &|_| false, &|_| None, &|_| false);
        let loads: Vec<_> = graph
            .iter_block_ops()
            .filter_map(|(_, op)| match &op.kind {
                OpKind::RawLoad {
                    base,
                    item_ty,
                    itemsize,
                    is_item_signed,
                    ..
                } => Some((base.clone(), item_ty.clone(), *itemsize, *is_item_signed)),
                _ => None,
            })
            .collect();
        assert_eq!(loads.len(), 1);
        assert_eq!(loads[0].0, ptr);
        assert_eq!(loads[0].1, ValueType::Int);
        assert_eq!(loads[0].2, 8);
        assert!(loads[0].3);
        assert!(
            graph
                .iter_block_ops()
                .any(|(_, op)| matches!(op.kind, OpKind::ConstInt(0)))
        );
        assert!(
            graph
                .iter_block_ops()
                .all(|(_, op)| !matches!(op.kind, OpKind::LoadThroughPtr { .. }))
        );
    }

    #[test]
    fn store_through_integer_address_is_raw_store() {
        let mut graph = FunctionGraph::new("caller_store");
        let entry = graph.startblock;
        let ptr = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "p".to_string(),
                    ty: ValueType::Int,
                    class_root: None,
                    param: None,
                },
                true,
            )
            .unwrap();
        let value = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "v".to_string(),
                    ty: ValueType::Int,
                    class_root: None,
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.push_inputarg_var(entry, ptr.clone());
        graph.push_inputarg_var(entry, value.clone());
        graph.push_op_var(
            entry,
            OpKind::StoreThroughPtr {
                ptr: ptr.clone(),
                value: value.clone(),
                raw: Some(signed_word_descr()),
            },
            false,
        );
        graph.set_return(entry, None);
        *ptr.annotation.borrow_mut() = Some(Rc::new(integer_address_annotation_value()));
        let mut value_to_var = HashMap::new();
        value_to_var.insert(ptr.clone(), ptr.clone());
        rewrite_store_through_ptr(&mut graph, &value_to_var, &|_| false, &|_| None, &|_| false);
        let stores: Vec<_> = graph
            .iter_block_ops()
            .filter_map(|(_, op)| match &op.kind {
                OpKind::RawStore {
                    base,
                    value: stored,
                    item_ty,
                    itemsize,
                    is_item_signed,
                    ..
                } => Some((
                    base.clone(),
                    stored.clone(),
                    item_ty.clone(),
                    *itemsize,
                    *is_item_signed,
                )),
                _ => None,
            })
            .collect();
        assert_eq!(stores.len(), 1);
        assert_eq!(stores[0].0, ptr);
        assert_eq!(stores[0].1, value);
        assert_eq!(stores[0].2, ValueType::Int);
        assert_eq!(stores[0].3, 8);
        assert!(stores[0].4);
        assert!(
            graph
                .iter_block_ops()
                .any(|(_, op)| matches!(op.kind, OpKind::ConstInt(0)))
        );
        assert!(
            graph
                .iter_block_ops()
                .all(|(_, op)| !matches!(op.kind, OpKind::StoreThroughPtr { .. }))
        );
    }

    #[test]
    #[should_panic(expected = "rewrite_op_setinteriorfield")]
    fn rewrite_store_through_ptr_nested_extra_field_fails_lowering() {
        let nested = Struct::new("Nested", vec![("value".into(), GCREF.clone())]);
        rewrite_annotated(SomeValue::InteriorPtr(SomeInteriorPtr::new(InteriorPtr {
            PARENTTYPE: Box::new(gcarray_of_entry(vec![(
                "nested".into(),
                LowLevelType::Struct(Box::new(nested)),
            )])),
            TO: Box::new(GCREF.clone()),
            offsets: vec![
                InteriorOffset::Index(0),
                InteriorOffset::Field("nested".into()),
                InteriorOffset::Field("value".into()),
            ],
        })));
    }

    #[test]
    #[should_panic(expected = "rewrite_op_setinteriorfield")]
    fn rewrite_store_through_ptr_field_only_offsets_fails_lowering() {
        rewrite_annotated(SomeValue::InteriorPtr(SomeInteriorPtr::new(InteriorPtr {
            PARENTTYPE: Box::new(gcarray_of_entry(vec![("value".into(), GCREF.clone())])),
            TO: Box::new(GCREF.clone()),
            offsets: vec![InteriorOffset::Field("value".into())],
        })));
    }

    fn container_interior_ptr_annotation() -> SomeValue {
        let entry_struct = Struct::new("Entry", vec![("value".into(), GCREF.clone())]);
        SomeValue::InteriorPtr(SomeInteriorPtr::new(InteriorPtr {
            PARENTTYPE: Box::new(gcarray_of_entry(vec![("value".into(), GCREF.clone())])),
            TO: Box::new(LowLevelType::Struct(Box::new(entry_struct))),
            offsets: vec![InteriorOffset::Index(0)],
        }))
    }

    fn stamp_interior_concretetype(result: &Variable) {
        let SomeValue::InteriorPtr(ip) = container_interior_ptr_annotation() else {
            panic!("container InteriorPtr");
        };
        let item_ty = super::interior_getitem_item_type(&ip).expect("container item");
        let parent =
            crate::translator::rtyper::rmodel::ptr_from_container_lowleveltype(&ip.ll_ptrtype);
        let interior_struct = parent._interior_ptr_type_with_index(&item_ty);
        result.set_concretetype(Some(LowLevelType::Ptr(Box::new(Ptr {
            TO: PtrTarget::Struct(interior_struct),
        }))));
    }

    /// Production `codewriter.rs` path: `rewrite_store_through_ptr` on the
    /// cloned model graph (`get_slot_mut` ArrayRead + expose + store).
    #[test]
    fn production_get_slot_mut_rewrites_array_read_to_setinteriorfield_on_array() {
        use crate::model::{ArrayGcKind, FieldDescriptor};

        let mut graph = FunctionGraph::new("get_slot_mut_store");
        let entry = graph.startblock;
        let entries = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "entries".to_string(),
                    ty: ValueType::Ref(None),
                    class_root: None,
                    param: None,
                },
                true,
            )
            .unwrap();
        let index = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "i".to_string(),
                    ty: ValueType::Int,
                    class_root: None,
                    param: None,
                },
                true,
            )
            .unwrap();
        let value = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "v".to_string(),
                    ty: ValueType::Ref(None),
                    class_root: None,
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.push_inputarg_var(entry, entries.clone());
        graph.push_inputarg_var(entry, index.clone());
        graph.push_inputarg_var(entry, value.clone());
        let elem = graph
            .push_op_var(
                entry,
                OpKind::ArrayRead {
                    base: entries.clone(),
                    index: index.clone(),
                    item_ty: ValueType::Ref(None),
                    array_type_id: None,
                    array: None,
                    nolength: false,
                    gckind: ArrayGcKind::Gc,
                    pure: false,
                    taken_by_address: false,
                },
                true,
            )
            .unwrap();
        let exposed = graph
            .push_op_var(
                entry,
                OpKind::InteriorPtrExpose {
                    base: elem.clone(),
                    field: FieldDescriptor::new("value", Some("Entry".into())),
                    ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        graph.push_op_var(
            entry,
            OpKind::StoreThroughPtr {
                ptr: exposed.clone(),
                value: value.clone(),
                raw: None,
            },
            false,
        );
        graph.set_return(entry, None);
        *elem.annotation.borrow_mut() = Some(Rc::new(container_interior_ptr_annotation()));
        *exposed.annotation.borrow_mut() = Some(Rc::new(leaf_interior_ptr_annotation()));

        let mut value_to_var = HashMap::new();
        value_to_var.insert(elem.clone(), elem.clone());
        value_to_var.insert(exposed.clone(), exposed.clone());
        rewrite_store_through_ptr(&mut graph, &value_to_var, &|_| false, &|_| None, &|_| false);

        let ops: Vec<_> = graph
            .iter_block_ops()
            .map(|(_, op)| format!("{:?}", op.kind))
            .collect();
        assert!(
            graph
                .iter_block_ops()
                .all(|(_, op)| !matches!(op.kind, OpKind::ArrayRead { .. })),
            "element getitem must not remain ArrayRead; ops={ops:?}"
        );
        let writes: Vec<_> = graph
            .iter_block_ops()
            .filter_map(|(_, op)| match &op.kind {
                OpKind::InteriorFieldWrite {
                    base,
                    index: idx,
                    field,
                    ..
                } => Some((base.clone(), idx.clone(), field.name.clone())),
                _ => None,
            })
            .collect();
        assert_eq!(writes.len(), 1, "one InteriorFieldWrite; ops={ops:?}");
        assert_eq!(writes[0].0, entries, "setinteriorfield base is the array");
        assert_eq!(writes[0].1, index, "setinteriorfield index is the index");
        assert_eq!(writes[0].2, "value");
        assert!(
            graph.iter_block_ops().all(|(_, op)| !matches!(
                &op.kind,
                OpKind::FieldRead { field, .. }
                    if field.name == "ptr" && field.owner_root.as_deref() == Some("Interior")
            )),
            "no FieldRead Interior.ptr from an ArrayRead GCREF; ops={ops:?}"
        );
        assert!(
            graph.iter_block_ops().all(|(_, op)| !matches!(
                op.kind,
                OpKind::StoreThroughPtr { .. }
                    | OpKind::InteriorPtrExpose { .. }
                    | OpKind::New { .. }
            )),
            "no leftover store/expose/Interior malloc; ops={ops:?}"
        );
    }

    /// `rptr.py` `pairtype(PtrRepr, IntegerRepr).rtype_getitem`
    /// `hop.inputargs(r_ptr, lltype.Signed)`: an Unsigned index is
    /// `cast_uint_to_int` before the Interior `index` write.
    #[test]
    fn unsigned_array_read_index_casts_to_signed_before_interior_index_write() {
        use crate::model::ArrayGcKind;

        let mut graph = FunctionGraph::new("unsigned_interior_index");
        let entry = graph.startblock;
        let entries = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "entries".to_string(),
                    ty: ValueType::Ref(None),
                    class_root: None,
                    param: None,
                },
                true,
            )
            .unwrap();
        let index = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "i".to_string(),
                    ty: ValueType::Unsigned,
                    class_root: None,
                    param: None,
                },
                true,
            )
            .unwrap();
        index.set_concretetype(Some(LowLevelType::Unsigned));
        graph.push_inputarg_var(entry, entries.clone());
        graph.push_inputarg_var(entry, index.clone());
        let elem = graph
            .push_op_var(
                entry,
                OpKind::ArrayRead {
                    base: entries.clone(),
                    index: index.clone(),
                    item_ty: ValueType::Ref(None),
                    array_type_id: None,
                    array: None,
                    nolength: false,
                    gckind: ArrayGcKind::Gc,
                    pure: false,
                    taken_by_address: false,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(elem.clone()));
        *elem.annotation.borrow_mut() = Some(Rc::new(container_interior_ptr_annotation()));

        let mut value_to_var = HashMap::new();
        value_to_var.insert(elem.clone(), elem.clone());
        rewrite_store_through_ptr(&mut graph, &value_to_var, &|_| false, &|_| None, &|_| false);

        let ops: Vec<_> = graph.iter_block_ops().map(|(_, op)| op).collect();
        let dump: Vec<_> = ops.iter().map(|op| format!("{:?}", op.kind)).collect();
        let cast_pos = ops.iter().position(|op| {
            matches!(
                &op.kind,
                OpKind::UnaryOp { op, .. } if op == "cast_uint_to_int"
            )
        });
        let write_pos = ops.iter().position(|op| {
            matches!(
                &op.kind,
                OpKind::FieldWrite { field, .. }
                    if field.name == "index" && field.owner_root.as_deref() == Some("Interior")
            )
        });
        let (Some(cast_i), Some(write_i)) = (cast_pos, write_pos) else {
            panic!("cast_uint_to_int before Interior.index write; ops={dump:?}");
        };
        assert!(
            cast_i < write_i,
            "cast_uint_to_int must precede the index write; ops={dump:?}"
        );
        let cast_result = ops[cast_i].result.as_ref().expect("cast result");
        let OpKind::FieldWrite { value, .. } = &ops[write_i].kind else {
            unreachable!();
        };
        assert_eq!(
            value.as_variable(),
            Some(cast_result),
            "Interior.index stores the signed cast; ops={dump:?}"
        );
    }

    /// `take_slot` copies `entry_at(slot).key` after getitem mallocs
    /// Interior `{ptr,index}`. `InteriorPtrRepr.rtype_getattr` is
    /// `getinteriorfield`, not `getfield` of Entry.key on Interior.
    #[test]
    fn rewrite_interior_entry_field_read_emits_getinteriorfield() {
        use crate::model::FieldDescriptor;

        let mut graph = FunctionGraph::new("take_slot_key");
        let entry = graph.startblock;
        let input = |graph: &mut FunctionGraph, name: &str, ty: ValueType| {
            graph
                .push_op_var(
                    entry,
                    OpKind::Input {
                        name: name.into(),
                        ty,
                        class_root: None,
                        param: None,
                    },
                    true,
                )
                .unwrap()
        };
        let entries = input(&mut graph, "entries", ValueType::Ref(None));
        let index = input(&mut graph, "i", ValueType::Int);
        graph.push_inputarg_var(entry, entries.clone());
        graph.push_inputarg_var(entry, index.clone());
        let interior = graph
            .push_op_var(
                entry,
                OpKind::New {
                    owner: "Interior".into(),
                    owner_id: None,
                },
                true,
            )
            .unwrap();
        stamp_interior_concretetype(&interior);
        let write = |graph: &mut FunctionGraph, name: &str, value: Variable, ty: ValueType| {
            graph.push_op_var(
                entry,
                OpKind::FieldWrite {
                    base: interior.clone(),
                    field: super::interior_word_field(name, super::interior_owner_id(&interior)),
                    value: LinkArg::Value(value),
                    ty,
                },
                false,
            )
        };
        write(&mut graph, "ptr", entries.clone(), ValueType::Ref(None));
        write(&mut graph, "index", index.clone(), ValueType::Int);
        let key = graph
            .push_op_var(
                entry,
                OpKind::FieldRead {
                    base: interior,
                    field: FieldDescriptor::new("key", Some("Entry".into())),
                    ty: ValueType::Ref(None),
                    pure: false,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(key));
        rewrite_store_through_ptr(&mut graph, &HashMap::new(), &|_| false, &|_| None, &|_| {
            false
        });
        let reads: Vec<_> = graph
            .iter_block_ops()
            .filter_map(|(_, op)| match &op.kind {
                OpKind::InteriorFieldRead {
                    base,
                    index: idx,
                    field,
                    ..
                } => Some((base.clone(), idx.clone(), field.name.clone())),
                _ => None,
            })
            .collect();
        assert_eq!(reads, vec![(entries, index, "key".into())]);
        assert!(graph.iter_block_ops().all(|(_, op)| {
            !matches!(&op.kind, OpKind::FieldRead { field, .. } if field.name == "key")
                && !matches!(op.kind, OpKind::New { .. })
        }));
    }

    #[test]
    fn element_field_write_through_interior_wrapper_is_setinteriorfield() {
        use crate::model::FieldDescriptor;

        let mut graph = FunctionGraph::new("take_slot_value");
        let entry = graph.startblock;
        let input = |graph: &mut FunctionGraph, name: &str, ty: ValueType| {
            graph
                .push_op_var(
                    entry,
                    OpKind::Input {
                        name: name.into(),
                        ty,
                        class_root: None,
                        param: None,
                    },
                    true,
                )
                .unwrap()
        };
        let entries = input(&mut graph, "entries", ValueType::Ref(None));
        let index = input(&mut graph, "i", ValueType::Int);
        let value = input(&mut graph, "v", ValueType::Ref(None));
        graph.push_inputarg_var(entry, entries.clone());
        graph.push_inputarg_var(entry, index.clone());
        graph.push_inputarg_var(entry, value.clone());
        let interior = graph
            .push_op_var(
                entry,
                OpKind::New {
                    owner: "Interior".into(),
                    owner_id: None,
                },
                true,
            )
            .unwrap();
        stamp_interior_concretetype(&interior);
        let write = |graph: &mut FunctionGraph, name: &str, stored: Variable, ty: ValueType| {
            graph.push_op_var(
                entry,
                OpKind::FieldWrite {
                    base: interior.clone(),
                    field: super::interior_word_field(name, super::interior_owner_id(&interior)),
                    value: LinkArg::Value(stored),
                    ty,
                },
                false,
            )
        };
        write(&mut graph, "ptr", entries, ValueType::Ref(None));
        write(&mut graph, "index", index, ValueType::Int);
        graph.push_op_var(
            entry,
            OpKind::FieldWrite {
                base: interior,
                field: FieldDescriptor::new("value", Some("Entry".into())),
                value: LinkArg::Value(value),
                ty: ValueType::Ref(None),
            },
            false,
        );
        graph.set_return(entry, None);
        rewrite_store_through_ptr(&mut graph, &HashMap::new(), &|_| false, &|_| None, &|_| {
            false
        });
        let writes: Vec<_> = graph
            .iter_block_ops()
            .filter_map(|(_, op)| match &op.kind {
                OpKind::InteriorFieldWrite { field, .. } => Some(field.name.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(writes, vec!["value".to_string()]);
        assert!(graph.iter_block_ops().all(|(_, op)| {
            !matches!(
                &op.kind,
                OpKind::FieldWrite { field, .. } if field.owner_root.as_deref() == Some("Entry")
            )
        }));
    }

    /// Skip-path `Call` result whose concretetype is the Interior
    /// `{ptr,index}` wrapper: element FieldWrites become
    /// `InteriorFieldWrite` even with an empty `LegacyToTyped`.
    #[test]
    fn unannotated_interior_call_result_field_writes_become_interior_field_writes() {
        use crate::model::{CallTarget, FieldDescriptor};

        let mut graph = FunctionGraph::new("call_result_entry_store");
        let entry = graph.startblock;
        let input = |graph: &mut FunctionGraph, name: &str, ty: ValueType| {
            graph
                .push_op_var(
                    entry,
                    OpKind::Input {
                        name: name.into(),
                        ty,
                        class_root: None,
                        param: None,
                    },
                    true,
                )
                .unwrap()
        };
        let entries = input(&mut graph, "entries", ValueType::Ref(None));
        let index = input(&mut graph, "i", ValueType::Int);
        let value = input(&mut graph, "v", ValueType::Ref(None));
        let n = input(&mut graph, "n", ValueType::Int);
        graph.push_inputarg_var(entry, entries.clone());
        graph.push_inputarg_var(entry, index.clone());
        graph.push_inputarg_var(entry, value.clone());
        graph.push_inputarg_var(entry, n.clone());
        let interior = graph
            .push_op_var(
                entry,
                OpKind::Call {
                    target: CallTarget::function_path(["entry_at"]),
                    args: crate::model::call_args(vec![entries, index]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        stamp_interior_concretetype(&interior);
        graph.push_op_var(
            entry,
            OpKind::FieldWrite {
                base: interior.clone(),
                field: FieldDescriptor::new("value", Some("Entry".into())),
                value: LinkArg::Value(value),
                ty: ValueType::Ref(None),
            },
            false,
        );
        graph.push_op_var(
            entry,
            OpKind::FieldWrite {
                base: interior,
                field: FieldDescriptor::new("n", Some("Entry".into())),
                value: LinkArg::Value(n),
                ty: ValueType::Int,
            },
            false,
        );
        graph.set_return(entry, None);
        lower_unannotated_interior_accesses(&mut graph, &|_| false, &|_| None, &|_| false, &|_| {
            None
        });
        let writes: Vec<_> = graph
            .iter_block_ops()
            .filter_map(|(_, op)| match &op.kind {
                OpKind::InteriorFieldWrite { field, .. } => Some(field.name.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(writes, vec!["value".to_string(), "n".to_string()]);
        assert!(graph.iter_block_ops().all(|(_, op)| {
            !matches!(
                &op.kind,
                OpKind::FieldWrite { field, .. } if field.owner_root.as_deref() == Some("Entry")
            )
        }));
    }

    /// Skip-path `Call` whose result has no Interior concretetype: the
    /// callee graph returns an Interior object, so the result is stamped
    /// (`rtype_direct_call` / `hop.r_result`) and element FieldWrites
    /// become `InteriorFieldWrite`.
    #[test]
    fn unannotated_call_returning_interior_field_writes_become_interior_stores() {
        use crate::model::{CallTarget, FieldDescriptor};

        let callee = unannotated_cell_getitem_graph(false);
        let interior_ty = super::graph_interior_return_type(&callee)
            .expect("callee ArrayRead of a container item is Interior");
        let mut graph = FunctionGraph::new("call_result_entry_store_unstamped");
        let entry = graph.startblock;
        let input = |graph: &mut FunctionGraph, name: &str, ty: ValueType| {
            graph
                .push_op_var(
                    entry,
                    OpKind::Input {
                        name: name.into(),
                        ty,
                        class_root: None,
                        param: None,
                    },
                    true,
                )
                .unwrap()
        };
        let entries = input(&mut graph, "entries", ValueType::Ref(None));
        let index = input(&mut graph, "i", ValueType::Int);
        let value = input(&mut graph, "v", ValueType::Ref(None));
        let n = input(&mut graph, "n", ValueType::Int);
        graph.push_inputarg_var(entry, entries.clone());
        graph.push_inputarg_var(entry, index.clone());
        graph.push_inputarg_var(entry, value.clone());
        graph.push_inputarg_var(entry, n.clone());
        let interior = graph
            .push_op_var(
                entry,
                OpKind::Call {
                    target: CallTarget::function_path(["callee_getitem"]),
                    args: crate::model::call_args(vec![entries, index]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        assert!(
            !concretetype_is_interior_struct(&interior),
            "Call result starts without Interior concretetype"
        );
        graph.push_op_var(
            entry,
            OpKind::FieldWrite {
                base: interior.clone(),
                field: FieldDescriptor::new("value", Some("Entry".into())),
                value: LinkArg::Value(value),
                ty: ValueType::Ref(None),
            },
            false,
        );
        graph.push_op_var(
            entry,
            OpKind::FieldWrite {
                base: interior.clone(),
                field: FieldDescriptor::new("n", Some("Entry".into())),
                value: LinkArg::Value(n),
                ty: ValueType::Int,
            },
            false,
        );
        graph.set_return(entry, None);
        let interior_ty_for_lookup = interior_ty.clone();
        lower_unannotated_interior_accesses(
            &mut graph,
            &|_| false,
            &|_| None,
            &|_| false,
            &|target| match target {
                CallTarget::FunctionPath { segments, .. }
                    if segments.last().map(String::as_str) == Some("callee_getitem") =>
                {
                    Some(interior_ty_for_lookup.clone())
                }
                _ => None,
            },
        );
        assert!(
            concretetype_is_interior_struct(&interior),
            "Call result is stamped with the callee Interior type"
        );
        let writes: Vec<_> = graph
            .iter_block_ops()
            .filter_map(|(_, op)| match &op.kind {
                OpKind::InteriorFieldWrite { field, .. } => Some(field.name.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(writes, vec!["value".to_string(), "n".to_string()]);
        assert!(graph.iter_block_ops().all(|(_, op)| {
            !matches!(
                &op.kind,
                OpKind::FieldWrite { field, .. } if field.owner_root.as_deref() == Some("Entry")
            )
        }));
    }

    /// Skip-path `StoreThroughPtr` / `LoadThroughPtr` of an Interior-typed
    /// GcArray-of-struct element pointer: stamp the Call result, rewrite
    /// to `setinteriorfield` / `getinteriorfield`, and do not lower the
    /// element pointer as a Ref-typed raw address.
    #[test]
    fn unannotated_store_through_interior_pointer_becomes_interior_store() {
        use crate::model::CallTarget;

        let SomeValue::InteriorPtr(ip) = container_interior_ptr_annotation() else {
            panic!("container InteriorPtr");
        };
        let item_ty = super::interior_getitem_item_type(&ip).expect("container item");
        let parent =
            crate::translator::rtyper::rmodel::ptr_from_container_lowleveltype(&ip.ll_ptrtype);
        let interior_ty = LowLevelType::Ptr(Box::new(Ptr {
            TO: PtrTarget::Struct(parent._interior_ptr_type_with_index(&item_ty)),
        }));
        let mut graph = FunctionGraph::new("call_result_through_ptr");
        let entry = graph.startblock;
        let input = |graph: &mut FunctionGraph, name: &str, ty: ValueType| {
            graph
                .push_op_var(
                    entry,
                    OpKind::Input {
                        name: name.into(),
                        ty,
                        class_root: None,
                        param: None,
                    },
                    true,
                )
                .unwrap()
        };
        let entries = input(&mut graph, "entries", ValueType::Ref(None));
        let index = input(&mut graph, "i", ValueType::Int);
        let value = input(&mut graph, "v", ValueType::Ref(None));
        graph.push_inputarg_var(entry, entries.clone());
        graph.push_inputarg_var(entry, index.clone());
        graph.push_inputarg_var(entry, value.clone());
        let interior = graph
            .push_op_var(
                entry,
                OpKind::Call {
                    target: CallTarget::function_path(["callee_getitem"]),
                    args: crate::model::call_args(vec![entries, index]),
                    result_ty: ValueType::Ref(None),
                },
                true,
            )
            .unwrap();
        assert!(
            !concretetype_is_interior_struct(&interior),
            "Call result starts without Interior concretetype"
        );
        let gcref_word = RawWordDescr {
            item_ty: ValueType::Ref(None),
            itemsize: 8,
            is_item_signed: false,
        };
        graph.push_op_var(
            entry,
            OpKind::StoreThroughPtr {
                ptr: interior.clone(),
                value: value.clone(),
                raw: Some(gcref_word.clone()),
            },
            false,
        );
        let loaded = graph
            .push_op_var(
                entry,
                OpKind::LoadThroughPtr {
                    ptr: interior.clone(),
                    raw: Some(gcref_word),
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(loaded));
        let interior_ty_for_lookup = interior_ty.clone();
        lower_unannotated_interior_accesses(
            &mut graph,
            &|_| false,
            &|_| None,
            &|_| false,
            &|target| match target {
                CallTarget::FunctionPath { segments, .. }
                    if segments.last().map(String::as_str) == Some("callee_getitem") =>
                {
                    Some(interior_ty_for_lookup.clone())
                }
                _ => None,
            },
        );
        assert!(
            concretetype_is_interior_struct(&interior),
            "Call result is stamped with the callee Interior type"
        );
        let ops: Vec<_> = graph
            .iter_block_ops()
            .map(|(_, op)| format!("{:?}", op.kind))
            .collect();
        let writes: Vec<_> = graph
            .iter_block_ops()
            .filter_map(|(_, op)| match &op.kind {
                OpKind::InteriorFieldWrite { field, .. } => Some(field.name.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(writes, vec!["value".to_string()], "ops={ops:?}");
        let reads: Vec<_> = graph
            .iter_block_ops()
            .filter_map(|(_, op)| match &op.kind {
                OpKind::InteriorFieldRead { field, .. } => Some(field.name.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(reads, vec!["value".to_string()], "ops={ops:?}");
        assert!(
            graph.iter_block_ops().any(|(_, op)| matches!(
                &op.kind,
                OpKind::FieldRead { field, .. }
                    if field.name == "ptr" && field.owner_root.as_deref() == Some("Interior")
            )) && graph.iter_block_ops().any(|(_, op)| matches!(
                &op.kind,
                OpKind::FieldRead { field, .. }
                    if field.name == "index" && field.owner_root.as_deref() == Some("Interior")
            )),
            "unpack Interior.ptr / Interior.index; ops={ops:?}"
        );
        assert!(
            graph.iter_block_ops().all(|(_, op)| !matches!(
                op.kind,
                OpKind::StoreThroughPtr { .. }
                    | OpKind::LoadThroughPtr { .. }
                    | OpKind::RawStore { .. }
                    | OpKind::RawLoad { .. }
            )),
            "no leftover through-ptr or raw address word; ops={ops:?}"
        );
    }

    /// `InteriorPtrRepr.rtype_setattr` / `rewrite_op_setinteriorfield`
    /// pass a `Constant` value through; a FieldWrite of an Interior-backed
    /// base with `LinkArg::Const` rewrites to InteriorFieldWrite carrying
    /// that constant.
    #[test]
    fn element_field_write_of_const_int_keeps_constant_operand() {
        use crate::flowspace::model::Constant;
        use crate::model::FieldDescriptor;

        let mut graph = FunctionGraph::new("take_slot_const");
        let entry = graph.startblock;
        let input = |graph: &mut FunctionGraph, name: &str, ty: ValueType| {
            graph
                .push_op_var(
                    entry,
                    OpKind::Input {
                        name: name.into(),
                        ty,
                        class_root: None,
                        param: None,
                    },
                    true,
                )
                .unwrap()
        };
        let entries = input(&mut graph, "entries", ValueType::Ref(None));
        let index = input(&mut graph, "i", ValueType::Int);
        graph.push_inputarg_var(entry, entries.clone());
        graph.push_inputarg_var(entry, index.clone());
        let interior = graph
            .push_op_var(
                entry,
                OpKind::New {
                    owner: "Interior".into(),
                    owner_id: None,
                },
                true,
            )
            .unwrap();
        stamp_interior_concretetype(&interior);
        let write = |graph: &mut FunctionGraph, name: &str, stored: Variable, ty: ValueType| {
            graph.push_op_var(
                entry,
                OpKind::FieldWrite {
                    base: interior.clone(),
                    field: super::interior_word_field(name, super::interior_owner_id(&interior)),
                    value: LinkArg::Value(stored),
                    ty,
                },
                false,
            )
        };
        write(&mut graph, "ptr", entries, ValueType::Ref(None));
        write(&mut graph, "index", index, ValueType::Int);
        graph.push_op_var(
            entry,
            OpKind::FieldWrite {
                base: interior,
                field: FieldDescriptor::new("value", Some("Entry".into())),
                value: LinkArg::Const(Constant::new(ConstValue::Int(1))),
                ty: ValueType::Int,
            },
            false,
        );
        graph.set_return(entry, None);
        rewrite_store_through_ptr(&mut graph, &HashMap::new(), &|_| false, &|_| None, &|_| {
            false
        });
        let writes: Vec<_> = graph
            .iter_block_ops()
            .filter_map(|(_, op)| match &op.kind {
                OpKind::InteriorFieldWrite { field, value, .. } => {
                    Some((field.name.clone(), value.clone()))
                }
                _ => None,
            })
            .collect();
        assert_eq!(writes.len(), 1, "one InteriorFieldWrite");
        assert_eq!(writes[0].0, "value");
        assert!(
            matches!(
                &writes[0].1,
                LinkArg::Const(c) if matches!(c.value, ConstValue::Int(1))
            ),
            "constant must stay a Constant operand, got {:?}",
            writes[0].1
        );
        assert!(graph.iter_block_ops().all(|(_, op)| {
            !matches!(
                &op.kind,
                OpKind::FieldWrite { field, .. } if field.owner_root.as_deref() == Some("Entry")
            )
        }));
    }

    #[test]
    #[should_panic(expected = "unexpected array(struct(struct))")]
    fn container_field_read_through_interior_wrapper_panics() {
        use crate::model::FieldDescriptor;

        let mut graph = FunctionGraph::new("container_inner");
        let entry = graph.startblock;
        let input = |graph: &mut FunctionGraph, name: &str, ty: ValueType| {
            graph
                .push_op_var(
                    entry,
                    OpKind::Input {
                        name: name.into(),
                        ty,
                        class_root: None,
                        param: None,
                    },
                    true,
                )
                .unwrap()
        };
        let entries = input(&mut graph, "entries", ValueType::Ref(None));
        let index = input(&mut graph, "i", ValueType::Int);
        graph.push_inputarg_var(entry, entries.clone());
        graph.push_inputarg_var(entry, index.clone());
        let interior = graph
            .push_op_var(
                entry,
                OpKind::New {
                    owner: "Interior".into(),
                    owner_id: None,
                },
                true,
            )
            .unwrap();
        let inner = Struct::new(
            "Inner",
            vec![
                ("x".into(), GCREF.clone()),
                ("y".into(), LowLevelType::Signed),
            ],
        );
        let parent = gcarray_of_entry(vec![(
            "inner".into(),
            LowLevelType::Struct(Box::new(inner)),
        )]);
        let item_ty = match &parent {
            LowLevelType::Array(arr) => arr.OF.clone(),
            _ => panic!("container parent"),
        };
        let ip = SomeInteriorPtr::new(InteriorPtr {
            PARENTTYPE: Box::new(parent),
            TO: Box::new(item_ty.clone()),
            offsets: vec![InteriorOffset::Index(0)],
        });
        let parent_ptr =
            crate::translator::rtyper::rmodel::ptr_from_container_lowleveltype(&ip.ll_ptrtype);
        let interior_struct = parent_ptr._interior_ptr_type_with_index(&item_ty);
        interior.set_concretetype(Some(LowLevelType::Ptr(Box::new(Ptr {
            TO: PtrTarget::Struct(interior_struct),
        }))));
        let inner_read = graph
            .push_op_var(
                entry,
                OpKind::FieldRead {
                    base: interior,
                    field: FieldDescriptor::new("inner", Some("Entry".into())),
                    ty: ValueType::Ref(None),
                    pure: false,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(inner_read));
        rewrite_store_through_ptr(&mut graph, &HashMap::new(), &|_| false, &|_| None, &|_| {
            false
        });
    }

    fn one_field_key_struct() -> Struct {
        Struct::new("Key", vec![("inner".into(), GCREF.clone())])
    }

    fn rewrite_one_field_key_read(
        struct_is_repr_transparent: &dyn Fn(&str) -> bool,
    ) -> FunctionGraph {
        use crate::model::FieldDescriptor;

        let mut graph = FunctionGraph::new("one_field_key");
        let entry = graph.startblock;
        let input = |graph: &mut FunctionGraph, name: &str, ty: ValueType| {
            graph
                .push_op_var(
                    entry,
                    OpKind::Input {
                        name: name.into(),
                        ty,
                        class_root: None,
                        param: None,
                    },
                    true,
                )
                .unwrap()
        };
        let entries = input(&mut graph, "entries", ValueType::Ref(None));
        let index = input(&mut graph, "i", ValueType::Int);
        graph.push_inputarg_var(entry, entries.clone());
        graph.push_inputarg_var(entry, index.clone());
        let interior = graph
            .push_op_var(
                entry,
                OpKind::New {
                    owner: "Interior".into(),
                    owner_id: None,
                },
                true,
            )
            .unwrap();
        let parent = gcarray_of_entry(vec![(
            "key".into(),
            LowLevelType::Struct(Box::new(one_field_key_struct())),
        )]);
        let item_ty = match &parent {
            LowLevelType::Array(arr) => arr.OF.clone(),
            _ => panic!("container parent"),
        };
        let ip = SomeInteriorPtr::new(InteriorPtr {
            PARENTTYPE: Box::new(parent),
            TO: Box::new(item_ty.clone()),
            offsets: vec![InteriorOffset::Index(0)],
        });
        let parent_ptr =
            crate::translator::rtyper::rmodel::ptr_from_container_lowleveltype(&ip.ll_ptrtype);
        let interior_struct = parent_ptr._interior_ptr_type_with_index(&item_ty);
        interior.set_concretetype(Some(LowLevelType::Ptr(Box::new(Ptr {
            TO: PtrTarget::Struct(interior_struct),
        }))));
        let key = graph
            .push_op_var(
                entry,
                OpKind::FieldRead {
                    base: interior,
                    field: FieldDescriptor::new("key", Some("Entry".into())),
                    ty: ValueType::Ref(None),
                    pure: false,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(key));
        rewrite_store_through_ptr(
            &mut graph,
            &HashMap::new(),
            struct_is_repr_transparent,
            &|_| None,
            &|_| false,
        );
        graph
    }

    #[test]
    fn transparent_one_field_nested_key_is_getinteriorfield() {
        let graph = rewrite_one_field_key_read(&|_| true);
        let reads: Vec<_> = graph
            .iter_block_ops()
            .filter_map(|(_, op)| match &op.kind {
                OpKind::InteriorFieldRead { field, .. } => Some(field.name.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(reads, vec!["key".to_string()]);
    }

    #[test]
    #[should_panic(expected = "unexpected array(struct(struct))")]
    fn nontransparent_one_field_nested_key_is_rejected() {
        rewrite_one_field_key_read(&|_| false);
    }

    #[test]
    fn field_read_named_index_of_element_is_interior_field_read() {
        use crate::model::FieldDescriptor;

        let mut graph = FunctionGraph::new("entry_index_field");
        let entry = graph.startblock;
        let input = |graph: &mut FunctionGraph, name: &str, ty: ValueType| {
            graph
                .push_op_var(
                    entry,
                    OpKind::Input {
                        name: name.into(),
                        ty,
                        class_root: None,
                        param: None,
                    },
                    true,
                )
                .unwrap()
        };
        let entries = input(&mut graph, "entries", ValueType::Ref(None));
        let index = input(&mut graph, "i", ValueType::Int);
        graph.push_inputarg_var(entry, entries.clone());
        graph.push_inputarg_var(entry, index.clone());
        let SomeValue::InteriorPtr(ip) = container_interior_ptr_annotation() else {
            panic!("container InteriorPtr");
        };
        let item_ty = super::interior_getitem_item_type(&ip).expect("container item");
        let interior = graph.alloc_value_var();
        let malloc_ops = super::interior_getitem_malloc_ops(
            &mut graph,
            interior.clone(),
            entries.clone(),
            index.clone(),
            &item_ty,
            &ip,
        );
        graph.block_mut(entry).operations.extend(malloc_ops);
        let read = graph
            .push_op_var(
                entry,
                OpKind::FieldRead {
                    base: interior,
                    field: FieldDescriptor::new("index", Some("Entry".into()))
                        .with_owner_id(Some(majit_ir::descr::StructId::from_canonical("Entry"))),
                    ty: ValueType::Int,
                    pure: false,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(read));
        rewrite_store_through_ptr(&mut graph, &HashMap::new(), &|_| false, &|_| None, &|_| {
            false
        });
        let reads: Vec<_> = graph
            .iter_block_ops()
            .filter_map(|(_, op)| match &op.kind {
                OpKind::InteriorFieldRead { field, .. } => Some(field.name.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(reads, vec!["index".to_string()]);
        assert!(
            graph.iter_block_ops().all(|(_, op)| {
                !matches!(
                    &op.kind,
                    OpKind::FieldRead { field, .. } if field.owner_root.as_deref() == Some("Entry")
                )
            }),
            "no FieldRead of owner Entry remains; ops={:?}",
            graph
                .iter_block_ops()
                .map(|(_, op)| format!("{:?}", op.kind))
                .collect::<Vec<_>>()
        );
    }

    /// A stamped `getfield` of the wrapper word stays `getfield`.
    /// `getinteriorfieldargs` reads `INTERIOR_TYPE._names`; rewriting it
    /// to `getinteriorfield` would look the word up on `ARRAY.OF`.
    #[test]
    fn stamped_wrapper_ptr_on_hinted_interior_stays_field_read() {
        let mut graph = FunctionGraph::new("unstamped_interior_ptr");
        let entry = graph.startblock;
        let array = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "entries".into(),
                    ty: ValueType::Ref(None),
                    class_root: None,
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.push_inputarg_var(entry, array);
        let interior = graph
            .push_op_var(
                entry,
                OpKind::New {
                    owner: "Interior".into(),
                    owner_id: None,
                },
                true,
            )
            .unwrap();
        stamp_interior_concretetype(&interior);
        let owner_id = super::interior_owner_id(&interior);
        let ptr = graph
            .push_op_var(
                entry,
                OpKind::FieldRead {
                    base: interior,
                    field: super::interior_word_field("ptr", owner_id),
                    ty: ValueType::Ref(None),
                    pure: false,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(ptr));
        // Stop before `cleanup_virtual_interior_mallocs`: that pass folds
        // a kept wrapper `getfield` away, which hides the decision.
        rewrite_block_stores(&mut graph, &HashMap::new(), &|_| false);
        let ops: Vec<_> = graph
            .iter_block_ops()
            .map(|(_, op)| format!("{:?}", op.kind))
            .collect();
        assert!(
            graph.iter_block_ops().any(|(_, op)| matches!(
                &op.kind,
                OpKind::FieldRead { field, .. }
                    if field.name == "ptr" && field.owner_root.as_deref() == Some("Interior")
            )),
            "wrapper ptr stays a FieldRead; ops={ops:?}"
        );
        assert!(
            graph.iter_block_ops().all(|(_, op)| !matches!(
                &op.kind,
                OpKind::InteriorFieldRead { field, .. } if field.name == "ptr"
            )),
            "wrapper ptr is not getinteriorfield; ops={ops:?}"
        );
    }

    /// Item STRUCT fields are not `ptr` or `index`. An unstamped
    /// wrapper word is stamped with `interior_struct_id` of the hinted
    /// STRUCT (`descr.py` `get_field_descr` keys the descr by it) and
    /// stays `getfield`.
    #[test]
    fn unstamped_wrapper_words_on_hinted_interior_are_stamped() {
        let mut graph = FunctionGraph::new("unstamped_interior_words");
        let entry = graph.startblock;
        let array = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "entries".into(),
                    ty: ValueType::Ref(None),
                    class_root: None,
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.push_inputarg_var(entry, array);
        let interior = graph
            .push_op_var(
                entry,
                OpKind::New {
                    owner: "Interior".into(),
                    owner_id: None,
                },
                true,
            )
            .unwrap();
        stamp_interior_concretetype(&interior);
        let hinted = match interior.concretetype() {
            Some(LowLevelType::Ptr(ptr)) => match ptr.TO {
                PtrTarget::Struct(s) => s,
                _ => panic!("interior STRUCT"),
            },
            _ => panic!("interior STRUCT"),
        };
        let owner =
            crate::codewriter::call::interior_struct_id(&hinted).expect("interior_struct_id");
        let read = |graph: &mut FunctionGraph, name: &str, ty: ValueType| {
            graph
                .push_op_var(
                    entry,
                    OpKind::FieldRead {
                        base: interior.clone(),
                        field: super::interior_word_field(name, None),
                        ty,
                        pure: false,
                    },
                    true,
                )
                .unwrap()
        };
        let ptr = read(&mut graph, "ptr", ValueType::Ref(None));
        let _index = read(&mut graph, "index", ValueType::Int);
        graph.set_return(entry, Some(ptr));
        // Stop before `cleanup_virtual_interior_mallocs`: that pass folds
        // a kept wrapper `getfield` away, which hides the decision.
        rewrite_block_stores(&mut graph, &HashMap::new(), &|_| false);
        let reads: Vec<_> = graph
            .iter_block_ops()
            .filter_map(|(_, op)| match &op.kind {
                OpKind::FieldRead { field, .. } => Some((field.name.clone(), field.owner_id)),
                _ => None,
            })
            .collect();
        assert_eq!(
            reads,
            vec![
                ("ptr".to_string(), Some(owner)),
                ("index".to_string(), Some(owner)),
            ],
            "unstamped wrapper words stay FieldRead and take the interior STRUCT id"
        );
    }

    /// `ARRAY.OF` names `index` as well as the wrapper word.
    /// `descr.py` `get_field_descr` keys the descr by STRUCT, so an
    /// unstamped descriptor cannot choose one; the producer must stamp
    /// `owner_id`.
    #[test]
    #[should_panic(
        expected = "graph ambiguous_index_word: unstamped field index is also a field of item struct Entry; the producer must stamp owner_id"
    )]
    fn unstamped_index_word_is_ambiguous_when_item_struct_has_index() {
        use crate::model::FieldDescriptor;

        let mut graph = FunctionGraph::new("ambiguous_index_word");
        let entry = graph.startblock;
        let interior = graph
            .push_op_var(
                entry,
                OpKind::New {
                    owner: "Interior".into(),
                    owner_id: None,
                },
                true,
            )
            .unwrap();
        let parent = gcarray_of_entry(vec![("index".into(), LowLevelType::Signed)]);
        let item_ty = match &parent {
            LowLevelType::Array(arr) => arr.OF.clone(),
            _ => panic!("container parent"),
        };
        let ip = SomeInteriorPtr::new(InteriorPtr {
            PARENTTYPE: Box::new(parent),
            TO: Box::new(item_ty.clone()),
            offsets: vec![InteriorOffset::Index(0)],
        });
        let parent_ptr =
            crate::translator::rtyper::rmodel::ptr_from_container_lowleveltype(&ip.ll_ptrtype);
        let interior_struct = parent_ptr._interior_ptr_type_with_index(&item_ty);
        interior.set_concretetype(Some(LowLevelType::Ptr(Box::new(Ptr {
            TO: PtrTarget::Struct(interior_struct),
        }))));
        let read = graph
            .push_op_var(
                entry,
                OpKind::FieldRead {
                    base: interior,
                    field: FieldDescriptor::new("index", Some("Entry".into())),
                    ty: ValueType::Int,
                    pure: false,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(read));
        rewrite_block_stores(&mut graph, &HashMap::new(), &|_| false);
    }

    #[test]
    fn new_named_interior_without_interior_ptr_type_is_not_a_wrapper() {
        use crate::model::FieldDescriptor;

        let mut graph = FunctionGraph::new("named_interior");
        let entry = graph.startblock;
        let a = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "a".into(),
                    ty: ValueType::Ref(None),
                    class_root: None,
                    param: None,
                },
                true,
            )
            .unwrap();
        graph.push_inputarg_var(entry, a.clone());
        let interior = graph
            .push_op_var(
                entry,
                OpKind::New {
                    owner: "Interior".into(),
                    owner_id: None,
                },
                true,
            )
            .unwrap();
        graph.push_op_var(
            entry,
            OpKind::FieldWrite {
                base: interior.clone(),
                field: FieldDescriptor::new("ptr", Some("Interior".into())),
                value: LinkArg::Value(a.clone()),
                ty: ValueType::Ref(None),
            },
            false,
        );
        let r0 = graph
            .push_op_var(
                entry,
                OpKind::FieldRead {
                    base: interior,
                    field: FieldDescriptor::new("ptr", Some("Interior".into())),
                    ty: ValueType::Ref(None),
                    pure: false,
                },
                true,
            )
            .unwrap();
        graph.set_return(entry, Some(r0));
        rewrite_store_through_ptr(&mut graph, &HashMap::new(), &|_| false, &|_| None, &|_| {
            false
        });
        let ops: Vec<_> = graph
            .iter_block_ops()
            .map(|(_, op)| format!("{:?}", op.kind))
            .collect();
        assert!(
            graph.iter_block_ops().any(
                |(_, op)| matches!(&op.kind, OpKind::New { owner, .. } if owner == "Interior")
            ),
            "New Interior without interior_ptr_type stays; ops={ops:?}"
        );
        assert!(
            graph.iter_block_ops().any(|(_, op)| matches!(
                &op.kind,
                OpKind::FieldRead { field, .. }
                    if field.name == "ptr" && field.owner_root.as_deref() == Some("Interior")
            )),
            "FieldRead Interior.ptr stays; ops={ops:?}"
        );
    }

    fn unannotated_cell_getitem_graph(with_void_payload_read: bool) -> FunctionGraph {
        use crate::model::{ArrayGcKind, FieldDescriptor};

        let cell = Struct::new("Cell", vec![("payload".into(), VOID)]);
        let array_ll = Array::gc(LowLevelType::Struct(Box::new(cell)));
        let array_ct = LowLevelType::Ptr(Box::new(Ptr {
            TO: PtrTarget::Array(array_ll),
        }));
        let mut graph = FunctionGraph::new("cell_getitem");
        let entry = graph.startblock;
        let array = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "array".into(),
                    ty: ValueType::Ref(None),
                    class_root: None,
                    param: None,
                },
                true,
            )
            .unwrap();
        array.set_concretetype(Some(array_ct));
        let index = graph
            .push_op_var(
                entry,
                OpKind::Input {
                    name: "index".into(),
                    ty: ValueType::Int,
                    class_root: None,
                    param: None,
                },
                true,
            )
            .unwrap();
        index.set_concretetype(Some(LowLevelType::Signed));
        graph.push_inputarg_var(entry, array.clone());
        graph.push_inputarg_var(entry, index.clone());
        let elem = graph
            .push_op_var(
                entry,
                OpKind::ArrayRead {
                    base: array,
                    index,
                    item_ty: ValueType::Ref(None),
                    array_type_id: Some("GcArray<Cell>".into()),
                    array: None,
                    nolength: false,
                    gckind: ArrayGcKind::Gc,
                    pure: false,
                    taken_by_address: false,
                },
                true,
            )
            .unwrap();
        if with_void_payload_read {
            let payload = graph
                .push_op_var(
                    entry,
                    OpKind::FieldRead {
                        base: elem,
                        field: FieldDescriptor::new("payload", Some("Cell".into())),
                        ty: ValueType::Void,
                        pure: false,
                    },
                    true,
                )
                .unwrap();
            payload.set_concretetype(Some(VOID));
            graph.set_return(entry, None);
        } else {
            graph.set_return(entry, Some(elem));
        }
        graph
    }

    /// `pairtype(PtrRepr, IntegerRepr).rtype_getitem`: a Skip-path
    /// ArrayRead of a GcArray of container item becomes Interior
    /// `{ptr,index}` from the array shape, without a published
    /// SomeInteriorPtr annotation.
    #[test]
    fn unannotated_gcarray_of_container_getitem_mallocs_interior() {
        let mut graph = unannotated_cell_getitem_graph(false);
        rewrite_interior_getitem_producers(&mut graph, &LegacyToTyped::new());
        assert!(
            !graph
                .iter_block_ops()
                .any(|(_, op)| matches!(op.kind, OpKind::ArrayRead { .. }))
        );
        assert!(
            graph.iter_block_ops().any(
                |(_, op)| matches!(&op.kind, OpKind::New { owner, .. } if owner == "Interior")
            )
        );
        assert_eq!(
            graph
                .iter_block_ops()
                .filter(|(_, op)| matches!(
                    &op.kind,
                    OpKind::FieldWrite { field, .. }
                        if field.owner_root.as_deref() == Some("Interior")
                            && matches!(field.name.as_str(), "ptr" | "index")
                ))
                .count(),
            2,
        );
        assert!(
            !graph.iter_block_ops().any(|(_, op)| {
                matches!(
                    &op.kind,
                    OpKind::ArrayRead {
                        item_ty: ValueType::Ref(_),
                        array,
                        ..
                    } if array.as_ref().is_some_and(|a| a.OF.is_container_type())
                )
            }),
            "getarrayitem_gc_r of a struct-item array is impossible after rtype_getitem"
        );
    }

    #[test]
    fn unannotated_gcarray_of_container_void_payload_interior_read_is_dropped() {
        let mut graph = unannotated_cell_getitem_graph(true);
        rewrite_store_through_ptr(
            &mut graph,
            &LegacyToTyped::new(),
            &|_| false,
            &|_| None,
            &|_| false,
        );
        assert!(
            graph.iter_block_ops().all(|(_, op)| {
                !matches!(
                    &op.kind,
                    OpKind::FieldRead { field, .. } if field.name == "payload"
                ) && !matches!(op.kind, OpKind::ArrayRead { .. })
                    && !matches!(
                        &op.kind,
                        OpKind::InteriorFieldRead { field, .. } if field.name == "payload"
                    )
            }),
            "Void payload read is gone; ops={:?}",
            graph
                .iter_block_ops()
                .map(|(_, op)| format!("{:?}", op.kind))
                .collect::<Vec<_>>()
        );
    }
}
