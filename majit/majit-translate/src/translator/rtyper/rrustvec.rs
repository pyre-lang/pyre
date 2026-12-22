//! A Rust `alloc::vec::Vec<T>` of primitive items — the raw-flavoured
//! counterpart of `lltypesystem/rlist.py`'s resizable `ListRepr`.
//!
//! A value is a pointer to the raw three-word header, so its lowleveltype is
//! `Ptr(Struct(raw) "RustVec" {ptr, len, cap})` in `majit_ir::rvec` word order
//! and its kind is `int`. The item buffer is a raw `Array(ITEM)` with no
//! length header, for every admitted item: the interpreter treats `Vec`
//! contents as untraced and roots them where it allocates, and the lowering
//! keeps that contract rather than giving the buffer GC semantics the
//! interpreter lacks. Storage is that raw header, not a GC array.
//!
//! [`RustVecRepr::new`] admits every primitive item and records its byte
//! stride. Stride-dependent helpers exist only where
//! [`rust_vec_item_kind_of_item`] answers; a missing leaf fails at the op
//! (issue #2793). Stride-independent ops (length, bool, header `len`)
//! rtype for every admitted item. Operations that have a leaf call the
//! `ll_vec_*` helper [`majit_ir::rvec`] names for it and the item kind,
//! the way `ListRepr` calls the `ll_*` helpers of `lltypesystem/rlist.py`.

use std::sync::Arc;

use majit_ir::rvec::{
    SliceOp, VEC_CAP_WORD, VEC_LEN_WORD, VEC_PTR_WORD, VecItemKind, VecOp, slice_helper_path,
    vec_helper_path,
};

use crate::annotator::model::{SomeObjectTrait, SomeValue};
use crate::flowspace::model::{
    Block, BlockRef, BlockRefExt, ConstValue, Constant, FunctionGraph, GraphFunc, Hlvalue, Link,
    LinkRef, SpaceOperation, Variable,
};
use crate::flowspace::pygraph::PyGraph;
use crate::model::ConcreteType;
use crate::translator::rtyper::error::TyperError;
use crate::translator::rtyper::lltypesystem::lltype::{
    Array, FuncType, GCREF, GcKind, LowLevelType, Ptr, PtrTarget, Struct, functionptr,
};
use crate::translator::rtyper::rlist::{
    FixedSizeListRepr, ListIteratorRepr, ListLayout, ll_vec_copy_from_fixed_list_helper,
    ll_vec_copy_from_fixed_list_into, rtype_bltn_list_via_ll_copy,
    rtype_delslice_via_ll_listdelslice, rtype_getslice_via_ll_listslice,
};
use crate::translator::rtyper::rmodel::{
    RTypeResult, Repr, ReprState, hop_arg_const_string, inputconst_from_lltype,
};
use crate::translator::rtyper::rtyper::{
    ConvertedTo, GenopResult, HighLevelOp, LowLevelOpList, helper_pygraph_from_graph,
    variable_with_lltype, void_field_const,
};

/// Struct hint marking the `RustVec` header lltype.
pub const RUST_VEC_HINT: &str = "rust_vec";

/// `Ptr(Struct(raw) "RustVec" {...})` over `item`, with the header fields in
/// `VEC_{PTR,LEN,CAP}_WORD` order.
pub fn rust_vec_lltype(item: &LowLevelType) -> LowLevelType {
    let items = LowLevelType::Ptr(Box::new(Ptr {
        TO: PtrTarget::Array(Array::with_hints(
            item.clone(),
            vec![("nolength".into(), ConstValue::Bool(true))],
        )),
    }));
    let mut fields = [
        (VEC_PTR_WORD, ("ptr".to_string(), items)),
        (VEC_LEN_WORD, ("len".to_string(), LowLevelType::Signed)),
        (VEC_CAP_WORD, ("cap".to_string(), LowLevelType::Signed)),
    ];
    fields.sort_by_key(|(word, _)| *word);
    LowLevelType::Ptr(Box::new(Ptr {
        TO: PtrTarget::Struct(Struct::with_hints(
            "RustVec",
            fields.into_iter().map(|(_, field)| field).collect(),
            vec![(RUST_VEC_HINT.into(), ConstValue::Bool(true))],
        )),
    }))
}

/// The item lltype of a [`rust_vec_lltype`] header pointer.
pub fn rust_vec_item_lltype(ty: &LowLevelType) -> Option<&LowLevelType> {
    let LowLevelType::Ptr(items) = rust_vec_ptr_lltype(ty)? else {
        return None;
    };
    let PtrTarget::Array(array) = &items.TO else {
        return None;
    };
    Some(&array.OF)
}

/// The `ptr` field of a [`rust_vec_lltype`] header: `Ptr(Array(ITEM))`.
pub fn rust_vec_ptr_lltype(ty: &LowLevelType) -> Option<&LowLevelType> {
    let LowLevelType::Ptr(ptr) = ty else {
        return None;
    };
    let PtrTarget::Struct(header) = &ptr.TO else {
        return None;
    };
    header._hints.get(RUST_VEC_HINT)?;
    header._flds.get("ptr")
}

/// Register kind of an item lltype.
pub fn vec_item_kind_of(item: &LowLevelType) -> Option<VecItemKind> {
    match crate::model::getkind(item) {
        ConcreteType::Signed => Some(VecItemKind::Int),
        ConcreteType::GcRef => Some(VecItemKind::Ref),
        ConcreteType::Float => Some(VecItemKind::Float),
        ConcreteType::Void | ConcreteType::Unknown => None,
    }
}

/// Leaf kind of a [`rust_vec_lltype`] header pointer.
///
/// [`rust_vec_item_kind_of_item`] is the leaf-selection predicate: a
/// header whose item is Char / Bool / UniChar / SingleFloat / a narrow
/// int answers `None` (issue #2793). That is not an Int fallback.
/// [`RustVecRepr::new`] still admits those items; a missing leaf fails
/// at the op.
pub fn rust_vec_item_kind(ty: &LowLevelType) -> Option<VecItemKind> {
    rust_vec_item_lltype(ty).and_then(rust_vec_item_kind_of_item)
}

/// Registry-key segment of one item lowleveltype `rust_vec_lltype` accepts.
///
/// `rlist.py` `ll_copy` specializes per LIST type, so `Signed` and
/// `Unsigned` are different rows even though both are the int register
/// kind. `llannotation.py` `lltype_to_annotation` maps them to distinct
/// `SomeInteger` annotations. An item lowleveltype outside this set
/// answers `None`.
pub fn rust_vec_item_key_segment(item: &LowLevelType) -> Option<&'static str> {
    match item {
        LowLevelType::Signed => Some("Signed"),
        LowLevelType::Unsigned => Some("Unsigned"),
        LowLevelType::Float => Some("Float"),
        other if other == &*GCREF => Some("GCREF"),
        _ => None,
    }
}

/// Leaf-selection predicate for a RustVec item lltype.
///
/// [`RustVecRepr::new`] admits every primitive item and does not
/// consult this helper. A `Some` kind is exactly the item types that
/// have a stride-dependent `ll_vec_*` / copy leaf today. `None` is a
/// missing leaf, raised at the op that would select one (issue #2793).
/// Do not widen this set here.
///
/// `rrawarray.py` `ll_copy_list_to_raw_array` and `rgc.ll_arraycopy`
/// are per-ITEM with `sizeof(ITEM)` folded in. A copy of a RustVec
/// buffer still uses this predicate to pick `_i` / `_r` / `_f` and
/// never a word-stride leaf for a narrower item.
///
/// `history.py` `getkind` returns `'int'` for `llmemory.Address` and
/// for any raw (non-GC) `Ptr`. Both are one machine pointer wide by
/// definition, and the `_i` copy leaf strides by `size_of::<usize>()`.
///
/// 1. [`rust_vec_item_key_segment`] first, so `getkind` is never
///    reached for an inline Struct or FixedSizeArray: `Signed` /
///    `Unsigned` → Int, `Float` → Float, `GCREF` → Ref.
/// 2. A GC pointer (`Ptr` with gckind Gc or Prebuilt) whose
///    `rffi::sizeof` equals `rffi::sizeof(GCREF)` → Ref.
/// 3. `Address` → Int (`history.py` `getkind`). Pointer-width by
///    definition; never compared to `sizeof(Signed)`.
/// 4. A raw (non-GC, non-Prebuilt) `Ptr` → Int (`history.py`
///    `getkind`; `CCHARP`, a raw struct pointer). Pointer-width by
///    definition; never compared to `sizeof(Signed)`.
/// 5. Any other `is_number()` item whose `rffi::sizeof` equals
///    `rffi::sizeof(Signed)` → Int (word-size rule).
/// 6. Everything else → None: no leaf. Narrow items (Char, Bool,
///    UniChar, SingleFloat, a narrow int) stay None. Admission of
///    those primitives is [`RustVecRepr::new`]; the op that would
///    select a leaf raises `TyperError` (issue #2793).
///
/// wasm32 `Signed` is 8 bytes while the `_i` leaf bakes
/// `size_of::<usize>()` = 4. That width question is issue #2791
/// and is unchanged from main.
pub fn rust_vec_item_kind_of_item(item: &LowLevelType) -> Option<VecItemKind> {
    if let Some(segment) = rust_vec_item_key_segment(item) {
        return match segment {
            "Signed" | "Unsigned" => Some(VecItemKind::Int),
            "Float" => Some(VecItemKind::Float),
            "GCREF" => Some(VecItemKind::Ref),
            _ => None,
        };
    }
    if matches!(item, LowLevelType::Address) {
        return Some(VecItemKind::Int);
    }
    if let LowLevelType::Ptr(ptr) = item {
        if matches!(ptr._gckind(), GcKind::Gc | GcKind::Prebuilt)
            && item_nbytes(item) == item_nbytes(&*GCREF)
        {
            return Some(VecItemKind::Ref);
        }
        if !matches!(ptr._gckind(), GcKind::Gc | GcKind::Prebuilt) {
            return Some(VecItemKind::Int);
        }
    }
    if item.is_number() && item_nbytes(item) == item_nbytes(&LowLevelType::Signed) {
        return Some(VecItemKind::Int);
    }
    None
}

/// `rffi.sizeof(ITEM)` as a positive byte count, or `None`.
fn item_nbytes(item: &LowLevelType) -> Option<i64> {
    match crate::translator::rtyper::lltypesystem::rffi::sizeof(item) {
        Ok(ConstValue::Int(n)) if n > 0 => Some(n),
        _ => None,
    }
}

/// Primitive item lowleveltypes [`RustVecRepr::new`] admits: `is_number()`,
/// Char / UniChar / Bool / SingleFloat / Float, Address, Ptr (GC or raw).
/// Inline Struct / FixedSizeArray / Void stay refused at the repr.
fn is_primitive_rust_vec_item(item: &LowLevelType) -> bool {
    item.is_number()
        || matches!(
            item,
            LowLevelType::Char
                | LowLevelType::UniChar
                | LowLevelType::Bool
                | LowLevelType::SingleFloat
                | LowLevelType::Float
                | LowLevelType::Address
                | LowLevelType::Ptr(_)
        )
}

/// `TyperError` for a stride-dependent op that has no leaf for `item`.
pub(crate) fn rust_vec_no_leaf_error(op: &str, item: &LowLevelType) -> TyperError {
    let stride = item_nbytes(item).unwrap_or(0);
    TyperError::message(format!(
        "RustVecRepr: no {op} leaf for item {} (stride {stride}), issue #2793",
        item.short_name()
    ))
}

fn vec_op_name(op: VecOp) -> &'static str {
    match op {
        VecOp::NewEmpty => "newemptylist",
        VecOp::NewHint => "newlist_hint",
        VecOp::AllocAndSet => "alloc_and_set",
        VecOp::Length => "len",
        VecOp::GetItem => "getitem",
        VecOp::SetItem => "setitem",
        VecOp::Append => "push",
        VecOp::Reverse => "reverse",
        VecOp::Free => "free",
        VecOp::Items => "items",
        VecOp::ExtendFromSlice => "extend_from_slice",
        VecOp::Extend => "extend",
        VecOp::Prepend => "prepend",
        VecOp::InsertNonneg => "insert",
        VecOp::NewFixed => "newlist",
        VecOp::PopZero => "pop_zero",
        VecOp::PopNonneg => "pop_nonneg",
        VecOp::Resize => "resize",
        VecOp::CloneFrom => "clone_from",
    }
}

#[derive(Debug)]
pub struct RustVecRepr {
    state: ReprState,
    lltype: LowLevelType,
    item_repr: Arc<dyn Repr>,
    /// `Some` exactly where [`rust_vec_item_kind_of_item`] answers.
    kind: Option<VecItemKind>,
    /// `rffi.sizeof` of the item, the real byte stride of the buffer.
    item_stride: i64,
}

impl RustVecRepr {
    /// Admit every primitive item. Records the real byte stride and the
    /// leaf kind (`None` when [`rust_vec_item_kind_of_item`] has no leaf).
    /// A missing leaf is not refused here; the op that would select one
    /// raises [`rust_vec_no_leaf_error`].
    pub fn new(item_repr: Arc<dyn Repr>) -> Result<Self, TyperError> {
        let item = item_repr.lowleveltype().clone();
        if !is_primitive_rust_vec_item(&item) {
            return Err(TyperError::message(format!(
                "RustVecRepr: item lltype {} is not a primitive",
                item.short_name()
            )));
        }
        let item_stride = item_nbytes(&item).ok_or_else(|| {
            TyperError::message(format!(
                "RustVecRepr: item lltype {} has no sizeof",
                item.short_name()
            ))
        })?;
        let kind = rust_vec_item_kind_of_item(&item);
        Ok(RustVecRepr {
            state: ReprState::new(),
            lltype: rust_vec_lltype(&item),
            item_repr,
            kind,
            item_stride,
        })
    }

    pub fn item_kind(&self) -> Option<VecItemKind> {
        self.kind
    }

    pub fn item_stride(&self) -> i64 {
        self.item_stride
    }

    /// Item repr `rlist.py ListRepr.item_repr` carries for `hop.inputargs`.
    pub fn item_repr(&self) -> &Arc<dyn Repr> {
        &self.item_repr
    }

    fn require_kind(&self, op: &str) -> Result<VecItemKind, TyperError> {
        self.kind
            .ok_or_else(|| rust_vec_no_leaf_error(op, self.item_lltype()))
    }

    /// The helper this repr lowers `op` to. A missing kind is a
    /// `TyperError` at this op, never a word-stride leaf for a narrower
    /// item.
    pub fn helper_path(&self, op: VecOp) -> Result<&'static str, TyperError> {
        Ok(vec_helper_path(op, self.require_kind(vec_op_name(op))?))
    }

    fn item_lltype(&self) -> &LowLevelType {
        self.item_repr.lowleveltype()
    }

    /// `direct_call(<helper for op>, *args_v)` with the given signature.
    fn call_helper(
        &self,
        hop: &HighLevelOp,
        op: VecOp,
        args_v: Vec<Hlvalue>,
        args: Vec<LowLevelType>,
        result: LowLevelType,
    ) -> RTypeResult {
        genop_helper_call(hop, self.helper_path(op)?, args_v, args, result)
    }
}

pub(crate) fn genop_helper_call(
    hop: &HighLevelOp,
    path: &str,
    args_v: Vec<Hlvalue>,
    args: Vec<LowLevelType>,
    result: LowLevelType,
) -> RTypeResult {
    let fptr = functionptr(
        FuncType {
            args,
            result: result.clone(),
        },
        path,
        None,
        Some(path.to_string()),
    );
    let fptr_type = LowLevelType::Ptr(Box::new(fptr._TYPE.clone()));
    let c_func = inputconst_from_lltype(&fptr_type, &ConstValue::LLPtr(Box::new(fptr)))?;
    let mut call_args = Vec::with_capacity(args_v.len() + 1);
    call_args.push(Hlvalue::Constant(c_func));
    call_args.extend(args_v);
    Ok(hop.genop("direct_call", call_args, GenopResult::LLType(result)))
}

fn signed_const(n: i64) -> Hlvalue {
    Hlvalue::Constant(Constant::with_concretetype(
        ConstValue::Int(n),
        LowLevelType::Signed,
    ))
}

fn bool_const(b: bool) -> Hlvalue {
    Hlvalue::Constant(Constant::with_concretetype(
        ConstValue::Bool(b),
        LowLevelType::Bool,
    ))
}

fn none_void_const() -> Hlvalue {
    Hlvalue::Constant(Constant::with_concretetype(
        ConstValue::None,
        LowLevelType::Void,
    ))
}

fn rlib_funcptr(
    path: &'static str,
    args: Vec<LowLevelType>,
    result: LowLevelType,
) -> Result<Constant, TyperError> {
    let fptr = functionptr(
        FuncType { args, result },
        path,
        None,
        Some(path.to_string()),
    );
    let fptr_type = LowLevelType::Ptr(Box::new(fptr._TYPE.clone()));
    inputconst_from_lltype(&fptr_type, &ConstValue::LLPtr(Box::new(fptr)))
}

fn vec_resize_ge_path(kind: VecItemKind) -> &'static str {
    match kind {
        VecItemKind::Int => "majit_rlib::lltypesystem::rvec::ll_vec_resize_ge_i",
        VecItemKind::Ref => "majit_rlib::lltypesystem::rvec::ll_vec_resize_ge_r",
        VecItemKind::Float => "majit_rlib::lltypesystem::rvec::ll_vec_resize_ge_f",
    }
}

fn vec_resize_le_path(kind: VecItemKind) -> &'static str {
    match kind {
        VecItemKind::Int => "majit_rlib::lltypesystem::rvec::ll_vec_resize_le_i",
        VecItemKind::Ref => "majit_rlib::lltypesystem::rvec::ll_vec_resize_le_r",
        VecItemKind::Float => "majit_rlib::lltypesystem::rvec::ll_vec_resize_le_f",
    }
}

fn push_direct_call(block: &BlockRef, fptr: Constant, args: Vec<Hlvalue>, result: Variable) {
    let mut call_args = Vec::with_capacity(args.len() + 1);
    call_args.push(Hlvalue::Constant(fptr));
    call_args.extend(args);
    block.borrow_mut().operations.push(SpaceOperation::new(
        "direct_call",
        call_args,
        Hlvalue::Variable(result),
    ));
}

fn push_direct_call_void(block: &BlockRef, fptr: Constant, args: Vec<Hlvalue>) {
    push_direct_call(
        block,
        fptr,
        args,
        variable_with_lltype("v", LowLevelType::Void),
    );
}

fn resize_len_funcptr(
    kind: VecItemKind,
    ptr_lltype: LowLevelType,
    ge: bool,
) -> Result<Constant, TyperError> {
    rlib_funcptr(
        if ge {
            vec_resize_ge_path(kind)
        } else {
            vec_resize_le_path(kind)
        },
        vec![ptr_lltype, LowLevelType::Signed],
        LowLevelType::Void,
    )
}

fn return_void_link(graph: &FunctionGraph) -> LinkRef {
    Link::new(
        vec![none_void_const()],
        Some(graph.returnblock.clone()),
        None,
    )
    .into_ref()
}

/// `v.resize(n, fill)` (`rlist.py`):
/// `n <= len` → `_ll_list_resize_le` / `ll_listdelslice_startonly`;
/// `n > len` → `_ll_list_resize_ge` then `ll_setitem_fast` for `[len, n)`.
fn build_ll_vec_resize_helper_graph(
    name: &str,
    kind: VecItemKind,
    ptr_lltype: LowLevelType,
    item_lltype: LowLevelType,
) -> Result<PyGraph, TyperError> {
    let l_arg = variable_with_lltype("l", ptr_lltype.clone());
    let n_arg = variable_with_lltype("n", LowLevelType::Signed);
    let fill_arg = variable_with_lltype("fill", item_lltype.clone());
    let startblock = Block::shared(vec![
        Hlvalue::Variable(l_arg.clone()),
        Hlvalue::Variable(n_arg.clone()),
        Hlvalue::Variable(fill_arg.clone()),
    ]);
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(variable_with_lltype("result", LowLevelType::Void)),
    );

    let old_len = variable_with_lltype("old_len", LowLevelType::Signed);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "getfield",
        vec![Hlvalue::Variable(l_arg.clone()), void_field_const("len")],
        Hlvalue::Variable(old_len.clone()),
    ));
    let shrink = variable_with_lltype("shrink", LowLevelType::Bool);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "int_le",
        vec![
            Hlvalue::Variable(n_arg.clone()),
            Hlvalue::Variable(old_len.clone()),
        ],
        Hlvalue::Variable(shrink.clone()),
    ));

    let l_shrink = variable_with_lltype("l", ptr_lltype.clone());
    let n_shrink = variable_with_lltype("n", LowLevelType::Signed);
    let shrink_block = Block::shared(vec![
        Hlvalue::Variable(l_shrink.clone()),
        Hlvalue::Variable(n_shrink.clone()),
    ]);
    let l_grow = variable_with_lltype("l", ptr_lltype.clone());
    let n_grow = variable_with_lltype("n", LowLevelType::Signed);
    let fill_grow = variable_with_lltype("fill", item_lltype.clone());
    let old_len_grow = variable_with_lltype("old_len", LowLevelType::Signed);
    let grow_block = Block::shared(vec![
        Hlvalue::Variable(l_grow.clone()),
        Hlvalue::Variable(n_grow.clone()),
        Hlvalue::Variable(fill_grow.clone()),
        Hlvalue::Variable(old_len_grow.clone()),
    ]);
    let l_loop = variable_with_lltype("l", ptr_lltype.clone());
    let n_loop = variable_with_lltype("n", LowLevelType::Signed);
    let fill_loop = variable_with_lltype("fill", item_lltype.clone());
    let i_loop = variable_with_lltype("i", LowLevelType::Signed);
    let loop_block = Block::shared(vec![
        Hlvalue::Variable(l_loop.clone()),
        Hlvalue::Variable(n_loop.clone()),
        Hlvalue::Variable(fill_loop.clone()),
        Hlvalue::Variable(i_loop.clone()),
    ]);
    let l_fill = variable_with_lltype("l", ptr_lltype.clone());
    let n_fill = variable_with_lltype("n", LowLevelType::Signed);
    let fill_item = variable_with_lltype("fill", item_lltype.clone());
    let i_fill = variable_with_lltype("i", LowLevelType::Signed);
    let fill_block = Block::shared(vec![
        Hlvalue::Variable(l_fill.clone()),
        Hlvalue::Variable(n_fill.clone()),
        Hlvalue::Variable(fill_item.clone()),
        Hlvalue::Variable(i_fill.clone()),
    ]);

    startblock.borrow_mut().exitswitch = Some(Hlvalue::Variable(shrink));
    startblock.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(l_arg.clone()),
                Hlvalue::Variable(n_arg.clone()),
            ],
            Some(shrink_block.clone()),
            Some(bool_const(true)),
        )
        .into_ref(),
        Link::new(
            vec![
                Hlvalue::Variable(l_arg),
                Hlvalue::Variable(n_arg),
                Hlvalue::Variable(fill_arg),
                Hlvalue::Variable(old_len),
            ],
            Some(grow_block.clone()),
            Some(bool_const(false)),
        )
        .into_ref(),
    ]);

    push_direct_call_void(
        &shrink_block,
        resize_len_funcptr(kind, ptr_lltype.clone(), false)?,
        vec![Hlvalue::Variable(l_shrink), Hlvalue::Variable(n_shrink)],
    );
    shrink_block.closeblock(vec![return_void_link(&graph)]);

    push_direct_call_void(
        &grow_block,
        resize_len_funcptr(kind, ptr_lltype.clone(), true)?,
        vec![
            Hlvalue::Variable(l_grow.clone()),
            Hlvalue::Variable(n_grow.clone()),
        ],
    );
    grow_block.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(l_grow),
                Hlvalue::Variable(n_grow),
                Hlvalue::Variable(fill_grow),
                Hlvalue::Variable(old_len_grow),
            ],
            Some(loop_block.clone()),
            None,
        )
        .into_ref(),
    ]);

    let cont = variable_with_lltype("cont", LowLevelType::Bool);
    loop_block.borrow_mut().operations.push(SpaceOperation::new(
        "int_lt",
        vec![
            Hlvalue::Variable(i_loop.clone()),
            Hlvalue::Variable(n_loop.clone()),
        ],
        Hlvalue::Variable(cont.clone()),
    ));
    loop_block.borrow_mut().exitswitch = Some(Hlvalue::Variable(cont));
    loop_block.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(l_loop.clone()),
                Hlvalue::Variable(n_loop.clone()),
                Hlvalue::Variable(fill_loop.clone()),
                Hlvalue::Variable(i_loop),
            ],
            Some(fill_block.clone()),
            Some(bool_const(true)),
        )
        .into_ref(),
        Link::new(
            vec![none_void_const()],
            Some(graph.returnblock.clone()),
            Some(bool_const(false)),
        )
        .into_ref(),
    ]);

    let setitem_fn = rlib_funcptr(
        vec_helper_path(VecOp::SetItem, kind),
        vec![ptr_lltype, LowLevelType::Signed, item_lltype],
        LowLevelType::Void,
    )?;
    push_direct_call_void(
        &fill_block,
        setitem_fn,
        vec![
            Hlvalue::Variable(l_fill.clone()),
            Hlvalue::Variable(i_fill.clone()),
            Hlvalue::Variable(fill_item.clone()),
        ],
    );
    let next_i = variable_with_lltype("i", LowLevelType::Signed);
    fill_block.borrow_mut().operations.push(SpaceOperation::new(
        "int_add",
        vec![Hlvalue::Variable(i_fill), signed_const(1)],
        Hlvalue::Variable(next_i.clone()),
    ));
    fill_block.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(l_fill),
                Hlvalue::Variable(n_fill),
                Hlvalue::Variable(fill_item),
                Hlvalue::Variable(next_i),
            ],
            Some(loop_block),
            None,
        )
        .into_ref(),
    ]);

    let func = GraphFunc::new(
        name.to_string(),
        Constant::new(ConstValue::Dict(Default::default())),
    );
    graph.func = Some(func.clone());
    Ok(helper_pygraph_from_graph(
        graph,
        vec!["l".to_string(), "n".to_string(), "fill".to_string()],
        func,
    ))
}

/// `dst.clone_from(&src)`: resize dst to `len(src)` (`_ll_list_resize_le`
/// or `_ll_list_resize_ge`) then `rgc.ll_arraycopy(src.items, dst.items, 0, 0, n)`.
fn build_ll_vec_clone_from_helper_graph(
    name: &str,
    kind: VecItemKind,
    ptr_lltype: LowLevelType,
) -> Result<PyGraph, TyperError> {
    let dst = variable_with_lltype("dst", ptr_lltype.clone());
    let src = variable_with_lltype("src", ptr_lltype.clone());
    let startblock = Block::shared(vec![
        Hlvalue::Variable(dst.clone()),
        Hlvalue::Variable(src.clone()),
    ]);
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(variable_with_lltype("result", LowLevelType::Void)),
    );

    let src_len = variable_with_lltype("src_len", LowLevelType::Signed);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "getfield",
        vec![Hlvalue::Variable(src.clone()), void_field_const("len")],
        Hlvalue::Variable(src_len.clone()),
    ));
    let dst_len = variable_with_lltype("dst_len", LowLevelType::Signed);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "getfield",
        vec![Hlvalue::Variable(dst.clone()), void_field_const("len")],
        Hlvalue::Variable(dst_len.clone()),
    ));
    let shrink = variable_with_lltype("shrink", LowLevelType::Bool);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "int_le",
        vec![
            Hlvalue::Variable(src_len.clone()),
            Hlvalue::Variable(dst_len),
        ],
        Hlvalue::Variable(shrink.clone()),
    ));

    let dst_shrink = variable_with_lltype("dst", ptr_lltype.clone());
    let src_shrink = variable_with_lltype("src", ptr_lltype.clone());
    let n_shrink = variable_with_lltype("n", LowLevelType::Signed);
    let shrink_block = Block::shared(vec![
        Hlvalue::Variable(dst_shrink.clone()),
        Hlvalue::Variable(src_shrink.clone()),
        Hlvalue::Variable(n_shrink.clone()),
    ]);
    let dst_grow = variable_with_lltype("dst", ptr_lltype.clone());
    let src_grow = variable_with_lltype("src", ptr_lltype.clone());
    let n_grow = variable_with_lltype("n", LowLevelType::Signed);
    let grow_block = Block::shared(vec![
        Hlvalue::Variable(dst_grow.clone()),
        Hlvalue::Variable(src_grow.clone()),
        Hlvalue::Variable(n_grow.clone()),
    ]);
    let dst_copy = variable_with_lltype("dst", ptr_lltype.clone());
    let src_copy = variable_with_lltype("src", ptr_lltype.clone());
    let n_copy = variable_with_lltype("n", LowLevelType::Signed);
    let copy_block = Block::shared(vec![
        Hlvalue::Variable(dst_copy.clone()),
        Hlvalue::Variable(src_copy.clone()),
        Hlvalue::Variable(n_copy.clone()),
    ]);

    startblock.borrow_mut().exitswitch = Some(Hlvalue::Variable(shrink));
    startblock.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(dst.clone()),
                Hlvalue::Variable(src.clone()),
                Hlvalue::Variable(src_len.clone()),
            ],
            Some(shrink_block.clone()),
            Some(bool_const(true)),
        )
        .into_ref(),
        Link::new(
            vec![
                Hlvalue::Variable(dst),
                Hlvalue::Variable(src),
                Hlvalue::Variable(src_len),
            ],
            Some(grow_block.clone()),
            Some(bool_const(false)),
        )
        .into_ref(),
    ]);

    push_direct_call_void(
        &shrink_block,
        resize_len_funcptr(kind, ptr_lltype.clone(), false)?,
        vec![
            Hlvalue::Variable(dst_shrink.clone()),
            Hlvalue::Variable(n_shrink.clone()),
        ],
    );
    shrink_block.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(dst_shrink),
                Hlvalue::Variable(src_shrink),
                Hlvalue::Variable(n_shrink),
            ],
            Some(copy_block.clone()),
            None,
        )
        .into_ref(),
    ]);

    push_direct_call_void(
        &grow_block,
        resize_len_funcptr(kind, ptr_lltype.clone(), true)?,
        vec![
            Hlvalue::Variable(dst_grow.clone()),
            Hlvalue::Variable(n_grow.clone()),
        ],
    );
    grow_block.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(dst_grow),
                Hlvalue::Variable(src_grow),
                Hlvalue::Variable(n_grow),
            ],
            Some(copy_block.clone()),
            None,
        )
        .into_ref(),
    ]);

    let items_fn = rlib_funcptr(
        vec_helper_path(VecOp::Items, kind),
        vec![ptr_lltype],
        LowLevelType::Unsigned,
    )?;
    let src_items = variable_with_lltype("src_items", LowLevelType::Unsigned);
    push_direct_call(
        &copy_block,
        items_fn.clone(),
        vec![Hlvalue::Variable(src_copy)],
        src_items.clone(),
    );
    let dst_items = variable_with_lltype("dst_items", LowLevelType::Unsigned);
    push_direct_call(
        &copy_block,
        items_fn,
        vec![Hlvalue::Variable(dst_copy)],
        dst_items.clone(),
    );
    let copy_fn = rlib_funcptr(
        slice_helper_path(SliceOp::ArrayCopy, kind),
        vec![
            LowLevelType::Unsigned,
            LowLevelType::Unsigned,
            LowLevelType::Signed,
            LowLevelType::Signed,
            LowLevelType::Signed,
        ],
        LowLevelType::Void,
    )?;
    push_direct_call_void(
        &copy_block,
        copy_fn,
        vec![
            Hlvalue::Variable(src_items),
            Hlvalue::Variable(dst_items),
            signed_const(0),
            signed_const(0),
            Hlvalue::Variable(n_copy),
        ],
    );
    copy_block.closeblock(vec![return_void_link(&graph)]);

    let func = GraphFunc::new(
        name.to_string(),
        Constant::new(ConstValue::Dict(Default::default())),
    );
    graph.func = Some(func.clone());
    Ok(helper_pygraph_from_graph(
        graph,
        vec!["dst".to_string(), "src".to_string()],
        func,
    ))
}

impl Repr for RustVecRepr {
    fn lowleveltype(&self) -> &LowLevelType {
        &self.lltype
    }

    fn state(&self) -> &ReprState {
        &self.state
    }

    fn class_name(&self) -> &'static str {
        "RustVecRepr"
    }

    fn repr_class_id(&self) -> super::pairtype::ReprClassId {
        super::pairtype::ReprClassId::RustVecRepr
    }

    /// Same iterator as a resized list: `ListIteratorRepr` over the header
    /// pointer, reading `len` / `ptr` instead of `length` / `items`.
    #[expect(
        clippy::arc_with_non_send_sync,
        reason = "Arc preserves shared runtime descriptor/JitCode identity while non-Send translator payload remains confined to the single-threaded build phase"
    )]
    fn make_iterator_repr(
        &self,
        variant: &[String],
        foldable: bool,
    ) -> Result<Arc<dyn Repr>, TyperError> {
        if !variant.is_empty() {
            return Err(TyperError::missing_rtype_operation(
                "RustVecRepr.make_iterator_repr: non-default variant (reversed) deferred",
            ));
        }
        Ok(Arc::new(ListIteratorRepr::new_with_header_fields(
            self.lltype.clone(),
            self.item_repr.clone(),
            self.item_repr.clone(),
            false,
            foldable,
            "len",
            "ptr",
        )?))
    }

    /// `PtrRepr.rtype_getattr` (rptr.py): a bound method forwards the
    /// receiver; `ptr` | `len` | `cap` are `getfield` of the header.
    /// `ptr` is the items field (`rlist.py` `ll_items`).
    fn rtype_getattr(&self, hop: &HighLevelOp) -> RTypeResult {
        let attr = hop_arg_const_string(hop, 1)?;
        if matches!(&*hop.s_result.borrow(), Some(SomeValue::BuiltinMethod(_))) {
            return hop.inputarg(self, 0).map(Some);
        }
        let result_ll = match attr.as_str() {
            "ptr" => rust_vec_ptr_lltype(&self.lltype)
                .ok_or_else(|| self.missing_rtype_operation("getattr_ptr"))?
                .clone(),
            "len" | "cap" => LowLevelType::Signed,
            _ => return Err(self.missing_rtype_operation(&format!("getattr_{attr}"))),
        };
        let void = LowLevelType::Void;
        let vlist = hop.inputargs(vec![ConvertedTo::from(self), ConvertedTo::from(&void)])?;
        Ok(hop.genop("getfield", vlist, GenopResult::LLType(result_ll)))
    }

    /// `ll_length`. The header `len` word does not depend on item
    /// stride: a primitive with no leaf still rtypes as `getfield`.
    fn rtype_len(&self, hop: &HighLevelOp) -> RTypeResult {
        let v = hop.inputargs(vec![ConvertedTo::Repr(self)])?;
        if self.kind.is_none() {
            let mut args = v;
            args.push(void_field_const("len"));
            return Ok(hop.genop("getfield", args, GenopResult::LLType(LowLevelType::Signed)));
        }
        self.call_helper(
            hop,
            VecOp::Length,
            v,
            vec![self.lltype.clone()],
            LowLevelType::Signed,
        )
    }

    /// `ll_getitem_fast`: the index is in bounds.
    fn rtype_getitem(&self, hop: &HighLevelOp) -> RTypeResult {
        let v = hop.inputargs(vec![
            ConvertedTo::Repr(self),
            ConvertedTo::LowLevelType(&LowLevelType::Signed),
        ])?;
        hop.exception_cannot_occur()?;
        self.call_helper(
            hop,
            VecOp::GetItem,
            v,
            vec![self.lltype.clone(), LowLevelType::Signed],
            self.item_lltype().clone(),
        )
    }

    /// RPython `AbstractBaseListRepr.rtype_bltn_list(self, hop)`
    /// (`rlist.py`) via `rtype_bltn_list_via_ll_copy`. `list(l)` of a
    /// one-word Vec copies into a fresh RustVec header of the same item
    /// (`hop.r_result`). No oopspec; the JIT looks inside `ll_copy`.
    fn rtype_bltn_list(&self, hop: &HighLevelOp) -> RTypeResult {
        let vlist = hop.inputargs(vec![ConvertedTo::Repr(self)])?;
        hop.exception_is_here()?;
        rtype_bltn_list_via_ll_copy(
            hop,
            ListLayout::RustVec,
            self.lltype.clone(),
            self.item_lltype().clone(),
            vlist,
        )
    }

    /// RPython `AbstractBaseListRepr.rtype_getslice(r_lst, hop)` (`rlist.py`)
    /// via `rtype_getslice_via_ll_listslice`. The source is the raw
    /// `{ptr, len, cap}` header (`ListLayout::RustVec`); the result is a
    /// fresh `RustVecRepr` of the same item (`hop.r_result`).
    fn rtype_getslice(&self, hop: &HighLevelOp) -> RTypeResult {
        let v_lst = hop.inputarg(ConvertedTo::Repr(self), 0)?;
        rtype_getslice_via_ll_listslice(
            hop,
            ListLayout::RustVec,
            self.lltype.clone(),
            self.item_lltype().clone(),
            v_lst,
        )
    }

    /// RPython `AbstractBaseListRepr.rtype_delslice(r_lst, hop)` (`rlist.py`)
    /// via `rtype_delslice_via_ll_listdelslice`. Length store is
    /// `setfield(l, "len", newlength)` (`emit_rustvec_len_store`).
    fn rtype_delslice(&self, hop: &HighLevelOp) -> RTypeResult {
        let v_lst = hop.inputarg(ConvertedTo::Repr(self), 0)?;
        rtype_delslice_via_ll_listdelslice(
            hop,
            ListLayout::RustVec,
            self.lltype.clone(),
            self.item_lltype().clone(),
            v_lst,
        )
    }

    /// `ll_setitem_fast`: the index is in bounds.
    fn rtype_setitem(&self, hop: &HighLevelOp) -> RTypeResult {
        let v = hop.inputargs(vec![
            ConvertedTo::Repr(self),
            ConvertedTo::LowLevelType(&LowLevelType::Signed),
            ConvertedTo::Repr(self.item_repr.as_ref()),
        ])?;
        hop.exception_cannot_occur()?;
        self.call_helper(
            hop,
            VecOp::SetItem,
            v,
            vec![
                self.lltype.clone(),
                LowLevelType::Signed,
                self.item_lltype().clone(),
            ],
            LowLevelType::Void,
        )
    }

    /// `rlist.py` `_ll_list_resize_really`: `l.length = newsize`, and
    /// `ll_newlist` after the hint allocation. `Vec::set_len` is that store
    /// on the raw header's `len` word; there is no `ll_vec_set_len` helper.
    fn rtype_setattr(&self, hop: &HighLevelOp) -> RTypeResult {
        let attr = hop_arg_const_string(hop, 1)?;
        if attr != "len" {
            return Err(self.missing_rtype_operation(&format!("setattr_{attr}")));
        }
        hop.exception_cannot_occur()?;
        let void = LowLevelType::Void;
        let signed = LowLevelType::Signed;
        let vlist = hop.inputargs(vec![
            ConvertedTo::from(self),
            ConvertedTo::from(&void),
            ConvertedTo::from(&signed),
        ])?;
        hop.genop("setfield", vlist, GenopResult::Void);
        Ok(None)
    }

    fn rtype_method(&self, method_name: &str, hop: &HighLevelOp) -> RTypeResult {
        match method_name {
            // `ll_append`.
            "append" => {
                let v = hop.inputargs(vec![
                    ConvertedTo::Repr(self),
                    ConvertedTo::Repr(self.item_repr.as_ref()),
                ])?;
                hop.exception_cannot_occur()?;
                self.call_helper(
                    hop,
                    VecOp::Append,
                    v,
                    vec![self.lltype.clone(), self.item_lltype().clone()],
                    LowLevelType::Void,
                )
            }
            // `rlist.py AbstractListRepr.rtype_method_insert`.
            "insert" => {
                let v = hop.inputargs(vec![
                    ConvertedTo::Repr(self),
                    ConvertedTo::LowLevelType(&LowLevelType::Signed),
                    ConvertedTo::Repr(self.item_repr.as_ref()),
                ])?;
                let arg1 = hop.args_s.borrow().get(1).cloned().ok_or_else(|| {
                    TyperError::message("RustVecRepr.rtype_method_insert: args_s[1] missing")
                })?;
                if arg1.is_constant()
                    && matches!(
                        arg1.const_(),
                        Some(ConstValue::Int(0) | ConstValue::UInt(0))
                    )
                {
                    hop.exception_cannot_occur()?;
                    self.call_helper(
                        hop,
                        VecOp::Prepend,
                        vec![v[0].clone(), v[2].clone()],
                        vec![self.lltype.clone(), self.item_lltype().clone()],
                        LowLevelType::Void,
                    )
                } else if matches!(&arg1, SomeValue::Integer(i) if i.nonneg) {
                    hop.exception_cannot_occur()?;
                    let index_lltype = match &v[1] {
                        Hlvalue::Variable(var) => {
                            var.concretetype().unwrap_or(LowLevelType::Signed)
                        }
                        Hlvalue::Constant(c) => {
                            c.concretetype.clone().unwrap_or(LowLevelType::Signed)
                        }
                    };
                    self.call_helper(
                        hop,
                        VecOp::InsertNonneg,
                        v,
                        vec![
                            self.lltype.clone(),
                            index_lltype,
                            self.item_lltype().clone(),
                        ],
                        LowLevelType::Void,
                    )
                } else {
                    Err(TyperError::message(
                        "insert() index must be proven non-negative",
                    ))
                }
            }
            // `ll_reverse`.
            "reverse" => {
                let v = hop.inputargs(vec![ConvertedTo::Repr(self)])?;
                hop.exception_cannot_occur()?;
                self.call_helper(
                    hop,
                    VecOp::Reverse,
                    v,
                    vec![self.lltype.clone()],
                    LowLevelType::Void,
                )
            }
            // `ll_items`: the item pointer, a raw address word.
            "items" => {
                let v = hop.inputargs(vec![ConvertedTo::Repr(self)])?;
                hop.exception_cannot_occur()?;
                self.call_helper(
                    hop,
                    VecOp::Items,
                    v,
                    vec![self.lltype.clone()],
                    LowLevelType::Unsigned,
                )
            }
            // `ll_extend` from the `(items, length)` pair of a slice.
            "extend_from_slice" => {
                let v = hop.inputargs(vec![
                    ConvertedTo::Repr(self),
                    ConvertedTo::LowLevelType(&LowLevelType::Unsigned),
                    ConvertedTo::LowLevelType(&LowLevelType::Unsigned),
                ])?;
                hop.exception_cannot_occur()?;
                self.call_helper(
                    hop,
                    VecOp::ExtendFromSlice,
                    v,
                    vec![
                        self.lltype.clone(),
                        LowLevelType::Unsigned,
                        LowLevelType::Unsigned,
                    ],
                    LowLevelType::Void,
                )
            }
            // `rlist.ll_extend(l1, l2)`: `l2` is the object GcArray word.
            // Only `_r`: a one-word GcArray source is an object slice.
            "extend" => {
                if self.require_kind("extend")? != VecItemKind::Ref {
                    return Err(self.missing_rtype_operation("method_extend"));
                }
                let v = hop.inputargs(vec![
                    ConvertedTo::Repr(self),
                    ConvertedTo::LowLevelType(&GCREF),
                ])?;
                hop.exception_cannot_occur()?;
                self.call_helper(
                    hop,
                    VecOp::Extend,
                    v,
                    vec![self.lltype.clone(), GCREF.clone()],
                    LowLevelType::Void,
                )
            }
            // `lltype.free(l, flavor='raw')` of the header and its buffer.
            "free" => {
                let v = hop.inputargs(vec![ConvertedTo::Repr(self)])?;
                hop.exception_cannot_occur()?;
                self.call_helper(
                    hop,
                    VecOp::Free,
                    v,
                    vec![self.lltype.clone()],
                    LowLevelType::Void,
                )
            }
            // `rlist.py AbstractBaseListRepr.rtype_method_pop`.
            "pop" => {
                self.require_kind("pop")?;
                let spec_checkidx = hop.has_implicit_exception("IndexError");
                let (op, args_v, arg_lltypes) = if hop.nb_args() == 2 {
                    let v = hop.inputargs(vec![
                        ConvertedTo::Repr(self),
                        ConvertedTo::LowLevelType(&LowLevelType::Signed),
                    ])?;
                    let arg1 = hop.args_s.borrow().get(1).cloned().ok_or_else(|| {
                        TyperError::message("RustVecRepr.rtype_method_pop: args_s[1] missing")
                    })?;
                    if arg1.is_constant()
                        && matches!(
                            arg1.const_(),
                            Some(ConstValue::Int(0) | ConstValue::UInt(0))
                        )
                    {
                        (
                            VecOp::PopZero,
                            vec![v[0].clone()],
                            vec![self.lltype.clone()],
                        )
                    } else if matches!(&arg1, SomeValue::Integer(i) if i.nonneg) {
                        let index_lltype = match &v[1] {
                            Hlvalue::Variable(var) => {
                                var.concretetype().unwrap_or(LowLevelType::Signed)
                            }
                            Hlvalue::Constant(c) => {
                                c.concretetype.clone().unwrap_or(LowLevelType::Signed)
                            }
                        };
                        (VecOp::PopNonneg, v, vec![self.lltype.clone(), index_lltype])
                    } else {
                        // `ll_pop` wraps a negative index (`index += length`); a Rust
                        // `usize` index that lost `nonneg` has no such meaning.
                        return Err(self.missing_rtype_operation("method_pop"));
                    }
                } else {
                    // `ll_pop_default`: no Rust producer reaches it (`Vec::pop` returns `Option`).
                    return Err(self.missing_rtype_operation("method_pop"));
                };
                if spec_checkidx {
                    // `dum_checkidx` raises IndexError from the helper; the `ll_vec_pop_*`
                    // helpers are the `dum_nocheck` variant (Rust `remove` panics, it has
                    // no handler).
                    return Err(self.missing_rtype_operation("method_pop"));
                }
                hop.exception_is_here()?;
                self.call_helper(hop, op, args_v, arg_lltypes, self.item_lltype().clone())
            }
            // `v.resize(n, fill)`: `n <= len` is `_ll_list_resize_le` /
            // `ll_listdelslice_startonly`; `n > len` is `_ll_list_resize_ge`
            // then `ll_setitem_fast` for `[len, n)`.
            "resize" => {
                let kind = self.require_kind("resize")?;
                let v = hop.inputargs(vec![
                    ConvertedTo::Repr(self),
                    ConvertedTo::LowLevelType(&LowLevelType::Signed),
                    ConvertedTo::Repr(self.item_repr.as_ref()),
                ])?;
                hop.exception_cannot_occur()?;
                let ptr_lltype = self.lltype.clone();
                let item_lltype = self.item_lltype().clone();
                let path = vec_helper_path(VecOp::Resize, kind);
                let helper = hop.rtyper.lowlevel_helper_function_with_builder(
                    path.to_string(),
                    vec![
                        ptr_lltype.clone(),
                        LowLevelType::Signed,
                        item_lltype.clone(),
                    ],
                    LowLevelType::Void,
                    move |_rtyper, _args, _result| {
                        build_ll_vec_resize_helper_graph(path, kind, ptr_lltype, item_lltype)
                    },
                )?;
                hop.gendirectcall(&helper, v)
            }
            // `dst.clone_from(&src)`: resize dst to `len(src)` then
            // `rgc.ll_arraycopy(src.items, dst.items, 0, 0, n)`.
            "clone_from" => {
                let kind = self.require_kind("clone_from")?;
                let v = hop.inputargs(vec![ConvertedTo::Repr(self), ConvertedTo::Repr(self)])?;
                hop.exception_cannot_occur()?;
                let ptr_lltype = self.lltype.clone();
                let path = vec_helper_path(VecOp::CloneFrom, kind);
                let helper = hop.rtyper.lowlevel_helper_function_with_builder(
                    path.to_string(),
                    vec![ptr_lltype.clone(), ptr_lltype.clone()],
                    LowLevelType::Void,
                    move |_rtyper, _args, _result| {
                        build_ll_vec_clone_from_helper_graph(path, kind, ptr_lltype)
                    },
                )?;
                hop.gendirectcall(&helper, v)
            }
            _ => Err(self.missing_rtype_operation(&format!("method_{method_name}"))),
        }
    }
}

/// `r_uint(vec)` of a `Vec` header is the header address as an integer.
///
/// `rbuiltin.py rtype_cast_ptr_to_int` always yields `Signed`. An
/// `Unsigned` target then runs `rint.py IntegerRepr.convert_from_to`,
/// which emits `cast_int_to_uint`. A `Signed` target returns the
/// `cast_ptr_to_int` result directly.
pub fn pair_rustvec_integer_convert_from_to(
    r_from: &dyn Repr,
    r_to: &dyn Repr,
    v: &Hlvalue,
    llops: &mut LowLevelOpList,
) -> Result<Option<Hlvalue>, TyperError> {
    let _ = r_from;
    match r_to.lowleveltype() {
        LowLevelType::Unsigned | LowLevelType::Signed => {}
        _ => return Ok(None),
    }
    let v_signed = llops
        .genop(
            "cast_ptr_to_int",
            vec![v.clone()],
            GenopResult::LLType(LowLevelType::Signed),
        )
        .map(Hlvalue::Variable)
        .ok_or_else(|| {
            TyperError::message(
                "pair_rustvec_integer_convert_from_to: cast_ptr_to_int returned void",
            )
        })?;
    if r_to.lowleveltype() == &LowLevelType::Signed {
        return Ok(Some(v_signed));
    }
    super::rint::pair_integer_integer_convert_from_to(
        super::rint::signed_repr().as_ref(),
        r_to,
        &v_signed,
        llops,
    )
}

/// `newrustvec(ITEM)` / `newrustvec(ITEM, lengthhint)` — `ll_newemptylist` /
/// `ll_newlist_hint` for the result repr.
///
/// Argument 0 is the constant item lowleveltype (`lltype.py` `malloc` /
/// `ann_malloc`). The result lowleveltype stays `rust_vec_lltype(ITEM)` on
/// `hop.r_result`; this does not re-read the constant. `inputarg` starts at
/// index 1.
///
/// `newrustvec(ITEM, count, item)` follows `rtype_alloc_and_set`: the fill
/// value converts through the result repr's `item_repr`. `ListRepr._setup_repr`
/// and `FixedSizeListRepr._setup_repr` keep that field from `s_item` when it
/// is missing; [`RustVecRepr`] stores the same field from `SomeRustVec.s_item`
/// (`rtyper_makerepr`). An instance item then takes
/// `pair_instance_instance_convert_from_to` (upcast to the root `item_repr`)
/// instead of `getprimitiverepr` on the item pointer.
pub fn rtype_newrustvec(hop: &HighLevelOp) -> RTypeResult {
    let r_result = hop
        .r_result
        .borrow()
        .clone()
        .ok_or_else(|| TyperError::message("rtype_newrustvec: r_result missing"))?;
    if r_result.repr_class_id() != super::pairtype::ReprClassId::RustVecRepr {
        return Err(TyperError::message(
            "rtype_newrustvec: hop.r_result is not a RustVecRepr",
        ));
    }
    let lltype = r_result.lowleveltype().clone();
    let item = rust_vec_item_lltype(&lltype)
        .ok_or_else(|| TyperError::message("rtype_newrustvec: result is not a RustVec header"))?;
    let kind = rust_vec_item_kind_of_item(item).ok_or_else(|| {
        let op = if hop.nb_args() > 2 {
            "alloc_and_set"
        } else if hop.nb_args() > 1 {
            "newlist_hint"
        } else {
            "newemptylist"
        };
        rust_vec_no_leaf_error(op, item)
    })?;
    hop.exception_cannot_occur()?;
    // `newrustvec(ITEM, count, item)` — `rlist.py ll_alloc_and_set`.
    // `hop.inputargs(Signed, r_list.item_repr)`: a GC item has no primitive
    // repr (`rtyper.py getprimitiverepr`), so the fill must convert through
    // the vec's item repr the way `rtype_alloc_and_set` does.
    if hop.nb_args() > 2 {
        let item_ll = rust_vec_item_lltype(&lltype)
            .cloned()
            .ok_or_else(|| TyperError::message("rtype_newrustvec: alloc_and_set item lltype"))?;
        let any_r: &dyn std::any::Any = r_result.as_ref();
        let rust_vec = any_r.downcast_ref::<RustVecRepr>().ok_or_else(|| {
            TyperError::message("rtype_newrustvec: r_result is not a RustVecRepr")
        })?;
        let v_count = hop.inputarg(ConvertedTo::LowLevelType(&LowLevelType::Signed), 1)?;
        let v_item = hop.inputarg(ConvertedTo::Repr(rust_vec.item_repr().as_ref()), 2)?;
        return genop_helper_call(
            hop,
            vec_helper_path(VecOp::AllocAndSet, kind),
            vec![v_count, v_item],
            vec![LowLevelType::Signed, item_ll],
            lltype,
        );
    }
    if hop.nb_args() > 1 {
        let v_hint = hop.inputarg(ConvertedTo::LowLevelType(&LowLevelType::Signed), 1)?;
        genop_helper_call(
            hop,
            vec_helper_path(VecOp::NewHint, kind),
            vec![v_hint],
            vec![LowLevelType::Signed],
            lltype,
        )
    } else {
        genop_helper_call(
            hop,
            vec_helper_path(VecOp::NewEmpty, kind),
            vec![],
            vec![],
            lltype,
        )
    }
}

/// `newrustvec_fixed(ITEM, n)` — `rlist.py` `rtype_newlist` / `ll_newlist(N)`.
/// Length and capacity are both N. Distinct from [`rtype_newrustvec`]'s
/// 2-arg `newrustvec(ITEM, hint)` path (`ll_newlist_hint`, len=0).
pub fn rtype_newrustvec_fixed(hop: &HighLevelOp) -> RTypeResult {
    let r_result = hop
        .r_result
        .borrow()
        .clone()
        .ok_or_else(|| TyperError::message("rtype_newrustvec_fixed: r_result missing"))?;
    if r_result.repr_class_id() != super::pairtype::ReprClassId::RustVecRepr {
        return Err(TyperError::message(
            "rtype_newrustvec_fixed: hop.r_result is not a RustVecRepr",
        ));
    }
    let lltype = r_result.lowleveltype().clone();
    let item = rust_vec_item_lltype(&lltype).ok_or_else(|| {
        TyperError::message("rtype_newrustvec_fixed: result is not a RustVec header")
    })?;
    let kind =
        rust_vec_item_kind_of_item(item).ok_or_else(|| rust_vec_no_leaf_error("newlist", item))?;
    hop.exception_cannot_occur()?;
    let v_len = hop.inputarg(ConvertedTo::LowLevelType(&LowLevelType::Signed), 1)?;
    genop_helper_call(
        hop,
        vec_helper_path(VecOp::NewFixed, kind),
        vec![v_len],
        vec![LowLevelType::Signed],
        lltype,
    )
}

/// `ll_vec_copy_from_slice(ITEM, self)` — `ll_copy` (`rlist.py`) into a
/// raw `Vec`. `ll_copy` has no oopspec and is inlined by the JIT.
///
/// Argument 0 is the constant item lowleveltype. A `FixedSizeListRepr`
/// self `gendirectcall`s `ll_vec_copy_from_fixed_list_{segment}` when its
/// item lowleveltype equals the result header's, or when the list stores
/// `GCREF` (`lltypesystem/rlist.py` `_setup_repr` passes
/// `externalvsinternal(..., gcref=True)`) and the header item is a
/// one-word GC pointer. A classed instance and a classdef-less instance
/// both store `GCREF` in the list. Those two pointers are the same word;
/// the helper returns the header's own lowleveltype. Any other self stays
/// a `direct_call` of `to_vec`.
/// Replacing that call with `ll_vec_newemptylist_*` would drop the copied
/// items.
pub fn rtype_ll_vec_copy_from_slice(hop: &HighLevelOp) -> RTypeResult {
    let r_result = hop
        .r_result
        .borrow()
        .clone()
        .ok_or_else(|| TyperError::message("rtype_ll_vec_copy_from_slice: r_result missing"))?;
    if r_result.repr_class_id() != super::pairtype::ReprClassId::RustVecRepr {
        return Err(TyperError::message(
            "rtype_ll_vec_copy_from_slice: hop.r_result is not a RustVecRepr",
        ));
    }
    let lltype = r_result.lowleveltype().clone();
    hop.exception_cannot_occur()?;
    if hop.nb_args() != 2 {
        return Err(TyperError::message(format!(
            "rtype_ll_vec_copy_from_slice: expected (item, self), got {} args",
            hop.nb_args()
        )));
    }
    let self_repr = hop
        .args_r
        .borrow()
        .get(1)
        .and_then(|repr| repr.clone())
        .ok_or_else(|| TyperError::message("rtype_ll_vec_copy_from_slice: missing self repr"))?;
    let self_ll = self_repr.lowleveltype().clone();
    let v_self = hop.inputarg(ConvertedTo::Repr(self_repr.as_ref()), 1)?;
    let header_item = rust_vec_item_lltype(&lltype).cloned();
    if let Some(item) = header_item.as_ref()
        && rust_vec_item_kind_of_item(item).is_none()
    {
        return Err(rust_vec_no_leaf_error("ll_copy", item));
    }
    let fixed_item = {
        let any_r: &dyn std::any::Any = self_repr.as_ref();
        any_r
            .downcast_ref::<FixedSizeListRepr>()
            .map(|fixed| fixed.item_lowleveltype())
    };
    // Equal items share one segment. A fixed list of GC pointers stores
    // `GCREF` while `RustVecRepr` keeps the external pointer in the
    // header; the segment still comes from the list item, and the helper
    // result is this header so `translate_hl_to_ll` sees one lowleveltype.
    let segment = match (header_item.as_ref(), fixed_item.as_ref()) {
        (Some(header), Some(fixed)) if fixed == header => rust_vec_item_key_segment(header),
        (Some(header), Some(fixed))
            if fixed == &*GCREF && vec_item_kind_of(header) == Some(VecItemKind::Ref) =>
        {
            Some("GCREF")
        }
        _ => None,
    };
    if segment.is_some() {
        let fixed = fixed_item.expect("segment is set only when the list item is");
        let helper = if header_item.as_ref() == Some(&fixed) {
            ll_vec_copy_from_fixed_list_helper(&hop.rtyper, &fixed)?
        } else {
            ll_vec_copy_from_fixed_list_into(&hop.rtyper, &fixed, &lltype)?
        };
        return hop.gendirectcall(&helper, vec![v_self]);
    }
    genop_helper_call(hop, "to_vec", vec![v_self], vec![self_ll], lltype)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::annotator::model::SomeValue;
    use crate::translator::rtyper::rtyper::{HighLevelOp, LowLevelOpList};

    #[test]
    fn header_lltype_is_a_raw_int_kind_pointer() {
        for (item, kind) in [
            (LowLevelType::Signed, VecItemKind::Int),
            (LowLevelType::Unsigned, VecItemKind::Int),
            (LowLevelType::Float, VecItemKind::Float),
        ] {
            let ty = rust_vec_lltype(&item);
            assert_eq!(crate::model::getkind(&ty), ConcreteType::Signed);
            assert_eq!(rust_vec_item_lltype(&ty), Some(&item));
            assert_eq!(rust_vec_item_kind(&ty), Some(kind));
            // Signed/Unsigned/Float keep a leaf; Char does not floor to Int.
            let LowLevelType::Ptr(ptr) = &ty else {
                unreachable!()
            };
            let PtrTarget::Struct(header) = &ptr.TO else {
                unreachable!()
            };
            let names: Vec<&str> = header._names.iter().map(String::as_str).collect();
            let mut expected = [
                (VEC_PTR_WORD, "ptr"),
                (VEC_LEN_WORD, "len"),
                (VEC_CAP_WORD, "cap"),
            ];
            expected.sort_by_key(|(word, _)| *word);
            assert_eq!(names, expected.map(|(_, n)| n));
        }
        assert_eq!(rust_vec_item_kind(&LowLevelType::Signed), None);
        assert_eq!(
            rust_vec_item_kind(&rust_vec_lltype(&LowLevelType::Char)),
            None,
            "a Char header has no leaf; rust_vec_item_kind must not floor to Int"
        );
    }

    /// RustVec items are the [`rust_vec_item_key_segment`] set, then a
    /// GC pointer of `GCREF` width, then `Address` / a raw `Ptr`
    /// (`history.py` `getkind`), then a word-sized `is_number()` item.
    /// Char / Bool / UniChar / SingleFloat / a narrow int floor to Int
    /// under [`vec_item_kind_of`] and an inline Struct panics `getkind`;
    /// the leaf-selection helper answers `None` without calling `getkind`.
    #[test]
    fn rust_vec_item_kind_of_item_is_key_segment_then_kind() {
        for (item, kind) in [
            (LowLevelType::Signed, VecItemKind::Int),
            (LowLevelType::Unsigned, VecItemKind::Int),
            (LowLevelType::Float, VecItemKind::Float),
            ((*GCREF).clone(), VecItemKind::Ref),
        ] {
            assert!(rust_vec_item_key_segment(&item).is_some());
            assert_eq!(rust_vec_item_kind_of_item(&item), Some(kind));
            assert_eq!(vec_item_kind_of(&item), Some(kind));
        }
        #[cfg(target_pointer_width = "64")]
        {
            let forced_i = crate::translator::rtyper::lltypesystem::rffi::number_from_forced_int(
                "r_int64_rust_vec_item",
                true,
                64,
            );
            let forced_u = crate::translator::rtyper::lltypesystem::rffi::number_from_forced_int(
                "r_uint64_rust_vec_item",
                false,
                64,
            );
            for item in [
                LowLevelType::SignedLongLong,
                LowLevelType::UnsignedLongLong,
                forced_i,
                forced_u,
            ] {
                assert_eq!(
                    rust_vec_item_key_segment(&item),
                    None,
                    "{}",
                    item.short_name()
                );
                assert_eq!(
                    rust_vec_item_kind_of_item(&item),
                    Some(VecItemKind::Int),
                    "{}",
                    item.short_name()
                );
            }
        }
        let narrow = crate::translator::rtyper::lltypesystem::rffi::number_from_forced_int(
            "r_int32_rust_vec_item",
            true,
            32,
        );
        let inline = LowLevelType::Struct(Box::new(Struct::new(
            "InlineCopyItem",
            vec![("x".into(), LowLevelType::Signed)],
        )));
        for item in [
            LowLevelType::Char,
            LowLevelType::Bool,
            LowLevelType::UniChar,
            LowLevelType::SingleFloat,
            narrow,
            inline,
        ] {
            assert_eq!(
                rust_vec_item_key_segment(&item),
                None,
                "{}",
                item.short_name()
            );
            assert_eq!(
                rust_vec_item_kind_of_item(&item),
                None,
                "{}",
                item.short_name()
            );
        }
        assert_eq!(
            vec_item_kind_of(&LowLevelType::Char),
            Some(VecItemKind::Int)
        );
        assert_eq!(
            vec_item_kind_of(&LowLevelType::Bool),
            Some(VecItemKind::Int)
        );
        let objectptr = crate::translator::rtyper::rclass::OBJECTPTR.clone();
        assert_eq!(rust_vec_item_key_segment(&objectptr), None);
        assert_eq!(
            rust_vec_item_kind_of_item(&objectptr),
            Some(VecItemKind::Ref)
        );
        let ccharp = (*crate::translator::rtyper::lltypesystem::rffi::CCHARP).clone();
        assert_eq!(rust_vec_item_key_segment(&ccharp), None);
        assert_eq!(rust_vec_item_kind_of_item(&ccharp), Some(VecItemKind::Int));
        assert_eq!(rust_vec_item_key_segment(&LowLevelType::Address), None);
        assert_eq!(
            rust_vec_item_kind_of_item(&LowLevelType::Address),
            Some(VecItemKind::Int)
        );
        let raw_st = Struct::new("RawVecItemStruct", vec![("x".into(), LowLevelType::Signed)]);
        let raw_ptr = LowLevelType::Ptr(Box::new(Ptr {
            TO: PtrTarget::Struct(raw_st),
        }));
        assert_eq!(rust_vec_item_key_segment(&raw_ptr), None);
        assert_eq!(rust_vec_item_kind_of_item(&raw_ptr), Some(VecItemKind::Int));
        assert_eq!(rust_vec_item_kind_of_item(&LowLevelType::Char), None);
    }

    /// [`RustVecRepr::new`] admits every primitive. Char / Bool / a
    /// narrow int / SingleFloat have the real byte stride and `None`
    /// kind. SignedLongLong is Int on a 64-bit host. Inline Struct /
    /// FixedSizeArray / Void stay refused at the repr.
    #[test]
    fn rust_vec_repr_new_admits_narrow_primitives_and_rejects_struct() {
        let char_repr: Arc<dyn Repr> = crate::translator::rtyper::rstr::char_repr();
        let r = RustVecRepr::new(char_repr).expect("Char is a primitive item");
        assert_eq!(r.item_kind(), None);
        assert_eq!(r.item_stride(), 1);

        let bool_repr: Arc<dyn Repr> = crate::translator::rtyper::rbool::bool_repr();
        let r = RustVecRepr::new(bool_repr).expect("Bool is a primitive item");
        assert_eq!(r.item_kind(), None);
        assert_eq!(r.item_stride(), 1);

        let uchar = (*crate::translator::rtyper::lltypesystem::rffi::UCHAR).clone();
        let uchar_repr: Arc<dyn Repr> = Arc::new(
            crate::translator::rtyper::rint::IntegerRepr::new(uchar, None),
        );
        let r = RustVecRepr::new(uchar_repr).expect("UCHAR is a primitive item");
        assert_eq!(r.item_kind(), None);
        assert_eq!(r.item_stride(), 1);

        let sf_repr: Arc<dyn Repr> =
            Arc::new(crate::translator::rtyper::rfloat::SingleFloatRepr::new());
        let r = RustVecRepr::new(sf_repr).expect("SingleFloat is a primitive item");
        assert_eq!(r.item_kind(), None);
        assert_eq!(r.item_stride(), 4);

        #[cfg(target_pointer_width = "64")]
        {
            let item: Arc<dyn Repr> = Arc::new(crate::translator::rtyper::rint::IntegerRepr::new(
                LowLevelType::SignedLongLong,
                Some("llong_"),
            ));
            let r = RustVecRepr::new(item).expect("SignedLongLong is a word on 64-bit");
            assert_eq!(r.item_kind(), Some(VecItemKind::Int));
        }

        let inline = LowLevelType::Struct(Box::new(Struct::new(
            "InlineCopyItem",
            vec![("x".into(), LowLevelType::Signed)],
        )));
        let inline_repr: Arc<dyn Repr> = Arc::new(
            crate::translator::rtyper::rint::IntegerRepr::new(inline, None),
        );
        let err = RustVecRepr::new(inline_repr).expect_err("inline Struct is not a primitive");
        assert!(
            err.to_string().contains("InlineCopyItem"),
            "new names the item, got {err}"
        );

        let fixed = LowLevelType::FixedSizeArray(Box::new(
            crate::translator::rtyper::lltypesystem::lltype::FixedSizeArray::new(
                LowLevelType::Signed,
                2,
            ),
        ));
        let fixed_repr: Arc<dyn Repr> = Arc::new(
            crate::translator::rtyper::rint::IntegerRepr::new(fixed, None),
        );
        let err = RustVecRepr::new(fixed_repr).expect_err("FixedSizeArray is not a primitive");
        assert!(
            err.to_string().contains("not a primitive"),
            "new refuses FixedSizeArray, got {err}"
        );

        let void_repr: Arc<dyn Repr> = Arc::new(crate::translator::rtyper::rint::IntegerRepr::new(
            LowLevelType::Void,
            None,
        ));
        let err = RustVecRepr::new(void_repr).expect_err("Void is not a primitive");
        assert!(
            err.to_string().contains("not a primitive"),
            "new refuses Void, got {err}"
        );
    }

    /// `history.py` `getkind` banks `llmemory.Address` and a raw `Ptr`
    /// (`CCHARP`) as `'int'`. [`RustVecRepr::new`] admits both as
    /// [`VecItemKind::Int`]. wasm32 `Signed` is 8 while a pointer is 4
    /// (`signed_size_for("wasm32", 4)`); admission does not consult
    /// `sizeof(Signed)`. `rffi::sizeof` reads process-global
    /// `target_word_size` / `target_signed_size` OnceLocks, and the
    /// `rffi::sizeof` tests have no helper that retargets them.
    #[test]
    fn rust_vec_repr_new_accepts_address_and_ccharp() {
        assert_eq!(crate::layout::signed_size_for("wasm32", 4), 8);
        assert_eq!(
            rust_vec_item_kind_of_item(&LowLevelType::Address),
            Some(VecItemKind::Int)
        );
        let addr: Arc<dyn Repr> = crate::translator::rtyper::rmodel::address_repr();
        let r = RustVecRepr::new(addr).expect("Address is a pointer-width Int item");
        assert_eq!(r.item_kind(), Some(VecItemKind::Int));

        let ccharp_ll = (*crate::translator::rtyper::lltypesystem::rffi::CCHARP).clone();
        assert_eq!(
            rust_vec_item_kind_of_item(&ccharp_ll),
            Some(VecItemKind::Int)
        );
        let LowLevelType::Ptr(ccharp) = ccharp_ll else {
            panic!("CCHARP is a pointer");
        };
        let item: Arc<dyn Repr> =
            Arc::new(crate::translator::rtyper::rmodel::PtrRepr::new(*ccharp));
        let r = RustVecRepr::new(item).expect("CCHARP is a raw pointer Int item");
        assert_eq!(r.item_kind(), Some(VecItemKind::Int));
    }

    fn setup_rtyper() -> (
        std::rc::Rc<crate::annotator::annrpython::RPythonAnnotator>,
        std::rc::Rc<crate::translator::rtyper::rtyper::RPythonTyper>,
    ) {
        let ann = crate::annotator::annrpython::RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(crate::translator::rtyper::rtyper::RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        (ann, rtyper)
    }

    fn rust_vec_repr(
        rtyper: &crate::translator::rtyper::rtyper::RPythonTyper,
        kind: VecItemKind,
    ) -> Arc<dyn Repr> {
        use crate::annotator::model::{SomeRustVec, SomeValue};
        rtyper
            .getrepr(&SomeValue::RustVec(SomeRustVec::for_kind(kind)))
            .unwrap_or_else(|err| panic!("getrepr RustVec {kind:?}: {err:?}"))
    }

    fn assert_only_direct_call_to(
        llops: &std::rc::Rc<std::cell::RefCell<crate::translator::rtyper::rtyper::LowLevelOpList>>,
        path: &str,
    ) {
        let ops = llops.borrow();
        assert_eq!(ops.ops.len(), 1, "expected one direct_call");
        assert_eq!(ops.ops[0].opname, "direct_call");
        let Hlvalue::Constant(c) = &ops.ops[0].args[0] else {
            panic!("expected Constant funcptr, got {:?}", ops.ops[0].args[0]);
        };
        let dbg = format!("{:?}", c.value);
        assert!(
            dbg.contains(&format!("\"{path}\"")),
            "expected funcptr {path} in {dbg}"
        );
    }

    /// `Vec<usize>` / `Vec<u64>` annotate as an unsigned integer item and
    /// lower to `Array(Unsigned)` (`rint.py` `unsigned_repr`). `Vec<isize>`
    /// / `Vec<i64>` stay `Array(Signed)`. Both register kinds are `Int`
    /// (`getkind` of `Unsigned` is the int kind). The existing
    /// `SomeInteger` union makes the result unsigned when the signed side
    /// is nonneg (`binaryop.py` `pairtype(SomeInteger, SomeInteger).union`).
    #[test]
    fn vec_usize_annotation_lowers_to_array_unsigned() {
        use crate::annotator::model::{SomeInteger, SomeRustVec, SomeValue};
        let (ann, rtyper) = setup_rtyper();
        let mut cases = vec![
            ("Vec<usize>", true, LowLevelType::Unsigned),
            ("*mut Vec<usize>", true, LowLevelType::Unsigned),
            ("Vec<isize>", false, LowLevelType::Signed),
            ("*mut Vec<isize>", false, LowLevelType::Signed),
        ];
        if crate::layout::target_signed_size() == 8 {
            cases.push(("Vec<u64>", true, LowLevelType::Unsigned));
            cases.push(("Vec<i64>", false, LowLevelType::Signed));
        }
        for (spelling, unsigned, item_ll) in cases {
            let Some(SomeValue::RustVec(s_vec)) = ann.bookkeeper.project_rust_vec(spelling) else {
                panic!("{spelling} must project to SomeRustVec");
            };
            let SomeValue::Integer(s_int) = &*s_vec.s_item else {
                panic!(
                    "{spelling} item must be SomeInteger, got {:?}",
                    s_vec.s_item
                );
            };
            assert_eq!(s_int.unsigned, unsigned, "{spelling}");
            assert_eq!(s_vec.item_kind(), Some(VecItemKind::Int), "{spelling}");
            let repr = rtyper
                .getrepr(&SomeValue::RustVec(s_vec))
                .unwrap_or_else(|err| panic!("getrepr {spelling}: {err:?}"));
            let item = rust_vec_item_lltype(repr.lowleveltype()).expect("header item lltype");
            assert_eq!(item, &item_ll, "{spelling}");
            assert_eq!(vec_item_kind_of(item), Some(VecItemKind::Int), "{spelling}");
        }
        let unsigned = SomeValue::RustVec(SomeRustVec::new(SomeValue::Integer(SomeInteger::new(
            false, true,
        ))));
        let signed_nonneg = SomeValue::RustVec(SomeRustVec::new(SomeValue::Integer(
            SomeInteger::new(true, false),
        )));
        let SomeValue::RustVec(joined) =
            crate::annotator::model::union(&unsigned, &signed_nonneg).expect("RustVec union")
        else {
            panic!("RustVec ∪ RustVec must stay a RustVec");
        };
        let SomeValue::Integer(s_int) = &*joined.s_item else {
            panic!("joined item must be SomeInteger");
        };
        assert!(s_int.unsigned);
        assert!(s_int.nonneg);
    }

    /// `newrustvec` annotates from the constant item lowleveltype
    /// (`lltype.py` `malloc` / `ann_malloc`, `llannotation.py`
    /// `lltype_to_annotation`). A stamped result header is not an input:
    /// `Unsigned` stays unsigned even when the result concretetype is a
    /// signed header.
    #[test]
    fn newrustvec_item_lltype_annotates_integer_signedness() {
        use crate::annotator::model::SomeValue;
        use crate::flowspace::model::{Constant, Hlvalue, Variable};
        use crate::flowspace::operation::{HLOperation, OpKind};
        let (ann, _rtyper) = setup_rtyper();
        let item_const = |item: LowLevelType| {
            Hlvalue::Constant(Constant::new(ConstValue::LowLevelType(Box::new(item))))
        };
        let signed_op = HLOperation {
            kind: OpKind::NewRustVec,
            args: vec![item_const(LowLevelType::Signed)],
            result: Variable::new(),
            offset: -1,
        };
        let Some(SomeValue::RustVec(s_vec)) = signed_op.consider(&ann).expect("consider signed")
        else {
            panic!("newrustvec must annotate SomeRustVec");
        };
        let SomeValue::Integer(s_int) = &*s_vec.s_item else {
            panic!("item must be SomeInteger");
        };
        assert!(!s_int.unsigned);
        assert_eq!(s_vec.item_kind(), Some(VecItemKind::Int));

        let unsigned_result = Variable::new();
        unsigned_result.set_concretetype(Some(rust_vec_lltype(&LowLevelType::Signed)));
        let unsigned_op = HLOperation {
            kind: OpKind::NewRustVec,
            args: vec![item_const(LowLevelType::Unsigned)],
            result: unsigned_result,
            offset: -1,
        };
        let Some(SomeValue::RustVec(s_vec)) =
            unsigned_op.consider(&ann).expect("consider unsigned")
        else {
            panic!("newrustvec must annotate SomeRustVec");
        };
        let SomeValue::Integer(s_int) = &*s_vec.s_item else {
            panic!("item must be SomeInteger");
        };
        assert!(s_int.unsigned);
        assert_eq!(s_vec.item_kind(), Some(VecItemKind::Int));
    }

    /// Every item kind has a repr whose lowleveltype is the int-kind header
    /// and whose helper choice is the `majit_ir::rvec` table's.
    #[test]
    fn repr_helper_choice_is_the_table() {
        let (_ann, rtyper) = setup_rtyper();
        for kind in VecItemKind::ALL {
            let r = rust_vec_repr(&rtyper, kind);
            assert_eq!(
                r.repr_class_id(),
                super::super::pairtype::ReprClassId::RustVecRepr
            );
            assert_eq!(
                crate::model::getkind(r.lowleveltype()),
                ConcreteType::Signed
            );
            assert_eq!(rust_vec_item_kind(r.lowleveltype()), Some(kind));
            let item = rust_vec_item_lltype(r.lowleveltype()).expect("header item lltype");
            assert_eq!(vec_item_kind_of(item), Some(kind));
            let s_item = *crate::annotator::model::SomeRustVec::for_kind(kind).s_item;
            let r =
                RustVecRepr::new(rtyper.getrepr(&s_item).expect("item repr")).expect("RustVecRepr");
            assert_eq!(r.item_kind(), Some(kind));
            for op in VecOp::ALL {
                assert_eq!(
                    r.helper_path(op).expect("word item has a leaf"),
                    vec_helper_path(op, kind)
                );
            }
        }
    }

    /// `newrustvec(ITEM)` and `newrustvec(ITEM, hint)` go through the
    /// rtyper's `translate_operation` to `ll_vec_newemptylist_*` /
    /// `ll_vec_newlist_hint_*`. `newrustvec_fixed(ITEM, n)` is
    /// `ll_vec_newlist_*` (len=N, cap=N), not the hint helper.
    #[test]
    fn translate_operation_newrustvec_calls_the_ctor_helpers() {
        use crate::flowspace::model::{SpaceOperation, Variable};
        use crate::translator::rtyper::rtyper::{HighLevelOp, LowLevelOpList};
        let (_ann, rtyper) = setup_rtyper();
        for kind in VecItemKind::ALL {
            let r = rust_vec_repr(&rtyper, kind);
            for (opname, op) in [
                ("newrustvec", VecOp::NewEmpty),
                ("newrustvec", VecOp::NewHint),
                ("newrustvec_fixed", VecOp::NewFixed),
            ] {
                let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
                    rtyper.clone(),
                    None,
                )));
                let v_result = Variable::new();
                v_result.set_concretetype(Some(r.lowleveltype().clone()));
                let item = rust_vec_item_lltype(r.lowleveltype())
                    .expect("header item lltype")
                    .clone();
                let item_const = Hlvalue::Constant(crate::flowspace::model::Constant::new(
                    ConstValue::LowLevelType(Box::new(item)),
                ));
                let mut args = vec![item_const];
                if op != VecOp::NewEmpty {
                    args.push(crate::translator::rtyper::rtyper::constant_with_lltype(
                        ConstValue::Int(8),
                        LowLevelType::Signed,
                    ));
                }
                let hop = HighLevelOp::new(
                    rtyper.clone(),
                    SpaceOperation::new(opname.to_string(), args, Hlvalue::Variable(v_result)),
                    Vec::new(),
                    llops.clone(),
                );
                hop.args_v.borrow_mut().extend(hop.spaceop.args.clone());
                *hop.r_result.borrow_mut() = Some(r.clone());
                rtyper
                    .translate_operation(&hop)
                    .unwrap_or_else(|err| panic!("translate_operation {opname}: {err:?}"));
                assert_only_direct_call_to(&llops, vec_helper_path(op, kind));
            }
        }
    }

    /// A `newrustvec_fixed` SpaceOperation rebuilt as `HLOperation` still
    /// has opname `newrustvec_fixed` after `into_space_operation`, and
    /// rtypes to `ll_vec_newlist_*` (`VecOp::NewFixed`), not
    /// `ll_vec_newlist_hint_*`.
    #[test]
    fn newrustvec_fixed_survives_hlop_round_trip_and_rtypes_newlist() {
        use crate::flowspace::model::{SpaceOperation, Variable};
        use crate::flowspace::operation::{HLOperation, OpKind};
        use crate::translator::rtyper::rtyper::{HighLevelOp, LowLevelOpList};

        let (_ann, rtyper) = setup_rtyper();
        let item_kind = VecItemKind::Int;
        let r = rust_vec_repr(&rtyper, item_kind);
        let v_result = Variable::new();
        v_result.set_concretetype(Some(r.lowleveltype().clone()));
        let item = rust_vec_item_lltype(r.lowleveltype())
            .expect("header item lltype")
            .clone();
        let item_const = Hlvalue::Constant(crate::flowspace::model::Constant::new(
            ConstValue::LowLevelType(Box::new(item)),
        ));
        let v_len = crate::translator::rtyper::rtyper::constant_with_lltype(
            ConstValue::Int(8),
            LowLevelType::Signed,
        );
        let spaceop = SpaceOperation::new(
            "newrustvec_fixed".to_string(),
            vec![item_const, v_len],
            Hlvalue::Variable(v_result),
        );
        let kind =
            OpKind::from_opname(&spaceop.opname).expect("newrustvec_fixed is a registered op");
        assert_eq!(kind, OpKind::NewRustVecFixed);
        let result = match &spaceop.result {
            Hlvalue::Variable(v) => v.clone(),
            other => panic!("result must be Variable, got {other:?}"),
        };
        let hl = HLOperation {
            kind,
            args: spaceop.args.clone(),
            result,
            offset: spaceop.offset,
        };
        let spaceop = hl.into_space_operation();
        assert_eq!(spaceop.opname, "newrustvec_fixed");

        let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            None,
        )));
        let hop = HighLevelOp::new(rtyper.clone(), spaceop, Vec::new(), llops.clone());
        hop.args_v.borrow_mut().extend(hop.spaceop.args.clone());
        *hop.r_result.borrow_mut() = Some(r);
        rtyper
            .translate_operation(&hop)
            .unwrap_or_else(|err| panic!("translate_operation newrustvec_fixed: {err:?}"));
        let path = vec_helper_path(VecOp::NewFixed, item_kind);
        assert_only_direct_call_to(&llops, path);
        let hint = vec_helper_path(VecOp::NewHint, item_kind);
        let ops = llops.borrow();
        let dbg = format!("{:?}", ops.ops[0].args[0]);
        assert!(
            !dbg.contains(&format!("\"{hint}\"")),
            "rtyping newrustvec_fixed must not call {hint}, got {dbg}"
        );
    }

    /// `newrustvec(ITEM, count, item)` converts the fill value through the
    /// result `RustVecRepr.item_repr` (`rtype_alloc_and_set`). A classdef-less
    /// `SomeRustVec.s_item` is the root `InstanceRepr`; a concrete instance
    /// argument upcasts with `pair_instance_instance_convert_from_to`. `Int`
    /// and `Float` items stay on their own item repr.
    #[test]
    fn translate_operation_newrustvec_alloc_and_set_converts_through_item_repr() {
        use crate::annotator::classdesc::ClassDef;
        use crate::annotator::model::{SomeInstance, SomeRustVec, SomeValue};
        use crate::translator::rtyper::rclass::InstanceRepr;
        use std::collections::BTreeMap;

        let (_ann, rtyper) = setup_rtyper();
        let r_signed = rtyper
            .getprimitiverepr(&LowLevelType::Signed)
            .expect("Signed primitive repr");

        // Result `s_item` is a classdef-less instance. Its pointer has no
        // primitive repr, so `inputarg(LowLevelType(item_ll))` cannot rtype it.
        let s_item = SomeValue::Instance(SomeInstance::new(None, false, BTreeMap::new()));
        let r_vec = rtyper
            .getrepr(&SomeValue::RustVec(SomeRustVec::new(s_item)))
            .expect("classdef-less RustVec repr");
        let item_repr = {
            let any_r: &dyn std::any::Any = r_vec.as_ref();
            any_r
                .downcast_ref::<RustVecRepr>()
                .expect("RustVecRepr")
                .item_repr
                .clone()
        };
        let item_any: &dyn std::any::Any = item_repr.as_ref();
        let root = item_any
            .downcast_ref::<InstanceRepr>()
            .expect("classdef-less s_item is an InstanceRepr");
        assert!(root.classdef().is_none());
        let item_ll = item_repr.lowleveltype().clone();
        assert!(
            rtyper.getprimitiverepr(&item_ll).is_err(),
            "root instance pointer must not have a primitive repr"
        );

        let classdef = ClassDef::new_standalone("pyobject::PyObject", None);
        let r_src = rtyper
            .getrepr(&SomeValue::Instance(SomeInstance::new(
                Some(classdef),
                true,
                BTreeMap::new(),
            )))
            .expect("PyObject instance repr");
        let llops = rtype_alloc_and_set(&rtyper, r_vec, r_signed.clone(), r_src);
        let ops = llops.borrow();
        assert!(
            ops.ops.iter().any(|op| op.opname == "cast_pointer"),
            "instance item must upcast to the root item repr, got {:?}",
            ops.ops.iter().map(|op| &op.opname).collect::<Vec<_>>()
        );
        let direct = ops
            .ops
            .iter()
            .find(|op| op.opname == "direct_call")
            .expect("alloc_and_set direct_call");
        let Hlvalue::Constant(func) = &direct.args[0] else {
            panic!("expected Constant funcptr, got {:?}", direct.args[0]);
        };
        let dbg = format!("{:?}", func.value);
        let path = vec_helper_path(VecOp::AllocAndSet, VecItemKind::Ref);
        assert!(
            dbg.contains(&format!("\"{path}\"")),
            "expected funcptr {path} in {dbg}"
        );
        // The fill argument is the upcast, whose concretetype is `item_repr`.
        match &direct.args[2] {
            Hlvalue::Variable(var) => {
                assert_eq!(var.concretetype().as_ref(), Some(&item_ll));
            }
            other => panic!("expected upcast Variable, got {other:?}"),
        }
        drop(ops);

        for kind in [VecItemKind::Int, VecItemKind::Float] {
            let r_vec = rust_vec_repr(&rtyper, kind);
            let r_item = {
                let any_r: &dyn std::any::Any = r_vec.as_ref();
                any_r
                    .downcast_ref::<RustVecRepr>()
                    .expect("RustVecRepr")
                    .item_repr
                    .clone()
            };
            let llops = rtype_alloc_and_set(&rtyper, r_vec, r_signed.clone(), r_item);
            assert_only_direct_call_to(&llops, vec_helper_path(VecOp::AllocAndSet, kind));
        }
    }

    /// Build `newrustvec(ITEM, count, item)` and rtype it. `r_item` is the
    /// source repr of the fill value; the result repr supplies `item_repr`.
    fn rtype_alloc_and_set(
        rtyper: &std::rc::Rc<crate::translator::rtyper::rtyper::RPythonTyper>,
        r_vec: Arc<dyn Repr>,
        r_count: Arc<dyn Repr>,
        r_item: Arc<dyn Repr>,
    ) -> std::rc::Rc<std::cell::RefCell<crate::translator::rtyper::rtyper::LowLevelOpList>> {
        use crate::annotator::model::SomeValue;
        use crate::flowspace::model::{SpaceOperation, Variable};
        use crate::translator::rtyper::rtyper::{HighLevelOp, LowLevelOpList};

        let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            None,
        )));
        let v_result = Variable::new();
        v_result.set_concretetype(Some(r_vec.lowleveltype().clone()));
        let item = rust_vec_item_lltype(r_vec.lowleveltype())
            .cloned()
            .expect("header item lltype");
        let item_const = Hlvalue::Constant(crate::flowspace::model::Constant::new(
            ConstValue::LowLevelType(Box::new(item)),
        ));
        let v_count = Variable::new();
        v_count.set_concretetype(Some(LowLevelType::Signed));
        let v_item = Variable::new();
        v_item.set_concretetype(Some(r_item.lowleveltype().clone()));
        let v_count_h = Hlvalue::Variable(v_count);
        let v_item_h = Hlvalue::Variable(v_item);
        let hop = HighLevelOp::new(
            rtyper.clone(),
            SpaceOperation::new(
                "newrustvec".to_string(),
                vec![item_const.clone(), v_count_h.clone(), v_item_h.clone()],
                Hlvalue::Variable(v_result),
            ),
            Vec::new(),
            llops.clone(),
        );
        hop.args_v
            .borrow_mut()
            .extend([item_const, v_count_h, v_item_h]);
        hop.args_s.borrow_mut().extend([
            SomeValue::Impossible,
            SomeValue::Impossible,
            SomeValue::Impossible,
        ]);
        hop.args_r
            .borrow_mut()
            .extend([None, Some(r_count), Some(r_item)]);
        *hop.r_result.borrow_mut() = Some(r_vec);
        rtyper
            .translate_operation(&hop)
            .unwrap_or_else(|err| panic!("translate_operation newrustvec alloc_and_set: {err:?}"));
        llops
    }

    /// `rbuiltin.py rtype_cast_ptr_to_int` always yields `Signed`.
    /// `rint.py IntegerRepr.convert_from_to` then emits `cast_int_to_uint`
    /// for an `Unsigned` target.
    #[test]
    fn pair_rustvec_integer_convert_from_to_signed_then_uint() {
        use crate::flowspace::model::Variable;
        use crate::translator::rtyper::rint::{signed_repr, unsigned_repr};
        use crate::translator::rtyper::rtyper::LowLevelOpList;

        let (_ann, rtyper) = setup_rtyper();
        let r_from = rust_vec_repr(&rtyper, VecItemKind::Int);
        let v = Variable::new();
        v.set_concretetype(Some(r_from.lowleveltype().clone()));
        let v = Hlvalue::Variable(v);

        let mut signed_ops = LowLevelOpList::new(rtyper.clone(), None);
        let r_signed = signed_repr();
        let signed = pair_rustvec_integer_convert_from_to(
            r_from.as_ref(),
            r_signed.as_ref(),
            &v,
            &mut signed_ops,
        )
        .expect("Signed conversion rtypes")
        .expect("Signed conversion returns a value");
        assert_eq!(signed_ops.ops.len(), 1);
        assert_eq!(signed_ops.ops[0].opname, "cast_ptr_to_int");
        match &signed_ops.ops[0].result {
            Hlvalue::Variable(var) => {
                assert_eq!(var.concretetype(), Some(LowLevelType::Signed));
            }
            other => panic!("expected Variable result, got {other:?}"),
        }
        match &signed {
            Hlvalue::Variable(var) => {
                assert_eq!(var.concretetype(), Some(LowLevelType::Signed));
            }
            other => panic!("expected Variable, got {other:?}"),
        }

        let mut unsigned_ops = LowLevelOpList::new(rtyper, None);
        let r_unsigned = unsigned_repr();
        let unsigned = pair_rustvec_integer_convert_from_to(
            r_from.as_ref(),
            r_unsigned.as_ref(),
            &v,
            &mut unsigned_ops,
        )
        .expect("Unsigned conversion rtypes")
        .expect("Unsigned conversion returns a value");
        assert_eq!(unsigned_ops.ops.len(), 2);
        assert_eq!(unsigned_ops.ops[0].opname, "cast_ptr_to_int");
        assert_eq!(unsigned_ops.ops[1].opname, "cast_int_to_uint");
        match &unsigned_ops.ops[0].result {
            Hlvalue::Variable(var) => {
                assert_eq!(var.concretetype(), Some(LowLevelType::Signed));
            }
            other => panic!("expected Variable result, got {other:?}"),
        }
        match &unsigned_ops.ops[1].result {
            Hlvalue::Variable(var) => {
                assert_eq!(var.concretetype(), Some(LowLevelType::Unsigned));
            }
            other => panic!("expected Variable result, got {other:?}"),
        }
        match &unsigned {
            Hlvalue::Variable(var) => {
                assert_eq!(var.concretetype(), Some(LowLevelType::Unsigned));
            }
            other => panic!("expected Variable, got {other:?}"),
        }
    }

    fn rust_vec_hop(
        rtyper: &std::rc::Rc<crate::translator::rtyper::rtyper::RPythonTyper>,
        opname: &str,
        args: Vec<Hlvalue>,
    ) -> (
        HighLevelOp,
        std::rc::Rc<std::cell::RefCell<LowLevelOpList>>,
        Arc<dyn Repr>,
    ) {
        use crate::flowspace::model::{SpaceOperation, Variable};
        let r = rust_vec_repr(rtyper, VecItemKind::Int);
        let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            None,
        )));
        let hop = HighLevelOp::new(
            rtyper.clone(),
            SpaceOperation::new(
                opname.to_string(),
                args.clone(),
                Hlvalue::Variable(Variable::new()),
            ),
            Vec::new(),
            llops.clone(),
        );
        hop.args_v.borrow_mut().extend(args);
        (hop, llops, r)
    }

    fn const_string_annotation(value: &str) -> SomeValue {
        use crate::annotator::model::SomeString;
        use crate::flowspace::model::Constant;
        let mut s_attr = SomeString::new(false, false);
        s_attr.inner.base.const_box = Some(Constant::new(ConstValue::byte_str(value)));
        SomeValue::String(s_attr)
    }

    /// `PtrRepr.rtype_setattr` (rptr.py): `setfield` of the header `len`.
    #[test]
    fn rtype_setattr_len_emits_setfield() {
        use crate::annotator::model::{SomeInteger, SomeRustVec};
        use crate::flowspace::model::{Constant, Variable};
        use crate::translator::rtyper::rint::signed_repr;

        let (_ann, rtyper) = setup_rtyper();
        let r_signed = signed_repr();
        let v_vec = Variable::new();
        let r_vec_ty = rust_vec_repr(&rtyper, VecItemKind::Int);
        v_vec.set_concretetype(Some(r_vec_ty.lowleveltype().clone()));
        let v_n = Variable::new();
        v_n.set_concretetype(Some(LowLevelType::Signed));
        let (hop, llops, r) = rust_vec_hop(
            &rtyper,
            "setattr",
            vec![
                Hlvalue::Variable(v_vec),
                Hlvalue::Constant(Constant::with_concretetype(
                    ConstValue::byte_str("len"),
                    LowLevelType::Void,
                )),
                Hlvalue::Variable(v_n),
            ],
        );
        hop.args_s.borrow_mut().extend([
            SomeValue::RustVec(SomeRustVec::for_kind(VecItemKind::Int)),
            const_string_annotation("len"),
            SomeValue::Integer(SomeInteger::new(true, false)),
        ]);
        hop.args_r.borrow_mut().extend([
            Some(r.clone()),
            Some(crate::translator::rtyper::rmodel::impossible_repr() as Arc<dyn Repr>),
            Some(r_signed as Arc<dyn Repr>),
        ]);
        assert!(r.rtype_setattr(&hop).unwrap().is_none());
        let ops = llops.borrow();
        assert_eq!(ops.ops.len(), 1);
        assert_eq!(ops.ops[0].opname, "setfield");
        assert_eq!(ops.ops[0].args.len(), 3);
    }

    /// `PtrRepr.rtype_getattr` (rptr.py): `getfield` of the header `len`.
    #[test]
    fn rtype_getattr_len_emits_getfield() {
        use crate::annotator::model::{SomeInteger, SomeRustVec};
        use crate::flowspace::model::{Constant, Variable};
        use crate::translator::rtyper::rint::signed_repr;

        let (_ann, rtyper) = setup_rtyper();
        let r_signed = signed_repr();
        let v_vec = Variable::new();
        let r_vec_ty = rust_vec_repr(&rtyper, VecItemKind::Int);
        v_vec.set_concretetype(Some(r_vec_ty.lowleveltype().clone()));
        let (hop, llops, r) = rust_vec_hop(
            &rtyper,
            "getattr",
            vec![
                Hlvalue::Variable(v_vec),
                Hlvalue::Constant(Constant::with_concretetype(
                    ConstValue::byte_str("len"),
                    LowLevelType::Void,
                )),
            ],
        );
        hop.args_s.borrow_mut().extend([
            SomeValue::RustVec(SomeRustVec::for_kind(VecItemKind::Int)),
            const_string_annotation("len"),
        ]);
        hop.args_r.borrow_mut().extend([
            Some(r.clone()),
            Some(crate::translator::rtyper::rmodel::impossible_repr() as Arc<dyn Repr>),
        ]);
        *hop.s_result.borrow_mut() = Some(SomeValue::Integer(SomeInteger::new(false, false)));
        *hop.r_result.borrow_mut() = Some(r_signed);
        let result = r.rtype_getattr(&hop).unwrap().unwrap();
        assert!(matches!(result, Hlvalue::Variable(_)));
        let ops = llops.borrow();
        assert_eq!(ops.ops.len(), 1);
        assert_eq!(ops.ops[0].opname, "getfield");
        assert_eq!(ops.ops[0].args.len(), 2);
    }

    /// `PtrRepr.rtype_getattr` (rptr.py): `getfield` of the header `ptr`
    /// (`rlist.py` `ll_items`). Result lltype is the items pointer.
    #[test]
    fn rtype_getattr_ptr_emits_getfield() {
        use crate::annotator::model::SomeRustVec;
        use crate::flowspace::model::{Constant, Variable};
        use crate::translator::rtyper::llannotation::lltype_to_annotation;

        let (_ann, rtyper) = setup_rtyper();
        let v_vec = Variable::new();
        let r_vec_ty = rust_vec_repr(&rtyper, VecItemKind::Int);
        v_vec.set_concretetype(Some(r_vec_ty.lowleveltype().clone()));
        let ptr_ty = rust_vec_ptr_lltype(r_vec_ty.lowleveltype())
            .cloned()
            .expect("RustVec header declares ptr");
        let (hop, llops, r) = rust_vec_hop(
            &rtyper,
            "getattr",
            vec![
                Hlvalue::Variable(v_vec),
                Hlvalue::Constant(Constant::with_concretetype(
                    ConstValue::byte_str("ptr"),
                    LowLevelType::Void,
                )),
            ],
        );
        hop.args_s.borrow_mut().extend([
            SomeValue::RustVec(SomeRustVec::for_kind(VecItemKind::Int)),
            const_string_annotation("ptr"),
        ]);
        hop.args_r.borrow_mut().extend([
            Some(r.clone()),
            Some(crate::translator::rtyper::rmodel::impossible_repr() as Arc<dyn Repr>),
        ]);
        *hop.s_result.borrow_mut() = Some(lltype_to_annotation(ptr_ty.clone()));
        let result = r.rtype_getattr(&hop).unwrap().unwrap();
        assert!(matches!(result, Hlvalue::Variable(_)));
        let ops = llops.borrow();
        assert_eq!(ops.ops.len(), 1);
        assert_eq!(ops.ops[0].opname, "getfield");
        assert_eq!(ops.ops[0].args.len(), 2);
        match &ops.ops[0].result {
            Hlvalue::Variable(var) => {
                assert_eq!(
                    var.concretetype().as_ref(),
                    Some(&ptr_ty),
                    "getfield result lltype is the ptr field"
                );
            }
            other => panic!("expected Variable getfield result, got {other:?}"),
        }
    }

    /// `list(v)` on a `Vec<i64>` (`VecItemKind::Int`) is
    /// `gendirectcall(ll_copy, v)` (`rlist.py`
    /// `AbstractBaseListRepr.rtype_bltn_list`). The helper result is a
    /// RustVec header of the same item.
    #[test]
    fn rtype_bltn_list_int_emits_ll_copy() {
        use crate::annotator::model::SomeValue;
        use crate::flowspace::model::{SpaceOperation, Variable};
        use std::cell::RefCell as StdRef;
        use std::collections::HashMap;

        let (ann, rtyper) = setup_rtyper();
        let r_vec = rust_vec_repr(&rtyper, VecItemKind::Int);
        let vec_lltype = r_vec.lowleveltype().clone();

        let v_lst = Variable::new();
        v_lst.set_concretetype(Some(vec_lltype.clone()));
        let v_lst_h = Hlvalue::Variable(v_lst);
        let result_var = Variable::new();
        result_var.set_concretetype(Some(vec_lltype));
        let spaceop = SpaceOperation::new(
            "simple_call".to_string(),
            vec![v_lst_h.clone()],
            Hlvalue::Variable(result_var),
        );
        let llops = std::rc::Rc::new(StdRef::new(LowLevelOpList::new(rtyper.clone(), None)));
        let hop = HighLevelOp::new(rtyper.clone(), spaceop, Vec::new(), llops);
        hop.args_v.borrow_mut().push(v_lst_h);
        hop.args_s.borrow_mut().push(SomeValue::RustVec(
            crate::annotator::model::SomeRustVec::for_kind(VecItemKind::Int),
        ));
        hop.args_r.borrow_mut().push(Some(r_vec.clone()));
        *hop.r_result.borrow_mut() = Some(r_vec.clone());

        let out = crate::translator::rtyper::rbuiltin::rtype_builtin_list(&hop, &HashMap::new())
            .expect("list(RustVec) rtypes")
            .expect("list returns the fresh Vec Variable");
        let Hlvalue::Variable(_) = out else {
            panic!("list must return a Variable (the ll_copy result)");
        };
        assert_only_direct_call_to(&hop.llops, "ll_copy");
        let names: Vec<String> = ann
            .translator
            .graphs
            .borrow()
            .iter()
            .map(|g| g.borrow().name.clone())
            .collect();
        assert!(
            names.iter().any(|n| n == "ll_copy"),
            "list(RustVec) must mint an ll_copy helper graph, got {names:?}"
        );
        assert!(
            names.iter().any(|n| n == "ll_copy_raw_array_to_raw_array"),
            "list(RustVec) must mint the raw-copy helper, got {names:?}"
        );
        assert!(
            !names.iter().any(|n| n == "ll_arraycopy"),
            "list(RustVec) must not mint ll_arraycopy, got {names:?}"
        );
        let graphs = ann.translator.graphs.borrow();
        let copy = graphs
            .iter()
            .find(|g| g.borrow().name == "ll_copy")
            .expect("ll_copy graph");
        let inner = copy.borrow();
        let start = inner.startblock.borrow();
        let copy_op = start
            .operations
            .iter()
            .find(|op| {
                op.opname == "direct_call"
                    && matches!(&op.args[0], Hlvalue::Constant(c) if format!("{:?}", c.value).contains("ll_copy_raw_array_to_raw_array"))
            })
            .expect("ll_copy calls ll_copy_raw_array_to_raw_array");
        assert_eq!(copy_op.args.len(), 6, "func + 5 args: {:?}", copy_op.args);
        let dest = &copy_op.args[2];
        // `ll_copy` calls `ll_newlist`; the RustVec body of that helper
        // is `direct_call(ll_vec_newlist_hint_*, length)` (`NewHint`).
        let new_lst = start
            .operations
            .iter()
            .find(|op| {
                op.opname == "direct_call"
                    && matches!(&op.args[0], Hlvalue::Constant(c) if format!("{:?}", c.value).contains("ll_newlist"))
            })
            .map(|op| &op.result)
            .expect("ll_copy allocates a fresh header via ll_newlist");
        let newlist = graphs
            .iter()
            .find(|g| g.borrow().name == "ll_newlist")
            .expect("ll_newlist graph");
        let newlist_start = newlist.borrow().startblock.clone();
        let newlist_ops = newlist_start.borrow();
        assert!(
            newlist_ops.operations.iter().any(|op| {
                op.opname == "direct_call"
                    && matches!(&op.args[0], Hlvalue::Constant(c) if format!("{:?}", c.value).contains("ll_vec_newlist_hint"))
            }),
            "RustVec ll_newlist must call ll_vec_newlist_hint"
        );
        let dest_getfield = start
            .operations
            .iter()
            .find(|op| {
                op.opname == "getfield"
                    && op.result == *dest
                    && matches!(&op.args[1], Hlvalue::Constant(c) if matches!(&c.value, ConstValue::ByteStr(b) if b == b"ptr"))
            })
            .expect("dest is getfield(ptr) of the new header");
        assert_eq!(
            &dest_getfield.args[0], new_lst,
            "dest buffer is the freshly allocated header's ptr"
        );
    }

    /// `v[start:stop]` on a `Vec<PyObjectRef>` (`VecItemKind::Ref`) with
    /// non-constant nonneg bounds decomposes to `"startstop"` and lowers
    /// to `gendirectcall(ll_listslice_startstop, …)` (`rlist.py`
    /// `AbstractBaseListRepr.rtype_getslice`).
    #[test]
    fn rtype_getslice_ref_startstop_emits_ll_listslice_startstop() {
        use crate::annotator::model::{SomeInteger, SomeValue};
        use crate::flowspace::model::{SpaceOperation, Variable};
        use crate::translator::rtyper::rint::signed_repr;
        use std::cell::RefCell as StdRef;

        let (ann, rtyper) = setup_rtyper();
        let r_int: Arc<dyn Repr> = signed_repr();
        let r_vec = rust_vec_repr(&rtyper, VecItemKind::Ref);
        let vec_lltype = r_vec.lowleveltype().clone();

        let v_lst = Variable::new();
        v_lst.set_concretetype(Some(vec_lltype));
        let v_start = Variable::new();
        v_start.set_concretetype(Some(LowLevelType::Signed));
        let v_stop = Variable::new();
        v_stop.set_concretetype(Some(LowLevelType::Signed));
        let v_lst_h = Hlvalue::Variable(v_lst);
        let v_start_h = Hlvalue::Variable(v_start);
        let v_stop_h = Hlvalue::Variable(v_stop);
        let result_var = Variable::new();
        let spaceop = SpaceOperation::new(
            "getslice".to_string(),
            vec![v_lst_h.clone(), v_start_h.clone(), v_stop_h.clone()],
            Hlvalue::Variable(result_var),
        );
        let llops = std::rc::Rc::new(StdRef::new(LowLevelOpList::new(rtyper.clone(), None)));
        let hop = HighLevelOp::new(rtyper.clone(), spaceop, Vec::new(), llops);
        hop.args_v.borrow_mut().push(v_lst_h);
        hop.args_s.borrow_mut().push(SomeValue::RustVec(
            crate::annotator::model::SomeRustVec::for_kind(VecItemKind::Ref),
        ));
        hop.args_r.borrow_mut().push(Some(r_vec.clone()));
        hop.args_v.borrow_mut().push(v_start_h);
        hop.args_s
            .borrow_mut()
            .push(SomeValue::Integer(SomeInteger::new(
                /* nonneg */ true, false,
            )));
        hop.args_r.borrow_mut().push(Some(r_int.clone()));
        hop.args_v.borrow_mut().push(v_stop_h);
        hop.args_s
            .borrow_mut()
            .push(SomeValue::Integer(SomeInteger::new(
                /* nonneg */ true, false,
            )));
        hop.args_r.borrow_mut().push(Some(r_int.clone()));
        *hop.r_result.borrow_mut() = Some(r_vec.clone());

        let out = rtyper
            .translate_operation(&hop)
            .expect("translate_operation getslice must dispatch to RustVecRepr.rtype_getslice")
            .expect("getslice returns the fresh Vec Variable");
        let Hlvalue::Variable(_) = out else {
            panic!("getslice must return a Variable (the ll_listslice result)");
        };
        let ops = hop.llops.borrow();
        let direct_calls = ops
            .ops
            .iter()
            .filter(|op| op.opname == "direct_call")
            .count();
        assert_eq!(
            direct_calls,
            1,
            "expected a single ll_listslice_startstop direct_call, got {:?}",
            ops.ops.iter().map(|op| &op.opname).collect::<Vec<_>>()
        );
        let names: Vec<String> = ann
            .translator
            .graphs
            .borrow()
            .iter()
            .map(|g| g.borrow().name.clone())
            .collect();
        assert!(
            names.iter().any(|n| n == "ll_listslice_startstop"),
            "getslice must mint an ll_listslice_startstop helper graph, got {names:?}"
        );
    }

    /// `v[start:]` on a `Vec<PyObjectRef>` (`VecItemKind::Ref`) decomposes
    /// to `"startonly"` and lowers to
    /// `gendirectcall(ll_listslice_startonly, l, start)`.
    #[test]
    fn rtype_getslice_ref_startonly_emits_ll_listslice_startonly() {
        use crate::annotator::model::{SomeInteger, SomeValue, s_none};
        use crate::flowspace::model::{Constant, SpaceOperation, Variable};
        use crate::translator::rtyper::rint::signed_repr;
        use std::cell::RefCell as StdRef;

        let (ann, rtyper) = setup_rtyper();
        let r_int: Arc<dyn Repr> = signed_repr();
        let r_vec = rust_vec_repr(&rtyper, VecItemKind::Ref);
        let vec_lltype = r_vec.lowleveltype().clone();

        let v_lst = Variable::new();
        v_lst.set_concretetype(Some(vec_lltype));
        let v_start = Variable::new();
        v_start.set_concretetype(Some(LowLevelType::Signed));
        let v_lst_h = Hlvalue::Variable(v_lst);
        let v_start_h = Hlvalue::Variable(v_start);
        let c_stop = Hlvalue::Constant(Constant::new(ConstValue::None));
        let result_var = Variable::new();
        let spaceop = SpaceOperation::new(
            "getslice".to_string(),
            vec![v_lst_h.clone(), v_start_h.clone(), c_stop.clone()],
            Hlvalue::Variable(result_var),
        );
        let llops = std::rc::Rc::new(StdRef::new(LowLevelOpList::new(rtyper.clone(), None)));
        let hop = HighLevelOp::new(rtyper.clone(), spaceop, Vec::new(), llops);
        hop.args_v.borrow_mut().push(v_lst_h);
        hop.args_s.borrow_mut().push(SomeValue::RustVec(
            crate::annotator::model::SomeRustVec::for_kind(VecItemKind::Ref),
        ));
        hop.args_r.borrow_mut().push(Some(r_vec.clone()));
        hop.args_v.borrow_mut().push(v_start_h);
        hop.args_s
            .borrow_mut()
            .push(SomeValue::Integer(SomeInteger::new(
                /* nonneg */ true, false,
            )));
        hop.args_r.borrow_mut().push(Some(r_int.clone()));
        hop.args_v.borrow_mut().push(c_stop);
        hop.args_s.borrow_mut().push(s_none());
        hop.args_r.borrow_mut().push(Some(r_int.clone()));
        *hop.r_result.borrow_mut() = Some(r_vec.clone());

        rtyper
            .translate_operation(&hop)
            .expect("translate_operation getslice must dispatch to RustVecRepr.rtype_getslice")
            .expect("getslice returns the fresh Vec Variable");
        let ops = hop.llops.borrow();
        let direct_calls = ops
            .ops
            .iter()
            .filter(|op| op.opname == "direct_call")
            .count();
        assert_eq!(
            direct_calls,
            1,
            "expected a single ll_listslice_startonly direct_call, got {:?}",
            ops.ops.iter().map(|op| &op.opname).collect::<Vec<_>>()
        );
        let names: Vec<String> = ann
            .translator
            .graphs
            .borrow()
            .iter()
            .map(|g| g.borrow().name.clone())
            .collect();
        assert!(
            names.iter().any(|n| n == "ll_listslice_startonly"),
            "getslice [start:] must mint an ll_listslice_startonly helper graph, got {names:?}"
        );
    }

    /// `del v[start:]` on a `Vec<isize>` (`VecItemKind::Int`) decomposes
    /// to `"startonly"` and `gendirectcall`s the `look_inside_iff` wrapper.
    /// No `_ll_list_resize_le`: the shrink is `setfield(l, "len", start)`.
    #[test]
    fn rtype_delslice_int_startonly_emits_look_inside_iff_wrapper() {
        use crate::annotator::model::{SomeInteger, SomeValue, s_none};
        use crate::flowspace::model::{Constant, SpaceOperation, Variable};
        use crate::translator::rtyper::rint::signed_repr;
        use std::cell::RefCell as StdRef;

        let (ann, rtyper) = setup_rtyper();
        let r_int: Arc<dyn Repr> = signed_repr();
        let r_vec = rust_vec_repr(&rtyper, VecItemKind::Int);
        let vec_lltype = r_vec.lowleveltype().clone();

        let v_lst = Variable::new();
        v_lst.set_concretetype(Some(vec_lltype));
        let v_start = Variable::new();
        v_start.set_concretetype(Some(LowLevelType::Signed));
        let v_lst_h = Hlvalue::Variable(v_lst);
        let v_start_h = Hlvalue::Variable(v_start);
        let c_stop = Hlvalue::Constant(Constant::new(ConstValue::None));
        let result_var = Variable::new();
        result_var.set_concretetype(Some(LowLevelType::Void));
        let spaceop = SpaceOperation::new(
            "delslice".to_string(),
            vec![v_lst_h.clone(), v_start_h.clone(), c_stop.clone()],
            Hlvalue::Variable(result_var),
        );
        let llops = std::rc::Rc::new(StdRef::new(LowLevelOpList::new(rtyper.clone(), None)));
        let hop = HighLevelOp::new(rtyper.clone(), spaceop, Vec::new(), llops);
        hop.args_v.borrow_mut().push(v_lst_h);
        hop.args_s.borrow_mut().push(SomeValue::RustVec(
            crate::annotator::model::SomeRustVec::for_kind(VecItemKind::Int),
        ));
        hop.args_r.borrow_mut().push(Some(r_vec.clone()));
        hop.args_v.borrow_mut().push(v_start_h);
        hop.args_s
            .borrow_mut()
            .push(SomeValue::Integer(SomeInteger::new(true, false)));
        hop.args_r.borrow_mut().push(Some(r_int.clone()));
        hop.args_v.borrow_mut().push(c_stop);
        hop.args_s.borrow_mut().push(s_none());
        hop.args_r.borrow_mut().push(Some(r_int));

        rtyper
            .translate_operation(&hop)
            .expect("translate_operation delslice must dispatch to RustVecRepr.rtype_delslice");
        let ops = hop.llops.borrow();
        assert_eq!(
            ops.ops
                .iter()
                .filter(|op| op.opname == "direct_call")
                .count(),
            1,
            "expected a single look_inside_iff wrapper direct_call, got {:?}",
            ops.ops.iter().map(|op| &op.opname).collect::<Vec<_>>()
        );
        let direct = ops
            .ops
            .iter()
            .find(|op| op.opname == "direct_call")
            .expect("delslice startonly emits one direct_call");
        let dbg = format!("{:?}", direct.args[0]);
        assert!(
            dbg.contains("ll_listdelslice_startonly_look_inside_iff"),
            "gendirectcall is the look_inside_iff wrapper, got {dbg}"
        );
        let names: Vec<String> = ann
            .translator
            .graphs
            .borrow()
            .iter()
            .map(|g| g.borrow().name.clone())
            .collect();
        assert!(
            names.iter().any(|n| n == "ll_listdelslice_startonly"),
            "delslice must mint ll_listdelslice_startonly, got {names:?}"
        );
        assert!(
            !names.iter().any(|n| n == "_ll_list_resize_le"),
            "RustVec delslice does not mint _ll_list_resize_le, got {names:?}"
        );
    }

    /// `del v[a:b]` on a `Vec<PyObjectRef>` (`VecItemKind::Ref`) mints
    /// `ll_listdelslice_startstop` and `ll_arraymove`. No `_ll_list_resize_le`.
    #[test]
    fn rtype_delslice_ref_startstop_emits_startstop_helper() {
        use crate::annotator::model::{SomeInteger, SomeValue};
        use crate::flowspace::model::{SpaceOperation, Variable};
        use crate::translator::rtyper::rint::signed_repr;
        use std::cell::RefCell as StdRef;

        let (ann, rtyper) = setup_rtyper();
        let r_int: Arc<dyn Repr> = signed_repr();
        let r_vec = rust_vec_repr(&rtyper, VecItemKind::Ref);
        let vec_lltype = r_vec.lowleveltype().clone();

        let v_lst = Variable::new();
        v_lst.set_concretetype(Some(vec_lltype));
        let v_start = Variable::new();
        v_start.set_concretetype(Some(LowLevelType::Signed));
        let v_stop = Variable::new();
        v_stop.set_concretetype(Some(LowLevelType::Signed));
        let v_lst_h = Hlvalue::Variable(v_lst);
        let v_start_h = Hlvalue::Variable(v_start);
        let v_stop_h = Hlvalue::Variable(v_stop);
        let result_var = Variable::new();
        result_var.set_concretetype(Some(LowLevelType::Void));
        let spaceop = SpaceOperation::new(
            "delslice".to_string(),
            vec![v_lst_h.clone(), v_start_h.clone(), v_stop_h.clone()],
            Hlvalue::Variable(result_var),
        );
        let llops = std::rc::Rc::new(StdRef::new(LowLevelOpList::new(rtyper.clone(), None)));
        let hop = HighLevelOp::new(rtyper.clone(), spaceop, Vec::new(), llops);
        hop.args_v.borrow_mut().push(v_lst_h);
        hop.args_s.borrow_mut().push(SomeValue::RustVec(
            crate::annotator::model::SomeRustVec::for_kind(VecItemKind::Ref),
        ));
        hop.args_r.borrow_mut().push(Some(r_vec.clone()));
        hop.args_v.borrow_mut().push(v_start_h);
        hop.args_s
            .borrow_mut()
            .push(SomeValue::Integer(SomeInteger::new(true, false)));
        hop.args_r.borrow_mut().push(Some(r_int.clone()));
        hop.args_v.borrow_mut().push(v_stop_h);
        hop.args_s
            .borrow_mut()
            .push(SomeValue::Integer(SomeInteger::new(true, false)));
        hop.args_r.borrow_mut().push(Some(r_int));

        rtyper.translate_operation(&hop).expect(
            "translate_operation delslice startstop must dispatch to RustVecRepr.rtype_delslice",
        );
        let names: Vec<String> = ann
            .translator
            .graphs
            .borrow()
            .iter()
            .map(|g| g.borrow().name.clone())
            .collect();
        assert!(
            names.iter().any(|n| n == "ll_listdelslice_startstop"),
            "delslice [start:stop] must mint ll_listdelslice_startstop, got {names:?}"
        );
        assert!(
            names.iter().any(|n| n == "ll_arraymove"),
            "delslice [start:stop] must mint ll_arraymove, got {names:?}"
        );
        assert!(
            !names.iter().any(|n| n == "_ll_list_resize_le"),
            "RustVec delslice does not mint _ll_list_resize_le, got {names:?}"
        );
    }

    /// A fixed list of a classdef-less instance stores `GCREF`
    /// (`externalvsinternal`, `gcref=True`). The `Vec` header keeps that
    /// external pointer (`OBJECTPTR`). `ll_copy` still runs: the segment
    /// is the list item, and the helper result is the header.
    #[test]
    fn rtype_gcref_fixed_list_into_external_ref_vec() {
        use crate::annotator::model::SomeInstance;
        use crate::flowspace::model::{SpaceOperation, Variable};
        use std::collections::BTreeMap;

        let (_ann, rtyper) = setup_rtyper();
        let s_item = SomeValue::Instance(SomeInstance::new(None, false, BTreeMap::new()));
        let item_repr = rtyper.getrepr(&s_item).expect("instance repr");
        let fixed = std::sync::Arc::new(
            FixedSizeListRepr::new(&rtyper, item_repr.clone()).expect("fixed list"),
        );
        let r_vec = std::sync::Arc::new(RustVecRepr::new(item_repr).expect("rust vec"));
        let header_item = rust_vec_item_lltype(r_vec.lowleveltype())
            .expect("header item")
            .clone();
        assert_eq!(fixed.item_lowleveltype(), *GCREF);
        assert_ne!(header_item, *GCREF);
        assert_eq!(vec_item_kind_of(&header_item), Some(VecItemKind::Ref));

        let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            None,
        )));
        let v_self = Variable::new();
        v_self.set_concretetype(Some(fixed.lowleveltype().clone()));
        let v_result = Variable::new();
        v_result.set_concretetype(Some(r_vec.lowleveltype().clone()));
        let item_const = Hlvalue::Constant(crate::flowspace::model::Constant::new(
            ConstValue::LowLevelType(Box::new((*GCREF).clone())),
        ));
        let self_h = Hlvalue::Variable(v_self);
        let hop = HighLevelOp::new(
            rtyper.clone(),
            SpaceOperation::new(
                "ll_vec_copy_from_slice".to_string(),
                vec![item_const.clone(), self_h.clone()],
                Hlvalue::Variable(v_result),
            ),
            Vec::new(),
            llops.clone(),
        );
        *hop.args_v.borrow_mut() = vec![item_const, self_h];
        *hop.args_s.borrow_mut() = vec![s_item.clone(), s_item];
        *hop.args_r.borrow_mut() = vec![Some(r_vec.clone()), Some(fixed)];
        *hop.r_result.borrow_mut() = Some(r_vec.clone());

        let returned = rtype_ll_vec_copy_from_slice(&hop).expect("rtype fixed-list copy");
        let Some(Hlvalue::Variable(result)) = returned else {
            panic!("helper must return the new Vec, got {returned:?}");
        };
        assert_eq!(result.concretetype().as_ref(), Some(r_vec.lowleveltype()));
        assert_only_direct_call_to(&llops, "ll_vec_copy_from_fixed_list_GCREF");
    }

    /// A classed GC instance list stores `GCREF`.
    ///
    /// `lltypesystem/rlist.py` `FixedSizeListRepr._setup_repr` and
    /// `ListRepr._setup_repr` call `externalvsinternal(..., gcref=True)`.
    /// `rmodel.py` `externalvsinternal` matches a gc `Ptr` before the
    /// `getinstancerepr(None)` arm, so the internal item is `GCRefRepr`.
    /// A list of instances and a list of str are one `GcArray(GCREF)`.
    /// Classdef-less instances take the same arm
    /// ([`rtype_gcref_fixed_list_into_external_ref_vec`]).
    #[test]
    fn rtype_classed_gc_instance_list_stores_gcref() {
        use crate::annotator::classdesc::ClassDef;
        use crate::translator::rtyper::rclass::{Flavor, getinstancerepr};
        use crate::translator::rtyper::rlist::ListRepr;

        let (_ann, rtyper) = setup_rtyper();
        let classdef = ClassDef::new_standalone("pkg.Foo", None);
        let item_repr = getinstancerepr(&rtyper, Some(&classdef), Flavor::Gc)
            .expect("classed instance repr") as Arc<dyn Repr>;
        let fixed = FixedSizeListRepr::new(&rtyper, item_repr.clone()).expect("fixed list");
        let resized = ListRepr::new(&rtyper, item_repr).expect("resized list");
        assert_eq!(fixed.item_lowleveltype(), *GCREF);
        assert_eq!(resized.item_lowleveltype(), *GCREF);
    }

    fn assert_no_leaf(err: &TyperError, op: &str) {
        let text = err.to_string();
        assert!(
            text.contains(&format!("no {op} leaf"))
                && text.contains("issue #2793")
                && text.contains("Char"),
            "expected no {op} leaf for Char #2793, got {text}"
        );
    }

    fn char_vec_repr() -> Arc<RustVecRepr> {
        Arc::new(
            RustVecRepr::new(crate::translator::rtyper::rstr::char_repr())
                .expect("Char is an admitted primitive"),
        )
    }

    fn hop_on_char_vec(
        rtyper: &std::rc::Rc<crate::translator::rtyper::rtyper::RPythonTyper>,
        opname: &str,
        extra_lltypes: &[LowLevelType],
        extra_reprs: &[Arc<dyn Repr>],
        extra_s: &[SomeValue],
    ) -> (
        HighLevelOp,
        std::rc::Rc<std::cell::RefCell<LowLevelOpList>>,
        Arc<RustVecRepr>,
    ) {
        use crate::annotator::model::{SomeChar, SomeRustVec};
        use crate::flowspace::model::{SpaceOperation, Variable};
        let r = char_vec_repr();
        let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            None,
        )));
        let v_vec = Variable::new();
        v_vec.set_concretetype(Some(r.lowleveltype().clone()));
        let mut args = vec![Hlvalue::Variable(v_vec)];
        for ty in extra_lltypes {
            let v = Variable::new();
            v.set_concretetype(Some(ty.clone()));
            args.push(Hlvalue::Variable(v));
        }
        let hop = HighLevelOp::new(
            rtyper.clone(),
            SpaceOperation::new(
                opname.to_string(),
                args.clone(),
                Hlvalue::Variable(Variable::new()),
            ),
            Vec::new(),
            llops.clone(),
        );
        hop.args_v.borrow_mut().extend(args);
        hop.args_s
            .borrow_mut()
            .push(SomeValue::RustVec(SomeRustVec::new(SomeValue::Char(
                SomeChar::new(false),
            ))));
        hop.args_s.borrow_mut().extend(extra_s.iter().cloned());
        hop.args_r
            .borrow_mut()
            .push(Some(r.clone() as Arc<dyn Repr>));
        hop.args_r
            .borrow_mut()
            .extend(extra_reprs.iter().cloned().map(Some));
        *hop.r_result.borrow_mut() = Some(r.clone() as Arc<dyn Repr>);
        (hop, llops, r)
    }

    /// `rlist.py rtype_method_pop`: constant-0 is `ll_vec_pop_zero_*`, a
    /// nonneg index is `ll_vec_pop_nonneg_*`.
    #[test]
    fn rtype_method_pop_zero_and_pop_nonneg_calls_the_helpers() {
        use crate::annotator::model::{SomeInteger, SomeRustVec, SomeValue};
        use crate::flowspace::model::{Constant, SpaceOperation, Variable};
        use crate::translator::rtyper::rint::signed_repr;

        let (_ann, rtyper) = setup_rtyper();
        let s_item = *SomeRustVec::for_kind(VecItemKind::Ref).s_item;
        let r = Arc::new(
            RustVecRepr::new(rtyper.getrepr(&s_item).expect("item repr")).expect("RustVecRepr"),
        );
        let r_int: Arc<dyn Repr> = signed_repr();
        let r_item = r.item_repr().clone();

        let hop_pop = |index_s: SomeValue| {
            let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
                rtyper.clone(),
                None,
            )));
            let v_vec = Variable::new();
            v_vec.set_concretetype(Some(r.lowleveltype().clone()));
            let v_idx = Variable::new();
            v_idx.set_concretetype(Some(LowLevelType::Signed));
            let v_result = Variable::new();
            v_result.set_concretetype(Some(r_item.lowleveltype().clone()));
            let hop = HighLevelOp::new(
                rtyper.clone(),
                SpaceOperation::new(
                    "simple_call".to_string(),
                    vec![Hlvalue::Variable(v_vec.clone()), Hlvalue::Variable(v_idx)],
                    Hlvalue::Variable(v_result),
                ),
                Vec::new(),
                llops.clone(),
            );
            hop.args_v.borrow_mut().extend(hop.spaceop.args.clone());
            hop.args_s.borrow_mut().extend([
                SomeValue::RustVec(SomeRustVec::for_kind(VecItemKind::Ref)),
                index_s,
            ]);
            hop.args_r
                .borrow_mut()
                .extend([Some(r.clone() as Arc<dyn Repr>), Some(r_int.clone())]);
            *hop.r_result.borrow_mut() = Some(r_item.clone());
            *hop.s_result.borrow_mut() = Some(s_item.clone());
            (hop, llops)
        };

        let mut s_zero = SomeInteger::new(true, false);
        s_zero.base.const_box = Some(Constant::new(ConstValue::Int(0)));
        let (hop, llops) = hop_pop(SomeValue::Integer(s_zero));
        r.rtype_method("pop", &hop)
            .expect("pop(0) rtypes")
            .expect("pop(0) returns the item");
        assert_only_direct_call_to(&llops, vec_helper_path(VecOp::PopZero, VecItemKind::Ref));

        let (hop, llops) = hop_pop(SomeValue::Integer(SomeInteger::new(true, false)));
        r.rtype_method("pop", &hop)
            .expect("pop(i) rtypes")
            .expect("pop(i) returns the item");
        assert_only_direct_call_to(&llops, vec_helper_path(VecOp::PopNonneg, VecItemKind::Ref));
    }

    /// `resize` / `clone_from` mint the Int helper graphs named by the table.
    #[test]
    fn rtype_method_resize_and_clone_from_call_the_helpers() {
        use crate::annotator::model::{SomeInteger, SomeRustVec, SomeValue};
        use crate::flowspace::model::{SpaceOperation, Variable};
        use crate::translator::rtyper::rint::signed_repr;

        let (_ann, rtyper) = setup_rtyper();
        let s_item = *SomeRustVec::for_kind(VecItemKind::Int).s_item;
        let r = Arc::new(
            RustVecRepr::new(rtyper.getrepr(&s_item).expect("item repr")).expect("RustVecRepr"),
        );
        let r_int: Arc<dyn Repr> = signed_repr();
        let r_item = r.item_repr().clone();

        let hop_resize = {
            let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
                rtyper.clone(),
                None,
            )));
            let v_vec = Variable::new();
            v_vec.set_concretetype(Some(r.lowleveltype().clone()));
            let v_n = Variable::new();
            v_n.set_concretetype(Some(LowLevelType::Signed));
            let v_fill = Variable::new();
            v_fill.set_concretetype(Some(r_item.lowleveltype().clone()));
            let v_result = Variable::new();
            v_result.set_concretetype(Some(LowLevelType::Void));
            let hop = HighLevelOp::new(
                rtyper.clone(),
                SpaceOperation::new(
                    "simple_call".to_string(),
                    vec![
                        Hlvalue::Variable(v_vec.clone()),
                        Hlvalue::Variable(v_n),
                        Hlvalue::Variable(v_fill),
                    ],
                    Hlvalue::Variable(v_result),
                ),
                Vec::new(),
                llops.clone(),
            );
            hop.args_v.borrow_mut().extend(hop.spaceop.args.clone());
            hop.args_s.borrow_mut().extend([
                SomeValue::RustVec(SomeRustVec::for_kind(VecItemKind::Int)),
                SomeValue::Integer(SomeInteger::new(true, false)),
                s_item.clone(),
            ]);
            hop.args_r.borrow_mut().extend([
                Some(r.clone() as Arc<dyn Repr>),
                Some(r_int.clone()),
                Some(r_item.clone()),
            ]);
            *hop.r_result.borrow_mut() =
                Some(Arc::new(crate::translator::rtyper::rmodel::VoidRepr::new()) as Arc<dyn Repr>);
            (hop, llops)
        };
        let (hop, llops) = hop_resize;
        r.rtype_method("resize", &hop).expect("resize rtypes");
        assert_only_direct_call_to(&llops, vec_helper_path(VecOp::Resize, VecItemKind::Int));

        let hop_clone_from = {
            let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
                rtyper.clone(),
                None,
            )));
            let v_dst = Variable::new();
            v_dst.set_concretetype(Some(r.lowleveltype().clone()));
            let v_src = Variable::new();
            v_src.set_concretetype(Some(r.lowleveltype().clone()));
            let v_result = Variable::new();
            v_result.set_concretetype(Some(LowLevelType::Void));
            let hop = HighLevelOp::new(
                rtyper.clone(),
                SpaceOperation::new(
                    "simple_call".to_string(),
                    vec![Hlvalue::Variable(v_dst), Hlvalue::Variable(v_src)],
                    Hlvalue::Variable(v_result),
                ),
                Vec::new(),
                llops.clone(),
            );
            hop.args_v.borrow_mut().extend(hop.spaceop.args.clone());
            hop.args_s.borrow_mut().extend([
                SomeValue::RustVec(SomeRustVec::for_kind(VecItemKind::Int)),
                SomeValue::RustVec(SomeRustVec::for_kind(VecItemKind::Int)),
            ]);
            hop.args_r.borrow_mut().extend([
                Some(r.clone() as Arc<dyn Repr>),
                Some(r.clone() as Arc<dyn Repr>),
            ]);
            *hop.r_result.borrow_mut() =
                Some(Arc::new(crate::translator::rtyper::rmodel::VoidRepr::new()) as Arc<dyn Repr>);
            (hop, llops)
        };
        let (hop, llops) = hop_clone_from;
        r.rtype_method("clone_from", &hop)
            .expect("clone_from rtypes");
        assert_only_direct_call_to(&llops, vec_helper_path(VecOp::CloneFrom, VecItemKind::Int));
    }

    /// Stride-dependent ops on a Char Vec raise at the op. `len` rtypes.
    #[test]
    fn narrow_item_ops_error_at_the_op_and_len_rtypes() {
        use crate::annotator::model::SomeInteger;
        use crate::translator::rtyper::rint::signed_repr;
        use crate::translator::rtyper::rlist::mint_ll_copy_raw_array;

        let (_ann, rtyper) = setup_rtyper();
        let r_int: Arc<dyn Repr> = signed_repr();
        let r_char: Arc<dyn Repr> = crate::translator::rtyper::rstr::char_repr();
        let s_int = SomeValue::Integer(SomeInteger::new(true, false));
        let s_char = SomeValue::Char(crate::annotator::model::SomeChar::new(false));

        let (hop, _llops, r) = hop_on_char_vec(
            &rtyper,
            "getitem",
            &[LowLevelType::Signed],
            &[r_int.clone()],
            &[s_int.clone()],
        );
        let err = r.rtype_getitem(&hop).expect_err("Char getitem has no leaf");
        assert_no_leaf(&err, "getitem");

        let (hop, _llops, r) = hop_on_char_vec(
            &rtyper,
            "setitem",
            &[LowLevelType::Signed, LowLevelType::Char],
            &[r_int.clone(), r_char.clone()],
            &[s_int.clone(), s_char.clone()],
        );
        let err = r.rtype_setitem(&hop).expect_err("Char setitem has no leaf");
        assert_no_leaf(&err, "setitem");

        let (hop, _llops, r) = hop_on_char_vec(
            &rtyper,
            "simple_call",
            &[LowLevelType::Char],
            &[r_char.clone()],
            &[s_char.clone()],
        );
        let err = r
            .rtype_method("append", &hop)
            .expect_err("Char push has no leaf");
        assert_no_leaf(&err, "push");

        let (hop, _llops, r) = hop_on_char_vec(&rtyper, "simple_call", &[], &[], &[]);
        let err = r
            .rtype_method("pop", &hop)
            .expect_err("Char pop has no leaf");
        assert_no_leaf(&err, "pop");

        let (hop, _llops, r) = hop_on_char_vec(
            &rtyper,
            "simple_call",
            &[LowLevelType::Signed, LowLevelType::Char],
            &[r_int.clone(), r_char.clone()],
            &[s_int.clone(), s_char.clone()],
        );
        let err = r
            .rtype_method("resize", &hop)
            .expect_err("Char resize has no leaf");
        assert_no_leaf(&err, "resize");

        let (hop, _llops, r) = hop_on_char_vec(&rtyper, "simple_call", &[], &[], &[]);
        let err = r
            .rtype_method("clone_from", &hop)
            .expect_err("Char clone_from has no leaf");
        assert_no_leaf(&err, "clone_from");

        let (hop, _llops, r) = hop_on_char_vec(&rtyper, "simple_call", &[], &[], &[]);
        let err = r
            .rtype_bltn_list(&hop)
            .expect_err("Char ll_copy has no leaf");
        assert_no_leaf(&err, "ll_copy");

        let err = mint_ll_copy_raw_array(rtyper.as_ref(), LowLevelType::Char)
            .err()
            .expect("Char arraycopy has no leaf");
        assert_no_leaf(&err, "ll_copy");

        let err = r
            .helper_path(VecOp::GetItem)
            .expect_err("helper_path must not pick an Int leaf for Char");
        assert_no_leaf(&err, "getitem");

        let (hop, llops, r) = hop_on_char_vec(&rtyper, "len", &[], &[], &[]);
        let out = r.rtype_len(&hop).expect("Char len rtypes");
        assert!(matches!(out, Some(Hlvalue::Variable(_))));
        let ops = llops.borrow();
        assert_eq!(ops.ops.len(), 1);
        assert_eq!(ops.ops[0].opname, "getfield");
    }
}
