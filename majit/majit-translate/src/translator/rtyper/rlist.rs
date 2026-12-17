//! RPython `rpython/rtyper/rlist.py` + `lltypesystem/rlist.py` —
//! minimal `FixedSizeListRepr` slice covering the `len(list)` lowering.
//!
//! Rust slices (`&[T]`) and fixed arrays annotate as a non-resized
//! `SomeList` (`bookkeeper`), so `slice.len()` — routed to the rtyper's
//! `len` operation by `flowspace_adapter` — lands on this repr's
//! `rtype_len`.
//!
//! The resized `ListRepr` lands its data shape (`Ptr(GcStruct("list",
//! ("length", Signed), ("items", Ptr(GcArray(ITEM)))))`) and the
//! `rtype_len` lowering (`ll_length` reads the `length` field). The
//! `ADTIList` / `ADTIFixedList` adtmeth tables, `rtype_method_append` /
//! `getitem` / `setitem` / iterators, the `_ll_list_resize*` family and
//! the `pairtype(BaseListRepr, BaseListRepr)` operations are deferred to
//! follow-on slices. For `FixedSizeListRepr` only the data shape
//! `Ptr(GcArray(ITEM))` and the `ll_fixed_length` lowering land.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

use indexmap::IndexMap;

use crate::flowspace::model::{
    Block, BlockRef, BlockRefExt, ConstValue, Constant, FunctionGraph, GraphFunc, Hlvalue, Link,
    SpaceOperation, Variable,
};
use crate::flowspace::pygraph::PyGraph;
use crate::rlib::jit::{LookInsidePred, mint_look_inside_iff};
use crate::translator::backendopt::constfold::WE_ARE_JITTED_TAG_ID;
use crate::translator::rtyper::error::TyperError;
use crate::translator::rtyper::lltypesystem::llmemory::{itemoffsetof, sizeof};
use crate::translator::rtyper::lltypesystem::lltype::{
    _ptr, Array, FuncType, LowLevelType, LowLevelValue, MallocFlavor, Ptr, PtrTarget, Struct,
    functionptr, malloc, signed_long_long,
};
use crate::translator::rtyper::lltypesystem::rbuilder::close_ovfcheck_block;
use crate::translator::rtyper::lltypesystem::rffi::CCHARP;
use crate::translator::rtyper::lltypesystem::rstr::{
    jit_isconstant_intrinsic_funcptr, jit_isvirtual_intrinsic_funcptr, sub_helper_funcptr_constant,
};
use crate::translator::rtyper::rmodel::{
    PtrRepr, RTypeResult, Repr, ReprState, gc_flavor_const, inputconst_from_lltype,
};
use crate::translator::rtyper::rrustvec::{
    RUST_VEC_HINT, rust_vec_item_key_segment, rust_vec_item_kind_of_item, rust_vec_item_lltype,
    rust_vec_lltype, rust_vec_no_leaf_error, rust_vec_ptr_lltype,
};
use crate::translator::rtyper::rtyper::{
    ConvertedTo, GenopResult, HighLevelOp, LowLevelFunction, RPythonTyper, SliceKind,
    constant_with_lltype, exception_args, functionptr_const, helper_pygraph_from_graph,
    variable_with_lltype, void_field_const,
};

/// RPython `class FixedSizeListRepr(AbstractFixedSizeListRepr,
/// BaseListRepr)` (`lltypesystem/rlist.py`):
///
/// ```python
/// def _setup_repr(self):
///     if 'item_repr' not in self.__dict__:
///         self.external_item_repr, self.item_repr = externalvsinternal(
///             self.rtyper, self._item_repr_computer(), gcref=True)
///     if isinstance(self.LIST, GcForwardReference):
///         ITEMARRAY = self.get_itemarray_lowleveltype()
///         self.LIST.become(ITEMARRAY)
/// ```
///
/// `LIST` becomes a bare `GcArray(ITEM)` (no `length`/`items` wrapper —
/// that is the resized `ListRepr`), so the low-level type is
/// `Ptr(GcArray(ITEM))`.
#[derive(Debug)]
pub struct FixedSizeListRepr {
    state: ReprState,
    lltype: LowLevelType,
    /// `self.item_repr` (`lltypesystem/rlist.py:177`) — the internal
    /// (gcref-wrapped) element repr; its lowleveltype is the array
    /// element type and the `getitem` result type.
    item_repr: Arc<dyn Repr>,
    /// `self.external_item_repr` (`lltypesystem/rlist.py:177`) — the
    /// external element repr `recast` ([`list_recast`]) converts a getitem
    /// result back to. For primitive items this is a clone of the same
    /// cached `Arc` as `item_repr`, so the recast short-circuits to
    /// identity. `externalvsinternal(..., gcref=True)` (`rmodel.py`) wraps
    /// every gc `Ptr` item — `Ptr(STR)` and an instance pointer alike —
    /// as `GCRefRepr`, so `item_repr` is `GCREF` and `external_item_repr`
    /// stays the concrete repr.
    external_item_repr: Arc<dyn Repr>,
    /// `self.list_cache = {}` (`BaseListRepr.__init__`). Identity cache of
    /// prebuilt list constants (`AbstractBaseListRepr.convert_const`). The
    /// `usize` key is `Arc::as_ptr` of the host `ConstValue::List` items;
    /// the stored `Arc` keeps that address live while the entry exists.
    list_cache: RefCell<IndexMap<usize, (Arc<Vec<ConstValue>>, _ptr)>>,
}

impl FixedSizeListRepr {
    pub fn new(rtyper: &Rc<RPythonTyper>, item_repr: Arc<dyn Repr>) -> Result<Self, TyperError> {
        // `BaseListRepr._setup_repr` / `FixedSizeListRepr._setup_repr`
        // (`lltypesystem/rlist.py`) always pass `gcref=True`.
        let (external_item_repr, internal) =
            crate::translator::rtyper::rclass::externalvsinternal(rtyper, item_repr, true)?;
        let item_lltype = internal.lowleveltype().clone();
        let arr = Array::gc(item_lltype);
        let lltype = LowLevelType::Ptr(Box::new(Ptr {
            TO: PtrTarget::Array(arr),
        }));
        Ok(FixedSizeListRepr {
            state: ReprState::new(),
            lltype,
            item_repr: internal,
            external_item_repr,
            list_cache: RefCell::new(IndexMap::new()),
        })
    }

    pub(crate) fn item_lowleveltype(&self) -> LowLevelType {
        self.item_repr.lowleveltype().clone()
    }

    /// RPython `FixedSizeListRepr.prepare_const` (`lltypesystem/rlist.py`):
    /// `return malloc(self.LIST, n, immortal=True)`.
    fn prepare_const(&self, n: usize) -> Result<_ptr, TyperError> {
        let LowLevelType::Ptr(ptr) = &self.lltype else {
            return Err(TyperError::message(format!(
                "FixedSizeListRepr.prepare_const: lowleveltype is not Ptr, got {:?}",
                self.lltype
            )));
        };
        let list_t = LowLevelType::from(ptr.TO.clone());
        malloc(list_t, Some(n), MallocFlavor::Gc, true).map_err(TyperError::message)
    }
}

/// Lowleveltype of an unresized list of str.
///
/// `FixedSizeListRepr._setup_repr` calls
/// `externalvsinternal(..., gcref=True)` (`rmodel.py`). `StringRepr` is
/// `Ptr(STR)`, a GC pointer, so the internal item is `GCRefRepr`
/// (`GCREF`) and the list is `Ptr(GcArray(GCREF))`. Each slot still holds
/// the `STR` pointer the convertvar helper allocated; the wrap is that
/// cast, not a second copy.
pub(crate) fn list_of_str_lltype() -> LowLevelType {
    let arr = Array::gc(crate::translator::rtyper::lltypesystem::lltype::GCREF.clone());
    LowLevelType::Ptr(Box::new(Ptr {
        TO: PtrTarget::Array(arr),
    }))
}

/// RPython `AbstractBaseListRepr.recast(self, llops, v)` (`rlist.py`):
///
/// ```python
/// def recast(self, llops, v):
///     return llops.convertvar(v, self.item_repr, self.external_item_repr)
/// ```
///
/// Converts a `getitem` result from the internal element repr (the array
/// element type) back to the external repr the caller annotated. For the
/// primitive items a live subject builds, `item_repr` and
/// `external_item_repr` are clones of the same cached `Arc`, so `convertvar`
/// short-circuits to identity (its `ptr::eq` guard) and emits no op. A
/// gc-instance element list (`external != internal`) converts the internal
/// `GCREF` item back to the concrete external repr
/// (`pairtype(GCRefRepr, Repr).convert_from_to`, `rgcref.py`).
fn list_recast(
    hop: &HighLevelOp,
    item_repr: &Arc<dyn Repr>,
    external_item_repr: &Arc<dyn Repr>,
    v: Hlvalue,
) -> Result<Hlvalue, TyperError> {
    hop.llops
        .borrow_mut()
        .convertvar(v, item_repr.as_ref(), external_item_repr.as_ref())
}

/// RPython `AbstractBaseListRepr.convert_const` (`rlist.py`) None arm:
/// `return self.null_const()`. `lltypesystem/rlist.py`
/// `BaseListRepr.null_const` is `nullptr(self.LIST)` — a null `_ptr`
/// of `self.lowleveltype`, which `inputconst` then checks with
/// `lltype._contains_value` (`Ptr` accepts `_ptr`, not Python `None`).
fn list_null_const(lltype: &LowLevelType, value: &ConstValue) -> Result<Constant, TyperError> {
    if matches!(value, ConstValue::None) {
        let LowLevelType::Ptr(ptr) = lltype else {
            return Err(TyperError::message(format!(
                "list null_const: lowleveltype is not Ptr, got {lltype:?}"
            )));
        };
        return Ok(Constant::with_concretetype(
            ConstValue::LLPtr(Box::new(ptr.as_ref().clone()._defl())),
            lltype.clone(),
        ));
    }
    Err(TyperError::message(format!("expected a list: {value:?}")))
}

/// RPython `AbstractBaseListRepr.convert_const` (`rlist.py`):
///
/// ```python
/// def convert_const(self, listobj):
///     if listobj is None:
///         return self.null_const()
///     if not isinstance(listobj, list):
///         raise TyperError("expected a list: %r" % (listobj,))
///     try:
///         key = Constant(listobj)
///         return self.list_cache[key]
///     except KeyError:
///         self.setup()
///         n = len(listobj)
///         result = self.prepare_const(n)
///         self.list_cache[key] = result
///         r_item = self.item_repr
///         if r_item.lowleveltype is not Void:
///             for i in range(n):
///                 x = listobj[i]
///                 result.ll_setitem_fast(i, r_item.convert_const(x))
///         return result
/// ```
///
/// The cache is keyed on host-list identity (`Arc::as_ptr` of
/// `ConstValue::List`), matching `Constant(listobj)` identity hashing.
/// `prepare_const` is [`FixedSizeListRepr::prepare_const`] or
/// [`ListRepr::prepare_const`]. The returned `Constant` is stamped with
/// the repr's `lowleveltype`.
fn convert_prebuilt_list_const(
    repr: &dyn Repr,
    list_cache: &RefCell<IndexMap<usize, (Arc<Vec<ConstValue>>, _ptr)>>,
    item_repr: &Arc<dyn Repr>,
    prepare_const: impl FnOnce(usize) -> Result<_ptr, TyperError>,
    value: &ConstValue,
) -> Result<Constant, TyperError> {
    let ConstValue::List(items) = value else {
        return list_null_const(repr.lowleveltype(), value);
    };
    let key = Arc::as_ptr(items) as usize;
    if let Some(cached) = list_cache.borrow().get(&key).map(|(_, p)| p.clone()) {
        return Ok(Constant::with_concretetype(
            ConstValue::LLPtr(Box::new(cached)),
            repr.lowleveltype().clone(),
        ));
    }
    Repr::setup(repr)?;
    let n = items.len();
    let mut result = prepare_const(n)?;
    list_cache
        .borrow_mut()
        .insert(key, (items.clone(), result.clone()));
    if !matches!(item_repr.lowleveltype(), LowLevelType::Void) {
        for (i, x) in items.iter().enumerate() {
            let item_const = item_repr.convert_const(x)?;
            let llval = crate::translator::rtyper::rclass::constant_to_lowlevel_value(&item_const)?;
            list_ll_setitem_fast(&mut result, i, llval)?;
        }
    }
    Ok(Constant::with_concretetype(
        ConstValue::LLPtr(Box::new(result)),
        repr.lowleveltype().clone(),
    ))
}

/// `result.ll_setitem_fast(i, item)` analogue used by
/// `AbstractBaseListRepr.convert_const`. `FixedSizeListRepr` is
/// `Ptr(GcArray)` so the write is array `setitem`; `ListRepr` writes
/// `items[i]` (`lltypesystem/rlist.py` `ll_setitem_fast`).
fn list_ll_setitem_fast(
    result: &mut _ptr,
    index: usize,
    val: LowLevelValue,
) -> Result<(), TyperError> {
    match &result._TYPE.TO {
        PtrTarget::Array(_) | PtrTarget::FixedSizeArray(_) => {
            result.setitem(index, val).map_err(TyperError::message)
        }
        PtrTarget::Struct(_) => {
            let items_val = result.getattr("items").map_err(TyperError::message)?;
            let LowLevelValue::Ptr(mut items_ptr) = items_val else {
                return Err(TyperError::message(format!(
                    "list convert_const: items field is not a pointer, got {items_val:?}"
                )));
            };
            items_ptr.setitem(index, val).map_err(TyperError::message)
        }
        other => Err(TyperError::message(format!(
            "list convert_const: ll_setitem_fast on unexpected pointer target {other:?}"
        ))),
    }
}

impl Repr for FixedSizeListRepr {
    fn lowleveltype(&self) -> &LowLevelType {
        &self.lltype
    }

    fn state(&self) -> &ReprState {
        &self.state
    }

    fn class_name(&self) -> &'static str {
        "FixedSizeListRepr"
    }

    fn repr_class_id(&self) -> super::pairtype::ReprClassId {
        super::pairtype::ReprClassId::FixedSizeListRepr
    }

    /// RPython `AbstractBaseListRepr.convert_const` (`rlist.py`).
    fn convert_const(&self, value: &ConstValue) -> Result<Constant, TyperError> {
        convert_prebuilt_list_const(
            self,
            &self.list_cache,
            &self.item_repr,
            |n| self.prepare_const(n),
            value,
        )
    }

    /// RPython `AbstractBaseListRepr.rtype_len(self, hop)`
    /// (`rlist.py:124-130`):
    ///
    /// ```python
    /// def rtype_len(self, hop):
    ///     v_lst, = hop.inputargs(self)
    ///     if hop.args_s[0].listdef.listitem.resized:
    ///         ll_func = ll_len
    ///     else:
    ///         ll_func = ll_len_foldable
    ///     return hop.gendirectcall(ll_func, v_lst)
    /// ```
    ///
    /// `FixedSizeListRepr` is only minted for the non-resized case, so
    /// the lowering is the `ll_len_foldable` path: `l.ll_length()` →
    /// `ll_fixed_length` (`lltypesystem/rlist.py`) = `len(l)` =
    /// the `getarraysize` op on the `Ptr(GcArray)` receiver. The
    /// `len_foldable` oopspec is a tracing-time JIT hint; the lowered
    /// op is the bare `getarraysize`.
    fn rtype_len(&self, hop: &HighLevelOp) -> RTypeResult {
        let vlist = hop.inputargs(vec![ConvertedTo::Repr(self)])?;
        let ptr_lltype = self.lltype.clone();
        let ptr_for_builder = ptr_lltype.clone();
        let helper = hop.rtyper.lowlevel_helper_function_with_builder(
            "ll_fixed_length".to_string(),
            vec![ptr_lltype],
            LowLevelType::Signed,
            move |_rtyper, _args, _result| {
                build_ll_fixed_length_helper_graph("ll_fixed_length", ptr_for_builder.clone())
            },
        )?;
        hop.gendirectcall(&helper, vlist)
    }

    /// RPython `pair(AbstractBaseListRepr, IntegerRepr).rtype_getitem`
    /// (`rlist.py:247-267`):
    ///
    /// ```python
    /// def rtype_getitem((r_lst, r_int), hop, checkidx=False):
    ///     v_lst, v_index = hop.inputargs(r_lst, Signed)
    ///     ...
    ///     spec = dum_nocheck
    ///     hop.exception_cannot_occur()
    ///     ...
    ///     if hop.args_s[1].nonneg:
    ///         llfn = ll_getitem_nonneg
    ///     ...
    ///     v_res = hop.gendirectcall(llfn, ..., v_lst, v_index)
    ///     return r_lst.recast(hop.llops, v_res)
    /// ```
    ///
    /// `FixedSizeListRepr` is the non-resized list — a Rust slice
    /// (`&[T]`) or fixed array. The `(checkidx, nonneg)` selection is
    /// shared with the resized list through [`list_rtype_getitem`]: the
    /// nonneg + `dum_nocheck` fast path collapses through
    /// `ll_getitem_foldable_nonneg` → `ll_fixed_getitem_fast(l, index)` →
    /// `l[index]` (`lltypesystem/rlist.py`) to the bare
    /// `getarrayitem` on the `Ptr(GcArray)` receiver, while the
    /// negative-index (`ll_fixed_getitem`) and `checkidx`
    /// (IndexError-raising `ll_fixed_getitem_*_checked`) helpers fold / window
    /// the index before dispatching to that fast helper. Rust slice indexing
    /// only ever exercises the nonneg + `dum_nocheck` path.
    ///
    /// The upstream result `recast` (`rlist.py`
    /// `return r_lst.recast(hop.llops, v_res)`) is applied via
    /// [`list_recast`]: `convertvar(v_res, item_repr, external_item_repr)`.
    /// For the primitive items a live subject builds `external == internal`
    /// (clones of the same cached `Arc`), so the recast short-circuits to
    /// identity and emits no op; a GC-instance list downcasts the internal
    /// root repr to the concrete external repr.
    fn rtype_getitem(&self, hop: &HighLevelOp) -> RTypeResult {
        let v_res = list_rtype_getitem(
            hop,
            self,
            ListLayout::Fixed,
            &self.lltype,
            self.item_repr.lowleveltype(),
        )?;
        list_recast(hop, &self.item_repr, &self.external_item_repr, v_res).map(Some)
    }

    /// RPython `pair(AbstractBaseListRepr, IntegerRepr).rtype_setitem`
    /// (`rlist.py:272-284`):
    ///
    /// ```python
    /// def rtype_setitem((r_lst, r_int), hop):
    ///     if hop.has_implicit_exception(IndexError):
    ///         spec = dum_checkidx
    ///     else:
    ///         spec = dum_nocheck
    ///     v_func = hop.inputconst(Void, spec)
    ///     v_lst, v_index, v_item = hop.inputargs(r_lst, Signed, r_lst.item_repr)
    ///     if hop.args_s[1].nonneg:
    ///         llfn = ll_setitem_nonneg
    ///     else:
    ///         llfn = ll_setitem
    ///     hop.exception_is_here()
    ///     return hop.gendirectcall(llfn, v_func, v_lst, v_index, v_item)
    /// ```
    ///
    /// Shares the `(checkidx, nonneg)` selection with the resized list via
    /// [`list_rtype_setitem`]. The `dum_nocheck` + nonneg fast path
    /// (`ll_setitem_nonneg(dum_nocheck, l, index, item)`, no IndexError
    /// branch — `index >= 0` is a debug `ll_assert`) collapses through
    /// `l.ll_setitem_fast` → `ll_fixed_setitem_fast(l, index, item)` →
    /// `l[index] = item` (`lltypesystem/rlist.py`) to the bare
    /// `setarrayitem` on the `Ptr(GcArray)` receiver; the negative-index
    /// (`ll_fixed_setitem`) and `checkidx` (IndexError-raising
    /// `ll_fixed_setitem_*_checked`) helpers fold / window the index first.
    /// The third inputarg converts to the internal `item_repr` (the
    /// gcref-wrapped element repr), so `rtype_setitem` does not `recast`.
    fn rtype_setitem(&self, hop: &HighLevelOp) -> RTypeResult {
        list_rtype_setitem(
            hop,
            self,
            ListLayout::Fixed,
            &self.lltype,
            self.item_repr.lowleveltype(),
            self.item_repr.as_ref(),
        )
    }

    /// RPython `AbstractBaseListRepr.rtype_method_reverse(self, hop)`
    /// (`rlist.py:138-143`):
    ///
    /// ```python
    /// def rtype_method_reverse(self, hop):
    ///     v_lst, = hop.inputargs(self)
    ///     hop.exception_cannot_occur()
    ///     hop.gendirectcall(ll_reverse, v_lst)
    /// ```
    ///
    /// `ll_reverse` (`rlist.py`) is an in-place swap loop over the
    /// `FixedSizeListRepr` receiver (the bare `Ptr(GcArray)`): it reads both
    /// endpoints, writes them crossed, and walks `i` up / `length_1_i` down
    /// toward the middle. The lowered body is the multi-block CFG built by
    /// [`build_ll_reverse_helper_graph`]. `reverse` returns `None` (void).
    fn rtype_method(&self, method_name: &str, hop: &HighLevelOp) -> RTypeResult {
        match method_name {
            // `is_null` is the lltype `_ptr` nullity probe on the list
            // backing pointer — lower it as `ptr_iszero` (opimpl.py
            // `op_ptr_iszero`), matching the `ptr_method_is_null` bound
            // method the annotator seats on pointer-carrying receivers.
            "is_null" => {
                let vlist = hop.inputargs(vec![ConvertedTo::Repr(self)])?;
                Ok(hop.genop("ptr_iszero", vlist, GenopResult::LLType(LowLevelType::Bool)))
            }
            "reverse" => {
                let vlist = hop.inputargs(vec![ConvertedTo::Repr(self)])?;
                hop.exception_cannot_occur()?;
                let item_lltype = self.item_repr.lowleveltype().clone();
                let ptr_lltype = self.lltype.clone();
                let ptr_for_builder = ptr_lltype.clone();
                let item_for_builder = item_lltype.clone();
                let helper = hop.rtyper.lowlevel_helper_function_with_builder(
                    "ll_reverse".to_string(),
                    vec![ptr_lltype],
                    LowLevelType::Void,
                    move |_rtyper, _args, _result| {
                        build_ll_reverse_helper_graph(
                            "ll_reverse",
                            ptr_for_builder.clone(),
                            item_for_builder.clone(),
                        )
                    },
                )?;
                hop.gendirectcall(&helper, vlist)
            }
            _ => Err(TyperError::message(format!(
                "missing FixedSizeListRepr.rtype_method_{method_name}"
            ))),
        }
    }

    /// RPython `AbstractBaseListRepr.rtype_bltn_list(self, hop)`
    /// (`rlist.py:118-122`) — `list(slice)` copies the slice into a fresh
    /// resized list via `ll_copy(RESLIST, l)`. The source is the fixed-size
    /// receiver (bare `Ptr(GcArray)`).
    fn rtype_bltn_list(&self, hop: &HighLevelOp) -> RTypeResult {
        let vlist = hop.inputargs(vec![ConvertedTo::Repr(self)])?;
        hop.exception_is_here()?;
        rtype_bltn_list_via_ll_copy(
            hop,
            ListLayout::Fixed,
            self.lltype.clone(),
            self.item_repr.lowleveltype().clone(),
            vlist,
        )
    }

    /// RPython `AbstractBaseListRepr.rtype_getslice(r_lst, hop)`
    /// (`rlist.py:409-414`) — the fixed-size receiver slices into a fresh
    /// resized list (`hop.r_result`), reading its length via `getarraysize`.
    fn rtype_getslice(&self, hop: &HighLevelOp) -> RTypeResult {
        let v_lst = hop.inputarg(ConvertedTo::Repr(self), 0)?;
        rtype_getslice_via_ll_listslice(
            hop,
            ListLayout::Fixed,
            self.lltype.clone(),
            self.item_repr.lowleveltype().clone(),
            v_lst,
        )
    }

    /// RPython `AbstractBaseListRepr.rtype_setslice(r_lst, hop)` (`rlist.py`).
    /// Annotation (`unaryop.py` `SomeList.setslice` → `listdef.resize()`)
    /// makes every slice-assigned list a `ListRepr`, so this fixed repr
    /// only reaches the inherited body in a malformed case and fails for
    /// lack of `_ll_resize_le` / `_ll_resize_ge`.
    fn rtype_setslice(&self, hop: &HighLevelOp) -> RTypeResult {
        let v_lst = hop.inputarg(ConvertedTo::Repr(self), 0)?;
        rtype_setslice_via_ll_listsetslice(
            hop,
            ListLayout::Fixed,
            self.lltype.clone(),
            self.item_repr.lowleveltype().clone(),
            v_lst,
        )
    }

    /// RPython `BaseListRepr.make_iterator_repr(self, *variant)`
    /// (`lltypesystem/rlist.py`).
    fn make_iterator_repr(
        &self,
        variant: &[String],
        foldable: bool,
    ) -> Result<Arc<dyn Repr>, TyperError> {
        list_make_iterator_repr(
            self.lltype.clone(),
            self.item_repr.clone(),
            self.external_item_repr.clone(),
            true,
            foldable,
            variant,
        )
    }
}

/// RPython `class AbstractListIteratorRepr(IteratorRepr)` (`rlist.py`).
///
/// Concrete list iterator layouts live in the lltypesystem-specific module.
/// The generic iterator lowering methods are still deferred.
#[derive(Debug, Default)]
pub struct AbstractListIteratorRepr;

fn rlist_runtime_deferred(name: &str) -> TyperError {
    TyperError::missing_rtype_operation(format!("rlist.{name} — list helper deferred"))
}

/// RPython `rtype_newlist(hop, v_sizehint=None)` (`rlist.py`) +
/// `newlist(llops, r_list, items_v, v_sizehint=None)` (`rlist.py`):
///
/// ```python
/// def rtype_newlist(hop, v_sizehint=None):
///     nb_args = hop.nb_args
///     r_list = hop.r_result
///     r_listitem = r_list.item_repr
///     items_v = [hop.inputarg(r_listitem, arg=i) for i in range(nb_args)]
///     return newlist(hop.llops, r_list, items_v, v_sizehint)
///
/// def newlist(llops, r_list, items_v, v_sizehint=None):
///     LIST = r_list.lowleveltype.TO
///     cno = inputconst(Signed, len(items_v))
///     v_result = llops.gendirectcall(LIST.ll_newlist, cno)
///     v_func = inputconst(Void, dum_nocheck)
///     for i, v_item in enumerate(items_v):
///         ci = inputconst(Signed, i)
///         llops.gendirectcall(ll_setitem_nonneg, v_func, v_result, ci, v_item)
///     return v_result
/// ```
///
/// Constructs a fresh list via the shared [`build_ll_newlist_helper_graph`],
/// then fills it positionally with `ll_setitem_fast` calls; the `dum_nocheck`
/// index is statically `0..n`, so the negative-index / bound-check wrappers
/// are skipped exactly as upstream's `ll_setitem_nonneg`-fast-path does. Each
/// element is coerced to `r_list.item_repr` (the internal gcref-wrapped
/// element repr) before being stored.
///
/// `LIST.ll_newlist` is a repr-generic typemethod upstream: the resized
/// `ListRepr` binds `ll_newlist` (`Ptr(GcStruct("list", length, items))`) and
/// the never-resized `FixedSizeListRepr` binds `ll_fixed_newlist`
/// (`Ptr(GcArray)`). This dispatches on the concrete `hop.r_result` repr and
/// forwards to [`rtype_newlist_layout`] with the matching [`ListLayout`].
pub fn rtype_newlist(hop: &HighLevelOp) -> RTypeResult {
    let r_result = hop
        .r_result
        .borrow()
        .clone()
        .ok_or_else(|| TyperError::message("rtype_newlist: r_result missing"))?;
    let any_r: &dyn std::any::Any = r_result.as_ref();
    // `hop.r_result` is a `list` display's repr: the resized `ListRepr`
    // (`Ptr(GcStruct("list", length, items))`) for a mutated `list(...)`, or
    // the `FixedSizeListRepr` (`Ptr(GcArray)`) for a never-resized `vec![...]`.
    // The `LIST.ll_newlist` typemethod is repr-generic upstream
    // (`ll_newlist` vs `ll_fixed_newlist`); dispatch on the concrete repr and
    // parameterise the shared body on [`ListLayout`].
    if let Some(r_list) = any_r.downcast_ref::<ListRepr>() {
        return rtype_newlist_layout(
            hop,
            r_list.lltype.clone(),
            r_list.item_repr.lowleveltype().clone(),
            r_list.item_repr.as_ref(),
            ListLayout::Resized,
        );
    }
    if let Some(r_list) = any_r.downcast_ref::<FixedSizeListRepr>() {
        return rtype_newlist_layout(
            hop,
            r_list.lltype.clone(),
            r_list.item_repr.lowleveltype().clone(),
            r_list.item_repr.as_ref(),
            ListLayout::Fixed,
        );
    }
    Err(TyperError::message(
        "rtype_newlist: hop.r_result is not a ListRepr or FixedSizeListRepr",
    ))
}

/// RPython `objectmodel.py`'s `newlist_hint` ExtRegistry specialization and
/// `lltypesystem/rlist.py:ll_newlist_hint`:
///
/// ```python
/// def specialize_call(self, hop):
///     v_hint = hop.inputarg(lltype.Signed, 0)
///     r_list = hop.r_result
///     hop.exception_is_here()
///     return hop.gendirectcall(r_list.LIST.ll_newlist_hint, v_hint)
///
/// def ll_newlist_hint(LIST, lengthhint):
///     ll_assert(lengthhint >= 0, "negative list length")
///     l = malloc(LIST)
///     l.length = 0
///     l.items = malloc(LIST.items.TO, lengthhint)
///     return l
/// ```
///
/// The annotator marks the result resized, so only [`ListRepr`] is valid.
/// Capacity and logical length intentionally differ: the backing array uses
/// `lengthhint`, while the list header starts at zero for subsequent append.
pub fn rtype_newlist_hint(hop: &HighLevelOp) -> RTypeResult {
    if hop.nb_args() != 1 {
        return Err(TyperError::message(format!(
            "rtype_newlist_hint: expected one size hint, got {}",
            hop.nb_args()
        )));
    }
    let r_result = hop
        .r_result
        .borrow()
        .clone()
        .ok_or_else(|| TyperError::message("rtype_newlist_hint: r_result missing"))?;
    let any_r: &dyn std::any::Any = r_result.as_ref();
    let r_list = any_r.downcast_ref::<ListRepr>().ok_or_else(|| {
        TyperError::message("rtype_newlist_hint: hop.r_result is not a resized ListRepr")
    })?;
    let v_hint = hop.inputarg(ConvertedTo::LowLevelType(&LowLevelType::Signed), 0)?;
    hop.exception_is_here()?;
    let ptr_lltype = r_list.lltype.clone();
    let item_lltype = r_list.item_repr.lowleveltype().clone();
    let helper = {
        let ptr = ptr_lltype.clone();
        let item = item_lltype.clone();
        hop.rtyper.lowlevel_helper_function_with_builder(
            "ll_newlist_hint".to_string(),
            vec![LowLevelType::Signed],
            ptr_lltype,
            move |_rtyper, _args, _result| {
                build_ll_newlist_hint_helper_graph("ll_newlist_hint", ptr.clone(), item.clone())
            },
        )?
    };
    hop.gendirectcall(&helper, vec![v_hint])
}

/// `rlist.py` `ll_extend_with_str_slice_startonly` specialized to a
/// CCHARP window: `gendirectcall` a minted helper over
/// `(LIST, CCHARP, Signed)`.
pub fn rtype_extend_with_charp(hop: &HighLevelOp) -> RTypeResult {
    if hop.nb_args() != 3 {
        return Err(TyperError::message(format!(
            "rtype_extend_with_charp: expected (list, cp, count), got {}",
            hop.nb_args()
        )));
    }
    let r_list_arc = hop
        .args_r
        .borrow()
        .first()
        .cloned()
        .flatten()
        .ok_or_else(|| TyperError::message("rtype_extend_with_charp: args_r[0] missing"))?;
    let any_r: &dyn std::any::Any = r_list_arc.as_ref();
    let r_list = any_r.downcast_ref::<ListRepr>().ok_or_else(|| {
        TyperError::message("rtype_extend_with_charp: args_r[0] is not a resized ListRepr")
    })?;
    let LowLevelType::Ptr(ccharp) = (*CCHARP).clone() else {
        return Err(TyperError::message(
            "rtype_extend_with_charp: CCHARP is not a Ptr",
        ));
    };
    let r_cp = PtrRepr::new(*ccharp);
    let vargs = hop.inputargs(vec![
        ConvertedTo::Repr(r_list),
        ConvertedTo::Repr(&r_cp),
        ConvertedTo::LowLevelType(&LowLevelType::Signed),
    ])?;
    hop.exception_is_here()?;
    let ptr_lltype = r_list.lltype.clone();
    let item_lltype = r_list.item_repr.lowleveltype().clone();
    let arraycopy = mint_ll_arraycopy(hop.rtyper.as_ref(), item_lltype.clone())?;
    let resize_ge = {
        let ptr = ptr_lltype.clone();
        let item = item_lltype.clone();
        hop.rtyper.lowlevel_helper_function_with_builder(
            "_ll_list_resize_ge".to_string(),
            vec![ptr_lltype.clone(), LowLevelType::Signed],
            LowLevelType::Void,
            move |rtyper, _args, _result| {
                build_ll_list_resize_ge_helper_graph(
                    rtyper,
                    "_ll_list_resize_ge",
                    ptr.clone(),
                    item.clone(),
                    &arraycopy,
                )
            },
        )?
    };
    let setitem_fast = {
        let ptr = ptr_lltype.clone();
        let item = item_lltype.clone();
        hop.rtyper.lowlevel_helper_function_with_builder(
            "ll_setitem_fast".to_string(),
            vec![
                ptr_lltype.clone(),
                LowLevelType::Signed,
                item_lltype.clone(),
            ],
            LowLevelType::Void,
            move |_rtyper, _args, _result| {
                build_ll_setitem_fast_helper_graph("ll_setitem_fast", ptr.clone(), item.clone())
            },
        )?
    };
    let helper = {
        let ptr = ptr_lltype.clone();
        let item = item_lltype.clone();
        hop.rtyper.lowlevel_helper_function_with_builder(
            "ll_extend_with_charp".to_string(),
            vec![ptr_lltype, (*CCHARP).clone(), LowLevelType::Signed],
            LowLevelType::Void,
            move |rtyper, _args, _result| {
                build_ll_extend_with_charp_helper_graph(
                    rtyper,
                    "ll_extend_with_charp",
                    ptr.clone(),
                    item.clone(),
                    &resize_ge,
                    &setitem_fast,
                )
            },
        )?
    };
    hop.gendirectcall(&helper, vargs)
}

/// Repr-generic body of [`rtype_newlist`], shared by the resized `ListRepr`
/// and the fixed-size `FixedSizeListRepr`. The `LIST.ll_newlist(n)` +
/// positional `ll_setitem_fast` shape is identical; only the receiver layout
/// (and hence the concrete helper graphs) differ.
///
/// The two layouts build DIFFERENT helper graphs (the resized newlist mallocs
/// a `GcStruct` header + items array and stores both fields; the fixed newlist
/// is the bare `malloc_varsize`), so they MUST use distinct helper-fn names —
/// `lowlevel_helper_function_with_builder` memoises on `(name, args, result)`
/// and would otherwise be at risk of serving a cached resized graph for a
/// fixed request. Distinct names (`ll_newlist` / `ll_fixed_newlist`,
/// `ll_setitem_fast` / `ll_fixed_setitem_fast`) also match the upstream
/// `ADTIList` / `ADTIFixedList` adtmeth entries.
fn rtype_newlist_layout(
    hop: &HighLevelOp,
    ptr_lltype: LowLevelType,
    item_lltype: LowLevelType,
    item_repr: &dyn Repr,
    layout: ListLayout,
) -> RTypeResult {
    let n = hop.nb_args();

    // upstream `items_v = [hop.inputarg(r_list.item_repr, i) for i in range(n)]`.
    let converted: Vec<ConvertedTo<'_>> = (0..n).map(|_| ConvertedTo::Repr(item_repr)).collect();
    let items_v = hop.inputargs(converted)?;

    let (newlist_name, setitem_name) = match layout {
        ListLayout::Fixed => ("ll_fixed_newlist", "ll_fixed_setitem_fast"),
        ListLayout::Resized => ("ll_newlist", "ll_setitem_fast"),
        ListLayout::RustVec => ("ll_vec_newlist_hint", "ll_vec_setitem_fast"),
    };

    // upstream `v_result = llops.gendirectcall(LIST.ll_newlist, cno)`.
    let newlist_fn = {
        let ptr = ptr_lltype.clone();
        let item = item_lltype.clone();
        hop.rtyper.lowlevel_helper_function_with_builder(
            newlist_name.to_string(),
            vec![LowLevelType::Signed],
            ptr_lltype.clone(),
            move |_rtyper, _args, _result| {
                build_ll_newlist_helper_graph(newlist_name, layout, ptr.clone(), item.clone())
            },
        )?
    };
    let v_result = hop
        .gendirectcall(&newlist_fn, vec![signed_const(n as i64)])?
        .ok_or_else(|| TyperError::message("rtype_newlist: ll_newlist returned Void"))?;

    // upstream loop — `ll_setitem_nonneg(dum_nocheck, v_result, ci, v_item)`,
    // which bottoms out at `l.ll_setitem_fast(index, item)`. The index is the
    // static enumeration position, so the fast helper is called directly.
    let setitem_fn = {
        let ptr = ptr_lltype.clone();
        let item = item_lltype.clone();
        hop.rtyper.lowlevel_helper_function_with_builder(
            setitem_name.to_string(),
            vec![ptr_lltype, LowLevelType::Signed, item_lltype],
            LowLevelType::Void,
            move |_rtyper, _args, _result| match layout {
                ListLayout::Fixed => build_ll_fixed_setitem_fast_helper_graph(
                    setitem_name,
                    ptr.clone(),
                    item.clone(),
                ),
                ListLayout::Resized => {
                    build_ll_setitem_fast_helper_graph(setitem_name, ptr.clone(), item.clone())
                }
                ListLayout::RustVec => rustvec_does_not_mint_list_setitem_fast(),
            },
        )?
    };
    for (i, v_item) in items_v.into_iter().enumerate() {
        hop.gendirectcall(
            &setitem_fn,
            vec![v_result.clone(), signed_const(i as i64), v_item],
        )?;
    }
    Ok(Some(v_result))
}

/// RPython `rtype_alloc_and_set(hop)` (`rlist.py`):
///
/// ```python
/// def rtype_alloc_and_set(hop):
///     r_list = hop.r_result
///     v_count, v_item = hop.inputargs(Signed, r_list.item_repr)
///     cLIST = hop.inputconst(Void, r_list.LIST)
///     return hop.gendirectcall(ll_alloc_and_set, cLIST, v_count, v_item)
/// ```
///
/// Mirrors [`rtype_newlist`]: dispatch on the concrete `hop.r_result` repr
/// (`ListRepr` → resized, `FixedSizeListRepr` → fixed) and forward to the
/// repr-generic [`rtype_alloc_and_set_layout`]. The upstream `cLIST` Void arg
/// selects `LIST.ll_newlist`; pyre folds it into the helper IDENTITY (a
/// distinct helper name per layout selects the newlist body), so it is not
/// passed at runtime.
pub fn rtype_alloc_and_set(hop: &HighLevelOp) -> RTypeResult {
    let r_result = hop
        .r_result
        .borrow()
        .clone()
        .ok_or_else(|| TyperError::message("rtype_alloc_and_set: r_result missing"))?;
    let any_r: &dyn std::any::Any = r_result.as_ref();
    if let Some(r_list) = any_r.downcast_ref::<ListRepr>() {
        return rtype_alloc_and_set_layout(
            hop,
            r_list.lltype.clone(),
            r_list.item_repr.lowleveltype().clone(),
            r_list.item_repr.as_ref(),
            ListLayout::Resized,
        );
    }
    if let Some(r_list) = any_r.downcast_ref::<FixedSizeListRepr>() {
        return rtype_alloc_and_set_layout(
            hop,
            r_list.lltype.clone(),
            r_list.item_repr.lowleveltype().clone(),
            r_list.item_repr.as_ref(),
            ListLayout::Fixed,
        );
    }
    Err(TyperError::message(
        "rtype_alloc_and_set: hop.r_result is not a ListRepr or FixedSizeListRepr",
    ))
}

/// Repr-generic body of [`rtype_alloc_and_set`]. `hop.inputargs(Signed,
/// r_list.item_repr)` yields `(v_count, v_item)`; then `ll_alloc_and_set` is
/// minted (with its full `{jit, nojit} → {clear, nonnull, arrayclear,
/// arrayfill}` sub-helper closure) and `direct_call`ed with `[v_count,
/// v_item]`.
///
/// Distinct helper names per layout (`ll_alloc_and_set` /
/// `ll_fixed_alloc_and_set`) keep the `(name, args, result)` helper cache from
/// serving a resized graph for a fixed request — the same discipline
/// [`rtype_newlist_layout`] documents.
fn rtype_alloc_and_set_layout(
    hop: &HighLevelOp,
    ptr_lltype: LowLevelType,
    item_lltype: LowLevelType,
    item_repr: &dyn Repr,
    layout: ListLayout,
) -> RTypeResult {
    // upstream `v_count, v_item = hop.inputargs(Signed, r_list.item_repr)`.
    let inputs = hop.inputargs(vec![
        ConvertedTo::LowLevelType(&LowLevelType::Signed),
        ConvertedTo::Repr(item_repr),
    ])?;
    let mut inputs = inputs.into_iter();
    let v_count = inputs
        .next()
        .ok_or_else(|| TyperError::message("rtype_alloc_and_set: missing count arg"))?;
    let v_item = inputs
        .next()
        .ok_or_else(|| TyperError::message("rtype_alloc_and_set: missing item arg"))?;

    let helper_name = alloc_and_set_helper_name(layout);
    let helper = {
        let ptr = ptr_lltype.clone();
        let item = item_lltype.clone();
        hop.rtyper.lowlevel_helper_function_with_builder(
            helper_name.to_string(),
            vec![LowLevelType::Signed, item_lltype.clone()],
            ptr_lltype.clone(),
            move |rtyper, _args, _result| {
                build_alloc_and_set_family(rtyper, layout, ptr.clone(), item.clone())
            },
        )?
    };
    hop.gendirectcall(&helper, vec![v_count, v_item])
}

/// Per-layout name for the dispatch helper (`ll_alloc_and_set`). The `(name,
/// args, result)` helper cache would otherwise serve a resized graph for a
/// fixed request, so the fixed layout gets its own identity.
fn alloc_and_set_helper_name(layout: ListLayout) -> &'static str {
    match layout {
        ListLayout::Fixed => "ll_fixed_alloc_and_set",
        ListLayout::Resized => "ll_alloc_and_set",
        ListLayout::RustVec => "ll_vec_alloc_and_set",
    }
}

/// Mint the `ll_alloc_and_set` family in dependency order and build the
/// top-level dispatch graph ([`build_ll_alloc_and_set_helper_graph`]).
///
/// The chain (`rlist.py` `ll_alloc_and_set`) is
/// `ll_alloc_and_set → {_ll_alloc_and_set_jit, _ll_alloc_and_set_nojit}`,
/// with the jit arm reaching `_ll_alloc_and_clear` or the
/// `look_inside_iff` wrapper around `_ll_alloc_and_set_nonnull`
/// (`rlib/jit.py` `look_inside_iff`). Both leaf arms reach
/// `LIST.ll_newlist` plus the T1 rgc helpers `rgc.ll_arrayclear` /
/// `rgc.ll_arrayfill`. Each sub-helper is minted through
/// [`RPythonTyper::lowlevel_helper_function_with_builder`], converted to a
/// callee `Constant` by [`functionptr_const`], and threaded into the parent
/// builder — the exact orchestration shape of `rtype_builder_new`.
///
/// The public nonnull graph stays the original four-block loop. The
/// wrapper, its `dont_look_inside` trampoline, and the `isconstant`
/// fallback are separate graphs; the jit arm calls the wrapper.
fn build_alloc_and_set_family(
    rtyper: &RPythonTyper,
    layout: ListLayout,
    ptr_lltype: LowLevelType,
    item_lltype: LowLevelType,
) -> Result<PyGraph, TyperError> {
    let items_ptr = items_array_ptr_lltype(&item_lltype);
    let (newlist_name, clear_name, nonnull_name, jit_name, nojit_name) =
        alloc_and_set_sub_names(layout);

    // LIST.ll_newlist(count) — shared by every leaf arm.
    let newlist = {
        let ptr = ptr_lltype.clone();
        let item = item_lltype.clone();
        rtyper.lowlevel_helper_function_with_builder(
            newlist_name.to_string(),
            vec![LowLevelType::Signed],
            ptr_lltype.clone(),
            move |_r, _a, _res| {
                build_ll_newlist_helper_graph(newlist_name, layout, ptr.clone(), item.clone())
            },
        )?
    };

    // rgc.ll_arrayclear(items) / rgc.ll_arrayfill(items, item) — the T1
    // helpers.  Both take the ELEMENT lltype and build `Ptr(GcArray(ITEM))`
    // internally, so their `p` param IS the items-array ptr.
    let arrayclear = {
        let item = item_lltype.clone();
        rtyper.lowlevel_helper_function_with_builder(
            "ll_arrayclear".to_string(),
            vec![items_ptr.clone()],
            LowLevelType::Void,
            move |_r, _a, _res| {
                crate::translator::rtyper::lltypesystem::rbuilder::build_ll_arrayclear_helper_graph(
                    "ll_arrayclear",
                    item.clone(),
                )
            },
        )?
    };
    let arrayfill = {
        let item = item_lltype.clone();
        rtyper.lowlevel_helper_function_with_builder(
            "ll_arrayfill".to_string(),
            vec![items_ptr.clone(), item_lltype.clone()],
            LowLevelType::Void,
            move |_r, _a, _res| {
                crate::translator::rtyper::lltypesystem::rbuilder::build_ll_arrayfill_helper_graph(
                    "ll_arrayfill",
                    item.clone(),
                )
            },
        )?
    };

    // ll_setitem_fast(l, i, item) — the resized/fixed store used by the
    // nonnull loop.  It takes the LIST ptr directly (does the items getfield
    // internally for the resized layout).
    let setitem = {
        let ptr = ptr_lltype.clone();
        let item = item_lltype.clone();
        let setitem_name = layout.setitem_fast_name();
        rtyper.lowlevel_helper_function_with_builder(
            setitem_name.to_string(),
            vec![
                ptr_lltype.clone(),
                LowLevelType::Signed,
                item_lltype.clone(),
            ],
            LowLevelType::Void,
            move |_r, _a, _res| match layout {
                ListLayout::Fixed => build_ll_fixed_setitem_fast_helper_graph(
                    setitem_name,
                    ptr.clone(),
                    item.clone(),
                ),
                ListLayout::Resized => {
                    build_ll_setitem_fast_helper_graph(setitem_name, ptr.clone(), item.clone())
                }
                ListLayout::RustVec => rustvec_does_not_mint_list_setitem_fast(),
            },
        )?
    };

    // @jit.oopspec("newlist_clear(count)") _ll_alloc_and_clear(LIST, count)
    // (rlist.py:522-528).  The oopspec is attached in lib.rs by CallPath —
    // the codewriter derives the path from this graph's NAME.
    let clear = {
        let ptr = ptr_lltype.clone();
        let newlist_fn = functionptr_const(rtyper, &newlist)?;
        let arrayclear_fn = functionptr_const(rtyper, &arrayclear)?;
        let item = item_lltype.clone();
        rtyper.lowlevel_helper_function_with_builder(
            clear_name.to_string(),
            vec![LowLevelType::Signed],
            ptr_lltype.clone(),
            move |_r, _a, _res| {
                build_ll_alloc_and_clear_helper_graph(
                    clear_name,
                    layout,
                    ptr.clone(),
                    item.clone(),
                    newlist_fn.clone(),
                    arrayclear_fn.clone(),
                )
            },
        )?
    };

    // _ll_alloc_and_set_nonnull(LIST, count, item) (rlist.py). The
    // graph under this name is the original loop. `look_inside_iff`
    // wraps it below; the jit arm calls the wrapper.
    let nonnull = {
        let ptr = ptr_lltype.clone();
        let newlist_fn = functionptr_const(rtyper, &newlist)?;
        let setitem_fn = functionptr_const(rtyper, &setitem)?;
        let item = item_lltype.clone();
        rtyper.lowlevel_helper_function_with_builder(
            nonnull_name.to_string(),
            vec![LowLevelType::Signed, item_lltype.clone()],
            ptr_lltype.clone(),
            move |_r, _a, _res| {
                build_ll_alloc_and_set_nonnull_helper_graph(
                    nonnull_name,
                    ptr.clone(),
                    item.clone(),
                    newlist_fn.clone(),
                    setitem_fn.clone(),
                )
            },
        )?
    };

    // `rlib/jit.py isconstant`. Both layouts share one graph: the
    // `(name, args, result)` cache hits on the second layout. The
    // helper body calls the marked `majit_rlib::jit::isconstant`
    // intrinsic so the codewriter rewrites the call to `int_isconstant`.
    let isconstant = rtyper.lowlevel_helper_function_with_builder(
        "_ll_alloc_and_set_isconstant".to_string(),
        vec![LowLevelType::Signed],
        LowLevelType::Bool,
        |rtyper, _a, _res| {
            build_ll_alloc_and_set_isconstant_helper_graph(rtyper, "_ll_alloc_and_set_isconstant")
        },
    )?;

    // `@dont_look_inside` trampoline: one call of the original loop.
    let trampoline_name = format!("{nonnull_name}_trampoline");
    let trampoline = {
        let ptr = ptr_lltype.clone();
        let item = item_lltype.clone();
        let orig_fn = functionptr_const(rtyper, &nonnull)?;
        let name = trampoline_name.clone();
        rtyper.lowlevel_helper_function_with_builder(
            trampoline_name,
            vec![LowLevelType::Signed, item_lltype.clone()],
            ptr_lltype.clone(),
            move |_r, _a, _res| {
                build_ll_alloc_and_set_trampoline_helper_graph(
                    &name,
                    ptr.clone(),
                    item.clone(),
                    orig_fn.clone(),
                )
            },
        )?
    };

    // `look_inside_iff` wrapper. The jit arm's nonnull callee is this
    // graph, not the loop (`rlib/jit.py` `look_inside_iff`).
    let wrapper_name = format!("{nonnull_name}_look_inside_iff");
    let wrapper = {
        let ptr = ptr_lltype.clone();
        let item = item_lltype.clone();
        let orig_fn = functionptr_const(rtyper, &nonnull)?;
        let trampoline_fn = functionptr_const(rtyper, &trampoline)?;
        let isconstant_fn = functionptr_const(rtyper, &isconstant)?;
        let name = wrapper_name.clone();
        rtyper.lowlevel_helper_function_with_builder(
            wrapper_name,
            vec![LowLevelType::Signed, item_lltype.clone()],
            ptr_lltype.clone(),
            move |_r, _a, _res| {
                build_ll_alloc_and_set_look_inside_iff_helper_graph(
                    &name,
                    ptr.clone(),
                    item.clone(),
                    orig_fn.clone(),
                    trampoline_fn.clone(),
                    isconstant_fn.clone(),
                )
            },
        )?
    };

    // _ll_alloc_and_set_jit(LIST, count, item) (rlist.py).
    let jit = {
        let ptr = ptr_lltype.clone();
        let clear_fn = functionptr_const(rtyper, &clear)?;
        let nonnull_fn = functionptr_const(rtyper, &wrapper)?;
        let item = item_lltype.clone();
        rtyper.lowlevel_helper_function_with_builder(
            jit_name.to_string(),
            vec![LowLevelType::Signed, item_lltype.clone()],
            ptr_lltype.clone(),
            move |_r, _a, _res| {
                build_ll_alloc_and_set_jit_helper_graph(
                    jit_name,
                    ptr.clone(),
                    item.clone(),
                    clear_fn.clone(),
                    nonnull_fn.clone(),
                )
            },
        )?
    };

    // _ll_alloc_and_set_nojit(LIST, count, item) (rlist.py).
    let nojit = {
        let ptr = ptr_lltype.clone();
        let newlist_fn = functionptr_const(rtyper, &newlist)?;
        let arrayclear_fn = functionptr_const(rtyper, &arrayclear)?;
        let arrayfill_fn = functionptr_const(rtyper, &arrayfill)?;
        let item = item_lltype.clone();
        rtyper.lowlevel_helper_function_with_builder(
            nojit_name.to_string(),
            vec![LowLevelType::Signed, item_lltype.clone()],
            ptr_lltype.clone(),
            move |_r, _a, _res| {
                build_ll_alloc_and_set_nojit_helper_graph(
                    nojit_name,
                    layout,
                    ptr.clone(),
                    item.clone(),
                    newlist_fn.clone(),
                    arrayclear_fn.clone(),
                    arrayfill_fn.clone(),
                )
            },
        )?
    };

    let jit_fn = functionptr_const(rtyper, &jit)?;
    let nojit_fn = functionptr_const(rtyper, &nojit)?;
    build_ll_alloc_and_set_helper_graph(
        alloc_and_set_helper_name(layout),
        ptr_lltype,
        item_lltype,
        jit_fn,
        nojit_fn,
    )
}

/// Per-layout names for the five sub-helpers minted alongside the dispatch
/// helper. The `newlist` name matches [`rtype_newlist_layout`]'s so the shared
/// `ll_newlist` graph is reused; the alloc-family sub-helpers get the upstream
/// spellings (Fixed prefixes its own so the helper cache stays disjoint).
///
/// Returns `(newlist, clear, nonnull, jit, nojit)`.
fn alloc_and_set_sub_names(
    layout: ListLayout,
) -> (
    &'static str,
    &'static str,
    &'static str,
    &'static str,
    &'static str,
) {
    match layout {
        ListLayout::Fixed => (
            "ll_fixed_newlist",
            "_ll_fixed_alloc_and_clear",
            "_ll_fixed_alloc_and_set_nonnull",
            "_ll_fixed_alloc_and_set_jit",
            "_ll_fixed_alloc_and_set_nojit",
        ),
        ListLayout::Resized => (
            "ll_newlist",
            "_ll_alloc_and_clear",
            "_ll_alloc_and_set_nonnull",
            "_ll_alloc_and_set_jit",
            "_ll_alloc_and_set_nojit",
        ),
        ListLayout::RustVec => (
            "ll_vec_newlist_hint",
            "_ll_vec_alloc_and_clear",
            "_ll_vec_alloc_and_set_nonnull",
            "_ll_vec_alloc_and_set_jit",
            "_ll_vec_alloc_and_set_nojit",
        ),
    }
}

pub fn _null_of_type() -> Result<(), TyperError> {
    Err(rlist_runtime_deferred("_null_of_type"))
}

pub fn ll_null_item() -> Result<(), TyperError> {
    Err(rlist_runtime_deferred("ll_null_item"))
}

#[allow(non_snake_case)]
pub fn listItemType() -> Result<(), TyperError> {
    Err(rlist_runtime_deferred("listItemType"))
}

pub fn ll_arraycopy() -> Result<(), TyperError> {
    Err(rlist_runtime_deferred("ll_arraycopy"))
}

pub fn ll_arraymove() -> Result<(), TyperError> {
    Err(rlist_runtime_deferred("ll_arraymove"))
}

pub fn ll_copy() -> Result<(), TyperError> {
    Err(rlist_runtime_deferred("ll_copy"))
}

pub fn ll_list_is_true() -> Result<(), TyperError> {
    Err(rlist_runtime_deferred("ll_list_is_true"))
}

pub fn ll_list_is_true_foldable() -> Result<(), TyperError> {
    Err(rlist_runtime_deferred("ll_list_is_true_foldable"))
}

pub fn ll_append() -> Result<(), TyperError> {
    Err(rlist_runtime_deferred("ll_append"))
}

pub fn ll_prepend() -> Result<(), TyperError> {
    Err(rlist_runtime_deferred("ll_prepend"))
}

pub fn ll_concat() -> Result<(), TyperError> {
    Err(rlist_runtime_deferred("ll_concat"))
}

pub fn ll_insert_nonneg() -> Result<(), TyperError> {
    Err(rlist_runtime_deferred("ll_insert_nonneg"))
}

pub fn ll_pop_nonneg() -> Result<(), TyperError> {
    Err(rlist_runtime_deferred("ll_pop_nonneg"))
}

pub fn ll_pop_default() -> Result<(), TyperError> {
    Err(rlist_runtime_deferred("ll_pop_default"))
}

pub fn ll_pop_zero() -> Result<(), TyperError> {
    Err(rlist_runtime_deferred("ll_pop_zero"))
}

pub fn ll_pop() -> Result<(), TyperError> {
    Err(rlist_runtime_deferred("ll_pop"))
}

pub fn ll_delitem_nonneg() -> Result<(), TyperError> {
    Err(rlist_runtime_deferred("ll_delitem_nonneg"))
}

pub fn ll_delitem() -> Result<(), TyperError> {
    Err(rlist_runtime_deferred("ll_delitem"))
}

pub fn ll_extend() -> Result<(), TyperError> {
    Err(rlist_runtime_deferred("ll_extend"))
}

pub fn ll_extend_with_str() -> Result<(), TyperError> {
    Err(rlist_runtime_deferred("ll_extend_with_str"))
}

pub fn ll_extend_with_str_slice_startonly() -> Result<(), TyperError> {
    Err(rlist_runtime_deferred("ll_extend_with_str_slice_startonly"))
}

pub fn ll_extend_with_str_slice_startstop() -> Result<(), TyperError> {
    Err(rlist_runtime_deferred("ll_extend_with_str_slice_startstop"))
}

pub fn ll_extend_with_str_slice_minusone() -> Result<(), TyperError> {
    Err(rlist_runtime_deferred("ll_extend_with_str_slice_minusone"))
}

pub fn ll_extend_with_char_count() -> Result<(), TyperError> {
    Err(rlist_runtime_deferred("ll_extend_with_char_count"))
}

pub fn ll_listdelslice_startonly() -> Result<(), TyperError> {
    Err(rlist_runtime_deferred("ll_listdelslice_startonly"))
}

pub fn ll_listdelslice_startstop() -> Result<(), TyperError> {
    Err(rlist_runtime_deferred("ll_listdelslice_startstop"))
}

pub fn ll_listsetslice() -> Result<(), TyperError> {
    Err(rlist_runtime_deferred("ll_listsetslice"))
}

pub fn listeq_unroll_case() -> Result<(), TyperError> {
    Err(rlist_runtime_deferred("listeq_unroll_case"))
}

pub fn ll_listeq() -> Result<(), TyperError> {
    Err(rlist_runtime_deferred("ll_listeq"))
}

pub fn ll_listcontains() -> Result<(), TyperError> {
    Err(rlist_runtime_deferred("ll_listcontains"))
}

pub fn ll_listindex() -> Result<(), TyperError> {
    Err(rlist_runtime_deferred("ll_listindex"))
}

pub fn ll_listremove() -> Result<(), TyperError> {
    Err(rlist_runtime_deferred("ll_listremove"))
}

pub fn ll_inplace_mul() -> Result<(), TyperError> {
    Err(rlist_runtime_deferred("ll_inplace_mul"))
}

pub fn ll_mul() -> Result<(), TyperError> {
    Err(rlist_runtime_deferred("ll_mul"))
}

pub fn ll_mul_loop() -> Result<(), TyperError> {
    Err(rlist_runtime_deferred("ll_mul_loop"))
}

/// Synthesise `LLHelpers`-style `ll_fixed_length`
/// (`lltypesystem/rlist.py`):
///
/// ```python
/// def ll_fixed_length(l):
///     return len(l)
/// ```
///
/// Single-block graph: `getarraysize(l) -> Signed`. Unlike
/// `ll_strlen` (which `getsubstruct`s the nested `chars` array first),
/// the `FixedSizeListRepr` receiver IS the `Ptr(GcArray)`, so the
/// length is one op.
pub(crate) fn build_ll_fixed_length_helper_graph(
    name: &str,
    ptr_lltype: LowLevelType,
) -> Result<PyGraph, TyperError> {
    let arg = variable_with_lltype("l", ptr_lltype);
    let startblock = Block::shared(vec![Hlvalue::Variable(arg.clone())]);
    let return_var = variable_with_lltype("result", LowLevelType::Signed);
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(return_var),
    );

    let v_len = variable_with_lltype("length", LowLevelType::Signed);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "getarraysize",
        vec![Hlvalue::Variable(arg)],
        Hlvalue::Variable(v_len.clone()),
    ));
    startblock.closeblock(vec![
        Link::new(
            vec![Hlvalue::Variable(v_len)],
            Some(graph.returnblock.clone()),
            None,
        )
        .into_ref(),
    ]);

    let mut func = GraphFunc::new(
        name.to_string(),
        Constant::new(ConstValue::Dict(Default::default())),
    );
    // `ll_fixed_length.oopspec = 'list.len(l)'` (`lltypesystem/rlist.py`).
    func.oopspec = Some("list.len(l)".to_string());
    graph.func = Some(func.clone());
    Ok(helper_pygraph_from_graph(
        graph,
        vec!["l".to_string()],
        func,
    ))
}

/// `ll_fixed_items(l)` (`lltypesystem/rlist.py`): the fixed list IS the
/// item array, so the helper returns `l`.
pub(crate) fn build_ll_fixed_items_helper_graph(
    name: &str,
    ptr_lltype: LowLevelType,
) -> Result<PyGraph, TyperError> {
    let arg = variable_with_lltype("l", ptr_lltype.clone());
    let startblock = Block::shared(vec![Hlvalue::Variable(arg.clone())]);
    let return_var = variable_with_lltype("result", ptr_lltype);
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(return_var),
    );
    startblock.closeblock(vec![
        Link::new(
            vec![Hlvalue::Variable(arg)],
            Some(graph.returnblock.clone()),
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
        vec!["l".to_string()],
        func,
    ))
}

/// RPython `class ListRepr(AbstractListRepr, BaseListRepr)`
/// (`lltypesystem/rlist.py`):
///
/// ```python
/// def _setup_repr(self):
///     if 'item_repr' not in self.__dict__:
///         self.external_item_repr, self.item_repr = externalvsinternal(
///             self.rtyper, self._item_repr_computer(), gcref=True)
///     if isinstance(self.LIST, GcForwardReference):
///         ITEM = self.item_repr.lowleveltype
///         ITEMARRAY = self.get_itemarray_lowleveltype()
///         self.LIST.become(GcStruct("list", ("length", Signed),
///                                           ("items", Ptr(ITEMARRAY)),
///                                   adtmeths = ADTIList({...}),
///                                   hints = {'list': True}))
/// ```
///
/// Unlike [`FixedSizeListRepr`] (whose `LIST` is the bare
/// `GcArray(ITEM)`), the resized list wraps the array in a `length` +
/// `items` header struct so `append`/resize can grow `items` while the
/// `length` counter tracks the live element count. The low-level type
/// is therefore `Ptr(GcStruct("list", length, items))`.
///
/// This slice lands the data shape and `rtype_len`; the `ADTIList`
/// adtmeth table and the `append`/`getitem`/`setitem`/resize ops are
/// follow-on slices.
#[derive(Debug)]
pub struct ListRepr {
    state: ReprState,
    lltype: LowLevelType,
    /// `self.item_repr` (`rlist.py:111`) — the internal (gcref-wrapped)
    /// element repr.
    item_repr: Arc<dyn Repr>,
    /// `self.external_item_repr` (`lltypesystem/rlist.py:110`) — the
    /// external element repr `recast` ([`list_recast`]) converts a getitem
    /// result back to. `externalvsinternal(..., gcref=True)` wraps every
    /// gc `Ptr` item as `GCRefRepr`, so a classed instance and a
    /// classdef-less instance both store `GCREF` internally.
    external_item_repr: Arc<dyn Repr>,
    /// `self.list_cache = {}` (`BaseListRepr.__init__`). Identity cache of
    /// prebuilt list constants (`AbstractBaseListRepr.convert_const`). The
    /// `usize` key is `Arc::as_ptr` of the host `ConstValue::List` items;
    /// the stored `Arc` keeps that address live while the entry exists.
    list_cache: RefCell<IndexMap<usize, (Arc<Vec<ConstValue>>, _ptr)>>,
}

impl ListRepr {
    pub fn new(rtyper: &Rc<RPythonTyper>, item_repr: Arc<dyn Repr>) -> Result<Self, TyperError> {
        // `ListRepr._setup_repr` (`lltypesystem/rlist.py`) passes `gcref=True`.
        let (external_item_repr, internal) =
            crate::translator::rtyper::rclass::externalvsinternal(rtyper, item_repr, true)?;
        Ok(Self::from_item_reprs(external_item_repr, internal))
    }

    /// `ListRepr._setup_repr` after identity `externalvsinternal`
    /// (`rclass.py`): primitive items such as Signed skip gcref wrapping,
    /// so rlib helper-graph builders that hold `&RPythonTyper` (no
    /// `self_rc`) can still mint the resized list layout.
    pub(crate) fn from_primitive_item_repr(item_repr: Arc<dyn Repr>) -> Self {
        Self::from_item_reprs(item_repr.clone(), item_repr)
    }

    fn from_item_reprs(external_item_repr: Arc<dyn Repr>, internal: Arc<dyn Repr>) -> Self {
        let item_lltype = internal.lowleveltype().clone();
        // upstream `get_itemarray_lowleveltype()` — `GcArray(ITEM)` (the
        // `ADTIFixedList` adtmeths it carries are unused until the array
        // ops land, so the bare array suffices for this slice).
        let itemarray = Array::gc(item_lltype);
        let items_ptr = LowLevelType::Ptr(Box::new(Ptr {
            TO: PtrTarget::Array(itemarray),
        }));
        // upstream `GcStruct("list", ("length", Signed), ("items",
        // Ptr(ITEMARRAY)), hints={'list': True})`.
        let list_struct = Struct::gc_with_hints(
            "list",
            vec![
                ("length".to_string(), LowLevelType::Signed),
                ("items".to_string(), items_ptr),
            ],
            vec![("list".to_string(), ConstValue::Bool(true))],
        );
        let lltype = LowLevelType::Ptr(Box::new(Ptr {
            TO: PtrTarget::Struct(list_struct),
        }));
        ListRepr {
            state: ReprState::new(),
            lltype,
            item_repr: internal,
            external_item_repr,
            list_cache: RefCell::new(IndexMap::new()),
        }
    }

    pub(crate) fn item_lowleveltype(&self) -> LowLevelType {
        self.item_repr.lowleveltype().clone()
    }

    /// RPython `ListRepr.prepare_const` (`lltypesystem/rlist.py`):
    /// `malloc(self.LIST, immortal=True)`, then `result.length = n` and
    /// `result.items = malloc(self.LIST.items.TO, n)`.
    fn prepare_const(&self, n: usize) -> Result<_ptr, TyperError> {
        let LowLevelType::Ptr(ptr) = &self.lltype else {
            return Err(TyperError::message(format!(
                "ListRepr.prepare_const: lowleveltype is not Ptr, got {:?}",
                self.lltype
            )));
        };
        let list_t = LowLevelType::from(ptr.TO.clone());
        let mut result =
            malloc(list_t, None, MallocFlavor::Gc, true).map_err(TyperError::message)?;
        result
            .setattr("length", LowLevelValue::Signed(n as i64))
            .map_err(TyperError::message)?;
        let items_field = match &ptr.TO {
            PtrTarget::Struct(st) => st.getattr_field_type("items"),
            other => {
                return Err(TyperError::message(format!(
                    "ListRepr.prepare_const: LIST must be a Struct, got {other:?}"
                )));
            }
        };
        let Some(LowLevelType::Ptr(items_ptr_t)) = items_field else {
            return Err(TyperError::message(format!(
                "ListRepr.prepare_const: items field is not a Ptr, got {items_field:?}"
            )));
        };
        let items_t = LowLevelType::from(items_ptr_t.TO.clone());
        let items =
            malloc(items_t, Some(n), MallocFlavor::Gc, false).map_err(TyperError::message)?;
        result
            .setattr("items", LowLevelValue::Ptr(Box::new(items)))
            .map_err(TyperError::message)?;
        Ok(result)
    }
}

impl Repr for ListRepr {
    fn lowleveltype(&self) -> &LowLevelType {
        &self.lltype
    }

    fn state(&self) -> &ReprState {
        &self.state
    }

    fn class_name(&self) -> &'static str {
        "ListRepr"
    }

    fn repr_class_id(&self) -> super::pairtype::ReprClassId {
        super::pairtype::ReprClassId::ListRepr
    }

    /// RPython `AbstractBaseListRepr.convert_const` (`rlist.py`).
    fn convert_const(&self, value: &ConstValue) -> Result<Constant, TyperError> {
        convert_prebuilt_list_const(
            self,
            &self.list_cache,
            &self.item_repr,
            |n| self.prepare_const(n),
            value,
        )
    }

    /// RPython `AbstractBaseListRepr.rtype_len(self, hop)`
    /// (`rlist.py`): the resized list takes the `ll_len`
    /// (non-foldable) branch, which reads the struct `length` field —
    /// `ll_length(l)` = `l.length` (`lltypesystem/rlist.py` ADTIList).
    fn rtype_len(&self, hop: &HighLevelOp) -> RTypeResult {
        let vlist = hop.inputargs(vec![ConvertedTo::Repr(self)])?;
        let ptr_lltype = self.lltype.clone();
        let ptr_for_builder = ptr_lltype.clone();
        let helper = hop.rtyper.lowlevel_helper_function_with_builder(
            "ll_length".to_string(),
            vec![ptr_lltype],
            LowLevelType::Signed,
            move |_rtyper, _args, _result| {
                build_ll_length_helper_graph("ll_length", ptr_for_builder.clone())
            },
        )?;
        hop.gendirectcall(&helper, vlist)
    }

    /// RPython `pair(AbstractBaseListRepr, IntegerRepr).rtype_getitem`
    /// (`rlist.py:247-267`) for the resized list. Shares the dispatch with
    /// [`FixedSizeListRepr::rtype_getitem`] (nonneg + `dum_nocheck` fast
    /// path, `ll_getitem_nonneg` → `l.ll_getitem_fast(index)`), but the
    /// resized receiver is the `Ptr(GcStruct("list", length, items))`
    /// header, so `ll_getitem_fast` (`lltypesystem/rlist.py`) reads
    /// the `items` array out of the struct first
    /// (`l.ll_items()[index]` = `getfield(l, "items")` then
    /// `getarrayitem`). The negative-index (`ll_getitem`) and `checkidx`
    /// (IndexError-raising `ll_getitem_*_checked`) helpers fold / window the
    /// index before dispatching to that fast helper — all selected by the
    /// shared [`list_rtype_getitem`].
    ///
    /// The upstream result `recast` (`rlist.py`) is applied via
    /// [`list_recast`] — identical to `FixedSizeListRepr`: an identity
    /// short-circuit for the primitive items a live subject builds, a
    /// `cast_pointer` downcast for a gc-instance element list.
    fn rtype_getitem(&self, hop: &HighLevelOp) -> RTypeResult {
        let v_res = list_rtype_getitem(
            hop,
            self,
            ListLayout::Resized,
            &self.lltype,
            self.item_repr.lowleveltype(),
        )?;
        list_recast(hop, &self.item_repr, &self.external_item_repr, v_res).map(Some)
    }

    /// RPython `pair(AbstractBaseListRepr, IntegerRepr).rtype_setitem`
    /// (`rlist.py:272-284`) for the resized list. Shares the dispatch with
    /// [`FixedSizeListRepr::rtype_setitem`] (nonneg + `dum_nocheck`,
    /// `ll_setitem_nonneg` → `l.ll_setitem_fast(index, item)`), but the
    /// resized receiver reads the `items` array out of the
    /// `Ptr(GcStruct("list", length, items))` header first
    /// (`lltypesystem/rlist.py` `l.ll_items()[index] = item` =
    /// `getfield(l, "items")` then `setarrayitem`). The negative-index
    /// (`ll_setitem`) and `checkidx` (IndexError-raising
    /// `ll_setitem_*_checked`) helpers fold / window the index before
    /// dispatching to that fast helper — all selected by the shared
    /// [`list_rtype_setitem`].
    fn rtype_setitem(&self, hop: &HighLevelOp) -> RTypeResult {
        list_rtype_setitem(
            hop,
            self,
            ListLayout::Resized,
            &self.lltype,
            self.item_repr.lowleveltype(),
            self.item_repr.as_ref(),
        )
    }

    /// RPython `AbstractBaseListRepr.rtype_method_reverse(self, hop)`
    /// (`rlist.py:138-143`) — defined on the common base, so it applies to
    /// the resized [`ListRepr`] as well as [`FixedSizeListRepr`]. The body
    /// shape is identical (`inputargs(self)`, `exception_cannot_occur()`,
    /// `direct_call(ll_reverse, v_lst)`); only the lowered `ll_reverse`
    /// differs — the resized receiver reads `length`/`items` out of the
    /// `Ptr(GcStruct("list", length, items))` header
    /// ([`build_ll_reverse_resized_helper_graph`]) rather than `getarraysize`
    /// / bare `getarrayitem` on a `Ptr(GcArray)`.
    fn rtype_method(&self, method_name: &str, hop: &HighLevelOp) -> RTypeResult {
        match method_name {
            // `is_null` is the lltype `_ptr` nullity probe on the list
            // header pointer — lower it as `ptr_iszero` (opimpl.py
            // `op_ptr_iszero`), matching the `ptr_method_is_null` bound
            // method the annotator seats on pointer-carrying receivers.
            "is_null" => {
                let vlist = hop.inputargs(vec![ConvertedTo::Repr(self)])?;
                Ok(hop.genop("ptr_iszero", vlist, GenopResult::LLType(LowLevelType::Bool)))
            }
            "reverse" => {
                let vlist = hop.inputargs(vec![ConvertedTo::Repr(self)])?;
                hop.exception_cannot_occur()?;
                let item_lltype = self.item_repr.lowleveltype().clone();
                let ptr_lltype = self.lltype.clone();
                let ptr_for_builder = ptr_lltype.clone();
                let item_for_builder = item_lltype.clone();
                let helper = hop.rtyper.lowlevel_helper_function_with_builder(
                    "ll_reverse".to_string(),
                    vec![ptr_lltype],
                    LowLevelType::Void,
                    move |_rtyper, _args, _result| {
                        build_ll_reverse_resized_helper_graph(
                            "ll_reverse",
                            ptr_for_builder.clone(),
                            item_for_builder.clone(),
                        )
                    },
                )?;
                hop.gendirectcall(&helper, vlist)
            }
            // RPython `AbstractListRepr.rtype_method_append(self, hop)`
            // (`rlist.py:185`): `v_lst, v_value = hop.inputargs(self,
            // self.item_repr); hop.exception_cannot_occur();
            // hop.gendirectcall(ll_append, v_lst, v_value)`. Resized-only:
            // `ll_append` grows the `items` array via `_ll_list_resize_ge`.
            "append" => {
                let vargs = hop.inputargs(vec![
                    ConvertedTo::Repr(self),
                    ConvertedTo::Repr(self.item_repr.as_ref()),
                ])?;
                hop.exception_cannot_occur()?;
                let ptr_lltype = self.lltype.clone();
                let item_lltype = self.item_repr.lowleveltype().clone();

                // Mint the sub-helpers in dependency order so each is
                // annotated before the helper that direct_calls it builds
                // its graph (`sub_helper_funcptr_constant` needs the callee
                // annotated): ll_arraycopy <- _ll_list_resize_hint_really
                // <- _ll_list_resize_ge, and ll_setitem_fast +
                // _ll_list_resize_ge <- ll_append.
                let arraycopy = mint_ll_arraycopy(hop.rtyper.as_ref(), item_lltype.clone())?;
                let setitem_fast = {
                    let ptr = ptr_lltype.clone();
                    let item = item_lltype.clone();
                    hop.rtyper.lowlevel_helper_function_with_builder(
                        "ll_setitem_fast".to_string(),
                        vec![
                            ptr_lltype.clone(),
                            LowLevelType::Signed,
                            item_lltype.clone(),
                        ],
                        LowLevelType::Void,
                        move |_rtyper, _args, _result| {
                            build_ll_setitem_fast_helper_graph(
                                "ll_setitem_fast",
                                ptr.clone(),
                                item.clone(),
                            )
                        },
                    )?
                };
                let resize_ge = {
                    let ptr = ptr_lltype.clone();
                    let item = item_lltype.clone();
                    hop.rtyper.lowlevel_helper_function_with_builder(
                        "_ll_list_resize_ge".to_string(),
                        vec![ptr_lltype.clone(), LowLevelType::Signed],
                        LowLevelType::Void,
                        move |rtyper, _args, _result| {
                            build_ll_list_resize_ge_helper_graph(
                                rtyper,
                                "_ll_list_resize_ge",
                                ptr.clone(),
                                item.clone(),
                                &arraycopy,
                            )
                        },
                    )?
                };
                let append = {
                    let ptr = ptr_lltype.clone();
                    let item = item_lltype.clone();
                    hop.rtyper.lowlevel_helper_function_with_builder(
                        "ll_append".to_string(),
                        vec![ptr_lltype.clone(), item_lltype.clone()],
                        LowLevelType::Void,
                        move |rtyper, _args, _result| {
                            build_ll_append_helper_graph(
                                rtyper,
                                "ll_append",
                                ptr.clone(),
                                item.clone(),
                                &resize_ge,
                                &setitem_fast,
                            )
                        },
                    )?
                };
                hop.gendirectcall(&append, vargs)
            }
            "extend" => {
                // RPython `AbstractListRepr.rtype_method_extend` (rlist.py):
                //
                // ```python
                // def rtype_method_extend(self, hop):
                //     v_lst1, v_lst2 = hop.inputargs(*hop.args_r)
                //     hop.exception_cannot_occur()
                //     hop.gendirectcall(ll_extend, v_lst1, v_lst2)
                // ```
                //
                // The second list keeps its OWN repr (`*hop.args_r`, NOT
                // `self`): `extend_from_slice`'s argument is a slice
                // (`FixedSizeListRepr`, bare `Ptr(GcArray)`) while the
                // receiver is the resized `ListRepr`. `ll_extend`
                // (rlist.py:782) is layout-polymorphic via the ADT methods;
                // here the source layout is read off `l2_layout`.
                let l2_repr = hop
                    .args_r
                    .borrow()
                    .get(1)
                    .and_then(|o| o.clone())
                    .ok_or_else(|| {
                        TyperError::message("list.extend: missing source-list repr".to_string())
                    })?;
                let l2_layout = match l2_repr.repr_class_id() {
                    super::pairtype::ReprClassId::FixedSizeListRepr => ListLayout::Fixed,
                    super::pairtype::ReprClassId::ListRepr => ListLayout::Resized,
                    other => {
                        return Err(TyperError::message(format!(
                            "list.extend: unsupported source repr {other:?}"
                        )));
                    }
                };
                let l2_lltype = l2_repr.lowleveltype().clone();
                let vargs = hop.inputargs(vec![
                    ConvertedTo::Repr(self),
                    ConvertedTo::Repr(l2_repr.as_ref()),
                ])?;
                hop.exception_cannot_occur()?;
                let ptr_lltype = self.lltype.clone();
                let item_lltype = self.item_repr.lowleveltype().clone();

                // Mint sub-helpers in dependency order (callee annotated
                // before the helper that direct_calls it builds its graph):
                // rgc.ll_arraycopy <- _ll_list_resize_hint_really
                // (grow copy) <- _ll_list_resize_ge; the same 5-arg
                // ll_arraycopy + _ll_list_resize_ge <- ll_extend
                // (`_ll_list_resize_hint_really` calls
                // `rgc.ll_arraycopy(l.items, newitems, 0, 0, p)`).
                let arraycopy = mint_ll_arraycopy(hop.rtyper.as_ref(), item_lltype.clone())?;
                let resize_ge = {
                    let ptr = ptr_lltype.clone();
                    let item = item_lltype.clone();
                    hop.rtyper.lowlevel_helper_function_with_builder(
                        "_ll_list_resize_ge".to_string(),
                        vec![ptr_lltype.clone(), LowLevelType::Signed],
                        LowLevelType::Void,
                        move |rtyper, _args, _result| {
                            build_ll_list_resize_ge_helper_graph(
                                rtyper,
                                "_ll_list_resize_ge",
                                ptr.clone(),
                                item.clone(),
                                &arraycopy,
                            )
                        },
                    )?
                };
                let arraycopy_range = mint_ll_arraycopy(hop.rtyper.as_ref(), item_lltype.clone())?;
                let extend = {
                    let ptr = ptr_lltype.clone();
                    let item = item_lltype.clone();
                    let l2 = l2_lltype.clone();
                    hop.rtyper.lowlevel_helper_function_with_builder(
                        "ll_extend".to_string(),
                        vec![ptr_lltype.clone(), l2_lltype.clone()],
                        LowLevelType::Void,
                        move |rtyper, _args, _result| {
                            build_ll_extend_helper_graph(
                                rtyper,
                                "ll_extend",
                                ptr.clone(),
                                l2.clone(),
                                l2_layout,
                                item.clone(),
                                &resize_ge,
                                &arraycopy_range,
                            )
                        },
                    )?
                };
                hop.gendirectcall(&extend, vargs)
            }
            // RPython `AbstractListRepr.rtype_method_pop` (`rlist.py`):
            //
            // ```python
            // def rtype_method_pop(self, hop):
            //     if hop.has_implicit_exception(IndexError):
            //         spec = dum_checkidx
            //     else:
            //         spec = dum_nocheck
            //     v_func = hop.inputconst(Void, spec)
            //     if hop.nb_args == 2:
            //         ... ll_pop_zero / ll_pop_nonneg / ll_pop ...
            //     else:
            //         args = hop.inputargs(self)
            //         llfn = ll_pop_default
            //     hop.exception_is_here()
            //     v_res = hop.gendirectcall(llfn, v_func, *args)
            //     return self.recast(hop.llops, v_res)
            // ```
            //
            // `dum_checkidx` vs `dum_nocheck` is specialized into two
            // helper graphs (the same split `ll_getitem_nonneg_checked`
            // / `ll_getitem_fast` uses): `ll_pop_default` and
            // `ll_pop_default_nocheck`. Indexed pop
            // (`ll_pop_zero` / `ll_pop_nonneg` / `ll_pop`) is unported.
            "pop" => {
                use crate::annotator::model::{SomeObjectTrait, SomeValue};
                let checkidx = hop.has_implicit_exception("IndexError");
                if hop.nb_args() == 2 {
                    let helper = {
                        let args_s = hop.args_s.borrow();
                        match args_s.get(1) {
                            Some(s1)
                                if s1.is_constant()
                                    && matches!(s1.const_(), Some(ConstValue::Int(0))) =>
                            {
                                "ll_pop_zero"
                            }
                            Some(SomeValue::Integer(i)) if i.nonneg => "ll_pop_nonneg",
                            _ => "ll_pop",
                        }
                    };
                    return Err(rlist_runtime_deferred(helper));
                }
                let vlist = hop.inputargs(vec![ConvertedTo::Repr(self)])?;
                let ptr_lltype = self.lltype.clone();
                let item_lltype = self.item_repr.lowleveltype().clone();

                // Mint sub-helpers in dependency order so each is
                // annotated before the helper that direct_calls it
                // builds its graph: rgc.ll_arraycopy <-
                // `_ll_list_resize_le`; `ll_getitem_fast` +
                // `ll_setitem_fast` + `_ll_list_resize_le` <-
                // `ll_pop_default`.
                let arraycopy = mint_ll_arraycopy(hop.rtyper.as_ref(), item_lltype.clone())?;
                let getitem_fast = {
                    let ptr = ptr_lltype.clone();
                    let item = item_lltype.clone();
                    hop.rtyper.lowlevel_helper_function_with_builder(
                        "ll_getitem_fast".to_string(),
                        vec![ptr_lltype.clone(), LowLevelType::Signed],
                        item_lltype.clone(),
                        move |_rtyper, _args, _result| {
                            build_ll_getitem_fast_helper_graph(
                                "ll_getitem_fast",
                                ptr.clone(),
                                item.clone(),
                            )
                        },
                    )?
                };
                let setitem_fast = {
                    let ptr = ptr_lltype.clone();
                    let item = item_lltype.clone();
                    hop.rtyper.lowlevel_helper_function_with_builder(
                        "ll_setitem_fast".to_string(),
                        vec![
                            ptr_lltype.clone(),
                            LowLevelType::Signed,
                            item_lltype.clone(),
                        ],
                        LowLevelType::Void,
                        move |_rtyper, _args, _result| {
                            build_ll_setitem_fast_helper_graph(
                                "ll_setitem_fast",
                                ptr.clone(),
                                item.clone(),
                            )
                        },
                    )?
                };
                let resize_le = {
                    let ptr = ptr_lltype.clone();
                    let item = item_lltype.clone();
                    hop.rtyper.lowlevel_helper_function_with_builder(
                        "_ll_list_resize_le".to_string(),
                        vec![ptr_lltype.clone(), LowLevelType::Signed],
                        LowLevelType::Void,
                        move |rtyper, _args, _result| {
                            build_ll_list_resize_le_helper_graph(
                                rtyper,
                                "_ll_list_resize_le",
                                ptr.clone(),
                                item.clone(),
                                &arraycopy,
                            )
                        },
                    )?
                };
                let helper_name = if checkidx {
                    "ll_pop_default"
                } else {
                    "ll_pop_default_nocheck"
                };
                let helper_name_owned = helper_name.to_string();
                let pop_helper = {
                    let ptr = ptr_lltype.clone();
                    let item = item_lltype.clone();
                    hop.rtyper.lowlevel_helper_function_with_builder(
                        helper_name.to_string(),
                        vec![ptr_lltype.clone()],
                        item_lltype.clone(),
                        move |rtyper, _args, _result| {
                            build_ll_pop_default_helper_graph(
                                rtyper,
                                &helper_name_owned,
                                checkidx,
                                ptr.clone(),
                                item.clone(),
                                &getitem_fast,
                                &setitem_fast,
                                &resize_le,
                            )
                        },
                    )?
                };
                hop.exception_is_here()?;
                let v_res = hop.gendirectcall(&pop_helper, vlist)?.ok_or_else(|| {
                    TyperError::message("ll_pop_default helper unexpectedly returned Void")
                })?;
                list_recast(hop, &self.item_repr, &self.external_item_repr, v_res).map(Some)
            }
            _ => Err(TyperError::message(format!(
                "missing ListRepr.rtype_method_{method_name}"
            ))),
        }
    }

    /// RPython `AbstractBaseListRepr.rtype_bltn_list(self, hop)`
    /// (`rlist.py:118-122`) — `list(l)` copies the resized receiver into a
    /// fresh resized list via `ll_copy(RESLIST, l)`.
    fn rtype_bltn_list(&self, hop: &HighLevelOp) -> RTypeResult {
        let vlist = hop.inputargs(vec![ConvertedTo::Repr(self)])?;
        hop.exception_is_here()?;
        rtype_bltn_list_via_ll_copy(
            hop,
            ListLayout::Resized,
            self.lltype.clone(),
            self.item_repr.lowleveltype().clone(),
            vlist,
        )
    }

    /// RPython `AbstractBaseListRepr.rtype_getslice(r_lst, hop)`
    /// (`rlist.py:409-414`) — `l[start:stop]` allocates a fresh resized list
    /// and copies the slice via the per-kind `ll_listslice_%s` helper.
    fn rtype_getslice(&self, hop: &HighLevelOp) -> RTypeResult {
        let v_lst = hop.inputarg(ConvertedTo::Repr(self), 0)?;
        rtype_getslice_via_ll_listslice(
            hop,
            ListLayout::Resized,
            self.lltype.clone(),
            self.item_repr.lowleveltype().clone(),
            v_lst,
        )
    }

    /// RPython `AbstractBaseListRepr.rtype_delslice(r_lst, hop)`
    /// (`rlist.py`): `ll_listdelslice = globals()['ll_listdelslice_%s' % kind]`.
    fn rtype_delslice(&self, hop: &HighLevelOp) -> RTypeResult {
        let v_lst = hop.inputarg(ConvertedTo::Repr(self), 0)?;
        rtype_delslice_via_ll_listdelslice(
            hop,
            ListLayout::Resized,
            self.lltype.clone(),
            self.item_repr.lowleveltype().clone(),
            v_lst,
        )
    }

    /// RPython `AbstractBaseListRepr.rtype_setslice(r_lst, hop)` (`rlist.py`).
    /// Annotation (`unaryop.py` `SomeList.setslice` → `listdef.resize()`)
    /// makes every slice-assigned list this resized repr, which has
    /// `_ll_resize_le` / `_ll_resize_ge` (`lltypesystem/rlist.py`
    /// `ListRepr._setup_repr`). The helper is the three-arm
    /// `ll_listsetslice`.
    fn rtype_setslice(&self, hop: &HighLevelOp) -> RTypeResult {
        let v_lst = hop.inputarg(ConvertedTo::Repr(self), 0)?;
        rtype_setslice_via_ll_listsetslice(
            hop,
            ListLayout::Resized,
            self.lltype.clone(),
            self.item_repr.lowleveltype().clone(),
            v_lst,
        )
    }

    /// RPython `BaseListRepr.make_iterator_repr(self, *variant)`
    /// (`lltypesystem/rlist.py`). The resized receiver is flagged so
    /// `ll_listnext` / `ll_revlistnext` read `length` via the struct header.
    fn make_iterator_repr(
        &self,
        variant: &[String],
        foldable: bool,
    ) -> Result<Arc<dyn Repr>, TyperError> {
        // A resized list is always `mutated`, so `foldable` is false here; it is
        // threaded for signature parity and gated again by `list_is_fixed`.
        list_make_iterator_repr(
            self.lltype.clone(),
            self.item_repr.clone(),
            self.external_item_repr.clone(),
            false,
            foldable,
            variant,
        )
    }
}

/// Synthesise `ll_length(l) -> Signed` (`lltypesystem/rlist.py` ADTIList
/// `ll_length`):
///
/// ```python
/// def ll_length(l):
///     return l.length
/// ```
///
/// Single-block graph: `getfield(l, "length") -> Signed`. The receiver
/// is the `Ptr(GcStruct("list", ...))`, so the length is the struct's
/// `length` header field (vs `FixedSizeListRepr`'s `getarraysize`).
pub(crate) fn build_ll_length_helper_graph(
    name: &str,
    ptr_lltype: LowLevelType,
) -> Result<PyGraph, TyperError> {
    let arg = variable_with_lltype("l", ptr_lltype);
    let startblock = Block::shared(vec![Hlvalue::Variable(arg.clone())]);
    let return_var = variable_with_lltype("result", LowLevelType::Signed);
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(return_var),
    );

    let v_len = variable_with_lltype("length", LowLevelType::Signed);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "getfield",
        vec![Hlvalue::Variable(arg), void_field_const("length")],
        Hlvalue::Variable(v_len.clone()),
    ));
    startblock.closeblock(vec![
        Link::new(
            vec![Hlvalue::Variable(v_len)],
            Some(graph.returnblock.clone()),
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
        vec!["l".to_string()],
        func,
    ))
}

/// `ll_items(l)` (`lltypesystem/rlist.py` ADTIList): `return l.items`.
pub(crate) fn build_ll_items_helper_graph(
    name: &str,
    list_ptr_lltype: LowLevelType,
    items_ptr_lltype: LowLevelType,
) -> Result<PyGraph, TyperError> {
    let arg = variable_with_lltype("l", list_ptr_lltype);
    let startblock = Block::shared(vec![Hlvalue::Variable(arg.clone())]);
    let return_var = variable_with_lltype("result", items_ptr_lltype.clone());
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(return_var),
    );
    let v_items = variable_with_lltype("items", items_ptr_lltype);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "getfield",
        vec![Hlvalue::Variable(arg), void_field_const("items")],
        Hlvalue::Variable(v_items.clone()),
    ));
    startblock.closeblock(vec![
        Link::new(
            vec![Hlvalue::Variable(v_items)],
            Some(graph.returnblock.clone()),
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
        vec!["l".to_string()],
        func,
    ))
}

/// Synthesise `ll_fixed_getitem_fast` (`lltypesystem/rlist.py`):
///
/// ```python
/// def ll_fixed_getitem_fast(l, index):
///     ll_assert(index < len(l), "fixed getitem out of bounds")
///     return l[index]
/// ```
///
/// The `ll_assert` is a debug-only bound check (no production op); the
/// `FixedSizeListRepr` receiver IS the `Ptr(GcArray)`, so the body is the
/// single `getarrayitem(l, index) -> ITEM` op (unlike `ll_stritem_nonneg`,
/// which `getsubstruct`s the nested `chars` array first).
pub(crate) fn build_ll_fixed_getitem_fast_helper_graph(
    name: &str,
    ptr_lltype: LowLevelType,
    item_lltype: LowLevelType,
) -> Result<PyGraph, TyperError> {
    let l_arg = variable_with_lltype("l", ptr_lltype);
    let index_arg = variable_with_lltype("index", LowLevelType::Signed);
    let startblock = Block::shared(vec![
        Hlvalue::Variable(l_arg.clone()),
        Hlvalue::Variable(index_arg.clone()),
    ]);
    let return_var = variable_with_lltype("result", item_lltype.clone());
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(return_var),
    );

    let v_item = variable_with_lltype("item", item_lltype);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "getarrayitem",
        vec![Hlvalue::Variable(l_arg), Hlvalue::Variable(index_arg)],
        Hlvalue::Variable(v_item.clone()),
    ));
    startblock.closeblock(vec![
        Link::new(
            vec![Hlvalue::Variable(v_item)],
            Some(graph.returnblock.clone()),
            None,
        )
        .into_ref(),
    ]);

    let mut func = GraphFunc::new(
        name.to_string(),
        Constant::new(ConstValue::Dict(Default::default())),
    );
    // `ll_fixed_getitem_fast.oopspec = 'list.getitem(l, index)'`
    // (`lltypesystem/rlist.py`).
    func.oopspec = Some("list.getitem(l, index)".to_string());
    graph.func = Some(func.clone());
    Ok(helper_pygraph_from_graph(
        graph,
        vec!["l".to_string(), "index".to_string()],
        func,
    ))
}

/// Synthesise `ll_getitem_foldable_nonneg` (`rlist.py`):
///
/// ```python
/// def ll_getitem_foldable_nonneg(l, index):
///     ll_assert(index >= 0, "unexpectedly negative list getitem index")
///     return l.ll_getitem_fast(index)
/// ll_getitem_foldable_nonneg.oopspec = 'list.getitem_foldable(l, index)'
/// ```
///
/// Identical body to [`build_ll_fixed_getitem_fast_helper_graph`] (the
/// `ll_assert` is a debug-only bound check), except the element read is the
/// FOLDABLE `getarrayitem_pure`. `rtype_getitem` (rlist.py) selects
/// this helper instead of `ll_fixed_getitem_fast` when `not
/// listitem.mutated`, so the immutable element load can be folded / CSE'd;
/// the `oopspec = 'list.getitem_foldable'` is realised here by the distinct
/// `getarrayitem_pure` opname, which `lloperation` marks `canfold=True`.
pub(crate) fn build_ll_fixed_getitem_fast_foldable_helper_graph(
    name: &str,
    ptr_lltype: LowLevelType,
    item_lltype: LowLevelType,
) -> Result<PyGraph, TyperError> {
    let l_arg = variable_with_lltype("l", ptr_lltype);
    let index_arg = variable_with_lltype("index", LowLevelType::Signed);
    let startblock = Block::shared(vec![
        Hlvalue::Variable(l_arg.clone()),
        Hlvalue::Variable(index_arg.clone()),
    ]);
    let return_var = variable_with_lltype("result", item_lltype.clone());
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(return_var),
    );

    let v_item = variable_with_lltype("item", item_lltype);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "getarrayitem_pure",
        vec![Hlvalue::Variable(l_arg), Hlvalue::Variable(index_arg)],
        Hlvalue::Variable(v_item.clone()),
    ));
    startblock.closeblock(vec![
        Link::new(
            vec![Hlvalue::Variable(v_item)],
            Some(graph.returnblock.clone()),
            None,
        )
        .into_ref(),
    ]);

    let mut func = GraphFunc::new(
        name.to_string(),
        Constant::new(ConstValue::Dict(Default::default())),
    );
    // `ll_getitem_foldable_nonneg.oopspec = 'list.getitem_foldable(l, index)'`
    // (`rlist.py`).
    func.oopspec = Some("list.getitem_foldable(l, index)".to_string());
    graph.func = Some(func.clone());
    Ok(helper_pygraph_from_graph(
        graph,
        vec!["l".to_string(), "index".to_string()],
        func,
    ))
}

/// Synthesise `ll_fixed_setitem_fast` (`lltypesystem/rlist.py`):
///
/// ```python
/// def ll_fixed_setitem_fast(l, index, item):
///     ll_assert(index < len(l), "fixed setitem out of bounds")
///     l[index] = item
/// ```
///
/// The `ll_assert` is a debug-only bound check (no production op); the
/// `FixedSizeListRepr` receiver IS the `Ptr(GcArray)`, so the body is the
/// single `setarrayitem(l, index, item)` op. The function falls off the
/// end (`return None`), so the returnblock receives the `Void` `None`
/// constant.
pub(crate) fn build_ll_fixed_setitem_fast_helper_graph(
    name: &str,
    ptr_lltype: LowLevelType,
    item_lltype: LowLevelType,
) -> Result<PyGraph, TyperError> {
    let l_arg = variable_with_lltype("l", ptr_lltype);
    let index_arg = variable_with_lltype("index", LowLevelType::Signed);
    let item_arg = variable_with_lltype("item", item_lltype);
    let startblock = Block::shared(vec![
        Hlvalue::Variable(l_arg.clone()),
        Hlvalue::Variable(index_arg.clone()),
        Hlvalue::Variable(item_arg.clone()),
    ]);
    let return_var = variable_with_lltype("result", LowLevelType::Void);
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(return_var),
    );

    let v_void = variable_with_lltype("v", LowLevelType::Void);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "setarrayitem",
        vec![
            Hlvalue::Variable(l_arg),
            Hlvalue::Variable(index_arg),
            Hlvalue::Variable(item_arg),
        ],
        Hlvalue::Variable(v_void),
    ));
    let none_const = Hlvalue::Constant(Constant::with_concretetype(
        ConstValue::None,
        LowLevelType::Void,
    ));
    startblock.closeblock(vec![
        Link::new(vec![none_const], Some(graph.returnblock.clone()), None).into_ref(),
    ]);

    let mut func = GraphFunc::new(
        name.to_string(),
        Constant::new(ConstValue::Dict(Default::default())),
    );
    // `ll_fixed_setitem_fast.oopspec = 'list.setitem(l, index, item)'`
    // (`lltypesystem/rlist.py`).
    func.oopspec = Some("list.setitem(l, index, item)".to_string());
    graph.func = Some(func.clone());
    Ok(helper_pygraph_from_graph(
        graph,
        vec!["l".to_string(), "index".to_string(), "item".to_string()],
        func,
    ))
}

/// Synthesise the resized-list `ll_getitem_fast`
/// (`lltypesystem/rlist.py`):
///
/// ```python
/// def ll_getitem_fast(l, index):
///     ll_assert(index < l.ll_length(), "getitem out of bounds")
///     return l.ll_items()[index]
/// ```
///
/// `ll_assert` lowers as `debug_assert` (`rtyper/debug.py`). Unlike
/// [`build_ll_fixed_getitem_fast_helper_graph`] (whose receiver IS the
/// `Ptr(GcArray)`), the resized receiver is the
/// `Ptr(GcStruct("list", length, items))` header:
/// `getfield(l, "length")` → `int_lt` → `debug_assert` →
/// `getfield(l, "items")` → `getarrayitem(items, index) -> ITEM`.
pub(crate) fn build_ll_getitem_fast_helper_graph(
    name: &str,
    ptr_lltype: LowLevelType,
    item_lltype: LowLevelType,
) -> Result<PyGraph, TyperError> {
    let l_arg = variable_with_lltype("l", ptr_lltype);
    let index_arg = variable_with_lltype("index", LowLevelType::Signed);
    let startblock = Block::shared(vec![
        Hlvalue::Variable(l_arg.clone()),
        Hlvalue::Variable(index_arg.clone()),
    ]);
    let return_var = variable_with_lltype("result", item_lltype.clone());
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(return_var),
    );

    let v_len = variable_with_lltype("length", LowLevelType::Signed);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "getfield",
        vec![Hlvalue::Variable(l_arg.clone()), void_field_const("length")],
        Hlvalue::Variable(v_len.clone()),
    ));
    let in_bounds = variable_with_lltype("in_bounds", LowLevelType::Bool);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "int_lt",
        vec![
            Hlvalue::Variable(index_arg.clone()),
            Hlvalue::Variable(v_len),
        ],
        Hlvalue::Variable(in_bounds.clone()),
    ));
    emit_debug_assert(&startblock, in_bounds, "getitem out of bounds");

    let items_ptr_lltype = LowLevelType::Ptr(Box::new(Ptr {
        TO: PtrTarget::Array(Array::gc(item_lltype.clone())),
    }));
    let v_items = variable_with_lltype("items", items_ptr_lltype);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "getfield",
        vec![Hlvalue::Variable(l_arg), void_field_const("items")],
        Hlvalue::Variable(v_items.clone()),
    ));
    let v_item = variable_with_lltype("item", item_lltype);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "getarrayitem",
        vec![Hlvalue::Variable(v_items), Hlvalue::Variable(index_arg)],
        Hlvalue::Variable(v_item.clone()),
    ));
    startblock.closeblock(vec![
        Link::new(
            vec![Hlvalue::Variable(v_item)],
            Some(graph.returnblock.clone()),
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
        vec!["l".to_string(), "index".to_string()],
        func,
    ))
}

/// Synthesise the resized-list `ll_setitem_fast`
/// (`lltypesystem/rlist.py`):
///
/// ```python
/// def ll_setitem_fast(l, index, item):
///     ll_assert(index < l.length, "setitem out of bounds")
///     l.items[index] = item
/// ```
///
/// `ll_assert` lowers as `debug_assert` (`rtyper/debug.py`). The resized
/// receiver then reads the `items` array out of the
/// `Ptr(GcStruct("list", length, items))` header:
/// `getfield(l, "length")` → `int_lt` → `debug_assert` →
/// `getfield(l, "items")` → `setarrayitem(items, index, item)`. The
/// function falls off the end (`return None`), so the returnblock receives
/// the `Void` `None` constant.
pub(crate) fn build_ll_setitem_fast_helper_graph(
    name: &str,
    ptr_lltype: LowLevelType,
    item_lltype: LowLevelType,
) -> Result<PyGraph, TyperError> {
    let l_arg = variable_with_lltype("l", ptr_lltype);
    let index_arg = variable_with_lltype("index", LowLevelType::Signed);
    let item_arg = variable_with_lltype("item", item_lltype.clone());
    let startblock = Block::shared(vec![
        Hlvalue::Variable(l_arg.clone()),
        Hlvalue::Variable(index_arg.clone()),
        Hlvalue::Variable(item_arg.clone()),
    ]);
    let return_var = variable_with_lltype("result", LowLevelType::Void);
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(return_var),
    );

    let v_len = variable_with_lltype("length", LowLevelType::Signed);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "getfield",
        vec![Hlvalue::Variable(l_arg.clone()), void_field_const("length")],
        Hlvalue::Variable(v_len.clone()),
    ));
    let in_bounds = variable_with_lltype("in_bounds", LowLevelType::Bool);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "int_lt",
        vec![
            Hlvalue::Variable(index_arg.clone()),
            Hlvalue::Variable(v_len),
        ],
        Hlvalue::Variable(in_bounds.clone()),
    ));
    emit_debug_assert(&startblock, in_bounds, "setitem out of bounds");

    let items_ptr_lltype = LowLevelType::Ptr(Box::new(Ptr {
        TO: PtrTarget::Array(Array::gc(item_lltype)),
    }));
    let v_items = variable_with_lltype("items", items_ptr_lltype);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "getfield",
        vec![Hlvalue::Variable(l_arg), void_field_const("items")],
        Hlvalue::Variable(v_items.clone()),
    ));
    let v_void = variable_with_lltype("v", LowLevelType::Void);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "setarrayitem",
        vec![
            Hlvalue::Variable(v_items),
            Hlvalue::Variable(index_arg),
            Hlvalue::Variable(item_arg),
        ],
        Hlvalue::Variable(v_void),
    ));
    let none_const = Hlvalue::Constant(Constant::with_concretetype(
        ConstValue::None,
        LowLevelType::Void,
    ));
    startblock.closeblock(vec![
        Link::new(vec![none_const], Some(graph.returnblock.clone()), None).into_ref(),
    ]);

    let func = GraphFunc::new(
        name.to_string(),
        Constant::new(ConstValue::Dict(Default::default())),
    );
    graph.func = Some(func.clone());
    Ok(helper_pygraph_from_graph(
        graph,
        vec!["l".to_string(), "index".to_string(), "item".to_string()],
        func,
    ))
}

/// Synthesise `ll_reverse` (`rlist.py`):
///
/// ```python
/// def ll_reverse(l):
///     length = l.ll_length()
///     i = 0
///     length_1_i = length-1-i
///     while i < length_1_i:
///         tmp = l.ll_getitem_fast(i)
///         l.ll_setitem_fast(i, l.ll_getitem_fast(length_1_i))
///         l.ll_setitem_fast(length_1_i, tmp)
///         i += 1
///         length_1_i -= 1
/// ```
///
/// In-place swap loop over the `FixedSizeListRepr` receiver (the bare
/// `Ptr(GcArray)`): `ll_length` / `ll_getitem_fast` / `ll_setitem_fast` each
/// collapse to a single `getarraysize` / `getarrayitem` / `setarrayitem` op
/// (no `items` header indirection, unlike the resized list). Four-block CFG:
/// - **startblock**: `getarraysize(l) -> length`, `int_sub(length, 1) ->
///   length_1_i` (the `length - 1 - i` initial folds `- i` against the
///   loop-seeding constant `i = 0`); links to `block_loop_cond(l, 0,
///   length_1_i)`.
/// - **block_loop_cond**: `int_lt(i, length_1_i) -> cond`. `True` →
///   `block_loop_body`; `False` → returnblock (`None`). The strict `<` leaves
///   an odd-length list's middle element in place.
/// - **block_loop_body**: read BOTH endpoints before writing either (so the
///   swap captures pre-swap values) — `getarrayitem(l, i) -> tmp`,
///   `getarrayitem(l, length_1_i) -> v`, `setarrayitem(l, i, v)`,
///   `setarrayitem(l, length_1_i, tmp)` — then `int_add(i, 1)`,
///   `int_sub(length_1_i, 1)`, back to `block_loop_cond`.
pub(crate) fn build_ll_reverse_helper_graph(
    name: &str,
    ptr_lltype: LowLevelType,
    item_lltype: LowLevelType,
) -> Result<PyGraph, TyperError> {
    let signed_const = |n: i64| {
        Hlvalue::Constant(Constant::with_concretetype(
            ConstValue::Int(n),
            LowLevelType::Signed,
        ))
    };
    let bool_const = |b: bool| {
        Hlvalue::Constant(Constant::with_concretetype(
            ConstValue::Bool(b),
            LowLevelType::Bool,
        ))
    };

    let l_arg = variable_with_lltype("l", ptr_lltype.clone());
    let startblock = Block::shared(vec![Hlvalue::Variable(l_arg.clone())]);
    let return_var = variable_with_lltype("result", LowLevelType::Void);
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(return_var),
    );

    // The loop blocks carry (l, i, length_1_i) as their own fresh inputargs.
    let l_cond = variable_with_lltype("l", ptr_lltype.clone());
    let i_cond = variable_with_lltype("i", LowLevelType::Signed);
    let j_cond = variable_with_lltype("length_1_i", LowLevelType::Signed);
    let block_loop_cond = Block::shared(vec![
        Hlvalue::Variable(l_cond.clone()),
        Hlvalue::Variable(i_cond.clone()),
        Hlvalue::Variable(j_cond.clone()),
    ]);

    let l_body = variable_with_lltype("l", ptr_lltype);
    let i_body = variable_with_lltype("i", LowLevelType::Signed);
    let j_body = variable_with_lltype("length_1_i", LowLevelType::Signed);
    let block_loop_body = Block::shared(vec![
        Hlvalue::Variable(l_body.clone()),
        Hlvalue::Variable(i_body.clone()),
        Hlvalue::Variable(j_body.clone()),
    ]);

    // startblock: length = getarraysize(l); length_1_i = length - 1.
    let length = variable_with_lltype("length", LowLevelType::Signed);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "getarraysize",
        vec![Hlvalue::Variable(l_arg.clone())],
        Hlvalue::Variable(length.clone()),
    ));
    let length_1_i = variable_with_lltype("length_1_i", LowLevelType::Signed);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "int_sub",
        vec![Hlvalue::Variable(length), signed_const(1)],
        Hlvalue::Variable(length_1_i.clone()),
    ));
    startblock.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(l_arg),
                signed_const(0),
                Hlvalue::Variable(length_1_i),
            ],
            Some(block_loop_cond.clone()),
            None,
        )
        .into_ref(),
    ]);

    // block_loop_cond: int_lt(i, length_1_i). True -> body; False -> return None.
    let cond = variable_with_lltype("cond", LowLevelType::Bool);
    block_loop_cond
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "int_lt",
            vec![
                Hlvalue::Variable(i_cond.clone()),
                Hlvalue::Variable(j_cond.clone()),
            ],
            Hlvalue::Variable(cond.clone()),
        ));
    block_loop_cond.borrow_mut().exitswitch = Some(Hlvalue::Variable(cond));
    let none_const = Hlvalue::Constant(Constant::with_concretetype(
        ConstValue::None,
        LowLevelType::Void,
    ));
    block_loop_cond.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(l_cond),
                Hlvalue::Variable(i_cond),
                Hlvalue::Variable(j_cond),
            ],
            Some(block_loop_body.clone()),
            Some(bool_const(true)),
        )
        .into_ref(),
        Link::new(
            vec![none_const],
            Some(graph.returnblock.clone()),
            Some(bool_const(false)),
        )
        .into_ref(),
    ]);

    // block_loop_body: read both endpoints, write them crossed, step indices.
    let tmp = variable_with_lltype("tmp", item_lltype.clone());
    block_loop_body
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "getarrayitem",
            vec![
                Hlvalue::Variable(l_body.clone()),
                Hlvalue::Variable(i_body.clone()),
            ],
            Hlvalue::Variable(tmp.clone()),
        ));
    let v = variable_with_lltype("v", item_lltype);
    block_loop_body
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "getarrayitem",
            vec![
                Hlvalue::Variable(l_body.clone()),
                Hlvalue::Variable(j_body.clone()),
            ],
            Hlvalue::Variable(v.clone()),
        ));
    let w_i = variable_with_lltype("v", LowLevelType::Void);
    block_loop_body
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "setarrayitem",
            vec![
                Hlvalue::Variable(l_body.clone()),
                Hlvalue::Variable(i_body.clone()),
                Hlvalue::Variable(v),
            ],
            Hlvalue::Variable(w_i),
        ));
    let w_j = variable_with_lltype("v", LowLevelType::Void);
    block_loop_body
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "setarrayitem",
            vec![
                Hlvalue::Variable(l_body.clone()),
                Hlvalue::Variable(j_body.clone()),
                Hlvalue::Variable(tmp),
            ],
            Hlvalue::Variable(w_j),
        ));
    let i_next = variable_with_lltype("i", LowLevelType::Signed);
    block_loop_body
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "int_add",
            vec![Hlvalue::Variable(i_body.clone()), signed_const(1)],
            Hlvalue::Variable(i_next.clone()),
        ));
    let j_next = variable_with_lltype("length_1_i", LowLevelType::Signed);
    block_loop_body
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "int_sub",
            vec![Hlvalue::Variable(j_body.clone()), signed_const(1)],
            Hlvalue::Variable(j_next.clone()),
        ));
    block_loop_body.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(l_body),
                Hlvalue::Variable(i_next),
                Hlvalue::Variable(j_next),
            ],
            Some(block_loop_cond.clone()),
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
        vec!["l".to_string()],
        func,
    ))
}

/// Synthesise the resized-list `ll_reverse` (`rlist.py`):
///
/// ```python
/// def ll_reverse(l):
///     length = l.ll_length()
///     i = 0
///     length_1_i = length-1-i
///     while i < length_1_i:
///         tmp = l.ll_getitem_fast(i)
///         l.ll_setitem_fast(i, l.ll_getitem_fast(length_1_i))
///         l.ll_setitem_fast(length_1_i, tmp)
///         i += 1
///         length_1_i -= 1
/// ```
///
/// Same four-block swap loop as [`build_ll_reverse_helper_graph`], but the
/// resized receiver is the `Ptr(GcStruct("list", length, items))` header, so
/// the `ll_length` / `ll_getitem_fast` / `ll_setitem_fast` adtmeths read the
/// header rather than a bare array: `length` is `getfield(l, "length")` (vs
/// `getarraysize`), and each element access reads the `items` array out of
/// the struct first — `getfield(l, "items")` then `getarrayitem` /
/// `setarrayitem` (matching [`build_ll_getitem_fast_helper_graph`] /
/// [`build_ll_setitem_fast_helper_graph`]). The repeated `items` reads fold
/// in the malloc/CSE passes, mirroring upstream's per-adtmeth `l.ll_items()`.
pub(crate) fn build_ll_reverse_resized_helper_graph(
    name: &str,
    ptr_lltype: LowLevelType,
    item_lltype: LowLevelType,
) -> Result<PyGraph, TyperError> {
    let signed_const = |n: i64| {
        Hlvalue::Constant(Constant::with_concretetype(
            ConstValue::Int(n),
            LowLevelType::Signed,
        ))
    };
    let bool_const = |b: bool| {
        Hlvalue::Constant(Constant::with_concretetype(
            ConstValue::Bool(b),
            LowLevelType::Bool,
        ))
    };
    let items_ptr_lltype = LowLevelType::Ptr(Box::new(Ptr {
        TO: PtrTarget::Array(Array::gc(item_lltype.clone())),
    }));

    let l_arg = variable_with_lltype("l", ptr_lltype.clone());
    let startblock = Block::shared(vec![Hlvalue::Variable(l_arg.clone())]);
    let return_var = variable_with_lltype("result", LowLevelType::Void);
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(return_var),
    );

    // The loop blocks carry (l, i, length_1_i) as their own fresh inputargs.
    let l_cond = variable_with_lltype("l", ptr_lltype.clone());
    let i_cond = variable_with_lltype("i", LowLevelType::Signed);
    let j_cond = variable_with_lltype("length_1_i", LowLevelType::Signed);
    let block_loop_cond = Block::shared(vec![
        Hlvalue::Variable(l_cond.clone()),
        Hlvalue::Variable(i_cond.clone()),
        Hlvalue::Variable(j_cond.clone()),
    ]);

    let l_body = variable_with_lltype("l", ptr_lltype);
    let i_body = variable_with_lltype("i", LowLevelType::Signed);
    let j_body = variable_with_lltype("length_1_i", LowLevelType::Signed);
    let block_loop_body = Block::shared(vec![
        Hlvalue::Variable(l_body.clone()),
        Hlvalue::Variable(i_body.clone()),
        Hlvalue::Variable(j_body.clone()),
    ]);

    // startblock: length = getfield(l, "length"); length_1_i = length - 1.
    let length = variable_with_lltype("length", LowLevelType::Signed);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "getfield",
        vec![Hlvalue::Variable(l_arg.clone()), void_field_const("length")],
        Hlvalue::Variable(length.clone()),
    ));
    let length_1_i = variable_with_lltype("length_1_i", LowLevelType::Signed);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "int_sub",
        vec![Hlvalue::Variable(length), signed_const(1)],
        Hlvalue::Variable(length_1_i.clone()),
    ));
    startblock.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(l_arg),
                signed_const(0),
                Hlvalue::Variable(length_1_i),
            ],
            Some(block_loop_cond.clone()),
            None,
        )
        .into_ref(),
    ]);

    // block_loop_cond: int_lt(i, length_1_i). True -> body; False -> return None.
    let cond = variable_with_lltype("cond", LowLevelType::Bool);
    block_loop_cond
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "int_lt",
            vec![
                Hlvalue::Variable(i_cond.clone()),
                Hlvalue::Variable(j_cond.clone()),
            ],
            Hlvalue::Variable(cond.clone()),
        ));
    block_loop_cond.borrow_mut().exitswitch = Some(Hlvalue::Variable(cond));
    let none_const = Hlvalue::Constant(Constant::with_concretetype(
        ConstValue::None,
        LowLevelType::Void,
    ));
    block_loop_cond.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(l_cond),
                Hlvalue::Variable(i_cond),
                Hlvalue::Variable(j_cond),
            ],
            Some(block_loop_body.clone()),
            Some(bool_const(true)),
        )
        .into_ref(),
        Link::new(
            vec![none_const],
            Some(graph.returnblock.clone()),
            Some(bool_const(false)),
        )
        .into_ref(),
    ]);

    // block_loop_body: read BOTH endpoints (each via getfield "items" +
    // getarrayitem) before writing either, then step the indices.
    let items_tmp = variable_with_lltype("items", items_ptr_lltype.clone());
    block_loop_body
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "getfield",
            vec![Hlvalue::Variable(l_body.clone()), void_field_const("items")],
            Hlvalue::Variable(items_tmp.clone()),
        ));
    let tmp = variable_with_lltype("tmp", item_lltype.clone());
    block_loop_body
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "getarrayitem",
            vec![
                Hlvalue::Variable(items_tmp),
                Hlvalue::Variable(i_body.clone()),
            ],
            Hlvalue::Variable(tmp.clone()),
        ));
    let items_v = variable_with_lltype("items", items_ptr_lltype.clone());
    block_loop_body
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "getfield",
            vec![Hlvalue::Variable(l_body.clone()), void_field_const("items")],
            Hlvalue::Variable(items_v.clone()),
        ));
    let v = variable_with_lltype("v", item_lltype);
    block_loop_body
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "getarrayitem",
            vec![
                Hlvalue::Variable(items_v),
                Hlvalue::Variable(j_body.clone()),
            ],
            Hlvalue::Variable(v.clone()),
        ));
    let items_wi = variable_with_lltype("items", items_ptr_lltype.clone());
    block_loop_body
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "getfield",
            vec![Hlvalue::Variable(l_body.clone()), void_field_const("items")],
            Hlvalue::Variable(items_wi.clone()),
        ));
    let w_i = variable_with_lltype("v", LowLevelType::Void);
    block_loop_body
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "setarrayitem",
            vec![
                Hlvalue::Variable(items_wi),
                Hlvalue::Variable(i_body.clone()),
                Hlvalue::Variable(v),
            ],
            Hlvalue::Variable(w_i),
        ));
    let items_wj = variable_with_lltype("items", items_ptr_lltype);
    block_loop_body
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "getfield",
            vec![Hlvalue::Variable(l_body.clone()), void_field_const("items")],
            Hlvalue::Variable(items_wj.clone()),
        ));
    let w_j = variable_with_lltype("v", LowLevelType::Void);
    block_loop_body
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "setarrayitem",
            vec![
                Hlvalue::Variable(items_wj),
                Hlvalue::Variable(j_body.clone()),
                Hlvalue::Variable(tmp),
            ],
            Hlvalue::Variable(w_j),
        ));
    let i_next = variable_with_lltype("i", LowLevelType::Signed);
    block_loop_body
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "int_add",
            vec![Hlvalue::Variable(i_body.clone()), signed_const(1)],
            Hlvalue::Variable(i_next.clone()),
        ));
    let j_next = variable_with_lltype("length_1_i", LowLevelType::Signed);
    block_loop_body
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "int_sub",
            vec![Hlvalue::Variable(j_body.clone()), signed_const(1)],
            Hlvalue::Variable(j_next.clone()),
        ));
    block_loop_body.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(l_body),
                Hlvalue::Variable(i_next),
                Hlvalue::Variable(j_next),
            ],
            Some(block_loop_cond.clone()),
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
        vec!["l".to_string()],
        func,
    ))
}

/// Build the `Ptr(GcArray(ITEM))` low-level type of the resized list's
/// `items` field — must match [`ListRepr::new`]'s `Array::gc(item_lltype)`
/// exactly so the `malloc_varsize` result and the `items` field unify.
pub(crate) fn items_array_ptr_lltype(item_lltype: &LowLevelType) -> LowLevelType {
    LowLevelType::Ptr(Box::new(Ptr {
        TO: PtrTarget::Array(Array::gc(item_lltype.clone())),
    }))
}

/// `ll_length` / `ll_items` of a `BaseListRepr`, the pair
/// `_list_length_items` (`lltypesystem/rstr.py`) passes to `ll_join`.
/// `external_item_repr` / `item_repr` are the fields `rtype_method_join`
/// (`rstr.py`) compares to `string_repr` / `char_repr`.
pub(crate) struct ListLengthItems {
    /// `FixedSizeListRepr` uses `ll_fixed_length` / `ll_fixed_items`.
    /// `ListRepr` uses `ll_length` / `ll_items`.
    pub(crate) fixed: bool,
    pub(crate) list_ll: LowLevelType,
    /// Fixed: the array itself (`ll_fixed_items` returns `l`).
    /// Resized: `Ptr(GcArray(ITEM))`, the `items` field.
    pub(crate) items_ll: LowLevelType,
    pub(crate) external_item_repr: Arc<dyn Repr>,
    pub(crate) item_repr: Arc<dyn Repr>,
}

pub(crate) fn list_length_items_view(r: &dyn Repr) -> Option<ListLengthItems> {
    let any = r as &dyn std::any::Any;
    if let Some(fixed) = any.downcast_ref::<FixedSizeListRepr>() {
        let list_ll = fixed.lowleveltype().clone();
        return Some(ListLengthItems {
            fixed: true,
            items_ll: list_ll.clone(),
            list_ll,
            external_item_repr: fixed.external_item_repr.clone(),
            item_repr: fixed.item_repr.clone(),
        });
    }
    if let Some(resized) = any.downcast_ref::<ListRepr>() {
        let items_ll = items_array_ptr_lltype(resized.item_repr.lowleveltype());
        return Some(ListLengthItems {
            fixed: false,
            list_ll: resized.lowleveltype().clone(),
            items_ll,
            external_item_repr: resized.external_item_repr.clone(),
            item_repr: resized.item_repr.clone(),
        });
    }
    None
}

/// The `ptr` field of a [`ListLayout::RustVec`] header: a raw nolength
/// `Array(ITEM)`, not a GC list items array.
pub(crate) fn rust_vec_items_array_ptr_lltype(item_lltype: &LowLevelType) -> LowLevelType {
    LowLevelType::Ptr(Box::new(Ptr {
        TO: PtrTarget::Array(Array::with_hints(
            item_lltype.clone(),
            vec![("nolength".into(), ConstValue::Bool(true))],
        )),
    }))
}

fn items_array_ptr_lltype_for_layout(
    layout: ListLayout,
    item_lltype: &LowLevelType,
) -> LowLevelType {
    match layout {
        ListLayout::Fixed | ListLayout::Resized => items_array_ptr_lltype(item_lltype),
        ListLayout::RustVec => rust_vec_items_array_ptr_lltype(item_lltype),
    }
}

/// `VecOp::NewHint` / `ll_vec_newlist_hint_*` — allocate a raw Vec header
/// with capacity `lengthhint` and `len = 0`. The caller stores `len` after
/// the item copy.
fn rust_vec_newhint_funcptr(
    item_lltype: &LowLevelType,
    result_lltype: &LowLevelType,
) -> Result<Constant, TyperError> {
    use majit_ir::rvec::{VecOp, vec_helper_path};
    let kind = rust_vec_item_kind_of_item(item_lltype)
        .ok_or_else(|| rust_vec_no_leaf_error("newlist_hint", item_lltype))?;
    let path = vec_helper_path(VecOp::NewHint, kind);
    let fptr = functionptr(
        FuncType {
            args: vec![LowLevelType::Signed],
            result: result_lltype.clone(),
        },
        path,
        None,
        Some(path.to_string()),
    );
    let fptr_type = LowLevelType::Ptr(Box::new(fptr._TYPE.clone()));
    inputconst_from_lltype(&fptr_type, &ConstValue::LLPtr(Box::new(fptr)))
}

/// `VecOp::SetItem` / `ll_vec_setitem_fast_*` — named residual, the same
/// helper `RustVecRepr.rtype_setitem` calls. Ptr-item delslice nulling
/// uses this instead of minting `ll_setitem_fast`
/// (`rustvec_does_not_mint_list_setitem_fast`).
fn rust_vec_setitem_fast_funcptr(
    item_lltype: &LowLevelType,
    ptr_lltype: &LowLevelType,
) -> Result<Constant, TyperError> {
    use majit_ir::rvec::{VecOp, vec_helper_path};
    let kind = rust_vec_item_kind_of_item(item_lltype)
        .ok_or_else(|| rust_vec_no_leaf_error("setitem", item_lltype))?;
    let path = vec_helper_path(VecOp::SetItem, kind);
    let fptr = functionptr(
        FuncType {
            args: vec![
                ptr_lltype.clone(),
                LowLevelType::Signed,
                item_lltype.clone(),
            ],
            result: LowLevelType::Void,
        },
        path,
        None,
        Some(path.to_string()),
    );
    let fptr_type = LowLevelType::Ptr(Box::new(fptr._TYPE.clone()));
    inputconst_from_lltype(&fptr_type, &ConstValue::LLPtr(Box::new(fptr)))
}

/// `NewHint` leaves `len = 0`; store the copied length on a RustVec result.
fn emit_rustvec_len_store(block: &BlockRef, layout: ListLayout, l: &Variable, length: &Variable) {
    if layout != ListLayout::RustVec {
        return;
    }
    block.borrow_mut().operations.push(SpaceOperation::new(
        "setfield",
        vec![
            Hlvalue::Variable(l.clone()),
            void_field_const("len"),
            Hlvalue::Variable(length.clone()),
        ],
        Hlvalue::Variable(variable_with_lltype("v", LowLevelType::Void)),
    ));
}

fn rustvec_does_not_mint_list_getitem_fast() -> Result<PyGraph, TyperError> {
    Err(TyperError::message(
        "ListLayout::RustVec does not mint ll_getitem_fast; RustVecRepr.rtype_getitem uses ll_vec_getitem_fast",
    ))
}

fn rustvec_does_not_mint_list_setitem_fast() -> Result<PyGraph, TyperError> {
    Err(TyperError::message(
        "ListLayout::RustVec does not mint ll_setitem_fast; RustVecRepr.rtype_setitem uses ll_vec_setitem_fast",
    ))
}

fn none_void_const() -> Hlvalue {
    Hlvalue::Constant(Constant::with_concretetype(
        ConstValue::None,
        LowLevelType::Void,
    ))
}

/// `rgc.py` `copy_item`: `dest[di] = source[si]` as `getarrayitem` +
/// `setarrayitem`. Struct-element ARRAYs use `copy_struct_item`
/// (`getinteriorfield` / `setinteriorfield`) and are not minted here.
fn emit_copy_item(
    block: &BlockRef,
    source: &Variable,
    dest: &Variable,
    si: Hlvalue,
    di: Hlvalue,
    item_lltype: &LowLevelType,
) {
    let v = variable_with_lltype("v", item_lltype.clone());
    block.borrow_mut().operations.push(SpaceOperation::new(
        "getarrayitem",
        vec![Hlvalue::Variable(source.clone()), si],
        Hlvalue::Variable(v.clone()),
    ));
    let store_void = variable_with_lltype("v", LowLevelType::Void);
    block.borrow_mut().operations.push(SpaceOperation::new(
        "setarrayitem",
        vec![Hlvalue::Variable(dest.clone()), di, Hlvalue::Variable(v)],
        Hlvalue::Variable(store_void),
    ));
}

/// Argument lltypes of `rgc.ll_arraycopy(source, dest, source_start,
/// dest_start, length)`. One helper per ARRAY lltype (`@specialize.ll()`);
/// the rtyper cache key is `(name, args, result)`.
fn ll_arraycopy_arg_lltypes(items_ptr: &LowLevelType) -> Vec<LowLevelType> {
    vec![
        items_ptr.clone(),
        items_ptr.clone(),
        LowLevelType::Signed,
        LowLevelType::Signed,
        LowLevelType::Signed,
    ]
}

/// Mint the sole `ll_arraycopy` helper for a `Ptr(GcArray(ITEM))`.
/// Callers pass `source, dest, 0, 0, length` for a start=0 copy
/// (`_ll_list_resize_hint_really` / `ll_copy`).
pub(crate) fn mint_ll_arraycopy(
    rtyper: &RPythonTyper,
    item: LowLevelType,
) -> Result<LowLevelFunction, TyperError> {
    let items_ptr = items_array_ptr_lltype(&item);
    rtyper.lowlevel_helper_function_with_builder(
        "ll_arraycopy".to_string(),
        ll_arraycopy_arg_lltypes(&items_ptr),
        LowLevelType::Void,
        move |_rtyper, _args, _result| {
            build_ll_arraycopy_helper_graph("ll_arraycopy", item.clone(), items_ptr.clone())
        },
    )
}

/// `ll_copy_raw_array_to_raw_array`: one `@jit.dont_look_inside`
/// raw-to-raw `raw_memcopy` of `sizeof(ITEM) * length`. Used by
/// `ListLayout::RustVec` `ll_copy` / getslice. Not `rgc.ll_arraycopy`
/// (`jtransform.py` `_handle_list_call` asserts LIST is GcStruct or
/// GcArray).
///
/// The native residual leaf is chosen by [`rust_vec_item_kind_of_item`],
/// the leaf-selection predicate. [`super::rrustvec::RustVecRepr::new`]
/// admits every primitive; a missing leaf fails here at the copy op
/// (issue #2793) and never falls back to a word-stride leaf.
/// `rrawarray.py` `ll_copy_list_to_raw_array` and `rgc.ll_arraycopy`
/// are per-ITEM with `sizeof(ITEM)` folded in.
/// `Int` → `_i`, `Ref` → `_r`, `Float` → `_f`. This mint is called
/// with the item lltype, not the repr, so it re-derives the kind
/// through that shared predicate. The compiled leaf already bakes
/// the target's `size_of` (`ITEM_SIZE_{I,F,R}` in `rvec.rs`); this
/// mint does not compute a byte count. wasm32 `Signed` is 8 bytes
/// while the `_i` leaf bakes `size_of::<usize>()` = 4; that width
/// question is issue #2791 and is unchanged from main. The Ref leaf
/// writes into raw Vec storage (`nolength` `Array`), not a GC array,
/// so it needs no write barrier (`rgc.ll_arraycopy`
/// `gc_writebarrier_before_copy` is the GC-array path).
pub(crate) fn mint_ll_copy_raw_array(
    rtyper: &RPythonTyper,
    item: LowLevelType,
) -> Result<LowLevelFunction, TyperError> {
    if rust_vec_item_kind_of_item(&item).is_none() {
        return Err(rust_vec_no_leaf_error("ll_copy", &item));
    }
    let items_ptr = rust_vec_items_array_ptr_lltype(&item);
    rtyper.lowlevel_helper_function_with_builder(
        "ll_copy_raw_array_to_raw_array".to_string(),
        ll_arraycopy_arg_lltypes(&items_ptr),
        LowLevelType::Void,
        move |_rtyper, _args, _result| {
            build_ll_copy_raw_array_to_raw_array_helper_graph(
                "ll_copy_raw_array_to_raw_array",
                &item,
            )
        },
    )
}

fn mint_item_copy_helper(
    rtyper: &RPythonTyper,
    layout: ListLayout,
    item: LowLevelType,
) -> Result<LowLevelFunction, TyperError> {
    match layout {
        ListLayout::RustVec => mint_ll_copy_raw_array(rtyper, item),
        ListLayout::Fixed | ListLayout::Resized => mint_ll_arraycopy(rtyper, item),
    }
}

/// Synthesise `rgc.ll_arraycopy(source, dest, source_start, dest_start,
/// length)` (`rpython/rlib/rgc.py` `ll_arraycopy`) as the `length <= 1`
/// `copy_item` head plus the slowpath element loop:
///
/// ```python
/// def ll_arraycopy(source, dest, source_start, dest_start, length):
///     if length <= 1:
///         if length == 1:
///             copy_item(source, dest, source_start, dest_start)
///         return
///     i = 0
///     while i < length:
///         copy_item(source, dest, i + source_start, i + dest_start)
///         i += 1
/// ```
///
/// One helper per ARRAY lltype (`@specialize.ll()`). `items_ptr` is any
/// `Ptr(Array(ITEM))`: `rgc.ll_arraycopy` has no GC-only check. The
/// restriction lives in `Transformer._handle_list_call` (`jtransform.py`):
/// `resizable = isinstance(LIST, lltype.GcStruct)` then
/// `assert resizable == (not isinstance(LIST, lltype.GcArray))`.
///
/// The fast arm (`_contains_gcptr` → `gc_writebarrier_before_copy`,
/// `raw_memcopy` + `keepalive_until_here`) is not minted: no graph-level
/// consumer exists. Its executable home is the native
/// `pyre_object::object_array::jit_ll_arraycopy` that `OS_ARRAYCOPY`
/// retargets to (`jtransform.py` `do_fixed_list_ll_arraycopy`).
/// `WriteAnalyzer.analyze_simple_operation` /
/// `ReadWriteAnalyzer.analyze_simple_operation` do not record
/// `raw_memcopy` or `gc_writebarrier_before_copy` (unknown ops return
/// `empty_set`), so the omitted arm would not change
/// `effectinfo_from_writeanalyze` `write_descrs_arrays` /
/// `readonly_descrs_arrays`. Those descrs come from `copy_item`
/// (`getarrayitem` + `setarrayitem`).
pub(crate) fn build_ll_arraycopy_helper_graph(
    name: &str,
    item_lltype: LowLevelType,
    items_ptr: LowLevelType,
) -> Result<PyGraph, TyperError> {
    let src = variable_with_lltype("source", items_ptr.clone());
    let dst = variable_with_lltype("dest", items_ptr.clone());
    let src_start = variable_with_lltype("source_start", LowLevelType::Signed);
    let dst_start = variable_with_lltype("dest_start", LowLevelType::Signed);
    let length = variable_with_lltype("length", LowLevelType::Signed);
    let startblock = Block::shared(vec![
        Hlvalue::Variable(src.clone()),
        Hlvalue::Variable(dst.clone()),
        Hlvalue::Variable(src_start.clone()),
        Hlvalue::Variable(dst_start.clone()),
        Hlvalue::Variable(length.clone()),
    ]);
    let return_var = variable_with_lltype("result", LowLevelType::Void);
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(return_var),
    );

    // `if length <= 1:` (`rgc.py` `ll_arraycopy`).
    let src_s = variable_with_lltype("source", items_ptr.clone());
    let dst_s = variable_with_lltype("dest", items_ptr.clone());
    let sst_s = variable_with_lltype("source_start", LowLevelType::Signed);
    let dst_start_s = variable_with_lltype("dest_start", LowLevelType::Signed);
    let len_s = variable_with_lltype("length", LowLevelType::Signed);
    let block_small = Block::shared(vec![
        Hlvalue::Variable(src_s.clone()),
        Hlvalue::Variable(dst_s.clone()),
        Hlvalue::Variable(sst_s.clone()),
        Hlvalue::Variable(dst_start_s.clone()),
        Hlvalue::Variable(len_s.clone()),
    ]);

    let src_one = variable_with_lltype("source", items_ptr.clone());
    let dst_one = variable_with_lltype("dest", items_ptr.clone());
    let sst_one = variable_with_lltype("source_start", LowLevelType::Signed);
    let dst_start_one = variable_with_lltype("dest_start", LowLevelType::Signed);
    let block_one = Block::shared(vec![
        Hlvalue::Variable(src_one.clone()),
        Hlvalue::Variable(dst_one.clone()),
        Hlvalue::Variable(sst_one.clone()),
        Hlvalue::Variable(dst_start_one.clone()),
    ]);

    // Slowpath loop: (source, dest, source_start, dest_start, length, i).
    let src_c = variable_with_lltype("source", items_ptr.clone());
    let dst_c = variable_with_lltype("dest", items_ptr.clone());
    let sst_c = variable_with_lltype("source_start", LowLevelType::Signed);
    let dst_start_c = variable_with_lltype("dest_start", LowLevelType::Signed);
    let len_c = variable_with_lltype("length", LowLevelType::Signed);
    let i_c = variable_with_lltype("i", LowLevelType::Signed);
    let block_cond = Block::shared(vec![
        Hlvalue::Variable(src_c.clone()),
        Hlvalue::Variable(dst_c.clone()),
        Hlvalue::Variable(sst_c.clone()),
        Hlvalue::Variable(dst_start_c.clone()),
        Hlvalue::Variable(len_c.clone()),
        Hlvalue::Variable(i_c.clone()),
    ]);

    let src_b = variable_with_lltype("source", items_ptr.clone());
    let dst_b = variable_with_lltype("dest", items_ptr.clone());
    let sst_b = variable_with_lltype("source_start", LowLevelType::Signed);
    let dst_start_b = variable_with_lltype("dest_start", LowLevelType::Signed);
    let len_b = variable_with_lltype("length", LowLevelType::Signed);
    let i_b = variable_with_lltype("i", LowLevelType::Signed);
    let block_body = Block::shared(vec![
        Hlvalue::Variable(src_b.clone()),
        Hlvalue::Variable(dst_b.clone()),
        Hlvalue::Variable(sst_b.clone()),
        Hlvalue::Variable(dst_start_b.clone()),
        Hlvalue::Variable(len_b.clone()),
        Hlvalue::Variable(i_b.clone()),
    ]);

    // startblock: int_le(length, 1) → small; else i = 0 → loop.
    let le = variable_with_lltype("le", LowLevelType::Bool);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "int_le",
        vec![Hlvalue::Variable(length.clone()), signed_const(1)],
        Hlvalue::Variable(le.clone()),
    ));
    startblock.borrow_mut().exitswitch = Some(Hlvalue::Variable(le));
    startblock.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(src.clone()),
                Hlvalue::Variable(dst.clone()),
                Hlvalue::Variable(src_start.clone()),
                Hlvalue::Variable(dst_start.clone()),
                Hlvalue::Variable(length.clone()),
            ],
            Some(block_small.clone()),
            Some(bool_const(true)),
        )
        .into_ref(),
        Link::new(
            vec![
                Hlvalue::Variable(src),
                Hlvalue::Variable(dst),
                Hlvalue::Variable(src_start),
                Hlvalue::Variable(dst_start),
                Hlvalue::Variable(length),
                signed_const(0),
            ],
            Some(block_cond.clone()),
            Some(bool_const(false)),
        )
        .into_ref(),
    ]);

    // block_small: if length == 1: copy_item(...); return.
    let eq = variable_with_lltype("eq", LowLevelType::Bool);
    block_small
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "int_eq",
            vec![Hlvalue::Variable(len_s), signed_const(1)],
            Hlvalue::Variable(eq.clone()),
        ));
    block_small.borrow_mut().exitswitch = Some(Hlvalue::Variable(eq));
    block_small.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(src_s),
                Hlvalue::Variable(dst_s),
                Hlvalue::Variable(sst_s),
                Hlvalue::Variable(dst_start_s),
            ],
            Some(block_one.clone()),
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

    emit_copy_item(
        &block_one,
        &src_one,
        &dst_one,
        Hlvalue::Variable(sst_one),
        Hlvalue::Variable(dst_start_one),
        &item_lltype,
    );
    block_one.closeblock(vec![
        Link::new(
            vec![none_void_const()],
            Some(graph.returnblock.clone()),
            None,
        )
        .into_ref(),
    ]);

    // block_cond: int_lt(i, length). True -> body; False -> return None.
    let cond = variable_with_lltype("cond", LowLevelType::Bool);
    block_cond.borrow_mut().operations.push(SpaceOperation::new(
        "int_lt",
        vec![
            Hlvalue::Variable(i_c.clone()),
            Hlvalue::Variable(len_c.clone()),
        ],
        Hlvalue::Variable(cond.clone()),
    ));
    block_cond.borrow_mut().exitswitch = Some(Hlvalue::Variable(cond));
    block_cond.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(src_c),
                Hlvalue::Variable(dst_c),
                Hlvalue::Variable(sst_c),
                Hlvalue::Variable(dst_start_c),
                Hlvalue::Variable(len_c),
                Hlvalue::Variable(i_c),
            ],
            Some(block_body.clone()),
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

    // block_body: copy_item(source, dest, i + source_start, i + dest_start).
    let si = variable_with_lltype("si", LowLevelType::Signed);
    block_body.borrow_mut().operations.push(SpaceOperation::new(
        "int_add",
        vec![
            Hlvalue::Variable(i_b.clone()),
            Hlvalue::Variable(sst_b.clone()),
        ],
        Hlvalue::Variable(si.clone()),
    ));
    let di = variable_with_lltype("di", LowLevelType::Signed);
    block_body.borrow_mut().operations.push(SpaceOperation::new(
        "int_add",
        vec![
            Hlvalue::Variable(i_b.clone()),
            Hlvalue::Variable(dst_start_b.clone()),
        ],
        Hlvalue::Variable(di.clone()),
    ));
    emit_copy_item(
        &block_body,
        &src_b,
        &dst_b,
        Hlvalue::Variable(si),
        Hlvalue::Variable(di),
        &item_lltype,
    );
    let i_next = variable_with_lltype("i", LowLevelType::Signed);
    block_body.borrow_mut().operations.push(SpaceOperation::new(
        "int_add",
        vec![Hlvalue::Variable(i_b), signed_const(1)],
        Hlvalue::Variable(i_next.clone()),
    ));
    block_body.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(src_b),
                Hlvalue::Variable(dst_b),
                Hlvalue::Variable(sst_b),
                Hlvalue::Variable(dst_start_b),
                Hlvalue::Variable(len_b),
                Hlvalue::Variable(i_next),
            ],
            Some(block_cond),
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
        vec![
            "source".to_string(),
            "dest".to_string(),
            "source_start".to_string(),
            "dest_start".to_string(),
            "length".to_string(),
        ],
        func,
    ))
}

/// Which way `rgc.ll_arraymove`'s element loop walks the overlap.
#[derive(Clone, Copy)]
enum ArraymoveDirection {
    /// Upstream's `delta < 0`: `i` runs `0..length`, low indices first.
    Ascending,
    /// Upstream's `delta > 0`: `i` runs `length - 1` down to `0`, high
    /// indices first.  `delta == 0` also lands here, where source and
    /// destination coincide and either order is correct.
    Descending,
}

/// Emit one arm of `ll_arraymove`'s element loop: a condition block testing
/// the induction variable and a body block copying
/// `array[source_start + i]` into `array[dest_start + i]` before stepping
/// it.  Returns the condition block, which is the arm's entry.
///
/// Both arms carry `(array, source_start, dest_start, length, i)` and differ
/// only in their loop bound and their step.
fn build_ll_arraymove_arm(
    returnblock: &BlockRef,
    items_ptr: &LowLevelType,
    item_lltype: &LowLevelType,
    direction: ArraymoveDirection,
) -> BlockRef {
    let array_c = variable_with_lltype("array", items_ptr.clone());
    let src_start_c = variable_with_lltype("source_start", LowLevelType::Signed);
    let dst_start_c = variable_with_lltype("dest_start", LowLevelType::Signed);
    let length_c = variable_with_lltype("length", LowLevelType::Signed);
    let i_c = variable_with_lltype("i", LowLevelType::Signed);
    let block_cond = Block::shared(vec![
        Hlvalue::Variable(array_c.clone()),
        Hlvalue::Variable(src_start_c.clone()),
        Hlvalue::Variable(dst_start_c.clone()),
        Hlvalue::Variable(length_c.clone()),
        Hlvalue::Variable(i_c.clone()),
    ]);

    let array_b = variable_with_lltype("array", items_ptr.clone());
    let src_start_b = variable_with_lltype("source_start", LowLevelType::Signed);
    let dst_start_b = variable_with_lltype("dest_start", LowLevelType::Signed);
    let length_b = variable_with_lltype("length", LowLevelType::Signed);
    let i_b = variable_with_lltype("i", LowLevelType::Signed);
    let block_body = Block::shared(vec![
        Hlvalue::Variable(array_b.clone()),
        Hlvalue::Variable(src_start_b.clone()),
        Hlvalue::Variable(dst_start_b.clone()),
        Hlvalue::Variable(length_b.clone()),
        Hlvalue::Variable(i_b.clone()),
    ]);

    let (bound_opname, bound_rhs) = match direction {
        ArraymoveDirection::Ascending => ("int_lt", Hlvalue::Variable(length_c.clone())),
        ArraymoveDirection::Descending => ("int_ge", signed_const(0)),
    };
    let cond = variable_with_lltype("cond", LowLevelType::Bool);
    block_cond.borrow_mut().operations.push(SpaceOperation::new(
        bound_opname,
        vec![Hlvalue::Variable(i_c.clone()), bound_rhs],
        Hlvalue::Variable(cond.clone()),
    ));
    block_cond.borrow_mut().exitswitch = Some(Hlvalue::Variable(cond));
    block_cond.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(array_c),
                Hlvalue::Variable(src_start_c),
                Hlvalue::Variable(dst_start_c),
                Hlvalue::Variable(length_c),
                Hlvalue::Variable(i_c),
            ],
            Some(block_body.clone()),
            Some(bool_const(true)),
        )
        .into_ref(),
        Link::new(
            vec![none_void_const()],
            Some(returnblock.clone()),
            Some(bool_const(false)),
        )
        .into_ref(),
    ]);

    let source_index = variable_with_lltype("source_index", LowLevelType::Signed);
    block_body.borrow_mut().operations.push(SpaceOperation::new(
        "int_add",
        vec![
            Hlvalue::Variable(src_start_b.clone()),
            Hlvalue::Variable(i_b.clone()),
        ],
        Hlvalue::Variable(source_index.clone()),
    ));
    let dest_index = variable_with_lltype("dest_index", LowLevelType::Signed);
    block_body.borrow_mut().operations.push(SpaceOperation::new(
        "int_add",
        vec![
            Hlvalue::Variable(dst_start_b.clone()),
            Hlvalue::Variable(i_b.clone()),
        ],
        Hlvalue::Variable(dest_index.clone()),
    ));
    let item = variable_with_lltype("item", item_lltype.clone());
    block_body.borrow_mut().operations.push(SpaceOperation::new(
        "getarrayitem",
        vec![
            Hlvalue::Variable(array_b.clone()),
            Hlvalue::Variable(source_index),
        ],
        Hlvalue::Variable(item.clone()),
    ));
    let store_void = variable_with_lltype("store", LowLevelType::Void);
    block_body.borrow_mut().operations.push(SpaceOperation::new(
        "setarrayitem",
        vec![
            Hlvalue::Variable(array_b.clone()),
            Hlvalue::Variable(dest_index),
            Hlvalue::Variable(item),
        ],
        Hlvalue::Variable(store_void),
    ));
    let step_opname = match direction {
        ArraymoveDirection::Ascending => "int_add",
        ArraymoveDirection::Descending => "int_sub",
    };
    let i_next = variable_with_lltype("i", LowLevelType::Signed);
    block_body.borrow_mut().operations.push(SpaceOperation::new(
        step_opname,
        vec![Hlvalue::Variable(i_b), signed_const(1)],
        Hlvalue::Variable(i_next.clone()),
    ));
    block_body.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(array_b),
                Hlvalue::Variable(src_start_b),
                Hlvalue::Variable(dst_start_b),
                Hlvalue::Variable(length_b),
                Hlvalue::Variable(i_next),
            ],
            Some(block_cond.clone()),
            None,
        )
        .into_ref(),
    ]);

    block_cond
}

/// Synthesise `rgc.ll_arraymove` (`rpython/rlib/rgc.py`, `ll_arraymove`)
/// with the upstream four-argument shape.
///
/// Upstream's manual-loop path picks its direction from the sign of `delta`
/// at runtime:
///
/// ```python
/// delta = dest_start - source_start
/// if delta < 0:
///     i = source_start
///     stop = source_start + length
///     while i < stop:
///         copy_item(array, array, i, i + delta)
///         i += 1
/// elif delta > 0:
///     i = source_start + length
///     while i > source_start:
///         i -= 1
///         copy_item(array, array, i, i + delta)
/// ```
///
/// The emitted loops rebase that induction variable to zero — `i` runs over
/// `0..length` and both ends are offset — instead of carrying `delta` and
/// `stop`.  The two are equal at every index; the rebase exists because the
/// caller reconstructed `(source_start, dest_start, length)` from MIR and
/// never materialised a `delta`.  Because the dispatch is a runtime test,
/// one helper serves both directions and the rtyper's
/// `(name, args, result)` helper cache cannot hand a right-move producer a
/// left-only loop.
///
/// Two parts of `ll_arraymove` are NOT emitted, and each is a named gap
/// rather than a simplification:
///
/// * The `length <= 1` head.  Upstream's own comment says it is there "to
///   ensure that we get a proper effectinfo.write_descrs_arrays", not for
///   speed.  The arms below reach that same effectinfo through their own
///   per-item `setarrayitem`, which upstream's memmove arm does not have.
///   The `list.ll_arraymove` oopspec this helper is marked with is what
///   `_handle_list_call` reads to emit OS_ARRAYMOVE; the same pairing
///   `ll_arraycopy` is still missing.
/// * The `must_split_gc_address_space()` dispatch and the
///   `raw_memmove_no_free` fast path it guards.  The body below IS
///   upstream's split-address-space branch, taken unconditionally.  That is
///   also the branch on which upstream does not emit
///   `gc_writebarrier_before_move`: the barrier sits on the `elif` that
///   guards the memmove, and here each per-item `setarrayitem` marks its
///   own card.  Emitting the barrier would only mean something alongside a
///   memmove arm for it to gate.
///
/// `rgc.ll_arraymove` over `items_ptr`. A resized list's items array is
/// `Ptr(GcArray(ITEM))`; a RustVec header's `ptr` is a nolength
/// `Ptr(Array(ITEM))` (`rust_vec_items_array_ptr_lltype`). The helper
/// cache keys on `(name, args, result)`, so the two layouts stay disjoint.
pub(crate) fn build_ll_arraymove_helper_graph_with_items_ptr(
    name: &str,
    item_lltype: LowLevelType,
    items_ptr: LowLevelType,
) -> Result<PyGraph, TyperError> {
    let array = variable_with_lltype("array", items_ptr.clone());
    let src_start = variable_with_lltype("source_start", LowLevelType::Signed);
    let dst_start = variable_with_lltype("dest_start", LowLevelType::Signed);
    let length = variable_with_lltype("length", LowLevelType::Signed);
    let startblock = Block::shared(vec![
        Hlvalue::Variable(array.clone()),
        Hlvalue::Variable(src_start.clone()),
        Hlvalue::Variable(dst_start.clone()),
        Hlvalue::Variable(length.clone()),
    ]);
    let return_var = variable_with_lltype("result", LowLevelType::Void);
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(return_var),
    );

    let ascending = build_ll_arraymove_arm(
        &graph.returnblock,
        &items_ptr,
        &item_lltype,
        ArraymoveDirection::Ascending,
    );
    let descending = build_ll_arraymove_arm(
        &graph.returnblock,
        &items_ptr,
        &item_lltype,
        ArraymoveDirection::Descending,
    );

    let delta = variable_with_lltype("delta", LowLevelType::Signed);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "int_sub",
        vec![
            Hlvalue::Variable(dst_start.clone()),
            Hlvalue::Variable(src_start.clone()),
        ],
        Hlvalue::Variable(delta.clone()),
    ));
    let goes_up = variable_with_lltype("goes_up", LowLevelType::Bool);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "int_lt",
        vec![Hlvalue::Variable(delta), signed_const(0)],
        Hlvalue::Variable(goes_up.clone()),
    ));
    // The descending arm enters at `length - 1`.  Its start index is
    // computed here because exit links carry arguments, not operations.
    let last_index = variable_with_lltype("last_index", LowLevelType::Signed);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "int_sub",
        vec![Hlvalue::Variable(length.clone()), signed_const(1)],
        Hlvalue::Variable(last_index.clone()),
    ));
    startblock.borrow_mut().exitswitch = Some(Hlvalue::Variable(goes_up));
    startblock.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(array.clone()),
                Hlvalue::Variable(src_start.clone()),
                Hlvalue::Variable(dst_start.clone()),
                Hlvalue::Variable(length.clone()),
                signed_const(0),
            ],
            Some(ascending),
            Some(bool_const(true)),
        )
        .into_ref(),
        Link::new(
            vec![
                Hlvalue::Variable(array),
                Hlvalue::Variable(src_start),
                Hlvalue::Variable(dst_start),
                Hlvalue::Variable(length),
                Hlvalue::Variable(last_index),
            ],
            Some(descending),
            Some(bool_const(false)),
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
        vec![
            "array".to_string(),
            "source_start".to_string(),
            "dest_start".to_string(),
            "length".to_string(),
        ],
        func,
    ))
}

/// Synthesise `_ll_list_resize_hint_really` (`lltypesystem/rlist.py`
/// `_ll_list_resize_hint_really`). This graph is the original body.
/// `look_inside_iff` (`rlib/jit.py`) wraps it: `unroll_safe(func)` then
/// `specialize:call_location`.
///
/// ```python
/// def _ll_list_resize_hint_really(l, newsize, overallocate):
///     if newsize <= 0:
///         ll_assert(newsize == 0, "negative list length")
///         l.length = 0
///         l.items = _ll_new_empty_item_array(typeOf(l).TO)
///         return
///     elif overallocate:
///         if newsize < 9:
///             some = 3
///         else:
///             some = 6
///         some += newsize >> 3
///         new_allocated = newsize + some
///     else:
///         new_allocated = newsize
///     items = l.items
///     newitems = malloc(typeOf(l).TO.items.TO, new_allocated)
///     before_len = l.length
///     if before_len:
///         if before_len < newsize:
///             p = before_len
///         else:
///             p = newsize
///         rgc.ll_arraycopy(items, newitems, 0, 0, p)
///     l.items = newitems
/// ```
///
/// `_ll_new_empty_item_array` with `INITIAL_EMPTY_LIST_ALLOCATION == 0`
/// is `_ll_prebuilt_empty_array` (`specialize:memo`): a Constant
/// immortal empty GcArray. `rgc.ll_arraycopy(..., 0, 0, p)` is
/// the start=0 [`build_ll_arraycopy_helper_graph`] callee.
pub(crate) fn build_ll_list_resize_hint_really_helper_graph(
    rtyper: &RPythonTyper,
    name: &str,
    ptr_lltype: LowLevelType,
    item_lltype: LowLevelType,
    arraycopy_fn: Constant,
) -> Result<PyGraph, TyperError> {
    use crate::translator::rtyper::rmodel::{gc_flavor_const, lowlevel_type_const};

    let items_ptr = items_array_ptr_lltype(&item_lltype);
    let array_type = LowLevelType::Array(Box::new(Array::gc(item_lltype)));

    let l_arg = variable_with_lltype("l", ptr_lltype.clone());
    let newsize_arg = variable_with_lltype("newsize", LowLevelType::Signed);
    let overallocate_arg = variable_with_lltype("overallocate", LowLevelType::Bool);
    let startblock = Block::shared(vec![
        Hlvalue::Variable(l_arg.clone()),
        Hlvalue::Variable(newsize_arg.clone()),
        Hlvalue::Variable(overallocate_arg.clone()),
    ]);
    let return_var = variable_with_lltype("result", LowLevelType::Void);
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(return_var),
    );

    let l_reset = variable_with_lltype("l", ptr_lltype.clone());
    let newsize_reset = variable_with_lltype("newsize", LowLevelType::Signed);
    let block_reset = Block::shared(vec![
        Hlvalue::Variable(l_reset.clone()),
        Hlvalue::Variable(newsize_reset.clone()),
    ]);

    let l_over = variable_with_lltype("l", ptr_lltype.clone());
    let newsize_over = variable_with_lltype("newsize", LowLevelType::Signed);
    let overallocate_over = variable_with_lltype("overallocate", LowLevelType::Bool);
    let block_over = Block::shared(vec![
        Hlvalue::Variable(l_over.clone()),
        Hlvalue::Variable(newsize_over.clone()),
        Hlvalue::Variable(overallocate_over.clone()),
    ]);

    let l_some = variable_with_lltype("l", ptr_lltype.clone());
    let newsize_some = variable_with_lltype("newsize", LowLevelType::Signed);
    let block_some = Block::shared(vec![
        Hlvalue::Variable(l_some.clone()),
        Hlvalue::Variable(newsize_some.clone()),
    ]);

    let l_add = variable_with_lltype("l", ptr_lltype.clone());
    let newsize_add = variable_with_lltype("newsize", LowLevelType::Signed);
    let some_base = variable_with_lltype("some_base", LowLevelType::Signed);
    let block_add = Block::shared(vec![
        Hlvalue::Variable(l_add.clone()),
        Hlvalue::Variable(newsize_add.clone()),
        Hlvalue::Variable(some_base.clone()),
    ]);

    let l_malloc = variable_with_lltype("l", ptr_lltype.clone());
    let newsize_malloc = variable_with_lltype("newsize", LowLevelType::Signed);
    let new_allocated = variable_with_lltype("new_allocated", LowLevelType::Signed);
    let block_malloc = Block::shared(vec![
        Hlvalue::Variable(l_malloc.clone()),
        Hlvalue::Variable(newsize_malloc.clone()),
        Hlvalue::Variable(new_allocated.clone()),
    ]);

    let l_min = variable_with_lltype("l", ptr_lltype.clone());
    let newsize_min = variable_with_lltype("newsize", LowLevelType::Signed);
    let items_min = variable_with_lltype("items", items_ptr.clone());
    let newitems_min = variable_with_lltype("newitems", items_ptr.clone());
    let before_len_min = variable_with_lltype("before_len", LowLevelType::Signed);
    let block_min = Block::shared(vec![
        Hlvalue::Variable(l_min.clone()),
        Hlvalue::Variable(newsize_min.clone()),
        Hlvalue::Variable(items_min.clone()),
        Hlvalue::Variable(newitems_min.clone()),
        Hlvalue::Variable(before_len_min.clone()),
    ]);

    let l_copy = variable_with_lltype("l", ptr_lltype.clone());
    let items_copy = variable_with_lltype("items", items_ptr.clone());
    let newitems_copy = variable_with_lltype("newitems", items_ptr.clone());
    let p_copy = variable_with_lltype("p", LowLevelType::Signed);
    let block_copy = Block::shared(vec![
        Hlvalue::Variable(l_copy.clone()),
        Hlvalue::Variable(items_copy.clone()),
        Hlvalue::Variable(newitems_copy.clone()),
        Hlvalue::Variable(p_copy.clone()),
    ]);

    let l_set = variable_with_lltype("l", ptr_lltype.clone());
    let newitems_set = variable_with_lltype("newitems", items_ptr.clone());
    let block_set = Block::shared(vec![
        Hlvalue::Variable(l_set.clone()),
        Hlvalue::Variable(newitems_set.clone()),
    ]);

    // start: if newsize <= 0: reset; else overallocate dispatch.
    let le0 = variable_with_lltype("le0", LowLevelType::Bool);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "int_le",
        vec![Hlvalue::Variable(newsize_arg.clone()), signed_const(0)],
        Hlvalue::Variable(le0.clone()),
    ));
    startblock.borrow_mut().exitswitch = Some(Hlvalue::Variable(le0));
    startblock.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(l_arg.clone()),
                Hlvalue::Variable(newsize_arg.clone()),
            ],
            Some(block_reset.clone()),
            Some(bool_const(true)),
        )
        .into_ref(),
        Link::new(
            vec![
                Hlvalue::Variable(l_arg),
                Hlvalue::Variable(newsize_arg),
                Hlvalue::Variable(overallocate_arg),
            ],
            Some(block_over.clone()),
            Some(bool_const(false)),
        )
        .into_ref(),
    ]);

    // reset: ll_assert(newsize == 0); l.length = 0;
    // l.items = _ll_new_empty_item_array (prebuilt empty array).
    let eq0 = variable_with_lltype("eq0", LowLevelType::Bool);
    block_reset
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "int_eq",
            vec![Hlvalue::Variable(newsize_reset), signed_const(0)],
            Hlvalue::Variable(eq0.clone()),
        ));
    block_reset
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "debug_assert",
            vec![
                Hlvalue::Variable(eq0),
                constant_with_lltype(
                    ConstValue::byte_str("negative list length"),
                    LowLevelType::Void,
                ),
            ],
            Hlvalue::Variable(variable_with_lltype("v", LowLevelType::Void)),
        ));
    block_reset
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "setfield",
            vec![
                Hlvalue::Variable(l_reset.clone()),
                void_field_const("length"),
                signed_const(0),
            ],
            Hlvalue::Variable(variable_with_lltype("v", LowLevelType::Void)),
        ));
    let annotator = rtyper
        .annotator
        .upgrade()
        .ok_or_else(|| TyperError::message("RPythonTyper.annotator weak reference dropped"))?;
    let empty_items = crate::translator::rtyper::lltypesystem::rlist::_ll_new_empty_item_array(
        &annotator.bookkeeper,
        &array_type,
    )?;
    block_reset
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "setfield",
            vec![
                Hlvalue::Variable(l_reset),
                void_field_const("items"),
                Hlvalue::Constant(Constant::with_concretetype(
                    ConstValue::LLPtr(Box::new(empty_items)),
                    items_ptr.clone(),
                )),
            ],
            Hlvalue::Variable(variable_with_lltype("v", LowLevelType::Void)),
        ));
    block_reset.closeblock(vec![
        Link::new(
            vec![none_void_const()],
            Some(graph.returnblock.clone()),
            None,
        )
        .into_ref(),
    ]);

    // elif overallocate: some-choice; else new_allocated = newsize.
    block_over.borrow_mut().exitswitch = Some(Hlvalue::Variable(overallocate_over));
    block_over.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(l_over.clone()),
                Hlvalue::Variable(newsize_over.clone()),
            ],
            Some(block_some.clone()),
            Some(bool_const(true)),
        )
        .into_ref(),
        Link::new(
            vec![
                Hlvalue::Variable(l_over),
                Hlvalue::Variable(newsize_over.clone()),
                Hlvalue::Variable(newsize_over),
            ],
            Some(block_malloc.clone()),
            Some(bool_const(false)),
        )
        .into_ref(),
    ]);

    // some = 3 if newsize < 9 else 6.
    let small = variable_with_lltype("small", LowLevelType::Bool);
    block_some.borrow_mut().operations.push(SpaceOperation::new(
        "int_lt",
        vec![Hlvalue::Variable(newsize_some.clone()), signed_const(9)],
        Hlvalue::Variable(small.clone()),
    ));
    block_some.borrow_mut().exitswitch = Some(Hlvalue::Variable(small));
    block_some.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(l_some.clone()),
                Hlvalue::Variable(newsize_some.clone()),
                signed_const(3),
            ],
            Some(block_add.clone()),
            Some(bool_const(true)),
        )
        .into_ref(),
        Link::new(
            vec![
                Hlvalue::Variable(l_some),
                Hlvalue::Variable(newsize_some),
                signed_const(6),
            ],
            Some(block_add.clone()),
            Some(bool_const(false)),
        )
        .into_ref(),
    ]);

    // some += newsize >> 3; new_allocated = newsize + some.
    let shifted = variable_with_lltype("shifted", LowLevelType::Signed);
    block_add.borrow_mut().operations.push(SpaceOperation::new(
        "int_rshift",
        vec![Hlvalue::Variable(newsize_add.clone()), signed_const(3)],
        Hlvalue::Variable(shifted.clone()),
    ));
    let some = variable_with_lltype("some", LowLevelType::Signed);
    block_add.borrow_mut().operations.push(SpaceOperation::new(
        "int_add",
        vec![Hlvalue::Variable(some_base), Hlvalue::Variable(shifted)],
        Hlvalue::Variable(some.clone()),
    ));
    let new_allocated_add = variable_with_lltype("new_allocated", LowLevelType::Signed);
    block_add.borrow_mut().operations.push(SpaceOperation::new(
        "int_add",
        vec![
            Hlvalue::Variable(newsize_add.clone()),
            Hlvalue::Variable(some),
        ],
        Hlvalue::Variable(new_allocated_add.clone()),
    ));
    block_add.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(l_add),
                Hlvalue::Variable(newsize_add),
                Hlvalue::Variable(new_allocated_add),
            ],
            Some(block_malloc.clone()),
            None,
        )
        .into_ref(),
    ]);

    // items = l.items; newitems = malloc(...); before_len = l.length.
    let items = variable_with_lltype("items", items_ptr.clone());
    block_malloc
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "getfield",
            vec![
                Hlvalue::Variable(l_malloc.clone()),
                void_field_const("items"),
            ],
            Hlvalue::Variable(items.clone()),
        ));
    let newitems = variable_with_lltype("newitems", items_ptr);
    block_malloc
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "malloc_varsize",
            vec![
                lowlevel_type_const(array_type),
                gc_flavor_const()?,
                Hlvalue::Variable(new_allocated),
            ],
            Hlvalue::Variable(newitems.clone()),
        ));
    let before_len = variable_with_lltype("before_len", LowLevelType::Signed);
    block_malloc
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "getfield",
            vec![
                Hlvalue::Variable(l_malloc.clone()),
                void_field_const("length"),
            ],
            Hlvalue::Variable(before_len.clone()),
        ));
    let nonempty = variable_with_lltype("nonempty", LowLevelType::Bool);
    block_malloc
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "int_is_true",
            vec![Hlvalue::Variable(before_len.clone())],
            Hlvalue::Variable(nonempty.clone()),
        ));
    block_malloc.borrow_mut().exitswitch = Some(Hlvalue::Variable(nonempty));
    block_malloc.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(l_malloc.clone()),
                Hlvalue::Variable(newsize_malloc),
                Hlvalue::Variable(items),
                Hlvalue::Variable(newitems.clone()),
                Hlvalue::Variable(before_len),
            ],
            Some(block_min.clone()),
            Some(bool_const(true)),
        )
        .into_ref(),
        Link::new(
            vec![Hlvalue::Variable(l_malloc), Hlvalue::Variable(newitems)],
            Some(block_set.clone()),
            Some(bool_const(false)),
        )
        .into_ref(),
    ]);

    // p = before_len if before_len < newsize else newsize.
    let lt = variable_with_lltype("lt", LowLevelType::Bool);
    block_min.borrow_mut().operations.push(SpaceOperation::new(
        "int_lt",
        vec![
            Hlvalue::Variable(before_len_min.clone()),
            Hlvalue::Variable(newsize_min.clone()),
        ],
        Hlvalue::Variable(lt.clone()),
    ));
    block_min.borrow_mut().exitswitch = Some(Hlvalue::Variable(lt));
    block_min.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(l_min.clone()),
                Hlvalue::Variable(items_min.clone()),
                Hlvalue::Variable(newitems_min.clone()),
                Hlvalue::Variable(before_len_min),
            ],
            Some(block_copy.clone()),
            Some(bool_const(true)),
        )
        .into_ref(),
        Link::new(
            vec![
                Hlvalue::Variable(l_min),
                Hlvalue::Variable(items_min),
                Hlvalue::Variable(newitems_min),
                Hlvalue::Variable(newsize_min),
            ],
            Some(block_copy.clone()),
            Some(bool_const(false)),
        )
        .into_ref(),
    ]);

    // rgc.ll_arraycopy(items, newitems, 0, 0, p).
    block_copy.borrow_mut().operations.push(SpaceOperation::new(
        "direct_call",
        vec![
            Hlvalue::Constant(arraycopy_fn),
            Hlvalue::Variable(items_copy),
            Hlvalue::Variable(newitems_copy.clone()),
            signed_const(0),
            signed_const(0),
            Hlvalue::Variable(p_copy),
        ],
        Hlvalue::Variable(variable_with_lltype("v", LowLevelType::Void)),
    ));
    block_copy.closeblock(vec![
        Link::new(
            vec![Hlvalue::Variable(l_copy), Hlvalue::Variable(newitems_copy)],
            Some(block_set.clone()),
            None,
        )
        .into_ref(),
    ]);

    // l.items = newitems.
    block_set.borrow_mut().operations.push(SpaceOperation::new(
        "setfield",
        vec![
            Hlvalue::Variable(l_set),
            void_field_const("items"),
            Hlvalue::Variable(newitems_set),
        ],
        Hlvalue::Variable(variable_with_lltype("v", LowLevelType::Void)),
    ));
    block_set.closeblock(vec![
        Link::new(
            vec![none_void_const()],
            Some(graph.returnblock.clone()),
            None,
        )
        .into_ref(),
    ]);

    let mut func = GraphFunc::new(
        name.to_string(),
        Constant::new(ConstValue::Dict(Default::default())),
    );
    // `look_inside_iff` (`rlib/jit.py`): `unroll_safe(func)` then
    // `func._annspecialcase_ = "specialize:call_location"`.
    func._jit_unroll_safe_ = true;
    func.annspecialcase = Some("specialize:call_location".to_string());
    graph.func = Some(func.clone());
    Ok(helper_pygraph_from_graph(
        graph,
        vec![
            "l".to_string(),
            "newsize".to_string(),
            "overallocate".to_string(),
        ],
        func,
    ))
}

/// `look_inside_iff`'s `@dont_look_inside` trampoline: one `direct_call`
/// of the original `_ll_list_resize_hint_really` (`rlib/jit.py`
/// `look_inside_iff`).
fn build_ll_list_resize_hint_really_trampoline_helper_graph(
    name: &str,
    ptr_lltype: LowLevelType,
    orig_fn: Constant,
) -> Result<PyGraph, TyperError> {
    let l_arg = variable_with_lltype("l", ptr_lltype);
    let newsize_arg = variable_with_lltype("newsize", LowLevelType::Signed);
    let overallocate_arg = variable_with_lltype("overallocate", LowLevelType::Bool);
    let startblock = Block::shared(vec![
        Hlvalue::Variable(l_arg.clone()),
        Hlvalue::Variable(newsize_arg.clone()),
        Hlvalue::Variable(overallocate_arg.clone()),
    ]);
    let return_var = variable_with_lltype("result", LowLevelType::Void);
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(return_var),
    );
    let res = variable_with_lltype("result", LowLevelType::Void);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "direct_call",
        vec![
            Hlvalue::Constant(orig_fn),
            Hlvalue::Variable(l_arg),
            Hlvalue::Variable(newsize_arg),
            Hlvalue::Variable(overallocate_arg),
        ],
        Hlvalue::Variable(res.clone()),
    ));
    startblock.closeblock(vec![
        Link::new(
            vec![Hlvalue::Variable(res)],
            Some(graph.returnblock.clone()),
            None,
        )
        .into_ref(),
    ]);
    let mut func = GraphFunc::new(
        name.to_string(),
        Constant::new(ConstValue::Dict(Default::default())),
    );
    // `@dont_look_inside` (`rlib/jit.py` `look_inside_iff`); the trampoline
    // also receives `specialize:call_location`.
    func._jit_look_inside_ = Some(false);
    func.annspecialcase = Some("specialize:call_location".to_string());
    graph.func = Some(func.clone());
    Ok(helper_pygraph_from_graph(
        graph,
        vec![
            "l".to_string(),
            "newsize".to_string(),
            "overallocate".to_string(),
        ],
        func,
    ))
}

/// `rlib/jit.py look_inside_iff` wrapper around
/// `_ll_list_resize_hint_really`:
///
/// ```python
/// def f(l, newsize, overallocate):
///     if not we_are_jitted() or (
///         isconstant(len(l.items)) and isconstant(newsize)
///     ):
///         return orig(l, newsize, overallocate)
///     else:
///         return trampoline(l, newsize, overallocate)
/// ```
///
/// `we_are_jitted` is the `SpecTag` exitswitch (true link first, matching
/// [`build_ll_alloc_and_set_look_inside_iff_helper_graph`]). The predicate
/// short-circuits: `isconstant(len(l.items))` false goes to the trampoline,
/// true checks `isconstant(newsize)`.
fn build_ll_list_resize_hint_really_look_inside_iff_helper_graph(
    name: &str,
    ptr_lltype: LowLevelType,
    item_lltype: LowLevelType,
    orig_fn: Constant,
    trampoline_fn: Constant,
    isconstant_fn: Constant,
) -> Result<PyGraph, TyperError> {
    let items_ptr = items_array_ptr_lltype(&item_lltype);

    let l_arg = variable_with_lltype("l", ptr_lltype.clone());
    let newsize_arg = variable_with_lltype("newsize", LowLevelType::Signed);
    let overallocate_arg = variable_with_lltype("overallocate", LowLevelType::Bool);
    let startblock = Block::shared(vec![
        Hlvalue::Variable(l_arg.clone()),
        Hlvalue::Variable(newsize_arg.clone()),
        Hlvalue::Variable(overallocate_arg.clone()),
    ]);
    let return_var = variable_with_lltype("result", LowLevelType::Void);
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(return_var),
    );

    let orig_l = variable_with_lltype("l", ptr_lltype.clone());
    let orig_newsize = variable_with_lltype("newsize", LowLevelType::Signed);
    let orig_over = variable_with_lltype("overallocate", LowLevelType::Bool);
    let block_orig = Block::shared(vec![
        Hlvalue::Variable(orig_l.clone()),
        Hlvalue::Variable(orig_newsize.clone()),
        Hlvalue::Variable(orig_over.clone()),
    ]);
    let orig_res = variable_with_lltype("result", LowLevelType::Void);
    block_orig.borrow_mut().operations.push(SpaceOperation::new(
        "direct_call",
        vec![
            Hlvalue::Constant(orig_fn),
            Hlvalue::Variable(orig_l),
            Hlvalue::Variable(orig_newsize),
            Hlvalue::Variable(orig_over),
        ],
        Hlvalue::Variable(orig_res.clone()),
    ));
    block_orig.closeblock(vec![
        Link::new(
            vec![Hlvalue::Variable(orig_res)],
            Some(graph.returnblock.clone()),
            None,
        )
        .into_ref(),
    ]);

    let tr_l = variable_with_lltype("l", ptr_lltype.clone());
    let tr_newsize = variable_with_lltype("newsize", LowLevelType::Signed);
    let tr_over = variable_with_lltype("overallocate", LowLevelType::Bool);
    let block_tramp = Block::shared(vec![
        Hlvalue::Variable(tr_l.clone()),
        Hlvalue::Variable(tr_newsize.clone()),
        Hlvalue::Variable(tr_over.clone()),
    ]);
    let tr_res = variable_with_lltype("result", LowLevelType::Void);
    block_tramp
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "direct_call",
            vec![
                Hlvalue::Constant(trampoline_fn),
                Hlvalue::Variable(tr_l),
                Hlvalue::Variable(tr_newsize),
                Hlvalue::Variable(tr_over),
            ],
            Hlvalue::Variable(tr_res.clone()),
        ));
    block_tramp.closeblock(vec![
        Link::new(
            vec![Hlvalue::Variable(tr_res)],
            Some(graph.returnblock.clone()),
            None,
        )
        .into_ref(),
    ]);

    let ns_l = variable_with_lltype("l", ptr_lltype.clone());
    let ns_newsize = variable_with_lltype("newsize", LowLevelType::Signed);
    let ns_over = variable_with_lltype("overallocate", LowLevelType::Bool);
    let block_ns = Block::shared(vec![
        Hlvalue::Variable(ns_l.clone()),
        Hlvalue::Variable(ns_newsize.clone()),
        Hlvalue::Variable(ns_over.clone()),
    ]);
    let is_const_ns = variable_with_lltype("is_constant", LowLevelType::Bool);
    block_ns.borrow_mut().operations.push(SpaceOperation::new(
        "direct_call",
        vec![
            Hlvalue::Constant(isconstant_fn.clone()),
            Hlvalue::Variable(ns_newsize.clone()),
        ],
        Hlvalue::Variable(is_const_ns.clone()),
    ));
    block_ns.borrow_mut().exitswitch = Some(Hlvalue::Variable(is_const_ns));
    block_ns.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(ns_l.clone()),
                Hlvalue::Variable(ns_newsize.clone()),
                Hlvalue::Variable(ns_over.clone()),
            ],
            Some(block_orig.clone()),
            Some(bool_const(true)),
        )
        .into_ref(),
        Link::new(
            vec![
                Hlvalue::Variable(ns_l),
                Hlvalue::Variable(ns_newsize),
                Hlvalue::Variable(ns_over),
            ],
            Some(block_tramp.clone()),
            Some(bool_const(false)),
        )
        .into_ref(),
    ]);

    let pred_l = variable_with_lltype("l", ptr_lltype.clone());
    let pred_newsize = variable_with_lltype("newsize", LowLevelType::Signed);
    let pred_over = variable_with_lltype("overallocate", LowLevelType::Bool);
    let block_pred = Block::shared(vec![
        Hlvalue::Variable(pred_l.clone()),
        Hlvalue::Variable(pred_newsize.clone()),
        Hlvalue::Variable(pred_over.clone()),
    ]);
    let items = variable_with_lltype("items", items_ptr);
    block_pred.borrow_mut().operations.push(SpaceOperation::new(
        "getfield",
        vec![Hlvalue::Variable(pred_l.clone()), void_field_const("items")],
        Hlvalue::Variable(items.clone()),
    ));
    let allocated = variable_with_lltype("allocated", LowLevelType::Signed);
    block_pred.borrow_mut().operations.push(SpaceOperation::new(
        "getarraysize",
        vec![Hlvalue::Variable(items)],
        Hlvalue::Variable(allocated.clone()),
    ));
    let is_const_len = variable_with_lltype("is_constant", LowLevelType::Bool);
    block_pred.borrow_mut().operations.push(SpaceOperation::new(
        "direct_call",
        vec![
            Hlvalue::Constant(isconstant_fn),
            Hlvalue::Variable(allocated),
        ],
        Hlvalue::Variable(is_const_len.clone()),
    ));
    block_pred.borrow_mut().exitswitch = Some(Hlvalue::Variable(is_const_len));
    block_pred.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(pred_l.clone()),
                Hlvalue::Variable(pred_newsize.clone()),
                Hlvalue::Variable(pred_over.clone()),
            ],
            Some(block_ns),
            Some(bool_const(true)),
        )
        .into_ref(),
        Link::new(
            vec![
                Hlvalue::Variable(pred_l),
                Hlvalue::Variable(pred_newsize),
                Hlvalue::Variable(pred_over),
            ],
            Some(block_tramp),
            Some(bool_const(false)),
        )
        .into_ref(),
    ]);

    startblock.borrow_mut().exitswitch = Some(Hlvalue::Constant(Constant::with_concretetype(
        ConstValue::SpecTag(WE_ARE_JITTED_TAG_ID),
        LowLevelType::Bool,
    )));
    startblock.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(l_arg.clone()),
                Hlvalue::Variable(newsize_arg.clone()),
                Hlvalue::Variable(overallocate_arg.clone()),
            ],
            Some(block_pred),
            Some(bool_const(true)),
        )
        .into_ref(),
        Link::new(
            vec![
                Hlvalue::Variable(l_arg),
                Hlvalue::Variable(newsize_arg),
                Hlvalue::Variable(overallocate_arg),
            ],
            Some(block_orig),
            Some(bool_const(false)),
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
        vec![
            "l".to_string(),
            "newsize".to_string(),
            "overallocate".to_string(),
        ],
        func,
    ))
}

/// Mint `_ll_list_resize_hint_really` through `look_inside_iff`
/// (`rlib/jit.py`): original body, `dont_look_inside` trampoline,
/// shared `isconstant` helper, and the wrapper. Returns the wrapper
/// (the Python identifier after decoration) and the `isconstant` helper.
fn mint_ll_list_resize_hint_really_family(
    rtyper: &RPythonTyper,
    ptr_lltype: LowLevelType,
    item_lltype: LowLevelType,
    arraycopy: &LowLevelFunction,
) -> Result<(LowLevelFunction, LowLevelFunction), TyperError> {
    let hint_args = vec![ptr_lltype.clone(), LowLevelType::Signed, LowLevelType::Bool];
    let orig = {
        let ptr = ptr_lltype.clone();
        let item = item_lltype.clone();
        let arraycopy_fn = sub_helper_funcptr_constant(rtyper, arraycopy)?;
        rtyper.lowlevel_helper_function_with_builder(
            "_ll_list_resize_hint_really".to_string(),
            hint_args.clone(),
            LowLevelType::Void,
            move |rtyper, _a, _res| {
                build_ll_list_resize_hint_really_helper_graph(
                    rtyper,
                    "_ll_list_resize_hint_really",
                    ptr,
                    item,
                    arraycopy_fn,
                )
            },
        )?
    };
    let trampoline = {
        let ptr = ptr_lltype.clone();
        let orig_fn = sub_helper_funcptr_constant(rtyper, &orig)?;
        rtyper.lowlevel_helper_function_with_builder(
            "_ll_list_resize_hint_really_trampoline".to_string(),
            hint_args.clone(),
            LowLevelType::Void,
            move |_r, _a, _res| {
                build_ll_list_resize_hint_really_trampoline_helper_graph(
                    "_ll_list_resize_hint_really_trampoline",
                    ptr,
                    orig_fn,
                )
            },
        )?
    };
    let isconstant = rtyper.lowlevel_helper_function_with_builder(
        "_ll_alloc_and_set_isconstant".to_string(),
        vec![LowLevelType::Signed],
        LowLevelType::Bool,
        |rtyper, _a, _res| {
            build_ll_alloc_and_set_isconstant_helper_graph(rtyper, "_ll_alloc_and_set_isconstant")
        },
    )?;
    let orig_fn = sub_helper_funcptr_constant(rtyper, &orig)?;
    let trampoline_fn = sub_helper_funcptr_constant(rtyper, &trampoline)?;
    let isconstant_fn = sub_helper_funcptr_constant(rtyper, &isconstant)?;
    let wrapper = {
        let ptr = ptr_lltype;
        let item = item_lltype;
        rtyper.lowlevel_helper_function_with_builder(
            "_ll_list_resize_hint_really_look_inside_iff".to_string(),
            hint_args,
            LowLevelType::Void,
            move |_r, _a, _res| {
                build_ll_list_resize_hint_really_look_inside_iff_helper_graph(
                    "_ll_list_resize_hint_really_look_inside_iff",
                    ptr,
                    item,
                    orig_fn,
                    trampoline_fn,
                    isconstant_fn,
                )
            },
        )?
    };
    Ok((wrapper, isconstant))
}

/// `_ll_list_resize_ge` / `_ll_list_resize_le` (`lltypesystem/rlist.py`).
/// The CFG is the same; `cond` and `overallocate` differ.
#[derive(Clone, Copy, Debug)]
enum ListResizeBound {
    /// `cond = len(l.items) < newsize`; `overallocate=True`.
    Ge,
    /// `cond = newsize < (len(l.items) >> 1) - 5`; `overallocate=False`.
    Le,
}

impl ListResizeBound {
    fn overallocate(self) -> bool {
        matches!(self, ListResizeBound::Ge)
    }
}

/// Synthesise `_ll_list_resize_ge` (`lltypesystem/rlist.py`
/// `_ll_list_resize_ge`):
///
/// ```python
/// def _ll_list_resize_ge(l, newsize):
///     cond = len(l.items) < newsize
///     if jit.isconstant(len(l.items)) and jit.isconstant(newsize):
///         if cond:
///             _ll_list_resize_hint_really(l, newsize, True)
///     else:
///         jit.conditional_call(cond,
///                              _ll_list_resize_hint_really, l, newsize, True)
///     l.length = newsize
/// ```
///
/// `jit.conditional_call` is `_always_inline_ = 'try'` (`jit.py
/// conditional_call`), so the non-constant arm is the inlined
/// `we_are_jitted()` switch: true → `jit_conditional_call`; false →
/// `if cond: direct_call`. The constant-size arm `direct_call`s the
/// same `_ll_list_resize_hint_really` (`look_inside_iff` wrapper).
fn build_ll_list_resize_ge_graph(
    name: &str,
    ptr_lltype: LowLevelType,
    item_lltype: LowLevelType,
    hint_really_fn: Constant,
    isconstant_fn: Constant,
) -> Result<PyGraph, TyperError> {
    build_ll_list_resize_bound_graph(
        name,
        ptr_lltype,
        item_lltype,
        hint_really_fn,
        isconstant_fn,
        ListResizeBound::Ge,
    )
}

fn build_ll_list_resize_le_graph(
    name: &str,
    ptr_lltype: LowLevelType,
    item_lltype: LowLevelType,
    hint_really_fn: Constant,
    isconstant_fn: Constant,
) -> Result<PyGraph, TyperError> {
    build_ll_list_resize_bound_graph(
        name,
        ptr_lltype,
        item_lltype,
        hint_really_fn,
        isconstant_fn,
        ListResizeBound::Le,
    )
}

fn build_ll_list_resize_bound_graph(
    name: &str,
    ptr_lltype: LowLevelType,
    item_lltype: LowLevelType,
    hint_really_fn: Constant,
    isconstant_fn: Constant,
    bound: ListResizeBound,
) -> Result<PyGraph, TyperError> {
    let items_ptr = items_array_ptr_lltype(&item_lltype);
    let overallocate = bool_const(bound.overallocate());

    let l_arg = variable_with_lltype("l", ptr_lltype.clone());
    let newsize_arg = variable_with_lltype("newsize", LowLevelType::Signed);
    let startblock = Block::shared(vec![
        Hlvalue::Variable(l_arg.clone()),
        Hlvalue::Variable(newsize_arg.clone()),
    ]);
    let return_var = variable_with_lltype("result", LowLevelType::Void);
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(return_var),
    );

    let l_ns = variable_with_lltype("l", ptr_lltype.clone());
    let newsize_ns = variable_with_lltype("newsize", LowLevelType::Signed);
    let cond_ns = variable_with_lltype("cond", LowLevelType::Bool);
    let block_ns = Block::shared(vec![
        Hlvalue::Variable(l_ns.clone()),
        Hlvalue::Variable(newsize_ns.clone()),
        Hlvalue::Variable(cond_ns.clone()),
    ]);

    let l_const = variable_with_lltype("l", ptr_lltype.clone());
    let newsize_const = variable_with_lltype("newsize", LowLevelType::Signed);
    let cond_const = variable_with_lltype("cond", LowLevelType::Bool);
    let block_const = Block::shared(vec![
        Hlvalue::Variable(l_const.clone()),
        Hlvalue::Variable(newsize_const.clone()),
        Hlvalue::Variable(cond_const.clone()),
    ]);

    let l_direct = variable_with_lltype("l", ptr_lltype.clone());
    let newsize_direct = variable_with_lltype("newsize", LowLevelType::Signed);
    let block_direct = Block::shared(vec![
        Hlvalue::Variable(l_direct.clone()),
        Hlvalue::Variable(newsize_direct.clone()),
    ]);

    let l_condcall = variable_with_lltype("l", ptr_lltype.clone());
    let newsize_condcall = variable_with_lltype("newsize", LowLevelType::Signed);
    let cond_condcall = variable_with_lltype("cond", LowLevelType::Bool);
    let block_condcall = Block::shared(vec![
        Hlvalue::Variable(l_condcall.clone()),
        Hlvalue::Variable(newsize_condcall.clone()),
        Hlvalue::Variable(cond_condcall.clone()),
    ]);

    let l_tail = variable_with_lltype("l", ptr_lltype.clone());
    let newsize_tail = variable_with_lltype("newsize", LowLevelType::Signed);
    let block_tail = Block::shared(vec![
        Hlvalue::Variable(l_tail.clone()),
        Hlvalue::Variable(newsize_tail.clone()),
    ]);

    // ge: cond = len(l.items) < newsize
    // le: cond = newsize < (len(l.items) >> 1) - 5
    // then isconstant(len(l.items)).
    let items0 = variable_with_lltype("items", items_ptr);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "getfield",
        vec![Hlvalue::Variable(l_arg.clone()), void_field_const("items")],
        Hlvalue::Variable(items0.clone()),
    ));
    let allocated = variable_with_lltype("allocated", LowLevelType::Signed);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "getarraysize",
        vec![Hlvalue::Variable(items0)],
        Hlvalue::Variable(allocated.clone()),
    ));
    let cond = variable_with_lltype("cond", LowLevelType::Bool);
    match bound {
        ListResizeBound::Ge => {
            startblock.borrow_mut().operations.push(SpaceOperation::new(
                "int_lt",
                vec![
                    Hlvalue::Variable(allocated.clone()),
                    Hlvalue::Variable(newsize_arg.clone()),
                ],
                Hlvalue::Variable(cond.clone()),
            ));
        }
        ListResizeBound::Le => {
            let half = variable_with_lltype("half", LowLevelType::Signed);
            startblock.borrow_mut().operations.push(SpaceOperation::new(
                "int_rshift",
                vec![Hlvalue::Variable(allocated.clone()), signed_const(1)],
                Hlvalue::Variable(half.clone()),
            ));
            let thresh = variable_with_lltype("thresh", LowLevelType::Signed);
            startblock.borrow_mut().operations.push(SpaceOperation::new(
                "int_sub",
                vec![Hlvalue::Variable(half), signed_const(5)],
                Hlvalue::Variable(thresh.clone()),
            ));
            startblock.borrow_mut().operations.push(SpaceOperation::new(
                "int_lt",
                vec![
                    Hlvalue::Variable(newsize_arg.clone()),
                    Hlvalue::Variable(thresh),
                ],
                Hlvalue::Variable(cond.clone()),
            ));
        }
    }
    let is_const_len = variable_with_lltype("is_constant", LowLevelType::Bool);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "direct_call",
        vec![
            Hlvalue::Constant(isconstant_fn.clone()),
            Hlvalue::Variable(allocated),
        ],
        Hlvalue::Variable(is_const_len.clone()),
    ));
    startblock.borrow_mut().exitswitch = Some(Hlvalue::Variable(is_const_len));
    startblock.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(l_arg.clone()),
                Hlvalue::Variable(newsize_arg.clone()),
                Hlvalue::Variable(cond.clone()),
            ],
            Some(block_ns.clone()),
            Some(bool_const(true)),
        )
        .into_ref(),
        Link::new(
            vec![
                Hlvalue::Variable(l_arg),
                Hlvalue::Variable(newsize_arg),
                Hlvalue::Variable(cond),
            ],
            Some(block_condcall.clone()),
            Some(bool_const(false)),
        )
        .into_ref(),
    ]);

    // isconstant(newsize).
    let is_const_ns = variable_with_lltype("is_constant", LowLevelType::Bool);
    block_ns.borrow_mut().operations.push(SpaceOperation::new(
        "direct_call",
        vec![
            Hlvalue::Constant(isconstant_fn),
            Hlvalue::Variable(newsize_ns.clone()),
        ],
        Hlvalue::Variable(is_const_ns.clone()),
    ));
    block_ns.borrow_mut().exitswitch = Some(Hlvalue::Variable(is_const_ns));
    block_ns.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(l_ns.clone()),
                Hlvalue::Variable(newsize_ns.clone()),
                Hlvalue::Variable(cond_ns.clone()),
            ],
            Some(block_const.clone()),
            Some(bool_const(true)),
        )
        .into_ref(),
        Link::new(
            vec![
                Hlvalue::Variable(l_ns),
                Hlvalue::Variable(newsize_ns),
                Hlvalue::Variable(cond_ns),
            ],
            Some(block_condcall.clone()),
            Some(bool_const(false)),
        )
        .into_ref(),
    ]);

    // if cond: _ll_list_resize_hint_really(l, newsize, True)
    block_const.borrow_mut().exitswitch = Some(Hlvalue::Variable(cond_const));
    block_const.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(l_const.clone()),
                Hlvalue::Variable(newsize_const.clone()),
            ],
            Some(block_direct.clone()),
            Some(bool_const(true)),
        )
        .into_ref(),
        Link::new(
            vec![Hlvalue::Variable(l_const), Hlvalue::Variable(newsize_const)],
            Some(block_tail.clone()),
            Some(bool_const(false)),
        )
        .into_ref(),
    ]);

    block_direct
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "direct_call",
            vec![
                Hlvalue::Constant(hint_really_fn.clone()),
                Hlvalue::Variable(l_direct.clone()),
                Hlvalue::Variable(newsize_direct.clone()),
                overallocate.clone(),
            ],
            Hlvalue::Variable(variable_with_lltype("v", LowLevelType::Void)),
        ));
    block_direct.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(l_direct),
                Hlvalue::Variable(newsize_direct),
            ],
            Some(block_tail.clone()),
            None,
        )
        .into_ref(),
    ]);

    // else: jit.conditional_call(cond, _ll_list_resize_hint_really, ...)
    // `rlib/jit.py conditional_call` is always inlined, so this arm is
    // the identity-bearing `we_are_jitted()` SpecTag exitswitch (true
    // link first, matching `build_ll_alloc_and_set_helper_graph`):
    // true → jit_conditional_call; false → if cond: direct_call.
    let l_jit_cc = variable_with_lltype("l", ptr_lltype.clone());
    let newsize_jit_cc = variable_with_lltype("newsize", LowLevelType::Signed);
    let cond_jit_cc = variable_with_lltype("cond", LowLevelType::Bool);
    let block_jit_cc = Block::shared(vec![
        Hlvalue::Variable(l_jit_cc.clone()),
        Hlvalue::Variable(newsize_jit_cc.clone()),
        Hlvalue::Variable(cond_jit_cc.clone()),
    ]);
    let l_interp_if = variable_with_lltype("l", ptr_lltype.clone());
    let newsize_interp_if = variable_with_lltype("newsize", LowLevelType::Signed);
    let cond_interp_if = variable_with_lltype("cond", LowLevelType::Bool);
    let block_interp_if = Block::shared(vec![
        Hlvalue::Variable(l_interp_if.clone()),
        Hlvalue::Variable(newsize_interp_if.clone()),
        Hlvalue::Variable(cond_interp_if.clone()),
    ]);
    let l_interp_direct = variable_with_lltype("l", ptr_lltype.clone());
    let newsize_interp_direct = variable_with_lltype("newsize", LowLevelType::Signed);
    let block_interp_direct = Block::shared(vec![
        Hlvalue::Variable(l_interp_direct.clone()),
        Hlvalue::Variable(newsize_interp_direct.clone()),
    ]);

    block_condcall.borrow_mut().exitswitch = Some(Hlvalue::Constant(Constant::with_concretetype(
        ConstValue::SpecTag(WE_ARE_JITTED_TAG_ID),
        LowLevelType::Bool,
    )));
    block_condcall.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(l_condcall.clone()),
                Hlvalue::Variable(newsize_condcall.clone()),
                Hlvalue::Variable(cond_condcall.clone()),
            ],
            Some(block_jit_cc.clone()),
            Some(bool_const(true)),
        )
        .into_ref(),
        Link::new(
            vec![
                Hlvalue::Variable(l_condcall),
                Hlvalue::Variable(newsize_condcall),
                Hlvalue::Variable(cond_condcall),
            ],
            Some(block_interp_if.clone()),
            Some(bool_const(false)),
        )
        .into_ref(),
    ]);

    block_jit_cc
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "jit_conditional_call",
            vec![
                Hlvalue::Variable(cond_jit_cc),
                Hlvalue::Constant(hint_really_fn.clone()),
                Hlvalue::Variable(l_jit_cc.clone()),
                Hlvalue::Variable(newsize_jit_cc.clone()),
                overallocate.clone(),
            ],
            Hlvalue::Variable(variable_with_lltype("v", LowLevelType::Void)),
        ));
    block_jit_cc.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(l_jit_cc),
                Hlvalue::Variable(newsize_jit_cc),
            ],
            Some(block_tail.clone()),
            None,
        )
        .into_ref(),
    ]);

    block_interp_if.borrow_mut().exitswitch = Some(Hlvalue::Variable(cond_interp_if));
    block_interp_if.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(l_interp_if.clone()),
                Hlvalue::Variable(newsize_interp_if.clone()),
            ],
            Some(block_interp_direct.clone()),
            Some(bool_const(true)),
        )
        .into_ref(),
        Link::new(
            vec![
                Hlvalue::Variable(l_interp_if),
                Hlvalue::Variable(newsize_interp_if),
            ],
            Some(block_tail.clone()),
            Some(bool_const(false)),
        )
        .into_ref(),
    ]);

    block_interp_direct
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "direct_call",
            vec![
                Hlvalue::Constant(hint_really_fn),
                Hlvalue::Variable(l_interp_direct.clone()),
                Hlvalue::Variable(newsize_interp_direct.clone()),
                overallocate,
            ],
            Hlvalue::Variable(variable_with_lltype("v", LowLevelType::Void)),
        ));
    block_interp_direct.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(l_interp_direct),
                Hlvalue::Variable(newsize_interp_direct),
            ],
            Some(block_tail.clone()),
            None,
        )
        .into_ref(),
    ]);

    // l.length = newsize.
    block_tail.borrow_mut().operations.push(SpaceOperation::new(
        "setfield",
        vec![
            Hlvalue::Variable(l_tail),
            void_field_const("length"),
            Hlvalue::Variable(newsize_tail),
        ],
        Hlvalue::Variable(variable_with_lltype("v", LowLevelType::Void)),
    ));
    block_tail.closeblock(vec![
        Link::new(
            vec![none_void_const()],
            Some(graph.returnblock.clone()),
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
        vec!["l".to_string(), "newsize".to_string()],
        func,
    ))
}

/// Synthesise `_ll_list_resize_ge` (`lltypesystem/rlist.py`
/// `_ll_list_resize_ge`) and mint the `look_inside_iff` family around
/// `_ll_list_resize_hint_really`. The public graph is `_ll_list_resize_ge`;
/// its constant-size arm `direct_call`s the wrapper and the residual arm
/// inlines `conditional_call` of the same wrapper.
pub(crate) fn build_ll_list_resize_ge_helper_graph(
    rtyper: &RPythonTyper,
    name: &str,
    ptr_lltype: LowLevelType,
    item_lltype: LowLevelType,
    arraycopy: &LowLevelFunction,
) -> Result<PyGraph, TyperError> {
    let (wrapper, isconstant) = mint_ll_list_resize_hint_really_family(
        rtyper,
        ptr_lltype.clone(),
        item_lltype.clone(),
        arraycopy,
    )?;
    let hint_really_fn = sub_helper_funcptr_constant(rtyper, &wrapper)?;
    let isconstant_fn = sub_helper_funcptr_constant(rtyper, &isconstant)?;
    build_ll_list_resize_ge_graph(name, ptr_lltype, item_lltype, hint_really_fn, isconstant_fn)
}

/// Synthesise `_ll_list_resize_le` (`lltypesystem/rlist.py`
/// `_ll_list_resize_le`) and mint the same `look_inside_iff` family as
/// `_ll_list_resize_ge`. `overallocate` is False.
pub(crate) fn build_ll_list_resize_le_helper_graph(
    rtyper: &RPythonTyper,
    name: &str,
    ptr_lltype: LowLevelType,
    item_lltype: LowLevelType,
    arraycopy: &LowLevelFunction,
) -> Result<PyGraph, TyperError> {
    let (wrapper, isconstant) = mint_ll_list_resize_hint_really_family(
        rtyper,
        ptr_lltype.clone(),
        item_lltype.clone(),
        arraycopy,
    )?;
    let hint_really_fn = sub_helper_funcptr_constant(rtyper, &wrapper)?;
    let isconstant_fn = sub_helper_funcptr_constant(rtyper, &isconstant)?;
    build_ll_list_resize_le_graph(name, ptr_lltype, item_lltype, hint_really_fn, isconstant_fn)
}

/// `ll_null_item` (`rlist.py`): a nullptr when ITEM is a Ptr, else None
/// (the nulling loop is omitted).
fn list_item_is_ptr(item_lltype: &LowLevelType) -> bool {
    matches!(item_lltype, LowLevelType::Ptr(_))
}

/// `ll_assert` of `ll_listdelslice_startonly`: `start >= 0` and
/// `start <= l.ll_length()`. Returns the `ll_length` read used by the
/// second assert (and by the Ptr nulling loop). Length is
/// `getfield(l, "length")` (Resized) or `getfield(l, "len")` (RustVec).
fn emit_listdelslice_start_asserts(
    block: &BlockRef,
    layout: ListLayout,
    l: &Variable,
    start: &Variable,
) -> Variable {
    let ge0 = variable_with_lltype("ge0", LowLevelType::Bool);
    block.borrow_mut().operations.push(SpaceOperation::new(
        "int_ge",
        vec![Hlvalue::Variable(start.clone()), signed_const(0)],
        Hlvalue::Variable(ge0.clone()),
    ));
    emit_debug_assert(block, ge0, "del l[start:] with unexpectedly negative start");
    let length = emit_list_length_read(block, layout, l);
    let le = variable_with_lltype("le", LowLevelType::Bool);
    block.borrow_mut().operations.push(SpaceOperation::new(
        "int_le",
        vec![
            Hlvalue::Variable(start.clone()),
            Hlvalue::Variable(length.clone()),
        ],
        Hlvalue::Variable(le.clone()),
    ));
    emit_debug_assert(block, le, "del l[start:] with start > len(l)");
    length
}

/// `l._ll_resize_le(newlength)` (`rlist.py`). Resized lists call the
/// minted `_ll_list_resize_le`. RustVec has no resize analog — the
/// shrink is `setfield(l, "len", newlength)`, the same header-word
/// store `emit_rustvec_len_store` uses after `ll_vec_newlist_hint_*`.
fn emit_delslice_resize(
    block: &BlockRef,
    layout: ListLayout,
    l: &Variable,
    newlength: &Variable,
    resize_le: Option<&Constant>,
) -> Result<(), TyperError> {
    match layout {
        ListLayout::RustVec => {
            emit_rustvec_len_store(block, layout, l, newlength);
            Ok(())
        }
        ListLayout::Resized => {
            let Some(resize_const) = resize_le else {
                return Err(TyperError::message(
                    "ll_listdelslice Resized layout requires _ll_list_resize_le",
                ));
            };
            block.borrow_mut().operations.push(SpaceOperation::new(
                "direct_call",
                vec![
                    Hlvalue::Constant(resize_const.clone()),
                    Hlvalue::Variable(l.clone()),
                    Hlvalue::Variable(newlength.clone()),
                ],
                Hlvalue::Variable(variable_with_lltype("v", LowLevelType::Void)),
            ));
            Ok(())
        }
        ListLayout::Fixed => Err(TyperError::message(
            "ll_listdelslice: FixedSizeList has no delslice",
        )),
    }
}

fn emit_debug_assert(block: &BlockRef, cond: Variable, msg: &'static str) {
    block.borrow_mut().operations.push(SpaceOperation::new(
        "debug_assert",
        vec![
            Hlvalue::Variable(cond),
            constant_with_lltype(ConstValue::byte_str(msg), LowLevelType::Void),
        ],
        Hlvalue::Variable(variable_with_lltype("v", LowLevelType::Void)),
    ));
}

/// `ll_assert` trio at the head of `ll_listsetslice` (`rlist.py`), in order,
/// before the `len2 == stop - start` length check.
fn emit_ll_listsetslice_leading_asserts(
    block: &BlockRef,
    start: &Variable,
    stop: &Variable,
    len1: &Variable,
) {
    let ge0 = variable_with_lltype("ge0", LowLevelType::Bool);
    block.borrow_mut().operations.push(SpaceOperation::new(
        "int_ge",
        vec![Hlvalue::Variable(start.clone()), signed_const(0)],
        Hlvalue::Variable(ge0.clone()),
    ));
    emit_debug_assert(
        block,
        ge0,
        "l[start:x] = l with unexpectedly negative start",
    );
    let start_le = variable_with_lltype("start_le", LowLevelType::Bool);
    block.borrow_mut().operations.push(SpaceOperation::new(
        "int_le",
        vec![
            Hlvalue::Variable(start.clone()),
            Hlvalue::Variable(len1.clone()),
        ],
        Hlvalue::Variable(start_le.clone()),
    ));
    emit_debug_assert(block, start_le, "l[start:x] = l with start > len(l)");
    let stop_le = variable_with_lltype("stop_le", LowLevelType::Bool);
    block.borrow_mut().operations.push(SpaceOperation::new(
        "int_le",
        vec![
            Hlvalue::Variable(stop.clone()),
            Hlvalue::Variable(len1.clone()),
        ],
        Hlvalue::Variable(stop_le.clone()),
    ));
    emit_debug_assert(block, stop_le, "stop cannot be past the end of l1");
}

/// `rgc.ll_arraycopy(source, dest, source_start, dest_start, length)`.
fn emit_arraycopy_call(
    block: &BlockRef,
    copy_const: &Constant,
    source: Hlvalue,
    dest: Hlvalue,
    source_start: Hlvalue,
    dest_start: Hlvalue,
    length: Hlvalue,
) {
    block.borrow_mut().operations.push(SpaceOperation::new(
        "direct_call",
        vec![
            Hlvalue::Constant(copy_const.clone()),
            source,
            dest,
            source_start,
            dest_start,
            length,
        ],
        Hlvalue::Variable(variable_with_lltype("v", LowLevelType::Void)),
    ));
}

/// `ll_arraycopy(l2, l1, 0, start, len2)` via `l.ll_items()`.
fn emit_ll_listsetslice_equal_copy(
    block: &BlockRef,
    dest_layout: ListLayout,
    src_layout: ListLayout,
    item_lltype: &LowLevelType,
    l1: &Variable,
    l2: &Variable,
    start: &Variable,
    len2: &Variable,
    copy_const: &Constant,
) {
    let items1 = emit_list_items_read(block, dest_layout, item_lltype, l1);
    let items2 = emit_list_items_read(block, src_layout, item_lltype, l2);
    emit_arraycopy_call(
        block,
        copy_const,
        items2,
        items1,
        signed_const(0),
        Hlvalue::Variable(start.clone()),
        Hlvalue::Variable(len2.clone()),
    );
}

fn close_void_return(block: &BlockRef, graph: &FunctionGraph) {
    block.closeblock(vec![
        Link::new(
            vec![none_void_const()],
            Some(graph.returnblock.clone()),
            None,
        )
        .into_ref(),
    ]);
}

fn list_item_null_const(item_lltype: &LowLevelType) -> Result<Hlvalue, TyperError> {
    let LowLevelType::Ptr(ptr) = item_lltype else {
        return Err(TyperError::message(format!(
            "ll_null_item: ITEM is not a Ptr, got {item_lltype:?}"
        )));
    };
    Ok(Hlvalue::Constant(Constant::with_concretetype(
        ConstValue::LLPtr(Box::new(ptr.as_ref().clone()._defl())),
        item_lltype.clone(),
    )))
}

/// Synthesise `ll_listdelslice_startonly` (`rlist.py`):
///
/// ```python
/// def ll_listdelslice_startonly(l, start):
///     ll_assert(start >= 0, "del l[start:] with unexpectedly negative start")
///     ll_assert(start <= l.ll_length(), "del l[start:] with start > len(l)")
///     newlength = start
///     null = ll_null_item(l)
///     if null is not None:
///         j = l.ll_length() - 1
///         while j >= newlength:
///             l.ll_setitem_fast(j, null)
///             j -= 1
///     l._ll_resize_le(newlength)
/// ```
///
/// CHAR / non-Ptr items skip the nulling loop (`ll_null_item` is None).
/// `ll_assert` is the rtyper `debug_assert` op (`ll_newlist_hint`).
/// `@jit.oopspec('list.delslice_startonly(l, start)')` is stamped here;
/// `mint_look_inside_iff` moves it onto the trampoline (`rlib/jit.py`).
pub(crate) fn build_ll_listdelslice_startonly_helper_graph(
    name: &str,
    layout: ListLayout,
    ptr_lltype: LowLevelType,
    item_lltype: LowLevelType,
    resize_le: Option<Constant>,
    setitem_fast: Option<Constant>,
) -> Result<PyGraph, TyperError> {
    let l_arg = variable_with_lltype("l", ptr_lltype.clone());
    let start_arg = variable_with_lltype("start", LowLevelType::Signed);
    let startblock = Block::shared(vec![
        Hlvalue::Variable(l_arg.clone()),
        Hlvalue::Variable(start_arg.clone()),
    ]);
    let return_var = variable_with_lltype("result", LowLevelType::Void);
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(return_var),
    );

    let l_resize = variable_with_lltype("l", ptr_lltype.clone());
    let start_resize = variable_with_lltype("start", LowLevelType::Signed);
    let block_resize = Block::shared(vec![
        Hlvalue::Variable(l_resize.clone()),
        Hlvalue::Variable(start_resize.clone()),
    ]);
    emit_delslice_resize(
        &block_resize,
        layout,
        &l_resize,
        &start_resize,
        resize_le.as_ref(),
    )?;
    block_resize.closeblock(vec![
        Link::new(
            vec![none_void_const()],
            Some(graph.returnblock.clone()),
            None,
        )
        .into_ref(),
    ]);

    let length = emit_listdelslice_start_asserts(&startblock, layout, &l_arg, &start_arg);

    if let Some(setitem_const) = setitem_fast {
        let null = list_item_null_const(&item_lltype)?;

        let l_cond = variable_with_lltype("l", ptr_lltype.clone());
        let start_cond = variable_with_lltype("start", LowLevelType::Signed);
        let j_cond = variable_with_lltype("j", LowLevelType::Signed);
        let block_loop_cond = Block::shared(vec![
            Hlvalue::Variable(l_cond.clone()),
            Hlvalue::Variable(start_cond.clone()),
            Hlvalue::Variable(j_cond.clone()),
        ]);

        let l_body = variable_with_lltype("l", ptr_lltype.clone());
        let start_body = variable_with_lltype("start", LowLevelType::Signed);
        let j_body = variable_with_lltype("j", LowLevelType::Signed);
        let block_loop_body = Block::shared(vec![
            Hlvalue::Variable(l_body.clone()),
            Hlvalue::Variable(start_body.clone()),
            Hlvalue::Variable(j_body.clone()),
        ]);

        // j = l.ll_length() - 1
        let j0 = variable_with_lltype("j", LowLevelType::Signed);
        startblock.borrow_mut().operations.push(SpaceOperation::new(
            "int_sub",
            vec![Hlvalue::Variable(length), signed_const(1)],
            Hlvalue::Variable(j0.clone()),
        ));
        startblock.closeblock(vec![
            Link::new(
                vec![
                    Hlvalue::Variable(l_arg),
                    Hlvalue::Variable(start_arg),
                    Hlvalue::Variable(j0),
                ],
                Some(block_loop_cond.clone()),
                None,
            )
            .into_ref(),
        ]);

        // while j >= newlength
        let cond = variable_with_lltype("cond", LowLevelType::Bool);
        block_loop_cond
            .borrow_mut()
            .operations
            .push(SpaceOperation::new(
                "int_ge",
                vec![
                    Hlvalue::Variable(j_cond.clone()),
                    Hlvalue::Variable(start_cond.clone()),
                ],
                Hlvalue::Variable(cond.clone()),
            ));
        block_loop_cond.borrow_mut().exitswitch = Some(Hlvalue::Variable(cond));
        block_loop_cond.closeblock(vec![
            Link::new(
                vec![
                    Hlvalue::Variable(l_cond.clone()),
                    Hlvalue::Variable(start_cond.clone()),
                    Hlvalue::Variable(j_cond.clone()),
                ],
                Some(block_loop_body.clone()),
                Some(bool_const(true)),
            )
            .into_ref(),
            Link::new(
                vec![Hlvalue::Variable(l_cond), Hlvalue::Variable(start_cond)],
                Some(block_resize.clone()),
                Some(bool_const(false)),
            )
            .into_ref(),
        ]);

        block_loop_body
            .borrow_mut()
            .operations
            .push(SpaceOperation::new(
                "direct_call",
                vec![
                    Hlvalue::Constant(setitem_const),
                    Hlvalue::Variable(l_body.clone()),
                    Hlvalue::Variable(j_body.clone()),
                    null,
                ],
                Hlvalue::Variable(variable_with_lltype("v", LowLevelType::Void)),
            ));
        let j_next = variable_with_lltype("j", LowLevelType::Signed);
        block_loop_body
            .borrow_mut()
            .operations
            .push(SpaceOperation::new(
                "int_sub",
                vec![Hlvalue::Variable(j_body), signed_const(1)],
                Hlvalue::Variable(j_next.clone()),
            ));
        block_loop_body.closeblock(vec![
            Link::new(
                vec![
                    Hlvalue::Variable(l_body),
                    Hlvalue::Variable(start_body),
                    Hlvalue::Variable(j_next),
                ],
                Some(block_loop_cond),
                None,
            )
            .into_ref(),
        ]);
    } else {
        startblock.closeblock(vec![
            Link::new(
                vec![Hlvalue::Variable(l_arg), Hlvalue::Variable(start_arg)],
                Some(block_resize),
                None,
            )
            .into_ref(),
        ]);
    }

    let mut func = GraphFunc::new(
        name.to_string(),
        Constant::new(ConstValue::Dict(Default::default())),
    );
    // `@jit.oopspec('list.delslice_startonly(l, start)')` (`rlist.py`).
    func.oopspec = Some("list.delslice_startonly(l, start)".to_string());
    graph.func = Some(func.clone());
    Ok(helper_pygraph_from_graph(
        graph,
        vec!["l".to_string(), "start".to_string()],
        func,
    ))
}

/// Synthesise `ll_listdelslice_startstop` (`rlist.py`):
///
/// ```python
/// def ll_listdelslice_startstop(l, start, stop):
///     length = l.ll_length()
///     ll_assert(start >= 0, "del l[start:x] with unexpectedly negative start")
///     ll_assert(start <= length, "del l[start:x] with start > len(l)")
///     ll_assert(stop >= start, "del l[x:y] with x > y")
///     if stop > length:
///         stop = length
///     ll_arraymove(l, stop, start, length - stop)
///     newlength = length - (stop-start)
///     null = ll_null_item(l)
///     if null is not None:
///         j = length - 1
///         while j >= newlength:
///             l.ll_setitem_fast(j, null)
///             j -= 1
///     l._ll_resize_le(newlength)
/// ```
///
/// `ll_arraymove` is `rgc.ll_arraymove(l.ll_items(), ...)` (`rlist.py`).
/// `ll_listdelslice_startstop.oopspec = 'list.delslice_startstop(l, start, stop)'`.
pub(crate) fn build_ll_listdelslice_startstop_helper_graph(
    name: &str,
    layout: ListLayout,
    ptr_lltype: LowLevelType,
    item_lltype: LowLevelType,
    resize_le: Option<Constant>,
    arraymove: Constant,
    setitem_fast: Option<Constant>,
) -> Result<PyGraph, TyperError> {
    let l_arg = variable_with_lltype("l", ptr_lltype.clone());
    let start_arg = variable_with_lltype("start", LowLevelType::Signed);
    let stop_arg = variable_with_lltype("stop", LowLevelType::Signed);
    let startblock = Block::shared(vec![
        Hlvalue::Variable(l_arg.clone()),
        Hlvalue::Variable(start_arg.clone()),
        Hlvalue::Variable(stop_arg.clone()),
    ]);
    let return_var = variable_with_lltype("result", LowLevelType::Void);
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(return_var),
    );

    let l_resize = variable_with_lltype("l", ptr_lltype.clone());
    let newlength_resize = variable_with_lltype("newlength", LowLevelType::Signed);
    let block_resize = Block::shared(vec![
        Hlvalue::Variable(l_resize.clone()),
        Hlvalue::Variable(newlength_resize.clone()),
    ]);
    emit_delslice_resize(
        &block_resize,
        layout,
        &l_resize,
        &newlength_resize,
        resize_le.as_ref(),
    )?;
    block_resize.closeblock(vec![
        Link::new(
            vec![none_void_const()],
            Some(graph.returnblock.clone()),
            None,
        )
        .into_ref(),
    ]);

    let l_move = variable_with_lltype("l", ptr_lltype.clone());
    let start_move = variable_with_lltype("start", LowLevelType::Signed);
    let stop_move = variable_with_lltype("stop", LowLevelType::Signed);
    let length_move = variable_with_lltype("length", LowLevelType::Signed);
    let block_move = Block::shared(vec![
        Hlvalue::Variable(l_move.clone()),
        Hlvalue::Variable(start_move.clone()),
        Hlvalue::Variable(stop_move.clone()),
        Hlvalue::Variable(length_move.clone()),
    ]);

    let l_clamp = variable_with_lltype("l", ptr_lltype.clone());
    let start_clamp = variable_with_lltype("start", LowLevelType::Signed);
    let length_clamp = variable_with_lltype("length", LowLevelType::Signed);
    let block_clamp = Block::shared(vec![
        Hlvalue::Variable(l_clamp.clone()),
        Hlvalue::Variable(start_clamp.clone()),
        Hlvalue::Variable(length_clamp.clone()),
    ]);

    // length = l.ll_length()
    let length = emit_list_length_read(&startblock, layout, &l_arg);
    let ge0 = variable_with_lltype("ge0", LowLevelType::Bool);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "int_ge",
        vec![Hlvalue::Variable(start_arg.clone()), signed_const(0)],
        Hlvalue::Variable(ge0.clone()),
    ));
    emit_debug_assert(
        &startblock,
        ge0,
        "del l[start:x] with unexpectedly negative start",
    );
    let le = variable_with_lltype("le", LowLevelType::Bool);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "int_le",
        vec![
            Hlvalue::Variable(start_arg.clone()),
            Hlvalue::Variable(length.clone()),
        ],
        Hlvalue::Variable(le.clone()),
    ));
    emit_debug_assert(&startblock, le, "del l[start:x] with start > len(l)");
    let ge_stop = variable_with_lltype("ge_stop", LowLevelType::Bool);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "int_ge",
        vec![
            Hlvalue::Variable(stop_arg.clone()),
            Hlvalue::Variable(start_arg.clone()),
        ],
        Hlvalue::Variable(ge_stop.clone()),
    ));
    emit_debug_assert(&startblock, ge_stop, "del l[x:y] with x > y");
    let too_big = variable_with_lltype("too_big", LowLevelType::Bool);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "int_gt",
        vec![
            Hlvalue::Variable(stop_arg.clone()),
            Hlvalue::Variable(length.clone()),
        ],
        Hlvalue::Variable(too_big.clone()),
    ));
    startblock.borrow_mut().exitswitch = Some(Hlvalue::Variable(too_big));
    startblock.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(l_arg.clone()),
                Hlvalue::Variable(start_arg.clone()),
                Hlvalue::Variable(length.clone()),
            ],
            Some(block_clamp.clone()),
            Some(bool_const(true)),
        )
        .into_ref(),
        Link::new(
            vec![
                Hlvalue::Variable(l_arg),
                Hlvalue::Variable(start_arg),
                Hlvalue::Variable(stop_arg),
                Hlvalue::Variable(length),
            ],
            Some(block_move.clone()),
            Some(bool_const(false)),
        )
        .into_ref(),
    ]);

    // if stop > length: stop = length
    block_clamp.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(l_clamp.clone()),
                Hlvalue::Variable(start_clamp.clone()),
                Hlvalue::Variable(length_clamp.clone()),
                Hlvalue::Variable(length_clamp),
            ],
            Some(block_move.clone()),
            None,
        )
        .into_ref(),
    ]);

    // ll_arraymove(l, stop, start, length - stop)
    let items = emit_list_items_read(&block_move, layout, &item_lltype, &l_move);
    let nmove = variable_with_lltype("nmove", LowLevelType::Signed);
    block_move.borrow_mut().operations.push(SpaceOperation::new(
        "int_sub",
        vec![
            Hlvalue::Variable(length_move.clone()),
            Hlvalue::Variable(stop_move.clone()),
        ],
        Hlvalue::Variable(nmove.clone()),
    ));
    block_move.borrow_mut().operations.push(SpaceOperation::new(
        "direct_call",
        vec![
            Hlvalue::Constant(arraymove),
            items,
            Hlvalue::Variable(stop_move.clone()),
            Hlvalue::Variable(start_move.clone()),
            Hlvalue::Variable(nmove),
        ],
        Hlvalue::Variable(variable_with_lltype("v", LowLevelType::Void)),
    ));
    let delta = variable_with_lltype("delta", LowLevelType::Signed);
    block_move.borrow_mut().operations.push(SpaceOperation::new(
        "int_sub",
        vec![
            Hlvalue::Variable(stop_move),
            Hlvalue::Variable(start_move.clone()),
        ],
        Hlvalue::Variable(delta.clone()),
    ));
    let newlength = variable_with_lltype("newlength", LowLevelType::Signed);
    block_move.borrow_mut().operations.push(SpaceOperation::new(
        "int_sub",
        vec![
            Hlvalue::Variable(length_move.clone()),
            Hlvalue::Variable(delta),
        ],
        Hlvalue::Variable(newlength.clone()),
    ));

    if let Some(setitem_const) = setitem_fast {
        let null = list_item_null_const(&item_lltype)?;

        let l_cond = variable_with_lltype("l", ptr_lltype.clone());
        let newlength_cond = variable_with_lltype("newlength", LowLevelType::Signed);
        let j_cond = variable_with_lltype("j", LowLevelType::Signed);
        let block_loop_cond = Block::shared(vec![
            Hlvalue::Variable(l_cond.clone()),
            Hlvalue::Variable(newlength_cond.clone()),
            Hlvalue::Variable(j_cond.clone()),
        ]);

        let l_body = variable_with_lltype("l", ptr_lltype.clone());
        let newlength_body = variable_with_lltype("newlength", LowLevelType::Signed);
        let j_body = variable_with_lltype("j", LowLevelType::Signed);
        let block_loop_body = Block::shared(vec![
            Hlvalue::Variable(l_body.clone()),
            Hlvalue::Variable(newlength_body.clone()),
            Hlvalue::Variable(j_body.clone()),
        ]);

        let j0 = variable_with_lltype("j", LowLevelType::Signed);
        block_move.borrow_mut().operations.push(SpaceOperation::new(
            "int_sub",
            vec![Hlvalue::Variable(length_move), signed_const(1)],
            Hlvalue::Variable(j0.clone()),
        ));
        block_move.closeblock(vec![
            Link::new(
                vec![
                    Hlvalue::Variable(l_move),
                    Hlvalue::Variable(newlength),
                    Hlvalue::Variable(j0),
                ],
                Some(block_loop_cond.clone()),
                None,
            )
            .into_ref(),
        ]);

        let cond = variable_with_lltype("cond", LowLevelType::Bool);
        block_loop_cond
            .borrow_mut()
            .operations
            .push(SpaceOperation::new(
                "int_ge",
                vec![
                    Hlvalue::Variable(j_cond.clone()),
                    Hlvalue::Variable(newlength_cond.clone()),
                ],
                Hlvalue::Variable(cond.clone()),
            ));
        block_loop_cond.borrow_mut().exitswitch = Some(Hlvalue::Variable(cond));
        block_loop_cond.closeblock(vec![
            Link::new(
                vec![
                    Hlvalue::Variable(l_cond.clone()),
                    Hlvalue::Variable(newlength_cond.clone()),
                    Hlvalue::Variable(j_cond.clone()),
                ],
                Some(block_loop_body.clone()),
                Some(bool_const(true)),
            )
            .into_ref(),
            Link::new(
                vec![Hlvalue::Variable(l_cond), Hlvalue::Variable(newlength_cond)],
                Some(block_resize.clone()),
                Some(bool_const(false)),
            )
            .into_ref(),
        ]);

        block_loop_body
            .borrow_mut()
            .operations
            .push(SpaceOperation::new(
                "direct_call",
                vec![
                    Hlvalue::Constant(setitem_const),
                    Hlvalue::Variable(l_body.clone()),
                    Hlvalue::Variable(j_body.clone()),
                    null,
                ],
                Hlvalue::Variable(variable_with_lltype("v", LowLevelType::Void)),
            ));
        let j_next = variable_with_lltype("j", LowLevelType::Signed);
        block_loop_body
            .borrow_mut()
            .operations
            .push(SpaceOperation::new(
                "int_sub",
                vec![Hlvalue::Variable(j_body), signed_const(1)],
                Hlvalue::Variable(j_next.clone()),
            ));
        block_loop_body.closeblock(vec![
            Link::new(
                vec![
                    Hlvalue::Variable(l_body),
                    Hlvalue::Variable(newlength_body),
                    Hlvalue::Variable(j_next),
                ],
                Some(block_loop_cond),
                None,
            )
            .into_ref(),
        ]);
    } else {
        block_move.closeblock(vec![
            Link::new(
                vec![Hlvalue::Variable(l_move), Hlvalue::Variable(newlength)],
                Some(block_resize),
                None,
            )
            .into_ref(),
        ]);
    }

    let mut func = GraphFunc::new(
        name.to_string(),
        Constant::new(ConstValue::Dict(Default::default())),
    );
    // `ll_listdelslice_startstop.oopspec = 'list.delslice_startstop(l, start, stop)'`
    // (`rlist.py`). No `look_inside_iff`.
    func.oopspec = Some("list.delslice_startstop(l, start, stop)".to_string());
    graph.func = Some(func.clone());
    Ok(helper_pygraph_from_graph(
        graph,
        vec!["l".to_string(), "start".to_string(), "stop".to_string()],
        func,
    ))
}

/// Synthesise `ll_append` (`rtyper/rlist.py` `ll_append`):
///
/// ```python
/// def ll_append(l, newitem):
///     length = l.length
///     _ll_list_resize_ge(l, length + 1)   # see build_ll_list_resize_ge
///     l.ll_setitem_fast(length, newitem)  # see build_ll_setitem_fast
/// ```
///
/// Single block: read `length`, `direct_call` the resize helper (which sets
/// `l.length = length + 1` and ensures capacity), then `direct_call` the
/// resized `ll_setitem_fast` to write `items[length] = newitem`.
pub(crate) fn build_ll_append_helper_graph(
    rtyper: &RPythonTyper,
    name: &str,
    ptr_lltype: LowLevelType,
    item_lltype: LowLevelType,
    resize_ge: &LowLevelFunction,
    setitem_fast: &LowLevelFunction,
) -> Result<PyGraph, TyperError> {
    let resize_const = sub_helper_funcptr_constant(rtyper, resize_ge)?;
    let setitem_const = sub_helper_funcptr_constant(rtyper, setitem_fast)?;

    let l_arg = variable_with_lltype("l", ptr_lltype);
    let item_arg = variable_with_lltype("newitem", item_lltype);
    let startblock = Block::shared(vec![
        Hlvalue::Variable(l_arg.clone()),
        Hlvalue::Variable(item_arg.clone()),
    ]);
    let return_var = variable_with_lltype("result", LowLevelType::Void);
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(return_var),
    );

    let length = variable_with_lltype("length", LowLevelType::Signed);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "getfield",
        vec![Hlvalue::Variable(l_arg.clone()), void_field_const("length")],
        Hlvalue::Variable(length.clone()),
    ));
    let newsize = variable_with_lltype("newsize", LowLevelType::Signed);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "int_add",
        vec![Hlvalue::Variable(length.clone()), signed_const(1)],
        Hlvalue::Variable(newsize.clone()),
    ));
    let resize_void = variable_with_lltype("v", LowLevelType::Void);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "direct_call",
        vec![
            Hlvalue::Constant(resize_const),
            Hlvalue::Variable(l_arg.clone()),
            Hlvalue::Variable(newsize),
        ],
        Hlvalue::Variable(resize_void),
    ));
    let setitem_void = variable_with_lltype("v", LowLevelType::Void);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "direct_call",
        vec![
            Hlvalue::Constant(setitem_const),
            Hlvalue::Variable(l_arg),
            Hlvalue::Variable(length),
            Hlvalue::Variable(item_arg),
        ],
        Hlvalue::Variable(setitem_void),
    ));
    startblock.closeblock(vec![
        Link::new(
            vec![none_void_const()],
            Some(graph.returnblock.clone()),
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
        vec!["l".to_string(), "newitem".to_string()],
        func,
    ))
}

/// Synthesise `ll_extend` (`rpython/rtyper/rlist.py`):
///
/// ```python
/// def ll_extend(l1, l2):
///     len1 = l1.ll_length()
///     len2 = l2.ll_length()
///     try:
///         newlength = ovfcheck(len1 + len2)
///     except OverflowError:
///         raise MemoryError
///     l1._ll_resize_ge(newlength)
///     ll_arraycopy(l2, l1, 0, len1, len2)
/// ```
///
/// `l1` is the resized receiver (`Ptr(GcStruct("list", length, items))`);
/// `l2` is the source list whose layout is `l2_layout` — for
/// `extend_from_slice` it is a slice (`FixedSizeListRepr`, bare
/// `Ptr(GcArray)`), so `len2 = getarraysize(l2)` and the items array IS `l2`;
/// a resized source reads `length`/`items` out of its header. `len1` is read
/// BEFORE the resize (which overwrites `l1.length`), and `l1.items` AFTER
/// (the resize may reallocate it). The copy lands the source elements at
/// `l1.items[len1 ..]` via [`build_ll_arraycopy_helper_graph`].
/// `ovfcheck(len1 + len2)` is an `int_add_ovf` closing its block on
/// `c_last_exception`; the OverflowError exit raises MemoryError.
/// `rtype_method_extend` still declares
/// `exception_cannot_occur` — MemoryError is an implicit (always-possible)
/// exception, not a Python-level one the caller's flow graph handles.
#[expect(
    clippy::too_many_arguments,
    reason = "The parameter order mirrors the corresponding RPython translation routine; grouping arguments into a Rust-only context object would obscure line-by-line parity and ownership"
)]
fn build_ll_extend_helper_graph(
    rtyper: &RPythonTyper,
    name: &str,
    ptr_lltype: LowLevelType,
    l2_lltype: LowLevelType,
    l2_layout: ListLayout,
    item_lltype: LowLevelType,
    resize_ge: &LowLevelFunction,
    arraycopy_general: &LowLevelFunction,
) -> Result<PyGraph, TyperError> {
    let resize_const = sub_helper_funcptr_constant(rtyper, resize_ge)?;
    let copy_const = sub_helper_funcptr_constant(rtyper, arraycopy_general)?;
    let items_ptr = items_array_ptr_lltype(&item_lltype);

    let l1_arg = variable_with_lltype("l1", ptr_lltype.clone());
    let l2_arg = variable_with_lltype("l2", l2_lltype.clone());
    let startblock = Block::shared(vec![
        Hlvalue::Variable(l1_arg.clone()),
        Hlvalue::Variable(l2_arg.clone()),
    ]);
    let return_var = variable_with_lltype("result", LowLevelType::Void);
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(return_var),
    );

    // len1 = l1.length (read BEFORE the resize overwrites it).
    let len1 = variable_with_lltype("len1", LowLevelType::Signed);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "getfield",
        vec![
            Hlvalue::Variable(l1_arg.clone()),
            void_field_const("length"),
        ],
        Hlvalue::Variable(len1.clone()),
    ));
    // len2 = l2 length (per layout).
    let len2 = emit_list_length_read(&startblock, l2_layout, &l2_arg);
    // newlength = ovfcheck(len1 + len2). Trailing `int_add_ovf` of startblock
    // so the OverflowError catch can attach (`close_ovfcheck_block`).
    let newlength = variable_with_lltype("newlength", LowLevelType::Signed);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "int_add_ovf",
        vec![
            Hlvalue::Variable(len1.clone()),
            Hlvalue::Variable(len2.clone()),
        ],
        Hlvalue::Variable(newlength.clone()),
    ));

    // continue block (no overflow): resize l1 + copy l2 into it.
    let l1_c = variable_with_lltype("l1", ptr_lltype.clone());
    let l2_c = variable_with_lltype("l2", l2_lltype.clone());
    let len1_c = variable_with_lltype("len1", LowLevelType::Signed);
    let len2_c = variable_with_lltype("len2", LowLevelType::Signed);
    let newlength_c = variable_with_lltype("newlength", LowLevelType::Signed);
    let block_continue = Block::shared(vec![
        Hlvalue::Variable(l1_c.clone()),
        Hlvalue::Variable(l2_c.clone()),
        Hlvalue::Variable(len1_c.clone()),
        Hlvalue::Variable(len2_c.clone()),
        Hlvalue::Variable(newlength_c.clone()),
    ]);

    // except OverflowError: raise MemoryError. The handler has no ops and
    // a single link to the graph exceptblock carrying MemoryError.
    let block_raise_memory_error = Block::shared(vec![]);
    block_raise_memory_error.closeblock(vec![
        Link::new(
            exception_args("MemoryError")?,
            Some(graph.exceptblock.clone()),
            None,
        )
        .into_ref(),
    ]);
    close_ovfcheck_block(
        &startblock,
        &exception_args("OverflowError")?,
        &block_continue,
        vec![
            Hlvalue::Variable(l1_arg),
            Hlvalue::Variable(l2_arg),
            Hlvalue::Variable(len1),
            Hlvalue::Variable(len2),
            Hlvalue::Variable(newlength),
        ],
        &block_raise_memory_error,
        vec![],
    );

    // _ll_list_resize_ge(l1, newlength) — sets l1.length = newlength, grows items.
    let resize_void = variable_with_lltype("v", LowLevelType::Void);
    block_continue
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "direct_call",
            vec![
                Hlvalue::Constant(resize_const),
                Hlvalue::Variable(l1_c.clone()),
                Hlvalue::Variable(newlength_c),
            ],
            Hlvalue::Variable(resize_void),
        ));
    // items1 = l1.items (read AFTER the resize: it may have reallocated).
    let items1 = variable_with_lltype("items1", items_ptr.clone());
    block_continue
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "getfield",
            vec![Hlvalue::Variable(l1_c), void_field_const("items")],
            Hlvalue::Variable(items1.clone()),
        ));
    // items2 = l2 items (per layout): the slice IS its own array.
    let items2_hlv = emit_list_items_read(&block_continue, l2_layout, &item_lltype, &l2_c);
    // ll_arraycopy(items2, items1, 0, len1, len2).
    let copy_void = variable_with_lltype("v", LowLevelType::Void);
    block_continue
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "direct_call",
            vec![
                Hlvalue::Constant(copy_const),
                items2_hlv,
                Hlvalue::Variable(items1),
                signed_const(0),
                Hlvalue::Variable(len1_c),
                Hlvalue::Variable(len2_c),
            ],
            Hlvalue::Variable(copy_void),
        ));
    block_continue.closeblock(vec![
        Link::new(
            vec![none_void_const()],
            Some(graph.returnblock.clone()),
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
        vec!["l1".to_string(), "l2".to_string()],
        func,
    ))
}

/// `rlist.py` `ll_extend_with_str_slice_startonly` specialized to a
/// CCHARP window (`count` is already `len2 - start`, `cp` is already
/// offset). `len1 = lst.length`; `ovfcheck(len1 + count)` → MemoryError;
/// `_ll_list_resize_ge(lst, newlength)`; then `raw_load(cp[i])` +
/// `ll_setitem_fast(lst, j, c)` (`join_chars.rs` CCHARP byte load at
/// the low level).
fn build_ll_extend_with_charp_helper_graph(
    rtyper: &RPythonTyper,
    name: &str,
    ptr_lltype: LowLevelType,
    item_lltype: LowLevelType,
    resize_ge: &LowLevelFunction,
    setitem_fast: &LowLevelFunction,
) -> Result<PyGraph, TyperError> {
    let resize_const = sub_helper_funcptr_constant(rtyper, resize_ge)?;
    let setitem_const = sub_helper_funcptr_constant(rtyper, setitem_fast)?;
    let ccharp = (*CCHARP).clone();

    let l_arg = variable_with_lltype("lst", ptr_lltype.clone());
    let cp_arg = variable_with_lltype("cp", ccharp.clone());
    let count_arg = variable_with_lltype("count", LowLevelType::Signed);
    let startblock = Block::shared(vec![
        Hlvalue::Variable(l_arg.clone()),
        Hlvalue::Variable(cp_arg.clone()),
        Hlvalue::Variable(count_arg.clone()),
    ]);
    let return_var = variable_with_lltype("result", LowLevelType::Void);
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(return_var),
    );

    let len1 = variable_with_lltype("len1", LowLevelType::Signed);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "getfield",
        vec![Hlvalue::Variable(l_arg.clone()), void_field_const("length")],
        Hlvalue::Variable(len1.clone()),
    ));
    let newlength = variable_with_lltype("newlength", LowLevelType::Signed);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "int_add_ovf",
        vec![
            Hlvalue::Variable(len1.clone()),
            Hlvalue::Variable(count_arg.clone()),
        ],
        Hlvalue::Variable(newlength.clone()),
    ));

    let l_c = variable_with_lltype("lst", ptr_lltype.clone());
    let cp_c = variable_with_lltype("cp", ccharp.clone());
    let count_c = variable_with_lltype("count", LowLevelType::Signed);
    let len1_c = variable_with_lltype("len1", LowLevelType::Signed);
    let newlength_c = variable_with_lltype("newlength", LowLevelType::Signed);
    let block_continue = Block::shared(vec![
        Hlvalue::Variable(l_c.clone()),
        Hlvalue::Variable(cp_c.clone()),
        Hlvalue::Variable(count_c.clone()),
        Hlvalue::Variable(len1_c.clone()),
        Hlvalue::Variable(newlength_c.clone()),
    ]);

    let block_raise_memory_error = Block::shared(vec![]);
    block_raise_memory_error.closeblock(vec![
        Link::new(
            exception_args("MemoryError")?,
            Some(graph.exceptblock.clone()),
            None,
        )
        .into_ref(),
    ]);
    close_ovfcheck_block(
        &startblock,
        &exception_args("OverflowError")?,
        &block_continue,
        vec![
            Hlvalue::Variable(l_arg),
            Hlvalue::Variable(cp_arg),
            Hlvalue::Variable(count_arg),
            Hlvalue::Variable(len1),
            Hlvalue::Variable(newlength),
        ],
        &block_raise_memory_error,
        vec![],
    );

    let resize_void = variable_with_lltype("v", LowLevelType::Void);
    block_continue
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "direct_call",
            vec![
                Hlvalue::Constant(resize_const),
                Hlvalue::Variable(l_c.clone()),
                Hlvalue::Variable(newlength_c),
            ],
            Hlvalue::Variable(resize_void),
        ));

    let l_cond = variable_with_lltype("lst", ptr_lltype.clone());
    let cp_cond = variable_with_lltype("cp", ccharp.clone());
    let count_cond = variable_with_lltype("count", LowLevelType::Signed);
    let i_cond = variable_with_lltype("i", LowLevelType::Signed);
    let j_cond = variable_with_lltype("j", LowLevelType::Signed);
    let block_loop_cond = Block::shared(vec![
        Hlvalue::Variable(l_cond.clone()),
        Hlvalue::Variable(cp_cond.clone()),
        Hlvalue::Variable(count_cond.clone()),
        Hlvalue::Variable(i_cond.clone()),
        Hlvalue::Variable(j_cond.clone()),
    ]);

    let l_body = variable_with_lltype("lst", ptr_lltype);
    let cp_body = variable_with_lltype("cp", ccharp);
    let count_body = variable_with_lltype("count", LowLevelType::Signed);
    let i_body = variable_with_lltype("i", LowLevelType::Signed);
    let j_body = variable_with_lltype("j", LowLevelType::Signed);
    let block_loop_body = Block::shared(vec![
        Hlvalue::Variable(l_body.clone()),
        Hlvalue::Variable(cp_body.clone()),
        Hlvalue::Variable(count_body.clone()),
        Hlvalue::Variable(i_body.clone()),
        Hlvalue::Variable(j_body.clone()),
    ]);

    block_continue.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(l_c),
                Hlvalue::Variable(cp_c),
                Hlvalue::Variable(count_c),
                signed_const(0),
                Hlvalue::Variable(len1_c),
            ],
            Some(block_loop_cond.clone()),
            None,
        )
        .into_ref(),
    ]);

    let cond = variable_with_lltype("cond", LowLevelType::Bool);
    block_loop_cond
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "int_lt",
            vec![
                Hlvalue::Variable(i_cond.clone()),
                Hlvalue::Variable(count_cond.clone()),
            ],
            Hlvalue::Variable(cond.clone()),
        ));
    block_loop_cond.borrow_mut().exitswitch = Some(Hlvalue::Variable(cond));
    block_loop_cond.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(l_cond.clone()),
                Hlvalue::Variable(cp_cond.clone()),
                Hlvalue::Variable(count_cond.clone()),
                Hlvalue::Variable(i_cond.clone()),
                Hlvalue::Variable(j_cond.clone()),
            ],
            Some(block_loop_body.clone()),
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

    // `ll_extend_with_str_slice_startonly` `getstritem`: one CCHARP
    // byte (`Char`). `rewrite_op_raw_load` takes the load width from
    // the result concretetype, so a dest-item-typed load would read a
    // word per byte.
    let loaded = variable_with_lltype("c_char", LowLevelType::Char);
    block_loop_body
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "raw_load",
            vec![
                Hlvalue::Variable(cp_body.clone()),
                Hlvalue::Variable(i_body.clone()),
            ],
            Hlvalue::Variable(loaded.clone()),
        ));
    let c = convert_ccharp_byte_to_item(&block_loop_body, loaded, &item_lltype);
    block_loop_body
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "direct_call",
            vec![
                Hlvalue::Constant(setitem_const),
                Hlvalue::Variable(l_body.clone()),
                Hlvalue::Variable(j_body.clone()),
                Hlvalue::Variable(c),
            ],
            Hlvalue::Variable(variable_with_lltype("v", LowLevelType::Void)),
        ));
    let i_next = variable_with_lltype("i_next", LowLevelType::Signed);
    block_loop_body
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "int_add",
            vec![Hlvalue::Variable(i_body), signed_const(1)],
            Hlvalue::Variable(i_next.clone()),
        ));
    let j_next = variable_with_lltype("j_next", LowLevelType::Signed);
    block_loop_body
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "int_add",
            vec![Hlvalue::Variable(j_body), signed_const(1)],
            Hlvalue::Variable(j_next.clone()),
        ));
    block_loop_body.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(l_body),
                Hlvalue::Variable(cp_body),
                Hlvalue::Variable(count_body),
                Hlvalue::Variable(i_next),
                Hlvalue::Variable(j_next),
            ],
            Some(block_loop_cond),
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
        vec!["lst".to_string(), "cp".to_string(), "count".to_string()],
        func,
    ))
}

/// One CCHARP byte (`Char`) to the destination list item.
/// `ll_extend_with_str_slice_startonly` `getstritem`; `jtransform.py`
/// `rewrite_op_raw_load` uses the result concretetype as the load width.
fn convert_ccharp_byte_to_item(
    block: &BlockRef,
    loaded: Variable,
    item_lltype: &LowLevelType,
) -> Variable {
    if *item_lltype == LowLevelType::Char {
        return loaded;
    }
    let as_int = variable_with_lltype("c_int", LowLevelType::Signed);
    block.borrow_mut().operations.push(SpaceOperation::new(
        "cast_char_to_int",
        vec![Hlvalue::Variable(loaded)],
        Hlvalue::Variable(as_int.clone()),
    ));
    let opname = match item_lltype {
        LowLevelType::Signed => return as_int,
        LowLevelType::UniChar => "cast_int_to_unichar",
        _ => "cast_int_to_uint",
    };
    let dest = variable_with_lltype("c", item_lltype.clone());
    block.borrow_mut().operations.push(SpaceOperation::new(
        opname,
        vec![Hlvalue::Variable(as_int)],
        Hlvalue::Variable(dest.clone()),
    ));
    dest
}

/// Synthesise `RESLIST.ll_newlist(length)`
/// (`rpython/rtyper/lltypesystem/rlist.py` `ll_newlist`): allocate a fresh
/// list holding `length` items. The resized layout mallocs the
/// `Ptr(GcStruct("list", length, items))` header plus a `malloc_varsize`
/// items `GcArray`, then stores both fields; the fixed layout is the bare
/// `Ptr(GcArray)`, so it is the `malloc_varsize` alone. `malloc_varsize`
/// zero-fills the items; [`build_ll_copy_helper_graph`] overwrites them.
pub(crate) fn build_ll_newlist_helper_graph(
    name: &str,
    layout: ListLayout,
    ptr_lltype: LowLevelType,
    item_lltype: LowLevelType,
) -> Result<PyGraph, TyperError> {
    build_ll_newlist_helper_graph_inner(name, layout, ptr_lltype, item_lltype, false)
}

/// Synthesise the resized-list-only `ll_newlist_hint` helper.  Kept separate
/// from [`build_ll_newlist_helper_graph`] at the public surface because these
/// are distinct ADT methods upstream and therefore distinct memoized helper
/// graphs.
fn build_ll_newlist_hint_helper_graph(
    name: &str,
    ptr_lltype: LowLevelType,
    item_lltype: LowLevelType,
) -> Result<PyGraph, TyperError> {
    build_ll_newlist_helper_graph_inner(name, ListLayout::Resized, ptr_lltype, item_lltype, true)
}

fn build_ll_newlist_helper_graph_inner(
    name: &str,
    layout: ListLayout,
    ptr_lltype: LowLevelType,
    item_lltype: LowLevelType,
    length_is_hint: bool,
) -> Result<PyGraph, TyperError> {
    use crate::translator::rtyper::rmodel::{gc_flavor_const, lowlevel_type_const};
    let length_arg = variable_with_lltype("length", LowLevelType::Signed);
    let startblock = Block::shared(vec![Hlvalue::Variable(length_arg.clone())]);
    let return_var = variable_with_lltype("result", ptr_lltype.clone());
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(return_var),
    );
    let array_type = LowLevelType::Array(Box::new(Array::gc(item_lltype.clone())));

    if length_is_hint {
        // lltypesystem/rlist.py `ll_newlist_hint` begins with
        // `ll_assert(lengthhint >= 0, "negative list length")`.
        let nonnegative = variable_with_lltype("nonnegative", LowLevelType::Bool);
        startblock.borrow_mut().operations.push(SpaceOperation::new(
            "int_ge",
            vec![
                Hlvalue::Variable(length_arg.clone()),
                constant_with_lltype(ConstValue::Int(0), LowLevelType::Signed),
            ],
            Hlvalue::Variable(nonnegative.clone()),
        ));
        startblock.borrow_mut().operations.push(SpaceOperation::new(
            "debug_assert",
            vec![
                Hlvalue::Variable(nonnegative),
                constant_with_lltype(
                    ConstValue::byte_str("negative list length"),
                    LowLevelType::Void,
                ),
            ],
            Hlvalue::Variable(variable_with_lltype("v", LowLevelType::Void)),
        ));
    }

    let new_lst = match layout {
        ListLayout::Fixed => {
            let l = variable_with_lltype("l", ptr_lltype.clone());
            startblock.borrow_mut().operations.push(SpaceOperation::new(
                "malloc_varsize",
                vec![
                    lowlevel_type_const(array_type),
                    gc_flavor_const()?,
                    Hlvalue::Variable(length_arg),
                ],
                Hlvalue::Variable(l.clone()),
            ));
            l
        }
        ListLayout::Resized => {
            let LowLevelType::Ptr(ptr) = &ptr_lltype else {
                return Err(TyperError::message(
                    "build_ll_newlist_helper_graph: resized list lltype is not Ptr",
                ));
            };
            let inner_struct = match &ptr.TO {
                PtrTarget::Struct(body) => body.clone(),
                other => {
                    return Err(TyperError::message(format!(
                        "build_ll_newlist_helper_graph: resized Ptr target must be Struct, got {other:?}"
                    )));
                }
            };
            let header = variable_with_lltype("l", ptr_lltype.clone());
            startblock.borrow_mut().operations.push(SpaceOperation::new(
                "malloc",
                vec![
                    lowlevel_type_const(LowLevelType::Struct(Box::new(inner_struct))),
                    gc_flavor_const()?,
                ],
                Hlvalue::Variable(header.clone()),
            ));
            let items = variable_with_lltype("items", items_array_ptr_lltype(&item_lltype));
            startblock.borrow_mut().operations.push(SpaceOperation::new(
                "malloc_varsize",
                vec![
                    lowlevel_type_const(array_type),
                    gc_flavor_const()?,
                    Hlvalue::Variable(length_arg.clone()),
                ],
                Hlvalue::Variable(items.clone()),
            ));
            startblock.borrow_mut().operations.push(SpaceOperation::new(
                "setfield",
                vec![
                    Hlvalue::Variable(header.clone()),
                    void_field_const("length"),
                    if length_is_hint {
                        signed_const(0)
                    } else {
                        Hlvalue::Variable(length_arg)
                    },
                ],
                Hlvalue::Variable(variable_with_lltype("v", LowLevelType::Void)),
            ));
            startblock.borrow_mut().operations.push(SpaceOperation::new(
                "setfield",
                vec![
                    Hlvalue::Variable(header.clone()),
                    void_field_const("items"),
                    Hlvalue::Variable(items),
                ],
                Hlvalue::Variable(variable_with_lltype("v", LowLevelType::Void)),
            ));
            header
        }
        ListLayout::RustVec => {
            let header = variable_with_lltype("l", ptr_lltype.clone());
            let c_newhint = rust_vec_newhint_funcptr(&item_lltype, &ptr_lltype)?;
            startblock.borrow_mut().operations.push(SpaceOperation::new(
                "direct_call",
                vec![Hlvalue::Constant(c_newhint), Hlvalue::Variable(length_arg)],
                Hlvalue::Variable(header.clone()),
            ));
            header
        }
    };
    startblock.closeblock(vec![
        Link::new(
            vec![Hlvalue::Variable(new_lst)],
            Some(graph.returnblock.clone()),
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
        vec!["length".to_string()],
        func,
    ))
}

/// Emit the `_ll_zero_or_null(item)` op chain (`rlist.py`) onto
/// `block`, returning a Bool var that is `True` when `item` IS zero/null:
///
/// ```python
/// def _ll_zero_or_null(item):
///     T = typeOf(item)
///     if T is Char or T is UniChar:
///         check = ord(item)
///     elif isinstance(T, Number):
///         check = widen(item)
///     else:
///         check = item
///     return not check
/// ```
///
/// The `check`/`not check` shape is realised per element type: a Char/UniChar
/// is cast to int then `int_is_true` (matching `not ord(item)`); an integer
/// is tested with `<prefix>is_true` directly (`not widen(item)`); a Ptr with
/// `ptr_nonzero`.  `_ll_zero_or_null` on a Float/SingleFloat Primitive is
/// also `not item` (`float_is_true`), so `-0.0` would clear to `+0.0`; these
/// graphs lower Rust `vec![x; n]` / `[x; N]`, which store the fill's bit
/// pattern, so the Float arm compares bits (`convert_float_bytes_to_longlong`)
/// and only `+0.0` takes the cleared arm.  SingleFloat widens first with
/// `cast_singlefloat_to_float` (`bhimpl_cast_singlefloat_to_float`), which
/// keeps `-0.0`, then uses the same bit compare.  LongFloat has no Rust
/// source type and stays on `float_is_true`.  Every arm produces the
/// "nonzero" boolean, which is then negated with `bool_not` to yield the
/// "zero/null" result the caller branches on.
fn emit_zero_or_null(block: &BlockRef, item_lltype: &LowLevelType, item: Hlvalue) -> Variable {
    let (opname, operand) = match item_lltype {
        LowLevelType::Char => {
            let as_int = variable_with_lltype("check", LowLevelType::Signed);
            block.borrow_mut().operations.push(SpaceOperation::new(
                "cast_char_to_int",
                vec![item],
                Hlvalue::Variable(as_int.clone()),
            ));
            ("int_is_true", Hlvalue::Variable(as_int))
        }
        LowLevelType::UniChar => {
            let as_int = variable_with_lltype("check", LowLevelType::Signed);
            block.borrow_mut().operations.push(SpaceOperation::new(
                "cast_unichar_to_int",
                vec![item],
                Hlvalue::Variable(as_int.clone()),
            ));
            ("int_is_true", Hlvalue::Variable(as_int))
        }
        LowLevelType::Float => {
            // `_ll_zero_or_null` (`rlist.py`): Float is a Primitive, so
            // `not item`. IEEE `not -0.0` is true and would take the
            // cleared arm (`+0.0`); compare bits so only `+0.0` clears.
            let bits_ty = signed_long_long();
            let is_true = match &bits_ty {
                LowLevelType::Signed => "int_is_true",
                _ => "llong_is_true",
            };
            let bits = variable_with_lltype("check", bits_ty);
            block.borrow_mut().operations.push(SpaceOperation::new(
                "convert_float_bytes_to_longlong",
                vec![item],
                Hlvalue::Variable(bits.clone()),
            ));
            (is_true, Hlvalue::Variable(bits))
        }
        LowLevelType::SingleFloat => {
            // Same bit test as Float. `cast_singlefloat_to_float`
            // (`bhimpl_cast_singlefloat_to_float`) widens f32→f64 and
            // keeps `-0.0`; rtyper has no single-float bits llop.
            let as_float = variable_with_lltype("check", LowLevelType::Float);
            block.borrow_mut().operations.push(SpaceOperation::new(
                "cast_singlefloat_to_float",
                vec![item],
                Hlvalue::Variable(as_float.clone()),
            ));
            let bits_ty = signed_long_long();
            let is_true = match &bits_ty {
                LowLevelType::Signed => "int_is_true",
                _ => "llong_is_true",
            };
            let bits = variable_with_lltype("check", bits_ty);
            block.borrow_mut().operations.push(SpaceOperation::new(
                "convert_float_bytes_to_longlong",
                vec![Hlvalue::Variable(as_float)],
                Hlvalue::Variable(bits.clone()),
            ));
            (is_true, Hlvalue::Variable(bits))
        }
        LowLevelType::LongFloat => ("float_is_true", item),
        LowLevelType::Ptr(_) | LowLevelType::Address => ("ptr_nonzero", item),
        // Signed/Unsigned/LongLong/etc.: `not widen(item)` — the widened
        // integer is-true test.  `int_is_true` covers the machine-word ints
        // the list-repeat subjects reach here with.
        _ => ("int_is_true", item),
    };
    let nonzero = variable_with_lltype("nonzero", LowLevelType::Bool);
    block.borrow_mut().operations.push(SpaceOperation::new(
        opname,
        vec![operand],
        Hlvalue::Variable(nonzero.clone()),
    ));
    let is_zero = variable_with_lltype("is_zero_or_null", LowLevelType::Bool);
    block.borrow_mut().operations.push(SpaceOperation::new(
        "bool_not",
        vec![Hlvalue::Variable(nonzero)],
        Hlvalue::Variable(is_zero.clone()),
    ));
    is_zero
}

/// Read `l.ll_items()` for `layout` onto `block`, returning the items-array
/// ptr operand `rgc.ll_arrayclear` / `ll_arrayfill` receive.  A
/// `FixedSizeListRepr` value IS the array ptr (no read); the resized header
/// reaches its array through `getfield(l, "items")`.
fn emit_list_items_read(
    block: &BlockRef,
    layout: ListLayout,
    item_lltype: &LowLevelType,
    l: &Variable,
) -> Hlvalue {
    match layout {
        ListLayout::Fixed => Hlvalue::Variable(l.clone()),
        ListLayout::Resized => {
            let items = variable_with_lltype("items", items_array_ptr_lltype(item_lltype));
            block.borrow_mut().operations.push(SpaceOperation::new(
                "getfield",
                vec![Hlvalue::Variable(l.clone()), void_field_const("items")],
                Hlvalue::Variable(items.clone()),
            ));
            Hlvalue::Variable(items)
        }
        ListLayout::RustVec => {
            let items = variable_with_lltype("items", rust_vec_items_array_ptr_lltype(item_lltype));
            block.borrow_mut().operations.push(SpaceOperation::new(
                "getfield",
                vec![Hlvalue::Variable(l.clone()), void_field_const("ptr")],
                Hlvalue::Variable(items.clone()),
            ));
            Hlvalue::Variable(items)
        }
    }
}

/// Synthesise `ll_alloc_and_set(LIST, count, item)` (`rlist.py`):
///
/// ```python
/// def ll_alloc_and_set(LIST, count, item):
///     count = int_force_ge_zero(count)
///     if jit.we_are_jitted():
///         return _ll_alloc_and_set_jit(LIST, count, item)
///     else:
///         return _ll_alloc_and_set_nojit(LIST, count, item)
/// ```
///
/// The startblock clamps `count` with `int_force_ge_zero`, then branches on
/// the identity-bearing `we_are_jitted()` `SpecTag` exitswitch (the append
/// helper's shape): true → `direct_call` the jit arm, false → the nojit arm.
/// `LIST` is folded into the callee identities, so only `(count, item)` cross
/// the call.
#[allow(clippy::too_many_arguments)]
fn build_ll_alloc_and_set_helper_graph(
    name: &str,
    ptr_lltype: LowLevelType,
    item_lltype: LowLevelType,
    jit_fn: Constant,
    nojit_fn: Constant,
) -> Result<PyGraph, TyperError> {
    let count_arg = variable_with_lltype("count", LowLevelType::Signed);
    let item_arg = variable_with_lltype("item", item_lltype.clone());
    let startblock = Block::shared(vec![
        Hlvalue::Variable(count_arg.clone()),
        Hlvalue::Variable(item_arg.clone()),
    ]);
    let return_var = variable_with_lltype("result", ptr_lltype.clone());
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(return_var),
    );

    // count = int_force_ge_zero(count).
    let count_clamped = variable_with_lltype("count", LowLevelType::Signed);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "int_force_ge_zero",
        vec![Hlvalue::Variable(count_arg)],
        Hlvalue::Variable(count_clamped.clone()),
    ));

    // jit arm: return _ll_alloc_and_set_jit(count, item).
    let jit_count = variable_with_lltype("count", LowLevelType::Signed);
    let jit_item = variable_with_lltype("item", item_lltype.clone());
    let block_jit = Block::shared(vec![
        Hlvalue::Variable(jit_count.clone()),
        Hlvalue::Variable(jit_item.clone()),
    ]);
    let jit_res = variable_with_lltype("result", ptr_lltype.clone());
    block_jit.borrow_mut().operations.push(SpaceOperation::new(
        "direct_call",
        vec![
            Hlvalue::Constant(jit_fn),
            Hlvalue::Variable(jit_count),
            Hlvalue::Variable(jit_item),
        ],
        Hlvalue::Variable(jit_res.clone()),
    ));
    block_jit.closeblock(vec![
        Link::new(
            vec![Hlvalue::Variable(jit_res)],
            Some(graph.returnblock.clone()),
            None,
        )
        .into_ref(),
    ]);

    // nojit arm: return _ll_alloc_and_set_nojit(count, item).
    let nj_count = variable_with_lltype("count", LowLevelType::Signed);
    let nj_item = variable_with_lltype("item", item_lltype);
    let block_nojit = Block::shared(vec![
        Hlvalue::Variable(nj_count.clone()),
        Hlvalue::Variable(nj_item.clone()),
    ]);
    let nj_res = variable_with_lltype("result", ptr_lltype);
    block_nojit
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "direct_call",
            vec![
                Hlvalue::Constant(nojit_fn),
                Hlvalue::Variable(nj_count),
                Hlvalue::Variable(nj_item),
            ],
            Hlvalue::Variable(nj_res.clone()),
        ));
    block_nojit.closeblock(vec![
        Link::new(
            vec![Hlvalue::Variable(nj_res)],
            Some(graph.returnblock.clone()),
            None,
        )
        .into_ref(),
    ]);

    startblock.borrow_mut().exitswitch = Some(Hlvalue::Constant(Constant::with_concretetype(
        ConstValue::SpecTag(WE_ARE_JITTED_TAG_ID),
        LowLevelType::Bool,
    )));
    startblock.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(count_clamped.clone()),
                Hlvalue::Variable(item_arg.clone()),
            ],
            Some(block_jit),
            Some(bool_const(true)),
        )
        .into_ref(),
        Link::new(
            vec![
                Hlvalue::Variable(count_clamped),
                Hlvalue::Variable(item_arg),
            ],
            Some(block_nojit),
            Some(bool_const(false)),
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
        vec!["count".to_string(), "item".to_string()],
        func,
    ))
}

/// Synthesise `_ll_alloc_and_set_jit(LIST, count, item)` (`rlist.py`):
///
/// ```python
/// def _ll_alloc_and_set_jit(LIST, count, item):
///     if _ll_zero_or_null(item):
///         return _ll_alloc_and_clear(LIST, count)
///     else:
///         return _ll_alloc_and_set_nonnull(LIST, count, item)
/// ```
///
/// Startblock runs the [`emit_zero_or_null`] op chain and branches on it:
/// true (zero/null) → `direct_call` the clear arm `(count)`; false → the
/// nonnull arm `(count, item)`.
fn build_ll_alloc_and_set_jit_helper_graph(
    name: &str,
    ptr_lltype: LowLevelType,
    item_lltype: LowLevelType,
    clear_fn: Constant,
    nonnull_fn: Constant,
) -> Result<PyGraph, TyperError> {
    let count_arg = variable_with_lltype("count", LowLevelType::Signed);
    let item_arg = variable_with_lltype("item", item_lltype.clone());
    let startblock = Block::shared(vec![
        Hlvalue::Variable(count_arg.clone()),
        Hlvalue::Variable(item_arg.clone()),
    ]);
    let return_var = variable_with_lltype("result", ptr_lltype.clone());
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(return_var),
    );

    // clear arm: return _ll_alloc_and_clear(count).
    let cl_count = variable_with_lltype("count", LowLevelType::Signed);
    let block_clear = Block::shared(vec![Hlvalue::Variable(cl_count.clone())]);
    let cl_res = variable_with_lltype("result", ptr_lltype.clone());
    block_clear
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "direct_call",
            vec![Hlvalue::Constant(clear_fn), Hlvalue::Variable(cl_count)],
            Hlvalue::Variable(cl_res.clone()),
        ));
    block_clear.closeblock(vec![
        Link::new(
            vec![Hlvalue::Variable(cl_res)],
            Some(graph.returnblock.clone()),
            None,
        )
        .into_ref(),
    ]);

    // nonnull arm: return _ll_alloc_and_set_nonnull(count, item).
    let nn_count = variable_with_lltype("count", LowLevelType::Signed);
    let nn_item = variable_with_lltype("item", item_lltype.clone());
    let block_nonnull = Block::shared(vec![
        Hlvalue::Variable(nn_count.clone()),
        Hlvalue::Variable(nn_item.clone()),
    ]);
    let nn_res = variable_with_lltype("result", ptr_lltype);
    block_nonnull
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "direct_call",
            vec![
                Hlvalue::Constant(nonnull_fn),
                Hlvalue::Variable(nn_count),
                Hlvalue::Variable(nn_item),
            ],
            Hlvalue::Variable(nn_res.clone()),
        ));
    block_nonnull.closeblock(vec![
        Link::new(
            vec![Hlvalue::Variable(nn_res)],
            Some(graph.returnblock.clone()),
            None,
        )
        .into_ref(),
    ]);

    let is_zero = emit_zero_or_null(
        &startblock,
        &item_lltype,
        Hlvalue::Variable(item_arg.clone()),
    );
    startblock.borrow_mut().exitswitch = Some(Hlvalue::Variable(is_zero));
    startblock.closeblock(vec![
        Link::new(
            vec![Hlvalue::Variable(count_arg.clone())],
            Some(block_clear),
            Some(bool_const(true)),
        )
        .into_ref(),
        Link::new(
            vec![Hlvalue::Variable(count_arg), Hlvalue::Variable(item_arg)],
            Some(block_nonnull),
            Some(bool_const(false)),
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
        vec!["count".to_string(), "item".to_string()],
        func,
    ))
}

/// Synthesise `_ll_alloc_and_set_nojit(LIST, count, item)`
/// (`rlist.py:494-508`):
///
/// ```python
/// def _ll_alloc_and_set_nojit(LIST, count, item):
///     l = LIST.ll_newlist(count)
///     if _ll_zero_or_null(item):
///         if not malloc_zero_filled:
///             if not isinstance(typeOf(item), Ptr):
///                 rgc.ll_arrayclear(l.ll_items())
///         return l
///     rgc.ll_arrayfill(l.ll_items(), item)
///     return l
/// ```
///
/// `l = ll_newlist(count)` runs in the startblock, which then branches on the
/// [`emit_zero_or_null`] chain.  The `not malloc_zero_filled` guard collapses
/// to always-do (a translated program has `malloc_zero_filled=False`, the
/// `mallocstr` precedent), and the `not isinstance(typeOf(item), Ptr)` guard
/// is a BUILD-TIME element-type check: a Ptr item's array was already zeroed
/// by `ll_newlist`'s `zero_gc_pointers_inside`, so the zero arm just returns
/// `l`; a non-Ptr item emits `rgc.ll_arrayclear(items)`.  The nonzero arm
/// always emits `rgc.ll_arrayfill(items, item)`.
#[allow(clippy::too_many_arguments)]
fn build_ll_alloc_and_set_nojit_helper_graph(
    name: &str,
    layout: ListLayout,
    ptr_lltype: LowLevelType,
    item_lltype: LowLevelType,
    newlist_fn: Constant,
    arrayclear_fn: Constant,
    arrayfill_fn: Constant,
) -> Result<PyGraph, TyperError> {
    let count_arg = variable_with_lltype("count", LowLevelType::Signed);
    let item_arg = variable_with_lltype("item", item_lltype.clone());
    let startblock = Block::shared(vec![
        Hlvalue::Variable(count_arg.clone()),
        Hlvalue::Variable(item_arg.clone()),
    ]);
    let return_var = variable_with_lltype("result", ptr_lltype.clone());
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(return_var),
    );

    // l = LIST.ll_newlist(count).
    let l = variable_with_lltype("l", ptr_lltype.clone());
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "direct_call",
        vec![Hlvalue::Constant(newlist_fn), Hlvalue::Variable(count_arg)],
        Hlvalue::Variable(l.clone()),
    ));

    // zero/null arm: (build-time) arrayclear unless the element is a Ptr; then
    // return l.  Threads `l` through the link and reads `items` in the arm.
    let cl_l = variable_with_lltype("l", ptr_lltype.clone());
    let cl_item = variable_with_lltype("item", item_lltype.clone());
    let block_zero = Block::shared(vec![
        Hlvalue::Variable(cl_l.clone()),
        Hlvalue::Variable(cl_item.clone()),
    ]);
    // upstream `not isinstance(typeOf(item), Ptr)` — only a `Ptr` element had
    // its slots pre-zeroed by `ll_newlist`'s `zero_gc_pointers_inside`, so only
    // a `Ptr` item skips `ll_arrayclear`. `Address` is not a `Ptr`, so it (and
    // every primitive) still clears.
    let item_is_ptr = matches!(item_lltype, LowLevelType::Ptr(_));
    if !item_is_ptr {
        let items = emit_list_items_read(&block_zero, layout, &item_lltype, &cl_l);
        let cl_void = variable_with_lltype("v", LowLevelType::Void);
        block_zero.borrow_mut().operations.push(SpaceOperation::new(
            "direct_call",
            vec![Hlvalue::Constant(arrayclear_fn), items],
            Hlvalue::Variable(cl_void),
        ));
    }
    block_zero.closeblock(vec![
        Link::new(
            vec![Hlvalue::Variable(cl_l)],
            Some(graph.returnblock.clone()),
            None,
        )
        .into_ref(),
    ]);

    // nonzero arm: rgc.ll_arrayfill(l.ll_items(), item); return l.
    let nz_l = variable_with_lltype("l", ptr_lltype.clone());
    let nz_item = variable_with_lltype("item", item_lltype.clone());
    let block_fill = Block::shared(vec![
        Hlvalue::Variable(nz_l.clone()),
        Hlvalue::Variable(nz_item.clone()),
    ]);
    let fill_items = emit_list_items_read(&block_fill, layout, &item_lltype, &nz_l);
    let fill_void = variable_with_lltype("v", LowLevelType::Void);
    block_fill.borrow_mut().operations.push(SpaceOperation::new(
        "direct_call",
        vec![
            Hlvalue::Constant(arrayfill_fn),
            fill_items,
            Hlvalue::Variable(nz_item),
        ],
        Hlvalue::Variable(fill_void),
    ));
    block_fill.closeblock(vec![
        Link::new(
            vec![Hlvalue::Variable(nz_l)],
            Some(graph.returnblock.clone()),
            None,
        )
        .into_ref(),
    ]);

    let is_zero = emit_zero_or_null(
        &startblock,
        &item_lltype,
        Hlvalue::Variable(item_arg.clone()),
    );
    startblock.borrow_mut().exitswitch = Some(Hlvalue::Variable(is_zero));
    startblock.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(l.clone()),
                Hlvalue::Variable(item_arg.clone()),
            ],
            Some(block_zero),
            Some(bool_const(true)),
        )
        .into_ref(),
        Link::new(
            vec![Hlvalue::Variable(l), Hlvalue::Variable(item_arg)],
            Some(block_fill),
            Some(bool_const(false)),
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
        vec!["count".to_string(), "item".to_string()],
        func,
    ))
}

/// Synthesise `_ll_alloc_and_clear(LIST, count)` (`rlist.py`,
/// `@jit.oopspec("newlist_clear(count)")`):
///
/// ```python
/// def _ll_alloc_and_clear(LIST, count):
///     l = LIST.ll_newlist(count)
///     if malloc_zero_filled:
///         return l
///     rgc.ll_arrayclear(l.ll_items())
///     return l
/// ```
///
/// `malloc_zero_filled` collapses to `False` (translated program), so the
/// early return is dead and the body unconditionally emits `ll_newlist(count)`
/// → `rgc.ll_arrayclear(items)` → return `l`.  The `newlist_clear(count)`
/// oopspec is attached in lib.rs by CallPath (the codewriter derives the path
/// from this graph's NAME `_ll_alloc_and_clear`), so a JIT-path call lowers to
/// `new_array_clear` instead of residualizing.
fn build_ll_alloc_and_clear_helper_graph(
    name: &str,
    layout: ListLayout,
    ptr_lltype: LowLevelType,
    item_lltype: LowLevelType,
    newlist_fn: Constant,
    arrayclear_fn: Constant,
) -> Result<PyGraph, TyperError> {
    let count_arg = variable_with_lltype("count", LowLevelType::Signed);
    let startblock = Block::shared(vec![Hlvalue::Variable(count_arg.clone())]);
    let return_var = variable_with_lltype("result", ptr_lltype.clone());
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(return_var),
    );

    // l = LIST.ll_newlist(count).
    let l = variable_with_lltype("l", ptr_lltype.clone());
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "direct_call",
        vec![Hlvalue::Constant(newlist_fn), Hlvalue::Variable(count_arg)],
        Hlvalue::Variable(l.clone()),
    ));
    // rgc.ll_arrayclear(l.ll_items()).
    let items = emit_list_items_read(&startblock, layout, &item_lltype, &l);
    let clear_void = variable_with_lltype("v", LowLevelType::Void);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "direct_call",
        vec![Hlvalue::Constant(arrayclear_fn), items],
        Hlvalue::Variable(clear_void),
    ));
    startblock.closeblock(vec![
        Link::new(
            vec![Hlvalue::Variable(l)],
            Some(graph.returnblock.clone()),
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
        vec!["count".to_string()],
        func,
    ))
}

/// Synthesise `_ll_alloc_and_set_nonnull(LIST, count, item)`
/// (`rlist.py:530-537`):
///
/// ```python
/// def _ll_alloc_and_set_nonnull(LIST, count, item):
///     l = LIST.ll_newlist(count)
///     i = 0
///     while i < count:
///         l.ll_setitem_fast(i, item)
///         i += 1
///     return l
/// ```
///
/// This graph is the original loop body. `build_alloc_and_set_family`
/// mints the `look_inside_iff` wrapper (`rlib/jit.py` `look_inside_iff`:
/// `unroll_safe` on the original, a `dont_look_inside` trampoline, and
/// `if not we_are_jitted() or (isconstant(count) and count < 137)`) under
/// `{name}_look_inside_iff` and points the jit arm at that wrapper. The
/// loop itself stays four blocks: startblock `l = ll_newlist(count)` then
/// enters the header with `i = 0`; header `int_lt(i, count)` branches
/// true → body, false → return l; body `ll_setitem_fast(l, i, item)` then
/// `i += 1` back to header.
fn build_ll_alloc_and_set_nonnull_helper_graph(
    name: &str,
    ptr_lltype: LowLevelType,
    item_lltype: LowLevelType,
    newlist_fn: Constant,
    setitem_fn: Constant,
) -> Result<PyGraph, TyperError> {
    let count_arg = variable_with_lltype("count", LowLevelType::Signed);
    let item_arg = variable_with_lltype("item", item_lltype.clone());
    let startblock = Block::shared(vec![
        Hlvalue::Variable(count_arg.clone()),
        Hlvalue::Variable(item_arg.clone()),
    ]);
    let return_var = variable_with_lltype("result", ptr_lltype.clone());
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(return_var),
    );

    // Loop blocks carry (l, count, item, i) as fresh inputargs.
    let l_c = variable_with_lltype("l", ptr_lltype.clone());
    let count_c = variable_with_lltype("count", LowLevelType::Signed);
    let item_c = variable_with_lltype("item", item_lltype.clone());
    let i_c = variable_with_lltype("i", LowLevelType::Signed);
    let block_cond = Block::shared(vec![
        Hlvalue::Variable(l_c.clone()),
        Hlvalue::Variable(count_c.clone()),
        Hlvalue::Variable(item_c.clone()),
        Hlvalue::Variable(i_c.clone()),
    ]);

    let l_b = variable_with_lltype("l", ptr_lltype.clone());
    let count_b = variable_with_lltype("count", LowLevelType::Signed);
    let item_b = variable_with_lltype("item", item_lltype.clone());
    let i_b = variable_with_lltype("i", LowLevelType::Signed);
    let block_body = Block::shared(vec![
        Hlvalue::Variable(l_b.clone()),
        Hlvalue::Variable(count_b.clone()),
        Hlvalue::Variable(item_b.clone()),
        Hlvalue::Variable(i_b.clone()),
    ]);

    // startblock: l = ll_newlist(count); enter header with i = 0.
    let l = variable_with_lltype("l", ptr_lltype.clone());
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "direct_call",
        vec![
            Hlvalue::Constant(newlist_fn),
            Hlvalue::Variable(count_arg.clone()),
        ],
        Hlvalue::Variable(l.clone()),
    ));
    startblock.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(l),
                Hlvalue::Variable(count_arg),
                Hlvalue::Variable(item_arg),
                signed_const(0),
            ],
            Some(block_cond.clone()),
            None,
        )
        .into_ref(),
    ]);

    // header: int_lt(i, count). True -> body; False -> return l.
    let cond = variable_with_lltype("cond", LowLevelType::Bool);
    block_cond.borrow_mut().operations.push(SpaceOperation::new(
        "int_lt",
        vec![
            Hlvalue::Variable(i_c.clone()),
            Hlvalue::Variable(count_c.clone()),
        ],
        Hlvalue::Variable(cond.clone()),
    ));
    block_cond.borrow_mut().exitswitch = Some(Hlvalue::Variable(cond));
    block_cond.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(l_c.clone()),
                Hlvalue::Variable(count_c),
                Hlvalue::Variable(item_c),
                Hlvalue::Variable(i_c),
            ],
            Some(block_body.clone()),
            Some(bool_const(true)),
        )
        .into_ref(),
        Link::new(
            vec![Hlvalue::Variable(l_c)],
            Some(graph.returnblock.clone()),
            Some(bool_const(false)),
        )
        .into_ref(),
    ]);

    // body: ll_setitem_fast(l, i, item); i += 1.
    let set_void = variable_with_lltype("v", LowLevelType::Void);
    block_body.borrow_mut().operations.push(SpaceOperation::new(
        "direct_call",
        vec![
            Hlvalue::Constant(setitem_fn),
            Hlvalue::Variable(l_b.clone()),
            Hlvalue::Variable(i_b.clone()),
            Hlvalue::Variable(item_b.clone()),
        ],
        Hlvalue::Variable(set_void),
    ));
    let i_next = variable_with_lltype("i", LowLevelType::Signed);
    block_body.borrow_mut().operations.push(SpaceOperation::new(
        "int_add",
        vec![Hlvalue::Variable(i_b), signed_const(1)],
        Hlvalue::Variable(i_next.clone()),
    ));
    block_body.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(l_b),
                Hlvalue::Variable(count_b),
                Hlvalue::Variable(item_b),
                Hlvalue::Variable(i_next),
            ],
            Some(block_cond),
            None,
        )
        .into_ref(),
    ]);

    let mut func = GraphFunc::new(
        name.to_string(),
        Constant::new(ConstValue::Dict(Default::default())),
    );
    // `look_inside_iff` (`rlib/jit.py`): `unroll_safe(func)` then
    // `func._annspecialcase_ = "specialize:call_location"`.
    func._jit_unroll_safe_ = true;
    func.annspecialcase = Some("specialize:call_location".to_string());
    graph.func = Some(func.clone());
    Ok(helper_pygraph_from_graph(
        graph,
        vec!["count".to_string(), "item".to_string()],
        func,
    ))
}

/// Function pointer whose `_name` is the CallPath `lib.rs` marks
/// `jit.isconstant`. Spine B splits that name on `::` so
/// `rewrite_op_direct_call` emits `int_isconstant`.
fn isconstant_intrinsic_funcptr(rtyper: &RPythonTyper) -> Result<Constant, TyperError> {
    jit_isconstant_intrinsic_funcptr(rtyper, LowLevelType::Signed)
}

/// `rlib/jit.py isconstant`: the interpreter fallback is
/// `NonConstant(False)` inside the marked intrinsic; the traced path is
/// the oopspec `jit.isconstant`, rewritten to `int_isconstant`.
pub(crate) fn build_ll_alloc_and_set_isconstant_helper_graph(
    rtyper: &RPythonTyper,
    name: &str,
) -> Result<PyGraph, TyperError> {
    let value = variable_with_lltype("value", LowLevelType::Signed);
    let startblock = Block::shared(vec![Hlvalue::Variable(value.clone())]);
    let return_var = variable_with_lltype("result", LowLevelType::Bool);
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(return_var),
    );
    let result = variable_with_lltype("result", LowLevelType::Bool);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "direct_call",
        vec![
            Hlvalue::Constant(isconstant_intrinsic_funcptr(rtyper)?),
            Hlvalue::Variable(value),
        ],
        Hlvalue::Variable(result.clone()),
    ));
    startblock.closeblock(vec![
        Link::new(
            vec![Hlvalue::Variable(result)],
            Some(graph.returnblock.clone()),
            None,
        )
        .into_ref(),
    ]);
    let mut func = GraphFunc::new(
        name.to_string(),
        Constant::new(ConstValue::Dict(Default::default())),
    );
    // `rlib/jit.py isconstant` is `@specialize.call_location()`.
    func.annspecialcase = Some("specialize:call_location".to_string());
    graph.func = Some(func.clone());
    Ok(helper_pygraph_from_graph(
        graph,
        vec!["value".to_string()],
        func,
    ))
}

/// `look_inside_iff`'s `@dont_look_inside` trampoline: one `direct_call`
/// of the original nonnull loop.
fn build_ll_alloc_and_set_trampoline_helper_graph(
    name: &str,
    ptr_lltype: LowLevelType,
    item_lltype: LowLevelType,
    orig_fn: Constant,
) -> Result<PyGraph, TyperError> {
    let count_arg = variable_with_lltype("count", LowLevelType::Signed);
    let item_arg = variable_with_lltype("item", item_lltype);
    let startblock = Block::shared(vec![
        Hlvalue::Variable(count_arg.clone()),
        Hlvalue::Variable(item_arg.clone()),
    ]);
    let return_var = variable_with_lltype("result", ptr_lltype.clone());
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(return_var),
    );
    let res = variable_with_lltype("result", ptr_lltype);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "direct_call",
        vec![
            Hlvalue::Constant(orig_fn),
            Hlvalue::Variable(count_arg),
            Hlvalue::Variable(item_arg),
        ],
        Hlvalue::Variable(res.clone()),
    ));
    startblock.closeblock(vec![
        Link::new(
            vec![Hlvalue::Variable(res)],
            Some(graph.returnblock.clone()),
            None,
        )
        .into_ref(),
    ]);
    let mut func = GraphFunc::new(
        name.to_string(),
        Constant::new(ConstValue::Dict(Default::default())),
    );
    // `@dont_look_inside` (`rlib/jit.py` `look_inside_iff`); the trampoline
    // also receives `specialize:call_location`.
    func._jit_look_inside_ = Some(false);
    func.annspecialcase = Some("specialize:call_location".to_string());
    graph.func = Some(func.clone());
    Ok(helper_pygraph_from_graph(
        graph,
        vec!["count".to_string(), "item".to_string()],
        func,
    ))
}

/// `rlib/jit.py look_inside_iff` wrapper around the nonnull loop:
///
/// ```python
/// def f(count, item):
///     if not we_are_jitted() or (isconstant(count) and count < 137):
///         return orig(count, item)
///     else:
///         return trampoline(count, item)
/// ```
///
/// `we_are_jitted` is the `SpecTag` exitswitch (true link first, matching
/// [`build_ll_alloc_and_set_helper_graph`]). The predicate short-circuits:
/// `isconstant` false goes to the trampoline, true checks `count < 137`.
fn build_ll_alloc_and_set_look_inside_iff_helper_graph(
    name: &str,
    ptr_lltype: LowLevelType,
    item_lltype: LowLevelType,
    orig_fn: Constant,
    trampoline_fn: Constant,
    isconstant_fn: Constant,
) -> Result<PyGraph, TyperError> {
    let count_arg = variable_with_lltype("count", LowLevelType::Signed);
    let item_arg = variable_with_lltype("item", item_lltype.clone());
    let startblock = Block::shared(vec![
        Hlvalue::Variable(count_arg.clone()),
        Hlvalue::Variable(item_arg.clone()),
    ]);
    let return_var = variable_with_lltype("result", ptr_lltype.clone());
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(return_var),
    );

    let orig_count = variable_with_lltype("count", LowLevelType::Signed);
    let orig_item = variable_with_lltype("item", item_lltype.clone());
    let block_orig = Block::shared(vec![
        Hlvalue::Variable(orig_count.clone()),
        Hlvalue::Variable(orig_item.clone()),
    ]);
    let orig_res = variable_with_lltype("result", ptr_lltype.clone());
    block_orig.borrow_mut().operations.push(SpaceOperation::new(
        "direct_call",
        vec![
            Hlvalue::Constant(orig_fn),
            Hlvalue::Variable(orig_count),
            Hlvalue::Variable(orig_item),
        ],
        Hlvalue::Variable(orig_res.clone()),
    ));
    block_orig.closeblock(vec![
        Link::new(
            vec![Hlvalue::Variable(orig_res)],
            Some(graph.returnblock.clone()),
            None,
        )
        .into_ref(),
    ]);

    let tr_count = variable_with_lltype("count", LowLevelType::Signed);
    let tr_item = variable_with_lltype("item", item_lltype.clone());
    let block_tramp = Block::shared(vec![
        Hlvalue::Variable(tr_count.clone()),
        Hlvalue::Variable(tr_item.clone()),
    ]);
    let tr_res = variable_with_lltype("result", ptr_lltype);
    block_tramp
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "direct_call",
            vec![
                Hlvalue::Constant(trampoline_fn),
                Hlvalue::Variable(tr_count),
                Hlvalue::Variable(tr_item),
            ],
            Hlvalue::Variable(tr_res.clone()),
        ));
    block_tramp.closeblock(vec![
        Link::new(
            vec![Hlvalue::Variable(tr_res)],
            Some(graph.returnblock.clone()),
            None,
        )
        .into_ref(),
    ]);

    let lt_count = variable_with_lltype("count", LowLevelType::Signed);
    let lt_item = variable_with_lltype("item", item_lltype.clone());
    let block_lt = Block::shared(vec![
        Hlvalue::Variable(lt_count.clone()),
        Hlvalue::Variable(lt_item.clone()),
    ]);
    let below = variable_with_lltype("below", LowLevelType::Bool);
    block_lt.borrow_mut().operations.push(SpaceOperation::new(
        "int_lt",
        vec![Hlvalue::Variable(lt_count.clone()), signed_const(137)],
        Hlvalue::Variable(below.clone()),
    ));
    block_lt.borrow_mut().exitswitch = Some(Hlvalue::Variable(below));
    block_lt.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(lt_count.clone()),
                Hlvalue::Variable(lt_item.clone()),
            ],
            Some(block_orig.clone()),
            Some(bool_const(true)),
        )
        .into_ref(),
        Link::new(
            vec![Hlvalue::Variable(lt_count), Hlvalue::Variable(lt_item)],
            Some(block_tramp.clone()),
            Some(bool_const(false)),
        )
        .into_ref(),
    ]);

    let pred_count = variable_with_lltype("count", LowLevelType::Signed);
    let pred_item = variable_with_lltype("item", item_lltype);
    let block_pred = Block::shared(vec![
        Hlvalue::Variable(pred_count.clone()),
        Hlvalue::Variable(pred_item.clone()),
    ]);
    let is_const = variable_with_lltype("is_constant", LowLevelType::Bool);
    block_pred.borrow_mut().operations.push(SpaceOperation::new(
        "direct_call",
        vec![
            Hlvalue::Constant(isconstant_fn),
            Hlvalue::Variable(pred_count.clone()),
        ],
        Hlvalue::Variable(is_const.clone()),
    ));
    block_pred.borrow_mut().exitswitch = Some(Hlvalue::Variable(is_const));
    block_pred.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(pred_count.clone()),
                Hlvalue::Variable(pred_item.clone()),
            ],
            Some(block_lt),
            Some(bool_const(true)),
        )
        .into_ref(),
        Link::new(
            vec![Hlvalue::Variable(pred_count), Hlvalue::Variable(pred_item)],
            Some(block_tramp),
            Some(bool_const(false)),
        )
        .into_ref(),
    ]);

    startblock.borrow_mut().exitswitch = Some(Hlvalue::Constant(Constant::with_concretetype(
        ConstValue::SpecTag(WE_ARE_JITTED_TAG_ID),
        LowLevelType::Bool,
    )));
    startblock.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(count_arg.clone()),
                Hlvalue::Variable(item_arg.clone()),
            ],
            Some(block_pred),
            Some(bool_const(true)),
        )
        .into_ref(),
        Link::new(
            vec![Hlvalue::Variable(count_arg), Hlvalue::Variable(item_arg)],
            Some(block_orig),
            Some(bool_const(false)),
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
        vec!["count".to_string(), "item".to_string()],
        func,
    ))
}

/// Synthesise `ll_copy(RESLIST, l)` (`rpython/rtyper/rlist.py`):
///
/// ```python
/// def ll_copy(RESLIST, l):
///     length = l.ll_length()
///     new_lst = RESLIST.ll_newlist(length)
///     ll_arraycopy(l, new_lst, 0, 0, length)
///     return new_lst
/// ```
///
/// `l` is the source (`source_layout`); the `RESLIST` result is `result_layout`
/// (`list(x)` yields a resized list, but a non-resized result is handled too).
/// The length / items reads are layout-parameterised exactly like the
/// getitem / extend CFGs.
#[allow(clippy::too_many_arguments)]
fn build_ll_copy_helper_graph(
    rtyper: &RPythonTyper,
    name: &str,
    source_layout: ListLayout,
    result_layout: ListLayout,
    source_ptr_lltype: LowLevelType,
    result_ptr_lltype: LowLevelType,
    item_lltype: LowLevelType,
    newlist: &LowLevelFunction,
    arraycopy: &LowLevelFunction,
) -> Result<PyGraph, TyperError> {
    let newlist_const = sub_helper_funcptr_constant(rtyper, newlist)?;
    let copy_const = sub_helper_funcptr_constant(rtyper, arraycopy)?;

    let l_arg = variable_with_lltype("l", source_ptr_lltype);
    let startblock = Block::shared(vec![Hlvalue::Variable(l_arg.clone())]);
    let return_var = variable_with_lltype("result", result_ptr_lltype.clone());
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(return_var),
    );

    // length = l.ll_length() (per source layout).
    let length = emit_list_length_read(&startblock, source_layout, &l_arg);
    // new_lst = RESLIST.ll_newlist(length).
    let new_lst = variable_with_lltype("new_lst", result_ptr_lltype);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "direct_call",
        vec![
            Hlvalue::Constant(newlist_const),
            Hlvalue::Variable(length.clone()),
        ],
        Hlvalue::Variable(new_lst.clone()),
    ));
    // src/dst items (per layout): a FixedSizeListRepr value IS its items array;
    // the resized header reaches the array through `items`; a Rust Vec
    // header through `ptr`.
    let src_items = emit_list_items_read(&startblock, source_layout, &item_lltype, &l_arg);
    let dst_items = emit_list_items_read(&startblock, result_layout, &item_lltype, &new_lst);
    // ll_arraycopy(src_items, dst_items, 0, 0, length) — 0-to-0 full copy
    // (`rlist.py` `ll_copy`). A RustVec source uses the sibling
    // `ll_copy_raw_array_to_raw_array` with the same five-arg ABI.
    let copy_void = variable_with_lltype("v", LowLevelType::Void);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "direct_call",
        vec![
            Hlvalue::Constant(copy_const),
            src_items,
            dst_items,
            signed_const(0),
            signed_const(0),
            Hlvalue::Variable(length.clone()),
        ],
        Hlvalue::Variable(copy_void),
    ));
    emit_rustvec_len_store(&startblock, result_layout, &new_lst, &length);
    startblock.closeblock(vec![
        Link::new(
            vec![Hlvalue::Variable(new_lst)],
            Some(graph.returnblock.clone()),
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
        vec!["l".to_string()],
        func,
    ))
}

/// `functionptr` constant whose `_name` is the single-segment leaf
/// `lower_graph` splits on `::`. A full `vec_helper_path` stays on
/// [`rust_vec_newhint_funcptr`].
fn named_helper_funcptr(
    name: &str,
    args: Vec<LowLevelType>,
    result: LowLevelType,
) -> Result<Constant, TyperError> {
    let fptr = functionptr(
        FuncType { args, result },
        name,
        None,
        Some(name.to_string()),
    );
    let fptr_type = LowLevelType::Ptr(Box::new(fptr._TYPE.clone()));
    inputconst_from_lltype(&fptr_type, &ConstValue::LLPtr(Box::new(fptr)))
}

/// `ll_fixed_length` (`lltypesystem/rlist.py`) as a named funcptr.
/// The body is [`build_ll_fixed_length_helper_graph`]; this constant
/// does not register that graph.
fn ll_fixed_length_funcptr(ptr_ll: &LowLevelType) -> Result<Constant, TyperError> {
    named_helper_funcptr(
        "ll_fixed_length",
        vec![ptr_ll.clone()],
        LowLevelType::Signed,
    )
}

/// `lltype.typeOf(ptr).TO` for a pointer to an array.
fn ptr_array_lltype(ptr_ll: &LowLevelType) -> Result<LowLevelType, TyperError> {
    let LowLevelType::Ptr(ptr) = ptr_ll else {
        return Err(TyperError::message(format!(
            "get_raw_buf: {ptr_ll:?} is not a Ptr"
        )));
    };
    let PtrTarget::Array(arr) = &ptr.TO else {
        return Err(TyperError::message(format!(
            "get_raw_buf: {}.TO is not an Array",
            ptr_ll.short_name()
        )));
    };
    Ok(LowLevelType::Array(Box::new(arr.clone())))
}

/// `get_raw_buf` (`rrawarray.py`), `_always_inline_`:
///
/// ```python
/// ofs = llmemory.itemoffsetof(lltype.typeOf(ptr).TO, 0)
/// return llmemory.cast_ptr_to_adr(ptr) + ofs
/// ```
///
/// Same `cast_ptr_to_adr` + `adr_add` of `itemoffsetof` as
/// `build_copy_string_to_raw_helper_graph`.
fn emit_get_raw_buf(
    block: &BlockRef,
    ptr: &Variable,
    array_ty: &LowLevelType,
    adr_name: &str,
    buf_name: &str,
) -> Result<Variable, TyperError> {
    let ofs = itemoffsetof(array_ty, 0).map_err(TyperError::message)?;
    let adr = variable_with_lltype(adr_name, LowLevelType::Address);
    block.borrow_mut().operations.push(SpaceOperation::new(
        "cast_ptr_to_adr",
        vec![Hlvalue::Variable(ptr.clone())],
        Hlvalue::Variable(adr.clone()),
    ));
    let buf = variable_with_lltype(buf_name, LowLevelType::Address);
    block.borrow_mut().operations.push(SpaceOperation::new(
        "adr_add",
        vec![
            Hlvalue::Variable(adr),
            constant_with_lltype(ConstValue::AddressOffset(ofs), LowLevelType::Signed),
        ],
        Hlvalue::Variable(buf.clone()),
    ));
    Ok(buf)
}

/// `ll_copy_list_to_raw_array` (`rrawarray.py`). `@jit.dont_look_inside`:
/// the JIT must not inline the GC-address `raw_memcopy`.
///
/// ```python
/// def ll_copy_list_to_raw_array(ll_list, dst_ptr):
///     ITEM = lltype.typeOf(dst_ptr).TO.OF
///     size = llmemory.sizeof(ITEM) * ll_list.ll_length()
///     src_adr = get_raw_buf(ll_list.ll_items())
///     dst_adr = get_raw_buf(dst_ptr)
///     llmemory.raw_memcopy(src_adr, dst_adr, size)
/// ```
///
/// A `FixedSizeListRepr` value is its items array, so `ll_items()` is
/// `l` and `ll_length` is `ll_fixed_length`. `int_mul` takes
/// `sizeof(ITEM)` then the length, as `build_copy_string_to_raw_helper_graph`
/// does. No keepalive: MiniMark `must_split_gc_address_space()` is false.
pub(crate) fn build_ll_copy_list_to_raw_array_helper_graph(
    name: &str,
    item: &LowLevelType,
) -> Result<PyGraph, TyperError> {
    let src_ptr_ll = items_array_ptr_lltype(item);
    let dst_ptr_ll = rust_vec_items_array_ptr_lltype(item);
    let src_array = ptr_array_lltype(&src_ptr_ll)?;
    let dst_array = ptr_array_lltype(&dst_ptr_ll)?;
    let l_arg = variable_with_lltype("l", src_ptr_ll.clone());
    let dst_arg = variable_with_lltype("dst_ptr", dst_ptr_ll);
    let startblock = Block::shared(vec![
        Hlvalue::Variable(l_arg.clone()),
        Hlvalue::Variable(dst_arg.clone()),
    ]);
    let return_var = variable_with_lltype("result", LowLevelType::Void);
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(return_var),
    );

    let length = variable_with_lltype("length", LowLevelType::Signed);
    let c_len = ll_fixed_length_funcptr(&src_ptr_ll)?;
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "direct_call",
        vec![Hlvalue::Constant(c_len), Hlvalue::Variable(l_arg.clone())],
        Hlvalue::Variable(length.clone()),
    ));
    let size = sizeof(item, None).map_err(TyperError::message)?;
    let nbytes = variable_with_lltype("nbytes", LowLevelType::Signed);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "int_mul",
        vec![
            constant_with_lltype(size, LowLevelType::Signed),
            Hlvalue::Variable(length),
        ],
        Hlvalue::Variable(nbytes.clone()),
    ));
    let src_buf = emit_get_raw_buf(&startblock, &l_arg, &src_array, "src_adr", "src_buf")?;
    let dst_buf = emit_get_raw_buf(&startblock, &dst_arg, &dst_array, "dst_adr", "dst_buf")?;
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "raw_memcopy",
        vec![
            Hlvalue::Variable(src_buf),
            Hlvalue::Variable(dst_buf),
            Hlvalue::Variable(nbytes),
        ],
        Hlvalue::Variable(variable_with_lltype("v", LowLevelType::Void)),
    ));
    startblock.closeblock(vec![
        Link::new(
            vec![Hlvalue::Constant(Constant::with_concretetype(
                ConstValue::None,
                LowLevelType::Void,
            ))],
            Some(graph.returnblock.clone()),
            None,
        )
        .into_ref(),
    ]);

    let mut func = GraphFunc::new(
        name.to_string(),
        Constant::new(ConstValue::Dict(Default::default())),
    );
    // `rrawarray.py` `ll_copy_list_to_raw_array`: `@jit.dont_look_inside`.
    func._jit_look_inside_ = Some(false);
    graph.func = Some(func.clone());
    Ok(helper_pygraph_from_graph(
        graph,
        vec!["l".to_string(), "dst_ptr".to_string()],
        func,
    ))
}

/// One `ll_copy_list_to_raw_array_{segment}` graph per item lowleveltype.
///
/// `Signed` and `Unsigned` stay distinct (`rust_vec_item_key_segment`).
/// Both still memcpy a word; the native leaf they residualize to is
/// shared (`vec_item_kind_of` → `VecItemKind::Int` → `_i`). Memoised
/// by [`RPythonTyper::lowlevel_helper_function_with_builder`].
#[cfg(test)]
pub(crate) fn ll_copy_list_to_raw_array_helper(
    rtyper: &RPythonTyper,
    item: &LowLevelType,
) -> Result<LowLevelFunction, TyperError> {
    let segment = rust_vec_item_key_segment(item).ok_or_else(|| {
        TyperError::message(format!(
            "ll_copy_list_to_raw_array: item lltype {} has no key segment",
            item.short_name()
        ))
    })?;
    let name = format!("ll_copy_list_to_raw_array_{segment}");
    let item_for_builder = item.clone();
    let name_for_builder = name.clone();
    rtyper.lowlevel_helper_function_with_builder(
        name,
        vec![
            items_array_ptr_lltype(item),
            rust_vec_items_array_ptr_lltype(item),
        ],
        LowLevelType::Void,
        move |_rtyper, _args, _result| {
            build_ll_copy_list_to_raw_array_helper_graph(&name_for_builder, &item_for_builder)
        },
    )
}

/// Sibling of `ll_copy_list_to_raw_array` (`rrawarray.py`) for a raw
/// nolength `Ptr(Array(ITEM))` on both sides. `@jit.dont_look_inside`.
///
/// ```python
/// def ll_copy_raw_array_to_raw_array(source, dest, source_start, dest_start, length):
///     ITEM = lltype.typeOf(dest).TO.OF
///     size = llmemory.sizeof(ITEM) * length
///     src_adr = get_raw_buf(source) + sizeof(ITEM) * source_start
///     dst_adr = get_raw_buf(dest) + sizeof(ITEM) * dest_start
///     llmemory.raw_memcopy(src_adr, dst_adr, size)
/// ```
///
/// `list(v)` / `ll_copy` pass `source_start = dest_start = 0`. Getslice
/// passes a nonzero `source_start`. No keepalive: MiniMark
/// `must_split_gc_address_space()` is false.
pub(crate) fn build_ll_copy_raw_array_to_raw_array_helper_graph(
    name: &str,
    item: &LowLevelType,
) -> Result<PyGraph, TyperError> {
    let items_ptr = rust_vec_items_array_ptr_lltype(item);
    let array_ty = ptr_array_lltype(&items_ptr)?;
    let src_arg = variable_with_lltype("source", items_ptr.clone());
    let dst_arg = variable_with_lltype("dest", items_ptr);
    let src_start = variable_with_lltype("source_start", LowLevelType::Signed);
    let dst_start = variable_with_lltype("dest_start", LowLevelType::Signed);
    let length = variable_with_lltype("length", LowLevelType::Signed);
    let startblock = Block::shared(vec![
        Hlvalue::Variable(src_arg.clone()),
        Hlvalue::Variable(dst_arg.clone()),
        Hlvalue::Variable(src_start.clone()),
        Hlvalue::Variable(dst_start.clone()),
        Hlvalue::Variable(length.clone()),
    ]);
    let return_var = variable_with_lltype("result", LowLevelType::Void);
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(return_var),
    );

    let size = sizeof(item, None).map_err(TyperError::message)?;
    let size_c = constant_with_lltype(size, LowLevelType::Signed);
    let nbytes = variable_with_lltype("nbytes", LowLevelType::Signed);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "int_mul",
        vec![size_c.clone(), Hlvalue::Variable(length)],
        Hlvalue::Variable(nbytes.clone()),
    ));
    let src_scale = variable_with_lltype("src_scale", LowLevelType::Signed);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "int_mul",
        vec![size_c.clone(), Hlvalue::Variable(src_start)],
        Hlvalue::Variable(src_scale.clone()),
    ));
    let dst_scale = variable_with_lltype("dst_scale", LowLevelType::Signed);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "int_mul",
        vec![size_c, Hlvalue::Variable(dst_start)],
        Hlvalue::Variable(dst_scale.clone()),
    ));
    let src_buf = emit_get_raw_buf(&startblock, &src_arg, &array_ty, "src_adr", "src_buf")?;
    let dst_buf = emit_get_raw_buf(&startblock, &dst_arg, &array_ty, "dst_adr", "dst_buf")?;
    let src_adr = variable_with_lltype("src_adr", LowLevelType::Address);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "adr_add",
        vec![Hlvalue::Variable(src_buf), Hlvalue::Variable(src_scale)],
        Hlvalue::Variable(src_adr.clone()),
    ));
    let dst_adr = variable_with_lltype("dst_adr", LowLevelType::Address);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "adr_add",
        vec![Hlvalue::Variable(dst_buf), Hlvalue::Variable(dst_scale)],
        Hlvalue::Variable(dst_adr.clone()),
    ));
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "raw_memcopy",
        vec![
            Hlvalue::Variable(src_adr),
            Hlvalue::Variable(dst_adr),
            Hlvalue::Variable(nbytes),
        ],
        Hlvalue::Variable(variable_with_lltype("v", LowLevelType::Void)),
    ));
    startblock.closeblock(vec![
        Link::new(
            vec![Hlvalue::Constant(Constant::with_concretetype(
                ConstValue::None,
                LowLevelType::Void,
            ))],
            Some(graph.returnblock.clone()),
            None,
        )
        .into_ref(),
    ]);

    let mut func = GraphFunc::new(
        name.to_string(),
        Constant::new(ConstValue::Dict(Default::default())),
    );
    // `rrawarray.py` `ll_copy_list_to_raw_array`: `@jit.dont_look_inside`.
    func._jit_look_inside_ = Some(false);
    graph.func = Some(func.clone());
    Ok(helper_pygraph_from_graph(
        graph,
        vec![
            "source".to_string(),
            "dest".to_string(),
            "source_start".to_string(),
            "dest_start".to_string(),
            "length".to_string(),
        ],
        func,
    ))
}

/// `ll_copy` (`rlist.py`) of a `FixedSizeListRepr` into a raw `Vec`.
/// No oopspec: the JIT inlines this graph. The item copy is
/// `ll_copy_list_to_raw_array`, which stays residual.
///
/// ```python
/// def ll_copy(RESLIST, l):
///     length = l.ll_length()
///     new_lst = RESLIST.ll_newlist(length)
///     ll_arraycopy(l, new_lst, 0, 0, length)
///     return new_lst
/// ```
///
/// `RESLIST.ll_newlist` on a raw `Vec` is `VecOp::NewHint`
/// (`ll_vec_newlist_hint_*`). `NewHint` leaves `len = 0` until
/// [`emit_rustvec_len_store`]. `l.ll_length()` is `ll_fixed_length`.
///
/// `item` is both the source array item and the result header item.
#[cfg(test)]
pub(crate) fn build_ll_vec_copy_from_fixed_list_helper_graph(
    name: &str,
    item: &LowLevelType,
) -> Result<PyGraph, TyperError> {
    let result_ll = rust_vec_lltype(item);
    build_ll_vec_copy_from_fixed_list_into_graph(name, item, &result_ll)
}

/// Same as [`build_ll_vec_copy_from_fixed_list_helper_graph`], but the
/// result header may be a different one-word item than the source list.
///
/// `externalvsinternal(..., gcref=True)` stores a GC pointer list as
/// `GCREF`. `RustVecRepr` keeps the external pointer (`OBJECTPTR` for
/// `SomeRustVec::for_kind(Ref)`). `ll_copy_list_to_raw_array` still
/// `raw_memcopy`s that one word. The segment is the source item's
/// (`ll_copy_list_to_raw_array_{segment}`); `result_ll` is the header
/// `translate_hl_to_ll` expects.
pub(crate) fn build_ll_vec_copy_from_fixed_list_into_graph(
    name: &str,
    src_item: &LowLevelType,
    result_ll: &LowLevelType,
) -> Result<PyGraph, TyperError> {
    let segment = rust_vec_item_key_segment(src_item).ok_or_else(|| {
        TyperError::message(format!(
            "ll_vec_copy_from_fixed_list: item lltype {} has no key segment",
            src_item.short_name()
        ))
    })?;
    let dst_item = rust_vec_item_lltype(result_ll).ok_or_else(|| {
        TyperError::message(
            "ll_vec_copy_from_fixed_list: result is not a RustVec header".to_string(),
        )
    })?;
    if rust_vec_item_kind_of_item(dst_item).is_none() {
        return Err(rust_vec_no_leaf_error("ll_copy", dst_item));
    }
    let dst_ptr_ll = rust_vec_ptr_lltype(result_ll).ok_or_else(|| {
        TyperError::message(
            "ll_vec_copy_from_fixed_list: RustVec header has no ptr field".to_string(),
        )
    })?;
    let src_ptr_ll = items_array_ptr_lltype(src_item);
    let l_arg = variable_with_lltype("l", src_ptr_ll.clone());
    let startblock = Block::shared(vec![Hlvalue::Variable(l_arg.clone())]);
    let return_var = variable_with_lltype("result", result_ll.clone());
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(return_var),
    );

    let length = variable_with_lltype("length", LowLevelType::Signed);
    let c_len = ll_fixed_length_funcptr(&src_ptr_ll)?;
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "direct_call",
        vec![Hlvalue::Constant(c_len), Hlvalue::Variable(l_arg.clone())],
        Hlvalue::Variable(length.clone()),
    ));
    let new_lst = variable_with_lltype("new_lst", result_ll.clone());
    let c_newhint = rust_vec_newhint_funcptr(dst_item, result_ll)?;
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "direct_call",
        vec![
            Hlvalue::Constant(c_newhint),
            Hlvalue::Variable(length.clone()),
        ],
        Hlvalue::Variable(new_lst.clone()),
    ));
    let dst_ptr = variable_with_lltype("dst_ptr", dst_ptr_ll.clone());
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "getfield",
        vec![Hlvalue::Variable(new_lst.clone()), void_field_const("ptr")],
        Hlvalue::Variable(dst_ptr.clone()),
    ));
    let copy_name = format!("ll_copy_list_to_raw_array_{segment}");
    let c_copy = named_helper_funcptr(
        &copy_name,
        vec![src_ptr_ll, dst_ptr_ll.clone()],
        LowLevelType::Void,
    )?;
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "direct_call",
        vec![
            Hlvalue::Constant(c_copy),
            Hlvalue::Variable(l_arg),
            Hlvalue::Variable(dst_ptr),
        ],
        Hlvalue::Variable(variable_with_lltype("v", LowLevelType::Void)),
    ));
    emit_rustvec_len_store(&startblock, ListLayout::RustVec, &new_lst, &length);
    startblock.closeblock(vec![
        Link::new(
            vec![Hlvalue::Variable(new_lst)],
            Some(graph.returnblock.clone()),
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
        vec!["l".to_string()],
        func,
    ))
}

/// One `ll_vec_copy_from_fixed_list_{segment}` graph per item lowleveltype.
///
/// The callee graphs (`ll_fixed_length`, `ll_copy_list_to_raw_array_{segment}`)
/// are named funcptrs, so this builder does not register them.
/// Memoised by [`RPythonTyper::lowlevel_helper_function_with_builder`].
pub(crate) fn ll_vec_copy_from_fixed_list_helper(
    rtyper: &RPythonTyper,
    item: &LowLevelType,
) -> Result<LowLevelFunction, TyperError> {
    let result_ll = rust_vec_lltype(item);
    ll_vec_copy_from_fixed_list_into(rtyper, item, &result_ll)
}

/// [`ll_vec_copy_from_fixed_list_helper`] whose result is `result_ll`.
///
/// The name stays `ll_vec_copy_from_fixed_list_{segment}` of the source
/// item. The memo key is `(name, args, result)`, so a `GCREF` list copied
/// into an `OBJECTPTR` header does not reuse the equal-item graph.
pub(crate) fn ll_vec_copy_from_fixed_list_into(
    rtyper: &RPythonTyper,
    src_item: &LowLevelType,
    result_ll: &LowLevelType,
) -> Result<LowLevelFunction, TyperError> {
    let segment = rust_vec_item_key_segment(src_item).ok_or_else(|| {
        TyperError::message(format!(
            "ll_vec_copy_from_fixed_list: item lltype {} has no key segment",
            src_item.short_name()
        ))
    })?;
    let name = format!("ll_vec_copy_from_fixed_list_{segment}");
    let src_for_builder = src_item.clone();
    let result_for_builder = result_ll.clone();
    let name_for_builder = name.clone();
    rtyper.lowlevel_helper_function_with_builder(
        name,
        vec![items_array_ptr_lltype(src_item)],
        result_ll.clone(),
        move |_rtyper, _args, _result| {
            build_ll_vec_copy_from_fixed_list_into_graph(
                &name_for_builder,
                &src_for_builder,
                &result_for_builder,
            )
        },
    )
}

/// Emit `new_lst = RESLIST.ll_newlist(newlength)` then
/// `ll_arraycopy(src_items, dst_items, src_start, 0, newlength)`, and close
/// `block` returning `new_lst`. Shared tail of the three `ll_listslice_*`
/// helper graphs — the only per-kind difference (`ll_listslice_%s`,
/// rlist.py:883-911) is how `newlength` and `src_start` are computed, which
/// the caller has already materialised into `block`.
#[expect(
    clippy::too_many_arguments,
    reason = "The parameter order mirrors the corresponding RPython translation routine; grouping arguments into a Rust-only context object would obscure line-by-line parity and ownership"
)]
fn emit_listslice_alloc_and_copy(
    block: &BlockRef,
    returnblock: &BlockRef,
    source_layout: ListLayout,
    result_ptr_lltype: LowLevelType,
    item_lltype: &LowLevelType,
    newlist_const: Constant,
    copy_const: Constant,
    l: &Variable,
    src_start: Hlvalue,
    newlength: &Variable,
) {
    // The result repr (`hop.r_result`) is a fixed list when the slice is never
    // resized (`ListDef.offspring` keeps `resized=False`), so `ll_newlist`
    // returns a bare `Ptr(GcArray)` with no `items` field; a resized result is
    // a header reaching its array through `items`; a Rust Vec result is a raw
    // `{ptr, len, cap}` header reaching its array through `ptr`.  Read the
    // result layout off its pointer lltype and branch `dst_items` the same way
    // `src_items` branches on `source_layout` (`ll_arraycopy` uses
    // `dest.ll_items()`, rlist.py, which is `ll_fixed_items(l) = l` for a
    // fixed list).
    let result_layout = list_layout_from_lltype(&result_ptr_lltype)
        .expect("getslice result lltype must be a list pointer");
    // l = RESLIST.ll_newlist(newlength). For a RustVec result this is
    // `VecOp::NewHint` / `ll_vec_newlist_hint_*` (len stays 0 until the
    // store after the copy).
    let new_lst = variable_with_lltype("new_lst", result_ptr_lltype);
    block.borrow_mut().operations.push(SpaceOperation::new(
        "direct_call",
        vec![
            Hlvalue::Constant(newlist_const),
            Hlvalue::Variable(newlength.clone()),
        ],
        Hlvalue::Variable(new_lst.clone()),
    ));
    // src items (per source layout): a fixed list IS its items array; a resized
    // header reaches the array through `items`; a Rust Vec header through `ptr`.
    let src_items = emit_list_items_read(block, source_layout, item_lltype, l);
    let dst_items = emit_list_items_read(block, result_layout, item_lltype, &new_lst);
    // ll_arraycopy(src_items, dst_items, src_start, 0, newlength).
    let copy_void = variable_with_lltype("v", LowLevelType::Void);
    block.borrow_mut().operations.push(SpaceOperation::new(
        "direct_call",
        vec![
            Hlvalue::Constant(copy_const),
            src_items,
            dst_items,
            src_start,
            signed_const(0),
            Hlvalue::Variable(newlength.clone()),
        ],
        Hlvalue::Variable(copy_void),
    ));
    emit_rustvec_len_store(block, result_layout, &new_lst, newlength);
    block.closeblock(vec![
        Link::new(
            vec![Hlvalue::Variable(new_lst)],
            Some(returnblock.clone()),
            None,
        )
        .into_ref(),
    ]);
}

/// Synthesise `ll_listslice_startonly(RESLIST, l1, start)` (rlist.py):
///
/// ```python
/// def ll_listslice_startonly(RESLIST, l1, start):
///     len1 = l1.ll_length()
///     newlength = len1 - start
///     l = RESLIST.ll_newlist(newlength)
///     ll_arraycopy(l1, l, start, 0, newlength)
///     return l
/// ```
///
/// The `ll_assert(0 <= start <= len1)` bounds are debug-only (no production
/// op). Single-block graph: read len, `int_sub` for newlength, then the
/// shared alloc-and-copy tail with `src_start = start`.
#[expect(
    clippy::too_many_arguments,
    reason = "The parameter order mirrors the corresponding RPython translation routine; grouping arguments into a Rust-only context object would obscure line-by-line parity and ownership"
)]
fn build_ll_listslice_startonly_helper_graph(
    rtyper: &RPythonTyper,
    name: &str,
    source_layout: ListLayout,
    source_ptr_lltype: LowLevelType,
    result_ptr_lltype: LowLevelType,
    item_lltype: LowLevelType,
    newlist: &LowLevelFunction,
    arraycopy: &LowLevelFunction,
) -> Result<PyGraph, TyperError> {
    let newlist_const = sub_helper_funcptr_constant(rtyper, newlist)?;
    let copy_const = sub_helper_funcptr_constant(rtyper, arraycopy)?;

    let l_arg = variable_with_lltype("l1", source_ptr_lltype);
    let start_arg = variable_with_lltype("start", LowLevelType::Signed);
    let startblock = Block::shared(vec![
        Hlvalue::Variable(l_arg.clone()),
        Hlvalue::Variable(start_arg.clone()),
    ]);
    let return_var = variable_with_lltype("result", result_ptr_lltype.clone());
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(return_var),
    );

    // len1 = l1.ll_length(); newlength = len1 - start.
    let len1 = emit_list_length_read(&startblock, source_layout, &l_arg);
    let newlength = variable_with_lltype("newlength", LowLevelType::Signed);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "int_sub",
        vec![
            Hlvalue::Variable(len1),
            Hlvalue::Variable(start_arg.clone()),
        ],
        Hlvalue::Variable(newlength.clone()),
    ));
    emit_listslice_alloc_and_copy(
        &startblock,
        &graph.returnblock,
        source_layout,
        result_ptr_lltype,
        &item_lltype,
        newlist_const,
        copy_const,
        &l_arg,
        Hlvalue::Variable(start_arg),
        &newlength,
    );

    let func = GraphFunc::new(
        name.to_string(),
        Constant::new(ConstValue::Dict(Default::default())),
    );
    graph.func = Some(func.clone());
    Ok(helper_pygraph_from_graph(
        graph,
        vec!["l1".to_string(), "start".to_string()],
        func,
    ))
}

/// Synthesise `ll_listslice_minusone(RESLIST, l1)` (rlist.py):
///
/// ```python
/// def ll_listslice_minusone(RESLIST, l1):
///     newlength = l1.ll_length() - 1
///     l = RESLIST.ll_newlist(newlength)
///     ll_arraycopy(l1, l, 0, 0, newlength)
///     return l
/// ```
///
/// `ll_assert(newlength >= 0)` is debug-only. Single-block graph:
/// `int_sub(len, 1)` then the shared tail with `src_start = 0`.
#[expect(
    clippy::too_many_arguments,
    reason = "The parameter order mirrors the corresponding RPython translation routine; grouping arguments into a Rust-only context object would obscure line-by-line parity and ownership"
)]
fn build_ll_listslice_minusone_helper_graph(
    rtyper: &RPythonTyper,
    name: &str,
    source_layout: ListLayout,
    source_ptr_lltype: LowLevelType,
    result_ptr_lltype: LowLevelType,
    item_lltype: LowLevelType,
    newlist: &LowLevelFunction,
    arraycopy: &LowLevelFunction,
) -> Result<PyGraph, TyperError> {
    let newlist_const = sub_helper_funcptr_constant(rtyper, newlist)?;
    let copy_const = sub_helper_funcptr_constant(rtyper, arraycopy)?;

    let l_arg = variable_with_lltype("l1", source_ptr_lltype);
    let startblock = Block::shared(vec![Hlvalue::Variable(l_arg.clone())]);
    let return_var = variable_with_lltype("result", result_ptr_lltype.clone());
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(return_var),
    );

    // newlength = l1.ll_length() - 1.
    let len1 = emit_list_length_read(&startblock, source_layout, &l_arg);
    let newlength = variable_with_lltype("newlength", LowLevelType::Signed);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "int_sub",
        vec![Hlvalue::Variable(len1), signed_const(1)],
        Hlvalue::Variable(newlength.clone()),
    ));
    emit_listslice_alloc_and_copy(
        &startblock,
        &graph.returnblock,
        source_layout,
        result_ptr_lltype,
        &item_lltype,
        newlist_const,
        copy_const,
        &l_arg,
        signed_const(0),
        &newlength,
    );

    let func = GraphFunc::new(
        name.to_string(),
        Constant::new(ConstValue::Dict(Default::default())),
    );
    graph.func = Some(func.clone());
    Ok(helper_pygraph_from_graph(
        graph,
        vec!["l1".to_string()],
        func,
    ))
}

/// Synthesise `ll_listslice_startstop(RESLIST, l1, start, stop)`
/// (rlist.py:893-904):
///
/// ```python
/// def ll_listslice_startstop(RESLIST, l1, start, stop):
///     length = l1.ll_length()
///     if stop > length:
///         stop = length
///     newlength = stop - start
///     l = RESLIST.ll_newlist(newlength)
///     ll_arraycopy(l1, l, start, 0, newlength)
///     return l
/// ```
///
/// The `stop > length` clamp is a two-way branch that merges `stop` back;
/// `ll_assert(0 <= start <= length and stop >= start)` is debug-only. Three
/// blocks: start (read len, `int_gt`) → clamp (pass `length` as the merged
/// stop) / merge (`int_sub` newlength, then the shared alloc-and-copy tail).
#[expect(
    clippy::too_many_arguments,
    reason = "The parameter order mirrors the corresponding RPython translation routine; grouping arguments into a Rust-only context object would obscure line-by-line parity and ownership"
)]
fn build_ll_listslice_startstop_helper_graph(
    rtyper: &RPythonTyper,
    name: &str,
    source_layout: ListLayout,
    source_ptr_lltype: LowLevelType,
    result_ptr_lltype: LowLevelType,
    item_lltype: LowLevelType,
    newlist: &LowLevelFunction,
    arraycopy: &LowLevelFunction,
) -> Result<PyGraph, TyperError> {
    let newlist_const = sub_helper_funcptr_constant(rtyper, newlist)?;
    let copy_const = sub_helper_funcptr_constant(rtyper, arraycopy)?;

    let l_arg = variable_with_lltype("l1", source_ptr_lltype.clone());
    let start_arg = variable_with_lltype("start", LowLevelType::Signed);
    let stop_arg = variable_with_lltype("stop", LowLevelType::Signed);
    let startblock = Block::shared(vec![
        Hlvalue::Variable(l_arg.clone()),
        Hlvalue::Variable(start_arg.clone()),
        Hlvalue::Variable(stop_arg.clone()),
    ]);
    let return_var = variable_with_lltype("result", result_ptr_lltype.clone());
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(return_var),
    );

    // merge block carries (l1, start, stop) with stop already clamped to length.
    let l_m = variable_with_lltype("l1", source_ptr_lltype.clone());
    let start_m = variable_with_lltype("start", LowLevelType::Signed);
    let stop_m = variable_with_lltype("stop", LowLevelType::Signed);
    let block_merge = Block::shared(vec![
        Hlvalue::Variable(l_m.clone()),
        Hlvalue::Variable(start_m.clone()),
        Hlvalue::Variable(stop_m.clone()),
    ]);
    // clamp block carries (l1, start, length) — sets stop = length on the merge edge.
    let l_c = variable_with_lltype("l1", source_ptr_lltype);
    let start_c = variable_with_lltype("start", LowLevelType::Signed);
    let len_c = variable_with_lltype("length", LowLevelType::Signed);
    let block_clamp = Block::shared(vec![
        Hlvalue::Variable(l_c.clone()),
        Hlvalue::Variable(start_c.clone()),
        Hlvalue::Variable(len_c.clone()),
    ]);

    // startblock: length = ll_length; too_big = int_gt(stop, length); branch.
    let length = emit_list_length_read(&startblock, source_layout, &l_arg);
    let too_big = variable_with_lltype("too_big", LowLevelType::Bool);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "int_gt",
        vec![
            Hlvalue::Variable(stop_arg.clone()),
            Hlvalue::Variable(length.clone()),
        ],
        Hlvalue::Variable(too_big.clone()),
    ));
    startblock.borrow_mut().exitswitch = Some(Hlvalue::Variable(too_big));
    startblock.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(l_arg.clone()),
                Hlvalue::Variable(start_arg.clone()),
                Hlvalue::Variable(length),
            ],
            Some(block_clamp.clone()),
            Some(bool_const(true)),
        )
        .into_ref(),
        Link::new(
            vec![
                Hlvalue::Variable(l_arg),
                Hlvalue::Variable(start_arg),
                Hlvalue::Variable(stop_arg),
            ],
            Some(block_merge.clone()),
            Some(bool_const(false)),
        )
        .into_ref(),
    ]);

    // block_clamp: stop := length. Merge edge passes `length` as stop.
    block_clamp.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(l_c),
                Hlvalue::Variable(start_c),
                Hlvalue::Variable(len_c),
            ],
            Some(block_merge.clone()),
            None,
        )
        .into_ref(),
    ]);

    // block_merge: newlength = stop - start; alloc + copy.
    let newlength = variable_with_lltype("newlength", LowLevelType::Signed);
    block_merge
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "int_sub",
            vec![
                Hlvalue::Variable(stop_m),
                Hlvalue::Variable(start_m.clone()),
            ],
            Hlvalue::Variable(newlength.clone()),
        ));
    emit_listslice_alloc_and_copy(
        &block_merge,
        &graph.returnblock,
        source_layout,
        result_ptr_lltype,
        &item_lltype,
        newlist_const,
        copy_const,
        &l_m,
        Hlvalue::Variable(start_m),
        &newlength,
    );

    let func = GraphFunc::new(
        name.to_string(),
        Constant::new(ConstValue::Dict(Default::default())),
    );
    graph.func = Some(func.clone());
    Ok(helper_pygraph_from_graph(
        graph,
        vec!["l1".to_string(), "start".to_string(), "stop".to_string()],
        func,
    ))
}

/// Derive the [`ListLayout`] from a list repr's `Ptr` lltype: a resized list
/// is `Ptr(GcStruct("list", …))`, a fixed list is `Ptr(GcArray)`, a Rust
/// Vec is `Ptr(Struct(raw) "RustVec" {ptr, len, cap})` with the
/// [`RUST_VEC_HINT`].
fn list_layout_from_lltype(ptr_lltype: &LowLevelType) -> Result<ListLayout, TyperError> {
    let LowLevelType::Ptr(ptr) = ptr_lltype else {
        return Err(TyperError::message(
            "list_layout_from_lltype: not a Ptr lltype",
        ));
    };
    match &ptr.TO {
        PtrTarget::Struct(header) if header._hints.get(RUST_VEC_HINT).is_some() => {
            Ok(ListLayout::RustVec)
        }
        PtrTarget::Struct(_) => Ok(ListLayout::Resized),
        PtrTarget::Array(_) => Ok(ListLayout::Fixed),
        other => Err(TyperError::message(format!(
            "list_layout_from_lltype: unexpected Ptr target {other:?}"
        ))),
    }
}

/// Shared body of `FixedSizeListRepr` / `ListRepr` / `RustVecRepr`
/// `rtype_bltn_list` (`rpython/rtyper/rlist.py` `rtype_bltn_list`): the
/// receiver has already been threaded into `vlist` and `exception_is_here`
/// declared. Mints the item-copy helper (`ll_arraycopy` for a GcArray,
/// `ll_copy_raw_array_to_raw_array` for `ListLayout::RustVec`) <-
/// `ll_newlist` <- `ll_copy` in dependency order (the result `RESLIST`
/// is `hop.r_result`) and `gendirectcall`s `ll_copy`.
pub(crate) fn rtype_bltn_list_via_ll_copy(
    hop: &HighLevelOp,
    source_layout: ListLayout,
    source_ptr_lltype: LowLevelType,
    item_lltype: LowLevelType,
    vlist: Vec<Hlvalue>,
) -> RTypeResult {
    let r_result = hop
        .r_result
        .borrow()
        .as_ref()
        .map(Arc::clone)
        .ok_or_else(|| TyperError::message("rtype_bltn_list: r_result not populated"))?;
    let result_ptr_lltype = r_result.lowleveltype().clone();
    let result_layout = list_layout_from_lltype(&result_ptr_lltype)?;

    let arraycopy = mint_item_copy_helper(hop.rtyper.as_ref(), source_layout, item_lltype.clone())?;
    let newlist = {
        let result_ptr = result_ptr_lltype.clone();
        let item = item_lltype.clone();
        hop.rtyper.lowlevel_helper_function_with_builder(
            "ll_newlist".to_string(),
            vec![LowLevelType::Signed],
            result_ptr_lltype.clone(),
            move |_rtyper, _args, _result| {
                build_ll_newlist_helper_graph(
                    "ll_newlist",
                    result_layout,
                    result_ptr.clone(),
                    item.clone(),
                )
            },
        )?
    };
    let copy = {
        let source_ptr = source_ptr_lltype.clone();
        let result_ptr = result_ptr_lltype.clone();
        let item = item_lltype.clone();
        hop.rtyper.lowlevel_helper_function_with_builder(
            "ll_copy".to_string(),
            vec![source_ptr_lltype],
            result_ptr_lltype,
            move |rtyper, _args, _result| {
                build_ll_copy_helper_graph(
                    rtyper,
                    "ll_copy",
                    source_layout,
                    result_layout,
                    source_ptr.clone(),
                    result_ptr.clone(),
                    item.clone(),
                    &newlist,
                    &arraycopy,
                )
            },
        )?
    };
    hop.gendirectcall(&copy, vlist)
}

/// RPython `AbstractBaseListRepr.rtype_getslice(r_lst, hop)` (rlist.py):
///
/// ```python
/// def rtype_getslice(r_lst, hop):
///     cRESLIST = hop.inputconst(Void, hop.r_result.LIST)
///     v_lst = hop.inputarg(r_lst, arg=0)
///     kind, vlist = hop.decompose_slice_args()
///     ll_listslice = globals()['ll_listslice_%s' % kind]
///     return hop.gendirectcall(ll_listslice, cRESLIST, v_lst, *vlist)
/// ```
///
/// `hop.r_result` is `listdef.offspring` (unaryop.py getslice), a fresh list
/// whose repr is `FixedSizeListRepr` when the slice is never resized and
/// `ListRepr` otherwise; the receiver's `source_layout` likewise varies. Mints
/// `ll_arraycopy` (general 5-arg), `ll_newlist`, and the per-`kind`
/// `ll_listslice_%s` helper in dependency order, then `gendirectcall`s it. The
/// `cRESLIST` Void const is implicit — the result repr is `hop.r_result`, which
/// the helper builders read directly (and off whose lltype they select the
/// result layout for the destination-items copy).
pub(crate) fn rtype_getslice_via_ll_listslice(
    hop: &HighLevelOp,
    source_layout: ListLayout,
    source_ptr_lltype: LowLevelType,
    item_lltype: LowLevelType,
    v_lst: Hlvalue,
) -> RTypeResult {
    let (kind, vlist) = hop.decompose_slice_args()?;

    let r_result = hop
        .r_result
        .borrow()
        .as_ref()
        .map(Arc::clone)
        .ok_or_else(|| TyperError::message("rtype_getslice: r_result not populated"))?;
    let result_ptr_lltype = r_result.lowleveltype().clone();

    // `ll_arraycopy(src, dst, src_start, dst_start, length)` (`rgc.py`):
    // a slice copies from `src_start = start != 0`. A RustVec source
    // copies through `ll_copy_raw_array_to_raw_array` (`rrawarray.py`
    // `get_raw_buf` + `raw_memcopy`); `rgc.ll_arraycopy` is GcArray-only.
    let arraycopy = mint_item_copy_helper(hop.rtyper.as_ref(), source_layout, item_lltype.clone())?;
    let newlist = {
        let result_ptr = result_ptr_lltype.clone();
        let item = item_lltype.clone();
        let result_layout = list_layout_from_lltype(&result_ptr_lltype)?;
        hop.rtyper.lowlevel_helper_function_with_builder(
            "ll_newlist".to_string(),
            vec![LowLevelType::Signed],
            result_ptr_lltype.clone(),
            move |_rtyper, _args, _result| {
                build_ll_newlist_helper_graph(
                    "ll_newlist",
                    result_layout,
                    result_ptr.clone(),
                    item.clone(),
                )
            },
        )?
    };

    // The per-kind `ll_listslice_%s` helper (rlist.py).
    let (helper_name, helper_args): (&str, Vec<LowLevelType>) = match kind {
        SliceKind::MinusOne => ("ll_listslice_minusone", vec![source_ptr_lltype.clone()]),
        SliceKind::StartOnly => (
            "ll_listslice_startonly",
            vec![source_ptr_lltype.clone(), LowLevelType::Signed],
        ),
        SliceKind::StartStop => (
            "ll_listslice_startstop",
            vec![
                source_ptr_lltype.clone(),
                LowLevelType::Signed,
                LowLevelType::Signed,
            ],
        ),
    };
    let listslice = {
        let name = helper_name.to_string();
        let source_ptr = source_ptr_lltype.clone();
        let result_ptr = result_ptr_lltype.clone();
        let item = item_lltype.clone();
        hop.rtyper.lowlevel_helper_function_with_builder(
            helper_name.to_string(),
            helper_args,
            result_ptr_lltype.clone(),
            move |rtyper, _args, _result| match kind {
                SliceKind::MinusOne => build_ll_listslice_minusone_helper_graph(
                    rtyper,
                    &name,
                    source_layout,
                    source_ptr.clone(),
                    result_ptr.clone(),
                    item.clone(),
                    &newlist,
                    &arraycopy,
                ),
                SliceKind::StartOnly => build_ll_listslice_startonly_helper_graph(
                    rtyper,
                    &name,
                    source_layout,
                    source_ptr.clone(),
                    result_ptr.clone(),
                    item.clone(),
                    &newlist,
                    &arraycopy,
                ),
                SliceKind::StartStop => build_ll_listslice_startstop_helper_graph(
                    rtyper,
                    &name,
                    source_layout,
                    source_ptr.clone(),
                    result_ptr.clone(),
                    item.clone(),
                    &newlist,
                    &arraycopy,
                ),
            },
        )?
    };

    // gendirectcall(ll_listslice, v_lst, *vlist).
    let mut call_args = vec![v_lst];
    call_args.extend(vlist);
    hop.gendirectcall(&listslice, call_args)
}

/// RPython `AbstractBaseListRepr.rtype_delslice` (`rlist.py`):
/// `ll_listdelslice = globals()['ll_listdelslice_%s' % kind]`;
/// `hop.gendirectcall(ll_listdelslice, v_lst, *vlist)`.
///
/// `Vec::truncate(n)` is `del l[n:]` (`SliceKind::StartOnly`).
/// Dropped `Vec::drain(a..b)` is `del l[a:b]` (`SliceKind::StartStop`).
///
/// Same `ListLayout` split as `rtype_getslice_via_ll_listslice`. Resized
/// lists mint `_ll_list_resize_le`. RustVec has no resize analog: the
/// shrink is `setfield(l, "len", newlength)` (`emit_rustvec_len_store`,
/// the `ll_vec_newlist_hint_*` length store).
pub(crate) fn rtype_delslice_via_ll_listdelslice(
    hop: &HighLevelOp,
    layout: ListLayout,
    ptr_lltype: LowLevelType,
    item_lltype: LowLevelType,
    v_lst: Hlvalue,
) -> RTypeResult {
    let (kind, vlist) = hop.decompose_slice_args()?;
    if matches!(kind, SliceKind::MinusOne) {
        return Err(TyperError::message(
            "list.delslice: minusone slices have no ll_listdelslice helper".to_string(),
        ));
    }
    if matches!(layout, ListLayout::Fixed) {
        return Err(TyperError::message(
            "list.delslice: FixedSizeList has no ll_listdelslice helper".to_string(),
        ));
    }

    let items_ptr = items_array_ptr_lltype_for_layout(layout, &item_lltype);
    let resize_le = match layout {
        ListLayout::Resized => {
            let arraycopy = mint_ll_arraycopy(hop.rtyper.as_ref(), item_lltype.clone())?;
            let ptr = ptr_lltype.clone();
            let item = item_lltype.clone();
            let helper = hop.rtyper.lowlevel_helper_function_with_builder(
                "_ll_list_resize_le".to_string(),
                vec![ptr_lltype.clone(), LowLevelType::Signed],
                LowLevelType::Void,
                move |rtyper, _args, _result| {
                    build_ll_list_resize_le_helper_graph(
                        rtyper,
                        "_ll_list_resize_le",
                        ptr.clone(),
                        item.clone(),
                        &arraycopy,
                    )
                },
            )?;
            Some(sub_helper_funcptr_constant(hop.rtyper.as_ref(), &helper)?)
        }
        ListLayout::RustVec | ListLayout::Fixed => None,
    };
    let setitem_fast = if list_item_is_ptr(&item_lltype) {
        Some(match layout {
            ListLayout::Resized => {
                let ptr = ptr_lltype.clone();
                let item = item_lltype.clone();
                let helper = hop.rtyper.lowlevel_helper_function_with_builder(
                    "ll_setitem_fast".to_string(),
                    vec![
                        ptr_lltype.clone(),
                        LowLevelType::Signed,
                        item_lltype.clone(),
                    ],
                    LowLevelType::Void,
                    move |_rtyper, _args, _result| {
                        build_ll_setitem_fast_helper_graph(
                            "ll_setitem_fast",
                            ptr.clone(),
                            item.clone(),
                        )
                    },
                )?;
                sub_helper_funcptr_constant(hop.rtyper.as_ref(), &helper)?
            }
            ListLayout::RustVec => rust_vec_setitem_fast_funcptr(&item_lltype, &ptr_lltype)?,
            ListLayout::Fixed => {
                return Err(TyperError::message(
                    "list.delslice: FixedSizeList has no ll_listdelslice helper".to_string(),
                ));
            }
        })
    } else {
        None
    };
    let listdelslice = match kind {
        SliceKind::StartOnly => {
            let ptr = ptr_lltype.clone();
            let item = item_lltype.clone();
            let resize_le = resize_le.clone();
            let setitem_fast = setitem_fast.clone();
            // `@jit.look_inside_iff(lambda l, start: jit.isconstant(start) and jit.isvirtual(l))`
            // (`rlist.py` `ll_listdelslice_startonly`). The public identifier
            // is the wrapper; oopspec moves onto the trampoline.
            mint_look_inside_iff(
                hop.rtyper.as_ref(),
                "ll_listdelslice_startonly",
                &["l", "start"],
                vec![ptr_lltype.clone(), LowLevelType::Signed],
                LowLevelType::Void,
                move |name| {
                    build_ll_listdelslice_startonly_helper_graph(
                        name,
                        layout,
                        ptr.clone(),
                        item.clone(),
                        resize_le.clone(),
                        setitem_fast.clone(),
                    )
                },
                &[LookInsidePred::IsConstant(1), LookInsidePred::IsVirtual(0)],
            )?
        }
        SliceKind::StartStop => {
            let arraymove = {
                let item = item_lltype.clone();
                let items = items_ptr.clone();
                hop.rtyper.lowlevel_helper_function_with_builder(
                    "ll_arraymove".to_string(),
                    vec![
                        items_ptr.clone(),
                        LowLevelType::Signed,
                        LowLevelType::Signed,
                        LowLevelType::Signed,
                    ],
                    LowLevelType::Void,
                    move |_rtyper, _args, _result| {
                        build_ll_arraymove_helper_graph_with_items_ptr(
                            "ll_arraymove",
                            item.clone(),
                            items.clone(),
                        )
                    },
                )?
            };
            let arraymove_const = sub_helper_funcptr_constant(hop.rtyper.as_ref(), &arraymove)?;
            let ptr = ptr_lltype.clone();
            let item = item_lltype.clone();
            hop.rtyper.lowlevel_helper_function_with_builder(
                "ll_listdelslice_startstop".to_string(),
                vec![
                    ptr_lltype.clone(),
                    LowLevelType::Signed,
                    LowLevelType::Signed,
                ],
                LowLevelType::Void,
                move |_rtyper, _args, _result| {
                    build_ll_listdelslice_startstop_helper_graph(
                        "ll_listdelslice_startstop",
                        layout,
                        ptr.clone(),
                        item.clone(),
                        resize_le.clone(),
                        arraymove_const.clone(),
                        setitem_fast.clone(),
                    )
                },
            )?
        }
        SliceKind::MinusOne => unreachable!("minusone rejected above"),
    };

    let mut call_args = vec![v_lst];
    call_args.extend(vlist);
    hop.gendirectcall(&listdelslice, call_args)
}

fn slice_kind_rpython_name(kind: SliceKind) -> &'static str {
    match kind {
        SliceKind::MinusOne => "minusone",
        SliceKind::StartOnly => "startonly",
        SliceKind::StartStop => "startstop",
    }
}

/// RPython `AbstractBaseListRepr.rtype_setslice(r_lst, hop)` (`rlist.py`):
///
/// ```python
/// def rtype_setslice(r_lst, hop):
///     v_lst = hop.inputarg(r_lst, arg=0)
///     kind, vlist = hop.decompose_slice_args()
///     if kind != 'startstop':
///         raise TyperError('list.setitem does not support %r slices' % (
///             kind,))
///     v_start, v_stop = vlist
///     v_lst2 = hop.inputarg(hop.args_r[3], arg=3)
///     hop.gendirectcall(ll_listsetslice, v_lst, v_start, v_stop, v_lst2)
/// ```
///
/// `decompose_slice_args` maps an omitted stop to `"startonly"`; only
/// `"startstop"` is accepted. The dest has already been converted (`v_lst`).
/// Annotation (`unaryop.py` `SomeList.setslice` → `listdef.resize()`) makes
/// the dest a `ListRepr`; a dest without `_ll_resize_le` / `_ll_resize_ge`
/// is a `TyperError`.
pub(crate) fn rtype_setslice_via_ll_listsetslice(
    hop: &HighLevelOp,
    dest_layout: ListLayout,
    dest_ptr_lltype: LowLevelType,
    item_lltype: LowLevelType,
    v_lst: Hlvalue,
) -> RTypeResult {
    let (kind, vlist) = hop.decompose_slice_args()?;
    if kind != SliceKind::StartStop {
        return Err(TyperError::message(format!(
            "list.setitem does not support '{}' slices",
            slice_kind_rpython_name(kind)
        )));
    }
    let v_start = vlist
        .first()
        .cloned()
        .ok_or_else(|| TyperError::message("rtype_setslice: start missing from startstop vlist"))?;
    let v_stop = vlist
        .get(1)
        .cloned()
        .ok_or_else(|| TyperError::message("rtype_setslice: stop missing from startstop vlist"))?;
    let r_lst2 = hop
        .args_r
        .borrow()
        .get(3)
        .cloned()
        .flatten()
        .ok_or_else(|| {
            TyperError::message("rtype_setslice: hop.args_r[3] (source list) missing")
        })?;
    let src_ptr_lltype = r_lst2.lowleveltype().clone();
    let src_layout = list_layout_from_lltype(&src_ptr_lltype)?;
    let dest_raw = dest_layout == ListLayout::RustVec;
    let src_raw = src_layout == ListLayout::RustVec;
    if dest_raw != src_raw {
        return Err(TyperError::message(
            "ll_listsetslice: dest and source items arrays must share a flavor (GcArray or raw)",
        ));
    }
    let v_lst2 = hop.inputarg(ConvertedTo::Repr(r_lst2.as_ref()), 3)?;
    if !matches!(dest_layout, ListLayout::Resized) {
        return Err(TyperError::message(
            "ll_listsetslice: dest has no _ll_resize_le / _ll_resize_ge",
        ));
    }
    let arraycopy = mint_item_copy_helper(hop.rtyper.as_ref(), dest_layout, item_lltype.clone())?;
    let arraycopy_le = mint_ll_arraycopy(hop.rtyper.as_ref(), item_lltype.clone())?;
    let arraycopy_ge = mint_ll_arraycopy(hop.rtyper.as_ref(), item_lltype.clone())?;
    let ptr_le = dest_ptr_lltype.clone();
    let item_le = item_lltype.clone();
    let resize_le = hop.rtyper.lowlevel_helper_function_with_builder(
        "_ll_list_resize_le".to_string(),
        vec![dest_ptr_lltype.clone(), LowLevelType::Signed],
        LowLevelType::Void,
        move |rtyper, _args, _result| {
            build_ll_list_resize_le_helper_graph(
                rtyper,
                "_ll_list_resize_le",
                ptr_le.clone(),
                item_le.clone(),
                &arraycopy_le,
            )
        },
    )?;
    let ptr_ge = dest_ptr_lltype.clone();
    let item_ge = item_lltype.clone();
    let resize_ge = hop.rtyper.lowlevel_helper_function_with_builder(
        "_ll_list_resize_ge".to_string(),
        vec![dest_ptr_lltype.clone(), LowLevelType::Signed],
        LowLevelType::Void,
        move |rtyper, _args, _result| {
            build_ll_list_resize_ge_helper_graph(
                rtyper,
                "_ll_list_resize_ge",
                ptr_ge.clone(),
                item_ge.clone(),
                &arraycopy_ge,
            )
        },
    )?;
    let resize = (
        sub_helper_funcptr_constant(hop.rtyper.as_ref(), &resize_le)?,
        sub_helper_funcptr_constant(hop.rtyper.as_ref(), &resize_ge)?,
    );
    let dest_ptr = dest_ptr_lltype.clone();
    let src_ptr = src_ptr_lltype.clone();
    let item = item_lltype;
    let helper = hop.rtyper.lowlevel_helper_function_with_builder(
        "ll_listsetslice".to_string(),
        vec![
            dest_ptr_lltype,
            LowLevelType::Signed,
            LowLevelType::Signed,
            src_ptr_lltype,
        ],
        LowLevelType::Void,
        move |rtyper, _args, _result| {
            build_ll_listsetslice_helper_graph(
                rtyper,
                "ll_listsetslice",
                dest_layout,
                dest_ptr.clone(),
                src_layout,
                src_ptr.clone(),
                item.clone(),
                &arraycopy,
                resize.clone(),
            )
        },
    )?;
    hop.gendirectcall(&helper, vec![v_lst, v_start, v_stop, v_lst2])
}

/// Synthesise `ll_listsetslice` (`rpython/rtyper/rlist.py`):
///
/// ```python
/// def ll_listsetslice(l1, start, stop, l2):
///     len1 = l1.ll_length()
///     len2 = l2.ll_length()
///     ll_assert(start >= 0, "l[start:x] = l with unexpectedly negative start")
///     ll_assert(start <= len1, "l[start:x] = l with start > len(l)")
///     ll_assert(stop <= len1, "stop cannot be past the end of l1")
///     if len2 == stop - start:
///         ll_arraycopy(l2, l1, 0, start, len2)
///     elif len2 < stop - start:
///         ll_arraycopy(l2, l1, 0, start, len2)
///         ll_arraycopy(l1, l1, stop, start + len2, len1 - stop)
///         l1._ll_resize_le(len1 + len2 - (stop - start))
///     else: # len2 > stop - start:
///         try:
///             newlength = ovfcheck(len1 + len2)
///         except OverflowError:
///             raise MemoryError
///         l1._ll_resize_ge(newlength)
///         ll_arraycopy(l1, l1, stop, start + len2, len1 - stop)
///         ll_arraycopy(l2, l1, 0, start, len2)
/// ```
///
/// One body: the three-arm helper of `AbstractBaseListRepr.rtype_setslice`.
/// `unaryop.py` `SomeList.setslice` always `listdef.resize()`, so
/// `rtyper_makerepr` mints `ListRepr` (`_ll_resize_le` / `_ll_resize_ge`
/// on `lltypesystem/rlist.py` `ListRepr._setup_repr`). A dest without
/// those adtmeths never reaches this graph.
#[expect(
    clippy::too_many_arguments,
    reason = "The parameter order mirrors the corresponding RPython translation routine; grouping arguments into a Rust-only context object would obscure line-by-line parity and ownership"
)]
fn build_ll_listsetslice_helper_graph(
    rtyper: &RPythonTyper,
    name: &str,
    dest_layout: ListLayout,
    dest_ptr_lltype: LowLevelType,
    src_layout: ListLayout,
    src_ptr_lltype: LowLevelType,
    item_lltype: LowLevelType,
    arraycopy: &LowLevelFunction,
    resize: (Constant, Constant),
) -> Result<PyGraph, TyperError> {
    let copy_const = sub_helper_funcptr_constant(rtyper, arraycopy)?;

    let l1_arg = variable_with_lltype("l1", dest_ptr_lltype.clone());
    let start_arg = variable_with_lltype("start", LowLevelType::Signed);
    let stop_arg = variable_with_lltype("stop", LowLevelType::Signed);
    let l2_arg = variable_with_lltype("l2", src_ptr_lltype.clone());
    let startblock = Block::shared(vec![
        Hlvalue::Variable(l1_arg.clone()),
        Hlvalue::Variable(start_arg.clone()),
        Hlvalue::Variable(stop_arg.clone()),
        Hlvalue::Variable(l2_arg.clone()),
    ]);
    let return_var = variable_with_lltype("result", LowLevelType::Void);
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(return_var),
    );

    let len1 = emit_list_length_read(&startblock, dest_layout, &l1_arg);
    let len2 = emit_list_length_read(&startblock, src_layout, &l2_arg);
    emit_ll_listsetslice_leading_asserts(&startblock, &start_arg, &stop_arg, &len1);

    let (resize_le, resize_ge) = resize;
    build_ll_listsetslice_resized_arms(
        &graph,
        &startblock,
        dest_layout,
        src_layout,
        &dest_ptr_lltype,
        &src_ptr_lltype,
        &item_lltype,
        &copy_const,
        &resize_le,
        &resize_ge,
        &l1_arg,
        &start_arg,
        &stop_arg,
        &l2_arg,
        &len1,
        &len2,
    )?;

    let func = GraphFunc::new(
        name.to_string(),
        Constant::new(ConstValue::Dict(Default::default())),
    );
    graph.func = Some(func.clone());
    Ok(helper_pygraph_from_graph(
        graph,
        vec![
            "l1".to_string(),
            "start".to_string(),
            "stop".to_string(),
            "l2".to_string(),
        ],
        func,
    ))
}

/// Three-arm body of `ll_listsetslice` after the leading `ll_assert`s
/// (`rlist.py`): `if len2 == stop - start` / `elif len2 < stop - start` /
/// `else` (`ovfcheck` then `_ll_resize_ge`).
#[expect(
    clippy::too_many_arguments,
    reason = "The parameter order mirrors the corresponding RPython translation routine; grouping arguments into a Rust-only context object would obscure line-by-line parity and ownership"
)]
fn build_ll_listsetslice_resized_arms(
    graph: &FunctionGraph,
    startblock: &BlockRef,
    dest_layout: ListLayout,
    src_layout: ListLayout,
    dest_ptr_lltype: &LowLevelType,
    src_ptr_lltype: &LowLevelType,
    item_lltype: &LowLevelType,
    copy_const: &Constant,
    resize_le: &Constant,
    resize_ge: &Constant,
    l1_arg: &Variable,
    start_arg: &Variable,
    stop_arg: &Variable,
    l2_arg: &Variable,
    len1: &Variable,
    len2: &Variable,
) -> Result<(), TyperError> {
    let count = variable_with_lltype("count", LowLevelType::Signed);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "int_sub",
        vec![
            Hlvalue::Variable(stop_arg.clone()),
            Hlvalue::Variable(start_arg.clone()),
        ],
        Hlvalue::Variable(count.clone()),
    ));
    let same = variable_with_lltype("same", LowLevelType::Bool);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "int_eq",
        vec![
            Hlvalue::Variable(len2.clone()),
            Hlvalue::Variable(count.clone()),
        ],
        Hlvalue::Variable(same.clone()),
    ));

    let l1_eq = variable_with_lltype("l1", dest_ptr_lltype.clone());
    let start_eq = variable_with_lltype("start", LowLevelType::Signed);
    let l2_eq = variable_with_lltype("l2", src_ptr_lltype.clone());
    let len2_eq = variable_with_lltype("len2", LowLevelType::Signed);
    let block_eq = Block::shared(vec![
        Hlvalue::Variable(l1_eq.clone()),
        Hlvalue::Variable(start_eq.clone()),
        Hlvalue::Variable(l2_eq.clone()),
        Hlvalue::Variable(len2_eq.clone()),
    ]);

    let l1_lt_test = variable_with_lltype("l1", dest_ptr_lltype.clone());
    let start_lt_test = variable_with_lltype("start", LowLevelType::Signed);
    let stop_lt_test = variable_with_lltype("stop", LowLevelType::Signed);
    let l2_lt_test = variable_with_lltype("l2", src_ptr_lltype.clone());
    let len1_lt_test = variable_with_lltype("len1", LowLevelType::Signed);
    let len2_lt_test = variable_with_lltype("len2", LowLevelType::Signed);
    let count_lt_test = variable_with_lltype("count", LowLevelType::Signed);
    let block_lt_test = Block::shared(vec![
        Hlvalue::Variable(l1_lt_test.clone()),
        Hlvalue::Variable(start_lt_test.clone()),
        Hlvalue::Variable(stop_lt_test.clone()),
        Hlvalue::Variable(l2_lt_test.clone()),
        Hlvalue::Variable(len1_lt_test.clone()),
        Hlvalue::Variable(len2_lt_test.clone()),
        Hlvalue::Variable(count_lt_test.clone()),
    ]);

    startblock.borrow_mut().exitswitch = Some(Hlvalue::Variable(same));
    startblock.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(l1_arg.clone()),
                Hlvalue::Variable(start_arg.clone()),
                Hlvalue::Variable(l2_arg.clone()),
                Hlvalue::Variable(len2.clone()),
            ],
            Some(block_eq.clone()),
            Some(bool_const(true)),
        )
        .into_ref(),
        Link::new(
            vec![
                Hlvalue::Variable(l1_arg.clone()),
                Hlvalue::Variable(start_arg.clone()),
                Hlvalue::Variable(stop_arg.clone()),
                Hlvalue::Variable(l2_arg.clone()),
                Hlvalue::Variable(len1.clone()),
                Hlvalue::Variable(len2.clone()),
                Hlvalue::Variable(count),
            ],
            Some(block_lt_test.clone()),
            Some(bool_const(false)),
        )
        .into_ref(),
    ]);

    emit_ll_listsetslice_equal_copy(
        &block_eq,
        dest_layout,
        src_layout,
        item_lltype,
        &l1_eq,
        &l2_eq,
        &start_eq,
        &len2_eq,
        copy_const,
    );
    close_void_return(&block_eq, graph);

    let l1_lt = variable_with_lltype("l1", dest_ptr_lltype.clone());
    let start_lt = variable_with_lltype("start", LowLevelType::Signed);
    let stop_lt = variable_with_lltype("stop", LowLevelType::Signed);
    let l2_lt = variable_with_lltype("l2", src_ptr_lltype.clone());
    let len1_lt = variable_with_lltype("len1", LowLevelType::Signed);
    let len2_lt = variable_with_lltype("len2", LowLevelType::Signed);
    let count_lt = variable_with_lltype("count", LowLevelType::Signed);
    let block_lt = Block::shared(vec![
        Hlvalue::Variable(l1_lt.clone()),
        Hlvalue::Variable(start_lt.clone()),
        Hlvalue::Variable(stop_lt.clone()),
        Hlvalue::Variable(l2_lt.clone()),
        Hlvalue::Variable(len1_lt.clone()),
        Hlvalue::Variable(len2_lt.clone()),
        Hlvalue::Variable(count_lt.clone()),
    ]);

    let l1_gt = variable_with_lltype("l1", dest_ptr_lltype.clone());
    let start_gt = variable_with_lltype("start", LowLevelType::Signed);
    let stop_gt = variable_with_lltype("stop", LowLevelType::Signed);
    let l2_gt = variable_with_lltype("l2", src_ptr_lltype.clone());
    let len1_gt = variable_with_lltype("len1", LowLevelType::Signed);
    let len2_gt = variable_with_lltype("len2", LowLevelType::Signed);
    let block_gt = Block::shared(vec![
        Hlvalue::Variable(l1_gt.clone()),
        Hlvalue::Variable(start_gt.clone()),
        Hlvalue::Variable(stop_gt.clone()),
        Hlvalue::Variable(l2_gt.clone()),
        Hlvalue::Variable(len1_gt.clone()),
        Hlvalue::Variable(len2_gt.clone()),
    ]);

    let shorter = variable_with_lltype("shorter", LowLevelType::Bool);
    block_lt_test
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "int_lt",
            vec![
                Hlvalue::Variable(len2_lt_test.clone()),
                Hlvalue::Variable(count_lt_test.clone()),
            ],
            Hlvalue::Variable(shorter.clone()),
        ));
    block_lt_test.borrow_mut().exitswitch = Some(Hlvalue::Variable(shorter));
    block_lt_test.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(l1_lt_test.clone()),
                Hlvalue::Variable(start_lt_test.clone()),
                Hlvalue::Variable(stop_lt_test.clone()),
                Hlvalue::Variable(l2_lt_test.clone()),
                Hlvalue::Variable(len1_lt_test.clone()),
                Hlvalue::Variable(len2_lt_test.clone()),
                Hlvalue::Variable(count_lt_test),
            ],
            Some(block_lt.clone()),
            Some(bool_const(true)),
        )
        .into_ref(),
        Link::new(
            vec![
                Hlvalue::Variable(l1_lt_test),
                Hlvalue::Variable(start_lt_test),
                Hlvalue::Variable(stop_lt_test),
                Hlvalue::Variable(l2_lt_test),
                Hlvalue::Variable(len1_lt_test),
                Hlvalue::Variable(len2_lt_test),
            ],
            Some(block_gt.clone()),
            Some(bool_const(false)),
        )
        .into_ref(),
    ]);

    // elif: arraycopy src; arraycopy dest tail left; `_ll_resize_le`.
    let items1_lt = emit_list_items_read(&block_lt, dest_layout, item_lltype, &l1_lt);
    let items2_lt = emit_list_items_read(&block_lt, src_layout, item_lltype, &l2_lt);
    emit_arraycopy_call(
        &block_lt,
        copy_const,
        items2_lt,
        items1_lt.clone(),
        signed_const(0),
        Hlvalue::Variable(start_lt.clone()),
        Hlvalue::Variable(len2_lt.clone()),
    );
    let start_plus_len2 = variable_with_lltype("start_plus_len2", LowLevelType::Signed);
    block_lt.borrow_mut().operations.push(SpaceOperation::new(
        "int_add",
        vec![
            Hlvalue::Variable(start_lt.clone()),
            Hlvalue::Variable(len2_lt.clone()),
        ],
        Hlvalue::Variable(start_plus_len2.clone()),
    ));
    let len1_minus_stop = variable_with_lltype("len1_minus_stop", LowLevelType::Signed);
    block_lt.borrow_mut().operations.push(SpaceOperation::new(
        "int_sub",
        vec![
            Hlvalue::Variable(len1_lt.clone()),
            Hlvalue::Variable(stop_lt.clone()),
        ],
        Hlvalue::Variable(len1_minus_stop.clone()),
    ));
    emit_arraycopy_call(
        &block_lt,
        copy_const,
        items1_lt.clone(),
        items1_lt,
        Hlvalue::Variable(stop_lt),
        Hlvalue::Variable(start_plus_len2),
        Hlvalue::Variable(len1_minus_stop),
    );
    let len1_plus_len2 = variable_with_lltype("len1_plus_len2", LowLevelType::Signed);
    block_lt.borrow_mut().operations.push(SpaceOperation::new(
        "int_add",
        vec![Hlvalue::Variable(len1_lt), Hlvalue::Variable(len2_lt)],
        Hlvalue::Variable(len1_plus_len2.clone()),
    ));
    let newlength_lt = variable_with_lltype("newlength", LowLevelType::Signed);
    block_lt.borrow_mut().operations.push(SpaceOperation::new(
        "int_sub",
        vec![
            Hlvalue::Variable(len1_plus_len2),
            Hlvalue::Variable(count_lt),
        ],
        Hlvalue::Variable(newlength_lt.clone()),
    ));
    block_lt.borrow_mut().operations.push(SpaceOperation::new(
        "direct_call",
        vec![
            Hlvalue::Constant(resize_le.clone()),
            Hlvalue::Variable(l1_lt),
            Hlvalue::Variable(newlength_lt),
        ],
        Hlvalue::Variable(variable_with_lltype("v", LowLevelType::Void)),
    ));
    close_void_return(&block_lt, graph);

    // else: `ovfcheck(len1 + len2)` then `_ll_resize_ge` then two copies.
    let l1_cont = variable_with_lltype("l1", dest_ptr_lltype.clone());
    let start_cont = variable_with_lltype("start", LowLevelType::Signed);
    let stop_cont = variable_with_lltype("stop", LowLevelType::Signed);
    let l2_cont = variable_with_lltype("l2", src_ptr_lltype.clone());
    let len1_cont = variable_with_lltype("len1", LowLevelType::Signed);
    let len2_cont = variable_with_lltype("len2", LowLevelType::Signed);
    let newlength_cont = variable_with_lltype("newlength", LowLevelType::Signed);
    let block_gt_continue = Block::shared(vec![
        Hlvalue::Variable(l1_cont.clone()),
        Hlvalue::Variable(start_cont.clone()),
        Hlvalue::Variable(stop_cont.clone()),
        Hlvalue::Variable(l2_cont.clone()),
        Hlvalue::Variable(len1_cont.clone()),
        Hlvalue::Variable(len2_cont.clone()),
        Hlvalue::Variable(newlength_cont.clone()),
    ]);
    let block_raise_memory_error = Block::shared(vec![]);
    block_raise_memory_error.closeblock(vec![
        Link::new(
            exception_args("MemoryError")?,
            Some(graph.exceptblock.clone()),
            None,
        )
        .into_ref(),
    ]);
    let newlength_gt = variable_with_lltype("newlength", LowLevelType::Signed);
    block_gt.borrow_mut().operations.push(SpaceOperation::new(
        "int_add_ovf",
        vec![
            Hlvalue::Variable(len1_gt.clone()),
            Hlvalue::Variable(len2_gt.clone()),
        ],
        Hlvalue::Variable(newlength_gt.clone()),
    ));
    close_ovfcheck_block(
        &block_gt,
        &exception_args("OverflowError")?,
        &block_gt_continue,
        vec![
            Hlvalue::Variable(l1_gt),
            Hlvalue::Variable(start_gt),
            Hlvalue::Variable(stop_gt),
            Hlvalue::Variable(l2_gt),
            Hlvalue::Variable(len1_gt),
            Hlvalue::Variable(len2_gt),
            Hlvalue::Variable(newlength_gt),
        ],
        &block_raise_memory_error,
        vec![],
    );

    block_gt_continue
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "direct_call",
            vec![
                Hlvalue::Constant(resize_ge.clone()),
                Hlvalue::Variable(l1_cont.clone()),
                Hlvalue::Variable(newlength_cont),
            ],
            Hlvalue::Variable(variable_with_lltype("v", LowLevelType::Void)),
        ));
    let items1_gt = emit_list_items_read(&block_gt_continue, dest_layout, item_lltype, &l1_cont);
    let items2_gt = emit_list_items_read(&block_gt_continue, src_layout, item_lltype, &l2_cont);
    let start_plus_len2_gt = variable_with_lltype("start_plus_len2", LowLevelType::Signed);
    block_gt_continue
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "int_add",
            vec![
                Hlvalue::Variable(start_cont.clone()),
                Hlvalue::Variable(len2_cont.clone()),
            ],
            Hlvalue::Variable(start_plus_len2_gt.clone()),
        ));
    let len1_minus_stop_gt = variable_with_lltype("len1_minus_stop", LowLevelType::Signed);
    block_gt_continue
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "int_sub",
            vec![
                Hlvalue::Variable(len1_cont),
                Hlvalue::Variable(stop_cont.clone()),
            ],
            Hlvalue::Variable(len1_minus_stop_gt.clone()),
        ));
    emit_arraycopy_call(
        &block_gt_continue,
        copy_const,
        items1_gt.clone(),
        items1_gt.clone(),
        Hlvalue::Variable(stop_cont),
        Hlvalue::Variable(start_plus_len2_gt),
        Hlvalue::Variable(len1_minus_stop_gt),
    );
    emit_arraycopy_call(
        &block_gt_continue,
        copy_const,
        items2_gt,
        items1_gt,
        signed_const(0),
        Hlvalue::Variable(start_cont),
        Hlvalue::Variable(len2_cont),
    );
    close_void_return(&block_gt_continue, graph);
    Ok(())
}

/// `FixedSizeListRepr` (bare `Ptr(GcArray)`) vs the resized `ListRepr`
/// (`Ptr(GcStruct("list", length, items))`) vs the raw Rust `Vec` header
/// (`Ptr(Struct(raw) "RustVec" {ptr, len, cap})` with a nolength items
/// array) differ only in how `ll_length` / items access reach the element
/// array, so the checked / negative-index `ll_getitem` / `ll_setitem` CFGs
/// (`rlist.py` `ll_getitem_nonneg` / `ll_getitem` / `ll_setitem_nonneg` /
/// `ll_setitem`) and `ll_listslice_*` are written once and
/// parameterised by this layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ListLayout {
    Fixed,
    Resized,
    /// Raw `{ptr, len, cap}` header. Length is `getfield(l, "len")`, items
    /// are the nolength array at `getfield(l, "ptr")`.
    RustVec,
}

impl ListLayout {
    fn getitem_fast_name(self) -> &'static str {
        match self {
            ListLayout::Fixed => "ll_fixed_getitem_fast",
            ListLayout::Resized => "ll_getitem_fast",
            ListLayout::RustVec => "ll_vec_getitem_fast",
        }
    }
    /// rlist.py `ll_getitem_foldable_nonneg` — the foldable
    /// counterpart of `getitem_fast_name`, a DISTINCT function so the
    /// helper cache never serves a foldable graph to a mutated list (or
    /// vice-versa). Only the Fixed layout reaches it (Resized ⟹ mutated).
    fn getitem_fast_foldable_name(self) -> &'static str {
        match self {
            ListLayout::Fixed => "ll_fixed_getitem_fast_foldable",
            ListLayout::Resized => "ll_getitem_fast_foldable",
            ListLayout::RustVec => "ll_vec_getitem_fast_foldable",
        }
    }
    fn setitem_fast_name(self) -> &'static str {
        match self {
            ListLayout::Fixed => "ll_fixed_setitem_fast",
            ListLayout::Resized => "ll_setitem_fast",
            ListLayout::RustVec => "ll_vec_setitem_fast",
        }
    }
    fn getitem_neg_name(self) -> &'static str {
        match self {
            ListLayout::Fixed => "ll_fixed_getitem",
            ListLayout::Resized => "ll_getitem",
            ListLayout::RustVec => "ll_vec_getitem",
        }
    }
    fn getitem_nonneg_checked_name(self) -> &'static str {
        match self {
            ListLayout::Fixed => "ll_fixed_getitem_nonneg_checked",
            ListLayout::Resized => "ll_getitem_nonneg_checked",
            ListLayout::RustVec => "ll_vec_getitem_nonneg_checked",
        }
    }
    fn getitem_checked_name(self) -> &'static str {
        match self {
            ListLayout::Fixed => "ll_fixed_getitem_checked",
            ListLayout::Resized => "ll_getitem_checked",
            ListLayout::RustVec => "ll_vec_getitem_checked",
        }
    }
    fn setitem_neg_name(self) -> &'static str {
        match self {
            ListLayout::Fixed => "ll_fixed_setitem",
            ListLayout::Resized => "ll_setitem",
            ListLayout::RustVec => "ll_vec_setitem",
        }
    }
    fn setitem_nonneg_checked_name(self) -> &'static str {
        match self {
            ListLayout::Fixed => "ll_fixed_setitem_nonneg_checked",
            ListLayout::Resized => "ll_setitem_nonneg_checked",
            ListLayout::RustVec => "ll_vec_setitem_nonneg_checked",
        }
    }
    fn setitem_checked_name(self) -> &'static str {
        match self {
            ListLayout::Fixed => "ll_fixed_setitem_checked",
            ListLayout::Resized => "ll_setitem_checked",
            ListLayout::RustVec => "ll_vec_setitem_checked",
        }
    }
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

/// RPython `pairtype(AbstractListRepr, AbstractListRepr).rtype_eq`
/// (`rlist.py`): `hop.gendirectcall(ll_listeq, v_lst1, v_lst2, r_lst1.get_eqfunc())`.
/// `get_eqfunc` is `item_repr.get_ll_eq_function()` (`lltypesystem/rlist.py`).
/// Primitive items (`get_ll_eq_function` is `None`) compare with `!=`.
pub fn pair_list_list_rtype_eq(r1: &dyn Repr, r2: &dyn Repr, hop: &HighLevelOp) -> RTypeResult {
    let vlist = hop.inputargs(vec![ConvertedTo::Repr(r1), ConvertedTo::Repr(r2)])?;
    let (layout1, item_repr1) = list_layout_and_item_repr(r1)?;
    let (layout2, item_repr2) = list_layout_and_item_repr(r2)?;
    let item1 = item_repr1.lowleveltype().clone();
    let item2 = item_repr2.lowleveltype().clone();
    if item1 != item2 {
        return Err(TyperError::message(format!(
            "ll_listeq item types differ: {item1:?} vs {item2:?}"
        )));
    }
    let item_eq = item_repr1.get_ll_eq_function(&hop.rtyper)?;
    let ptr1 = r1.lowleveltype().clone();
    let ptr2 = r2.lowleveltype().clone();
    let item = item1;
    let eq_suffix = match &item_eq {
        Some(helper) => helper.name.clone(),
        None => format!("{}:eq", item.short_name()),
    };
    let helper_name = format!(
        "ll_listeq_{}_{}_{}",
        list_layout_tag(layout1),
        list_layout_tag(layout2),
        eq_suffix
    );
    // Original loop (`rlist.py` `ll_listeq`). `look_inside_iff` wraps it
    // below; `gendirectcall` uses the wrapper.
    let orig = hop.rtyper.lowlevel_helper_function_with_builder(
        helper_name.clone(),
        vec![ptr1.clone(), ptr2.clone()],
        LowLevelType::Bool,
        {
            let helper_name = helper_name.clone();
            let ptr1 = ptr1.clone();
            let ptr2 = ptr2.clone();
            let item = item.clone();
            let item_eq = item_eq.clone();
            move |rtyper, _args, _result| {
                build_ll_listeq_helper_graph(
                    &helper_name,
                    ptr1.clone(),
                    ptr2.clone(),
                    item.clone(),
                    layout1,
                    layout2,
                    item_eq.clone(),
                    rtyper,
                )
            }
        },
    )?;

    // `rlib/jit.py isvirtual` interpreter fallback (`NonConstant(False)`).
    let isvirtual_name = format!("_ll_listeq_isvirtual_{}", list_layout_tag(layout1));
    let isvirtual = hop.rtyper.lowlevel_helper_function_with_builder(
        isvirtual_name.clone(),
        vec![ptr1.clone()],
        LowLevelType::Bool,
        {
            let isvirtual_name = isvirtual_name.clone();
            let ptr1 = ptr1.clone();
            move |rtyper, _a, _res| {
                build_ll_listeq_isvirtual_helper_graph(rtyper, &isvirtual_name, ptr1.clone())
            }
        },
    )?;
    let isvirtual2 = if ptr1 == ptr2 {
        isvirtual.clone()
    } else {
        let isvirtual_name2 = format!("_ll_listeq_isvirtual_{}", list_layout_tag(layout2));
        hop.rtyper.lowlevel_helper_function_with_builder(
            isvirtual_name2.clone(),
            vec![ptr2.clone()],
            LowLevelType::Bool,
            {
                let isvirtual_name2 = isvirtual_name2.clone();
                let ptr2 = ptr2.clone();
                move |rtyper, _a, _res| {
                    build_ll_listeq_isvirtual_helper_graph(rtyper, &isvirtual_name2, ptr2.clone())
                }
            },
        )?
    };

    let trampoline_name = format!("{helper_name}_trampoline");
    let trampoline = hop.rtyper.lowlevel_helper_function_with_builder(
        trampoline_name.clone(),
        vec![ptr1.clone(), ptr2.clone()],
        LowLevelType::Bool,
        {
            let orig_fn = functionptr_const(&hop.rtyper, &orig)?;
            let trampoline_name = trampoline_name.clone();
            let ptr1 = ptr1.clone();
            let ptr2 = ptr2.clone();
            move |_r, _a, _res| {
                build_ll_listeq_trampoline_helper_graph(
                    &trampoline_name,
                    ptr1.clone(),
                    ptr2.clone(),
                    orig_fn.clone(),
                )
            }
        },
    )?;

    let unroll_name = format!("{helper_name}_unroll_case");
    let unroll = hop.rtyper.lowlevel_helper_function_with_builder(
        unroll_name.clone(),
        vec![ptr1.clone(), ptr2.clone()],
        LowLevelType::Bool,
        {
            let isvirtual_fn = functionptr_const(&hop.rtyper, &isvirtual)?;
            let isvirtual2_fn = functionptr_const(&hop.rtyper, &isvirtual2)?;
            let unroll_name = unroll_name.clone();
            let ptr1 = ptr1.clone();
            let ptr2 = ptr2.clone();
            move |_r, _a, _res| {
                build_ll_listeq_unroll_case_helper_graph(
                    &unroll_name,
                    ptr1.clone(),
                    ptr2.clone(),
                    layout1,
                    layout2,
                    isvirtual_fn.clone(),
                    isvirtual2_fn.clone(),
                )
            }
        },
    )?;

    let wrapper_name = format!("{helper_name}_look_inside_iff");
    let wrapper = hop.rtyper.lowlevel_helper_function_with_builder(
        wrapper_name.clone(),
        vec![ptr1.clone(), ptr2.clone()],
        LowLevelType::Bool,
        {
            let orig_fn = functionptr_const(&hop.rtyper, &orig)?;
            let trampoline_fn = functionptr_const(&hop.rtyper, &trampoline)?;
            let unroll_fn = functionptr_const(&hop.rtyper, &unroll)?;
            let wrapper_name = wrapper_name.clone();
            let ptr1 = ptr1.clone();
            let ptr2 = ptr2.clone();
            move |_r, _a, _res| {
                build_ll_listeq_look_inside_iff_helper_graph(
                    &wrapper_name,
                    ptr1.clone(),
                    ptr2.clone(),
                    orig_fn.clone(),
                    trampoline_fn.clone(),
                    unroll_fn.clone(),
                )
            }
        },
    )?;
    hop.gendirectcall(&wrapper, vlist)
}

/// RPython `rtype_ne`: `ll_listeq` then `bool_not`.
pub fn pair_list_list_rtype_ne(r1: &dyn Repr, r2: &dyn Repr, hop: &HighLevelOp) -> RTypeResult {
    let v_eq = pair_list_list_rtype_eq(r1, r2, hop)?
        .ok_or_else(|| TyperError::message("pair_list_list_rtype_ne: rtype_eq returned None"))?;
    Ok(hop.genop(
        "bool_not",
        vec![v_eq],
        GenopResult::LLType(LowLevelType::Bool),
    ))
}

fn list_layout_tag(layout: ListLayout) -> &'static str {
    match layout {
        ListLayout::Fixed => "fixed",
        ListLayout::Resized => "resized",
        ListLayout::RustVec => "rustvec",
    }
}

fn list_layout_and_item_repr(r: &dyn Repr) -> Result<(ListLayout, Arc<dyn Repr>), TyperError> {
    use super::pairtype::ReprClassId;
    let any_r: &dyn std::any::Any = r;
    match r.repr_class_id() {
        ReprClassId::FixedSizeListRepr => {
            let list = any_r.downcast_ref::<FixedSizeListRepr>().ok_or_else(|| {
                TyperError::message("ll_listeq FixedSizeListRepr downcast failed")
            })?;
            let from_ll = array_item_of_ptr(r.lowleveltype())?;
            if list.item_repr.lowleveltype() != &from_ll {
                return Err(TyperError::message(
                    "ll_listeq FixedSizeListRepr item_repr diverges from array item",
                ));
            }
            Ok((ListLayout::Fixed, list.item_repr.clone()))
        }
        ReprClassId::ListRepr => {
            let list = any_r
                .downcast_ref::<ListRepr>()
                .ok_or_else(|| TyperError::message("ll_listeq ListRepr downcast failed"))?;
            let from_ll = resized_list_item_of_ptr(r.lowleveltype())?;
            if list.item_repr.lowleveltype() != &from_ll {
                return Err(TyperError::message(
                    "ll_listeq ListRepr item_repr diverges from items array",
                ));
            }
            Ok((ListLayout::Resized, list.item_repr.clone()))
        }
        other => Err(TyperError::message(format!(
            "ll_listeq expected a list repr, got {other:?}"
        ))),
    }
}

fn array_item_of_ptr(ll: &LowLevelType) -> Result<LowLevelType, TyperError> {
    let LowLevelType::Ptr(ptr) = ll else {
        return Err(TyperError::message(format!(
            "fixed list lltype must be Ptr(GcArray), got {ll:?}"
        )));
    };
    let PtrTarget::Array(arr) = &ptr.TO else {
        return Err(TyperError::message(format!(
            "fixed list Ptr.TO must be Array, got {:?}",
            ptr.TO
        )));
    };
    Ok(arr.OF.clone())
}

fn resized_list_item_of_ptr(ll: &LowLevelType) -> Result<LowLevelType, TyperError> {
    let LowLevelType::Ptr(ptr) = ll else {
        return Err(TyperError::message(format!(
            "resized list lltype must be Ptr(GcStruct list), got {ll:?}"
        )));
    };
    let PtrTarget::Struct(st) = &ptr.TO else {
        return Err(TyperError::message(format!(
            "resized list Ptr.TO must be Struct, got {:?}",
            ptr.TO
        )));
    };
    let items = st
        ._flds
        .get("items")
        .ok_or_else(|| TyperError::message("resized list struct has no items field"))?;
    array_item_of_ptr(items)
}

fn primitive_item_eq_op(item: &LowLevelType) -> Result<&'static str, TyperError> {
    Ok(match item {
        LowLevelType::Signed | LowLevelType::Bool => "int_eq",
        LowLevelType::Unsigned => "uint_eq",
        LowLevelType::SignedLongLong => "llong_eq",
        LowLevelType::SignedLongLongLong => "lllong_eq",
        LowLevelType::UnsignedLongLong => "ullong_eq",
        LowLevelType::UnsignedLongLongLong => "ulllong_eq",
        LowLevelType::Float => "float_eq",
        LowLevelType::Char => "char_eq",
        LowLevelType::UniChar => "unichar_eq",
        LowLevelType::Ptr(_) => "ptr_eq",
        other => {
            return Err(TyperError::message(format!(
                "ll_listeq: primitive equality not supported for {other:?}"
            )));
        }
    })
}

/// `ll_listeq` (`rlist.py`): null checks, then length, then
/// `getitem_fast` per index. `eqfn is None` uses a primitive `*_eq`;
/// otherwise `direct_call` the item helper (`StringRepr` → `ll_streq`).
fn build_ll_listeq_helper_graph(
    name: &str,
    ptr1: LowLevelType,
    ptr2: LowLevelType,
    item_lltype: LowLevelType,
    layout1: ListLayout,
    layout2: ListLayout,
    item_eq: Option<LowLevelFunction>,
    rtyper: &RPythonTyper,
) -> Result<PyGraph, TyperError> {
    let l1 = variable_with_lltype("l1", ptr1.clone());
    let l2 = variable_with_lltype("l2", ptr2.clone());
    let startblock = Block::shared(vec![
        Hlvalue::Variable(l1.clone()),
        Hlvalue::Variable(l2.clone()),
    ]);
    let return_var = variable_with_lltype("result", LowLevelType::Bool);
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(return_var),
    );

    // `ll_listeq` carries `l1`/`l2` and `direct_call`s `ll_getitem_fast`
    // each iteration (`rlist.py`); the items array is not hoisted.
    let getitem1 =
        list_getitem_fast_funcptr(rtyper, layout1, false, ptr1.clone(), item_lltype.clone())?;
    let getitem2 =
        list_getitem_fast_funcptr(rtyper, layout2, false, ptr2.clone(), item_lltype.clone())?;

    let l1_cond = variable_with_lltype("l1", ptr1.clone());
    let l2_cond = variable_with_lltype("l2", ptr2.clone());
    let len_cond = variable_with_lltype("len1", LowLevelType::Signed);
    let j_cond = variable_with_lltype("j", LowLevelType::Signed);
    let block_loop_cond = Block::shared(vec![
        Hlvalue::Variable(l1_cond.clone()),
        Hlvalue::Variable(l2_cond.clone()),
        Hlvalue::Variable(len_cond.clone()),
        Hlvalue::Variable(j_cond.clone()),
    ]);

    let l1_body = variable_with_lltype("l1", ptr1.clone());
    let l2_body = variable_with_lltype("l2", ptr2.clone());
    let len_body = variable_with_lltype("len1", LowLevelType::Signed);
    let j_body = variable_with_lltype("j", LowLevelType::Signed);
    let block_loop_body = Block::shared(vec![
        Hlvalue::Variable(l1_body.clone()),
        Hlvalue::Variable(l2_body.clone()),
        Hlvalue::Variable(len_body.clone()),
        Hlvalue::Variable(j_body.clone()),
    ]);

    // `ll_listeq`: `if not l1 and not l2: return True`;
    // `if not l1 or not l2: return False` before any length read.
    let z1 = variable_with_lltype("z1", LowLevelType::Bool);
    let z2 = variable_with_lltype("z2", LowLevelType::Bool);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "ptr_iszero",
        vec![Hlvalue::Variable(l1.clone())],
        Hlvalue::Variable(z1.clone()),
    ));
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "ptr_iszero",
        vec![Hlvalue::Variable(l2.clone())],
        Hlvalue::Variable(z2.clone()),
    ));
    let both_null = variable_with_lltype("both_null", LowLevelType::Bool);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "int_and",
        vec![Hlvalue::Variable(z1.clone()), Hlvalue::Variable(z2.clone())],
        Hlvalue::Variable(both_null.clone()),
    ));

    let l1_one = variable_with_lltype("l1", ptr1.clone());
    let l2_one = variable_with_lltype("l2", ptr2.clone());
    let z1_one = variable_with_lltype("z1", LowLevelType::Bool);
    let z2_one = variable_with_lltype("z2", LowLevelType::Bool);
    let block_one_null = Block::shared(vec![
        Hlvalue::Variable(l1_one.clone()),
        Hlvalue::Variable(l2_one.clone()),
        Hlvalue::Variable(z1_one.clone()),
        Hlvalue::Variable(z2_one.clone()),
    ]);

    let l1_len = variable_with_lltype("l1", ptr1.clone());
    let l2_len = variable_with_lltype("l2", ptr2.clone());
    let block_len = Block::shared(vec![
        Hlvalue::Variable(l1_len.clone()),
        Hlvalue::Variable(l2_len.clone()),
    ]);

    startblock.borrow_mut().exitswitch = Some(Hlvalue::Variable(both_null));
    startblock.closeblock(vec![
        Link::new(
            vec![bool_const(true)],
            Some(graph.returnblock.clone()),
            Some(bool_const(true)),
        )
        .into_ref(),
        Link::new(
            vec![
                Hlvalue::Variable(l1),
                Hlvalue::Variable(l2),
                Hlvalue::Variable(z1),
                Hlvalue::Variable(z2),
            ],
            Some(block_one_null.clone()),
            Some(bool_const(false)),
        )
        .into_ref(),
    ]);

    let one_null = variable_with_lltype("one_null", LowLevelType::Bool);
    block_one_null
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "int_or",
            vec![Hlvalue::Variable(z1_one), Hlvalue::Variable(z2_one)],
            Hlvalue::Variable(one_null.clone()),
        ));
    block_one_null.borrow_mut().exitswitch = Some(Hlvalue::Variable(one_null));
    block_one_null.closeblock(vec![
        Link::new(
            vec![bool_const(false)],
            Some(graph.returnblock.clone()),
            Some(bool_const(true)),
        )
        .into_ref(),
        Link::new(
            vec![Hlvalue::Variable(l1_one), Hlvalue::Variable(l2_one)],
            Some(block_len.clone()),
            Some(bool_const(false)),
        )
        .into_ref(),
    ]);

    let len1 = emit_list_length_read(&block_len, layout1, &l1_len);
    let len2 = emit_list_length_read(&block_len, layout2, &l2_len);
    let lens_ne = variable_with_lltype("lens_ne", LowLevelType::Bool);
    block_len.borrow_mut().operations.push(SpaceOperation::new(
        "int_ne",
        vec![Hlvalue::Variable(len1.clone()), Hlvalue::Variable(len2)],
        Hlvalue::Variable(lens_ne.clone()),
    ));
    block_len.borrow_mut().exitswitch = Some(Hlvalue::Variable(lens_ne));
    block_len.closeblock(vec![
        Link::new(
            vec![bool_const(false)],
            Some(graph.returnblock.clone()),
            Some(bool_const(true)),
        )
        .into_ref(),
        Link::new(
            vec![
                Hlvalue::Variable(l1_len),
                Hlvalue::Variable(l2_len),
                Hlvalue::Variable(len1),
                signed_const(0),
            ],
            Some(block_loop_cond.clone()),
            Some(bool_const(false)),
        )
        .into_ref(),
    ]);

    let still = variable_with_lltype("still", LowLevelType::Bool);
    block_loop_cond
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "int_lt",
            vec![
                Hlvalue::Variable(j_cond.clone()),
                Hlvalue::Variable(len_cond.clone()),
            ],
            Hlvalue::Variable(still.clone()),
        ));
    block_loop_cond.borrow_mut().exitswitch = Some(Hlvalue::Variable(still));
    block_loop_cond.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(l1_cond),
                Hlvalue::Variable(l2_cond),
                Hlvalue::Variable(len_cond),
                Hlvalue::Variable(j_cond),
            ],
            Some(block_loop_body.clone()),
            Some(bool_const(true)),
        )
        .into_ref(),
        Link::new(
            vec![bool_const(true)],
            Some(graph.returnblock.clone()),
            Some(bool_const(false)),
        )
        .into_ref(),
    ]);

    let v1 = variable_with_lltype("v1", item_lltype.clone());
    let v2 = variable_with_lltype("v2", item_lltype.clone());
    block_loop_body
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "direct_call",
            vec![
                Hlvalue::Constant(getitem1),
                Hlvalue::Variable(l1_body.clone()),
                Hlvalue::Variable(j_body.clone()),
            ],
            Hlvalue::Variable(v1.clone()),
        ));
    block_loop_body
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "direct_call",
            vec![
                Hlvalue::Constant(getitem2),
                Hlvalue::Variable(l2_body.clone()),
                Hlvalue::Variable(j_body.clone()),
            ],
            Hlvalue::Variable(v2.clone()),
        ));
    let same = variable_with_lltype("same", LowLevelType::Bool);
    match &item_eq {
        Some(helper) => {
            let func_const = sub_helper_funcptr_constant(rtyper, helper)?;
            block_loop_body
                .borrow_mut()
                .operations
                .push(SpaceOperation::new(
                    "direct_call",
                    vec![
                        Hlvalue::Constant(func_const),
                        Hlvalue::Variable(v1),
                        Hlvalue::Variable(v2),
                    ],
                    Hlvalue::Variable(same.clone()),
                ));
        }
        None => {
            let eq_op = primitive_item_eq_op(&item_lltype)?;
            block_loop_body
                .borrow_mut()
                .operations
                .push(SpaceOperation::new(
                    eq_op,
                    vec![Hlvalue::Variable(v1), Hlvalue::Variable(v2)],
                    Hlvalue::Variable(same.clone()),
                ));
        }
    }
    let next_j = variable_with_lltype("next_j", LowLevelType::Signed);
    block_loop_body
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "int_add",
            vec![Hlvalue::Variable(j_body), signed_const(1)],
            Hlvalue::Variable(next_j.clone()),
        ));
    block_loop_body.borrow_mut().exitswitch = Some(Hlvalue::Variable(same));
    block_loop_body.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(l1_body),
                Hlvalue::Variable(l2_body),
                Hlvalue::Variable(len_body),
                Hlvalue::Variable(next_j),
            ],
            Some(block_loop_cond),
            Some(bool_const(true)),
        )
        .into_ref(),
        Link::new(
            vec![bool_const(false)],
            Some(graph.returnblock.clone()),
            Some(bool_const(false)),
        )
        .into_ref(),
    ]);

    let mut func = GraphFunc::new(
        name.to_string(),
        Constant::new(ConstValue::Dict(Default::default())),
    );
    // `look_inside_iff` (`rlib/jit.py`): `unroll_safe(func)` then
    // `func._annspecialcase_ = "specialize:call_location"`.
    func._jit_unroll_safe_ = true;
    func.annspecialcase = Some("specialize:call_location".to_string());
    graph.func = Some(func.clone());
    Ok(helper_pygraph_from_graph(
        graph,
        vec!["l1".to_string(), "l2".to_string()],
        func,
    ))
}

/// Function pointer whose `_name` is the CallPath harvested from
/// `rlib/jit.py isvirtual`. Spine B splits that name on `::` so
/// `rewrite_op_direct_call` emits `ref_isvirtual`.
fn isvirtual_intrinsic_funcptr(
    rtyper: &RPythonTyper,
    ptr_lltype: LowLevelType,
) -> Result<Constant, TyperError> {
    jit_isvirtual_intrinsic_funcptr(rtyper, ptr_lltype)
}

/// `rlib/jit.py isvirtual`: the interpreter fallback is
/// `NonConstant(False)` inside the marked intrinsic; the traced path is
/// the oopspec `jit.isvirtual`, rewritten to `ref_isvirtual`.
fn build_ll_listeq_isvirtual_helper_graph(
    rtyper: &RPythonTyper,
    name: &str,
    ptr_lltype: LowLevelType,
) -> Result<PyGraph, TyperError> {
    let value = variable_with_lltype("value", ptr_lltype.clone());
    let startblock = Block::shared(vec![Hlvalue::Variable(value.clone())]);
    let return_var = variable_with_lltype("result", LowLevelType::Bool);
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(return_var),
    );
    let result = variable_with_lltype("result", LowLevelType::Bool);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "direct_call",
        vec![
            Hlvalue::Constant(isvirtual_intrinsic_funcptr(rtyper, ptr_lltype)?),
            Hlvalue::Variable(value),
        ],
        Hlvalue::Variable(result.clone()),
    ));
    startblock.closeblock(vec![
        Link::new(
            vec![Hlvalue::Variable(result)],
            Some(graph.returnblock.clone()),
            None,
        )
        .into_ref(),
    ]);
    let mut func = GraphFunc::new(
        name.to_string(),
        Constant::new(ConstValue::Dict(Default::default())),
    );
    // `rlib/jit.py isvirtual` is `@specialize.call_location()`.
    func.annspecialcase = Some("specialize:call_location".to_string());
    graph.func = Some(func.clone());
    Ok(helper_pygraph_from_graph(
        graph,
        vec!["value".to_string()],
        func,
    ))
}

/// `look_inside_iff`'s `@dont_look_inside` trampoline: one `direct_call`
/// of the original `ll_listeq` loop.
fn build_ll_listeq_trampoline_helper_graph(
    name: &str,
    ptr1: LowLevelType,
    ptr2: LowLevelType,
    orig_fn: Constant,
) -> Result<PyGraph, TyperError> {
    let l1 = variable_with_lltype("l1", ptr1);
    let l2 = variable_with_lltype("l2", ptr2);
    let startblock = Block::shared(vec![
        Hlvalue::Variable(l1.clone()),
        Hlvalue::Variable(l2.clone()),
    ]);
    let return_var = variable_with_lltype("result", LowLevelType::Bool);
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(return_var),
    );
    let res = variable_with_lltype("result", LowLevelType::Bool);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "direct_call",
        vec![
            Hlvalue::Constant(orig_fn),
            Hlvalue::Variable(l1),
            Hlvalue::Variable(l2),
        ],
        Hlvalue::Variable(res.clone()),
    ));
    startblock.closeblock(vec![
        Link::new(
            vec![Hlvalue::Variable(res)],
            Some(graph.returnblock.clone()),
            None,
        )
        .into_ref(),
    ]);
    let mut func = GraphFunc::new(
        name.to_string(),
        Constant::new(ConstValue::Dict(Default::default())),
    );
    // `@dont_look_inside` (`rlib/jit.py` `look_inside_iff`); the trampoline
    // also receives `specialize:call_location`.
    func._jit_look_inside_ = Some(false);
    func.annspecialcase = Some("specialize:call_location".to_string());
    graph.func = Some(func.clone());
    Ok(helper_pygraph_from_graph(
        graph,
        vec!["l1".to_string(), "l2".to_string()],
        func,
    ))
}

/// `rlist.py` `listeq_unroll_case`:
/// `(isvirtual(l1) and l1.ll_length() < 10) or (isvirtual(l2) and l2.ll_length() < 10)`.
/// The `and`/`or` short-circuit so a non-virtual list never reads length.
#[allow(clippy::too_many_arguments)]
fn build_ll_listeq_unroll_case_helper_graph(
    name: &str,
    ptr1: LowLevelType,
    ptr2: LowLevelType,
    layout1: ListLayout,
    layout2: ListLayout,
    isvirtual_fn: Constant,
    isvirtual2_fn: Constant,
) -> Result<PyGraph, TyperError> {
    let l1 = variable_with_lltype("l1", ptr1.clone());
    let l2 = variable_with_lltype("l2", ptr2.clone());
    let startblock = Block::shared(vec![
        Hlvalue::Variable(l1.clone()),
        Hlvalue::Variable(l2.clone()),
    ]);
    let return_var = variable_with_lltype("result", LowLevelType::Bool);
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(return_var),
    );

    let l1_len1 = variable_with_lltype("l1", ptr1.clone());
    let l2_len1 = variable_with_lltype("l2", ptr2.clone());
    let block_len1 = Block::shared(vec![
        Hlvalue::Variable(l1_len1.clone()),
        Hlvalue::Variable(l2_len1.clone()),
    ]);

    let l1_v2 = variable_with_lltype("l1", ptr1.clone());
    let l2_v2 = variable_with_lltype("l2", ptr2.clone());
    let block_v2 = Block::shared(vec![
        Hlvalue::Variable(l1_v2.clone()),
        Hlvalue::Variable(l2_v2.clone()),
    ]);

    let l1_len2 = variable_with_lltype("l1", ptr1.clone());
    let l2_len2 = variable_with_lltype("l2", ptr2.clone());
    let block_len2 = Block::shared(vec![
        Hlvalue::Variable(l1_len2),
        Hlvalue::Variable(l2_len2.clone()),
    ]);

    let v1 = variable_with_lltype("v1", LowLevelType::Bool);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "direct_call",
        vec![
            Hlvalue::Constant(isvirtual_fn),
            Hlvalue::Variable(l1.clone()),
        ],
        Hlvalue::Variable(v1.clone()),
    ));
    startblock.borrow_mut().exitswitch = Some(Hlvalue::Variable(v1));
    startblock.closeblock(vec![
        Link::new(
            vec![Hlvalue::Variable(l1.clone()), Hlvalue::Variable(l2.clone())],
            Some(block_len1.clone()),
            Some(bool_const(true)),
        )
        .into_ref(),
        Link::new(
            vec![Hlvalue::Variable(l1), Hlvalue::Variable(l2)],
            Some(block_v2.clone()),
            Some(bool_const(false)),
        )
        .into_ref(),
    ]);

    let len1 = emit_list_length_read(&block_len1, layout1, &l1_len1);
    let below1 = variable_with_lltype("below1", LowLevelType::Bool);
    block_len1.borrow_mut().operations.push(SpaceOperation::new(
        "int_lt",
        vec![Hlvalue::Variable(len1), signed_const(10)],
        Hlvalue::Variable(below1.clone()),
    ));
    block_len1.borrow_mut().exitswitch = Some(Hlvalue::Variable(below1));
    block_len1.closeblock(vec![
        Link::new(
            vec![bool_const(true)],
            Some(graph.returnblock.clone()),
            Some(bool_const(true)),
        )
        .into_ref(),
        Link::new(
            vec![Hlvalue::Variable(l1_len1), Hlvalue::Variable(l2_len1)],
            Some(block_v2.clone()),
            Some(bool_const(false)),
        )
        .into_ref(),
    ]);

    let v2 = variable_with_lltype("v2", LowLevelType::Bool);
    block_v2.borrow_mut().operations.push(SpaceOperation::new(
        "direct_call",
        vec![
            Hlvalue::Constant(isvirtual2_fn),
            Hlvalue::Variable(l2_v2.clone()),
        ],
        Hlvalue::Variable(v2.clone()),
    ));
    block_v2.borrow_mut().exitswitch = Some(Hlvalue::Variable(v2));
    block_v2.closeblock(vec![
        Link::new(
            vec![Hlvalue::Variable(l1_v2), Hlvalue::Variable(l2_v2)],
            Some(block_len2.clone()),
            Some(bool_const(true)),
        )
        .into_ref(),
        Link::new(
            vec![bool_const(false)],
            Some(graph.returnblock.clone()),
            Some(bool_const(false)),
        )
        .into_ref(),
    ]);

    let len2 = emit_list_length_read(&block_len2, layout2, &l2_len2);
    let below2 = variable_with_lltype("below2", LowLevelType::Bool);
    block_len2.borrow_mut().operations.push(SpaceOperation::new(
        "int_lt",
        vec![Hlvalue::Variable(len2), signed_const(10)],
        Hlvalue::Variable(below2.clone()),
    ));
    block_len2.borrow_mut().exitswitch = Some(Hlvalue::Variable(below2));
    block_len2.closeblock(vec![
        Link::new(
            vec![bool_const(true)],
            Some(graph.returnblock.clone()),
            Some(bool_const(true)),
        )
        .into_ref(),
        Link::new(
            vec![bool_const(false)],
            Some(graph.returnblock.clone()),
            Some(bool_const(false)),
        )
        .into_ref(),
    ]);

    let mut func = GraphFunc::new(
        name.to_string(),
        Constant::new(ConstValue::Dict(Default::default())),
    );
    // `look_inside_iff` stamps `specialize:call_location` on the predicate.
    func.annspecialcase = Some("specialize:call_location".to_string());
    graph.func = Some(func.clone());
    Ok(helper_pygraph_from_graph(
        graph,
        vec!["l1".to_string(), "l2".to_string()],
        func,
    ))
}

/// `rlib/jit.py look_inside_iff` wrapper around `ll_listeq`:
///
/// ```python
/// def f(l1, l2):
///     if not we_are_jitted() or listeq_unroll_case(l1, l2):
///         return orig(l1, l2)
///     else:
///         return trampoline(l1, l2)
/// ```
///
/// `we_are_jitted` is the `SpecTag` exitswitch (true link first, matching
/// [`build_ll_alloc_and_set_look_inside_iff_helper_graph`]).
fn build_ll_listeq_look_inside_iff_helper_graph(
    name: &str,
    ptr1: LowLevelType,
    ptr2: LowLevelType,
    orig_fn: Constant,
    trampoline_fn: Constant,
    unroll_fn: Constant,
) -> Result<PyGraph, TyperError> {
    let l1 = variable_with_lltype("l1", ptr1.clone());
    let l2 = variable_with_lltype("l2", ptr2.clone());
    let startblock = Block::shared(vec![
        Hlvalue::Variable(l1.clone()),
        Hlvalue::Variable(l2.clone()),
    ]);
    let return_var = variable_with_lltype("result", LowLevelType::Bool);
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(return_var),
    );

    let orig_l1 = variable_with_lltype("l1", ptr1.clone());
    let orig_l2 = variable_with_lltype("l2", ptr2.clone());
    let block_orig = Block::shared(vec![
        Hlvalue::Variable(orig_l1.clone()),
        Hlvalue::Variable(orig_l2.clone()),
    ]);
    let orig_res = variable_with_lltype("result", LowLevelType::Bool);
    block_orig.borrow_mut().operations.push(SpaceOperation::new(
        "direct_call",
        vec![
            Hlvalue::Constant(orig_fn),
            Hlvalue::Variable(orig_l1),
            Hlvalue::Variable(orig_l2),
        ],
        Hlvalue::Variable(orig_res.clone()),
    ));
    block_orig.closeblock(vec![
        Link::new(
            vec![Hlvalue::Variable(orig_res)],
            Some(graph.returnblock.clone()),
            None,
        )
        .into_ref(),
    ]);

    let tr_l1 = variable_with_lltype("l1", ptr1.clone());
    let tr_l2 = variable_with_lltype("l2", ptr2.clone());
    let block_tramp = Block::shared(vec![
        Hlvalue::Variable(tr_l1.clone()),
        Hlvalue::Variable(tr_l2.clone()),
    ]);
    let tr_res = variable_with_lltype("result", LowLevelType::Bool);
    block_tramp
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "direct_call",
            vec![
                Hlvalue::Constant(trampoline_fn),
                Hlvalue::Variable(tr_l1),
                Hlvalue::Variable(tr_l2),
            ],
            Hlvalue::Variable(tr_res.clone()),
        ));
    block_tramp.closeblock(vec![
        Link::new(
            vec![Hlvalue::Variable(tr_res)],
            Some(graph.returnblock.clone()),
            None,
        )
        .into_ref(),
    ]);

    let pred_l1 = variable_with_lltype("l1", ptr1);
    let pred_l2 = variable_with_lltype("l2", ptr2);
    let block_pred = Block::shared(vec![
        Hlvalue::Variable(pred_l1.clone()),
        Hlvalue::Variable(pred_l2.clone()),
    ]);
    let pred = variable_with_lltype("unroll", LowLevelType::Bool);
    block_pred.borrow_mut().operations.push(SpaceOperation::new(
        "direct_call",
        vec![
            Hlvalue::Constant(unroll_fn),
            Hlvalue::Variable(pred_l1.clone()),
            Hlvalue::Variable(pred_l2.clone()),
        ],
        Hlvalue::Variable(pred.clone()),
    ));
    block_pred.borrow_mut().exitswitch = Some(Hlvalue::Variable(pred));
    block_pred.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(pred_l1.clone()),
                Hlvalue::Variable(pred_l2.clone()),
            ],
            Some(block_orig.clone()),
            Some(bool_const(true)),
        )
        .into_ref(),
        Link::new(
            vec![Hlvalue::Variable(pred_l1), Hlvalue::Variable(pred_l2)],
            Some(block_tramp),
            Some(bool_const(false)),
        )
        .into_ref(),
    ]);

    startblock.borrow_mut().exitswitch = Some(Hlvalue::Constant(Constant::with_concretetype(
        ConstValue::SpecTag(WE_ARE_JITTED_TAG_ID),
        LowLevelType::Bool,
    )));
    startblock.closeblock(vec![
        Link::new(
            vec![Hlvalue::Variable(l1.clone()), Hlvalue::Variable(l2.clone())],
            Some(block_pred),
            Some(bool_const(true)),
        )
        .into_ref(),
        Link::new(
            vec![Hlvalue::Variable(l1), Hlvalue::Variable(l2)],
            Some(block_orig),
            Some(bool_const(false)),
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
        vec!["l1".to_string(), "l2".to_string()],
        func,
    ))
}

/// Push the `ll_length` read for `layout` onto `block` and return the Signed
/// length var: `getarraysize(l)` (Fixed, bare `Ptr(GcArray)`),
/// `getfield(l, "length")` (Resized, GC list header), or
/// `getfield(l, "len")` (RustVec raw header).
fn emit_list_length_read(block: &BlockRef, layout: ListLayout, l: &Variable) -> Variable {
    let length = variable_with_lltype("length", LowLevelType::Signed);
    let op = match layout {
        ListLayout::Fixed => SpaceOperation::new(
            "getarraysize",
            vec![Hlvalue::Variable(l.clone())],
            Hlvalue::Variable(length.clone()),
        ),
        ListLayout::Resized => SpaceOperation::new(
            "getfield",
            vec![Hlvalue::Variable(l.clone()), void_field_const("length")],
            Hlvalue::Variable(length.clone()),
        ),
        ListLayout::RustVec => SpaceOperation::new(
            "getfield",
            vec![Hlvalue::Variable(l.clone()), void_field_const("len")],
            Hlvalue::Variable(length.clone()),
        ),
    };
    block.borrow_mut().operations.push(op);
    length
}

/// Build (or retrieve cached) the layout's `ll_*_getitem_fast` sub-helper and
/// return a funcptr `Constant` to `direct_call` it (the `basegetitem` of
/// `rlist.py:266`).
fn list_getitem_fast_funcptr(
    rtyper: &RPythonTyper,
    layout: ListLayout,
    foldable: bool,
    ptr_lltype: LowLevelType,
    item_lltype: LowLevelType,
) -> Result<Constant, TyperError> {
    // rlist.py:264-266 — the `basegetitem` passed into every (nonneg×checkidx)
    // wrapper is the foldable `ll_getitem_foldable_nonneg` (rlist.py)
    // when the list item is not mutated.  Only Fixed has a foldable element
    // load; Resized is always mutated, so `foldable` is never set for it.
    let foldable_fixed = foldable && matches!(layout, ListLayout::Fixed);
    let name = if foldable_fixed {
        layout.getitem_fast_foldable_name().to_string()
    } else {
        layout.getitem_fast_name().to_string()
    };
    let name_owned = name.clone();
    let ptr_for_builder = ptr_lltype.clone();
    let item_for_builder = item_lltype.clone();
    let inner = rtyper.lowlevel_helper_function_with_builder(
        name,
        vec![ptr_lltype, LowLevelType::Signed],
        item_lltype,
        move |_rtyper, _args, _result| match layout {
            ListLayout::Fixed if foldable_fixed => {
                build_ll_fixed_getitem_fast_foldable_helper_graph(
                    &name_owned,
                    ptr_for_builder.clone(),
                    item_for_builder.clone(),
                )
            }
            ListLayout::Fixed => build_ll_fixed_getitem_fast_helper_graph(
                &name_owned,
                ptr_for_builder.clone(),
                item_for_builder.clone(),
            ),
            ListLayout::Resized => build_ll_getitem_fast_helper_graph(
                &name_owned,
                ptr_for_builder.clone(),
                item_for_builder.clone(),
            ),
            ListLayout::RustVec => rustvec_does_not_mint_list_getitem_fast(),
        },
    )?;
    sub_helper_funcptr_constant(rtyper, &inner)
}

/// rlist.py `ll_getitem` with `func is dum_nocheck` — negative index,
/// no bound check: `if index < 0: index += l.ll_length(); return
/// basegetitem(l, index)`. 3-block CFG (start → block_neg_fix → block_dispatch)
/// forwarding the possibly-fixed index to a `direct_call` of the layout's
/// `ll_*_getitem_fast`.
fn build_ll_list_getitem_neg_helper_graph(
    rtyper: &RPythonTyper,
    layout: ListLayout,
    name: &str,
    foldable: bool,
    ptr_lltype: LowLevelType,
    item_lltype: LowLevelType,
) -> Result<PyGraph, TyperError> {
    let c_fast = list_getitem_fast_funcptr(
        rtyper,
        layout,
        foldable,
        ptr_lltype.clone(),
        item_lltype.clone(),
    )?;

    let l = variable_with_lltype("l", ptr_lltype.clone());
    let i = variable_with_lltype("index", LowLevelType::Signed);
    let startblock = Block::shared(vec![
        Hlvalue::Variable(l.clone()),
        Hlvalue::Variable(i.clone()),
    ]);
    let return_var = variable_with_lltype("result", item_lltype.clone());
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(return_var),
    );

    let l_fix = variable_with_lltype("l", ptr_lltype.clone());
    let i_fix = variable_with_lltype("index", LowLevelType::Signed);
    let block_neg_fix = Block::shared(vec![
        Hlvalue::Variable(l_fix.clone()),
        Hlvalue::Variable(i_fix.clone()),
    ]);

    let l_disp = variable_with_lltype("l", ptr_lltype);
    let i_disp = variable_with_lltype("index", LowLevelType::Signed);
    let block_dispatch = Block::shared(vec![
        Hlvalue::Variable(l_disp.clone()),
        Hlvalue::Variable(i_disp.clone()),
    ]);

    // start: is_neg = int_lt(index, 0); branch.
    let is_neg = variable_with_lltype("is_neg", LowLevelType::Bool);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "int_lt",
        vec![Hlvalue::Variable(i.clone()), signed_const(0)],
        Hlvalue::Variable(is_neg.clone()),
    ));
    startblock.borrow_mut().exitswitch = Some(Hlvalue::Variable(is_neg));
    startblock.closeblock(vec![
        Link::new(
            vec![Hlvalue::Variable(l.clone()), Hlvalue::Variable(i.clone())],
            Some(block_neg_fix.clone()),
            Some(bool_const(true)),
        )
        .into_ref(),
        Link::new(
            vec![Hlvalue::Variable(l), Hlvalue::Variable(i)],
            Some(block_dispatch.clone()),
            Some(bool_const(false)),
        )
        .into_ref(),
    ]);

    // block_neg_fix: length = <len read>; i_fixed = int_add(index, length).
    let length = emit_list_length_read(&block_neg_fix, layout, &l_fix);
    let i_fixed = variable_with_lltype("index", LowLevelType::Signed);
    block_neg_fix
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "int_add",
            vec![Hlvalue::Variable(i_fix), Hlvalue::Variable(length)],
            Hlvalue::Variable(i_fixed.clone()),
        ));
    block_neg_fix.closeblock(vec![
        Link::new(
            vec![Hlvalue::Variable(l_fix), Hlvalue::Variable(i_fixed)],
            Some(block_dispatch.clone()),
            None,
        )
        .into_ref(),
    ]);

    // block_dispatch: c = direct_call(fast, l, index); return c.
    let c = variable_with_lltype("c", item_lltype);
    block_dispatch
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "direct_call",
            vec![
                Hlvalue::Constant(c_fast),
                Hlvalue::Variable(l_disp),
                Hlvalue::Variable(i_disp),
            ],
            Hlvalue::Variable(c.clone()),
        ));
    block_dispatch.closeblock(vec![
        Link::new(
            vec![Hlvalue::Variable(c)],
            Some(graph.returnblock.clone()),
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
        vec!["l".to_string(), "index".to_string()],
        func,
    ))
}

/// rlist.py `ll_getitem_nonneg` with `func is dum_checkidx` —
/// nonneg index, bound check: `if index >= l.ll_length(): raise IndexError;
/// return basegetitem(l, index)`. 2-block CFG plus graph.exceptblock.
fn build_ll_list_getitem_nonneg_checked_helper_graph(
    rtyper: &RPythonTyper,
    layout: ListLayout,
    name: &str,
    foldable: bool,
    ptr_lltype: LowLevelType,
    item_lltype: LowLevelType,
) -> Result<PyGraph, TyperError> {
    let c_fast = list_getitem_fast_funcptr(
        rtyper,
        layout,
        foldable,
        ptr_lltype.clone(),
        item_lltype.clone(),
    )?;
    let exc_args = exception_args("IndexError")?;

    let l = variable_with_lltype("l", ptr_lltype.clone());
    let i = variable_with_lltype("index", LowLevelType::Signed);
    let startblock = Block::shared(vec![
        Hlvalue::Variable(l.clone()),
        Hlvalue::Variable(i.clone()),
    ]);
    let return_var = variable_with_lltype("result", item_lltype.clone());
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(return_var),
    );

    let l_disp = variable_with_lltype("l", ptr_lltype);
    let i_disp = variable_with_lltype("index", LowLevelType::Signed);
    let block_dispatch = Block::shared(vec![
        Hlvalue::Variable(l_disp.clone()),
        Hlvalue::Variable(i_disp.clone()),
    ]);

    // start: length = <len read>; oob = int_ge(index, length); branch.
    let length = emit_list_length_read(&startblock, layout, &l);
    let oob = variable_with_lltype("oob", LowLevelType::Bool);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "int_ge",
        vec![Hlvalue::Variable(i.clone()), Hlvalue::Variable(length)],
        Hlvalue::Variable(oob.clone()),
    ));
    startblock.borrow_mut().exitswitch = Some(Hlvalue::Variable(oob));
    startblock.closeblock(vec![
        Link::new(
            exc_args,
            Some(graph.exceptblock.clone()),
            Some(bool_const(true)),
        )
        .into_ref(),
        Link::new(
            vec![Hlvalue::Variable(l), Hlvalue::Variable(i)],
            Some(block_dispatch.clone()),
            Some(bool_const(false)),
        )
        .into_ref(),
    ]);

    // block_dispatch: c = direct_call(fast, l, index); return c.
    let c = variable_with_lltype("c", item_lltype);
    block_dispatch
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "direct_call",
            vec![
                Hlvalue::Constant(c_fast),
                Hlvalue::Variable(l_disp),
                Hlvalue::Variable(i_disp),
            ],
            Hlvalue::Variable(c.clone()),
        ));
    block_dispatch.closeblock(vec![
        Link::new(
            vec![Hlvalue::Variable(c)],
            Some(graph.returnblock.clone()),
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
        vec!["l".to_string(), "index".to_string()],
        func,
    ))
}

/// rlist.py `ll_pop_default` — `lst.pop()` with no index.
///
/// ```python
/// def ll_pop_default(func, l):
///     length = l.ll_length()
///     if func is dum_checkidx and (length == 0):
///         raise IndexError
///     ll_assert(length > 0, "pop from empty list")
///     index = length - 1
///     newlength = index
///     res = l.ll_getitem_fast(index)
///     null = ll_null_item(l)
///     if null is not None:
///         l.ll_setitem_fast(index, null)
///     l._ll_resize_le(newlength)
///     return res
/// ```
///
/// `dum_checkidx` vs `dum_nocheck` is specialized into two helper graphs
/// (the same split `ll_getitem_nonneg_checked` / `ll_getitem_fast` uses).
/// IndexError on the empty-list path is modelled on
/// [`build_ll_list_getitem_nonneg_checked_helper_graph`].
fn build_ll_pop_default_helper_graph(
    rtyper: &RPythonTyper,
    name: &str,
    checkidx: bool,
    ptr_lltype: LowLevelType,
    item_lltype: LowLevelType,
    getitem_fast: &LowLevelFunction,
    setitem_fast: &LowLevelFunction,
    resize_le: &LowLevelFunction,
) -> Result<PyGraph, TyperError> {
    let getitem_const = sub_helper_funcptr_constant(rtyper, getitem_fast)?;
    let setitem_const = if list_item_is_ptr(&item_lltype) {
        Some(sub_helper_funcptr_constant(rtyper, setitem_fast)?)
    } else {
        None
    };
    let resize_const = sub_helper_funcptr_constant(rtyper, resize_le)?;
    let null_item = if list_item_is_ptr(&item_lltype) {
        Some(list_item_null_const(&item_lltype)?)
    } else {
        None
    };

    let emit_body = |block: &BlockRef, l: &Variable, length: &Variable| -> Variable {
        let gt0 = variable_with_lltype("gt0", LowLevelType::Bool);
        block.borrow_mut().operations.push(SpaceOperation::new(
            "int_gt",
            vec![Hlvalue::Variable(length.clone()), signed_const(0)],
            Hlvalue::Variable(gt0.clone()),
        ));
        emit_debug_assert(block, gt0, "pop from empty list");
        let index = variable_with_lltype("index", LowLevelType::Signed);
        block.borrow_mut().operations.push(SpaceOperation::new(
            "int_sub",
            vec![Hlvalue::Variable(length.clone()), signed_const(1)],
            Hlvalue::Variable(index.clone()),
        ));
        let res = variable_with_lltype("res", item_lltype.clone());
        block.borrow_mut().operations.push(SpaceOperation::new(
            "direct_call",
            vec![
                Hlvalue::Constant(getitem_const.clone()),
                Hlvalue::Variable(l.clone()),
                Hlvalue::Variable(index.clone()),
            ],
            Hlvalue::Variable(res.clone()),
        ));
        if let (Some(setitem), Some(null)) = (setitem_const.as_ref(), null_item.as_ref()) {
            block.borrow_mut().operations.push(SpaceOperation::new(
                "direct_call",
                vec![
                    Hlvalue::Constant(setitem.clone()),
                    Hlvalue::Variable(l.clone()),
                    Hlvalue::Variable(index.clone()),
                    null.clone(),
                ],
                Hlvalue::Variable(variable_with_lltype("v", LowLevelType::Void)),
            ));
        }
        block.borrow_mut().operations.push(SpaceOperation::new(
            "direct_call",
            vec![
                Hlvalue::Constant(resize_const.clone()),
                Hlvalue::Variable(l.clone()),
                Hlvalue::Variable(index),
            ],
            Hlvalue::Variable(variable_with_lltype("v", LowLevelType::Void)),
        ));
        res
    };

    let l_arg = variable_with_lltype("l", ptr_lltype.clone());
    let startblock = Block::shared(vec![Hlvalue::Variable(l_arg.clone())]);
    let return_var = variable_with_lltype("result", item_lltype.clone());
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(return_var),
    );

    if checkidx {
        let exc_args = exception_args("IndexError")?;
        let length = emit_list_length_read(&startblock, ListLayout::Resized, &l_arg);
        let empty = variable_with_lltype("empty", LowLevelType::Bool);
        startblock.borrow_mut().operations.push(SpaceOperation::new(
            "int_eq",
            vec![Hlvalue::Variable(length.clone()), signed_const(0)],
            Hlvalue::Variable(empty.clone()),
        ));

        let l_body = variable_with_lltype("l", ptr_lltype);
        let length_body = variable_with_lltype("length", LowLevelType::Signed);
        let block_body = Block::shared(vec![
            Hlvalue::Variable(l_body.clone()),
            Hlvalue::Variable(length_body.clone()),
        ]);

        startblock.borrow_mut().exitswitch = Some(Hlvalue::Variable(empty));
        startblock.closeblock(vec![
            Link::new(
                exc_args,
                Some(graph.exceptblock.clone()),
                Some(bool_const(true)),
            )
            .into_ref(),
            Link::new(
                vec![Hlvalue::Variable(l_arg), Hlvalue::Variable(length)],
                Some(block_body.clone()),
                Some(bool_const(false)),
            )
            .into_ref(),
        ]);

        let res = emit_body(&block_body, &l_body, &length_body);
        block_body.closeblock(vec![
            Link::new(
                vec![Hlvalue::Variable(res)],
                Some(graph.returnblock.clone()),
                None,
            )
            .into_ref(),
        ]);
    } else {
        let length = emit_list_length_read(&startblock, ListLayout::Resized, &l_arg);
        let res = emit_body(&startblock, &l_arg, &length);
        startblock.closeblock(vec![
            Link::new(
                vec![Hlvalue::Variable(res)],
                Some(graph.returnblock.clone()),
                None,
            )
            .into_ref(),
        ]);
    }

    let func = GraphFunc::new(
        name.to_string(),
        Constant::new(ConstValue::Dict(Default::default())),
    );
    graph.func = Some(func.clone());
    Ok(helper_pygraph_from_graph(
        graph,
        vec!["l".to_string()],
        func,
    ))
}

/// rlist.py `ll_getitem` with `func is dum_checkidx` — the negative
/// index is folded in (`index += length`) then the `0 <= index < length`
/// window is enforced, raising IndexError otherwise. The r_uint window test
/// is lowered to the signed-explicit `index >= length or index < 0` form
/// (matching the `ll_stritem_checked` lowering): 5-block CFG (start →
/// block_neg_fix → block_check_high → block_check_low → block_dispatch) plus
/// graph.exceptblock.
fn build_ll_list_getitem_checked_helper_graph(
    rtyper: &RPythonTyper,
    layout: ListLayout,
    name: &str,
    foldable: bool,
    ptr_lltype: LowLevelType,
    item_lltype: LowLevelType,
) -> Result<PyGraph, TyperError> {
    let c_fast = list_getitem_fast_funcptr(
        rtyper,
        layout,
        foldable,
        ptr_lltype.clone(),
        item_lltype.clone(),
    )?;
    let exc_args = exception_args("IndexError")?;

    let l = variable_with_lltype("l", ptr_lltype.clone());
    let i = variable_with_lltype("index", LowLevelType::Signed);
    let startblock = Block::shared(vec![
        Hlvalue::Variable(l.clone()),
        Hlvalue::Variable(i.clone()),
    ]);
    let return_var = variable_with_lltype("result", item_lltype.clone());
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(return_var),
    );

    let l_fix = variable_with_lltype("l", ptr_lltype.clone());
    let i_fix_u = variable_with_lltype("index", LowLevelType::Unsigned);
    let len_fix_u = variable_with_lltype("length", LowLevelType::Unsigned);
    let block_fixup = Block::shared(vec![
        Hlvalue::Variable(l_fix.clone()),
        Hlvalue::Variable(i_fix_u.clone()),
        Hlvalue::Variable(len_fix_u.clone()),
    ]);

    let l_disp = variable_with_lltype("l", ptr_lltype);
    let i_disp = variable_with_lltype("index", LowLevelType::Signed);
    let block_dispatch = Block::shared(vec![
        Hlvalue::Variable(l_disp.clone()),
        Hlvalue::Variable(i_disp.clone()),
    ]);

    // start: length = <len read>; index_u = cast_int_to_uint(index);
    //      length_u = cast_int_to_uint(length); oob = uint_ge(index_u, length_u);
    //      branch.  The common 0 <= index < length case falls straight through
    //      with no add (`ll_getitem`, rlist.py).
    let length = emit_list_length_read(&startblock, layout, &l);
    let i_u = variable_with_lltype("index", LowLevelType::Unsigned);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "cast_int_to_uint",
        vec![Hlvalue::Variable(i.clone())],
        Hlvalue::Variable(i_u.clone()),
    ));
    let len_u = variable_with_lltype("length", LowLevelType::Unsigned);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "cast_int_to_uint",
        vec![Hlvalue::Variable(length)],
        Hlvalue::Variable(len_u.clone()),
    ));
    let oob = variable_with_lltype("oob", LowLevelType::Bool);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "uint_ge",
        vec![
            Hlvalue::Variable(i_u.clone()),
            Hlvalue::Variable(len_u.clone()),
        ],
        Hlvalue::Variable(oob.clone()),
    ));
    startblock.borrow_mut().exitswitch = Some(Hlvalue::Variable(oob));
    startblock.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(l.clone()),
                Hlvalue::Variable(i_u),
                Hlvalue::Variable(len_u),
            ],
            Some(block_fixup.clone()),
            Some(bool_const(true)),
        )
        .into_ref(),
        Link::new(
            vec![Hlvalue::Variable(l), Hlvalue::Variable(i)],
            Some(block_dispatch.clone()),
            Some(bool_const(false)),
        )
        .into_ref(),
    ]);

    // block_fixup: index_u = uint_add(index_u, length_u);
    //      if uint_ge(index_u, length_u): raise IndexError;
    //      index = intmask(index_u); -> dispatch.
    let i_fixed_u = variable_with_lltype("index", LowLevelType::Unsigned);
    block_fixup
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "uint_add",
            vec![
                Hlvalue::Variable(i_fix_u),
                Hlvalue::Variable(len_fix_u.clone()),
            ],
            Hlvalue::Variable(i_fixed_u.clone()),
        ));
    let oob2 = variable_with_lltype("oob", LowLevelType::Bool);
    block_fixup
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "uint_ge",
            vec![
                Hlvalue::Variable(i_fixed_u.clone()),
                Hlvalue::Variable(len_fix_u),
            ],
            Hlvalue::Variable(oob2.clone()),
        ));
    let i_fixed = variable_with_lltype("index", LowLevelType::Signed);
    block_fixup
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "cast_uint_to_int",
            vec![Hlvalue::Variable(i_fixed_u)],
            Hlvalue::Variable(i_fixed.clone()),
        ));
    block_fixup.borrow_mut().exitswitch = Some(Hlvalue::Variable(oob2));
    block_fixup.closeblock(vec![
        Link::new(
            exc_args,
            Some(graph.exceptblock.clone()),
            Some(bool_const(true)),
        )
        .into_ref(),
        Link::new(
            vec![Hlvalue::Variable(l_fix), Hlvalue::Variable(i_fixed)],
            Some(block_dispatch.clone()),
            Some(bool_const(false)),
        )
        .into_ref(),
    ]);

    // block_dispatch: c = direct_call(fast, l, index); return c.
    let c = variable_with_lltype("c", item_lltype);
    block_dispatch
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "direct_call",
            vec![
                Hlvalue::Constant(c_fast),
                Hlvalue::Variable(l_disp),
                Hlvalue::Variable(i_disp),
            ],
            Hlvalue::Variable(c.clone()),
        ));
    block_dispatch.closeblock(vec![
        Link::new(
            vec![Hlvalue::Variable(c)],
            Some(graph.returnblock.clone()),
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
        vec!["l".to_string(), "index".to_string()],
        func,
    ))
}

/// Build (or retrieve cached) the list-getitem helper for the
/// `(checkidx, nonneg)` combination (`rlist.py:247-267`), selecting the
/// `dum_nocheck` fast path, the negative-index `ll_getitem`, the nonneg
/// `dum_checkidx` `ll_getitem_nonneg`, or the full checked `ll_getitem`.
fn list_getitem_helper(
    rtyper: &RPythonTyper,
    layout: ListLayout,
    checkidx: bool,
    nonneg: bool,
    foldable: bool,
    ptr_lltype: LowLevelType,
    item_lltype: LowLevelType,
) -> Result<LowLevelFunction, TyperError> {
    // rlist.py `basegetitem` selection by the listdef's `mutated` flag,
    // passed into ALL four (nonneg×checkidx) wrappers: the foldable
    // `ll_getitem_foldable_nonneg` (rlist.py) when not mutated, else
    // `ll_getitem_fast`.  Each foldable wrapper gets a distinct `_foldable`
    // cache name so `lowlevel_helper_function_with_builder` never serves a
    // foldable graph to a mutated list of the same item_lltype.  Only Fixed has
    // a foldable element load; Resized is always mutated (the `mutated | resized`
    // invariant in ListDef construction) so `foldable` is never set for it.
    let base = match (checkidx, nonneg) {
        (false, true) => layout.getitem_fast_name(),
        (false, false) => layout.getitem_neg_name(),
        (true, true) => layout.getitem_nonneg_checked_name(),
        (true, false) => layout.getitem_checked_name(),
    };
    let name = if foldable {
        format!("{base}_foldable")
    } else {
        base.to_string()
    };
    let name_owned = name.clone();
    let ptr_for_builder = ptr_lltype.clone();
    let item_for_builder = item_lltype.clone();
    rtyper.lowlevel_helper_function_with_builder(
        name,
        vec![ptr_lltype, LowLevelType::Signed],
        item_lltype,
        move |rtyper_inner, _args, _result| match (checkidx, nonneg) {
            (false, true) => match layout {
                // rlist.py `ll_getitem_foldable_nonneg` — the Fixed
                // fast load, but foldable (`oopspec = 'list.getitem_foldable'`).
                // The Resized layout is always mutated so `foldable` can only
                // fire on Fixed.
                ListLayout::Fixed if foldable => build_ll_fixed_getitem_fast_foldable_helper_graph(
                    &name_owned,
                    ptr_for_builder.clone(),
                    item_for_builder.clone(),
                ),
                ListLayout::Fixed => build_ll_fixed_getitem_fast_helper_graph(
                    &name_owned,
                    ptr_for_builder.clone(),
                    item_for_builder.clone(),
                ),
                ListLayout::Resized => build_ll_getitem_fast_helper_graph(
                    &name_owned,
                    ptr_for_builder.clone(),
                    item_for_builder.clone(),
                ),
                ListLayout::RustVec => rustvec_does_not_mint_list_getitem_fast(),
            },
            (false, false) => build_ll_list_getitem_neg_helper_graph(
                rtyper_inner,
                layout,
                &name_owned,
                foldable,
                ptr_for_builder.clone(),
                item_for_builder.clone(),
            ),
            (true, true) => build_ll_list_getitem_nonneg_checked_helper_graph(
                rtyper_inner,
                layout,
                &name_owned,
                foldable,
                ptr_for_builder.clone(),
                item_for_builder.clone(),
            ),
            (true, false) => build_ll_list_getitem_checked_helper_graph(
                rtyper_inner,
                layout,
                &name_owned,
                foldable,
                ptr_for_builder.clone(),
                item_for_builder.clone(),
            ),
        },
    )
}

/// Shared `pair(AbstractBaseListRepr, IntegerRepr).rtype_getitem`
/// (`rlist.py`) for both list layouts. The `getitem_idx` op collapses
/// onto `getitem` in the rtyper dispatch, so `hop.has_implicit_exception` is
/// the `dum_checkidx` selector — the same caught-IndexError signal
/// `rtype_setitem` uses (`rlist.py`). Returns the (internal-repr) element
/// value; the caller applies `recast`.
fn list_rtype_getitem(
    hop: &HighLevelOp,
    self_repr: &dyn Repr,
    layout: ListLayout,
    ptr_lltype: &LowLevelType,
    item_lltype: &LowLevelType,
) -> Result<Hlvalue, TyperError> {
    use crate::annotator::model::SomeValue;
    let checkidx = hop.has_implicit_exception("IndexError");
    // rlist.py:255-258 `basegetitem` selection by the listdef's mutated
    // flag: `ll_getitem_fast` (non-foldable) when `listdef.listitem.mutated`,
    // else `ll_getitem_foldable_nonneg` (foldable, `oopspec =
    // 'list.getitem_foldable(l, index)'`, rlist.py:721-724). `mutated` is the
    // gate, NOT the layout — a non-resized FixedSizeListRepr that is still
    // mutated (setitem without resize) is non-foldable; a Resized list carries
    // the `mutated | resized` construction invariant (listdef.py /
    // listdef.rs) so it is always mutated ⟹ never foldable.
    let s0 = hop
        .args_s
        .borrow()
        .first()
        .cloned()
        .ok_or_else(|| TyperError::message("list rtype_getitem: args_s[0] missing"))?;
    let foldable = match &s0 {
        SomeValue::List(lst) => !lst.listdef.listitem_rc().borrow().mutated,
        other => {
            return Err(TyperError::message(format!(
                "list rtype_getitem: args_s[0] must be SomeList, got {other:?}"
            )));
        }
    };
    let s1 = hop
        .args_s
        .borrow()
        .get(1)
        .cloned()
        .ok_or_else(|| TyperError::message("list rtype_getitem: args_s[1] missing"))?;
    let nonneg = match &s1 {
        SomeValue::Integer(i) => i.nonneg,
        other => {
            return Err(TyperError::message(format!(
                "list rtype_getitem: args_s[1] must be SomeInteger, got {other:?}"
            )));
        }
    };
    let args = hop.inputargs(vec![
        ConvertedTo::Repr(self_repr),
        ConvertedTo::LowLevelType(&LowLevelType::Signed),
    ])?;
    if checkidx {
        hop.exception_is_here()?;
    } else {
        hop.exception_cannot_occur()?;
    }
    let helper = list_getitem_helper(
        &hop.rtyper,
        layout,
        checkidx,
        nonneg,
        foldable,
        ptr_lltype.clone(),
        item_lltype.clone(),
    )?;
    hop.gendirectcall(&helper, args)?
        .ok_or_else(|| TyperError::message("list getitem helper unexpectedly returned Void"))
}

/// The `None` (Void) constant a void-returning helper's returnblock link
/// carries (`rlist.py` setitem helpers return nothing).
fn none_void() -> Hlvalue {
    Hlvalue::Constant(Constant::with_concretetype(
        ConstValue::None,
        LowLevelType::Void,
    ))
}

/// Build (or retrieve cached) the layout's `ll_*_setitem_fast` sub-helper and
/// return a funcptr `Constant` to `direct_call` it (the `basesetitem` of
/// `rlist.py:283`).
fn list_setitem_fast_funcptr(
    rtyper: &RPythonTyper,
    layout: ListLayout,
    ptr_lltype: LowLevelType,
    item_lltype: LowLevelType,
) -> Result<Constant, TyperError> {
    let name = layout.setitem_fast_name().to_string();
    let name_owned = name.clone();
    let ptr_for_builder = ptr_lltype.clone();
    let item_for_builder = item_lltype.clone();
    let inner = rtyper.lowlevel_helper_function_with_builder(
        name,
        vec![ptr_lltype, LowLevelType::Signed, item_lltype],
        LowLevelType::Void,
        move |_rtyper, _args, _result| match layout {
            ListLayout::Fixed => build_ll_fixed_setitem_fast_helper_graph(
                &name_owned,
                ptr_for_builder.clone(),
                item_for_builder.clone(),
            ),
            ListLayout::Resized => build_ll_setitem_fast_helper_graph(
                &name_owned,
                ptr_for_builder.clone(),
                item_for_builder.clone(),
            ),
            ListLayout::RustVec => rustvec_does_not_mint_list_setitem_fast(),
        },
    )?;
    sub_helper_funcptr_constant(rtyper, &inner)
}

/// rlist.py `ll_setitem` with `func is dum_nocheck` — negative index,
/// no bound check: `if index < 0: index += l.ll_length(); l.ll_setitem_fast(
/// index, item)`. 3-block CFG forwarding the possibly-fixed index + item to a
/// `direct_call` of the layout's `ll_*_setitem_fast` (Void).
fn build_ll_list_setitem_neg_helper_graph(
    rtyper: &RPythonTyper,
    layout: ListLayout,
    name: &str,
    ptr_lltype: LowLevelType,
    item_lltype: LowLevelType,
) -> Result<PyGraph, TyperError> {
    let c_fast =
        list_setitem_fast_funcptr(rtyper, layout, ptr_lltype.clone(), item_lltype.clone())?;

    let l = variable_with_lltype("l", ptr_lltype.clone());
    let i = variable_with_lltype("index", LowLevelType::Signed);
    let item = variable_with_lltype("item", item_lltype.clone());
    let startblock = Block::shared(vec![
        Hlvalue::Variable(l.clone()),
        Hlvalue::Variable(i.clone()),
        Hlvalue::Variable(item.clone()),
    ]);
    let return_var = variable_with_lltype("result", LowLevelType::Void);
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(return_var),
    );

    let l_fix = variable_with_lltype("l", ptr_lltype.clone());
    let i_fix = variable_with_lltype("index", LowLevelType::Signed);
    let item_fix = variable_with_lltype("item", item_lltype.clone());
    let block_neg_fix = Block::shared(vec![
        Hlvalue::Variable(l_fix.clone()),
        Hlvalue::Variable(i_fix.clone()),
        Hlvalue::Variable(item_fix.clone()),
    ]);

    let l_disp = variable_with_lltype("l", ptr_lltype);
    let i_disp = variable_with_lltype("index", LowLevelType::Signed);
    let item_disp = variable_with_lltype("item", item_lltype);
    let block_dispatch = Block::shared(vec![
        Hlvalue::Variable(l_disp.clone()),
        Hlvalue::Variable(i_disp.clone()),
        Hlvalue::Variable(item_disp.clone()),
    ]);

    // start: is_neg = int_lt(index, 0); branch.
    let is_neg = variable_with_lltype("is_neg", LowLevelType::Bool);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "int_lt",
        vec![Hlvalue::Variable(i.clone()), signed_const(0)],
        Hlvalue::Variable(is_neg.clone()),
    ));
    startblock.borrow_mut().exitswitch = Some(Hlvalue::Variable(is_neg));
    startblock.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(l.clone()),
                Hlvalue::Variable(i.clone()),
                Hlvalue::Variable(item.clone()),
            ],
            Some(block_neg_fix.clone()),
            Some(bool_const(true)),
        )
        .into_ref(),
        Link::new(
            vec![
                Hlvalue::Variable(l),
                Hlvalue::Variable(i),
                Hlvalue::Variable(item),
            ],
            Some(block_dispatch.clone()),
            Some(bool_const(false)),
        )
        .into_ref(),
    ]);

    // block_neg_fix: length = <len read>; i_fixed = int_add(index, length).
    let length = emit_list_length_read(&block_neg_fix, layout, &l_fix);
    let i_fixed = variable_with_lltype("index", LowLevelType::Signed);
    block_neg_fix
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "int_add",
            vec![Hlvalue::Variable(i_fix), Hlvalue::Variable(length)],
            Hlvalue::Variable(i_fixed.clone()),
        ));
    block_neg_fix.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(l_fix),
                Hlvalue::Variable(i_fixed),
                Hlvalue::Variable(item_fix),
            ],
            Some(block_dispatch.clone()),
            None,
        )
        .into_ref(),
    ]);

    // block_dispatch: direct_call(fast, l, index, item); return None.
    let v_void = variable_with_lltype("v", LowLevelType::Void);
    block_dispatch
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "direct_call",
            vec![
                Hlvalue::Constant(c_fast),
                Hlvalue::Variable(l_disp),
                Hlvalue::Variable(i_disp),
                Hlvalue::Variable(item_disp),
            ],
            Hlvalue::Variable(v_void),
        ));
    block_dispatch.closeblock(vec![
        Link::new(vec![none_void()], Some(graph.returnblock.clone()), None).into_ref(),
    ]);

    let func = GraphFunc::new(
        name.to_string(),
        Constant::new(ConstValue::Dict(Default::default())),
    );
    graph.func = Some(func.clone());
    Ok(helper_pygraph_from_graph(
        graph,
        vec!["l".to_string(), "index".to_string(), "item".to_string()],
        func,
    ))
}

/// rlist.py `ll_setitem_nonneg` with `func is dum_checkidx` — nonneg
/// index, bound check: `if index >= l.ll_length(): raise IndexError;
/// l.ll_setitem_fast(index, item)`. 2-block CFG plus graph.exceptblock.
fn build_ll_list_setitem_nonneg_checked_helper_graph(
    rtyper: &RPythonTyper,
    layout: ListLayout,
    name: &str,
    ptr_lltype: LowLevelType,
    item_lltype: LowLevelType,
) -> Result<PyGraph, TyperError> {
    let c_fast =
        list_setitem_fast_funcptr(rtyper, layout, ptr_lltype.clone(), item_lltype.clone())?;
    let exc_args = exception_args("IndexError")?;

    let l = variable_with_lltype("l", ptr_lltype.clone());
    let i = variable_with_lltype("index", LowLevelType::Signed);
    let item = variable_with_lltype("item", item_lltype.clone());
    let startblock = Block::shared(vec![
        Hlvalue::Variable(l.clone()),
        Hlvalue::Variable(i.clone()),
        Hlvalue::Variable(item.clone()),
    ]);
    let return_var = variable_with_lltype("result", LowLevelType::Void);
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(return_var),
    );

    let l_disp = variable_with_lltype("l", ptr_lltype);
    let i_disp = variable_with_lltype("index", LowLevelType::Signed);
    let item_disp = variable_with_lltype("item", item_lltype);
    let block_dispatch = Block::shared(vec![
        Hlvalue::Variable(l_disp.clone()),
        Hlvalue::Variable(i_disp.clone()),
        Hlvalue::Variable(item_disp.clone()),
    ]);

    // start: length = <len read>; oob = int_ge(index, length); branch.
    let length = emit_list_length_read(&startblock, layout, &l);
    let oob = variable_with_lltype("oob", LowLevelType::Bool);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "int_ge",
        vec![Hlvalue::Variable(i.clone()), Hlvalue::Variable(length)],
        Hlvalue::Variable(oob.clone()),
    ));
    startblock.borrow_mut().exitswitch = Some(Hlvalue::Variable(oob));
    startblock.closeblock(vec![
        Link::new(
            exc_args,
            Some(graph.exceptblock.clone()),
            Some(bool_const(true)),
        )
        .into_ref(),
        Link::new(
            vec![
                Hlvalue::Variable(l),
                Hlvalue::Variable(i),
                Hlvalue::Variable(item),
            ],
            Some(block_dispatch.clone()),
            Some(bool_const(false)),
        )
        .into_ref(),
    ]);

    // block_dispatch: direct_call(fast, l, index, item); return None.
    let v_void = variable_with_lltype("v", LowLevelType::Void);
    block_dispatch
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "direct_call",
            vec![
                Hlvalue::Constant(c_fast),
                Hlvalue::Variable(l_disp),
                Hlvalue::Variable(i_disp),
                Hlvalue::Variable(item_disp),
            ],
            Hlvalue::Variable(v_void),
        ));
    block_dispatch.closeblock(vec![
        Link::new(vec![none_void()], Some(graph.returnblock.clone()), None).into_ref(),
    ]);

    let func = GraphFunc::new(
        name.to_string(),
        Constant::new(ConstValue::Dict(Default::default())),
    );
    graph.func = Some(func.clone());
    Ok(helper_pygraph_from_graph(
        graph,
        vec!["l".to_string(), "index".to_string(), "item".to_string()],
        func,
    ))
}

/// rlist.py `ll_setitem` with `func is dum_checkidx` — fold the
/// negative index in (`index += length`) then enforce the `0 <= index <
/// length` window, raising IndexError otherwise (the r_uint window test
/// lowered to the signed-explicit `index >= length or index < 0` form, as in
/// [`build_ll_list_getitem_checked_helper_graph`]): 5-block CFG plus
/// graph.exceptblock.
fn build_ll_list_setitem_checked_helper_graph(
    rtyper: &RPythonTyper,
    layout: ListLayout,
    name: &str,
    ptr_lltype: LowLevelType,
    item_lltype: LowLevelType,
) -> Result<PyGraph, TyperError> {
    let c_fast =
        list_setitem_fast_funcptr(rtyper, layout, ptr_lltype.clone(), item_lltype.clone())?;
    let exc_args = exception_args("IndexError")?;

    let l = variable_with_lltype("l", ptr_lltype.clone());
    let i = variable_with_lltype("index", LowLevelType::Signed);
    let item = variable_with_lltype("item", item_lltype.clone());
    let startblock = Block::shared(vec![
        Hlvalue::Variable(l.clone()),
        Hlvalue::Variable(i.clone()),
        Hlvalue::Variable(item.clone()),
    ]);
    let return_var = variable_with_lltype("result", LowLevelType::Void);
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(return_var),
    );

    let l_fix = variable_with_lltype("l", ptr_lltype.clone());
    let i_fix_u = variable_with_lltype("index", LowLevelType::Unsigned);
    let len_fix_u = variable_with_lltype("length", LowLevelType::Unsigned);
    let item_fix = variable_with_lltype("item", item_lltype.clone());
    let block_fixup = Block::shared(vec![
        Hlvalue::Variable(l_fix.clone()),
        Hlvalue::Variable(i_fix_u.clone()),
        Hlvalue::Variable(len_fix_u.clone()),
        Hlvalue::Variable(item_fix.clone()),
    ]);

    let l_disp = variable_with_lltype("l", ptr_lltype);
    let i_disp = variable_with_lltype("index", LowLevelType::Signed);
    let item_disp = variable_with_lltype("item", item_lltype);
    let block_dispatch = Block::shared(vec![
        Hlvalue::Variable(l_disp.clone()),
        Hlvalue::Variable(i_disp.clone()),
        Hlvalue::Variable(item_disp.clone()),
    ]);

    // start: length = <len read>; index_u = cast_int_to_uint(index);
    //      length_u = cast_int_to_uint(length); oob = uint_ge(index_u, length_u);
    //      branch.  The common 0 <= index < length case falls straight through
    //      with no add (`ll_setitem`, rlist.py).
    let length = emit_list_length_read(&startblock, layout, &l);
    let i_u = variable_with_lltype("index", LowLevelType::Unsigned);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "cast_int_to_uint",
        vec![Hlvalue::Variable(i.clone())],
        Hlvalue::Variable(i_u.clone()),
    ));
    let len_u = variable_with_lltype("length", LowLevelType::Unsigned);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "cast_int_to_uint",
        vec![Hlvalue::Variable(length)],
        Hlvalue::Variable(len_u.clone()),
    ));
    let oob = variable_with_lltype("oob", LowLevelType::Bool);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "uint_ge",
        vec![
            Hlvalue::Variable(i_u.clone()),
            Hlvalue::Variable(len_u.clone()),
        ],
        Hlvalue::Variable(oob.clone()),
    ));
    startblock.borrow_mut().exitswitch = Some(Hlvalue::Variable(oob));
    startblock.closeblock(vec![
        Link::new(
            vec![
                Hlvalue::Variable(l.clone()),
                Hlvalue::Variable(i_u),
                Hlvalue::Variable(len_u),
                Hlvalue::Variable(item.clone()),
            ],
            Some(block_fixup.clone()),
            Some(bool_const(true)),
        )
        .into_ref(),
        Link::new(
            vec![
                Hlvalue::Variable(l),
                Hlvalue::Variable(i),
                Hlvalue::Variable(item),
            ],
            Some(block_dispatch.clone()),
            Some(bool_const(false)),
        )
        .into_ref(),
    ]);

    // block_fixup: index_u = uint_add(index_u, length_u);
    //      if uint_ge(index_u, length_u): raise IndexError;
    //      index = intmask(index_u); -> dispatch.
    let i_fixed_u = variable_with_lltype("index", LowLevelType::Unsigned);
    block_fixup
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "uint_add",
            vec![
                Hlvalue::Variable(i_fix_u),
                Hlvalue::Variable(len_fix_u.clone()),
            ],
            Hlvalue::Variable(i_fixed_u.clone()),
        ));
    let oob2 = variable_with_lltype("oob", LowLevelType::Bool);
    block_fixup
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "uint_ge",
            vec![
                Hlvalue::Variable(i_fixed_u.clone()),
                Hlvalue::Variable(len_fix_u),
            ],
            Hlvalue::Variable(oob2.clone()),
        ));
    let i_fixed = variable_with_lltype("index", LowLevelType::Signed);
    block_fixup
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "cast_uint_to_int",
            vec![Hlvalue::Variable(i_fixed_u)],
            Hlvalue::Variable(i_fixed.clone()),
        ));
    block_fixup.borrow_mut().exitswitch = Some(Hlvalue::Variable(oob2));
    block_fixup.closeblock(vec![
        Link::new(
            exc_args,
            Some(graph.exceptblock.clone()),
            Some(bool_const(true)),
        )
        .into_ref(),
        Link::new(
            vec![
                Hlvalue::Variable(l_fix),
                Hlvalue::Variable(i_fixed),
                Hlvalue::Variable(item_fix),
            ],
            Some(block_dispatch.clone()),
            Some(bool_const(false)),
        )
        .into_ref(),
    ]);

    // block_dispatch: direct_call(fast, l, index, item); return None.
    let v_void = variable_with_lltype("v", LowLevelType::Void);
    block_dispatch
        .borrow_mut()
        .operations
        .push(SpaceOperation::new(
            "direct_call",
            vec![
                Hlvalue::Constant(c_fast),
                Hlvalue::Variable(l_disp),
                Hlvalue::Variable(i_disp),
                Hlvalue::Variable(item_disp),
            ],
            Hlvalue::Variable(v_void),
        ));
    block_dispatch.closeblock(vec![
        Link::new(vec![none_void()], Some(graph.returnblock.clone()), None).into_ref(),
    ]);

    let func = GraphFunc::new(
        name.to_string(),
        Constant::new(ConstValue::Dict(Default::default())),
    );
    graph.func = Some(func.clone());
    Ok(helper_pygraph_from_graph(
        graph,
        vec!["l".to_string(), "index".to_string(), "item".to_string()],
        func,
    ))
}

/// Build (or retrieve cached) the list-setitem helper for the
/// `(checkidx, nonneg)` combination (`rlist.py:272-284`).
fn list_setitem_helper(
    rtyper: &RPythonTyper,
    layout: ListLayout,
    checkidx: bool,
    nonneg: bool,
    ptr_lltype: LowLevelType,
    item_lltype: LowLevelType,
) -> Result<LowLevelFunction, TyperError> {
    let name = match (checkidx, nonneg) {
        (false, true) => layout.setitem_fast_name(),
        (false, false) => layout.setitem_neg_name(),
        (true, true) => layout.setitem_nonneg_checked_name(),
        (true, false) => layout.setitem_checked_name(),
    }
    .to_string();
    let name_owned = name.clone();
    let ptr_for_builder = ptr_lltype.clone();
    let item_for_builder = item_lltype.clone();
    rtyper.lowlevel_helper_function_with_builder(
        name,
        vec![ptr_lltype, LowLevelType::Signed, item_lltype],
        LowLevelType::Void,
        move |rtyper_inner, _args, _result| match (checkidx, nonneg) {
            (false, true) => match layout {
                ListLayout::Fixed => build_ll_fixed_setitem_fast_helper_graph(
                    &name_owned,
                    ptr_for_builder.clone(),
                    item_for_builder.clone(),
                ),
                ListLayout::Resized => build_ll_setitem_fast_helper_graph(
                    &name_owned,
                    ptr_for_builder.clone(),
                    item_for_builder.clone(),
                ),
                ListLayout::RustVec => rustvec_does_not_mint_list_setitem_fast(),
            },
            (false, false) => build_ll_list_setitem_neg_helper_graph(
                rtyper_inner,
                layout,
                &name_owned,
                ptr_for_builder.clone(),
                item_for_builder.clone(),
            ),
            (true, true) => build_ll_list_setitem_nonneg_checked_helper_graph(
                rtyper_inner,
                layout,
                &name_owned,
                ptr_for_builder.clone(),
                item_for_builder.clone(),
            ),
            (true, false) => build_ll_list_setitem_checked_helper_graph(
                rtyper_inner,
                layout,
                &name_owned,
                ptr_for_builder.clone(),
                item_for_builder.clone(),
            ),
        },
    )
}

/// Shared `pair(AbstractBaseListRepr, IntegerRepr).rtype_setitem`
/// (`rlist.py:272-284`) for both list layouts. `hop.has_implicit_exception`
/// is the `dum_checkidx` selector; the item is the third inputarg, converted
/// to the internal `item_repr` (so `rtype_setitem` does not `recast`).
fn list_rtype_setitem(
    hop: &HighLevelOp,
    self_repr: &dyn Repr,
    layout: ListLayout,
    ptr_lltype: &LowLevelType,
    item_lltype: &LowLevelType,
    item_repr: &dyn Repr,
) -> RTypeResult {
    use crate::annotator::model::SomeValue;
    let checkidx = hop.has_implicit_exception("IndexError");
    let s1 = hop
        .args_s
        .borrow()
        .get(1)
        .cloned()
        .ok_or_else(|| TyperError::message("list rtype_setitem: args_s[1] missing"))?;
    let nonneg = match &s1 {
        SomeValue::Integer(i) => i.nonneg,
        other => {
            return Err(TyperError::message(format!(
                "list rtype_setitem: args_s[1] must be SomeInteger, got {other:?}"
            )));
        }
    };
    let args = hop.inputargs(vec![
        ConvertedTo::Repr(self_repr),
        ConvertedTo::LowLevelType(&LowLevelType::Signed),
        ConvertedTo::Repr(item_repr),
    ])?;
    hop.exception_is_here()?;
    let helper = list_setitem_helper(
        &hop.rtyper,
        layout,
        checkidx,
        nonneg,
        ptr_lltype.clone(),
        item_lltype.clone(),
    )?;
    hop.gendirectcall(&helper, args)
}

/// RPython `BaseListRepr.make_iterator_repr(self, *variant)`
/// (`lltypesystem/rlist.py`):
///
/// ```python
/// def make_iterator_repr(self, *variant):
///     if not variant:
///         return ListIteratorRepr(self)
///     elif variant == ("reversed",):
///         return ReversedListIteratorRepr(self)
///     else:
///         raise TyperError("unsupported %r iterator over a list" % (variant,))
/// ```
#[expect(
    clippy::arc_with_non_send_sync,
    reason = "Arc preserves shared runtime descriptor/JitCode identity while non-Send translator payload remains confined to the single-threaded build phase"
)]
fn list_make_iterator_repr(
    list_lltype: LowLevelType,
    item_repr: Arc<dyn Repr>,
    external_item_repr: Arc<dyn Repr>,
    list_is_fixed: bool,
    foldable: bool,
    variant: &[String],
) -> Result<Arc<dyn Repr>, TyperError> {
    match variant {
        [] => Ok(Arc::new(ListIteratorRepr::new(
            list_lltype,
            item_repr,
            external_item_repr,
            list_is_fixed,
            foldable,
        )?)),
        [name] if name == "reversed" => Ok(Arc::new(ReversedListIteratorRepr::new(
            list_lltype,
            item_repr,
            external_item_repr,
            list_is_fixed,
        )?)),
        _ => Err(TyperError::message(format!(
            "unsupported {variant:?} iterator over a list"
        ))),
    }
}

/// RPython `class ListIteratorRepr(AbstractListIteratorRepr)`
/// (`lltypesystem/rlist.py`):
///
/// ```python
/// class ListIteratorRepr(AbstractListIteratorRepr):
///     def __init__(self, r_list):
///         self.r_list = r_list
///         self.lowleveltype = Ptr(GcStruct('listiter',
///             ('list', r_list.lowleveltype),
///             ('index', Signed)))
///         self.ll_listiter = ll_listiter
///         self.ll_listnext = ll_listnext
///         self.ll_getnextindex = ll_getnextindex
/// ```
///
/// The Rust port stores the list's `lowleveltype` + `item_repr` + resized
/// flag rather than the full `r_list` repr: `make_iterator_repr` is a
/// `&self` method on the list repr and cannot reproduce the `Arc<dyn
/// Repr>` the upstream `r_list` field holds, so the iterator carries
/// exactly the data its `ll_listiter` / `ll_listnext` helpers consume —
/// the iter struct shape, the element repr, and the `getarraysize`-vs-
/// `length`-field length distinction.
#[derive(Debug)]
pub struct ListIteratorRepr {
    state: ReprState,
    /// `Ptr(GcStruct('listiter', ('list', LIST), ('index', Signed)))`.
    lltype: LowLevelType,
    /// `r_list.lowleveltype` — the `list` field type and the receiver
    /// `ll_listnext` reads through.
    list_lltype: LowLevelType,
    /// `r_list.item_repr` — the element repr `ll_listnext` returns.
    item_repr: Arc<dyn Repr>,
    /// `r_list.external_item_repr` (`lltypesystem/rlist.py`
    /// `self.external_item_repr = r_list.external_item_repr`) — the surface
    /// element repr `rtype_next` recasts the `ll_listnext` result back to
    /// (identity for primitive items; see [`list_recast`]).
    external_item_repr: Arc<dyn Repr>,
    /// The `ll_length` read-out SHAPE only: `true` for `FixedSizeListRepr`
    /// (length via `getarraysize` on the bare `Ptr(GcArray)`), `false` for
    /// the resized `ListRepr` (length via `getfield(l, "length")` on the
    /// header struct). Distinct from [`Self::foldable`]: the length read-out is
    /// the same `getarraysize`/`length` op whether or not the element load
    /// folds.
    list_is_fixed: bool,
    /// `not r_list.listitem.mutated` (`lltypesystem/rlist.py`): selects
    /// `ll_listnext_foldable` over `ll_listnext`, so an unmutated
    /// `FixedSizeListRepr`'s element load lowers to the PURE `getarrayitem_pure`
    /// the optimizer can fold / CSE across iterations. Only meaningful together
    /// with `list_is_fixed` — a `FixedSizeListRepr` can still be `mutated`
    /// (in-place setitem without resize) and a resized `ListRepr` is always
    /// `mutated`, so `rtype_next` gates the foldable read on
    /// `list_is_fixed && foldable`.
    foldable: bool,
    /// Header field `ll_listnext` reads for length (`"length"` on
    /// `ListRepr`, `"len"` on a `RustVec` header).
    length_field: &'static str,
    /// Header field `ll_listnext` reads for the item array (`"items"` on
    /// `ListRepr`, `"ptr"` on a `RustVec` header).
    items_field: &'static str,
}

impl ListIteratorRepr {
    pub fn new(
        list_lltype: LowLevelType,
        item_repr: Arc<dyn Repr>,
        external_item_repr: Arc<dyn Repr>,
        list_is_fixed: bool,
        foldable: bool,
    ) -> Result<Self, TyperError> {
        Self::new_with_header_fields(
            list_lltype,
            item_repr,
            external_item_repr,
            list_is_fixed,
            foldable,
            "length",
            "items",
        )
    }

    /// Same iterator layout as [`Self::new`], reading a raw header whose
    /// length/items fields are not the list struct's `"length"` / `"items"`.
    /// `RustVecRepr.make_iterator_repr` uses this for `{ptr, len, cap}`.
    pub fn new_with_header_fields(
        list_lltype: LowLevelType,
        item_repr: Arc<dyn Repr>,
        external_item_repr: Arc<dyn Repr>,
        list_is_fixed: bool,
        foldable: bool,
        length_field: &'static str,
        items_field: &'static str,
    ) -> Result<Self, TyperError> {
        // upstream `Ptr(GcStruct('listiter', ('list', r_list.lowleveltype),
        // ('index', Signed)))`.
        let listiter_struct = Struct::gc(
            "listiter",
            vec![
                ("list".to_string(), list_lltype.clone()),
                ("index".to_string(), LowLevelType::Signed),
            ],
        );
        let lltype = LowLevelType::Ptr(Box::new(Ptr {
            TO: PtrTarget::Struct(listiter_struct),
        }));
        Ok(ListIteratorRepr {
            state: ReprState::new(),
            lltype,
            list_lltype,
            item_repr,
            external_item_repr,
            list_is_fixed,
            foldable,
            length_field,
            items_field,
        })
    }
}

impl ListIteratorRepr {
    /// `self.r_list.external_item_repr` — the item repr `rtype_next`
    /// hands back, read by `EnumerateIteratorRepr.rtype_next` (`rrange.py`)
    /// as `r_item_src`.
    pub(crate) fn external_item_repr(&self) -> &Arc<dyn Repr> {
        &self.external_item_repr
    }

    /// `hop.gendirectcall(self.ll_getnextindex, v_iter)` — the call
    /// `EnumerateIteratorRepr.rtype_next` (`rrange.py`) makes through
    /// `self.ll_getnextindex = r_baseiter.ll_getnextindex`.
    pub(crate) fn gen_ll_getnextindex(
        &self,
        hop: &HighLevelOp,
        v_iter: Hlvalue,
    ) -> Result<Hlvalue, TyperError> {
        let iter_lltype = self.lltype.clone();
        let iter_for_builder = iter_lltype.clone();
        let helper = hop.rtyper.lowlevel_helper_function_with_builder(
            "ll_getnextindex".to_string(),
            vec![iter_lltype],
            LowLevelType::Signed,
            move |_rtyper, _args, _result| {
                build_ll_getnextindex_helper_graph("ll_getnextindex", iter_for_builder.clone())
            },
        )?;
        hop.gendirectcall(&helper, vec![v_iter])?
            .ok_or_else(|| TyperError::message("ll_getnextindex returned Void"))
    }
}

/// Synthesise `ll_getnextindex` (`lltypesystem/rlist.py`):
///
/// ```python
/// def ll_getnextindex(iter):
///     return iter.index
/// ```
pub(crate) fn build_ll_getnextindex_helper_graph(
    name: &str,
    iter_lltype: LowLevelType,
) -> Result<PyGraph, TyperError> {
    let arg = variable_with_lltype("iter", iter_lltype);
    let startblock = Block::shared(vec![Hlvalue::Variable(arg.clone())]);
    let return_var = variable_with_lltype("result", LowLevelType::Signed);
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(return_var),
    );

    let v_index = variable_with_lltype("index", LowLevelType::Signed);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "getfield",
        vec![Hlvalue::Variable(arg), void_field_const("index")],
        Hlvalue::Variable(v_index.clone()),
    ));
    startblock.closeblock(vec![
        Link::new(
            vec![Hlvalue::Variable(v_index)],
            Some(graph.returnblock.clone()),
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
        vec!["iter".to_string()],
        func,
    ))
}

impl Repr for ListIteratorRepr {
    fn lowleveltype(&self) -> &LowLevelType {
        &self.lltype
    }

    fn state(&self) -> &ReprState {
        &self.state
    }

    fn class_name(&self) -> &'static str {
        "ListIteratorRepr"
    }

    fn repr_class_id(&self) -> super::pairtype::ReprClassId {
        super::pairtype::ReprClassId::ListIteratorRepr
    }

    /// RPython `IteratorRepr.rtype_iter(self, hop)` (rmodel.py) —
    /// `iter(iter(x)) <==> iter(x)`: the iterator is its own iterator, so
    /// the op is the identity on the receiver.
    fn rtype_iter(&self, hop: &HighLevelOp) -> RTypeResult {
        let vlist = hop.inputargs(vec![ConvertedTo::Repr(self)])?;
        Ok(Some(vlist[0].clone()))
    }

    /// RPython `AbstractListIteratorRepr.newiter(self, hop)`
    /// (`rlist.py:439-442`):
    ///
    /// ```python
    /// def newiter(self, hop):
    ///     v_lst, = hop.inputargs(self.r_list)
    ///     citerptr = hop.inputconst(Void, self.lowleveltype)
    ///     return hop.gendirectcall(self.ll_listiter, citerptr, v_lst)
    /// ```
    ///
    /// The Void `citerptr` type-tag is baked into the `ll_listiter`
    /// helper's `malloc` op (the helper is minted per-`ListIteratorRepr`),
    /// matching how `TupleRepr.newtuple` bakes the struct lltype into its
    /// malloc rather than threading a Void runtime arg.
    fn newiter(&self, hop: &HighLevelOp) -> RTypeResult {
        // upstream `v_lst, = hop.inputargs(self.r_list)`. The iter()
        // operand's repr (the list repr) is `hop.args_r[0]`; using it as
        // the conversion target keeps the `convertvar` identity
        // short-circuit. (A non-primitive `Ptr` list lltype has no
        // primitive repr, so `ConvertedTo::LowLevelType` cannot convert
        // it — the list repr the operand already carries is required.)
        let r_list = {
            let args_r = hop.args_r.borrow();
            args_r
                .first()
                .and_then(|o| o.clone())
                .ok_or_else(|| TyperError::message("ListIteratorRepr.newiter: arg0 repr missing"))?
        };
        let vlist = hop.inputargs(vec![ConvertedTo::Repr(r_list.as_ref())])?;
        hop.exception_cannot_occur()?;
        let list_lltype = self.list_lltype.clone();
        let listiter_lltype = self.lltype.clone();
        let list_for_builder = list_lltype.clone();
        let iter_for_builder = listiter_lltype.clone();
        let helper = hop.rtyper.lowlevel_helper_function_with_builder(
            "ll_listiter".to_string(),
            vec![list_lltype],
            listiter_lltype,
            move |_rtyper, _args, _result| {
                build_ll_listiter_helper_graph(
                    "ll_listiter",
                    list_for_builder.clone(),
                    iter_for_builder.clone(),
                )
            },
        )?;
        hop.gendirectcall(&helper, vlist)
    }

    /// RPython `AbstractListIteratorRepr.rtype_next(self, hop)`
    /// (`rlist.py:444-449`):
    ///
    /// ```python
    /// def rtype_next(self, hop):
    ///     v_iter, = hop.inputargs(self)
    ///     hop.has_implicit_exception(StopIteration)
    ///     hop.exception_is_here()
    ///     v_res = hop.gendirectcall(self.ll_listnext, v_iter)
    ///     return self.r_list.recast(hop.llops, v_res)
    /// ```
    ///
    /// `ll_listnext` (the `index >= ll_length()` bounds-check that raises
    /// `StopIteration`) lowers to [`build_ll_listnext_helper_graph`]. For an
    /// unmutated `FixedSizeListRepr` (`self.foldable && self.list_is_fixed`) the
    /// helper is `ll_listnext_foldable` (`lltypesystem/rlist.py,
    /// 484-491`), whose element read is the PURE `getarrayitem_pure`
    /// (`ll_getitem_foldable_nonneg`, the `list.getitem_foldable` oopspec) the
    /// optimizer can fold / CSE across iterations; every other list keeps the
    /// plain `getarrayitem`. The two helpers carry distinct names so the
    /// per-signature helper cache never serves a folded body for a mutated list
    /// of the same element type.
    /// The upstream result `recast` (`rlist.py` `self.r_list.recast`,
    /// `rlist.py`) converts the `ll_listnext` result back to
    /// `external_item_repr` via [`list_recast`] — identity for primitive
    /// items (no op emitted), pairtype dispatch for a GC-instance element
    /// list.
    fn rtype_next(&self, hop: &HighLevelOp) -> RTypeResult {
        let v_iter = hop.inputargs(vec![ConvertedTo::Repr(self)])?;
        hop.has_implicit_exception("StopIteration");
        hop.exception_is_here()?;
        let item_lltype = self.item_repr.lowleveltype().clone();
        let iter_lltype = self.lltype.clone();
        let list_lltype = self.list_lltype.clone();
        let list_is_fixed = self.list_is_fixed;
        // lltypesystem/rlist.py — an unmutated FixedSizeListRepr reads
        // each element through the PURE `getarrayitem_pure`
        // (`ll_getitem_foldable_nonneg`); every other list takes the plain
        // getarrayitem. A resized list is always mutated, so `list_is_fixed`
        // also gates it.
        let foldable = self.foldable && list_is_fixed;
        let helper_name = if foldable {
            "ll_listnext_foldable"
        } else {
            "ll_listnext"
        };
        let iter_for_builder = iter_lltype.clone();
        let list_for_builder = list_lltype.clone();
        let item_for_builder = item_lltype.clone();
        let length_field = self.length_field;
        let items_field = self.items_field;
        let helper = hop.rtyper.lowlevel_helper_function_with_builder(
            helper_name.to_string(),
            vec![iter_lltype],
            item_lltype,
            move |_rtyper, _args, _result| {
                build_ll_listnext_helper_graph(
                    helper_name,
                    iter_for_builder.clone(),
                    list_for_builder.clone(),
                    item_for_builder.clone(),
                    list_is_fixed,
                    foldable,
                    length_field,
                    items_field,
                )
            },
        )?;
        let v_res = hop
            .gendirectcall(&helper, v_iter)?
            .ok_or_else(|| TyperError::message("list rtype_next: ll_listnext returned Void"))?;
        Ok(Some(list_recast(
            hop,
            &self.item_repr,
            &self.external_item_repr,
            v_res,
        )?))
    }
}

/// RPython `class ReversedListIteratorRepr(AbstractListIteratorRepr)`
/// (`lltypesystem/rlist.py`):
///
/// ```python
/// class ReversedListIteratorRepr(AbstractListIteratorRepr):
///     def __init__(self, r_list):
///         self.r_list = r_list
///         self.lowleveltype = Ptr(GcStruct('revlistiter',
///             ('list', r_list.lowleveltype),
///             ('index', Signed),
///         ))
///         self.ll_listnext = ll_revlistnext
///         self.ll_listiter = ll_revlistiter
/// ```
#[derive(Debug)]
pub struct ReversedListIteratorRepr {
    state: ReprState,
    /// `Ptr(GcStruct('revlistiter', ('list', LIST), ('index', Signed)))`.
    lltype: LowLevelType,
    /// `r_list.lowleveltype` — the `list` field type.
    list_lltype: LowLevelType,
    item_repr: Arc<dyn Repr>,
    external_item_repr: Arc<dyn Repr>,
    list_is_fixed: bool,
    length_field: &'static str,
    items_field: &'static str,
}

impl ReversedListIteratorRepr {
    pub fn new(
        list_lltype: LowLevelType,
        item_repr: Arc<dyn Repr>,
        external_item_repr: Arc<dyn Repr>,
        list_is_fixed: bool,
    ) -> Result<Self, TyperError> {
        // upstream `Ptr(GcStruct('revlistiter', ('list', r_list.lowleveltype),
        // ('index', Signed)))`.
        let revlistiter_struct = Struct::gc(
            "revlistiter",
            vec![
                ("list".to_string(), list_lltype.clone()),
                ("index".to_string(), LowLevelType::Signed),
            ],
        );
        let lltype = LowLevelType::Ptr(Box::new(Ptr {
            TO: PtrTarget::Struct(revlistiter_struct),
        }));
        Ok(ReversedListIteratorRepr {
            state: ReprState::new(),
            lltype,
            list_lltype,
            item_repr,
            external_item_repr,
            list_is_fixed,
            length_field: "length",
            items_field: "items",
        })
    }
}

impl Repr for ReversedListIteratorRepr {
    fn lowleveltype(&self) -> &LowLevelType {
        &self.lltype
    }

    fn state(&self) -> &ReprState {
        &self.state
    }

    fn class_name(&self) -> &'static str {
        "ReversedListIteratorRepr"
    }

    fn repr_class_id(&self) -> super::pairtype::ReprClassId {
        super::pairtype::ReprClassId::ReversedListIteratorRepr
    }

    /// RPython `IteratorRepr.rtype_iter(self, hop)` (rmodel.py) —
    /// `iter(iter(x)) <==> iter(x)`.
    fn rtype_iter(&self, hop: &HighLevelOp) -> RTypeResult {
        let vlist = hop.inputargs(vec![ConvertedTo::Repr(self)])?;
        Ok(Some(vlist[0].clone()))
    }

    /// RPython `AbstractListIteratorRepr.newiter(self, hop)` (`rlist.py`)
    /// with `self.ll_listiter = ll_revlistiter`.
    fn newiter(&self, hop: &HighLevelOp) -> RTypeResult {
        let r_list = {
            let args_r = hop.args_r.borrow();
            args_r.first().and_then(|o| o.clone()).ok_or_else(|| {
                TyperError::message("ReversedListIteratorRepr.newiter: arg0 repr missing")
            })?
        };
        let vlist = hop.inputargs(vec![ConvertedTo::Repr(r_list.as_ref())])?;
        hop.exception_cannot_occur()?;
        let list_lltype = self.list_lltype.clone();
        let listiter_lltype = self.lltype.clone();
        let list_for_builder = list_lltype.clone();
        let iter_for_builder = listiter_lltype.clone();
        let list_is_fixed = self.list_is_fixed;
        let length_field = self.length_field;
        let helper = hop.rtyper.lowlevel_helper_function_with_builder(
            "ll_revlistiter".to_string(),
            vec![list_lltype],
            listiter_lltype,
            move |_rtyper, _args, _result| {
                build_ll_revlistiter_helper_graph(
                    "ll_revlistiter",
                    list_for_builder.clone(),
                    iter_for_builder.clone(),
                    list_is_fixed,
                    length_field,
                )
            },
        )?;
        hop.gendirectcall(&helper, vlist)
    }

    /// RPython `AbstractListIteratorRepr.rtype_next(self, hop)` (`rlist.py`)
    /// with `self.ll_listnext = ll_revlistnext`.
    fn rtype_next(&self, hop: &HighLevelOp) -> RTypeResult {
        let v_iter = hop.inputargs(vec![ConvertedTo::Repr(self)])?;
        hop.has_implicit_exception("StopIteration");
        hop.exception_is_here()?;
        let item_lltype = self.item_repr.lowleveltype().clone();
        let iter_lltype = self.lltype.clone();
        let list_lltype = self.list_lltype.clone();
        let list_is_fixed = self.list_is_fixed;
        let iter_for_builder = iter_lltype.clone();
        let list_for_builder = list_lltype.clone();
        let item_for_builder = item_lltype.clone();
        let items_field = self.items_field;
        let helper = hop.rtyper.lowlevel_helper_function_with_builder(
            "ll_revlistnext".to_string(),
            vec![iter_lltype],
            item_lltype,
            move |_rtyper, _args, _result| {
                build_ll_revlistnext_helper_graph(
                    "ll_revlistnext",
                    iter_for_builder.clone(),
                    list_for_builder.clone(),
                    item_for_builder.clone(),
                    list_is_fixed,
                    items_field,
                )
            },
        )?;
        let v_res = hop.gendirectcall(&helper, v_iter)?.ok_or_else(|| {
            TyperError::message("reversed list rtype_next: ll_revlistnext returned Void")
        })?;
        Ok(Some(list_recast(
            hop,
            &self.item_repr,
            &self.external_item_repr,
            v_res,
        )?))
    }
}

/// Synthesise `ll_listiter` (`lltypesystem/rlist.py`):
///
/// ```python
/// def ll_listiter(ITERPTR, lst):
///     iter = malloc(ITERPTR.TO)
///     iter.list = lst
///     iter.index = 0
///     return iter
/// ```
///
/// Single-block graph: `malloc(listiter struct)` → `setfield(iter,
/// "list", lst)` → `setfield(iter, "index", 0)` → return iter. The
/// `ITERPTR` type-tag is baked into the `malloc` op's Void operand (the
/// helper is minted with the iter lltype known), so the runtime signature
/// is `ll_listiter(lst)`.
pub(crate) fn build_ll_listiter_helper_graph(
    name: &str,
    list_lltype: LowLevelType,
    listiter_lltype: LowLevelType,
) -> Result<PyGraph, TyperError> {
    let lst_arg = variable_with_lltype("lst", list_lltype);
    let startblock = Block::shared(vec![Hlvalue::Variable(lst_arg.clone())]);
    let return_var = variable_with_lltype("result", listiter_lltype.clone());
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(return_var),
    );

    // upstream `malloc(ITERPTR.TO)` — the Void `c1` carries the inner
    // listiter Struct lltype, `cflags` the gc flavor, exactly as
    // `TupleRepr.newtuple` encodes its malloc.
    let LowLevelType::Ptr(ptr) = &listiter_lltype else {
        return Err(TyperError::message(
            "build_ll_listiter_helper_graph: listiter lltype is not Ptr",
        ));
    };
    let inner_struct = match &ptr.TO {
        PtrTarget::Struct(body) => body.clone(),
        other => {
            return Err(TyperError::message(format!(
                "build_ll_listiter_helper_graph: Ptr target must be Struct, got {other:?}"
            )));
        }
    };
    let c1 = Constant::with_concretetype(
        ConstValue::LowLevelType(Box::new(LowLevelType::Struct(Box::new(inner_struct)))),
        LowLevelType::Void,
    );
    let cflags = gc_flavor_const()?;
    let v_iter = variable_with_lltype("iter", listiter_lltype.clone());
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "malloc",
        vec![Hlvalue::Constant(c1), cflags],
        Hlvalue::Variable(v_iter.clone()),
    ));
    // iter.list = lst
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "setfield",
        vec![
            Hlvalue::Variable(v_iter.clone()),
            void_field_const("list"),
            Hlvalue::Variable(lst_arg),
        ],
        Hlvalue::Variable(variable_with_lltype("v0", LowLevelType::Void)),
    ));
    // iter.index = 0
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "setfield",
        vec![
            Hlvalue::Variable(v_iter.clone()),
            void_field_const("index"),
            Hlvalue::Constant(Constant::with_concretetype(
                ConstValue::Int(0),
                LowLevelType::Signed,
            )),
        ],
        Hlvalue::Variable(variable_with_lltype("v1", LowLevelType::Void)),
    ));
    startblock.closeblock(vec![
        Link::new(
            vec![Hlvalue::Variable(v_iter)],
            Some(graph.returnblock.clone()),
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
        vec!["lst".to_string()],
        func,
    ))
}

/// Synthesise `ll_listnext` (`lltypesystem/rlist.py`):
///
/// ```python
/// def ll_listnext(iter):
///     l = iter.list
///     index = iter.index
///     if index >= l.ll_length():
///         raise StopIteration
///     iter.index = index + 1
///     return l.ll_getitem_fast(index)
/// ```
///
/// Two-block CFG mirroring [`lowlevel_range_check_helper_graph`]'s
/// raise-to-`exceptblock` shape:
/// - **startblock**: `l = getfield(iter, "list")`,
///   `index = getfield(iter, "index")`, `len = ll_length(l)`
///   (`getarraysize(l)` for the fixed array receiver, `getfield(l,
///   "length")` for the resized header struct), `cond = int_lt(index,
///   len)`. `exitswitch = cond`: the `false` (out-of-bounds) exit links to
///   `graph.exceptblock` with `exception_args("StopIteration")`, the `true`
///   exit carries `(iter, l, index)` to the continue block.
/// - **continue**: `iter.index = int_add(index, 1)`, then
///   `res = ll_getitem_fast(l, index)` (`getarrayitem(l, index)` for the
///   fixed array; `getfield(l, "items")` then `getarrayitem(items, index)`
///   for the resized struct), return `res`.
pub(crate) fn build_ll_listnext_helper_graph(
    name: &str,
    iter_lltype: LowLevelType,
    list_lltype: LowLevelType,
    item_lltype: LowLevelType,
    list_is_fixed: bool,
    foldable: bool,
    length_field: &str,
    items_field: &str,
) -> Result<PyGraph, TyperError> {
    // The resized list keeps its element array in `items_field`; the
    // fixed list IS the bare `Ptr(GcArray)`.
    let items_lltype = if list_is_fixed {
        None
    } else {
        let extracted = match &list_lltype {
            LowLevelType::Ptr(p) => match &p.TO {
                PtrTarget::Struct(s) => s._flds.get(items_field).cloned(),
                _ => None,
            },
            _ => None,
        };
        Some(extracted.ok_or_else(|| {
            TyperError::message(format!(
                "build_ll_listnext_helper_graph: resized list lltype missing {items_field} field"
            ))
        })?)
    };

    let iter_arg = variable_with_lltype("iter", iter_lltype.clone());
    let startblock = Block::shared(vec![Hlvalue::Variable(iter_arg.clone())]);
    let return_var = variable_with_lltype("result", item_lltype.clone());
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(return_var),
    );

    // upstream `raise StopIteration` — the [etype, evalue] pair the
    // exceptblock link carries.
    let exc_args = exception_args("StopIteration")?;

    // startblock: l = iter.list; index = iter.index; len = ll_length(l);
    //             cond = index < len.
    let v_l = variable_with_lltype("l", list_lltype.clone());
    let v_index = variable_with_lltype("index", LowLevelType::Signed);
    let v_len = variable_with_lltype("len", LowLevelType::Signed);
    let v_cond = variable_with_lltype("cond", LowLevelType::Bool);
    {
        let mut b = startblock.borrow_mut();
        b.operations.push(SpaceOperation::new(
            "getfield",
            vec![
                Hlvalue::Variable(iter_arg.clone()),
                void_field_const("list"),
            ],
            Hlvalue::Variable(v_l.clone()),
        ));
        b.operations.push(SpaceOperation::new(
            "getfield",
            vec![
                Hlvalue::Variable(iter_arg.clone()),
                void_field_const("index"),
            ],
            Hlvalue::Variable(v_index.clone()),
        ));
        if list_is_fixed {
            b.operations.push(SpaceOperation::new(
                "getarraysize",
                vec![Hlvalue::Variable(v_l.clone())],
                Hlvalue::Variable(v_len.clone()),
            ));
        } else {
            b.operations.push(SpaceOperation::new(
                "getfield",
                vec![
                    Hlvalue::Variable(v_l.clone()),
                    void_field_const(length_field),
                ],
                Hlvalue::Variable(v_len.clone()),
            ));
        }
        b.operations.push(SpaceOperation::new(
            "int_lt",
            vec![
                Hlvalue::Variable(v_index.clone()),
                Hlvalue::Variable(v_len.clone()),
            ],
            Hlvalue::Variable(v_cond.clone()),
        ));
        b.exitswitch = Some(Hlvalue::Variable(v_cond.clone()));
    }

    // continue block receives (iter, l, index).
    let c_iter = variable_with_lltype("iter", iter_lltype);
    let c_l = variable_with_lltype("l", list_lltype);
    let c_index = variable_with_lltype("index", LowLevelType::Signed);
    let cont = Block::shared(vec![
        Hlvalue::Variable(c_iter.clone()),
        Hlvalue::Variable(c_l.clone()),
        Hlvalue::Variable(c_index.clone()),
    ]);

    startblock.closeblock(vec![
        // index < len -> continue (carry iter, l, index).
        Link::new(
            vec![
                Hlvalue::Variable(iter_arg),
                Hlvalue::Variable(v_l),
                Hlvalue::Variable(v_index),
            ],
            Some(cont.clone()),
            Some(constant_with_lltype(
                ConstValue::Bool(true),
                LowLevelType::Bool,
            )),
        )
        .into_ref(),
        // index >= len -> raise StopIteration.
        Link::new(
            exc_args,
            Some(graph.exceptblock.clone()),
            Some(constant_with_lltype(
                ConstValue::Bool(false),
                LowLevelType::Bool,
            )),
        )
        .into_ref(),
    ]);

    // continue: iter.index = index + 1; res = ll_getitem_fast(l, index).
    let v_newindex = variable_with_lltype("newindex", LowLevelType::Signed);
    let v_res = variable_with_lltype("res", item_lltype.clone());
    {
        let mut b = cont.borrow_mut();
        b.operations.push(SpaceOperation::new(
            "int_add",
            vec![
                Hlvalue::Variable(c_index.clone()),
                constant_with_lltype(ConstValue::Int(1), LowLevelType::Signed),
            ],
            Hlvalue::Variable(v_newindex.clone()),
        ));
        b.operations.push(SpaceOperation::new(
            "setfield",
            vec![
                Hlvalue::Variable(c_iter),
                void_field_const("index"),
                Hlvalue::Variable(v_newindex),
            ],
            Hlvalue::Variable(variable_with_lltype("v", LowLevelType::Void)),
        ));
        if let Some(items_lltype) = items_lltype {
            let v_items = variable_with_lltype("items", items_lltype);
            b.operations.push(SpaceOperation::new(
                "getfield",
                vec![
                    Hlvalue::Variable(c_l.clone()),
                    void_field_const(items_field),
                ],
                Hlvalue::Variable(v_items.clone()),
            ));
            b.operations.push(SpaceOperation::new(
                "getarrayitem",
                vec![Hlvalue::Variable(v_items), Hlvalue::Variable(c_index)],
                Hlvalue::Variable(v_res.clone()),
            ));
        } else {
            // `ll_listnext_foldable` (rlist.py) reads the element via
            // `ll_getitem_foldable_nonneg` = the PURE `getarrayitem_pure`; the
            // plain `ll_listnext` uses the non-pure `getarrayitem`. Only the
            // fixed list folds (a resized list is always mutated).
            let read_op = if foldable {
                "getarrayitem_pure"
            } else {
                "getarrayitem"
            };
            b.operations.push(SpaceOperation::new(
                read_op,
                vec![Hlvalue::Variable(c_l), Hlvalue::Variable(c_index)],
                Hlvalue::Variable(v_res.clone()),
            ));
        }
    }
    cont.closeblock(vec![
        Link::new(
            vec![Hlvalue::Variable(v_res)],
            Some(graph.returnblock.clone()),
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
        vec!["iter".to_string()],
        func,
    ))
}

/// Synthesise `ll_revlistiter` (`lltypesystem/rlist.py`):
///
/// ```python
/// def ll_revlistiter(ITERPTR, lst):
///     iter = malloc(ITERPTR.TO)
///     iter.list = lst
///     iter.index = lst.ll_length() - 1
///     return iter
/// ```
pub(crate) fn build_ll_revlistiter_helper_graph(
    name: &str,
    list_lltype: LowLevelType,
    listiter_lltype: LowLevelType,
    list_is_fixed: bool,
    length_field: &str,
) -> Result<PyGraph, TyperError> {
    let lst_arg = variable_with_lltype("lst", list_lltype);
    let startblock = Block::shared(vec![Hlvalue::Variable(lst_arg.clone())]);
    let return_var = variable_with_lltype("result", listiter_lltype.clone());
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(return_var),
    );

    let LowLevelType::Ptr(ptr) = &listiter_lltype else {
        return Err(TyperError::message(
            "build_ll_revlistiter_helper_graph: revlistiter lltype is not Ptr",
        ));
    };
    let inner_struct = match &ptr.TO {
        PtrTarget::Struct(body) => body.clone(),
        other => {
            return Err(TyperError::message(format!(
                "build_ll_revlistiter_helper_graph: Ptr target must be Struct, got {other:?}"
            )));
        }
    };
    let c1 = Constant::with_concretetype(
        ConstValue::LowLevelType(Box::new(LowLevelType::Struct(Box::new(inner_struct)))),
        LowLevelType::Void,
    );
    let cflags = gc_flavor_const()?;
    let v_iter = variable_with_lltype("iter", listiter_lltype.clone());
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "malloc",
        vec![Hlvalue::Constant(c1), cflags],
        Hlvalue::Variable(v_iter.clone()),
    ));
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "setfield",
        vec![
            Hlvalue::Variable(v_iter.clone()),
            void_field_const("list"),
            Hlvalue::Variable(lst_arg.clone()),
        ],
        Hlvalue::Variable(variable_with_lltype("v0", LowLevelType::Void)),
    ));
    let v_len = variable_with_lltype("len", LowLevelType::Signed);
    if list_is_fixed {
        startblock.borrow_mut().operations.push(SpaceOperation::new(
            "getarraysize",
            vec![Hlvalue::Variable(lst_arg)],
            Hlvalue::Variable(v_len.clone()),
        ));
    } else {
        startblock.borrow_mut().operations.push(SpaceOperation::new(
            "getfield",
            vec![Hlvalue::Variable(lst_arg), void_field_const(length_field)],
            Hlvalue::Variable(v_len.clone()),
        ));
    }
    let v_index = variable_with_lltype("index", LowLevelType::Signed);
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "int_sub",
        vec![
            Hlvalue::Variable(v_len),
            constant_with_lltype(ConstValue::Int(1), LowLevelType::Signed),
        ],
        Hlvalue::Variable(v_index.clone()),
    ));
    startblock.borrow_mut().operations.push(SpaceOperation::new(
        "setfield",
        vec![
            Hlvalue::Variable(v_iter.clone()),
            void_field_const("index"),
            Hlvalue::Variable(v_index),
        ],
        Hlvalue::Variable(variable_with_lltype("v1", LowLevelType::Void)),
    ));
    startblock.closeblock(vec![
        Link::new(
            vec![Hlvalue::Variable(v_iter)],
            Some(graph.returnblock.clone()),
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
        vec!["lst".to_string()],
        func,
    ))
}

/// Synthesise `ll_revlistnext` (`lltypesystem/rlist.py`):
///
/// ```python
/// def ll_revlistnext(iter):
///     l = iter.list
///     index = iter.index
///     if index < 0:
///         raise StopIteration
///     iter.index -= 1
///     return l.ll_getitem_fast(index)
/// ```
pub(crate) fn build_ll_revlistnext_helper_graph(
    name: &str,
    iter_lltype: LowLevelType,
    list_lltype: LowLevelType,
    item_lltype: LowLevelType,
    list_is_fixed: bool,
    items_field: &str,
) -> Result<PyGraph, TyperError> {
    let items_lltype = if list_is_fixed {
        None
    } else {
        let extracted = match &list_lltype {
            LowLevelType::Ptr(p) => match &p.TO {
                PtrTarget::Struct(s) => s._flds.get(items_field).cloned(),
                _ => None,
            },
            _ => None,
        };
        Some(extracted.ok_or_else(|| {
            TyperError::message(format!(
                "build_ll_revlistnext_helper_graph: resized list lltype missing {items_field} field"
            ))
        })?)
    };

    let iter_arg = variable_with_lltype("iter", iter_lltype.clone());
    let startblock = Block::shared(vec![Hlvalue::Variable(iter_arg.clone())]);
    let return_var = variable_with_lltype("result", item_lltype.clone());
    let mut graph = FunctionGraph::with_return_var(
        name.to_string(),
        startblock.clone(),
        Hlvalue::Variable(return_var),
    );

    let exc_args = exception_args("StopIteration")?;

    let v_l = variable_with_lltype("l", list_lltype.clone());
    let v_index = variable_with_lltype("index", LowLevelType::Signed);
    let v_cond = variable_with_lltype("cond", LowLevelType::Bool);
    {
        let mut b = startblock.borrow_mut();
        b.operations.push(SpaceOperation::new(
            "getfield",
            vec![
                Hlvalue::Variable(iter_arg.clone()),
                void_field_const("list"),
            ],
            Hlvalue::Variable(v_l.clone()),
        ));
        b.operations.push(SpaceOperation::new(
            "getfield",
            vec![
                Hlvalue::Variable(iter_arg.clone()),
                void_field_const("index"),
            ],
            Hlvalue::Variable(v_index.clone()),
        ));
        b.operations.push(SpaceOperation::new(
            "int_lt",
            vec![
                Hlvalue::Variable(v_index.clone()),
                constant_with_lltype(ConstValue::Int(0), LowLevelType::Signed),
            ],
            Hlvalue::Variable(v_cond.clone()),
        ));
        b.exitswitch = Some(Hlvalue::Variable(v_cond.clone()));
    }

    let c_iter = variable_with_lltype("iter", iter_lltype);
    let c_l = variable_with_lltype("l", list_lltype);
    let c_index = variable_with_lltype("index", LowLevelType::Signed);
    let cont = Block::shared(vec![
        Hlvalue::Variable(c_iter.clone()),
        Hlvalue::Variable(c_l.clone()),
        Hlvalue::Variable(c_index.clone()),
    ]);

    startblock.closeblock(vec![
        // index < 0 -> raise StopIteration.
        Link::new(
            exc_args,
            Some(graph.exceptblock.clone()),
            Some(constant_with_lltype(
                ConstValue::Bool(true),
                LowLevelType::Bool,
            )),
        )
        .into_ref(),
        // index >= 0 -> continue (carry iter, l, index).
        Link::new(
            vec![
                Hlvalue::Variable(iter_arg),
                Hlvalue::Variable(v_l),
                Hlvalue::Variable(v_index),
            ],
            Some(cont.clone()),
            Some(constant_with_lltype(
                ConstValue::Bool(false),
                LowLevelType::Bool,
            )),
        )
        .into_ref(),
    ]);

    let v_newindex = variable_with_lltype("newindex", LowLevelType::Signed);
    let v_res = variable_with_lltype("res", item_lltype.clone());
    {
        let mut b = cont.borrow_mut();
        b.operations.push(SpaceOperation::new(
            "int_sub",
            vec![
                Hlvalue::Variable(c_index.clone()),
                constant_with_lltype(ConstValue::Int(1), LowLevelType::Signed),
            ],
            Hlvalue::Variable(v_newindex.clone()),
        ));
        b.operations.push(SpaceOperation::new(
            "setfield",
            vec![
                Hlvalue::Variable(c_iter),
                void_field_const("index"),
                Hlvalue::Variable(v_newindex),
            ],
            Hlvalue::Variable(variable_with_lltype("v", LowLevelType::Void)),
        ));
        if let Some(items_lltype) = items_lltype {
            let v_items = variable_with_lltype("items", items_lltype);
            b.operations.push(SpaceOperation::new(
                "getfield",
                vec![
                    Hlvalue::Variable(c_l.clone()),
                    void_field_const(items_field),
                ],
                Hlvalue::Variable(v_items.clone()),
            ));
            b.operations.push(SpaceOperation::new(
                "getarrayitem",
                vec![Hlvalue::Variable(v_items), Hlvalue::Variable(c_index)],
                Hlvalue::Variable(v_res.clone()),
            ));
        } else {
            b.operations.push(SpaceOperation::new(
                "getarrayitem",
                vec![Hlvalue::Variable(c_l), Hlvalue::Variable(c_index)],
                Hlvalue::Variable(v_res.clone()),
            ));
        }
    }
    cont.closeblock(vec![
        Link::new(
            vec![Hlvalue::Variable(v_res)],
            Some(graph.returnblock.clone()),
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
        vec!["iter".to_string()],
        func,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::annotator::annrpython::RPythonAnnotator;
    use crate::annotator::listdef::ListDef;
    use crate::annotator::model::{SomeInteger, SomeList, SomeValue};
    use crate::flowspace::model::{Variable, c_last_exception, checkgraph};
    use crate::translator::rtyper::pairtype::ReprClassId;
    use crate::translator::rtyper::rint::{IntegerRepr, signed_repr, unsigned_repr};
    use crate::translator::rtyper::rmodel::{inputconst, rtyper_makerepr};
    use crate::translator::rtyper::rrustvec::vec_item_kind_of;
    use crate::translator::rtyper::rtyper::{HighLevelOp, LowLevelFunction, LowLevelOpList};

    fn fresh_rtyper() -> Rc<RPythonTyper> {
        let ann = RPythonAnnotator::new(None, None, None, false);
        Rc::new(RPythonTyper::new(&ann))
    }

    /// `initialize_exceptiondata` sets the typer's self-weak, required by
    /// `rtyper_makerepr`'s `SomeList` arm (`self_rc()`).
    fn fresh_rtyper_live() -> Rc<RPythonTyper> {
        let rtyper = fresh_rtyper();
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        rtyper
    }

    #[test]
    fn list_repr_lltype_is_ptr_gcstruct_length_items() {
        // `LIST = GcStruct("list", ("length", Signed), ("items",
        // Ptr(GcArray(ITEM))))`, lowleveltype `Ptr(LIST)`.
        let rtyper = fresh_rtyper();
        let r_int: Arc<dyn Repr> = Arc::new(IntegerRepr::new(LowLevelType::Signed, Some("int_")));
        let repr = ListRepr::new(&rtyper, r_int).expect("ListRepr::new");
        assert_eq!(repr.class_name(), "ListRepr");

        let LowLevelType::Ptr(ptr) = repr.lowleveltype() else {
            panic!("ListRepr lltype must be a Ptr");
        };
        let PtrTarget::Struct(body) = &ptr.TO else {
            panic!("ListRepr Ptr target must be a Struct");
        };
        assert_eq!(body._name, "list");
        assert_eq!(body._flds.get("length"), Some(&LowLevelType::Signed));
        let items = body._flds.get("items").expect("items field");
        let LowLevelType::Ptr(items_ptr) = items else {
            panic!("items field must be a Ptr");
        };
        assert!(
            matches!(items_ptr.TO, PtrTarget::Array(_)),
            "items must point to a GcArray"
        );
    }

    #[test]
    fn list_repr_convert_const_none_is_null_ptr() {
        // `AbstractBaseListRepr.convert_const`: `if listobj is None:
        // return self.null_const()` (`rlist.py`); `null_const` is
        // `nullptr(self.LIST)` (`lltypesystem/rlist.py`).
        let rtyper = fresh_rtyper();
        let r_int: Arc<dyn Repr> = Arc::new(IntegerRepr::new(LowLevelType::Signed, Some("int_")));
        let repr = ListRepr::new(&rtyper, r_int.clone()).expect("ListRepr::new");
        let c = inputconst(&repr, &ConstValue::None).expect("None is a null list");
        assert!(matches!(c.value, ConstValue::LLPtr(_)));
        assert_eq!(c.concretetype.as_ref(), Some(repr.lowleveltype()));
        assert!(repr.lowleveltype().contains_value(&c.value));
        assert!(
            repr.convert_const(&ConstValue::Int(0)).is_err(),
            "non-list constants are rejected"
        );
        let fixed = FixedSizeListRepr::new(&rtyper, r_int).expect("FixedSizeListRepr::new");
        let c_fixed = inputconst(&fixed, &ConstValue::None).expect("None is a null fixed list");
        assert!(matches!(c_fixed.value, ConstValue::LLPtr(_)));
        assert!(fixed.lowleveltype().contains_value(&c_fixed.value));
    }

    #[test]
    fn fixed_size_list_convert_const_prebuilds_items() {
        // `AbstractBaseListRepr.convert_const` + `FixedSizeListRepr.prepare_const`.
        let rtyper = fresh_rtyper();
        let r_int: Arc<dyn Repr> = Arc::new(IntegerRepr::new(LowLevelType::Signed, Some("int_")));
        let repr = FixedSizeListRepr::new(&rtyper, r_int).expect("FixedSizeListRepr::new");
        let value = ConstValue::List(Arc::new(vec![
            ConstValue::Int(1),
            ConstValue::Int(2),
            ConstValue::Int(3),
        ]));
        let c = repr
            .convert_const(&value)
            .expect("prebuilt fixed list convert_const");
        assert_eq!(c.concretetype.as_ref(), Some(repr.lowleveltype()));
        assert!(repr.lowleveltype().contains_value(&c.value));
        let ConstValue::LLPtr(p) = &c.value else {
            panic!("expected LLPtr, got {:?}", c.value);
        };
        assert!(p.nonzero(), "prebuilt list must be non-null");
        assert_eq!(p.len().expect("array length"), 3);
        assert_eq!(p.getitem(0).expect("item 0"), LowLevelValue::Signed(1));
        assert_eq!(p.getitem(1).expect("item 1"), LowLevelValue::Signed(2));
        assert_eq!(p.getitem(2).expect("item 2"), LowLevelValue::Signed(3));
    }

    #[test]
    fn fixed_size_list_convert_const_is_identity_cached() {
        // `AbstractBaseListRepr.convert_const` caches on `Constant(listobj)`
        // identity (`BaseListRepr.list_cache`).
        let rtyper = fresh_rtyper();
        let r_int: Arc<dyn Repr> = Arc::new(IntegerRepr::new(LowLevelType::Signed, Some("int_")));
        let repr = FixedSizeListRepr::new(&rtyper, r_int).expect("FixedSizeListRepr::new");
        let items = Arc::new(vec![ConstValue::Int(1), ConstValue::Int(2)]);
        let value = ConstValue::List(items);
        let a = repr.convert_const(&value).expect("first convert_const");
        let b = repr
            .convert_const(&value.clone())
            .expect("cloned ConstValue convert_const");
        let (ConstValue::LLPtr(pa), ConstValue::LLPtr(pb)) = (&a.value, &b.value) else {
            panic!("expected LLPtr from both identity-cached calls");
        };
        assert_eq!(pa._hashable_identity(), pb._hashable_identity());
        let other = ConstValue::List(Arc::new(vec![ConstValue::Int(1), ConstValue::Int(2)]));
        let c = repr
            .convert_const(&other)
            .expect("equal-but-distinct list convert_const");
        let ConstValue::LLPtr(pc) = &c.value else {
            panic!("expected LLPtr from distinct list, got {:?}", c.value);
        };
        assert_ne!(pa._hashable_identity(), pc._hashable_identity());
    }

    #[test]
    fn resized_list_convert_const_sets_length_and_items() {
        // `ListRepr.prepare_const`: header `length` plus `items[i]`.
        let rtyper = fresh_rtyper();
        let r_int: Arc<dyn Repr> = Arc::new(IntegerRepr::new(LowLevelType::Signed, Some("int_")));
        let repr = ListRepr::new(&rtyper, r_int).expect("ListRepr::new");
        let value = ConstValue::List(Arc::new(vec![
            ConstValue::Int(1),
            ConstValue::Int(2),
            ConstValue::Int(3),
        ]));
        let c = repr
            .convert_const(&value)
            .expect("prebuilt resized list convert_const");
        assert_eq!(c.concretetype.as_ref(), Some(repr.lowleveltype()));
        let ConstValue::LLPtr(p) = &c.value else {
            panic!("expected LLPtr, got {:?}", c.value);
        };
        assert!(p.nonzero(), "prebuilt resized list must be non-null");
        assert_eq!(
            p.getattr("length").expect("length field"),
            LowLevelValue::Signed(3)
        );
        let items_val = p.getattr("items").expect("items field");
        let LowLevelValue::Ptr(items_ptr) = items_val else {
            panic!("items must be a pointer, got {items_val:?}");
        };
        assert_eq!(items_ptr.len().expect("items array length"), 3);
        assert_eq!(
            items_ptr.getitem(0).expect("item 0"),
            LowLevelValue::Signed(1)
        );
        assert_eq!(
            items_ptr.getitem(1).expect("item 1"),
            LowLevelValue::Signed(2)
        );
        assert_eq!(
            items_ptr.getitem(2).expect("item 2"),
            LowLevelValue::Signed(3)
        );
    }

    #[test]
    fn ll_newlist_hint_uses_hint_for_storage_but_zero_for_length() {
        let rtyper = fresh_rtyper();
        let r_int: Arc<dyn Repr> = Arc::new(IntegerRepr::new(LowLevelType::Signed, Some("int_")));
        let repr = ListRepr::new(&rtyper, r_int).expect("ListRepr::new");
        let graph = build_ll_newlist_hint_helper_graph(
            "ll_newlist_hint",
            repr.lltype.clone(),
            LowLevelType::Signed,
        )
        .expect("build ll_newlist_hint");
        let block = graph.graph.borrow().startblock.clone();
        let block = block.borrow();
        assert!(
            block
                .operations
                .iter()
                .any(|op| op.opname == "debug_assert"),
            "ll_newlist_hint must retain upstream's nonnegative assertion"
        );
        let malloc_items = block
            .operations
            .iter()
            .find(|op| op.opname == "malloc_varsize")
            .expect("hint helper allocates the backing array");
        assert!(
            matches!(&malloc_items.args[2], Hlvalue::Variable(v) if v.name().starts_with("length")),
            "backing allocation must use the size hint: {:?}",
            malloc_items.args
        );
        let set_length = block
            .operations
            .iter()
            .find(|op| {
                op.opname == "setfield"
                    && matches!(&op.args[1], Hlvalue::Constant(c) if matches!(&c.value, ConstValue::ByteStr(name) if name == b"length"))
            })
            .expect("hint helper initializes the logical length");
        assert!(
            matches!(&set_length.args[2], Hlvalue::Constant(c) if c.value == ConstValue::Int(0)),
            "logical length must start at zero: {:?}",
            set_length.args
        );
    }

    #[test]
    fn translate_operation_newlist_hint_accepts_rust_usize_and_calls_helper() {
        use crate::flowspace::model::SpaceOperation;
        use std::cell::RefCell as StdRef;

        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let r_item: Arc<dyn Repr> = Arc::new(IntegerRepr::new(LowLevelType::Signed, Some("int_")));
        let r_list: Arc<dyn Repr> =
            Arc::new(ListRepr::new(&rtyper, r_item).expect("ListRepr::new"));
        let r_hint: Arc<dyn Repr> = unsigned_repr();
        let hint = Variable::new();
        hint.set_concretetype(Some(LowLevelType::Unsigned));
        let hint_h = Hlvalue::Variable(hint);
        let result = Variable::new();
        let spaceop = SpaceOperation::new(
            "newlist_hint",
            vec![hint_h.clone()],
            Hlvalue::Variable(result),
        );
        let llops = Rc::new(StdRef::new(LowLevelOpList::new(rtyper.clone(), None)));
        let hop = HighLevelOp::new(rtyper.clone(), spaceop, Vec::new(), llops);
        hop.args_v.borrow_mut().push(hint_h);
        hop.args_s
            .borrow_mut()
            .push(SomeValue::Integer(SomeInteger::new(true, true)));
        hop.args_r.borrow_mut().push(Some(r_hint));
        *hop.r_result.borrow_mut() = Some(r_list);

        rtyper
            .translate_operation(&hop)
            .expect("newlist_hint dispatch")
            .expect("newlist_hint result");
        let ops = hop.llops.borrow();
        assert!(
            ops.ops.iter().any(|op| op.opname == "cast_uint_to_int"),
            "Rust usize hint must enter upstream's Signed specialization"
        );
        assert!(
            ops.ops.iter().any(|op| op.opname == "direct_call"),
            "newlist_hint must call ll_newlist_hint"
        );
        assert!(ops._called_exception_is_here_or_cannot_occur);
    }

    fn some_ccharp() -> SomeValue {
        use crate::translator::rtyper::lltypesystem::lltype::SomePtr;
        let LowLevelType::Ptr(ccharp) = (*CCHARP).clone() else {
            panic!("CCHARP is a pointer");
        };
        SomeValue::Ptr(SomePtr::new(*ccharp))
    }

    #[test]
    fn consider_extend_with_charp_some_list_ccharp_integer_is_no_result() {
        use crate::flowspace::operation::{HLOperation, OpKind};

        let ann = RPythonAnnotator::new(None, None, None, false);
        let mut v_list = Variable::named("l");
        let mut v_cp = Variable::named("cp");
        let mut v_count = Variable::named("n");
        // `ListItem.dont_change_any_more` is True when bookkeeper is None
        // (`listdef.py` ListItem.__init__), so resize needs the annotator's
        // bookkeeper (`binaryop.rs` consider_list_integer_getitem).
        let listdef = ListDef::new(
            Some(Rc::clone(&ann.bookkeeper)),
            SomeValue::Impossible,
            false,
            false,
        );
        assert!(!listdef.listitem_rc().borrow().resized);
        ann.setbinding(&mut v_list, SomeValue::List(SomeList::new(listdef.clone())));
        ann.setbinding(&mut v_cp, some_ccharp());
        ann.setbinding(&mut v_count, SomeValue::Integer(SomeInteger::default()));
        let hl = HLOperation::new(
            OpKind::ExtendWithCharp,
            vec![
                Hlvalue::Variable(v_list),
                Hlvalue::Variable(v_cp),
                Hlvalue::Variable(v_count),
            ],
        );
        let r = hl.consider(&ann).expect("consider");
        assert!(
            r.is_none(),
            "no-result consider (`annrpython.py consider_op` None → s_ImpossibleValue), got {r:?}"
        );
        assert!(
            listdef.listitem_rc().borrow().resized,
            "extend_with_charp marks the list resized"
        );
        match &listdef.listitem_rc().borrow().s_value {
            SomeValue::Integer(si) => assert!(
                si.unsigned,
                "extend_with_charp generalizes the item with s_uint"
            ),
            other => panic!("extend_with_charp item should be s_uint, got {other:?}"),
        }
    }

    #[test]
    fn consider_extend_with_charp_some_none_count_is_error() {
        use crate::flowspace::operation::{HLOperation, OpKind};

        let ann = RPythonAnnotator::new(None, None, None, false);
        let mut v_list = Variable::named("l");
        let mut v_cp = Variable::named("cp");
        let mut v_count = Variable::named("n");
        let listdef = ListDef::new(
            Some(Rc::clone(&ann.bookkeeper)),
            SomeValue::Impossible,
            false,
            false,
        );
        ann.setbinding(&mut v_list, SomeValue::List(SomeList::new(listdef)));
        ann.setbinding(&mut v_cp, some_ccharp());
        ann.setbinding(&mut v_count, crate::annotator::model::s_none());
        let hl = HLOperation::new(
            OpKind::ExtendWithCharp,
            vec![
                Hlvalue::Variable(v_list),
                Hlvalue::Variable(v_cp),
                Hlvalue::Variable(v_count),
            ],
        );
        hl.consider(&ann)
            .expect_err("(SomeList, SomePtr, SomeNone) is an annotator error");
    }

    #[test]
    fn translate_operation_extend_with_charp_mints_helper_with_resize_ge_and_setitem_fast() {
        use crate::flowspace::model::SpaceOperation;
        use std::cell::RefCell as StdRef;

        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let r_item: Arc<dyn Repr> = Arc::new(IntegerRepr::new(LowLevelType::Signed, Some("int_")));
        let r_list: Arc<dyn Repr> =
            Arc::new(ListRepr::new(&rtyper, r_item).expect("ListRepr::new"));
        let lst = Variable::new();
        lst.set_concretetype(Some(r_list.lowleveltype().clone()));
        let cp = Variable::new();
        cp.set_concretetype(Some((*CCHARP).clone()));
        let count = Variable::new();
        count.set_concretetype(Some(LowLevelType::Signed));
        let lst_h = Hlvalue::Variable(lst);
        let cp_h = Hlvalue::Variable(cp);
        let count_h = Hlvalue::Variable(count);
        let result = Variable::new();
        result.set_concretetype(Some(LowLevelType::Void));
        let spaceop = SpaceOperation::new(
            "extend_with_charp",
            vec![lst_h.clone(), cp_h.clone(), count_h.clone()],
            Hlvalue::Variable(result),
        );
        let llops = Rc::new(StdRef::new(LowLevelOpList::new(rtyper.clone(), None)));
        let hop = HighLevelOp::new(rtyper.clone(), spaceop, Vec::new(), llops);
        hop.args_v.borrow_mut().extend([lst_h, cp_h, count_h]);
        hop.args_s.borrow_mut().extend([
            SomeValue::List(SomeList::new(ListDef::new(
                None,
                SomeValue::Integer(SomeInteger::new(false, false)),
                true,
                true,
            ))),
            some_ccharp(),
            SomeValue::Integer(SomeInteger::new(false, false)),
        ]);
        let LowLevelType::Ptr(ccharp) = (*CCHARP).clone() else {
            panic!("CCHARP is a pointer");
        };
        let r_cp: Arc<dyn Repr> = Arc::new(PtrRepr::new(*ccharp));
        let r_count: Arc<dyn Repr> = Arc::new(IntegerRepr::new(LowLevelType::Signed, Some("int_")));
        hop.args_r
            .borrow_mut()
            .extend([Some(r_list), Some(r_cp), Some(r_count)]);

        rtyper
            .translate_operation(&hop)
            .expect("extend_with_charp dispatch");
        let ops = hop.llops.borrow();
        assert!(
            ops.ops.iter().any(|op| op.opname == "direct_call"),
            "extend_with_charp must gendirectcall ll_extend_with_charp"
        );
        assert!(ops._called_exception_is_here_or_cannot_occur);
        drop(ops);

        let graphs = ann.translator.graphs.borrow().clone();
        let helper = graphs
            .iter()
            .find(|g| g.borrow().name == "ll_extend_with_charp")
            .expect("rtyped helper graph ll_extend_with_charp");
        let inner = helper.borrow();
        let (_, all_ops) = walk_ops(&inner.startblock);
        assert!(
            all_ops.iter().any(|op| op == "int_add_ovf"),
            "helper ovfcheck(len1 + count), got {all_ops:?}"
        );
        let calls = direct_call_callees(&inner);
        assert!(
            calls.iter().any(|(_, name)| name == "_ll_list_resize_ge"),
            "helper direct_call _ll_list_resize_ge, got {calls:?}"
        );
        assert!(
            calls.iter().any(|(_, name)| name == "ll_setitem_fast"),
            "helper direct_call ll_setitem_fast, got {calls:?}"
        );
        let mut saw_char_load = false;
        let mut saw_cast_char = false;
        let mut seen = std::collections::HashSet::new();
        let mut stack = vec![inner.startblock.clone()];
        while let Some(b) = stack.pop() {
            if !seen.insert(Rc::as_ptr(&b) as usize) {
                continue;
            }
            let bb = b.borrow();
            for op in &bb.operations {
                if op.opname == "raw_load" {
                    let Hlvalue::Variable(v) = &op.result else {
                        panic!("raw_load result is a Variable");
                    };
                    assert_eq!(
                        v.concretetype(),
                        Some(LowLevelType::Char),
                        "CCHARP getstritem loads one Char, got {:?}",
                        v.concretetype()
                    );
                    saw_char_load = true;
                }
                if op.opname == "cast_char_to_int" {
                    saw_cast_char = true;
                }
            }
            for link in &bb.exits {
                if let Some(t) = link.borrow().target.clone() {
                    stack.push(t);
                }
            }
        }
        assert!(saw_char_load, "helper raw_load is a Char byte");
        assert!(
            saw_cast_char,
            "Char byte is cast_char_to_int toward the dest item"
        );
    }

    /// `translate_operation("newlist")` routes to [`rtype_newlist`], which
    /// lowers an N-element list display to `ll_newlist(N)` followed by one
    /// `ll_setitem_fast` per element (RPython `rtype_newlist` / `newlist`,
    /// `rlist.py`). The dispatch is reached only here in two-phase rtyping;
    /// the `vec!` front-end emitter that produces `OpKind::NewList` is the
    /// other producer.
    #[test]
    fn translate_operation_newlist_emits_ll_newlist_and_setitems() {
        use crate::annotator::model::SomeValue;
        use crate::flowspace::model::SpaceOperation;
        use std::cell::RefCell as StdRef;

        // Minting the `ll_newlist` / `ll_setitem_fast` helpers derefs the
        // typer's annotator weak ref, so `ann` must outlive the call.
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let r_int: Arc<dyn Repr> = Arc::new(IntegerRepr::new(LowLevelType::Signed, Some("int_")));
        let r_list: Arc<dyn Repr> =
            Arc::new(ListRepr::new(&rtyper, r_int.clone()).expect("ListRepr::new"));

        let v_a = Variable::new();
        v_a.set_concretetype(Some(LowLevelType::Signed));
        let v_b = Variable::new();
        v_b.set_concretetype(Some(LowLevelType::Signed));
        let v_a_h = Hlvalue::Variable(v_a);
        let v_b_h = Hlvalue::Variable(v_b);
        let result_var = Variable::new();
        let spaceop = SpaceOperation::new(
            "newlist".to_string(),
            vec![v_a_h.clone(), v_b_h.clone()],
            Hlvalue::Variable(result_var),
        );
        let llops = Rc::new(StdRef::new(LowLevelOpList::new(rtyper.clone(), None)));
        let hop = HighLevelOp::new(rtyper.clone(), spaceop, Vec::new(), llops);
        // Per-element args, each typed at the list's item repr (Signed).
        hop.args_v.borrow_mut().push(v_a_h);
        hop.args_s.borrow_mut().push(SomeValue::Impossible);
        hop.args_r.borrow_mut().push(Some(r_int.clone()));
        hop.args_v.borrow_mut().push(v_b_h);
        hop.args_s.borrow_mut().push(SomeValue::Impossible);
        hop.args_r.borrow_mut().push(Some(r_int.clone()));
        *hop.r_result.borrow_mut() = Some(r_list.clone());

        let out = rtyper
            .translate_operation(&hop)
            .expect("translate_operation newlist must dispatch to rtype_newlist")
            .expect("newlist returns the fresh list Variable");
        let Hlvalue::Variable(_) = out else {
            panic!("newlist must return a Variable (the ll_newlist result)");
        };
        let ops = hop.llops.borrow();
        let direct_calls = ops
            .ops
            .iter()
            .filter(|op| op.opname == "direct_call")
            .count();
        // `ll_newlist(len)` + one `ll_setitem_fast` per element (2) = 3.
        assert_eq!(
            direct_calls,
            3,
            "expected ll_newlist + 2×ll_setitem_fast direct_calls, got {:?}",
            ops.ops.iter().map(|op| &op.opname).collect::<Vec<_>>()
        );
    }

    /// The `vec![e0, …, eN]` never-resized display annotates as a
    /// `FixedSizeListRepr` (bare `Ptr(GcArray)`). `rtype_newlist` must take
    /// the Fixed arm — `ll_fixed_newlist(N)` + N `ll_fixed_setitem_fast` — and
    /// mint helper graphs under DISTINCT names from the resized variant, so
    /// the `(name, args, result)` helper cache never serves a resized-shaped
    /// graph for the fixed request.
    #[test]
    fn translate_operation_newlist_fixed_repr_emits_ll_fixed_helpers() {
        use crate::annotator::model::SomeValue;
        use crate::flowspace::model::SpaceOperation;
        use std::cell::RefCell as StdRef;

        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let r_int: Arc<dyn Repr> = Arc::new(IntegerRepr::new(LowLevelType::Signed, Some("int_")));
        let r_list: Arc<dyn Repr> = Arc::new(
            FixedSizeListRepr::new(&rtyper, r_int.clone()).expect("FixedSizeListRepr::new"),
        );

        let v_a = Variable::new();
        v_a.set_concretetype(Some(LowLevelType::Signed));
        let v_b = Variable::new();
        v_b.set_concretetype(Some(LowLevelType::Signed));
        let v_a_h = Hlvalue::Variable(v_a);
        let v_b_h = Hlvalue::Variable(v_b);
        let result_var = Variable::new();
        let spaceop = SpaceOperation::new(
            "newlist".to_string(),
            vec![v_a_h.clone(), v_b_h.clone()],
            Hlvalue::Variable(result_var),
        );
        let llops = Rc::new(StdRef::new(LowLevelOpList::new(rtyper.clone(), None)));
        let hop = HighLevelOp::new(rtyper.clone(), spaceop, Vec::new(), llops);
        hop.args_v.borrow_mut().push(v_a_h);
        hop.args_s.borrow_mut().push(SomeValue::Impossible);
        hop.args_r.borrow_mut().push(Some(r_int.clone()));
        hop.args_v.borrow_mut().push(v_b_h);
        hop.args_s.borrow_mut().push(SomeValue::Impossible);
        hop.args_r.borrow_mut().push(Some(r_int.clone()));
        *hop.r_result.borrow_mut() = Some(r_list.clone());

        rtyper
            .translate_operation(&hop)
            .expect("translate_operation newlist must dispatch to rtype_newlist")
            .expect("newlist returns the fresh list Variable");
        let ops = hop.llops.borrow();
        let direct_calls = ops
            .ops
            .iter()
            .filter(|op| op.opname == "direct_call")
            .count();
        // `ll_fixed_newlist(len)` + one `ll_fixed_setitem_fast` per element.
        assert_eq!(
            direct_calls,
            3,
            "expected ll_fixed_newlist + 2×ll_fixed_setitem_fast direct_calls, got {:?}",
            ops.ops.iter().map(|op| &op.opname).collect::<Vec<_>>()
        );

        // The Fixed arm must have minted its own `ll_fixed_*` helper graphs
        // (distinct cache keys), not reused the resized `ll_newlist` graph.
        let translator = ann.translator.clone();
        let names: Vec<String> = translator
            .graphs
            .borrow()
            .iter()
            .map(|g| g.borrow().name.clone())
            .collect();
        assert!(
            names.iter().any(|n| n == "ll_fixed_newlist"),
            "Fixed arm must mint an ll_fixed_newlist helper graph, got {names:?}"
        );
        assert!(
            names.iter().any(|n| n == "ll_fixed_setitem_fast"),
            "Fixed arm must mint an ll_fixed_setitem_fast helper graph, got {names:?}"
        );
    }

    /// `translate_operation("alloc_and_set")` routes to
    /// [`rtype_alloc_and_set`] (rtyper.py), which lowers a
    /// `[item] * count` display to a single `gendirectcall(ll_alloc_and_set,
    /// count, item)` (rlist.py). Unlike `newlist`, the count is a
    /// runtime `Signed` operand (not a static element enumeration), so the
    /// dispatch emits exactly one `direct_call` and mints the
    /// `ll_alloc_and_set` dispatch helper graph.
    #[test]
    fn translate_operation_alloc_and_set_dispatches_to_ll_alloc_and_set() {
        use crate::annotator::model::SomeValue;
        use crate::flowspace::model::SpaceOperation;
        use std::cell::RefCell as StdRef;

        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let r_int: Arc<dyn Repr> = Arc::new(IntegerRepr::new(LowLevelType::Signed, Some("int_")));
        let r_list: Arc<dyn Repr> =
            Arc::new(ListRepr::new(&rtyper, r_int.clone()).expect("ListRepr::new"));

        // Upstream `v_count, v_item = hop.inputargs(Signed, r_list.item_repr)`
        // — arg 0 is the runtime count, arg 1 is the fill item.
        let v_count = Variable::new();
        v_count.set_concretetype(Some(LowLevelType::Signed));
        let v_item = Variable::new();
        v_item.set_concretetype(Some(LowLevelType::Signed));
        let v_count_h = Hlvalue::Variable(v_count);
        let v_item_h = Hlvalue::Variable(v_item);
        let result_var = Variable::new();
        let spaceop = SpaceOperation::new(
            "alloc_and_set".to_string(),
            vec![v_count_h.clone(), v_item_h.clone()],
            Hlvalue::Variable(result_var),
        );
        let llops = Rc::new(StdRef::new(LowLevelOpList::new(rtyper.clone(), None)));
        let hop = HighLevelOp::new(rtyper.clone(), spaceop, Vec::new(), llops);
        hop.args_v.borrow_mut().push(v_count_h);
        hop.args_s.borrow_mut().push(SomeValue::Impossible);
        hop.args_r
            .borrow_mut()
            .push(Some(
                Arc::new(IntegerRepr::new(LowLevelType::Signed, Some("int_"))) as Arc<dyn Repr>,
            ));
        hop.args_v.borrow_mut().push(v_item_h);
        hop.args_s.borrow_mut().push(SomeValue::Impossible);
        hop.args_r.borrow_mut().push(Some(r_int.clone()));
        *hop.r_result.borrow_mut() = Some(r_list.clone());

        let out = rtyper
            .translate_operation(&hop)
            .expect("translate_operation alloc_and_set must dispatch to rtype_alloc_and_set")
            .expect("alloc_and_set returns the fresh list Variable");
        let Hlvalue::Variable(_) = out else {
            panic!("alloc_and_set must return a Variable (the ll_alloc_and_set result)");
        };
        let ops = hop.llops.borrow();
        let direct_calls = ops
            .ops
            .iter()
            .filter(|op| op.opname == "direct_call")
            .count();
        // A single `gendirectcall(ll_alloc_and_set, count, item)`.
        assert_eq!(
            direct_calls,
            1,
            "expected one ll_alloc_and_set direct_call, got {:?}",
            ops.ops.iter().map(|op| &op.opname).collect::<Vec<_>>()
        );

        // The resized arm must mint the `ll_alloc_and_set` dispatch helper.
        let translator = ann.translator.clone();
        let names: Vec<String> = translator
            .graphs
            .borrow()
            .iter()
            .map(|g| g.borrow().name.clone())
            .collect();
        assert!(
            names.iter().any(|n| n == "ll_alloc_and_set"),
            "resized arm must mint an ll_alloc_and_set helper graph, got {names:?}"
        );
    }

    /// `l[start:stop]` on a resized `ListRepr` with non-constant nonneg int
    /// bounds decomposes to `"startstop"` (rtyper.py) and lowers to
    /// `gendirectcall(ll_listslice_startstop, l, start, stop)`, which mints the
    /// `ll_listslice_startstop` / `ll_newlist` / `ll_arraycopy` helper graphs
    /// (rlist.py:893-904).
    #[test]
    fn translate_operation_getslice_startstop_emits_ll_listslice_helpers() {
        use crate::annotator::model::{SomeInteger, SomeValue};
        use crate::flowspace::model::SpaceOperation;
        use std::cell::RefCell as StdRef;

        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let r_int: Arc<dyn Repr> = Arc::new(IntegerRepr::new(LowLevelType::Signed, Some("int_")));
        let r_list: Arc<dyn Repr> =
            Arc::new(ListRepr::new(&rtyper, r_int.clone()).expect("ListRepr::new"));
        let list_lltype = r_list.lowleveltype().clone();

        let v_lst = Variable::new();
        v_lst.set_concretetype(Some(list_lltype));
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
        let llops = Rc::new(StdRef::new(LowLevelOpList::new(rtyper.clone(), None)));
        let hop = HighLevelOp::new(rtyper.clone(), spaceop, Vec::new(), llops);
        hop.args_v.borrow_mut().push(v_lst_h);
        hop.args_s.borrow_mut().push(SomeValue::Impossible);
        hop.args_r.borrow_mut().push(Some(r_list.clone()));
        // Non-constant nonneg int bounds → the "startstop" arm.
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
        // The slice result is a fresh resized list (listdef.offspring).
        *hop.r_result.borrow_mut() = Some(r_list.clone());

        let out = rtyper
            .translate_operation(&hop)
            .expect("translate_operation getslice must dispatch to rtype_getslice")
            .expect("getslice returns the fresh list Variable");
        let Hlvalue::Variable(_) = out else {
            panic!("getslice must return a Variable (the ll_listslice result)");
        };
        // The lowering is a single `direct_call(ll_listslice_startstop, …)`.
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
        // The per-kind + support helper graphs were minted under their names.
        let translator = ann.translator.clone();
        let names: Vec<String> = translator
            .graphs
            .borrow()
            .iter()
            .map(|g| g.borrow().name.clone())
            .collect();
        for expected in ["ll_listslice_startstop", "ll_newlist", "ll_arraycopy"] {
            assert!(
                names.iter().any(|n| n == expected),
                "getslice must mint an {expected} helper graph, got {names:?}"
            );
        }
    }

    /// A runtime `start` that is NOT proved non-negative must be rejected by
    /// `decompose_slice_args` (rtyper.py) with "slice start must be
    /// proved non-negative", the guard that keeps an unsupported slice form off
    /// the `ll_listslice_*` path. Same hop as the startstop test but with a
    /// `nonneg == false` start annotation.
    #[test]
    fn translate_operation_getslice_non_nonneg_start_is_rejected() {
        use crate::annotator::model::{SomeInteger, SomeValue};
        use crate::flowspace::model::SpaceOperation;
        use std::cell::RefCell as StdRef;

        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let r_int: Arc<dyn Repr> = Arc::new(IntegerRepr::new(LowLevelType::Signed, Some("int_")));
        let r_list: Arc<dyn Repr> =
            Arc::new(ListRepr::new(&rtyper, r_int.clone()).expect("ListRepr::new"));
        let list_lltype = r_list.lowleveltype().clone();

        let v_lst = Variable::new();
        v_lst.set_concretetype(Some(list_lltype));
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
        let llops = Rc::new(StdRef::new(LowLevelOpList::new(rtyper.clone(), None)));
        let hop = HighLevelOp::new(rtyper.clone(), spaceop, Vec::new(), llops);
        hop.args_v.borrow_mut().push(v_lst_h);
        hop.args_s.borrow_mut().push(SomeValue::Impossible);
        hop.args_r.borrow_mut().push(Some(r_list.clone()));
        // A runtime start that is NOT proved non-negative.
        hop.args_v.borrow_mut().push(v_start_h);
        hop.args_s
            .borrow_mut()
            .push(SomeValue::Integer(SomeInteger::new(
                /* nonneg */ false, false,
            )));
        hop.args_r.borrow_mut().push(Some(r_int.clone()));
        hop.args_v.borrow_mut().push(v_stop_h);
        hop.args_s
            .borrow_mut()
            .push(SomeValue::Integer(SomeInteger::new(
                /* nonneg */ true, false,
            )));
        hop.args_r.borrow_mut().push(Some(r_int.clone()));
        *hop.r_result.borrow_mut() = Some(r_list.clone());

        let err = rtyper
            .translate_operation(&hop)
            .expect_err("a non-nonneg slice start must fail decompose_slice_args");
        let msg = format!("{err}");
        assert!(
            msg.contains("slice start must be proved non-negative"),
            "expected the non-negative start rejection, got {msg:?}"
        );
    }

    /// `l[start:stop] = src` on a resized `ListRepr` decomposes to
    /// `"startstop"` and lowers to `gendirectcall(ll_listsetslice, l, start,
    /// stop, src)` (`rlist.py` `rtype_setslice`).
    #[test]
    fn translate_operation_setslice_startstop_emits_ll_listsetslice() {
        use crate::annotator::model::{SomeInteger, SomeValue};
        use crate::flowspace::model::SpaceOperation;
        use std::cell::RefCell as StdRef;

        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let r_int: Arc<dyn Repr> = Arc::new(IntegerRepr::new(LowLevelType::Signed, Some("int_")));
        let r_list: Arc<dyn Repr> =
            Arc::new(ListRepr::new(&rtyper, r_int.clone()).expect("ListRepr::new"));
        let list_lltype = r_list.lowleveltype().clone();

        let v_lst = Variable::new();
        v_lst.set_concretetype(Some(list_lltype.clone()));
        let v_start = Variable::new();
        v_start.set_concretetype(Some(LowLevelType::Signed));
        let v_stop = Variable::new();
        v_stop.set_concretetype(Some(LowLevelType::Signed));
        let v_src = Variable::new();
        v_src.set_concretetype(Some(list_lltype));
        let v_lst_h = Hlvalue::Variable(v_lst);
        let v_start_h = Hlvalue::Variable(v_start);
        let v_stop_h = Hlvalue::Variable(v_stop);
        let v_src_h = Hlvalue::Variable(v_src);
        let result_var = Variable::new();
        result_var.set_concretetype(Some(LowLevelType::Void));
        let spaceop = SpaceOperation::new(
            "setslice".to_string(),
            vec![
                v_lst_h.clone(),
                v_start_h.clone(),
                v_stop_h.clone(),
                v_src_h.clone(),
            ],
            Hlvalue::Variable(result_var),
        );
        let llops = Rc::new(StdRef::new(LowLevelOpList::new(rtyper.clone(), None)));
        let hop = HighLevelOp::new(rtyper.clone(), spaceop, Vec::new(), llops);
        hop.args_v.borrow_mut().push(v_lst_h);
        hop.args_s.borrow_mut().push(SomeValue::Impossible);
        hop.args_r.borrow_mut().push(Some(r_list.clone()));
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
        hop.args_v.borrow_mut().push(v_src_h);
        hop.args_s.borrow_mut().push(SomeValue::Impossible);
        hop.args_r.borrow_mut().push(Some(r_list));

        rtyper
            .translate_operation(&hop)
            .expect("translate_operation setslice must dispatch to rtype_setslice");
        let ops = hop.llops.borrow();
        let direct_calls: Vec<_> = ops
            .ops
            .iter()
            .filter(|op| op.opname == "direct_call")
            .collect();
        assert_eq!(
            direct_calls.len(),
            1,
            "expected a single ll_listsetslice direct_call, got {:?}",
            ops.ops.iter().map(|op| &op.opname).collect::<Vec<_>>()
        );
        let dbg = format!("{:?}", direct_calls[0].args[0]);
        assert!(
            dbg.contains("ll_listsetslice"),
            "gendirectcall is ll_listsetslice, got {dbg}"
        );
        let names: Vec<String> = ann
            .translator
            .graphs
            .borrow()
            .iter()
            .map(|g| g.borrow().name.clone())
            .collect();
        for expected in [
            "ll_listsetslice",
            "_ll_list_resize_le",
            "_ll_list_resize_ge",
        ] {
            assert!(
                names.iter().any(|n| n == expected),
                "setslice ListRepr must mint {expected}, got {names:?}"
            );
        }
        let setslice_g = ann
            .translator
            .graphs
            .borrow()
            .iter()
            .find(|g| g.borrow().name == "ll_listsetslice")
            .cloned()
            .expect("ll_listsetslice graph");
        let inner = setslice_g.borrow();
        let start = inner.startblock.borrow();
        let msgs = debug_assert_msgs(&start.operations);
        assert_eq!(
            msgs,
            [
                "l[start:x] = l with unexpectedly negative start",
                "l[start:x] = l with start > len(l)",
                "stop cannot be past the end of l1",
            ]
        );
        drop(start);
        let (_, all_ops) = walk_ops(&inner.startblock);
        let n = |name: &str| all_ops.iter().filter(|o| o.as_str() == name).count();
        assert_eq!(n("int_eq"), 1);
        assert_eq!(n("int_lt"), 1);
        assert_eq!(n("int_add_ovf"), 1);
    }

    /// A `FixedSizeListRepr` dest has no `_ll_resize_le` / `_ll_resize_ge`.
    /// Annotation (`unaryop.py` `SomeList.setslice` → `listdef.resize()`)
    /// makes every slice-assigned list a `ListRepr`, so the inherited
    /// `rtype_setslice` body fails here and mints no helper graph.
    #[test]
    fn translate_operation_setslice_fixed_errors_without_resize_helpers() {
        use crate::annotator::model::{SomeInteger, SomeValue};
        use crate::flowspace::model::SpaceOperation;
        use std::cell::RefCell as StdRef;

        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let r_int: Arc<dyn Repr> = Arc::new(IntegerRepr::new(LowLevelType::Signed, Some("int_")));
        let r_list: Arc<dyn Repr> = Arc::new(
            FixedSizeListRepr::new(&rtyper, r_int.clone()).expect("FixedSizeListRepr::new"),
        );
        let list_lltype = r_list.lowleveltype().clone();

        let v_lst = Variable::new();
        v_lst.set_concretetype(Some(list_lltype.clone()));
        let v_start = Variable::new();
        v_start.set_concretetype(Some(LowLevelType::Signed));
        let v_stop = Variable::new();
        v_stop.set_concretetype(Some(LowLevelType::Signed));
        let v_src = Variable::new();
        v_src.set_concretetype(Some(list_lltype));
        let v_lst_h = Hlvalue::Variable(v_lst);
        let v_start_h = Hlvalue::Variable(v_start);
        let v_stop_h = Hlvalue::Variable(v_stop);
        let v_src_h = Hlvalue::Variable(v_src);
        let result_var = Variable::new();
        result_var.set_concretetype(Some(LowLevelType::Void));
        let spaceop = SpaceOperation::new(
            "setslice".to_string(),
            vec![
                v_lst_h.clone(),
                v_start_h.clone(),
                v_stop_h.clone(),
                v_src_h.clone(),
            ],
            Hlvalue::Variable(result_var),
        );
        let llops = Rc::new(StdRef::new(LowLevelOpList::new(rtyper.clone(), None)));
        let hop = HighLevelOp::new(rtyper.clone(), spaceop, Vec::new(), llops);
        hop.args_v.borrow_mut().push(v_lst_h);
        hop.args_s.borrow_mut().push(SomeValue::Impossible);
        hop.args_r.borrow_mut().push(Some(r_list.clone()));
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
        hop.args_v.borrow_mut().push(v_src_h);
        hop.args_s.borrow_mut().push(SomeValue::Impossible);
        hop.args_r.borrow_mut().push(Some(r_list));

        let err = rtyper.translate_operation(&hop).expect_err(
            "FixedSizeListRepr rtype_setslice must fail without _ll_resize_le / _ll_resize_ge",
        );
        let msg = format!("{err}");
        assert!(
            msg.contains("_ll_resize_le") && msg.contains("_ll_resize_ge"),
            "expected missing resize helpers, got {msg:?}"
        );
        let names: Vec<String> = ann
            .translator
            .graphs
            .borrow()
            .iter()
            .map(|g| g.borrow().name.clone())
            .collect();
        for forbidden in [
            "ll_listsetslice",
            "_ll_list_resize_le",
            "_ll_list_resize_ge",
        ] {
            assert!(
                !names.iter().any(|n| n == forbidden),
                "FixedSizeListRepr setslice must mint no {forbidden}, got {names:?}"
            );
        }
    }

    /// `l[start:] = src` (stop constant `None`) decomposes to `"startonly"`
    /// (`rtyper.py`); `rtype_setslice` rejects every kind except
    /// `"startstop"` (`rlist.py`).
    #[test]
    fn translate_operation_setslice_startonly_is_rejected() {
        use crate::annotator::model::{SomeInteger, SomeValue, s_none};
        use crate::flowspace::model::{Constant, SpaceOperation};
        use std::cell::RefCell as StdRef;

        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let r_int: Arc<dyn Repr> = Arc::new(IntegerRepr::new(LowLevelType::Signed, Some("int_")));
        let r_list: Arc<dyn Repr> =
            Arc::new(ListRepr::new(&rtyper, r_int.clone()).expect("ListRepr::new"));
        let list_lltype = r_list.lowleveltype().clone();

        let v_lst = Variable::new();
        v_lst.set_concretetype(Some(list_lltype.clone()));
        let v_start = Variable::new();
        v_start.set_concretetype(Some(LowLevelType::Signed));
        let v_src = Variable::new();
        v_src.set_concretetype(Some(list_lltype));
        let v_lst_h = Hlvalue::Variable(v_lst);
        let v_start_h = Hlvalue::Variable(v_start);
        let c_stop = Hlvalue::Constant(Constant::new(ConstValue::None));
        let v_src_h = Hlvalue::Variable(v_src);
        let result_var = Variable::new();
        result_var.set_concretetype(Some(LowLevelType::Void));
        let spaceop = SpaceOperation::new(
            "setslice".to_string(),
            vec![
                v_lst_h.clone(),
                v_start_h.clone(),
                c_stop.clone(),
                v_src_h.clone(),
            ],
            Hlvalue::Variable(result_var),
        );
        let llops = Rc::new(StdRef::new(LowLevelOpList::new(rtyper.clone(), None)));
        let hop = HighLevelOp::new(rtyper.clone(), spaceop, Vec::new(), llops);
        hop.args_v.borrow_mut().push(v_lst_h);
        hop.args_s.borrow_mut().push(SomeValue::Impossible);
        hop.args_r.borrow_mut().push(Some(r_list.clone()));
        hop.args_v.borrow_mut().push(v_start_h);
        hop.args_s
            .borrow_mut()
            .push(SomeValue::Integer(SomeInteger::new(
                /* nonneg */ true, false,
            )));
        hop.args_r.borrow_mut().push(Some(r_int.clone()));
        hop.args_v.borrow_mut().push(c_stop);
        hop.args_s.borrow_mut().push(s_none());
        hop.args_r.borrow_mut().push(Some(r_int));
        hop.args_v.borrow_mut().push(v_src_h);
        hop.args_s.borrow_mut().push(SomeValue::Impossible);
        hop.args_r.borrow_mut().push(Some(r_list));

        let err = rtyper
            .translate_operation(&hop)
            .expect_err("start-only setslice must raise TyperError");
        let msg = format!("{err}");
        assert!(
            msg.contains("list.setitem does not support") && msg.contains("startonly"),
            "expected startonly rejection, got {msg:?}"
        );
    }

    /// `l[start:]` — non-constant nonneg start, constant `None` stop —
    /// decomposes to `"startonly"` (rtyper.py) and lowers to
    /// `gendirectcall(ll_listslice_startonly, l, start)` (rlist.py).
    #[test]
    fn translate_operation_getslice_startonly_emits_startonly_helper() {
        use crate::annotator::model::{SomeInteger, SomeValue, s_none};
        use crate::flowspace::model::{Constant, SpaceOperation};
        use std::cell::RefCell as StdRef;

        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let r_int: Arc<dyn Repr> = Arc::new(IntegerRepr::new(LowLevelType::Signed, Some("int_")));
        let r_list: Arc<dyn Repr> =
            Arc::new(ListRepr::new(&rtyper, r_int.clone()).expect("ListRepr::new"));
        let list_lltype = r_list.lowleveltype().clone();

        let v_lst = Variable::new();
        v_lst.set_concretetype(Some(list_lltype));
        let v_start = Variable::new();
        v_start.set_concretetype(Some(LowLevelType::Signed));
        let v_lst_h = Hlvalue::Variable(v_lst);
        let v_start_h = Hlvalue::Variable(v_start);
        // stop is a constant None (the [start:] shape).
        let c_stop = Hlvalue::Constant(Constant::new(ConstValue::None));
        let result_var = Variable::new();
        let spaceop = SpaceOperation::new(
            "getslice".to_string(),
            vec![v_lst_h.clone(), v_start_h.clone(), c_stop.clone()],
            Hlvalue::Variable(result_var),
        );
        let llops = Rc::new(StdRef::new(LowLevelOpList::new(rtyper.clone(), None)));
        let hop = HighLevelOp::new(rtyper.clone(), spaceop, Vec::new(), llops);
        hop.args_v.borrow_mut().push(v_lst_h);
        hop.args_s.borrow_mut().push(SomeValue::Impossible);
        hop.args_r.borrow_mut().push(Some(r_list.clone()));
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
        *hop.r_result.borrow_mut() = Some(r_list.clone());

        rtyper
            .translate_operation(&hop)
            .expect("translate_operation getslice must dispatch to rtype_getslice")
            .expect("getslice returns the fresh list Variable");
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
        let translator = ann.translator.clone();
        let names: Vec<String> = translator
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

    /// A `[start:]` slice whose result is never resized takes a
    /// `FixedSizeListRepr` result (`listdef.offspring` keeps `resized=False`),
    /// so `ll_newlist` returns a bare `Ptr(GcArray)` with no `items` field. The
    /// minted `ll_listslice_startonly` helper must therefore select `dst_items`
    /// as the result array ITSELF (`ll_fixed_items(l) = l`, rlist.py) and
    /// emit NO `getfield("items")` — a fixed source AND a fixed result yield a
    /// getfield-free copy body. A regression that hardcodes `getfield(new_lst,
    /// "items")` would target a nonexistent field and reintroduce a getfield.
    #[test]
    fn translate_operation_getslice_startonly_fixed_result_has_no_dst_items_getfield() {
        use crate::annotator::model::{SomeInteger, SomeValue, s_none};
        use crate::flowspace::model::{Constant, SpaceOperation};
        use std::cell::RefCell as StdRef;

        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let r_int: Arc<dyn Repr> = Arc::new(IntegerRepr::new(LowLevelType::Signed, Some("int_")));
        // Both the source and the result are FIXED lists: the receiver is a
        // never-resized `&[T]`-shaped list and the slice result is likewise
        // never resized, so both reach their array without an `items` field.
        let r_list: Arc<dyn Repr> = Arc::new(
            FixedSizeListRepr::new(&rtyper, r_int.clone()).expect("FixedSizeListRepr::new"),
        );
        let list_lltype = r_list.lowleveltype().clone();

        let v_lst = Variable::new();
        v_lst.set_concretetype(Some(list_lltype));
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
        let llops = Rc::new(StdRef::new(LowLevelOpList::new(rtyper.clone(), None)));
        let hop = HighLevelOp::new(rtyper.clone(), spaceop, Vec::new(), llops);
        hop.args_v.borrow_mut().push(v_lst_h);
        hop.args_s.borrow_mut().push(SomeValue::Impossible);
        hop.args_r.borrow_mut().push(Some(r_list.clone()));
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
        // The slice result is a fresh FIXED list (never resized).
        *hop.r_result.borrow_mut() = Some(r_list.clone());

        rtyper
            .translate_operation(&hop)
            .expect("translate_operation getslice must dispatch to rtype_getslice")
            .expect("getslice returns the fresh list Variable");

        // Inspect the minted `ll_listslice_startonly` helper body: with a fixed
        // source and a fixed result, neither `src_items` nor `dst_items` reads
        // an `items` field, so the copy body carries zero `getfield` ops.
        let translator = ann.translator.clone();
        let graphs = translator.graphs.borrow();
        let helper = graphs
            .iter()
            .find(|g| g.borrow().name == "ll_listslice_startonly")
            .expect("getslice [start:] must mint an ll_listslice_startonly helper graph");
        // The listslice helper is a single-block graph; its whole copy body
        // lives in the startblock.
        let getfields: usize = helper
            .borrow()
            .startblock
            .borrow()
            .operations
            .iter()
            .filter(|op| op.opname == "getfield")
            .count();
        assert_eq!(
            getfields, 0,
            "a fixed-source, fixed-result getslice must not read an `items` field \
             (ll_newlist returns a bare array); found {getfields} getfield op(s)"
        );
    }

    /// `l[:-1]` decomposes to `"minusone"` (rtyper.py) — start const 0,
    /// stop const -1, no runtime bound args — and lowers to
    /// `gendirectcall(ll_listslice_minusone, l)` (rlist.py).
    #[test]
    fn translate_operation_getslice_minusone_emits_minusone_helper() {
        use crate::annotator::model::{SomeInteger, SomeValue};
        use crate::flowspace::model::{Constant, SpaceOperation};
        use std::cell::RefCell as StdRef;

        // A constant `SomeInteger` carrying `value` — `is_constant()` reads
        // `const_box`, `const_()` reads its `ConstValue`.
        fn const_int(value: i64) -> SomeValue {
            let mut si = SomeInteger::new(value >= 0, false);
            si.base.const_box = Some(Constant::new(ConstValue::Int(value)));
            SomeValue::Integer(si)
        }

        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let r_int: Arc<dyn Repr> = Arc::new(IntegerRepr::new(LowLevelType::Signed, Some("int_")));
        let r_list: Arc<dyn Repr> =
            Arc::new(ListRepr::new(&rtyper, r_int.clone()).expect("ListRepr::new"));
        let list_lltype = r_list.lowleveltype().clone();

        let v_lst = Variable::new();
        v_lst.set_concretetype(Some(list_lltype));
        let v_lst_h = Hlvalue::Variable(v_lst);
        // start = const 0, stop = const -1 (the [:-1] shape).
        let c_start = Hlvalue::Constant(Constant::new(ConstValue::Int(0)));
        let c_stop = Hlvalue::Constant(Constant::new(ConstValue::Int(-1)));
        let result_var = Variable::new();
        let spaceop = SpaceOperation::new(
            "getslice".to_string(),
            vec![v_lst_h.clone(), c_start.clone(), c_stop.clone()],
            Hlvalue::Variable(result_var),
        );
        let llops = Rc::new(StdRef::new(LowLevelOpList::new(rtyper.clone(), None)));
        let hop = HighLevelOp::new(rtyper.clone(), spaceop, Vec::new(), llops);
        hop.args_v.borrow_mut().push(v_lst_h);
        hop.args_s.borrow_mut().push(SomeValue::Impossible);
        hop.args_r.borrow_mut().push(Some(r_list.clone()));
        // Constant bounds carried on the annotation (is_constant() reads const_box).
        hop.args_v.borrow_mut().push(c_start);
        hop.args_s.borrow_mut().push(const_int(0));
        hop.args_r.borrow_mut().push(Some(r_int.clone()));
        hop.args_v.borrow_mut().push(c_stop);
        hop.args_s.borrow_mut().push(const_int(-1));
        hop.args_r.borrow_mut().push(Some(r_int.clone()));
        *hop.r_result.borrow_mut() = Some(r_list.clone());

        rtyper
            .translate_operation(&hop)
            .expect("translate_operation getslice must dispatch to rtype_getslice")
            .expect("getslice returns the fresh list Variable");
        let ops = hop.llops.borrow();
        let direct_calls = ops
            .ops
            .iter()
            .filter(|op| op.opname == "direct_call")
            .count();
        assert_eq!(
            direct_calls,
            1,
            "expected a single ll_listslice_minusone direct_call, got {:?}",
            ops.ops.iter().map(|op| &op.opname).collect::<Vec<_>>()
        );
        let translator = ann.translator.clone();
        let names: Vec<String> = translator
            .graphs
            .borrow()
            .iter()
            .map(|g| g.borrow().name.clone())
            .collect();
        assert!(
            names.iter().any(|n| n == "ll_listslice_minusone"),
            "getslice [:-1] must mint an ll_listslice_minusone helper graph, got {names:?}"
        );
    }

    #[test]
    fn makerepr_somelist_routes_by_resized_flag() {
        let cases = [
            ("resized", true, "ListRepr", ReprClassId::ListRepr),
            (
                "nonresized",
                false,
                "FixedSizeListRepr",
                ReprClassId::FixedSizeListRepr,
            ),
        ];
        for (name, resized, class_name, class_id) in cases {
            let rtyper = fresh_rtyper_live();
            let ldef = ListDef::new(
                None,
                SomeValue::Integer(SomeInteger::new(false, false)),
                false,
                resized,
            );
            let sv = SomeValue::List(SomeList::new(ldef));
            let repr = rtyper_makerepr(&sv, &rtyper)
                .unwrap_or_else(|err| panic!("case {name}: rtyper_makerepr: {err:?}"));
            assert_eq!(repr.class_name(), class_name, "case {name}");
            assert_eq!(repr.repr_class_id(), class_id, "case {name}");
        }
    }

    /// rlist.py:247-267 nonneg + checkidx=False branch on an UNMUTATED
    /// `FixedSizeListRepr` — `basegetitem = ll_getitem_foldable_nonneg`
    /// (rlist.py:258), so `getitem` lowers to a `direct_call` of the foldable
    /// `ll_fixed_getitem_fast_foldable` (a single `getarrayitem_pure` on the
    /// `Ptr(GcArray)` receiver), preceded by `hop.exception_cannot_occur()`.
    #[test]
    fn fixed_size_list_getitem_nonneg_unmutated_emits_foldable_helper() {
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");

        // A single shared repr instance: `convertvar` short-circuits on
        // `std::ptr::eq` of the `&dyn Repr`, so `args_r[0]` and the `self`
        // routed through `rtype_getitem` must be the same object.
        let list_repr: Arc<FixedSizeListRepr> = Arc::new(
            FixedSizeListRepr::new(&rtyper, signed_repr() as Arc<dyn Repr>)
                .expect("FixedSizeListRepr::new"),
        );
        let list_lltype = list_repr.lowleveltype().clone();

        let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            None,
        )));
        let v_list = Variable::new();
        v_list.set_concretetype(Some(list_lltype));
        let v_idx = Variable::new();
        v_idx.set_concretetype(Some(LowLevelType::Signed));
        let v_result = Variable::new();
        v_result.set_concretetype(Some(LowLevelType::Signed));
        let hop = HighLevelOp::new(
            rtyper.clone(),
            SpaceOperation::new(
                "getitem".to_string(),
                vec![Hlvalue::Variable(v_list), Hlvalue::Variable(v_idx)],
                Hlvalue::Variable(v_result),
            ),
            Vec::new(),
            llops.clone(),
        );
        hop.args_v.borrow_mut().extend(hop.spaceop.args.clone());
        hop.args_s.borrow_mut().extend([
            SomeValue::List(SomeList::new(ListDef::new(
                None,
                SomeValue::Integer(SomeInteger::new(false, false)),
                /* mutated */ false,
                /* resized */ false,
            ))),
            SomeValue::Integer(SomeInteger::new(/* nonneg */ true, false)),
        ]);
        hop.args_r.borrow_mut().extend([
            Some(list_repr.clone() as Arc<dyn Repr>),
            Some(signed_repr() as Arc<dyn Repr>),
        ]);

        let result = list_repr
            .rtype_getitem(&hop)
            .unwrap_or_else(|err| panic!("list getitem nonneg unmutated: {err:?}"));
        assert!(matches!(result, Some(Hlvalue::Variable(_))));
        let ops = llops.borrow();
        assert_eq!(ops.ops.len(), 1);
        assert_eq!(ops.ops[0].opname, "direct_call");
        assert!(
            ops._called_exception_is_here_or_cannot_occur,
            "checkidx=False path must call hop.exception_cannot_occur()"
        );
        let Hlvalue::Constant(c) = &ops.ops[0].args[0] else {
            panic!("expected Constant funcptr as direct_call arg 0");
        };
        let dbg = format!("{:?}", c.value);
        assert!(
            dbg.contains("ll_fixed_getitem_fast_foldable"),
            "unmutated list must select the foldable helper, got {dbg}"
        );
    }

    /// rlist.py — a MUTATED `FixedSizeListRepr` (in-place setitem
    /// without resize) keeps `basegetitem = ll_getitem_fast`, so `getitem`
    /// lowers to the NON-foldable `ll_fixed_getitem_fast` (plain
    /// `getarrayitem`), proving the foldable selection is gated on
    /// `listitem.mutated`, not on the Fixed layout.
    #[test]
    fn fixed_size_list_getitem_nonneg_mutated_emits_nonfoldable_helper() {
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");

        let list_repr: Arc<FixedSizeListRepr> = Arc::new(
            FixedSizeListRepr::new(&rtyper, signed_repr() as Arc<dyn Repr>)
                .expect("FixedSizeListRepr::new"),
        );
        let list_lltype = list_repr.lowleveltype().clone();

        let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            None,
        )));
        let v_list = Variable::new();
        v_list.set_concretetype(Some(list_lltype));
        let v_idx = Variable::new();
        v_idx.set_concretetype(Some(LowLevelType::Signed));
        let v_result = Variable::new();
        v_result.set_concretetype(Some(LowLevelType::Signed));
        let hop = HighLevelOp::new(
            rtyper.clone(),
            SpaceOperation::new(
                "getitem".to_string(),
                vec![Hlvalue::Variable(v_list), Hlvalue::Variable(v_idx)],
                Hlvalue::Variable(v_result),
            ),
            Vec::new(),
            llops.clone(),
        );
        hop.args_v.borrow_mut().extend(hop.spaceop.args.clone());
        hop.args_s.borrow_mut().extend([
            SomeValue::List(SomeList::new(ListDef::new(
                None,
                SomeValue::Integer(SomeInteger::new(false, false)),
                /* mutated */ true,
                /* resized */ false,
            ))),
            SomeValue::Integer(SomeInteger::new(/* nonneg */ true, false)),
        ]);
        hop.args_r.borrow_mut().extend([
            Some(list_repr.clone() as Arc<dyn Repr>),
            Some(signed_repr() as Arc<dyn Repr>),
        ]);

        let result = list_repr
            .rtype_getitem(&hop)
            .unwrap_or_else(|err| panic!("list getitem nonneg mutated: {err:?}"));
        assert!(matches!(result, Some(Hlvalue::Variable(_))));
        let ops = llops.borrow();
        assert_eq!(ops.ops.len(), 1);
        assert_eq!(ops.ops[0].opname, "direct_call");
        let Hlvalue::Constant(c) = &ops.ops[0].args[0] else {
            panic!("expected Constant funcptr as direct_call arg 0");
        };
        let dbg = format!("{:?}", c.value);
        assert!(
            dbg.contains("ll_fixed_getitem_fast") && !dbg.contains("_foldable"),
            "mutated list must select the non-foldable helper, got {dbg}"
        );
    }

    /// The foldable helper body [`build_ll_fixed_getitem_fast_foldable_helper_graph`]
    /// emits the PURE `getarrayitem_pure` element load (rlist.py:721-724
    /// `oopspec = 'list.getitem_foldable'`), while the non-foldable
    /// [`build_ll_fixed_getitem_fast_helper_graph`] emits a plain
    /// `getarrayitem`.
    #[test]
    fn fixed_getitem_fast_foldable_body_emits_getarrayitem_pure() {
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let repr = FixedSizeListRepr::new(&rtyper, signed_repr() as Arc<dyn Repr>)
            .expect("FixedSizeListRepr::new");
        let ptr = repr.lowleveltype().clone();
        let item = LowLevelType::Signed;

        let foldable = build_ll_fixed_getitem_fast_foldable_helper_graph(
            "ll_fixed_getitem_fast_foldable",
            ptr.clone(),
            item.clone(),
        )
        .expect("build foldable helper");
        let nonfoldable =
            build_ll_fixed_getitem_fast_helper_graph("ll_fixed_getitem_fast", ptr, item)
                .expect("build non-foldable helper");

        // `block_op_sequences` also visits the (op-less) returnblock.
        assert_eq!(
            block_op_sequences(&foldable),
            vec![vec!["getarrayitem_pure".to_string()], vec![]],
            "foldable helper body must be the pure element load"
        );
        assert_eq!(
            block_op_sequences(&nonfoldable),
            vec![vec!["getarrayitem".to_string()], vec![]],
            "non-foldable helper body must be the plain element load"
        );
    }

    /// `ll_fixed_length.oopspec = 'list.len(l)'` (`lltypesystem/rlist.py`).
    #[test]
    fn fixed_list_length_helper_carries_list_len_oopspec() {
        let helper = build_ll_fixed_length_helper_graph(
            "ll_fixed_length",
            items_array_ptr_lltype(&LowLevelType::Signed),
        )
        .expect("build_ll_fixed_length_helper_graph");
        assert_eq!(
            helper.func.oopspec.as_deref(),
            Some("list.len(l)"),
            "builder stamps `ll_fixed_length.oopspec` (`lltypesystem/rlist.py`)"
        );
        assert_eq!(
            helper
                .graph
                .borrow()
                .func
                .as_ref()
                .and_then(|func| func.oopspec.as_deref()),
            Some("list.len(l)"),
            "graph.func.oopspec is the same stamp `guess_call_kind` reads"
        );
    }

    /// `ll_getitem_foldable_nonneg.oopspec = 'list.getitem_foldable(l, index)'`
    /// (`rlist.py`).
    #[test]
    fn fixed_list_foldable_getitem_helper_carries_getitem_foldable_oopspec() {
        let helper = build_ll_fixed_getitem_fast_foldable_helper_graph(
            "ll_fixed_getitem_fast_foldable",
            items_array_ptr_lltype(&LowLevelType::Signed),
            LowLevelType::Signed,
        )
        .expect("build_ll_fixed_getitem_fast_foldable_helper_graph");
        assert_eq!(
            helper.func.oopspec.as_deref(),
            Some("list.getitem_foldable(l, index)"),
            "builder stamps `ll_getitem_foldable_nonneg.oopspec` (`rlist.py`)"
        );
    }

    /// rlist.py:247-267 negative-index branch (`args_s[1].nonneg == false`,
    /// no caught IndexError → `dum_nocheck` `ll_getitem`) — `getitem` lowers
    /// to a `direct_call` of the neg-fix helper `ll_fixed_getitem` (not the
    /// `_fast` helper), preceded by `hop.exception_cannot_occur()`.
    #[test]
    fn fixed_size_list_getitem_negative_index_emits_direct_call_to_ll_fixed_getitem() {
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let list_repr: Arc<FixedSizeListRepr> = Arc::new(
            FixedSizeListRepr::new(&rtyper, signed_repr() as Arc<dyn Repr>)
                .expect("FixedSizeListRepr::new"),
        );
        let list_lltype = list_repr.lowleveltype().clone();
        let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            None,
        )));
        let v_list = Variable::new();
        v_list.set_concretetype(Some(list_lltype));
        let v_idx = Variable::new();
        v_idx.set_concretetype(Some(LowLevelType::Signed));
        let v_result = Variable::new();
        v_result.set_concretetype(Some(LowLevelType::Signed));
        let hop = HighLevelOp::new(
            rtyper.clone(),
            SpaceOperation::new(
                "getitem".to_string(),
                vec![Hlvalue::Variable(v_list), Hlvalue::Variable(v_idx)],
                Hlvalue::Variable(v_result),
            ),
            Vec::new(),
            llops.clone(),
        );
        hop.args_v.borrow_mut().extend(hop.spaceop.args.clone());
        hop.args_s.borrow_mut().extend([
            SomeValue::List(SomeList::new(ListDef::new(
                None,
                SomeValue::Integer(SomeInteger::new(false, false)),
                /* mutated */ false,
                /* resized */ false,
            ))),
            SomeValue::Integer(SomeInteger::new(/* nonneg */ false, false)),
        ]);
        hop.args_r.borrow_mut().extend([
            Some(list_repr.clone() as Arc<dyn Repr>),
            Some(signed_repr() as Arc<dyn Repr>),
        ]);

        let result = list_repr
            .rtype_getitem(&hop)
            .unwrap_or_else(|err| panic!("list getitem neg: {err:?}"));
        assert!(matches!(result, Some(Hlvalue::Variable(_))));
        let ops = llops.borrow();
        assert_eq!(ops.ops.len(), 1);
        assert_eq!(ops.ops[0].opname, "direct_call");
        assert!(
            ops._called_exception_is_here_or_cannot_occur,
            "checkidx=False path must call hop.exception_cannot_occur()"
        );
        let Hlvalue::Constant(c) = &ops.ops[0].args[0] else {
            panic!("expected Constant funcptr as direct_call arg 0");
        };
        let dbg = format!("{:?}", c.value);
        assert!(
            dbg.contains("ll_fixed_getitem") && !dbg.contains("ll_fixed_getitem_fast"),
            "expected the neg helper 'll_fixed_getitem' (not '_fast') in {dbg}"
        );
    }

    /// rlist.py:247-267 checkidx branch (`hop.has_implicit_exception(
    /// "IndexError")`, nonneg index → `ll_getitem_nonneg` with
    /// `dum_checkidx`) — `getitem` lowers to a `direct_call` of the
    /// bound-checking helper `ll_fixed_getitem_nonneg_checked`, preceded by
    /// `hop.exception_is_here()`.
    #[test]
    fn fixed_size_list_getitem_checkidx_emits_direct_call_to_nonneg_checked() {
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let list_repr: Arc<FixedSizeListRepr> = Arc::new(
            FixedSizeListRepr::new(&rtyper, signed_repr() as Arc<dyn Repr>)
                .expect("FixedSizeListRepr::new"),
        );
        let list_lltype = list_repr.lowleveltype().clone();
        let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            None,
        )));
        let v_list = Variable::new();
        v_list.set_concretetype(Some(list_lltype));
        let v_idx = Variable::new();
        v_idx.set_concretetype(Some(LowLevelType::Signed));
        let v_result = Variable::new();
        v_result.set_concretetype(Some(LowLevelType::Signed));
        // A caught IndexError exitcase on this getitem.
        let exitblock = std::rc::Rc::new(std::cell::RefCell::new(Block::new(vec![])));
        let cls_index = crate::flowspace::model::HOST_ENV
            .lookup_exception_class("IndexError")
            .expect("IndexError class");
        let link_index = std::rc::Rc::new(std::cell::RefCell::new(Link::new(
            vec![],
            Some(exitblock),
            Some(Hlvalue::Constant(Constant::new(ConstValue::HostObject(
                cls_index,
            )))),
        )));
        let hop = HighLevelOp::new(
            rtyper.clone(),
            SpaceOperation::new(
                "getitem".to_string(),
                vec![Hlvalue::Variable(v_list), Hlvalue::Variable(v_idx)],
                Hlvalue::Variable(v_result),
            ),
            vec![link_index],
            llops.clone(),
        );
        hop.args_v.borrow_mut().extend(hop.spaceop.args.clone());
        hop.args_s.borrow_mut().extend([
            SomeValue::List(SomeList::new(ListDef::new(
                None,
                SomeValue::Integer(SomeInteger::new(false, false)),
                /* mutated */ false,
                /* resized */ false,
            ))),
            SomeValue::Integer(SomeInteger::new(/* nonneg */ true, false)),
        ]);
        hop.args_r.borrow_mut().extend([
            Some(list_repr.clone() as Arc<dyn Repr>),
            Some(signed_repr() as Arc<dyn Repr>),
        ]);
        let result = list_repr
            .rtype_getitem(&hop)
            .unwrap_or_else(|err| panic!("list getitem checkidx: {err:?}"));
        assert!(matches!(result, Some(Hlvalue::Variable(_))));
        let ops = llops.borrow();
        assert_eq!(ops.ops.len(), 1);
        assert_eq!(ops.ops[0].opname, "direct_call");
        assert!(
            ops._called_exception_is_here_or_cannot_occur,
            "checkidx=True path must call hop.exception_is_here()"
        );
        let Hlvalue::Constant(c) = &ops.ops[0].args[0] else {
            panic!("expected Constant funcptr as direct_call arg 0");
        };
        let dbg = format!("{:?}", c.value);
        assert!(
            dbg.contains("ll_fixed_getitem_nonneg_checked"),
            "expected 'll_fixed_getitem_nonneg_checked' in {dbg}"
        );
    }

    /// rlist.py nonneg + dum_nocheck branch — `setitem` on a
    /// `FixedSizeListRepr` lowers to a `direct_call` of
    /// `ll_fixed_setitem_fast` (a single `setarrayitem` on the
    /// `Ptr(GcArray)` receiver), preceded by `hop.exception_is_here()`.
    #[test]
    fn fixed_size_list_setitem_nonneg_emits_direct_call_to_ll_fixed_setitem_fast() {
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");

        let list_repr: Arc<FixedSizeListRepr> = Arc::new(
            FixedSizeListRepr::new(&rtyper, signed_repr() as Arc<dyn Repr>)
                .expect("FixedSizeListRepr::new"),
        );
        let list_lltype = list_repr.lowleveltype().clone();
        // The third inputarg converts to `item_repr`; `convertvar`
        // short-circuits on `std::ptr::eq`, so `args_r[2]` must be the
        // exact stored `item_repr` instance.
        let item_repr = list_repr.item_repr.clone();

        let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            None,
        )));
        let v_list = Variable::new();
        v_list.set_concretetype(Some(list_lltype));
        let v_idx = Variable::new();
        v_idx.set_concretetype(Some(LowLevelType::Signed));
        let v_item = Variable::new();
        v_item.set_concretetype(Some(LowLevelType::Signed));
        let v_result = Variable::new();
        v_result.set_concretetype(Some(LowLevelType::Void));
        let hop = HighLevelOp::new(
            rtyper.clone(),
            SpaceOperation::new(
                "setitem".to_string(),
                vec![
                    Hlvalue::Variable(v_list),
                    Hlvalue::Variable(v_idx),
                    Hlvalue::Variable(v_item),
                ],
                Hlvalue::Variable(v_result),
            ),
            Vec::new(),
            llops.clone(),
        );
        hop.args_v.borrow_mut().extend(hop.spaceop.args.clone());
        hop.args_s.borrow_mut().extend([
            SomeValue::List(SomeList::new(ListDef::new(
                None,
                SomeValue::Integer(SomeInteger::new(false, false)),
                /* mutated */ true,
                /* resized */ false,
            ))),
            SomeValue::Integer(SomeInteger::new(/* nonneg */ true, false)),
            SomeValue::Integer(SomeInteger::new(false, false)),
        ]);
        hop.args_r.borrow_mut().extend([
            Some(list_repr.clone() as Arc<dyn Repr>),
            Some(signed_repr() as Arc<dyn Repr>),
            Some(item_repr),
        ]);

        let result = list_repr
            .rtype_setitem(&hop)
            .unwrap_or_else(|err| panic!("list setitem nonneg: {err:?}"));
        assert!(result.is_some());
        let ops = llops.borrow();
        assert_eq!(ops.ops.len(), 1);
        assert_eq!(ops.ops[0].opname, "direct_call");
        assert!(
            ops._called_exception_is_here_or_cannot_occur,
            "rtype_setitem must call hop.exception_is_here()"
        );
        let Hlvalue::Constant(c) = &ops.ops[0].args[0] else {
            panic!("expected Constant funcptr as direct_call arg 0");
        };
        let dbg = format!("{:?}", c.value);
        assert!(
            dbg.contains("ll_fixed_setitem_fast"),
            "expected 'll_fixed_setitem_fast' in {dbg}"
        );
    }

    /// rlist.py:272-284 negative-index branch (`args_s[1].nonneg == false`,
    /// no caught IndexError → `dum_nocheck` `ll_setitem`) — `setitem` lowers
    /// to a `direct_call` of the neg-fix helper `ll_fixed_setitem` (not the
    /// `_fast` helper), preceded by `hop.exception_is_here()`.
    #[test]
    fn fixed_size_list_setitem_negative_index_emits_direct_call_to_ll_fixed_setitem() {
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let list_repr: Arc<FixedSizeListRepr> = Arc::new(
            FixedSizeListRepr::new(&rtyper, signed_repr() as Arc<dyn Repr>)
                .expect("FixedSizeListRepr::new"),
        );
        let list_lltype = list_repr.lowleveltype().clone();
        let item_repr = list_repr.item_repr.clone();
        let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            None,
        )));
        let v_list = Variable::new();
        v_list.set_concretetype(Some(list_lltype));
        let v_idx = Variable::new();
        v_idx.set_concretetype(Some(LowLevelType::Signed));
        let v_item = Variable::new();
        v_item.set_concretetype(Some(LowLevelType::Signed));
        let v_result = Variable::new();
        v_result.set_concretetype(Some(LowLevelType::Void));
        let hop = HighLevelOp::new(
            rtyper.clone(),
            SpaceOperation::new(
                "setitem".to_string(),
                vec![
                    Hlvalue::Variable(v_list),
                    Hlvalue::Variable(v_idx),
                    Hlvalue::Variable(v_item),
                ],
                Hlvalue::Variable(v_result),
            ),
            Vec::new(),
            llops.clone(),
        );
        hop.args_v.borrow_mut().extend(hop.spaceop.args.clone());
        hop.args_s.borrow_mut().extend([
            SomeValue::List(SomeList::new(ListDef::new(
                None,
                SomeValue::Integer(SomeInteger::new(false, false)),
                /* mutated */ true,
                /* resized */ false,
            ))),
            SomeValue::Integer(SomeInteger::new(/* nonneg */ false, false)),
            SomeValue::Integer(SomeInteger::new(false, false)),
        ]);
        hop.args_r.borrow_mut().extend([
            Some(list_repr.clone() as Arc<dyn Repr>),
            Some(signed_repr() as Arc<dyn Repr>),
            Some(item_repr),
        ]);

        let result = list_repr
            .rtype_setitem(&hop)
            .unwrap_or_else(|err| panic!("list setitem neg: {err:?}"));
        assert!(result.is_some());
        let ops = llops.borrow();
        assert_eq!(ops.ops.len(), 1);
        assert_eq!(ops.ops[0].opname, "direct_call");
        assert!(
            ops._called_exception_is_here_or_cannot_occur,
            "rtype_setitem must call hop.exception_is_here()"
        );
        let Hlvalue::Constant(c) = &ops.ops[0].args[0] else {
            panic!("expected Constant funcptr as direct_call arg 0");
        };
        let dbg = format!("{:?}", c.value);
        assert!(
            dbg.contains("ll_fixed_setitem") && !dbg.contains("ll_fixed_setitem_fast"),
            "expected the neg helper 'll_fixed_setitem' (not '_fast') in {dbg}"
        );
    }

    /// rlist.py:247-267 nonneg + checkidx=False branch — `getitem` on a
    /// resized `ListRepr` lowers to a `direct_call` of `ll_getitem_fast`
    /// (the resized helper, distinct from `FixedSizeListRepr`'s
    /// `ll_fixed_getitem_fast`), preceded by `hop.exception_cannot_occur()`.
    #[test]
    fn resized_list_getitem_nonneg_emits_direct_call_to_ll_getitem_fast() {
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");

        let list_repr: Arc<ListRepr> = Arc::new(
            ListRepr::new(&rtyper, signed_repr() as Arc<dyn Repr>).expect("ListRepr::new"),
        );
        let list_lltype = list_repr.lowleveltype().clone();

        let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            None,
        )));
        let v_list = Variable::new();
        v_list.set_concretetype(Some(list_lltype));
        let v_idx = Variable::new();
        v_idx.set_concretetype(Some(LowLevelType::Signed));
        let v_result = Variable::new();
        v_result.set_concretetype(Some(LowLevelType::Signed));
        let hop = HighLevelOp::new(
            rtyper.clone(),
            SpaceOperation::new(
                "getitem".to_string(),
                vec![Hlvalue::Variable(v_list), Hlvalue::Variable(v_idx)],
                Hlvalue::Variable(v_result),
            ),
            Vec::new(),
            llops.clone(),
        );
        hop.args_v.borrow_mut().extend(hop.spaceop.args.clone());
        hop.args_s.borrow_mut().extend([
            SomeValue::List(SomeList::new(ListDef::new(
                None,
                SomeValue::Integer(SomeInteger::new(false, false)),
                /* mutated */ false,
                /* resized */ true,
            ))),
            SomeValue::Integer(SomeInteger::new(/* nonneg */ true, false)),
        ]);
        hop.args_r.borrow_mut().extend([
            Some(list_repr.clone() as Arc<dyn Repr>),
            Some(signed_repr() as Arc<dyn Repr>),
        ]);

        let result = list_repr
            .rtype_getitem(&hop)
            .unwrap_or_else(|err| panic!("resized list getitem nonneg: {err:?}"));
        assert!(matches!(result, Some(Hlvalue::Variable(_))));
        let ops = llops.borrow();
        assert_eq!(ops.ops.len(), 1);
        assert_eq!(ops.ops[0].opname, "direct_call");
        assert!(
            ops._called_exception_is_here_or_cannot_occur,
            "checkidx=False path must call hop.exception_cannot_occur()"
        );
        let Hlvalue::Constant(c) = &ops.ops[0].args[0] else {
            panic!("expected Constant funcptr as direct_call arg 0");
        };
        let dbg = format!("{:?}", c.value);
        assert!(
            dbg.contains("ll_getitem_fast"),
            "expected 'll_getitem_fast' in {dbg}"
        );
    }

    /// rlist.py nonneg + dum_nocheck branch — `setitem` on a
    /// resized `ListRepr` lowers to a `direct_call` of `ll_setitem_fast`
    /// (the resized helper, distinct from `FixedSizeListRepr`'s
    /// `ll_fixed_setitem_fast`), preceded by `hop.exception_is_here()`.
    #[test]
    fn resized_list_setitem_nonneg_emits_direct_call_to_ll_setitem_fast() {
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");

        let list_repr: Arc<ListRepr> = Arc::new(
            ListRepr::new(&rtyper, signed_repr() as Arc<dyn Repr>).expect("ListRepr::new"),
        );
        let list_lltype = list_repr.lowleveltype().clone();
        let item_repr = list_repr.item_repr.clone();

        let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            None,
        )));
        let v_list = Variable::new();
        v_list.set_concretetype(Some(list_lltype));
        let v_idx = Variable::new();
        v_idx.set_concretetype(Some(LowLevelType::Signed));
        let v_item = Variable::new();
        v_item.set_concretetype(Some(LowLevelType::Signed));
        let v_result = Variable::new();
        v_result.set_concretetype(Some(LowLevelType::Void));
        let hop = HighLevelOp::new(
            rtyper.clone(),
            SpaceOperation::new(
                "setitem".to_string(),
                vec![
                    Hlvalue::Variable(v_list),
                    Hlvalue::Variable(v_idx),
                    Hlvalue::Variable(v_item),
                ],
                Hlvalue::Variable(v_result),
            ),
            Vec::new(),
            llops.clone(),
        );
        hop.args_v.borrow_mut().extend(hop.spaceop.args.clone());
        hop.args_s.borrow_mut().extend([
            SomeValue::List(SomeList::new(ListDef::new(
                None,
                SomeValue::Integer(SomeInteger::new(false, false)),
                /* mutated */ true,
                /* resized */ true,
            ))),
            SomeValue::Integer(SomeInteger::new(/* nonneg */ true, false)),
            SomeValue::Integer(SomeInteger::new(false, false)),
        ]);
        hop.args_r.borrow_mut().extend([
            Some(list_repr.clone() as Arc<dyn Repr>),
            Some(signed_repr() as Arc<dyn Repr>),
            Some(item_repr),
        ]);

        let result = list_repr
            .rtype_setitem(&hop)
            .unwrap_or_else(|err| panic!("resized list setitem nonneg: {err:?}"));
        assert!(result.is_some());
        let ops = llops.borrow();
        assert_eq!(ops.ops.len(), 1);
        assert_eq!(ops.ops[0].opname, "direct_call");
        assert!(
            ops._called_exception_is_here_or_cannot_occur,
            "rtype_setitem must call hop.exception_is_here()"
        );
        let Hlvalue::Constant(c) = &ops.ops[0].args[0] else {
            panic!("expected Constant funcptr as direct_call arg 0");
        };
        let dbg = format!("{:?}", c.value);
        assert!(
            dbg.contains("ll_setitem_fast"),
            "expected 'll_setitem_fast' in {dbg}"
        );
    }

    /// The resized `ll_getitem_fast` helper body asserts
    /// `index < l.length` (`lltypesystem/rlist.py` `ll_getitem_fast`)
    /// then reads the `items` array out of the header:
    /// `getfield(l, "length")` → `int_lt` → `debug_assert` →
    /// `getfield(l, "items")` → `getarrayitem(items, index)`.
    #[test]
    fn build_ll_getitem_fast_helper_reads_items_then_getarrayitem() {
        let rtyper = fresh_rtyper();
        let repr = ListRepr::new(&rtyper, signed_repr() as Arc<dyn Repr>).expect("ListRepr::new");
        let pygraph = build_ll_getitem_fast_helper_graph(
            "ll_getitem_fast",
            repr.lowleveltype().clone(),
            LowLevelType::Signed,
        )
        .expect("build_ll_getitem_fast_helper_graph");
        let graph = pygraph.graph.borrow();
        let ops: Vec<_> = graph
            .startblock
            .borrow()
            .operations
            .iter()
            .map(|op| op.opname.clone())
            .collect();
        assert_eq!(
            ops,
            vec![
                "getfield",
                "int_lt",
                "debug_assert",
                "getfield",
                "getarrayitem"
            ]
        );
    }

    /// The resized `ll_setitem_fast` helper body reads the `items` array
    /// out of the `length`/`items` header struct before storing:
    /// `getfield(l, "items")` → `setarrayitem(items, index, item)`.
    #[test]
    fn build_ll_setitem_fast_helper_reads_items_then_setarrayitem() {
        let rtyper = fresh_rtyper();
        let repr = ListRepr::new(&rtyper, signed_repr() as Arc<dyn Repr>).expect("ListRepr::new");
        let pygraph = build_ll_setitem_fast_helper_graph(
            "ll_setitem_fast",
            repr.lowleveltype().clone(),
            LowLevelType::Signed,
        )
        .expect("build_ll_setitem_fast_helper_graph");
        let graph = pygraph.graph.borrow();
        let ops: Vec<_> = graph
            .startblock
            .borrow()
            .operations
            .iter()
            .map(|op| op.opname.clone())
            .collect();
        assert_eq!(
            ops,
            vec![
                "getfield",
                "int_lt",
                "debug_assert",
                "getfield",
                "setarrayitem"
            ]
        );
    }

    /// `slice.reverse()` rtypes through `rtype_method("reverse")` to a
    /// `direct_call(ll_reverse, v_lst)` (`rlist.py`); `reverse`
    /// returns `None` (void), and the path calls
    /// `hop.exception_cannot_occur()`.
    #[test]
    fn fixed_size_list_reverse_emits_direct_call_to_ll_reverse() {
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let list_repr: Arc<FixedSizeListRepr> = Arc::new(
            FixedSizeListRepr::new(&rtyper, signed_repr() as Arc<dyn Repr>)
                .expect("FixedSizeListRepr::new"),
        );
        let list_lltype = list_repr.lowleveltype().clone();
        let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            None,
        )));
        let v_list = Variable::new();
        v_list.set_concretetype(Some(list_lltype));
        let v_result = Variable::new();
        v_result.set_concretetype(Some(LowLevelType::Void));
        let hop = HighLevelOp::new(
            rtyper.clone(),
            SpaceOperation::new(
                "simple_call".to_string(),
                vec![Hlvalue::Variable(v_list)],
                Hlvalue::Variable(v_result),
            ),
            Vec::new(),
            llops.clone(),
        );
        hop.args_v.borrow_mut().extend(hop.spaceop.args.clone());
        hop.args_s
            .borrow_mut()
            .extend([SomeValue::List(SomeList::new(ListDef::new(
                None,
                SomeValue::Integer(SomeInteger::new(false, false)),
                /* mutated */ true,
                /* resized */ false,
            )))]);
        hop.args_r
            .borrow_mut()
            .extend([Some(list_repr.clone() as Arc<dyn Repr>)]);

        let result = list_repr
            .rtype_method("reverse", &hop)
            .unwrap_or_else(|err| panic!("list reverse: {err:?}"));
        assert!(result.is_some());
        let ops = llops.borrow();
        assert_eq!(ops.ops.len(), 1);
        assert_eq!(ops.ops[0].opname, "direct_call");
        assert!(
            ops._called_exception_is_here_or_cannot_occur,
            "rtype_method_reverse must call hop.exception_cannot_occur()"
        );
        let Hlvalue::Constant(c) = &ops.ops[0].args[0] else {
            panic!("expected Constant funcptr as direct_call arg 0");
        };
        let dbg = format!("{:?}", c.value);
        assert!(dbg.contains("ll_reverse"), "expected 'll_reverse' in {dbg}");
    }

    /// An unknown method name surfaces a `TyperError` so the subject stays
    /// on the legacy walker rather than miscompiling.
    #[test]
    fn fixed_size_list_unknown_method_is_deferred() {
        let rtyper = fresh_rtyper_live();
        let list_repr: Arc<FixedSizeListRepr> = Arc::new(
            FixedSizeListRepr::new(&rtyper, signed_repr() as Arc<dyn Repr>)
                .expect("FixedSizeListRepr::new"),
        );
        let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            None,
        )));
        let v_list = Variable::new();
        v_list.set_concretetype(Some(list_repr.lowleveltype().clone()));
        let v_result = Variable::new();
        v_result.set_concretetype(Some(LowLevelType::Void));
        let hop = HighLevelOp::new(
            rtyper.clone(),
            SpaceOperation::new(
                "simple_call".to_string(),
                vec![Hlvalue::Variable(v_list)],
                Hlvalue::Variable(v_result),
            ),
            Vec::new(),
            llops,
        );
        hop.args_v.borrow_mut().extend(hop.spaceop.args.clone());
        hop.args_r
            .borrow_mut()
            .extend([Some(list_repr.clone() as Arc<dyn Repr>)]);
        assert!(list_repr.rtype_method("sort", &hop).is_err());
    }

    #[test]
    fn runtime_helper_surface_is_explicitly_deferred() {
        let _iter = AbstractListIteratorRepr;

        let err = ll_append().expect_err("runtime helper deferred");
        assert!(err.is_missing_rtype_operation());
        assert!(err.to_string().contains("ll_append"));

        let err = ll_listsetslice().expect_err("runtime helper deferred");
        assert!(err.is_missing_rtype_operation());
        assert!(err.to_string().contains("ll_listsetslice"));
    }

    /// The `ll_reverse` helper is a four-block swap loop: `startblock`
    /// (`getarraysize` + `int_sub`) → `block_loop_cond` (`int_lt`) →
    /// `block_loop_body` (two `getarrayitem` reads BEFORE two `setarrayitem`
    /// writes, then `int_add` / `int_sub`) → back to the cond block.
    #[test]
    fn build_ll_reverse_helper_has_swap_loop_blocks() {
        let rtyper = fresh_rtyper();
        let repr = FixedSizeListRepr::new(&rtyper, signed_repr() as Arc<dyn Repr>)
            .expect("FixedSizeListRepr::new");
        let pygraph = build_ll_reverse_helper_graph(
            "ll_reverse",
            repr.lowleveltype().clone(),
            LowLevelType::Signed,
        )
        .expect("build_ll_reverse_helper_graph");
        let graph = pygraph.graph.borrow();
        let block_op_seqs: Vec<Vec<String>> = graph
            .iterblocks()
            .iter()
            .map(|b| {
                b.borrow()
                    .operations
                    .iter()
                    .map(|op| op.opname.clone())
                    .collect()
            })
            .collect();
        // The startblock signature distinguishes reverse from get/setitem.
        assert!(
            block_op_seqs.contains(&vec!["getarraysize".to_string(), "int_sub".to_string()]),
            "startblock must be getarraysize + int_sub, got {block_op_seqs:?}"
        );
        // The loop-condition block.
        assert!(
            block_op_seqs.contains(&vec!["int_lt".to_string()]),
            "expected an int_lt condition block, got {block_op_seqs:?}"
        );
        // The swap body: both reads precede both writes, then the two steps.
        assert!(
            block_op_seqs.contains(&vec![
                "getarrayitem".to_string(),
                "getarrayitem".to_string(),
                "setarrayitem".to_string(),
                "setarrayitem".to_string(),
                "int_add".to_string(),
                "int_sub".to_string(),
            ]),
            "expected the read-both-before-write swap body, got {block_op_seqs:?}"
        );
    }

    /// The resized [`ListRepr`] inherits `reverse` from the common base
    /// (`rlist.py:138-143`); it rtypes through `rtype_method("reverse")` to a
    /// `direct_call(ll_reverse, v_lst)` just like `FixedSizeListRepr`, and the
    /// path calls `hop.exception_cannot_occur()`.
    #[test]
    fn resized_list_reverse_emits_direct_call_to_ll_reverse() {
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let list_repr: Arc<ListRepr> = Arc::new(
            ListRepr::new(&rtyper, signed_repr() as Arc<dyn Repr>).expect("ListRepr::new"),
        );
        let list_lltype = list_repr.lowleveltype().clone();
        let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            None,
        )));
        let v_list = Variable::new();
        v_list.set_concretetype(Some(list_lltype));
        let v_result = Variable::new();
        v_result.set_concretetype(Some(LowLevelType::Void));
        let hop = HighLevelOp::new(
            rtyper.clone(),
            SpaceOperation::new(
                "simple_call".to_string(),
                vec![Hlvalue::Variable(v_list)],
                Hlvalue::Variable(v_result),
            ),
            Vec::new(),
            llops.clone(),
        );
        hop.args_v.borrow_mut().extend(hop.spaceop.args.clone());
        hop.args_s
            .borrow_mut()
            .extend([SomeValue::List(SomeList::new(ListDef::new(
                None,
                SomeValue::Integer(SomeInteger::new(false, false)),
                /* mutated */ true,
                /* resized */ true,
            )))]);
        hop.args_r
            .borrow_mut()
            .extend([Some(list_repr.clone() as Arc<dyn Repr>)]);

        let result = list_repr
            .rtype_method("reverse", &hop)
            .unwrap_or_else(|err| panic!("resized list reverse: {err:?}"));
        assert!(result.is_some());
        let ops = llops.borrow();
        assert_eq!(ops.ops.len(), 1);
        assert_eq!(ops.ops[0].opname, "direct_call");
        assert!(
            ops._called_exception_is_here_or_cannot_occur,
            "rtype_method_reverse must call hop.exception_cannot_occur()"
        );
        let Hlvalue::Constant(c) = &ops.ops[0].args[0] else {
            panic!("expected Constant funcptr as direct_call arg 0");
        };
        let dbg = format!("{:?}", c.value);
        assert!(dbg.contains("ll_reverse"), "expected 'll_reverse' in {dbg}");
    }

    /// The resized `ll_reverse` is the same four-block swap loop as the
    /// fixed-size one, but the startblock reads `length` via `getfield`
    /// (vs `getarraysize`) and every element access reads the `items` array
    /// out of the struct header first (`getfield` before each
    /// `getarrayitem` / `setarrayitem`).
    #[test]
    fn build_ll_reverse_resized_helper_has_swap_loop_blocks() {
        let rtyper = fresh_rtyper();
        let repr = ListRepr::new(&rtyper, signed_repr() as Arc<dyn Repr>).expect("ListRepr::new");
        let pygraph = build_ll_reverse_resized_helper_graph(
            "ll_reverse",
            repr.lowleveltype().clone(),
            LowLevelType::Signed,
        )
        .expect("build_ll_reverse_resized_helper_graph");
        let graph = pygraph.graph.borrow();
        let block_op_seqs: Vec<Vec<String>> = graph
            .iterblocks()
            .iter()
            .map(|b| {
                b.borrow()
                    .operations
                    .iter()
                    .map(|op| op.opname.clone())
                    .collect()
            })
            .collect();
        // The resized startblock reads `length` from the struct header.
        assert!(
            block_op_seqs.contains(&vec!["getfield".to_string(), "int_sub".to_string()]),
            "startblock must be getfield + int_sub, got {block_op_seqs:?}"
        );
        assert!(
            block_op_seqs.contains(&vec!["int_lt".to_string()]),
            "expected an int_lt condition block, got {block_op_seqs:?}"
        );
        // The swap body reads `items` (getfield) before each array op; both
        // reads precede both writes, then the two index steps.
        assert!(
            block_op_seqs.contains(&vec![
                "getfield".to_string(),
                "getarrayitem".to_string(),
                "getfield".to_string(),
                "getarrayitem".to_string(),
                "getfield".to_string(),
                "setarrayitem".to_string(),
                "getfield".to_string(),
                "setarrayitem".to_string(),
                "int_add".to_string(),
                "int_sub".to_string(),
            ]),
            "expected the items-indirected swap body, got {block_op_seqs:?}"
        );
    }

    /// Count the outgoing links across all reachable blocks of `pygraph`
    /// whose target is `graph.exceptblock` (the IndexError-raising arms).
    fn count_links_to_exceptblock(pygraph: &PyGraph) -> usize {
        let graph = pygraph.graph.borrow();
        graph
            .iterblocks()
            .iter()
            .flat_map(|b| b.borrow().exits.clone())
            .filter(|link| {
                link.borrow()
                    .target
                    .as_ref()
                    .is_some_and(|t| std::rc::Rc::ptr_eq(t, &graph.exceptblock))
            })
            .count()
    }

    fn block_op_sequences(pygraph: &PyGraph) -> Vec<Vec<String>> {
        pygraph
            .graph
            .borrow()
            .iterblocks()
            .iter()
            .map(|b| {
                b.borrow()
                    .operations
                    .iter()
                    .map(|op| op.opname.clone())
                    .collect()
            })
            .collect()
    }

    /// rlist.py checked `ll_getitem` (`dum_checkidx`, negative index
    /// folded in) lowers to the unsigned-window test `r_uint(index) >=
    /// r_uint(length)`: the start reads length (`getarraysize` on the
    /// `FixedSizeListRepr` receiver), casts index/length to unsigned and
    /// `uint_ge`-branches; the fixup block does `uint_add`, a second `uint_ge`
    /// raising IndexError, and `intmask` (`cast_uint_to_int`) feeding the
    /// `direct_call` dispatch.  Only the post-add bound check raises (one link
    /// to exceptblock); the common `0 <= index < length` case falls through.
    #[test]
    fn build_ll_list_getitem_checked_helper_fixed_has_window_checks() {
        // Keep `ann` alive for the duration: building the inner
        // `ll_*_getitem_fast` sub-helper annotates it through the typer's
        // weak annotator reference.
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let repr = FixedSizeListRepr::new(&rtyper, signed_repr() as Arc<dyn Repr>)
            .expect("FixedSizeListRepr::new");
        let pygraph = build_ll_list_getitem_checked_helper_graph(
            &rtyper,
            ListLayout::Fixed,
            "ll_fixed_getitem_checked",
            /* foldable */ false,
            repr.lowleveltype().clone(),
            LowLevelType::Signed,
        )
        .expect("build_ll_list_getitem_checked_helper_graph");
        let seqs = block_op_sequences(&pygraph);
        assert!(
            seqs.contains(&vec![
                "getarraysize".to_string(),
                "cast_int_to_uint".to_string(),
                "cast_int_to_uint".to_string(),
                "uint_ge".to_string(),
            ]),
            "start must read length (getarraysize), cast to unsigned, then uint_ge, got {seqs:?}"
        );
        assert!(
            seqs.contains(&vec![
                "uint_add".to_string(),
                "uint_ge".to_string(),
                "cast_uint_to_int".to_string(),
            ]),
            "expected a uint_add/uint_ge/cast_uint_to_int fixup block, got {seqs:?}"
        );
        assert!(
            seqs.contains(&vec!["direct_call".to_string()]),
            "expected a direct_call dispatch block, got {seqs:?}"
        );
        assert_eq!(
            count_links_to_exceptblock(&pygraph),
            1,
            "only the post-add bound check raises IndexError"
        );
    }

    /// rlist.py:737-742 checked `ll_setitem` for the resized [`ListRepr`]: the
    /// length read is `getfield(l, "length")` (struct header) not
    /// `getarraysize`, the unsigned-window test then casts/`uint_ge`-branches
    /// and the fixup block (`uint_add`/`uint_ge`/`cast_uint_to_int`) threads the
    /// `item` operand through to a `direct_call` of `ll_setitem_fast`; only the
    /// post-add bound check raises IndexError.
    #[test]
    fn build_ll_list_setitem_checked_helper_resized_reads_length_via_getfield() {
        // Keep `ann` alive (see the getitem-checked test above).
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let repr = ListRepr::new(&rtyper, signed_repr() as Arc<dyn Repr>).expect("ListRepr::new");
        let pygraph = build_ll_list_setitem_checked_helper_graph(
            &rtyper,
            ListLayout::Resized,
            "ll_setitem_checked",
            repr.lowleveltype().clone(),
            LowLevelType::Signed,
        )
        .expect("build_ll_list_setitem_checked_helper_graph");
        let seqs = block_op_sequences(&pygraph);
        assert!(
            seqs.contains(&vec![
                "getfield".to_string(),
                "cast_int_to_uint".to_string(),
                "cast_int_to_uint".to_string(),
                "uint_ge".to_string(),
            ]),
            "resized start must read length (getfield), cast to unsigned, then uint_ge, got {seqs:?}"
        );
        assert!(
            seqs.contains(&vec![
                "uint_add".to_string(),
                "uint_ge".to_string(),
                "cast_uint_to_int".to_string(),
            ]),
            "expected a uint_add/uint_ge/cast_uint_to_int fixup block, got {seqs:?}"
        );
        assert!(
            seqs.contains(&vec!["direct_call".to_string()]),
            "expected a direct_call dispatch block, got {seqs:?}"
        );
        assert_eq!(
            count_links_to_exceptblock(&pygraph),
            1,
            "only the post-add bound check raises IndexError"
        );
    }

    /// `ListIteratorRepr`'s lowleveltype is `Ptr(GcStruct("listiter",
    /// ("list", LIST), ("index", Signed)))` (`lltypesystem/rlist.py`).
    #[test]
    fn list_iterator_repr_lltype_is_ptr_gcstruct_list_index() {
        let rtyper = fresh_rtyper();
        let r_list = FixedSizeListRepr::new(&rtyper, signed_repr() as Arc<dyn Repr>)
            .expect("FixedSizeListRepr::new");
        let r_iter = ListIteratorRepr::new(
            r_list.lowleveltype().clone(),
            signed_repr() as Arc<dyn Repr>,
            signed_repr() as Arc<dyn Repr>,
            true,
            false,
        )
        .expect("ListIteratorRepr::new");
        assert_eq!(r_iter.class_name(), "ListIteratorRepr");
        assert_eq!(r_iter.repr_class_id(), ReprClassId::ListIteratorRepr);

        let LowLevelType::Ptr(ptr) = r_iter.lowleveltype() else {
            panic!("ListIteratorRepr lltype must be a Ptr");
        };
        let PtrTarget::Struct(body) = &ptr.TO else {
            panic!("ListIteratorRepr Ptr target must be a Struct");
        };
        assert_eq!(body._name, "listiter");
        assert_eq!(body._flds.get("index"), Some(&LowLevelType::Signed));
        // the `list` field carries the list repr's own lowleveltype.
        assert_eq!(body._flds.get("list"), Some(r_list.lowleveltype()));
    }

    /// `SomeIterator(SomeList)` routes through `SomeIterator.rtyper_makerepr`
    /// → `r_container.make_iterator_repr()` → `ListIteratorRepr`
    /// (`rmodel.py`).
    #[test]
    fn makerepr_somelist_iterator_routes_to_list_iterator_repr() {
        let rtyper = fresh_rtyper_live();
        let ldef = ListDef::new(
            None,
            SomeValue::Integer(SomeInteger::new(false, false)),
            false,
            false,
        );
        let s_list = SomeValue::List(SomeList::new(ldef));
        let s_iter =
            SomeValue::Iterator(crate::annotator::model::SomeIterator::new(s_list, vec![]));
        let repr = rtyper_makerepr(&s_iter, &rtyper).expect("rtyper_makerepr list iterator");
        assert_eq!(repr.class_name(), "ListIteratorRepr");
        assert_eq!(repr.repr_class_id(), ReprClassId::ListIteratorRepr);
    }

    /// `ReversedListIteratorRepr`'s lowleveltype is
    /// `Ptr(GcStruct("revlistiter", ("list", LIST), ("index", Signed)))`
    /// (`lltypesystem/rlist.py`).
    #[test]
    fn reversed_list_iterator_repr_lltype_is_ptr_gcstruct_revlistiter() {
        let rtyper = fresh_rtyper();
        let r_list = FixedSizeListRepr::new(&rtyper, signed_repr() as Arc<dyn Repr>)
            .expect("FixedSizeListRepr::new");
        let r_iter = ReversedListIteratorRepr::new(
            r_list.lowleveltype().clone(),
            signed_repr() as Arc<dyn Repr>,
            signed_repr() as Arc<dyn Repr>,
            true,
        )
        .expect("ReversedListIteratorRepr::new");
        assert_eq!(r_iter.class_name(), "ReversedListIteratorRepr");
        assert_eq!(
            r_iter.repr_class_id(),
            ReprClassId::ReversedListIteratorRepr
        );

        let LowLevelType::Ptr(ptr) = r_iter.lowleveltype() else {
            panic!("ReversedListIteratorRepr lltype must be a Ptr");
        };
        let PtrTarget::Struct(body) = &ptr.TO else {
            panic!("ReversedListIteratorRepr Ptr target must be a Struct");
        };
        assert_eq!(body._name, "revlistiter");
        assert_eq!(body._flds.get("index"), Some(&LowLevelType::Signed));
        assert_eq!(body._flds.get("list"), Some(r_list.lowleveltype()));
    }

    /// `SomeIterator(SomeList, variant=("reversed",))` routes through
    /// `SomeIterator.rtyper_makerepr` → `r_container.make_iterator_repr(*variant)`
    /// → `ReversedListIteratorRepr` (`rmodel.py`, `lltypesystem/rlist.py`
    /// `BaseListRepr.make_iterator_repr`).
    #[test]
    fn makerepr_somelist_reversed_iterator_routes_to_reversed_list_iterator_repr() {
        let rtyper = fresh_rtyper_live();
        let ldef = ListDef::new(
            None,
            SomeValue::Integer(SomeInteger::new(false, false)),
            false,
            false,
        );
        let s_list = SomeValue::List(SomeList::new(ldef));
        let s_iter = SomeValue::Iterator(crate::annotator::model::SomeIterator::new(
            s_list,
            vec!["reversed".to_string()],
        ));
        let repr =
            rtyper_makerepr(&s_iter, &rtyper).expect("rtyper_makerepr reversed list iterator");
        assert_eq!(repr.class_name(), "ReversedListIteratorRepr");
        assert_eq!(repr.repr_class_id(), ReprClassId::ReversedListIteratorRepr);
    }

    /// `BaseListRepr.make_iterator_repr(("reversed",))` mints
    /// `ReversedListIteratorRepr`; any other nonempty variant is
    /// `TyperError` (`lltypesystem/rlist.py`).
    #[test]
    fn make_iterator_repr_dispatches_reversed_and_rejects_unknown_variants() {
        let rtyper = fresh_rtyper();
        let r_list = FixedSizeListRepr::new(&rtyper, signed_repr() as Arc<dyn Repr>)
            .expect("FixedSizeListRepr::new");
        let reversed = r_list
            .make_iterator_repr(&["reversed".to_string()], false)
            .expect("reversed variant");
        assert_eq!(reversed.class_name(), "ReversedListIteratorRepr");

        let r_resized =
            ListRepr::new(&rtyper, signed_repr() as Arc<dyn Repr>).expect("ListRepr::new");
        let reversed_resized = r_resized
            .make_iterator_repr(&["reversed".to_string()], false)
            .expect("resized reversed variant");
        assert_eq!(reversed_resized.class_name(), "ReversedListIteratorRepr");

        let err = r_list
            .make_iterator_repr(&["keys".to_string()], false)
            .expect_err("unknown list iterator variant");
        assert!(
            err.to_string()
                .contains("unsupported [\"keys\"] iterator over a list"),
            "unexpected error: {err}"
        );
    }

    /// `ll_revlistiter` body is `malloc(revlistiter)` → `setfield(list)` →
    /// `ll_length` → `int_sub(len, 1)` → `setfield(index)` (`lltypesystem/rlist.py`).
    #[test]
    fn build_ll_revlistiter_helper_emits_malloc_length_minus_one() {
        let rtyper = fresh_rtyper();
        let r_list = FixedSizeListRepr::new(&rtyper, signed_repr() as Arc<dyn Repr>)
            .expect("FixedSizeListRepr::new");
        let r_iter = ReversedListIteratorRepr::new(
            r_list.lowleveltype().clone(),
            signed_repr() as Arc<dyn Repr>,
            signed_repr() as Arc<dyn Repr>,
            true,
        )
        .expect("ReversedListIteratorRepr::new");
        let pygraph = build_ll_revlistiter_helper_graph(
            "ll_revlistiter",
            r_list.lowleveltype().clone(),
            r_iter.lowleveltype().clone(),
            true,
            "length",
        )
        .expect("build_ll_revlistiter_helper_graph");
        let graph = pygraph.graph.borrow();
        let ops: Vec<_> = graph
            .startblock
            .borrow()
            .operations
            .iter()
            .map(|op| op.opname.clone())
            .collect();
        assert_eq!(
            ops,
            vec!["malloc", "setfield", "getarraysize", "int_sub", "setfield"]
        );
    }

    /// `ll_revlistnext` bounds-checks `index < 0` and raises StopIteration
    /// (`lltypesystem/rlist.py`).
    #[test]
    fn build_ll_revlistnext_helper_raises_on_negative_index() {
        let rtyper = fresh_rtyper_live();
        let r_list = FixedSizeListRepr::new(&rtyper, signed_repr() as Arc<dyn Repr>)
            .expect("FixedSizeListRepr::new");
        let r_iter = ReversedListIteratorRepr::new(
            r_list.lowleveltype().clone(),
            signed_repr() as Arc<dyn Repr>,
            signed_repr() as Arc<dyn Repr>,
            true,
        )
        .expect("ReversedListIteratorRepr::new");
        let pygraph = build_ll_revlistnext_helper_graph(
            "ll_revlistnext",
            r_iter.lowleveltype().clone(),
            r_list.lowleveltype().clone(),
            LowLevelType::Signed,
            true,
            "items",
        )
        .expect("build_ll_revlistnext_helper_graph");
        let graph = pygraph.graph.borrow();
        let start_ops: Vec<_> = graph
            .startblock
            .borrow()
            .operations
            .iter()
            .map(|op| op.opname.clone())
            .collect();
        assert_eq!(start_ops, vec!["getfield", "getfield", "int_lt"]);
        let start = graph.startblock.borrow();
        assert_eq!(start.exits.len(), 2);
        drop(start);
        assert_eq!(
            count_links_to_exceptblock(&pygraph),
            1,
            "index < 0 must raise StopIteration"
        );
    }

    /// Production annotate → rtype path: a graph `next(reversed(lst))` does
    /// not hand-build `ReversedListIteratorRepr`; `SomeIterator.rtyper_makerepr`
    /// forwards the `"reversed"` variant and `rtype_builtin_reversed` calls
    /// `newiter`.
    #[test]
    fn annotate_and_rtype_reversed_list_iterates_via_revlist_helpers() {
        use std::cell::RefCell;

        use crate::flowspace::model::{
            BlockRefExt, ConstValue, Constant, HOST_ENV, Hlvalue, Link, SpaceOperation,
        };
        use crate::translator::translator::TranslationContext;

        let translator = TranslationContext::new();
        let v_lst = Variable::named("lst");
        let startblock = Block::shared(vec![Hlvalue::Variable(v_lst.clone())]);
        let reversed = HOST_ENV
            .lookup_builtin("reversed")
            .expect("HOST_ENV missing builtin reversed");
        let v_it = Variable::named("it");
        let v_x = Variable::named("x");
        let v_ret = Variable::named("ret");
        startblock.borrow_mut().operations.push(SpaceOperation::new(
            "simple_call",
            vec![
                Hlvalue::Constant(Constant::new(ConstValue::HostObject(reversed))),
                Hlvalue::Variable(v_lst.clone()),
            ],
            Hlvalue::Variable(v_it.clone()),
        ));
        startblock.borrow_mut().operations.push(SpaceOperation::new(
            "next",
            vec![Hlvalue::Variable(v_it)],
            Hlvalue::Variable(v_x.clone()),
        ));
        let graph = Rc::new(RefCell::new(FunctionGraph::with_return_var(
            "reversed_next",
            startblock.clone(),
            Hlvalue::Variable(v_ret),
        )));
        startblock.closeblock(vec![
            Link::new(
                vec![Hlvalue::Variable(v_x)],
                Some(graph.borrow().returnblock.clone()),
                None,
            )
            .into_ref(),
        ]);
        translator.graphs.borrow_mut().push(Rc::clone(&graph));
        let ann = RPythonAnnotator::new(Some(translator), None, None, false);
        let ldef = ListDef::new(
            Some(ann.bookkeeper.clone()),
            SomeValue::Integer(SomeInteger::new(false, false)),
            false,
            false,
        );
        let s_list = SomeValue::List(SomeList::new(ldef));
        let annotated = ann
            .build_graph_types(&graph, &[Some(s_list)], true)
            .expect("annotate reversed(list)");
        assert!(
            matches!(annotated, Some(SomeValue::Integer(_))),
            "next(reversed(lst)) must annotate as the list element, got {annotated:?}"
        );

        let rtyper = Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata");
        rtyper
            .specialize(true)
            .expect("rtype reversed(list) through annotate → specialize");

        let callees = direct_call_callees(&graph.borrow());
        let names: Vec<&str> = callees.iter().map(|(_, name)| name.as_str()).collect();
        assert!(
            names.iter().any(|n| n.contains("ll_revlistiter")),
            "reversed(lst) must lower through ll_revlistiter, got {names:?}"
        );
        assert!(
            names.iter().any(|n| n.contains("ll_revlistnext")),
            "next(reversed(lst)) must lower through ll_revlistnext, got {names:?}"
        );
    }

    /// `ll_listiter` body is `malloc(listiter)` → `setfield(iter, "list",
    /// lst)` → `setfield(iter, "index", 0)` (`lltypesystem/rlist.py`).
    #[test]
    fn build_ll_listiter_helper_emits_malloc_then_two_setfields() {
        let rtyper = fresh_rtyper();
        let r_list = FixedSizeListRepr::new(&rtyper, signed_repr() as Arc<dyn Repr>)
            .expect("FixedSizeListRepr::new");
        let r_iter = ListIteratorRepr::new(
            r_list.lowleveltype().clone(),
            signed_repr() as Arc<dyn Repr>,
            signed_repr() as Arc<dyn Repr>,
            true,
            false,
        )
        .expect("ListIteratorRepr::new");
        let pygraph = build_ll_listiter_helper_graph(
            "ll_listiter",
            r_list.lowleveltype().clone(),
            r_iter.lowleveltype().clone(),
        )
        .expect("build_ll_listiter_helper_graph");
        let graph = pygraph.graph.borrow();
        let ops: Vec<_> = graph
            .startblock
            .borrow()
            .operations
            .iter()
            .map(|op| op.opname.clone())
            .collect();
        assert_eq!(ops, vec!["malloc", "setfield", "setfield"]);
    }

    /// `iter(list)` rtypes through the default `Repr.rtype_iter`
    /// (`make_iterator_repr().newiter(hop)`) to a `direct_call(ll_listiter,
    /// v_lst)` (`rmodel.py` + `rlist.py:439-442`).  allow-line-citation
    #[test]
    fn fixed_size_list_iter_emits_direct_call_to_ll_listiter() {
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");

        let list_repr: Arc<FixedSizeListRepr> = Arc::new(
            FixedSizeListRepr::new(&rtyper, signed_repr() as Arc<dyn Repr>)
                .expect("FixedSizeListRepr::new"),
        );
        let list_lltype = list_repr.lowleveltype().clone();
        let iter_lltype = ListIteratorRepr::new(
            list_lltype.clone(),
            signed_repr() as Arc<dyn Repr>,
            signed_repr() as Arc<dyn Repr>,
            true,
            false,
        )
        .expect("ListIteratorRepr::new")
        .lowleveltype()
        .clone();

        let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            None,
        )));
        let v_list = Variable::new();
        v_list.set_concretetype(Some(list_lltype));
        let v_result = Variable::new();
        v_result.set_concretetype(Some(iter_lltype));
        let hop = HighLevelOp::new(
            rtyper.clone(),
            SpaceOperation::new(
                "iter".to_string(),
                vec![Hlvalue::Variable(v_list)],
                Hlvalue::Variable(v_result),
            ),
            Vec::new(),
            llops.clone(),
        );
        hop.args_v.borrow_mut().extend(hop.spaceop.args.clone());
        hop.args_s
            .borrow_mut()
            .push(SomeValue::List(SomeList::new(ListDef::new(
                None,
                SomeValue::Integer(SomeInteger::new(false, false)),
                false,
                false,
            ))));
        hop.args_r
            .borrow_mut()
            .push(Some(list_repr.clone() as Arc<dyn Repr>));

        let result = list_repr
            .rtype_iter(&hop)
            .unwrap_or_else(|err| panic!("list iter: {err:?}"));
        assert!(matches!(result, Some(Hlvalue::Variable(_))));
        let ops = llops.borrow();
        assert_eq!(ops.ops.len(), 1);
        assert_eq!(ops.ops[0].opname, "direct_call");
        let Hlvalue::Constant(c) = &ops.ops[0].args[0] else {
            panic!("expected Constant funcptr as direct_call arg 0");
        };
        let dbg = format!("{:?}", c.value);
        assert!(
            dbg.contains("ll_listiter"),
            "expected 'll_listiter' in {dbg}"
        );
    }

    /// `ll_listnext` over a fixed list: startblock bounds-checks via
    /// `getfield`/`getfield`/`getarraysize`/`int_lt` and the continue block
    /// `int_add`/`setfield`/`getarrayitem` (`lltypesystem/rlist.py`).
    /// The out-of-bounds exit links to the graph's `exceptblock`.
    #[test]
    fn build_ll_listnext_helper_fixed_bounds_checks_and_getarrayitem() {
        let rtyper = fresh_rtyper_live();
        let r_list = FixedSizeListRepr::new(&rtyper, signed_repr() as Arc<dyn Repr>)
            .expect("FixedSizeListRepr::new");
        let r_iter = ListIteratorRepr::new(
            r_list.lowleveltype().clone(),
            signed_repr() as Arc<dyn Repr>,
            signed_repr() as Arc<dyn Repr>,
            true,
            false,
        )
        .expect("ListIteratorRepr::new");
        let pygraph = build_ll_listnext_helper_graph(
            "ll_listnext",
            r_iter.lowleveltype().clone(),
            r_list.lowleveltype().clone(),
            LowLevelType::Signed,
            true,
            false,
            "length",
            "items",
        )
        .expect("build_ll_listnext_helper_graph");
        let graph = pygraph.graph.borrow();
        let start_ops: Vec<_> = graph
            .startblock
            .borrow()
            .operations
            .iter()
            .map(|op| op.opname.clone())
            .collect();
        assert_eq!(
            start_ops,
            vec!["getfield", "getfield", "getarraysize", "int_lt"]
        );
        // startblock branches on the bounds-check; one exit raises via the
        // graph's exceptblock.
        let start = graph.startblock.borrow();
        assert!(start.exitswitch.is_some(), "bounds-check exitswitch");
        let except_key = crate::flowspace::model::BlockKey::of(&graph.exceptblock);
        let raises = start.exits.iter().any(|lnk| {
            lnk.borrow()
                .target
                .as_ref()
                .is_some_and(|t| crate::flowspace::model::BlockKey::of(t) == except_key)
        });
        assert!(
            raises,
            "one startblock exit must link to exceptblock (raise StopIteration)"
        );
        // the non-raising exit's continue block reads the element.
        let cont_ops: Vec<Vec<String>> = graph
            .iterblocks()
            .iter()
            .map(|b| {
                b.borrow()
                    .operations
                    .iter()
                    .map(|op| op.opname.clone())
                    .collect()
            })
            .collect();
        assert!(
            cont_ops.iter().any(|seq| seq
                == &vec![
                    "int_add".to_string(),
                    "setfield".to_string(),
                    "getarrayitem".to_string()
                ]),
            "continue block must int_add/setfield/getarrayitem, got {cont_ops:?}"
        );
    }

    /// `ll_listnext_foldable` over an unmutated fixed list reads the element via
    /// the PURE `getarrayitem_pure` (`lltypesystem/rlist.py` →
    /// `ll_getitem_foldable_nonneg`), so the trace optimizer can fold / CSE the
    /// load across iterations.
    #[test]
    fn build_ll_listnext_foldable_helper_emits_getarrayitem_pure() {
        let rtyper = fresh_rtyper_live();
        let r_list = FixedSizeListRepr::new(&rtyper, signed_repr() as Arc<dyn Repr>)
            .expect("FixedSizeListRepr::new");
        let r_iter = ListIteratorRepr::new(
            r_list.lowleveltype().clone(),
            signed_repr() as Arc<dyn Repr>,
            signed_repr() as Arc<dyn Repr>,
            true,
            true,
        )
        .expect("ListIteratorRepr::new");
        let pygraph = build_ll_listnext_helper_graph(
            "ll_listnext_foldable",
            r_iter.lowleveltype().clone(),
            r_list.lowleveltype().clone(),
            LowLevelType::Signed,
            true,
            true,
            "length",
            "items",
        )
        .expect("build_ll_listnext_helper_graph");
        let graph = pygraph.graph.borrow();
        let cont_ops: Vec<Vec<String>> = graph
            .iterblocks()
            .iter()
            .map(|b| {
                b.borrow()
                    .operations
                    .iter()
                    .map(|op| op.opname.clone())
                    .collect()
            })
            .collect();
        assert!(
            cont_ops.iter().any(|seq| seq
                == &vec![
                    "int_add".to_string(),
                    "setfield".to_string(),
                    "getarrayitem_pure".to_string()
                ]),
            "foldable continue block must emit getarrayitem_pure, got {cont_ops:?}"
        );
    }

    /// `ll_listnext` over a resized list reads `length` from the header and
    /// `items` array before `getarrayitem` (`lltypesystem/rlist.py` ADTIList).
    #[test]
    fn build_ll_listnext_helper_resized_reads_length_and_items() {
        let rtyper = fresh_rtyper_live();
        let r_list = ListRepr::new(&rtyper, signed_repr() as Arc<dyn Repr>).expect("ListRepr::new");
        let r_iter = ListIteratorRepr::new(
            r_list.lowleveltype().clone(),
            signed_repr() as Arc<dyn Repr>,
            signed_repr() as Arc<dyn Repr>,
            false,
            false,
        )
        .expect("ListIteratorRepr::new");
        let pygraph = build_ll_listnext_helper_graph(
            "ll_listnext",
            r_iter.lowleveltype().clone(),
            r_list.lowleveltype().clone(),
            LowLevelType::Signed,
            false,
            false,
            "length",
            "items",
        )
        .expect("build_ll_listnext_helper_graph");
        let graph = pygraph.graph.borrow();
        let start_ops: Vec<_> = graph
            .startblock
            .borrow()
            .operations
            .iter()
            .map(|op| op.opname.clone())
            .collect();
        // resized length via getfield "length" (not getarraysize).
        assert_eq!(
            start_ops,
            vec!["getfield", "getfield", "getfield", "int_lt"]
        );
        let cont_ops: Vec<Vec<String>> = graph
            .iterblocks()
            .iter()
            .map(|b| {
                b.borrow()
                    .operations
                    .iter()
                    .map(|op| op.opname.clone())
                    .collect()
            })
            .collect();
        assert!(
            cont_ops.iter().any(|seq| seq
                == &vec![
                    "int_add".to_string(),
                    "setfield".to_string(),
                    "getfield".to_string(),
                    "getarrayitem".to_string()
                ]),
            "resized continue must read items array before getarrayitem, got {cont_ops:?}"
        );
    }

    /// `next(iter)` rtypes through `ListIteratorRepr::rtype_next` to a
    /// `direct_call(ll_listnext, v_iter)`, recording the implicit
    /// `StopIteration` (`rlist.py`).
    #[test]
    fn list_iterator_next_emits_direct_call_to_ll_listnext() {
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = std::rc::Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");

        let list_repr = FixedSizeListRepr::new(&rtyper, signed_repr() as Arc<dyn Repr>)
            .expect("FixedSizeListRepr::new");
        let iter_repr: Arc<ListIteratorRepr> = Arc::new(
            ListIteratorRepr::new(
                list_repr.lowleveltype().clone(),
                signed_repr() as Arc<dyn Repr>,
                signed_repr() as Arc<dyn Repr>,
                true,
                false,
            )
            .expect("ListIteratorRepr::new"),
        );
        let iter_lltype = iter_repr.lowleveltype().clone();

        let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            None,
        )));
        let v_iter = Variable::new();
        v_iter.set_concretetype(Some(iter_lltype));
        let v_result = Variable::new();
        v_result.set_concretetype(Some(LowLevelType::Signed));
        let hop = HighLevelOp::new(
            rtyper.clone(),
            SpaceOperation::new(
                "next".to_string(),
                vec![Hlvalue::Variable(v_iter)],
                Hlvalue::Variable(v_result),
            ),
            Vec::new(),
            llops.clone(),
        );
        hop.args_v.borrow_mut().extend(hop.spaceop.args.clone());
        hop.args_s.borrow_mut().push(SomeValue::Iterator(
            crate::annotator::model::SomeIterator::new(
                SomeValue::List(SomeList::new(ListDef::new(
                    None,
                    SomeValue::Integer(SomeInteger::new(false, false)),
                    false,
                    false,
                ))),
                vec![],
            ),
        ));
        hop.args_r
            .borrow_mut()
            .push(Some(iter_repr.clone() as Arc<dyn Repr>));

        let result = iter_repr
            .rtype_next(&hop)
            .unwrap_or_else(|err| panic!("list next: {err:?}"));
        assert!(matches!(result, Some(Hlvalue::Variable(_))));
        let ops = llops.borrow();
        assert_eq!(ops.ops.len(), 1);
        assert_eq!(ops.ops[0].opname, "direct_call");
        assert!(
            ops._called_exception_is_here_or_cannot_occur,
            "rtype_next must call hop.exception_is_here()"
        );
        let Hlvalue::Constant(c) = &ops.ops[0].args[0] else {
            panic!("expected Constant funcptr as direct_call arg 0");
        };
        let dbg = format!("{:?}", c.value);
        assert!(
            dbg.contains("ll_listnext"),
            "expected 'll_listnext' in {dbg}"
        );
    }

    /// BFS the CFG from `start`, returning `(block_count, all_opnames)`.
    /// Mirrors the `walk_ops` helper the rbuilder tests use.
    fn walk_ops(start: &BlockRef) -> (usize, Vec<String>) {
        let mut seen = std::collections::HashSet::new();
        let mut stack = vec![start.clone()];
        let mut all_ops: Vec<String> = Vec::new();
        let mut count = 0usize;
        while let Some(b) = stack.pop() {
            if !seen.insert(Rc::as_ptr(&b) as usize) {
                continue;
            }
            count += 1;
            let bb = b.borrow();
            for op in &bb.operations {
                all_ops.push(op.opname.clone());
            }
            for link in &bb.exits {
                if let Some(t) = link.borrow().target.clone() {
                    stack.push(t);
                }
            }
        }
        (count, all_ops)
    }

    fn debug_assert_msgs(ops: &[SpaceOperation]) -> Vec<String> {
        ops.iter()
            .filter(|op| op.opname == "debug_assert")
            .map(|op| match op.args.get(1) {
                Some(Hlvalue::Constant(c)) => match &c.value {
                    ConstValue::ByteStr(b) => String::from_utf8_lossy(b).into_owned(),
                    other => format!("{other:?}"),
                },
                other => format!("{other:?}"),
            })
            .collect()
    }

    fn direct_call_func_name(arg: &Hlvalue) -> Option<String> {
        let Hlvalue::Constant(constant) = arg else {
            return None;
        };
        let ConstValue::LLPtr(ptr) = &constant.value else {
            return None;
        };
        let crate::translator::rtyper::lltypesystem::lltype::PtrObj::Strong(obj) = &ptr._obj0
        else {
            return None;
        };
        let crate::translator::rtyper::lltypesystem::lltype::_ptr_obj::Func(func) = obj else {
            return None;
        };
        Some(func._name.clone())
    }

    fn direct_call_callees(graph: &FunctionGraph) -> Vec<(usize, String)> {
        let mut out = Vec::new();
        for block in graph.iterblocks() {
            for op in &block.borrow().operations {
                if op.opname != "direct_call" {
                    continue;
                }
                let Some(name) = op.args.first().and_then(direct_call_func_name) else {
                    continue;
                };
                out.push((op.args.len(), name));
            }
        }
        out
    }

    /// The jit arm calls the `look_inside_iff` wrapper, and the public
    /// nonnull name stays the original four-block loop.
    fn assert_look_inside_family(
        graphs: &[crate::flowspace::model::GraphRef],
        jit: &str,
        nonnull: &str,
        clear: &str,
    ) {
        let find = |name: &str| {
            graphs
                .iter()
                .find(|g| g.borrow().name == name)
                .unwrap_or_else(|| panic!("missing {name}"))
                .clone()
        };
        let wrapper = format!("{nonnull}_look_inside_iff");
        let trampoline = format!("{nonnull}_trampoline");
        for name in [
            wrapper.as_str(),
            trampoline.as_str(),
            "_ll_alloc_and_set_isconstant",
        ] {
            assert!(
                graphs.iter().any(|g| g.borrow().name == name),
                "family must mint `{name}`"
            );
        }
        let calls = direct_call_callees(&find(jit).borrow());
        assert!(
            calls.iter().any(|(n, name)| *n == 3 && name == &wrapper),
            "jit 3-arg callee is the wrapper, got {calls:?}"
        );
        assert!(
            calls.iter().any(|(n, name)| *n == 2 && name == clear),
            "jit 2-arg callee is the clear arm, got {calls:?}"
        );
        assert!(
            !calls.iter().any(|(_, name)| name == nonnull),
            "jit arm must not call the loop directly, got {calls:?}"
        );
        let tramp_func = find(&trampoline)
            .borrow()
            .func
            .as_ref()
            .cloned()
            .expect("trampoline GraphFunc");
        assert_eq!(tramp_func._jit_look_inside_, Some(false));
        assert_eq!(
            tramp_func.annspecialcase.as_deref(),
            Some("specialize:call_location")
        );
        let orig_func = find(nonnull)
            .borrow()
            .func
            .as_ref()
            .cloned()
            .expect("nonnull GraphFunc");
        assert!(
            orig_func._jit_unroll_safe_,
            "look_inside_iff marks the original unroll_safe"
        );
        assert_eq!(
            orig_func.annspecialcase.as_deref(),
            Some("specialize:call_location")
        );
        let isc = find("_ll_alloc_and_set_isconstant");
        let isc_g = isc.borrow();
        assert_eq!(
            isc_g.func.as_ref().unwrap().annspecialcase.as_deref(),
            Some("specialize:call_location")
        );
        let isc_calls = direct_call_callees(&isc_g);
        assert!(
            isc_calls
                .iter()
                .any(|(_, name)| name == "majit_rlib::jit::isconstant"),
            "isconstant helper calls the marked intrinsic, got {isc_calls:?}"
        );
        let wrap_func = find(&wrapper)
            .borrow()
            .func
            .as_ref()
            .cloned()
            .expect("wrapper GraphFunc");
        assert_eq!(
            wrap_func.annspecialcase, None,
            "look_inside_iff wrapper f does not get call_location"
        );
        let start = find(nonnull).borrow().startblock.clone();
        let (count, all_ops) = walk_ops(&start);
        assert_eq!(count, 4, "public nonnull name stays the 4-block loop");
        let n = |name: &str| all_ops.iter().filter(|op| op.as_str() == name).count();
        assert_eq!(n("direct_call"), 2);
        assert_eq!(n("int_lt"), 1);
        assert_eq!(n("int_add"), 1);
    }

    /// `ll_arraymove` must dispatch on the sign of `delta` and carry both
    /// element loops, so a right move — `ll_insert_nonneg`'s
    /// `ll_arraymove(l, index, index + 1, length - index)` — walks descending
    /// instead of smearing the first element across the overlap.
    ///
    /// The single name matters as much as the shape: the rtyper caches
    /// low-level helpers on `(name, args, result)`, and both directions
    /// present the identical key, so a direction-specialised graph would be
    /// served to whichever producer minted second.
    #[test]
    fn build_ll_arraymove_dispatches_on_delta_and_carries_both_directions() {
        let helper = build_ll_arraymove_helper_graph_with_items_ptr(
            "ll_arraymove",
            LowLevelType::Signed,
            items_array_ptr_lltype(&LowLevelType::Signed),
        )
        .expect("build_ll_arraymove_helper_graph_with_items_ptr");
        assert_eq!(helper.func.name, "ll_arraymove");
        let inner = helper.graph.borrow();

        // start: delta = dest_start - source_start; goes_up = delta < 0;
        // last_index = length - 1, then a two-way switch on `goes_up`.
        let startblock = inner.startblock.borrow();
        let start_ops: Vec<&str> = startblock
            .operations
            .iter()
            .map(|o| o.opname.as_str())
            .collect();
        assert_eq!(start_ops, vec!["int_sub", "int_lt", "int_sub"]);
        assert_eq!(startblock.inputargs.len(), 4); // array, source_start, dest_start, length
        assert_eq!(startblock.exits.len(), 2);
        drop(startblock);

        let (count, all_ops) = walk_ops(&inner.startblock);
        // start, two cond blocks, two body blocks, returnblock.
        assert_eq!(count, 6);
        let n = |name: &str| all_ops.iter().filter(|o| o.as_str() == name).count();
        // One `int_lt` picks the direction, one bounds the ascending loop; the
        // descending loop bounds on `int_ge(i, 0)`.
        assert_eq!(n("int_lt"), 2);
        assert_eq!(n("int_ge"), 1);
        // `delta`, `last_index`, and the descending step.
        assert_eq!(n("int_sub"), 3);
        // Two index offsets per arm, plus the ascending step.
        assert_eq!(n("int_add"), 5);
        // One copy per arm.
        assert_eq!(n("getarrayitem"), 2);
        assert_eq!(n("setarrayitem"), 2);
        // The body is upstream's split-address-space arm, on which
        // `rgc.ll_arraymove` emits no move barrier — that call is the `elif`
        // guarding the `raw_memmove_no_free` fast path, which is not emitted.
        assert_eq!(n("gc_writebarrier_before_move"), 0);
        assert_eq!(n("raw_memmove_no_free"), 0);
    }

    fn dummy_funcptr_const() -> Constant {
        Constant::with_concretetype(ConstValue::None, LowLevelType::Void)
    }

    /// Signed `Ptr(GcStruct("list", …))` lltype for the resized layout tests.
    fn resized_list_lltype() -> LowLevelType {
        let rtyper = fresh_rtyper();
        let r_int: Arc<dyn Repr> = Arc::new(IntegerRepr::new(LowLevelType::Signed, Some("int_")));
        ListRepr::new(&rtyper, r_int)
            .expect("ListRepr::new")
            .lowleveltype()
            .clone()
    }

    /// `rtype_alloc_and_set` on a resized `ListRepr` mints `ll_alloc_and_set`
    /// and emits a single top-level `direct_call` to it. The `(count, item)`
    /// pair is threaded; the `LIST` is folded into the helper identity.
    #[test]
    fn rtype_alloc_and_set_resized_mints_ll_alloc_and_set() {
        use crate::annotator::model::SomeValue;
        use crate::flowspace::model::SpaceOperation;
        use std::cell::RefCell as StdRef;

        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let r_int: Arc<dyn Repr> = Arc::new(IntegerRepr::new(LowLevelType::Signed, Some("int_")));
        let r_list: Arc<dyn Repr> =
            Arc::new(ListRepr::new(&rtyper, r_int.clone()).expect("ListRepr::new"));

        let v_count = Variable::new();
        v_count.set_concretetype(Some(LowLevelType::Signed));
        let v_item = Variable::new();
        v_item.set_concretetype(Some(LowLevelType::Signed));
        let v_count_h = Hlvalue::Variable(v_count);
        let v_item_h = Hlvalue::Variable(v_item);
        let result_var = Variable::new();
        let spaceop = SpaceOperation::new(
            "alloc_and_set".to_string(),
            vec![v_count_h.clone(), v_item_h.clone()],
            Hlvalue::Variable(result_var),
        );
        let llops = Rc::new(StdRef::new(LowLevelOpList::new(rtyper.clone(), None)));
        let hop = HighLevelOp::new(rtyper.clone(), spaceop, Vec::new(), llops);
        hop.args_v.borrow_mut().push(v_count_h);
        hop.args_s.borrow_mut().push(SomeValue::Impossible);
        hop.args_r.borrow_mut().push(Some(r_int.clone()));
        hop.args_v.borrow_mut().push(v_item_h);
        hop.args_s.borrow_mut().push(SomeValue::Impossible);
        hop.args_r.borrow_mut().push(Some(r_int.clone()));
        *hop.r_result.borrow_mut() = Some(r_list.clone());

        let out = rtype_alloc_and_set(&hop)
            .expect("rtype_alloc_and_set must lower")
            .expect("alloc_and_set returns the fresh list Variable");
        assert!(matches!(out, Hlvalue::Variable(_)));

        let ops = hop.llops.borrow();
        let calls: Vec<_> = ops
            .ops
            .iter()
            .filter(|op| op.opname == "direct_call")
            .collect();
        assert_eq!(
            calls.len(),
            1,
            "one top-level direct_call to ll_alloc_and_set"
        );

        // The minted family graphs must be registered under their upstream
        // names (the resized spellings), plus the `look_inside_iff` split.
        let graphs = ann.translator.graphs.borrow().clone();
        let names: Vec<String> = graphs.iter().map(|g| g.borrow().name.clone()).collect();
        for expected in [
            "ll_alloc_and_set",
            "_ll_alloc_and_set_jit",
            "_ll_alloc_and_set_nojit",
            "_ll_alloc_and_clear",
            "_ll_alloc_and_set_nonnull",
            "_ll_alloc_and_set_nonnull_look_inside_iff",
            "_ll_alloc_and_set_nonnull_trampoline",
            "_ll_alloc_and_set_isconstant",
            "ll_arrayclear",
            "ll_arrayfill",
            "ll_newlist",
        ] {
            assert!(
                names.iter().any(|n| n == expected),
                "family must mint `{expected}`, got {names:?}"
            );
        }
        assert_look_inside_family(
            &graphs,
            "_ll_alloc_and_set_jit",
            "_ll_alloc_and_set_nonnull",
            "_ll_alloc_and_clear",
        );
    }

    /// The fixed layout mints the `ll_fixed_*` dispatch/jit/nojit spellings so
    /// the `(name, args, result)` helper cache never serves a resized graph
    /// for a fixed request.
    #[test]
    fn rtype_alloc_and_set_fixed_mints_ll_fixed_alloc_and_set() {
        use crate::annotator::model::SomeValue;
        use crate::flowspace::model::SpaceOperation;
        use std::cell::RefCell as StdRef;

        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let r_int: Arc<dyn Repr> = Arc::new(IntegerRepr::new(LowLevelType::Signed, Some("int_")));
        let r_list: Arc<dyn Repr> = Arc::new(
            FixedSizeListRepr::new(&rtyper, r_int.clone()).expect("FixedSizeListRepr::new"),
        );

        let v_count = Variable::new();
        v_count.set_concretetype(Some(LowLevelType::Signed));
        let v_item = Variable::new();
        v_item.set_concretetype(Some(LowLevelType::Signed));
        let v_count_h = Hlvalue::Variable(v_count);
        let v_item_h = Hlvalue::Variable(v_item);
        let result_var = Variable::new();
        let spaceop = SpaceOperation::new(
            "alloc_and_set".to_string(),
            vec![v_count_h.clone(), v_item_h.clone()],
            Hlvalue::Variable(result_var),
        );
        let llops = Rc::new(StdRef::new(LowLevelOpList::new(rtyper.clone(), None)));
        let hop = HighLevelOp::new(rtyper.clone(), spaceop, Vec::new(), llops);
        hop.args_v.borrow_mut().push(v_count_h);
        hop.args_s.borrow_mut().push(SomeValue::Impossible);
        hop.args_r.borrow_mut().push(Some(r_int.clone()));
        hop.args_v.borrow_mut().push(v_item_h);
        hop.args_s.borrow_mut().push(SomeValue::Impossible);
        hop.args_r.borrow_mut().push(Some(r_int.clone()));
        *hop.r_result.borrow_mut() = Some(r_list.clone());

        rtype_alloc_and_set(&hop)
            .expect("rtype_alloc_and_set must lower")
            .expect("alloc_and_set returns the fresh list Variable");

        let graphs = ann.translator.graphs.borrow().clone();
        let names: Vec<String> = graphs.iter().map(|g| g.borrow().name.clone()).collect();
        assert!(
            names.iter().any(|n| n == "ll_fixed_alloc_and_set"),
            "fixed arm mints ll_fixed_alloc_and_set, got {names:?}"
        );
        assert!(
            names.iter().any(|n| n == "ll_fixed_newlist"),
            "fixed arm mints ll_fixed_newlist, got {names:?}"
        );
        for expected in [
            "_ll_fixed_alloc_and_set_nonnull_look_inside_iff",
            "_ll_fixed_alloc_and_set_nonnull_trampoline",
            "_ll_alloc_and_set_isconstant",
        ] {
            assert!(
                names.iter().any(|n| n == expected),
                "fixed arm must mint `{expected}`, got {names:?}"
            );
        }
        assert!(
            !names.iter().any(|n| n == "ll_alloc_and_set"),
            "fixed arm must NOT mint the resized ll_alloc_and_set, got {names:?}"
        );
        assert_look_inside_family(
            &graphs,
            "_ll_fixed_alloc_and_set_jit",
            "_ll_fixed_alloc_and_set_nonnull",
            "_ll_fixed_alloc_and_clear",
        );
    }

    /// The two layouts must name their clear sub-helper DISTINCTLY, otherwise
    /// the `(name, args, ret)` helper cache and the `mark_oopspec` CallPath
    /// registration collide: a resized `newlist_clear` registration would
    /// overwrite (or serve) the fixed one.  Fixed prefixes `_ll_fixed_*`,
    /// resized stays unprefixed.
    #[test]
    fn alloc_and_set_sub_names_clear_helpers_are_per_layout_distinct() {
        let (_, fixed_clear, _, _, _) = alloc_and_set_sub_names(ListLayout::Fixed);
        let (_, resized_clear, _, _, _) = alloc_and_set_sub_names(ListLayout::Resized);
        assert_ne!(
            fixed_clear, resized_clear,
            "fixed and resized clear helpers must be distinct names"
        );
        assert_eq!(fixed_clear, "_ll_fixed_alloc_and_clear");
        assert_eq!(resized_clear, "_ll_alloc_and_clear");
    }

    /// `ll_alloc_and_set` clamps `count` with `int_force_ge_zero` and branches
    /// on the `we_are_jitted()` SpecTag: true → jit arm direct_call, false →
    /// nojit arm direct_call.
    #[test]
    fn build_ll_alloc_and_set_clamps_then_branches_on_we_are_jitted() {
        let helper = build_ll_alloc_and_set_helper_graph(
            "ll_alloc_and_set",
            resized_list_lltype(),
            LowLevelType::Signed,
            dummy_funcptr_const(),
            dummy_funcptr_const(),
        )
        .expect("build_ll_alloc_and_set_helper_graph");
        assert_eq!(helper.func.name, "ll_alloc_and_set");
        let inner = helper.graph.borrow();

        let startblock = inner.startblock.borrow();
        let start_ops: Vec<&str> = startblock
            .operations
            .iter()
            .map(|o| o.opname.as_str())
            .collect();
        assert_eq!(start_ops, vec!["int_force_ge_zero"]);
        assert_eq!(startblock.inputargs.len(), 2); // count, item
        assert_eq!(startblock.exits.len(), 2); // jit / nojit arms
        // exitswitch is the identity-bearing we_are_jitted SpecTag.
        let Some(Hlvalue::Constant(c)) = &startblock.exitswitch else {
            panic!("exitswitch must be the we_are_jitted SpecTag constant");
        };
        assert!(matches!(c.value, ConstValue::SpecTag(_)));
        drop(startblock);

        let (count, all_ops) = walk_ops(&inner.startblock);
        // start, jit, nojit, returnblock.
        assert_eq!(count, 4);
        let n = |name: &str| all_ops.iter().filter(|o| o.as_str() == name).count();
        assert_eq!(n("int_force_ge_zero"), 1);
        assert_eq!(n("direct_call"), 2); // jit + nojit arms
    }

    /// `_ll_alloc_and_set_jit` branches on `_ll_zero_or_null(item)`: true →
    /// clear arm `(count)`, false → nonnull arm `(count, item)`. The
    /// integer-item zero test is `int_is_true` negated by `bool_not`.
    #[test]
    fn build_ll_alloc_and_set_jit_branches_on_zero_or_null() {
        let helper = build_ll_alloc_and_set_jit_helper_graph(
            "_ll_alloc_and_set_jit",
            resized_list_lltype(),
            LowLevelType::Signed,
            dummy_funcptr_const(),
            dummy_funcptr_const(),
        )
        .expect("build_ll_alloc_and_set_jit_helper_graph");
        let inner = helper.graph.borrow();

        let startblock = inner.startblock.borrow();
        let start_ops: Vec<&str> = startblock
            .operations
            .iter()
            .map(|o| o.opname.as_str())
            .collect();
        // integer item: int_is_true then bool_not.
        assert_eq!(start_ops, vec!["int_is_true", "bool_not"]);
        assert_eq!(startblock.exits.len(), 2);
        assert!(matches!(startblock.exitswitch, Some(Hlvalue::Variable(_))));
        drop(startblock);

        let (count, all_ops) = walk_ops(&inner.startblock);
        // start, clear arm, nonnull arm, returnblock.
        assert_eq!(count, 4);
        let n = |name: &str| all_ops.iter().filter(|o| o.as_str() == name).count();
        assert_eq!(n("direct_call"), 2); // clear + nonnull
        assert_eq!(n("bool_not"), 1);
    }

    /// `_ll_alloc_and_set_jit` with a Ptr item uses `ptr_nonzero` (negated by
    /// `bool_not`) for the zero/null test.
    #[test]
    fn build_ll_alloc_and_set_jit_ptr_item_uses_ptr_nonzero() {
        let ptr_list = resized_list_lltype();
        // item lltype = generic gc pointer.
        let item = items_array_ptr_lltype(&LowLevelType::Signed);
        let helper = build_ll_alloc_and_set_jit_helper_graph(
            "_ll_alloc_and_set_jit",
            ptr_list,
            item,
            dummy_funcptr_const(),
            dummy_funcptr_const(),
        )
        .expect("build_ll_alloc_and_set_jit_helper_graph");
        let inner = helper.graph.borrow();
        let startblock = inner.startblock.borrow();
        let start_ops: Vec<&str> = startblock
            .operations
            .iter()
            .map(|o| o.opname.as_str())
            .collect();
        assert_eq!(start_ops, vec!["ptr_nonzero", "bool_not"]);
    }

    /// `_ll_alloc_and_set_nojit` (resized, non-Ptr item): `ll_newlist(count)`,
    /// branch on zero/null; the zero arm reads `items` (getfield) then
    /// `ll_arrayclear`, the nonzero arm reads `items` then `ll_arrayfill`.
    #[test]
    fn build_ll_alloc_and_set_nojit_resized_nonptr_clears_and_fills() {
        let helper = build_ll_alloc_and_set_nojit_helper_graph(
            "_ll_alloc_and_set_nojit",
            ListLayout::Resized,
            resized_list_lltype(),
            LowLevelType::Signed,
            dummy_funcptr_const(),
            dummy_funcptr_const(),
            dummy_funcptr_const(),
        )
        .expect("build_ll_alloc_and_set_nojit_helper_graph");
        let inner = helper.graph.borrow();

        let (count, all_ops) = walk_ops(&inner.startblock);
        // start, zero arm, nonzero arm, returnblock.
        assert_eq!(count, 4);
        let n = |name: &str| all_ops.iter().filter(|o| o.as_str() == name).count();
        // ll_newlist + arrayclear (zero arm) + arrayfill (nonzero arm).
        assert_eq!(n("direct_call"), 3);
        // Resized reads `items` on BOTH arms.
        assert_eq!(n("getfield"), 2);
        assert_eq!(n("bool_not"), 1);
    }

    /// A Ptr-element resized nojit clear arm skips `ll_arrayclear` entirely
    /// (the array was zeroed by `ll_newlist`), so only the nonzero arm reads
    /// `items` and calls `ll_arrayfill` — 2 direct_calls, 1 getfield.
    #[test]
    fn build_ll_alloc_and_set_nojit_ptr_item_skips_arrayclear() {
        let item = items_array_ptr_lltype(&LowLevelType::Signed);
        let helper = build_ll_alloc_and_set_nojit_helper_graph(
            "_ll_alloc_and_set_nojit",
            ListLayout::Resized,
            resized_list_lltype(),
            item,
            dummy_funcptr_const(),
            dummy_funcptr_const(),
            dummy_funcptr_const(),
        )
        .expect("build_ll_alloc_and_set_nojit_helper_graph");
        let inner = helper.graph.borrow();
        let (_count, all_ops) = walk_ops(&inner.startblock);
        let n = |name: &str| all_ops.iter().filter(|o| o.as_str() == name).count();
        // ll_newlist + arrayfill only (no arrayclear on the zero arm).
        assert_eq!(n("direct_call"), 2);
        // Only the nonzero (fill) arm reads `items`.
        assert_eq!(n("getfield"), 1);
    }

    /// Fixed-layout nojit: the receiver IS the array ptr, so NO `items`
    /// getfield is emitted on either arm.
    #[test]
    fn build_ll_alloc_and_set_nojit_fixed_passes_receiver_directly() {
        let rtyper = fresh_rtyper();
        let fixed_lltype = FixedSizeListRepr::new(&rtyper, signed_repr() as Arc<dyn Repr>)
            .expect("FixedSizeListRepr::new")
            .lowleveltype()
            .clone();
        let helper = build_ll_alloc_and_set_nojit_helper_graph(
            "_ll_fixed_alloc_and_set_nojit",
            ListLayout::Fixed,
            fixed_lltype,
            LowLevelType::Signed,
            dummy_funcptr_const(),
            dummy_funcptr_const(),
            dummy_funcptr_const(),
        )
        .expect("build_ll_alloc_and_set_nojit_helper_graph");
        let inner = helper.graph.borrow();
        let (_count, all_ops) = walk_ops(&inner.startblock);
        let n = |name: &str| all_ops.iter().filter(|o| o.as_str() == name).count();
        assert_eq!(n("getfield"), 0); // fixed value is already the array ptr
        assert_eq!(n("direct_call"), 3); // newlist + arrayclear + arrayfill
    }

    /// `_ll_alloc_and_clear` (resized): `ll_newlist(count)` → `getfield(items)`
    /// → `ll_arrayclear(items)` → return l — a single straight-line block
    /// (`malloc_zero_filled` collapses the early return away).
    #[test]
    fn build_ll_alloc_and_clear_newlist_then_arrayclear() {
        let helper = build_ll_alloc_and_clear_helper_graph(
            "_ll_alloc_and_clear",
            ListLayout::Resized,
            resized_list_lltype(),
            LowLevelType::Signed,
            dummy_funcptr_const(),
            dummy_funcptr_const(),
        )
        .expect("build_ll_alloc_and_clear_helper_graph");
        assert_eq!(helper.func.name, "_ll_alloc_and_clear");
        let inner = helper.graph.borrow();
        let startblock = inner.startblock.borrow();
        let start_ops: Vec<&str> = startblock
            .operations
            .iter()
            .map(|o| o.opname.as_str())
            .collect();
        assert_eq!(start_ops, vec!["direct_call", "getfield", "direct_call"]);
        assert_eq!(startblock.inputargs.len(), 1); // count only (LIST folded)
        assert_eq!(startblock.exits.len(), 1); // straight-line return
    }

    /// `_ll_alloc_and_set_nonnull`: `ll_newlist(count)` then the runtime
    /// `while i < count: setitem_fast(l, i, item); i += 1` loop.
    #[test]
    fn build_ll_alloc_and_set_nonnull_newlist_then_setitem_loop() {
        let helper = build_ll_alloc_and_set_nonnull_helper_graph(
            "_ll_alloc_and_set_nonnull",
            resized_list_lltype(),
            LowLevelType::Signed,
            dummy_funcptr_const(),
            dummy_funcptr_const(),
        )
        .expect("build_ll_alloc_and_set_nonnull_helper_graph");
        let inner = helper.graph.borrow();

        let (count, all_ops) = walk_ops(&inner.startblock);
        // start, loop header, loop body, returnblock.
        assert_eq!(count, 4);
        let n = |name: &str| all_ops.iter().filter(|o| o.as_str() == name).count();
        assert_eq!(n("direct_call"), 2); // ll_newlist + ll_setitem_fast (loop body)
        assert_eq!(n("int_lt"), 1); // loop header
        assert_eq!(n("int_add"), 1); // i += 1
    }

    /// Char-element zero test uses `cast_char_to_int` then `int_is_true`;
    /// UniChar uses `cast_unichar_to_int`; Float compares bits;
    /// SingleFloat widens then compares bits.
    #[test]
    fn emit_zero_or_null_op_chain_per_element_type() {
        let probe = |lltype: LowLevelType| -> Vec<String> {
            let item = variable_with_lltype("item", lltype.clone());
            let block = Block::shared(vec![Hlvalue::Variable(item.clone())]);
            emit_zero_or_null(&block, &lltype, Hlvalue::Variable(item));
            block
                .borrow()
                .operations
                .iter()
                .map(|o| o.opname.clone())
                .collect()
        };
        assert_eq!(
            probe(LowLevelType::Char),
            vec!["cast_char_to_int", "int_is_true", "bool_not"]
        );
        assert_eq!(
            probe(LowLevelType::UniChar),
            vec!["cast_unichar_to_int", "int_is_true", "bool_not"]
        );
        let bits_is_true = match signed_long_long() {
            LowLevelType::Signed => "int_is_true",
            _ => "llong_is_true",
        };
        assert_eq!(
            probe(LowLevelType::Float),
            vec!["convert_float_bytes_to_longlong", bits_is_true, "bool_not"]
        );
        assert_eq!(
            probe(LowLevelType::SingleFloat),
            vec![
                "cast_singlefloat_to_float",
                "convert_float_bytes_to_longlong",
                bits_is_true,
                "bool_not"
            ]
        );
        assert_eq!(
            probe(LowLevelType::LongFloat),
            vec!["float_is_true", "bool_not"]
        );
        assert_eq!(probe(LowLevelType::Signed), vec!["int_is_true", "bool_not"]);
        assert_eq!(
            probe(items_array_ptr_lltype(&LowLevelType::Signed)),
            vec!["ptr_nonzero", "bool_not"]
        );
    }

    /// Fold the Float/SingleFloat `_ll_zero_or_null` chain: only `+0.0`
    /// has bits 0 and takes the cleared arm; `-0.0` fills.
    #[test]
    fn emit_zero_or_null_float_neg_zero_does_not_clear() {
        use crate::translator::rtyper::lltypesystem::opimpl::get_op_impl;

        let fold_ops = |ops: &[SpaceOperation], mut current: ConstValue| -> bool {
            for op in ops {
                let fold_op =
                    get_op_impl(&op.opname).unwrap_or_else(|| panic!("no fold for {}", op.opname));
                current = fold_op(std::slice::from_ref(&current))
                    .unwrap_or_else(|| panic!("fold {} failed", op.opname));
            }
            match current {
                ConstValue::Bool(is_zero) => is_zero,
                other => panic!("expected Bool, got {other:?}"),
            }
        };

        let fold_float = |item: f64| -> bool {
            let item_var = variable_with_lltype("item", LowLevelType::Float);
            let block = Block::shared(vec![Hlvalue::Variable(item_var.clone())]);
            emit_zero_or_null(&block, &LowLevelType::Float, Hlvalue::Variable(item_var));
            fold_ops(&block.borrow().operations, ConstValue::float(item))
        };
        assert!(fold_float(0.0), "+0.0 takes the cleared arm");
        assert!(!fold_float(-0.0), "-0.0 does not take the cleared arm");

        let fold_single = |item: f32| -> bool {
            let item_var = variable_with_lltype("item", LowLevelType::SingleFloat);
            let block = Block::shared(vec![Hlvalue::Variable(item_var.clone())]);
            emit_zero_or_null(
                &block,
                &LowLevelType::SingleFloat,
                Hlvalue::Variable(item_var),
            );
            let ops = &block.borrow().operations;
            assert_eq!(ops[0].opname, "cast_singlefloat_to_float");
            // `bhimpl_cast_singlefloat_to_float`: `f32 as f64` keeps `-0.0`.
            fold_ops(&ops[1..], ConstValue::float(item as f64))
        };
        assert!(fold_single(0.0), "SingleFloat +0.0 takes the cleared arm");
        assert!(
            !fold_single(-0.0),
            "SingleFloat -0.0 does not take the cleared arm"
        );
    }

    #[test]
    fn ll_listeq_null_checks_before_length() {
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let r_int: Arc<dyn Repr> = Arc::new(IntegerRepr::new(LowLevelType::Signed, Some("int_")));
        let repr = FixedSizeListRepr::new(&rtyper, r_int).expect("FixedSizeListRepr");
        let ptr = repr.lowleveltype().clone();
        let graph = build_ll_listeq_helper_graph(
            "ll_listeq_null",
            ptr.clone(),
            ptr,
            LowLevelType::Signed,
            ListLayout::Fixed,
            ListLayout::Fixed,
            None,
            &rtyper,
        )
        .expect("build ll_listeq");
        let start = graph.graph.borrow().startblock.clone();
        let start = start.borrow();
        let ops: Vec<&str> = start.operations.iter().map(|o| o.opname.as_str()).collect();
        assert_eq!(ops, ["ptr_iszero", "ptr_iszero", "int_and"]);
        assert_eq!(start.exits.len(), 2);
        drop(start);
        let (_count, all_ops) = walk_ops(&graph.graph.borrow().startblock);
        let n = |name: &str| all_ops.iter().filter(|o| o.as_str() == name).count();
        // loop body `direct_call`s `ll_getitem_fast` twice; items are not hoisted.
        assert_eq!(n("direct_call"), 2);
        assert_eq!(n("getarrayitem"), 0);
        assert_eq!(n("int_lt"), 1);
        assert_eq!(n("int_add"), 1);
        assert!(
            graph.func._jit_unroll_safe_,
            "look_inside_iff marks the original unroll_safe"
        );
        assert_eq!(
            graph.func.annspecialcase.as_deref(),
            Some("specialize:call_location")
        );
        let _keep = ann;
    }

    #[test]
    fn ll_listeq_unsigned_items_use_uint_eq() {
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let r_uint: Arc<dyn Repr> =
            Arc::new(IntegerRepr::new(LowLevelType::Unsigned, Some("uint_")));
        let repr = FixedSizeListRepr::new(&rtyper, r_uint).expect("FixedSizeListRepr");
        let ptr = repr.lowleveltype().clone();
        let graph = build_ll_listeq_helper_graph(
            "ll_listeq_uint",
            ptr.clone(),
            ptr,
            LowLevelType::Unsigned,
            ListLayout::Fixed,
            ListLayout::Fixed,
            None,
            &rtyper,
        )
        .expect("build ll_listeq");
        let mut names = Vec::new();
        let mut stack = vec![graph.graph.borrow().startblock.clone()];
        let mut seen = std::collections::HashSet::new();
        while let Some(block) = stack.pop() {
            let key = std::rc::Rc::as_ptr(&block) as usize;
            if !seen.insert(key) {
                continue;
            }
            let b = block.borrow();
            names.extend(b.operations.iter().map(|o| o.opname.clone()));
            for link in &b.exits {
                if let Some(target) = link.borrow().target.clone() {
                    stack.push(target);
                }
            }
        }
        assert!(
            names.iter().any(|n| n == "uint_eq"),
            "unsigned list items must compare with uint_eq, got {names:?}"
        );
        assert!(
            !names.iter().any(|n| n == "int_eq"),
            "unsigned list items must not fall through to int_eq, got {names:?}"
        );
        let _keep = ann;
    }

    #[test]
    fn ll_listeq_look_inside_iff_wrapper_matches_unroll_case() {
        let ptr = resized_list_lltype();
        let helper = build_ll_listeq_unroll_case_helper_graph(
            "ll_listeq_unroll_case",
            ptr.clone(),
            ptr,
            ListLayout::Resized,
            ListLayout::Resized,
            dummy_funcptr_const(),
            dummy_funcptr_const(),
        )
        .expect("build_ll_listeq_unroll_case_helper_graph");
        let inner = helper.graph.borrow();
        let (count, all_ops) = walk_ops(&inner.startblock);
        // start, len1, v2, len2, returnblock.
        assert_eq!(count, 5);
        let n = |name: &str| all_ops.iter().filter(|o| o.as_str() == name).count();
        assert_eq!(n("direct_call"), 2); // isvirtual(l1), isvirtual(l2)
        assert_eq!(n("int_lt"), 2); // length < 10 on each side
        assert_eq!(n("getfield"), 2); // resized `length` field
        assert_eq!(
            helper.func.annspecialcase.as_deref(),
            Some("specialize:call_location")
        );
    }

    #[test]
    fn ll_listeq_isvirtual_helper_calls_jit_isvirtual() {
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = RPythonTyper::new(&ann);
        let ptr = resized_list_lltype();
        let helper =
            build_ll_listeq_isvirtual_helper_graph(&rtyper, "_ll_listeq_isvirtual_resized", ptr)
                .expect("build_ll_listeq_isvirtual_helper_graph");
        assert_eq!(
            helper.func.annspecialcase.as_deref(),
            Some("specialize:call_location")
        );
        let inner = helper.graph.borrow();
        let calls = direct_call_callees(&inner);
        assert!(
            calls
                .iter()
                .any(|(_, name)| name == "majit_rlib::jit::isvirtual"),
            "isvirtual helper calls the marked intrinsic, got {calls:?}"
        );
    }

    #[test]
    fn ll_listeq_look_inside_iff_branches_on_we_are_jitted() {
        let ptr = resized_list_lltype();
        let helper = build_ll_listeq_look_inside_iff_helper_graph(
            "ll_listeq_look_inside_iff",
            ptr.clone(),
            ptr,
            dummy_funcptr_const(),
            dummy_funcptr_const(),
            dummy_funcptr_const(),
        )
        .expect("build_ll_listeq_look_inside_iff_helper_graph");
        let inner = helper.graph.borrow();
        let startblock = inner.startblock.borrow();
        assert!(startblock.operations.is_empty());
        assert_eq!(startblock.inputargs.len(), 2);
        assert_eq!(startblock.exits.len(), 2);
        let Some(Hlvalue::Constant(c)) = &startblock.exitswitch else {
            panic!("exitswitch must be the we_are_jitted SpecTag constant");
        };
        assert!(matches!(c.value, ConstValue::SpecTag(_)));
        drop(startblock);

        let (count, all_ops) = walk_ops(&inner.startblock);
        // start, pred, orig, tramp, returnblock.
        assert_eq!(count, 5);
        let n = |name: &str| all_ops.iter().filter(|o| o.as_str() == name).count();
        assert_eq!(n("direct_call"), 3); // unroll_case + orig + trampoline
        assert_eq!(
            helper.func.annspecialcase, None,
            "look_inside_iff wrapper f does not get call_location"
        );
    }

    #[test]
    fn ll_listeq_look_inside_iff_trampoline_is_dont_look_inside() {
        let ptr = resized_list_lltype();
        let helper = build_ll_listeq_trampoline_helper_graph(
            "ll_listeq_trampoline",
            ptr.clone(),
            ptr,
            dummy_funcptr_const(),
        )
        .expect("build_ll_listeq_trampoline_helper_graph");
        assert_eq!(helper.func._jit_look_inside_, Some(false));
        assert_eq!(
            helper.func.annspecialcase.as_deref(),
            Some("specialize:call_location")
        );
        let inner = helper.graph.borrow();
        let startblock = inner.startblock.borrow();
        let start_ops: Vec<&str> = startblock
            .operations
            .iter()
            .map(|o| o.opname.as_str())
            .collect();
        assert_eq!(start_ops, vec!["direct_call"]);
        assert_eq!(startblock.exits.len(), 1);
    }

    fn jit_conditional_call_callees(graph: &FunctionGraph) -> Vec<String> {
        let mut out = Vec::new();
        for block in graph.iterblocks() {
            for op in &block.borrow().operations {
                if op.opname != "jit_conditional_call" {
                    continue;
                }
                if let Some(name) = op.args.get(1).and_then(direct_call_func_name) {
                    out.push(name);
                }
            }
        }
        out
    }

    /// `_ll_list_resize_hint_really` keeps the `newsize <= 0` reset, both
    /// `overallocate` arms, and `p = min(before_len, newsize)` (`rlist.py`
    /// `_ll_list_resize_hint_really`).
    #[test]
    fn build_ll_list_resize_hint_really_has_reset_and_overallocate_arms() {
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = RPythonTyper::new(&ann);
        let ptr = resized_list_lltype();
        let helper = build_ll_list_resize_hint_really_helper_graph(
            &rtyper,
            "_ll_list_resize_hint_really",
            ptr,
            LowLevelType::Signed,
            dummy_funcptr_const(),
        )
        .expect("build_ll_list_resize_hint_really_helper_graph");
        assert_eq!(helper.func.name, "_ll_list_resize_hint_really");
        assert!(
            helper.func._jit_unroll_safe_,
            "look_inside_iff marks the original unroll_safe"
        );
        assert_eq!(
            helper.func.annspecialcase.as_deref(),
            Some("specialize:call_location")
        );
        let inner = helper.graph.borrow();
        checkgraph(&inner);
        let (count, all_ops) = walk_ops(&inner.startblock);
        assert_eq!(
            count, 10,
            "start/reset/over/some/add/malloc/min/copy/set/return"
        );
        let n = |name: &str| all_ops.iter().filter(|o| o.as_str() == name).count();
        assert_eq!(n("int_le"), 1);
        assert_eq!(n("debug_assert"), 1);
        // Grow arm still `malloc_varsize`; reset is the memoized Constant
        // `_ll_prebuilt_empty_array` (`specialize:memo`).
        assert_eq!(n("malloc_varsize"), 1);
        assert_eq!(n("int_is_true"), 1);
        assert_eq!(n("direct_call"), 1);
        assert_eq!(n("int_rshift"), 1);
        let start = inner.startblock.borrow();
        assert_eq!(start.inputargs.len(), 3);
        assert_eq!(start.exits.len(), 2);
    }

    fn reset_block_of(graph: &FunctionGraph) -> crate::flowspace::model::BlockRef {
        graph
            .startblock
            .borrow()
            .exits
            .iter()
            .find(|link| {
                matches!(
                    &link.borrow().exitcase,
                    Some(Hlvalue::Constant(c)) if matches!(c.value, ConstValue::Bool(true))
                )
            })
            .expect("newsize<=0 reset arm")
            .borrow()
            .target
            .clone()
            .expect("reset target")
    }

    fn reset_items_constant(graph: &FunctionGraph) -> Constant {
        for op in &reset_block_of(graph).borrow().operations {
            if op.opname != "setfield" {
                continue;
            }
            let Some(Hlvalue::Constant(field)) = op.args.get(1) else {
                continue;
            };
            if !matches!(&field.value, ConstValue::ByteStr(b) if b == b"items") {
                continue;
            }
            if let Some(Hlvalue::Constant(value)) = op.args.get(2) {
                return value.clone();
            }
        }
        panic!("reset setfield items Constant missing");
    }

    fn empty_array_identity(constant: &Constant) -> usize {
        let ConstValue::LLPtr(ptr) = &constant.value else {
            panic!("reset items is not an LLPtr, got {:?}", constant.value);
        };
        match &ptr._obj0 {
            crate::translator::rtyper::lltypesystem::lltype::PtrObj::Strong(
                crate::translator::rtyper::lltypesystem::lltype::_ptr_obj::Array(arr),
            ) => arr.identity(),
            other => panic!("reset items must be a GcArray, got {other:?}"),
        }
    }

    /// Reset is `_ll_new_empty_item_array` with
    /// `INITIAL_EMPTY_LIST_ALLOCATION == 0`: no `malloc_varsize`, the
    /// `items` field is a Constant, and two graphs of the same item
    /// type share `_ll_prebuilt_empty_array`'s container.
    #[test]
    fn build_ll_list_resize_hint_really_reset_reuses_prebuilt_empty_array() {
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = RPythonTyper::new(&ann);
        let ptr = resized_list_lltype();
        let helper1 = build_ll_list_resize_hint_really_helper_graph(
            &rtyper,
            "_ll_list_resize_hint_really",
            ptr.clone(),
            LowLevelType::Signed,
            dummy_funcptr_const(),
        )
        .expect("resize graph 1");
        let helper2 = build_ll_list_resize_hint_really_helper_graph(
            &rtyper,
            "_ll_list_resize_hint_really",
            ptr,
            LowLevelType::Signed,
            dummy_funcptr_const(),
        )
        .expect("resize graph 2");
        let g1 = helper1.graph.borrow();
        let g2 = helper2.graph.borrow();
        assert!(
            reset_block_of(&g1)
                .borrow()
                .operations
                .iter()
                .all(|op| op.opname != "malloc_varsize"),
            "reset must not malloc_varsize"
        );
        let items1 = reset_items_constant(&g1);
        let items2 = reset_items_constant(&g2);
        assert_eq!(
            empty_array_identity(&items1),
            empty_array_identity(&items2),
            "memoized prebuilt empty array is one container per item lltype"
        );
    }

    #[test]
    fn build_ll_list_resize_hint_really_trampoline_is_dont_look_inside() {
        let ptr = resized_list_lltype();
        let helper = build_ll_list_resize_hint_really_trampoline_helper_graph(
            "_ll_list_resize_hint_really_trampoline",
            ptr,
            dummy_funcptr_const(),
        )
        .expect("build_ll_list_resize_hint_really_trampoline_helper_graph");
        assert_eq!(helper.func._jit_look_inside_, Some(false));
        assert_eq!(
            helper.func.annspecialcase.as_deref(),
            Some("specialize:call_location")
        );
        let inner = helper.graph.borrow();
        checkgraph(&inner);
        let startblock = inner.startblock.borrow();
        let start_ops: Vec<&str> = startblock
            .operations
            .iter()
            .map(|o| o.opname.as_str())
            .collect();
        assert_eq!(start_ops, vec!["direct_call"]);
        assert_eq!(startblock.inputargs.len(), 3);
        assert_eq!(startblock.exits.len(), 1);
    }

    #[test]
    fn build_ll_list_resize_hint_really_look_inside_iff_branches_on_we_are_jitted() {
        let ptr = resized_list_lltype();
        let helper = build_ll_list_resize_hint_really_look_inside_iff_helper_graph(
            "_ll_list_resize_hint_really_look_inside_iff",
            ptr,
            LowLevelType::Signed,
            dummy_funcptr_const(),
            dummy_funcptr_const(),
            dummy_funcptr_const(),
        )
        .expect("build_ll_list_resize_hint_really_look_inside_iff_helper_graph");
        assert_eq!(
            helper.func.annspecialcase, None,
            "look_inside_iff wrapper f does not get call_location"
        );
        let inner = helper.graph.borrow();
        // SpecTag `we_are_jitted` exitswitch (`rlib/jit.py look_inside_iff`);
        // `checkgraph` rejects a Constant exitswitch outside canraise blocks.
        let startblock = inner.startblock.borrow();
        assert!(startblock.operations.is_empty());
        assert_eq!(startblock.inputargs.len(), 3);
        assert_eq!(startblock.exits.len(), 2);
        let Some(Hlvalue::Constant(c)) = &startblock.exitswitch else {
            panic!("exitswitch must be the we_are_jitted SpecTag constant");
        };
        assert!(matches!(c.value, ConstValue::SpecTag(_)));
        drop(startblock);
        let (count, all_ops) = walk_ops(&inner.startblock);
        // start, pred(len), pred(newsize), orig, tramp, returnblock.
        assert_eq!(count, 6);
        let n = |name: &str| all_ops.iter().filter(|o| o.as_str() == name).count();
        assert_eq!(n("direct_call"), 4);
        assert_eq!(n("getfield"), 1);
        assert_eq!(n("getarraysize"), 1);
    }

    /// `_ll_list_resize_ge` (`rlist.py` `_ll_list_resize_ge`): constant-size
    /// arm `direct_call`s `_ll_list_resize_hint_really`; otherwise the
    /// inlined `conditional_call` (`we_are_jitted` SpecTag); then
    /// `setfield length`.
    #[test]
    fn build_ll_list_resize_ge_uses_isconstant_and_conditional_call() {
        let ptr = resized_list_lltype();
        let helper = build_ll_list_resize_ge_graph(
            "_ll_list_resize_ge",
            ptr,
            LowLevelType::Signed,
            dummy_funcptr_const(),
            dummy_funcptr_const(),
        )
        .expect("build_ll_list_resize_ge_graph");
        assert_eq!(helper.func.name, "_ll_list_resize_ge");
        let inner = helper.graph.borrow();
        // SpecTag `we_are_jitted` exitswitch (`rlib/jit.py conditional_call`);
        // `checkgraph` rejects a Constant exitswitch outside canraise blocks.
        let (count, all_ops) = walk_ops(&inner.startblock);
        // start, isconstant(newsize), const-if, const-direct, we_are_jitted,
        // jit_conditional_call, interp-if, interp-direct, tail, return.
        assert_eq!(count, 10);
        let n = |name: &str| all_ops.iter().filter(|o| o.as_str() == name).count();
        assert_eq!(n("jit_conditional_call"), 1);
        assert_eq!(n("direct_call"), 4); // 2×isconstant + const arm + interp arm
        assert_eq!(n("setfield"), 1);
        assert_eq!(n("int_lt"), 1);
        assert_eq!(n("getarraysize"), 1);
        let start = inner.startblock.borrow();
        let start_ops: Vec<&str> = start.operations.iter().map(|o| o.opname.as_str()).collect();
        assert_eq!(
            start_ops,
            vec!["getfield", "getarraysize", "int_lt", "direct_call"]
        );
        drop(start);
        assert!(
            inner.iterblocks().into_iter().any(|block| {
                matches!(
                    &block.borrow().exitswitch,
                    Some(Hlvalue::Constant(c)) if matches!(c.value, ConstValue::SpecTag(_))
                )
            }),
            "conditional_call inlines the we_are_jitted SpecTag exitswitch"
        );
    }

    /// Minting `_ll_list_resize_ge` registers the `look_inside_iff` family
    /// and points both the constant `direct_call` and `jit_conditional_call`
    /// at `_ll_list_resize_hint_really` (the wrapper after decoration).
    #[test]
    fn build_ll_list_resize_ge_mints_look_inside_iff_family() {
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let r_int: Arc<dyn Repr> = Arc::new(IntegerRepr::new(LowLevelType::Signed, Some("int_")));
        let repr = ListRepr::new(&rtyper, r_int).expect("ListRepr::new");
        let ptr = repr.lowleveltype().clone();
        let item = LowLevelType::Signed;
        let arraycopy = mint_ll_arraycopy(&rtyper, item.clone()).expect("ll_arraycopy");
        let helper = build_ll_list_resize_ge_helper_graph(
            &rtyper,
            "_ll_list_resize_ge",
            ptr,
            item,
            &arraycopy,
        )
        .expect("build_ll_list_resize_ge_helper_graph");
        // SpecTag `we_are_jitted` on the inlined `conditional_call` arm;
        // `checkgraph` rejects a Constant exitswitch outside canraise blocks.
        checkgraph(&arraycopy.graph.as_ref().unwrap().graph.borrow());

        let graphs = ann.translator.graphs.borrow().clone();
        let names: Vec<String> = graphs.iter().map(|g| g.borrow().name.clone()).collect();
        for expected in [
            "ll_arraycopy",
            "_ll_list_resize_hint_really",
            "_ll_list_resize_hint_really_trampoline",
            "_ll_list_resize_hint_really_look_inside_iff",
            "_ll_alloc_and_set_isconstant",
        ] {
            assert!(
                names.iter().any(|n| n == expected),
                "family must mint `{expected}`, got {names:?}"
            );
        }
        for name in [
            "_ll_list_resize_hint_really",
            "_ll_list_resize_hint_really_trampoline",
        ] {
            let graph = graphs
                .iter()
                .find(|g| g.borrow().name == name)
                .unwrap_or_else(|| panic!("missing {name}"));
            checkgraph(&graph.borrow());
        }

        let inner = helper.graph.borrow();
        let cond_callees = jit_conditional_call_callees(&inner);
        assert_eq!(
            cond_callees,
            vec!["_ll_list_resize_hint_really_look_inside_iff".to_string()],
            "jit_conditional_call callee is the look_inside_iff wrapper of _ll_list_resize_hint_really"
        );
        let calls = direct_call_callees(&inner);
        assert!(
            calls
                .iter()
                .any(|(n, name)| *n == 4 && name == "_ll_list_resize_hint_really_look_inside_iff"),
            "constant arm direct_call of _ll_list_resize_hint_really, got {calls:?}"
        );
        assert!(
            calls
                .iter()
                .filter(|(_, name)| name == "_ll_alloc_and_set_isconstant")
                .count()
                >= 2,
            "isconstant(len(l.items)) and isconstant(newsize), got {calls:?}"
        );

        let orig = graphs
            .iter()
            .find(|g| g.borrow().name == "_ll_list_resize_hint_really")
            .expect("orig");
        let orig_func = orig.borrow().func.clone().expect("orig GraphFunc");
        assert!(orig_func._jit_unroll_safe_);
        assert_eq!(
            orig_func.annspecialcase.as_deref(),
            Some("specialize:call_location")
        );
        let tramp = graphs
            .iter()
            .find(|g| g.borrow().name == "_ll_list_resize_hint_really_trampoline")
            .expect("trampoline");
        let tramp_func = tramp.borrow().func.clone().expect("tramp GraphFunc");
        assert_eq!(tramp_func._jit_look_inside_, Some(false));
        let _keep = ann;
    }

    fn is_signed_zero(v: &Hlvalue) -> bool {
        matches!(
            v,
            Hlvalue::Constant(c)
                if c.value == ConstValue::Int(0)
                    && matches!(c.concretetype.as_ref(), Some(LowLevelType::Signed))
        )
    }

    /// `_ll_list_resize_hint_really` calls `rgc.ll_arraycopy(items, newitems, 0, 0, p)`.
    #[test]
    fn ll_list_resize_hint_really_arraycopy_is_five_arg_with_zero_starts() {
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let r_int: Arc<dyn Repr> = Arc::new(IntegerRepr::new(LowLevelType::Signed, Some("int_")));
        let repr = ListRepr::new(&rtyper, r_int).expect("ListRepr::new");
        let ptr = repr.lowleveltype().clone();
        let item = LowLevelType::Signed;
        let arraycopy = mint_ll_arraycopy(&rtyper, item.clone()).expect("ll_arraycopy");
        let copy_fn = sub_helper_funcptr_constant(&rtyper, &arraycopy).expect("funcptr");
        let helper = build_ll_list_resize_hint_really_helper_graph(
            &rtyper,
            "_ll_list_resize_hint_really",
            ptr,
            item,
            copy_fn,
        )
        .expect("resize");
        let inner = helper.graph.borrow();
        let mut found = None;
        for block in inner.iterblocks() {
            for op in &block.borrow().operations {
                if op.opname == "direct_call"
                    && op.args.first().and_then(direct_call_func_name).as_deref()
                        == Some("ll_arraycopy")
                {
                    found = Some(op.args.clone());
                }
            }
        }
        let args = found.expect("resize must call ll_arraycopy");
        assert_eq!(args.len(), 6, "func + 5 args, got {args:?}");
        assert!(
            is_signed_zero(&args[3]),
            "source_start (args[2] of ll_arraycopy) is Signed 0: {:?}",
            args[3]
        );
        assert!(
            is_signed_zero(&args[4]),
            "dest_start (args[3] of ll_arraycopy) is Signed 0: {:?}",
            args[4]
        );
        let copy_graph = arraycopy.graph.as_ref().expect("ll_arraycopy graph");
        let copy_start = copy_graph.graph.borrow().startblock.clone();
        let copy_ops: Vec<String> = copy_start
            .borrow()
            .operations
            .iter()
            .map(|op| op.opname.clone())
            .collect();
        assert_eq!(
            copy_ops,
            vec!["int_le".to_string()],
            "rgc.ll_arraycopy starts with length <= 1: {copy_ops:?}"
        );
        let _keep = ann;
    }

    /// `_ll_list_resize_le` (`lltypesystem/rlist.py`): `cond = newsize <
    /// (len(l.items) >> 1) - 5`; `overallocate=False`.
    #[test]
    fn build_ll_list_resize_le_uses_rshift_sub_cond() {
        let ptr = resized_list_lltype();
        let helper = build_ll_list_resize_le_graph(
            "_ll_list_resize_le",
            ptr,
            LowLevelType::Signed,
            dummy_funcptr_const(),
            dummy_funcptr_const(),
        )
        .expect("build_ll_list_resize_le_graph");
        assert_eq!(helper.func.name, "_ll_list_resize_le");
        let inner = helper.graph.borrow();
        let (count, all_ops) = walk_ops(&inner.startblock);
        assert_eq!(count, 10);
        let n = |name: &str| all_ops.iter().filter(|o| o.as_str() == name).count();
        assert_eq!(n("jit_conditional_call"), 1);
        assert_eq!(n("setfield"), 1);
        assert_eq!(n("int_rshift"), 1);
        assert_eq!(n("int_sub"), 1);
        let start = inner.startblock.borrow();
        let start_ops: Vec<&str> = start.operations.iter().map(|o| o.opname.as_str()).collect();
        assert_eq!(
            start_ops,
            vec![
                "getfield",
                "getarraysize",
                "int_rshift",
                "int_sub",
                "int_lt",
                "direct_call"
            ]
        );
    }

    /// CHAR items (`ll_null_item` is None): `ll_listdelslice_startonly` is
    /// `direct_call(_ll_list_resize_le, l, start)` with no `setitem_fast`.
    #[test]
    fn ll_listdelslice_startonly_char_skips_nulling() {
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let ptr = resized_list_lltype();
        let item = LowLevelType::Char;
        let arraycopy = mint_ll_arraycopy(&rtyper, item.clone()).expect("ll_arraycopy");
        let resize_le = rtyper
            .lowlevel_helper_function_with_builder(
                "_ll_list_resize_le".to_string(),
                vec![ptr.clone(), LowLevelType::Signed],
                LowLevelType::Void,
                {
                    let ptr = ptr.clone();
                    let item = item.clone();
                    move |rtyper, _a, _res| {
                        build_ll_list_resize_le_helper_graph(
                            rtyper,
                            "_ll_list_resize_le",
                            ptr.clone(),
                            item.clone(),
                            &arraycopy,
                        )
                    }
                },
            )
            .expect("_ll_list_resize_le");
        let helper = build_ll_listdelslice_startonly_helper_graph(
            "ll_listdelslice_startonly",
            ListLayout::Resized,
            ptr,
            item,
            Some(sub_helper_funcptr_constant(&rtyper, &resize_le).expect("resize")),
            None,
        )
        .expect("ll_listdelslice_startonly CHAR");
        let inner = helper.graph.borrow();
        let start = inner.startblock.borrow();
        let start_ops: Vec<&str> = start.operations.iter().map(|o| o.opname.as_str()).collect();
        assert_eq!(
            start_ops,
            vec![
                "int_ge",
                "debug_assert",
                "getfield",
                "int_le",
                "debug_assert"
            ]
        );
        assert_eq!(
            debug_assert_msgs(&start.operations),
            vec![
                "del l[start:] with unexpectedly negative start".to_string(),
                "del l[start:] with start > len(l)".to_string(),
            ]
        );
        drop(start);
        let callees = direct_call_callees(&inner);
        assert!(
            callees.iter().any(|(_, name)| name == "_ll_list_resize_le"),
            "CHAR delslice must call _ll_list_resize_le, got {callees:?}"
        );
        assert!(
            !callees.iter().any(|(_, name)| name == "ll_setitem_fast"),
            "CHAR items skip the nulling loop, got {callees:?}"
        );
        assert_eq!(
            helper.func.oopspec.as_deref(),
            Some("list.delslice_startonly(l, start)"),
            "builder stamps `@jit.oopspec` (`rlist.py` ll_listdelslice_startonly)"
        );
        let _keep = ann;
    }

    /// Ptr items: null from `ll_length - 1` down to `start`, then
    /// `_ll_list_resize_le`.
    #[test]
    fn ll_listdelslice_startonly_ptr_nulls_then_resize_le() {
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let ptr = resized_list_lltype();
        let item_ll = crate::translator::rtyper::lltypesystem::lltype::GCREF.clone();
        assert!(
            list_item_is_ptr(&item_ll),
            "GCREF ITEM must be a Ptr, got {item_ll:?}"
        );
        let arraycopy = mint_ll_arraycopy(&rtyper, item_ll.clone()).expect("ll_arraycopy");
        let resize_le = rtyper
            .lowlevel_helper_function_with_builder(
                "_ll_list_resize_le".to_string(),
                vec![ptr.clone(), LowLevelType::Signed],
                LowLevelType::Void,
                {
                    let ptr = ptr.clone();
                    let item = item_ll.clone();
                    move |rtyper, _a, _res| {
                        build_ll_list_resize_le_helper_graph(
                            rtyper,
                            "_ll_list_resize_le",
                            ptr.clone(),
                            item.clone(),
                            &arraycopy,
                        )
                    }
                },
            )
            .expect("_ll_list_resize_le");
        let setitem_fast = rtyper
            .lowlevel_helper_function_with_builder(
                "ll_setitem_fast".to_string(),
                vec![ptr.clone(), LowLevelType::Signed, item_ll.clone()],
                LowLevelType::Void,
                {
                    let ptr = ptr.clone();
                    let item = item_ll.clone();
                    move |_r, _a, _res| {
                        build_ll_setitem_fast_helper_graph(
                            "ll_setitem_fast",
                            ptr.clone(),
                            item.clone(),
                        )
                    }
                },
            )
            .expect("ll_setitem_fast");
        let helper = build_ll_listdelslice_startonly_helper_graph(
            "ll_listdelslice_startonly",
            ListLayout::Resized,
            ptr,
            item_ll,
            Some(sub_helper_funcptr_constant(&rtyper, &resize_le).expect("resize")),
            Some(sub_helper_funcptr_constant(&rtyper, &setitem_fast).expect("setitem")),
        )
        .expect("ll_listdelslice_startonly Ptr");
        let inner = helper.graph.borrow();
        let start = inner.startblock.borrow();
        let start_ops: Vec<&str> = start.operations.iter().map(|o| o.opname.as_str()).collect();
        assert_eq!(
            start_ops,
            vec![
                "int_ge",
                "debug_assert",
                "getfield",
                "int_le",
                "debug_assert",
                "int_sub"
            ]
        );
        assert_eq!(
            debug_assert_msgs(&start.operations),
            vec![
                "del l[start:] with unexpectedly negative start".to_string(),
                "del l[start:] with start > len(l)".to_string(),
            ]
        );
        drop(start);
        let callees = direct_call_callees(&inner);
        assert!(
            callees.iter().any(|(_, name)| name == "ll_setitem_fast"),
            "Ptr items null through ll_setitem_fast, got {callees:?}"
        );
        assert!(
            callees.iter().any(|(_, name)| name == "_ll_list_resize_le"),
            "Ptr delslice must call _ll_list_resize_le, got {callees:?}"
        );
        let (_, all_ops) = walk_ops(&inner.startblock);
        assert!(
            all_ops.iter().any(|o| o == "int_ge"),
            "nulling loop is while j >= newlength"
        );
        let _keep = ann;
    }

    /// CHAR items: `ll_listdelslice_startstop` asserts, clamps, arraymoves,
    /// then `_ll_list_resize_le` with no `setitem_fast`.
    #[test]
    fn ll_listdelslice_startstop_char_skips_nulling() {
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let ptr = resized_list_lltype();
        let item = LowLevelType::Char;
        let items_ptr = items_array_ptr_lltype(&item);
        let arraycopy = mint_ll_arraycopy(&rtyper, item.clone()).expect("ll_arraycopy");
        let resize_le = rtyper
            .lowlevel_helper_function_with_builder(
                "_ll_list_resize_le".to_string(),
                vec![ptr.clone(), LowLevelType::Signed],
                LowLevelType::Void,
                {
                    let ptr = ptr.clone();
                    let item = item.clone();
                    move |rtyper, _a, _res| {
                        build_ll_list_resize_le_helper_graph(
                            rtyper,
                            "_ll_list_resize_le",
                            ptr.clone(),
                            item.clone(),
                            &arraycopy,
                        )
                    }
                },
            )
            .expect("_ll_list_resize_le");
        let arraymove = rtyper
            .lowlevel_helper_function_with_builder(
                "ll_arraymove".to_string(),
                vec![
                    items_ptr,
                    LowLevelType::Signed,
                    LowLevelType::Signed,
                    LowLevelType::Signed,
                ],
                LowLevelType::Void,
                {
                    let item = item.clone();
                    move |_r, _a, _res| {
                        let item = item.clone();
                        let items_ptr = items_array_ptr_lltype(&item);
                        build_ll_arraymove_helper_graph_with_items_ptr(
                            "ll_arraymove",
                            item,
                            items_ptr,
                        )
                    }
                },
            )
            .expect("ll_arraymove");
        let helper = build_ll_listdelslice_startstop_helper_graph(
            "ll_listdelslice_startstop",
            ListLayout::Resized,
            ptr,
            item,
            Some(sub_helper_funcptr_constant(&rtyper, &resize_le).expect("resize")),
            sub_helper_funcptr_constant(&rtyper, &arraymove).expect("arraymove"),
            None,
        )
        .expect("ll_listdelslice_startstop CHAR");
        let inner = helper.graph.borrow();
        checkgraph(&inner);
        let start = inner.startblock.borrow();
        let start_ops: Vec<&str> = start.operations.iter().map(|o| o.opname.as_str()).collect();
        assert_eq!(
            start_ops,
            vec![
                "getfield",
                "int_ge",
                "debug_assert",
                "int_le",
                "debug_assert",
                "int_ge",
                "debug_assert",
                "int_gt"
            ]
        );
        assert_eq!(
            debug_assert_msgs(&start.operations),
            vec![
                "del l[start:x] with unexpectedly negative start".to_string(),
                "del l[start:x] with start > len(l)".to_string(),
                "del l[x:y] with x > y".to_string(),
            ]
        );
        drop(start);
        assert_eq!(
            helper.func.oopspec.as_deref(),
            Some("list.delslice_startstop(l, start, stop)"),
            "builder stamps `ll_listdelslice_startstop.oopspec` (`rlist.py`)"
        );
        let callees = direct_call_callees(&inner);
        assert!(
            callees.iter().any(|(_, name)| name == "ll_arraymove"),
            "startstop must call ll_arraymove, got {callees:?}"
        );
        assert!(
            callees.iter().any(|(_, name)| name == "_ll_list_resize_le"),
            "startstop must call _ll_list_resize_le, got {callees:?}"
        );
        assert!(
            !callees.iter().any(|(_, name)| name == "ll_setitem_fast"),
            "CHAR items skip the nulling loop, got {callees:?}"
        );
        let _keep = ann;
    }

    /// Ptr items: startstop nulls from `length - 1` down to `newlength`.
    #[test]
    fn ll_listdelslice_startstop_ptr_nulls_then_resize_le() {
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let ptr = resized_list_lltype();
        let item_ll = crate::translator::rtyper::lltypesystem::lltype::GCREF.clone();
        let items_ptr = items_array_ptr_lltype(&item_ll);
        let arraycopy = mint_ll_arraycopy(&rtyper, item_ll.clone()).expect("ll_arraycopy");
        let resize_le = rtyper
            .lowlevel_helper_function_with_builder(
                "_ll_list_resize_le".to_string(),
                vec![ptr.clone(), LowLevelType::Signed],
                LowLevelType::Void,
                {
                    let ptr = ptr.clone();
                    let item = item_ll.clone();
                    move |rtyper, _a, _res| {
                        build_ll_list_resize_le_helper_graph(
                            rtyper,
                            "_ll_list_resize_le",
                            ptr.clone(),
                            item.clone(),
                            &arraycopy,
                        )
                    }
                },
            )
            .expect("_ll_list_resize_le");
        let arraymove = rtyper
            .lowlevel_helper_function_with_builder(
                "ll_arraymove".to_string(),
                vec![
                    items_ptr,
                    LowLevelType::Signed,
                    LowLevelType::Signed,
                    LowLevelType::Signed,
                ],
                LowLevelType::Void,
                {
                    let item = item_ll.clone();
                    move |_r, _a, _res| {
                        let item = item.clone();
                        let items_ptr = items_array_ptr_lltype(&item);
                        build_ll_arraymove_helper_graph_with_items_ptr(
                            "ll_arraymove",
                            item,
                            items_ptr,
                        )
                    }
                },
            )
            .expect("ll_arraymove");
        let setitem_fast = rtyper
            .lowlevel_helper_function_with_builder(
                "ll_setitem_fast".to_string(),
                vec![ptr.clone(), LowLevelType::Signed, item_ll.clone()],
                LowLevelType::Void,
                {
                    let ptr = ptr.clone();
                    let item = item_ll.clone();
                    move |_r, _a, _res| {
                        build_ll_setitem_fast_helper_graph(
                            "ll_setitem_fast",
                            ptr.clone(),
                            item.clone(),
                        )
                    }
                },
            )
            .expect("ll_setitem_fast");
        let helper = build_ll_listdelslice_startstop_helper_graph(
            "ll_listdelslice_startstop",
            ListLayout::Resized,
            ptr,
            item_ll,
            Some(sub_helper_funcptr_constant(&rtyper, &resize_le).expect("resize")),
            sub_helper_funcptr_constant(&rtyper, &arraymove).expect("arraymove"),
            Some(sub_helper_funcptr_constant(&rtyper, &setitem_fast).expect("setitem")),
        )
        .expect("ll_listdelslice_startstop Ptr");
        let inner = helper.graph.borrow();
        checkgraph(&inner);
        let start = inner.startblock.borrow();
        assert_eq!(
            debug_assert_msgs(&start.operations),
            vec![
                "del l[start:x] with unexpectedly negative start".to_string(),
                "del l[start:x] with start > len(l)".to_string(),
                "del l[x:y] with x > y".to_string(),
            ]
        );
        drop(start);
        let callees = direct_call_callees(&inner);
        assert!(
            callees.iter().any(|(_, name)| name == "ll_arraymove"),
            "startstop must call ll_arraymove, got {callees:?}"
        );
        assert!(
            callees.iter().any(|(_, name)| name == "ll_setitem_fast"),
            "Ptr items null through ll_setitem_fast, got {callees:?}"
        );
        assert!(
            callees.iter().any(|(_, name)| name == "_ll_list_resize_le"),
            "startstop must call _ll_list_resize_le, got {callees:?}"
        );
        let _keep = ann;
    }

    /// `del l[n:]` on a resized list mints `ll_listdelslice_startonly` and
    /// `_ll_list_resize_le`. Signed items skip `ll_setitem_fast`.
    #[test]
    fn translate_operation_delslice_startonly_emits_startonly_helper() {
        use crate::annotator::model::s_none;
        use crate::flowspace::model::{Constant, SpaceOperation};
        use std::cell::RefCell as StdRef;

        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let r_int: Arc<dyn Repr> = Arc::new(IntegerRepr::new(LowLevelType::Signed, Some("int_")));
        let r_list: Arc<dyn Repr> =
            Arc::new(ListRepr::new(&rtyper, r_int.clone()).expect("ListRepr::new"));
        let list_lltype = r_list.lowleveltype().clone();

        let v_lst = Variable::new();
        v_lst.set_concretetype(Some(list_lltype));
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
        let llops = Rc::new(StdRef::new(LowLevelOpList::new(rtyper.clone(), None)));
        let hop = HighLevelOp::new(rtyper.clone(), spaceop, Vec::new(), llops);
        hop.args_v.borrow_mut().push(v_lst_h);
        hop.args_s.borrow_mut().push(SomeValue::Impossible);
        hop.args_r.borrow_mut().push(Some(r_list.clone()));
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

        rtyper
            .translate_operation(&hop)
            .expect("translate_operation delslice must dispatch to rtype_delslice");
        let ops = hop.llops.borrow();
        let direct_calls = ops
            .ops
            .iter()
            .filter(|op| op.opname == "direct_call")
            .count();
        assert_eq!(
            direct_calls,
            1,
            "expected a single ll_listdelslice_startonly direct_call, got {:?}",
            ops.ops.iter().map(|op| &op.opname).collect::<Vec<_>>()
        );
        let translator = ann.translator.clone();
        let names: Vec<String> = translator
            .graphs
            .borrow()
            .iter()
            .map(|g| g.borrow().name.clone())
            .collect();
        assert!(
            names.iter().any(|n| n == "ll_listdelslice_startonly"),
            "delslice [start:] must mint ll_listdelslice_startonly, got {names:?}"
        );
        assert!(
            names
                .iter()
                .any(|n| n == "ll_listdelslice_startonly_look_inside_iff"),
            "delslice [start:] must mint the look_inside_iff wrapper, got {names:?}"
        );
        assert!(
            names
                .iter()
                .any(|n| n == "ll_listdelslice_startonly_trampoline"),
            "delslice [start:] must mint the look_inside_iff trampoline, got {names:?}"
        );
        assert!(
            names.iter().any(|n| n == "_ll_list_resize_le"),
            "delslice [start:] must mint _ll_list_resize_le, got {names:?}"
        );
        assert!(
            !names.iter().any(|n| n == "ll_setitem_fast"),
            "Signed items skip nulling, got {names:?}"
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
        let find = |name: &str| {
            translator
                .graphs
                .borrow()
                .iter()
                .find(|g| g.borrow().name == name)
                .unwrap_or_else(|| panic!("missing graph {name}"))
                .clone()
        };
        let orig_func = find("ll_listdelslice_startonly")
            .borrow()
            .func
            .as_ref()
            .cloned()
            .expect("orig GraphFunc");
        assert_eq!(
            orig_func.oopspec, None,
            "look_inside_iff deletes orig oopspec (`rlib/jit.py look_inside_iff`)"
        );
        let tramp_func = find("ll_listdelslice_startonly_trampoline")
            .borrow()
            .func
            .as_ref()
            .cloned()
            .expect("trampoline GraphFunc");
        assert_eq!(
            tramp_func.oopspec.as_deref(),
            Some("list.delslice_startonly(l, start)"),
            "look_inside_iff moves oopspec onto the trampoline"
        );
    }

    /// `del l[a:b]` on a resized list mints `ll_listdelslice_startstop`,
    /// `ll_arraymove`, and `_ll_list_resize_le`.
    #[test]
    fn translate_operation_delslice_startstop_emits_startstop_helper() {
        use crate::flowspace::model::SpaceOperation;
        use std::cell::RefCell as StdRef;

        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let r_int: Arc<dyn Repr> = Arc::new(IntegerRepr::new(LowLevelType::Signed, Some("int_")));
        let r_list: Arc<dyn Repr> =
            Arc::new(ListRepr::new(&rtyper, r_int.clone()).expect("ListRepr::new"));
        let list_lltype = r_list.lowleveltype().clone();

        let v_lst = Variable::new();
        v_lst.set_concretetype(Some(list_lltype));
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
        let llops = Rc::new(StdRef::new(LowLevelOpList::new(rtyper.clone(), None)));
        let hop = HighLevelOp::new(rtyper.clone(), spaceop, Vec::new(), llops);
        hop.args_v.borrow_mut().push(v_lst_h);
        hop.args_s.borrow_mut().push(SomeValue::Impossible);
        hop.args_r.borrow_mut().push(Some(r_list.clone()));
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

        rtyper
            .translate_operation(&hop)
            .expect("translate_operation delslice startstop must dispatch to rtype_delslice");
        let ops = hop.llops.borrow();
        let direct_calls = ops
            .ops
            .iter()
            .filter(|op| op.opname == "direct_call")
            .count();
        assert_eq!(
            direct_calls,
            1,
            "expected a single ll_listdelslice_startstop direct_call, got {:?}",
            ops.ops.iter().map(|op| &op.opname).collect::<Vec<_>>()
        );
        let translator = ann.translator.clone();
        let names: Vec<String> = translator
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
            names.iter().any(|n| n == "_ll_list_resize_le"),
            "delslice [start:stop] must mint _ll_list_resize_le, got {names:?}"
        );
        assert!(
            !names.iter().any(|n| n == "ll_setitem_fast"),
            "Signed items skip nulling, got {names:?}"
        );
        let startstop = translator
            .graphs
            .borrow()
            .iter()
            .find(|g| g.borrow().name == "ll_listdelslice_startstop")
            .expect("ll_listdelslice_startstop graph")
            .clone();
        assert_eq!(
            startstop
                .borrow()
                .func
                .as_ref()
                .and_then(|f| f.oopspec.clone())
                .as_deref(),
            Some("list.delslice_startstop(l, start, stop)"),
            "startstop graph carries `ll_listdelslice_startstop.oopspec`"
        );
    }

    /// `Vec<u8>` (bytearray `_delitem_slice_helper` receiver) is not
    /// `RustVecRepr`: `u8` is not a one-word Vec item, so
    /// `project_rust_vec` is None and `project_struct_field_type` yields
    /// `SomeList`. After `SomeList.delslice` → `listdef.resize()`,
    /// `getrepr` is `ListRepr` and `rtype_delslice` already exists.
    #[test]
    fn vec_u8_delslice_receiver_is_listrepr() {
        use crate::annotator::bookkeeper::Bookkeeper;
        use crate::annotator::model::s_none;
        use crate::flowspace::model::{Constant, SpaceOperation};
        use std::cell::RefCell as StdRef;

        assert_eq!(
            majit_ir::rvec::rust_vec_item_kind_for_spelling(
                "Vec<u8>",
                crate::layout::target_word_size()
            ),
            None,
            "u8 is not a one-word Vec item"
        );
        let bk = Rc::new(Bookkeeper::new());
        assert!(
            bk.project_rust_vec("Vec<u8>").is_none(),
            "project_rust_vec is None for Vec<u8>"
        );
        let s = bk.project_struct_field_type("Vec<u8>");
        let SomeValue::List(list) = &s else {
            panic!("Vec<u8> annotates as SomeList, got {s:?}");
        };
        assert!(
            !list.listdef.listitem_rc().borrow().resized,
            "fresh Vec<u8> ListDef is not resized"
        );
        list.listdef
            .resize()
            .expect("SomeList.delslice calls listdef.resize()");
        assert!(
            list.listdef.listitem_rc().borrow().resized,
            "delslice marks the ListDef resized"
        );

        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let r_list = rtyper.getrepr(&s).expect("getrepr Vec<u8> after resize");
        assert_eq!(
            r_list.class_name(),
            "ListRepr",
            "resized Vec<u8> is ListRepr, not RustVecRepr"
        );

        let r_int: Arc<dyn Repr> = Arc::new(IntegerRepr::new(LowLevelType::Signed, Some("int_")));
        let v_lst = Variable::new();
        v_lst.set_concretetype(Some(r_list.lowleveltype().clone()));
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
        let llops = Rc::new(StdRef::new(LowLevelOpList::new(rtyper.clone(), None)));
        let hop = HighLevelOp::new(rtyper.clone(), spaceop, Vec::new(), llops);
        hop.args_v.borrow_mut().push(v_lst_h);
        hop.args_s.borrow_mut().push(s.clone());
        hop.args_r.borrow_mut().push(Some(r_list.clone()));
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
            .expect("ListRepr rtype_delslice completes for the Vec<u8> receiver");
        let _keep = (ann, bk);
    }

    /// `ListLayout::RustVec` startonly: length is `getfield(l, "len")`,
    /// the shrink is `setfield(l, "len", start)` (`emit_rustvec_len_store`),
    /// no `_ll_list_resize_le`.
    #[test]
    fn ll_listdelslice_startonly_rustvec_stores_len() {
        let helper = build_ll_listdelslice_startonly_helper_graph(
            "ll_listdelslice_startonly",
            ListLayout::RustVec,
            crate::translator::rtyper::rrustvec::rust_vec_lltype(&LowLevelType::Signed),
            LowLevelType::Signed,
            None,
            None,
        )
        .expect("ll_listdelslice_startonly RustVec");
        let inner = helper.graph.borrow();
        let start = inner.startblock.borrow();
        let start_ops: Vec<&str> = start.operations.iter().map(|o| o.opname.as_str()).collect();
        assert_eq!(
            start_ops,
            vec![
                "int_ge",
                "debug_assert",
                "getfield",
                "int_le",
                "debug_assert"
            ]
        );
        match &start.operations[2].args[1] {
            Hlvalue::Constant(c) => match &c.value {
                ConstValue::ByteStr(b) => assert_eq!(b.as_slice(), b"len"),
                other => panic!("length field const, got {other:?}"),
            },
            other => panic!("getfield field name, got {other:?}"),
        }
        drop(start);
        let callees = direct_call_callees(&inner);
        assert!(
            !callees.iter().any(|(_, name)| name == "_ll_list_resize_le"),
            "RustVec has no _ll_list_resize_le analog, got {callees:?}"
        );
        let (_, all_ops) = walk_ops(&inner.startblock);
        assert!(
            all_ops.iter().any(|o| o == "setfield"),
            "RustVec shrink is setfield(l, \"len\", start), got {all_ops:?}"
        );
        assert_eq!(
            helper.func.oopspec.as_deref(),
            Some("list.delslice_startonly(l, start)")
        );
    }

    /// `ListRepr.rtype_method("append")` still mints `ll_append` through
    /// `_ll_list_resize_ge`.
    #[test]
    fn resized_list_append_emits_direct_call_to_ll_append() {
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let list_repr: Arc<ListRepr> = Arc::new(
            ListRepr::new(&rtyper, signed_repr() as Arc<dyn Repr>).expect("ListRepr::new"),
        );
        let list_lltype = list_repr.lowleveltype().clone();
        let item_repr = list_repr.item_repr.clone();
        let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            None,
        )));
        let v_list = Variable::new();
        v_list.set_concretetype(Some(list_lltype));
        let v_item = Variable::new();
        v_item.set_concretetype(Some(LowLevelType::Signed));
        let v_result = Variable::new();
        v_result.set_concretetype(Some(LowLevelType::Void));
        let hop = HighLevelOp::new(
            rtyper.clone(),
            SpaceOperation::new(
                "simple_call".to_string(),
                vec![Hlvalue::Variable(v_list), Hlvalue::Variable(v_item)],
                Hlvalue::Variable(v_result),
            ),
            Vec::new(),
            llops.clone(),
        );
        hop.args_v.borrow_mut().extend(hop.spaceop.args.clone());
        hop.args_s.borrow_mut().extend([
            SomeValue::List(SomeList::new(ListDef::new(
                None,
                SomeValue::Integer(SomeInteger::new(false, false)),
                /* mutated */ true,
                /* resized */ true,
            ))),
            SomeValue::Integer(SomeInteger::new(false, false)),
        ]);
        hop.args_r
            .borrow_mut()
            .extend([Some(list_repr.clone() as Arc<dyn Repr>), Some(item_repr)]);

        let result = list_repr
            .rtype_method("append", &hop)
            .unwrap_or_else(|err| panic!("list append: {err:?}"));
        assert!(result.is_some());
        let ops = llops.borrow();
        assert_eq!(ops.ops.len(), 1);
        assert_eq!(ops.ops[0].opname, "direct_call");
        let Hlvalue::Constant(c) = &ops.ops[0].args[0] else {
            panic!("expected Constant funcptr as direct_call arg 0");
        };
        let dbg = format!("{:?}", c.value);
        assert!(dbg.contains("ll_append"), "expected 'll_append' in {dbg}");
        let graphs = ann.translator.graphs.borrow().clone();
        let names: Vec<String> = graphs.iter().map(|g| g.borrow().name.clone()).collect();
        for expected in [
            "ll_append",
            "_ll_list_resize_ge",
            "_ll_list_resize_hint_really",
            "_ll_list_resize_hint_really_look_inside_iff",
            "ll_arraycopy",
            "ll_setitem_fast",
        ] {
            assert!(
                names.iter().any(|n| n == expected),
                "append must mint `{expected}`, got {names:?}"
            );
        }
        let _keep = ann;
    }

    fn mint_ll_pop_default_for_test(
        rtyper: &RPythonTyper,
        ptr: LowLevelType,
        item: LowLevelType,
        checkidx: bool,
    ) -> PyGraph {
        let arraycopy = mint_ll_arraycopy(rtyper, item.clone()).expect("ll_arraycopy");
        let getitem_fast = rtyper
            .lowlevel_helper_function_with_builder(
                "ll_getitem_fast".to_string(),
                vec![ptr.clone(), LowLevelType::Signed],
                item.clone(),
                {
                    let ptr = ptr.clone();
                    let item = item.clone();
                    move |_r, _a, _res| {
                        build_ll_getitem_fast_helper_graph(
                            "ll_getitem_fast",
                            ptr.clone(),
                            item.clone(),
                        )
                    }
                },
            )
            .expect("ll_getitem_fast");
        let setitem_fast = rtyper
            .lowlevel_helper_function_with_builder(
                "ll_setitem_fast".to_string(),
                vec![ptr.clone(), LowLevelType::Signed, item.clone()],
                LowLevelType::Void,
                {
                    let ptr = ptr.clone();
                    let item = item.clone();
                    move |_r, _a, _res| {
                        build_ll_setitem_fast_helper_graph(
                            "ll_setitem_fast",
                            ptr.clone(),
                            item.clone(),
                        )
                    }
                },
            )
            .expect("ll_setitem_fast");
        let resize_le = rtyper
            .lowlevel_helper_function_with_builder(
                "_ll_list_resize_le".to_string(),
                vec![ptr.clone(), LowLevelType::Signed],
                LowLevelType::Void,
                {
                    let ptr = ptr.clone();
                    let item = item.clone();
                    move |rtyper, _a, _res| {
                        build_ll_list_resize_le_helper_graph(
                            rtyper,
                            "_ll_list_resize_le",
                            ptr.clone(),
                            item.clone(),
                            &arraycopy,
                        )
                    }
                },
            )
            .expect("_ll_list_resize_le");
        let name = if checkidx {
            "ll_pop_default"
        } else {
            "ll_pop_default_nocheck"
        };
        build_ll_pop_default_helper_graph(
            rtyper,
            name,
            checkidx,
            ptr,
            item,
            &getitem_fast,
            &setitem_fast,
            &resize_le,
        )
        .expect("build_ll_pop_default_helper_graph")
    }

    /// rlist.py `ll_pop_default` with `func is dum_checkidx`: empty list
    /// raises IndexError; the live path calls `ll_getitem_fast` and
    /// `_ll_list_resize_le`.
    #[test]
    fn build_ll_pop_default_checked_raises_indexerror_on_empty() {
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let helper = mint_ll_pop_default_for_test(
            &rtyper,
            resized_list_lltype(),
            LowLevelType::Signed,
            /* checkidx */ true,
        );
        assert_eq!(helper.func.name, "ll_pop_default");
        assert_eq!(
            count_links_to_exceptblock(&helper),
            1,
            "checked ll_pop_default raises IndexError when length == 0"
        );
        let inner = helper.graph.borrow();
        let callees = direct_call_callees(&inner);
        assert!(
            callees.iter().any(|(_, name)| name == "ll_getitem_fast"),
            "checked ll_pop_default must call ll_getitem_fast, got {callees:?}"
        );
        assert!(
            callees.iter().any(|(_, name)| name == "_ll_list_resize_le"),
            "checked ll_pop_default must call _ll_list_resize_le, got {callees:?}"
        );
        let _keep = ann;
    }

    /// rlist.py `ll_pop_default` with `func is dum_nocheck`: no IndexError
    /// raise, still calls `ll_getitem_fast` and `_ll_list_resize_le`.
    #[test]
    fn build_ll_pop_default_nocheck_has_no_indexerror_raise() {
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let helper = mint_ll_pop_default_for_test(
            &rtyper,
            resized_list_lltype(),
            LowLevelType::Signed,
            /* checkidx */ false,
        );
        assert_eq!(helper.func.name, "ll_pop_default_nocheck");
        assert_eq!(
            count_links_to_exceptblock(&helper),
            0,
            "nocheck ll_pop_default must not raise IndexError"
        );
        let inner = helper.graph.borrow();
        let callees = direct_call_callees(&inner);
        assert!(
            callees.iter().any(|(_, name)| name == "ll_getitem_fast"),
            "nocheck ll_pop_default must call ll_getitem_fast, got {callees:?}"
        );
        assert!(
            callees.iter().any(|(_, name)| name == "_ll_list_resize_le"),
            "nocheck ll_pop_default must call _ll_list_resize_le, got {callees:?}"
        );
        let _keep = ann;
    }

    /// `ll_null_item` is a nullptr for Ptr items (`rlist.py`): write it
    /// through `ll_setitem_fast`. Signed items skip that store.
    #[test]
    fn build_ll_pop_default_nulls_ptr_items_not_signed() {
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let ptr = resized_list_lltype();
        let signed = mint_ll_pop_default_for_test(
            &rtyper,
            ptr.clone(),
            LowLevelType::Signed,
            /* checkidx */ true,
        );
        let signed_callees = direct_call_callees(&signed.graph.borrow());
        assert!(
            !signed_callees
                .iter()
                .any(|(_, name)| name == "ll_setitem_fast"),
            "Signed items skip ll_null_item, got {signed_callees:?}"
        );

        let item_ll = crate::translator::rtyper::lltypesystem::lltype::GCREF.clone();
        assert!(
            list_item_is_ptr(&item_ll),
            "GCREF ITEM must be a Ptr, got {item_ll:?}"
        );
        let ptr_items =
            mint_ll_pop_default_for_test(&rtyper, ptr, item_ll, /* checkidx */ true);
        let ptr_callees = direct_call_callees(&ptr_items.graph.borrow());
        assert!(
            ptr_callees
                .iter()
                .any(|(_, name)| name == "ll_setitem_fast"),
            "Ptr items null through ll_setitem_fast, got {ptr_callees:?}"
        );
        let _keep = ann;
    }

    /// `ListRepr.rtype_method("pop")` default form rtypes to a
    /// `direct_call` of `ll_pop_default` (`rlist.py` `rtype_method_pop`)
    /// and recasts the item result.
    #[test]
    fn resized_list_pop_default_emits_direct_call_to_ll_pop_default() {
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let list_repr: Arc<ListRepr> = Arc::new(
            ListRepr::new(&rtyper, signed_repr() as Arc<dyn Repr>).expect("ListRepr::new"),
        );
        let list_lltype = list_repr.lowleveltype().clone();
        let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            None,
        )));
        let v_list = Variable::new();
        v_list.set_concretetype(Some(list_lltype));
        let v_result = Variable::new();
        v_result.set_concretetype(Some(LowLevelType::Signed));
        let exitblock = std::rc::Rc::new(std::cell::RefCell::new(Block::new(vec![])));
        let cls_index = crate::flowspace::model::HOST_ENV
            .lookup_exception_class("IndexError")
            .expect("IndexError class");
        let link_index = std::rc::Rc::new(std::cell::RefCell::new(Link::new(
            vec![],
            Some(exitblock),
            Some(Hlvalue::Constant(Constant::new(ConstValue::HostObject(
                cls_index,
            )))),
        )));
        let hop = HighLevelOp::new(
            rtyper.clone(),
            SpaceOperation::new(
                "simple_call".to_string(),
                vec![Hlvalue::Variable(v_list)],
                Hlvalue::Variable(v_result),
            ),
            vec![link_index],
            llops.clone(),
        );
        hop.args_v.borrow_mut().extend(hop.spaceop.args.clone());
        hop.args_s
            .borrow_mut()
            .extend([SomeValue::List(SomeList::new(ListDef::new(
                None,
                SomeValue::Integer(SomeInteger::new(false, false)),
                /* mutated */ true,
                /* resized */ true,
            )))]);
        hop.args_r
            .borrow_mut()
            .extend([Some(list_repr.clone() as Arc<dyn Repr>)]);

        let result = list_repr
            .rtype_method("pop", &hop)
            .unwrap_or_else(|err| panic!("list pop: {err:?}"));
        assert!(matches!(result, Some(Hlvalue::Variable(_))));
        let ops = llops.borrow();
        assert_eq!(ops.ops.len(), 1);
        assert_eq!(ops.ops[0].opname, "direct_call");
        assert!(
            ops._called_exception_is_here_or_cannot_occur,
            "rtype_method_pop must call hop.exception_is_here()"
        );
        let Hlvalue::Constant(c) = &ops.ops[0].args[0] else {
            panic!("expected Constant funcptr as direct_call arg 0");
        };
        let dbg = format!("{:?}", c.value);
        assert!(
            dbg.contains("ll_pop_default") && !dbg.contains("ll_pop_default_nocheck"),
            "expected checked 'll_pop_default' in {dbg}"
        );
        let graphs = ann.translator.graphs.borrow().clone();
        let names: Vec<String> = graphs.iter().map(|g| g.borrow().name.clone()).collect();
        for expected in [
            "ll_pop_default",
            "ll_getitem_fast",
            "ll_setitem_fast",
            "_ll_list_resize_le",
        ] {
            assert!(
                names.iter().any(|n| n == expected),
                "pop must mint `{expected}`, got {names:?}"
            );
        }
        let _keep = ann;
    }

    /// Indexed `lst.pop(i)` still names the unported upstream helper
    /// (`ll_pop_zero` / `ll_pop_nonneg` / `ll_pop`).
    #[test]
    fn resized_list_pop_with_index_is_deferred() {
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let list_repr: Arc<ListRepr> = Arc::new(
            ListRepr::new(&rtyper, signed_repr() as Arc<dyn Repr>).expect("ListRepr::new"),
        );
        let list_lltype = list_repr.lowleveltype().clone();
        let llops = std::rc::Rc::new(std::cell::RefCell::new(LowLevelOpList::new(
            rtyper.clone(),
            None,
        )));
        let v_list = Variable::new();
        v_list.set_concretetype(Some(list_lltype));
        let v_idx = Variable::new();
        v_idx.set_concretetype(Some(LowLevelType::Signed));
        let v_result = Variable::new();
        v_result.set_concretetype(Some(LowLevelType::Signed));
        let hop = HighLevelOp::new(
            rtyper.clone(),
            SpaceOperation::new(
                "simple_call".to_string(),
                vec![Hlvalue::Variable(v_list), Hlvalue::Variable(v_idx)],
                Hlvalue::Variable(v_result),
            ),
            Vec::new(),
            llops,
        );
        hop.args_v.borrow_mut().extend(hop.spaceop.args.clone());
        hop.args_s.borrow_mut().extend([
            SomeValue::List(SomeList::new(ListDef::new(
                None,
                SomeValue::Integer(SomeInteger::new(false, false)),
                /* mutated */ true,
                /* resized */ true,
            ))),
            SomeValue::Integer(SomeInteger::new(/* nonneg */ true, false)),
        ]);
        hop.args_r.borrow_mut().extend([
            Some(list_repr.clone() as Arc<dyn Repr>),
            Some(signed_repr() as Arc<dyn Repr>),
        ]);
        let err = list_repr
            .rtype_method("pop", &hop)
            .expect_err("indexed pop is unported");
        assert!(err.is_missing_rtype_operation());
        assert!(
            err.to_string().contains("ll_pop_nonneg"),
            "expected ll_pop_nonneg in {err}"
        );
        let _keep = ann;
    }

    /// `ll_extend` (`rlist.py` `ll_extend`): `ovfcheck(len1 + len2)` is the
    /// trailing `int_add_ovf` of startblock, switched on `c_last_exception`;
    /// the OverflowError exit raises MemoryError.
    #[test]
    fn ll_extend_ovfcheck_is_int_add_ovf_on_last_exception() {
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata in test setup");
        let r_int: Arc<dyn Repr> = Arc::new(IntegerRepr::new(LowLevelType::Signed, Some("int_")));
        let repr = ListRepr::new(&rtyper, r_int).expect("ListRepr::new");
        let ptr = repr.lowleveltype().clone();
        let item = LowLevelType::Signed;
        let arraycopy_grow = mint_ll_arraycopy(&rtyper, item.clone()).expect("ll_arraycopy");
        let resize_ge = {
            let ptr = ptr.clone();
            let item = item.clone();
            rtyper
                .lowlevel_helper_function_with_builder(
                    "_ll_list_resize_ge".to_string(),
                    vec![ptr.clone(), LowLevelType::Signed],
                    LowLevelType::Void,
                    move |rtyper, _a, _res| {
                        build_ll_list_resize_ge_helper_graph(
                            rtyper,
                            "_ll_list_resize_ge",
                            ptr.clone(),
                            item.clone(),
                            &arraycopy_grow,
                        )
                    },
                )
                .expect("_ll_list_resize_ge")
        };
        let arraycopy_range = mint_ll_arraycopy(&rtyper, item.clone()).expect("ll_arraycopy");
        let helper = build_ll_extend_helper_graph(
            &rtyper,
            "ll_extend",
            ptr.clone(),
            ptr,
            ListLayout::Resized,
            item,
            &resize_ge,
            &arraycopy_range,
        )
        .expect("build_ll_extend_helper_graph");
        let inner = helper.graph.borrow();
        let start = inner.startblock.borrow();
        let start_ops: Vec<&str> = start.operations.iter().map(|o| o.opname.as_str()).collect();
        assert_eq!(*start_ops.last().expect("startblock ops"), "int_add_ovf");
        assert!(
            !start_ops.contains(&"int_lt"),
            "startblock ovfcheck is int_add_ovf, got {start_ops:?}"
        );
        assert_eq!(
            start.exitswitch,
            Some(Hlvalue::Constant(c_last_exception()))
        );
        assert_eq!(start.exits.len(), 2);
        let raise_block = start.exits[1]
            .borrow()
            .target
            .clone()
            .expect("overflow exit target");
        drop(start);
        let raise = raise_block.borrow();
        assert_eq!(raise.inputargs.len(), 0);
        assert_eq!(raise.exits.len(), 1);
        let except_target = raise.exits[0]
            .borrow()
            .target
            .clone()
            .expect("MemoryError raise target");
        drop(raise);
        assert!(Rc::ptr_eq(&except_target, &inner.exceptblock));
        let (_, all_ops) = walk_ops(&inner.startblock);
        let n = |name: &str| all_ops.iter().filter(|o| o.as_str() == name).count();
        assert_eq!(n("int_add_ovf"), 1);
        assert_eq!(n("int_lt"), 0);
        assert_eq!(n("int_add"), 0);
        let _keep = ann;
    }

    fn field_name_at(op: &SpaceOperation, idx: usize) -> String {
        let Hlvalue::Constant(c) = &op.args[idx] else {
            panic!("field operand is not a constant");
        };
        let ConstValue::ByteStr(bytes) = &c.value else {
            panic!("field operand is not a ByteStr: {:?}", c.value);
        };
        String::from_utf8_lossy(bytes).into_owned()
    }

    fn direct_callee_name(op: &SpaceOperation) -> String {
        use crate::translator::rtyper::lltypesystem::lltype::_ptr_obj;
        let Hlvalue::Constant(c) = &op.args[0] else {
            panic!("direct_call callee is not a constant");
        };
        let ConstValue::LLPtr(ptr) = &c.value else {
            panic!("direct_call callee is not an LLPtr");
        };
        match ptr._obj0_value() {
            Ok(Some(_ptr_obj::Func(func))) => func._name.clone(),
            other => panic!("direct_call callee is not a Func: {other:?}"),
        }
    }

    fn op_names(func: &LowLevelFunction) -> Vec<String> {
        let start = func
            .graph
            .as_ref()
            .expect("helper graph")
            .graph
            .borrow()
            .startblock
            .clone();
        start
            .borrow()
            .operations
            .iter()
            .map(|op| op.opname.clone())
            .collect()
    }

    fn jit_look_inside(func: &LowLevelFunction) -> Option<bool> {
        func.graph
            .as_ref()
            .expect("helper graph")
            .graph
            .borrow()
            .func
            .as_ref()
            .expect("GraphFunc")
            ._jit_look_inside_
    }

    /// `ll_copy` (`rlist.py`) of a `FixedSizeListRepr` into a raw `Vec`,
    /// and `ll_copy_list_to_raw_array` (`rrawarray.py`) which that copy
    /// calls. The outer graph is inlined (no `_jit_look_inside_`). The
    /// copy graph is `@jit.dont_look_inside`. `Signed` and `Unsigned`
    /// stay distinct even though both call `ll_vec_newlist_hint_i`.
    /// Named funcptrs do not register the callees, so four outer graphs
    /// then four copy graphs is eight translator graphs.
    #[test]
    fn ll_vec_copy_from_fixed_list_inlines_and_raw_copy_stays_residual() {
        use crate::translator::rtyper::lltypesystem::lltype::GCREF;

        let py = build_ll_vec_copy_from_fixed_list_helper_graph(
            "ll_vec_copy_from_fixed_list_Signed",
            &LowLevelType::Signed,
        )
        .expect("signed fixed-list helper");
        let start = py.graph.borrow().startblock.clone();
        let start = start.borrow();
        let names: Vec<&str> = start
            .operations
            .iter()
            .map(|op| op.opname.as_str())
            .collect();
        assert_eq!(
            names,
            [
                "direct_call",
                "direct_call",
                "getfield",
                "direct_call",
                "setfield",
            ]
        );
        assert!(!names.contains(&"raw_memcopy"));
        assert_eq!(direct_callee_name(&start.operations[0]), "ll_fixed_length");
        let hint = direct_callee_name(&start.operations[1]);
        assert!(
            hint.contains("ll_vec_newlist_hint_i"),
            "Signed newlist_hint callee: {hint}"
        );
        assert_eq!(field_name_at(&start.operations[2], 1), "ptr");
        assert_eq!(
            direct_callee_name(&start.operations[3]),
            "ll_copy_list_to_raw_array_Signed"
        );
        assert_eq!(field_name_at(&start.operations[4], 1), "len");
        assert_eq!(py.func._jit_look_inside_, None);
        drop(start);

        let copy = build_ll_copy_list_to_raw_array_helper_graph(
            "ll_copy_list_to_raw_array_Signed",
            &LowLevelType::Signed,
        )
        .expect("signed raw-copy helper");
        let copy_start = copy.graph.borrow().startblock.clone();
        let copy_start = copy_start.borrow();
        let copy_names: Vec<&str> = copy_start
            .operations
            .iter()
            .map(|op| op.opname.as_str())
            .collect();
        assert_eq!(
            copy_names,
            [
                "direct_call",
                "int_mul",
                "cast_ptr_to_adr",
                "adr_add",
                "cast_ptr_to_adr",
                "adr_add",
                "raw_memcopy",
            ]
        );
        assert!(!copy_names.contains(&"setfield"));
        assert_eq!(
            direct_callee_name(&copy_start.operations[0]),
            "ll_fixed_length"
        );
        let Hlvalue::Constant(size) = &copy_start.operations[1].args[0] else {
            panic!("int_mul sizeof is not a constant");
        };
        assert!(
            matches!(size.value, ConstValue::AddressOffset(_)),
            "sizeof stays an AddressOffset, got {:?}",
            size.value
        );
        assert_eq!(size.concretetype.as_ref(), Some(&LowLevelType::Signed));
        assert!(
            matches!(copy_start.operations[1].args[1], Hlvalue::Variable(_)),
            "int_mul length is the ll_fixed_length result"
        );
        assert_eq!(copy.func._jit_look_inside_, Some(false));
        drop(copy_start);

        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata");
        let before = ann.translator.graphs.borrow().len();
        let items = [
            LowLevelType::Signed,
            LowLevelType::Unsigned,
            LowLevelType::Float,
            (*GCREF).clone(),
        ];
        let mut outers = Vec::new();
        for item in &items {
            outers.push(
                ll_vec_copy_from_fixed_list_helper(&rtyper, item).expect("fixed-list helper"),
            );
        }
        assert_eq!(ann.translator.graphs.borrow().len(), before + 4);
        let mut copies = Vec::new();
        for item in &items {
            copies.push(ll_copy_list_to_raw_array_helper(&rtyper, item).expect("raw-copy helper"));
        }
        assert_eq!(ann.translator.graphs.borrow().len(), before + 8);
        for func in &outers {
            assert_eq!(jit_look_inside(func), None, "{}", func.name);
            assert!(!op_names(func).iter().any(|name| name == "raw_memcopy"));
        }
        for func in &copies {
            assert_eq!(jit_look_inside(func), Some(false), "{}", func.name);
            assert!(!op_names(func).iter().any(|name| name == "setfield"));
            assert_eq!(func.result, LowLevelType::Void);
        }
        assert_ne!(outers[0].name, outers[1].name);
        assert_ne!(outers[0].result, outers[1].result);
        assert_ne!(outers[0].graph_key(), outers[1].graph_key());
        assert_ne!(copies[0].name, copies[1].name);
        assert_ne!(copies[0].args, copies[1].args);
        assert_ne!(copies[0].graph_key(), copies[1].graph_key());
        for (func, suffix) in outers.iter().chain(copies.iter()).zip([
            "_Signed",
            "_Unsigned",
            "_Float",
            "_GCREF",
            "_Signed",
            "_Unsigned",
            "_Float",
            "_GCREF",
        ]) {
            assert!(func.name.ends_with(suffix), "{}", func.name);
        }
        let unsigned_hint = {
            let body = outers[1]
                .graph
                .as_ref()
                .expect("unsigned graph")
                .graph
                .borrow()
                .startblock
                .clone();
            direct_callee_name(&body.borrow().operations[1])
        };
        assert!(
            unsigned_hint.contains("ll_vec_newlist_hint_i"),
            "Unsigned shares the int newlist_hint leaf: {unsigned_hint}"
        );
        let float_hint = {
            let body = outers[2]
                .graph
                .as_ref()
                .expect("float graph")
                .graph
                .borrow()
                .startblock
                .clone();
            direct_callee_name(&body.borrow().operations[1])
        };
        assert!(
            float_hint.contains("ll_vec_newlist_hint_f"),
            "Float newlist_hint callee: {float_hint}"
        );
        let gcref_hint = {
            let body = outers[3]
                .graph
                .as_ref()
                .expect("gcref graph")
                .graph
                .borrow()
                .startblock
                .clone();
            direct_callee_name(&body.borrow().operations[1])
        };
        assert!(
            gcref_hint.contains("ll_vec_newlist_hint_r"),
            "GCREF newlist_hint callee: {gcref_hint}"
        );
        let again_outer = ll_vec_copy_from_fixed_list_helper(&rtyper, &LowLevelType::Signed)
            .expect("Signed outer memo");
        let again_copy = ll_copy_list_to_raw_array_helper(&rtyper, &LowLevelType::Signed)
            .expect("Signed copy memo");
        assert_eq!(outers[0].graph_key(), again_outer.graph_key());
        assert_eq!(copies[0].graph_key(), again_copy.graph_key());
        assert_eq!(ann.translator.graphs.borrow().len(), before + 8);
        let _keep = ann;
    }

    /// Native copy leaf is `vec_item_kind_of` (`RustVecRepr::item_kind`):
    /// Int → `_i`, Ref → `_r`, Float → `_f`. wasm32 Signed is 8 bytes
    /// (`signed_size_for("wasm32", 4)`) while the `_i` leaf bakes
    /// `size_of::<usize>()` = 4; selection does not consult
    /// `sizeof(Signed)`.
    #[test]
    fn copy_native_leaf_is_vec_item_kind_not_sizeof_signed() {
        use crate::layout::signed_size_for;
        use crate::translator::rtyper::lltypesystem::lltype::GCREF;
        use majit_ir::rvec::VecItemKind;

        let wasm_word = 4usize;
        let wasm_signed = signed_size_for("wasm32", wasm_word);
        assert_eq!(wasm_signed, 8);
        assert_ne!(
            wasm_signed, wasm_word,
            "wasm32 sizeof(Signed) is not the _i leaf's ITEM_SIZE_I"
        );

        let cases = [
            (LowLevelType::Signed, VecItemKind::Int, 'i'),
            (LowLevelType::Unsigned, VecItemKind::Int, 'i'),
            (LowLevelType::Float, VecItemKind::Float, 'f'),
            ((*GCREF).clone(), VecItemKind::Ref, 'r'),
        ];
        let mut seen = Vec::new();
        for (item, kind, suffix) in cases {
            assert_eq!(vec_item_kind_of(&item), Some(kind), "{}", item.short_name());
            assert_eq!(kind.kind_char(), suffix);
            if !seen.contains(&kind) {
                seen.push(kind);
            }
        }
        assert_eq!(seen.len(), VecItemKind::ALL.len());
    }

    /// `mint_ll_copy_raw_array` is RustVec-only: Char / Bool / a narrow
    /// int / an inline Struct are refused with a TyperError that names
    /// the item.
    #[test]
    fn mint_ll_copy_raw_array_refuses_non_rustvec_item() {
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = Rc::new(RPythonTyper::new(&ann));
        let narrow = crate::translator::rtyper::lltypesystem::rffi::number_from_forced_int(
            "r_int32_mint_raw_copy",
            true,
            32,
        );
        let inline = LowLevelType::Struct(Box::new(Struct::new(
            "InlineCopyItem",
            vec![("x".into(), LowLevelType::Signed)],
        )));
        for item in [LowLevelType::Char, LowLevelType::Bool, narrow, inline] {
            let err = mint_ll_copy_raw_array(&rtyper, item.clone())
                .expect_err("non-RustVec item must not mint");
            let text = err.to_string();
            assert!(
                text.contains(&item.short_name()),
                "mint names the item type, got {text}"
            );
        }
        #[cfg(target_pointer_width = "64")]
        {
            mint_ll_copy_raw_array(&rtyper, LowLevelType::SignedLongLong)
                .expect("SignedLongLong is a RustVec item on 64-bit");
        }
        let _keep = ann;
    }

    /// A `GCREF` source copied into an `OBJECTPTR` header is its own
    /// graph: same segment name, different result lowleveltype.
    #[test]
    fn ll_vec_copy_from_fixed_list_into_external_header_is_a_distinct_graph() {
        use crate::translator::rtyper::lltypesystem::lltype::GCREF;
        use crate::translator::rtyper::rclass::OBJECTPTR;

        let header = rust_vec_lltype(&*OBJECTPTR);
        let py = build_ll_vec_copy_from_fixed_list_into_graph(
            "ll_vec_copy_from_fixed_list_GCREF",
            &*GCREF,
            &header,
        )
        .expect("external header helper");
        let start = py.graph.borrow().startblock.clone();
        let start = start.borrow();
        assert_eq!(
            direct_callee_name(&start.operations[3]),
            "ll_copy_list_to_raw_array_GCREF"
        );
        let hint = direct_callee_name(&start.operations[1]);
        assert!(
            hint.contains("ll_vec_newlist_hint_r"),
            "external GC pointer uses the ref newlist leaf: {hint}"
        );
        let Hlvalue::Variable(result) = &py.graph.borrow().getreturnvar() else {
            panic!("result must be a Variable");
        };
        assert_eq!(result.concretetype().as_ref(), Some(&header));
        drop(start);

        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = Rc::new(RPythonTyper::new(&ann));
        rtyper
            .initialize_exceptiondata()
            .expect("initialize_exceptiondata");
        let equal = ll_vec_copy_from_fixed_list_helper(&rtyper, &*GCREF).expect("equal GCREF");
        let into = ll_vec_copy_from_fixed_list_into(&rtyper, &*GCREF, &header).expect("into");
        assert_eq!(equal.name, into.name);
        assert_ne!(equal.result, into.result);
        assert_ne!(equal.graph_key(), into.graph_key());
        assert_eq!(into.result, header);
        let again = ll_vec_copy_from_fixed_list_into(&rtyper, &*GCREF, &header).expect("memo");
        assert_eq!(into.graph_key(), again.graph_key());
    }

    /// `rgc.ll_arraycopy` (`@specialize.ll()`) mints for whatever ARRAY,
    /// including a raw `Ptr(Array(Signed))`. The GC-only restriction is
    /// `Transformer._handle_list_call`, not this builder.
    #[test]
    fn rtyper_mints_ll_arraycopy_for_raw_ptr_array_signed() {
        let ann = RPythonAnnotator::new(None, None, None, false);
        let rtyper = Rc::new(RPythonTyper::new(&ann));
        let items_ptr = LowLevelType::Ptr(Box::new(Ptr {
            TO: PtrTarget::Array(Array::new(LowLevelType::Signed)),
        }));
        let helper = rtyper
            .lowlevel_helper_function_with_builder(
                "ll_arraycopy".to_string(),
                vec![
                    items_ptr.clone(),
                    items_ptr.clone(),
                    LowLevelType::Signed,
                    LowLevelType::Signed,
                    LowLevelType::Signed,
                ],
                LowLevelType::Void,
                {
                    let items_ptr = items_ptr.clone();
                    move |_rtyper, _args, _result| {
                        build_ll_arraycopy_helper_graph(
                            "ll_arraycopy",
                            LowLevelType::Signed,
                            items_ptr.clone(),
                        )
                    }
                },
            )
            .expect("raw Ptr(Array(Signed)) mints ll_arraycopy");
        assert_eq!(helper.name, "ll_arraycopy");
        assert!(helper.graph.is_some());
        let inner = helper.graph.as_ref().unwrap().graph.borrow();
        checkgraph(&inner);
        let (_, all_ops) = walk_ops(&inner.startblock);
        let n = |name: &str| all_ops.iter().filter(|o| o.as_str() == name).count();
        assert!(
            n("getarrayitem") >= 1 && n("setarrayitem") >= 1,
            "element loop over a raw Ptr(Array) is well-defined, ops={all_ops:?}"
        );
    }
}
