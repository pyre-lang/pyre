//! `pypy/objspace/std/kwargsdict.py` port — dict implementation
//! specialized for keyword argument dicts.
//!
//! Based on two parallel lists `(keys_w, values_w)` ([`crate::rlist`]).
//! Optimized for the common `**kwargs` shape: a small number of
//! distinct string keys with O(n) linear-scan lookup that the JIT
//! constant-folds when the dict size and lookup key are both
//! constant.
//!
//! `EmptyKwargsDictStrategy` (`kwargsdict.py`) is selected by
//! `w_dict_new_kwargs`; function-call `**kwargs` collectors allocate through
//! that entry point and the first unicode store promotes directly to this
//! parallel-array strategy.

#![allow(unsafe_op_in_unsafe_fn)]

use crate::dictmultiobject::DictStrategyMethods;
use crate::object_array::items_block_items_base;
use crate::pyobject::{PY_NULL, PyObjectRef};
use crate::rlist::{
    RList, ll_append, ll_copy, ll_copy_fixed, ll_getitem_fast, ll_items_to_vec, ll_length,
    ll_newemptylist, ll_pop_default, ll_setitem_fast,
};
use rustpython_wtf8::Wtf8;

/// `kwargsdict.py KwargsDictStrategy`.
///
/// ```python
/// class KwargsDictStrategy(DictStrategy):
///     erase, unerase = rerased.new_erasing_pair("kwargsdict")
///
///     def get_empty_storage(self):
///         d = ([], [])
///         return self.erase(d)
///
///     def is_correct_type(self, w_obj):
///         space = self.space
///         return space.is_w(space.type(w_obj), space.w_text)
///
///     def setitem(self, w_dict, w_key, w_value):
///         if self.is_correct_type(w_key):
///             self.setitem_correct(w_dict, w_key, w_value)
///             return
///         else:
///             self.switch_to_object_strategy(w_dict)
///             w_dict.setitem(w_key, w_value)
/// ```
///
/// Two-list backing chosen because:
/// - Function-call sites always create small kwarg dicts.
/// - The JIT can fold the entire lookup loop when both size and key
///   are constant via `jit.look_inside_iff`.
/// - At size ≥ 16 entries (`kwargsdict.py`) the strategy
///   auto-promotes to `UnicodeDictStrategy` to avoid degenerate O(n).
#[repr(C)]
pub struct KwargsDictStrategy {
    pub base: crate::dictmultiobject::DictStrategy,
}
crate::dict_strategy_class!(kwargs_dict_class, KwargsDictStrategy);

// `pypy/objspace/std/kwargsdict.py KwargsDictStrategy`
// singleton — matches PyPy's `space.fromcache(KwargsDictStrategy)`.
crate::define_prebuilt_dict_strategy!(
    KWARGS_DICT_STRATEGY_REF,
    kwargs_dict_strategy_ref,
    KwargsDictStrategy,
    kwargs_dict_class
);

/// `KwargsDictStrategy` backing: the erased `([], [])` of `kwargsdict.py
/// get_empty_storage`, a `tuple2` of two lists.
pub type KwargsDictStorage = (*mut RList, *mut RList);

/// `gctypelayout.py` `TypeLayoutBuilder.get_type_id` identity for [`KwargsDictStorage`].
pub static KWARGS_DICT_STORAGE_GC_TYPE_ID_CELL: crate::lltype::TypeIdCell =
    crate::lltype::TypeIdCell::auto();

/// Runtime-assigned GC type id for the [`KwargsDictStorage`] box.
static KWARGS_DICT_STORAGE_GC_TYPE_ID: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(0);

/// Record the GC type id registered for the [`KwargsDictStorage`] box.
pub fn set_kwargs_dict_storage_gc_type_id(id: u32) {
    KWARGS_DICT_STORAGE_GC_TYPE_ID.store(id, std::sync::atomic::Ordering::Relaxed);
}

/// Read the runtime-assigned GC type id for the [`KwargsDictStorage`] box.
// Assigned once at startup, before any trace is recorded.
#[majit_macros::elidable_cannot_raise]
pub fn kwargs_dict_storage_gc_type_id() -> u32 {
    KWARGS_DICT_STORAGE_GC_TYPE_ID.load(std::sync::atomic::Ordering::Relaxed)
}

/// `kwargsdict.py switch_to_object_strategy` — walk the parallel
/// arrays, rebuild `IndexMap<ObjectKey, PyObjectRef>`, retire the typed
/// parallel-array box.
///
/// Residualised (`@dont_look_inside`, `rlib/jit.py`) for the reason
/// `dictmultiobject::w_dict_switch_int_to_object_strategy` is: upstream traces
/// the same loop because every step is an RPython dict primitive the JIT
/// models, whereas this body is `IndexMap` end to end and the front end has no
/// lowering for it, so the last modellable point is the call itself.
///
/// # Safety
/// `w_dict` must be a valid `W_DictObject` on [`KwargsDictStrategy`].
#[majit_macros::dont_look_inside]
pub unsafe fn w_dict_switch_kwargs_to_object_strategy(w_dict: PyObjectRef) {
    crate::dictmultiobject::lock_dict_refs!(_dict_guard, w_dict);
    // Same three hazards as `w_dict_switch_int_to_object_strategy`: the
    // receiver moves, `object_key_for` hashes (a collection point) while
    // the value is a bare local, and a pair copied into a stack-local map
    // would be pre-move by the next key's hash. Accumulate in root slots
    // and fill the box once every allocation is behind us.
    let roots = crate::gc_roots::push_roots();
    let dict_slot = roots.base();
    let w_dict = roots.pin_root(w_dict);
    let len = w_dict_kwargs_len(w_dict);
    let new_storage = crate::gc_storage::gc_alloc_young_storage_box(
        crate::dictmultiobject::object_dict_storage_with_capacity(len),
        crate::dictmultiobject::object_dict_storage_gc_type_id(),
    );
    let dest_slot = roots.pin_roots(&[new_storage as PyObjectRef]);
    let mut hashes = Vec::with_capacity(len);
    let pairs_base = dest_slot + 1;
    for i in 0..len {
        let dest = roots.get(dest_slot) as *const crate::dictmultiobject::ObjectDictStorage;
        let (object_key, hash) = crate::dictmultiobject::object_key_for(
            dest,
            w_dict_kwargs_key_at(roots.get(dict_slot), i),
        );
        // Take the value only now: the old table is traced through the
        // pinned dict, so re-reading the slot after this iteration's hash
        // yields the current word.
        let v = w_dict_kwargs_value_at(roots.get(dict_slot), i);
        hashes.push(hash);
        roots.publish(&[object_key.0, v]);
    }
    let new_map = &mut *(roots.get(dest_slot) as *mut crate::dictmultiobject::ObjectDictStorage);
    for (i, &hash) in hashes.iter().enumerate() {
        let obj = roots.get(pairs_base + 2 * i);
        let value = roots.get(pairs_base + 2 * i + 1);
        new_map.insert_with_hash(hash as u64, crate::dictmultiobject::ObjectKey(obj), value);
    }
    crate::dictmultiobject::install_object_dict_storage(roots.get(dict_slot), new_storage);
}

/// `kwargsdict.py:62` size threshold past which the strategy
/// promotes itself to UnicodeDictStrategy to avoid O(n) lookup
/// degeneracy on too-large kwarg dicts.
const KWARGS_PROMOTE_THRESHOLD: usize = 16;

/// Typed accessor for `KwargsDictStrategy.unerase(w_dict.dstorage)` —
/// `kwargsdict.py` parallel-array shape.
///
/// # Safety
/// `obj` must point to a valid `W_DictObject` whose strategy is
/// [`KwargsDictStrategy`].
#[inline]
unsafe fn kwargs_storage<'a>(obj: PyObjectRef) -> &'a KwargsDictStorage {
    let dict = &*(obj as *const crate::dictmultiobject::W_DictObject);
    &*(dict.dstorage as *const KwargsDictStorage)
}

/// `len(keys_w)` (`kwargsdict.py`). One word.
///
/// # Safety
/// Same as [`kwargs_storage`].
pub unsafe fn w_dict_kwargs_len(obj: PyObjectRef) -> usize {
    ll_length(kwargs_storage(obj).0)
}

/// The length `_setitem_correct_indirection` sees, a dict on
/// `EmptyKwargsDictStrategy` switching to an empty `KwargsDictStrategy`
/// first.
///
/// # Safety
/// `w_dict` is a live dict on kwargs or empty-kwargs strategy.
pub unsafe fn w_dict_kwargs_str_len(w_dict: PyObjectRef) -> usize {
    let dict = &*(w_dict as *const crate::dictmultiobject::W_DictObject);
    if dict.dstrategy.strategy_kind() == crate::dictmultiobject::StrategyKind::EmptyKwargs {
        0
    } else {
        w_dict_kwargs_len(w_dict)
    }
}

/// `keys_w[i]` (`kwargsdict.py`). One word.
///
/// # Safety
/// Same as [`kwargs_storage`]; `i` is a live index.
pub unsafe fn w_dict_kwargs_key_at(obj: PyObjectRef, i: usize) -> PyObjectRef {
    ll_getitem_fast(kwargs_storage(obj).0, i)
}

/// `values_w[i]` (`kwargsdict.py`). One word.
///
/// # Safety
/// Same as [`w_dict_kwargs_key_at`].
pub unsafe fn w_dict_kwargs_value_at(obj: PyObjectRef, i: usize) -> PyObjectRef {
    ll_getitem_fast(kwargs_storage(obj).1, i)
}

impl KwargsDictStrategy {
    /// `kwargsdict.py is_correct_type` — `space.is_w
    /// (space.type(w_obj), space.w_text)`.  Plain str (Py3 unicode).
    #[inline]
    unsafe fn is_correct_type(w_key: PyObjectRef) -> bool {
        crate::is_exact_type(w_key, &crate::STR_TYPE)
    }

    /// `kwargsdict.py switch_to_unicode_strategy` —
    /// promote to UnicodeDictStrategy when size hits the threshold.
    /// PyPy walks the parallel arrays and re-inserts each entry via
    /// `w_dict.setitem`; pyre does the same so any non-ASCII keys
    /// further promote to ObjectDictStrategy.
    unsafe fn switch_to_unicode_strategy(&self, w_dict: PyObjectRef) {
        let roots = crate::gc_roots::push_roots();
        let (keys_w, values_w) = *kwargs_storage(w_dict);
        let base = roots.pin_roots(&[w_dict, keys_w as PyObjectRef, values_w as PyObjectRef]);
        let fresh = crate::dictmultiobject::UnicodeDictStrategy::cached().get_empty_storage();
        crate::dictmultiobject::install_dict_storage(
            roots.get(base),
            fresh,
            crate::dictmultiobject::unicode_dict_strategy_ref(),
        );
        let len = ll_length(roots.get(base + 1) as *mut RList);
        for i in 0..len {
            // `w_dict.setitem` (`kwargsdict.py switch_to_unicode_strategy`).
            // NB: this can turn the dict into an object strategy, if a
            // key is not ASCII.
            crate::dictmultiobject::w_dict_store(
                roots.get(base),
                ll_getitem_fast(roots.get(base + 1) as *mut RList, i),
                ll_getitem_fast(roots.get(base + 2) as *mut RList, i),
            );
        }
    }
}

/// `kwargsdict.py KwargsDictStrategy._setitem_correct_indirection`
/// `@jit.look_inside_iff(lambda self, w_dict, w_key, w_value:
/// jit.isconstant(self.length(w_dict)) and jit.isconstant(w_key))`.
fn kwargs_setitem_correct_indirection_iff(
    w_dict: PyObjectRef,
    w_key: PyObjectRef,
    _w_value: PyObjectRef,
) -> bool {
    let length = unsafe { crate::kwargsdict::KwargsDictStrategy::cached().length(w_dict) };
    majit_rlib::jit::isconstant(&length) && majit_rlib::jit::isconstant(&w_key)
}

/// `kwargsdict.py _setitem_correct_indirection` — linear scan, overwrite
/// on hit, else append or promote at 16.
#[majit_macros::look_inside_iff(kwargs_setitem_correct_indirection_iff)]
unsafe fn kwargs_setitem_correct_indirection(
    w_dict: PyObjectRef,
    w_key: PyObjectRef,
    w_value: PyObjectRef,
) {
    // kwargsdict.py: keys_w, values_w = self.unerase(w_dict.dstorage)
    let (keys_w, values_w) = *kwargs_storage(w_dict);
    let len = ll_length(keys_w);
    for i in 0..len {
        // keys_w[i].eq_w(w_key) — W_UnicodeObject.eq_w; is_correct_type
        // already proved w_key is exact str, and this strategy only stores
        // those.
        if crate::w_str_eq_w(ll_getitem_fast(keys_w, i), w_key) {
            ll_setitem_fast(values_w, i, w_value);
            return;
        }
    }
    if len >= KWARGS_PROMOTE_THRESHOLD {
        let (mut w_dict, mut w_key, mut w_value) = (w_dict, w_key, w_value);
        crate::with_roots!(w_dict, w_key, w_value => {
            crate::kwargsdict::KwargsDictStrategy::cached().switch_to_unicode_strategy(w_dict)
        });
        crate::dictmultiobject::w_dict_store(w_dict, w_key, w_value);
        return;
    }
    kwargs_append(w_dict, w_key, w_value);
}

/// `keys_w.append(w_key); values_w.append(w_value)`. `false` with
/// MemoryError pending is a refused allocation, which stores nothing.
///
/// # Safety
/// `w_dict` is a live dict on [`KwargsDictStrategy`]; `w_key` a live exact
/// str; `w_value` a live object.
unsafe fn kwargs_append(w_dict: PyObjectRef, w_key: PyObjectRef, w_value: PyObjectRef) -> bool {
    let (mut w_dict, mut w_key, mut w_value) = (w_dict, w_key, w_value);
    if !crate::with_roots!(w_dict, w_key, w_value => ll_append(kwargs_storage(w_dict).0, w_key)) {
        return false;
    }
    if !crate::with_roots!(w_dict, w_value => ll_append(kwargs_storage(w_dict).1, w_value)) {
        // The two lists are indexed together, so the key does not stay
        // without its value.
        let keys_w = kwargs_storage(w_dict).0;
        let index = ll_length(keys_w) - 1;
        ll_setitem_fast(keys_w, index, PY_NULL);
        (*keys_w).length = index as i64;
        return false;
    }
    true
}

/// `kwargsdict.py` `EmptyKwargsDictStrategy` / `KwargsDictStrategy`
/// identity as a `getfield` of `dstrategy.strategy_kind()` (`strategy_is`).
///
/// # Safety
/// `w_dict` is a live `W_DictObject`.
#[inline]
pub unsafe fn w_dict_is_kwargs_or_empty_kwargs(w_dict: PyObjectRef) -> bool {
    let dict = &*(w_dict as *const crate::dictmultiobject::W_DictObject);
    dict.dstrategy.strategy_kind() == crate::dictmultiobject::StrategyKind::Kwargs
        || dict.dstrategy.strategy_kind() == crate::dictmultiobject::StrategyKind::EmptyKwargs
}

/// `kwargsdict.py KwargsDictStrategy.setitem` for an exact-str key,
/// including the first store on `EmptyKwargsDictStrategy`
/// (`switch_to_unicode_strategy` → `KwargsDictStrategy`).
///
/// The body is the kwargs parallel-list overwrite/append
/// (`_setitem_correct_indirection`). At `KWARGS_PROMOTE_THRESHOLD`
/// (`kwargsdict.py _setitem_correct_indirection`) it stores nothing
/// and returns `false`; the caller then stores through the general
/// `setitem` path, which is where `switch_to_unicode_strategy` runs.
/// A refused allocation also stores nothing and returns `false`, with
/// MemoryError pending for the caller to raise.
/// `w_dict_store` / `switch_to_unicode_strategy` /
/// `switch_to_object_strategy` stay out of this helper: those graphs
/// contain `__hash__`/`__eq__` callbacks, so `RandomEffectsAnalyzer`
/// would stamp `EF_RANDOM_EFFECTS` (`call.py getcalldescr`). The caller
/// (`argument.py _collect_keyword_args`) takes this path only when
/// the dict is still kwargs/empty-kwargs and the key is an exact
/// str (`KwargsDictStrategy.is_correct_type`); otherwise it uses
/// the general `w_dict_store_checked` residual.
///
/// # Safety
/// `w_dict` is a live dict on kwargs or empty-kwargs strategy,
/// `w_key` a live exact str, `w_value` a live object.
pub unsafe fn w_dict_store_kwargs_str(
    w_dict: PyObjectRef,
    w_key: PyObjectRef,
    w_value: PyObjectRef,
) -> bool {
    debug_assert!(
        {
            let dict = &*(w_dict as *const crate::dictmultiobject::W_DictObject);
            dict.dstrategy.strategy_kind() == crate::dictmultiobject::StrategyKind::EmptyKwargs
                || dict.dstrategy.strategy_kind() == crate::dictmultiobject::StrategyKind::Kwargs
        },
        "w_dict_store_kwargs_str: dict must be kwargs or empty-kwargs"
    );
    debug_assert!(
        KwargsDictStrategy::is_correct_type(w_key),
        "w_dict_store_kwargs_str: key must be an exact str"
    );
    crate::dictmultiobject::lock_dict_refs!(_dict_guard, w_dict, w_key, w_value);
    let dict = &*(w_dict as *const crate::dictmultiobject::W_DictObject);
    let (w_dict, w_key, w_value) =
        if dict.dstrategy.strategy_kind() == crate::dictmultiobject::StrategyKind::EmptyKwargs {
            // `EmptyKwargsDictStrategy.switch_to_kwargs_strategy` — str key
            // only, no object/identity branch.
            let storage = crate::kwargsdict::KwargsDictStrategy::cached().get_empty_storage();
            let _ = crate::gc_roots::pin_root(storage as crate::PyObjectRef);
            crate::dictmultiobject::install_dict_storage(
                _dict_guard.root(0),
                storage,
                kwargs_dict_strategy_ref(),
            );
            (
                _dict_guard.root(0),
                _dict_guard.root(1),
                _dict_guard.root(2),
            )
        } else {
            (w_dict, w_key, w_value)
        };
    let (keys_w, values_w) = *kwargs_storage(w_dict);
    let len = ll_length(keys_w);
    for i in 0..len {
        if crate::w_str_eq_w(ll_getitem_fast(keys_w, i), w_key) {
            ll_setitem_fast(values_w, i, w_value);
            return true;
        }
    }
    // `kwargsdict.py _setitem_correct_indirection`: at the size
    // threshold the caller stores through the general `setitem` path
    // (`switch_to_unicode_strategy`), not this residual.
    if len >= KWARGS_PROMOTE_THRESHOLD {
        return false;
    }
    kwargs_append(w_dict, w_key, w_value)
}

/// `kwargsdict.py KwargsDictStrategy._getitem_correct_indirection`
/// `@jit.look_inside_iff(lambda self, w_dict, w_key:
/// jit.isconstant(self.length(w_dict)) and jit.isconstant(w_key))`.
fn kwargs_getitem_correct_indirection_iff(w_dict: PyObjectRef, w_key: PyObjectRef) -> bool {
    let length = unsafe { crate::kwargsdict::KwargsDictStrategy::cached().length(w_dict) };
    majit_rlib::jit::isconstant(&length) && majit_rlib::jit::isconstant(&w_key)
}

/// `kwargsdict.py _getitem_correct_indirection` — linear scan of
/// `keys_w` / `values_w`. `pub` so `jit_fnaddr.rs` can name the
/// look_inside_iff trampoline adapter (`emit_helper_call_target_fn`
/// copies this visibility; it is not auto-published).
#[majit_macros::look_inside_iff(kwargs_getitem_correct_indirection_iff)]
pub unsafe fn kwargs_getitem_correct_indirection(
    w_dict: PyObjectRef,
    w_key: PyObjectRef,
) -> Option<PyObjectRef> {
    // kwargsdict.py: keys_w, values_w = self.unerase(w_dict.dstorage)
    let (keys_w, values_w) = *kwargs_storage(w_dict);
    for i in 0..ll_length(keys_w) {
        // keys_w[i].eq_w(w_key) — W_UnicodeObject.eq_w.
        if crate::w_str_eq_w(ll_getitem_fast(keys_w, i), w_key) {
            return Some(ll_getitem_fast(values_w, i));
        }
    }
    None
}

// `rlib/jit.py look_inside_iff` trampoline is `@dont_look_inside`. The
// body is `W_UnicodeObject.eq_w` (`kwargsdict.py
// _getitem_correct_indirection`) and cannot raise or call back into
// Python. `_jit_cannot_raise_` is the harvest marker
// `#[dont_look_inside_cannot_raise]` emits (`rpython_attribute_markers`);
// without it `getcalldescr` keeps `EF_RANDOM_EFFECTS` / CALL_MAY_FORCE
// (`call.py` non-elidable else). The wrapper residual aliases to the
// same mark (`user_path_behind_majit_call_target`).
#[doc(hidden)]
#[allow(non_upper_case_globals)]
const _jit_cannot_raise_kwargs_getitem_correct_indirection_trampoline: bool = true;
#[doc(hidden)]
#[allow(non_upper_case_globals)]
const _jit_cannot_raise_kwargs_getitem_correct_indirection: bool = true;

/// `kwargsdict.py KwargsDictStrategy.getitem_str` for a dict already known to
/// be on this strategy: `_getitem_correct_indirection` on an exact unicode key.
///
/// # Safety
/// `w_dict` must be a live dict whose strategy is [`kwargs_dict_strategy_ref`],
/// and `w_key` a live exact str.
pub unsafe fn w_dict_lookup_or_null_kwargs_strategy(
    w_dict: PyObjectRef,
    w_key: PyObjectRef,
) -> Option<PyObjectRef> {
    crate::dictmultiobject::lock_dict_refs!(_dict_guard, w_dict, w_key);
    kwargs_getitem_correct_indirection(w_dict, w_key)
}

/// `kwargsdict.py _getitem_correct_indirection` iff, keyed on the borrowed
/// str: `jit.isconstant(self.length(w_dict)) and jit.isconstant(key)`.
fn kwargs_getitem_str_iff(w_dict: PyObjectRef, key: &Wtf8) -> bool {
    let length = unsafe { crate::kwargsdict::KwargsDictStrategy::cached().length(w_dict) };
    majit_rlib::jit::isconstant(&length) && majit_rlib::jit::isconstant(key)
}

/// Parallel-array str probe for `KwargsDictStrategy.getitem_str`.
///
/// `kwargsdict.py` inherits `DictStrategy.getitem_str` (`newtext` then
/// `_getitem_correct_indirection`). `w_str_new` is `@dont_look_inside` with a
/// fat `&str`, and a trait default has no Charon FunDecl to remap, so the
/// residual wasm slot is rustc's five-param ABI against `getcalldescr`'s
/// four rstr words (`llmodel.py bh_call_r`). Keys on this strategy are exact
/// str (`is_correct_type`); `W_UnicodeObject.eq_w` is WTF-8 byte equality.
/// The key is `&Wtf8` (one rstr `Ref` word, same as `&str`) so a lone
/// surrogate is compared as bytes and never rebuilt as `&str`.
/// `pub` so `jit_fnaddr.rs` can name the look_inside_iff trampoline adapter.
#[majit_macros::look_inside_iff(kwargs_getitem_str_iff)]
pub unsafe fn kwargs_getitem_str(w_dict: PyObjectRef, key: &Wtf8) -> PyObjectRef {
    let (keys_w, values_w) = *kwargs_storage(w_dict);
    for i in 0..ll_length(keys_w) {
        if crate::w_str_get_wtf8(ll_getitem_fast(keys_w, i)).as_bytes() == key.as_bytes() {
            return ll_getitem_fast(values_w, i);
        }
    }
    PY_NULL
}

// Same cannot-raise harvest as `_getitem_correct_indirection`: the body is
// `W_UnicodeObject.eq_w` on exact-str keys and cannot call back into Python.
#[doc(hidden)]
#[allow(non_upper_case_globals)]
const _jit_cannot_raise_kwargs_getitem_str_trampoline: bool = true;
#[doc(hidden)]
#[allow(non_upper_case_globals)]
const _jit_cannot_raise_kwargs_getitem_str: bool = true;

#[majit_macros::icf_distinct_methods]
impl DictStrategyMethods for KwargsDictStrategy {
    fn strategy_kind(&self) -> crate::dictmultiobject::StrategyKind {
        crate::dictmultiobject::StrategyKind::Kwargs
    }

    /// `kwargsdict.py get_empty_storage` — erased `([], [])`, a nursery
    /// tuple (`malloc_fixedsize`). GC-managed box (`setfield_gc` on reassign).
    /// None of the three allocations collects.
    fn get_empty_storage(&self) -> crate::gc_hook::GCREF {
        let keys_w = ll_newemptylist();
        let values_w = ll_newemptylist();
        if !majit_rlib::jit::we_are_jitted() && (keys_w.is_null() || values_w.is_null()) {
            crate::gc_hook::gc_alloc_failed(crate::rlist::RLIST_SIZE);
        }
        crate::gc_storage::gc_alloc_nursery_storage_box(
            (keys_w, values_w),
            kwargs_dict_storage_gc_type_id(),
        ) as crate::gc_hook::GCREF
    }

    /// `kwargsdict.py switch_to_object_strategy` — walk
    /// parallel arrays, rebuild `IndexMap<ObjectKey, PyObjectRef>`,
    /// retire the typed parallel-array box.
    unsafe fn switch_to_object_strategy(&self, w_dict: PyObjectRef) -> bool {
        w_dict_switch_kwargs_to_object_strategy(w_dict);
        true
    }

    /// `kwargsdict.py getitem` — `is_correct_type` →
    /// `getitem_correct` / `_getitem_correct_indirection`, else
    /// `_never_equal_to` short-circuit or promote.
    unsafe fn getitem(&self, mut w_dict: PyObjectRef, mut w_key: PyObjectRef) -> PyObjectRef {
        if Self::is_correct_type(w_key) {
            return kwargs_getitem_correct_indirection(w_dict, w_key).unwrap_or(PY_NULL);
        }
        // `kwargsdict.py _never_equal_to` returns False — no
        // short-circuit; always promote and retry.
        crate::with_roots!(w_dict, w_key => self.switch_to_object_strategy(w_dict));
        crate::dictmultiobject::w_dict_lookup(w_dict, w_key).unwrap_or(PY_NULL)
    }

    /// Relocatable `getitem_str` so the residual is the one-word-STR trampoline
    /// (`jit_fnaddr.rs` `kwargs_dict_getitem_str_word`, `llmodel.py bh_call_r`).
    unsafe fn getitem_str(
        &self,
        w_dict: PyObjectRef,
        key: *mut crate::unicodeobject::Utf8Str,
    ) -> PyObjectRef {
        kwargs_getitem_str(w_dict, crate::unicodeobject::utf8_payload_wtf8(key))
    }

    unsafe fn getitem_str_hashed(
        &self,
        w_dict: PyObjectRef,
        key: *mut crate::unicodeobject::Utf8Str,
        hash: i64,
    ) -> PyObjectRef {
        let _ = hash;
        self.getitem_str(w_dict, key)
    }

    /// `kwargsdict.py setdefault` — keep an exact unicode key on the
    /// parallel-array strategy, otherwise switch first and re-dispatch on the
    /// new strategy.  The latter detail matters structurally: after the swap
    /// PyPy calls `w_dict.setdefault`, it does not keep invoking methods on
    /// the stale `KwargsDictStrategy` instance.
    unsafe fn setdefault(
        &self,
        w_dict: PyObjectRef,
        w_key: PyObjectRef,
        w_default: PyObjectRef,
    ) -> PyObjectRef {
        let roots = crate::gc_roots::push_roots();
        let base = roots.publish(&[w_dict, w_key, w_default]);
        if Self::is_correct_type(w_key) {
            let w_result = self.getitem(roots.get(base), roots.get(base + 1));
            if !w_result.is_null() {
                return w_result;
            }
            self.setitem(roots.get(base), roots.get(base + 1), roots.get(base + 2));
            // `kwargsdict.py KwargsDictStrategy.setdefault` `return w_default`
            // after `setitem`; `setitem` is a collecting malloc, so the
            // default is `pop_roots` (`framework.py`).
            return roots.get(base + 2);
        }
        self.switch_to_object_strategy(roots.get(base));
        crate::dictmultiobject::w_dict_get_strategy(roots.get(base)).setdefault(
            roots.get(base),
            roots.get(base + 1),
            roots.get(base + 2),
        )
    }

    /// `kwargsdict.py setitem` — `is_correct_type` → `setitem_correct` /
    /// `_setitem_correct_indirection`, else promote to object strategy.
    unsafe fn setitem(
        &self,
        mut w_dict: PyObjectRef,
        mut w_key: PyObjectRef,
        mut w_value: PyObjectRef,
    ) {
        if Self::is_correct_type(w_key) {
            kwargs_setitem_correct_indirection(w_dict, w_key, w_value);
            return;
        }
        crate::with_roots!(w_dict, w_key, w_value => self.switch_to_object_strategy(w_dict));
        crate::dictmultiobject::w_dict_store(w_dict, w_key, w_value);
    }

    /// `kwargsdict.py delitem` — switches to object strategy
    /// first (XXX comment: "could do better but is it worth it?").
    unsafe fn delitem(&self, mut w_dict: PyObjectRef, mut w_key: PyObjectRef) -> bool {
        crate::with_roots!(w_dict, w_key => self.switch_to_object_strategy(w_dict));
        crate::dictmultiobject::w_dict_delitem(w_dict, w_key)
    }

    /// `kwargsdict.py length`.
    unsafe fn length(&self, w_dict: PyObjectRef) -> usize {
        ll_length(kwargs_storage(w_dict).0)
    }

    unsafe fn length_of(&self, dstorage: crate::gc_hook::GCREF) -> usize {
        ll_length((*(dstorage as *const KwargsDictStorage)).0)
    }

    /// `kwargsdict.py w_keys` — returns a copy of `keys_w`.
    unsafe fn w_keys(&self, w_dict: PyObjectRef) -> Vec<PyObjectRef> {
        ll_items_to_vec(kwargs_storage(w_dict).0)
    }

    /// `kwargsdict.py values`.
    unsafe fn values(&self, w_dict: PyObjectRef) -> Vec<PyObjectRef> {
        ll_items_to_vec(kwargs_storage(w_dict).1)
    }

    /// `kwargsdict.py KwargsDictStrategy.items` — the list comprehension
    /// reads both arrays at each index in range(len(keys_w)). Keep that
    /// index-driven flow rather than zip's shortest-input truncation.
    unsafe fn items(&self, w_dict: PyObjectRef) -> Vec<(PyObjectRef, PyObjectRef)> {
        let (keys_w, values_w) = *kwargs_storage(w_dict);
        let mut items = Vec::new();
        for i in 0..ll_length(keys_w) {
            items.push((ll_getitem_fast(keys_w, i), ll_getitem_fast(values_w, i)));
        }
        items
    }

    /// `create_iterator_classes(KwargsDictStrategy)` reads the two backing
    /// lists at the same cursor position.  Supplying the cursor operation
    /// directly avoids the trait fallback's `items().into_iter().nth(index)`,
    /// which rebuilt the complete kwargs list at every iterator step.
    unsafe fn nth_key(&self, w_dict: PyObjectRef, index: usize) -> PyObjectRef {
        let keys_w = kwargs_storage(w_dict).0;
        if index < ll_length(keys_w) {
            ll_getitem_fast(keys_w, index)
        } else {
            PY_NULL
        }
    }

    /// Value-iterator twin of [`Self::nth_key`], matching
    /// `kwargsdict.py itervalues`' direct values-list cursor.
    unsafe fn nth_value(&self, w_dict: PyObjectRef, index: usize) -> PyObjectRef {
        let values_w = kwargs_storage(w_dict).1;
        if index < ll_length(values_w) {
            ll_getitem_fast(values_w, index)
        } else {
            PY_NULL
        }
    }

    /// `kwargsdict.py popitem` — pop from both arrays in lock-step.
    unsafe fn popitem(&self, w_dict: PyObjectRef) -> Option<(PyObjectRef, PyObjectRef)> {
        let mut w_dict = w_dict;
        if w_dict_kwargs_len(w_dict) == 0 {
            return None;
        }
        let mut w_key = crate::with_roots!(w_dict => ll_pop_default(kwargs_storage(w_dict).0));
        let w_value = crate::with_roots!(w_dict, w_key => ll_pop_default(kwargs_storage(w_dict).1));
        Some((w_key, w_value))
    }

    /// `kwargsdict.py getiterreversed` — copy/reverse the key list in
    /// PyPy.  Pyre's iterator carrier consumes key/value pairs, so walk both
    /// parallel lists from the tail without first materialising `items()`.
    unsafe fn getiterreversed(&self, w_dict: PyObjectRef) -> Vec<(PyObjectRef, PyObjectRef)> {
        let (keys_w, values_w) = *kwargs_storage(w_dict);
        let mut items = Vec::new();
        for i in (0..ll_length(keys_w)).rev() {
            items.push((ll_getitem_fast(keys_w, i), ll_getitem_fast(values_w, i)));
        }
        items
    }

    /// `kwargsdict.py clear` — `w_dict.dstorage =
    /// self.get_empty_storage()`.  The field overwrite is a `setfield_gc`,
    /// barrier included: the new box is young; the unreachable old
    /// parallel-array box is reclaimed by the collector.
    unsafe fn clear(&self, w_dict: PyObjectRef) {
        // `get_empty_storage` can collect. Pin the dict, allocate, then
        // reload the forwarded address before writing `dstorage`.
        let _roots = crate::gc_roots::push_roots();
        let dict_slot = crate::gc_roots::shadow_stack_len();
        let _ = crate::gc_roots::pin_root(w_dict);
        let fresh = self.get_empty_storage();
        let fresh_slot = crate::gc_roots::shadow_stack_len();
        let _ = crate::gc_roots::pin_root(fresh as crate::PyObjectRef);
        let w_dict = crate::gc_roots::shadow_stack_get(dict_slot);
        crate::dictmultiobject::publish_dict_table(
            w_dict,
            crate::gc_roots::shadow_stack_get(fresh_slot) as crate::gc_hook::GCREF,
        );
    }

    /// `kwargsdict.py view_as_kwargs` — `return keys_w[:], values_w[:]`.
    unsafe fn view_as_kwargs(
        &self,
        w_dict: PyObjectRef,
    ) -> (*mut crate::FixedObjectArray, *mut crate::FixedObjectArray) {
        let (keys_w, values_w) = *kwargs_storage(w_dict);
        let keys = ll_copy_fixed(keys_w);
        if keys.is_null() {
            return (std::ptr::null_mut(), std::ptr::null_mut());
        }
        let values = ll_copy_fixed(values_w);
        if values.is_null() {
            return (std::ptr::null_mut(), std::ptr::null_mut());
        }
        (keys, values)
    }

    /// Each list, its items array, then the items: a caller that walks an
    /// immortal or already-old owner does not trace the lists themselves.
    unsafe fn walk_gc_refs(&self, w_dict: PyObjectRef, visitor: &mut dyn FnMut(*mut PyObjectRef)) {
        let dict = &*(w_dict as *const crate::dictmultiobject::W_DictObject);
        let storage = dict.dstorage as *mut KwargsDictStorage;
        for list_slot in [
            std::ptr::addr_of_mut!((*storage).0),
            std::ptr::addr_of_mut!((*storage).1),
        ] {
            visitor(list_slot as *mut PyObjectRef);
            let list = *list_slot;
            if list.is_null() {
                continue;
            }
            visitor(std::ptr::addr_of_mut!((*list).items) as *mut PyObjectRef);
            if (*list).items.is_null() {
                continue;
            }
            let base = items_block_items_base((*list).items);
            for i in 0..ll_length(list) {
                visitor(base.add(i));
            }
        }
    }

    /// `dictmultiobject.py AbstractTypedStrategy.copy` — clone
    /// the parallel `(keys_w, values_w)` arrays and wrap with the
    /// same KwargsDictStrategy.
    unsafe fn copy(&self, w_dict: PyObjectRef) -> PyObjectRef {
        let mut w_dict = w_dict;
        let mut w_keys =
            crate::with_roots!(w_dict => ll_copy(kwargs_storage(w_dict).0)) as PyObjectRef;
        if w_keys.is_null() {
            return PY_NULL;
        }
        let w_values = crate::with_roots!(w_dict, w_keys => ll_copy(kwargs_storage(w_dict).1));
        if w_values.is_null() {
            return PY_NULL;
        }
        let new_storage = crate::gc_storage::gc_alloc_nursery_storage_box(
            (w_keys as *mut RList, w_values),
            kwargs_dict_storage_gc_type_id(),
        );
        crate::dictmultiobject::w_dict_new_with(
            kwargs_dict_strategy_ref(),
            new_storage as crate::gc_hook::GCREF,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn install_test_hash_hooks() -> crate::dict_callbacks::ObjectCallbacksTestGuard {
        unsafe fn hash_object(obj: PyObjectRef) -> i64 {
            if crate::is_int(obj) {
                crate::w_int_get_value(obj)
            } else {
                0
            }
        }

        unsafe fn hash_str(_ptr: *const u8, _len: usize) -> i64 {
            0
        }

        crate::interp_exceptions::install_test_rpyexc();
        crate::dict_callbacks::object_callbacks_test_slots(
            crate::dict_callbacks::ObjectCallbackTestSlots {
                hash_w: Some(hash_object),
                hash_str: Some(hash_str),
                ..Default::default()
            },
        )
    }

    unsafe fn kwargs_with(entries: &[(&str, i64)]) -> PyObjectRef {
        let w_dict = crate::dictmultiobject::w_dict_new_kwargs();
        for &(key, value) in entries {
            crate::dictmultiobject::w_dict_setitem_str(w_dict, key, crate::w_int_new(value));
        }
        assert_eq!(
            crate::dictmultiobject::w_dict_get_strategy(w_dict).strategy_kind(),
            crate::dictmultiobject::StrategyKind::Kwargs
        );
        w_dict
    }

    #[test]
    fn kwargs_items_copy_preserves_parallel_array_order_and_identity() {
        unsafe {
            let empty = kwargs_with(&[("temporary", 0)]);
            crate::kwargsdict::KwargsDictStrategy::cached().clear(empty);
            assert!(
                crate::kwargsdict::KwargsDictStrategy::cached()
                    .items(empty)
                    .is_empty()
            );

            let w_dict = kwargs_with(&[("first", 1), ("second", 2)]);
            let mut items = crate::kwargsdict::KwargsDictStrategy::cached().items(w_dict);
            let (keys_w, values_w) = kwargs_storage(w_dict);
            assert_eq!(items.len(), ll_length(*keys_w));
            for i in 0..items.len() {
                assert_eq!(
                    items[i],
                    (ll_getitem_fast(*keys_w, i), ll_getitem_fast(*values_w, i))
                );
            }
            items.reverse();
            let fresh = crate::kwargsdict::KwargsDictStrategy::cached().items(w_dict);
            assert_eq!(crate::w_str_get_wtf8(fresh[0].0), "first");
            assert_eq!(crate::w_int_get_value(fresh[0].1), 1);
            assert_eq!(crate::w_str_get_wtf8(fresh[1].0), "second");
            assert_eq!(crate::w_int_get_value(fresh[1].1), 2);
        }
    }

    #[test]
    fn kwargs_walk_visits_the_lists_their_arrays_and_every_item() {
        unsafe {
            let w_dict = kwargs_with(&[("a", 10), ("b", 20)]);
            let (keys_w, values_w) = *kwargs_storage(w_dict);
            let mut seen = Vec::new();
            crate::kwargsdict::KwargsDictStrategy::cached()
                .walk_gc_refs(w_dict, &mut |slot| seen.push(*slot));
            assert_eq!(
                seen,
                [
                    keys_w as PyObjectRef,
                    (*keys_w).items as PyObjectRef,
                    ll_getitem_fast(keys_w, 0),
                    ll_getitem_fast(keys_w, 1),
                    values_w as PyObjectRef,
                    (*values_w).items as PyObjectRef,
                    ll_getitem_fast(values_w, 0),
                    ll_getitem_fast(values_w, 1),
                ]
            );
        }
    }

    #[test]
    fn kwargs_cursor_reads_parallel_arrays_without_materialising_items() {
        unsafe {
            let w_dict = kwargs_with(&[("a", 10), ("b", 20), ("c", 30)]);
            let strategy = crate::dictmultiobject::w_dict_get_strategy(w_dict);

            for (index, (key, value)) in [("a", 10), ("b", 20), ("c", 30)].into_iter().enumerate() {
                let w_key = strategy.nth_key(w_dict, index);
                let w_value = strategy.nth_value(w_dict, index);
                assert!(!w_key.is_null());
                assert_eq!(crate::w_str_get_wtf8(w_key), key);
                assert_eq!(crate::w_int_get_value(w_value), value);
                assert_eq!(
                    crate::w_int_get_value(strategy.nth_value(w_dict, index)),
                    value
                );
            }
            assert!(strategy.nth_key(w_dict, 3).is_null());
            assert!(strategy.nth_value(w_dict, 3).is_null());

            let reversed = strategy.getiterreversed(w_dict);
            let keys: Vec<_> = reversed
                .iter()
                .map(|&(key, _)| crate::w_str_get_wtf8(key).as_str().unwrap())
                .collect();
            assert_eq!(keys, ["c", "b", "a"]);
        }
    }

    #[test]
    fn kwargs_or_empty_kwargs_kind_is_a_getfield() {
        unsafe {
            let empty = crate::dictmultiobject::w_dict_new_kwargs();
            assert!(w_dict_is_kwargs_or_empty_kwargs(empty));
            assert!(w_dict_store_kwargs_str(
                empty,
                crate::w_str_new("a"),
                crate::w_int_new(1)
            ));
            assert!(w_dict_is_kwargs_or_empty_kwargs(empty));
            let object = crate::dictmultiobject::w_dict_new();
            assert!(!w_dict_is_kwargs_or_empty_kwargs(object));
        }
    }

    #[test]
    fn kwargs_store_str_promotes_empty_kwargs_and_overwrites() {
        unsafe {
            let w_dict = crate::dictmultiobject::w_dict_new_kwargs();
            let w_a = crate::w_str_new("a");
            assert!(w_dict_store_kwargs_str(w_dict, w_a, crate::w_int_new(1)));
            assert_eq!(
                crate::dictmultiobject::w_dict_get_strategy(w_dict).strategy_kind(),
                crate::dictmultiobject::StrategyKind::Kwargs
            );
            assert_eq!(
                crate::w_int_get_value(w_dict_lookup_or_null_kwargs_strategy(w_dict, w_a).unwrap()),
                1
            );
            assert!(w_dict_store_kwargs_str(w_dict, w_a, crate::w_int_new(9)));
            assert_eq!(
                crate::w_int_get_value(w_dict_lookup_or_null_kwargs_strategy(w_dict, w_a).unwrap()),
                9
            );
        }
    }

    #[test]
    fn kwargs_store_str_refuses_append_at_promote_threshold() {
        unsafe {
            let w_dict = crate::dictmultiobject::w_dict_new_kwargs();
            for i in 0..KWARGS_PROMOTE_THRESHOLD {
                let w_key = crate::w_str_new(&format!("k{i}"));
                assert!(w_dict_store_kwargs_str(
                    w_dict,
                    w_key,
                    crate::w_int_new(i as i64)
                ));
            }
            assert_eq!(
                crate::dictmultiobject::w_dict_get_strategy(w_dict).strategy_kind(),
                crate::dictmultiobject::StrategyKind::Kwargs
            );
            assert_eq!(
                crate::kwargsdict::KwargsDictStrategy::cached().length(w_dict),
                KWARGS_PROMOTE_THRESHOLD
            );

            let extra = crate::w_str_new("k16");
            assert!(!w_dict_store_kwargs_str(
                w_dict,
                extra,
                crate::w_int_new(16)
            ));
            assert_eq!(
                crate::kwargsdict::KwargsDictStrategy::cached().length(w_dict),
                KWARGS_PROMOTE_THRESHOLD
            );
            assert_eq!(
                crate::dictmultiobject::w_dict_get_strategy(w_dict).strategy_kind(),
                crate::dictmultiobject::StrategyKind::Kwargs
            );

            let existing = crate::w_str_new("k0");
            assert!(w_dict_store_kwargs_str(
                w_dict,
                existing,
                crate::w_int_new(99)
            ));
            assert_eq!(
                crate::kwargsdict::KwargsDictStrategy::cached().length(w_dict),
                KWARGS_PROMOTE_THRESHOLD
            );
            assert_eq!(
                crate::w_int_get_value(
                    w_dict_lookup_or_null_kwargs_strategy(w_dict, existing).unwrap()
                ),
                99
            );
        }
    }

    #[test]
    fn kwargs_getitem_str_scans_exact_str_keys() {
        unsafe {
            let w_dict = kwargs_with(&[("b", 1), ("c", 2)]);
            let strategy = crate::dictmultiobject::w_dict_get_strategy(w_dict);
            assert_eq!(
                crate::w_int_get_value(
                    strategy.getitem_str(w_dict, crate::unicodeobject::prebuilt_str_storage("b"))
                ),
                1
            );
            assert_eq!(
                crate::w_int_get_value(strategy.getitem_str_hashed(
                    w_dict,
                    crate::unicodeobject::prebuilt_str_storage("c"),
                    0
                )),
                2
            );
            assert!(
                strategy
                    .getitem_str(w_dict, crate::unicodeobject::prebuilt_str_storage("a"))
                    .is_null()
            );
            assert!(
                strategy
                    .getitem_str_hashed(
                        w_dict,
                        crate::unicodeobject::prebuilt_str_storage("missing"),
                        0
                    )
                    .is_null()
            );
        }
    }

    #[test]
    fn kwargs_setitem_overwrites_an_existing_parallel_value() {
        unsafe {
            let w_dict = kwargs_with(&[("a", 1), ("b", 2)]);
            crate::dictmultiobject::w_dict_setitem_str(w_dict, "a", crate::w_int_new(9));
            let strategy = crate::dictmultiobject::w_dict_get_strategy(w_dict);
            assert_eq!(
                strategy.strategy_kind(),
                crate::dictmultiobject::StrategyKind::Kwargs
            );
            assert_eq!(strategy.length(w_dict), 2);
            let w_key = strategy.nth_key(w_dict, 0);
            let w_value = strategy.nth_value(w_dict, 0);
            assert!(!w_key.is_null());
            assert_eq!(crate::w_str_get_wtf8(w_key), "a");
            assert_eq!(crate::w_int_get_value(w_value), 9);
            assert_eq!(crate::w_int_get_value(strategy.nth_value(w_dict, 1)), 2);
        }
    }

    #[test]
    fn kwargs_setdefault_keeps_string_strategy_and_redispatches_other_keys() {
        unsafe {
            let _hooks = install_test_hash_hooks();
            let w_dict = kwargs_with(&[("a", 10)]);
            let strategy = crate::dictmultiobject::w_dict_get_strategy(w_dict);
            let w_a = crate::w_str_new("a");
            let existing = strategy.setdefault(w_dict, w_a, crate::w_int_new(99));
            assert_eq!(crate::w_int_get_value(existing), 10);

            let w_b = crate::w_str_new("b");
            let inserted = strategy.setdefault(w_dict, w_b, crate::w_int_new(20));
            assert_eq!(crate::w_int_get_value(inserted), 20);
            assert_eq!(
                crate::dictmultiobject::w_dict_get_strategy(w_dict).strategy_kind(),
                crate::dictmultiobject::StrategyKind::Kwargs
            );

            let w_int_key = crate::w_int_new(1);
            let inserted = crate::dictmultiobject::w_dict_setdefault_checked(
                w_dict,
                w_int_key,
                crate::w_int_new(30),
            )
            .unwrap();
            assert_eq!(crate::w_int_get_value(inserted), 30);
            assert_eq!(
                crate::dictmultiobject::w_dict_get_strategy(w_dict).strategy_kind(),
                crate::dictmultiobject::StrategyKind::Object
            );
        }
    }

    /// `newdict(kwargs=True)` plus `setitem` of a str subclass promotes to
    /// the object strategy and stores that object. An exact str stays on
    /// KwargsDictStrategy. Storing a subclass into a kwargs dict that
    /// already holds an exact str promotes and keeps both pointers.
    #[test]
    fn kwargs_str_subclass_promotes_to_object_and_keeps_both_pointers() {
        unsafe {
            let _hooks = install_test_hash_hooks();
            let w_class = crate::w_type_new("StrSub", crate::PY_NULL, std::ptr::null_mut());
            let subclass =
                crate::w_str_subclass_from_wtf8(rustpython_wtf8::Wtf8Buf::from("a"), w_class);
            let w_dict = crate::dictmultiobject::w_dict_new_kwargs();
            crate::dictmultiobject::w_dict_store(w_dict, subclass, crate::w_int_new(1));
            assert_eq!(
                crate::dictmultiobject::w_dict_get_strategy(w_dict).strategy_kind(),
                crate::dictmultiobject::StrategyKind::Object
            );
            let items = crate::dictmultiobject::w_dict_items(w_dict);
            assert_eq!(items.len(), 1);
            assert!(std::ptr::eq(items[0].0, subclass));
            assert_eq!(crate::w_int_get_value(items[0].1), 1);

            let exact = crate::dictmultiobject::w_dict_new_kwargs();
            let exact_key = crate::w_str_new("a");
            crate::dictmultiobject::w_dict_store(exact, exact_key, crate::w_int_new(1));
            assert_eq!(
                crate::dictmultiobject::w_dict_get_strategy(exact).strategy_kind(),
                crate::dictmultiobject::StrategyKind::Kwargs
            );

            let mixed = crate::dictmultiobject::w_dict_new_kwargs();
            let mixed_exact = crate::w_str_new("a");
            crate::dictmultiobject::w_dict_store(mixed, mixed_exact, crate::w_int_new(1));
            let mixed_sub =
                crate::w_str_subclass_from_wtf8(rustpython_wtf8::Wtf8Buf::from("b"), w_class);
            crate::dictmultiobject::w_dict_store(mixed, mixed_sub, crate::w_int_new(2));
            assert_eq!(
                crate::dictmultiobject::w_dict_get_strategy(mixed).strategy_kind(),
                crate::dictmultiobject::StrategyKind::Object
            );
            let items = crate::dictmultiobject::w_dict_items(mixed);
            assert_eq!(items.len(), 2);
            assert!(items.iter().any(|&(key, value)| {
                std::ptr::eq(key, mixed_exact) && crate::w_int_get_value(value) == 1
            }));
            assert!(items.iter().any(|&(key, value)| {
                std::ptr::eq(key, mixed_sub) && crate::w_int_get_value(value) == 2
            }));
        }
    }
}

#[cfg(majit_fnaddr_fragments)]
pub(crate) mod __majit_fnaddr {
    include!(concat!(
        env!("MAJIT_FNADDR_PUBLICATION_DIR"),
        "/pyre_object__kwargsdict.rs"
    ));
}
